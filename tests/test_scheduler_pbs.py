"""The PBS Pro / OpenPBS / Torque backend (decision 51; contracts/CODES.md §14 K1-K3).

Every subprocess case runs ``mace_cli`` with an explicit ``cwd=``, an isolated site file (``MACE_SITE_CONFIG``)
and a ``PATH`` built from ``tests/fake_pbs.py`` (the fake tools first, then this Python and the system folders
without any job scheduler's tools: the HPCC dev nodes carry SLURM's qsub/qstat wrappers in /usr/bin), so no real
scheduler is called; no ``SLURM_*`` or ``PBS_*`` variable of the machine reaches a child.

V2 sources: the PBS lines are computed in each case from the SLURM rendering of the same site (the arithmetic is in
the comments: 32 tasks of 1 CPU on 1 node with --mem-per-cpu=5G give select=1:ncpus=32:mpiprocs=32 and
mem=32 x 5 GB = 160gb; 7-00:00:00 is 7 x 24 = 168 hours); the forms are the quotes in tests/data/pbs/README.md
(OpenPBS qsub(1B), qstat(1B), pbs_job_attributes(7B), pbs_resources(7B); Torque 6.1.2 qsub, qstat, Requesting
Resources, Job Exit Status); the OpenPBS recordings are a live OpenPBS 23.06.06 server's own qstat output, the
Torque one is transcribed from its documents (same README).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from fake_pbs import FakePbs, clean_path, system_bin
from fake_slurm import FakeSlurm

from mace.submission import site
from mace.submission.scheduler import compat

MACE_CLI = REPO_ROOT / "mace_cli"
SUB = REPO_ROOT / "mace" / "submission"
DATA = REPO_ROOT / "tests" / "data" / "pbs"
WORKSTATION = "ws-pbs.example.org"
DECK = ("diamond\nCRYSTAL\n0 0 0\n227\n3.567\n1\n6 0.125 0.125 0.125\nEND\n"
        "6 0\nEND\nDFT\nPBE\nEND\nSHRINK\n4 4\nEND\n")
D3 = "NEWK\n4 4\n1 0\nBAND\nm band\n2 8 40 1 6 1 0\n0 0 0 4 0 4\n4 0 4 4 4 4\nEND\n"
VARIANTS = ("openpbs", "torque")


def _sched():
    from mace.submission import scheduler
    return scheduler


def _env(tmp, fake=None, site_text="", **extra):
    """A child's environment: the fake PBS's (or a PATH without any scheduler), an isolated site file."""
    base = {k: v for k, v in os.environ.items()
            if not k.startswith(("MACE_SLURM_", "MACE_CRYSTAL", "MACE_SITE", "MODULE", "LMOD", "SLURM_", "PBS_",
                                 "FAKE_"))
            and k not in ("MACE_HOME", "PYTHONPATH", "BASH_ENV", "LOADEDMODULES")}
    env = dict(fake.env) if fake is not None else dict(base, PATH=clean_path(tmp))
    for k in list(env):
        if k.startswith(("SLURM_", "PBS_", "MACE_SLURM_", "MACE_SITE")) or k in ("PYTHONPATH", "MACE_HOME"):
            env.pop(k)
    (tmp / "home").mkdir(parents=True, exist_ok=True)
    sitef = tmp / "site.toml"
    sitef.write_text(site_text)
    env.update({"XDG_CONFIG_HOME": str(tmp / "xdg"), "XDG_CACHE_HOME": str(tmp / "cache"), "HOME": str(tmp / "home"),
                "MACE_MODULES_NO_PROFILE": "1", "MACE_NO_BANNER": "1", "USER": "tester", "MACE_VERSION_PROBE": "0",
                "MACE_SITE_GROUP_CONFIG": "none", "MACE_SITE_CONFIG": str(sitef), "MACE_HOSTNAME": WORKSTATION, "LOGNAME": "tester",
                "MACE_SLURM_CONF_PATHS": str(tmp / "no-slurm.conf"), **extra})
    return env


def _mace(cwd, env, *args, stdin=""):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=env,
                          input=stdin, capture_output=True, text=True, timeout=300)


def _site(text="", **attrs):
    s = site.Site()
    if text:
        site._apply_toml(s, tomllib.loads(text), Path("site.toml"))
    for k, v in attrs.items():
        setattr(s, k, v)
    return s


def _deck(folder, name="m", text=DECK, ext=".d12"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}{ext}").write_text(text)
    return folder / f"{name}{ext}"


# ------------------------------------------------------------------ (1) registry, auto and the key
def test_registry_order_and_auto(tmp_path):
    sched = _sched()
    assert sched.names() == ("slurm", "pbs", "none")
    auto = site.Site()
    slurm = FakeSlurm(tmp_path / "fs")
    fake = FakePbs(tmp_path / "fp")
    assert fake.resolves_first()
    both = dict(fake.env, PATH=f"{slurm.bindir}:{fake.env['PATH']}")
    assert sched.for_site(auto, dict(fake.env, PATH=f"{slurm.bindir}:{clean_path(tmp_path)}")).name == "slurm"
    assert sched.for_site(auto, both).name == "slurm"                    # SLURM's tools first, as today
    assert sched.for_site(auto, fake.env).name == "pbs"
    # an empty PATH with the local queue unusable (a folder below os.devnull, the suite's default): slurm, today's
    # messages
    empty = {"PATH": clean_path(tmp_path), "MACE_LOCAL_QUEUE_DIR": os.path.join(os.devnull, "mace-local-queue"),
             "MACE_SLURM_CONF_PATHS": str(tmp_path / "no-slurm.conf")}
    assert sched.for_site(auto, empty).name == "slurm"
    # SLURM's PBS-compatible wrappers (a qstat that names Slurm, as slurm-torque's Perl scripts do) are not PBS
    wrap = tmp_path / "wrap"
    wrap.mkdir()
    for tool in ("qsub", "qstat", "qdel"):
        (wrap / tool).write_text("#!/usr/bin/perl\n# Slurm's PBS wrapper\nexit 0;\n")
        (wrap / tool).chmod(0o755)
    ok, why = sched.get("pbs").available({"PATH": f"{wrap}:{clean_path(tmp_path)}"})
    assert not ok and "SLURM's PBS-compatible wrappers" in why
    assert sched.for_site(auto, {"PATH": f"{wrap}:{clean_path(tmp_path)}"}).name == "slurm"
    # an explicit pbs renders without tools (render_backend) and is unavailable for submit
    explicit = _site('[scheduler]\nbackend = "pbs"\n')
    assert sched.render_backend(explicit).name == "pbs"
    with pytest.raises(sched.SchedulerUnavailable, match="qsub, qstat, qdel not found"):
        sched.for_site(explicit, {"PATH": clean_path(tmp_path)})


@pytest.mark.parametrize("value, ok", [("auto", True), ("openpbs", True), ("torque", True), ("slurm", False),
                                       (3, False)])
def test_pbs_variant_key(value, ok):
    text = f"[scheduler]\npbs_variant = {json.dumps(value)}\n"
    if ok:
        assert _site(text).scheduler_pbs_variant == value
    else:
        with pytest.raises(site.SiteConfigError, match=r"\[scheduler\] pbs_variant"):
            _site(text)


def test_key_is_known_and_documented():
    assert site.KNOWN["scheduler"] == {"backend", "none", "pbs_variant", "pbs_account_directive", "pbs_account_default"}
    assert '# pbs_variant = "auto"' in site.INIT_TEXT
    assert "# MACE submits jobs with SLURM, PBS Pro, OpenPBS or Torque" in site.INIT_TEXT
    cli = (REPO_ROOT / "docs" / "cli.md").read_text()
    assert '\npbs_variant = "auto"' in cli[cli.index("## Site settings"):]


def test_site_set_and_unset_pbs_variant(tmp_path):
    env = _env(tmp_path)
    r = _mace(tmp_path, env, "site", "set", "scheduler.pbs_variant", "torque")
    assert r.returncode == 0, r.stdout + r.stderr
    assert tomllib.loads((tmp_path / "site.toml").read_text())["scheduler"]["pbs_variant"] == "torque"
    r = _mace(tmp_path, env, "site", "set", "scheduler.pbs_variant", "lsf")
    assert r.returncode != 0 and "pbs_variant" in r.stdout + r.stderr
    r = _mace(tmp_path, env, "site", "unset", "scheduler.pbs_variant")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "pbs_variant" not in (tmp_path / "site.toml").read_text()


def test_site_show_lists_pbs_variant(tmp_path):
    env = _env(tmp_path, site_text='[scheduler]\npbs_variant = "torque"\n')
    assert "pbs_variant" in _mace(tmp_path, env, "site", "show").stdout


def test_explicit_pbs_without_tools_submits_nothing(tmp_path):
    fake = FakePbs(tmp_path / "fp")
    env = _env(tmp_path, site_text='[scheduler]\nbackend = "pbs"\npbs_variant = "openpbs"\n')  # no fake on PATH
    _deck(tmp_path / "d")
    r = _mace(tmp_path / "d", env, "submit", "m.d12")
    out = r.stdout + r.stderr
    assert r.returncode == 1 and "Traceback" not in out, out
    assert "PBS's qsub, qstat, qdel not found on PATH" in out
    assert fake.calls() == []


def test_nosubmit_writes_the_pbs_script_without_tools(tmp_path):
    env = _env(tmp_path, site_text='[scheduler]\nbackend = "pbs"\npbs_variant = "openpbs"\n')
    _deck(tmp_path / "d")
    r = _mace(tmp_path / "d", env, "submit", "--nosubmit", "m.d12")
    assert r.returncode == 0, r.stdout + r.stderr
    text = (tmp_path / "d" / "m.sh").read_text()
    assert "#PBS -l select=1:ncpus=32:mpiprocs=32:ompthreads=1:mem=160gb" in text and "#SBATCH" not in text
    # auto cannot tell the variant without qstat: exit 2 with the reason, nothing written
    (tmp_path / "site.toml").write_text('[scheduler]\nbackend = "pbs"\n')
    (tmp_path / "d" / "m.sh").unlink()
    r = _mace(tmp_path / "d", env, "submit", "--nosubmit", "m.d12")
    out = r.stdout + r.stderr
    assert r.returncode == 2 and "Traceback" not in out, out
    assert "MACE cannot tell OpenPBS from Torque here" in out and "mace site set scheduler.pbs_variant" in out
    assert not (tmp_path / "d" / "m.sh").exists()


# ------------------------------------------------------------------ (2) the rendering matrix
SITES = {
    "builtin": "",
    "account_partition": '[slurm]\naccount = "grp_example"\npartition = "short"\n[modules]\npython = ["Python/3.12-x"]\n',
    "two_nodes_threads": ('[slurm]\naccount = "grp_example"\n[resources]\nntasks = 64\nnodes = 2\ncpus_per_task = 2\n'
                          'mem = "200G"\nwalltime = "1-12:00:00"\n[paths]\nscratch = "/scratch/$USER/$SLURM_JOB_ID"\n'),
}
TEMPLATES = {"crystal": ("submitcrystal23.sh", "scf", "crystal"), "prop": ("submit_prop.sh", "prop", "crystal"),
             "qe": ("submitqe.sh", "scf", "qe"), "lammps": ("submitlammps.sh", "scf", "lammps")}
SB_LINE = re.compile(r"^echo '#SBATCH (?P<body>[^']*)'(?P<var>\$\w+)?\s*>> \$1\.sh\s*$")


def _render(template, variant, site_text, backend="pbs"):
    name, kind, code = TEMPLATES[template]
    s = _site(site_text)
    s.scheduler, s.scheduler_pbs_variant = backend, variant
    text = (SUB / name).read_text()
    if code != "crystal":
        text = site.expand_prelude(text, generator=SUB / name)
    kw = {} if code == "crystal" else {"code": code}
    return site.customize_generator_text(text, kind, s, None, **kw)


def _slurm_values(lines):
    """The SLURM header's values: {option: value} and the walltime text (time= + wall=)."""
    vals = {}
    for l in lines:
        m = SB_LINE.match(l)
        if m:
            body = re.split(r"\s#", m.group("body") + (m.group("var") or ""), maxsplit=1)[0]
            for opt in re.findall(r"(-[A-Za-z]|--[\w-]+)[= ]?(\S*)", body):
                vals[opt[0]] = opt[1]
    t = {m.group(1): m.group(2) for m in (re.match(r"^(time|wall)=(\S*)$", l) for l in lines) if m}
    return vals, t.get("time", "") + t.get("wall", "")


def _without_header(lines, pbs):
    """The generator without its scheduler header: the SLURM echo lines, or the PBS lines, their generator variables,
    the compatibility block and the log line."""
    if not pbs:
        return [l for l in lines if not SB_LINE.match(l) and '"#SBATCH --gpus=$MACE_GPUS"' not in l]
    start = lines.index(f"echo '{compat.HEADER}' >> $1.sh")
    stop = next(i for i in range(start, len(lines)) if "MACE_ARRAY_TASK:-}" in lines[i])
    rest = lines[:start] + lines[stop + 1:]
    added = ("echo '#PBS ", "MACE_PBS_NAME=", "MACE_PBS_GPUS=", 'case "$1" in [A-Za-z')
    return [l for l in rest if not l.lstrip().startswith(added)
            and "ERROR: MACE cannot ask PBS Pro or OpenPBS for GPUs" not in l]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("site_name", sorted(SITES))
@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_rendering_matrix(template, site_name, variant):
    slurm_text, slurm_changes, _ = _render(template, variant, SITES[site_name], backend="slurm")
    text, changes, _ = _render(template, variant, SITES[site_name])
    lines, slines = text.split("\n"), slurm_text.split("\n")
    # changes: the SLURM entries, then one more (two for "builtin": no account is built in on PBS)
    assert changes == slurm_changes + [f"scheduler pbs ({variant})"] + (
        ["no account line (PBS: the site's default)"] if site_name == "builtin" else [])
    # idempotent
    again, changes2, _ = site.customize_generator_text(text, TEMPLATES[template][1], _site(
        SITES[site_name], scheduler="pbs", scheduler_pbs_variant=variant), None,
        **({} if TEMPLATES[template][2] == "crystal" else {"code": TEMPLATES[template][2]}))
    assert again == text
    # no #SBATCH line is left, and the generator without its header is the SLURM one's, byte for byte (K3)
    assert not any(SB_LINE.match(l) for l in lines) and '"#SBATCH --gpus' not in text
    assert _without_header(lines, True) == _without_header(slines, False)
    # the #PBS lines are the SLURM values of this very site
    vals, wall = _slurm_values(slines)
    n, c, nodes = int(vals.get("--ntasks", 1)), int(vals.get("--cpus-per-task", 1)), int(vals.get("-N", 1))
    per = n // nodes
    hours = site.parse_walltime(wall) // 3600
    pbs = [l for l in lines if l.startswith("echo '#PBS ")]
    assert f"echo '#PBS -l walltime={hours:02d}:00:00' >> $1.sh" in pbs          # whole hours in every case here
    # the account: the one the site set (SITES), never a built-in one; no line at all for "builtin" (OpenPBS qsub(1B)
    # -A "Sets job's Account_Name attribute"; nothing set, nothing written: the site's default applies)
    want = re.search(r'account = "([^"]+)"', SITES[site_name])
    assert [l for l in pbs if l.startswith(("echo '#PBS -A", "echo '#PBS -P", "echo '#PBS -W group_list"))] == (
        [f"echo '#PBS -A {want.group(1)}' >> $1.sh"] if want else [])
    if "-p" in vals:
        assert f"echo '#PBS -q {vals['-p']}' >> $1.sh" in pbs
    mem = vals.get("--mem-per-cpu") or vals.get("--mem")
    gb = int(mem[:-1]) if mem.endswith("G") else None
    if variant == "openpbs":
        # select=<nodes>:ncpus=<tasks per node x CPUs per task>:mpiprocs=<tasks per node>:ompthreads=<CPUs per task>,
        # mem per chunk: --mem-per-cpu x the chunk's CPUs, or --mem (per node)
        chunk_mem = gb * per * c if "--mem-per-cpu" in vals else gb
        assert (f"echo '#PBS -l select={nodes}:ncpus={per * c}:mpiprocs={per}:ompthreads={c}:mem={chunk_mem}gb' "
                ">> $1.sh") in pbs, pbs
    else:
        tail = "'$MACE_PBS_GPUS >> $1.sh" if template == "lammps" else "' >> $1.sh"
        assert f"echo '#PBS -l nodes={nodes}:ppn={per * c}{tail}" in pbs, pbs
        if "--mem-per-cpu" in vals:
            assert f"echo '#PBS -l pmem={gb * c}gb' >> $1.sh" in pbs              # per process: --mem-per-cpu x CPUs
        elif nodes == 1:
            assert f"echo '#PBS -l mem={gb}gb' >> $1.sh" in pbs
        else:
            assert f"echo '#PBS -l pmem={gb * 1024 // per}mb' >> $1.sh" in pbs, pbs   # --mem per node / tasks
        assert "echo '#PBS -S /bin/bash' >> $1.sh" in pbs
    # the block: the header's tasks and CPUs per task as literals
    assert f"echo '  export SLURM_NTASKS=\"${{SLURM_NTASKS:-{n}}}\"' >> $1.sh" in lines
    assert f"echo '  export SLURM_CPUS_PER_TASK=\"${{SLURM_CPUS_PER_TASK:-{c}}}\"' >> $1.sh" in lines
    r = subprocess.run(["bash", "-n"], input=text, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("toml, words", [
    ('[slurm]\nqos = "short"\n', "[slurm] qos has no PBS form"),
    ('[slurm]\nconstraint = "epyc"\n', "[slurm] constraint has no PBS form"),
    ('[slurm]\nextra = ["--exclusive"]\n', "--exclusive ([slurm] extra) has no PBS form"),
    ('[mpi]\nlauncher = "srun"\n', '[mpi] launcher = "srun" starts MPI through SLURM'),
    ("[resources]\nntasks = 30\nnodes = 4\n", "--ntasks=30 on 4 nodes"),
    ('[slurm]\npartition = "a,b"\n', "is a list SLURM picks from, and a PBS job goes to one queue"),
])
def test_rendering_refusals(variant, toml, words):
    with pytest.raises(site.SiteConfigError) as exc:
        _render("crystal", variant, toml)
    assert words in str(exc.value) and "nothing was generated" in str(exc.value)


def test_openpbs_refuses_gpus_when_the_generator_runs(tmp_path):
    """OpenPBS's manual pages define no GPU resource: a LAMMPS job with GPUs stops at generation with the reason;
    Torque asks nodes=...:gpus=N (Requesting Resources)."""
    for variant in VARIANTS:
        text, _, _ = _render("lammps", variant, "")
        lines = text.split("\n")
        start = next(i for i, l in enumerate(lines) if l.startswith("echo '#!/bin/bash --login' > $1.sh"))
        stop = next(i for i, l in enumerate(lines) if l.startswith("echo 'export JOB='$1"))
        head = tmp_path / f"head_{variant}.sh"
        head.write_text("\n".join(lines[start:stop]) + "\n")
        r = subprocess.run(["bash", str(head), "job"], cwd=tmp_path, env={"PATH": "/usr/bin:/bin", "MACE_GPUS": "2"},
                           capture_output=True, text=True)
        if variant == "openpbs":
            assert r.returncode == 1 and "cannot ask PBS Pro or OpenPBS for GPUs" in r.stderr
        else:
            assert r.returncode == 0 and "#PBS -l nodes=1:ppn=8:gpus=2" in (tmp_path / "job.sh").read_text()


# ------------------------------------------------------------------ (3) the K3 run
MPIRUN = """#!/bin/bash
# Stand-in for mpirun: what it was asked and where (no CRYSTAL runs)
{ echo "ARGS=$*"; echo "CWD=$(pwd)"; echo "DIR=$DIR"; echo "JOBID=$SLURM_JOB_ID"
  echo "INPUT_BYTES=$(wc -c < INPUT 2>/dev/null || echo missing)"; } > "$DIR/$JOB.stub"
"""


def _generate(tmp, template, variant, job="1_dia", backend="pbs"):
    text, _, _ = _render(template, variant, "", backend=backend)
    sub = tmp / "sub"
    sub.mkdir(parents=True, exist_ok=True)
    gen = tmp / f"gen_{template}_{variant}_{backend}.sh"
    gen.write_text(text)
    subprocess.run(["bash", str(gen), job], cwd=sub, check=True, capture_output=True, text=True,
                   env={"PATH": "/usr/bin:/bin", "HOME": str(tmp)})
    return sub / f"{job}.sh"


def _job_env(tmp, **extra):
    stubs = tmp / "stubs"
    stubs.mkdir(exist_ok=True)
    (stubs / "mpirun").write_text(MPIRUN)
    (stubs / "mpirun").chmod(0o755)
    (stubs / "python").write_text("#!/bin/bash\nexit 0\n")     # the completion callback is not run here
    (stubs / "python").chmod(0o755)
    scratch = tmp / "scratch"
    scratch.mkdir(exist_ok=True)
    (tmp / "home").mkdir(exist_ok=True)
    # a user with no /mnt/scratch/<user>: the scratch guard's fallback is the submit folder's .mace_scratch
    env = {"PATH": f"{stubs}:{system_bin(tmp)}", "HOME": str(tmp / "home"), "SCRATCH": str(scratch),
           "EBROOTCRYSTAL": str(tmp), "USER": "mace-pbs-test-nobody"}
    env.update(extra)
    return env


def _stub(folder, job):
    f = folder / f"{job}.stub"
    return dict(l.split("=", 1) for l in f.read_text().splitlines() if "=" in l) if f.is_file() else {}


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("template, files", [("crystal", {"1_dia.d12": DECK}),
                                             ("prop", {"1_dia.d3": D3, "1_dia.f9": "fort9\n"})])
def test_k3_run(tmp_path, template, files, variant):
    script = _generate(tmp_path, template, variant)
    sub = script.parent
    for name, text in files.items():
        (sub / name).write_text(text)
    (tmp_path / "home").mkdir(exist_ok=True)
    env = _job_env(tmp_path, PBS_JOBID="123.srv", PBS_O_WORKDIR=str(sub), PBS_JOBNAME="1_dia")
    r = subprocess.run(["bash", str(script)], cwd=tmp_path / "home", env=env, capture_output=True, text=True,
                       timeout=60)
    got = _stub(sub, "1_dia")
    tasks = 32 if template == "crystal" else 8           # the header's --ntasks (submitcrystal23.sh, submit_prop.sh)
    assert got.get("ARGS", "").startswith(f"-n {tasks} "), (got, r.stdout[-2000:], r.stderr[-2000:],
                                                             (sub / "1_dia-123.o").read_text()[-2000:]
                                                             if (sub / "1_dia-123.o").is_file() else "")
    assert got["DIR"] == str(sub) and got["JOBID"] == "123"
    # the output went, live, to the SLURM header's name in the submit folder
    assert (sub / "1_dia-123.o").is_file() and "submit directory" in (sub / "1_dia-123.o").read_text()
    # the empty-$SCRATCH guard still holds: never /crys23, CRYSTAL still gets its input (test_scratch_guard)
    (sub / "1_dia.stub").unlink()
    env["SCRATCH"] = ""
    subprocess.run(["bash", str(script)], cwd=tmp_path / "home", env=env, capture_output=True, text=True, timeout=60)
    got = _stub(sub, "1_dia")
    assert got["CWD"].startswith(str(sub / ".mace_scratch")) and got["INPUT_BYTES"] != "missing", got
    assert "$SCRATCH is empty" in (sub / "1_dia-123.o").read_text()
    # without PBS_JOBID the block does nothing: the run is the SLURM rendering's
    slurm = _generate(tmp_path / "s", template, variant, backend="slurm")
    for name, text in files.items():
        (slurm.parent / name).write_text(text)
    plain = _job_env(tmp_path, SLURM_SUBMIT_DIR=str(sub), SLURM_NTASKS="4", SLURM_JOB_ID="77")
    a = subprocess.run(["bash", str(script)], cwd=sub, env=plain, capture_output=True, text=True, timeout=60)
    first = _stub(sub, "1_dia")
    plain["SLURM_SUBMIT_DIR"] = str(slurm.parent)
    b = subprocess.run(["bash", str(slurm)], cwd=slurm.parent, env=plain, capture_output=True, text=True, timeout=60)
    second = _stub(slurm.parent, "1_dia")
    assert first["ARGS"] == second["ARGS"] and first["ARGS"].startswith("-n 4 "), (a.stdout, b.stdout)


# ------------------------------------------------------------------ (4) K3 coverage
@pytest.mark.parametrize("variant", VARIANTS)
def test_every_slurm_variable_read_is_mapped(variant):
    reads = set()
    for template in TEMPLATES:
        for site_text in SITES.values():
            text, _, _ = _render(template, variant, site_text)
            reads |= set(re.findall(r"\$\{?(SLURM_[A-Z_]+)", text))
            assert "$PBS_" not in (SUB / TEMPLATES[template][0]).read_text()
    reads |= set(re.findall(r"\$\{?(SLURM_[A-Z_]+)", (SUB / "prelude.sh").read_text()))
    from mace.submission import job_array
    reads |= set(re.findall(r"\$\{?(SLURM_[A-Z_]+)", job_array.wrapper_text(
        "arr_x_0", Path("/a"), Path("/a/manifest.tsv"), job_array.ArrayGroup((), [], [], True), "n", "0-1")))
    # the site's launch, scratch and code lines are part of the rendered text above
    assert reads - set(compat.MAPPED) <= {"SLURM_BITSTR_LEN"}, reads - set(compat.MAPPED)


# ------------------------------------------------------------------ (5) submit through the fake PBS
def _pbs_site(tmp, variant="openpbs", extra=""):
    fake = FakePbs(tmp / "fp", variant)
    stub = tmp / "sbatch-log"
    sb = tmp / "sb"
    sb.mkdir()
    (sb / "sbatch").write_text(f"#!/bin/bash\necho \"$@\" >> {stub}\nexit 1\n")     # never called
    (sb / "sbatch").chmod(0o755)
    env = _env(tmp, fake, site_text=extra)
    env["PATH"] = f"{env['PATH']}:{sb}"
    return fake, env, stub


@pytest.mark.parametrize("variant", VARIANTS)
def test_mace_submit_deck_through_qsub(tmp_path, variant):
    fake, env, sbatch_log = _pbs_site(tmp_path, variant)
    d = tmp_path / "d"
    _deck(d)
    r = _mace(d, env, "submit", "m.d12")
    assert r.returncode == 0, r.stdout + r.stderr
    qsubs = fake.calls("qsub")
    assert [c["argv"] for c in qsubs] == [["qsub", "m.sh"]] and qsubs[0]["cwd"] == str(d)
    assert "#PBS -N m" in qsubs[0]["script"] and "(job 1234)" in r.stdout
    assert not sbatch_log.exists()


def test_budget_sbatch_and_refusals(tmp_path, monkeypatch):
    from mace.submission import crystal
    fake, env, _ = _pbs_site(tmp_path)
    for k in list(os.environ):
        if k.startswith(("SLURM_", "PBS_")):
            monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    d = tmp_path / "w"
    d.mkdir()
    monkeypatch.chdir(d)
    (d / "x.sh").write_text("#!/bin/bash --login\n#PBS -N x\n#PBS -j oe\necho hi\n")
    out = crystal._budget_sbatch(["sbatch", "x.sh"])
    assert out.submitted and out.job_id == "1234"
    assert [c["argv"] for c in fake.calls("qsub")] == [["qsub", "x.sh"]] and fake.calls("qsub")[0]["cwd"] == str(d)
    fake.update(fail={"qsub": "qsub: Unknown queue"})
    out = crystal._budget_sbatch(["sbatch", "x.sh"])
    assert not out.submitted and out.message == "qsub: Unknown queue"
    fake.update(fail={})
    n = len(fake.calls("qsub"))
    (d / "s.sh").write_text("#!/bin/bash --login\n#SBATCH -J s\n#SBATCH --ntasks=4\necho hi\n")
    out = crystal._budget_sbatch(["sbatch", "s.sh"])
    assert not out.submitted and "s.sh was written for SLURM" in out.message and "--overwrite-sh" in out.message
    (d / "mix.sh").write_text("#!/bin/bash --login\n#PBS -N mix\n#SBATCH --exclude=node1\necho hi\n")
    out = crystal._budget_sbatch(["sbatch", "mix.sh"])
    assert not out.submitted and "#SBATCH --exclude=node1" in out.message
    assert len(fake.calls("qsub")) == n                                  # nothing was sent


def test_mace_submit_qe_input_through_qsub(tmp_path):
    from test_submit_code_inputs import golden_pwi
    fake, env, sbatch_log = _pbs_site(tmp_path)
    env["MACE_QE_PSEUDO_ROOT"] = os.environ["MACE_QE_PSEUDO_ROOT"]
    inp = golden_pwi(tmp_path / "w")
    r = _mace(inp.parent, env, "submit", "job.pwi")
    assert r.returncode == 0, r.stdout + r.stderr
    qsubs = fake.calls("qsub")
    assert len(qsubs) == 1 and "#PBS -l select=" in qsubs[0]["script"] and "#SBATCH" not in qsubs[0]["script"]
    assert not sbatch_log.exists()


# ------------------------------------------------------------------ (6) arrays
@pytest.mark.parametrize("variant", VARIANTS)
def test_submit_array_held_recorded_released(tmp_path, variant):
    fake, env, _ = _pbs_site(tmp_path, variant)
    d = tmp_path / "d"
    for n in ("1_a", "2_b", "3_c"):
        _deck(d, n)
    r = _mace(d, env, "submit", "--array", "--max-running", "2", str(d))
    assert r.returncode == 0, r.stdout + r.stderr
    qsub = fake.calls("qsub")
    assert len(qsub) == 1 and qsub[0]["argv"][:2] == ["qsub", "-h"] and qsub[0]["argv"][2].endswith(".pbs")
    flag = "-J" if variant == "openpbs" else "-t"
    assert f"#PBS {flag} 0-2%2" in qsub[0]["script"]                  # three tasks 0..2, at most 2 at once
    assert [c["argv"] for c in fake.calls("qrls")] == [["qrls", "1234[]"]]
    arrays = list((d / ".mace_arrays").glob("*/submitted.json"))
    data = json.loads(arrays[0].read_text())
    assert data["array_job_id"] == "1234" and data["released"] is True
    # a task of it runs: the member script inside the wrapper, its log as SLURM names it, mpirun's -n
    wrapper = Path(data["wrapper"]).with_suffix(".pbs")
    adir = wrapper.parent
    (d / "1_a.d12").write_text(DECK)
    idx = {"PBS_ARRAY_INDEX": "1", "PBS_ARRAY_ID": "1234[].srv"} if variant == "openpbs" else {"PBS_ARRAYID": "1"}
    jenv = _job_env(tmp_path, PBS_JOBID="1234[1].srv", PBS_O_WORKDIR=str(adir), PBS_JOBNAME="mace_arr", **idx)
    subprocess.run(["bash", str(wrapper)], cwd=tmp_path / "home", env=jenv, capture_output=True, text=True,
                   timeout=60)
    got = _stub(d, "2_b")
    assert got.get("ARGS", "").startswith("-n 32 ") and got["DIR"] == str(d) and got["JOBID"] == "1234_1", got
    log = adir / "logs" / f"{adir.name}-1234_1.o"
    assert log.is_file() and (d / "2_b-1234_1.o").resolve() == log.resolve()


def test_abort_held_array_and_route_through_job_array(tmp_path, monkeypatch):
    from mace.submission import job_array
    from mace.submission.scheduler import pbs
    fake, env, _ = _pbs_site(tmp_path)
    for k in list(os.environ):
        if k.startswith(("SLURM_", "PBS_")):
            monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(pbs, "_ARRAYS", set())
    d = tmp_path / "d"
    members = [job_array.ArrayMember(str(d), n, str(d / f"{n}.sh")) for n in ("a", "b")]
    d.mkdir()
    for m in members:
        Path(m.script).write_text("#!/bin/bash --login\n#PBS -N x\n#PBS -l select=1:ncpus=4:mpiprocs=4\necho\n")
    prepared = job_array.prepare_arrays([job_array.ArrayGroup((), members, [], False)], d, "t")
    out = _sched().get("pbs").submit(["sbatch", "--hold", prepared[0].wrapper.name], str(prepared[0].array_dir))
    assert out.submitted and out.job_id == "1234"
    assert job_array.abort_held_arrays(["1234"]) == ["1234"]
    assert [c["argv"] for c in fake.calls("qdel")] == [["qdel", "1234[]"]]


def test_array_of_slurm_scripts_or_mixed_requests_is_refused(tmp_path):
    from mace.submission import job_array
    from mace.submission.scheduler import pbs
    d = tmp_path / "d"
    d.mkdir()
    members = [job_array.ArrayMember(str(d), n, str(d / f"{n}.sh")) for n in ("a", "b")]
    Path(members[0].script).write_text("#!/bin/bash\n#PBS -l select=1:ncpus=4:mpiprocs=4\necho\n")
    Path(members[1].script).write_text("#!/bin/bash\n#PBS -l select=1:ncpus=8:mpiprocs=8\necho\n")
    p = job_array.prepare_arrays([job_array.ArrayGroup((), members, [], False)], d, "t")[0]
    with pytest.raises(ValueError, match="different resources"):
        pbs.array_text(p.wrapper.read_text(), "openpbs")
    q = job_array.prepare_arrays([job_array.ArrayGroup((), members, ["#SBATCH --ntasks=4"], False)], d, "u")[0]
    with pytest.raises(ValueError, match="its tasks are SLURM scripts"):
        pbs.array_text(q.wrapper.read_text(), "torque")


# ------------------------------------------------------------------ (7) parsers and ids
def test_openpbs_rows_and_records():
    from mace.cluster import reader
    from mace.submission.scheduler import pbs
    jobs = pbs.parse_qstat((DATA / "openpbs_qstat_f.json").read_text())
    rows = {r["id"]: r for r in pbs.rows(jobs, "mace")}
    assert all(set(r) == {n for n, _ in reader.SQUEUE_FIELDS} for r in rows.values())
    # 5 is another user's; the array 1[] gives its subjobs, as squeue -r
    assert sorted(rows) == ["0", "1_0", "1_1", "2", "3", "4"]
    assert (rows["2"]["state"], rows["2"]["reason"]) == (
        "PENDING", "Not Running: Insufficient amount of resource: ncpus (R: 32 A: 8 T: 32)")
    assert (rows["0"]["state"], rows["0"]["nodelist"], rows["0"]["elapsed"]) == ("RUNNING", "compute", "00:00:00")
    assert (rows["3"]["state"], rows["3"]["reason"]) == ("PENDING", "JobHeldUser")      # Hold_Types u
    assert (rows["4"]["state"], rows["4"]["reason"]) == ("PENDING", "JobHeldAdmin")     # Hold_Types o
    assert (rows["1_0"]["array_job"], rows["1_0"]["array_task"], rows["1_0"]["state"]) == ("1", "0", "RUNNING")
    assert rows["2"]["workdir"] == "/shared/job/calc/a" and rows["2"]["account"] == "proj"
    fin = pbs.records(pbs.parse_qstat((DATA / "openpbs_qstat_xf.json").read_text()), "mace")
    assert all(set(r) == set(reader.SACCT_FIELDS) for r in fin.values())
    # 5[] is a finished array (its subjobs F); 6[] still runs: its subjob 0 has ended (X), subjob 1 runs
    assert {k: v["State"] for k, v in fin.items()} == {
        "0": "COMPLETED", "1": "FAILED", "2": "TIMEOUT", "3": "OUT_OF_MEMORY", "4": "UNKNOWN",
        "5_0": "COMPLETED", "5_1": "COMPLETED", "6_0": "COMPLETED", "6_1": "RUNNING"}
    # End: mtime, "the time that the job was last modified, changed state" (pbs_job_attributes(7B))
    assert fin["0"]["End"] == "2026-11-16T15:55:16" and fin["0"]["Elapsed"] == "00:00:03"


def test_torque_rows_and_records():
    from mace.submission.scheduler import pbs
    jobs = pbs.parse_qstat((DATA / "torque_qstat_f.txt").read_text())
    assert jobs[0]["Variable_List.PBS_O_WORKDIR"] == "/opt/moab"               # Example 3-15, folded lines
    assert jobs[1]["Variable_List.PBS_O_PATH"].startswith("/usr/local/perltests/bin:/home/test/bin:/usr/local/sbin:")
    rows = {r["id"]: r for r in pbs.rows(jobs, "tester")}
    assert sorted(rows) == ["189_0", "189_299", "301", "302"]
    assert (rows["301"]["state"], rows["301"]["cpus"], rows["301"]["nodelist"]) == ("RUNNING", "32", "node01")
    assert (rows["302"]["state"], rows["302"]["reason"]) == ("PENDING", "JobHeldUser")
    assert rows["189_299"]["name"] == "STDIN[299]" and rows["189_299"]["array_job"] == "189"
    rec = pbs.records(jobs, ids=["179", "180"])
    # Examples 3-15 (exit_status = -1, JOB_EXEC_FAIL1) and 3-17 (exit_status = 11): both failed
    assert rec["179"]["State"] == "FAILED" and rec["180"]["State"] == "FAILED" and rec["180"]["ExitCode"] == "11:0"
    assert rec["180"]["Start"] == "2008-04-30T11:29:37" and rec["180"]["End"] == "2008-04-30T11:29:37"
    assert pbs.state_of({"job_state": "C", "exit_status": "-11"}) == ("TIMEOUT", "")      # JOB_EXEC_OVERLIMIT_WT
    assert pbs.state_of({"job_state": "C", "exit_status": "-10"}) == ("OUT_OF_MEMORY", "")


def test_ids_and_argv():
    from mace.submission.scheduler import pbs
    b = _sched().get("pbs")
    for text in ("1234", "1234.srv", "1234[].srv", "1234[5].srv"):
        assert b.valid_job_id(text)
    assert not b.valid_job_id("1234_5") and not b.valid_job_id("abc")
    assert b.parse_job_id("1234.srv\n") == "1234" and b.parse_job_id("77[].srv.example.org\n") == "77"
    assert "77" in pbs._ARRAYS and b.release_argv(["77"]) == ["qrls", "77[]"]
    assert b.cancel_argv(["1234_5", "1234"]) == ["qdel", "1234[5]", "1234"]
    assert b.own_jobs_argv("tester", "%i")[1:] == [str(Path(pbs.__file__).resolve()), "own", "auto", "tester"]
    assert pbs.qstat_argv("openpbs", True, ["1234_5"]) == ["qstat", "-f", "-F", "json", "-t", "-x", "1234[5]"]
    assert pbs.qstat_argv("torque", False) == ["qstat", "-f", "-1", "-t"]


@pytest.mark.parametrize("variant", VARIANTS)
def test_commands_through_the_fake(tmp_path, variant):
    """The backend's read members run this module as a command against the fake's qstat."""
    from mace.submission.scheduler import pbs
    fake = FakePbs(tmp_path / "fp", variant)
    env = _env(tmp_path, fake, site_text=f'[scheduler]\npbs_variant = "{variant}"\n')
    b = _sched().get("pbs")
    fake.set_job(500, Job_Name="a", Job_Owner="tester@h", job_state="R", Variable_List={"PBS_O_WORKDIR": "/w"})
    fake.set_job(501, Job_Name="b", Job_Owner="other@h", job_state="Q")
    fake.set_job(502, Job_Name="c", Job_Owner="tester@h", job_state="F" if variant == "openpbs" else "C",
                 Exit_status=0, mtime="Fri Nov 11 20:30:00 2016")

    def run(argv):
        r = subprocess.run(argv, env=env, cwd=tmp_path, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        return r.stdout
    assert [r["id"] for r in b.parse_own_jobs(run(b.own_jobs_argv("tester", "%i")))] == ["500"]
    acct = b.parse_accounting(run(b.accounting_argv("tester", [], ())))
    assert list(acct) == ["502"] and acct["502"]["State"] == "COMPLETED"
    assert run(b.state_argv("502")).split() == ["COMPLETED", "2016-11-11T20:30:00"]
    assert run(b.state_argv("999")) == ""                              # "Unknown Job Id": unknown, no error
    assert pbs.records(pbs.parse_qstat(run(pbs.qstat_argv(variant, True))), ids=["500"], exact=True)["500"][
        "State"] == "RUNNING"


# ------------------------------------------------------------------ (8) detection (mace site check)
def _check(tmp, env):
    # --no-sbatch keeps the job script's folder by design (site_check.py, `keep`): in tmp, never the system temp
    (tmp / "systmp").mkdir(exist_ok=True)
    r = _mace(tmp, dict(env, TMPDIR=str(tmp / "systmp")), "site", "check", "--json", "--no-sbatch")
    rep = json.loads(r.stdout)
    assert rep["kept"] is None or Path(rep["kept"]).parent == tmp / "systmp", rep["kept"]
    return {i["item"]: i for i in rep["items"]}, r


def test_site_check_leaves_nothing_in_the_system_temp(tmp_path):
    """F456-106: the checks above left a mace-site-check-* folder in the system temp each (7 per run of this
    file; /tmp is RAM on the workstation)."""
    before = set(Path(tempfile.gettempdir()).glob("mace-site-check-*"))
    items, r = _check(tmp_path, _env(tmp_path, FakePbs(tmp_path / "fp")))
    assert items["Job script"]["status"] == "ok", items["Job script"]
    assert set(Path(tempfile.gettempdir()).glob("mace-site-check-*")) - before == set()
    assert len(list((tmp_path / "systmp").glob("mace-site-check-*"))) == 1        # kept, in the test's own folder


@pytest.mark.parametrize("variant, label", [("openpbs", "PBS Pro / OpenPBS"), ("torque", "Torque")])
def test_site_check_names_the_variant(tmp_path, variant, label):
    from mace.submission import site_check
    fake = FakePbs(tmp_path / "fp", variant)
    items, r = _check(tmp_path, _env(tmp_path, fake))
    # the scheduler item carries the backend's label on a PBS site (base: "SLURM"); SLURM sites keep "SLURM"
    it = items["PBS"]
    assert it["status"] == "ok" and label in it["detail"] and 'backend = "auto" submits with PBS' in it["detail"], it
    # the account item says which line MACE writes (none here); the others are SLURM's checks
    assert (items["Account"]["status"], items["Account"]["detail"]) == (
        "ok", "no account line: the site's default applies")
    for name in ("Partition", "QOS/constraint", "Resources"):
        assert (items[name]["status"], items[name]["detail"]) in (("skip", site_check.PBS_SKIP), ("ok", "none set"))
    assert list(items)[:3] == ["Settings", "PBS", "Account"]


def test_site_check_other_cases(tmp_path):
    from mace.submission import site_check
    # SLURM and PBS: SLURM, as today
    slurm = FakeSlurm(tmp_path / "fs")
    fake = FakePbs(tmp_path / "fp")
    env = _env(tmp_path, fake)
    env["PATH"] = f"{slurm.bindir}:{env['PATH']}"
    env.update({k: v for k, v in slurm.env.items() if k.startswith("FAKE_SLURM")})
    items, _ = _check(tmp_path, env)
    assert items["SLURM"]["detail"].startswith("sbatch, squeue and scontrol found")
    # neither, and no usable local queue (a folder below os.devnull, the suite's default)
    items, _ = _check(tmp_path, _env(tmp_path, MACE_LOCAL_QUEUE_DIR=os.path.join(os.devnull, "mace-local-queue")))
    assert items["SLURM"]["status"] == "fail" and site_check.NO_SLURM in items["SLURM"]["detail"]
    # neither, with a usable local queue folder: auto takes MACE's local queue
    items, _ = _check(tmp_path, _env(tmp_path, MACE_LOCAL_QUEUE_DIR=str(tmp_path / "local-queue")))
    assert items["SLURM"]["status"] == "ok" and "MACE's local queue runs jobs on this machine" in \
        items["SLURM"]["detail"], items["SLURM"]
    # an answer MACE cannot read: the pbs_variant hint
    fake.update(version="qstat 99 (some other build)")
    items, _ = _check(tmp_path, _env(tmp_path, fake))
    assert items["PBS"]["status"] == "fail" and "mace site set scheduler.pbs_variant" in items["PBS"]["fix"]
    items, _ = _check(tmp_path, _env(tmp_path, fake, site_text='[scheduler]\npbs_variant = "torque"\n'))
    assert items["PBS"]["status"] == "ok" and "Torque ([scheduler] pbs_variant" in items["PBS"]["detail"]


# ------------------------------------------------------------------ (9) SLURM unchanged
def test_slurm_rendering_has_no_pbs_lines():
    for template in TEMPLATES:
        text, changes, _ = _render(template, "openpbs", SITES["account_partition"], backend="slurm")
        assert "#PBS" not in text and compat.HEADER not in text and not any("scheduler pbs" in c for c in changes)
    assert _sched().render_backend(_site('[scheduler]\nbackend = "slurm"\n')).name == "slurm"


# ------------------------------------------------------------------ (10) routes on a fake-PBS site
def _inproc(tmp, monkeypatch, variant="openpbs"):
    from mace.gui import childenv
    fake, env, _ = _pbs_site(tmp, variant)
    for k in list(os.environ):
        if k.startswith(("SLURM_", "PBS_", "FAKE_SLURM")):
            monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(childenv, "LOGIN_ENV", None, raising=False)
    return fake


def test_manager_reroute_reaches_qsub(tmp_path, monkeypatch):
    from mace.queue import manager
    fake = _inproc(tmp_path, monkeypatch)
    w = tmp_path / "w"
    w.mkdir()
    (w / "x.sh").write_text("#!/bin/bash --login\n#PBS -N x\necho\n")
    out = manager.scheduler_submit(["sbatch", "x.sh"], w)
    assert out.submitted and out.job_id == "1234" and fake.calls("qsub")[0]["cwd"] == str(w)
    rows = manager.EnhancedCrystalQueueManager._own_jobs_other(_sched().get("pbs"))
    assert [(r["id"], r["state"]) for r in rows] == [("1234", "PENDING")]


def test_gui_jobs_panel_on_pbs(tmp_path, monkeypatch):
    from mace.gui import jobs
    fake = _inproc(tmp_path, monkeypatch)
    root = tmp_path / "root"
    root.mkdir()
    w = str(root.resolve())
    fake.set_job(700, Job_Name="held", Job_Owner="tester@h", job_state="H", Hold_Types="u",
                 Variable_List={"PBS_O_WORKDIR": w})
    fake.set_job(701, Job_Name="run", Job_Owner="tester@h", job_state="R", Variable_List={"PBS_O_WORKDIR": w})
    fake.set_job(702, Job_Name="done", Job_Owner="tester@h", job_state="F", Exit_status=0,
                 mtime=__import__("time").strftime("%a %b %d %H:%M:%S %Y"), Variable_List={"PBS_O_WORKDIR": w})
    (root / "run-701.o").write_text("log\n")
    own = jobs.OwnJobs()
    assert own.available() is True
    rows, _ = own.get(fresh="force")
    assert {r["id"]: r["state"] for r in rows} == {"700": "PENDING", "701": "RUNNING"}
    desc = {r["id"]: r for r in jobs.describe(root, rows, "folder", [])}
    assert desc["700"]["held"] == "user" and desc["701"]["log_rel"] == "run-701.o"
    rel = jobs.release(root, ["700"])
    assert rel["released"] == ["700"] and rel["argv"] == ["qrls", "700"], rel
    assert fake.jobs()["700"]["job_state"] == "Q"
    can = jobs.cancel(root, ["701"])
    assert can["canceled"] == ["701"] and can["argv"] == ["qdel", "701"], can
    fin = {r["id"]: r["state"] for r in jobs.recent_finished(root)}
    assert fin["702"] == "COMPLETED" and fin["701"] == "FAILED"         # qdel's exit status 271 (the fake)
    assert jobs.sacct_state("702") == "COMPLETED"


def test_monitor_and_workflow_hints_on_pbs(tmp_path, monkeypatch):
    from mace.queue import monitor
    from mace.submission.scheduler import queue_hint
    fake = _inproc(tmp_path, monkeypatch)
    fake.set_job(800, Job_Name="a", Job_Owner="tester@h", job_state="R")
    fake.set_job(801, Job_Name="mace-drain", Job_Owner="tester@h", job_state="H", Hold_Types="u")

    class _Db:
        def get_database_stats(self):
            return {}
    stub = type("M", (), {"db": _Db()})()
    q = monitor.MaterialMonitor._check_queue_status(stub)
    assert q["total_jobs"] == 2 and q["by_status"] == {"RUNNING": 1, "PENDING": 1} and q["sentinel"] == "801", q
    assert monitor.MaterialMonitor.get_quick_stats(stub)["queue_jobs"] == 2
    assert queue_hint() == "qstat -u $USER"


# ------------------------------------------------------------------ (11) the plan's two constraint keys
def test_replay_refuses_both_constraint_keys():
    s = site.Site()
    with pytest.raises(site.SiteConfigError, match="are both set, and SLURM takes one --constraint per job"):
        site._replay_site_keys(s, {"slurm_constraint": "epyc", "node_features": "amd20"})


# ------------------------------------------------------------------ (12) the SLURM tools MACE keeps
@pytest.mark.parametrize("args", [("cluster",), ("cluster", "fit")])
def test_slurm_only_views_give_a_reason_on_pbs(tmp_path, args):
    fake = FakePbs(tmp_path / "fp")
    r = _mace(tmp_path, _env(tmp_path, fake), *args)
    out = r.stdout + r.stderr
    assert "Traceback" not in out and out.strip(), out


def test_slurm_reads_and_the_cancel_on_pbs(tmp_path, monkeypatch):
    """The SLURM-only reads MACE keeps (array checks, walltime left, task states) answer "unknown" on a PBS machine,
    and the queue manager's cancel goes to qdel (its scancel_refusal check first)."""
    from mace.queue import manager, slurm_ids
    fake = _inproc(tmp_path, monkeypatch)
    fake.set_job(900, Job_Name="a", Job_Owner="tester@h", job_state="R")
    assert slurm_ids.remaining_walltime_seconds(dict(os.environ, SLURM_JOB_ID="900")) is None
    assert slurm_ids.slurm_says_array("900") is None
    assert slurm_ids.queue_states_of_array("900") is None
    assert slurm_ids.accounting_state_of_task("900_1") is None
    r = manager.EnhancedCrystalQueueManager._cancel_through_scheduler("900", None, [str(tmp_path)])
    assert r.returncode == 0 and [c["argv"] for c in fake.calls("qdel")] == [["qdel", "900"]]


def test_status_views_list_pbs_jobs(tmp_path):
    """A job MACE tracks here (a materials.db row with its id) is listed by mace status with the state PBS gives
    it: every backend lists the tracked rows, and a folder without a database has nothing to list. mace workflow
    --status without an id lists the workflows planned here (docs/cli.md, "mace workflow"), none here, and names
    mace status for the jobs."""
    from mace.database.materials import MaterialDatabase
    fake = FakePbs(tmp_path / "fp")
    fake.set_job(950, Job_Name="a", Job_Owner="tester@h", job_state="R")
    db = MaterialDatabase(str(tmp_path / "materials.db"))
    cid = db.create_calculation("mat1", "SP", input_file=str(tmp_path / "mat1_sp.d12"), work_dir=str(tmp_path))
    db.update_calculation_status(cid, "submitted", slurm_job_id="950")
    r = _mace(tmp_path, _env(tmp_path, fake), "status")
    assert r.returncode == 0 and re.search(r"\b950\b.*\bRUNNING\b", r.stdout), r.stdout[-3000:] + r.stderr[-2000:]
    r = _mace(tmp_path, _env(tmp_path, fake), "workflow", "--status")
    assert r.returncode == 0 and "All your jobs and their ETA: mace status" in r.stdout, r.stdout[-3000:]
