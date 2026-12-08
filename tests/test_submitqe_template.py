"""The Quantum ESPRESSO job script: submitqe.sh on the shared prelude.sh (contracts/QE.md Q14, Q15; CODES §14
K1-K5; PQ-E).

The 13 blocks in order on the built-in site and on a fixture site; the module order around the launch; the
prelude blocks as twins of CRYSTAL's template lines; both watchdog-stop lines; the K3 grep; the per-code
site tables ([resources.qe.<TYPE>] reaches #SBATCH, CRYSTAL's rendered scripts unchanged by a QE table);
``choose_pools`` and ``generation_env``; ``local_run.add_scratch`` on a QE script; a default site file
imports no QE module (F8c).
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

from mace import codes
from mace.submission import generator_run, local_run, site

SUB = REPO_ROOT / "mace" / "submission"
QE_TEMPLATE = SUB / "submitqe.sh"
PRELUDE = SUB / "prelude.sh"
CRYSTAL_TEMPLATE = SUB / "submitcrystal23.sh"
GOLDEN_SIDECAR = REPO_ROOT / "tests" / "data" / "qe" / "golden_inputs" / "diamond_sp" / "job.mace.json"

# the fixture site of QE.md Q14 "Golden assertions": no purge, a Python module list, srun
FIXTURE_SITE = """\
[modules]
purge = false
python = ["Python/3.12.3-GCCcore-13.3.0", "SciPy-bundle/2024.05-gfbf-2024a"]
[mpi]
launcher = "srun"
srun_mpi = "pmix"
"""
RESOURCES_SITE = """\
[resources]
mem_per_cpu = "3G"
[resources.OPT]
walltime = "4-00:00:00"
[resources.qe]
mem_per_cpu = "5G"
[resources.qe.OPT]
walltime = "2-00:00:00"
mem_per_cpu = "6G"
"""
BASE_SITE = """\
[slurm]
account = "chem_lab"
partition = "short"
[resources]
ntasks = 48
"""
QE_TABLES = """\
[qe]
threads = 2
pw = "pw.x"
[modules]
qe = ["QuantumESPRESSO/7.3.1-foss-2023a"]
[resources.qe]
ntasks = 64
"""


@pytest.fixture
def qe_registered():
    """``qe`` in the registry for this test (PQ-H1a registers it from W16 on; then nothing is added)."""
    try:
        codes.entry("qe")
        added = False
    except codes.UnknownCode:
        codes.register(codes.CodeEntry("qe", "mace.codes.qe.backend:QEBackend", "QE"))
        added = True
    yield
    if added:
        codes._unregister("qe")


def _env(tmp_path, site_text=None):
    env = {"MACE_HOME": str(REPO_ROOT), "HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}
    if site_text is None:
        env["MACE_SITE_CONFIG"] = "none"
    else:
        p = tmp_path / "site.toml"
        p.write_text(site_text)
        env["MACE_SITE_CONFIG"] = str(p)
    return env


def render(tmp_path, site_text=None, calc_type="SP", gen_env=None, job="job"):
    """(generator text, job script text) of a QE job on the site ``site_text`` (None: built-in)."""
    env = _env(tmp_path, site_text)
    conf = site.load(env)
    text = site.expand_prelude(QE_TEMPLATE.read_text(), generator=QE_TEMPLATE, env=env)
    text, _, notes = site.customize_generator_text(text, "scf", conf, None, calc_type=calc_type, code="qe")
    assert notes == []
    work = tmp_path / f"gen-{calc_type}-{abs(hash(site_text)) % 10 ** 6}"
    work.mkdir()
    gen = work / "gen.sh"
    gen.write_text(text)
    r = generator_run.run_script_generator(gen, job, work, env={**env, **(gen_env or {})})
    assert r.returncode == 0, r.stderr
    return text, (work / f"{job}.sh").read_text()


def bash_n(text, tmp_path, name):
    p = tmp_path / name
    p.write_text(text)
    r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def index_of(lines, pred, what):
    hits = [i for i, l in enumerate(lines) if pred(l)]
    assert hits, f"no {what} line"
    return hits[0]


# the first line of each of the 13 blocks of QE.md Q14 in the rendered job script
BLOCK_STARTS = (
    ("1 header", lambda l: l == "#SBATCH -J job"),
    ("2 JOB/DIR", lambda l: l == "export scratch=$SCRATCH/qe"),
    ("3 modules", lambda l: l.startswith("module load QuantumESPRESSO/")),
    ("4 install pin", lambda l: l.startswith("# MACE INSTALL. bash --login")),
    ("5 scratch guard", lambda l: l.startswith("# SCRATCH GUARD.")),
    ("6 run directory", lambda l: l.startswith('MACE_RUN="$scratch/$JOB/run-')),
    ("7 watchdog", lambda l: l.startswith("# WATCHDOG.")),
    ("8 launch", lambda l: "pw.x -nk" in l),
    ("9 copy-back", lambda l: l.startswith('  pkill -P "$MACE_WATCHDOG"')),
    ("10 local run", lambda l: l.startswith("# LOCAL RUN.")),
    ("11 callback modules", lambda l: l.startswith("# CALLBACK MODULES.")),
    ("12 callback", lambda l: l.startswith("# First check if MACE_HOME")),
    ("13 marker", lambda l: l.startswith("# MACE-generated; cksum")),
)


@pytest.mark.parametrize("site_text", [None, FIXTURE_SITE], ids=["builtin", "fixture"])
def test_the_13_blocks_in_order_and_the_modules_around_the_launch(tmp_path, qe_registered, site_text):
    gen, job = render(tmp_path, site_text)
    bash_n(gen, tmp_path, "gen.sh")
    bash_n(job, tmp_path, "job.sh")
    lines = job.split("\n")
    at = [index_of(lines, pred, name) for name, pred in BLOCK_STARTS]
    assert at == sorted(at) and len(set(at)) == 13, list(zip([n for n, _ in BLOCK_STARTS], at))
    launch = at[7]
    qe_loads = [i for i, l in enumerate(lines) if l.startswith("module load QuantumESPRESSO")]
    assert len(qe_loads) == 1 and qe_loads[0] < launch
    assert not any(l.startswith("module load Python") for l in lines[:launch])
    purge = "module purge" if site_text is None else site.PURGE_COMMENT
    python = list(site.DEFAULTS["python"]) if site_text is None else \
        ["Python/3.12.3-GCCcore-13.3.0", "SciPy-bundle/2024.05-gfbf-2024a"]
    after = lines[launch:]
    p = index_of(after, lambda l: l == purge, "purge")
    loads = [after.index(f"module load {m}") for m in python]
    q = index_of(after, lambda l: 'python "$QUEUE_MANAGER"' in l, "callback")
    assert p < min(loads) and max(loads) < q
    if site_text is not None:     # [mpi] launcher = "srun": mpirun only under mace run
        assert any(l.startswith("  srun --mpi=pmix pw.x -nk") for l in lines)


def test_prelude_blocks_are_twins_of_the_crystal_template_lines():
    """Blocks 4, 10, 12, 13 equal submitcrystal23.sh:50-79, :485-492, :494-563 (the last line without the
    generator's ``' >> $1.sh``), :564-570; block 5 equals :81-134 after @OUT@ -> .out and @NOT_RUNNING@ ->
    the sentence of :132 (QE.md Q14; ranges re-measured after the SciPy-bundle line and the callback
    pre-check, each pinned by its first line)."""
    crys = CRYSTAL_TEMPLATE.read_text().split("\n")
    rng = lambda a, b: crys[a - 1:b]
    assert crys[49].startswith("# MACE INSTALL PIN") and crys[80].startswith("# SCRATCH GUARD.")
    assert crys[484].startswith("# LOCAL RUN.") and crys[493].startswith("# CALLBACK PRE-CHECK.")
    assert crys[563].startswith("# MACE MARKER") and crys[562] == "fi' >> $1.sh"
    blocks = site.prelude_blocks(PRELUDE.read_text())
    assert blocks["INSTALL_PIN"] == rng(50, 79)
    assert blocks["LOCAL_RUN"] == rng(485, 492)
    assert blocks["CALLBACK"] == rng(494, 562) + ["fi"]
    assert blocks["MARKER"] == rng(564, 570)
    sentence = "Not running CRYSTAL: it would read an empty INPUT."
    assert sentence in crys[131]
    guard = [l.replace("@OUT@", ".out").replace("@NOT_RUNNING@", sentence) for l in blocks["SCRATCH_GUARD"]]
    assert guard == rng(81, 134)
    # the guard carries the first --scratch anchor; the QE template the second (P5-D)
    assert local_run.SCRATCH_ANCHORS[0] in blocks["SCRATCH_GUARD"]
    assert QE_TEMPLATE.read_text().split("\n").count(local_run.SCRATCH_ANCHORS[1]) == 1
    assert site.prelude_blocks(PRELUDE.read_text())["CALLBACK_MODULES"][-3:] == \
        [f"module load {m}" for m in site.DEFAULTS["python"]]


def test_watchdog_stop_lines_and_no_pkill_f(tmp_path, qe_registered):
    _, job = render(tmp_path)
    lines = job.split("\n")
    stop = index_of(lines, lambda l: 'pkill -P "$MACE_WATCHDOG"' in l, "pkill -P")
    assert lines[stop].index('pkill -P "$MACE_WATCHDOG"') < lines[stop].index('kill "$MACE_WATCHDOG"')
    for text in (job, QE_TEMPLATE.read_text(), PRELUDE.read_text()):
        assert "pkill -f" not in text


def test_k3_reads_only_the_mapped_slurm_variables(tmp_path, qe_registered):
    """K3 (CODES §14): only $SLURM_SUBMIT_DIR, $SLURM_JOB_ID, $SLURM_NTASKS (and $SLURM_CPUS_PER_TASK in the
    srun form) of the mapped list, MACE_LOCAL_RUN; no $PBS_ read and no MACE_LOCAL_TIMEOUT (QE.md Q14 block 7)."""
    mapped = {"SUBMIT_DIR", "JOB_ID", "NTASKS", "CPUS_PER_TASK"}
    texts = [render(tmp_path, s)[1] for s in (None, FIXTURE_SITE)] + [QE_TEMPLATE.read_text(), PRELUDE.read_text()]
    for text in texts:
        assert set(re.findall(r"\$\{?SLURM_([A-Z_]+)", text)) <= mapped
        assert "$PBS_" not in text and "${PBS_" not in text
        assert "MACE_LOCAL_TIMEOUT" not in text
        assert set(re.findall(r"\$\{?(MACE_LOCAL_[A-Z_]+)", text)) <= {"MACE_LOCAL_RUN"}


def test_resources_qe_tables_reach_the_sbatch_lines(tmp_path, qe_registered):
    """Precedence [resources.qe.<KIND>] > [resources.qe] > [resources.<KIND>] > [resources] > built-ins
    (QE.md Q15). Built-ins (Q15 row "[resources.qe]"): ntasks 32, 4G per CPU, SP 1-00:00:00."""
    _, opt = render(tmp_path, RESOURCES_SITE, calc_type="OPT")
    assert "#SBATCH -t 2-00:00:00" in opt and "#SBATCH --mem-per-cpu=6G" in opt
    _, sp = render(tmp_path, RESOURCES_SITE, calc_type="SP")
    assert "#SBATCH -t 1-00:00:00" in sp and "#SBATCH --mem-per-cpu=5G" in sp
    _, builtin = render(tmp_path, None, calc_type="SP")
    for line in ("#SBATCH --ntasks=32", "#SBATCH -N 1", "#SBATCH --cpus-per-task=1",
                 "#SBATCH --mem-per-cpu=4G", "#SBATCH -t 1-00:00:00"):
        assert line in builtin.split("\n")
    # the watchdog at walltime - max(walltime/10, 600 s) (QE.md Q14 block 7): SP 1 day = 86400 s,
    # 86400 - 8640 = 77760; the OPT fixture's 2 days = 172800 s, 172800 - 17280 = 155520
    assert "MACE_STOP_AFTER=77760" in builtin.split("\n")
    assert "MACE_STOP_AFTER=155520" in opt.split("\n")
    _, threads = render(tmp_path, QE_TABLES, calc_type="SP")
    for line in ("#SBATCH --ntasks=64", "#SBATCH --cpus-per-task=2", "export OMP_NUM_THREADS=2",
                 "module load QuantumESPRESSO/7.3.1-foss-2023a"):
        assert line in threads.split("\n")


def test_a_bin_dir_without_a_qe_module_renders(tmp_path, qe_registered):
    """REV-W18 finding 7: [qe] bin_dir without [modules] qe (QE.md Q15; qe/runtime.py site_values: no module,
    pw.x from that folder). The site's "no module" comment lands inside submitqe.sh's single-quoted echo of
    the module block, so it must hold no apostrophe; the generator and the job script both parse."""
    text, job = render(tmp_path, '[qe]\nbin_dir = "/opt/qe/bin"\n', calc_type="SP")
    bash_n(text, tmp_path, "gen.sh")
    bash_n(job, tmp_path, "job.sh")
    lines = job.split("\n")
    assert not any(l.startswith("module load QuantumESPRESSO") for l in lines)
    assert "# MACE: no qe module (qe from [qe] bin_dir of the site settings)" in lines
    assert any('"/opt/qe/bin/pw.x"' in l and l.startswith("mpirun ") for l in lines), \
        [l for l in lines if "pw.x" in l]


def _crystal_renders(env):
    conf = site.load(env)
    out = []
    for kind, path in sorted(site.TEMPLATES.items()):
        for calc_type in (None, "OPT", "BAND"):
            text, _, _ = site.customize_generator_text(path.read_text(), kind, conf, None, calc_type=calc_type)
            out.append(text)
    return conf, out


def test_crystal_renders_unchanged_by_a_qe_table(tmp_path):
    """K1: a QE table in the site file changes no CRYSTAL line, registered or not."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, plain = _crystal_renders(_env(tmp_path / "a", BASE_SITE))
    qe_env = _env(tmp_path / "b", BASE_SITE + QE_TABLES)
    try:
        codes.entry("qe")
        added = False
    except codes.UnknownCode:
        conf1, unregistered = _crystal_renders(qe_env)
        assert unregistered == plain
        assert any("unknown keys ignored" in w and "qe" in w for w in conf1.warnings)
        codes.register(codes.CodeEntry("qe", "mace.codes.qe.backend:QEBackend", "QE"))
        added = True
    try:
        conf2, registered = _crystal_renders(qe_env)
    finally:
        if added:
            codes._unregister("qe")
    assert registered == plain
    assert not any("unknown keys" in w for w in conf2.warnings)
    assert conf2.code_values["qe"] == {"threads": 2, "pw": "pw.x"}
    assert conf2.res_raw["qe"] == {"ntasks": 64}
    assert "qe" not in site.KNOWN and "qe" not in site.KNOWN["modules"]


def test_known_keys_consults_a_registered_code_only_for_keys_known_lacks(qe_registered):
    assert site.known_keys("slurm") == site.KNOWN["slurm"]
    assert site.known_keys("qe") == {"pw", "bin_dir", "pseudo_root", "pseudo_dir", "default_pseudo_family",
                                     "threads", "pools"}
    assert "qe" in site.known_keys("modules", "qe") and "qe" in site.known_keys("resources", "qe")
    assert site.known_keys("no_such_section") == set()


@pytest.mark.parametrize("n_irr,nspin,ntasks,hybrid,expected", [
    # largest divisor nk of ntasks with ntasks/nk >= 4 and nk <= n_irr x (2 if nspin=2) (QE.md Q14 "Pools"):
    (72, 2, 32, False, 8),     # divisors of 32: 1 2 4 8 16 32; 32/nk >= 4 -> nk <= 8; 8 <= 144 -> 8
    (1, 1, 32, False, 1),      # nk <= 1
    (3, 1, 32, False, 2),      # nk <= 3: divisors 1 2 -> 2
    (3, 2, 32, False, 4),      # nk <= 6 and <= 8: divisors 1 2 4 -> 4
    (10, 1, 12, False, 3),     # 12/nk >= 4 -> nk <= 3: divisors 1 2 3 -> 3
    (5, 1, 2, False, 1),       # 2/nk >= 4 for no nk: one pool
    (72, 2, 32, True, 1),      # hybrid with stress: 1 (pw.x 7.4.1 setup.f90:728-729, QE.md Q14 "Pools")
])
def test_choose_pools(n_irr, nspin, ntasks, hybrid, expected):
    from mace.codes.qe import runtime
    assert runtime.choose_pools(n_irr, nspin, ntasks, hybrid_with_stress=hybrid) == expected


def test_generation_env_from_a_writer_sidecar():
    """diamond_sp's sidecar (PQ-B fixture): run.kmesh.n_irr 72, spin.polarized true, PBE (no hybrid); on 32
    tasks nk = 8 (the (72, 2, 32) row above)."""
    from mace.codes.qe import runtime
    sidecar = json.loads(GOLDEN_SIDECAR.read_text())
    assert sidecar["run"]["kmesh"]["n_irr"] == 72
    env = runtime.generation_env(sidecar, runtime.default_resources("scf", "SP"))
    assert env == {"MACE_QE_NK": "8", "MACE_QE_PSEUDO_RUN": "pseudo", "MACE_QE_OUTDIR": "out",
                   "MACE_QE_PREFIX": "pwscf"}
    env = runtime.generation_env(sidecar, {"ntasks": 32}, stop_after=3000, pseudo_src="/opt/upf")
    assert env["MACE_QE_STOP_AFTER"] == "3000" and env["MACE_QE_PSEUDO_SRC"] == "/opt/upf"
    hybrid = json.loads(json.dumps(sidecar))
    hybrid["run"]["method_json"] = json.dumps({"name": "HSE06", "rung": "hybrid"})
    assert runtime.generation_env(hybrid, {"ntasks": 32})["MACE_QE_NK"] == "1"
    with pytest.raises(ValueError, match="hybrid"):
        runtime.generation_env(hybrid, {"ntasks": 32}, pools=4)
    for bad in ({"pseudo_src": "relative/dir"}, {"pseudo_src": "/a b"}, {"outdir": "../x"},
                {"prefix": "a/b"}, {"stop_after": 0}, {"pools": 64}):
        with pytest.raises(ValueError):
            runtime.generation_env(sidecar, {"ntasks": 32}, **bad)


def test_generation_env_values_are_baked_into_the_script(tmp_path, qe_registered):
    _, job = render(tmp_path, gen_env={"MACE_QE_NK": "4", "MACE_QE_PSEUDO_SRC": "/opt/upf",
                                       "MACE_QE_STOP_AFTER": "3000", "MACE_QE_OUTDIR": "."})
    lines = job.split("\n")
    for line in ("MACE_NK=4", "MACE_PSEUDO_SRC=/opt/upf", "MACE_STOP_AFTER=3000", "MACE_OUTDIR=."):
        assert line in lines
    gen = site.expand_prelude(QE_TEMPLATE.read_text(), generator=QE_TEMPLATE)
    work = tmp_path / "bad"
    work.mkdir()
    (work / "gen.sh").write_text(gen)
    r = generator_run.run_script_generator(work / "gen.sh", "job", work, env={"PATH": "/usr/bin:/bin",
                                                                               "MACE_QE_NK": "0"})
    assert r.returncode != 0 and "MACE_QE_NK" in r.stderr


def test_runtime_facets(qe_registered):
    """Q15: [modules] qe QuantumESPRESSO/7.4.1-foss-2023b, [qe] pw pw.x, threads 1; CPU-only (no GPU
    device); the callback purges the QE toolchain; SP one day, OPT three days (QE_MULTICODE_SPEC §1.6)."""
    from mace.codes.qe import runtime
    b = codes.get("qe")
    rt = b.runtime(site.Site())
    assert rt.code == "qe" and tuple(rt.modules) == ("QuantumESPRESSO/7.4.1-foss-2023b",)
    assert dict(rt.binaries) == {"pw": "pw.x"} and dict(rt.env) == {"OMP_NUM_THREADS": "1"}
    assert rt.gpu_device is None and rt.purge_before_callback is True
    assert b.job_template("scf") == QE_TEMPLATE and b.scratch_subdir("scf") == "qe"
    with pytest.raises(KeyError):
        b.job_template("prop")
    sp, opt = b.default_resources("scf", "SP"), b.default_resources("scf", "OPT", "amd20")
    assert (sp.ntasks, sp.nodes, sp.cpus_per_task, sp.mem_form, sp.mem, sp.walltime) == \
        (32, 1, 1, "mem_per_cpu", "4G", "1-00:00:00")
    assert opt.walltime == "3-00:00:00" and opt.node_type == "amd20" and opt.mem == "4G"
    assert b.site_tables() == runtime.site_tables()


def test_add_scratch_on_a_qe_script(tmp_path, qe_registered):
    """P5-D's --scratch insertion works on a rendered QE script; the chosen-directory cleanup reads the .pwo
    for pw.x's normal end; the CRYSTAL templates are untouched."""
    from mace.codes.qe import runtime
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in site.TEMPLATES.values()}
    _, job = render(tmp_path)
    script = tmp_path / "job.sh"
    script.write_text(job)
    chosen = str(tmp_path / "chosen")
    local_run.add_scratch(script, chosen, out=".pwo", finished=runtime.NORMAL_END)
    text = script.read_text()
    assert local_run.carries_scratch(text, chosen)
    assert '  if grep -q "JOB DONE." "$DIR/$JOB.pwo" 2>/dev/null; then' in text.split("\n")
    assert "$DIR/$JOB.out" not in text and "EEEEEEEEEE" not in text
    bash_n(text, tmp_path, "scratch.sh")
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in site.TEMPLATES.values()} == before
    crystal = local_run.with_scratch(CRYSTAL_TEMPLATE.read_text(), chosen)
    assert '  if grep -q "EEEEEEEEEE TERMINATION" "$DIR/$JOB.out" 2>/dev/null; then' in crystal.split("\n")


F8C = """
import sys
from mace.submission import site
s = site.load()
assert not s.warnings, s.warnings
print(sorted(m for m in sys.modules if m.startswith("mace.codes.qe")))
"""


def test_a_default_site_file_imports_no_qe_module(tmp_path):
    """CRT-W16 F8c: loading and checking a site file of core and CRYSTAL keys imports no mace.codes.qe module."""
    env = _env(tmp_path, BASE_SITE + '[crystal]\nnode_features = "amd24"\n')
    env["PYTHONNOUSERSITE"] = "1"
    r = subprocess.run([sys.executable, "-c", F8C], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "[]"


def test_shell_files_are_executable_and_parse():
    for p in (QE_TEMPLATE, PRELUDE):
        assert p.stat().st_mode & 0o111
        assert subprocess.run(["bash", "-n", str(p)]).returncode == 0
