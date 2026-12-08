"""Golden item 4: the job scripts MACE writes for a deck.

`mace submit --nosubmit` (12 calculation types x 5 site setups, plus
--walltime and -i), `mace submit --array` and `mace run`'s local script
(`generate_script`). The calculation type changes a script only through a
site file's [resources.<TYPE>] tables, so the `ws_res` setup carries one table
per type. Decks are the diamond decks of the example suite. Repo-only.

Site setups: ws (workstation, no site file, no SLURM), ws_site (site.toml with
account, partition, Python module), ws_res (ws_site plus resources tables),
other (another university's cluster: fake SLURM and modules), owner (the
same, as the MSU HPCC owner).

Array task order: `mace submit --array <folder>` numbers its tasks in the
decks' sorted name order (mace/submission/crystal.py and properties.py), not
the filesystem's readdir order, so manifest.tsv and submitted.json are pinned
as written, task numbers and order included.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

from corpus_golden.run import Case, check_child

ITEM = 4
TITLE = "job scripts (calculation type x site setup x submit / array / run)"
MASKS = ("cksum", "host", "slurm_jobid", "iso_datetime")
ENV = {"MACE_FOLDER_SETTINGS": "none"}
TIMEOUT = 120
CORPUS = False

SUITE = Path("examples") / "suite" / "2-dense-3d" / "diamond"
SCF_TYPES = ("OPT", "SP", "FREQ", "ELASTIC", "EOS", "QHA", "CPHF")
PROP_TYPES = ("BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS")
TYPES = SCF_TYPES + PROP_TYPES
FIXTURES = ("ws", "ws_site", "ws_res", "other", "owner")
BLANK_I = "y\n\n\n\n\nn\n"

SITE_TOML = '[slurm]\naccount = "grp_example"\npartition = "a,b"\n[modules]\npython = ["Python/3.12-x"]\n'
OTHER_HOST = "login1.cluster.example.edu"
MSU_HOST = "dev-amd20.hpcc.msu.edu"
WS_HOST = "workstation.example.org"
PARTITIONS = ("PartitionName=short AllowAccounts=ALL MaxTime=2-00:00:00 State=UP Default=YES\n"
              "PartitionName=long AllowAccounts=ALL MaxTime=14-00:00:00 State=UP\n")
ASSOC_MGR = ("ClusterName=c Account=grp_x UserName=tester(5) Partition= Priority=0 ID=2\n"
             "    ParentAccount= Lineage=/grp_x/0-tester/ DefAssoc=Yes\n"
             "    MaxJobs=100(0) MaxJobsAccrue= MaxSubmitJobs=200(3) MaxWallPJ=\n")

# (array group, kind) -> the two decks
ARRAY_TYPES = {"scf": ("OPT", "SP"), "prop": ("BAND", "DOSS")}


def _short(t):
    return t.lower().replace("+", "")


def _src(t):
    d = SUITE / t
    stem = "diamond_" + t.lower()
    return d / (stem + (".d3" if t in PROP_TYPES else ".d12"))


def _job(t):
    return "m_" + _short(t)


def _deck_name(t):
    return _job(t) + (".d3" if t in PROP_TYPES else ".d12")


def _kind(t):
    return "prop" if t in PROP_TYPES else "scf"


def cases(ctx):
    for t in TYPES:
        if not (ctx.repo / _src(t)).is_file():
            raise FileNotFoundError("suite deck missing: %s" % _src(t))
    out = []

    def add(cid, **params):
        out.append(Case(cid, "repo", params))

    for fx in FIXTURES:
        for t in TYPES:
            add("submit@%s@%s" % (fx, t), group="submit", fixture=fx, type=t)
    for fx in ("ws_site", "other", "owner"):
        for kind, t in (("scf", "OPT"), ("prop", "BAND")):
            add("submit_walltime@%s@%s" % (fx, kind), group="submit_walltime", fixture=fx, type=t)
            add("submit_i@%s@%s" % (fx, kind), group="submit_i", fixture=fx, type=t)
    for fx in ("owner", "other"):
        for kind in ("scf", "prop"):
            add("array@%s@%s" % (fx, kind), group="array", fixture=fx, kind=kind)
    for fx in ("ws", "ws_site"):
        for t in TYPES:
            add("run_local@%s@%s" % (fx, t), group="run_local", fixture=fx, type=t)
    return out


# ---------------------------------------------------------------- fixtures

def _res_toml():
    """SITE_TOML plus [resources], [resources.properties] and one table per
    type, every value distinct so that every type's script differs."""
    lines = [SITE_TOML.rstrip("\n"),
             "[resources]", "ntasks = 48", 'mem_per_cpu = "3G"', 'walltime = "3-00:00:00"',
             "[resources.properties]", "ntasks = 24", 'mem = "40G"', 'walltime = "5:00:00"']
    for i, t in enumerate(TYPES):
        lines.append('[resources."%s"]' % t)
        lines.append("ntasks = %d" % (10 + 2 * i))
        lines.append('mem_per_cpu = "%dG"' % (1 + i) if t in SCF_TYPES else 'mem = "%dG"' % (10 + i))
        lines.append('walltime = "%d-%02d:%02d:00"' % (1 + i % 5, i, 10 + i)
                     if t in SCF_TYPES else 'walltime = "%d:%02d:00"' % (1 + i % 4, 5 + i))
    return "\n".join(lines) + "\n"


def _setup(ctx, fixture):
    """The subprocess environment of a site setup (and the fake SLURM)."""
    from fake_modules import FakeModules
    from fake_slurm import FakeSlurm
    env = dict(ctx.env)
    env["MACE_HOSTNAME"] = WS_HOST
    fake = None
    root = Path(ctx.workdir)
    if fixture in ("ws_site", "ws_res"):
        d = Path(env["XDG_CONFIG_HOME"]) / "mace"
        d.mkdir(parents=True, exist_ok=True)
        (d / "site.toml").write_text(SITE_TOML if fixture == "ws_site" else _res_toml())
    elif fixture in ("other", "owner"):
        if fixture == "owner":
            fake = FakeSlurm(root / "fs", {"assoc": ["lab_q", "open_q"], "default_account": "open_q",
                                           "partitions": PARTITIONS.replace("2-00:00:00", "7-00:00:00"),
                                           "assoc_mgr": ASSOC_MGR.replace("grp_x", "open_q")
                                                                 .replace("MaxSubmitJobs=200", "MaxSubmitJobs=1000")})
            fm = FakeModules(root / "fm", {"CRYSTAL/23-intel-2023a": {"root": True}}, python=True)
            host = MSU_HOST
        else:
            fake = FakeSlurm(root / "fs", {"assoc": ["grp_x", "grp_y"], "default_account": "grp_x",
                                           "partitions": PARTITIONS, "assoc_mgr": ASSOC_MGR})
            fm = FakeModules(root / "fm", {"CRYSTAL/23-foss-2023b": {"root": True}}, python=False)
            host = OTHER_HOST
        env["PATH"] = fake.env["PATH"]
        env["FAKE_SLURM_STATE"] = fake.env["FAKE_SLURM_STATE"]
        env["FAKE_SLURM_LOG"] = fake.env["FAKE_SLURM_LOG"]
        env["MACE_HOSTNAME"] = host
        env = fm.env(env)
    return env, fake


def _place(ctx, folder, types):
    """Copy the suite decks into workdir/<folder> under their short job names
    (a .d3 gets its placeholder .f9); returns the folder and the deck names."""
    from mace.submission import site
    d = Path(ctx.workdir) / folder
    d.mkdir(parents=True, exist_ok=True)
    names = []
    for t in types:
        src = ctx.repo / _src(t)
        name = _deck_name(t)
        (d / name).write_bytes(src.read_bytes())
        if name.endswith(".d3"):
            (d / name).with_suffix(".f9").write_text("fort9\n")
        got = site.deck_calc_type(d / name)
        if got != t:
            raise RuntimeError("deck %s is %r, not %s" % (name, got, t))
        names.append(name)
    return d, names


def _mace(ctx, env, cwd, *args, stdin=""):
    return check_child(subprocess.run([sys.executable, str(ctx.repo / "mace_cli"), "--no-banner", *map(str, args)],
                                      env=env, cwd=str(cwd), input=stdin, capture_output=True, text=True,
                                      timeout=100), "mace %s" % args[0])


def _snapshot(d):
    return {p.name: p.stat().st_size for p in sorted(d.iterdir()) if p.is_file()}


def _written(before, d):
    return sorted(p.name for p in d.iterdir() if p.is_file() and p.name not in before)


# ---------------------------------------------------------------- produce

STAMP_RE = re.compile(r"(?<![0-9])\d{8}_\d{6}(?![0-9])")       # the array folder's timestamp, arr_20261029_020541_0


def normalize(name, text, ctx):
    return STAMP_RE.sub("@STAMP@", text)


def produce(case, ctx):
    group = case.params["group"]
    if group in ("submit", "submit_walltime", "submit_i"):
        return _submit(case, ctx)
    if group == "array":
        return _array(case, ctx)
    return _run_local(case, ctx)


def _submit(case, ctx):
    p = case.params
    t = p["type"]
    env, _fake = _setup(ctx, p["fixture"])
    d, (name,) = _place(ctx, "decks", [t])
    before_bytes = (d / name).read_bytes()
    before = set(f.name for f in d.iterdir())
    args, stdin = ["submit", "--nosubmit"], ""
    if p["group"] == "submit_walltime":
        args += ["--walltime", "2:00:00"]
    elif p["group"] == "submit_i":
        args += ["-i"]
        stdin = BLANK_I
    r = _mace(ctx, env, d, *args, name, stdin=stdin)
    script = d / (_job(t) + ".sh")
    arts = {"result.json": {"rc": r.returncode, "deck_unchanged": (d / name).read_bytes() == before_bytes,
                            "written": _written(before, d)}}
    if r.returncode != 0:
        arts["stderr.txt"] = (r.stdout + r.stderr)[-3000:]
    if script.is_file():
        arts["script.sh"] = script.read_text()
    return arts


def _array(case, ctx):
    p = case.params
    env, fake = _setup(ctx, p["fixture"])
    types = ARRAY_TYPES[p["kind"]]
    d, names = _place(ctx, "arr", types)
    before_bytes = {n: (d / n).read_bytes() for n in names}
    before = set(f.name for f in d.iterdir())
    r = _mace(ctx, env, Path(ctx.workdir), "submit", "--array", "arr")
    arts = {"result.json": {"rc": r.returncode,
                            "deck_unchanged": all((d / n).read_bytes() == b for n, b in before_bytes.items()),
                            "written": _written(before, d)}}
    if r.returncode != 0:
        arts["stderr.txt"] = (r.stdout + r.stderr)[-3000:]
    for i, t in enumerate(types, 1):
        s = d / (_job(t) + ".sh")
        if s.is_file():
            arts["script_%02d.sh" % i] = s.read_text()
    calls = [{"argv": c.get("argv"), "cwd": c.get("cwd")} for c in fake.calls("sbatch")]
    arts["sbatch.json"] = calls
    # the array's own files (driver script, lists), under .mace_arrays/arr_<stamp>_N
    files = sorted(f for f in (d / ".mace_arrays").rglob("*") if f.is_file()) if (d / ".mace_arrays").is_dir() else []
    arts["array_files.json"] = [f.relative_to(d).as_posix() for f in files]
    for i, f in enumerate(files, 1):
        arts["array_file_%02d.txt" % i] = f.read_text(errors="replace")
    return arts


def _run_local(case, ctx):
    p = case.params
    t = p["type"]
    env, _fake = _setup(ctx, p["fixture"])
    os.environ.update(env)
    os.environ["MACE_HOME"] = str(ctx.repo)
    d, (name,) = _place(ctx, "decks", [t])
    before_bytes = (d / name).read_bytes()
    from mace.submission import local_run, site
    site._MEMO.clear()
    script = local_run.generate_script(local_run.Deck(d / name))
    return {"script.sh": Path(script).read_text(),
            "result.json": {"deck_unchanged": (d / name).read_bytes() == before_bytes,
                            "script": Path(script).relative_to(d).as_posix(),
                            "written": sorted(f.name for f in (d / ".mace_local").iterdir())}}
