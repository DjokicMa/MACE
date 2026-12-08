"""The Builder recipes of the example suite end to end (C10: "in example suite, just make sure the stuff is
organized"; decision 47: "Builder recipes shipped as examples"; BUILDER BK33-BK40, BK47, BK59-BK66, BK77, BK91).

Every case runs on two suites: a **generated** one (a module fixture runs ``examples/gui/build_recipes.py``'s
``build`` and ``add_to_manifest`` in a temporary folder, for the recipes whose kinds can run in this interpreter)
and the **committed** one (``examples/suite``, a hydrated copy). A recipe left out of the generated suite skips
with its kind's grayed reason (``deps.refusal``), or because it needs the network (``MACE_NET_TESTS=1``, the
switch ``tests/test_bld_fetch.py`` uses) or an environment that is not set up (``mace build setup pormake``); the
fixture never reaches the network or runs a setup by itself.

Children: ``mace_cli`` with no ``PYTHONPATH``, the HOME, config and data folders under the test's temporary folder
(``helpers.mace_env``); a framework recipe keeps the caller's data folder, where its environment lives.

Sources of the expected values (VERIFY_RULES V2), read in this process, never typed: the replay class, the
shape (``produces == ()``: a report, ``enumerates``: a job), the components and the group of each kind from the
registry; the verdicts' exit codes from ``mace.builder.record._EXIT``; the rows from ``record.display_rows``; the
schema from ``record.SIDECAR_SCHEMA``; installed versions from ``record.component_version``; BK37's refusal from
``record.rebuild`` (its text "the input <path> changed since the build"); the report refusal from
``record.rebuild`` run in this process on the shipped report record; the storage bound from
``build_recipes.COMPRESS_OVER`` (the suite's 32 KiB, ``build_suite.COMPRESS_OVER``); the pins from the Builder
block of ``requirements-optional.txt``. The fixed strings of ``coverage.json``'s reasons are this file's
``REASONS``. The framework's sources (ToBaCCo, CoRE MOF 2019, RCSR) and the structure's first report (Chui et
al., Science 283, 1148 (1999)) are the provenance note's subjects (round 120, text B of the PORMAKE license
research; round 118).

Drift (D-5): the CLI prints a drift line for every recorded component whose installed version differs, ``mace``,
``python`` and ``numpy`` included, so those lines cannot decide anything. A ``different`` verdict skips only when
a component the kind itself declares (``kind.components``) has another version than the recorded one; with that
set empty it fails.
"""
import copy
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env
from mace import examples_suite as ES

GEN_FILE = REPO_ROOT / "examples" / "gui" / "build_recipes.py"
DATA = REPO_ROOT / "tests" / "data" / "builder_recipes"
SUITE = REPO_ROOT / "examples" / "suite"


def _load_generator():
    spec = importlib.util.spec_from_file_location("build_recipes", GEN_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GEN = _load_generator()
COMMITTED = json.loads((SUITE / ES.MANIFEST).read_text(encoding="utf-8"))
COMMITTED_RECIPES = ES.recipes(COMMITTED)
EMPTY = "the committed Builder section is empty until part b"

#: the reasons a family may be left without a recipe (coverage.json's "reason" values)
REASONS = (
    "no kind builds a structure or a report without a GUI panel",
    "every kind needs an acknowledged or keyed component (BK77)",
    "needs a GPU and stores an artifact no recipe ships",
    "no CC0 input under the size limit",
)
#: what each replay class may answer (BUILDER §4.3: a tolerance kind is within_tolerance on an equal fingerprint)
EXPECTED = {"exact": ("same",), "tolerance": ("same", "within_tolerance"), "stored": ("stored",)}
#: a product defect this file showed (fixed by F456-216 D7: job.json holds only what the recipe reproduces, the run's
#: clock and folder hash are in job.run.json)
JOB_CLOCK = ("a job's job.json holds its start and finish times and a hash of its folder's real path (mace/builder/"
             "jobs.py run, job_id), and a report over the job records that file's sha256 (screen.dedupe's dedupe.job), "
             "so rerunning the recorded commands never writes the shipped report record")
#: the framework's sidecar and provenance note name these sources (D-6)
FRAMEWORK_SOURCES = ("ToBaCCo", "CoRE MOF 2019", "RCSR")
CHUI = "Science 283"


# ------------------------------------------------------------------------------------------------- helpers

def _reg():
    from mace.builder import default_registry
    return default_registry()


def _opt_in(kind):
    from mace.builder import licenses
    return any(licenses.COMPONENTS.get(n) is not None and licenses.COMPONENTS[n].verdict == "opt-in"
               for n in kind.components)


def _env(tmp, rec=None, **extra):
    """A child's environment; a recipe with an environment keeps the caller's data folder (its environment)."""
    tmp = Path(tmp)
    data = str(tmp / "xdgd")
    if rec is not None and rec.get("environment"):
        data = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return mace_env(tmp, MACE_SITE_CONFIG=str(tmp / "site.toml"), MACE_CONFIG_DIR=str(tmp / "cfg"),
                    XDG_CONFIG_HOME=str(tmp / "xdgc"), XDG_DATA_HOME=data, **extra)


def _no_answer():
    """The product's own refusal when a database's server does not answer (``fetch.R_FETCH_2``, one per provider)."""
    from mace.builder import fetch
    names = "|".join(re.escape(name) for name, _ in fetch.PROVIDERS.values())
    head = re.escape(fetch.R_FETCH_2.split("{provider}")[1].split("{reason}")[0])
    return re.compile(rf"({names}){head}([^)]*)\)")


def _mace(cwd, *args, env):
    """``mace`` in a child. With MACE_NET_TESTS=1 a fetch kind reaches its database's server; when the server does
    not answer the case is skipped with the product's sentence, an outside service's outage and not the product's
    (F456-V2F-10); any other result, a wrong record's included, is the case's to judge."""
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *[str(a) for a in args]], cwd=str(cwd),
                       env=env, text=True, capture_output=True, timeout=1800, stdin=subprocess.DEVNULL)
    m = _no_answer().search(r.stdout + r.stderr)
    if m:
        pytest.skip(f"{m.group(1)} did not answer ({m.group(2)}): its server's outage, not checked")
    return r


def _ok(r):
    assert r.returncode == 0, (r.returncode, r.stdout[-3000:], r.stderr[-3000:])
    return r


def _verdict(r):
    m = re.match(r"Rebuild: (\S+)", r.stdout)
    assert m, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    return m.group(1)


def _sidecar(path):
    from mace.builder import record
    return record.read_sidecar(Path(path))


def _index(job):
    return [json.loads(x) for x in (Path(job) / "index.jsonl").read_text(encoding="utf-8").splitlines() if x]


def _report_sidecar(name):
    return name[:-len(".json")] + ".build.json"


def _record_of(folder, target):
    """The record a rebuild target carries: its sidecar, or for a candidate the job's (BK66)."""
    p = Path(folder) / target
    if p.parent.name == "candidates":
        from mace.builder import jobs
        return jobs.candidate_record(p)
    from mace.builder import record
    return _sidecar(p if p.name.endswith(".build.json") else record.sidecar_path(p))


def _drift(kind, rec):
    """D-5's own drift set: the kind's declared components whose installed version is not the recorded one."""
    from mace.builder import record
    recorded = rec.recipe_dict().get("components", {})
    return [f"{n} {recorded.get(n)} -> {record.component_version(n)}" for n in kind.components
            if record.component_version(n) != recorded.get(n)]


NO_NET = "needs the network (set MACE_NET_TESTS=1)"


def _offline(kind):
    """A fetch kind runs against its database's server: without MACE_NET_TESTS=1 it is not run (D-6)."""
    return kind.group == "fetch" and os.environ.get("MACE_NET_TESTS") != "1"


def _skip_unavailable(kind, runs=True):
    """Skip with the kind's grayed reason; ``runs``: the case runs the kind (a rebuild, a rerun), so a fetch kind
    also needs the network switch."""
    reasons = _reg().availability(kind)
    if reasons:
        pytest.skip(f"{kind.id}: " + "; ".join(getattr(r, "reason", str(r)) for r in reasons))
    if runs and _offline(kind):
        pytest.skip(f"{kind.id}: {NO_NET}")


def _targets(rec, i, folder):
    """(target, compare) of step ``i`` by its shape (D-5): the file; the report's record with the report; each
    candidate of a job."""
    kind = _reg().get(rec["kinds"][i])
    out = rec["steps"][i]
    shape = GEN.shape_of(kind)
    if shape == "structure":
        return [(out, None)]
    if shape == "report":
        return [(_report_sidecar(out), out)]
    return [(f"{out}/{line['file']}", None) for line in _index(Path(folder) / out)]


def _structure_files(rec, folder):
    """(step index, file) of every structure file the recipe ships: each structure step's, and each candidate."""
    out = []
    for i, kid in enumerate(rec["kinds"]):
        shape = GEN.shape_of(_reg().get(kid))
        if shape == "structure":
            out.append((i, rec["steps"][i]))
        elif shape == "job":
            out += [(i, f"{rec['steps'][i]}/{line['file']}") for line in _index(Path(folder) / rec["steps"][i])]
    return out


class Suite:
    """A suite folder and its manifest; the recipes left out with their reasons; each rebuild run once."""

    def __init__(self, name, root, manifest, left, tmp):
        self.name, self.root, self.manifest, self.left, self.tmp = name, Path(root), manifest, left, Path(tmp)
        self.rows = {x["recipe"]: x for x in ES.recipes(manifest)}
        self.runs = {}
        (self.tmp / "elsewhere").mkdir(parents=True, exist_ok=True)

    def recipe(self, rid):
        if rid in self.left:
            pytest.skip(f"{rid}: {self.left[rid]}")
        x = self.rows[rid]
        return x["record"], self.root / x["folder"]

    def env(self, rec=None):
        return _env(self.tmp, rec)

    def rebuild(self, rid, target, compare=None):
        """``mace build rebuild <target> --root <recipe folder> [--compare <report>]`` from another folder."""
        rec, folder = self.recipe(rid)
        key = (rid, target, compare)
        if key not in self.runs:
            args = ["build", "rebuild", folder / target, "--root", folder]
            if compare:
                args += ["--compare", folder / compare]
            self.runs[key] = _mace(self.tmp / "elsewhere", *args, env=self.env(rec))
        return self.runs[key]


def _generated(tmp_path_factory):
    pytest.importorskip("ase")
    from mace.builder import deps
    deps.reset()
    reg = _reg()
    tmp = tmp_path_factory.mktemp("recipes-gen")
    root = tmp / "suite"
    root.mkdir()
    left, built, kept = {}, {}, set()
    every = os.environ.get("MACE_RECIPES_ALL") == "1"
    for r in GEN.RECIPES:
        reasons = GEN.unavailable(reg, r)
        key = (GEN.recipe_shape(reg, r), GEN.replay_of(reg, r))
        if r.get("network") and os.environ.get("MACE_NET_TESTS") != "1":
            left[r["id"]] = NO_NET
        elif reasons:
            left[r["id"]] = "; ".join(reasons)
        elif key in kept and not every:             # brief §7: the file's 5-minute cap on a dev node
            left[r["id"]] = (f"the generated suite builds one recipe per shape and replay class ({key[0]}, {key[1]}: "
                             "built already); MACE_RECIPES_ALL=1 builds every recipe")
        else:
            kept.add(key)
            try:
                built.update(GEN.build(root, [r["id"]], env=_env(tmp, r)))
            except SystemExit as exc:
                pytest.fail(f"the recipe {r['id']} does not build here: {exc}")
    man = GEN.add_to_manifest(copy.deepcopy(COMMITTED), root, built)
    res = ES.hydrate(root, only=(man["sections"]["builder"]["folder"] + "/",))
    assert not res["errors"], res
    return Suite("generated", root, man, left, tmp)


def _committed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("recipes-com")
    if not COMMITTED_RECIPES:
        return Suite("committed", SUITE, COMMITTED, {}, tmp)
    pytest.importorskip("ase")              # MACE reads a structure file with ASE ("importing ase failed" without)
    root = ES.copy_suite(tmp / "suite", hydrated=True)
    return Suite("committed", root, ES.load_manifest(root), {}, tmp)


@pytest.fixture(scope="module")
def suites(tmp_path_factory):
    made = {}

    def get(name):
        if name not in made:
            try:
                made[name] = _generated(tmp_path_factory) if name == "generated" else _committed(tmp_path_factory)
            except BaseException as exc:                        # made once: a recipe that does not build fails
                made[name] = exc                                # every case, it is not built again for each
                raise
        if isinstance(made[name], pytest.skip.Exception):
            pytest.skip(str(made[name]))
        if isinstance(made[name], BaseException):
            pytest.fail(f"the {name} suite could not be made: {made[name]}")
        return made[name]
    return get


def _steps(rows):
    return [(r["id"], i) for r in rows for i in range(len(r["steps"]))]


GEN_STEPS = [("generated", rid, i) for rid, i in _steps(GEN.RECIPES)]
COM_STEPS = [("committed", x["recipe"], i) for x in COMMITTED_RECIPES for i in range(len(x["record"]["steps"]))]
STEPS = GEN_STEPS + COM_STEPS
RECIPE_IDS = [("generated", r["id"]) for r in GEN.RECIPES] + [("committed", x["recipe"]) for x in COMMITTED_RECIPES]


def _ids(v):
    return "-".join(str(x) for x in v)


# ------------------------------------------------------------------------------------------------ 1. rebuild

def _rebuilt(suite, rid, i):
    """Step ``i``'s rebuilds: [(kind, record, target, completed process)], the kind's grayed reason a skip."""
    rec, folder = suite.recipe(rid)
    kind = _reg().get(rec["kinds"][i])
    _skip_unavailable(kind)
    return [(kind, _record_of(folder, t), t, suite.rebuild(rid, t, c)) for t, c in _targets(rec, i, folder)]


@pytest.mark.parametrize("suite,rid,i", STEPS, ids=[_ids(s) for s in STEPS])
def test_each_step_rebuilds_per_its_replay_class(suites, suite, rid, i):
    from mace.builder import record
    for kind, rec, target, r in _rebuilt(suites(suite), rid, i):
        verdict = _verdict(r)
        assert r.returncode == record._EXIT[verdict], (target, r.returncode, r.stdout, r.stderr)
        drift = _drift(kind, rec)
        if verdict == "different" and drift:
            pytest.skip(f"{target}: drift: " + ", ".join(drift))
        assert verdict in EXPECTED[kind.replay], (target, kind.replay, r.stdout, r.stderr)


# --------------------------------------------------------------------------------------------------- 2. save

@pytest.mark.parametrize("suite,rid,i", STEPS, ids=[_ids(s) for s in STEPS])
def test_each_structure_saves_with_its_record(suites, suite, rid, i, tmp_path):
    from mace.builder import record
    from mace.database.materials import MaterialDatabase
    s = suites(suite)
    rec, folder = s.recipe(rid)
    kind = _reg().get(rec["kinds"][i])
    shape = GEN.shape_of(kind)
    if shape == "report":
        pytest.skip("a report is not saved as a material")
    _skip_unavailable(kind)
    target = _targets(rec, i, folder)[0][0]                       # the file, or the job's first candidate
    want = _record_of(folder, target)
    db = tmp_path / "materials.db"
    (tmp_path / "saved").mkdir()
    env = _env(tmp_path, rec)
    r = _mace(tmp_path, "build", "save", folder / target, "--db", db, "--folder", tmp_path / "saved", "--root", folder,
              env=env)
    if r.returncode != 0 and _drift(kind, want):
        pytest.skip(f"{target}: drift: " + ", ".join(_drift(kind, want)))
    _ok(r)
    mid = re.search(r"^Saved (\S+) to ", r.stdout, re.M).group(1)
    assert MaterialDatabase(str(db)).get_build_record(mid).to_dict() == want.to_dict()
    shown = json.loads(_ok(_mace(tmp_path, "build", "show", mid, "--db", db, "--json", env=env)).stdout)
    assert shown == [list(x) for x in record.display_rows(want)]
    r = _mace(tmp_path, "build", "rebuild", mid, "--db", db, "--root", folder, env=env)
    verdict = _verdict(r)
    assert r.returncode == record._EXIT[verdict]
    if verdict == "different" and _drift(kind, want):
        pytest.skip(f"{mid}: drift: " + ", ".join(_drift(kind, want)))
    assert verdict in EXPECTED[kind.replay], (r.stdout, r.stderr)


# ----------------------------------------------------------------------------------------------- 3. coverage

def _table_rows():
    reg = _reg()
    rows = []
    for r in GEN.RECIPES:
        outs, chain = [], False
        for n, step in enumerate(r["steps"]):
            if n and any(GEN._STEP_FILE.fullmatch(a) or any(a == o or a.startswith(o + "/") for o in outs)
                         for a in step[1:]):
                chain = True
            if "--out" in step:
                outs.append(step[step.index("--out") + 1])
        rows.append({"family": r["family"], "id": r["id"], "kinds": [s[0] for s in r["steps"]],
                     "shape": GEN.recipe_shape(reg, r), "dimensionality": r.get("dimensionality"), "chain": chain,
                     "seeded": [s for s in r["steps"] if reg.get(s[0]).seeded and "--seed" not in s],
                     "network": bool(r.get("network")), "environment": r.get("environment")})
    return rows


def _manifest_rows(manifest):
    reg = _reg()
    rows = []
    for x in ES.recipes(manifest):
        rec = x["record"]
        cmds = [shlex.split(c) for c in rec["commands"]]
        chain = any(a == o or a.startswith(o + "/") for n in range(1, len(cmds)) for o in rec["steps"][:n]
                    for a in cmds[n])
        rows.append({"family": x["family"], "id": rec["id"], "kinds": rec["kinds"], "shape": rec["shape"],
                     "dimensionality": rec["dimensionality"], "chain": chain,
                     "seeded": [c for c, k in zip(cmds, rec["kinds"]) if reg.get(k).seeded and "--seed" not in c],
                     "network": rec.get("network"), "environment": rec.get("environment")})
    return rows


def _coverage_problems(rows):
    """D-2: families by kinds against the registry and coverage.json (both ways), the four periodicities over
    structure recipes, the replay classes and shapes, two chains; and the table's own rules."""
    from mace.builder import deps
    reg = _reg()
    kinds = [k for k in reg.kinds() if not _opt_in(k)]
    groups = {}
    for k in kinds:
        groups.setdefault(k.group, []).append(k.id)
    lines = json.loads((DATA / "coverage.json").read_text(encoding="utf-8"))
    out = []
    used = [reg.get(kid) for r in rows for kid in r["kinds"]]
    covered = {k.group for k in used}
    by_family = {}
    for line in lines:
        fam = line.get("family")
        by_family[fam] = line
        if line.get("reason") not in REASONS:
            out.append(f"coverage.json {fam}: the reason {line.get('reason')!r} is not one of REASONS")
        if fam not in groups:
            out.append(f"coverage.json {fam}: no registered default kind is in this family")
        elif sorted(line.get("kinds", [])) != sorted(groups[fam]):
            out.append(f"coverage.json {fam}: kinds {line.get('kinds')} are not the family's {sorted(groups[fam])}")
        if fam in covered:
            out.append(f"coverage.json {fam}: the family has a recipe, so the line must go")
    for fam in sorted(groups):
        if fam not in covered and fam not in by_family:
            out.append(f"the family {fam} has no recipe and no coverage.json line")
    for r in rows:
        main = GEN.main_kind(reg, r["kinds"])
        if r["family"] != main.group:
            out.append(f"{r['family']}/{r['id']}: the folder is not its main kind's group ({main.group})")
        if any(_opt_in(reg.get(k)) for k in r["kinds"]):
            out.append(f"{r['family']}/{r['id']}: an opt-in kind is never a recipe (BK77)")
        if r["seeded"]:
            out.append(f"{r['family']}/{r['id']}: a seeded step without --seed: {r['seeded']}")
        fetches = any(reg.get(k).group == "fetch" for k in r["kinds"])
        if bool(r["network"]) != fetches:
            out.append(f"{r['family']}/{r['id']}: network is {r['network']}, a fetch kind: {fetches}")
        envs = sorted({c for k in r["kinds"] for c in reg.get(k).components
                       if deps.COMPONENTS.get(c) is not None and deps.COMPONENTS[c].kind == "env"})
        if envs != ([r["environment"]] if r["environment"] else []):
            out.append(f"{r['family']}/{r['id']}: environment {r['environment']!r}, its kinds need {envs}")
    dims = {r["dimensionality"] for r in rows if r["shape"] == "structure"}
    out += [f"no structure recipe is {d}D" for d in (3, 2, 1, 0) if d not in dims]
    classes = {k.replay for k in used}
    out += [f"no recipe has a {c} kind" for c in sorted({k.replay for k in kinds} - {"stored"} - classes)]
    shapes = {GEN.shape_of(k) for k in used}
    out += [f"no recipe has a {s} step" for s in sorted({GEN.shape_of(k) for k in kinds} - shapes)]
    if sum(1 for r in rows if r["chain"]) < 2:
        out.append("fewer than two recipes chain a step on an earlier step's file")
    return out


def test_the_generator_table_covers_the_registry():
    assert _coverage_problems(_table_rows()) == []


@pytest.mark.xfail(not COMMITTED_RECIPES, reason=EMPTY, strict=True)
def test_the_committed_section_covers_the_registry():
    assert _coverage_problems(_manifest_rows(COMMITTED)) == []


def test_the_coverage_reasons_are_fixed_strings():
    lines = json.loads((DATA / "coverage.json").read_text(encoding="utf-8"))
    assert isinstance(lines, list)                 # empty once every family has a recipe (part b)
    assert all(set(x) == {"family", "reason", "kinds"} and x["reason"] in REASONS for x in lines)


# --------------------------------------------------------------------- 4. the records are what MACE writes today

def _recipe_json(rec):
    d = rec.recipe_dict()
    return {k: d.get(k) for k in ("kind", "params", "seed", "inputs")}


def _rerun(suite, rid):
    """The recipe's recorded commands run again in an empty folder that first receives its inputs (once per suite
    and recipe): (recipe record, shipped folder, rerun folder, the kinds' own drift)."""
    rec, folder = suite.recipe(rid)
    reg = _reg()
    for kid in rec["kinds"]:
        _skip_unavailable(reg.get(kid))
    key = ("rerun", rid)
    if key not in suite.runs:
        work = suite.tmp / "rerun" / rid
        work.mkdir(parents=True)
        for name in rec["inputs"]:
            shutil.copyfile(folder / name, work / name)
        env = _env(suite.tmp, rec)
        for cmd in rec["commands"]:
            argv = shlex.split(cmd)
            assert argv[:3] == ["mace", "build", "run"], cmd
            _ok(_mace(work, *argv[1:], env=env))
        suite.runs[key] = work
    drift = sorted({d for kid in rec["kinds"] for d in _drift(reg.get(kid), _first_record(rec, folder, kid))})
    return rec, folder, suite.runs[key], drift


def _job_files(rec):
    """The job.json of each enumerating step (the input a report over the job records)."""
    reg = _reg()
    return {f"{out}/job.json" for kid, out in zip(rec["kinds"], rec["steps"]) if reg.get(kid).enumerates}


def _without_job_sha(recipe, jobs):
    """``recipe`` with the sha256 of each file value that is a job's job.json taken out (JOB_CLOCK's subject)."""
    params = {k: ({kk: vv for kk, vv in v.items() if kk != "sha256"} if isinstance(v, dict) and v.get("path") in jobs
                  else v) for k, v in (recipe.get("params") or {}).items()}
    return {**recipe, "params": params}


@pytest.mark.parametrize("suite,rid", RECIPE_IDS, ids=[_ids(s) for s in RECIPE_IDS])
def test_the_recorded_commands_write_the_shipped_records(suites, suite, rid):
    """Each step's recipe JSON (kind, params, seed, inputs) is the shipped one, and each structure step writes the
    name `mace build run` gives by default; a job's job.json sha256 in a report's record is JOB_CLOCK's case."""
    rec, folder, work, drift = _rerun(suites(suite), rid)
    reg = _reg()
    jobs = _job_files(rec)
    for i, (kid, out) in enumerate(zip(rec["kinds"], rec["steps"])):
        shape = GEN.shape_of(reg.get(kid))
        if shape == "job":
            old, new = [json.loads((d / out / "job.json").read_text(encoding="utf-8")) for d in (folder, work)]
            pairs = [(_strip(old["recipe"]), _strip(new["recipe"])),
                     ([(x["i"], x["variant"]) for x in _index(folder / out)],
                      [(x["i"], x["variant"]) for x in _index(work / out)])]
        else:
            side = _report_sidecar(out) if shape == "report" else Path(out).stem + ".build.json"
            assert (work / side).is_file(), f"step {i} wrote no {side}: the default name moved"
            pairs = [(_without_job_sha(_recipe_json(_sidecar(folder / side)), jobs),
                      _without_job_sha(_recipe_json(_sidecar(work / side)), jobs))]
        for old, new in pairs:
            if old != new and drift:
                pytest.skip("drift: " + ", ".join(drift))
            assert old == new, (rid, out)


def _kinds_of(suite, rid):
    if suite == "generated":
        return [s[0] for s in GEN.by_id(rid)["steps"]]
    return next(r["record"]["kinds"] for r in COMMITTED_RECIPES if r["recipe"] == rid)


#: the recipes with a report over a job (JOB_CLOCK's subject): an enumerating step and a report step. Each reruns to
#: its recorded input since job.json holds only what the recipe reproduces (F456-216 D7, option (a)); the committed
#: suite's job folders were rebuilt with it (class F2-JOB-KEYS), so neither suite keeps the strict xfail
JOB_RECIPES = [x for x in RECIPE_IDS if any(_reg().get(k).enumerates for k in _kinds_of(*x))
               and any(GEN.shape_of(_reg().get(k)) == "report" for k in _kinds_of(*x))]


@pytest.mark.parametrize("suite,rid", JOB_RECIPES)
def test_a_report_over_a_job_reruns_to_its_recorded_input(suites, suite, rid):
    rec, folder, work, drift = _rerun(suites(suite), rid)
    reg = _reg()
    jobs = _job_files(rec)
    reports = [out for kid, out in zip(rec["kinds"], rec["steps"]) if GEN.shape_of(reg.get(kid)) == "report"]
    drifted = False
    for out in reports:
        old, new = (_recipe_json(_sidecar(d / _report_sidecar(out)))["params"] for d in (folder, work))
        for k, v in old.items():
            if isinstance(v, dict) and v.get("path") in jobs:
                # job.json's recipe names the installed versions, so another environment writes another job.json
                # (and sha256): under the kinds' drift only that equality is skipped, as the shape test does; each
                # report still names the job's own job.json, and its sha256 is the one of its own folder's file
                # (F456-V2F-5)
                if v != new[k] and drift:
                    assert {x: y for x, y in v.items() if x != "sha256"} == \
                        {x: y for x, y in new[k].items() if x != "sha256"}, (out, k)
                    for d, got in ((folder, v), (work, new[k])):
                        own = hashlib.sha256((d / got["path"]).read_bytes()).hexdigest()
                        assert got.get("sha256") == own, (out, k, str(d))
                    drifted = True
                    continue
                assert v == new[k], (out, k)
    if drifted:
        pytest.skip("drift: " + ", ".join(drift) + " (the job.json sha256 checked against its own folder's file)")


def _strip(recipe):
    return {k: recipe.get(k) for k in ("kind", "params", "seed", "inputs")}


def _first_record(rec, folder, kid):
    i = rec["kinds"].index(kid)
    return _record_of(folder, _targets(rec, i, folder)[0][0])


# --------------------------------------------------------------------------------------------------- 5. shape

@pytest.mark.parametrize("suite,rid", RECIPE_IDS, ids=[_ids(s) for s in RECIPE_IDS])
def test_each_recipe_folder_has_its_shape(suites, suite, rid):
    from mace.builder import cli, record
    s = suites(suite)
    rec, folder = s.recipe(rid)
    reg = _reg()
    recipe_folder = s.rows[rid]["folder"]
    files = {f["path"]: f for f in s.manifest["files"]}
    stored = {f["stored"] for f in files.values() if f.get("stored")}
    on_disk = sorted(f"{recipe_folder}/{p.relative_to(folder).as_posix()}" for p in folder.rglob("*") if p.is_file())
    assert sorted(rec["files"]) == [p for p in on_disk if p not in stored]
    assert rec["shape"] == GEN.recipe_shape(reg, {"steps": [[k] for k in rec["kinds"]]})
    assert rec["replay"] == max((reg.get(k).replay for k in rec["kinds"]), key=GEN.REPLAY_ORDER.index)
    assert rec["needs"] == sorted({c for k in rec["kinds"] for c in reg.get(k).components})
    sidecars = []
    for kid, out in zip(rec["kinds"], rec["steps"]):
        shape = GEN.shape_of(reg.get(kid))
        if shape == "structure":
            sidecars.append(folder / (Path(out).stem + ".build.json"))
            assert (folder / out).is_file()
        elif shape == "report":
            sidecars.append(folder / _report_sidecar(out))
            json.loads((folder / out).read_text(encoding="utf-8"))
        else:
            job = folder / out
            lines = _index(job)
            assert (job / "job.json").is_file() and lines
            cands = sorted(p.relative_to(job).as_posix() for p in (job / "candidates").iterdir())
            assert cands == sorted(x["file"] for x in lines)
            assert not [c for c in cands if c.endswith(".build.json")], "a candidate has no sidecar (BK66)"
            # the job's files (jobs.py): its index, job.json and job.run.json (the run's clock, F456-216 D7)
            from mace.builder import jobs as J
            assert sorted(p.name for p in job.iterdir() if p.is_file()) == sorted([J.INDEX_FILE, J.JOB_FILE, J.RUN_FILE])
            runs = {Path(json.loads((folder / o).read_text(encoding="utf-8"))["run"]).name
                    for k, o in zip(rec["kinds"], rec["steps"]) if GEN.shape_of(reg.get(k)) == "report"}
            assert sorted(p.name for p in job.iterdir() if p.is_dir()) == sorted({"candidates"} | runs), \
                "a job folder holds its candidates and the screen runs of the recipe's reports"
    records = []
    for side in sidecars:
        assert json.loads(side.read_text(encoding="utf-8"))["schema"] == record.SIDECAR_SCHEMA
        records.append(_sidecar(side).recipe_dict())
    for kid, out in zip(rec["kinds"], rec["steps"]):
        if GEN.shape_of(reg.get(kid)) == "job":
            records.append(json.loads((folder / out / "job.json").read_text(encoding="utf-8"))["recipe"])
    for d in records:                                         # every recorded path is relative and inside
        paths = [e["path"] for e in d.get("inputs") or () if e.get("path")]
        paths += [v["path"] for v in (d.get("params") or {}).values() if isinstance(v, dict) and v.get("path")]
        for p in paths:
            assert not Path(p).is_absolute() and ".." not in Path(p).parts and (folder / p).is_file(), (rid, p)
    for path in rec["files"]:
        f = files[path]
        big = f["bytes"] > GEN.COMPRESS_OVER
        framework_cif = path.endswith(".cif") and "framework.build" in rec["kinds"]
        assert not big or framework_cif, f"{path}: {f['bytes']} bytes, over {GEN.COMPRESS_OVER}"
        assert bool(f.get("stored")) == big, path
    final = _structure_files(rec, folder)
    if rec["shape"] == "report":
        assert rec["dimensionality"] is None
    else:
        assert cli.read_structure(folder / final[-1][1]).periodicity == rec["dimensionality"]
    if "framework.build" in rec["kinds"]:
        text = "".join(p.read_text(encoding="utf-8") for p in sidecars)
        assert all(src in text for src in FRAMEWORK_SOURCES), "the framework's sidecar names its sources (D-6)"
        note = (folder / "PROVENANCE.txt").read_text(encoding="utf-8")
        assert all(src in note for src in FRAMEWORK_SOURCES + ("PORMAKE", CHUI, "asserts no license")), note


@pytest.mark.parametrize("suite", ["generated", "committed"])
def test_the_recipe_files_name_no_opt_in_kind_and_stay_small(suites, suite):
    """BK77's scan (tests/test_bld_licenses.py) over the section's folder, and D-8's 500 KB for the section."""
    from mace.builder import licenses
    s = suites(suite)
    if suite == "committed" and not COMMITTED_RECIPES:
        pytest.xfail(EMPTY)
    reg = _reg()
    words = {k.id for k in reg.kinds(include_hidden=True) if _opt_in(k)}
    words |= {n for n, c in licenses.COMPONENTS.items() if c.verdict == "opt-in"}
    folder = s.root / s.manifest["sections"]["builder"]["folder"]
    bad = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix in (".json", ".yaml", ".yml", ".txt", ".toml", ".jsonl"):
            text = p.read_text(encoding="utf-8", errors="replace")
            bad += [f"{p.relative_to(s.root)}: {w}" for w in sorted(words) if re.search(rf"\b{re.escape(w)}\b", text)]
    assert bad == []
    total = sum(f["bytes"] for f in s.manifest["files"] if f["path"].startswith("builder/"))
    assert total <= 500_000, total


# ---------------------------------------------------------------------------------------------- 6. drift guard

@pytest.mark.parametrize("suite,rid,i", STEPS, ids=[_ids(s) for s in STEPS])
def test_no_drift_means_no_different_and_no_skip(suites, suite, rid, i):
    for kind, rec, target, r in _rebuilt(suites(suite), rid, i):
        if _drift(kind, rec):                   # the guard is for an interpreter with the recorded versions
            pytest.skip(f"{target}: drift: " + ", ".join(_drift(kind, rec)))
        assert _verdict(r) in EXPECTED[kind.replay], (target, r.stdout, r.stderr)


def _builder_pins():
    """{distribution (lower case): specifier} of the Builder block of requirements-optional.txt."""
    text = (REPO_ROOT / "requirements-optional.txt").read_text(encoding="utf-8").splitlines()
    start = next(n for n, line in enumerate(text) if line.startswith("# The Builder"))
    end = next(n for n, line in enumerate(text) if n > start and line.startswith("# Not listed"))
    out = {}
    for line in text[start:end]:
        line = line.split("#", 1)[0].strip()
        m = re.match(r"([A-Za-z0-9_.-]+)\s*(.*)$", line)
        if m:
            out[m.group(1).lower()] = m.group(2)
    return out


@pytest.mark.parametrize("suite,rid", RECIPE_IDS, ids=[_ids(s) for s in RECIPE_IDS])
def test_recorded_versions_are_within_the_pins(suites, suite, rid):
    specifiers = pytest.importorskip("packaging.specifiers")
    from mace.builder import deps
    rec, folder = suites(suite).recipe(rid)
    pins = _builder_pins()
    seen = 0
    for i, _ in enumerate(rec["kinds"]):
        for t, _c in _targets(rec, i, folder):
            for name, version in _record_of(folder, t).recipe_dict().get("components", {}).items():
                probe = deps.COMPONENTS.get(name)
                dist = (probe.dist or probe.target).lower() if probe is not None and probe.kind in ("python", "program") \
                    else None
                if dist in pins:
                    seen += 1
                    assert version in specifiers.SpecifierSet(pins[dist]), (name, version, pins[dist])
    print(f"[recipes] {rid}: {seen} recorded versions checked against the pins")


# ---------------------------------------------------------------------------------------- 7. the harness fails

def test_a_moved_atom_rebuilds_different_and_a_changed_input_is_refused(tmp_path):
    pytest.importorskip("ase")
    from mace.builder import record
    env = _env(tmp_path)
    moved = DATA / "tampered" / "moved"
    work = tmp_path / "moved"
    shutil.copytree(moved, work)
    r = _mace(tmp_path, "build", "rebuild", work / "C24_tube_6-6.build.json", "--compare", work / "C24_tube_6-6.extxyz",
              env=env)
    assert r.returncode == record._EXIT["different"] == 1 and _verdict(r) == "different", (r.stdout, r.stderr)
    changed = tmp_path / "input"
    shutil.copytree(DATA / "tampered" / "input", changed)
    rec = _sidecar(changed / "Mg8O8_supercell.build.json")
    path = rec.recipe_dict()["inputs"][0]["path"]
    r = _mace(tmp_path, "build", "rebuild", changed / "Mg8O8_supercell.cif", "--root", changed, env=env)
    assert r.returncode == record._EXIT["refused"] == 2 and _verdict(r) == "refused", (r.stdout, r.stderr)
    assert f"the input {path} changed since the build" in r.stderr


@pytest.mark.parametrize("suite", ["generated", "committed"])
def test_a_report_needs_its_report_and_a_changed_report_is_different(suites, suite, tmp_path):
    from mace.builder import record
    s = suites(suite)
    reg = _reg()
    found = [(rid, i) for rid, x in s.rows.items() if rid not in s.left
             for i, k in enumerate(x["record"]["kinds"]) if GEN.shape_of(reg.get(k)) == "report"]
    if not found:
        pytest.xfail(EMPTY) if suite == "committed" else pytest.skip("no report recipe was built here")
    rid, i = found[0]
    rec, folder = s.recipe(rid)
    kind = reg.get(rec["kinds"][i])
    _skip_unavailable(kind)
    out = rec["steps"][i]
    from mace.builder import cli
    # the CLI's own rebuild (the record's input read as its source), in this process, without the report
    want = cli.rebuild(cli.rooted(_sidecar(folder / _report_sidecar(out)), folder, reg)[0], reg=reg)
    assert want.verdict == "refused"
    r = s.rebuild(rid, _report_sidecar(out))
    assert r.returncode == record._EXIT["refused"] == 2 and _verdict(r) == "refused"
    assert want.refusals[0].reason in r.stderr
    # in a copy, from its own folder (relative paths as recorded):
    # the shipped report is the same, one changed value is different
    work = tmp_path / "copy"
    shutil.copytree(folder, work)
    r = _mace(work, "build", "rebuild", _report_sidecar(out), "--compare", out, env=s.env(rec))
    assert r.returncode == record._EXIT["same"] == 0 and _verdict(r) == "same", (r.stdout, r.stderr)
    report = json.loads((work / out).read_text(encoding="utf-8"))
    (work / "changed.json").write_text(json.dumps(_change_one_value(report), indent=1) + "\n", encoding="utf-8")
    r = _mace(work, "build", "rebuild", _report_sidecar(out), "--compare", "changed.json", env=s.env(rec))
    assert r.returncode == record._EXIT["different"] == 1 and _verdict(r) == "different", (r.stdout, r.stderr)


def _change_one_value(obj):
    """A copy of a report with its first number (else its first string) changed."""
    obj = copy.deepcopy(obj)

    def walk(x, want):
        items = x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, list) else ()
        for k, v in items:
            if isinstance(v, want) and not isinstance(v, bool):
                x[k] = v + 1 if want is not str else v + "x"
                return True
            if isinstance(v, (dict, list)) and walk(v, want):
                return True
        return False
    assert walk(obj, (int, float)) or walk(obj, str), obj
    return obj


# ---------------------------------------------------------------------------------------- 8. MCP route parity

MCP_CODE = r"""
import json, sys
from mace.mcp_server.context import ServerConfig
from mace.mcp_server.server import Dispatcher
d = Dispatcher(ServerConfig(root=sys.argv[1]))
out = {}
for name, args in json.loads(sys.argv[2]):
    out[name] = d.call_tool(name, args)
print(json.dumps(out))
"""


def _representatives(suite):
    """One rebuild target per (step shape, replay class), in table order."""
    reg = _reg()
    seen, out = set(), []
    for rid, x in suite.rows.items():
        if rid in suite.left:
            continue
        for i, kid in enumerate(x["record"]["kinds"]):
            kind = reg.get(kid)
            key = (GEN.shape_of(kind), kind.replay)
            if key not in seen and not reg.availability(kind) and not _offline(kind):
                seen.add(key)
                out.append((rid, i))
    return out


@pytest.mark.parametrize("suite", ["generated", "committed"])
def test_mcp_rebuild_and_show_give_the_cli_answers(suites, suite, tmp_path):
    from mace.builder import record
    s = suites(suite)
    reps = _representatives(s)
    if not reps:
        pytest.xfail(EMPTY) if suite == "committed" else pytest.skip("no recipe was built here")
    for rid, i in reps:
        rec, folder = s.recipe(rid)
        t, c = _targets(rec, i, folder)[0]
        calls = [["builder_rebuild", {"target": t, **({"compare": c} if c else {})}], ["builder_show", {"target": t}]]
        r = subprocess.run([sys.executable, "-c", MCP_CODE, str(folder), json.dumps(calls)], cwd=str(REPO_ROOT),
                           env=_env(tmp_path, rec), text=True, capture_output=True, timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
        got = json.loads(r.stdout.strip().splitlines()[-1])
        reb, show = got["builder_rebuild"]["structuredContent"], got["builder_show"]["structuredContent"]
        cli = s.rebuild(rid, t, c)
        assert reb["verdict"] == _verdict(cli) and reb["exit"] == cli.returncode, (rid, reb, cli.stdout)
        assert show["rows"] == [list(x) for x in record.display_rows(_record_of(folder, t))]


# ---------------------------------------------------------------------------------------- 9. mace examples

def test_mace_examples_lists_the_committed_recipes(tmp_path):
    out = _ok(_mace(tmp_path, "examples", env=_env(tmp_path))).stdout
    sec = COMMITTED["sections"]["builder"]
    head = f"{sec['title']} ({sec['folder']}/)"
    want = [f"  {x['family']}/{x['recipe']}  {x['record'].get('title', '')}".rstrip() for x in COMMITTED_RECIPES]
    assert (head in out) == bool(COMMITTED_RECIPES)
    for line in want:
        assert line.split(None, 1) in [x.split(None, 1) for x in out.splitlines() if x.startswith("  ")], line
    if not COMMITTED_RECIPES:
        pytest.xfail(EMPTY)
    copy_dir = tmp_path / "copy"
    _ok(_mace(tmp_path, "examples", "copy", copy_dir, env=_env(tmp_path)))
    x = next(x for x in COMMITTED_RECIPES if not x["record"].get("network") and not x["record"].get("environment")
             and not any(_reg().availability(_reg().get(k)) for k in x["record"]["kinds"]))
    rec = x["record"]
    t, c = _targets(rec, 0, copy_dir / x["folder"])[0]
    args = ["build", "rebuild", copy_dir / x["folder"] / t, "--root", copy_dir / x["folder"]]
    r = _mace(tmp_path, *args, *(["--compare", copy_dir / x["folder"] / c] if c else []), env=_env(tmp_path))
    assert _verdict(r) in EXPECTED[_reg().get(rec["kinds"][0]).replay], (r.stdout, r.stderr)


def test_the_generated_suite_lists_one_line_per_recipe(suites):
    s = suites("generated")
    lines = ES.list_lines(s.manifest, s.root)
    sec = s.manifest["sections"]["builder"]
    assert f"{sec['title']} ({sec['folder']}/)" in lines
    for x in ES.recipes(s.manifest):
        assert [f"{x['family']}/{x['recipe']}", x['record']['title']] in \
            [ln.split(None, 1) for ln in lines if ln.startswith("  ")], x


# ------------------------------------------------------------------------------ 13. MACE's readers on the output

@pytest.mark.parametrize("suite,rid,i", STEPS, ids=[_ids(s) for s in STEPS])
def test_mace_reads_each_structure_as_its_record(suites, suite, rid, i):
    """Each shipped structure file through MACE's one reader (``cli.read_structure``, the GUI's): its formula is the
    one its default name was made from, its periodicity the kind's and the recipe's, and it is the record's
    structure (``cli.edit_state`` with the record's inputs under the recipe folder and the file read: "unedited" is
    the fingerprint, a rebuild equal within ``record.EXACT_TOL`` once the vacuum box is undone, or for a stored kind's
    candidate the job index's file)."""
    from mace.builder import cli
    s = suites(suite)
    rec, folder = s.recipe(rid)
    reg = _reg()
    kind = reg.get(rec["kinds"][i])
    files = [f for n, f in _structure_files(rec, folder) if n == i]
    if not files:
        pytest.skip("a report step writes no structure")
    _skip_unavailable(kind, runs=False)                      # the shipped file is read offline (D-6)
    for f in files:
        st = cli.read_structure(folder / f)
        r = _record_of(folder, f)
        formula = cli.hill_formula(st.numbers)
        if GEN.shape_of(kind) == "structure":
            params = r.recipe_dict().get("params") or {}
            assert Path(f).stem == cli.name_of(kind.id, formula, params), (f, formula)
        assert st.periodicity in kind.produces
        if i == len(rec["kinds"]) - 1 or GEN.shape_of(kind) == "job":
            assert st.periodicity == rec["dimensionality"]
        state, why = cli.edit_state(st, cli.rooted(r, folder, reg)[0], reg=reg, path=folder / f)
        if state != "unedited" and _drift(kind, r):
            pytest.skip(f"{f}: drift: " + ", ".join(_drift(kind, r)))
        assert state == "unedited", (f, state, why)


# ------------------------------------------------------------------- 14. a recipe's structure into a CRYSTAL deck

#: CRYSTAL's geometry keyword per periodicity (the deck's second line; the CRYSTAL23 manual's input sections)
DECK_WORD = {3: "CRYSTAL", 2: "SLAB", 1: "POLYMER", 0: "MOLECULE"}


def _final_structure(rec, folder):
    return _structure_files(rec, folder)[-1][1]


#: every structure recipe's final structure becomes a deck: the twisted bilayer (177, SLAB group 76) since the
#: layer-group fix 425842eec, the MgO (001) slab (129, layer group 64) since the hand-off moves a slab onto its layer
#: group's origin (F456-178)
DECK_RECIPES = [x for x in RECIPE_IDS
                if (GEN.recipe_shape(_reg(), GEN.by_id(x[1])) if x[0] == "generated" else
                    next(r["record"]["shape"] for r in COMMITTED_RECIPES if r["recipe"] == x[1])) == "structure"]


def test_every_periodicity_has_a_recipe_that_becomes_a_deck():
    dims = {GEN.by_id(rid)["dimensionality"] for suite, rid in RECIPE_IDS if suite == "generated"
            and GEN.recipe_shape(_reg(), GEN.by_id(rid)) == "structure"}
    assert dims == {0, 1, 2, 3}, dims


@pytest.mark.parametrize("suite,rid", DECK_RECIPES, ids=[_ids(x.values if hasattr(x, "values") else x)
                                                         for x in DECK_RECIPES])
def test_a_recipe_structure_becomes_a_crystal_deck(suites, suite, rid, tmp_path):
    """The example a user takes into a calculation: each structure recipe's final structure as MACE's reader gives
    it, through the one deck path (``handoff_in.write_deck``, the CIF route ``mace convert`` takes), as a CRYSTAL SP
    deck with MACE's default method (HSE06-D3); its geometry keyword is the recipe's periodicity and its atoms are
    of every element of the structure."""
    pytest.importorskip("spglib")
    from mace.builder import cli
    from mace.codes.crystal import handoff_in
    from mace.core.calculation import CalculationSpec
    from mace.methods import dft
    s = suites(suite)
    rec, folder = s.recipe(rid)
    for kid in rec["kinds"]:
        _skip_unavailable(_reg().get(kid), runs=False)
    dim = rec["dimensionality"]
    f = _final_structure(rec, folder)
    st = cli.read_structure(folder / f)
    calc = CalculationSpec(method=dft.descriptor("HSE06-D3"), calc_type="SP", code="crystal", settings={})
    path = handoff_in.write_deck(calc, st, tmp_path / "deck", "job")
    deck = path.read_text(encoding="utf-8").splitlines()
    assert deck[1].strip() == DECK_WORD[dim], (rid, f, deck[:4])
    # the deck's atoms (the asymmetric unit, as handoff_in reads a deck back) are of the structure's elements, all
    assert {z % 100 for z, _ in handoff_in._deck_atoms(path)} == set(int(z) for z in st.numbers), (rid, f)
