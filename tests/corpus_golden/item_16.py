"""Golden item 16: what the workflow engine writes after each step completes.

Item 5 freezes a workflow's plan and first step. This item freezes the
follow-up steps, through the path a real job takes: when a job ends, its
script's tail runs the queue manager (mace/submission/submitcrystal23.sh,
`manager.py --callback-mode completion --db-path <db>`, where <db> is
$MACE_CONTEXT_DIR/materials.db when the script exports it and the file
exists, else $MACE_DB_PATH, as the script decides: a deck start's first-step
scripts export only MACE_DB_PATH, every later script MACE_CONTEXT_DIR; the
branch is recorded per callback as "db"), whose `_trigger_workflow_progression` calls
`WorkflowEngine.process_completed_calculations` -> `execute_workflow_step`
(the OPT, SP and FREQ/D3/module branches, then the dependency sweep).

Cases, one material per case (item 5's four dimensionality representatives
from examples/suite: 3D diamond, 2D hBN, 1D polyacetylene, 0D EC):
- `<template>-<M>@d12`: every workflow template from a deck start (36);
- `<template>-<M>@cif`: complete, combined_analysis, charge_analysis and
  double_opt from a CIF start (16; ase converts the CIF), whose plan is a
  planner plan with step_configs/ files;
- `custom__<name>-<M>@d12`: spec sequences aimed at the engine's type lists
  that no template reaches (21; CUSTOM below): ORBITALS after an SP, every D3
  type started by the sweep from an OPT, the module steps, a geometry step
  after a FREQ and after a D3 step, numbered OPT/SP steps, and a TAU step
  before TRANSPORT (diamond only).

Each case writes the plan, launches it under a fake SLURM (as item 5), then
completes the submitted rows round by round: a row's stand-in output (the
suite run of its step type for that material, STANDIN) is copied beside its
deck, an SCF-type row also gets a fixed stand-in wavefunction (`.f9`, never
real bytes: the engine checks only that it exists and is not empty), an
ORBITALS row also gets the suite run's Molden files (without them the
callback marks the row failed, orbitals_no_files; no other type needed its
data files), the fake job is marked COMPLETED and the job script's callback command line runs
with the script's exports. Rows of one round complete in (sequence index,
calc type, input path) order, one callback each, and the rows they create
wait for the next round. A submitted row with no stand-in in the suite
(EC: BAND, DOSS, TRANSPORT, ELASTIC, EOS, QHA; hBN, polyacetylene: EOS)
would stay submitted and be listed in no_stand_in.json; at capture the
generators refused every one of them (no row), so the list is empty in all
cases. Every material accepts the custom step entries (validate_spec and
--write-plan). The workflow's `--status --json` document is read at the end.

Recorded results, not fixed (backlog candidates): the diamond SP/OPT
stand-ins print no trustworthy Fermi energy (SPINLOCK) and have no BAND/DOSS
beside the SCF, so in transport_analysis and tau the engine adds a DOSS for
the TRANSPORT ("DOSS (added for TRANSPORT)" in status.json); when it
completes, the pending TRANSPORT is triggered but writes no row, so diamond's
transport_analysis, combined_analysis, tau and d3-after-opt cases have no
TRANSPORT row (item 16's DOSS.DAT/BAND.DAT stand-ins have no writer yet).
EC has no TRANSPORT stand-in and gets no TRANSPORT row either. A module
step's rows stay under the case's own material, and no case leaves item 5's
unused id file (files.json wfid_other is 0).

Artifacts: rc.json, callbacks.json (per completion: which row, the rows it
created and the engine's messages per stream, the trigger map), calcs.json
(every row of the context database, without ids, times or job ids), the
generated steps' decks, job scripts, metadata and configs (role
`s<NNN>_<TYPE>_<kind>[_<k>]`, step 2 on; kind deck, script, meta, cfg, or json
for a TAU step's other JSON files), staged.json (staged wavefunctions,
never their bytes), scripts.json (identical job scripts stored once),
files.json (names only), sbatch.json and submitted.json, status.json (an
allowlist: no ETA, elapsed time or date), no_stand_in.json and result.json.
Step-1 files appear only in files.json (item 5 pins them).

Not recorded: readdir order. The product lists step folders and decks with
unsorted globs (mace/workflow/executor.py, mace/submission/*.py), so
files.json is sorted, the sbatch calls are kept in (cwd, argv) order with the
call -> script mapping in that order, and a step's files of one kind are
numbered in sorted name order. The callback's own order is completed_at,
which the sequential loop fixes.

Normalization: item 5's masks and workflow-id/stamp patterns (ID_RE,
STAMP_RE, CALC_STAMP_RE), applied to texts, relative names and every string
value of the JSON artifacts. A case raises before anything runs when an
ancestor of its folder holds a database or workflow folders the queue
manager would pick up (ANCESTOR_NAMES).

Out of scope: the legacy `generate_property_calculation` route taken only
when `script_paths['crystal_to_d3']` is missing (unreachable from a
checkout), recovery, the callback's property extraction (item 6), several
materials per workflow (item 5).
"""
import hashlib
import json
import lzma
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from corpus_golden.run import Case, case_id_from_path, check_child

ITEM = 16
TITLE = "workflow engine follow-up steps (template/custom x 4 starts, through the job callback)"
MASKS = ("iso_datetime", "slurm_jobid", "cksum", "host")
# thread pins: a callback child must not use every core; unbuffered: the
# callback's own prints and its generator children's output interleave the
# same way every time
ENV = {"MACE_FOLDER_SETTINGS": "none", "PYTHONUNBUFFERED": "1"}
TIMEOUT = 900
CORPUS = False

SUITE = Path("examples") / "suite"
MATERIALS = {   # material -> (suite folder, deck start, CIF start)
    "diamond": ("2-dense-3d/diamond", "2-dense-3d/diamond/OPT/diamond_opt.d12",
                "2-dense-3d/diamond/OPT/diamond_opt.cif"),
    "hBN": ("3-slab-2d/hBN", "3-slab-2d/hBN/OPT/hBN_opt.d12", "3-slab-2d/hBN/structure/hBN.cif"),
    "polyacetylene": ("4-polymer-1d/polyacetylene", "4-polymer-1d/polyacetylene/OPT/polyacetylene_opt.d12",
                      "4-polymer-1d/polyacetylene/structure/polyacetylene.cif"),
    "EC": ("5-molecule-0d/EC", "5-molecule-0d/EC/OPT/EC_opt.d12", "5-molecule-0d/EC/OPT/EC_opt.cif"),
}
# mace/workflow/common/constants.py WORKFLOW_TEMPLATES (test_item_16.py pins the equality)
TEMPLATES = ("basic_opt", "charge_analysis", "combined_analysis", "complete", "double_opt",
             "full_electronic", "opt_sp", "opt_sp_freq", "transport_analysis")
# together they hold every follow-up type a template has
CIF_TEMPLATES = ("charge_analysis", "combined_analysis", "complete", "double_opt")
# name -> (sequence, steps, materials)
CUSTOM = {
    "orbitals-sp": (("OPT", "SP", "ORBITALS"), None, tuple(MATERIALS)),
    "d3-after-opt": (("OPT", "BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS"),
                     {"ORBITALS_6": {"overrides": {"d3_config": {"calculation_type": "ORBITALS",
                                                                 "kmesh": "gamma"}}}},
                     tuple(MATERIALS)),
    "modules": (("OPT", "ELASTIC", "EOS", "QHA", "CPHF"),
                {"ELASTIC_2": {"overrides": {"elastic_settings": {"mode": "ELAPIEZO", "numderiv": 5}}}},
                tuple(MATERIALS)),
    "after-props": (("OPT", "FREQ", "OPT2", "SP", "BAND", "OPT3"), None, tuple(MATERIALS)),
    "numbered": (("OPT", "OPT2", "OPT3", "SP", "SP2", "FREQ"), None, tuple(MATERIALS)),
    "tau": (("OPT", "SP", "TRANSPORT"), {"TRANSPORT_3": {"overrides": {"relaxation_time": "auto"}}},
            ("diamond",)),
}

# Stand-in outputs: <suite folder>/<TYPE>/<M>_<type>.out[.xz]. NO_STANDIN: no
# such run in the suite; PLAIN: stored uncompressed (test_item_16_custom.py
# pins both against examples/suite).
STANDIN_TYPES = ("OPT", "SP", "FREQ", "BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS",
                 "ELASTIC", "EOS", "QHA", "CPHF")
NO_STANDIN = {"diamond": (), "hBN": ("EOS",), "polyacetylene": ("EOS",),
              "EC": ("BAND", "DOSS", "TRANSPORT", "ELASTIC", "EOS", "QHA")}
PLAIN = {(m, t) for m in MATERIALS for t in ("CHARGE+POTENTIAL", "ORBITALS")} | {("polyacetylene", "TRANSPORT")}
# Data files a row's callback needs beside the .out (else it marks the row
# failed): an ORBITALS run's Molden files (manager: orbitals_no_files), as
# <suite run>_orb*.molden[.xz] renamed to <deck stem>_orb*.molden.
STANDIN_DATA = {"ORBITALS": "_orb"}
SCF_TYPES = ("OPT", "SP", "FREQ", "ELASTIC", "EOS", "QHA", "CPHF", "TAU")
STANDIN_F9 = b"MACE golden stand-in wavefunction\n"

OTHER_HOST = "login1.cluster.example.edu"
PARTITIONS = ("PartitionName=short AllowAccounts=ALL MaxTime=2-00:00:00 State=UP Default=YES\n"
              "PartitionName=long AllowAccounts=ALL MaxTime=14-00:00:00 State=UP\n")
ASSOC_MGR = ("ClusterName=c Account=grp_x UserName=tester(5) Partition= Priority=0 ID=2\n"
             "    ParentAccount= Lineage=/grp_x/0-tester/ DefAssoc=Yes\n"
             "    MaxJobs=100(0) MaxJobsAccrue= MaxSubmitJobs=200(3) MaxWallPJ=\n")

ID_RE = re.compile(r"\d{8}_\d{6}_[0-9a-f]{4}")
STAMP_RE = re.compile(r"(?<![0-9])\d{8}_\d{6}(?![0-9])")
CALC_STAMP_RE = re.compile(r"(?<![0-9])\d{8}_\d{9}(?![0-9])")
MESSAGE_RE = re.compile(r"CRITICAL|Failed to generate|Unsupported|Exception generating|No workflow plan|not found"
                        r"|Traceback|Error|^Generating \S+ from |^Triggering pending \S+ calculation")
STEP_DIR_RE = re.compile(r"(?:^|/)workflow_outputs/[^/]+/step_(\d{3})_([^/]+)/(.+)$")
EXPORT_RE = re.compile(r'^export (MACE_WORKFLOW_ID|MACE_CONTEXT_DIR|MACE_ISOLATION_MODE|MACE_DB_PATH)="([^"]*)"',
                       re.M)
SUBMIT_HOME_RE = re.compile(r"^MACE_SUBMIT_HOME='([^']*)'", re.M)
ANCESTOR_NAMES = ("materials.db", "workflow_outputs", "workflow_configs", "workflow_scripts", "workflow_inputs")
# Folders of the harness and the fake tools next to the case's own files (item 5's, plus fs/fm).
SKIP_TOP = {"fs", "fm", "home", "xdg_config", "xdg_cache", "xdg_state", "xdg_data", "tmp",
            "queue_state", "gui_history"}
STATUS_KEYS = ("state", "attempts", "reason")
ASKED_RE = re.compile(r"(?i)\[y/n\]|\(y/n\)|\by/n\b")


def cases(ctx):
    for m, (_, deck, cif) in MATERIALS.items():
        for rel in (deck, cif):
            if not (ctx.repo / SUITE / rel).is_file():
                raise FileNotFoundError("suite input missing: %s" % rel)
    out = []
    for t in TEMPLATES:
        for m in MATERIALS:
            out.append(Case(case_id_from_path("%s-%s" % (t, m), "d12"), "repo",
                            {"kind": "template", "start": "d12", "template": t, "material": m}))
    for t in CIF_TEMPLATES:
        for m in MATERIALS:
            out.append(Case(case_id_from_path("%s-%s" % (t, m), "cif"), "repo",
                            {"kind": "template", "start": "cif", "template": t, "material": m},
                            requires=("ase",)))
    for name, (seq, _, mats) in CUSTOM.items():
        for m in mats:
            out.append(Case(case_id_from_path("custom/%s-%s" % (name, m), "d12"), "repo",
                            {"kind": "custom", "start": "d12", "name": name, "material": m}))
    seen = set()
    for c in out:
        if c.id in seen:
            raise ValueError("duplicate case id %s" % c.id)
        seen.add(c.id)
    return out


def file_kind(case_id):
    """Which test file runs a case: "cif" (test_item_16_cif.py), "custom"
    (test_item_16_custom.py) or "template" (test_item_16.py)."""
    if case_id.startswith("custom__"):
        return "custom"
    return "cif" if case_id.endswith("@cif") else "template"


def standin_data(repo, material, calc_type):
    """[(suite file, name suffix after the deck stem)] of a row type's data files."""
    base = calc_type.rstrip("0123456789") or calc_type
    tag = STANDIN_DATA.get(base)
    if not tag or base in NO_STANDIN[material]:
        return []
    run = "%s_%s" % (material, base.lower())
    folder = Path(repo) / SUITE / MATERIALS[material][0] / base
    out = []
    for q in sorted(folder.glob(run + tag + "*.molden*")):
        name = q.name[:-3] if q.name.endswith(".xz") else q.name
        out.append((q, name[len(run):]))
    return out


def standin_rel(material, calc_type):
    """The suite stand-in output of a row type for a material, or None."""
    base = calc_type.rstrip("0123456789") or calc_type
    if base == "TAU":            # the strained single points
        base = "SP"
    if base not in STANDIN_TYPES or base in NO_STANDIN[material]:
        return None
    folder = MATERIALS[material][0]
    name = "%s_%s.out" % (material, base.lower())
    return "%s/%s/%s%s" % (folder, base, name, "" if (material, base) in PLAIN else ".xz")


# ---------------------------------------------------------------- environment

def _ancestor_guard(work):
    """Raise when a folder above the case holds what the queue manager's
    workflow-context walk would pick up (manager._detect_workflow_context)."""
    for d in [work, *work.parents]:
        try:
            names = os.listdir(d)
        except OSError:
            continue
        hit = sorted(n for n in names if n in ANCESTOR_NAMES or n.startswith(".mace_context_"))
        if hit:
            raise RuntimeError("an ancestor of the case folder holds %s: %s" % (", ".join(hit), d))


def _setup(ctx):
    """Fake SLURM and modules first on PATH (item 5's _setup)."""
    from fake_modules import FakeModules
    from fake_slurm import FakeSlurm
    root = Path(ctx.workdir)
    env = dict(ctx.env)
    fake = FakeSlurm(root / "fs", {"assoc": ["grp_x", "grp_y"], "default_account": "grp_x",
                                   "partitions": PARTITIONS, "assoc_mgr": ASSOC_MGR})
    fm = FakeModules(root / "fm", {"CRYSTAL/23-foss-2023b": {"root": True}}, python=False)
    env["PATH"] = fake.env["PATH"]
    env["FAKE_SLURM_STATE"] = fake.env["FAKE_SLURM_STATE"]
    env["FAKE_SLURM_LOG"] = fake.env["FAKE_SLURM_LOG"]
    env["MACE_HOSTNAME"] = OTHER_HOST
    return fm.env(env), fake


class _Deadline:
    def __init__(self, seconds):
        self.end = time.monotonic() + seconds

    def left(self):
        left = self.end - time.monotonic()
        if left <= 1:
            raise TimeoutError("item 16 case deadline passed")
        return left


def _mace(ctx, env, argv, stdin, cwd, deadline):
    return check_child(subprocess.run([sys.executable, str(ctx.repo / "mace_cli"), "--no-banner", *argv],
                                      env=env, cwd=str(cwd), input=stdin, capture_output=True, text=True,
                                      timeout=deadline.left()), "mace %s" % argv[0])


# ---------------------------------------------------------------- the context database

def _rows(db):
    if not db or not Path(db).is_file():
        return {}
    conn = sqlite3.connect("file:" + str(db) + "?mode=ro", uri=True)
    try:
        conn.row_factory = sqlite3.Row
        return {r["calc_id"]: dict(r) for r in conn.execute("SELECT * FROM calculations")}
    finally:
        conn.close()


def _settings(row):
    try:
        s = json.loads(row.get("settings_json") or "{}")
    except ValueError:
        return {}
    return s if isinstance(s, dict) else {}


def _rel(work, path):
    if not path:
        return path
    try:
        return Path(path).relative_to(work).as_posix()
    except ValueError:
        return str(path)


def _script_db(exports):
    """The database a job script's callback is given, as the script decides:
    $MACE_CONTEXT_DIR/materials.db when it exists, else $MACE_DB_PATH when
    it exists, else none (the manager's own default). -> (path, branch)"""
    ctx_dir = exports.get("MACE_CONTEXT_DIR")
    if ctx_dir and (Path(ctx_dir) / "materials.db").is_file():
        return Path(ctx_dir) / "materials.db", "context_dir"
    if exports.get("MACE_DB_PATH") and Path(exports["MACE_DB_PATH"]).is_file():
        return Path(exports["MACE_DB_PATH"]), "db_path"
    return None, "none"


def _context_db(work):
    """The database the first-step job scripts' callbacks are given (a CIF
    start's scripts export MACE_CONTEXT_DIR, a deck start's MACE_DB_PATH)."""
    found = set()
    for sh in sorted(work.rglob("*.sh")):
        m = STEP_DIR_RE.search(sh.relative_to(work).as_posix())
        if not m or m.group(1) != "001":
            continue
        db, _ = _script_db(dict(EXPORT_RE.findall(sh.read_text(errors="replace"))))
        if db:
            found.add(str(db))
    if len(found) != 1:
        raise RuntimeError("first-step job scripts name %d databases: %s" % (len(found), sorted(found)))
    return Path(found.pop())


# ---------------------------------------------------------------- produce

def produce(case, ctx):
    p = case.params
    deadline = _Deadline(TIMEOUT - 60)
    work = Path(ctx.workdir)
    _ancestor_guard(work)
    m = p["material"]
    folder, deck, cif = MATERIALS[m]
    src = ctx.repo / SUITE / (cif if p["start"] == "cif" else deck)
    (work / "in").mkdir()
    (work / "in" / src.name).write_bytes(src.read_bytes())
    spec = {"version": 1, "inputs": {"type": p["start"], "files": ["in/" + src.name]}}
    if p["kind"] == "template":
        spec["template"] = p["template"]
    else:
        spec["sequence"] = list(CUSTOM[p["name"]][0])
        steps = CUSTOM[p["name"]][1]
        if steps:
            spec["steps"] = steps
    (work / "spec.json").write_text(json.dumps(spec))
    env, fake = _setup(ctx)

    r1 = _mace(ctx, env, ["workflow", "--spec", "spec.json", "--write-plan", "--json"], "", work, deadline)
    rc = {"plan_rc": r1.returncode, "launch_rc": None, "status_rc": None}
    tails = {}
    if r1.returncode:
        tails["plan"] = r1.stderr.strip().splitlines()[-6:]
    try:
        doc = json.loads(r1.stdout)
    except ValueError:
        doc = {}
    wid = str(doc.get("workflow_id", ""))
    sequence = [str(s) for s in doc.get("sequence") or spec.get("sequence") or []]
    asked = False
    if r1.returncode == 0 and isinstance(doc.get("launch"), list):
        r2 = _mace(ctx, env, [str(a) for a in doc["launch"][1:]], "y\n" * 20, work, deadline)
        rc["launch_rc"] = r2.returncode
        asked = bool(ASKED_RE.search(r2.stdout))
        if r2.returncode:
            tails["launch"] = r2.stderr.strip().splitlines()[-6:]

    callbacks, no_stand_in, rounds = [], [], 0
    db = None
    launched = _snapshot(work)
    if rc["launch_rc"] == 0:
        db = _context_db(work)
        guard = 4 * max(len(sequence), 1) + 8
        done = set()
        while True:
            rows = _rows(db)
            todo, waiting = [], []
            for cid, r in rows.items():
                if r["status"] != "submitted" or cid in done:
                    continue
                std = standin_rel(m, r["calc_type"])
                key = (sequence.index(r["calc_type"]) if r["calc_type"] in sequence else len(sequence),
                       r["calc_type"], _rel(work, r["input_file"]))
                (todo if std else waiting).append((key, cid, std))
            no_stand_in = sorted({(k[1], k[2]) for k, _, _ in waiting})
            if not todo:
                break
            rounds += 1
            if rounds > guard:
                raise RuntimeError("more than %d completion rounds" % guard)
            for key, cid, std in sorted(todo):
                callbacks.append(_complete(ctx, env, fake, db, work, rows[cid], std, len(callbacks) + 1, deadline))
                done.add(cid)

    plan_dir = work if p["start"] == "cif" else work / "in"
    status = {}
    if wid:
        r3 = _mace(ctx, env, ["workflow", "--status", wid, "--json"], "", plan_dir, deadline)
        rc["status_rc"] = r3.returncode
        if r3.returncode:
            tails["status"] = r3.stderr.strip().splitlines()[-6:]
        try:
            status = json.loads(r3.stdout)
        except ValueError:
            status = {"unparsed": True}
    if tails:
        rc["stderr_tail"] = tails
    rc["asked"] = asked
    after = _snapshot(work)
    touched = sorted(r for r, h in after.items() if launched.get(r) != h and not STEP_DIR_RE.search(r)
                     and not r.startswith("in/workflow_outputs/") and not r.startswith("workflow_outputs/"))
    return _artifacts(work, wid, sequence, rc, callbacks, no_stand_in, rounds, db, status, fake, touched)


def _snapshot(work):
    """{relative name: sha256} of the case's own files."""
    out = {}
    for q in work.rglob("*"):
        if q.is_file() and q.relative_to(work).parts[0] not in SKIP_TOP:
            out[q.relative_to(work).as_posix()] = hashlib.sha256(q.read_bytes()).hexdigest()
    return out


def _material(row):
    m = row.get("material_id") or ""
    return next((k for k in MATERIALS if m == k or m.startswith(k + "_")), m)


def _complete(ctx, env, fake, db, work, row, std, n, deadline):
    """The job of ``row`` ends (queue_budget_helpers.complete, with the job
    script's own callback command line)."""
    deck = Path(row["input_file"])
    jobdir, stem = deck.parent, deck.stem
    data = (ctx.repo / SUITE / std).read_bytes()
    if std.endswith(".xz"):
        data = lzma.decompress(data)
    (jobdir / (stem + ".out")).write_bytes(data)
    for q, suffix in standin_data(ctx.repo, _material(row), row["calc_type"]):
        raw = q.read_bytes()
        (jobdir / (stem + suffix)).write_bytes(lzma.decompress(raw) if q.name.endswith(".xz") else raw)
    base = row["calc_type"].rstrip("0123456789") or row["calc_type"]
    if base in SCF_TYPES:
        (jobdir / (stem + ".f9")).write_bytes(STANDIN_F9)
    sh = jobdir / (stem + ".sh")
    text = sh.read_text(errors="replace") if sh.is_file() else ""
    exports = dict(EXPORT_RE.findall(text))
    home = SUBMIT_HOME_RE.search(text)
    cb_db, branch = _script_db(exports)
    cenv = dict(env)
    cenv.update(exports)
    cenv["SLURM_JOB_ID"] = str(row["slurm_job_id"])
    cenv["MACE_HOME"] = home.group(1) if home else str(ctx.repo)
    cenv["PYTHONPATH"] = cenv["MACE_HOME"]
    job = str(row["slurm_job_id"])
    fake.set_record(job, state="COMPLETED")
    before = _rows(db)
    cb = check_child(subprocess.run([sys.executable, str(ctx.repo / "mace" / "queue" / "manager.py"),
                                     "--max-jobs", "950", "--reserve", "50", "--max-submit", "10",
                                     "--callback-mode", "completion", "--max-recovery-attempts", "3",
                                     *(["--db-path", str(cb_db)] if cb_db else [])],
                                    env=cenv, cwd=str(jobdir), stdin=subprocess.DEVNULL, capture_output=True,
                                    text=True, timeout=deadline.left()), "the completion callback")
    fake.remove_record(job)
    after = _rows(db)
    new = sorted([r["calc_type"], _rel(work, r["input_file"]), r["status"]]
                 for cid, r in after.items() if cid not in before)
    return {"n": n, "completed": [row["calc_type"], _rel(work, row["input_file"])], "rc": cb.returncode,
            "new": new, "db": branch if cb_db is None or cb_db == db else branch + ":other",
            "messages": {"stdout": [ln for ln in cb.stdout.splitlines() if MESSAGE_RE.search(ln)],
                         "stderr": [ln for ln in cb.stderr.splitlines() if MESSAGE_RE.search(ln)]},
            "submit_home": bool(home) and home.group(1) == str(ctx.repo)}


# ---------------------------------------------------------------- artifacts

ROLE_BAD = re.compile(r"[^A-Za-z0-9._-]")


def _kind(name):
    if name.endswith((".d12", ".d3")):
        return "deck"
    if name.endswith(".sh"):
        return "script"
    if name.endswith(".workflow_metadata.json") or name == ".workflow_metadata.json":
        return "meta"
    if name.endswith("_config.json"):
        return "cfg"
    if name.endswith(".json"):              # a TAU step's tau_group.json, tau_summary.json, tau_*.json
        return "json"
    if name.endswith((".f9", ".f20")) or re.search(r"\.f\d+$", name):
        return "staged"
    return None


def _artifacts(work, wid, sequence, rc, callbacks, no_stand_in, rounds, db, status, fake, touched):
    m = ID_RE.search(wid)
    own = m.group(0) if m else None
    other = set()

    def ids(text):
        def sub(mm):
            if mm.group(0) == own:
                return "@WFID@"
            other.add(mm.group(0))
            return "@WFID_OTHER@"
        return STAMP_RE.sub("@STAMP@", CALC_STAMP_RE.sub("@CALCSTAMP@", ID_RE.sub(sub, text)))

    files = sorted(q for q in work.rglob("*") if q.is_file() and q.relative_to(work).parts[0] not in SKIP_TOP)
    rels = [q.relative_to(work).as_posix() for q in files]
    arts = {"rc.json": rc, "callbacks.json": callbacks}

    rows = _rows(db)
    calcs = []
    for r in rows.values():
        s = _settings(r)
        calcs.append({"calc_type": r["calc_type"], "status": r["status"],
                      "input": _rel(work, r["input_file"]), "output": _rel(work, r["output_file"]),
                      "work_dir": _rel(work, r["work_dir"]), "workflow_step": s.get("workflow_step"),
                      "workflow_processed": s.get("workflow_processed"),
                      "workflow_steps_generated": s.get("workflow_steps_generated"),
                      "held_reason": s.get("held_reason")})
    arts["calcs.json"] = sorted(calcs, key=lambda c: json.dumps([c["workflow_step"] or 0, c["calc_type"], c["input"],
                                                                 c], sort_keys=True))

    # the generated steps' files
    by_step = {}
    staged = {}
    for q, rel in zip(files, rels):
        sm = STEP_DIR_RE.search(rel)
        if not sm or int(sm.group(1)) < 2:
            continue
        kind = _kind(q.name)
        if kind == "staged":
            data = q.read_bytes()
            staged[rel] = ("stand-in" if data == STANDIN_F9 else "empty" if not data
                           else "sha256:" + hashlib.sha256(data).hexdigest())
            continue
        if kind is None:
            continue
        step = "s%s_%s" % (sm.group(1), ROLE_BAD.sub("_", sm.group(2).replace("+", "_")))
        by_step.setdefault((step, kind), []).append((rel, q))
    scripts = {}
    first_by_text = {}
    step_roles = {}                          # rel -> role
    for (step, kind), items in sorted(by_step.items()):
        items.sort(key=lambda it: it[0])
        for k, (rel, q) in enumerate(items, 1):
            role = "%s_%s%s" % (step, kind, "_%d" % k if len(items) > 1 else "")
            text = q.read_text(errors="replace")
            step_roles[rel] = role
            if kind == "script":
                first = first_by_text.setdefault(text, role)
                scripts[role] = first
                if first != role:
                    continue
            arts[role] = json.loads(text) if kind in ("meta", "cfg", "json") else text
    arts["scripts.json"] = scripts
    arts["staged.json"] = staged

    calls = sorted(fake.calls("sbatch"), key=lambda c: json.dumps([c.get("cwd"), c.get("argv")]))
    arts["sbatch.json"] = [{"argv": c.get("argv"), "cwd": c.get("cwd")} for c in calls]
    texts = {}
    for rel, role in step_roles.items():
        if role.split("_")[-1] == "script" or "_script_" in role:
            texts.setdefault((work / rel).read_text(errors="replace"), scripts.get(role, role))
    mapping = {}
    for i, c in enumerate(calls, 1):
        text = c.get("script_text") or ""
        cwd = _rel(work, c.get("cwd") or "")
        if text in texts:
            mapping["%d" % i] = texts[text]
        elif re.search(r"(?:^|/)step_001_", cwd or ""):
            mapping["%d" % i] = "step_001"   # item 5 pins the first step
        else:
            arts["submitted_%d.sh" % i] = text
            mapping["%d" % i] = "submitted_%d.sh" % i
    arts["submitted.json"] = mapping

    arts["status.json"] = _status_allow(status)
    arts["no_stand_in.json"] = [list(x) for x in no_stand_in]
    by_status = {}
    for r in rows.values():
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    arts["result.json"] = {"sequence": sequence, "rounds": rounds, "completions": len(callbacks),
                           "rows_by_status": dict(sorted(by_status.items()))}

    out = {}
    for k, v in arts.items():
        out[k] = json.loads(ids(json.dumps(v))) if not isinstance(v, str) else ids(v)
    out["files.json"] = {"files": sorted(ids(r) for r in rels), "wfid_other": len(other),
                         "changed_after_launch": sorted(ids(r) for r in touched)}
    return out


def _status_allow(doc):
    """workflow --status --json, allowlisted: the id, the overall state, the
    sequence, and per material and step node its state, attempts and reason."""
    if not isinstance(doc, dict):
        return {"unparsed": True}
    out = {k: doc.get(k) for k in ("workflow_id", "state", "sequence")}
    mats = {}
    for mat in doc.get("materials") or []:
        nodes = {}
        for i, node in enumerate(mat.get("nodes") or []):
            nodes[str(node.get("step") or i)] = {k: node.get(k) for k in STATUS_KEYS}
        mats[str(mat.get("material_id"))] = nodes
    out["materials"] = mats
    return out
