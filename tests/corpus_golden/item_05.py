"""Golden item 5: workflow plans written by `mace workflow --spec --write-plan --json`.

The GUI's workflow builder and the CLI write plans through this one path
(`workflow/commands.py` cmd_spec -> `workflow/spec.py` build_plan). A deck start
goes through `manual_progress.build_progress_plan`, which also writes the job
scripts; a CIF start saves a planner plan, and its first-step decks appear when
the plan is launched (`mace workflow --execute`). Each of the 9 workflow
templates is frozen for a CIF start and a deck start, with one input per
dimensionality (3D diamond, 2D hBN, 1D polyacetylene, 0D EC) from the example
suite, in two phases: `@plan` (write the plan) and `@launch` (write it, then
run the launch command under a fake SLURM). Repo-only.

No run leaves a second, unused id file in `workflow_configs/.workflow_ids/`
any more: `wfid_other` in files.json counts them, and it is 0 in every case.

A CIF start's first-step decks are launched in their sorted name order
(mace/workflow/executor.py, `generated_d12s` and the step folder), not the
filesystem's readdir order, so the plan's `generated_d12s` and the launch's
sbatch calls are pinned in the order the product writes and submits them.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

from corpus_golden.run import Case, case_id_from_path, check_child

ITEM = 5
TITLE = "workflow plans (template x CIF/deck start x plan/launch)"
MASKS = ("iso_datetime", "slurm_jobid", "cksum", "host")
ENV = {"MACE_FOLDER_SETTINGS": "none"}
TIMEOUT = 600
CORPUS = False

SUITE = Path("examples") / "suite"
INPUTS = {
    "cif": ("2-dense-3d/diamond/OPT/diamond_opt.cif", "3-slab-2d/hBN/structure/hBN.cif",
            "4-polymer-1d/polyacetylene/structure/polyacetylene.cif", "5-molecule-0d/EC/OPT/EC_opt.cif"),
    "d12": ("2-dense-3d/diamond/OPT/diamond_opt.d12", "3-slab-2d/hBN/OPT/hBN_opt.d12",
            "4-polymer-1d/polyacetylene/OPT/polyacetylene_opt.d12", "5-molecule-0d/EC/OPT/EC_opt.d12"),
}
# mace/workflow/common/constants.py WORKFLOW_TEMPLATES (test_item_05.py pins the equality)
TEMPLATES = ("basic_opt", "charge_analysis", "combined_analysis", "complete", "double_opt",
             "full_electronic", "opt_sp", "opt_sp_freq", "transport_analysis")
OTHER_HOST = "login1.cluster.example.edu"
PARTITIONS = ("PartitionName=short AllowAccounts=ALL MaxTime=2-00:00:00 State=UP Default=YES\n"
              "PartitionName=long AllowAccounts=ALL MaxTime=14-00:00:00 State=UP\n")
ASSOC_MGR = ("ClusterName=c Account=grp_x UserName=tester(5) Partition= Priority=0 ID=2\n"
             "    ParentAccount= Lineage=/grp_x/0-tester/ DefAssoc=Yes\n"
             "    MaxJobs=100(0) MaxJobsAccrue= MaxSubmitJobs=200(3) MaxWallPJ=\n")

ID_RE = re.compile(r"\d{8}_\d{6}_[0-9a-f]{4}")
STAMP_RE = re.compile(r"(?<![0-9])\d{8}_\d{6}(?![0-9])")
CALC_STAMP_RE = re.compile(r"(?<![0-9])\d{8}_\d{9}(?![0-9])")   # calc_id in .workflow_metadata.json: <date>_<HHMMSS><ms>
STEP_CONFIG_RE = re.compile(r"^workflow_.*_step_(\d+)_(.+)_config\.json$")
SCRIPT_RE = re.compile(r"^(?:submitcrystal23|submit_prop)_(.+)_(\d+)\.sh$")


def templates(ctx):
    return list(TEMPLATES)


def cases(ctx):
    for kind, rels in INPUTS.items():
        for rel in rels:
            if not (ctx.repo / SUITE / rel).is_file():
                raise FileNotFoundError("suite input missing: %s" % rel)
    out = []
    for t in templates(ctx):
        for kind in INPUTS:
            for phase in ("plan", "launch"):
                out.append(Case(case_id_from_path("%s-%s" % (t, kind), phase), "repo",
                                {"template": t, "kind": kind, "phase": phase},
                                # a CIF start converts its CIFs with ase at launch (CI's 3.11 job has none)
                                requires=("ase",) if kind == "cif" and phase == "launch" else ()))
    return out


# ---------------------------------------------------------------- environment

def _setup(ctx):
    """Fake SLURM and modules first on PATH (as item 4's `other` setup)."""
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


def _run(ctx, env, argv, stdin):
    return check_child(subprocess.run([sys.executable, str(ctx.repo / "mace_cli"), "--no-banner", *argv],
                                      env=env, cwd=str(ctx.workdir), input=stdin, capture_output=True, text=True,
                                      timeout=TIMEOUT - 60), "mace %s" % argv[0])


# ---------------------------------------------------------------- produce

# Folders of the harness and the fake tools next to the case's own files.
SKIP_TOP = {"fs", "fm", "home", "xdg_config", "xdg_cache", "xdg_state", "xdg_data", "tmp",
            "queue_state", "gui_history", "spec.json"}


def produce(case, ctx):
    p = case.params
    kind, phase = p["kind"], p["phase"]
    work = Path(ctx.workdir)
    (work / "in").mkdir()
    names = []
    for rel in INPUTS[kind]:
        src = ctx.repo / SUITE / rel
        (work / "in" / src.name).write_bytes(src.read_bytes())
        names.append("in/" + src.name)
    (work / "spec.json").write_text(json.dumps(
        {"version": 1, "inputs": {"type": kind, "files": names}, "template": p["template"]}))
    env, fake = _setup(ctx)
    before = {q for q in work.rglob("*") if q.is_file()}
    r1 = _run(ctx, env, ["workflow", "--spec", "spec.json", "--write-plan", "--json"], "")
    rc = {"plan_rc": r1.returncode, "launch_rc": None}
    stderr = r1.stderr
    try:
        doc = json.loads(r1.stdout)
    except ValueError:
        doc = {"unparsed_stdout": r1.stdout[-2000:]}
    if phase == "launch" and isinstance(doc.get("launch"), list):
        r2 = _run(ctx, env, [str(a) for a in doc["launch"][1:]], "y\n" * 20)
        rc["launch_rc"] = r2.returncode
        stderr += r2.stderr
    if r1.returncode != 0 or (rc["launch_rc"] or 0) != 0:
        rc["stderr_tail"] = stderr.strip().splitlines()[-6:]
    return _artifacts(ctx, doc, rc, fake, before)


def _role(rel, name):
    """The artifact role of a written file, or None (listed in files.json only)."""
    parts = rel.split("/")
    if any(x.startswith(".mace_context_") for x in parts):
        return "context_config.json" if name == "context_config.json" else None
    if name == "WORKFLOW_MONITORING.md":
        return "monitoring.md"
    if "workflow_temp" in parts and name.endswith("_cif_config.json"):
        return "temp_cif_config.json"
    sc = STEP_CONFIG_RE.match(name)
    if sc and "step_configs" in parts:
        return "step_config_%s_%s.json" % (sc.group(1), sc.group(2).replace("+", "_"))
    if "workflow_configs" in parts:
        if name.startswith("workflow_plan_workflow_") and name.endswith("_updated.json"):
            return "plan_updated.json"
        if name.startswith("workflow_plan_") and name.endswith(".json") and parts[-2] == "workflow_configs":
            return "plan.json"
        if name == "spec.json" and parts[-2].startswith("spec_"):
            return "spec_copy.json"
        if name == "cif_conversion_config.json":
            return "cif_conversion_config.json"
    return None


FIRST_STEP_RE = re.compile(r"(?:^|/)workflow_outputs/[^/]+/step_001_[^/]+/(.+)$")
ROLE_BAD = re.compile(r"[^A-Za-z0-9._-]")


def _step_role(rel):
    """deck_<path>.d12 / launch_<path>.sh / meta_<path>.json for a first-step file."""
    m = FIRST_STEP_RE.search(rel)
    if not m:
        return None
    sub = ROLE_BAD.sub("_", m.group(1).replace("/", "__"))
    if rel.endswith(".d12"):
        return "deck_" + sub
    if rel.endswith(".sh"):
        return "launch_" + sub
    if rel.endswith(".json"):
        return "meta_" + sub.lstrip(".") if sub.lstrip(".") else None
    return "step_" + sub


def _artifacts(ctx, doc, rc, fake, before):
    work = Path(ctx.workdir)
    wf = str(doc.get("workflow_id", ""))
    m = ID_RE.search(wf)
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
    rels = {q: q.relative_to(work).as_posix() for q in files}
    arts = {"rc.json": rc, "stdout.json": doc}
    stored = {}                              # role -> text
    mace_scripts = {}                        # relative path -> role
    for q, rel in rels.items():
        name = q.name
        if name == "materials.db" or name.endswith(".lock"):
            continue
        sm = SCRIPT_RE.match(name)
        if sm and "workflow_outputs" not in rel:
            role = "script_%s_%s.sh" % (sm.group(1).lower().replace("+", "_"), sm.group(2))
            if "/.mace_context_" in "/" + rel:
                mace_scripts[rel] = role
            else:
                stored[role] = q.read_text()
            continue
        role = _role(rel, name) or _step_role(rel)
        if role:
            arts[role] = json.loads(q.read_text()) if role.endswith(".json") else q.read_text()
    arts.update(stored)
    if mace_scripts:
        arts["context_scripts.json"] = {role: stored.get(role) == (work / rel).read_text()
                                        for rel, role in sorted(mace_scripts.items(), key=lambda kv: kv[1])}
    if rc["launch_rc"] is not None:
        calls = fake.calls("sbatch")                 # in submission order
        arts["sbatch.json"] = [{"argv": c.get("argv"), "cwd": c.get("cwd")} for c in calls]
        by_text = {}
        for role, text in arts.items():
            if isinstance(text, str) and role.endswith(".sh"):
                by_text.setdefault(text, role)
        mapping = {}
        for i, c in enumerate(calls, 1):
            text = c.get("script_text") or ""
            if text in by_text:
                mapping["%d" % i] = by_text[text]
            else:
                arts["submitted_%d.sh" % i] = text
                mapping["%d" % i] = "submitted_%d.sh" % i
        arts["submitted.json"] = mapping
    out = {}
    for k, v in arts.items():
        out[k] = json.loads(ids(json.dumps(v))) if not isinstance(v, str) else ids(v)
    out["files.json"] = {"files": sorted(ids(r) for q, r in rels.items()), "wfid_other": len(other)}
    return out
