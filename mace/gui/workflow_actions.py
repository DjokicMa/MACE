"""The Workflows view's actions (GUI_WORKFLOW_DESIGN.md sections 4.7 and 5,
Phase 5). Each one is a CLI command run in the workflow's folder, with the
environment ``mace gui`` was started with; the GUI changes nothing itself:

* Pause / Resume / Cancel: ``mace workflow --pause|--resume|--cancel ID --json``.
  Cancel first runs ``--cancel ID --json`` without ``--yes`` (the CLI lists
  the jobs it would scancel and changes nothing); the confirmation sends that
  list back, and only when the CLI still lists exactly those jobs does it run
  ``--cancel ID --yes --json``.
* Recover (one failed step): ``mace recover --db DB --calc-id ID --dry-run
  --json``, then, with the preview's single-use id, the same with ``--yes``.
* Process now (a step whose completion step never ran):
  ``mace workflow --process ID --json``.
* Clone: the builder's draft of an existing workflow, from the draft the
  builder saved next to its spec (``builder_draft.json``), else the spec as
  launched (``workflow_configs/spec_<id>/spec.json``), else the plan (a
  workflow started with ``mace submit --progress``). Read only.

Pause only writes the control file, so it is allowed while MACE GUI is open
to the network; Resume, Cancel, Recover and Process now change SLURM's
state and are refused there.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mace.workflow import control as wf_control
from mace.workflow import status as wf_status

from . import submit as sub
from . import workflow as wf

ACTIONS = ("pause", "resume", "cancel")
RECOVER_TTL_S = 1800
FAILED = ("failed", "error", "timeout")
DRAFT_NAME = "builder_draft.json"
DRAFT_MAX = 2_000_000
CLONE_RESOURCES = ("ntasks", "walltime", "memory", "memory_per_cpu", "constraint", "exclude")
# a draft's keys of the spec it was opened or cloned from (workflow_build.spec_files writes them back)
DRAFT_SPEC_KEYS = ("description", "version", "inputs_directory", "magnetic_spec")
NETWORK = "is turned off while MACE GUI is open to the network"
_LOCK = threading.Lock()


# ------------------------------------------------------------------ helpers
def target(root: Path, folder_rel: Optional[str], workflow_id: Optional[str]) -> Tuple[Path, str, Dict[str, Any]]:
    """(folder, workflow id, plan) a request names; 400 for a bad id, 403
    outside the served folder, 404 when that folder has no such plan."""
    wid = wf.check_id(workflow_id)
    folder = wf.folder_of(root, folder_rel)
    if wid not in wf_status.plan_files(folder):
        raise FileNotFoundError(f"No plan of {wid} in {folder_rel or 'this folder'}/workflow_configs")
    return folder, wid, wf_status.load_plan(folder, wid) or {}


def held(folder: Path, wid: str) -> Optional[str]:
    state = wf_control.state_of(wf_control.read_control(folder, wid))
    return state if state in wf_control.HOLD_STATES else None


def run_cli(st, folder: Path, argv: List[str], ctx=None) -> Tuple[int, Dict[str, Any], str]:
    """``mace ARGV`` in ``folder`` (no time limit, not stopped halfway):
    (exit code, the JSON document it printed, its log). A file its database names outside the open folder is not read
    (``recover_env``)."""
    from . import clirun
    from .recover import json_tail, recover_env
    r = clirun.run(sub.mace_argv(*argv), folder, ctx, timeout=None, env=recover_env(st.root),
                   nice=False, cancelable=False)
    try:
        doc = json_tail(r.stdout)
    except ValueError:
        doc = {"ok": False, "error": ((r.stderr or r.stdout).strip()[-800:] or f"mace {argv[0]} printed nothing")}
    if not isinstance(doc, dict):
        doc = {"ok": False, "error": "unexpected answer"}
    return r.returncode, doc, (r.stdout + r.stderr)[-6000:]


def after_change(st) -> None:
    """Jobs were submitted or canceled: the Jobs panel and every Workflows
    view see it now, not at the next poll."""
    jobs = getattr(st, "jobs", None)
    if jobs is not None:
        try:
            jobs.own.get(fresh="force")
            jobs.kick()
        except Exception:
            pass
    watcher = getattr(st, "workflows", None)
    if watcher is not None:
        try:
            watcher.touch()
            watcher.check(force=True)
        except Exception:
            pass


# ------------------------------------------------------------------ pause / resume / cancel
def control(st, folder: Path, wid: str, action: str, body: Dict[str, Any], network: bool, ctx=None) -> Dict[str, Any]:
    if action in ("pause", "resume"):
        argv = ["workflow", f"--{action}", wid, "--json"]
        _rc, doc, log = run_cli(st, folder, argv, ctx)
        if action == "resume":
            after_change(st)
        else:
            after_change_light(st)
        return {**doc, "argv": ["mace", *argv]}
    # cancel: the list the CLI would scancel, then exactly that list
    list_argv = ["workflow", "--cancel", wid, "--json"]
    run_argv = ["workflow", "--cancel", wid, "--yes", "--json"]
    _rc, listed, _log = run_cli(st, folder, list_argv, ctx)
    if not listed.get("confirm"):
        return {**listed, "argv": ["mace", *list_argv]}
    jobs = listed.get("jobs") or []
    if not body.get("confirm"):
        return {"ok": True, "confirm": True, "workflow_id": wid, "jobs": jobs, "squeue": bool(listed.get("squeue")),
                "argv": ["mace", *list_argv], "run_argv": ["mace", *run_argv]}
    want = body.get("jobs")
    if not isinstance(want, list) or not all(isinstance(x, (str, int)) for x in want):
        raise sub.SubmitError("jobs is the list of job ids you confirmed")
    if sorted(str(x) for x in want) != sorted(str(j.get("job_id")) for j in jobs):
        return {"ok": False, "changed": True, "workflow_id": wid, "jobs": jobs, "squeue": bool(listed.get("squeue")),
                "error": "The workflow's jobs changed since you looked: check the list again.",
                "run_argv": ["mace", *run_argv]}
    _rc, doc, _log = run_cli(st, folder, run_argv, ctx)
    after_change(st)
    return {**doc, "argv": ["mace", *run_argv]}


def after_change_light(st) -> None:
    watcher = getattr(st, "workflows", None)
    if watcher is not None:
        try:
            watcher.touch()
            watcher.check(force=True)
        except Exception:
            pass


def process(st, folder: Path, wid: str, ctx=None) -> Dict[str, Any]:
    argv = ["workflow", "--process", wid, "--json"]
    _rc, doc, _log = run_cli(st, folder, argv, ctx)
    if doc.get("steps_started"):
        after_change(st)
    return {**doc, "argv": ["mace", *argv]}


# ------------------------------------------------------------------ recover one step
def _store(st) -> Dict[str, Dict[str, Any]]:
    with _LOCK:
        if not hasattr(st, "wf_recover_previews"):
            st.wf_recover_previews = {}
        now = time.time()
        for k in [k for k, v in st.wf_recover_previews.items() if now - v["at"] > RECOVER_TTL_S]:
            st.wf_recover_previews.pop(k, None)
        return st.wf_recover_previews


def recover_argv(folder: Path, wid: str, plan: Dict[str, Any], calc_id: Any) -> List[str]:
    """``recover --db DB --calc-id ID`` for a failed calculation of this
    workflow (400 for anything else)."""
    cid = str(calc_id or "").strip()
    db = wf_status.database_of(folder, wid, plan)
    rows = wf_status.read_rows(db, wid) if db is not None else []
    row = next((r for r in rows if str(r.get("calc_id")) == cid), None)
    if not cid or row is None or str(row.get("status") or "").lower() not in FAILED:
        raise sub.SubmitError(f"{cid[:80] or 'that'} is not a failed step of {wid}")
    try:
        db_arg = db.resolve().relative_to(folder.resolve()).as_posix()
    except ValueError:
        db_arg = str(db)
    return ["recover", "--db", db_arg, "--calc-id", cid]


def recover_preview(st, folder: Path, wid: str, base: List[str], gen: Any, network: bool, ctx=None) -> Dict[str, Any]:
    argv = base + ["--dry-run", "--json"]
    run_argv = base + ["--yes", "--json"]
    from .recover import remember_preview          # the Jobs panel's Recover answers the same way
    _rc, doc, log = run_cli(st, folder, argv, ctx)
    if "entries" not in doc:
        raise sub.SubmitError("mace recover gave no plan: " + str(doc.get("error") or log[-600:]))
    return remember_preview(_store(st), "wfrec-", gen, doc, argv, run_argv, network, folder=str(folder), wid=wid)


def take_recover(st, pid: str, gen: Any) -> Dict[str, Any]:
    """The preview a run names (single use), refused when it is unknown,
    old, of another folder generation, or its workflow is held now."""
    p = _store(st).pop(str(pid or ""), None)
    if p is None or str(p["gen"]) != str(gen):
        raise sub.SubmitConflict("This preview is no longer current: preview again")
    state = held(Path(p["folder"]), p["wid"])
    if state:
        raise sub.SubmitConflict(f"The workflow is {state}: resume it first (a {state} workflow submits no "
                                 "recovery job)")
    return p


def recover_run(st, p: Dict[str, Any], include_stale: bool, ctx=None) -> Dict[str, Any]:
    from .recover import run_argv_of
    argv = run_argv_of(p, include_stale)
    rc, doc, log = run_cli(st, Path(p["folder"]), argv, ctx)
    res = doc.get("results", [])
    if any(x.get("status") == "submitted" for x in res):
        after_change(st)
    return {"argv": ["mace", *argv], "text": doc.get("text", "") or ("" if res else log[-3000:]), "results": res,
            "exit": rc}


# ------------------------------------------------------------------ clone
def _inside(root: Path, p: Any) -> Optional[Path]:
    try:
        q = Path(str(p)).resolve()
        q.relative_to(root.resolve())
        return q
    except (ValueError, OSError, TypeError):
        return None


def _read_json(p: Optional[Path]) -> Optional[Dict[str, Any]]:
    if p is None or not p.is_file():
        return None
    try:
        if p.stat().st_size > DRAFT_MAX:
            return None
        v = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    return v if isinstance(v, dict) else None


def _copy_label(label: Any) -> str:
    base = str(label or "").strip() or "workflow"
    return (base[:59] + "-copy") if len(base) > 59 else base + "-copy"


def _step_resources(cfg: Dict[str, Any]) -> Dict[str, Any]:
    res = ((cfg.get("slurm_config") or {}).get("resources")) or cfg.get("resources") or {}
    out = {k: res[k] for k in CLONE_RESOURCES if res.get(k) not in (None, "")}
    if "memory" in out and "memory_per_cpu" in out:
        out.pop("memory_per_cpu" if res.get("mem_form") != "mem_per_cpu" else "memory")
    return out


def clone(root: Path, folder: Path, wid: str, plan: Dict[str, Any], with_draft: bool = True) -> Dict[str, Any]:
    """{available, source: builder|spec|plan, kind, targets, draft, notes}
    or {available: False, reason}: the builder pre-filled from this
    workflow. Only files inside the served folder are read."""
    from mace.workflow.spec import spec_dir
    root = Path(root).resolve()
    seq = list(plan.get("workflow_sequence") or [])
    from mace.utils.recorded_files import may_open
    spec = spec_dir(folder, wid) / "spec.json"
    launched = _read_json(spec) if may_open(spec) else None
    meta = plan.get("spec") if isinstance(plan.get("spec"), dict) else {}
    src = _inside(root, meta.get("source")) if meta.get("source") else None
    saved = _read_json(src.parent / DRAFT_NAME) if src is not None else None
    kind = (launched or {}).get("inputs", {}).get("type") or plan.get("input_type")
    if kind not in ("cif", "d12"):
        return {"available": False, "reason": "The plan does not say whether it starts from CIF or .d12 files."}
    if launched:
        files = list((launched.get("inputs") or {}).get("files") or [])
        seq = list(launched.get("sequence") or seq)
    else:
        files = list(((plan.get("input_files") or {}).get(kind)) or [])
    if not files or not seq:
        return {"available": False, "reason": "The plan names no structures or no steps."}
    targets, missing, given = [], [], {}
    for f in files:
        f, name = (f.get("file"), f.get("name")) if isinstance(f, dict) else (f, None)      # a CIF named in the spec
        p = _inside(root, f if Path(str(f)).is_absolute() else folder / str(f))   # a 1.1.5 plan: relative
        if p is None or not p.is_file():
            missing.append(Path(str(f)).name)
        else:
            targets.append(p.relative_to(root).as_posix())
            if name:
                given[targets[-1]] = name
    if missing:
        return {"available": False, "reason": f"Its structures are not in this folder any more: "
                                              f"{', '.join(missing[:5])}{'…' if len(missing) > 5 else ''}"}
    label = (launched or {}).get("label") or plan.get("label")
    out: Dict[str, Any] = {"available": True, "kind": kind, "targets": targets, "notes": [],
                           **({"names": given} if given else {})}
    if saved is not None and isinstance(saved.get("sequence"), list) and list(saved["sequence"]) == seq:
        out["source"] = "builder"
        if not with_draft:
            return out
        draft = {k: saved[k] for k in ("template", "sequence", "steps", "execution", *DRAFT_SPEC_KEYS) if k in saved}
        _seed_saved(draft, kind)
        out["draft"] = {**draft, "label": _copy_label(saved.get("label") or label), "labelAuto": False}
        return out
    if launched:
        out["source"] = "spec"
        if with_draft:
            out["draft"], out["notes"] = _draft_of_spec(root, launched, seq, folder, wid, label)
        return out
    out["source"] = "plan"
    out["notes"] = ["Started from the command line without a spec: the structures, steps and job sizes are "
                    "copied; each step's calculation settings start from MACE's defaults. Check them in Settings."]
    if with_draft:
        steps: Dict[str, Any] = {}
        for i, t in enumerate(seq):
            key = f"{t}_{i + 1}"
            cfg = (plan.get("step_configurations") or {}).get(key) or {}
            res = _step_resources(cfg)
            if res:
                steps[key] = {"resources": res}
            if cfg.get("code"):
                # another code's step (a version 2 plan): its code and the options it was given
                steps.setdefault(key, {})["code"] = cfg["code"]
                if isinstance(cfg.get("options"), dict) and cfg["options"]:
                    steps[key]["options"] = dict(cfg["options"])
        mj = (plan.get("execution_settings") or {}).get("max_concurrent_jobs")
        ex = {"max_jobs": str(mj)} if isinstance(mj, int) and mj != 200 else {}
        if (plan.get("execution_settings") or {}).get("auto_progression") is False:
            ex["auto_progression"] = False
        tmpl = _template_of(seq)
        out["draft"] = {"template": tmpl, "sequence": seq, "steps": steps, "execution": ex,
                        "label": _copy_label(label), "labelAuto": False}
    return out


SPEC_MAX = 2_000_000
OUTSIDE_FILE = "the spec names a file outside the served folder: {name}"
STUDY_INPUTS = ("the spec starts from magnetic studies MACE wrote, which New Workflow does not show; run it with "
                "mace workflow --spec")
OUTSIDE_INPUTS = "the spec's structures are outside the served folder: {names}"


def open_spec(root: Path, path: Path) -> Dict[str, Any]:
    """Open Workflow Spec…: the builder's draft of the spec file ``path`` (inside the served folder; the route
    resolves it), in workflow/clone's shape {available: True, source: "file", kind, targets, draft, notes}, or
    {available: False, reason}. The spec is read as ``mace workflow --spec`` reads it (``spec.load_spec``), so it
    is accepted or refused with the CLI's words; first, a structure, folder or settings file it names outside the
    served folder is refused and never read. Read only."""
    from mace.workflow import spec as S
    from mace.workflow.common.constants import WORKFLOW_TEMPLATES
    root = Path(root).resolve()
    if path.suffix.lower() != ".json":
        return {"available": False, "reason": f"{path.name} is not a workflow spec (a .json file)"}
    try:
        too_big = path.stat().st_size > SPEC_MAX
        raw = None if too_big else json.loads(path.read_text())
    except (OSError, ValueError):
        raw = None                         # load_spec says why, in the CLI's words
        too_big = False
    if too_big:
        return {"available": False, "reason": f"{path.name} is larger than a workflow spec can be"}
    base = path.resolve().parent
    if isinstance(raw, dict):
        inputs = raw.get("inputs") if isinstance(raw.get("inputs"), dict) else {}
        named = inputs.get("files") if isinstance(inputs.get("files"), list) else []
        if inputs.get("directory") is not None and inputs.get("files") is None:
            named = [inputs["directory"]]
        named = [f.get("file") if isinstance(f, dict) else f for f in named]
        rule = inputs.get("magnetic")
        studies = rule.get("studies") if isinstance(rule, dict) else None
        named += studies if isinstance(studies, list) else []
        out_in = [str(f) for f in named if _inside(root, base / str(f)) is None]
        if out_in:
            return {"available": False, "reason": OUTSIDE_INPUTS.format(names=", ".join(out_in[:5]))}
        for e in (raw.get("steps") or {}).values() if isinstance(raw.get("steps"), dict) else ():
            sf = e.get("settings_file") if isinstance(e, dict) else None
            if sf not in (None, "") and _inside(root, base / str(sf)) is None:
                return {"available": False, "reason": OUTSIDE_FILE.format(name=sf)}
    try:
        spec = S.load_spec(path)
    except S.SpecError as e:
        # the CLI's words, its paths named inside the served folder (as the GUI names every file)
        return {"available": False, "reason": str(e).replace(f"{root}/", "")}
    if not spec["inputs"]["files"] or "studies" in (spec["inputs"].get("magnetic") or {}):
        return {"available": False, "reason": STUDY_INPUTS}
    targets, given = [], {}
    for f in spec["inputs"]["files"]:
        p = _inside(root, f)
        if p is None:          # a link inside the folder that leads out of it
            return {"available": False, "reason": OUTSIDE_INPUTS.format(names=Path(f).name)}
        targets.append(p.relative_to(root).as_posix())
        name = (spec.get("_given") or {}).get(str(f))
        if name:
            given[targets[-1]] = name
    seq = raw.get("sequence") if isinstance(raw.get("sequence"), list) else None
    seq = [str(x) for x in (seq or WORKFLOW_TEMPLATES[raw["template"]])]
    if set(raw.get("steps") or {}) - {f"{t}_{i + 1}" for i, t in enumerate(seq)}:
        # the spec sets a step MACE puts in itself (a TAU before a TRANSPORT, an OPT before a FREQ of another code):
        # the builder's chain names that step, so its settings stay
        seq, given_steps = list(spec["sequence"]), S.named_steps(raw)
        raw = {**{k: v for k, v in raw.items() if k != "template"}, "sequence": seq, "steps": given_steps}
    draft, notes = _draft_of_spec(root, raw, seq, base, None, raw.get("label"), spec_base=base, opened=True)
    return {"available": True, "source": "file", "kind": spec["inputs"]["type"], "targets": targets,
            "draft": draft, "notes": notes, "file": path.relative_to(root).as_posix(),
            **({"names": given} if given else {})}


def _template_of(seq: List[str]) -> Optional[str]:
    from mace.workflow.common.constants import WORKFLOW_TEMPLATES
    return next((n for n, s in WORKFLOW_TEMPLATES.items() if list(s) == list(seq)), None)


def _draft_of_spec(root: Path, spec: Dict[str, Any], seq: List[str], folder: Path, wid: Optional[str],
                   label: Any, spec_base: Optional[Path] = None,
                   opened: bool = False) -> Tuple[Dict[str, Any], List[str]]:
    """The builder's draft of a spec: the one conversion Clone (a launched spec's copy) and Open Workflow Spec…
    (``opened``: a spec file, ``spec_base`` its folder, its label as written) share. Each step's settings become its
    form's fields (``spec_step``), so the form shows what is written; its overrides, settings file and note are also the
    step's ``kept`` entry, which ``workflow_build.spec_files`` writes back unchanged until one of those fields is
    changed, and then only the changed field's keys are new. The spec's description, ``execution.walltime``, its
    version 2, its Magnetic order rule and an inputs ``directory`` are kept where the spec put them."""
    from mace.workflow.spec import spec_dir
    notes: List[str] = []
    steps: Dict[str, Any] = {}
    names: Dict[str, str] = {}             # settings file name -> its text (one name per text in the draft)
    ex_in = spec.get("execution") or {}
    inputs = spec.get("inputs") if isinstance(spec.get("inputs"), dict) else {}
    kind = "d12" if inputs.get("type") == "d12" else "cif"
    for i, t in enumerate(seq):
        key = f"{t}_{i + 1}"
        e = (spec.get("steps") or {}).get(key) or {}
        s: Dict[str, Any] = {}
        res = {k: v for k, v in (e.get("resources") or {}).items() if v not in (None, "")}
        if res:
            s["resources"] = res
        # a version 2 spec: the step's code, its options and its edge's answers, as written
        if e.get("code"):
            s["code"] = e["code"]
            if isinstance(e.get("options"), dict) and e["options"]:
                s["options"] = json.loads(json.dumps(e["options"]))
        if isinstance(e.get("handoff"), dict) and e["handoff"]:
            s["handoff"] = dict(e["handoff"])
        kept = {k: json.loads(json.dumps(e[k])) for k in ("overrides", "settings_file", "note")
                if e.get(k) not in (None, "", {})}
        files: Dict[str, str] = {}
        if e.get("settings_file"):
            text = None
            sf = Path(str(e["settings_file"]))
            first = _inside(root, sf if sf.is_absolute() or spec_base is None else Path(spec_base) / sf)
            # a launched spec's copy of the file (apply_spec), when the workflow is known
            copied = _inside(root, spec_dir(folder, wid) / f"{key}_config.json") if wid else None
            for cand in (first, copied):
                if cand is not None and cand.is_file():
                    try:
                        text = cand.read_text() if cand.stat().st_size <= DRAFT_MAX else None
                    except OSError:
                        text = None
                    if text:
                        break
            if text:
                # an opened spec's relative name as written (a subfolder too); else the file's own name
                name = sf.as_posix() if opened and not sf.is_absolute() and ".." not in sf.parts else sf.name
                if names.get(name, text) != text:
                    name = f"{key.replace('+', '_')}_{sf.name}"
                names[name] = text
                kept["settings_file"] = name
                files[name] = text
            else:
                kept.pop("settings_file", None)
                notes.append(f"{key}: its settings file is not copied; set its settings again in Settings.")
        if kept:
            s.update(spec_step(kept, files, t, i, kind))
        if s:
            steps[key] = s
    ex: Dict[str, Any] = {}
    # an opened spec's own cap; a launched spec's copy from before 1.2.0 wrote 200 for "not set"
    if isinstance(ex_in.get("max_jobs"), int) and (opened or ex_in["max_jobs"] != 200):
        ex["max_jobs"] = str(ex_in["max_jobs"])
    if ex_in.get("job_arrays") and ex_in["job_arrays"].get("first_step", True):
        ex["array"] = True
        if (ex_in["job_arrays"] or {}).get("max_running"):
            ex["max_running"] = str(ex_in["job_arrays"]["max_running"])
    if ex_in.get("auto_progression") is False:
        ex["auto_progression"] = False
    if ex_in.get("guessp_restart") is True:
        ex["guessp_restart"] = True
    if isinstance(ex_in.get("walltime"), str) and ex_in["walltime"]:
        ex["walltime"] = ex_in["walltime"]             # the spec's one time limit, not each step's
    # an opened spec keeps its label and names a template only when it does; a copy is "<label>-copy"
    draft = {"template": spec.get("template") or (None if opened else _template_of(seq)), "sequence": seq,
             "steps": steps, "execution": ex, "label": str(label or "") if opened else _copy_label(label),
             "labelAuto": False}
    if isinstance(spec.get("description"), str) and spec["description"]:
        draft["description"] = spec["description"]
    if spec.get("version") == 2:
        draft["version"] = 2
    if isinstance(spec.get("inputs"), dict) and spec["inputs"].get("directory") is not None \
            and spec["inputs"].get("files") is None:
        draft["inputs_directory"] = True
    _magnetic_of_spec(inputs, (spec.get("steps") or {}).get(f"{seq[0]}_1") or {}, draft, f"{seq[0]}_1")
    return draft, notes


def _magnetic_of_spec(inputs: Dict[str, Any], entry: Dict[str, Any], draft: Dict[str, Any], key: str) -> None:
    """The spec's Magnetic order rule (``inputs.magnetic``) as the first step's Magnetic order rows, with its
    ``magnetic_choice`` ("Continue with"); ``magnetic_spec`` holds both as the spec has them, written back unchanged
    while those rows are (``workflow_build.spec_files``)."""
    rule = inputs.get("magnetic")
    if not isinstance(rule, dict) or not rule:
        return
    answers = {f"magnetic.{k}": v for k, v in rule.items()}
    draft["magnetic_spec"] = {"rule": rule, "answers": answers}
    choice = entry.get("magnetic_choice")
    if entry.get("code"):                       # another code's form has no such rows: the rule goes along as it is
        if isinstance(choice, dict):
            draft["magnetic_spec"]["choice"] = choice
        return
    s = draft["steps"].setdefault(key, {})
    s["answers"] = {**(s.get("answers") or {}), **answers}
    if isinstance(choice, dict):
        shown = {"rule": "within", "within_mev": choice["within_mev"]} if choice.get("within_mev") is not None \
            else {"rule": choice.get("rule")}
        s["magnetic_choice"] = shown
        draft["magnetic_spec"].update(choice=choice, shown=shown)


def spec_step(entry: Dict[str, Any], files: Dict[str, str], calc_type: str, i: int, kind: str) -> Dict[str, Any]:
    """The draft fields of a step whose spec entry (its overrides, settings file and note) is ``entry``: the settings
    its form shows (``workflow_spec_step.of_entry``) and ``kept``, the entry itself with those settings as ``seed``."""
    from . import workflow_build as wb
    from . import workflow_spec_step as ss
    base = wb.base_type(calc_type)
    form = "tau" if base == "TAU" else "module" if base in wb.MODULE_STEP_TYPES else wb.calc_kind(calc_type)
    fields = ss.of_entry(entry, base, form, first_cif=i == 0 and kind == "cif")
    out = json.loads(json.dumps(fields))
    fn = (fields.get("answers") or {}).get("functional")
    if fn:
        # no use_dispersion: the step keeps its parent's D3 (the engine and opt2d12 do the same)
        out["method"] = {"functional": fn}
        if "dispersion" in fields["answers"]:
            out["method"]["dispersion"] = fields["answers"]["dispersion"] == "Yes"
    more = ss.not_in_form(entry) if form == "d12" and i > 0 else {}
    out["kept"] = {"entry": entry, "files": files, "seed": fields, "labels": ss.labels(entry, fields),
                   **({"more": more} if more else {})}
    return out


def _seed_saved(draft: Dict[str, Any], kind: str) -> None:
    """A builder draft saved before a spec's settings were the form's own: its ``kept`` steps get them (their Settings
    were never changed there, or ``kept`` would be gone)."""
    seq = draft.get("sequence") or []
    steps = draft.get("steps") if isinstance(draft.get("steps"), dict) else {}
    for i, t in enumerate(seq):
        s = steps.get(f"{t}_{i + 1}")
        k = s.get("kept") if isinstance(s, dict) else None
        if isinstance(k, dict) and isinstance(k.get("entry"), dict) and "seed" not in k:
            for x in ("settings_text", "from_clone", "answers", "method"):
                s.pop(x, None)
            s.update(spec_step(k["entry"], k.get("files") or {}, t, i, kind))


def clone_info(root: Path, folder: Path, wid: str) -> Dict[str, Any]:
    """What the Clone button shows: available (and from where) or why not."""
    try:
        plan = wf_status.load_plan(folder, wid) or {}
        info = clone(root, folder, wid, plan, with_draft=False)
    except Exception as exc:              # never breaks the status view
        return {"available": False, "reason": f"The plan could not be read: {exc}"}
    return {k: info[k] for k in ("available", "source", "reason") if k in info}


def ui_draft_file(ui_draft: Any) -> Optional[str]:
    """The builder's own draft, saved next to the spec it wrote (Clone
    reopens it exactly); None when there is none. The CLI never reads it."""
    if ui_draft is None:
        return None
    if not isinstance(ui_draft, dict):
        raise sub.SubmitError("ui_draft is the builder's draft (an object)")
    keep = {k: ui_draft[k] for k in ("label", "template", "sequence", "steps", "execution", *DRAFT_SPEC_KEYS)
            if k in ui_draft}
    text = json.dumps(keep, indent=2, default=str) + "\n"
    if len(text) > DRAFT_MAX:
        raise sub.SubmitError("the builder's draft is too large")
    return text
