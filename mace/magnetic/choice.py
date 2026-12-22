"""The choice among the orderings of a workflow's structure (MAG-SPEC §12.4): which ordering goes on after the
screening step, the one file that holds that decision, and the gate of the workflow engine that makes it.

``decide`` is the decision itself, pure: it takes the last run of each screening branch (finished: the gate never
asks it while something holds the choice) and returns the decision in the schema of the file. Its order and its
candidates are ``mace.properties.rows.select_orderings``'s (the runs ranked by ``rows.ordering_rank``), so the
workflow's automatic choice and "Continue With... lowest" (the card, ``mace database --action orderings --select``)
choose the same ordering from the same runs: a tie goes to the first by ordering id, and a run that reached another
listed ordering's pattern whose own run did not keep it is not selected. What a run stands for is
``mace.magnetic.states.counts_as``'s answer. ``write`` puts a decision in ``magnetic_choice.json`` beside the study
file (canonical JSON, written whole to a temporary name in the same folder and renamed); ``load`` reads it back.

A branch run, as ``decide`` reads it (a mapping): ``branch`` (the branch number), ``id`` (the ordering's id),
``calc_id``, ``status``, ``error_type``, ``energy_ev_per_fu`` (the stored total energy, corrected when stored so,
per formula unit of the run's own cell), ``kmesh`` (the stored mesh), ``kdensity`` (``rows._kdensity``'s length),
``order`` (the class that was set), ``state`` and ``kept`` (the stored state reached and whether the order was
kept), ``intended``, ``reached``, ``multiple`` and ``fingerprint`` (the stored details), ``elements`` (the magnetic
sites' elements), ``code``, ``method`` (the method fingerprint), ``settings`` (the numerical settings the runs must
share) and ``default_nm`` (the Nonmagnetic run the rule added by default, which never holds or blocks the choice).

The engine's part (``gates``, ``gate``, ``sweep``, ``may_finish``, ``start_for``, ``choose``) and the reading for
the status (``read``) work on a gated structure of a plan only (``plan["magnetic"]["structures"][<name>]["gated"]``);
the engine asks them only for a plan with ``plan["magnetic"]``.

Standard library at import; ``mace.magnetic.states``, ``mace.properties.rows``, the failure sentences, the database
and the recovery code inside the functions.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["SCHEMA", "FILE", "decide", "write", "load", "gates", "gate", "sweep", "read", "recovery_pending",
           "start_for", "choose", "may_finish", "decision_of"]

SCHEMA = "mace.magnetic-choice/1"
#: the decision file, beside the study file in ``step_001_<TYPE>/<run name>/``
FILE = "magnetic_choice.json"
#: the rules a gated structure has (``"all"`` is never gated)
RULES = ("lowest",)
IF_LOWEST_CHANGED = ("continue", "hold")
#: a branch's last row in one of these ended without a result for a reason that says something about the run
FAILED = ("failed", "timeout", "error")
#: canceled by you: says nothing about the ordering
CANCELED = ("cancelled", "canceled")  # british-ok: status value
#: a row in one of these will not change on its own (the engine's FINISHED_STATUSES)
FINISHED = ("completed", "failed", "resubmitted", "error", "timeout", "cancelled", "canceled")  # british-ok
#: what a later step of a gated structure says while no decision exists
WAITS = "waits for the choice among the orderings"
#: the refusal the gate stores, once, when the chosen branch's next step wrote no input
NO_INPUT = "no input was written for {key}: see the completion step's output"
#: a held or blocked structure: the post-completion action is not carried out
KEPT = "kept in place: {material} waits for your choice"
CHOSEN_ALREADY = ("{material}: the choice was made ({chosen}); it cannot be remade inside the workflow: mace "
                  "database --action orderings --select ... --copy-to DIR")


def _sentence(error_type: Optional[str], status: str) -> str:
    from mace.recovery.failure_text import sentence
    return sentence(error_type or (status if status != "failed" else None))


def _mev(x: float) -> str:
    from mace.properties import display
    return display.format_value(float(x), 4)


def _start(run: Mapping[str, Any], kind: str, as_id: Optional[str]):
    """The start of a chosen branch's next CRYSTAL step: None (the carried pattern), every magnetic element up
    (ended ferromagnetic) or ``"none"`` (ended nonmagnetic)."""
    if kind != "end_state":
        return None
    if as_id == "FM":
        return {str(el): 1 for el in sorted(set(run.get("elements") or []))}
    if as_id == "NM":
        return "none"
    return None


def _differ(runs: Sequence[Mapping[str, Any]]) -> List[str]:
    out = []
    for key, word in (("code", "the code"), ("method", "the method"), ("settings", "the numerical settings")):
        seen = {json.dumps(r.get(key), sort_keys=True, default=str) for r in runs}
        if len(seen) > 1:
            out.append(word)
    return out


def _kmesh_warning(runs: Sequence[Mapping[str, Any]]) -> Optional[str]:
    from mace.properties import rows
    known = [(float(r["kdensity"]), str(r.get("label") or r.get("id"))) for r in runs
             if isinstance(r.get("kdensity"), (int, float)) and r["kdensity"] > 0]
    if len(known) < 2:
        return None
    lo, hi = min(known), max(known)
    spread = hi[0] / lo[0] - 1.0
    if spread <= rows.KMESH_SPREAD:
        return None
    return (f"Warning: {rows.ORDERING_LINES[0]} {lo[1]} and {hi[1]} differ in k-point density by "
            f"{spread * 100:.0f} %.")


def decide(rows: Sequence[Mapping[str, Any]], *, rule: str = "lowest", within_mev: Optional[float] = None,
           if_lowest_changed: str = "continue", without: Sequence[str] = (), near_mev: Optional[float] = None,
           workflow_id: Optional[str] = None, material: Optional[str] = None, step: Optional[str] = None,
           by: str = "engine", now: Optional[str] = None) -> Dict[str, Any]:
    """The decision among the last runs of a structure's screening branches (``rows``, in branch order; MAG-SPEC
    §12.4's table): ``{"schema", "workflow_id", "material", "step", "rule", "within_mev", "near_mev",
    "if_lowest_changed", "state", "decided", "by", "chosen", "chosen_branches", "near", "without", "starts", "table",
    "warning", "kmesh_warning", "reason", "late"}``.

    ``state`` is ``chosen`` (the lowest candidate, or every candidate within ``within_mev`` meV per formula unit of
    it), ``held`` (the runs are not comparable; the lowest run is not a candidate and ``if_lowest_changed`` is
    ``hold``; a run that holds the choice was given) or ``blocked`` (no candidate). The candidates and their order are
    ``rows.select_orderings``'s over the compared runs ranked by ``rows.ordering_rank``. A run that failed
    (``FAILED``) is not compared and named in ``warning``; one in ``without`` is "left out by you"."""
    from mace.magnetic import states
    from mace.properties import rows as ordering_rows
    if rule not in RULES:
        raise ValueError(f"magnetic_choice: the rule {rule!r} is not decided here (one of {', '.join(RULES)})")
    if if_lowest_changed not in IF_LOWEST_CHANGED:
        raise ValueError(f"magnetic_choice: if_lowest_changed is one of {', '.join(IF_LOWEST_CHANGED)}, "
                         f"not {if_lowest_changed!r}")
    if near_mev is None:
        near_mev = ordering_rows.NEAR_MEV
    left = [str(x) for x in without]
    runs = [dict(r) for r in rows]
    known = {str(r.get("id")) for r in runs}
    unknown = [x for x in left if x not in known]
    if unknown:
        raise ValueError(f"{', '.join(unknown)}: not an ordering of this structure ({', '.join(sorted(known))})")
    doc: Dict[str, Any] = {
        "schema": SCHEMA, "workflow_id": workflow_id, "material": material, "step": step, "rule": rule,
        "within_mev": within_mev, "near_mev": near_mev, "if_lowest_changed": if_lowest_changed,
        "state": None, "decided": now or datetime.now().replace(microsecond=0).isoformat(), "by": by,
        "chosen": [], "chosen_branches": [], "near": [], "without": left, "starts": {}, "table": [],
        "warning": None, "kmesh_warning": None, "reason": None, "late": []}
    warnings: List[str] = []
    holds: List[str] = []
    table: List[Dict[str, Any]] = []
    compared: List[Dict[str, Any]] = []
    for r in runs:
        rid, status = str(r.get("id")), str(r.get("status") or "")
        entry = {"id": rid, "branch": r.get("branch"), "calc_id": r.get("calc_id"), "status": status,
                 "error_type": r.get("error_type"), "energy_ev_per_fu": r.get("energy_ev_per_fu"), "delta_mev": None,
                 "kmesh": r.get("kmesh"), "state": r.get("state"), "kept": r.get("kept"), "counts_as": None,
                 "this": None}
        table.append(entry)
        r["_entry"] = entry
        if rid in left:
            entry["this"] = "left out by you"
            continue
        if status != "completed":
            entry["this"] = "failed"
            if status in FAILED:
                warnings.append(f"{rid} failed ({_sentence(r.get('error_type'), status)}): the choice was made "
                                f"without it")
            elif r.get("default_nm"):
                warnings.append(f"{rid} did not finish ({'canceled' if status in CANCELED else status}): the choice "
                                f"was made without it")
            else:
                holds.append(f"{rid} is {'canceled' if status in CANCELED else status}")
            continue
        if r.get("kept") is None or r.get("state") is None or not isinstance(r.get("energy_ev_per_fu"), (int, float)):
            entry["this"] = "failed"
            if r.get("default_nm"):
                warnings.append(f"{rid}: its results are not stored: the choice was made without it")
            else:
                holds.append(f"{rid}: its results are not stored")
            continue
        r["_cand"] = {"id": rid, "order": r.get("order"), "status": "completed", "kept": r.get("kept"),
                      "state": r.get("state"), "intended": r.get("intended"), "reached": r.get("reached"),
                      "multiple": r.get("multiple"), "fingerprint": r.get("fingerprint")}
        compared.append(r)
    # what each compared run stands for among the compared runs (a left-out or failed run is no partner)
    for r in compared:
        r["_counts"] = states.counts_as(r["_cand"], [x["_cand"] for x in compared])
        r["_entry"]["counts_as"] = r["_counts"]["as"]

    def done(state, reason):
        for e in table:
            e["this"] = e["this"] or "not chosen"
        return dict(doc, state=state, reason=reason, table=table, warning="; ".join(warnings) or None,
                    kmesh_warning=_kmesh_warning(compared))
    if holds:
        return done("held", "; ".join(holds) + ": nothing was decided")
    differ = _differ(compared)
    if differ:
        return done("held", "the runs do not share " + " and ".join(differ) + ": they are not compared")
    if compared:
        low_all = min(float(r["energy_ev_per_fu"]) for r in compared)
        for r in compared:
            r["_entry"]["delta_mev"] = (float(r["energy_ev_per_fu"]) - low_all) * 1000.0
    orderings = [r for r in compared if str(r.get("id")) != "NM"]
    all_nm = bool(orderings) and all(r.get("state") == "nonmagnetic" and r.get("kept") is False for r in orderings)
    if all_nm and states.ALL_ORDERINGS_LOSE == "stop":
        for r in compared:
            r["_entry"]["this"] = "not chosen" if r["_counts"]["kind"] == "itself" else "changed"
        return done("blocked", "every ordering ended nonmagnetic")
    # the order and the candidates: rows.select_orderings over the compared runs ranked by rows.ordering_rank (one
    # rule with "Continue With..." and --select: a tie goes to the first by ordering id; a run that reached another
    # listed ordering's pattern whose own run did not keep it is not selected)
    ranked = sorted(compared, key=lambda r: ordering_rows.ordering_rank(r["_entry"]["delta_mev"], r.get("id"),
                                                                        r.get("calc_id")))
    by_id = {str(r.get("id")): r for r in ranked}
    group = {"caption": str(step or ""), "rows": [
        {"calc_id": r.get("calc_id"), "ordering": str(r.get("id")),
         "label": "Nonmagnetic" if str(r.get("id")) == "NM" else str(r.get("id")),
         "de_mev": r["_entry"]["delta_mev"], "counts_as": r["_counts"], "reached": r.get("reached"),
         "elements": r.get("elements")} for r in ranked]}
    selected = ordering_rows.select_orderings({"material_id": material or "", "groups": [group], "ended": []},
                                              "all")["selected"]
    cands = [{"run": by_id[s["ordering"]], "label": s["label"], "kind": s["kind"],
              "as": by_id[s["ordering"]]["_counts"]["as"]} for s in selected]
    picked_ids = {id(c["run"]) for c in cands}
    not_compared = []
    for r in ranked:
        if id(r) in picked_ids:
            continue
        if r["_counts"]["kind"] == "duplicate":
            r["_entry"]["this"] = f"duplicate of {r['_counts']['as']}"
        else:
            r["_entry"]["this"] = "changed"
            not_compared.append({"run": r, "label": r["_counts"]["label"]})
    if not cands:
        what = [c["label"] for c in not_compared] + [w.split(" (", 1)[0] for w in warnings]
        return done("blocked", "no run kept its ordering or ended ferromagnetic or nonmagnetic"
                    + (f" ({'; '.join(what)})" if what else ""))
    rank = lambda c: ordering_rows.ordering_rank(c["run"]["_entry"]["delta_mev"], None, None)[0]  # noqa: E731
    lowest = cands[0]
    low = rank(lowest)
    if all_nm:
        nm = next((c for c in cands if c["kind"] == "itself" and c["as"] == "NM"), None)
        warnings.append("every ordering ended nonmagnetic" if nm is not None else
                        f"every ordering ended nonmagnetic; continued with {lowest['run'].get('id')}'s run")
    below = [c for c in not_compared if rank(c) < low]
    if below:
        b = below[0]                                              # the lowest of them: ranked first
        gap = (low - rank(b))
        said = (f"the lowest run is {b['label']}, {_mev(gap)} meV per formula unit below {lowest['label']}, "
                f"and it is not compared")
        if if_lowest_changed == "hold":
            for c in cands:
                c["run"]["_entry"]["this"] = "not chosen"
            return done("held", said)
        warnings.append(said + f"; continued with {lowest['label']}")
    if within_mev is not None:
        picked = [c for c in cands if rank(c) - low <= float(within_mev) + 1e-9]
    else:
        picked = [lowest]
    near = [c for c in cands if c not in picked and rank(c) - low <= float(near_mev) + 1e-9]
    for c in cands:
        c["run"]["_entry"]["this"] = "chosen" if c in picked else "not chosen"
    doc.update(state="chosen", chosen=[str(c["run"].get("id")) for c in picked],
               chosen_branches=[c["run"].get("branch") for c in picked],
               near=[str(c["run"].get("id")) for c in near],
               starts={str(c["run"].get("branch")): _start(c["run"], c["kind"], c["as"]) for c in picked})
    return done("chosen", None)


def path(folder) -> Path:
    """The decision file of the study folder ``folder`` (``step_001_<TYPE>/<run name>/``)."""
    return Path(folder) / FILE


def write(folder, decision: Mapping[str, Any]) -> Path:
    """``decision`` as ``folder/magnetic_choice.json``: canonical JSON, written whole to a temporary name in the
    same folder and renamed, so a reader never sees half a file. Returns the path."""
    from mace.core.identity import canonical_json
    if decision.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} decision")
    target = path(folder)
    tmp = target.with_name(".%s.tmp-%d" % (target.name, os.getpid()))
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(canonical_json(dict(decision)) + "\n")
    os.replace(tmp, target)
    return target


def load(folder) -> Optional[Dict[str, Any]]:
    """The decision in ``folder/magnetic_choice.json``, or None when there is none or it is not a decision file."""
    from mace.utils.recorded_files import may_open
    if folder is None or not may_open(path(folder)):
        return None
    try:
        data = json.loads(path(folder).read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return None
    return data


# --- the plan and the rows of a gated structure ----------------------------------------------------------------------

def _settings(row: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    try:
        s = json.loads((row or {}).get("settings_json") or "{}")
    except (TypeError, ValueError):
        return {}
    return s if isinstance(s, dict) else {}


def structure(plan: Optional[Mapping[str, Any]], material: Optional[str]) -> Optional[Dict[str, Any]]:
    """The plan's entry of the gated structure ``material`` (several orderings under the rule ``"lowest"``), or
    None."""
    mag = (plan or {}).get("magnetic") if isinstance(plan, Mapping) else None
    entry = ((mag or {}).get("structures") or {}).get(material) if isinstance(mag, Mapping) else None
    if not isinstance(entry, dict) or not entry.get("gated") or len(entry.get("branches") or {}) < 2:
        return None
    return entry


def _first_key(plan: Mapping[str, Any], sequence: Sequence[str]) -> str:
    return f"{sequence[0]}_1" if sequence else "SP_1"


def _choice_keys(plan: Mapping[str, Any], sequence: Sequence[str]) -> Dict[str, Any]:
    cfg = ((plan.get("step_configurations") or {}).get(_first_key(plan, sequence)) or {})
    mc = cfg.get("magnetic_choice") if isinstance(cfg.get("magnetic_choice"), dict) else {}
    return {"rule": mc.get("rule") or "lowest", "within_mev": mc.get("within_mev"),
            "if_lowest_changed": mc.get("if_lowest_changed") or "continue"}


def _step_of(row: Mapping[str, Any]) -> Optional[str]:
    s = _settings(row)
    wct = s.get("workflow_calc_type")
    return wct if isinstance(wct, str) and wct else row.get("calc_type")


def gates(plan: Optional[Mapping[str, Any]], row: Optional[Mapping[str, Any]], sequence: Sequence[str]) -> bool:
    """True for a screening row (the plan's first step, in a branch) of a gated structure."""
    if not row or not sequence or structure(plan, row.get("material_id")) is None:
        return False
    return _settings(row).get("frame_branch") is not None and _step_of(row) == sequence[0]


def default_nm(plan: Mapping[str, Any], oid: str) -> bool:
    """The Nonmagnetic run the rule added by default (``with_nm`` not given), which never holds the choice."""
    request = (plan.get("magnetic") or {}).get("request") if isinstance(plan.get("magnetic"), dict) else None
    return oid == "NM" and isinstance(request, dict) and "with_nm" not in request


def folder_of(row: Optional[Mapping[str, Any]]) -> Optional[Path]:
    """The study folder of a screening row (where its study file and the decision file are): the ``study_file``
    its folder's pointer names, else ``<step folder>/<material>``."""
    inp = (row or {}).get("input_file")
    if not inp:
        return None
    folder = Path(inp).parent
    try:
        pointer = json.loads((folder / "magnetic_ordering.json").read_text(encoding="utf-8"))
        entries = pointer.get("inputs") or {}
        entry = entries.get(Path(inp).name) or entries.get("*") or {}
        if entry.get("study_file"):
            return (folder / entry["study_file"]).resolve().parent
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    guess = folder.parent / str(row.get("material_id"))
    return guess if guess.is_dir() else None


def branch_rows(all_rows: Sequence[Mapping[str, Any]], workflow_id: Optional[str], material: str,
                sequence: Sequence[str], own_db: bool = True) -> Dict[int, List[Dict[str, Any]]]:
    """{branch: this workflow's first-step rows of the structure in that branch, oldest first} (by ``frame_branch``;
    never the material's other runs in a shared database)."""
    out: Dict[int, List[Dict[str, Any]]] = {}
    for r in all_rows:
        if r.get("material_id") != material or not sequence or _step_of(r) != sequence[0]:
            continue
        s = _settings(r)
        if s.get("frame_branch") is None:
            continue
        wid = s.get("workflow_id")
        if workflow_id and wid and str(wid) != str(workflow_id):
            continue
        if workflow_id and not wid and not own_db:
            continue
        out.setdefault(int(s["frame_branch"]), []).append(dict(r))
    for b in out:
        out[b].sort(key=lambda r: (str(r.get("created_at") or ""), r.get("status") == "resubmitted"))
    return out


def _last(rows: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """A branch's last row: the newest that is not superseded, else the newest."""
    if not rows:
        return None
    live = [r for r in rows if r.get("status") != "resubmitted"]
    return dict((live or list(rows))[-1])


def canceled(row: Optional[Mapping[str, Any]]) -> bool:
    """A run canceled by you: the status says so, or the job was recorded failed with the scheduler's end state
    CANCELLED (``scancel``, ``mace workflow --cancel``), not at its time limit."""
    status = str((row or {}).get("status") or "")
    if status in CANCELED:
        return True
    return status in FAILED and str((row or {}).get("slurm_state") or "").upper().startswith("CANCELLED")         and (row or {}).get("error_type") != "timeout_error"


def recovery_pending(engine, row: Mapping[str, Any]) -> bool:
    """A failed screening run whose recovery was put off, not given up (MAG-SPEC §12.4 step 3): another code's
    recovery plan (``code_recovery.plan``) has no stop and is not capped, or holds a prepared row; CRYSTAL's error
    type is one recovery covers, the lineage's attempts are below the maximum and the per-error cap is not reached.
    ``engine`` is anything with the database as ``.db``. When in doubt it waits: True."""
    if str(row.get("status") or "") not in FAILED:
        return False
    try:
        from mace.core.run import DEFAULT_CODE, code_of
        from mace.recovery import code_recovery
        from mace.recovery.recovery import ErrorRecoveryEngine, canonical_error_type
        with contextlib.redirect_stdout(io.StringIO()):
            rec = ErrorRecoveryEngine(str(engine.db.db_path), existing=True)
            calc = rec.db.get_calculation(row["calc_id"]) or dict(row)
            if code_of(calc) != DEFAULT_CODE:
                got = code_recovery.plan(rec, calc)
                prepared = (got.get("preview") or {}).get("prepared")
                return bool(prepared) or (got.get("handler") is not None and got.get("stop") is None
                                          and not got.get("capped"))
            mgr = code_recovery._manager(rec)
            error = calc.get("error_type")
            if error not in mgr.RECOVERABLE_ERRORS:
                return False
            if mgr.get_recovery_attempt_count(calc["calc_id"]) >= int(getattr(engine, "max_recovery_attempts", 3)):
                return False
            cap = (rec.config.get("error_recovery", {}).get(canonical_error_type(error), {}) or {}).get("max_retries")
            if cap is not None and mgr._error_retry_count(calc["calc_id"], error) >= int(cap):
                return False
            return True
    except Exception:            # boundary: a recovery check that cannot be made keeps the wait
        return True


def _stored(conn, row: Mapping[str, Any], axes: int) -> Dict[str, Any]:
    """A completed branch row's stored values, as ``decide`` reads them (``rows.orderings``'s numbers)."""
    from mace.properties import registry, rows, units
    props = registry.stored_values(conn, row["calc_id"])
    energy = next((props[k] for k in ("total_energy_corrected_ev", "total_energy_ev")
                   if isinstance(props.get(k), (int, float))), None)
    z = units.counts(props).get("formula_units")
    d = props.get("magnetic_order_details") or {}
    d = d if isinstance(d, dict) else {}
    kmesh = props.get("qe_kpoint_grid")
    if kmesh is None:
        k = [props.get(f"scf_shrink_k{i}") for i in (1, 2, 3)]
        kmesh = k if any(x is not None for x in k) else None
    got = conn.execute("SELECT method_fingerprint, method_json FROM calculations WHERE calc_id = ?",
                       (row["calc_id"],)).fetchone()
    nums = rows._numerical(props, _settings(row), got[1] if got else None)
    return {"energy_ev_per_fu": energy / z if energy is not None and z else None, "kmesh": kmesh,
            "kdensity": rows._kdensity(props, axes), "order": props.get("magnetic_order_intended"),
            "state": props.get("magnetic_state_reached"), "kept": props.get("magnetic_order_kept"),
            "intended": d.get("intended"), "reached": d.get("reached"), "multiple": d.get("multiple"),
            "fingerprint": d.get("fingerprint"),
            "elements": [str(x.get("element")) for x in props.get("magnetic_site_moments") or []
                         if isinstance(x, dict)] or None,
            "method": got[0] if got else None, "settings": [[label, v] for label, v in nums]}


def runs_of(db, plan: Mapping[str, Any], material: str, last: Mapping[int, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The branch runs ``decide`` reads, in branch order, from the last rows ``last`` ({branch: row})."""
    from mace.core.run import code_of
    from mace.properties import rows as ordering_rows
    branches = structure(plan, material)["branches"]
    out = []
    with db._get_connection() as conn:
        got = conn.execute("SELECT dimensionality FROM materials WHERE material_id = ?", (material,)).fetchone()
        axes = ordering_rows._PERIODIC.get(str((got[0] if got else None) or "").upper(), 3)
        for b in sorted(int(k) for k in branches):
            row = last.get(b)
            oid = str(branches[str(b)])
            run = {"branch": b, "id": oid, "calc_id": (row or {}).get("calc_id"),
                   "status": "canceled" if canceled(row) else (row or {}).get("status") or "missing", "error_type": (row or {}).get("error_type"),
                   "energy_ev_per_fu": None, "kmesh": None, "kdensity": None, "order": None, "state": None,
                   "kept": None, "intended": None, "reached": None, "multiple": None, "fingerprint": None,
                   "elements": None, "code": code_of(row) if row else None, "method": None, "settings": None,
                   "default_nm": default_nm(plan, oid)}
            if row is not None and row.get("status") == "completed":
                run.update(_stored(conn, row, axes))
            out.append(run)
    return out


def _cause(engine, plan: Mapping[str, Any], material: str, oid: str, row: Optional[Mapping[str, Any]],
           finished_only: bool = False) -> Optional[str]:
    """Why the branch of ``row`` holds the choice ("running", "recovery postponed", "canceled", "not stored"), or
    None when it does not."""
    if row is None:
        return "running"
    status = str(row.get("status") or "")
    if status not in FINISHED or status == "resubmitted":
        return "running"
    if canceled(row):
        return None if default_nm(plan, oid) else "canceled"
    if status in FAILED:
        return "recovery postponed" if recovery_pending(engine, row) else None
    if default_nm(plan, oid):
        return None
    if status == "completed":
        with engine.db._get_connection() as conn:
            from mace.properties import registry
            props = registry.stored_values(conn, row["calc_id"])
        energy = next((props[k] for k in ("total_energy_corrected_ev", "total_energy_ev")
                       if isinstance(props.get(k), (int, float))), None)
        if energy is None or props.get("magnetic_order_kept") is None or props.get("magnetic_state_reached") is None:
            return "not stored"
    return None


def _waits(engine, plan, material, by_branch) -> List[Dict[str, Any]]:
    branches = structure(plan, material)["branches"]
    out = []
    for b in sorted(int(k) for k in branches):
        row = _last(by_branch.get(b) or [])
        cause = _cause(engine, plan, material, str(branches[str(b)]), row)
        if cause:
            out.append({"branch": b, "id": str(branches[str(b)]), "row": row, "cause": cause})
    return out


# --- the gate ---------------------------------------------------------------------------------------------------------

def _children(rows: Sequence[Mapping[str, Any]], material: str, branch: int, sequence: Sequence[str]) -> bool:
    """Whether the branch has a row of a step after the first."""
    for r in rows:
        if r.get("material_id") == material and _settings(r).get("frame_branch") == branch \
                and _step_of(r) != sequence[0]:
            return True
    return False


def _built_from_first(sequence: Sequence[str]) -> List[str]:
    from mace.workflow.status import parent_index
    return [f"{t}_{j + 1}" for j, t in enumerate(sequence) if j > 0 and parent_index(list(sequence), j) == 0]


def _advance(engine, workflow_id, material, plan, sequence, decision, by_branch, folder) -> List[str]:
    """Each chosen branch whose screening row has no child row and no stored refusal of a step built from it:
    ``_advance_edges`` for that row (the start from the state reached on the pointer), the study link carried, and
    one stored refusal when the step wrote no input."""
    keys = _built_from_first(sequence)
    if decision.get("state") != "chosen" or not keys:
        return []
    every = engine.db.get_calculations_by_status(material_id=material)
    engine._step_wid = workflow_id                  # the workflow whose plan steps the selectors match rows to
    made: List[str] = []
    for b in decision.get("chosen_branches") or []:
        chosen = next((e for e in decision.get("table") or [] if e.get("branch") == b and e.get("this") == "chosen"),
                      None)
        row = engine.db.get_calculation(chosen["calc_id"]) if chosen and chosen.get("calc_id") else None
        if row is None or row.get("status") != "completed":
            continue
        refused = {e.get("step") for e in (_settings(row).get("handoff_refused") or []) if isinstance(e, dict)}
        if _children(every, material, b, sequence) or refused & set(keys):
            continue
        new = engine._advance_edges(row, list(sequence), workflow_id, plan)
        made.extend(new)
        if new and (decision.get("starts") or {}).get(str(b)) is not None:
            _carry_reached(engine, row, new)
        engine._carry_orderings(engine.db.get_calculation(row["calc_id"]))
        if not new:
            after = engine.db.get_calculation(row["calc_id"])
            refused = {e.get("step") for e in (_settings(after).get("handoff_refused") or []) if isinstance(e, dict)}
            if not refused & set(keys) and not _children(engine.db.get_calculations_by_status(material_id=material),
                                                          material, b, sequence):
                engine._store_refusal(after, keys[0], NO_INPUT.format(key=keys[0]), None)
    return made


def _carry_reached(engine, row: Mapping[str, Any], new: Sequence[str]) -> None:
    """The pointer of each row made from a chosen run that continues from the state it reached records ``reached``
    (the run's reached signs) beside ``carried_from`` (MAG-g's pointer key)."""
    try:
        from mace.magnetic import study
        with engine.db._get_connection() as conn:
            from mace.properties import registry
            d = registry.stored_values(conn, row["calc_id"]).get("magnetic_order_details") or {}
        reached = d.get("reached") if isinstance(d, dict) else None
        for cid in new:
            child = engine.db.get_calculation(cid)
            if child and child.get("input_file") and reached is not None:
                study.carry(Path(row["input_file"]), Path(child["input_file"]).parent, reached=reached)
    except Exception as exc:   # boundary: a pointer never stops the progression
        print(f"Warning: the state reached by {row.get('calc_id')} was not recorded on its next step: {exc}")


def _held(engine, workflow_id: str, what: str) -> bool:
    """The three hold checks of the engine (paused or canceled, auto-progression off, the plan's job cap)."""
    if engine._held_by_control(workflow_id, what):
        return True
    if engine._auto_progression_off(workflow_id):
        engine._print_held_by_plan(workflow_id, what)
        return True
    return engine._held_by_job_cap(workflow_id, what)


def _display(engine, decision: Mapping[str, Any], last: Mapping[int, Mapping[str, Any]]) -> None:
    for e in decision.get("table") or []:
        row = last.get(e.get("branch"))
        if row is not None and row.get("calc_id"):
            engine.db.update_calculation_settings(row["calc_id"], {"magnetic_choice": {
                "this": e.get("this"), "chosen": decision.get("chosen"), "decided": decision.get("decided")}},
                merge=True)


def _make(engine, workflow_id, material, plan, sequence, by_branch, folder, *, without=(), by="engine") -> Dict:
    last = {b: _last(rs) for b, rs in by_branch.items()}
    keys = _choice_keys(plan, sequence)
    decision = decide(runs_of(engine.db, plan, material, last), rule=keys["rule"], within_mev=keys["within_mev"],
                      if_lowest_changed=keys["if_lowest_changed"], without=without, workflow_id=workflow_id,
                      material=material, step=_first_key(plan, sequence), by=by)
    write(folder, decision)
    _display(engine, decision, last)
    print(f"{material} {_first_key(plan, sequence)}: " + (
        f"continued with {', '.join(decision['chosen'])} (the choice among the orderings)"
        if decision["state"] == "chosen" else f"not continued: {decision['reason']}"))
    return decision


def gate(engine, workflow_id: str, material: str, plan: Mapping[str, Any], sequence: Sequence[str],
         row: Optional[Mapping[str, Any]] = None) -> List[str]:
    """MAG-SPEC §12.4 "What the gate does", steps 1 to 5, for the gated structure ``material`` (``row``: the
    screening row whose completion asks it, else the sweep): the new calc ids. Idempotent by its file: a decision is
    never made twice; a completion the decision does not hold as finished is added to ``late``."""
    if structure(plan, material) is None:
        return []
    what = f"the choice among the orderings of {material}"
    if _held(engine, workflow_id, what):
        return []
    own = engine._is_own_database(workflow_id) if workflow_id else True
    every = engine.db.get_calculations_by_status(material_id=material)
    by_branch = branch_rows(every, workflow_id, material, sequence, own)
    folder = next((folder_of(r) for rs in by_branch.values() for r in rs if folder_of(r) is not None), None)
    if folder is None:
        return []
    decision = load(folder)
    if decision is not None:
        if row is not None:
            held = {e.get("calc_id") for e in decision.get("table") or [] if e.get("status") in FINISHED}
            if row.get("calc_id") not in held and row.get("calc_id") not in {x.get("calc_id")
                                                                              for x in decision.get("late") or []}:
                late = list(decision.get("late") or [])
                b = _settings(row).get("frame_branch")
                late.append({"calc_id": row.get("calc_id"), "id": (structure(plan, material)["branches"] or {}).get(
                    str(b)), "status": row.get("status"), "seen": datetime.now().replace(microsecond=0).isoformat()})
                decision = dict(decision, late=late)
                write(folder, decision)
                return []
        return _advance(engine, workflow_id, material, plan, sequence, decision, by_branch, folder)
    if _waits(engine, plan, material, by_branch):
        return []
    decision = _make(engine, workflow_id, material, plan, sequence, by_branch, folder)
    return _advance(engine, workflow_id, material, plan, sequence, decision, by_branch, folder)


def sweep(engine, only_workflow: Optional[str] = None) -> int:
    """The gate asked for every gated structure of every workflow of this database whose plan has orderings (the
    sweep of ``process_completed_calculations``); the number of steps started."""
    started = 0
    seen = set()
    for r in engine.db.get_calculations_by_status():
        s = _settings(r)
        if s.get("frame_branch") is None:
            continue
        wid = s.get("workflow_id") or os.environ.get("MACE_WORKFLOW_ID")
        if not wid or (only_workflow and wid != only_workflow) or (wid, r.get("material_id")) in seen:
            continue
        seen.add((wid, r.get("material_id")))
        plan = engine._plan_quiet(wid)
        if structure(plan, r.get("material_id")) is None:
            continue
        sequence = engine.get_workflow_sequence(wid) or []
        if engine._held_by_control(wid, f"the choice among the orderings of {r.get('material_id')}") \
                or engine._auto_progression_off(wid) or engine.leave_out(r["material_id"]):
            continue
        try:
            started += len(gate(engine, wid, r["material_id"], plan, sequence))
        except Exception as exc:     # boundary: one structure's choice never stops another workflow's progression
            print(f"Warning: the choice among the orderings of {r.get('material_id')} was not made: {exc}")
    return started


def decision_of(plan: Mapping[str, Any], material: str, rows: Sequence[Mapping[str, Any]],
                sequence: Sequence[str], workflow_id: Optional[str] = None) -> Tuple[Optional[Path], Optional[Dict]]:
    """(the study folder, the decision) of a gated structure from its rows; (None, None) before any row."""
    by_branch = branch_rows(rows, workflow_id, material, sequence)
    folder = next((folder_of(r) for rs in by_branch.values() for r in rs if folder_of(r) is not None), None)
    return folder, load(folder)


def may_finish(plan: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], workflow_id: Optional[str] = None) -> bool:
    """Whether ``finish_workflow_if_done`` may carry out the post-completion action: every gated structure has a
    ``chosen`` decision whose chosen branches each have a row of a later step or a stored refusal of a step built
    from the screening step. A structure without a decision, or ``held`` or ``blocked``, keeps the context in
    place."""
    sequence = [str(s) for s in plan.get("workflow_sequence") or []]
    keys = set(_built_from_first(sequence)) if sequence else set()
    for material in ((plan.get("magnetic") or {}).get("structures") or {}):
        if structure(plan, material) is None:
            continue
        folder, decision = decision_of(plan, material, rows, sequence, workflow_id)
        if decision is None:
            return False
        if decision.get("state") != "chosen":
            print("  " + KEPT.format(material=material))
            return False
        if not keys:
            continue
        for b in decision.get("chosen_branches") or []:
            entry = next((e for e in decision.get("table") or [] if e.get("branch") == b), {})
            row = next((r for r in rows if r.get("calc_id") == entry.get("calc_id")), None)
            refused = {e.get("step") for e in (_settings(row).get("handoff_refused") or []) if isinstance(e, dict)}
            if not _children(rows, material, b, sequence) and not refused & keys:
                return False
    return True


def start_for(source_row: Optional[Mapping[str, Any]]):
    """The decision's ``starts`` entry for a chosen branch's screening row (``{element: 1}``, ``"none"``), else
    None: the CRYSTAL generator's ``atomspin`` option of the step built from it."""
    b = _settings(source_row).get("frame_branch")
    if b is None:
        return None
    decision = load(folder_of(source_row))
    if not decision or decision.get("state") != "chosen":
        return None
    if not any(e.get("calc_id") == source_row.get("calc_id") and e.get("this") == "chosen"
               for e in decision.get("table") or []):
        return None
    return (decision.get("starts") or {}).get(str(b))


# --- the reading for the status, and --choose ---------------------------------------------------------------------------

class _Db:
    def __init__(self, db_path):
        from mace.database.materials import MaterialDatabase
        with contextlib.redirect_stdout(io.StringIO()):
            self.db = MaterialDatabase.open_existing(str(db_path))


def _commands(workflow_id: str, material: str, w: Mapping[str, Any], in_queue: Optional[bool]) -> Optional[str]:
    row = w.get("row") or {}
    if w["cause"] == "recovery postponed":
        return f"mace recover --calc-id {row.get('calc_id')}"
    if w["cause"] == "canceled":
        return f"mace workflow --choose {workflow_id} --material {material} --without {w['id']}"
    if w["cause"] == "not stored":
        return f"mace analyze --extract-properties, then mace workflow --resume {workflow_id}"
    if in_queue is False:
        return f"mace workflow --resume {workflow_id}"
    return None


def read(folder, workflow_id: str, material: str, squeue=None, now=None) -> Optional[Dict[str, Any]]:
    """The choice of the gated structure ``material`` of the workflow ``workflow_id`` planned in ``folder``: the
    decision; or ``{"state": "waiting", "finished", "total", "waits_for": [{"id", "calc_id", "status", "cause",
    "job_in_queue", "command"}], "command"}`` (``cause`` "running", "recovery postponed", "canceled" or "not
    stored"; ``job_in_queue`` false when the database says queued or running and the queue (``squeue``, read at
    ``now``) no longer lists the job;
    the top ``command`` records how a gone job ended); or ``{"state": "paused", "finished", "total"}`` when every
    branch finished and the workflow is paused or its auto-progression is off. None: not a gated structure."""
    from mace.workflow import control, status
    folder = Path(folder)
    plan = status.load_plan(folder, workflow_id)
    if structure(plan, material) is None:
        return None
    sequence = [str(s) for s in plan.get("workflow_sequence") or []]
    db = status.database_of(folder, workflow_id, plan)
    rows = status.read_rows(db, workflow_id)
    _f, decision = decision_of(plan, material, rows, sequence, workflow_id)
    if decision is not None:
        return decision
    total = len(structure(plan, material)["branches"])
    by_branch = branch_rows(rows, workflow_id, material, sequence)
    waits = _waits(_Db(db), plan, material, by_branch) if db is not None else []
    finished = total - sum(w["cause"] in ("running",) for w in waits)
    if not waits:
        auto = (plan.get("execution_settings") or {}).get("auto_progression", True)
        if isinstance(auto, str):
            auto = auto.strip().lower() not in ("false", "no", "off", "0")
        held = control.state_of(control.read_control(folder, workflow_id)) in control.HOLD_STATES
        return {"state": "paused" if (held or auto is False or auto == 0) else "waiting", "finished": total,
                "total": total, **({} if held or auto is False or auto == 0 else {"waits_for": [], "command": None})}
    out = []
    gone = None
    for w in waits:
        row = w.get("row") or {}
        in_queue = None
        if w["cause"] == "running" and row:
            node = status._node([row], squeue, now)
            in_queue = node["state"] != "ending" if str(row.get("status") or "") in (
                "submitted", "pending", "queued", "running") else None
            if in_queue is False:
                gone = f"mace workflow --resume {workflow_id}"
        out.append({"id": w["id"], "calc_id": row.get("calc_id"), "status": row.get("status"), "cause": w["cause"],
                    "job_in_queue": in_queue, "command": _commands(workflow_id, material, w, in_queue)})
    return {"state": "waiting", "finished": finished, "total": total, "waits_for": out, "command": gone}


def choose(engine, workflow_id: str, material: str, without: Sequence[str] = ()) -> Tuple[int, str]:
    """``mace workflow --choose``: the decision made now among the finished branches of the gated structure
    ``material`` (``without``: the ordering ids left out by you), recorded ``"by": "you"``, then advanced as the gate
    does. (0, the line) when it decided; (2, the refusal) otherwise. Called under the queue lock."""
    plan = engine._plan_quiet(workflow_id) or {}
    entry = structure(plan, material)
    if entry is None:
        return 2, (f"{material}: not a structure whose orderings {workflow_id} chooses among (several orderings "
                   f"under the rule \"lowest\")")
    sequence = engine.get_workflow_sequence(workflow_id) or []
    branches = {str(v): int(k) for k, v in entry["branches"].items()}
    unknown = [x for x in without if x not in branches]
    if unknown:
        listed = ", ".join(entry["branches"][k] for k in sorted(entry["branches"], key=int))
        return 2, f"{', '.join(unknown)}: not an ordering of {material} ({listed})"
    own = engine._is_own_database(workflow_id)
    by_branch = branch_rows(engine.db.get_calculations_by_status(material_id=material), workflow_id, material,
                            sequence, own)
    folder = next((folder_of(r) for rs in by_branch.values() for r in rs if folder_of(r) is not None), None)
    if folder is None:
        return 2, f"{material}: its first step has no runs yet"
    decision = load(folder)
    if decision is not None:
        return 2, CHOSEN_ALREADY.format(material=material, chosen=", ".join(decision.get("chosen") or [])
                                        or decision.get("state"))
    for w in _waits(engine, plan, material, by_branch):
        if w["id"] in without:
            continue
        if w["cause"] == "running":
            return 2, f"{material}: {w['id']} is still running: wait for it, or name it in --without"
        return 2, f"{material}: {w['id']} holds the choice ({w['cause']}): name it in --without"
    decision = _make(engine, workflow_id, material, plan, sequence, by_branch, folder, without=list(without),
                     by="you")
    made = _advance(engine, workflow_id, material, plan, sequence, decision, by_branch, folder)
    if decision["state"] != "chosen":
        return 0, f"{material}: not continued: {decision['reason']}"
    return 0, (f"{material}: continued with {', '.join(decision['chosen'])}"
               + (f" ({len(made)} step(s) started)" if made else ""))
