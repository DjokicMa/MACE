"""What the choice among a structure's magnetic orderings waits for, and what it does not wait for (MAG-SPEC §12.4
steps 1 and 3), in the workflows of ``tests/test_mag_n1_gate.py`` (the suite's real NiO outputs, the completion step
a job script runs, the fake SLURM):

- the plan's job cap reached when the last screening run ends: nothing is decided, and the next completion decides;
- a screening run that failed and that recovery resubmits (CRYSTAL's SCF stop of the corpus, "FERMI ENERGY NOT IN
  INTERVAL", ``FAILED_QA/1_dia_b3lyp_fermi_not_in_interval.out``): the resubmitted run is a row of its branch, the
  choice waits for it and is made when it ends, with no command typed;
- recovery put off because the queue is nearly full (the job script's ``--max-jobs 1 --reserve 1``) or because the
  queue budget had no slot (the fake's sbatch refusing with QOSMaxSubmitJobPerUserLimit): the resubmitted run is a
  row ``held`` for a queue slot (CRYSTAL) or a prepared row (Quantum ESPRESSO) of its branch, and the choice waits;
- a CRYSTAL run that failed for real (its job ended FAILED and wrote no output, which no recovery covers): the
  choice is made among the others, with a warning naming it.

A screening job ends by its scheduler's accounting (TIMEOUT, FAILED) through the fake's records; no row's status is
set by hand."""
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from conftest import find_data
from mag_callback import QE_NIO, STANDIN_F9, Workflow
from test_mag_n1_gate import (IDS, RULE, complete, crystal, crystal_sp, decision, end_crystal, end_qe, fail_qe,
                              first, of_step, ordering, qe, second)

pytest.importorskip("ase", reason="the CIF conversion reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")


def ended(w, row, state):
    """The job of ``row`` leaves the queue, its accounting says ``state``; no output is written. Its entry in the
    queue budget's record of recent submissions (``budget._ledger_extra``: a job submitted less than
    ``LEDGER_WINDOW_S`` (120 s) ago that squeue does not list yet still takes a slot) is dated as the minutes-old
    submission it stands for: the test's jobs end seconds after they were submitted, a real job does not."""
    from mace.queue import budget
    job = str(row["slurm_job_id"])
    end = (datetime.now() - timedelta(minutes=5)).replace(microsecond=0).isoformat()
    w.fake.remove_record(job)
    acct = dict(w.fake.load().get("sacct") or {})
    acct[job] = [[job, state, end]]
    w.fake.update(sacct=acct)
    path = budget._ledger_path(w.env)
    led = json.loads(path.read_text()) if path.is_file() else {}
    entry = (led.get("jobs") or {}).get(job)
    if entry is not None:
        entry["t"] = float(entry.get("t", 0)) - 10 * budget.LEDGER_WINDOW_S
        path.write_text(json.dumps(led))


def why(w, oid="AFM-2"):
    """What the reading for the status says, and the branch's rows (for a failing case's message)."""
    from mace.magnetic import choice
    import sqlite3
    from mace.properties import registry
    con = sqlite3.connect(str(w.db))
    stored = {r["calc_id"]: sorted(k for k in registry.stored_values(con, r["calc_id"]) if "magnetic" in k
                                   or "energy" in k) for r in branch(w, oid)}
    con.close()
    rows = [{k: r.get(k) for k in ("calc_id", "status", "error_type", "slurm_state", "output_file")}
            | {"stored": stored[r["calc_id"]]} | {"settings": {k: r["settings"].get(k) for k in ("frame_branch", "workflow_calc_type", "workflow_id",
                                                               "parent_calc_id")}} for r in branch(w, oid)]
    return json.dumps({"read": choice.read(w.root, w.wid, "NiO", squeue=[]), "rows": rows}, default=str)[:3000]


def branch(w, oid, material="NiO"):
    return [r for r in of_step(w, "SP", material) if ordering(w, r) == oid]


# --- the job cap -----------------------------------------------------------------------------------------------------

def test_qe_the_job_cap_reached_holds_the_choice_until_the_next_completion(tmp_path):
    """Two structures (``NiO`` from two folders), six screening jobs; the plan's job cap then set to 3. The three
    runs of one structure end while the other's three are queued (3 of 3): each completion is recorded and left
    unprocessed, nothing is decided; the next completion (one of the other structure's) decides it."""
    w = Workflow(tmp_path)
    for folder in ("rocksalt", "highP"):
        w.file(f"{folder}/NiO.cif", (QE_NIO / "NiO.cif").read_text())
    w.plan({"version": 2, "inputs": {"type": "cif", "files": ["rocksalt/NiO.cif", "highP/NiO.cif"],
                                     "magnetic": dict(RULE)},
            "sequence": ["SP", "OPT"],
            "steps": {"SP_1": {"code": "qe", "options": {"method.functional": "PBE", "method.dispersion": "none"},
                               "magnetic_choice": {"rule": "lowest"}}, "OPT_2": {"code": "qe"}}})
    w.execute()
    plan = json.loads(Path(w.plan_file).read_text())
    a, b = sorted(plan["magnetic"]["structures"])
    assert len([r for r in w.rows() if r["status"] == "submitted"]) == 6
    plan["execution_settings"] = dict(plan.get("execution_settings") or {}, max_concurrent_jobs=3,
                                      max_jobs_explicit=True)
    Path(w.plan_file).write_text(json.dumps(plan, indent=1))
    texts = [end_qe(w, oid, material=a) for oid in IDS]
    assert "its maximum (max_jobs 3)" in texts[-1], texts[-1][-3000:]
    assert decision(w, a) is None and not second(w, "OPT", a)
    end_qe(w, "FM", material=b)
    d = decision(w, a)
    assert d is not None and d["chosen"] == ["AFM-2"]
    assert [ordering(w, r) for r in second(w, "OPT", a)] == ["AFM-2"]


# --- recovery --------------------------------------------------------------------------------------------------------

def test_crystal_a_resubmitted_run_is_waited_for_and_its_end_decides(tmp_path):
    """AFM-2's SCF stops (the corpus' output, convergence_error) when the other two have ended: recovery resubmits
    it in its branch (``_f3``, ``frame_branch``, its step's template); the choice waits; its end decides."""
    bad = find_data("FAILED_QA/1_dia_b3lyp_fermi_not_in_interval.out").read_bytes()
    w = crystal(tmp_path)
    end_crystal(w, "FM")
    end_crystal(w, "AFM-1")
    parent = first(w, "AFM-2")
    text = complete(w, parent["calc_id"], bad, sacct="FAILED")
    rows = branch(w, "AFM-2")
    assert len(rows) == 2, text[-3000:]
    old, new = rows
    assert w.row(parent["calc_id"])["status"] == "resubmitted" and new["status"] == "submitted"
    assert Path(new["input_file"]).name == Path(parent["input_file"]).name     # NiO_sp_f3.d12: its branch's name
    assert new["settings"]["frame_branch"] == parent["settings"]["frame_branch"]
    assert decision(w) is None and not second(w, "SP2")
    complete(w, new["calc_id"], crystal_sp("AFM-2")[1], files=((".f9", STANDIN_F9),))
    d = decision(w)
    assert d is not None and d["chosen"] == ["AFM-2"], why(w)
    assert next(e for e in d["table"] if e["id"] == "AFM-2")["calc_id"] == new["calc_id"]
    (sp2,) = second(w, "SP2")
    assert sp2["settings"]["parent_calc_id"] == new["calc_id"]


@pytest.mark.parametrize("how", ["queue-full", "no-budget-slot"])
def test_crystal_recovery_put_off_holds_the_choice_on_a_held_row(tmp_path, how):
    """AFM-2's job ends at its time limit (timeout_error: recovery gives it more walltime) and the callback that
    records it has no room to submit (FM's job still queued): the resubmitted run is a row ``held`` for a queue slot
    in AFM-2's branch; the choice waits; FM's end makes room, the held row is submitted, the choice still waits for
    it, and its end decides."""
    w = crystal(tmp_path)
    parent = first(w, "AFM-2")
    ended(w, parent, "TIMEOUT")
    kw = {}
    if how == "queue-full":
        kw["jobs"] = ("1", "1")
    else:
        w.fake.update(fail_sbatch_call=len(w.fake.calls("sbatch")) + 1)
    text = end_crystal(w, "AFM-1", **kw)
    rows = branch(w, "AFM-2")
    assert rows[-1]["status"] == "held" and rows[-1]["settings"].get("frame_branch") == \
        parent["settings"]["frame_branch"], why(w) + text[-1500:]
    assert decision(w) is None and not second(w, "SP2")
    end_crystal(w, "FM")
    w.mace("workflow", "--process", w.wid)
    assert decision(w) is None, why(w)
    succ = branch(w, "AFM-2")[-1]
    assert succ["status"] == "submitted", succ
    complete(w, succ["calc_id"], crystal_sp("AFM-2")[1], files=((".f9", STANDIN_F9),))
    assert (decision(w) or {}).get("chosen") == ["AFM-2"] and len(second(w, "SP2")) == 1, why(w)


def test_qe_recovery_put_off_by_the_budget_holds_the_choice_on_a_prepared_row(tmp_path):
    """AFM-2's SCF does not converge and its resubmission is refused (no budget slot): recovery prepares the row
    (``pending``, in AFM-2's branch) and the parent stays failed; the choice waits; ``mace recover`` submits the
    prepared row and its end decides."""
    w = qe(tmp_path)
    end_qe(w, "FM")
    end_qe(w, "AFM-1")
    parent = first(w, "AFM-2")
    w.fake.update(fail_sbatch_call=len(w.fake.calls("sbatch")) + 1)
    text = fail_qe(w, "AFM-2")
    rows = branch(w, "AFM-2")
    assert len(rows) == 2 and rows[-1]["status"] == "pending", text[-3000:]
    assert rows[-1]["settings"].get("frame_branch") == parent["settings"]["frame_branch"]
    assert decision(w) is None and not second(w, "OPT")
    w.mace("recover", "--calc-id", parent["calc_id"], "--db", str(w.db), "--yes", check=False)
    succ = branch(w, "AFM-2")[-1]
    assert succ["status"] == "submitted", w.texts[-1][-3000:]
    end_qe(w, "AFM-2")
    assert decision(w)["chosen"] == ["AFM-2"] and len(second(w, "OPT")) == 1


def test_crystal_a_run_that_failed_for_real_is_left_out(tmp_path):
    """AFM-2's job ends FAILED without an output (no recovery covers it): the choice is made among the others,
    without waiting, with a warning naming AFM-2."""
    w = crystal(tmp_path)
    end_crystal(w, "FM")
    parent = first(w, "AFM-2")
    ended(w, parent, "FAILED")
    text = end_crystal(w, "AFM-1")
    row = w.row(parent["calc_id"])
    assert row["status"] == "failed" and len(branch(w, "AFM-2")) == 1, text[-3000:]
    d = decision(w)
    assert d is not None and d["state"] == "chosen" and "AFM-2" not in d["chosen"], text[-3000:]
    assert d["warning"].startswith("AFM-2 failed (") and "the choice was made without it" in d["warning"]
    assert len(second(w, "SP2")) == 1
