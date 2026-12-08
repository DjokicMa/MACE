"""The choice among a structure's magnetic orderings in the workflow engine (MAG-SPEC §12.4): the gate after the
screening step, the decision file, the sweep, the start of the chosen ordering's next step, the finish. Every
workflow runs through ``mace_cli`` with the logging fake SLURM and every job ends through the completion step a job
script runs (``tests/mag_callback.py``) on the example suite's real NiO outputs (Quantum ESPRESSO at PBE: FM
+265.3, AFM-1 +305.6, AFM-2 0 meV per formula unit; CRYSTAL at the suite's method). No row's status is set by hand.

What no replayed output gives is made in the completion step's own process, named in each case: the step's
generator replaced by one that writes no input, ``choice.decide`` replaced by a stub that returns a given decision,
the extraction of a run's results made to store nothing (``EnhancedCrystalQueueManager.extract_and_store_properties``
and ``_code_store``, the routes that store them for CRYSTAL and another code), and a kill between the decision file and the next step (the process
ends right after the file is written). A failed run is the suite's failed Quantum ESPRESSO output
``tests/data/qe/F13a_scf_maxstep/F13a_scf_maxstep.pwo`` (the SCF did not converge), which recovery resubmits once
and then gives up on.
"""
import itertools
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from mag_callback import (CRYSTAL_NIO, QE_NIO, STANDIN_F9, EXPORT_RE, TIMEOUT, Workflow, _fresh, _job_script,
                          crystal_sp, output_path, qe_sp)

pytest.importorskip("ase", reason="the CIF conversion reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")

IDS = ["FM", "AFM-1", "AFM-2"]
RULE = {"order": "antiferromagnetic", "cell": "2x", "pick": "first:3", "with_fm": True, "with_nm": False}
F13A = REPO_ROOT / "tests" / "data" / "qe" / "F13a_scf_maxstep" / "F13a_scf_maxstep.pwo"
#: the completion step's own process, with ``patch`` (Python) run first and then the queue manager's ``main`` (the
#: function its script runs), so a patch of the manager's class applies
_PATCHED = r'''
import sys
exec(sys.argv[1])
sys.argv = sys.argv[2:]
import mace.queue.manager as _manager
_manager.main()
'''
#: a stub of ``choice.decide`` that returns the real decision with ``CHANGE`` (a dict) laid over it
STUB_DECIDE = '''
import mace.magnetic.choice as _c
_real = _c.decide
def _stub(rows, **kw):
    d = _real(rows, **kw)
    d.update(CHANGE)
    return d
_c.decide = _stub
'''
#: the step generators write no input (every generator of the engine returns None)
NO_INPUT = '''
from mace.workflow.engine import WorkflowEngine as _E
_E._advance_edges = lambda self, *a, **k: []
'''
#: the run's results are not stored (the extraction both codes' completion routes call stores nothing)
NOT_STORED = '''
from mace.queue.manager import EnhancedCrystalQueueManager as _M
_M.extract_and_store_properties = lambda self, calc: None
_M._code_store = lambda self, calc, backend, label, out, strict=False: "not stored: a test stores nothing"
'''
#: the process ends right after the decision file is written (a kill between the file and the next step)
KILL_AFTER_FILE = '''
import os
import mace.magnetic.choice as _c
_write = _c.write
def _w(folder, decision):
    p = _write(folder, decision)
    os._exit(0)
_c.write = _w
'''
#: every call of the gate counted in COUNT_FILE
COUNT_GATE = '''
import mace.magnetic.choice as _c
_g = _c.gate
def _gate(*a, **k):
    with open(COUNT_FILE, "a") as fh:
        fh.write("gate\\n")
    return _g(*a, **k)
_c.gate = _gate
'''


def _plan_edit(w, **keys):
    plan = json.loads(Path(w.plan_file).read_text())
    plan.update(keys)
    Path(w.plan_file).write_text(json.dumps(plan, indent=1))
    return plan


def crystal(tmp, *, sequence=("SP", "SP2"), choice=None, archive=True, rule=None):
    """A CRYSTAL workflow of the suite's NiO at the suite's method, the rule "lowest", executed (MAG-m's form)."""
    w = Workflow(tmp)
    w.file("cif2d12_options.json", (CRYSTAL_NIO / "cif2d12_options.json").read_text())
    w.file("NiO.cif", (CRYSTAL_NIO / "NiO.cif").read_text())
    seq = list(sequence)
    given = ["OPT" if t == "SP2" else t for t in seq]
    spec = {"version": 2, "inputs": {"type": "cif", "files": ["NiO.cif"], "magnetic": dict(rule or RULE)},
            "sequence": given, "steps": {"SP_1": {"settings_file": "cif2d12_options.json",
                                                  "magnetic_choice": choice or {"rule": "lowest"}}}}
    w.plan(spec)
    plan = json.loads(Path(w.plan_file).read_text())
    cfgs = plan["step_configurations"]
    for i, (t, g) in enumerate(zip(seq, given)):
        if t != g:
            cfgs[f"{t}_{i + 1}"] = {"calculation_type": "SP"}
            cfgs.pop(f"{g}_{i + 1}")
    _plan_edit(w, workflow_sequence=seq, step_configurations=cfgs,
               **({"post_completion_action": "archive"} if archive else {}))
    w.execute()
    return w


def qe(tmp, *, sequence=("SP", "OPT"), choice=None, archive=True, rule=None, edit=None):
    """A Quantum ESPRESSO workflow of the suite's NiO at PBE, the rule "lowest", executed."""
    w = Workflow(tmp)
    w.file("NiO.cif", (QE_NIO / "NiO.cif").read_text())
    steps = {"SP_1": {"code": "qe", "options": {"method.functional": "PBE", "method.dispersion": "none"},
                      "magnetic_choice": choice or {"rule": "lowest"}}}
    for i, t in enumerate(sequence[1:], 2):
        steps[f"{t}_{i}"] = {"code": "qe"}
    w.plan({"version": 2, "inputs": {"type": "cif", "files": ["NiO.cif"], "magnetic": dict(rule or RULE)},
            "sequence": list(sequence), "steps": steps})
    _plan_edit(w, **({"post_completion_action": "archive"} if archive else {}), **(edit or {}))
    w.execute()
    return w


def of_step(w, step, material="NiO"):
    rows = [r for r in w.rows() if r["material_id"] == material
            and (r["settings"].get("workflow_calc_type") or r["calc_type"]) == step]
    return sorted(rows, key=lambda r: (r["settings"].get("frame_branch") or 0, r["created_at"]))


def ordering(w, r):
    plan = json.loads(Path(w.plan_file).read_text())
    return plan["magnetic"]["structures"][r["material_id"]]["branches"][str(r["settings"]["frame_branch"])]


def first(w, oid, material="NiO"):
    """The newest first-step row of the ordering ``oid``."""
    return [r for r in of_step(w, "SP", material) if ordering(w, r) == oid][-1]


def complete(w, calc_id, output, *, files=(), patch=None, sacct="COMPLETED", write=True, jobs=("950", "50")):
    """``mag_callback.complete`` with ``patch`` (Python, run first in the completion step's process), the job's
    accounting state ``sacct``, ``write`` False for a job that wrote no output, and ``jobs`` the job script's
    ``--max-jobs`` and ``--reserve`` (("1", "1"): the queue is nearly full)."""
    row = w.row(calc_id)
    inp = Path(row["input_file"])
    if write:
        _fresh(output_path(row), output)
        for suffix, data in files:
            _fresh(inp.with_suffix(suffix), data)
    exports = dict(EXPORT_RE.findall(_job_script(inp).read_text(errors="replace")))
    job = str(row["slurm_job_id"])
    env = dict(w.env, **exports)
    env.update(SLURM_JOB_ID=job, MACE_HOME=str(REPO_ROOT), PYTHONPATH=str(REPO_ROOT))
    end = (datetime.now() - timedelta(minutes=5)).replace(microsecond=0).isoformat()
    w.fake.remove_record(job)
    acct = dict(w.fake.load().get("sacct") or {})
    acct[job] = [[job, sacct, end]]
    w.fake.update(sacct=acct)
    ctx = exports.get("MACE_CONTEXT_DIR")
    db = Path(ctx) / "materials.db" if ctx else Path(exports.get("MACE_DB_PATH") or w.db)
    lead = [sys.executable, "-c", _PATCHED, patch] if patch else [sys.executable]
    p = subprocess.run([*lead, str(REPO_ROOT / "mace" / "queue" / "manager.py"), "--max-jobs", jobs[0],
                        "--reserve", jobs[1], "--max-submit", "10", "--callback-mode", "completion",
                        "--max-recovery-attempts", "3", "--db-path", str(db)],
                       env=env, cwd=str(inp.parent), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       timeout=TIMEOUT)
    text = p.stdout + p.stderr
    w.texts.append(text)
    assert p.returncode == 0, text[-6000:]
    return text


def end_qe(w, oid, *, as_=None, material="NiO", **kw):
    _, pwo, xml = qe_sp(as_ or oid)
    return complete(w, first(w, oid, material)["calc_id"], pwo, files=((".xml", xml),), **kw)


def end_crystal(w, oid, *, as_=None, **kw):
    return complete(w, first(w, oid)["calc_id"], crystal_sp(as_ or oid)[1], files=((".f9", STANDIN_F9),), **kw)


def fail_qe(w, oid, **kw):
    return complete(w, first(w, oid)["calc_id"], F13A.read_bytes(), sacct="FAILED", **kw)


def study_dir(w, material="NiO"):
    return w.outputs / "step_001_SP" / material


def decision(w, material="NiO"):
    from mace.magnetic import choice
    return choice.load(study_dir(w, material))


def second(w, step, material="NiO"):
    return of_step(w, step, material)


def expected(w):
    """What "Continue With... lowest" selects from the screening runs of the workflow's own database (the card's
    rule, ``rows.select_orderings``): the decision must be the same."""
    from mace.properties import rows
    con = sqlite3.connect(str(w.db))
    try:
        return [s["ordering"] for s in rows.select_orderings(rows.orderings(con, "NiO"), "lowest")["selected"]]
    finally:
        con.close()


def atomspin(deck_text):
    lines = [x.split("#", 1)[0].strip() for x in deck_text.splitlines()]
    if "ATOMSPIN" not in [x.upper() for x in lines]:
        return None
    i = [x.upper() for x in lines].index("ATOMSPIN")
    n = int(lines[i + 1].split()[0])
    nums = " ".join(lines[i + 1:i + 1 + n + 1]).split()[1:1 + 2 * n]
    return [int(s) for s in nums[1::2]]


def refused(w, row):
    return w.row(row["calc_id"])["settings"].get("handoff_refused") or []


def same(d):
    """A decision without what differs between two workflows (its time, the calc ids)."""
    return {"state": d["state"], "chosen": d["chosen"], "chosen_branches": d["chosen_branches"], "near": d["near"],
            "starts": d["starts"], "warning": d["warning"], "this": [(e["id"], e["this"]) for e in d["table"]]}


# --- the order of the completions ----------------------------------------------------------------------------------

def test_qe_every_order_of_the_completions_gives_one_decision_and_one_next_step(tmp_path):
    """The three screening runs end in every order: the same decision, made when the last ends (before it: no file
    and no second-step row), and exactly one OPT, of the chosen ordering, started from its parent's moments."""
    got = []
    for k, order in enumerate(itertools.permutations(IDS)):
        w = qe(tmp_path / f"o{k}")
        for n, oid in enumerate(order):
            assert decision(w) is None and not second(w, "OPT")
            end_qe(w, oid)
        d = decision(w)
        assert d is not None and d["state"] == "chosen", order
        assert d["chosen"] == expected(w) == ["AFM-2"], order
        opt = second(w, "OPT")
        assert len(opt) == 1 and ordering(w, opt[0]) == "AFM-2", (order, [ordering(w, r) for r in opt])
        assert opt[0]["settings"]["parent_calc_id"] == first(w, "AFM-2")["calc_id"]
        text = Path(opt[0]["input_file"]).read_text()
        assert "nspin = 2" in text.replace("  ", " ") or "nspin=2" in text.replace(" ", "")
        got.append(same(d))
        end_qe(w, "AFM-2")                       # a second callback of the chosen run's job: nothing new
        assert len(second(w, "OPT")) == 1 and same(decision(w)) == got[-1]
    assert all(g == got[0] for g in got)


@pytest.mark.parametrize("order", [("AFM-2", "FM", "AFM-1"), ("FM", "AFM-1", "AFM-2")], ids=["chosen-first",
                                                                                           "chosen-last"])
def test_crystal_the_chosen_ordering_alone_goes_on_with_its_spins(tmp_path, order):
    w = crystal(tmp_path)
    for oid in order:
        assert decision(w) is None and not second(w, "SP2")
        end_crystal(w, oid)
    d = decision(w)
    assert d["state"] == "chosen" and d["chosen"] == expected(w), d
    (sp2,) = second(w, "SP2")
    chosen = d["chosen"][0]
    assert ordering(w, sp2) == chosen and d["starts"] == {str(sp2["settings"]["frame_branch"]): None}
    parent = first(w, chosen)
    assert atomspin(Path(sp2["input_file"]).read_text()) == atomspin(Path(parent["input_file"]).read_text())
    from mace.magnetic import study
    found = study.find(Path(sp2["input_file"]))
    assert found is not None and found[1]["id"] == chosen and "reached" not in found[1]
    # the display copy on every sibling (the decision's authority stays the file)
    for oid in IDS:
        copy = w.row(first(w, oid)["calc_id"])["settings"].get("magnetic_choice")
        assert copy == {"this": "chosen" if oid == chosen else "not chosen", "chosen": d["chosen"],
                        "decided": d["decided"]}, (oid, copy)


# --- resume, refusals, auto-progression -----------------------------------------------------------------------------

def test_qe_resume_of_a_paused_workflow_decides_once(tmp_path):
    """Paused while the three screening runs end: completed and unprocessed; ``--resume``: one decision file, one
    OPT, the display copy on every sibling."""
    w = qe(tmp_path)
    w.mace("workflow", "--pause", w.wid)
    for oid in IDS:
        end_qe(w, oid)
    assert decision(w) is None and not second(w, "OPT")
    w.mace("workflow", "--resume", w.wid)
    d = decision(w)
    assert d["chosen"] == ["AFM-2"] and len(second(w, "OPT")) == 1
    for oid in IDS:
        assert w.row(first(w, oid)["calc_id"])["settings"].get("magnetic_choice", {}).get("chosen") == ["AFM-2"], oid
    w.mace("workflow", "--resume", w.wid)
    assert len(second(w, "OPT")) == 1 and decision(w) == d


def test_crystal_a_next_step_that_writes_no_input_is_one_stored_refusal(tmp_path):
    """The chosen run ends last and its next step's generator writes no input (the step generators replaced in the
    completion step's process): the decision file is readable, and the completing row keeps one refusal "no input
    was written for SP2_2", also after a second callback and ``--process``."""
    w = crystal(tmp_path, archive=False)
    for oid in ("FM", "AFM-1"):
        end_crystal(w, oid)
    end_crystal(w, "AFM-2", patch=NO_INPUT)
    d = decision(w)
    assert d["state"] == "chosen" and d["chosen"] == ["AFM-2"] and not second(w, "SP2")
    want = [{"step": "SP2_2", "reason": "no input was written for SP2_2: see the completion step's output",
             "fix": None}]
    assert refused(w, first(w, "AFM-2")) == want
    end_crystal(w, "AFM-2", patch=NO_INPUT)
    w.mace("workflow", "--process", w.wid)
    assert refused(w, first(w, "AFM-2")) == want and not second(w, "SP2")


def test_qe_auto_progression_off_decides_nothing(tmp_path):
    w = qe(tmp_path, edit={"execution_settings": {"auto_progression": False}})
    for oid in IDS:
        end_qe(w, oid)
    assert decision(w) is None and not second(w, "OPT")


# --- runs that failed, were canceled, were not stored ---------------------------------------------------------------

def test_qe_a_branch_that_failed_for_real_is_left_out_with_a_warning(tmp_path):
    """AFM-2 fails, recovery resubmits it once, the resubmitted run fails again and recovery gives up: the choice is
    made among the others, its warning names AFM-2, the workflow goes on."""
    w = qe(tmp_path)
    end_qe(w, "FM")
    end_qe(w, "AFM-1")
    fail_qe(w, "AFM-2")
    assert decision(w) is None                   # recovery resubmitted it: the branch is unfinished
    again = first(w, "AFM-2")
    assert again["status"] == "submitted" and again["settings"].get("frame_branch") == 3
    fail_qe(w, "AFM-2")
    d = decision(w)
    assert d["state"] == "chosen" and d["chosen"] == ["FM"]
    assert d["warning"].startswith("AFM-2 failed (") and "the choice was made without it" in d["warning"]
    (opt,) = second(w, "OPT")
    assert ordering(w, opt) == "FM"


def test_qe_a_branch_whose_recovery_was_put_off_holds_the_choice(tmp_path):
    """Paused when AFM-2 fails: its recovery is put off (not given up); after ``--resume`` the choice waits for it
    (``choice.read`` names ``mace recover --calc-id``); the resubmitted run ends: the choice is made."""
    from mace.magnetic import choice
    w = qe(tmp_path)
    end_qe(w, "FM")
    end_qe(w, "AFM-1")
    w.mace("workflow", "--pause", w.wid)
    fail_qe(w, "AFM-2")
    w.mace("workflow", "--resume", w.wid)
    assert decision(w) is None and not second(w, "OPT")
    got = choice.read(w.root, w.wid, "NiO", squeue=[])
    (wait,) = got["waits_for"]
    assert (got["state"], wait["id"], wait["cause"]) == ("waiting", "AFM-2", "recovery postponed")
    assert wait["command"] == f"mace recover --calc-id {wait['calc_id']}"
    w.mace("recover", "--calc-id", wait["calc_id"], "--db", str(w.db), "--yes", check=False)
    succ = [r for r in of_step(w, "SP") if ordering(w, r) == "AFM-2" and r["status"] == "submitted"]
    assert succ, w.texts[-1][-3000:]
    end_qe(w, "AFM-2")
    assert decision(w)["chosen"] == ["AFM-2"] and len(second(w, "OPT")) == 1


def test_qe_a_canceled_branch_holds_until_you_choose_without_it(tmp_path):
    """AFM-1's job is canceled with the workflow (``--cancel --yes``) and the workflow resumed: no decision, and
    the reading names ``--choose``; ``--choose --without AFM-1``: one decision "by" you, one OPT; a second
    ``--choose`` is refused."""
    from mace.magnetic import choice
    w = qe(tmp_path)
    end_qe(w, "FM")
    end_qe(w, "AFM-2")
    job = str(first(w, "AFM-1")["slurm_job_id"])
    w.mace("workflow", "--cancel", w.wid, "--yes")
    acct = dict(w.fake.load().get("sacct") or {})            # what SLURM's accounting says of a canceled job (the
    acct[job] = [[job, "CANCELLED", datetime.now().replace(microsecond=0).isoformat()]]   # fake's scancel says nothing)
    w.fake.update(sacct=acct)
    w.mace("workflow", "--resume", w.wid)
    row = first(w, "AFM-1")
    assert (row["status"], row["slurm_state"]) == ("failed", "CANCELLED"), {k: row.get(k) for k in (
        "status", "slurm_state", "error_type", "error_message")}
    assert decision(w) is None
    (wait,) = choice.read(w.root, w.wid, "NiO", squeue=[])["waits_for"]
    assert wait["cause"] == "canceled"
    assert wait["command"] == f"mace workflow --choose {w.wid} --material NiO --without AFM-1"
    p = w.mace("workflow", "--choose", w.wid, "--material", "NiO", "--without", "AFM-1")
    assert "NiO: continued with AFM-2" in p.stdout
    d = decision(w)
    assert (d["by"], d["without"], d["chosen"]) == ("you", ["AFM-1"], ["AFM-2"])
    assert dict((e["id"], e["this"]) for e in d["table"])["AFM-1"] == "left out by you"
    assert len(second(w, "OPT")) == 1
    p = w.mace("workflow", "--choose", w.wid, "--material", "NiO", check=False)
    assert p.returncode == 2 and "NiO: the choice was made (AFM-2); it cannot be remade inside the workflow" in p.stderr
    p = w.mace("workflow", "--choose", w.wid, "--material", "MnO", check=False)
    assert p.returncode == 2


def test_qe_a_run_whose_results_were_not_stored_holds_until_they_are(tmp_path):
    """AFM-1's results are not stored when its job ends (the extraction stores nothing in that step): no decision;
    ``mace analyze`` stores them and ``--resume`` decides."""
    w = qe(tmp_path)
    end_qe(w, "FM")
    end_qe(w, "AFM-2")
    end_qe(w, "AFM-1", patch=NOT_STORED)
    assert first(w, "AFM-1")["status"] == "completed" and decision(w) is None
    row = first(w, "AFM-1")
    out = output_path(row)
    w.mace("analyze", "--extract-properties", out.parent, "--output-file", out, "--calc-id", row["calc_id"],
           "--material-id", "NiO", "--db", str(w.db))
    w.mace("workflow", "--resume", w.wid)
    assert decision(w)["chosen"] == ["AFM-2"] and len(second(w, "OPT")) == 1


def test_qe_a_defaulted_nonmagnetic_run_that_failed_never_holds(tmp_path):
    """The rule without ``with_nm``: the Nonmagnetic run is added by default; it fails for real (recovery gives
    up): the choice is made without waiting for it."""
    w = qe(tmp_path, rule={k: v for k, v in RULE.items() if k != "with_nm"})
    plan = json.loads(Path(w.plan_file).read_text())
    assert "NM" in plan["magnetic"]["structures"]["NiO"]["branches"].values()
    for oid in IDS:
        end_qe(w, oid)
    assert decision(w) is None
    fail_qe(w, "NM")
    fail_qe(w, "NM")
    d = decision(w)
    assert d["chosen"] == ["AFM-2"] and "NM failed (" in (d["warning"] or "")


# --- the decision's file, late runs, within, hold, the start from the state reached ---------------------------------

def test_qe_a_kill_between_the_file_and_the_next_step(tmp_path):
    """The completion step's process ends right after the decision file is written: no OPT; ``--process`` (the
    sweep) makes exactly one and leaves the file's bytes as they were."""
    w = qe(tmp_path)
    end_qe(w, "FM")
    end_qe(w, "AFM-1")
    end_qe(w, "AFM-2", patch=KILL_AFTER_FILE)
    f = study_dir(w) / "magnetic_choice.json"
    before = f.read_bytes()
    assert not second(w, "OPT")
    w.mace("workflow", "--process", w.wid)
    assert len(second(w, "OPT")) == 1 and f.read_bytes() == before
    w.mace("workflow", "--process", w.wid)
    assert len(second(w, "OPT")) == 1 and f.read_bytes() == before


def test_qe_a_run_that_ends_after_the_choice_is_late(tmp_path):
    """You choose without AFM-1 while it runs; it ends later: added to ``late``, nothing else changes."""
    w = qe(tmp_path)
    end_qe(w, "FM")
    end_qe(w, "AFM-2")
    p = w.mace("workflow", "--choose", w.wid, "--material", "NiO", check=False)
    assert p.returncode == 2 and "AFM-1 is still running" in p.stderr
    w.mace("workflow", "--choose", w.wid, "--material", "NiO", "--without", "AFM-1")
    d = decision(w)
    end_qe(w, "AFM-1")
    after = decision(w)
    assert [x["id"] for x in after["late"]] == ["AFM-1"] and after["chosen"] == d["chosen"]
    assert dict(after, late=[]) == dict(d, late=[])
    assert [ordering(w, r) for r in second(w, "OPT")] == ["AFM-2"]


def test_qe_within_continues_with_every_ordering_inside_it(tmp_path):
    w = qe(tmp_path, choice={"rule": "lowest", "within_mev": 270})
    for oid in IDS:
        end_qe(w, oid)
    d = decision(w)
    assert sorted(d["chosen"]) == ["AFM-2", "FM"] and sorted(d["chosen_branches"]) == [1, 3]
    assert sorted(ordering(w, r) for r in second(w, "OPT")) == ["AFM-2", "FM"]


def test_qe_a_held_structure_goes_nowhere_and_keeps_its_context(tmp_path):
    """``decide`` replaced by a stub that returns ``held``: no next step, the file says why, the context is not
    archived though every run has finished."""
    w = qe(tmp_path)
    end_qe(w, "FM")
    end_qe(w, "AFM-1")
    change = {"state": "held", "chosen": [], "chosen_branches": [], "starts": {}, "reason": "a stub holds it"}
    end_qe(w, "AFM-2", patch=f"CHANGE = {change!r}\n" + STUB_DECIDE)
    d = decision(w)
    assert (d["state"], d["reason"]) == ("held", "a stub holds it") and not second(w, "OPT")
    w.mace("workflow", "--process", w.wid)
    assert w.db.is_file() and not (w.root / "archived_workflows").exists()


def test_crystal_a_chosen_run_that_ended_ferromagnetic_starts_ferromagnetic(tmp_path):
    """``decide`` replaced by a stub that says AFM-2's run ended ferromagnetic (its start every Ni up): its SP2
    deck's ATOMSPIN is ferromagnetic and its pointer records ``reached``."""
    w = crystal(tmp_path)
    end_crystal(w, "FM")
    end_crystal(w, "AFM-1")
    b = first(w, "AFM-2")["settings"]["frame_branch"]
    change = {"starts": {str(b): {"Ni": 1}}}
    end_crystal(w, "AFM-2", patch=f"CHANGE = {change!r}\n" + STUB_DECIDE)
    (sp2,) = second(w, "SP2")
    signs = atomspin(Path(sp2["input_file"]).read_text())
    assert signs is not None and set(signs) == {1}, signs
    from mace.magnetic import study
    found = study.find(Path(sp2["input_file"]))
    assert found is not None and found[1].get("reached") is not None and found[1]["carried_from"]
    assert not refused(w, first(w, "AFM-2"))


def test_qe_a_sequence_of_one_step_ends_with_the_decision(tmp_path):
    w = qe(tmp_path, sequence=("SP",))
    for oid in IDS:
        assert w.db.is_file()
        end_qe(w, oid)
    assert decision(w)["chosen"] == ["AFM-2"]
    assert not w.db.parent.is_dir() and (w.root / "archived_workflows").is_dir()


def test_qe_archived_only_when_the_chosen_ordering_has_finished(tmp_path):
    w = qe(tmp_path)
    for oid in IDS:
        end_qe(w, oid)
    assert w.db.is_file()
    (opt,) = second(w, "OPT")
    from test_mag_m_branches import qe_opt
    _, pwo, xml = qe_opt("AFM-2")
    complete(w, opt["calc_id"], pwo, files=((".xml", xml),))
    assert not w.db.parent.is_dir() and (w.root / "archived_workflows").is_dir()


# --- workflows the gate never touches -------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["plain", "all"])
def test_the_gate_is_never_asked_without_the_rule_lowest(tmp_path, kind):
    """A workflow without orderings and one with the rule "all": the gate is never called (counted in the
    completion step's process), and every ordering of "all" goes on."""
    count = tmp_path / "gate-calls.txt"
    patch = f"COUNT_FILE = {str(count)!r}\n" + COUNT_GATE
    if kind == "plain":
        w = Workflow(tmp_path / "w")
        w.file("NiO.cif", (QE_NIO / "NiO.cif").read_text())
        w.plan({"version": 2, "inputs": {"type": "cif", "files": ["NiO.cif"]}, "sequence": ["SP", "OPT"],
                "steps": {"SP_1": {"code": "qe", "options": {"method.functional": "PBE",
                                                             "method.dispersion": "none"}}, "OPT_2": {"code": "qe"}}})
        w.execute()
        (sp,) = of_step(w, "SP")
        _, pwo, xml = qe_sp("FM")
        complete(w, sp["calc_id"], pwo, files=((".xml", xml),), patch=patch)
        assert len(second(w, "OPT")) == 1
    else:
        w = qe(tmp_path / "w", choice={"rule": "all"})
        for oid in IDS:
            end_qe(w, oid, patch=patch)
        assert len(second(w, "OPT")) == 3 and decision(w) is None
    assert not count.exists()
