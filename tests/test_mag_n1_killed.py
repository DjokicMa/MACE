"""A screening job the scheduler killed (MAG-SPEC §12.4 "A screening job that the scheduler killed"): its row stays
queued and no completion step runs for it. The other runs' completion steps leave the choice waiting, and the
reading for the status says the job is no longer in the queue; ``mace workflow --resume`` first runs one completion
pass of the queue manager on the workflow's own context, which records how the job ended (recovery resubmits a run
that ran out of time) and says so on its closing line; the resubmitted run stays in its branch, and its end makes
the choice. A workflow without orderings: ``--resume`` makes no completion pass.

The CRYSTAL workflow of ``tests/test_mag_n1_gate.py`` (the suite's NiO at its method, real outputs), the fake SLURM:
the killed job is taken out of the fake queue with its accounting saying TIMEOUT and no output written."""
import json
from datetime import datetime, timedelta

import pytest

from mag_callback import QE_NIO, Workflow
from test_mag_n1_gate import crystal, decision, end_crystal, first, ordering, second

pytest.importorskip("ase", reason="the CIF conversion reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")


def kill(w, oid):
    """The job of ``oid``'s screening row leaves the queue without an output, its accounting says TIMEOUT."""
    row = first(w, oid)
    job = str(row["slurm_job_id"])
    end = (datetime.now() - timedelta(minutes=5)).replace(microsecond=0).isoformat()
    w.fake.remove_record(job)
    acct = dict(w.fake.load().get("sacct") or {})
    acct[job] = [[job, "TIMEOUT", end]]
    w.fake.update(sacct=acct)
    return row


def test_crystal_a_killed_screening_job_is_recorded_by_resume_and_the_choice_follows(tmp_path):
    from mace.magnetic import choice
    w = crystal(tmp_path)
    end_crystal(w, "FM")
    end_crystal(w, "AFM-1")
    killed = kill(w, "AFM-2")                    # after the last completion step: nothing runs for it
    assert decision(w) is None and first(w, "AFM-2")["status"] in ("submitted", "running")
    got = choice.read(w.root, w.wid, "NiO", squeue=[], now=datetime.now() + timedelta(hours=1))
    (wait,) = got["waits_for"]
    assert (wait["id"], wait["cause"], wait["job_in_queue"]) == ("AFM-2", "running", False)
    assert got["command"] == wait["command"] == f"mace workflow --resume {w.wid}"
    p = w.mace("workflow", "--resume", w.wid)
    assert "Completion pass: 1 run recorded as failed, 1 resubmitted" in p.stdout, p.stdout[-700:]
    assert w.row(killed["calc_id"])["status"] == "resubmitted"
    succ = first(w, "AFM-2")
    assert succ["calc_id"] != killed["calc_id"] and succ["settings"].get("frame_branch") == \
        killed["settings"]["frame_branch"]
    assert decision(w) is None and not second(w, "SP2")
    end_crystal(w, "AFM-2")
    d = decision(w)
    assert d is not None, choice.read(w.root, w.wid, "NiO", squeue=[])
    assert d["state"] == "chosen" and [ordering(w, r) for r in second(w, "SP2")] == d["chosen"]


def test_resume_without_orderings_makes_no_completion_pass(tmp_path):
    w = Workflow(tmp_path / "w")
    w.file("NiO.cif", (QE_NIO / "NiO.cif").read_text())
    w.plan({"version": 2, "inputs": {"type": "cif", "files": ["NiO.cif"]}, "sequence": ["SP", "OPT"],
            "steps": {"SP_1": {"code": "qe", "options": {"method.functional": "PBE", "method.dispersion": "none"}},
                      "OPT_2": {"code": "qe"}}})
    w.execute()
    w.mace("workflow", "--pause", w.wid)
    p = w.mace("workflow", "--resume", w.wid, "--json")
    doc = json.loads(p.stdout)
    assert "completion_pass" not in doc and doc["steps_started"] == 0
    p = w.mace("workflow", "--resume", w.wid)
    assert p.stdout.strip().splitlines()[-1] == f"{w.wid} is active again; 0 held step(s) started."
    assert "Completion pass" not in p.stdout + p.stderr
