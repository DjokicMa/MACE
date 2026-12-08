"""Where the choice among a structure's magnetic orderings is seen (MAG-SPEC §12.4 "Where it is seen"): the block
"Orderings:" of ``mace workflow --status`` (one line per structure and its sub-lines), the screening cell's
"· chose AFM-2", the ``orderings`` entries of ``--status --json`` (``mace.magnetic.choice.read``'s answer field for
field, with the lines), and the line of the workflow's choice under the Database's "Magnetic orderings"
(``mace database --action orderings``, from the one row builder ``rows.orderings``).

The lines of the real run of both codes (``tests/data/mag_golden/workflow/real_run/{qe,crystal}/magnetic_choice.json``,
the decisions MACE wrote on a cluster node) are checked as the status prints them. Every other case runs a workflow of
``tests/test_mag_n1_gate.py`` through ``mace_cli`` with the fake SLURM, its jobs ended through the completion step on
the example suite's real NiO outputs; what no replayed output gives is made in the completion step's own process as
that file does (``choice.decide`` replaced by one that changes the real decision). A job the scheduler killed is dated
an hour back (its row's ``submitted_at`` and ``created_at``), so the status does not take it for one just submitted.

A workflow with the rule "all", a sampled-frame workflow and a workflow without orderings have no ``orderings`` key and
no block (their status is otherwise what it was: ``tests/test_status_codes.py``).
"""
import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from conftest import REPO_ROOT

REAL = REPO_ROOT / "tests" / "data" / "mag_golden" / "workflow" / "real_run"
K_NOISE = ("Energies are compared per formula unit between cells of different size and symmetry; differences of a "
           "few meV can come from the k-point meshes.")
#: ``choice.decide`` replaced by one that changes the real decision with ``EDIT`` (Python run on the decision ``d``)
EDIT_DECIDE = '''
import mace.magnetic.choice as _c
_real = _c.decide
def _stub(rows, **kw):
    d = _real(rows, **kw)
    by = {e["id"]: e for e in d["table"]}
    exec(EDIT, {"d": d, "by": by})
    return d
_c.decide = _stub
'''


# --- the real run's decisions, as the status prints them -----------------------------------------------------------

@pytest.mark.parametrize("code, others, spread", [("qe", "FM +265.3, AFM-1 +305.6, Nonmagnetic +774.5", 65),
                                                  ("crystal", "FM +101.9, AFM-1 +119.3, Nonmagnetic +2355", 89)])
def test_the_real_runs_choice_reads_as_the_status_prints_it(code, others, spread):
    from mace.workflow import status
    decision = json.loads((REAL / code / "magnetic_choice.json").read_text(encoding="utf-8"))
    entry = status.ordering_entry("NiO", "SP_1", 4, decision, decision["workflow_id"])
    assert {k: entry[k] for k in decision} == decision
    assert status.orderings_lines({"orderings": [entry]}) == [
        f"    NiO SP: chose AFM-2 of 4 ({others} meV per formula unit)",
        f"      Warning: {K_NOISE} FM and AFM-1 differ in k-point density by {spread} %."]


# --- workflows through mace_cli ------------------------------------------------------------------------------------

def _gate():
    pytest.importorskip("ase", reason="the CIF conversion reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the orderings are searched with spglib")
    import test_mag_n1_gate as G
    return G


def _status(w):
    text = w.status().stdout
    doc = json.loads(w.status("--json").stdout)
    return text, doc


def _block(text):
    """The lines under "Orderings:" (to the next empty line)."""
    lines = text.splitlines()
    i = lines.index("  Orderings:")
    out = []
    for line in lines[i + 1:]:
        if not line.strip():
            break
        out.append(line)
    return out


def _entry(doc):
    (e,) = doc["orderings"]
    return e


def _read(w, entry):
    """``choice.read``'s answer as the status gives it (the queue's answer left out where the status read the fake's
    queue and this process does not)."""
    from mace.magnetic import choice
    got = choice.read(w.root, w.wid, "NiO", squeue=None)
    assert {k: entry[k] for k in got if k not in ("waits_for", "command")} == \
        {k: v for k, v in got.items() if k not in ("waits_for", "command")}
    return got


def test_qe_the_block_waits_then_names_the_choice_in_the_status_and_the_database(tmp_path):
    G = _gate()
    w = G.qe(tmp_path, archive=False)
    G.end_qe(w, "FM")
    G.end_qe(w, "AFM-1")
    text, doc = _status(w)
    assert _block(text) == ["    NiO SP: 2 of 3 orderings finished; the choice waits for AFM-2"]
    e = _entry(doc)
    assert (e["state"], e["finished"], e["total"], [x["id"] for x in e["waits_for"]]) == ("waiting", 2, 3, ["AFM-2"])
    assert " · chose" not in text
    _read(w, e)
    G.end_qe(w, "AFM-2")
    text, doc = _status(w)
    d = G.decision(w)
    e = _entry(doc)
    assert {k: e[k] for k in d} == d == _read(w, e)
    assert (e["material"], e["step"], e["of"], e["chosen"]) == ("NiO", "SP_1", 3, ["AFM-2"])
    assert _block(text) == [
        "    NiO SP: chose AFM-2 of 3 (FM +265.3, AFM-1 +305.6 meV per formula unit)",
        f"      Warning: {K_NOISE} FM and AFM-1 differ in k-point density by 65 %."]
    (row,) = [x for x in text.splitlines() if x.startswith("  NiO ")]
    assert "completed 3/3 orderings · chose AFM-2" in row, text
    # the Database's card: one line from the display copy on the screening rows
    plan = json.loads(Path(w.plan_file).read_text())
    want = f"Workflow {plan.get('label') or w.wid} continued with AFM-2."
    p = w.mace("database", "--action", "orderings", "--material-id", "NiO", "--db-path", w.db)
    assert want in p.stdout.splitlines(), p.stdout[-2000:]
    con = sqlite3.connect(str(w.db))
    try:
        from mace.properties import rows
        got = rows.orderings(con, "NiO")["workflow_choice"]
    finally:
        con.close()
    assert [(c["workflow"], c["chosen"], c["line"], c["warning"]) for c in got] == [(w.wid, ["AFM-2"], want, None)]


def test_qe_a_failed_ordering_is_a_warning_line(tmp_path):
    G = _gate()
    w = G.qe(tmp_path, archive=False)
    G.end_qe(w, "FM")
    G.end_qe(w, "AFM-1")
    G.fail_qe(w, "AFM-2")
    G.fail_qe(w, "AFM-2")
    d = G.decision(w)
    text, doc = _status(w)
    block = _block(text)
    assert block[0] == "    NiO SP: chose FM of 3 (AFM-1 +40.36 meV per formula unit)", block
    assert f"      Warning: {d['warning']}" in block and d["warning"].startswith("AFM-2 failed (")
    assert d["warning"].endswith("): the choice was made without it")
    con = sqlite3.connect(str(w.db))
    try:
        from mace.properties import rows
        (c,) = rows.orderings(con, "NiO")["workflow_choice"]
    finally:
        con.close()
    assert c["warning"] == f"Warning: {d['warning']}."


def test_qe_a_canceled_ordering_names_the_command_then_is_left_out_by_you(tmp_path):
    G = _gate()
    w = G.qe(tmp_path, archive=False)
    G.end_qe(w, "FM")
    G.end_qe(w, "AFM-2")
    job = str(G.first(w, "AFM-1")["slurm_job_id"])
    w.mace("workflow", "--cancel", w.wid, "--yes")
    acct = dict(w.fake.load().get("sacct") or {})
    acct[job] = [[job, "CANCELLED", datetime.now().replace(microsecond=0).isoformat()]]
    w.fake.update(sacct=acct)
    w.mace("workflow", "--resume", w.wid)
    text, doc = _status(w)
    cmd = f"mace workflow --choose {w.wid} --material NiO --without AFM-1"
    assert _block(text) == ["    NiO SP: 3 of 3 orderings finished; the choice waits for AFM-1",
                            f"      AFM-1: canceled: {cmd} continues without it"]
    (wait,) = _entry(doc)["waits_for"]
    assert wait["command"] == cmd and _entry(doc)["notes"][0]["command"] == cmd
    w.mace("workflow", "--choose", w.wid, "--material", "NiO", "--without", "AFM-1")
    block = _block(_status(w)[0])
    assert block[0] == "    NiO SP: chose AFM-2 of 3 (FM +265.3 meV per formula unit)", block
    assert block[-1] == "      AFM-1: left out by you", block


def test_qe_results_not_stored_name_the_two_commands(tmp_path):
    G = _gate()
    w = G.qe(tmp_path, archive=False)
    G.end_qe(w, "FM")
    G.end_qe(w, "AFM-2")
    G.end_qe(w, "AFM-1", patch=G.NOT_STORED)
    text, _ = _status(w)
    assert _block(text) == [
        "    NiO SP: 3 of 3 orderings finished; the choice waits for AFM-1",
        f"      AFM-1: its results were not stored: mace analyze --extract-properties, then mace workflow --resume "
        f"{w.wid}"]


def test_qe_a_postponed_recovery_names_mace_recover(tmp_path):
    G = _gate()
    w = G.qe(tmp_path, archive=False)
    G.end_qe(w, "FM")
    G.end_qe(w, "AFM-1")
    w.mace("workflow", "--pause", w.wid)
    G.fail_qe(w, "AFM-2")
    w.mace("workflow", "--resume", w.wid)
    text, doc = _status(w)
    (wait,) = _entry(doc)["waits_for"]
    assert _block(text) == ["    NiO SP: 3 of 3 orderings finished; the choice waits for AFM-2",
                            f"      AFM-2: recovery is waiting: mace recover --calc-id {wait['calc_id']}"]


def test_qe_paused_with_every_ordering_finished(tmp_path):
    G = _gate()
    w = G.qe(tmp_path, archive=False)
    w.mace("workflow", "--pause", w.wid)
    for oid in G.IDS:
        G.end_qe(w, oid)
    text, doc = _status(w)
    assert _block(text) == ["    NiO SP: 3 of 3 orderings finished; the choice is made when the workflow is resumed"]
    assert (_entry(doc)["state"], _entry(doc)["finished"]) == ("paused", 3)


def test_crystal_a_killed_job_names_resume(tmp_path):
    G = _gate()
    import test_mag_n1_killed as K
    w = G.crystal(tmp_path, archive=False)
    G.end_crystal(w, "FM")
    G.end_crystal(w, "AFM-1")
    killed = K.kill(w, "AFM-2")
    back = (datetime.now() - timedelta(hours=1)).replace(microsecond=0).isoformat()
    con = sqlite3.connect(str(w.db))
    try:
        con.execute("UPDATE calculations SET submitted_at = ?, created_at = ? WHERE calc_id = ?",
                    (back, back, killed["calc_id"]))
        con.commit()
    finally:
        con.close()
    text, doc = _status(w)
    assert _block(text) == [
        "    NiO SP: 2 of 3 orderings finished; the choice waits for AFM-2",
        f"      AFM-2's job is no longer in the queue: mace workflow --resume {w.wid} records how it ended"], text
    e = _entry(doc)
    assert e["command"] == e["waits_for"][0]["command"] == f"mace workflow --resume {w.wid}"
    assert e["waits_for"][0]["job_in_queue"] is False


@pytest.mark.parametrize("state, line", [
    ("held", "    NiO SP: not continued: a stub holds it; kept in place: NiO waits for your choice"),
    ("blocked", "    NiO SP: no ordering to continue with: a stub blocks it")])
def test_qe_a_held_or_blocked_structure(tmp_path, state, line):
    G = _gate()
    w = G.qe(tmp_path, archive=False)
    G.end_qe(w, "FM")
    G.end_qe(w, "AFM-1")
    reason = "a stub holds it" if state == "held" else "a stub blocks it"
    change = {"state": state, "chosen": [], "chosen_branches": [], "starts": {}, "reason": reason, "near": []}
    G.end_qe(w, "AFM-2", patch=f"CHANGE = {change!r}\n" + G.STUB_DECIDE)
    text, doc = _status(w)
    assert _block(text)[0] == line
    assert _entry(doc)["state"] == state and " · chose" not in text


#: the chosen run ended ferromagnetic, a duplicate of FM, a pattern nobody set, a near neighbor
ENDED = '''
by["AFM-2"].update(state="ferromagnetic", kept=False, counts_as="FM")
by["AFM-1"].update(state="ferrimagnetic", kept=False, counts_as=None, this="changed")
d["near"] = ["FM"]
'''
#: every ordering ended nonmagnetic and the nonmagnetic state goes on
ALL_NM = '''
d.update(chosen=["NM"], chosen_branches=[], starts={}, warning="every ordering ended nonmagnetic", near=[])
'''


def test_qe_the_end_state_lines(tmp_path):
    G = _gate()
    w = G.qe(tmp_path, archive=False)
    G.end_qe(w, "FM")
    G.end_qe(w, "AFM-1")
    G.end_qe(w, "AFM-2", patch=f"EDIT = {ENDED!r}\n" + EDIT_DECIDE)
    text, _ = _status(w)
    assert _block(text) == [
        "    NiO SP: chose AFM-2 of 3 (FM +265.3, AFM-1 +305.6 meV per formula unit)",
        "      near the lowest: FM (+265.3 meV); cells of different size are compared, so this can be k-mesh noise",
        f"      Warning: {K_NOISE} FM and AFM-1 differ in k-point density by 65 %.",
        "      AFM-1 ended in a pattern that was not set (ferrimagnetic); not compared",
        "      AFM-2 ended ferromagnetic: counted as FM; its next step starts ferromagnetic"]


def test_qe_every_ordering_ended_nonmagnetic(tmp_path):
    G = _gate()
    w = G.qe(tmp_path, archive=False)
    G.end_qe(w, "FM")
    G.end_qe(w, "AFM-1")
    G.end_qe(w, "AFM-2", patch=f"EDIT = {ALL_NM!r}\n" + EDIT_DECIDE)
    text, _ = _status(w)
    block = _block(text)
    assert block[0].startswith("    NiO SP: chose Nonmagnetic of 3 (")
    assert "      continued without spin: every ordering ended nonmagnetic" in block
    assert not any(x.startswith("      Warning: every ordering") for x in block)
    con = sqlite3.connect(str(w.db))
    try:
        from mace.properties import rows
        (c,) = rows.orderings(con, "NiO")["workflow_choice"]
    finally:
        con.close()
    plan = json.loads(Path(w.plan_file).read_text())
    assert c["line"] == f"Workflow {plan.get('label') or w.wid} continued without spin: every ordering ended " \
                        f"nonmagnetic." and c["warning"] is None


# --- workflows without a choice --------------------------------------------------------------------------------------

def test_without_a_choice_there_is_no_block_and_no_key(tmp_path):
    """The rule "all" (every ordering through every step), a workflow without orderings and a sampled-frame workflow
    (``tests/test_status_codes.py``'s plan)."""
    G = _gate()
    from mag_callback import QE_NIO, Workflow
    import test_status_codes as T
    w = G.qe(tmp_path / "all", choice={"rule": "all"}, archive=False)
    for oid in G.IDS:
        G.end_qe(w, oid)
    plain = Workflow(tmp_path / "plain")
    plain.file("NiO.cif", (QE_NIO / "NiO.cif").read_text())
    plain.plan({"version": 2, "inputs": {"type": "cif", "files": ["NiO.cif"]}, "sequence": ["SP", "OPT"],
                "steps": {"SP_1": {"code": "qe", "options": {"method.functional": "PBE", "method.dispersion": "none"}},
                          "OPT_2": {"code": "qe"}}})
    plain.execute()
    for one in (w, plain):
        text, doc = _status(one)
        assert "orderings" not in doc and "Orderings:" not in text and " · chose" not in text
    from mace.workflow import status
    st = T._sampled(tmp_path / "sampled")
    assert "orderings" not in st and "Orderings:" not in status.format_status(st)


def test_a_material_no_workflow_chose_from_has_no_line(tmp_path):
    """The example suite's magnetic studies (``tests/test_mag_h_rows.py``'s database): no ``workflow_choice``."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    import test_mag_h_rows as R
    db = R.build(R._copy_studies(tmp_path / "real"), tmp_path)
    con = sqlite3.connect(str(db))
    try:
        from mace.properties import rows
        for mid in ("NiO", "CrI3"):
            doc = rows.orderings(con, mid)
            assert doc["groups"] and "workflow_choice" not in doc
    finally:
        con.close()
