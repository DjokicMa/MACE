"""UXR2-f: the workflow status texts, through ``mace workflow --status ID`` (and ``--json``), the one path the GUI's
Workflows view and the Properties tab's run strip print too.

1. U-058 (G1b-20): a hand-off record's answers print one line each in words ("MD supercell: used",
   "FREQ geometry: as read (no reoptimization)"), from ``mace.codes.handoff``'s ``ANSWER_LABELS`` and
   ``ANSWER_WORDS``, born beside the choices; the GUI form's row labels are the same table. A FREQ run on its
   parent's geometry as it is reads "Flagged: not a stationary point". A frame blocked by its branch's failed step
   says why in the view's own words, "SP (step 2), frame 100 failed"; an unbranched step keeps 1.1.6's "SP failed".
   The status node's contract text ("geometry from LAMMPS NVT, frame 40") does not change.
2. U-440: a TRANSPORT inside a sampled-frame branch gets a node for the DOSS MACE adds for it, after the TRANSPORT
   (as the unbranched one), with one sub-node per branch; the TRANSPORT frame waits for it with the reason it had.
3. The "Fix:" line of a refused edge is the spec check's own text (``spec.EDGE_FIX``).

The plans and rows are ``tests/test_status_codes.py``'s (as the engine writes them) and, for 2, the engine's own run
of ``tests/test_engine_branch_crystal.py`` (its added DOSS of a branch).
"""
import json
import os
import subprocess
import sys

from helpers import MACE_CLI
import test_status_codes as T
from test_engine_branch_crystal import _crystal_sp_done, _periodic, env, row_of, rows, settings_of  # noqa: F401
from test_engine_codes import WID as ENGINE_WID


def _status(folder, *extra, wid=T.WID):
    e = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--status", wid, *extra],
                       cwd=str(folder), env=e, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p.stdout


def _block(text):
    return text.split("  Hand-offs:\n", 1)[1]


# --- 1: U-058 --------------------------------------------------------------------------------------------------------

def test_the_answers_print_in_words_one_line_each(tmp_path):
    from mace.codes.handoff import FREQ_DIRECT
    T.plan(tmp_path, ["OPT", "FREQ"], {"OPT": {"code": "qe", "calculation_type": "OPT"},
                                       "FREQ": {"calculation_type": "FREQ", "handoff": {"freq_geometry": "direct"}}})
    T.database(tmp_path, [
        T.row("q1", "OPT", code="qe", workflow_calc_type="OPT", workflow_step=1),
        T.edge("q1", "FREQ", 2, code="crystal", flags={"nonstationary": True}, generation_method="handoff",
               record={"answers": {"freq_geometry": "direct", "md_supercell": "use", "lammps_supercell": "rule"},
                       "notes": [FREQ_DIRECT]})])
    block = _block(_status(tmp_path))
    assert "      FREQ geometry: as read (no reoptimization)\n" in block, block
    assert "      MD supercell: used\n" in block, block
    assert "      lammps_supercell: rule\n" in block, block       # a key with no words: as it is stored
    assert "Answers:" not in block
    assert "      Flagged: not a stationary point\n" in block, block
    # the contract's geometry line is unchanged
    assert "dia FREQ_2: geometry from QE OPT\n" in block


def test_both_flags_share_one_line():
    from mace.workflow import status as S
    assert S.handoff_lines({}, {"nonstationary": True, "frame_fallback": True}) == [
        "Flagged: not a stationary point, frame fallback"]


def test_the_form_rows_and_the_status_lines_name_an_answer_alike():
    from mace.codes.handoff import ANSWER_LABELS, ANSWER_WORDS, DISPERSION_DROP, FREQ_CHOICES, MD_SUPERCELL_CHOICES
    from mace.gui.code_setup import HANDOFF_ROWS
    assert HANDOFF_ROWS == ANSWER_LABELS
    # every choice of the three answers has its words
    for key, choices in (("freq_geometry", FREQ_CHOICES), ("md_supercell", MD_SUPERCELL_CHOICES),
                         ("dispersion_drop", DISPERSION_DROP)):
        assert all((key, c) in ANSWER_WORDS for c in choices), key


def test_a_frame_blocked_by_its_branch_says_which_frame_in_words(tmp_path):
    T._sampled(tmp_path)
    st = json.loads(_status(tmp_path, "--json"))
    sp2 = next(n for n in st["materials"][0]["nodes"] if n["step"] == "SP2_3")
    f100 = sp2["frames"][2]
    assert (f100["step"], f100["state"], f100["reason"]) == ("SP2_3#f100", "blocked", "SP (step 2), frame 100 failed")


def test_an_unbranched_step_keeps_its_reason(tmp_path):
    T.plan(tmp_path, ["OPT", "SP"], version=None)
    T.database(tmp_path, [T.row("o", "OPT", status="failed")])
    st = json.loads(_status(tmp_path, "--json"))
    assert st["materials"][0]["nodes"][1]["reason"] == "OPT failed"


# --- 2: U-440 --------------------------------------------------------------------------------------------------------

def test_a_branch_transport_gets_a_node_for_its_added_doss(env, monkeypatch):
    root, fake, eng, md, sps, sp2 = _periodic(
        env, monkeypatch, ["MD", "SP", "SP2", "TRANSPORT"],
        {"TRANSPORT": {"calculation_type": "TRANSPORT", "frame_branches": True}})
    material = row_of(root, md)["material_id"]
    first = sp2[0]
    b = settings_of(first)["frame_branch"]
    _crystal_sp_done(root, first)
    eng.execute_workflow_step(material, first["calc_id"])
    (doss,) = [r for r in rows(root) if r["calc_type"] == "DOSS"]
    st = json.loads(_status(root, "--json", wid=ENGINE_WID))
    (m,) = st["materials"]
    steps = [n["step"] for n in m["nodes"]]
    assert steps[-2:] == ["TRANSPORT_4", "DOSS (added for TRANSPORT)"], steps
    tr, added = m["nodes"][-2], m["nodes"][-1]
    # one sub-node per branch that has an added DOSS, keyed as the view finds a frame
    assert [(f["step"], f["frame"], f["calc_id"]) for f in added["frames"]] == [
        (f"DOSS (added for TRANSPORT)#f{b}", b, doss["calc_id"])]
    (fd,) = added["frames"]
    assert fd["calc_type"] == "DOSS" and fd["state"] not in ("planned", "blocked"), fd
    assert fd["parent"] == next(f for f in tr["frames"] if f["frame"] == b)["parent"]
    assert added["parent"] == tr["parent"] and added["added_for"] == "TRANSPORT_4"
    # the TRANSPORT frame keeps its state and its reason, character for character
    f = next(f for f in tr["frames"] if f["frame"] == b)
    assert (f["state"], f["reason"]) == ("waiting", f"waiting for the added DOSS ({doss['calc_id']})")
    # the DOSS frame is counted, as the unbranched one: every frame of every node once
    every = [x["state"] for n in m["nodes"] for x in (n.get("frames") or [n])]
    assert sum(st["counts"].values()) == len(every)


# --- 3: the "Fix:" line ----------------------------------------------------------------------------------------------

def test_a_refused_edge_prints_the_spec_checks_fix(tmp_path):
    from mace.workflow.spec import EDGE_FIX
    T.plan(tmp_path, ["OPT", "BAND"], {"OPT": {"code": "qe", "calculation_type": "OPT"}})
    refusal = {"step": "BAND_2", "reason": "BAND needs a CRYSTAL wavefunction", "fix": "SP@crystal"}
    T.database(tmp_path, [T.row("q1", "OPT", code="qe", workflow_calc_type="OPT", workflow_step=1,
                                handoff_refused=[refusal])])
    block = _block(_status(tmp_path))
    fix = EDGE_FIX.format(fix="SP@crystal", key="BAND_2")
    assert f"    dia BAND_2: not started: BAND needs a CRYSTAL wavefunction{fix}\n" in block, block
