"""MAG-g row 2: the state a run reached, whether it kept the order set, and what it counts as
(``mace.magnetic.states``; MAG-SPEC §7.2, §11.4, §12.4; CM-28, C2M-14, C3M-30).

``counts_as``: one case per line of its list (line 4 also with the other run changed: ``end_state``; line 5 with and
without an ``FM`` and an ``NM`` run among the runs), and with ``ALL_ORDERINGS_LOSE`` patched to ``"stop"`` the cases
of line 5 answer ``"changed"`` (the assertion that follows the switch). ``reached``: the suite's Quantum ESPRESSO NiO
run (+ and - on the two Ni, antiferromagnetic, kept), then synthetic moment lists (a global flip is kept; one of four
flipped; every moment under 0.1 μB; ligand moments; no pattern; 16 sites with 0.02 μB of noise each, CM-28; a 2-site
ferrimagnet; a weak site). The input readers: the suite's diamond ``.pwi`` and a NiO input with MACE's default
moments give no pattern; the suite's NiO antiferromagnetic input gives + - 0 0; a CRYSTAL deck's ATOMSPIN record gives
the signs per atom of the generated cell.
"""
import re
from pathlib import Path

import pytest

from mace.magnetic import states

REPO = Path(__file__).resolve().parent.parent
SUITE = REPO / "examples" / "suite" / "qe" / "2-dense-3d"
NIO = SUITE / "NiO" / "SP" / "NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04"
DIAMOND_PWI = SUITE / "diamond" / "SP" / "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwi"
NIO_D12 = REPO / "tests" / "data" / "handoff_structures" / "nio_afm.d12"

AFM1 = [1, -1, 1, -1, 0, 0, 0, 0]
AFM2 = [1, 1, -1, -1, 0, 0, 0, 0]
FM = [1, 1, 1, 1, 0, 0, 0, 0]


def run(rid, intended, *, status="completed", kept=True, state="antiferromagnetic", reached=None, multiple=2):
    return {"id": rid, "order": "antiferromagnetic" if rid.startswith("AFM") else "ferromagnetic",
            "status": status, "kept": kept, "state": state, "intended": intended,
            "reached": intended if reached is None and kept else reached, "multiple": multiple,
            "fingerprint": "f-" + rid}


# --- counts_as, one case per line of its list ---------------------------------------------------------------------

def test_line_1_a_run_that_did_not_complete_ended():
    r = run("AFM-1", AFM1, status="failed", kept=None, state=None)
    assert states.counts_as(r, [r]) == {"kind": "ended", "as": None, "label": "failed"}


@pytest.mark.parametrize("kept, state", [(None, "antiferromagnetic"), (True, None)])
def test_line_2_a_run_without_stored_results(kept, state):
    r = run("AFM-1", AFM1, kept=kept, state=state)
    assert states.counts_as(r, [r])["kind"] == "not_stored"
    assert states.counts_as(r, [r])["as"] is None


def test_line_3_a_run_that_kept_its_order_is_itself():
    r = run("AFM-2", AFM2)
    assert states.counts_as(r, [run("AFM-1", AFM1), r]) == {"kind": "itself", "as": "AFM-2", "label": "AFM-2"}


def test_line_4_the_pattern_of_another_run_of_the_same_cell():
    other = run("AFM-1", AFM1)
    flipped = [-s for s in AFM1]
    r = run("AFM-2", AFM2, kept=False, reached=flipped)
    assert states.counts_as(r, [other, r]) == {"kind": "duplicate", "as": "AFM-1",
                                                "label": "AFM-2, same state as AFM-1"}
    changed = run("AFM-1", AFM1, kept=False, state="ferromagnetic", reached=FM)
    assert states.counts_as(r, [changed, r]) == {"kind": "end_state", "as": "AFM-1",
                                                  "label": "AFM-2, reached AFM-1's pattern"}
    # another cell (another multiple) is never matched by its signs
    other4 = dict(other, multiple=4)
    assert states.counts_as(r, [other4, r])["kind"] == "changed"


@pytest.mark.parametrize("end, oid", [("ferromagnetic", "FM"), ("nonmagnetic", "NM")])
def test_line_5_ended_ferromagnetic_or_nonmagnetic(end, oid):
    reached = FM if end == "ferromagnetic" else [0] * 8
    r = run("AFM-1", AFM1, kept=False, state=end, reached=reached, multiple=4)
    state_run = run(oid, FM if oid == "FM" else None, state=end, multiple=1)
    assert states.counts_as(r, [state_run, r]) == {"kind": "duplicate", "as": oid,
                                                    "label": "AFM-1, ended %s" % end}
    assert states.counts_as(r, [r]) == {"kind": "end_state", "as": oid, "label": "AFM-1, ended %s" % end}
    lost = dict(state_run, kept=False, state="ferrimagnetic")
    assert states.counts_as(r, [lost, r])["kind"] == "end_state"


@pytest.mark.parametrize("end, oid", [("ferromagnetic", "FM"), ("nonmagnetic", "NM")])
def test_line_5_follows_the_switch(monkeypatch, end, oid):
    assert states.ALL_ORDERINGS_LOSE == "nm_first"
    reached = FM if end == "ferromagnetic" else [0] * 8
    r = run("AFM-1", AFM1, kept=False, state=end, reached=reached, multiple=4)
    state_run = run(oid, FM if oid == "FM" else None, state=end, multiple=1)
    monkeypatch.setattr(states, "ALL_ORDERINGS_LOSE", "stop")
    for runs in ([state_run, r], [r]):
        assert states.counts_as(r, runs) == {"kind": "changed", "as": None,
                                             "label": "AFM-1, ended %s in a pattern that was not set" % end}
    monkeypatch.setattr(states, "ALL_ORDERINGS_LOSE", "count")
    assert states.counts_as(r, [state_run, r])["kind"] == "duplicate"
    monkeypatch.setattr(states, "ALL_ORDERINGS_LOSE", "maybe")
    with pytest.raises(ValueError):
        states.counts_as(r, [r])


def test_line_6_an_ordered_pattern_nobody_set():
    r = run("FM", FM, kept=False, state="ferrimagnetic", reached=[1, 1, 1, -1, 0, 0, 0, 0])
    assert states.counts_as(r, [run("AFM-1", AFM1), r]) == {
        "kind": "changed", "as": None, "label": "FM, ended ferrimagnetic in a pattern that was not set"}


# --- reached -----------------------------------------------------------------------------------------------------

def test_the_suite_nio_run_kept_its_antiferromagnetic_order():
    from mace.codes.qe import read
    values = read.extract(NIO.with_suffix(".pwo"), "m", "c")
    intended = states.intended_from_pwi(NIO.with_suffix(".pwi").read_text())
    assert intended == [1, -1, 0, 0]
    got = states.reached(values["qe_site_magnetic_moments"], intended, total=values["qe_total_magnetization_mub"])
    assert got["state"] == "antiferromagnetic"
    assert got["kept"] is True
    assert got["signs"] == [1, -1, 0, 0]
    assert got["changed_sites"] == []
    assert got["weakest"] == pytest.approx(1.3825)


def test_a_global_flip_is_kept():
    got = states.reached([-1.7, 1.7, -1.7, 1.7], [1, -1, 1, -1])
    assert (got["state"], got["kept"], got["changed_sites"]) == ("antiferromagnetic", True, [])


def test_one_of_four_flipped_is_changed_and_named():
    got = states.reached([1.7, 1.7, -1.7, 1.7], [1, 1, -1, -1])
    assert (got["state"], got["kept"], got["changed_sites"]) == ("ferrimagnetic", False, [4])


def test_every_moment_under_the_threshold_is_nonmagnetic_and_changed():
    got = states.reached([0.05, -0.02, 0.0, 0.09], [1, -1, 0, 0])
    assert (got["state"], got["kept"], got["changed_sites"]) == ("nonmagnetic", False, [1, 2])


def test_ligand_moments_outside_the_intended_sites_do_not_change_kept():
    got = states.reached([1.7, -1.7, 0.15, 0.15], [1, -1, 0, 0])
    assert got["kept"] is True
    assert got["signs"] == [1, -1, 0, 0]


def test_no_intended_pattern_has_no_kept():
    got = states.reached([1.7, 1.7])
    assert got["state"] == "ferromagnetic"
    assert "kept" not in got


def test_sixteen_sites_with_noise_are_antiferromagnetic_and_two_sites_ferrimagnetic():
    noisy = [1.7 + 0.02] * 8 + [-1.7 + 0.02] * 8
    assert sum(noisy) == pytest.approx(0.32)
    assert states.reached(noisy)["state"] == "antiferromagnetic"
    assert states.reached([1.8, -1.5])["state"] == "ferrimagnetic"
    assert states.ANTIFERRO_PER_SITE_MUB == 0.05


def test_a_weak_site_is_kept_and_named():
    got = states.reached([1.8, -0.11], [1, -1])
    assert got["kept"] is True
    assert got["weak_sites"] == [2]
    assert got["weakest"] == pytest.approx(0.11)


def test_the_threshold_is_the_one_mace_uses():
    from mace.phonopy_bridge.parent import MAGNETIC_SPIN_THRESHOLD
    assert states.reached.__kwdefaults__["threshold"] is MAGNETIC_SPIN_THRESHOLD
    src = (REPO / "mace" / "magnetic" / "states.py").read_text(encoding="utf-8")
    assert not re.search(r"^MAGNETIC_SPIN_THRESHOLD\s*=", src, re.M)


# --- the inputs --------------------------------------------------------------------------------------------------

def test_the_suite_diamond_input_has_no_pattern():
    assert states.intended_from_pwi(DIAMOND_PWI.read_text()) is None


def test_a_nio_input_with_the_default_moments_has_no_pattern():
    """MACE's default writes the same starting moment on every species (``qe/write.py``): the suite's NiO input
    with its three species at that value, as a default conversion writes them."""
    text = NIO.with_suffix(".pwi").read_text()
    text = re.sub(r"starting_magnetization\((\d)\) = [-0-9.]+", r"starting_magnetization(\1) = 0.1", text)
    assert text.count("= 0.1\n") == 3
    assert states.intended_from_pwi(text) is None
    assert states.intended_from_pwi(text.replace("nspin = 2", "nspin = 1")) is None
    one_up = re.sub(r"starting_magnetization\(3\) = 0.1", "starting_magnetization(3) = 0", text)
    assert states.intended_from_pwi(one_up) == [1, 1, 0, 0]
    locked = NIO.with_suffix(".pwi").read_text().replace("nspin = 2", "nspin = 2\n  tot_magnetization = 0")
    assert states.intended_from_pwi(locked) is None


def test_a_crystal_deck_gives_the_signs_of_its_atomspin_record():
    text = NIO_D12.read_text()
    assert states.intended_from_crystal_deck(text, 4) == [1, -1, 0, 0]
    without = text.replace("ATOMSPIN\n2\n1 1 2 -1\n", "")
    assert "ATOMSPIN" not in without
    assert states.intended_from_crystal_deck(without, 4) is None
