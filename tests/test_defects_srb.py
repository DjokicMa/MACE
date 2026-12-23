"""The short-range basis term (SRB) of HF-3c and HFsol-3c in the energies of ``mace defects analyze``.

CRYSTAL23 manual, section 5.3.1 (p. 158): E(HF-3c) = E(HF/MINIX) + E(D3) + E(gCP) + E(SRB). The expected energies are
CRYSTAL23's own printed totals. The excerpts are lines of real runs, those of the pins ``VER-srb`` (single points of
MgO, and the B97-3c numbers of urea) and ``P4-hf-energy`` (an optimization of MgO) in tests/data/listed_changes.
"""
import json
import re

import pytest

from _defects_fixtures import mgo_host
from conftest import REPO_ROOT
from mace.defects import outputs as out
from mace.defects.analysis import HARTREE_TO_EV
from test_defects_analysis import MGO, _level, _mgo_out, _mgo_set, _report
from test_defects_cli import DATA as DEFECTS_DATA, _mace

DATA = REPO_ROOT / "tests" / "data"

HF3C = """ == SCF ENDED - CONVERGENCE ON ENERGY      E(AU) -2.7306907267868E+02 CYCLES   7
 TOTAL ENERGY(HF)(AU)(   7) -2.7306907267868E+02 DE 4.2E-09 tst 1.3E-09 PX 1.6E-04
 D3 DISPERSION ENERGY (AU)      -5.6141565086526E-02
 GCP ENERGY (AU)                 1.2129885249253E-02
 SRB ENERGY (AU)                -5.3517240390477E-03
 TOTAL ENERGY + HF-3c(v) (AU)   -2.7311843608255E+02
"""
HFSOL3C = """ == SCF ENDED - CONVERGENCE ON ENERGY      E(AU) -2.7314081744295E+02 CYCLES   7
 TOTAL ENERGY(HF)(AU)(   7) -2.7314081744295E+02 DE-1.1E-08 tst 3.4E-10 PX 2.4E-04
 D3 DISPERSION ENERGY (AU)      -3.4255823506181E-02
 GCP ENERGY (AU)                 1.1627108973673E-02
 SRB ENERGY (AU)                -5.3517240390477E-03
 TOTAL ENERGY + HFsol-3c (AU)   -2.7316879788152E+02
"""
B973C = """ == SCF ENDED - CONVERGENCE ON ENERGY      E(AU) -4.5031659630600E+02 CYCLES   9
 Parameters for SRB
 D3 DISPERSION ENERGY (AU)      -5.8045660499000E-02
 GCP ENERGY (AU)                -4.7825026576000E-02
 TOTAL ENERGY + DISP + GCP (AU) -4.5042246699269E+02
"""
HF3C_OPT = """ CELL OPTIMIZATION - POINT    1
 == SCF ENDED - CONVERGENCE ON ENERGY      E(AU) -2.7306638125594E+02 CYCLES   7
 TOTAL ENERGY(HF)(AU)(   7) -2.7306638125594E+02 DE 5.1E-09 tst 1.3E-09 PX 1.8E-04
 D3 DISPERSION ENERGY (AU)      -5.4531795377734E-02
 GCP ENERGY (AU)                 1.1426263679387E-02
 SRB ENERGY (AU)                -4.8023231478872E-03
 TOTAL ENERGY HF-3c (AU)        -2.7311428911078E+02
 CELL OPTIMIZATION - POINT    2
 TOTAL ENERGY(HF)(AU)(   5) -2.7312275941984E+02     DE (AU)   -8.470E-03
 CELL OPTIMIZATION - POINT    3
 TOTAL ENERGY(HF)(AU)(   5) -2.7312645881965E+02     DE (AU)   -3.699E-03
 * OPT END - FAILED    * E(AU):  -2.731264588196E+02  POINTS    3 *
 ENERGY CONTRIBUTIONS OF SEMICLASSICAL CORRECTIONS
  D3 DISPERSION ENERGY (AU)      -6.415587498393E-02
  GCP ENERGY (AU)                 1.582994477355E-02
  SRB ENERGY (AU)                -8.658634330755E-03
"""

# Synthetic terms (Ha) of the 64-atom MgO cell and of the cell with one O fewer
PRIS = dict(d3=-1.7965, gcp=0.3881, srb=-0.1712)
DEFECT = dict(d3=-1.7600, gcp=0.3800, srb=-0.1656)
DELTA = sum(DEFECT.values()) - sum(PRIS.values())


@pytest.mark.parametrize("text, printed", [(HF3C, -273.11843608255), (HFSOL3C, -273.16879788152)],
                         ids=["HF-3c", "HFsol-3c"])
def test_the_energy_is_crystal_s_printed_total(text, printed):
    s = out.summarize("job", text)
    assert s.energy == pytest.approx(printed, abs=1e-9)
    assert s.srb == -0.0053517240390477
    assert s.energy_terms == "SCF + D3 + gCP + SRB"


def test_b97_3c_keeps_its_energy():
    """It prints no SRB line: its SRB term is inside the gCP line."""
    s = out.summarize("job", B973C)
    assert s.energy == pytest.approx(-450.42246699269, abs=1e-9)
    assert s.energy_terms == "SCF + D3 + gCP"


SMEARED = """ CELL OPTIMIZATION - POINT    1
 == SCF ENDED - CONVERGENCE ON ENERGY      E(AU) -2.4233282385377E+02 CYCLES   6
 FREE ENERGY      (F)   -2.423357383002E+02
 (E(T)+F(T))/2    (E0)  -2.423342810770E+02
 TOTAL ENERGY(DFT)(AU)(  6) -2.4233428107699E+02 DE 2.8E-09 tester 6.3E-13
 CELL OPTIMIZATION - POINT    2
 TOTAL ENERGY(DFT)(AU)(  7) -2.4233442293262E+02     DE (AU)   -1.419E-04
 * OPT END - CONVERGED * E(AU):  -2.423344229326E+02  POINTS    2 *
"""


def test_smeared_single_points_and_optimizations_give_the_same_kind_of_energy():
    """fcc Al, PBE, SMEAR 0.01 (lines of a CRYSTAL23 run, cut to 2 points): "OPT END" holds E0, "SCF ENDED" holds E."""
    single = SMEARED.split(" CELL OPTIMIZATION - POINT    2")[0].split("\n", 1)[1]
    assert out.total_energy(single)[0] == pytest.approx(-242.33428107699, abs=1e-9)
    assert out.total_energy(SMEARED)[0] == pytest.approx(-242.3344229326, abs=1e-9)


def test_an_srb_term_of_an_earlier_scf_is_not_used():
    e, why, _, _ = out.total_energy(HF3C + HF3C.split(" D3 ")[0])
    assert e is None and "earlier SCF" in why
    assert out.srb_term(HF3C.split("\n", 1)[1]) is None              # no "SCF ENDED" line


DIA_OPT, FULLOPTG = ((DATA / name).read_text(errors="replace")
                     for name in ("existing_calcs/dia_opt.out", "cry_kw1/crystal23/gate_ii_dia3_fulloptg.out"))
CONVERGED = HF3C_OPT.replace("OPT END - FAILED   ", "OPT END - CONVERGED")       # the real run stopped at MAXCYCLE 3


@pytest.mark.parametrize("text, printed, terms", [
    (DIA_OPT, -76.21718773781, "SCF + D3"), (FULLOPTG, -380.3901783251, "SCF + D3"),
    (CONVERGED, -273.1264588196, "SCF + D3 + gCP + SRB"),
], ids=["D3", "D3-FULLOPTG", "HF-3c"])
def test_an_optimization_gives_its_final_energy(text, printed, terms):
    """The energy of the "OPT END" line, with the terms printed after it: one geometry."""
    s = out.summarize("job", text)
    assert s.energy == printed == float(re.search(r"OPT END[^\n]*E\(AU\):\s*(\S+)", text).group(1))
    assert s.d3 == float(re.findall(r"D3 DISPERSION ENERGY \(AU\)\s+(\S+)", text)[-1])
    assert s.energy == pytest.approx(s.scf_energy + sum(x or 0.0 for x in (s.d3, s.gcp, s.srb)), abs=1e-10)
    assert s.energy_terms == terms and s.optimized


@pytest.mark.parametrize("text, reason", [
    (HF3C_OPT, "geometry optimization not converged (OPT END - FAILED)"),
    (HF3C_OPT.split(" * OPT END")[0], "unfinished: no OPT END line after point 3"),
    (DIA_OPT.split(" * OPT END")[0], "unfinished: no OPT END line after point 4"),
    (DIA_OPT.split(" CELL OPTIMIZATION - POINT    3")[0], "unfinished: no OPT END line after point 2"),
], ids=["failed", "cut", "D3-cut", "D3-cut-at-2"])
def test_an_optimization_that_did_not_end_gives_no_energy(text, reason):
    assert out.total_energy(text) == (None, reason, None, None)


def test_a_restarted_optimization_needs_no_scf_ended_line():
    """CRYSTAL prints no "SCF ENDED" line in a restarted optimization (tests/data/opt_restart)."""
    text = "\n".join(ln for ln in DIA_OPT.splitlines() if "== SCF ENDED" not in ln)
    s = out.summarize("job", text)
    assert s.energy == -76.21718773781 and s.d3 == -0.02306994641992


def test_a_single_point_after_an_optimization_in_one_file_is_the_one_read():
    s = out.summarize("job", DIA_OPT + HF3C)
    assert s.energy == pytest.approx(-273.11843608255, abs=1e-9) and not s.optimized


def _relaxed(tag, lower, status="CONVERGED"):
    """The vacancy output ``tag`` as an optimization prints it, its final energy ``lower`` hartree below the first."""
    text = _mgo_out(tag, **DEFECT)
    first = MGO[tag][0]
    end = first + sum(DEFECT.values()) - lower
    scf = next(ln for ln in text.splitlines() if "== SCF ENDED" in ln)
    text = text.replace(scf, f" CELL OPTIMIZATION - POINT    1\n{scf}\n TOTAL ENERGY(HF)(AU)(  14) {first:.13E} DE 1.0E-09")
    return text + (f" CELL OPTIMIZATION - POINT    2\n TOTAL ENERGY(HF)(AU)(   5) {end:.13E}     DE (AU)   -1.0E-02\n"
                   f" * OPT END - {status} * E(AU):  {end:.12E}  POINTS    2 *\n"
                   f"  D3 DISPERSION ENERGY (AU)      {DEFECT['d3']:.12E}\n  GCP ENERGY (AU)      {DEFECT['gcp']:.12E}\n"
                   f"  SRB ENERGY (AU)      {DEFECT['srb']:.12E}\n")


def test_a_relaxed_vacancy_lowers_its_formation_energy():
    mu = {"O": -75.0}
    fixed, r = (_report(_mgo_set(outs=o), mu=mu) for o in (_set(), {**_set(), "q0": _relaxed("q0", 0.05)}))
    ev = [next(s for s in x["states"] if s["q"] == 0)["formation_energy_ev_at_vbm"] for x in (fixed, r)]
    assert ev[1] - ev[0] == pytest.approx(-0.05 * HARTREE_TO_EV)
    assert fixed["labels"][0].startswith("unrelaxed") and r["labels"][0] == "optimized: mgo_q0"
    assert any("OPT END" in n for n in r["notes"]) and not any("OPT END" in n for n in fixed["notes"])


def test_a_vacancy_whose_optimization_failed_is_excluded():
    r = _report(_mgo_set(outs={**_set(), "q0": _relaxed("q0", 0.05, "FAILED   ")}))
    job = next(j for j in r["jobs"] if j["name"] == "mgo_q0")
    assert (job["status"], job["reason"]) == ("excluded", "geometry optimization not converged (OPT END - FAILED)")


def _set():
    return {tag: _mgo_out(tag, **(PRIS if tag == "pris" else DEFECT)) for tag in MGO}


def test_the_formation_energy_holds_the_srb_difference():
    mu = {"O": -75.0}
    plain, r = _report(_mgo_set(), mu=mu), _report(_mgo_set(outs=_set()), mu=mu)
    ev = [next(s for s in x["states"] if s["q"] == 0)["formation_energy_ev_at_vbm"] for x in (plain, r)]
    assert ev[1] - ev[0] == pytest.approx(DELTA * HARTREE_TO_EV)
    assert r["energy_terms"] == "SCF + D3 + gCP + SRB"
    for name in ("+1/0", "+2/+1"):                                    # the same geometry in every charge state
        assert _level(r, name) == pytest.approx(_level(plain, name), abs=1e-6)


def test_a_job_without_the_pristine_srb_term_is_excluded():
    outs = _set()
    outs["qp1"] = _mgo_out("qp1", d3=DEFECT["d3"], gcp=DEFECT["gcp"])
    job = next(j for j in _report(_mgo_set(outs=outs))["jobs"] if j["name"] == "mgo_qp1")
    assert job["status"] == "excluded" and "not comparable" in job["reason"]


def test_analyze_run_again_replaces_the_stored_report(tmp_path):
    """Through the command: the outputs are read again, and the report of an earlier version is written over."""
    (tmp_path / "mgo.d12").write_text(mgo_host())
    rc, text = _mace("defects", "build", "mgo.d12", "--vacancy", "O", "--site-label", "1", "--supercon", "2x2x2",
                     "--charges", "0,1", "-o", "set", cwd=tmp_path)
    assert rc == 0, text
    for tag in ("pris", "q0", "qp1"):
        geometry = (DEFECTS_DATA / "mgo_pris_geometry.out").read_text() if tag == "pris" else ""
        (tmp_path / "set" / f"mgo_{tag}.out").write_text(_set()[tag] + geometry)
    (tmp_path / "report.json").write_text('{"energy_terms": "SCF + D3 + gCP"}')
    rc, text = _mace("defects", "analyze", "set", "--mu", "O=-75.0Ha", "--json", "report.json", cwd=tmp_path)
    assert rc == 0, text
    report = json.loads((tmp_path / "report.json").read_text())
    q0 = next(s for s in report["states"] if s["q"] == 0)
    expected = (MGO["q0"][0] - MGO["pris"][0] + DELTA - 75.0) * HARTREE_TO_EV
    assert q0["formation_energy_ev_at_vbm"] == pytest.approx(expected, abs=1e-6)
    assert report["energy_terms"] == "SCF + D3 + gCP + SRB" and "SCF + D3 + gCP + SRB" in text


def _notes(outs):
    return [n for n in _report(_mgo_set(outs=outs))["notes"] if n.startswith("WARNING") and "starting geometry" in n]


def test_values_of_the_starting_geometry_are_warned_about():
    """An optimization prints the band edges and EXT EL-SPHEROPOLE for its first geometry only."""
    assert _notes(_set()) == []
    (note,) = _notes({**_set(), "qp1": _relaxed("qp1", 0.05)})
    assert "mgo_qp1: the charged-cell offset" in note and "single point" in note
    (note,) = _notes({**_set(), "pris": _relaxed("pris", 0.05)})
    assert "mgo_pris: the valence band top" in note


def test_an_optimization_restarted_after_opt_end_is_unfinished():
    text = DIA_OPT + "\n CELL OPTIMIZATION - POINT    5\n"
    assert out.total_energy(text) == (None, "unfinished: no OPT END line after point 4", None, None)


def test_an_unconverged_first_scf_is_the_reason():
    text = HF3C_OPT.replace("CONVERGENCE ON ENERGY", "TOO MANY CYCLES")
    e, why, _, _ = out.total_energy(text)
    assert e is None and "TOO MANY CYCLES" in why
