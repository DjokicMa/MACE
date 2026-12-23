"""The energies of the strain fit (mace/transport/strain.py): the total energy with D3, gCP and SRB, one kind of
energy per fit, its numerical noise, and the strain matrices of slabs and polymers.

Expected values come from CRYSTAL's own lines ("TOTAL ENERGY + DISP (AU)", "ELASTIC STRAIN MATRIX", an ELASTCON
run) and from the energies of measured runs, given below; synthetic edits of an output are named so.
"""
import json
import lzma
import re
import shutil

import pytest

from conftest import REPO_ROOT
from mace.transport import strain
from test_transport_tau import SERIES, _mace

DIM = REPO_ROOT / "tests" / "data" / "strain_dim"
SLAB_SP = REPO_ROOT / "examples" / "suite" / "3-slab-2d" / "hBN" / "SP" / "hBN_sp.d12"
CHAIN_SP = REPO_ROOT / "examples" / "suite" / "4-polymer-1d" / "polyacetylene" / "SP" / "polyacetylene_sp.d12"
DIAMOND = {round(strain.strain_of_output(p.read_text())[1], 4): p for p in SERIES}

# h-BN, PBE-D3, POB-TZVP-REV2, TOLINTEG 8 8 8 9 24, CRYSTAL23, 2026-12-22: strain, SCF energy, D3 (Ha).
# ELASTCON of the same structure and method, clamped ions: C33 37.09 GPa, C11 944.7 GPa.
HBN_Z = [(-0.010, -159.3033731122, -0.0217300263), (-0.005, -159.3035332456, -0.0215988761),
         (0.000, -159.3036805495, -0.0214688445), (0.005, -159.3038074175, -0.0213399341),
         (0.010, -159.3039352872, -0.0212121487)]
HBN_X = [(-0.010, -159.3030391330, -0.0216861718), (-0.005, -159.3034548073, -0.0215770422),
         (0.000, -159.3036805495, -0.0214688445), (0.005, -159.3036961263, -0.0213616317),
         (0.010, -159.3035293265, -0.0212553972)]
HBN_VOLUME = 2.50836763 ** 2 * 6.43749789 * 0.75 ** 0.5          # A^3, the optimized cell


NACL = (-622.41107894504, -622.41110528124, -622.41111148345, -622.41110588239, -622.41108079343)
NACL_VOLUME = 5.48140734 ** 3 / 4                             # A^3, primitive cell


def points(rows, axis, terms=True, size=HBN_VOLUME):
    return [{"file": f"{axis}{e:+.3f}.out", "axis": axis if e else None, "strain": e, "dimensionality": 3, "size": size,
             "energy_au": scf + (d3 if terms else 0.0), "terms": {"D3": d3} if terms else {}, "smear": False,
             "vbm_ev": -6.76 - e, "cbm_ev": 1.44 - 2 * e} for e, scf, d3 in rows]


# ------------------------------------------------------------------ the matrix has the size of the periodicity
@pytest.mark.parametrize("parent, axis, matrix", [
    (SLAB_SP, "x", ["0.010000 0.0", "0.0 0.0"]),
    (SLAB_SP, "y", ["0.0 0.0", "0.0 0.010000"]),
    (CHAIN_SP, "x", ["0.010000"]),
], ids=["slab-x", "slab-y", "polymer"])
def test_a_slab_gets_two_rows_and_a_polymer_one(parent, axis, matrix):
    text = parent.read_text()
    deck = strain.strained_deck(text, axis, 0.01)
    lines, (_, end) = deck.splitlines(), strain.atoms_end(text.splitlines())
    assert lines[end:end + 3 + len(matrix)] == ["ELASTIC", "-2", *matrix, "BASISSET"]
    assert strain.strain_of(deck) == (axis, 0.01)


def test_an_older_slab_deck_with_three_rows_is_still_read():
    deck = strain.strained_deck(SLAB_SP.read_text(), "y", -0.005)
    old = deck.replace("0.0 0.0\n0.0 -0.005000\n", "0.0 0.0 0.0\n0.0 -0.005000 0.0\n0.0 0.0 0.0\n")
    assert old != deck and strain.strain_of(old) == ("y", -0.005)


def test_a_strain_that_is_not_uniaxial_is_refused():
    deck = strain.strained_deck(SLAB_SP.read_text(), "x", 0.01).replace("0.0 0.0\nBASIS", "0.0 0.010000\nBASIS")
    with pytest.raises(strain.StrainError, match="not a uniaxial"):
        strain.strain_of(deck)
    with pytest.raises(strain.StrainError, match="cannot be read"):
        strain.strain_of_output(" ELASTIC STRAIN MATRIX (ADIMENSIONAL)\n\n no numbers\n")


@pytest.mark.parametrize("stem, dim, unit, elastcon", [
    # C11 of the clamped-ion ELASTCON run of the same deck, in hartree per cell (tests/data/strain_dim/SOURCES.txt)
    ("hbn_sp", 2, "N/m", 3.991), ("pa_sp", 1, "J/m", 5.479)])
def test_real_slab_and_polymer_series(stem, dim, unit, elastcon):
    outs = sorted(DIM.glob(f"{stem}_dp_x_*.out"))
    pts = sorted((strain.read_point(p) for p in outs), key=lambda p: p["strain"])
    assert [p["strain"] for p in pts] == [-0.01, -0.005, 0.0, 0.005, 0.01]
    assert [p["axis"] for p in pts] == ["x", "x", None, "x", "x"]
    for p in pts:                                             # CRYSTAL's own corrected total
        text = (DIM / p["file"]).read_text()
        total = float(re.findall(r"TOTAL ENERGY \+ DISP \+ GCP \(AU\)\s+(\S+)", text)[-1])
        assert p["energy_au"] == pytest.approx(total, abs=2e-9) and set(p["terms"]) == {"D3", "gCP"}
    ft = strain.fit(pts, "hole")
    assert (ft["dimensionality"], ft["C_unit"], ft["energy_terms"]) == (dim, unit, ["D3", "gCP"])
    size = pts[2]["size"] * 1e-10 ** dim
    assert ft["C"] == pytest.approx(elastcon * strain.HARTREE_J / size, rel=0.03)


def test_mace_tau_fit_reads_a_slab_series():
    r = _mace("tau", "fit", *(str(p) for p in sorted(DIM.glob("hbn_sp_dp_x_*.out"))), "--carrier", "hole",
              "--m-star", "0.5")
    assert r.returncode == 0, r.stderr
    assert "2D, 5 points" in r.stdout and "N/m" in r.stdout and "SCF + D3 + gCP" in " ".join(r.stdout.split())


def test_mace_tau_strain_writes_a_slab_set(tmp_path):
    shutil.copy(SLAB_SP, tmp_path / "s_sp.d12")
    r = _mace("tau", "strain", "s_sp.d12", "--axis", "x", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "ELASTIC\n-2\n-0.010000 0.0\n0.0 0.0\nBASISSET\n" in (tmp_path / "s_sp_dp_x_m1pct.d12").read_text()


# ------------------------------------------------------------------ the total energy
def test_the_energies_are_crystals_totals_with_d3():
    pts = [strain.read_point(p) for p in SERIES]
    for p in pts:
        printed = re.findall(r"TOTAL ENERGY \+ DISP \(AU\)\s+(\S+)", (SERIES[0].parent / p["file"]).read_text())
        assert p["energy_au"] == pytest.approx(float(printed[-1]), abs=2e-9) and list(p["terms"]) == ["D3"]
    ft = strain.fit(pts, "electron")
    # numpy.polyfit over those printed totals, V 11.135747 A^3; 1147.24 without D3
    assert ft["C"] == pytest.approx(1129.20, abs=0.01)
    assert ft["C_source"] == ("quadratic fit of the total energy (SCF + D3) over the same runs (clamped ions)")
    assert [e + p["terms"]["D3"] for e, p in zip(ft["scf_energies_au"], sorted(pts, key=lambda p: p["strain"]))] == \
        pytest.approx(ft["energies_au"], abs=1e-12)


def test_energies_without_terms_keep_their_fit_and_its_source():
    a, b = strain.fit(points(HBN_X, "x", terms=False), "hole"), strain.fit(points(HBN_X, "x"), "hole")
    assert a["C"] == pytest.approx(976.6, abs=0.1) and b["C"] == pytest.approx(971.8, abs=0.1)
    assert a["C_source"] == "quadratic fit of the total energy over the same runs (clamped ions)"


def _series(tmp_path, edit):
    """The diamond series with ``edit(strain, text)`` applied (synthetic test data)."""
    out = []
    for eps, src in DIAMOND.items():
        (tmp_path / src.name).write_text(edit(eps, src.read_text()))
        out.append(tmp_path / src.name)
    return out


def test_runs_with_and_without_a_term_are_not_fitted_together(tmp_path):
    outs = _series(tmp_path, lambda e, t: re.sub(r".*D3 DISPERSION ENERGY.*\n", "", t) if e == 0.0 else t)
    r = _mace("tau", "fit", *map(str, outs), "--carrier", "hole", "--m-star", "0.5")
    said = " ".join(r.stderr.split())
    assert r.returncode == 2 and "; SCF in dia_sp_dp_x_p0pct.out." in said and "SCF + D3 in dia_sp_dp_x_m" in said


def smeared(eps, text, cut=False):
    """A SMEAR run's lines: "SCF ENDED" holds E, raised by an entropy term that grows with the strain; the block and
    the "TOTAL ENERGY(DFT)" line after it hold E0, the value the output had."""
    m = re.search(r"(== SCF ENDED - CONVERGENCE ON ENERGY\s+E\(AU\)\s*)(\S+)([^\n]*)\n", text)
    e0, shift = float(m.group(2)), 0.001 + 5 * eps * eps
    block = "" if cut else (f"\n FINITE TEMPERATURE DFT CALCULATION \n ENERGY           (E)   {e0 + shift:.13E}\n"
                            f" (E(T)+F(T))/2    (E0)  {e0:.13E}\n\n TOTAL ENERGY(DFT)(AU)(  9) {e0:.13E} DE-1.0E-09\n")
    tail = text[m.end():] if not cut else re.sub(r"[^\n]*TOTAL ENERGY\((DFT|HF)\)[^\n]*\n", "", text[m.end():])
    return (text[:m.start()] + " FERMI SMEARING - TEMPERATURE SMEARING OF FERMI SURFACE  0.1000E-01\n"
            + f"{m.group(1)}{e0 + shift:.13E}{m.group(3)}\n" + block + tail)


def test_a_smear_series_is_fitted_to_e0(tmp_path):
    ft = strain.fit([strain.read_point(p) for p in _series(tmp_path, smeared)], "electron")
    assert ft["C"] == pytest.approx(1129.20, abs=0.01) and "(E0, SMEAR)" in ft["C_source"]


def test_e_and_e0_are_not_mixed(tmp_path):
    pts = [strain.read_point(p) for p in _series(tmp_path, lambda e, t: smeared(e, t) if e else t)]
    with pytest.raises(strain.StrainError, match="SCF \\+ D3 with SMEAR in"):
        strain.fit(pts, "electron")
    cut = _series(tmp_path, lambda e, t: smeared(e, t, cut=True))
    with pytest.raises(strain.StrainError, match="cut before the energy E0"):
        strain.read_point(cut[0])


# ------------------------------------------------------------------ noise
def test_noise_of_the_size_of_the_strain_energy_is_said():
    ft = strain.fit(points(HBN_Z, "z"), "hole")
    assert ft["C"] == pytest.approx(54.8, abs=0.1)            # ELASTCON: 37.09
    assert ft["C_error"] == pytest.approx(0.24, abs=0.01)
    (w,) = ft["C_warnings"]
    assert "C may be wrong by 24 % or more" in w and "TOLINTEG" in w and "12 12 12 14 40" in w and "ELASTCON" in w
    # without D3 the slope hides it: R^2 is 0.9998
    old = strain.fit(points(HBN_Z, "z", terms=False), "hole")
    assert old["C_r2"] > 0.999 and old["C_warnings"]


def test_a_stiff_direction_is_not_warned_about():
    ft = strain.fit(points(HBN_X, "x"), "hole")
    assert ft["C_error"] < 0.02 and ft["warnings"] == []


def test_three_runs_take_the_usual_noise():
    ends = [r for r in HBN_Z if r[0] in (-0.01, 0.0, 0.01)]
    ft = strain.fit(points(ends, "z"), "hole")
    assert "3 runs are too few to show how the energies scatter" in ft["C_warnings"][0]
    assert strain.fit(points([r for r in HBN_X if r[0] in (-0.01, 0.0, 0.01)], "x"), "hole")["C_warnings"] == []


def test_points_that_lie_on_a_parabola_by_chance_are_warned_about():
    """NaCl, HSE06-D3/POB-TZVP-REV2, TOLINTEG 8 8 8 9 24 (CRYSTAL23): the five totals scatter by 1.3e-6 Ha only, but C
    is 69.4 GPa and that of a clamped-ion ELASTCON run 81.9 GPa."""
    totals = dict(zip((-0.01, -0.005, 0.0, 0.005, 0.01), NACL))
    pts = [{"file": f"{e}", "axis": "x" if e else None, "strain": e, "dimensionality": 3, "size": NACL_VOLUME,
            "energy_au": t, "vbm_ev": e, "cbm_ev": e + 1.0} for e, t in totals.items()]
    ft = strain.fit(pts, "hole")
    assert ft["C"] == pytest.approx(69.4, abs=0.1) and ft["C_r2"] > 0.995
    (w,) = ft["C_warnings"]
    assert "5 runs are too few to show how the energies scatter" in w and "does not show this" in w


def test_a_c_that_is_not_positive_is_refused_with_the_reason():
    down = [(e, scf - 3.0 * e * e, d3) for e, scf, d3 in HBN_Z]
    ft = strain.fit(points(down, "z"), "hole")
    with pytest.raises(strain.StrainError, match="not positive.*ELASTCON run"):
        strain.check_c(ft)


def _shifted(text, by):
    """``text`` with its SCF energy raised by ``by`` Ha, on both lines that print it."""
    out, n = re.subn(r"(== SCF ENDED - CONVERGENCE ON ENERGY\s+E\(AU\)\s*|TOTAL ENERGY\(DFT\)\(AU\)\(\s*\d+\)\s*)(\S+)",
                     lambda m: f"{m.group(1)}{float(m.group(2)) + by:.13E}", text)
    assert n >= 1
    return out


def _noisy(eps, text):
    """The diamond output with 40 uHa of made-up noise on its SCF energy."""
    return _shifted(text, {0.0: 4e-5, 0.005: -4e-5}.get(eps, 0.0))


def test_mace_tau_fit_prints_the_warning_and_an_elastcon_c_drops_it(tmp_path):
    outs = [p.name for p in _series(tmp_path, _noisy)]
    args = ["tau", "fit", *outs, "--carrier", "hole", "--m-star", "0.5"]
    r = _mace(*args, cwd=tmp_path)
    assert r.returncode == 0 and "Warning: C may be wrong by" in " ".join(r.stdout.split()), r.stderr
    shutil.copy(REPO_ROOT / "tests" / "data" / "hpcc_116" / "mechanics" / "dia_elastcon.out", tmp_path)
    r = _mace(*args, "--c-from", "dia_elastcon.out", "--json", cwd=tmp_path)
    fit = json.loads(r.stdout)["fit"]
    assert not any("C may be" in w for w in fit["warnings"]) and fit["C_warnings"] == []


# ------------------------------------------------------------------ TOLINTEG
TOL = """ N. OF ATOMS PER CELL         2  COULOMB OVERLAP TOL         (T1) 10**  -{0}
 NUMBER OF SHELLS            16  COULOMB PENETRATION TOL     (T2) 10**  -{0}
 NUMBER OF AO                36  EXCHANGE OVERLAP TOL        (T3) 10**  -{0}
 N. OF ELECTRONS PER CELL    12  EXCHANGE PSEUDO OVP (F(G))  (T4) 10**  -{1}
 CORE ELECTRONS PER CELL      4  EXCHANGE PSEUDO OVP (P(G))  (T5) 10**  -{2}
"""


def test_the_printed_tolinteg_is_read():
    assert strain.tolinteg_of_output(TOL.format(8, 9, 24)) == (8, 8, 8, 9, 24)
    pure = re.sub(r"(\(T[345]\) 10\*\*)\s+-\d+", r"\1   20", TOL.format(8, 9, 24))      # as a PBE run prints them
    assert strain.tolinteg_of_output(pure) == (8, 8, -20, -20, -20)
    assert strain.tolinteg_of_output("no such lines") is None


def test_runs_with_different_tolinteg_are_not_fitted_silently():
    pts = points(HBN_X, "x")
    for p in pts:
        p["tolinteg"] = (8, 8, 8, 9, 24) if p["strain"] else (12, 12, 12, 14, 40)
    ft = strain.fit(pts, "hole")
    (w,) = [w for w in ft["warnings"] if "different TOLINTEG" in w]
    assert "12 12 12 14 40 in x+0.000.out" in w and "8 8 8 9 24 in x-0.010.out, x-0.005.out" in w
    assert ft["tolinteg"] is None and w in ft["C_warnings"]


def test_a_tight_set_is_not_told_to_tighten():
    pts = [dict(p, tolinteg=(12, 12, -20, -20, -20)) for p in points(HBN_Z, "z")]
    ft = strain.fit(pts, "hole")
    assert "Use larger strains" in ft["C_warnings"][0] and "TOLINTEG" not in ft["C_warnings"][0]
    assert ft["tolinteg"] == "12 12 (exchange not used)"
