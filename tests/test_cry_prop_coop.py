"""Bonding populations (COOP/COHP) as opt2d3's eighth calculation type.

The decks are checked record by record against the CRYSTAL23 manual's input table (sec. 14.7,
pp. 321-322): NEWK, then per keyword ``NINT NPT INZB IFNB IPLO NPOL NPR``, ``BMI BMA`` (hartree,
absolute) only when INZB and IFNB are negative, and per interaction ``NA``, its list, ``NB``, its
list (NA < 0: atoms, NA > 0: AOs, numbered in the basis-set order). The parents are the example
suite's SP outputs; the runs in tests/data/cry_prop/ are CRYSTAL23 runs of decks of that layout
(MANIFEST.json). Measured there: fort.25 holds per keyword one block per interaction and the total
DOS, alpha then beta, the beta blocks negated; CRYSTAL refuses a molecule's COOP.
"""
import json
import lzma
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import REPO_ROOT
from test_mace_run_cli import box  # noqa: F401  (the stub tree of `mace run`'s own tests)

MACE_CLI = REPO_ROOT / "mace_cli"
SUITE = REPO_ROOT / "examples" / "suite"
DATA = REPO_ROOT / "tests" / "data" / "cry_prop"
PARENTS = {"diamond": "2-dense-3d/diamond", "hBN": "3-slab-2d/hBN", "polyacetylene": "4-polymer-1d/polyacetylene",
           "EC": "5-molecule-0d/EC"}
HARTREE_TO_EV = 27.211386245988  # CODATA 2018 (the value mace.constants holds)


def _parent(tmp_path, mat):
    """The suite's SP output and deck of ``mat`` in ``tmp_path / mat / "SP"`` (and a stand-in wavefunction). A folder
    of its own: opt2d3 reads BAND and DOSS runs of the same title in the folders around the SCF's
    (fermi_level.sibling_property_runs), which for an SCF directly in tmp_path are the earlier tests' folders on the
    worker (a diamond BAND run there made the default deck's NPT 2186)."""
    src = SUITE / PARENTS[mat] / "SP"
    run = tmp_path / mat / "SP"
    run.mkdir(parents=True)
    out = run / f"{mat}_sp.out"
    out.write_bytes(lzma.decompress((src / f"{mat}_sp.out.xz").read_bytes()))
    shutil.copyfile(src / f"{mat}_sp.d12", run / f"{mat}_sp.d12")
    (run / f"{mat}_sp.f9").write_bytes(b"x")
    return out


def _opt2d3(cwd, out, *extra, stdin=None):
    args = [sys.executable, str(MACE_CLI), "--no-banner", "opt2d3", "-i", out.name, "-t", "COOP", *extra]
    if stdin is None and "--config-file" not in extra:
        args.append("--non-interactive")
    return subprocess.run(args, cwd=cwd, input=stdin, capture_output=True, text=True, timeout=170)


def _config(path, **conf):
    path.write_text(json.dumps({"version": "1.0", "type": "d3_configuration", "calculation_type": "COOP",
                                "configuration": {"calculation_type": "COOP", **conf}}))
    return path.name


def _run_files(tmp_path, mat):
    """The CRYSTAL23 run of tests/data/cry_prop: <mat>_coop.out, .d3 and the fort.25 as .f25."""
    out = tmp_path / f"{mat}_coop.out"
    shutil.copyfile(DATA / out.name, out)
    shutil.copyfile(DATA / f"{mat}_coop.d3", tmp_path / f"{mat}_coop.d3")
    if (DATA / f"{mat}_coop.f25.xz").exists():
        (tmp_path / f"{mat}_coop.f25").write_bytes(lzma.decompress((DATA / f"{mat}_coop.f25.xz").read_bytes()))
    return out


@pytest.fixture
def bonds_need_ase():
    """The default interactions are the structure's bonded pairs, read with ASE (requirements.txt)."""
    pytest.importorskip("ase")


def _npt_default():
    from mace.codes.crystal.d3 import d3_config as C
    return C.doss_npts(C.DOSS_BAND_INDEX_SPAN_EV, None, C.doss_step_ev({}))


# ------------------------------------------------------------------ 1. the default deck
def test_default_deck_is_the_manuals_layout(tmp_path, bonds_need_ase):
    out = _parent(tmp_path, "diamond")
    r = _opt2d3(out.parent, out)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    deck = (out.parent / "diamond_coop.d3").read_text().splitlines()
    # NEWK: the parent's SHRINK 12 24 (as DOSS), IFE 1 NPR 0; bands 3-10: above the 2 core bands (4 core
    # electrons) to 4 conduction bands above the highest occupied band 6 (12 electrons), DOSS's 1D rule
    block = [f"1 {_npt_default()} 3 10 1 14 0", "-1", "1", "-1", "2  #C1-C2"]
    assert deck == ["NEWK", "12 24", "1 0", "COOP", *block, "COHP", *block, "END"]
    assert deck.count("END") == 1


def test_a_band_run_in_a_folder_around_the_tests_own_leaves_the_default(tmp_path, bonds_need_ase):
    """The SCF's folder is the test's own: a diamond BAND run of the same title in a sibling folder (as an earlier
    test's tmp_path is on one pytest worker) is read by fermi_level.sibling_property_runs when it is beside the SCF's
    folder, and its band span (42.72 eV + DOSS_SNAP_MAX_EV) would make the NPT 2186; the default deck keeps the
    band-index span's NPT (d3_config.doss_npts of DOSS_BAND_INDEX_SPAN_EV)."""
    from mace.codes.crystal.properties.fermi_level import sibling_property_runs
    band = tmp_path / "other" / "BAND"
    band.mkdir(parents=True)
    for ext in (".BAND.DAT", ".out"):
        src = SUITE / PARENTS["diamond"] / "BAND" / f"diamond_band{ext}.xz"
        (band / f"diamond_band{ext}").write_bytes(lzma.decompress(src.read_bytes()))
    (tmp_path / "a").mkdir()
    out = _parent(tmp_path / "a", "diamond")
    beside = tmp_path / "beside"                  # an SCF in a sibling folder of "other": the run is read
    beside.mkdir()
    shutil.copyfile(out, beside / out.name)
    assert sibling_property_runs(beside / out.name) == [band / "diamond_band.BAND.DAT"]
    r = _opt2d3(out.parent, out)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert (out.parent / "diamond_coop.d3").read_text().splitlines()[4] == f"1 {_npt_default()} 3 10 1 14 0"


def test_the_type_menus_keep_one_to_seven_and_add_coop():
    src = (REPO_ROOT / "mace" / "codes" / "crystal" / "d3" / "CRYSTALOptToD3.py").read_text()
    menus = re.findall(r'"1": "BAND", "2": "DOSS", "3": "TRANSPORT",\s*"4": "CHARGE", "5": "POTENTIAL", '
                       r'"6": "CHARGE\+POTENTIAL",\s*"7": "ORBITALS", "8": "COOP"', src)
    assert len(menus) == 3
    assert src.count('print("8: COOP - Bonding populations (COOP/COHP)")') == 3
    # XFAC and SPOLBP (CRY-PROP-b) are the ninth and tenth entries of each
    assert src.count("Select type (1-10): ") == 6 and "Select type (1-9)" not in src and "Select type (1-8)" not in src


# ------------------------------------------------------------------ 2. each setting
@pytest.mark.parametrize("conf, changed", [
    ({"quantity": "coop"}, "coop only"),
    ({"quantity": "cohp"}, "cohp only"),
    ({"interactions": ["1-2", "1 s / 2 p"]}, "interactions"),
    ({"interactions": ["C-C"]}, "element pair"),
    ({"band_range": [3, 8]}, "bands"),
    ({"n_points": 1000}, "points"),
    ({"npol": 20}, "npol"),
])
def test_each_setting_changes_its_record_only(tmp_path, bonds_need_ase, conf, changed):
    out = _parent(tmp_path, "diamond")
    r = _opt2d3(out.parent, out, "--config-file", _config(out.parent / "c.json", **conf))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    deck = (out.parent / "diamond_coop.d3").read_text().splitlines()
    npt = _npt_default()
    head = deck[:3]
    assert head == ["NEWK", "12 24", "1 0"] and deck[-1] == "END"
    if changed == "coop only":
        assert deck[3:] == ["COOP", f"1 {npt} 3 10 1 14 0", "-1", "1", "-1", "2  #C1-C2", "END"]
    elif changed == "cohp only":
        assert deck[3:] == ["COHP", f"1 {npt} 3 10 1 14 0", "-1", "1", "-1", "2  #C1-C2", "END"]
    elif changed == "interactions":
        # 1-2: atoms 1 and 2; 1 s / 2 p: C1's s AOs 1-4 and C2's p AOs 23-31 (the parent's basis order, as
        # its DOSS deck numbers them: C S 1-4 and 19-22, C P 5-13 and 23-31)
        block = [f"2 {npt} 3 10 1 14 0", "-1", "1", "-1", "2  #C1-C2",
                 "4", "1 2 3 4", "9", "23 24 25 26 27 28 29 30 31  #C1(s)-C2(p)"]
        assert deck[3:] == ["COOP", *block, "COHP", *block, "END"]
    elif changed == "element pair":
        assert deck[3:6] == ["COOP", f"1 {npt} 3 10 1 14 0", "-2"] and deck[6:9] == ["1 2", "-2", "1 2  #C-C"]
    elif changed == "bands":
        assert deck[4].split()[2:4] == ["3", "8"]
    elif changed == "points":
        assert deck[4] == "1 1000 3 10 1 14 0"
    elif changed == "npol":
        assert deck[4] == f"1 {npt} 3 10 1 20 0"


def test_an_energy_window_is_written_as_bmi_bma_in_hartree(tmp_path, bonds_need_ase):
    out = _parent(tmp_path, "hBN")
    r = _opt2d3(out.parent, out, "--config-file",
                _config(out.parent / "c.json", energy_range="window", energy_window=[-0.5, 0.3]))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    deck = (out.parent / "hBN_coop.d3").read_text().splitlines()
    assert deck[4].split()[2:5] == ["-1", "-1", "1"]
    from mace.codes.crystal.d3.d3_interactive import trusted_fermi_au
    ef, _ = trusted_fermi_au(str(out))
    lo, hi = (float(x) for x in deck[5].split())
    assert lo == pytest.approx(ef - 0.5, abs=1e-12) and hi == pytest.approx(ef + 0.3, abs=1e-12)
    assert "must be in a band gap" in r.stdout + r.stderr       # no BAND run beside it: said, with the page


def test_a_saved_config_reloads_to_the_same_deck(tmp_path):
    out = _parent(tmp_path, "diamond")
    answers = "2\n3\n1-2, 1 s / 2 p\n1\n3\n9\n1200\n16\n"
    r = _opt2d3(out.parent, out, "--save-config", "--options-file", "saved.json", stdin=answers)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    first = (out.parent / "diamond_coop.d3").read_text()
    assert first.splitlines()[3:5] == ["COOP", "2 1200 3 9 1 16 0"]
    (out.parent / "diamond_coop.d3").unlink()
    r = _opt2d3(out.parent, out, "--config-file", "saved.json")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert (out.parent / "diamond_coop.d3").read_text() == first


# ------------------------------------------------------------------ 3. refusals
def test_a_molecule_is_refused_with_the_manuals_pages(tmp_path):
    out = _parent(tmp_path, "EC")
    r = _opt2d3(out.parent, out)
    log = r.stdout + r.stderr
    assert r.returncode != 0 and not list(tmp_path.rglob("*.d3"))
    assert "COOP requires a periodic structure" in log and "p. 321" in log and "p. 320" in log
    assert "No D3 file was written" in log
    # the reason quotes what CRYSTAL23 printed for EC's COOP run (tests/data/cry_prop/EC_coop.out)
    assert "DOSS CALCULATION REQUEST FOR MOLECULE - FORBIDDEN" in (DATA / "EC_coop.out").read_text(errors="replace")
    assert "DOSS CALCULATION REQUEST FOR MOLECULE - FORBIDDEN" in log


def test_a_two_component_parent_is_refused(tmp_path, capsys, monkeypatch):
    from mace.codes.crystal.d3 import CRYSTALOptToD3 as d3gen
    monkeypatch.setattr(d3gen.D3Generator, "_copy_wavefunction", lambda self: False)
    out = tmp_path / "Au_sp.out"
    # the lines a 2c-SCF prints (tests/test_d3_two_component_parent.py's fcc Au run)
    out.write_text(" Au_sp\n CRYSTAL CALCULATION\n N. OF ATOMS PER CELL        1\n NUMBER OF AO               36\n"
                   " POSSIBLY CONDUCTING STATE - EFERMI(AU) -7.0721845E-02 (RES. CHARGE  3.51E-11;IT. 10)\n"
                   " - NUMBER OF FULLY OCCUPIED/TOTAL SPINORS -    12 /     70\n"
                   " TOTAL X-COMP MAGNETIZATION    0.00000001\n")
    gen = d3gen.D3Generator(str(out), "COOP", output_dir=str(tmp_path / "d3"))
    assert gen.generate_d3() is None
    err = capsys.readouterr().err
    assert "two-component (SOC) run" in err and "COOP is not among" in err and "p. 183" in err


def test_without_ase_the_default_names_the_choices(tmp_path, monkeypatch):
    from mace.codes.crystal import d3_coop
    import builtins
    real = builtins.__import__

    def no_ase(name, *a, **k):
        if name == "ase" or name.startswith("ase."):          # the structure reader's own imports
            raise ImportError("No module named 'ase'")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_ase)
    with pytest.raises(d3_coop.InteractionError, match="read with ASE.*give the interactions instead"):
        d3_coop.default_interactions(_parent(tmp_path, "diamond"), d3_coop.Basis(["C", "C"]))


def test_an_atom_that_does_not_exist_is_refused(tmp_path):
    out = _parent(tmp_path, "diamond")
    r = _opt2d3(out.parent, out, "--config-file", _config(out.parent / "c.json", interactions=["1-5"]))
    assert not (out.parent / "diamond_coop.d3").exists()
    assert "atom 5 does not exist: the output has 2 atoms" in r.stdout + r.stderr


# ------------------------------------------------------------------ 4. detection
def test_decks_and_outputs_classify_as_coop(tmp_path):
    from mace.utils.calc_detection import calc_type_from_filename, d3_calc_type, deck_records
    from mace.completion_checker import determine_completed_subtype
    for mat in ("diamond", "hBN", "polyacetylene"):
        out = _run_files(tmp_path, mat)
        assert d3_calc_type(deck_records((tmp_path / f"{mat}_coop.d3").read_text(), is_d3=True)) == "COOP"
        lines = out.read_text(errors="replace").splitlines(True)
        assert determine_completed_subtype(out, lines) == "COOP"
        (tmp_path / f"{mat}_coop.d3").unlink()                 # the output's own lines decide without the deck
        assert determine_completed_subtype(out, lines) == "COOP"
    assert calc_type_from_filename("x_coop.out") == "COOP" and calc_type_from_filename("x_doss.out") == "DOSS"
    doss = tmp_path / "diamond_doss.out"
    doss.write_bytes(lzma.decompress((SUITE / "2-dense-3d/diamond/DOSS/diamond_doss.out.xz").read_bytes()))
    assert determine_completed_subtype(doss, doss.read_text(errors="replace").splitlines(True)) == "DOSS"


def test_a_coop_output_goes_to_its_own_bucket(tmp_path):
    from mace.completion_checker import categorize_output_file
    out = _run_files(tmp_path, "diamond")
    assert categorize_output_file(str(out))[0] == "completecoop"


# ------------------------------------------------------------------ 5. the reader
def _f25_columns(path):
    """The fort.25 blocks parsed here, independently of mace: (kind, emax, dk, ef, values) per block."""
    lines = path.read_text().splitlines()
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith("-%-"):
            h = lines[i]
            kind, ncol = h[4:8], int(h[13:18])
            dk, ef = float(h[30:42]), float(h[42:54])
            emax = float(lines[i + 1][12:24])
            vals, j = [], i + 3
            while len(vals) < ncol:
                s = lines[j]
                vals += [float(s[k:k + 12]) for k in range(0, len(s), 12) if s[k:k + 12].strip()]
                j += 1
            out.append((kind, emax, dk, ef, vals))
            i = j
        else:
            i += 1
    return out


@pytest.mark.parametrize("mat, labels", [("diamond", ["C1-C2", "C1(s)-C2(p)"]), ("hBN", ["1"]),
                                         ("polyacetylene", ["1", "2"])])
def test_the_reader_gives_every_interaction_and_spin(tmp_path, mat, labels):
    from mace.plotting.f25 import read_coop
    _run_files(tmp_path, mat)
    f25 = tmp_path / f"{mat}_coop.f25"
    d = read_coop(f25)
    raw = _f25_columns(f25)
    n = len(labels)
    assert d["labels"] == labels and d["spin"] is True
    assert sorted(d["quantities"]) == ["COHP", "COOP"]
    kind, emax, dk, ef, first = raw[0]
    assert d["energy_ev"][0] == pytest.approx((emax - ef) * HARTREE_TO_EV, abs=1e-9)
    assert d["energy_ev"][1] - d["energy_ev"][0] == pytest.approx(dk * HARTREE_TO_EV, rel=1e-9)
    for q, off in (("COOP", 0), ("COHP", 2 * (n + 1))):
        got = d["quantities"][q]
        assert len(got["alpha"]) == len(got["beta"]) == n
        scale = 1 / HARTREE_TO_EV if q == "COOP" else 1.0
        for k in range(n):
            assert got["alpha"][k] == pytest.approx([v * scale for v in raw[off + k][4]], rel=1e-12)
            assert got["beta"][k] == pytest.approx([-v * scale for v in raw[off + n + 1 + k][4]], rel=1e-12)
        # a zero-moment open shell (alpha = beta): the beta blocks are the alpha ones, negated in the file
        assert got["beta"][0] == pytest.approx(got["alpha"][0], abs=1e-9)


# ------------------------------------------------------------------ 6. extraction
def _trapezoid_to_fermi(e, v):
    import numpy as np
    e, v = np.asarray(e), np.asarray(v)
    k = int(np.searchsorted(e, 0.0))            # e[k-1] < 0 <= e[k]
    v0 = v[k - 1] + (v[k] - v[k - 1]) * (0.0 - e[k - 1]) / (e[k] - e[k - 1])
    ys, xs = np.append(v[:k], v0), np.append(e[:k], 0.0)
    return float(np.sum(0.5 * (ys[1:] + ys[:-1]) * np.diff(xs)))


@pytest.mark.parametrize("mat", ["diamond", "hBN", "polyacetylene"])
def test_extraction_gives_each_interactions_integrals(tmp_path, mat):
    from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor
    out = _run_files(tmp_path, mat)
    props = CrystalPropertyExtractor(db_path=str(tmp_path / "materials.db")).extract_all_properties(out)
    assert props["calculation_type"] == "COOP"
    assert not [k for k in props if k.startswith(("dos_", "doss_"))]    # not a DOS run
    summary = props["bonding_populations"]
    raw = _f25_columns(tmp_path / f"{mat}_coop.f25")
    n = props["coop_num_interactions"]
    kind, emax, dk, ef, _ = raw[0]
    e = [(emax + i * dk - ef) * HARTREE_TO_EV for i in range(len(raw[0][4]))]
    for k, row in enumerate(summary["interactions"]):
        coop = [(a - b) / HARTREE_TO_EV for a, b in zip(raw[k][4], raw[n + 1 + k][4])]
        cohp = [a - b for a, b in zip(raw[2 * (n + 1) + k][4], raw[3 * (n + 1) + k][4])]
        assert row["icoop_curve"] == pytest.approx(_trapezoid_to_fermi(e, coop), rel=1e-6)
        assert row["icohp_curve_ev"] == pytest.approx(_trapezoid_to_fermi(e, cohp), rel=1e-6)
        assert row["icoop_curve"] > 0 and row["icohp_curve_ev"] < 0             # every listed pair is bonded


def test_icoop_agrees_with_crystals_band_integrals(tmp_path):
    """Diamond's C1-C2: the ICOOP to E_F (both spins) against the sum CRYSTAL prints of the integrated
    COOP of the occupied bands 3-6 ("BAND INTEGRATED DOSS PER PROJECTION", alpha 0.21018 + 0.11318 +
    0.15503 + 0.13712 = 0.61551, the same for beta): within 1 % (CRYSTAL integrates its Legendre
    expansion band by band, MACE the grid curve)."""
    from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor
    out = _run_files(tmp_path, "diamond")
    text = out.read_text(errors="replace")
    rows = re.findall(r"^\s+([3-6])\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+1\.00000\s*$", text, re.M)
    printed = sum(float(r[1]) for r in rows[:8])          # the COOP block's alpha and beta tables
    assert len(rows) >= 8 and printed == pytest.approx(1.23102, abs=1e-5)
    props = CrystalPropertyExtractor(db_path=str(tmp_path / "materials.db")).extract_all_properties(out)
    assert props["bonding_populations"]["interactions"][0]["icoop_curve"] == pytest.approx(printed, rel=0.01)


# ------------------------------------------------------------------ 9. 3D, 2D, 1D (0D: refused above)
@pytest.mark.parametrize("mat, mesh, bands", [("diamond", "12 24", "3 10"), ("hBN", "16 32", "3 10"),
                                              ("polyacetylene", "18 36", "3 12")])
def test_each_periodic_dimensionality_writes_its_deck(tmp_path, bonds_need_ase, mat, mesh, bands):
    out = _parent(tmp_path, mat)
    r = _opt2d3(out.parent, out)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    deck = (out.parent / f"{mat}_coop.d3").read_text().splitlines()
    assert deck[:4] == ["NEWK", mesh, "1 0", "COOP"] and " ".join(deck[4].split()[2:4]) == bands


def test_the_gui_payload_and_mace_plotting_draw_the_same_arrays(tmp_path):
    from mace.gui import filekind, results
    from mace.plotting import f25
    _run_files(tmp_path, "diamond")
    path = tmp_path / "diamond_coop.f25"
    data = f25.read_coop(path)
    payload = results.dos_data(path)
    assert filekind.f25_sub(path) == "DOSS"                 # the Explorer opens it in the DOS figure
    assert payload["axis_title"] == "COOP (1/eV)" and payload["spin_polarized"] is True
    assert payload["energy"] == data["energy_ev"]
    for k, p in enumerate(payload["projections"]):
        assert p["label"] == data["labels"][k]
        assert p["up"] == data["quantities"]["COOP"]["alpha"][k]
        assert p["down"] == data["quantities"]["COOP"]["beta"][k]
    assert f25.coop_curves(data, "COOP") == [{"label": p["label"], "up": p["up"], "down": p["down"]}
                                             for p in payload["projections"]]
    cohp = results.coop_data(path, "COHP")
    assert cohp["axis_title"] == "−COHP"
    assert cohp["projections"][0]["up"] == [-v for v in data["quantities"]["COHP"]["alpha"][0]]


# ------------------------------------------------------------------ 8. mace plotting
def test_mace_plotting_draws_coop_and_cohp(tmp_path):
    pytest.importorskip("matplotlib")
    _run_files(tmp_path, "diamond")
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", "diamond_coop.f25",
                        "--format", "svg"], cwd=tmp_path, capture_output=True, text=True, timeout=170)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    coop, cohp = (tmp_path / "diamond_coop.COOP.svg").read_text(), (tmp_path / "diamond_coop.COHP.svg").read_text()
    # the axis titles as text (svg.fonttype none keeps text; else the title is in the figure's metadata/paths)
    assert "C1-C2" in coop or "C1-C2" in r.stdout
    assert "Generated: diamond_coop.COOP.svg" in r.stdout and "Generated: diamond_coop.COHP.svg" in r.stdout
    assert len(coop) > 5000 and len(cohp) > 5000


def test_the_figure_titles_cohp_with_a_real_minus_sign():
    from mace.plotting import f25
    assert f25.COOP_AXIS == {"COOP": "COOP (1/eV)", "COHP": "−COHP"}
    assert f25.COOP_SIGN == {"COOP": 1.0, "COHP": -1.0}


# ------------------------------------------------------------------ 14. Calculation Setup (the form's tables)
COOP_ROWS = {"coop_quantity": "basic", "coop_interactions": "basic", "coop_list": "basic", "coop_range": "adv",
             "coop_first_band": "adv", "coop_last_band": "adv", "coop_window_lo": "adv", "coop_window_hi": "adv",
             "coop_points": "adv", "coop_npol": "adv"}


def test_calculation_setup_lists_coop_as_type_eight_with_its_rows():
    from mace.gui import setup
    props = [g for g in setup.calc_groups()["groups"] if g["key"] == "properties"][0]
    assert props["types"][7] == {"calc": "COOP", "n": 8, "label": "Bonding populations (COOP/COHP)", "needs": "run"}
    # XFAC (CRY-PROP-b) is the ninth
    assert setup.CALC_TYPES["opt2d3"][7] == "COOP" and setup.mode_for("x.out", "COOP") == "opt2d3"
    rows = {r[0]: r for r in setup.CLI_ROWS if r[6] == ("COOP",)}
    assert {i: r[8] for i, r in rows.items()} == COOP_ROWS
    for i, r in rows.items():
        assert r[2] == "COOP" and r[5] == ("opt2d3",) and r[1] and r[10], i       # a label and a help line each
    fields = {f["id"]: f for f in setup.schema()["fields"] if f["calcs"] == ["COOP"]}
    assert set(fields) == set(COOP_ROWS)
    # every COOP question of opt2d3 is a row's question: none is left to "Other questions"
    known = setup.known_questions("opt2d3")
    import re as _re
    for q in ("Select quantity (1-3) [1]: ", "Select interactions (1-3) [1]: ",
              "Interactions, separated by commas (e.g. 1-2, C-H, 1 s / 2 p): ", "Select energy range (1-2) [1]: ",
              "Number of energy points (auto: one per 0.02 eV, as DOSS) [auto]: ",
              "Number of Legendre polynomials (NPOL, 1-25) [14]: "):
        assert any(_re.search(k, q, _re.I | _re.S) for k in known), q


# ------------------------------------------------------------------ mace next (the follow-up from any run)
def test_mace_next_offers_coop_after_a_periodic_run_and_refuses_a_molecule(tmp_path, bonds_need_ase):
    """``mace next`` lists COOP among CRYSTAL's follow-ups (``next.OPT2D3_KINDS`` = opt2d3's choices) and hands
    it to ``mace opt2d3``: the deck is test 1's; a molecule's row is grayed with CRYSTAL's refusal and the
    manual's pages, and asking for it stops with the same sentence."""
    from mace.codes.crystal.d3_scope import molecule_refusal
    def run(cwd, *args):
        return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "next", *args], cwd=cwd,
                              capture_output=True, text=True, timeout=170)
    dia = _parent(tmp_path, "diamond")
    listed = run(dia.parent, "--list", dia.name)
    assert listed.returncode == 0, listed.stderr
    assert re.search(r"^\s+\d+: COOP$", listed.stdout, re.M), listed.stdout
    wrote = run(dia.parent, dia.name, "--calc-type", "COOP", "--batch")
    assert wrote.returncode == 0, wrote.stdout + wrote.stderr
    direct = tmp_path / "direct"
    direct.mkdir()
    out = _parent(direct, "diamond")
    assert _opt2d3(out.parent, out).returncode == 0
    assert (dia.parent / "diamond_coop.d3").read_text() == (out.parent / "diamond_coop.d3").read_text()
    ec = _parent(tmp_path, "EC")
    refusal = molecule_refusal("COOP", 0)
    assert "DOSS CALCULATION REQUEST FOR MOLECULE - FORBIDDEN" in refusal and "p. 321" in refusal and "p. 320" in refusal
    listed = run(ec.parent, "--list", ec.name)
    assert f"COOP (not available: {refusal})" in listed.stdout
    refused = run(ec.parent, ec.name, "--calc-type", "COOP", "--batch")
    assert refused.returncode == 2 and refusal in refused.stdout + refused.stderr
    assert not list(tmp_path.rglob("EC*coop*.d3"))


# ------------------------------------------------------------------ 6b, 17. the database: arrays, read back, drawn
def _extracted(tmp_path, mat="diamond"):
    """A folder with the run of tests/data/cry_prop extracted into materials.db: (run folder, db)."""
    run = tmp_path / "runs"
    run.mkdir()
    _run_files(run, mat)
    db = tmp_path / "materials.db"
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "analyze", "--extract-properties", str(run),
                        "--db-path", str(db)], cwd=tmp_path, capture_output=True, text=True, timeout=170)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return run, db


def test_the_curves_are_stored_and_read_back_bit_for_bit(tmp_path):
    """The coop class holds what ``read_coop`` reads; with the fort.25 gone the same reader returns the same
    data from the database (equal value by value: floats compare exactly), and the GUI payload is equal too."""
    import sqlite3
    from mace.database import arrays
    from mace.gui import results
    from mace.plotting import f25
    run, db = _extracted(tmp_path)
    path = run / "diamond_coop.f25"
    before, payload = f25.read_coop(path), results.dos_data(path)
    with sqlite3.connect(db) as conn:
        names = {r[0]: r[1] for r in conn.execute("SELECT property_name, bound FROM property_arrays")}
    assert {n for n, b in names.items() if b == "coop"} == {"coop_energy", "coop_values", "cohp_values"}
    assert arrays.array_class("cohp_values") == "coop" and "coop" in arrays.CLASSES
    labels = before["labels"]
    path.unlink()
    (run / "diamond_coop.d3").unlink()            # the names come from the stored header, not the deck
    after = f25.read_coop(path)
    assert after == before and after["labels"] == labels == ["C1-C2", "C1(s)-C2(p)"]
    gone = results.dos_data(path)
    assert gone.pop("source") == "database" and gone == payload
    # without a database nothing is invented
    with pytest.raises(f25.F25Error, match="no database holds"):
        f25.read_coop(path, db="none")


def test_mace_plotting_coop_draws_a_run_whose_file_is_gone(tmp_path):
    run, db = _extracted(tmp_path, "hBN")
    (run / "hBN_coop.f25").unlink()
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", "--coop", "runs/hBN_coop.f25",
                        "--coop-quantity", "cohp", "--format", "png", "--db", str(db)], cwd=tmp_path,
                       capture_output=True, text=True, timeout=170)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    made = sorted(p.name for p in tmp_path.rglob("hBN_coop.*.png"))
    assert made == ["hBN_coop.COHP.png"], r.stdout


def test_the_arrays_switch_leaves_the_coop_class_out(tmp_path):
    import sqlite3
    run = tmp_path / "runs"
    run.mkdir()
    _run_files(run, "diamond")
    db = tmp_path / "materials.db"
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "analyze", "--extract-properties", str(run),
                        "--db-path", str(db), "--arrays", "geometry"], cwd=tmp_path, capture_output=True, text=True,
                       timeout=170)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    with sqlite3.connect(db) as conn:
        assert "coop" not in {r[0] for r in conn.execute("SELECT DISTINCT bound FROM property_arrays")}


# ------------------------------------------------------------------ 14-16. route parity: GUI Setup, MCP, workflow
def _gui_setup(tmp_path, out, calc, answers=None, tag=""):
    """Calculation Setup's run (POST setup/run) on ``out``: the CLI asked with these answers, then the printed
    command run on the settings it saved."""
    import pickle
    from mace.gui import setup as S
    cache = {}
    return S.run_setup(S.Request({"answers": answers or {}, "patches": {}, "preview": True}), "opt2d3", calc,
                       tmp_path / f"w_{calc}_{tag}".replace("+", "_"), out, out.name, ("t", calc, tag),
                       lambda k: cache.get(pickle.dumps(k)), lambda k, v, n: cache.__setitem__(pickle.dumps(k), v))


def _cli_deck(tmp_path, *extra):
    d = tmp_path / ("cli" + "".join(x.strip("-") for x in extra if x.startswith("--"))[:20])
    d.mkdir()
    out = _parent(d, "diamond")
    r = _opt2d3(out.parent, out, *extra)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return (out.parent / "diamond_coop.d3").read_text()


def test_gui_setup_writes_the_cli_deck_and_each_row_answers_its_question(tmp_path, bonds_need_ase):
    src = tmp_path / "src"
    src.mkdir()
    out = _parent(src, "diamond")
    r = _gui_setup(tmp_path, out, "COOP")
    assert r["error"] is None if "error" in r else True
    assert r["deck_name"] == "diamond_coop.d3" and r["deck"] == _cli_deck(tmp_path)
    rows = {f["id"]: f for f in r["form"]}
    assert set(COOP_ROWS) - {"coop_list", "coop_window_lo", "coop_window_hi"} <= set(rows)   # the default flow's rows
    assert all(f["section"] == "COOP" for i, f in rows.items() if i in COOP_ROWS)
    assert rows["coop_quantity"]["value"].startswith("COOP and COHP") and len(rows["coop_quantity"]["options"]) == 3
    assert rows["coop_npol"]["value"] == "14" and not any(f["changed"] for f in r["form"])
    # the quantity changed in the form: COHP only, the deck of the CLI with that setting
    cohp = rows["coop_quantity"]["options"][2]["head"]       # a menu row is answered by its option's name
    assert cohp.startswith("COHP")
    r2 = _gui_setup(tmp_path, out, "COOP", {"coop_quantity": cohp, "coop_npol": "10"}, "q")
    lines = r2["deck"].splitlines()
    assert "COOP" not in lines and "COHP" in lines and lines[lines.index("COHP") + 1].split()[5] == "10"
    assert json.loads(r2["json_text"])["configuration"]["quantity"] == "cohp"
    assert {f["id"] for f in r2["form"] if f["changed"]} == {"coop_quantity", "coop_npol"}
    # the user's own list opens its row
    own = rows["coop_interactions"]["options"][2]["head"]
    r3 = _gui_setup(tmp_path, out, "COOP", {"coop_interactions": own, "coop_list": "1 s / 2 p"}, "l")
    assert "#C1(s)-C2(p)" in r3["deck"], r3["deck"]


def test_gui_setup_charge_density_row_total_and_difference(tmp_path):
    """Setup passes opt2d3's --density-question for CHARGE: the row left at Total writes today's one deck, set to
    the difference it writes the two decks (the second is PATO, 0 0, then the same block)."""
    src = tmp_path / "src"
    src.mkdir()
    out = _parent(src, "diamond")
    r = _gui_setup(tmp_path, out, "CHARGE")
    row = {f["id"]: f for f in r["form"]}["charge_density"]
    assert row["value"].startswith("Total") and row["section"] == "CHARGE/POTENTIAL"
    assert [d["name"] for d in r["decks"]] == ["diamond_charge.d3"] and r["deck"] == "ECH3\n100\nEND"
    assert row["options"][1]["head"] == "Difference from the atomic superposition (PATO; a second deck)"
    r2 = _gui_setup(tmp_path, out, "CHARGE", {"charge_density": row["options"][1]["head"]}, "d")
    decks = {d["name"]: d["text"] for d in r2["decks"]}
    assert set(decks) == {"diamond_charge.d3", "diamond_charge_pato.d3"}, sorted(decks)
    assert decks["diamond_charge_pato.d3"] == "PATO\n0 0\n" + decks["diamond_charge.d3"] == "PATO\n0 0\nECH3\n100\nEND"
    assert json.loads(r2["json_text"])["configuration"]["density"] == "pato"


def test_mcp_setup_d3_returns_the_cli_deck(tmp_path, bonds_need_ase):
    from test_mcp_server import Client
    root = tmp_path / "root"
    root.mkdir()
    root = _parent(root, "diamond").parent
    c = Client(root, "--transport", "builtin")
    c.initialize()
    try:
        cfg = json.loads((REPO_ROOT / "mace/codes/crystal/d3/example_configs/coop_default.json").read_text())
        got = c.call("setup_d3_preview", {"output_file": "diamond_sp.out", "calc_type": "COOP", "config": cfg})
        assert not got["isError"], got["content"][0]["text"]
        doc = got["structuredContent"]
        assert doc["calc_type"] == "COOP" and doc["decks"][0]["name"] == "diamond_coop.d3"
        assert doc["decks"][0]["text"] == _cli_deck(tmp_path)
    finally:
        assert c.close() == 0


def test_a_workflow_plan_takes_coop_and_the_engine_writes_the_cli_deck(tmp_path, bonds_need_ase):
    from mace.codes.crystal.d3 import d3_config
    from mace.workflow import planner as P
    from mace.workflow.spec import validate_spec
    decks = tmp_path / "decks"
    decks.mkdir()
    shutil.copyfile(SUITE / PARENTS["diamond"] / "SP" / "diamond_sp.d12", decks / "diamond.d12")
    raw = {"version": 1, "inputs": {"type": "d12", "files": ["decks/diamond.d12"]}, "sequence": ["SP", "COOP"]}
    assert validate_spec(raw, tmp_path)["sequence"] == ["SP", "COOP"]
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--spec", "spec.json", "--write-plan",
                        "--json"], cwd=tmp_path, capture_output=True, text=True, timeout=170,
                       input=None) if (tmp_path / "spec.json").write_text(json.dumps(raw)) else None
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    plans = sorted(tmp_path.rglob("workflow_plan*.json"))
    assert plans, r.stdout[-2000:]
    plan = json.loads(plans[-1].read_text())
    step = plan["step_configurations"]["COOP_2"]
    assert step["d3_config"] == d3_config.get_default_d3_config("COOP")
    # a SOC single point cannot be followed by COOP (manual sec. 6.4): the planner warns, as for TRANSPORT
    errors, warnings = P.soc_plan_problems(["SP", "COOP"], {"SP_1": {"calculation_type": "SP", "soc": True}})
    assert not errors and any("COOP" in w for w in warnings)
    # the engine's follow-up config, written by opt2d3 from the SP output: the deck of test 1
    cfg = tmp_path / "engine.json"
    cfg.write_text(json.dumps({"version": "1.0", "type": "d3_configuration", "calculation_type": "COOP",
                               "configuration": step["d3_config"]}))
    d = tmp_path / "eng"
    d.mkdir()
    out = _parent(d, "diamond")
    r = _opt2d3(out.parent, out, "--config-file", str(cfg))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert (out.parent / "diamond_coop.d3").read_text() == _cli_deck(tmp_path)


# ------------------------------------------------------------------ 17b. the Calculation page's plot route
def _hydrated(dst, rel):
    """One calculation folder of the example suite, unpacked into ``dst``."""
    dst.mkdir(parents=True)
    for f in (SUITE / rel).iterdir():
        if f.name.endswith(".xz"):
            (dst / f.name[:-3]).write_bytes(lzma.decompress(f.read_bytes()))
        else:
            shutil.copyfile(f, dst / f.name)
    return dst


def test_the_plot_route_gives_each_run_its_own_curves(tmp_path):
    """db/x/plot?kind=dos (``db_routes.plot_doc``): a DOSS run draws its DOSS.DAT, a phonon DOS run its phonon
    fort.25, a COOP run its COOP curves (from the file, and from the stored arrays when it is gone); a
    calculation that holds DOS and COOP arrays draws the DOS in the DOS view (the table's order) and its COOP
    curves through the fort.25's own reader."""
    import sqlite3
    from mace.database import arrays
    from mace.gui import db_routes, results
    served = SimpleNamespace(root=tmp_path.resolve())       # the folder the GUI has open
    runs = tmp_path / "runs"
    _hydrated(runs / "DOSS", "2-dense-3d/diamond/DOSS")
    _hydrated(runs / "PHONON_DOS", "2-dense-3d/diamond/PHONON_DOS")
    (runs / "COOP").mkdir()
    _run_files(runs / "COOP", "diamond")
    db = tmp_path / "materials.db"
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "analyze", "--extract-properties", str(runs),
                        "--db-path", str(db)], cwd=tmp_path, capture_output=True, text=True, timeout=170)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    with sqlite3.connect(db) as conn:
        calc = {Path(o).name: c for c, o in conn.execute("SELECT calc_id, output_file FROM calculations")}
        classes = {c: {b for (b,) in conn.execute("SELECT DISTINCT bound FROM property_arrays WHERE calc_id = ?", (c,))}
                   for c in calc.values()}
    doss, phonon, coop = calc["diamond_doss.out"], calc["diamond_phonon_dos.out"], calc["diamond_coop.out"]
    assert "dos" in classes[doss] and "phonon" in classes[phonon] and "coop" in classes[coop]
    assert "coop" not in classes[doss] | classes[phonon] and not {"dos", "f25", "phonon"} & classes[coop]
    d = db_routes.plot_doc(served, db, doss, "dos")
    assert d["file"] == "diamond_doss.DOSS.DAT" and "coop" not in d and d["domain"] == "electronic"
    p = db_routes.plot_doc(served, db, phonon, "dos")
    assert p["file"] == "diamond_phonon_dos.f25" and p["domain"] == "phonon" and "coop" not in p
    c = db_routes.plot_doc(served, db, coop, "dos")
    assert (c["file"], c["coop"], c["source"]) == ("diamond_coop.f25", "COOP", "file")
    assert c["axis_title"] == "COOP (1/eV)" and [x["label"] for x in c["projections"]] == ["C1-C2", "C1(s)-C2(p)"]
    # a calculation with both: the DOS view keeps the DOS; the fort.25's reader gives the COOP curves
    with sqlite3.connect(db) as conn:
        mid = conn.execute("SELECT material_id FROM calculations WHERE calc_id = ?", (doss,)).fetchone()[0]
        entries = arrays._collect_coop(runs / "COOP" / "diamond_coop.out", (runs / "COOP" / "diamond_coop.out").read_text())
        arrays.store_entries(conn, mid, doss, entries)
    both = db_routes.plot_doc(served, db, doss, "dos")
    assert both["file"] == "diamond_doss.DOSS.DAT" and "coop" not in both and both["projections"] == d["projections"]
    assert results.dos_data(runs / "COOP" / "diamond_coop.f25")["coop"] == "COOP"
    # the fort.25 gone: the same curves from the database, value for value
    (runs / "COOP" / "diamond_coop.f25").unlink()
    gone = db_routes.plot_doc(served, db, coop, "dos")
    assert gone["source"] == "database"
    for key in ("energy", "projections", "axis_title", "notes", "spin_polarized", "coop", "quantities"):
        assert gone[key] == c[key], key
    stored = arrays.stored_coop(runs / "COOP" / "diamond_coop.f25", str(db))
    assert gone["energy"] == stored["energy_ev"]
    assert [x["up"] for x in gone["projections"]] == stored["quantities"]["COOP"]["alpha"]
    assert [x["down"] for x in gone["projections"]] == stored["quantities"]["COOP"]["beta"]


# ------------------------------------------------------------------ the run names: material and parent

@pytest.mark.parametrize("name, material", [("diamond_coop.out", "diamond"), ("hBN_coop.d3", "hBN"),
                                            ("polyacetylene_coop2.out", "polyacetylene"),
                                            ("diamond_charge_pato.out", "diamond"), ("diamond_band.out", "diamond")])
def test_a_coop_run_is_filed_under_its_material(name, material):
    """opt2d3 names the deck ``<material>_coop``: its rows belong to the material, as a BAND run's do (the
    suite database held ``diamond_coop``, ``hBN_coop`` and ``polyacetylene_coop`` as three more materials)."""
    from mace.database.materials import create_material_id_from_file
    assert create_material_id_from_file(name) == material


def test_mace_run_hands_the_scf_wavefunction_to_the_coop_and_pato_decks(box, tmp_path):  # noqa: F811
    """``mace run X_sp.d12 X_coop.d3 X_charge_pato.d3``: both properties decks run after their SCF with its
    new .f9 (the decks are opt2d3's own, from the suite)."""
    for rel in ("SP/diamond_sp.d12", "COOP/diamond_coop.d3", "CHARGE+POTENTIAL/diamond_charge_pato.d3",
                "CHARGE+POTENTIAL/diamond_charge+potential.d3"):
        shutil.copyfile(SUITE / PARENTS["diamond"] / rel, box.work / Path(rel).name)
    r = box.run("diamond_sp.d12", "diamond_coop.d3", "diamond_charge_pato.d3", "diamond_charge+potential.d3",
                "-n", "1")
    assert r.returncode == 0, r.text
    assert "run the SCF first" not in r.text
    for job in ("diamond_coop", "diamond_charge_pato", "diamond_charge+potential"):
        assert f"diamond_sp.f9 -> {job}.f9" in r.stdout, r.text
        assert (box.work / f"{job}.f9").read_text() == "fort9 of diamond_sp\n"
    assert [line.split()[1] for line in box.binary_runs()][0] == "job=diamond_sp"


# ------------------------------------------------------------------ the lines of a COOP document
# The GUI's DOS figure draws the lines dosStyles shows (plotpresets.js, the same rule as presets.dos_styles).
# A COOP payload's lines are interactions ("C1-C2"): no element, no Total line.
COOP_LABELS = ["C1-C2", "C1(s)-C2(p)"]
# sha256 of _styles(labels) computed with the presets.py of S_A e5dbd43d7 (before the rule below existed), for the
# labels of real DOS payloads: (folder/stem, spin_polarized, spin_summed, labels, digest)
STYLES_AT_BASE = [
    ("2-dense-3d/diamond/DOSS/diamond_doss", False, True, ["C (s)", "C (p)", "C (d)", "C (all)", "Total"],
     "46c702ca5ac4240e8c40b1c62b1e9d8fca279c39ebe4df1b64ebe7af55ce8b87"),
    ("3-slab-2d/4LG_AA/DOSS/4LG_AA_doss", True, False, ["C (s)", "C (p)", "C (d)", "C (all)", "Total"],
     "46c702ca5ac4240e8c40b1c62b1e9d8fca279c39ebe4df1b64ebe7af55ce8b87"),
    ("1-porous/SOD/DOSS/SOD_doss", False, True,
     ["Si (s)", "Si (p)", "Si (d)", "Si (all)", "O (s)", "O (p)", "O (d)", "O (all)", "Total"],
     "365d2d979e39511d436038807243abbc25c94cafff0cdbc0edbc8785ca9425d0"),
]
UNNAMED_WITH_TOTAL = (["projection 1", "projection 2", "Total"], "c2021f6112cc21c2cf965b2f8337ea8738c6149c2b562a4a312e945dac8cd8e5")


def _styles(labels):
    import hashlib
    from mace.plotting import presets as P
    got = [P.dos_styles(labels, m, P.element_colors("vesta"), spin=sp, bg=bg) for m in tuple(P.DOS_MODES) + ("auto",)
           for sp in (False, True) for bg in ("#ffffff", "#16191f")]
    return hashlib.sha256(json.dumps(got, sort_keys=True).encode()).hexdigest()


def test_a_figure_with_no_total_line_draws_its_lines():
    """With no Total line to fall back on, "total only" would draw nothing: the interactions are drawn. A payload
    that has a Total line keeps the rule it had: unnamed lines hidden, the total drawn."""
    from mace.plotting import presets as P
    for mode in ("auto", "total"):
        got = P.dos_styles(COOP_LABELS, mode)
        assert got["mode"] == "element", mode
        assert [(ln["label"], ln["show"], ln["total"]) for ln in got["lines"]] == [(lab, True, False) for lab in COOP_LABELS]
        assert len({ln["color"] for ln in got["lines"]}) == 2
    with_total = P.dos_styles(COOP_LABELS + ["Total"], "auto")
    assert with_total["mode"] == "total"
    assert [ln["show"] for ln in with_total["lines"]] == [False, False, True]


@pytest.mark.parametrize("rel, polarized, summed, labels, digest", STYLES_AT_BASE)
def test_a_real_dos_payload_keeps_the_styles_it_had(tmp_path, rel, polarized, summed, labels, digest):
    """One real DOS file per spin case (and a two-element one): the labels its payload has get, in every mode,
    spin setting and background, exactly the styles the base's presets.py gave them."""
    from mace.gui import results
    stem = rel.rsplit("/", 1)[1]
    for ext in (".DOSS.DAT", ".out"):
        (tmp_path / (stem + ext)).write_bytes(lzma.decompress((SUITE / (rel + ext + ".xz")).read_bytes()))
    shutil.copyfile(SUITE / (rel + ".d3"), tmp_path / (stem + ".d3"))
    d = results.dos_data(tmp_path / (stem + ".DOSS.DAT"))
    assert (d["spin_polarized"], bool(d.get("spin_summed"))) == (polarized, summed)
    assert [p["label"] for p in d["projections"]] == labels
    assert _styles(labels) == digest


def test_unnamed_projections_with_a_total_keep_the_styles_they_had():
    labels, digest = UNNAMED_WITH_TOTAL
    assert _styles(labels) == digest


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_the_gui_gives_a_coop_payloads_lines_the_same_styles(tmp_path):
    """plotpresets.js dosStyles = presets.dos_styles for labels without and with a Total line."""
    from mace.plotting import presets as P
    js = REPO_ROOT / "mace" / "gui" / "static" / "js" / "plotpresets.js"
    cases = [(labels, m, bg, spin) for labels in (COOP_LABELS, COOP_LABELS + ["Total"], ["1", "2"])
             for m in P.DOS_MODES for bg in ("#ffffff", "#16191f") for spin in (False, True)]
    script = tmp_path / "run.mjs"
    script.write_text(f"import * as PP from {json.dumps(js.as_uri())};\n"
                      f"const cases = {json.dumps(cases)};\n"
                      "console.log(JSON.stringify(cases.map(([L, m, bg, spin]) => PP.dosStyles(L, {mode: m, bg, spin}))));\n")
    got = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True, timeout=60).stdout)
    assert got == [P.dos_styles(labels, m, bg=bg, spin=spin) for labels, m, bg, spin in cases]
    assert all(ln["show"] for ln in got[0]["lines"])
