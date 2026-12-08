"""The point group of a molecule as stored and shown: ``point_group_number`` and ``point_group_symbol``.

For a CRYSTAL run the number is the one CRYSTAL prints. The lines of two real outputs
(``tests/data/lowdim_groups/parents/``; quoted, the source of the expected values):

* ``ru_methane44.out.txt:51``  `` POINT  GROUP  N. 44                  :  -43M   OR  TD``
* ``ru_methane1.out.txt``      `` POINT  GROUP  N.  1                  :  1      OR  C1``

and the 47 geometry-test runs ``tests/data/lowdim_groups/crystal/rp_NN.txt``, one per group, each with
its own line. The symbol stored is the Schoenflies symbol (CRYSTAL's "OR" column, its manual's Appendix
A.4, third column) written as MACE writes it everywhere ("T_d" for "TD"). For another code the group is
the one ``mace.utils.lowdim_groups.find`` gives for the final geometry.
"""
import contextlib
import io
import re
import shutil
from pathlib import Path

import pytest

from mace.utils import lowdim_groups as lg
from mace.utils import property_keys as PK

DATA = Path(__file__).parent / "data" / "lowdim_groups"
LINE = re.compile(r"^ POINT  GROUP  N\.\s*(\d+)\s*:\s*(\S+)\s+OR\s+(\S+)\s*$", re.M)


def _extract(path):
    from mace.utils.property_extractor import CrystalPropertyExtractor
    x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
    with contextlib.redirect_stdout(io.StringIO()):
        return x.extract_all_properties(Path(path))


@pytest.mark.parametrize("name, number, symbol", [("ru_methane44", 44, "T_d"), ("ru_methane1", 1, "C_1")])
def test_the_extractor_stores_what_crystal_printed(tmp_path, name, number, symbol):
    out = tmp_path / f"{name}.out"
    shutil.copy(DATA / "parents" / f"{name}.out.txt", out)
    printed = LINE.search(out.read_text())
    assert printed and int(printed.group(1)) == number          # the output's own line
    p = _extract(out)
    assert p["point_group_number"] == number
    assert p["point_group_symbol"] == symbol
    assert "layer_group_number" not in p and "rod_group_number" not in p


def test_a_polymer_and_a_3d_output_have_no_point_group(tmp_path):
    out = tmp_path / "ru_snx4.out"
    shutil.copy(DATA / "parents" / "ru_snx4.out.txt", out)
    p = _extract(out)
    assert "point_group_number" not in p and "point_group_symbol" not in p


@pytest.mark.parametrize("number", range(1, 48))
def test_the_symbol_is_crystal_s_schoenflies_symbol(number):
    """Every group's symbol against the line CRYSTAL23 printed for it (crystal/rp_NN.txt): "TD" is stored as
    "T_d", "C2V" as "C_2v", "C3I" as "C_3i" (CRYSTAL prints "S6" for group 26: the same group)."""
    from mace.codes.crystal.properties.extractor import point_group_of
    text = (DATA / "crystal" / f"rp_{number:02d}.txt").read_text()
    printed = LINE.search(text)
    assert printed and int(printed.group(1)) == number
    got = point_group_of(text)
    assert got == (number, lg.group_symbols("point", number)[1])
    spelled = got[1].replace("_", "").upper()
    assert spelled == printed.group(3).upper() or {spelled, printed.group(3).upper()} <= {"C3I", "S6"} \
        or {spelled, printed.group(3).upper()} <= {"CS", "C1H"}


def test_the_keys_are_registered_and_shown():
    from mace.properties import display
    assert PK.KEYS["point_group_number"].category == "crystallographic"
    assert PK.KEYS["point_group_number"].unit == "number"
    assert PK.KEYS["point_group_symbol"].unit == "category"
    assert "Schoenflies" in PK.KEYS["point_group_symbol"].description
    assert "Hermann-Mauguin" in PK.KEYS["point_group_symbol"].description
    assert display.describe("point_group_number")["label"] == "Point group"
    assert display.describe("point_group_symbol")["label"] == "Point group symbol"
    # shown where the layer group is shown: the same display group
    assert display.describe("point_group_number")["group"] == display.describe("layer_group_number")["group"]


def test_the_group_record_of_a_molecule(tmp_path):
    """``mace.database.run_record``: a molecule's group record comes from the stored keys, as a slab's does."""
    from mace.database import run_record
    assert run_record._GROUPS[0] == ("point", "point_group_number", "point_group_symbol")
    assert "point" not in run_record._NOT_EXTRACTED


def test_symmetry_hint_takes_crystal_s_ranges():
    """CRYSTAL23 manual, Appendix A.3: 99 rod groups; A.4: 47 point groups."""
    from mace.core.structure import StructureError, SymmetryHint
    assert SymmetryHint(point_group=47).point_group == 47
    assert SymmetryHint(rod_group=99).rod_group == 99
    with pytest.raises(StructureError):
        SymmetryHint(point_group=48)
    with pytest.raises(StructureError):
        SymmetryHint(rod_group=100)


def test_the_qe_reader_finds_the_group_of_a_molecule():
    """Methane as the CRYSTAL23 manual writes it (C at the origin, H at (0.629, 0.629, 0.629) and its three
    images): T_d, CRYSTAL's point group 44. A molecule without symmetry is group 1; a periodic cell has no
    point group."""
    from mace.codes.qe import read
    h = 0.629
    labels = ["C", "H", "H", "H", "H"]
    pos = [[0, 0, 0], [h, h, h], [-h, -h, h], [h, -h, -h], [-h, h, -h]]
    assert read._point_group(labels, pos, (False, False, False)) == (44, "T_d")
    moved = [[x + 0.3, y - 0.1, z + 0.02 * i] for i, (x, y, z) in enumerate(pos)]
    assert read._point_group(labels, moved, (False, False, False)) == (1, "C_1")
    assert read._point_group(labels, pos, (True, True, True)) == (None, None)
    assert read._point_group(labels, pos, (True, False, False)) == (None, None)


def test_qe_names_the_keys_it_shares():
    from mace.codes.qe import capabilities
    assert {"point_group_number", "point_group_symbol"} <= capabilities.SHARED_PROPERTY_KEYS


def test_the_qe_store_path_writes_the_keys(tmp_path):
    """The 0D QE fixture is ethylene carbonate, whose ring is twisted about its twofold axis: C_2, CRYSTAL's
    point group 5 (the C=O bond on the axis). The relaxed QE geometry keeps the axis within the reader's
    1e-3 Å (the suite's CRYSTAL-relaxed EC: no operation at 1e-5 and 1e-4 Å, C_2 from 1e-3 Å,
    .planning PB-SYM.evidence/suite-probe.log), so 5 and "C_2" are stored; a periodic key is not."""
    pytest.importorskip("ase")
    import test_codes_qe_extract as q
    from mace.codes.qe import extract
    fid = "F26_ec_mt_vac20"
    out = q.stage(fid, tmp_path)
    q.sidecar(out, fid, periodicity=0)
    db, calc = q.new_db(tmp_path, fid)
    extract.store(db, out, calc_id=calc)
    got = q.rows(tmp_path / "materials.db", calc)
    assert got["point_group_number"]["property_value"] == 5
    assert q.stored_value(got["point_group_symbol"], "text") == "C_2"
    assert "layer_group_number" not in got and "space_group_number" not in got


# --- the mode count of a molecule's frequency run ----------------------------------------------------------
FREQ = DATA / "freq"
# Real CRYSTAL23 1.0.1 outputs (HF/STO-3G, ammonia at its optimized geometry, point group 29, INTENS):
#   ammonia29_central_image: NUMDERIV 2, the unique H listed as the image at 120 degrees. CRYSTAL prints 7 modes
#     at 0.0000 and 5 vibrations (E 2076.2593, A1 3833.1876, E 4108.2696): the A1 mode at 1411.6 is missing.
#   ammonia29_central_onxz: the same atoms with the unique H listed on the xz plane: 6 and 6, A1 1411.6226.
#   ammonia29_onesided_image: the first deck with CRYSTAL's default derivative: 6 and 6, A1 1403.8205.
#   co2_16_central: CO2 (linear) in point group 16: 5 at zero and 4 vibrations.
# A molecule of N atoms has 3N - 6 vibrations (3N - 5 when linear): 6 for ammonia, 4 for CO2.


@pytest.mark.parametrize("name, missing", [("ammonia29_central_image", 1), ("ammonia29_central_onxz", 0),
                                           ("ammonia29_onesided_image", 0), ("co2_16_central", 0)])
def test_the_extractor_counts_a_molecule_s_vibrations(tmp_path, name, missing):
    out = tmp_path / f"{name}.out"
    shutil.copy(FREQ / f"{name}.out.txt", out)
    p = _extract(out)
    atoms = 3 if name.startswith("co2") else 4
    assert p["num_vibrational_modes_total"] == 3 * atoms
    if not missing:
        assert "num_missing_vibrations" not in p and "missing_vibrations_note" not in p
        return
    assert p["num_missing_vibrations"] == 1
    assert p["missing_vibrations_note"] == (
        "7 modes at zero frequency and 5 vibrations for 4 atoms; a molecule has 6 and 6: 1 vibration is missing "
        "from CRYSTAL's list. Run the frequency deck again without symmetry (`low_dim_symmetry: NONE`) or with "
        "another STEPSIZE")


def test_the_run_analysis_shows_the_missing_vibration(tmp_path):
    from mace.gui import runinfo
    for name, want in (("ammonia29_central_image", 1), ("ammonia29_central_onxz", 0)):
        out = tmp_path / f"{name}.out"
        shutil.copy(FREQ / f"{name}.out.txt", out)
        rows = [r for r in runinfo.problems(out, {}, dim=0) if r["code"] == "modes_missing"]
        assert len(rows) == want
        if want:
            assert rows[0]["severity"] == "warning" and "1 vibration is missing from CRYSTAL's list" in rows[0]["message"]


def test_the_count_rule():
    """By hand: 4 atoms, 12 modes; 7 zeros leave 5 vibrations of 6. A list shorter than 3N (a fragment), a
    periodic system and a complete list are not flagged."""
    from mace.utils.imaginary_modes import missing_vibrations
    assert missing_vibrations([0.0] * 7 + [100.0] * 5, 4, True, False)["missing"] == 1
    assert missing_vibrations([0.0] * 6 + [100.0] * 6, 4, True, False) is None
    assert missing_vibrations([0.0] * 5 + [100.0] * 4, 3, True, True) is None
    assert missing_vibrations([0.0] * 6 + [100.0] * 3, 3, True, True)["missing"] == 1
    assert missing_vibrations([0.0] * 7 + [100.0] * 2, 4, True, False) is None        # 9 modes of 12: a fragment
    assert missing_vibrations([0.0] * 7 + [100.0] * 5, 4, False, False) is None
    assert PK.KEYS["num_missing_vibrations"].category == "frequency"


def test_no_real_frequency_output_of_the_corpus_gains_the_keys():
    """Every FREQ output of the read-only corpus (test/, where present) and the committed FREQ parents: a run
    whose mode list is complete stores neither key, so no stored row of an existing run changes."""
    from helpers import REPO_ROOT, require_corpus
    from mace.utils.property_extractor import CrystalPropertyExtractor
    corpus = require_corpus()
    x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
    seen = molecules = 0
    for path in sorted(corpus.rglob("*.out")):
        if "freq" not in str(path.relative_to(corpus)).lower() or path.stat().st_size > 40 * 1024 * 1024:
            continue
        text = path.read_text(errors="replace")
        if "MODES         EIGV" not in text:
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            p = x._extract_frequency_properties(text)
        seen += 1
        molecules += "MOLECULAR CALCULATION" in text
        assert "num_missing_vibrations" not in p and "missing_vibrations_note" not in p, path.name
    assert seen > 0


# --- the rod group of a chain: ``rod_group_number`` and ``rod_group_symbol`` (PB-SYM-c2) ---------------------
# Lines of real outputs, quoted: ``parents/ru_snx4.out.txt`` `` POLYMER GROUP N.  4                  :  P 21 1 1``;
# ``parents/c2_polyacetylene14_opt.out.txt`` `` POLYMER GROUP N. 14                  :  P 1 2/M 1``; the 99
# geometry-test runs ``crystal/rr_NN.txt``. The symbol stored is the row's as MACE writes it (A.3's symbol,
# the chain along x, with lower-case m, n, a, c where CRYSTAL prints capitals).
ROD_LINE = re.compile(r"^ POLYMER GROUP N\.\s*(\d+)\s*:\s*(\S.*?)\s*$", re.M)


@pytest.mark.parametrize("name, number, symbol", [("ru_snx4", 4, "P 21 1 1"), ("c2_polyacetylene14_opt", 14, "P 1 2/m 1")])
def test_the_extractor_stores_the_rod_group_crystal_printed(tmp_path, name, number, symbol):
    out = tmp_path / f"{name}.out"
    shutil.copy(DATA / "parents" / f"{name}.out.txt", out)
    printed = ROD_LINE.search(out.read_text())
    assert printed and int(printed.group(1)) == number
    p = _extract(out)
    assert p["rod_group_number"] == number and p["rod_group_symbol"] == symbol
    assert "point_group_number" not in p and "layer_group_number" not in p


def test_a_molecule_has_no_rod_group(tmp_path):
    out = tmp_path / "ru_methane44.out"
    shutil.copy(DATA / "parents" / "ru_methane44.out.txt", out)
    assert "rod_group_number" not in _extract(out)


@pytest.mark.parametrize("number", range(1, 100))
def test_the_rod_symbol_is_the_one_crystal_printed(number):
    """Every rod group's symbol against CRYSTAL23's line for it (crystal/rr_NN.txt), compared without case and
    spaces (A.3's misprinted row 78 "P 66" is printed "P 63" by CRYSTAL: c0's run log)."""
    from mace.codes.crystal.properties.extractor import rod_group_of
    text = (DATA / "crystal" / f"rr_{number:02d}.txt").read_text()
    printed = ROD_LINE.search(text)
    assert printed and int(printed.group(1)) == number
    got = rod_group_of(text)
    assert got == (number, lg.group_symbols("rod", number)[0])
    assert got[1].replace(" ", "").upper() == printed.group(2).replace(" ", "").upper()


def test_the_rod_keys_are_registered_and_shown():
    from mace.properties import display
    assert PK.KEYS["rod_group_number"].category == "crystallographic" and PK.KEYS["rod_group_number"].unit == "number"
    assert PK.KEYS["rod_group_symbol"].unit == "category"
    assert display.describe("rod_group_number")["label"] == "Rod group"
    assert display.describe("rod_group_symbol")["label"] == "Rod group symbol"
    assert display.describe("rod_group_number")["group"] == display.describe("layer_group_number")["group"]


def test_the_group_record_of_a_chain():
    """A chain's group record comes from the stored keys; no kind is left "not extracted"."""
    from mace.database import run_record
    assert run_record._GROUPS[1] == ("rod", "rod_group_number", "rod_group_symbol")
    assert run_record._NOT_EXTRACTED == {}


def test_the_qe_reader_finds_the_rod_group_of_a_chain():
    """The suite's polyacetylene (its CIF, a = 2.46 Å): rod group 14 at the reader's 1e-3 Å; a molecule and a
    3D cell have no rod group."""
    pytest.importorskip("ase", reason="the CIF is read with ase")
    from ase.io import read as ase_read
    from mace.codes.qe import read
    at = ase_read(Path(__file__).parent.parent / "examples" / "suite" / "4-polymer-1d" / "polyacetylene" / "structure"
                  / "polyacetylene.cif")
    labels, pos, cell = at.get_chemical_symbols(), at.positions.tolist(), at.cell.tolist()
    assert read._rod_group(labels, pos, cell, (True, False, False)) == (14, "P 1 2/m 1")
    assert read._rod_group(labels, pos, cell, (True, True, True)) == (None, None)
    assert read._rod_group(labels, pos, cell, (False, False, False)) == (None, None)


def test_qe_names_the_rod_keys_it_shares():
    from mace.codes.qe import capabilities
    assert {"rod_group_number", "rod_group_symbol"} <= capabilities.SHARED_PROPERTY_KEYS


# --- the mode count of a chain ---------------------------------------------------------------------------------
def test_a_chain_s_mode_list_has_four_zero_modes():
    """The suite's polyacetylene FREQ output (rod group 1, 4 atoms): 12 modes at Γ, 4 of them at 0.0000 (three
    translations and the turn about the chain's axis), so nothing is missing; a fifth zero would be a missing
    vibration."""
    import lzma
    from mace.utils.imaginary_modes import missing_vibrations_in
    path = (Path(__file__).parent.parent / "examples" / "suite" / "4-polymer-1d" / "polyacetylene" / "FREQ"
            / "polyacetylene_freq.out.xz")
    text = lzma.open(path, "rt").read()
    rest = [339.6797, 1066.2902, 1179.5550, 1201.5243, 1340.2972, 1569.7713, 2000.0, 3000.0]
    assert missing_vibrations_in(text, [0.0] * 4 + rest) is None
    short = missing_vibrations_in(text, [0.0] * 5 + rest[1:])
    assert short["missing"] == 1 and "a chain has 4 and 8" in short["message"]


# The four recorded runs of tests/data/lowdim_groups/freq_chains (CRYSTAL23, HF/STO-3G, NUMDERIV 2, the same cell):
# polyethylene in rod group 1 (B) prints 4 modes at 0.0000 and in rod group 30 (C) 3; the HF chain likewise in
# rod groups 1 and 21. A chain has 4 rigid-body modes at Γ: the group runs must raise the guard, the others not.
FREQ_CHAINS = DATA / "freq_chains"


@pytest.mark.parametrize("name, atoms", [("polyethylene", 6), ("hf_zigzag", 4)])
def test_the_guard_flags_a_chain_whose_turn_got_a_frequency(tmp_path, name, atoms):
    from mace.utils.imaginary_modes import MISSING_ZERO_MODES
    for k, flagged in (("B", False), ("C", True)):
        out = tmp_path / f"{name}_{k}.out"
        shutil.copy(FREQ_CHAINS / f"{name}_{k}_freq_nd2.out.txt", out)
        p = _extract(out)
        assert ("num_missing_vibrations" in p) is flagged, (name, k)
        if flagged:
            assert p["num_missing_vibrations"] == 1
            assert p["missing_vibrations_note"] == MISSING_ZERO_MODES.format(
                zero=3, atoms=atoms, rigid=4, kind="chain", turn=" and the turn about its axis", missing=1,
                verb="was given")


def test_the_run_analysis_shows_a_chain_s_missing_zero_mode(tmp_path):
    from mace.gui import runinfo
    out = tmp_path / "pe_C.out"
    shutil.copy(FREQ_CHAINS / "polyethylene_C_freq_nd2.out.txt", out)
    rows = [r for r in runinfo.problems(out, {}) if r["code"] == "modes_missing"]
    assert len(rows) == 1 and rows[0]["severity"] == "warning"
    assert rows[0]["message"].startswith("3 modes at zero frequency for 6 atoms; a chain has 4")
    out = tmp_path / "pe_B.out"
    shutil.copy(FREQ_CHAINS / "polyethylene_B_freq_nd2.out.txt", out)
    assert not [r for r in runinfo.problems(out, {}) if r["code"] == "modes_missing"]


def test_a_linear_chain_has_three_rigid_body_modes():
    """Every atom on the axis (a carbyne-like chain of 2 atoms per cell): the three translations only, the turn
    about the axis moves no atom; 6 modes at Γ."""
    from mace.utils.imaginary_modes import missing_vibrations
    vib = [1200.0, 2100.0, 2200.0]
    assert missing_vibrations([0.0] * 3 + vib, 2, False, True, chain=True) is None
    assert missing_vibrations([0.0] * 4 + vib[1:], 2, False, True, chain=True)["missing"] == 1
    short = missing_vibrations([0.0] * 2 + [300.0] + vib, 2, False, True, chain=True)
    assert short["missing"] == 1 and "a linear chain has 3 (three translations)" in short["message"]
