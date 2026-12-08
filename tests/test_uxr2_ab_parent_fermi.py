"""A properties run whose header prints E_F to three digits takes its parent SCF's value (U-372, EXT-12).

The suite's hBN CHARGE+POTENTIAL header prints "N. OF SCF CYCLES 7  FERMI ENERGY -0.240E+00" and the wavefunction's
"TOTAL ENERGY -7.9410403022667E+01"; its SP beside it (same title, ``TOTAL ENERGY + DISP + GCP (AU)
-7.9410403022667E+01``) prints the valence-band top "EIG -2.3963315E-01 AU". The work function is the vacuum level
minus E_F: 6.5311 eV with the rounded value, 6.5212 eV with the SP's. Independent source: the two outputs' own lines,
read here. Without the SP beside it, or with an SP of another wavefunction, the header's value stays; a BAND run keeps
its five-digit "ENERGY RANGE ... EFERMI" value.
"""
import lzma
import re
import sqlite3

import pytest

from test_value_parity_routes import REPO_ROOT, cli

HARTREE_EV = 27.211386245988
HBN = REPO_ROOT / "examples" / "suite" / "3-slab-2d" / "hBN"


def _unpack(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.name.endswith(".xz"):
            (dst / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        elif p.is_file():
            (dst / p.name).write_bytes(p.read_bytes())
    return dst


def _material(tmp_path, *kinds):
    root = tmp_path / "hBN"
    for k in kinds:
        _unpack(HBN / k, root / k)
    return root


def _stored(db, out_name):
    with sqlite3.connect(str(db)) as conn:
        return dict(conn.execute(
            "SELECT p.property_name, p.property_value FROM properties p JOIN calculations c ON c.calc_id = p.calc_id "
            "WHERE c.output_file LIKE ? AND p.property_value IS NOT NULL", ("%" + out_name,)).fetchall())


def _sp_vbm(root):
    text = (root / "SP" / "hBN_sp.out").read_text()
    tops = re.findall(r"TOP OF VALENCE BANDS -\s+BAND\s+\d+; K\s+\d+; EIG\s+(\S+) AU", text)
    return max(float(x) for x in tops[-2:])            # the last SCF cycle's edge block (two k points)


def test_hbn_work_function_takes_the_sp_fermi_energy(tmp_path):
    root = _material(tmp_path, "SP", "CHARGE+POTENTIAL")
    assert _sp_vbm(root) == -0.23963315
    cli(tmp_path, "analyze", "--extract-properties", root, "--db-path", tmp_path / "m.db")
    p = _stored(tmp_path / "m.db", "hBN_charge+potential.out")
    assert p["fermi_energy_au"] == pytest.approx(-0.23963315, abs=1e-12)
    assert p["work_function_top_ev"] == pytest.approx(6.521156706876851, abs=1e-9)
    assert round(p["work_function_top_ev"], 4) == 6.5212


def test_without_the_sp_the_header_stays(tmp_path):
    root = _material(tmp_path, "CHARGE+POTENTIAL")
    cli(tmp_path, "analyze", "--extract-properties", root, "--db-path", tmp_path / "m.db")
    p = _stored(tmp_path / "m.db", "hBN_charge+potential.out")
    assert p["fermi_energy_au"] == -0.24
    assert round(p["work_function_top_ev"], 4) == 6.5311


def test_the_reader_names_where_e_f_came_from(tmp_path):
    root = _material(tmp_path, "SP", "CHARGE+POTENTIAL", "BAND")
    from mace.utils import fermi_level
    fl = fermi_level.output_fermi(root / "CHARGE+POTENTIAL" / "hBN_charge+potential.out")
    assert (fl.value_au, fl.file_au, fl.derived, fl.note) == (-0.23963315, -0.24, True, "E_F from the parent SCF")
    band = fermi_level.output_fermi(root / "BAND" / "hBN_band.out")
    assert (band.value_au, band.derived) == (-0.23963, False)          # ENERGY RANGE (A.U.) ... EFERMI -0.23963


def test_an_sp_of_another_wavefunction_is_not_taken(tmp_path):
    root = _material(tmp_path, "SP", "CHARGE+POTENTIAL")
    sp = root / "SP" / "hBN_sp.out"
    text = sp.read_text()
    old = "TOTAL ENERGY + DISP + GCP (AU) -7.9410403022667E+01"
    assert old in text
    sp.write_text(text.replace(old, "TOTAL ENERGY + DISP + GCP (AU) -7.9410403099999E+01"))
    from mace.utils import fermi_level
    fl = fermi_level.output_fermi(root / "CHARGE+POTENTIAL" / "hBN_charge+potential.out")
    assert (fl.value_au, fl.derived) == (-0.24, False)


def _stored_text(db, out_name):
    with sqlite3.connect(str(db)) as conn:
        return dict(conn.execute(
            "SELECT p.property_name, p.property_value_text FROM properties p JOIN calculations c ON c.calc_id = p.calc_id "
            "WHERE c.output_file LIKE ? AND p.property_value_text IS NOT NULL", ("%" + out_name,)).fetchall())


def test_the_stored_row_says_e_f_came_from_the_parent_scf(tmp_path):
    root = _material(tmp_path, "SP", "CHARGE+POTENTIAL")
    cli(tmp_path, "analyze", "--extract-properties", root, "--db-path", tmp_path / "m.db")
    assert _stored_text(tmp_path / "m.db", "hBN_charge+potential.out")["fermi_energy_note"] == "E_F from the parent SCF"
    from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor
    out = root / "CHARGE+POTENTIAL" / "hBN_charge+potential.out"
    part = CrystalPropertyExtractor()._extract_charge_potential_properties(out.read_text(), out)
    assert part["charge_potential"]["fermi_energy_note"] == "E_F from the parent SCF"


def test_a_header_value_that_stays_stores_no_note(tmp_path):
    root = _material(tmp_path, "CHARGE+POTENTIAL")
    cli(tmp_path, "analyze", "--extract-properties", root, "--db-path", tmp_path / "m.db")
    assert "fermi_energy_note" not in _stored_text(tmp_path / "m.db", "hBN_charge+potential.out")
