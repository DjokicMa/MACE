"""An MD run's E_total drift uses the rows the means use, with a note under a thermostat (U-392, EXT2-11).

The drift was the last thermo row's total energy minus the first, per atom, over every row (the suite's SOD NVT:
0.0317 eV/atom), including the equilibration rows MSER discards for the means. It is now over the kept rows (from
row md_equilibration_discarded_count on), and under a thermostat md_etotal_drift_ev_per_atom_note says that this
measures warm-up, not conservation. Independent source: the log's etotal column, read here.
"""
import json
import lzma
import shutil
import sqlite3

import pytest

from test_value_parity_routes import REPO_ROOT, cli

MD = REPO_ROOT / "examples" / "suite" / "lammps" / "1-porous" / "SOD" / "MD"
NOTE = "with a thermostat this measures warm-up, not conservation"
KEY = "md_etotal_drift_ev_per_atom"


def _copy(dst):
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(MD.iterdir()):
        if p.name.endswith(".xz"):
            (dst / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        elif p.is_file():
            shutil.copyfile(p, dst / p.name)
    return dst


def _etotal(folder):
    """The etotal column of the log's first thermo block (the MD run), read here."""
    lines = next(folder.glob("*.log")).read_text().splitlines()
    head = next(i for i, l in enumerate(lines) if l.split()[:6] == ["step", "time", "temp", "pe", "ke", "etotal"])
    rows = []
    for l in lines[head + 1:]:
        w = l.split()
        if not w or not w[0].isdigit():
            break
        rows.append(float(w[5]))
    return rows


def _stored(tmp_path, folder):
    cli(tmp_path, "analyze", "--extract-properties", folder, "--db-path", tmp_path / "m.db")
    with sqlite3.connect(str(tmp_path / "m.db")) as conn:
        return {n: (v if v is not None else t) for n, v, t in conn.execute(
            "SELECT property_name, property_value, property_value_text FROM properties")}


def test_the_drift_is_over_the_kept_rows_with_the_note(tmp_path):
    folder = _copy(tmp_path / "s" / "MD")
    side = json.loads(next(folder.glob("*.mace.json")).read_text())
    atoms = side["lammps"]["multiplicity"] * side["lammps"]["n_input_atoms"]
    e = _etotal(folder)
    got = _stored(tmp_path, folder)
    start = int(got["md_equilibration_discarded_count"])
    assert (atoms, len(e), start) == (288, 101, 16)
    assert (e[-1] - e[0]) / atoms == pytest.approx(0.03171161806755054, rel=1e-9)       # every row, as before
    assert got[KEY] == pytest.approx((e[-1] - e[start]) / atoms, rel=1e-9)
    assert got[KEY + "_note"] == NOTE


def test_no_note_without_a_thermostat(tmp_path):
    folder = _copy(tmp_path / "s" / "MD")
    sp = next(folder.glob("*.mace.json"))
    side = json.loads(sp.read_text())
    side["run"]["md"]["thermostat"] = None
    sp.write_text(json.dumps(side))
    got = _stored(tmp_path, folder)
    assert KEY in got and KEY + "_note" not in got


def test_the_label_says_which_rows():
    from mace.properties import display
    assert display.describe(KEY)["label"] == "E<sub>tot</sub> drift per atom (after equilibration)"
