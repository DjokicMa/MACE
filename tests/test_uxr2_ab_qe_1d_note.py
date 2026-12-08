"""A chain's Quantum ESPRESSO stress note names its cross-section (U-387, EXT-15).

A chain has vacuum in two directions; the 1D note reused the slab's sentence ("per the cell's z length, which
includes vacuum"). It now reads "1D stress: σ_xx only, per the cell's cross-section, which includes vacuum in both
other directions"; the slab's note is unchanged.
"""
import json
import lzma
import shutil
import sqlite3

from test_value_parity_routes import REPO_ROOT, cli

SUITE = REPO_ROOT / "examples" / "suite" / "qe"
NOTE_1D = "1D stress: σ_xx only, per the cell's cross-section, which includes vacuum in both other directions"
NOTE_2D = "2D stress: in-plane components only, per the cell's z length, which includes vacuum"


def _notes(tmp_path, rel):
    dst = tmp_path / "s" / rel
    dst.mkdir(parents=True)
    for p in sorted((SUITE / rel).iterdir()):
        if p.name.endswith(".xz"):
            (dst / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        elif p.is_file():
            shutil.copyfile(p, dst / p.name)
    cli(tmp_path, "analyze", "--extract-properties", tmp_path / "s", "--db-path", tmp_path / "m.db")
    with sqlite3.connect(str(tmp_path / "m.db")) as conn:
        (text,) = conn.execute("SELECT property_value_text FROM properties WHERE property_name = 'qe_notes'").fetchone()
    return json.loads(text)


def test_a_chain_names_its_cross_section(tmp_path):
    notes = _notes(tmp_path, "4-polymer-1d/polyacetylene/SP")
    assert NOTE_1D in notes
    assert not any("z length" in n for n in notes)


def test_a_slab_keeps_its_note(tmp_path):
    assert NOTE_2D in _notes(tmp_path, "3-slab-2d/hBN/SP")
