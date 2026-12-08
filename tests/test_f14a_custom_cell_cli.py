"""FR-D-1: Custom with a searched cell (``--magnetic-cell 2x`` or ``4x``) on ``mace convert``, ``mace_cli`` as a
subprocess, CRYSTAL and Quantum ESPRESSO.

A custom pattern is set on this cell or a supercell (MAG-SPEC §4.1's table, "Search in"), so the command refuses in
one line on stderr with exit status 2 and writes nothing, instead of ending in a traceback; Custom on this cell
still writes its deck.
"""
import pytest

from mace.magnetic.cli import CUSTOM_CELL
from test_cli_code_qe import child_env, mace
from test_mag_b_study import NIO_CIF
from test_mag_c_convert_cli import _work, convert, err, options, tree  # noqa: F401

pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")

CUSTOM = ("--magnetic-order", "custom")


@pytest.mark.parametrize("cell, moment", [("2x", ()), ("4x", ()), ("2x", ("--magnetic-moment", "Ni=2"))],
                         ids=["2x", "4x", "2x-moment"])
def test_crystal_refuses_custom_on_a_searched_cell_in_one_line(tmp_path, options, cell, moment):  # noqa: F811
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, *CUSTOM, "--magnetic-cell", cell, *moment)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert "Traceback" not in p.stderr and "ValueError" not in p.stderr
    assert err(p) == "mace convert: " + CUSTOM_CELL.format(n=cell[:-1])
    assert tree(w) == ["NiO.cif", "cif2d12_options.json"]


def test_crystal_refuses_a_searched_cell_saved_in_the_options_file(tmp_path, options):  # noqa: F811
    w = _work(tmp_path, options, magnetic_cell="2x")
    p = convert(tmp_path, w, *CUSTOM)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert err(p) == "mace convert: " + CUSTOM_CELL.format(n="2")


def test_crystal_writes_custom_on_this_cell(tmp_path, options):  # noqa: F811
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, *CUSTOM, "--magnetic-cell", "this", "--magnetic-moment", "1=2,2=2,3=-2,4=-2")
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-2000:])
    assert list((w / "NiO" / "CUSTOM").glob("*.d12"))


@pytest.mark.parametrize("cell", ["2x", "4x"])
def test_quantum_espresso_refuses_custom_on_a_searched_cell_in_one_line(tmp_path, cell):
    w = tmp_path / "qe"
    w.mkdir()
    (w / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "NiO.cif", *CUSTOM,
             "--magnetic-cell", cell, cwd=w)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert "Traceback" not in p.stderr and "ValueError" not in p.stderr
    # the route prints its refusals as `mace.codes.cli._Refused` does: the sentence alone on one line
    assert err(p) == CUSTOM_CELL.format(n=cell[:-1])
    assert tree(w) == ["NiO.cif"]
