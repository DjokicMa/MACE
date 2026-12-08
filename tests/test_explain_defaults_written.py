"""``mace convert --explain-defaults`` says what the input written with the same answers holds (F456-60, CRT m1, the
REV-P456 widening; FIX-P456g3).

Through ``mace_cli``: the same answers once with ``--explain-defaults`` and once with ``--batch``; the written pw.x
input is the independent source (its own text, read line by line here). A line may not say "- (none)" for a setting
whose pw.x keyword the input sets, and the settings MACE's writer decides (a 0D or 2D cell's treatment, the cutoff from
the family's hint, a hybrid's atoms-only relaxation) are named with that value and its reason.
"""
import re
import shutil

import pytest

from mace.codes import schema
from mace.codes.qe import write as qwrite
from mace.core.selection import PartialSelection

from test_cli_code_qe import DIAMOND_CIF, EC_CIF, HBN_CIF, child_env, mace


def _ase():
    pytest.importorskip("ase", reason="mace convert reads structures with ASE")


def _both(tmp_path, cif, kind):
    """(the --explain-defaults lines, {keyword: text} of the written .pwi's namelists)."""
    work = tmp_path / ("w-" + kind)
    work.mkdir()
    shutil.copy(cif, work / cif.name)
    env = child_env(tmp_path)
    args = ("convert", "--code", "qe", "--batch", "--calc-type", kind)
    ex = mace(env, *args, "--explain-defaults", cif.name, cwd=work)
    assert ex.returncode == 0, ex.stdout[-2000:] + ex.stderr[-2000:]
    assert sorted(p.name for p in work.iterdir()) == [cif.name], "--explain-defaults writes nothing"
    wr = mace(env, *args, cif.name, cwd=work)
    assert wr.returncode == 0, wr.stderr[-2000:]
    (pwi,) = work.glob("*.pwi")
    keys = {}
    for line in pwi.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s+([a-z_0-9()]+)\s*=\s*(.+?),?\s*$", line)
        if m:
            keys.setdefault(m.group(1), m.group(2))
    return ex.stdout.splitlines(), keys


def _line(lines, label):
    (hit,) = [ln for ln in lines if ln.startswith("  %s: " % label)]
    return hit


def _none_rows_the_input_sets(lines, keys, kind, dim):
    backend = schema._backend("qe")
    sel = PartialSelection(code="qe", calc_type=kind, dimensionality=dim, extra={"method_class": "dft"})
    bad = []
    for spec in schema.specs_for(sel):
        native = schema._native_key(backend, spec, kind, "qe")
        hit = [ln for ln in lines if ln.startswith("  %s: " % schema._text(spec, "qe"))]
        if native and hit and hit[0].endswith(": - (none)") and native.lower() in keys:
            bad.append("%s (%s = %s)" % (hit[0].strip(), native, keys[native.lower()]))
    return bad


def test_a_molecule_s_isolated_treatment_and_every_written_keyword(tmp_path):
    """EC (0D) SP: the input has assume_isolated = 'martyna-tuckerman' (the dimensionality's default, QE.md D7)."""
    _ase()
    lines, keys = _both(tmp_path, EC_CIF, "SP")
    assert keys["assume_isolated"] == "'martyna-tuckerman'"
    shown = _line(lines, "Isolated-system treatment")
    assert "martyna-tuckerman" in shown.lower() and "(MACE's default; %s)" % qwrite.NOTE_DIMENSION_DEFAULT in shown, shown
    assert _line(lines, "Wavefunction cutoff").startswith("  Wavefunction cutoff: %s Ry (MACE's default;" % keys["ecutwfc"])
    assert _none_rows_the_input_sets(lines, keys, "SP", 0) == []


def test_a_slab_s_treatment(tmp_path):
    """hBN (2D) SP: assume_isolated = '2d' in the input; the line names it with its origin."""
    _ase()
    lines, keys = _both(tmp_path, HBN_CIF, "SP")
    assert keys["assume_isolated"].lower() == "'2d'"
    shown = _line(lines, "Isolated-system treatment")
    assert "2d" in shown.lower() and "(MACE's default; %s)" % qwrite.NOTE_DIMENSION_DEFAULT in shown, shown
    assert _none_rows_the_input_sets(lines, keys, "SP", 2) == []


def test_a_hybrid_relaxation_says_atoms_only(tmp_path):
    """diamond OPT at MACE's default HSE06-D3: the input is calculation = 'relax' (atoms only, the hybrid policy), so
    the block may not say "Relax the cell: Yes" nor give a cell freedom the input does not have."""
    _ase()
    lines, keys = _both(tmp_path, DIAMOND_CIF, "OPT")
    assert keys["calculation"] == "'relax'" and "cell_dofree" not in keys
    assert _line(lines, "Relax the cell") == "  Relax the cell: No (MACE's default; %s)" % qwrite.NOTE_HYBRID_ATOMS_ONLY
    assert _line(lines, "Cell freedom").endswith(": - (not written for these settings)")
    assert _none_rows_the_input_sets(lines, keys, "OPT", 3) == []
