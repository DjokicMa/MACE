"""mace/core/units.py (CORE §6): the internal units, the exact unit definitions on top of mace/constants.py
and the series-key suffix table. mace/constants.py stays the single source of every CODATA value (U1)."""
import ast
import math

import pytest

from conftest import REPO_ROOT

import mace.constants as constants
from mace.core import units

UNITS_PY = REPO_ROOT / "mace" / "core" / "units.py"


def test_rydberg_is_half_a_hartree():
    assert units.RY_TO_EV * 2 == units.HARTREE_TO_EV


def test_kj_mol_inverse():
    assert abs(units.KJ_MOL_TO_EV * units.EV_TO_KJ_MOL - 1) <= 1e-15


def test_exact_definitions():
    assert units.BAR_TO_GPA == 1e-4
    assert units.KBAR_TO_GPA == 0.1
    assert units.NM_TO_ANGSTROM == 10.0
    assert units.PS_TO_FS == 1000.0


def test_bar_to_gpa_divides_by_the_exact_1e4():
    # one atmosphere: x / 1e4 is correctly rounded, x * 1e-4 is not (CORE §6, P2-X1 B2)
    assert units.bar_to_gpa(1.01325) == 1.01325e-4
    for x in (0.0, 1.0, -3.5, 1.01325, 250.0, 1e5, 12345.678, 1e-3, 7.0e8):
        assert math.isclose(units.bar_to_gpa(x), x * units.BAR_TO_GPA, rel_tol=1e-15, abs_tol=0.0), x
    assert type(units.bar_to_gpa(1)) is float


def test_reexports_are_the_constants_module_values():
    # single source: the names are the same objects, not copies
    assert units.HARTREE_TO_EV is constants.HARTREE_TO_EV
    assert units.BOHR_TO_ANGSTROM is constants.BOHR_TO_ANGSTROM
    assert units.EV_TO_KJ_MOL is constants.EV_TO_KJ_MOL
    assert units.ELEMENTARY_CHARGE_C is constants.ELEMENTARY_CHARGE_C


def test_internal_units():
    assert units.INTERNAL_UNITS == {"length": "Å", "energy": "eV", "force": "eV/Å", "pressure": "GPa",
                                    "magnetic_moment": "μB", "timestep": "fs", "time": "ps",
                                    "temperature": "K"}


def test_series_unit_examples():
    assert units.series_unit("pressure_gpa") == "GPa"
    assert units.series_unit("force_ev_per_a") == "eV/Å"
    assert units.series_unit("energy_ev") == "eV"
    assert units.series_unit("volume_a3") == "Å³"
    with pytest.raises(ValueError):
        units.series_unit("energy")
    with pytest.raises(ValueError):
        units.series_unit("")


def test_series_unit_every_suffix():
    assert units.SERIES_UNITS  # never empty
    for suffix, unit in units.SERIES_UNITS.items():
        assert suffix.startswith("_"), suffix
        assert units.series_unit("x" + suffix) == unit, suffix


def test_series_unit_longest_suffix_wins(monkeypatch):
    # no two real suffixes nest, so a table holding "_a" and "_ev_per_a" exercises the rule (CRT-W4a C3)
    monkeypatch.setattr(units, "SERIES_UNITS", {"_a": "Å", "_ev_per_a": "eV/Å", "_ev": "eV"})
    assert units.series_unit("force_ev_per_a") == "eV/Å"
    assert units.series_unit("length_a") == "Å"
    assert units.series_unit("energy_ev") == "eV"


def _significant_digits(value):
    mantissa = repr(abs(value)).lower().split("e")[0].replace(".", "")
    return len(mantissa.strip("0")) or 1


def test_no_codata_literal_in_units_py():
    """U1: only exact unit definitions; every CODATA value comes from mace/constants.py."""
    assert _significant_digits(27.211386245988) == 14 and _significant_digits(1000.0) == 1
    tree = ast.parse(UNITS_PY.read_text(encoding="utf-8"))
    long_ = [(n.lineno, n.value) for n in ast.walk(tree)
             if isinstance(n, ast.Constant) and type(n.value) is float and _significant_digits(n.value) > 6]
    assert not long_, long_


def test_units_py_imports_only_mace_constants_and_stdlib():
    tree = ast.parse(UNITS_PY.read_text(encoding="utf-8"))
    mods = set()
    for n in tree.body:
        if isinstance(n, ast.Import):
            mods.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            mods.add(n.module)
    assert mods <= {"mace.constants", "__future__", "typing"}, mods
