"""Tests for ``mace/core/identity.py`` (CORE contract §0 C3/C5, §10.3, §14 import order)."""
import dataclasses
import subprocess
import sys
from types import MappingProxyType
from typing import Tuple

import pytest

from helpers import REPO_ROOT, minimal_env
from mace.core import identity
from mace.core.identity import (approx_equal, canonical_json, freeze, material_id_from_file,
                                short_hash, structure_fingerprint)


# --- canonical_json -------------------------------------------------------------------------------

def test_canonical_json_is_byte_stable_across_key_order():
    a = {"b": 1, "a": {"y": [1, 2], "x": "é"}, "c": None}
    b = {"c": None, "a": {"x": "é", "y": [1, 2]}, "b": 1}
    assert canonical_json(a) == canonical_json(b) == '{"a":{"x":"é","y":[1,2]},"b":1,"c":null}'


def test_canonical_json_writes_str_subclasses_by_their_content():
    import enum
    from mace.core.run import Outcome

    class Loud(str):
        def __str__(self):
            return "LOUD"

    class Level(enum.IntEnum):
        HIGH = 3

    assert canonical_json({"o": Outcome.COMPLETED}) == '{"o":"completed"}'
    assert canonical_json(Loud("x")) == '"x"'
    assert canonical_json({"l": Level.HIGH}) == '{"l":3}'
    assert canonical_json([Outcome.FAILED]) == canonical_json(["failed"])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_canonical_json_rejects_nan_and_inf(bad):
    with pytest.raises(ValueError):
        canonical_json({"x": [1.0, bad]})


def test_canonical_json_converts_mappingproxy_and_tuples():
    obj = MappingProxyType({"t": (1, (2.5, "s")), "m": MappingProxyType({"k": True})})
    assert canonical_json(obj) == '{"m":{"k":true},"t":[1,[2.5,"s"]]}'


def test_canonical_json_rejects_numpy_int_with_key_path():
    np = pytest.importorskip("numpy")
    with pytest.raises(TypeError) as err:
        canonical_json({"outer": {"vals": [1, np.int64(3)]}})
    assert "$.outer.vals[1]" in str(err.value)


def test_canonical_json_rejects_other_objects_and_non_string_keys():
    with pytest.raises(TypeError, match=r"\$\.s"):
        canonical_json({"s": {1, 2}})
    with pytest.raises(TypeError):
        canonical_json({1: "x"})


class _Np2Float(float):
    def __repr__(self):
        return "np.float64(%s)" % float.__repr__(self)


def test_canonical_json_writes_float_subclass_as_plain_float():
    assert repr(_Np2Float(1.5)) == "np.float64(1.5)"
    assert canonical_json({"x": _Np2Float(1.5)}) == '{"x":1.5}'
    assert canonical_json([_Np2Float(0.1)]) == "[0.1]"


def test_canonical_json_floats_round_trip():
    import json
    for x in (0.1, 1e-300, 123456789.123456789, -2.5e-12):
        assert json.loads(canonical_json(x)) == x


# --- freeze -----------------------------------------------------------------------------------------

def test_freeze_recurses_and_frozen_mapping_is_unhashable():
    f = freeze({"a": [1, {"b": [2, 3]}], "c": (4, [5])})
    assert isinstance(f, MappingProxyType)
    assert f["a"] == (1, MappingProxyType({"b": (2, 3)}))
    assert isinstance(f["a"][1], MappingProxyType)
    assert f["a"][1]["b"] == (2, 3)
    assert f["c"] == (4, (5,))
    with pytest.raises(TypeError):
        f["new"] = 1
    with pytest.raises(TypeError):
        hash(f)
    assert freeze(f) == f
    assert freeze(3) == 3 and freeze("x") == "x" and freeze(None) is None


# --- short_hash -------------------------------------------------------------------------------------

def test_short_hash_bounds():
    full = __import__("hashlib").sha256("abc".encode("utf-8")).hexdigest()
    assert short_hash("abc") == full[:6]
    assert short_hash("abc", 4) == full[:4]
    assert short_hash("abc", 16) == full[:16]
    for n in (3, 17, 0, -1, 6.0, True):
        with pytest.raises(ValueError):
            short_hash("abc", n)


# --- approx_equal -----------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class _Inner:
    x: float
    tags: Tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class _Outer:
    inner: _Inner
    rows: Tuple[Tuple[float, float], ...]
    meta: object = None
    flag: bool = False


def test_approx_equal_on_nested_records():
    a = _Outer(_Inner(1.0, ("a",)), ((0.0, 1.0), (2.0, 3.0)), MappingProxyType({"k": 0.5}))
    b = _Outer(_Inner(1.0 + 5e-11, ("a",)), ((0.0, 1.0 - 5e-11), (2.0, 3.0)), MappingProxyType({"k": 0.5}))
    assert a != b
    assert approx_equal(a, b, tol=1e-10)
    assert not approx_equal(a, b, tol=1e-12)
    assert not approx_equal(a, dataclasses.replace(b, inner=_Inner(1.0, ("b",))), tol=1e-10)
    assert not approx_equal(a, dataclasses.replace(b, flag=True), tol=1e-10)
    assert not approx_equal(a, dataclasses.replace(b, meta=MappingProxyType({"j": 0.5})), tol=1e-10)
    assert not approx_equal((1.0, 2.0), [1.0, 2.0], tol=1.0)
    assert not approx_equal((1.0,), (1.0, 2.0), tol=1.0)
    assert not approx_equal(True, 1, tol=1.0)
    assert approx_equal(1, 1.0 + 1e-12, tol=1e-10)
    assert approx_equal(None, None, tol=0.0)
    assert not approx_equal(float("nan"), float("nan"), tol=1.0)
    assert approx_equal(float("inf"), float("inf"), tol=1.0)


# --- structure_fingerprint --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class _S:
    numbers: tuple
    positions: tuple
    lattice: tuple
    charge: int = 0
    provenance: tuple = ()


def test_structure_fingerprint_is_duck_typed_and_exact():
    s = _S((6, 8), ((0.0, 0.0, 0.0), (1.1, 0.0, 0.0)), (None, None, None))
    fp = structure_fingerprint(s)
    assert len(fp) == 64 and int(fp, 16) >= 0
    assert structure_fingerprint(dataclasses.replace(s, provenance=(("file", "x"),))) == fp
    moved = dataclasses.replace(s, positions=((0.0, 0.0, 0.0), (1.1 + 1e-9, 0.0, 0.0)))
    assert structure_fingerprint(moved) != fp
    assert structure_fingerprint(dataclasses.replace(s, charge=1)) != fp


# --- material_id_from_file --------------------------------------------------------------------------

def _suite_output_names():
    names = sorted({p.name for p in (REPO_ROOT / "examples" / "suite").rglob("*.out*")})
    return names


def test_material_id_from_file_equals_database_rule_for_suite_names():
    from mace.database.materials import create_material_id_from_file
    names = _suite_output_names()
    assert len(names) >= 50
    extra = ["diamond_opt.out", "test1_opt_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_PBE-D3_POB-TZVP-REV2.d12",
             "dir/sub/hBN_band.out"]
    for name in names + extra:
        assert material_id_from_file(name) == create_material_id_from_file(name), name


def test_identity_does_not_import_database_at_import_time():
    code = ("import sys, mace.core.identity; "
            "bad = [m for m in sys.modules if m.startswith('mace.database')]; "
            "assert not bad, bad")
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True,
                          text=True, env=minimal_env(PYTHONPATH=str(REPO_ROOT)), timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_import_order_material_id_then_pandas():
    """CORE §14 (P2-X1 m5): the mace.database import inside material_id_from_file, then pandas."""
    pytest.importorskip("pandas")
    code = ("import mace.core.identity as i; i.material_id_from_file('diamond_opt.out'); "
            "import pandas")
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True,
                          text=True, env=minimal_env(PYTHONPATH=str(REPO_ROOT)), timeout=300)
    assert "ArrowKeyError" not in proc.stderr, proc.stderr[-2000:]
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_module_is_stdlib_only():
    import ast
    tree = ast.parse((REPO_ROOT / "mace" / "core" / "identity.py").read_text(encoding="utf-8"))
    tops = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            tops.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            tops.add((node.module or "").split(".")[0])
    assert tops <= set(sys.stdlib_module_names), tops
    assert set(identity.__all__) <= set(dir(identity))
