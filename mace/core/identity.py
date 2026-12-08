"""Identity helpers for MACE core records (CORE contract §0 C3/C5, §10.3).

* ``canonical_json``: the one JSON form of a record (sorted keys, compact separators, no NaN/inf).
* ``freeze``: dict -> read-only mapping, list -> tuple, recursively (frozen records hold these).
* ``approx_equal``: record equality with a float tolerance (dataclass ``==`` stays exact).
* ``structure_fingerprint``: sha256 of a structure's numbers, positions, lattice and charge.
* ``short_hash``: the first hex digits of a sha256.
* ``material_id_from_file``: the material id rule of ``mace.database.materials``, imported lazily.

Stdlib only; nothing here imports ``mace.database`` (or any third-party module) at import time.
"""
import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

__all__ = ["canonical_json", "freeze", "approx_equal", "structure_fingerprint", "short_hash",
           "material_id_from_file"]


def _jsonable(obj: Any, path: str) -> Any:
    """Plain JSON value of ``obj`` (mappings -> dict, tuples -> lists); ``TypeError`` naming ``path``."""
    if obj is None or type(obj) is bool:
        return obj
    if isinstance(obj, str):
        # str.__str__ is the exact content; str() would call Enum.__str__ on a str-subclass enum.
        return str.__str__(obj)
    if isinstance(obj, float):
        # A float subclass (numpy.float64) is written as the builtin float, never through its repr.
        return float(obj)
    if isinstance(obj, int) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, Mapping):
        out = {}
        for key, value in obj.items():
            if not isinstance(key, str):
                raise TypeError("canonical_json: key %r at %s is not a string" % (key, path))
            out[str(key)] = _jsonable(value, "%s.%s" % (path, key))
        return out
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v, "%s[%d]" % (path, i)) for i, v in enumerate(obj)]
    raise TypeError("canonical_json: %s value at %s is not JSON"
                    % (type(obj).__module__ + "." + type(obj).__qualname__, path))


def canonical_json(obj: Any) -> str:
    """Canonical JSON text of ``obj`` (C5).

    Sorted keys, ``separators=(",", ":")``, ``ensure_ascii=False``, ``allow_nan=False``. Read-only
    mappings become objects and tuples become arrays; any other non-JSON value (a numpy integer, a
    set, an object) is a ``TypeError`` that names its key path. NaN and infinities are a
    ``ValueError``. Floats are written by the ``json`` encoder (shortest round-trip form).
    """
    return json.dumps(_jsonable(obj, "$"), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def freeze(obj: Any) -> Any:
    """Recursively read-only copy: mappings -> ``MappingProxyType``, lists and tuples -> tuples.

    A frozen mapping is unhashable, so a record that holds one is unhashable too (C3).
    """
    if isinstance(obj, Mapping):
        return MappingProxyType({k: freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(freeze(v) for v in obj)
    return obj


def _is_real(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def approx_equal(a: Any, b: Any, *, tol: float) -> bool:
    """True when ``a`` and ``b`` are equal except that floats may differ by at most ``tol``.

    Walks dataclasses (same type, field by field), mappings (same keys), lists and tuples (same
    type and length). Everything else, bools included, compares with ``==``.
    """
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        if type(a) is not type(b):
            return False
        return all(approx_equal(getattr(a, f.name), getattr(b, f.name), tol=tol)
                   for f in dataclasses.fields(a))
    if isinstance(a, Mapping):
        if not isinstance(b, Mapping) or set(a) != set(b):
            return False
        return all(approx_equal(a[k], b[k], tol=tol) for k in a)
    if isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            return False
        return all(approx_equal(x, y, tol=tol) for x, y in zip(a, b))
    if (isinstance(a, float) or isinstance(b, float)) and _is_real(a) and _is_real(b):
        if not (math.isfinite(a) and math.isfinite(b)):
            return a == b
        return abs(a - b) <= tol
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return a == b


def structure_fingerprint(s: Any) -> str:
    """sha256 hex of ``canonical_json({numbers, positions, lattice, charge})`` of a structure.

    Identity of the exact record (for ``BuildRecord.parent`` and trajectory provenance), not a test
    of physical equivalence. Duck-typed: any object with those four attributes.
    """
    payload = {"numbers": s.numbers, "positions": s.positions, "lattice": s.lattice,
               "charge": s.charge}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def short_hash(text: str, n: int = 6) -> str:
    """First ``n`` hex digits (4 <= n <= 16) of ``sha256(text.encode("utf-8"))``."""
    if type(n) is not int or not 4 <= n <= 16:
        raise ValueError("short_hash: n must be an integer from 4 to 16, got %r" % (n,))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def material_id_from_file(path: str) -> str:
    """Material id of an input or output file name.

    The rule stays in ``mace.database.materials.create_material_id_from_file``; it is imported here,
    inside the function, so importing ``mace.core`` never imports ``mace.database``.
    """
    from mace.database.materials import create_material_id_from_file
    return create_material_id_from_file(path)
