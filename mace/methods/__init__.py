"""Read-only views of MACE's method tables as ``MethodDescriptor`` (CORE contract 8; SPEC 5.7).

Nothing in a source table moves or changes. Each source is read on first use and cached: the functional
tables of ``Crystal_d12/d12_constants.py``, the pinned in-process semiempirical and force-field names
(checked against ``mace.calculators.registry`` by ``tests/test_core_methods.py``), and
``mace/preopt/mlip_registry.json``. Module-level imports are stdlib and ``mace.core`` only; the sibling
modules are imported inside the functions, so each module imports alone.
"""
from typing import Optional, Tuple

from mace.core.methods import MethodDescriptor

__all__ = ["canonical_name", "method_class", "descriptor", "descriptors", "composite_base", "backend_methods",
           "default_method_id", "descriptor_for_calcspec", "calculation_from_calcspec"]

_CLASS_MODULES = (("dft", "dft"), ("semiempirical", "semiempirical"), ("forcefield", "forcefields"),
                  ("mlip", "mlip"))


def _module(name: str):
    import importlib
    return importlib.import_module("mace.methods." + name)


def _lookups():
    return [_module(m) for _, m in _CLASS_MODULES]


def descriptor(name) -> Optional[MethodDescriptor]:
    """The descriptor of ``name`` (case-insensitive; ``-D3`` names too), or ``None`` (a bad name never raises; a fault in a table does)."""
    for mod in _lookups():
        d = mod.descriptor(name)
        if d is not None:
            return d
    return None


def canonical_name(name) -> Optional[str]:
    """The table's own spelling of ``name`` (a valid ``-D3`` suffix kept), or ``None``."""
    d = descriptor(name)
    if d is None:
        return None
    if (isinstance(name, str) and name.strip().upper().endswith("-D3") and d.dispersion
            and not d.name.upper().endswith("-D3")):           # wB97X-D3 is its own name (dft.NAMED_D3)
        return d.name + "-D3"
    return d.name


def method_class(name) -> Optional[str]:
    d = descriptor(name)
    return None if d is None else d.method_class


def descriptors(method_class: Optional[str] = None) -> Tuple[MethodDescriptor, ...]:
    """Every descriptor (dft and hf, semiempirical, force field, mlip), or those of one class."""
    out = []
    for mod in _lookups():
        out.extend(mod.descriptors())
    return tuple(d for d in out if method_class is None or d.method_class == method_class)


def composite_base(name) -> Optional[str]:
    """The base functional of a 3c composite (``HSESOL3C`` -> ``HSEsol``), else ``None``."""
    return _module("dft").base_functional(name)


def backend_methods(backend: str) -> Tuple[Tuple[str, str, bool], ...]:
    """The pinned ``((method id, descriptor name, default), ...)`` of an in-process backend, in the order of the
    backend's own ``methods()``; ``()`` for an unknown backend and for ``mlip`` (read from the registry)."""
    se = _module("semiempirical").BACKEND_METHODS.get(backend, ())
    ff = _module("forcefields").BACKEND_METHODS.get(backend, ())
    return tuple(se) + tuple(ff)


def default_method_id(backend: str) -> Optional[str]:
    """The backend's default method id (``mlip``: the registry's calc-scope default)."""
    if backend == "mlip":
        return _module("mlip").default_id()
    return next((mid for mid, _, default in backend_methods(backend) if default), None)


def descriptor_for_calcspec(spec) -> MethodDescriptor:
    """The descriptor of a ``CalcSpec``'s (backend, method). The backend is resolved by
    ``mace.calculators.registry.resolve``; a method of ``None`` is the backend's default. ``ValueError``
    (``"CS2: ..."``) for an unknown backend or method."""
    from mace.calculators import registry
    backend, method = registry.resolve(spec.backend, spec.method)
    method = method or default_method_id(backend)
    if backend == "mlip":
        d = _module("mlip").descriptor(method)
        if d is None:
            raise ValueError("CS2: no MLIP model %r" % method)
        return d
    for mid, name, _ in backend_methods(backend):
        if mid == method:
            d = descriptor(name)
            if d is None:
                raise ValueError("CS2: the pinned name %r of %s is in no method table" % (name, backend))
            return d
    raise ValueError("CS2: no method %r for backend %r" % (method, backend))


def calculation_from_calcspec(spec, *, code: str):
    """``core.calculation.from_calcspec`` with the method taken from the spec; ``code`` stays the caller's."""
    from mace.core import calculation
    return calculation.from_calcspec(spec, method=descriptor_for_calcspec(spec), code=code)
