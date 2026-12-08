"""MLIP method descriptors: one per model of ``mace/preopt/mlip_registry.json``, every scope, academic ones too.

``name`` is the registry ``id``; ``reference`` is the model's ``training_data`` verbatim. ``mace.preopt.registry``
imports no numpy and is imported on first use. Module-level imports: stdlib and ``mace.core`` only.
"""
import functools
from typing import Optional, Tuple

from mace.core.methods import MethodDescriptor

SOURCE = "mlip_registry.json"


@functools.lru_cache(maxsize=None)
def descriptors() -> Tuple[MethodDescriptor, ...]:
    from mace.preopt import registry
    return tuple(MethodDescriptor("mlip", m["id"], reference=tuple(m["training_data"]), source=SOURCE)
                 for m in registry.load(scope=None, include_academic=True))


def descriptor(name) -> Optional[MethodDescriptor]:
    if isinstance(name, str):
        for d in descriptors():
            if d.name.lower() == name.strip().lower():
                return d
    return None


def default_id() -> str:
    """The default model of the calc scope (``mace calc``, the GUI's Calculators panel)."""
    from mace.preopt import registry
    return registry.default_id(scope="calc")
