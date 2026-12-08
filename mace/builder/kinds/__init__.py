"""Discovery of the Builder kinds (BUILDER §2.4, BK23-BK24).

Every module of this package defines ``KINDS: Tuple[BuilderKind, ...]`` and may define
``SETUP: Mapping[str, str]`` (tool -> "module:function"). There is no shared catalog: kind order is
module order (sorted by name), then declaration order. Guarded (BK3).
"""
from __future__ import annotations

import importlib
import pkgutil
from typing import Dict, FrozenSet, Iterable, Optional, Sequence, Tuple

from ..base import BuilderKind, KindError

__all__ = ["discover", "check_unique", "SHARED_MCP_TOOLS"]

#: BK24's one exception: an existing MCP tool that the contract's BK12 row (§15.1) lists for more than one kind.
#: Only these kinds may name it; any other duplicate MCP tool name still raises.
SHARED_MCP_TOOLS: Dict[str, FrozenSet[str]] = {
    "structure_standardize": frozenset({"cell.standardize", "cell.symmetrize"}),   # kind="symmetrize" too
}


def check_unique(entries: Iterable[Tuple[BuilderKind, str]], setup: Iterable[Tuple[str, str]] = ()) -> None:
    """BK24: kind ids and aliases (one namespace), MCP tool names and setup tool names are unique;
    a duplicate names both modules (an MCP tool in ``SHARED_MCP_TOOLS`` may be named by its listed kinds).
    BK17: each kind's components pass the license table."""
    from .. import licenses
    seen: Dict[str, Dict[str, str]] = {"name": {}, "mcp": {}, "setup": {}}
    tool_kind: Dict[str, str] = {}

    def once(space: str, name: str, module: str, what: str) -> None:
        first = seen[space].get(name)
        if first is not None:
            raise KindError(f"BK24: {what} {name!r} is declared in {first} and in {module}")
        seen[space][name] = module

    for kind, module in entries:
        once("name", kind.id, module, "kind id")
        if kind.alias:
            once("name", kind.alias, module, "alias")
        if kind.mcp_tool:
            tool = kind.mcp_tool
            listed = SHARED_MCP_TOOLS.get(tool, frozenset())
            if not (tool in tool_kind and {tool_kind[tool], kind.id} <= listed):
                once("mcp", tool, module, "MCP tool")
            tool_kind.setdefault(tool, kind.id)
        licenses.check_kind(kind)
    for tool, module in setup:
        once("setup", tool, module, "setup tool")


def discover(path: Optional[Sequence[str]] = None, package: Optional[str] = None
             ) -> Tuple[Tuple[BuilderKind, ...], Dict[str, str], Dict[str, str]]:
    """``(kinds, setup hooks, kind id -> module)`` of a kinds package (default: this one)."""
    if path is None:
        path, package = __path__, __name__
    kinds, setup, modules, setup_mod, entries = [], {}, {}, [], []
    for info in sorted(pkgutil.iter_modules(list(path)), key=lambda m: m.name):
        name = f"{package}.{info.name}"
        mod = importlib.import_module(name)
        declared = getattr(mod, "KINDS", None)
        if type(declared) is not tuple or not all(isinstance(k, BuilderKind) for k in declared):
            raise KindError(f"BK23: {name} must define KINDS as a tuple of BuilderKind")
        for k in declared:
            kinds.append(k)
            entries.append((k, name))
            modules.setdefault(k.id, name)
        hooks = getattr(mod, "SETUP", None) or {}
        for tool, target in dict(hooks).items():
            setup_mod.append((tool, name))
            setup[tool] = target
    check_unique(entries, setup_mod)
    return tuple(kinds), setup, modules
