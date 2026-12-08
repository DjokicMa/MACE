"""The Builder's types (BUILDER §2): ``BuilderKind``, ``Placement``, ``Built``, ``Estimate``, ``Ctx``,
``NOCTX``, ``KindError``, ``UnknownKind``, ``COMMON_SPECS`` and the fixed tables (groups, reserved
names, default panels).

Kinds modules import their types from here, so discovery has no import cycle with
``mace/builder/__init__.py``. Guarded (BK3): standard library and ``mace.core`` only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Protocol, Tuple

from mace.core.options import Constraints, DefaultRule, OptionSpec
from mace.core.structure import REPLAY_CLASSES, Structure

__all__ = ["REPLAY_CLASSES", "CALLING", "INLINE_SAFE", "GROUPS", "RESERVED_AREAS", "SURFACE_KEYS", "TOOL_ARGS",
           "GUI_BOX_VACUUM_A", "DEFAULT_PANELS", "WHEN", "KindError", "UnknownKind", "Placement", "BuilderKind",
           "Built", "Estimate", "Ctx", "NOCTX", "COMMON_SPECS"]

CALLING = ("structure", "arrays")
INLINE_SAFE = frozenset({"numpy", "spglib", "ase"})     # the pool rule's allowance (BK14)
WHEN = ("always", "structure", "selection", "material")

#: BK29: the manifest groups, in order (New Structure is listed under "Start" by the GUI itself)
GROUPS: Tuple[Tuple[str, str], ...] = (
    ("start", "Start"), ("cell", "Cell"), ("molecule", "Molecule"), ("fetch", "Fetch"),
    ("fragments", "Fragments"), ("frameworks", "Frameworks"), ("enumerate", "Enumerate"),
    ("generate", "Generate"), ("surfaces", "Surfaces"), ("nano", "Nanostructures"), ("packing", "Packing"),
    ("polymers", "Polymers"), ("bio", "Biomolecules"), ("screen", "Screen"))

#: BK9: areas that name CLI subcommands and MCP tools (§13)
RESERVED_AREAS = frozenset({"list", "save", "rebuild", "class", "setup", "show", "run", "jobs", "resume"})
#: BK16: the Builder's surface keys (``academic``: PB-X1b fix X1b-02, the listing flag)
SURFACE_KEYS = frozenset({"seed", "out", "save", "name", "db", "input", "material", "yes", "json", "interactive",
                          "no_input", "options", "confirm", "confirm_large", "help", "compare", "resume", "all",
                          "offset", "limit", "academic"})
#: BK16 / CODES S1: the reserved Builder tool arguments
TOOL_ARGS = ("path", "frame", "output", "cell", "frac", "numbers", "pbc")

#: BK20: the slab builder's default vacuum (builders.py), used only to make boxes for tools and GUI
#: documents; never recorded in a structure (CORE I3)
GUI_BOX_VACUUM_A = 15.0

#: BK109: the panel of a kind with ``panel=None``: the first row the kind matches whose module exists
#: under js/lazy/, else None (the generic builder_dialog)
DEFAULT_PANELS: Tuple[Tuple[str, str], ...] = (
    ("enumerates", "builder_enumerate"), ("group:screen", "builder_screen"), ("when:selection", "builder_swap"))

_ID = re.compile(r"^[a-z][a-z0-9]*\.[a-z][a-z0-9_]*$")
_ALIAS = re.compile(r"^[a-z]+$")
_PANEL = re.compile(r"^builder_[a-z_]+$")
_TARGET = re.compile(r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)*:[A-Za-z_]\w*$")
_DOTTED = re.compile(r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*(\.[a-z0-9_]+)*$")
_GROUP_IDS = frozenset(g for g, _ in GROUPS)


class KindError(ValueError):
    """A bad kind declaration (a bug, not a user refusal); the message starts with the rule id."""


class UnknownKind(KeyError):
    """``get`` was given a name that is no kind id or alias."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


@dataclass(frozen=True)
class Placement:
    category: str                    # the actions.js category: "Build", "Build: Nanostructures", ...
    order: int = 0                   # order inside the category
    when: str = "structure"          # "always" | "structure" | "selection" | "material"
    menu_title: str = ""             # default: kind.title + "…"

    def __post_init__(self):
        if not isinstance(self.category, str) or not self.category:
            raise KindError("BK108: placement.category must be a non-empty str")
        if self.when not in WHEN:
            raise KindError(f"BK108: placement.when {self.when!r} is not one of {', '.join(WHEN)}")


def _fail(rule: str, kind_id: str, text: str) -> None:
    raise KindError(f"{rule}: {kind_id}: {text}")


@dataclass(frozen=True)
class BuilderKind:
    id: str                          # "<area>.<name>"
    title: str                       # American English, sentence case, no trailing period
    group: str                       # a GROUPS id
    fn: str                          # "module:function", resolved only when the kind runs
    params: Tuple[OptionSpec, ...] = ()        # scope "builder" only (BK16)
    estimate: Optional[str] = None   # "module:function"(source, values) -> Estimate
    accepts: Tuple[int, ...] = ()    # periodicities of the source; () = builds from nothing
    produces: Tuple[int, ...] = ()   # periodicities of the result; () = a report
    components: Tuple[str, ...] = ()           # names in deps.COMPONENTS (§11)
    pool: bool = False
    replay: str = "exact"            # in REPLAY_CLASSES
    replay_tol: Optional[float] = None         # Å; required iff replay == "tolerance"
    enumerates: bool = False
    seeded: bool = False
    gpu: bool = False
    hidden: bool = False
    calling: str = "structure"       # "arrays" only for the moved cell kinds (§2.2)
    alias: Optional[str] = None
    action_ids: Tuple[str, ...] = ()
    mcp_tool: Optional[str] = None
    cli_command: Optional[str] = None
    panel: Optional[str] = None      # "builder_<name>"; None = filled from DEFAULT_PANELS (BK109)
    placement: Optional[Placement] = None
    variant_fn: Optional[str] = None
    on_finish: Optional[str] = None  # "module:function"(result, record, *, db, lock) -> Mapping (BK58)
    citations: Tuple[str, ...] = ()
    one_of: Tuple[Tuple[Tuple[str, ...], str], ...] = ()   # (keys, hint): one key is needed; hint = refusal

    def __post_init__(self):
        kid = self.id if isinstance(self.id, str) else repr(self.id)
        # BK9
        if not isinstance(self.id, str) or not _ID.match(self.id):
            _fail("BK9", kid, "the id must match <area>.<name> (lower case)")
        if self.id.split(".")[0] in RESERVED_AREAS:
            _fail("BK9", kid, f"the area {self.id.split('.')[0]!r} names a CLI subcommand")
        if self.alias is not None and not (isinstance(self.alias, str) and _ALIAS.match(self.alias)):
            _fail("BK9", kid, f"alias {self.alias!r} must be lower-case letters")
        if not isinstance(self.title, str) or not self.title or self.title.endswith("."):
            _fail("BK9", kid, "the title must be a non-empty str without a trailing period")
        for name in ("params", "accepts", "produces", "components", "action_ids", "citations", "one_of"):
            if type(getattr(self, name)) is not tuple:
                _fail("BK9", kid, f"{name} must be a tuple")
        # BK29
        if self.group not in _GROUP_IDS:
            _fail("BK29", kid, f"group {self.group!r} is not one of {', '.join(sorted(_GROUP_IDS))}")
        # BK10
        if self.replay not in REPLAY_CLASSES:
            _fail("BK10", kid, f"replay {self.replay!r} is not one of {', '.join(REPLAY_CLASSES)}")
        if self.replay == "tolerance":
            if not (isinstance(self.replay_tol, (int, float)) and not isinstance(self.replay_tol, bool)
                    and self.replay_tol > 0):
                _fail("BK10", kid, "a tolerance kind needs replay_tol > 0")
        elif self.replay_tol is not None:
            _fail("BK10", kid, "replay_tol is only for replay='tolerance'")
        if self.enumerates and not self.produces:
            _fail("BK10", kid, "an enumerating kind produces structures")
        if not self.produces and self.replay not in ("exact", "stored"):
            _fail("BK10", kid, "a report kind declares exact or stored")
        # BK11
        if not set(self.accepts) <= {0, 1, 2, 3} or not set(self.produces) <= {0, 1, 2, 3}:
            _fail("BK11", kid, "accepts and produces are periodicities 0-3")
        if self.calling not in CALLING:
            _fail("BK11", kid, f"calling {self.calling!r} is not one of {', '.join(CALLING)}")
        if self.calling == "arrays" and self.alias is None:
            _fail("BK11", kid, "calling='arrays' is only for the aliased cell kinds")
        if self.panel is not None and not (isinstance(self.panel, str) and _PANEL.match(self.panel)):
            _fail("BK11", kid, f"panel {self.panel!r} must match builder_<name>")
        if self.placement is None and not (self.hidden or self.action_ids):
            _fail("BK11", kid, "placement is required unless the kind is hidden or has action_ids")
        if self.placement is not None and not isinstance(self.placement, Placement):
            _fail("BK11", kid, "placement must be a Placement")
        for name in ("fn", "estimate", "variant_fn", "on_finish"):
            target = getattr(self, name)
            if (name == "fn" or target is not None) and not (isinstance(target, str) and _TARGET.match(target)):
                _fail("BK18", kid, f"{name} must be 'module:function', not {target!r}")
        # BK14
        heavy = set(self.components) - INLINE_SAFE
        if heavy and not self.pool:
            _fail("BK14", kid, f"components {', '.join(sorted(heavy))} need pool=True")
        if "mace" in self.components:
            _fail("BK17", kid, "'mace' is never a component (it is always recorded)")
        # BK16, BK102
        for spec in self.params:
            if not isinstance(spec, OptionSpec):
                _fail("BK16", kid, f"params hold OptionSpec values, not {spec!r}")
            if spec.scope != "builder":
                _fail("BK16", kid, f"{spec.key}: scope must be 'builder'")
            if not spec.record:
                _fail("BK16", kid, f"{spec.key}: record must be True (decision 58)")
            if isinstance(spec.default, DefaultRule) or callable(spec.default):
                _fail("BK16", kid, f"{spec.key}: the default must be a literal or None (CODES S4)")
            if spec.key in SURFACE_KEYS or spec.key in TOOL_ARGS:
                _fail("BK16", kid, f"{spec.key}: the key is reserved by the Builder's surfaces")
            if not _DOTTED.match(spec.key):
                _fail("BK102", kid, f"{spec.key}: params keys are dotted, <prefix>.<name>")


@dataclass(frozen=True)
class Built:
    structure: Optional[Structure]   # None for a report kind
    summary: str = ""
    modifications: Tuple[str, ...] = ()
    record_fields: Mapping[str, Any] = field(default_factory=dict)   # §4.2 keys only (and "provenance" pairs)
    report: Optional[Mapping[str, Any]] = None
    resolved: Mapping[str, Any] = field(default_factory=dict)        # param key -> the value the kind chose
    #                                   for a None default; recorded by BK31 (PB-X1b fix X1b-16)
    info: Mapping[str, Any] = field(default_factory=dict)            # GUI-only extras (never recorded)


@dataclass(frozen=True)
class Estimate:
    n_atoms: Optional[int]
    cell: Optional[Tuple[Tuple[float, float, float], ...]] = None
    count: Optional[int] = None
    count_is_bound: bool = False
    seconds: Optional[float] = None
    bytes_per_candidate: Optional[int] = None
    summary: str = ""


class Ctx(Protocol):
    canceled: bool

    def progress(self, fraction: float, message: str = "", force: bool = False) -> None: ...

    def check(self) -> None: ...


class _NoCtx:
    """The ctx of a call nobody follows (CLI, tests, rebuild)."""
    canceled = False

    def progress(self, fraction: float, message: str = "", force: bool = False) -> None:
        pass

    def check(self) -> None:
        pass


NOCTX = _NoCtx()

#: §2.3: the common specs, appended by ``specs(kind)``: ``seed`` for seeded kinds (drawn once on the final
#: validation, stored as recipe["seed"]), ``jobs.max_candidates`` for enumerating kinds (decision 47)
COMMON_SPECS: Mapping[str, OptionSpec] = {
    "seed": OptionSpec(key="seed", type="seed", default=None, scope="builder", label="Seed",
                       help="Random seed; empty draws one and records it"),
    "jobs.max_candidates": OptionSpec(key="jobs.max_candidates", type="int", default=10000, scope="builder",
                                      label="Maximum candidates", constraints=Constraints(min=1),
                                      help="Stop after this many candidates"),
}
