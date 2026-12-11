"""The code registry (CODES contract §6; SPEC §5.6).

A *code* is a program MACE prepares, runs and reads (CRYSTAL, QE, LAMMPS, ...). "Code" is the
user-facing word; "backend" appears only in identifiers and internal docs (CODES L4). Each code is
a ``CodeEntry``: a name, a lazy ``"module.path:attribute"`` target and the label users see.
Registering never imports anything (G1); ``get(name)`` imports the target on first use, checks its
capability record (``mace.codes.base.validate_capabilities``, imported lazily) and caches the
instance. A target that fails to import or construct, or whose record is invalid, makes ``get()``
raise ``CodeUnavailable`` with a one-sentence reason, so ``mace`` startup never depends on a code.

Built-in entries are data here: ``crystal``, ``qe`` (Quantum ESPRESSO's pw.x) and ``lammps`` (LAMMPS with UFF
and UFF4MOF), and the hidden in-process ``xtb``, ``mlip`` and ``ase``. Other codes add their own entry; third-party codes are reserved for
``importlib.metadata.entry_points(group="mace.codes")`` (not read in 1.1.7).

Development fakes register under an environment switch read at the first registry access, never at
import (G4).

Stdlib only at module level: this module never imports ``mace.codes.base``, ``mace.core`` or a
backend when it is imported (CODES L2).
"""
import dataclasses
import importlib
import inspect
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["CATEGORIES", "SCOPES", "category_label", "CodeEntry", "UnknownCode", "CodeUnavailable", "HEAD_BYTES", "INPUT_TEXT_CAP", "register", "get",
           "names", "entry", "for_output", "for_input", "code_or_default", "code_for_backend",
           "submission_refusal", "version_label"]

# for_output() reads at most this many bytes of an output file and hands them to every
# ``claims_output``: enough for any code's banner (CRYSTAL's header is about 4 KiB).
HEAD_BYTES = 65536
# for_input() reads at most this many characters of an input file for ``claims_input`` (by content).
INPUT_TEXT_CAP = 1048576
_REASON_MAX = 200                 # CODES R-1
_LABEL_MAX = 100                  # a longer label is cut so a reason keeps room for its detail

#: the method families codes are grouped under in lists, headings and menus (UX contract §3.3; round 52 Q1 (a)),
#: in display order: ``(key, heading)``. A heading shows only when a visible code carries its key.
CATEGORIES = (("gto", "Gaussian-type orbitals (DFT/HF)"), ("pw", "Plane waves (DFT)"),
              ("ff", "Classical force fields (MD)"), ("mlip", "Machine-learned potentials"),
              ("semi", "Semiempirical (xTB)"))
#: the system kinds a code is made for, the light tag after its name ("xTB · periodic"; a code with both shows neither)
SCOPES = ("periodic", "molecular")


def category_label(key: str) -> str:
    """The heading of a ``CATEGORIES`` key ("" for the empty key); ``KeyError`` for any other."""
    if not key:
        return ""
    return dict(CATEGORIES)[key]


@dataclasses.dataclass(frozen=True)
class CodeEntry:
    """One registered code. ``target`` names a ``CodeBackend`` instance, a class or a zero-argument
    factory function; ``hidden`` entries (in-process) are never listed, ``dev`` entries are fakes.
    ``product_name`` is the full name lists, headings and menus show (empty: ``label``; ``label`` stays
    the short name prompts and reasons use, round 52 Q2 (a)); ``category`` a ``CATEGORIES`` key or empty;
    ``scope`` the ``SCOPES`` the code is made for (empty: no tag)."""
    name: str
    target: str                       # "module.path:attribute"
    label: str                        # shown to users and used in reason strings
    hidden: bool = False
    dev: bool = False
    submittable: bool = True
    product_name: str = ""
    category: str = ""
    scope: Tuple[str, ...] = ()

    def __post_init__(self):
        for field in ("name", "target", "label"):
            if not isinstance(getattr(self, field), str) or not getattr(self, field).strip():
                raise ValueError("CodeEntry: %s must be a non-empty str" % field)
        module, sep, attr = self.target.partition(":")
        if not sep or not module or not attr:
            raise ValueError("CodeEntry: target must be 'module.path:attribute', not %r" % self.target)
        for field in ("hidden", "dev", "submittable"):
            if type(getattr(self, field)) is not bool:
                raise ValueError("CodeEntry: %s must be a bool" % field)
        if not isinstance(self.product_name, str) or self.product_name != self.product_name.strip():
            raise ValueError("CodeEntry: product_name must be a str without surrounding spaces")
        if self.category != "" and self.category not in dict(CATEGORIES):
            raise ValueError("CodeEntry: category must be one of %s or empty, not %r"
                             % (", ".join(k for k, _ in CATEGORIES), self.category))
        if (type(self.scope) is not tuple or any(s not in SCOPES for s in self.scope)
                or len(set(self.scope)) != len(self.scope)):
            raise ValueError("CodeEntry: scope must be a tuple of distinct %s, not %r"
                             % (" / ".join(SCOPES), self.scope))

    @property
    def display_name(self) -> str:
        """The full product name (``product_name``, else ``label``)."""
        return self.product_name or self.label

    def version_label(self, version: Optional[str] = None, short: bool = False) -> str:
        """The product name with a run's stored version, the version once: a product named by its family
        (``label``) and a release number ("CRYSTAL23") takes the run's release from the version ("17 v1.0.2" ->
        "CRYSTAL17 v1.0.2"); another product is followed by it ("Quantum ESPRESSO 7.4.1"). ``short``: the
        product name with the run's release, no build ("CRYSTAL17", "LAMMPS"). Without a version: the product
        name."""
        v = str(version or "").strip()
        product = self.display_name
        if not v:
            return product
        release, _, rest = v.partition(" ")
        numbered = product.startswith(self.label) and product[len(self.label):].isdigit()
        if numbered and release.isdigit():
            return self.label + release + ("" if short or not rest.strip() else " " + rest.strip())
        return product if short else f"{product} {v}"


class UnknownCode(KeyError):
    """A code name that is not registered; ``str(e)`` is the plain message (G2)."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class CodeUnavailable(RuntimeError):
    """A registered code that cannot be loaded; ``.reason`` is a one-sentence reason (R-1).
    ``__cause__`` is the original exception (a ``CapabilityError`` for a broken record)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


_ENTRIES: Dict[str, CodeEntry] = {}
_INSTANCES: Dict[str, Any] = {}


def register(entry: CodeEntry) -> None:
    """Add ``entry``; never imports its target. A second entry with the same name raises ``ValueError``."""
    if not isinstance(entry, CodeEntry):
        raise ValueError("register() takes a CodeEntry, not %s" % type(entry).__name__)
    if entry.name in _ENTRIES:
        raise ValueError("code %r is already registered" % entry.name)
    _ENTRIES[entry.name] = entry


def _unregister(name: str) -> None:
    """Test-only (G5): drop an entry and its cached instance."""
    _ENTRIES.pop(name, None)
    _INSTANCES.pop(name, None)


# The development switch (G4): MACE_DEV_FAKE_CODES set to exactly "1", read once, at the first call of
# names, entry, get, for_output or for_input (never at import, never by register or code_for_backend).
_DEV_READ = False
_DEV_REGISTERED: List[str] = []
# held while the fakes register: another thread (a request thread of the GUI server) waits for the whole list; the
# registering thread's own calls (register_all reads names()) take it again, so it is reentrant
_DEV_LOCK = threading.RLock()


def _dev_switch() -> None:
    global _DEV_READ
    with _DEV_LOCK:
        if _DEV_READ:
            return
        _DEV_READ = True                  # first: the registering thread's re-entrant calls return at once
        if os.environ.get("MACE_DEV_FAKE_CODES") != "1":
            return
        try:
            from mace.codes import devfakes

            def _record(entry: CodeEntry) -> None:      # each name is remembered as it registers (G5 reset)
                register(entry)
                _DEV_REGISTERED.append(entry.name)

            devfakes.register_all(_record)
        except Exception as exc:          # a broken fake never breaks mace
            import logging
            logging.getLogger(__name__).warning("development fake codes not registered: %s", exc)


def _reset_dev_switch() -> None:
    """Test-only (G5): unregister what the switch registered; the next registry access reads it again."""
    global _DEV_READ
    import sys
    with _DEV_LOCK:
        for name in _DEV_REGISTERED:
            _unregister(name)
        del _DEV_REGISTERED[:]
        fakes = sys.modules.get("mace.codes.devfakes")      # loaded only when the switch or a test used it
        if fakes is not None:
            fakes.release_kinds()         # the test-only MC kind registered with fake_mc
        _DEV_READ = False


def names(*, include_hidden: bool = False, include_dev: Optional[bool] = None) -> List[str]:
    """Registered code names in registration order. Hidden entries only with ``include_hidden``;
    ``include_dev=None`` keeps the dev entries that are registered, ``False`` drops them."""
    _dev_switch()
    return [e.name for e in _ENTRIES.values()
            if (include_hidden or not e.hidden) and (include_dev is not False or not e.dev)]


def _unknown(name: Any) -> UnknownCode:
    return UnknownCode("unknown code %r (known: %s)" % (name, ", ".join(names(include_dev=False)) or "none"))


def entry(name: str) -> CodeEntry:
    """The entry called ``name`` (hidden and dev entries included); ``UnknownCode`` otherwise."""
    _dev_switch()
    try:
        return _ENTRIES[name]
    except (KeyError, TypeError):
        raise _unknown(name) from None


def _sentence(text: str, limit: int) -> str:
    """The first line of ``text``, without Rich-style brackets or a trailing period, cut to ``limit``."""
    line = (str(text).strip().splitlines() or [""])[0].replace("[", "(").replace("]", ")")
    return line[:limit].rstrip(" .:;,")


def _reason(e: CodeEntry, what: str, exc: BaseException) -> str:
    head = "%s %s" % (e.label[:_LABEL_MAX].rstrip(), what)
    detail = _sentence(str(exc), max(_REASON_MAX - len(head) - 4, 0)) or type(exc).__name__
    return "%s (%s)" % (head, detail)


def _load(e: CodeEntry) -> Any:
    module, _, attr = e.target.partition(":")
    obj = getattr(importlib.import_module(module), attr)
    if isinstance(obj, type) or inspect.isfunction(obj):
        obj = obj()
    return obj


def get(name: str = "crystal") -> Any:
    """The backend of code ``name``: imported on first use, validated once, then cached.

    ``UnknownCode`` for a name that is not registered. Any failure while importing or constructing
    the target, or an invalid capability record, raises ``CodeUnavailable`` (never a crash, G1);
    a broken record has the ``CapabilityError`` as ``__cause__``.
    """
    _dev_switch()
    e = entry(name)
    if name in _INSTANCES:
        return _INSTANCES[name]
    try:
        backend = _load(e)
    except Exception as exc:
        raise CodeUnavailable(_reason(e, "is not available in this installation", exc)) from exc
    from mace.codes import base           # lazy: base imports mace.core (L2)
    try:
        caps = backend.capabilities
        base.validate_capabilities(caps, backend)
        if caps.drive == "in_process" and not e.hidden:
            raise base.CapabilityError("C7: in-process code %r must be a hidden entry in 1.1.7" % e.name)
    except base.CapabilityError as exc:
        raise CodeUnavailable(_reason(e, "has an invalid capability record", exc)) from exc
    except Exception as exc:
        raise CodeUnavailable(_reason(e, "is not available in this installation", exc)) from exc
    _INSTANCES[name] = backend
    return backend


def version_label(name: str, version: Optional[str] = None, short: bool = False) -> str:
    """``entry(name).version_label(version, short)`` ("CRYSTAL17 v1.0.2", "Quantum ESPRESSO 7.4.1"); a code this
    install does not register: its stored name and version."""
    try:
        return entry(name).version_label(version, short)
    except UnknownCode:
        v = str(version or "").strip()
        return f"{name} {v}" if v and not short else str(name)


def code_or_default(value: Optional[str]) -> str:
    """``value``, or ``mace.core.run.DEFAULT_CODE`` when it is ``None`` or empty (C8: one definition)."""
    from mace.core.run import DEFAULT_CODE
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_CODE
    return value


def submission_refusal(name: str) -> Optional["Refusal"]:
    """``None`` when ``entry(name).submittable``; otherwise the refusal that submission and storage give
    (G6; ``mace.core.refusal`` imported here, L2)."""
    if entry(name).submittable:
        return None
    from mace.core.refusal import Refusal
    return Refusal("fake codes run only under the dev switch: they are never submitted or stored",
                   axis="code", value=name, code=name, category="dev")


def _available(name: str) -> Optional[Any]:
    try:
        return get(name)
    except CodeUnavailable:
        return None


def for_output(path: Path, head: Optional[bytes] = None) -> Any:
    """The code whose ``claims_output`` accepts ``path`` (first ``HEAD_BYTES`` bytes), asking every
    non-hidden, available code except the default in registration order; the default code otherwise
    (G7: this imports backends lazily, on the callback path). ``head``: the file's first bytes when the
    caller has read them already (only the first ``HEAD_BYTES`` count), so the file is not read again."""
    _dev_switch()
    default = code_or_default(None)
    path = Path(path)
    if head is not None:
        head = bytes(head[:HEAD_BYTES])
    else:
        try:
            with open(path, "rb") as fh:
                head = fh.read(HEAD_BYTES)
        except OSError:
            head = b""
    for name in names():
        if name == default:
            continue
        backend = _available(name)
        if backend is not None and backend.claims_output(path, head):
            return backend
    return get(default)


def for_input(path: Path) -> Optional[Any]:
    """The code whose ``claims_input`` accepts ``path`` by content (at most ``INPUT_TEXT_CAP``
    characters, undecodable bytes replaced); ``None`` when no non-hidden code claims it."""
    _dev_switch()
    path = Path(path)
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read(INPUT_TEXT_CAP)
    except OSError:
        return None
    for name in names():
        backend = _available(name)
        if backend is not None and backend.claims_input(path, text):
            return backend
    return None


# The hidden code of each calculator backend (``mace.calculators.registry.BUILTIN``): names only, no aliases.
_BACKEND_CODES = {"uff": "ase", "eqeq": "ase", "dftb": "ase", "xtb": "xtb", "mlip": "mlip"}


def code_for_backend(backend: str) -> str:
    """The hidden code of a calculator backend (CODES §6); KeyError for any other name."""
    try:
        return _BACKEND_CODES[backend]
    except (KeyError, TypeError):
        raise KeyError("no code for calculator backend %r (known: %s)"
                       % (backend, ", ".join(sorted(_BACKEND_CODES)))) from None


# --- built-in entries (data only; nothing is imported here) --------------------------------------
# no scope tag: CRYSTAL23 sets up every dimensionality (3D to 0D molecules); a tag names a limit. Quantum ESPRESSO sets
# up every dimensionality pw.x supports ("we should support whatever QE actually supports", Marcus Djokic,
# 2026-11-14): 1D as a vacuum box, since pw.x has no 1D Coulomb truncation
register(CodeEntry("crystal", "mace.codes.crystal.backend:CrystalBackend", "CRYSTAL",
                   product_name="CRYSTAL23", category="gto"))
register(CodeEntry("xtb", "mace.codes.xtb.backend:XtbCode", "xTB", hidden=True,
                   product_name="xTB", category="semi", scope=("periodic", "molecular")))
register(CodeEntry("mlip", "mace.codes.mlip.backend:MlipCode", "MLIP", hidden=True,
                   product_name="MACE MLIP engine", category="mlip", scope=("periodic", "molecular")))
register(CodeEntry("ase", "mace.codes.ase.backend:AseCode", "ASE", hidden=True))
register(CodeEntry("qe", "mace.codes.qe.backend:QEBackend", "QE",
                   product_name="Quantum ESPRESSO", category="pw"))
register(CodeEntry("lammps", "mace.codes.lammps.backend:LammpsBackend", "LAMMPS",
                   product_name="LAMMPS", category="ff"))
