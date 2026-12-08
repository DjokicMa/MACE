"""The one reader of a CRYSTAL output's dimensionality (decisions 23, 24).

Order of evidence (``from_text``), first hit wins:

1. ``DIMENSIONALITY OF THE SYSTEM n`` (the first such line, n in 0-3): CRYSTAL prints it for the geometry
   it computes, after any edit (``GEOMETRY FOR WAVE FUNCTION - ...``; a converged optimization repeats the
   same value as ``FINAL OPTIMIZED GEOMETRY - ...``). The input echo never carries one. Rule ``"line"``.
2. The primitive cell a properties run prints (``LATTICE PARAMETERS (ANGSTROMS AND DEGREES) - PRIMITIVE
   CELL``): a non-periodic direction is the formal 500 Å, so ``from_lengths`` of (a, b, c) gives 2 for
   c = 500, 1 for b = c = 500 and 0 for a = b = c = 500; any other cell is 3D. A properties run (BAND,
   DOSS, TRANSPORT) prints no DIMENSIONALITY line. Rule ``"cell"`` (``CrystalPropertyExtractor
   ._dimensionality``'s pattern, copied as is).
3. The calculation banner on its own line with one leading space (``CRYSTAL``, ``SLAB``, ``POLYMER``,
   ``HELIX``, ``MOLECULAR`` ``CALCULATION``), so ``INFORMATION **** SET_MPP **** PCRYSTAL CALCULATION``
   never matches. Rule ``"banner"``. It is last because the banner names the input geometry keyword,
   not the edited system: SLABCUT and CLUSTER runs print ``CRYSTAL CALCULATION`` and NANOTUBE prints
   ``SLAB CALCULATION`` (P4-C0, ``.planning/1.1.7/P4_C0_EDITED_GEOMETRY.md``).
4. Nothing: ``(None, "none")``.

Known gap: a properties output that prints none of these. Callers then pass the parent's carried value
(``mace.core.dimensionality.periodicity_from``, which ``CrystalRead.dimensionality_of`` applies; a
carried value always wins and the file is never read).

Not established on real outputs (P4-C0 "Not established"; the rule is tested on synthetic text for
each and flagged here): properties outputs of 0D or 1D edited runs (what a 0D properties run prints is
unknown; a primitive cell printed with a = b = c = 500 reads as 0D, the extractor's former rule read
it as 1D), CLUSTER from a 2D input, MOLECULE and SWCNT edits, restarts after an edit, SLABCUT decks
written by NewCifToD12.

``of_output(path)`` reads the first ``HEAD_BYTES`` of the file and stops there when the head holds a
DIMENSIONALITY line, or a properties header together with its primitive cell; otherwise it reads the
whole file. The head is cut at its last newline, so a cell row split at ``HEAD_BYTES`` is never read
half. Named deviation (the header shortcut): a file whose head holds the properties header and its
primitive cell answers ``"cell"`` from the head even if a DIMENSIONALITY line follows past
``HEAD_BYTES``, where ``from_text`` of the whole text answers ``"line"``. A properties run prints no
DIMENSIONALITY line (none of the 257 properties outputs of test/ and examples/suite does), so no real
output is read differently; the shortcut saves reading a large properties output whole. The answer
is cached by (real path, mtime_ns, size), at most 256 entries, under a lock (the GUI server calls it
from request threads). It never raises: a missing, unreadable path or a folder
gives ``(None, "none")`` and is not cached.

Standard library only, and this module imports nothing from ``mace`` (not even inside a function), so
the ``Crystal_d12``/``Crystal_d3`` scripts can load it by file path where ``mace`` cannot be imported::

    spec = importlib.util.spec_from_file_location(
        "_mace_crystal_dimensionality", <repo>/mace/codes/crystal/dimensionality.py)

That by-path load reaches this one file, so no copy of the reader exists anywhere. The carried-value
rule therefore stays in ``mace.core.dimensionality`` and is applied by the callers.
"""
import os
import re
import threading
from collections import OrderedDict
from typing import Optional, Tuple

__all__ = ["HEAD_BYTES", "LINE", "CELL", "BANNER", "PROPERTIES_HEADER", "from_text", "from_lengths",
           "of_output", "clear_cache"]

HEAD_BYTES = 64 * 1024
LINE = re.compile(r"DIMENSIONALITY OF THE SYSTEM\s+(\d)")
CELL = re.compile(r'LATTICE PARAMETERS\s+\(ANGSTROMS? AND DEGREES\)\s+-\s+PRIMITIVE CELL\s*\n'
                  r'\s*A\s+B\s+C[^\n]*\n\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)')
BANNER = re.compile(r"^ (CRYSTAL|SLAB|POLYMER|HELIX|MOLECULAR) CALCULATION\s*$", re.M)
PROPERTIES_HEADER = "CRYSTAL - PROPERTIES"

_BANNER_DIM = {"CRYSTAL": 3, "SLAB": 2, "POLYMER": 1, "HELIX": 1, "MOLECULAR": 0}
_CACHE_MAX = 256
_CACHE: "OrderedDict[Tuple[str, int, int], Tuple[Optional[int], str]]" = OrderedDict()
_LOCK = threading.Lock()


def _from_line(text: str) -> Optional[int]:
    for m in LINE.finditer(text):
        n = int(m.group(1))
        if 0 <= n <= 3:
            return n
    return None


def from_lengths(lengths) -> Optional[int]:
    """The number of periodic directions a properties run's cell shows, or None.

    CRYSTAL sets each non-periodic lattice vector formally to 500 Å (``NON PERIODIC DIRECTION: LATTICE
    PARAMETER FORMALLY SET TO 500``) and lists the periodic ones first, so ``n`` lengths below 499 Å
    followed only by lengths of at least 499 Å give ``n`` (2 for a slab, 1 for a polymer, 0 for a = b = c
    = 500). A cell with three periodic lengths, or a long vector before a short one, gives None: the
    lengths say nothing. ``d3_bz._dim_of`` reads the printed lattice vectors this way, and ``_from_cell``
    reads the printed primitive-cell parameters with the same rule (one rule, CRT-W10 F-21)."""
    lengths = [float(x) for x in lengths]
    n = sum(1 for x in lengths if x < 499.0)
    if n < 3 and all(x >= 499.0 for x in lengths[n:]):
        return n
    return None


def _from_cell(text: str) -> Optional[int]:
    m = CELL.search(text)
    if not m:
        return None
    try:
        lengths = [float(m.group(i)) for i in (1, 2, 3)]
    except ValueError:          # a run of dots: not a number, not evidence
        return None
    n = from_lengths(lengths)
    return 3 if n is None else n


def from_text(text: str) -> Tuple[Optional[int], str]:
    """``(dimensionality, rule)`` of a CRYSTAL output's text; rule is ``"line"``, ``"cell"``,
    ``"banner"`` or ``"none"`` (the order of evidence is in the module docstring)."""
    n = _from_line(text)
    if n is not None:
        return n, "line"
    n = _from_cell(text)
    if n is not None:
        return n, "cell"
    m = BANNER.search(text)
    if m:
        return _BANNER_DIM[m.group(1)], "banner"
    return None, "none"


def _read(path: str, size: int) -> Tuple[Optional[int], str]:
    with open(path, "rb") as fh:
        head = fh.read(HEAD_BYTES)
        text = head.decode("utf-8", errors="replace")
        if size > HEAD_BYTES:
            cut = text.rfind("\n")
            if cut >= 0:
                text = text[:cut + 1]
        n = _from_line(text)
        if n is not None:
            return n, "line"
        if PROPERTIES_HEADER in text:
            n = _from_cell(text)
            if n is not None:
                return n, "cell"
        if len(head) < HEAD_BYTES:      # the head is the whole file
            return from_text(text)
        fh.seek(0)
        return from_text(fh.read().decode("utf-8", errors="replace"))


def of_output(path) -> Tuple[Optional[int], str]:
    """``from_text`` of the CRYSTAL output at ``path``, read head first and cached; never raises."""
    try:
        st = os.stat(path)
        real = os.path.realpath(path)
    except (OSError, TypeError, ValueError):
        return None, "none"
    key = (real, st.st_mtime_ns, st.st_size)
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit
    try:
        got = _read(real, st.st_size)
    except OSError:             # a folder, no permission, removed meanwhile
        return None, "none"
    with _LOCK:
        _CACHE[key] = got
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return got


def clear_cache() -> None:
    """Forget every cached answer."""
    with _LOCK:
        _CACHE.clear()
