"""The outputs of every MACE code in a folder, each classified by its own code (round 70, Q8a).

``scan(directory, recursive=False)`` lists the runs of every non-hidden, available code other than the
default one (whose ``.out`` files its own scan in ``mace completion`` reports). A code's output file
names come from ``output_for`` applied to each of its input suffixes (``capabilities.input_suffixes``);
a file counts only when that code's ``claims_output`` accepts it, and it is classified by
``backend.classify``. Every read is total: a file that cannot be read or classified is listed as
``unknown``, never raised (one whose name matches a code's pattern but that cannot be opened: ``unknown`` with
the error class ``unreadable``).

``summary_lines(rows, root, detailed)`` is the text ``mace completion`` prints for those rows: one block
per code, in the style of the default code's summary.

Module level: the standard library and the registry only (``mace.codes`` imports no backend); backends
and ``mace.core.calc_types`` are imported inside the functions, so importing this module adds nothing
to MACE's startup imports.
"""
import dataclasses
import fnmatch
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from mace import codes

__all__ = ["OutputRow", "ScannedCode", "scanned_codes", "scan", "summary_lines", "not_handled_line", "and_join"]

_PROBE = "mace_probe"          # the input stem output_for is asked about, to learn a code's output file names
_RULE = "=" * 70
_DASH = "-" * 70


@dataclasses.dataclass(frozen=True)
class OutputRow:
    """One run: its output file, the code that claimed it (``code`` = registry name, ``label`` = the
    code's product name), the code's ``classify`` result (``outcome`` an ``Outcome`` value,
    ``error_class`` the code's class or ``None``) and its calculation kind (``None`` when not read)."""
    path: Path
    code: str
    label: str
    outcome: str
    error_class: Optional[str]
    calc_kind: Optional[str]


@dataclasses.dataclass(frozen=True)
class ScannedCode:
    """A code ``scan`` asks: registry name, short label, product name and output file patterns."""
    name: str
    label: str
    product_name: str
    patterns: Tuple[str, ...]

    @property
    def suffixes(self) -> Tuple[str, ...]:
        return tuple(p[1:] for p in self.patterns)


def _backend(name: str) -> Any:
    try:
        return codes.get(name)
    except codes.CodeUnavailable:
        return None


def _patterns(backend: Any) -> Tuple[str, ...]:
    """``*<output suffix>`` for each input suffix of the code, in first-seen order."""
    try:
        suffixes = list(dict.fromkeys(backend.capabilities.input_suffixes.values()))
    except Exception:  # boundary: a code without a readable capability record has no output names
        return ()
    found = []
    for suffix in suffixes:
        try:
            name = Path(backend.output_for(Path(_PROBE + suffix))).name
        except Exception:  # boundary: a code's output_for is not trusted to be total
            continue
        if name.startswith(_PROBE) and len(name) > len(_PROBE):
            pattern = "*" + name[len(_PROBE):]
            if pattern not in found:
                found.append(pattern)
    return tuple(found)


def scanned_codes() -> List[ScannedCode]:
    """The codes ``scan`` asks, in registration order: every non-hidden, available code except the
    default, with at least one output file pattern."""
    default = codes.code_or_default(None)
    out = []
    for name in codes.names():
        if name == default:
            continue
        backend = _backend(name)
        if backend is None:
            continue
        patterns = _patterns(backend)
        if patterns:
            e = codes.entry(name)
            out.append(ScannedCode(name, e.label, e.display_name, patterns))
    return out


UNREADABLE = "unreadable"     # the error class of an output whose name matches but that cannot be opened


def _head(path: Path) -> Optional[bytes]:
    """The file's first bytes, or None when it cannot be opened."""
    try:
        with open(path, "rb") as fh:
            return fh.read(codes.HEAD_BYTES)
    except OSError:
        return None


def _text(path: Path) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(codes.INPUT_TEXT_CAP)
    except OSError:
        return ""


def _calc_kind(backend: Any, path: Path, pattern: str) -> Optional[str]:
    """The kind the output names; else the kind of the input whose output this file is."""
    try:
        kind = backend.calc_kind_of_output(path, _text(path))
    except Exception:  # boundary: a code's reader is not trusted to be total
        kind = None
    if kind:
        return kind
    stem = path.name[:len(path.name) - (len(pattern) - 1)]
    try:
        suffixes = list(dict.fromkeys(backend.capabilities.input_suffixes.values()))
    except Exception:  # boundary: as in _patterns
        return None
    for suffix in suffixes:
        inp = path.with_name(stem + suffix)
        try:
            if inp.is_file() and Path(backend.output_for(inp)) == path:
                kind = backend.calc_kind_of_input(inp, _text(inp))
                if kind:
                    return kind
        except Exception:  # boundary: a code's reader is not trusted to be total
            continue
    return None


def _classify(backend: Any, path: Path) -> Tuple[str, Optional[str]]:
    try:
        outcome, error_class = backend.classify(path)
    except Exception:  # boundary: an output that cannot be classified is listed as unknown
        return "unknown", None
    if not isinstance(outcome, str) or not outcome:
        return "unknown", None
    return outcome, error_class if isinstance(error_class, str) and error_class else None


def walk_visible(root: Any, patterns: Any, include_hidden: bool = False, recursive: bool = True) -> List[Path]:
    """The files in ``root`` (and its subfolders with ``recursive``) whose names match one of ``patterns`` (as
    ``Path.glob`` matches a name), sorted by the path text. A linked folder is not entered (as ``rglob`` here); a
    folder whose name starts with "." is not entered and a file name that starts with "." is never matched (a dot
    name is never an output, as the Explorer lists none), unless ``include_hidden``. The one walk of every finder of
    outputs: the database build, ``mace classify``, the MCP ``outputs_scan`` tool."""
    return sorted(iter_visible(root, patterns, include_hidden, recursive), key=str)


def iter_visible(root: Any, patterns: Any, include_hidden: bool = False, recursive: bool = True) -> Iterator[Path]:
    """``walk_visible`` in the walk's order, one file at a time (for a count with a cap)."""
    if isinstance(patterns, str):
        patterns = (patterns,)
    for top, dirs, files in os.walk(str(root), followlinks=False):
        if not recursive:
            dirs[:] = []
        elif not include_hidden:
            dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            if (include_hidden or not name.startswith(".")) and any(fnmatch.fnmatchcase(name, p) for p in patterns):
                yield Path(top) / name


def _files(root: Path, pattern: str, recursive: bool, include_hidden: bool = False) -> List[Path]:
    try:
        found = walk_visible(root, pattern, include_hidden=include_hidden, recursive=recursive)
        return sorted(p for p in found if p.is_file())
    except OSError:
        return []


def scan(directory: Any = ".", recursive: bool = False, include_hidden: bool = False) -> List[OutputRow]:
    """The runs of every code ``scanned_codes`` names in ``directory`` (its subfolders too with
    ``recursive``), by code in registration order, then by path. A missing folder gives ``[]``. Hidden folders
    and file names are left out unless ``include_hidden`` (``walk_visible``)."""
    root = Path(directory)
    if not root.is_dir():
        return []
    rows: List[OutputRow] = []
    seen = set()
    for code in scanned_codes():
        backend = _backend(code.name)
        if backend is None:
            continue
        found = []
        for pattern in code.patterns:
            for path in _files(root, pattern, recursive, include_hidden):
                if path in seen:
                    continue
                head = _head(path)
                if head is None:
                    # it cannot be opened: listed under the code whose output name it has, never dropped
                    seen.add(path)
                    found.append(OutputRow(path, code.name, code.product_name, "unknown", UNREADABLE, None))
                    continue
                try:
                    claimed = bool(backend.claims_output(path, head))
                except Exception:  # boundary: a code's recognizer is not trusted to be total
                    claimed = False
                if not claimed:
                    continue
                seen.add(path)
                outcome, error_class = _classify(backend, path)
                found.append(OutputRow(path, code.name, code.product_name, outcome, error_class,
                                       _calc_kind(backend, path, pattern)))
        rows.extend(sorted(found, key=lambda r: str(r.path)))
    return rows


# --- the text mace completion prints ---------------------------------------------------------------------------

def and_join(words: Sequence[str]) -> str:
    """``A``, ``A and B``, ``A, B and C``."""
    words = list(words)
    if len(words) < 2:
        return "".join(words)
    return ", ".join(words[:-1]) + " and " + words[-1]


def _kind_title(kind: Optional[str]) -> str:
    if not kind:
        return "Calculation type not read"
    from mace.core import calc_types
    known = calc_types.KINDS.get(kind)
    title = getattr(known, "title", "") if known is not None else ""
    # sentence case, as the default code's block titles are written ("Geometry optimization"): a word after the
    # first loses its capital when only its first letter is one; words in brackets are kept
    words, depth = title.split(" "), 0
    for i, w in enumerate(words):
        if i and not depth and len(w) > 1 and w[0].isupper() and w[1:].isalpha() and w[1:] == w[1:].lower():
            words[i] = w.lower()
        depth += w.count("(") - w.count(")")
    title = " ".join(words)
    return "%s (%s)" % (title, kind) if title else kind


def _kind_order(kind: Optional[str]) -> Tuple[int, str]:
    from mace.core import calc_types
    order = list(calc_types.KINDS)
    if kind in order:
        return (order.index(kind), kind)
    return (len(order) + (1 if not kind else 0), kind or "")


def _groups(rows: Sequence[OutputRow]) -> Tuple[Dict[Optional[str], List[OutputRow]], Dict[str, List[OutputRow]],
                                                 List[OutputRow], List[OutputRow]]:
    done: Dict[Optional[str], List[OutputRow]] = {}
    errors: Dict[str, List[OutputRow]] = {}
    running, unknown = [], []
    for r in rows:
        if r.outcome == "completed":
            done.setdefault(r.calc_kind, []).append(r)
        elif r.outcome == "running":
            running.append(r)
        elif r.outcome == "unknown":
            unknown.append(r)
        else:                               # failed, stopped, canceled (mace/core/run.py Outcome)
            errors.setdefault(r.error_class or r.outcome, []).append(r)
    done = dict(sorted(done.items(), key=lambda kv: _kind_order(kv[0])))
    errors = dict(sorted(errors.items()))
    return done, errors, running, unknown


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def summary_lines(rows: Sequence[OutputRow], root: Any = ".", detailed: bool = False) -> List[str]:
    """One block per code of ``rows``: ``<product name> (<suffixes>)`` and ``Total files scanned: <n>``, then
    the completed runs by calculation kind, the errors by the code's error class, the running and the unknown ones;
    with ``detailed`` the files of each group (paths relative to ``root``)."""
    root = Path(root)
    by_code: Dict[str, List[OutputRow]] = {}
    for r in rows:
        by_code.setdefault(r.code, []).append(r)
    suffixes = {c.name: c.suffixes for c in scanned_codes()}
    lines: List[str] = []
    for name, own in by_code.items():
        sfx = ", ".join(suffixes.get(name, ())) or ", ".join(sorted({r.path.suffix for r in own}))
        # the default code's block header (its print_summary): every code's block counts its own files
        lines += ["", _RULE, "%s (%s)" % (own[0].label, sfx), _RULE, "Total files scanned: %d" % len(own)]
        done, errors, running, unknown = _groups(own)
        # unknown: no end line and no error line (a classifier never says running), or not readable
        unreadable = [r for r in unknown if r.error_class == UNREADABLE]
        unknown = [r for r in unknown if r.error_class != UNREADABLE]
        if done:
            lines += ["", "✓ COMPLETED: %d calculation(s)" % sum(len(v) for v in done.values())]
            lines += ["  └─ %s: %d" % (_kind_title(k), len(v)) for k, v in done.items()]
        if errors:
            lines += ["", "✗ ERRORS: %d calculation(s)" % sum(len(v) for v in errors.values())]
            lines += ["  └─ %s: %d" % (k, len(v)) for k, v in errors.items()]
        if running:
            lines += ["", "⧗ ONGOING/INCOMPLETE: %d calculation(s)" % len(running)]
        if unknown:
            lines += ["", "? NO END LINE: %d calculation(s) (still running, or stopped without an error line)"
                      % len(unknown)]
        if unreadable:
            lines += ["", "? NOT READABLE: %d file(s) (MACE could not open them)" % len(unreadable)]
        if detailed:
            listing = [("COMPLETED: " + _kind_title(k), v) for k, v in done.items()]
            listing += list(errors.items()) + [("ONGOING", running), ("NO END LINE", unknown),
                                               ("NOT READABLE", unreadable)]
            for title, group in listing:
                if group:
                    lines += ["", "%s (%d files):" % (title, len(group)), _DASH]
                    lines += ["  • " + _rel(r.path, root) for r in sorted(group, key=lambda r: str(r.path))]
    return lines


def not_handled_line(rows: Sequence[OutputRow], option: str, verb: str) -> str:
    """``<product names> runs are listed, not <verb>: <option> works on <default label> outputs``."""
    names = list(dict.fromkeys(r.label for r in rows))
    default = codes.entry(codes.code_or_default(None)).label
    return "%s runs are listed, not %s: %s works on %s outputs" % (and_join(names), verb, option, default)
