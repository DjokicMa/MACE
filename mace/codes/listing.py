"""`mace codes`: the calculation codes in this installation, their versions and what each can run.

One row per code that ``mace.codes.names()`` lists (hidden codes never are; development fakes only
when they are registered, with a status that says what they are). Each row holds one string per
``Column`` of ``COLUMNS`` (the keys of ``mace.codes.list/1``, kept for their readers), then the typed values
of ``TYPED`` (``mace.codes.list/2``: lists for lists, None for none); the installed version (PV-A) is the
record ``mace site check`` stores (``mace.codes.versions.installed_text``), read without touching
``mace_cli``.

``mace codes CODE`` (``feature_text``, ``feature_doc``) shows what this build of a code runs, one row per row of
its version table (``mace.codes.versions.feature_rows``); ``--features`` shows every code's, and the listing
counts them on each code's "Features:" line.

A code's backend is loaded with ``codes.get(name)`` only inside functions (never at import, so ``mace``
startup never reaches it); a code that cannot be loaded is listed with the registry's
``CodeUnavailable`` reason as its status, never a crash (CODES §6 G1).

Imports: the standard library and ``mace.codes`` at module level; ``mace.codes.base``, ``mace.codes.versions`` and
``mace.core.calc_types`` inside functions.
"""
import argparse
import json
import os
import sys
from collections import namedtuple
from typing import Any, Dict, List, Optional, Sequence

from mace import codes

SCHEMA = "mace.codes.list/2"
DEV_STATUS = "development fake (never submitted or stored)"
EMPTY = "—"
_OFFERED = ("supported", "experimental")
#: the text form's words for a method class
METHOD_WORDS = {"dft": "DFT", "hf": "Hartree-Fock", "forcefield": "force fields",
                "mlip": "machine-learned potentials", "semiempirical": "semiempirical methods"}
HEAD = "Calculation codes in this installation"

#: one field of a row: its JSON key, its text header and ``value(entry, backend, reason) -> str``, where
#: ``backend`` is None and ``reason`` the ``CodeUnavailable`` text when the code cannot be loaded
Column = namedtuple("Column", "key header value")


def _caps(backend: Any) -> Any:
    return None if backend is None else backend.capabilities


def _offered(table: Any) -> List[Any]:
    """The values of an accepts table that are offered (supported or experimental), in table order."""
    return [v for v, (status, _) in table.items() if status in _OFFERED]


def _join(values: Sequence[str]) -> str:
    return ", ".join(values) or EMPTY


def calc_kinds(backend: Any) -> List[str]:
    """The calculation kinds ``backend`` runs, in its table order: offered entries of ``calc_kinds``
    that are registered kinds (an entry that is not a kind, such as CRYSTAL's Setup-only groups, is
    never offered by ``options()``)."""
    from mace.core.calc_types import KINDS
    caps = backend.capabilities
    return [k for k in _offered(caps.calc_kinds) if k in KINDS]


def _status(entry: Any, backend: Any, reason: Optional[str]) -> str:
    if entry.dev:
        return DEV_STATUS if reason is None else "%s: %s" % (DEV_STATUS, reason)
    return "available" if reason is None else reason


def _reference(entry: Any, backend: Any, reason: Optional[str]) -> str:
    caps = _caps(backend)
    return caps.versions.reference if caps is not None and caps.versions is not None else EMPTY


def _installed(entry: Any, backend: Any, reason: Optional[str]) -> str:
    from mace.codes import versions
    return versions.installed_text(entry.name)


def _kinds_text(entry: Any, backend: Any, reason: Optional[str]) -> str:
    if backend is None:
        return EMPTY
    status = dict(backend.capabilities.calc_kinds)
    return _join(["%s (experimental)" % k if status[k][0] == "experimental" else k
                  for k in calc_kinds(backend)])


def _method_classes(entry: Any, backend: Any, reason: Optional[str]) -> str:
    caps = _caps(backend)
    return EMPTY if caps is None else _join([str(c) for c in _offered(caps.method_classes)])


def _periodicity(entry: Any, backend: Any, reason: Optional[str]) -> str:
    caps = _caps(backend)
    dims = [] if caps is None else sorted(_offered(caps.periodicities))
    if not dims:
        return EMPTY
    if len(dims) > 1 and dims == list(range(dims[0], dims[-1] + 1)):
        return "%dD-%dD" % (dims[0], dims[-1])
    return _join(["%dD" % d for d in dims])


def _domain(entry: Any, backend: Any, reason: Optional[str]) -> str:
    caps = _caps(backend)
    return EMPTY if caps is None else _join(sorted(caps.domain))


def _facets(entry: Any, backend: Any, reason: Optional[str]) -> str:
    from mace.codes.base import FACET_NAMES
    caps = _caps(backend)
    return EMPTY if caps is None else _join([f for f in FACET_NAMES if f in caps.facets])


COLUMNS = (
    Column("name", "name", lambda e, b, r: e.name),
    Column("label", "label", lambda e, b, r: e.label),
    Column("status", "status", _status),
    Column("reference", "reference version", _reference),
    Column("installed", "installed version", _installed),
    Column("calc_kinds", "calculation kinds", _kinds_text),
    Column("method_classes", "method classes", _method_classes),
    Column("periodicity", "periodicity", _periodicity),
    Column("domain", "domain", _domain),
    Column("facets", "facets", _facets),
    Column("product_name", "product name", lambda e, b, r: e.display_name),
    Column("category", "category", lambda e, b, r: e.category or EMPTY),
    Column("category_label", "category heading", lambda e, b, r: codes.category_label(e.category) or EMPTY),
    Column("scope", "scope", lambda e, b, r: _join(e.scope)),
)
def _typed(entry: Any, backend: Any, reason: Optional[str], ctx: Any = None) -> Dict[str, Any]:
    """The values of ``mace.codes.list/2`` (``TYPED``): lists for lists, None for none. Each stands beside the
    ``/1`` key it replaces (``TYPED``' second field), which keeps its name and its string; ``features`` (the counts
    of ``versions.feature_rows`` under ``ctx``, None without a version table) replaces none."""
    from mace.codes import versions
    caps = _caps(backend)
    inst = versions.installed(entry.name)
    status = dict(caps.calc_kinds) if caps is not None else {}
    kinds = calc_kinds(backend) if backend is not None else []
    feats = versions.feature_rows(entry.name, ctx) if backend is not None else []
    return {
        "loads": reason is None,
        "unavailable_reason": reason,
        "reference_version": caps.versions.reference if caps is not None and caps.versions is not None else None,
        "installed_version": None if inst is None else {"version": inst.version, "source": inst.source,
                                                        "module": inst.module},
        "calc_types": kinds,
        "experimental_calc_types": [k for k in kinds if status[k][0] == "experimental"],
        "methods": [] if caps is None else [str(c) for c in _offered(caps.method_classes)],
        "dimensions": [] if caps is None else sorted(_offered(caps.periodicities)),
        "category_heading": codes.category_label(entry.category) or None,
        "scopes": list(entry.scope),
        "features": versions.feature_counts(feats) if feats else None,
    }


#: the typed keys of ``mace.codes.list/2`` and the ``/1`` key each replaces (kept, with its string, until its
#: readers move; None: a key ``/2`` added)
TYPED = (("loads", "status"), ("unavailable_reason", "status"), ("reference_version", "reference"),
         ("installed_version", "installed"), ("calc_types", "calc_kinds"),
         ("experimental_calc_types", "calc_kinds"), ("methods", "method_classes"), ("dimensions", "periodicity"),
         ("category_heading", "category_label"), ("scopes", "scope"), ("features", None))
OTHER_HEADING = "Other codes"                # the heading of listed codes without a category (development fakes)
FEATURES_SCHEMA = "mace.codes.features/1"
#: the "Features:" line's words for the counts of ``versions.feature_counts``, in its order
COUNT_WORDS = (("validated", "validated"), ("checked", "checked"), ("untested", "untested"),
               (("needs_version", "not_in_build"), "not available on this build"))
#: the line under a code's versions when its statuses are the reference version's (no version known, or that one)
NO_VERSION = "Status here is for the reference version: no installed version is known."
IS_REFERENCE = "Status here is for the reference version, which is the installed one."
NO_TABLE = "MACE has no version table for %s."


def rows(*, ctx: Any = None) -> List[Dict[str, Any]]:
    """One row per listed code, in registration order: the ``/1`` strings of ``COLUMNS``, then the typed values
    of ``TYPED``. ``ctx`` (an ``OfferContext``) decides the dev entries as ``options()`` does (``include_dev``;
    None follows the registry) and, with the site record (``versions.offer_context``), the installed versions the
    feature counts read; hidden codes are never listed."""
    from mace.codes import versions
    include_dev = None if ctx is None else ctx.include_dev
    ctx = versions.offer_context(ctx)
    out = []
    for name in codes.names(include_dev=include_dev):
        entry = codes.entry(name)
        backend, reason = None, None
        try:
            backend = codes.get(name)
        except codes.CodeUnavailable as exc:
            reason = exc.reason
        row: Dict[str, Any] = {c.key: str(c.value(entry, backend, reason)) for c in COLUMNS}
        row.update(_typed(entry, backend, reason, ctx))
        out.append(row)
    return out


def _dims_text(dims: Sequence[int]) -> str:
    """"0D to 3D", "3D", "2D and 3D", "0D, 1D and 3D"."""
    names = ["%dD" % d for d in dims]
    if len(dims) > 2 and list(dims) == list(range(dims[0], dims[-1] + 1)):
        return "%s to %s" % (names[0], names[-1])
    return names[0] if len(names) == 1 else "%s and %s" % (", ".join(names[:-1]), names[-1])


def _what(row: Dict[str, Any]) -> str:
    """A code's first line after its name (under its category heading): its methods in words ("DFT,
    Hartree-Fock"), why it cannot be loaded, or what a development fake is."""
    if not row["loads"] or row["category"] == EMPTY:
        return row["status"]
    return ", ".join(METHOD_WORDS.get(m, m) for m in row["methods"]) or row["category_heading"] or ""


def text(listed: List[Dict[str, Any]]) -> str:
    """The listing as text: a header line, then one heading per category that has a listed code (in
    ``codes.CATEGORIES`` order, codes without one last under ``OTHER_HEADING``), and under it per code its
    product name, name and scope with its methods, and the lines "Installed:", "Reference:" and "Runs:
    <calculation types> on <dimensions> structures". Each line is wrapped for the terminal (``ui.wrap``: a pipe
    gets it whole)."""
    from mace.utils import ui

    def line(head: str, rest: str) -> str:
        return head + ui.wrap(rest, indent=len(head))

    lines = [HEAD]
    order = [key for key, _ in codes.CATEGORIES] + [EMPTY]
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in listed:
        groups.setdefault(row["category"] if row["category"] in order else EMPTY, []).append(row)
    for key in order:
        if key not in groups:
            continue
        lines += ["", OTHER_HEADING if key == EMPTY else codes.category_label(key)]
        for i, row in enumerate(groups[key]):
            if i:
                lines.append("")
            tag = row["name"] if not row["scopes"] else "%s, %s" % (row["name"], ", ".join(row["scopes"]))
            lines.append(line("  ", "%s (%s): %s" % (row["product_name"], tag, _what(row))))
            if not row["loads"]:
                continue
            lines.append(line("    Installed: ", row["installed"]))
            lines.append(line("    Reference: ", row["reference_version"] or "none"))
            if row["calc_types"]:
                kinds = ["%s (experimental)" % k if k in row["experimental_calc_types"] else k
                         for k in row["calc_types"]]
                dims = " on %s structures" % _dims_text(row["dimensions"]) if row["dimensions"] else ""
                lines.append(line("    Runs: ", ", ".join(kinds) + dims))
            if row["features"]:
                lines.append(line("    Features: ", "%s (mace codes %s)" % (_counts_text(row["features"]),
                                                                          row["name"])))
    if not listed:
        lines += ["", "  none"]
    return "\n".join(lines)


def _counts_text(counts: Dict[str, int]) -> str:
    """"19 validated, 22 untested": the counts of ``COUNT_WORDS`` that are not 0."""
    out = []
    for keys, word in COUNT_WORDS:
        n = sum(counts[k] for k in ((keys,) if isinstance(keys, str) else keys))
        if n:
            out.append("%d %s" % (n, word))
    return ", ".join(out)


def _listing_order(listed: List[Dict[str, Any]]) -> List[str]:
    """The names of ``listed`` in the order ``text`` prints them (by category, codes without one last)."""
    order = [key for key, _ in codes.CATEGORIES] + [EMPTY]
    return [r["name"] for key in order for r in listed
            if (r["category"] if r["category"] in order else EMPTY) == key]


def _width() -> Optional[int]:
    """The columns a feature table is wrapped to: the terminal's, 79 at most; None when stdout is not a
    terminal (a pipe gets each row whole)."""
    try:
        if not sys.stdout.isatty():
            return None
        return min(79, os.get_terminal_size(sys.stdout.fileno()).columns)
    except (AttributeError, OSError, ValueError):
        return None


def feature_doc(code: str, ctx: Any) -> Dict[str, Any]:
    """``mace codes CODE --json``: ``{"schema": FEATURES_SCHEMA, "code", "installed", "reference", "rows"}``, the
    rows of ``versions.feature_rows`` under ``ctx``."""
    from mace.codes import versions
    try:
        table = codes.get(code).capabilities.versions
    except codes.CodeUnavailable:
        table = None
    return {"schema": FEATURES_SCHEMA, "code": code, "installed": ctx.versions.get(code),
            "reference": None if table is None else table.reference,
            "rows": versions.feature_rows(code, ctx) if table is not None else []}


def feature_text(code: str, ctx: Any) -> str:
    """``mace codes CODE``: the code's product name and name, its installed and reference versions (and, when
    the statuses are the reference version's, why), then one table per group of ``versions.feature_rows`` with the
    columns Feature, Status here and Note; a group without rows is left out. Wrapped at ``_width()``."""
    from mace.codes import base, versions
    from mace.utils import ui
    width = _width()

    def line(head: str, rest: str) -> str:
        return head + (rest if width is None else ui.wrap(rest, indent=len(head), width=width))

    head = "%s (%s)" % (codes.entry(code).display_name, code)
    try:
        backend = codes.get(code)
    except codes.CodeUnavailable as exc:
        return "\n".join([head, line("  ", exc.reason)])
    table = backend.capabilities.versions
    lines = [head,
             line("  Installed: ", versions.installed_text(code)),
             line("  Reference: ", table.reference if table is not None else "none")]
    rows_ = versions.feature_rows(code, ctx)
    if not rows_:
        return "\n".join(lines + [line("  ", NO_TABLE % codes.entry(code).label)])
    inst = ctx.versions.get(code)
    if inst is None:
        lines.append(line("  ", NO_VERSION))
    elif base._key(backend, inst) == base._key(backend, table.reference):
        lines.append(line("  ", IS_REFERENCE))
    for group in versions.FEATURE_GROUPS:
        cells = [("Feature", "Status here", "Note")] + [(r["feature"], r["status"], r["note"]) for r in rows_
                                                        if r["group"] == group]
        if len(cells) == 1:
            continue
        fw = max(len(c[0]) for c in cells)
        sw = max(len(c[1]) for c in cells)
        lines += ["", group]
        for feature, status, note in cells:
            head = "  %-*s  %-*s  " % (fw, feature, sw, status)
            lines.append(line(head, note) if note else head.rstrip())
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    from mace.utils import helpfmt
    names = ", ".join(codes.names())
    p = argparse.ArgumentParser(
        prog="mace codes",
        description="mace codes: the calculation codes in this installation, their versions and\n"
                    "what each can run (calculation types on which structures).\n"
                    "mace codes CODE: what this build of CODE runs, feature by feature.",
        epilog="Examples:\n  mace codes\n  mace codes --json\n  mace codes qe\n  mace codes --features",
        formatter_class=helpfmt.MaceHelpFormatter)
    p.add_argument("code", nargs="?", metavar="CODE",
                   help="show what this build of CODE runs, feature by feature (%s)" % names)
    p.add_argument("--features", action="store_true",
                   help="show every code's features in one output")
    what = p.add_mutually_exclusive_group()
    what.add_argument("--list", action="store_true", help="list the codes as text (the default)")
    what.add_argument("--json", action="store_true",
                      help="the same as JSON (%s; with CODE or --features, %s)" % (SCHEMA, FEATURES_SCHEMA))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    from mace.codes import versions
    from mace.utils import ui
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.code is not None:
        known = codes.names()
        name = args.code.strip().lower()
        if name not in known:
            near = ui.nearest(name, known)
            msg = "mace codes: unknown code %r. %s." % (args.code, ("Nearest: " + ", ".join(near)) if near else
                                                       ("Codes: " + ", ".join(known)))
            print(ui.wrap(msg, stream=sys.stderr), file=sys.stderr)
            return 2
    ctx = versions.offer_context()
    listed = rows(ctx=ctx)
    if args.code is not None or args.features:
        if args.code is not None:
            names = [name]
        else:
            loads = {r["name"] for r in listed if r["features"]}
            names = [n for n in _listing_order(listed) if n in loads]
        if args.json:
            docs = [feature_doc(n, ctx) for n in names]
            print(json.dumps(docs[0] if args.code is not None else docs, indent=2))
        else:
            print("\n\n\n".join(feature_text(n, ctx) for n in names))
        return 0
    if args.json:
        print(json.dumps({"schema": SCHEMA, "codes": listed}, indent=2, sort_keys=True))
    else:
        print(text(listed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
