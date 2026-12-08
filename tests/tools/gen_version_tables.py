#!/usr/bin/env python3
"""Generate the per-code version tables ``mace/codes/<code>/versions.json`` (contracts/CODES.md §15, decision 50:
"generated from those checks, not guessed") and the tables of ``docs/versions.md``. Development tool, not shipped;
``tests/test_version_tables.py`` runs ``--check``.

    python tests/tools/gen_version_tables.py --check     # the committed tables equal what the sources give
    python tests/tools/gen_version_tables.py --write     # rewrite the tables and docs/versions.md's blocks

It reads only files in the repository (``--root``, default this checkout):

- ``tests/data/crystal17/VERDICTS.json``: CRYSTAL17 1.0.2's feature checks, one row per (feature, output);
- ``tests/data/code_versions/manual_rows.json``: what a manual marks as new in a version, the committed reference
  outputs that show a feature ran on the reference build, and the rows MACE's tables carried before;
- ``tests/data/qe/MANIFEST.json`` and its fixtures: the Quantum ESPRESSO builds the recorded runs used;
- ``tests/data/qe/versions/VERDICTS.json`` when it exists (the same schema as CRYSTAL17's): mapped like CRYSTAL's.

The rules (one per verdict; ``docs/versions.md`` shows them):

- ``supported`` -> ``calc_type:<feature>``: ``status`` "untested" (a version older than the check), ``status_at``
  {"17": "checked", "23": "validated"} (the checked version, then the reference, which ran the same deck);
- ``difference`` -> the same, with the reason's first clause (parentheses dropped, at most 80 characters) as note;
- ``refused`` -> the features the refusing input names (``REFUSING``), ``min_version`` the reference's major
  version; a refused row that names none of them stops the tool (no guess);
- ``untested`` -> no row.

A value a code offers on a version-checked axis (``OFFERED``: QE's functionals and spin modes, read from the product)
that no verdict row ran (each row's ``axes``; a method without its dispersion suffix) and no other source gives a
row gets a row ``untested``, validated from the reference, its evidence the offered list (ruling B12: "a feature
with no check on that version is offered with a 'not validated' note").

A feature several sources give gets one row: ``min_version``, ``status`` and each ``status_at`` version must agree
(else the tool stops), ``requires`` and ``evidence`` are joined, the first non-empty note is kept (verdicts first).
The output is deterministic: features sorted by id, ``status_at`` by version, ``requires`` and ``evidence`` sorted,
fixed key order, one space of indentation, a trailing newline.
"""
import argparse
import difflib
import hashlib
import json
import lzma
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = "mace.code_versions/1"
ROWS_SCHEMA = "mace.code_versions.rows/1"
CODES = ("crystal", "qe", "lammps")
#: the 100% reference of each code (decision 50): the exact build the reference outputs print
REFERENCES = {"crystal": "23 v1.0.1", "qe": "7.4.1", "lammps": "2Aug2023_update2"}
CRYSTAL17 = "tests/data/crystal17/VERDICTS.json"
QE_VERDICTS = "tests/data/qe/versions/VERDICTS.json"
QE_MANIFEST = "tests/data/qe/MANIFEST.json"
ROWS = "tests/data/code_versions/manual_rows.json"
DOCS = "docs/versions.md"
#: a verdict file per code: (source id, path, the version its checks ran on, the reference's version)
VERDICT_FILES = {"crystal": ("crystal17", CRYSTAL17, "17", "23"), "qe": ("qe_versions", QE_VERDICTS, None, "7.4.1")}
#: the input a refused verdict names -> the features it refuses (CRYSTAL17 has no SOLDEF2MSVP basis: the
#: sol-3c composite methods of the CRYSTAL23 manual, PDF p. 11, are the methods that use it)
REFUSING = {"BASISSET SOLDEF2MSVP": ("method:HFSOL3C", "method:PBESOL03C", "method:HSESOL3C")}
#: the Quantum ESPRESSO fixtures that ran on a build other than the reference, and what each shows
QE_CHECKS = (("F01_banner_72", "version detection from the pw.x banner (diamond PBE SCF)"),
             ("F01_banner_73", "version detection from the pw.x banner (diamond PBE SCF)"),
             ("F01_banner_731", "version detection from the pw.x banner (diamond PBE SCF)"),
             ("F11_nio_afm_72", "an antiferromagnetic NiO PBE SCF ran to completion and was read"))
FEATURE_KEYS = ("min_version", "status", "status_at", "requires", "note", "evidence")
NOTE_MAX = 80
LABELS = {"crystal": "CRYSTAL", "qe": "QE", "lammps": "LAMMPS"}


class SourceError(ValueError):
    """A source the rules cannot map without a guess, or two sources that disagree."""


def _read(root, rel):
    return json.loads((root / rel).read_text(encoding="utf-8"))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _text(path):
    """A committed output's text (``.xz`` unpacked; ``<name>.out`` also finds ``<name>.out.xz``)."""
    if not path.exists() and path.with_name(path.name + ".xz").exists():
        path = path.with_name(path.name + ".xz")
    data = lzma.decompress(path.read_bytes()) if path.suffix == ".xz" else path.read_bytes()
    return data.decode("utf-8", errors="replace")


def version_key(code, version):
    from mace import codes
    return tuple(codes.get(code).version_key(version))


def detect(code, text):
    from mace import codes
    return codes.get(code).detect_version(text)


def first_clause(reason):
    """A difference's note: the reason without its parentheses, to the first ";", then to the first ", " when
    that is still over ``NOTE_MAX`` characters."""
    text = re.sub(r"\s*\([^()]*\)", "", reason or "").strip()
    text = text.split(";")[0].strip()
    if len(text) > NOTE_MAX:
        text = text.split(", ")[0].strip()
    if len(text) > NOTE_MAX:
        raise SourceError("no clause of %r fits %d characters" % (reason, NOTE_MAX))
    return text


def _row_id(row):
    return "%s/%s" % (row["feature"], row["material"])


def verdict_rows(code, root):
    """[(feature id, fields, evidence)] from a code's verdict file (``VERDICT_FILES``), or [] without one."""
    if code not in VERDICT_FILES or not (root / VERDICT_FILES[code][1]).exists():
        return []
    sid, rel, checked, reference = VERDICT_FILES[code]
    data = _read(root, rel)
    if data.get("schema") != 1 or not isinstance(data.get("rows"), list):
        raise SourceError("%s: schema 1 with a rows list expected" % rel)
    out = []
    for row in data["rows"]:
        ev = ["%s:%s" % (sid, _row_id(row))]
        verdict = row.get("verdict")
        if verdict in ("supported", "difference"):
            at = row.get("version", checked)             # a file of checks on several versions names each row's
            if not at:
                raise SourceError("%s %s: the version the check ran on is not named" % (rel, _row_id(row)))
            fields = {"status": "untested", "status_at": {at: "checked", reference: "validated"}}
            if verdict == "difference":
                fields["note"] = first_clause(row.get("reason"))
            out.append(("calc_type:%s" % row["feature"], fields, ev))
        elif verdict == "refused":
            hits = [token for token in REFUSING if token in (row.get("reason") or "")]
            if len(hits) != 1:
                raise SourceError("%s %s: the refusing input is not one of %s" % (rel, _row_id(row), list(REFUSING)))
            out.extend((fid, {"min_version": reference}, ev) for fid in REFUSING[hits[0]])
        elif verdict != "untested":
            raise SourceError("%s %s: unknown verdict %r" % (rel, _row_id(row), verdict))
    return out


def _qe_functionals():
    from mace.codes.qe import capabilities
    return capabilities.offered_functionals()


def _qe_spin_modes():
    from mace import codes
    return sorted(codes.get("qe").capabilities.spin_modes)


#: per code, the offered lists of version-checked axes (``mace.codes.base.CHECKS``) whose values need a row:
#: (axis, the list's evidence id, the function that gives the values the product offers)
OFFERED = {"qe": (("method", "functionals", _qe_functionals), ("spin_mode", "spin_modes", _qe_spin_modes))}


def _ran(code, root):
    """{axis: values} the code's verdict rows ran (their ``axes``), a method without its dispersion suffix."""
    if code not in VERDICT_FILES or not (root / VERDICT_FILES[code][1]).exists():
        return {}
    from mace import codes
    dispersion = codes.get(code).capabilities.dispersion
    out = {}
    for row in _read(root, VERDICT_FILES[code][1])["rows"]:
        if row.get("verdict") not in ("supported", "difference"):
            continue
        for item in row.get("axes") or ():
            axis, _, value = item.partition(":")
            head, _, tail = value.rpartition("-")
            out.setdefault(axis, set()).add(head if axis == "method" and head and tail in dispersion else value)
    return out


def offered_rows(code, root, have):
    """[(feature id, fields, evidence)]: an ``untested`` row, validated from the reference, for each value ``OFFERED``
    lists that no verdict row ran and that has no row among ``have`` (the other sources' feature ids)."""
    out = []
    ran = _ran(code, root)
    for axis, list_id, values in OFFERED.get(code, ()):
        for value in values():
            fid = "%s:%s" % (axis, value)
            if fid not in have and value not in ran.get(axis, ()):
                out.append((fid, {"status": "untested", "status_at": {REFERENCES[code]: "validated"}},
                            ["offered:%s" % list_id]))
    return out


def manual_rows(code, root):
    """[(feature id, fields, evidence)] from ``manual_rows.json``'s rows of ``code``. A row ``untested`` on a
    version-checked axis (``OFFERED``) that names no version is validated from the reference, as ``offered_rows``
    writes the offered values (QC15: a note only below the reference; so a build newer than the reference reads
    the same for every value of the axis)."""
    data = _read(root, ROWS)
    if data.get("schema") != ROWS_SCHEMA:
        raise SourceError("%s: schema %s expected" % (ROWS, ROWS_SCHEMA))
    checked_axes = {axis for axis, _, _ in OFFERED.get(code, ())}
    out = []
    for row in data["rows"]:
        if row["code"] != code:
            continue
        for fid in row["features"]:
            axis, _, value = fid.partition(":")
            fields = dict(row["set"])
            if "note" in fields:
                fields["note"] = fields["note"].replace("{value}", value)
            if axis in checked_axes and fields.get("status") == "untested" and not fields.get("status_at"):
                fields["status_at"] = {REFERENCES[code]: "validated"}
            out.append((fid, fields, ["rows:%s" % row["id"]]))
    return out


def merge(code, contributions):
    """One feature row per id (the module docstring's rules)."""
    feats = {}
    for fid, fields, ev in contributions:
        f = feats.setdefault(fid, {"min_version": None, "status": None, "status_at": {}, "requires": set(),
                                   "note": "", "evidence": set()})
        for key in ("min_version", "status"):
            new = fields.get(key)
            if new is not None and f[key] is not None and new != f[key]:
                raise SourceError("%s %s: %s %r and %r disagree" % (code, fid, key, f[key], new))
            if new is not None:
                f[key] = new
        for v, s in fields.get("status_at", {}).items():
            if f["status_at"].get(v, s) != s:
                raise SourceError("%s %s: the status at %s is %r and %r" % (code, fid, v, f["status_at"][v], s))
            f["status_at"][v] = s
        f["requires"].update(fields.get("requires", ()))
        if not f["note"] and fields.get("note"):
            f["note"] = fields["note"]
        f["evidence"].update(ev)
    out = {}
    for fid in sorted(feats):
        f = feats[fid]
        if f["status"] is None:
            raise SourceError("%s %s: no source gives a status" % (code, fid))
        if len(f["note"]) > NOTE_MAX:
            raise SourceError("%s %s: the note is over %d characters" % (code, fid, NOTE_MAX))
        out[fid] = {"min_version": f["min_version"], "status": f["status"],
                    "status_at": dict(sorted(f["status_at"].items(), key=lambda kv: version_key(code, kv[0]))),
                    "requires": sorted(f["requires"]), "note": f["note"], "evidence": sorted(f["evidence"])}
    return out


def checks(code, root):
    """What ran on a version other than the reference: [{"version", "what", "evidence"}]."""
    if code == "crystal":
        data = _read(root, CRYSTAL17)
        rows = data["rows"]
        n = {v: sum(1 for r in rows if r["verdict"] == v) for v in ("supported", "difference", "refused", "untested")}
        first = next(r for r in rows if r.get("output"))
        version = detect("crystal", _text(root / "tests/data/crystal17" / first["output"]))
        what = ("%d calculation types of the example suite read the same and %d with a recorded difference; "
                "%d of its decks stop on BASISSET SOLDEF2MSVP; %d are untested (the deck they start from stopped)"
                % (n["supported"], n["difference"], n["refused"], n["untested"]))
        return [{"version": version, "what": what, "evidence": ["crystal17"]}]
    if code == "qe":
        fixtures = _read(root, QE_MANIFEST)["fixtures"]
        out = []
        for name, what in QE_CHECKS:
            pwo = root / "tests/data/qe" / name / ("%s.pwo" % name)
            if name not in fixtures or not pwo.exists():
                raise SourceError("%s: no fixture %s" % (QE_MANIFEST, name))
            out.append({"version": detect("qe", _text(pwo)), "what": what, "evidence": ["qe:%s" % name]})
        return out
    return []


def sources(code, root):
    rels = [("rows", ROWS)]
    if code == "crystal":
        rels.insert(0, ("crystal17", CRYSTAL17))
    if code == "qe":
        rels.insert(0, ("qe", QE_MANIFEST))
        if (root / QE_VERDICTS).exists():
            rels.insert(1, ("qe_versions", QE_VERDICTS))
    return [{"id": sid, "path": rel, "sha256": _sha(root / rel)} for sid, rel in rels]


def build(code, root=ROOT):
    """The table of ``code`` as the JSON object ``versions.json`` holds."""
    root = Path(root)
    found = verdict_rows(code, root) + manual_rows(code, root)
    features = merge(code, found + offered_rows(code, root, {fid for fid, _, _ in found}))
    return {"schema": SCHEMA, "code": code, "reference": REFERENCES[code], "floor": None,
            "sources": sources(code, root), "checks": checks(code, root), "features": features}


def dump(table):
    return json.dumps(table, indent=1, ensure_ascii=False) + "\n"


def table_path(code, root=ROOT):
    return Path(root) / "mace" / "codes" / code / "versions.json"


# ---------------------------------------------------------------- docs/versions.md
def _status_text(f):
    parts = [f["status"]] + ["%s from %s" % (s, v) for v, s in f["status_at"].items()]
    return "; ".join(parts)


def _differences_text(root):
    """CRYSTAL17's recorded differences in full (the table's note is the first clause)."""
    rows = [r for r in _read(root, CRYSTAL17)["rows"] if r["verdict"] == "difference"]
    def text(reason):                      # the record's own test ids are not reader text
        reason = re.sub(r"\s*\([^()]*listed change[^()]*\)", "", reason)
        return reason.replace("cm^-1", "cm\u207b\u00b9").rstrip(".")
    return ["- Difference on CRYSTAL 17, %s (%s): %s." % (r["feature"], r["material"], text(r["reason"]))
            for r in sorted(rows, key=_row_id)]


def render(table, root=ROOT):
    """The Markdown block of one code's table (``docs/versions.md`` holds it between its markers)."""
    code = table["code"]
    label = LABELS[code]
    lines = ["Reference: %s %s. Floor: %s." % (label, table["reference"], table["floor"] or "none"), "",
             "| Feature | Needs | Status | Build needs | Note |", "|---|---|---|---|---|"]
    for fid, f in table["features"].items():
        needs = "%s %s" % (label, f["min_version"]) if f["min_version"] else "-"
        build_needs = ", ".join("`%s`" % r for r in f["requires"]) or "-"
        lines.append("| `%s` | %s | %s | %s | %s |" % (fid, needs, _status_text(f), build_needs,
                                                       f["note"].replace("|", "\\|") or "-"))
    if table["checks"]:
        lines.append("")
        lines.extend("- Checked on %s %s: %s." % (label, c["version"], c["what"]) for c in table["checks"])
    if code == "crystal":
        lines.extend(_differences_text(Path(root)))
    return "\n".join(lines)


def _markers(code):
    return ("<!-- versions:%s begin (generated by tests/tools/gen_version_tables.py) -->" % code,
            "<!-- versions:%s end -->" % code)


def docs_blocks(text):
    """{code: the text between its markers} of ``docs/versions.md``."""
    out = {}
    for code in CODES:
        begin, end = _markers(code)
        i, j = text.find(begin), text.find(end)
        if i >= 0 and j > i:
            out[code] = text[i + len(begin):j].strip("\n")
    return out


def write_docs(text, tables, root=ROOT):
    for code in CODES:
        begin, end = _markers(code)
        i, j = text.find(begin), text.find(end)
        if i < 0 or j < i:
            continue
        text = text[:i + len(begin)] + "\n" + render(tables[code], root) + "\n" + text[j:]
    return text


# ---------------------------------------------------------------- the command
def _differences(code, want, path):
    if not path.exists():
        return ["%s: %s is missing" % (code, path)]
    try:
        have = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return ["%s: %s does not parse: %s" % (code, path, exc)]
    out = []
    for key in ("schema", "code", "reference", "floor", "sources", "checks"):
        if have.get(key) != want[key]:
            out.append("%s: %s differs" % (code, key))
    hf, wf = have.get("features") or {}, want["features"]
    for fid in sorted(set(hf) | set(wf)):
        if hf.get(fid) != wf.get(fid):
            out.append("%s: feature %s differs (committed %s, generated %s)"
                       % (code, fid, json.dumps(hf.get(fid)), json.dumps(wf.get(fid))))
    if not out and path.read_text(encoding="utf-8") != dump(want):
        out.append("%s: %s is not in the generated layout:\n%s" % (code, path, "".join(difflib.unified_diff(
            path.read_text(encoding="utf-8").splitlines(True), dump(want).splitlines(True)))))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="compare the committed tables with the sources")
    mode.add_argument("--write", action="store_true", help="rewrite the tables and docs/versions.md's blocks")
    ap.add_argument("--root", default=str(ROOT), help="the checkout whose sources and tables are read")
    args = ap.parse_args(argv)
    root = Path(args.root)
    try:
        tables = {code: build(code, root) for code in CODES}
    except (SourceError, KeyError, OSError) as exc:
        print("gen_version_tables: %s" % exc, file=sys.stderr)
        return 2
    if args.write:
        for code, table in tables.items():
            table_path(code, root).write_text(dump(table), encoding="utf-8")
        docs = root / DOCS
        if docs.exists():
            docs.write_text(write_docs(docs.read_text(encoding="utf-8"), tables, root), encoding="utf-8")
        return 0
    problems = [p for code, t in tables.items() for p in _differences(code, t, table_path(code, root))]
    for p in problems:
        print(p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
