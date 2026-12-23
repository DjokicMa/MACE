#!/usr/bin/env python3
"""Generate ``mace/codes/qe/keys.py``: the pw.x key rows PQ-A's curated table does not cover (QE.md QC5, D40;
QE_PARITY.md §1.1, §3.4; PQ-B2 §1.5). Development tool, not shipped, not collected by pytest.

    python tests/tools/qe_keys.py --out mace/codes/qe/keys.py          # fetch the .def at the tag
    python tests/tools/qe_keys.py --source FILE --out mace/codes/qe/keys.py
    python tests/tools/qe_keys.py --check     # offline: regenerate from the reviewed copy, compare byte for byte
    python tests/tools/qe_keys.py --counts    # the parse counts only
    python tests/tools/qe_keys.py --source FILE --runs tests/data/qe_input_pw_runs.bin    # for test_qe_key_help.py

Source: ``PW/Doc/INPUT_PW.def`` at tag ``qe-7.4.1`` (GitLab raw, the GitHub mirror when GitLab refuses, or
``--source FILE``); its sha256 must equal ``SHA256`` (the reviewed copy FIX-W15 cited) or the tool stops with
exit code 2. ``--check`` without ``--source`` reads the reviewed copy: ``$MACE_QE_INPUT_PW_DEF`` when set, else
``<worktree>/../crt-c-w15/qe741/INPUT_PW.def``.

What it parses (the helpdoc Tcl form; a braced word is one argument, a command ends at a line break outside
braces, ``#`` lines are comments): every ``var``, ``dimension`` and ``multidimension`` name and every name of a
``vargroup`` inside the seven namelists, at any depth outside text bodies (``tgdiis_step`` sits inside
``bfgs_ndim``'s body at 7.4.1, a missing brace QE_PARITY §1.1 notes), with its type, default and ``opt -val``
values (the first value of an ``opt`` canonical, the rest its aliases); every card and each value of its
``flag … enum`` (``HUBBARD``'s ``set Hflags`` list).

What it writes: ``ALL_NAMES`` (every namelist name, in .def order), ``ALL_CARD_ROWS`` (each card, then each
card option), and ``ROWS``, one row per name or card PQ-A's ``_G_ROWS``/``_L_ROWS``/``_P_ROWS`` do not cover,
tagged as QE_PARITY §1.1 tags it: ``L`` with the id of its ``capabilities`` text for a name tied to what MACE
does not run (``TAG_L``, every ``&FCP`` and ``&RISM`` name, ``TAG_L_CARD``), else ``O`` (an expert override, D40;
§1.1's ``G`` names PQ-A left uncurated, ``esm_*`` and ``diago_*``, are overrides too). No §1.1 ``P`` name is
uncovered. A name or card PQ-A curated is never generated (no O row duplicates a G key); a card option is covered
by its card's row (``key_row``'s fallback). An O row's sentence is MACE's own, from ``mace/codes/qe/key_help.py``
(INPUT_PW is GPL-2 text: none of its sentences is copied); an L row has none, and
``OWN_DEFAULTS`` words six defaults. ``--runs`` writes the hashes of the
.def's six-word runs, by which ``tests/test_qe_key_help.py`` finds copied text without holding it.

Standard library only (the curated rows are read from ``mace.codes.qe.schema`` of this checkout).
"""
import argparse
import hashlib
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TAG = "qe-7.4.1"
PATH = "PW/Doc/INPUT_PW.def"
URLS = ("https://gitlab.com/QEF/q-e/-/raw/%s/%s" % (TAG, PATH),
        "https://raw.githubusercontent.com/QEF/q-e/%s/%s" % (TAG, PATH))
SHA256 = "5df9455f8aa847097694990b9865775b9a25cf7fb2f2eb79190da73f4f3e9c62"
#: the reviewed copy: ``MACE_QE_INPUT_PW_DEF`` when set (REV-W17 finding 12: a clone outside the agents' scratch
#: folder has no sibling copy), else ``<worktree>/../crt-c-w15/qe741/INPUT_PW.def``
REVIEWED = Path(os.environ.get("MACE_QE_INPUT_PW_DEF") or REPO.parent / "crt-c-w15" / "qe741" / "INPUT_PW.def")
#: a run of this many words is copied text
RUN = 6
NAMELISTS = ("CONTROL", "SYSTEM", "ELECTRONS", "IONS", "CELL", "FCP", "RISM")
#: the namelists whose names can be expert overrides (QE.md D40); &FCP and &RISM go with lfcp and trism (L)
OVERRIDABLE = ("&CONTROL", "&SYSTEM", "&ELECTRONS", "&IONS", "&CELL")
_TEXT = {"info", "default", "defauls", "see", "label", "message", "status", "opt", "col", "row", "comment"}
_VARS = {"var", "dimension", "multidimension"}

# --- the tag of each name PQ-A does not cover (QE_PARITY.md §1.1, the "Tag" and "Axis" columns) ----------------
#: the ``&CONTROL``…``&CELL`` names QE_PARITY §1.1 tags L that PQ-A's rows do not list -> the id of their
#: ``mace.codes.qe.capabilities`` text, by the §1.1 "Axis" column: R28h MD (``iprint``: "when calculation=='md'"),
#: R28c the two-chemical-potential occupations (``twochem`` and its ``*_cond`` keys), R8 charge (the polaron
#: self-interaction correction, which needs a charged cell, and the grand-canonical SCF ``gcscf_*``), R28b DFT+U
#: (``dmft``: DMFT on the Hubbard projectors); ``OBSOLETE`` for INPUT_PW's "OBSOLETE - NO LONGER IMPLEMENTED"
TAG_L = {
    "wf_collect": "OBSOLETE", "lkpoint_dir": "OBSOLETE", "iprint": "R28h",
    "twochem": "R28c", "nbnd_cond": "R28c", "degauss_cond": "R28c", "nelec_cond": "R28c",
    "sic_gamma": "R8", "pol_type": "R8", "sic_energy": "R8",
    "lgcscf": "R8", "gcscf_mu": "R8", "gcscf_conv_thr": "R8", "gcscf_beta": "R8",
    "dmft": "R28b", "dmft_prefix": "R28b",
}
#: whole namelists QE_PARITY §1.1 tags L: they go with their switches (PQ-A's ``lfcp`` and ``trism`` rows)
TAG_L_NAMELIST = {"&FCP": "R28f", "&RISM": "R28e"}
#: cards no PQ-A row covers -> their text id (QE_PARITY §1.1 cards: ATOMIC_FORCES "External force per atom", L)
TAG_L_CARD = {"ATOMIC_FORCES": "R28n3"}
#: an L row's text for a name INPUT_PW calls obsolete (``mace.codes.qe.schema`` fills ``{key}``)
OBSOLETE = "{key} is obsolete in pw.x 7.4.1 (INPUT_PW: no longer implemented)"

#: the default of a refused key where INPUT_PW states it in words or conditions: MACE's own wording (GPL-2 text)
OWN_DEFAULTS = {
    "nbnd_cond": "collinear: nbnd - nelec/2; noncollinear: nbnd - nelec",
    "fcp_mass": "ESM: 5.D+6 over the cell's xy area; with RISM 5.D+4 over it",
    "rism3d_conv_thr": "1.D-5; with lgcscf 5.D-6",
    "rism3d_conv_level": "0.5 with laue_both_hands; without it 0.1, or 0.3 with lgcscf",
    "laue_buffer_right": "8.0 when laue_expand_right is positive, else -1.0",
    "laue_buffer_left": "8.0 when laue_expand_left is positive, else -1.0",
}


class Node:
    __slots__ = ("words", "body", "line")

    def __init__(self, words, body, line):
        self.words, self.body, self.line = words, body, line


def _strip_comments(text):
    return "\n".join("" if line.lstrip().startswith("#") else line for line in text.splitlines())


def _braced(text, i):
    """The end index (after the matching '}') of the braced word starting at text[i] == '{'."""
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return j + 1
    raise ValueError("unbalanced brace at offset %d" % i)


def _commands(text):
    """[(words, line)]: words are str, braced words ('{', inner text)."""
    out, i, n = [], 0, len(text)
    words, line = [], 1
    while i < n:
        ch = text[i]
        if ch in "\n;":                                 # ";" also ends a command: "default { 0.0 }; see { q2sigma }"
            if words:
                out.append((words, line))
                words = []
            i += 1
            continue
        if ch.isspace():
            i += 1
            continue
        if ch == "\\" and text[i + 1:i + 2] == "\n":
            i += 2
            continue
        if not words:
            line = text.count("\n", 0, i) + 1
        if ch == "{":
            j = _braced(text, i)
            words.append(("{", text[i + 1:j - 1]))
            i = j
            continue
        if ch == '"':
            j = text.index('"', i + 1) + 1
            words.append(text[i:j])
            i = j
            continue
        j = i
        while j < n and not text[j].isspace() and text[j] not in "{};":
            j += 1
        if j == i:                                     # a stray '}' (unbalanced text): skip it
            j = i + 1
        else:
            words.append(text[i:j])
        i = j
    if words:
        out.append((words, line))
    return out


def tree(text):
    """[Node]: each command, its last braced word parsed as its body (text bodies kept raw)."""
    out = []
    for words, line in _commands(text):
        if isinstance(words[0], tuple):
            continue
        body = None
        if isinstance(words[-1], tuple):
            raw = words[-1][1]
            words = words[:-1]
            body = raw if words[0] in _TEXT or words[0] in ("enum", "set") else tree(raw)
        out.append(Node(words, body, line))
    return out


def _clean(raw):
    return " ".join((raw or "").split())


def _opt_values(word):
    """The values of one ``opt -val`` argument: ``'a'`` or ``{'a', 'b'}`` -> ['a', 'b']."""
    raw = word[1] if isinstance(word, tuple) else word
    return [v.strip().strip("'").strip() for v in raw.split(",") if v.strip().strip("'").strip()]


def _arg(words, flag):
    for k, w in enumerate(words[:-1]):
        if w == flag:
            nxt = words[k + 1]
            return nxt[1] if isinstance(nxt, tuple) else nxt
    return None


def _var(node, where, name=None, type_=None):
    head = node.words[0]
    name = name or node.words[1]
    kind = _arg(node.words, "-type") or type_ or ""
    if head == "var" and kind == "" and len(node.words) > 2 and not node.words[2].startswith("-"):
        kind = node.words[2]                             # tgdiis_step: "var tgdiis_step LOGICAL {" (no -type)
    if head in ("dimension", "multidimension"):
        kind = "%s(%s:%s)" % (kind, _arg(node.words, "-start"), _arg(node.words, "-end"))
    default, values = None, []
    for sub in node.body or () if isinstance(node.body, list) else ():
        h = sub.words[0]
        if h in ("default", "defauls") and default is None:
            default = _clean(sub.body)
        elif h == "options" and isinstance(sub.body, list):
            for o in sub.body:
                if o.words[0] == "opt" and "-val" in o.words:
                    values.append(_opt_values(o.words[o.words.index("-val") + 1]))
    return {"key": name, "where": where, "type": kind.upper() if kind.islower() else kind, "default": default,
            "values": values, "line": node.line}


def _walk_namelist(nodes, where, out):
    for node in nodes:
        head = node.words[0]
        if head in _TEXT:
            continue
        if head in _VARS and len(node.words) > 1:
            out.append(_var(node, where))
            if isinstance(node.body, list):
                _walk_namelist([n for n in node.body if n.words[0] in _VARS | {"vargroup", "group"}], where, out)
        elif head == "vargroup":
            kind = _arg(node.words, "-type") or ""
            members = [n for n in node.body if n.words[0] == "var"]
            shared = Node(["var", "", "-type", kind], [n for n in node.body if n.words[0] != "var"], node.line)
            for m in members:
                row = _var(shared, where, name=m.words[1], type_=kind)
                row["line"] = m.line
                out.append(row)
        elif isinstance(node.body, list):
            _walk_namelist(node.body, where, out)


def _card_options(nodes, sets):
    for node in nodes:
        if node.words[0] == "set" and len(node.words) > 1:
            sets["$" + node.words[1]] = [v for v in re.split(r"[|\s]+", node.body or "") if v]
    for node in nodes:
        if node.words[0] == "flag" and isinstance(node.body, list):
            for sub in node.body:
                if sub.words[0] == "enum":
                    if sub.body is not None:
                        return [v for v in re.split(r"[|\s]+", sub.body) if v]
                    return list(sets.get(sub.words[1], []))
    return []


def parse(text):
    """(names, cards): every namelist name and every card with its options, in .def order."""
    names, cards = [], []
    top = tree(_strip_comments(text))
    for node in top:
        if node.words[0] != "&input_description" or not isinstance(node.body, list):
            continue
        for sub in node.body:
            if sub.words[0] == "namelist" and sub.words[1] in NAMELISTS:
                _walk_namelist(sub.body, "&" + sub.words[1], names)
            elif sub.words[0] == "card":
                cards.append({"card": sub.words[1], "options": _card_options(sub.body, {}), "line": sub.line})
    return names, cards


# --- the rows ---------------------------------------------------------------------------------------------------

def read_source(source=None, *, check=False):
    """(bytes, where): ``--source``, else the reviewed copy for ``--check``, else the tag's raw URL."""
    if source is None and check and REVIEWED.is_file():
        source = REVIEWED
    if source is not None:
        return Path(source).read_bytes(), str(source)
    last = None
    for url in URLS:
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                return resp.read(), url
        except (urllib.error.URLError, OSError) as exc:
            last = exc
    raise SystemExit("cannot fetch %s (%s); use --source FILE" % (PATH, last))


def words(text):
    """The words the copied-text test compares: lower-case runs of letters, digits and ``_``."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def run_hashes(text, allowed=frozenset()):
    """The first 8 bytes of the sha256 of each run of ``RUN`` words, as a set; a run of numbers and ``allowed`` names
    only is left out."""
    w = words(text)
    runs = (w[i:i + RUN] for i in range(len(w) - RUN + 1))
    return {hashlib.sha256(" ".join(run).encode("ascii")).digest()[:8] for run in runs
            if not all(x in allowed or x.isdigit() for x in run)}


def source_hashes(text, names, cards):
    """The run hashes of INPUT_PW.def, as written and without its ``@ref`` markup."""
    allowed = frozenset(n["key"].lower() for n in names) | frozenset(c["card"].lower() for c in cards)
    return run_hashes(text, allowed) | run_hashes(re.sub(r"@(?:ref|b|i|br)\b", " ", text), allowed)


def sentences(keys):
    """``mace/codes/qe/key_help.py``'s sentences; stops unless they are exactly those of ``keys`` (the O rows)."""
    sys.path.insert(0, str(REPO))
    from mace.codes.qe.key_help import KEY_HELP
    wrong = ["no sentence for %s" % k for k in keys if not KEY_HELP.get(k)]
    wrong += ["%s is not an O row" % k for k in KEY_HELP if k not in keys]
    if wrong:
        raise SystemExit("mace/codes/qe/key_help.py: " + "; ".join(wrong))
    return KEY_HELP


def _kinds(where):
    return ("OPT",) if where in ("&IONS", "&CELL") else ("SP", "OPT")


def rows(names, cards, curated):
    """The generated rows: (key, where, type, default, choices, info, calc kinds, tag, refusal id)."""
    covered = {k for k, v in curated if v is None}
    refusal = {n["key"]: TAG_L_NAMELIST.get(n["where"]) or TAG_L.get(n["key"]) for n in names}
    own = sentences([n["key"] for n in names if n["key"] not in covered and refusal[n["key"]] is None])
    out = []
    for n in names:
        if n["key"] in covered:
            continue
        rid = refusal[n["key"]]
        choices = tuple(v for vals in n["values"] for v in vals) if n["type"] == "CHARACTER" else ()
        default = OWN_DEFAULTS.get(n["key"], n["default"])
        out.append((n["key"], n["where"], n["type"], default, choices, "" if rid else own[n["key"]],
                    () if rid else _kinds(n["where"]), "L" if rid else "O", rid))
    for c in cards:
        if c["card"] in covered:
            continue
        rid = TAG_L_CARD[c["card"]]
        out.append((c["card"], "CARD:" + c["card"], "card", None, tuple(c["options"]), "", (), "L", rid))
    return out


def _curated():
    sys.path.insert(0, str(REPO))
    from mace.codes.qe import schema
    return {(r.key, r.value) for r in schema._G_ROWS + schema._L_ROWS + schema._P_ROWS}


def emit(names, cards, generated, where):
    """The text of ``mace/codes/qe/keys.py``."""
    n_opt = sum(len(c["options"]) for c in cards)
    tags = {t: sum(r[7] == t for r in generated) for t in "OL"}
    lines = [
        '"""The pw.x keys PQ-A\'s curated table does not cover: generated by ``tests/tools/qe_keys.py`` from',
        "``%s`` at ``%s`` (sha256 ``%s…``); do not edit (QE.md QC5, D40; QE_PARITY.md §1.1, §3.4;"
        % (PATH, TAG, SHA256[:12]),
        "PQ-B2 §1.5).",
        "",
        "``ALL_NAMES``: the %d namelist names of the .def; ``ALL_CARD_ROWS``: its %d cards and %d card options."
        % (len(names), len(cards), n_opt),
        "``ROWS``: %d rows (O %d, L %d), each ``(key, where, type, default, choices, info, calc kinds, tag, refusal)``,"
        % (len(generated), tags["O"], tags["L"]),
        "``info`` MACE's own sentence (edited in ``mace/codes/qe/key_help.py``; empty in an L row),",
        "``refusal`` the ``mace.codes.qe.capabilities`` id of an L row's text (``OBSOLETE``: this module's template);",
        "``mace.codes.qe.schema`` turns them into ``KeyRow``s and the O rows into the \"pw.x keys\" specs. No imports.",
        '"""',
        "",
        "SOURCE = %r" % ("%s@%s" % (PATH, TAG)),
        "SHA256 = %r" % SHA256,
        "OBSOLETE = %r" % OBSOLETE,
        "",
        "ALL_NAMES = (",
    ]
    lines += ["    (%r, %r)," % (n["where"], n["key"]) for n in names]
    lines += [")", "", "ALL_CARD_ROWS = ("]
    for c in cards:
        lines.append("    (%r, None)," % c["card"])
        lines += ["    (%r, %r)," % (c["card"], o) for o in c["options"]]
    lines += [")", "", "ROWS = ("]
    lines += ["    %r," % (r,) for r in generated]
    lines += [")", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source")
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--runs", metavar="FILE")
    a = ap.parse_args(argv)
    data, where = read_source(a.source, check=a.check or a.counts)
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        print("%s: sha256 %s, expected %s" % (where, digest, SHA256), file=sys.stderr)
        return 2
    names, cards = parse(data.decode("utf-8"))
    if a.runs:
        hashes = sorted(source_hashes(data.decode("utf-8"), names, cards))
        Path(a.runs).write_bytes(b"".join(hashes))
        print("wrote %d hashes to %s" % (len(hashes), a.runs))
        return 0
    generated = rows(names, cards, _curated())
    if a.counts:
        tags = {t: sum(r[7] == t for r in generated) for t in "OL"}
        print("source %s sha256 %s" % (where, digest))
        print("names %d cards %d card options %d card rows %d generated %d (O %d, L %d)"
              % (len(names), len(cards), sum(len(c["options"]) for c in cards),
                 len(cards) + sum(len(c["options"]) for c in cards), len(generated), tags["O"], tags["L"]))
        return 0
    text = emit(names, cards, generated, where)
    target = Path(a.out) if a.out else REPO / "mace" / "codes" / "qe" / "keys.py"
    if a.check:
        if target.read_bytes() != text.encode("utf-8"):
            print("%s differs from the generator's output" % target, file=sys.stderr)
            return 1
        print("%s reproduced byte for byte from %s" % (target, where))
        return 0
    with open(target, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("wrote %s from %s" % (target, where))
    return 0


if __name__ == "__main__":
    sys.exit(main())
