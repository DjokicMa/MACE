#!/usr/bin/env python3
"""Generate ``mace/codes/qe/dft_names.py``: the closed list of pw.x ``input_dft`` short names at qe-7.4.1
(QE_PARITY.md §2.6 F14, §4.1 item 4; PQ-A §1.5). Development tool, not shipped, not collected by pytest.

    python tests/tools/qe_dft_names.py --out mace/codes/qe/dft_names.py
    python tests/tools/qe_dft_names.py --source DIR --out mace/codes/qe/dft_names.py
    python tests/tools/qe_dft_names.py --check            # the names only, one per line, on stdout

Sources (tag ``qe-7.4.1``; fetched from GitLab, the GitHub mirror when GitLab refuses, or read from
``--source DIR`` holding ``qe_dft_list.f90`` and ``funct.f90``); each sha256 must equal ``SHA256`` or the
tool stops with exit code 2:

- ``XClib/qe_dft_list.f90``: every ``DATA dft_full(i)%name / '...' /`` and every ``%name2`` other than
  ``'none'`` (``'LDA'`` for ``PZ``);
- ``Modules/funct.f90``: the labels of the top-level ``SELECT CASE( TRIM(dftout) )`` block of
  ``set_dft_from_name`` (``BEEF``, the ``VDW-DF...`` family, ``RVV10``, ``RVV10-SCAN``), except a label whose
  whole body is ``CALL errore`` (the obsolete labels and the ones "not yet implemented").

Standard library only.
"""
import argparse
import hashlib
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

TAG = "qe-7.4.1"
FILES = {"qe_dft_list.f90": "XClib/qe_dft_list.f90", "funct.f90": "Modules/funct.f90"}
URLS = ("https://gitlab.com/QEF/q-e/-/raw/%s/{path}" % TAG,
        "https://raw.githubusercontent.com/QEF/q-e/%s/{path}" % TAG)
SHA256 = {"qe_dft_list.f90": "a1d9c58d9470ef026b81032210d6f9139c192674561565e14ef7f52e52e06f8c",
          "funct.f90": "164242ef075f762266ea1769683f2780ec668cbc02fc660867ced2eb5b4834e9"}

_DATA = re.compile(r"^\s*DATA\s+dft_full\(\s*\d+\s*\)%(name2?)\s*/\s*'([^']*)'\s*/", re.I)
_SELECT = re.compile(r"^\s*SELECT\s+CASE\s*\(", re.I)
_END_SELECT = re.compile(r"^\s*END\s*SELECT\b", re.I)
_CASE = re.compile(r"^\s*CASE\s*\((.*)\)\s*(?:!.*)?$", re.I)
_CASE_DEFAULT = re.compile(r"^\s*CASE\s+DEFAULT\b", re.I)


def fetch(name, source=None):
    """(text, where) of one source file; ``where`` is the URL or path read."""
    if source is not None:
        path = Path(source) / name
        return path.read_bytes(), str(path)
    last = None
    for url in URLS:
        url = url.format(path=FILES[name])
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                return resp.read(), url
        except (urllib.error.URLError, OSError) as exc:
            last = exc
    raise SystemExit("cannot fetch %s (%s); use --source DIR" % (name, last))


def full_names(text):
    out = []
    for line in text.splitlines():
        m = _DATA.match(line)
        if m and (m.group(1).lower() == "name" or m.group(2).strip().lower() != "none"):
            out.append(m.group(2).strip())
    return out


def _statements(lines):
    """The Fortran statements of ``lines`` (comments dropped, '&' continuations joined)."""
    out, cur = [], ""
    for line in lines:
        code = line.split("!", 1)[0].rstrip()
        if not code.strip():
            continue
        cur += " " + code.strip().lstrip("&").strip()
        if cur.endswith("&"):
            cur = cur[:-1]
            continue
        out.append(cur.strip())
        cur = ""
    if cur.strip():
        out.append(cur.strip())
    return out


def funct_labels(text):
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if re.match(r"^\s*SELECT\s+CASE\s*\(\s*TRIM\s*\(\s*dftout\s*\)\s*\)",
                                                             l, re.I))
    depth, groups, current = 0, [], None
    for line in lines[start:]:
        code = line.split("!", 1)[0]
        if _SELECT.match(code):
            depth += 1
            if depth == 1:
                continue
        elif _END_SELECT.match(code):
            depth -= 1
            if depth == 0:
                break
        if depth == 1 and (_CASE.match(code) or _CASE_DEFAULT.match(code)):
            m = _CASE.match(code)
            current = None if m is None else ([s.strip().strip("'\"") for s in m.group(1).split(",")], [])
            if current is not None:
                groups.append(current)
            continue
        if current is not None:
            current[1].append(line)
    out = []
    for labels, body in groups:
        stmts = _statements(body)
        if stmts and all(re.match(r"^CALL\s+errore\b", s, re.I) for s in stmts):
            continue
        out.extend(labels)
    return out


def names(texts):
    seen, out = set(), []
    for n in full_names(texts["qe_dft_list.f90"]) + funct_labels(texts["funct.f90"]):
        if n.upper() not in seen:
            seen.add(n.upper())
            out.append(n)
    return out


def module_text(found, where, digests):
    rows = []
    line = "   "
    for n in found:
        item = " %r," % n
        if len(line) + len(item) > 116:
            rows.append(line)
            line = "   "
        line += item
    rows.append(line)
    return '''"""The closed list of pw.x ``input_dft`` names MACE can check (QE_PARITY.md §2.6 F14; PQ-A §1.5).

Generated by ``tests/tools/qe_dft_names.py`` from tag ``{tag}``; do not edit by hand:

- {w0}
  sha256 {d0}
- {w1}
  sha256 {d1}

``PW_DFT_SHORT_NAMES`` holds every ``dft_full(i)%name`` of ``XClib/qe_dft_list.f90``, every ``%name2`` other than
``'none'``, and the labels of the top-level ``SELECT CASE( TRIM(dftout) )`` block of ``Modules/funct.f90``
except the ones whose whole body is ``CALL errore`` (obsolete labels, "functional not yet implemented"):
{n} names. ``LIBXC_RE`` matches the libxc form ``XC-000I-000I-430L-000I-000I-000I`` (QE.md E3).

The list is closed: a component name (``dft_LDAx_name`` ... of ``qe_dft_list.f90``) or a '+'-joined string of
components is refused with R31, because pw.x would accept it silently as a broken functional. Stdlib only.
"""
import re
from typing import Optional

#: R31 (QE.md Q18): an ``input_dft`` outside the closed list
R31 = "{{name}} is not a pw.x functional name MACE can check: pw.x would accept it silently as a broken functional"

PW_DFT_SHORT_NAMES = frozenset((
{rows}
))

LIBXC_RE = re.compile(r"^XC(?:-\\d{{3}}[IL]){{6}}$", re.I)

_UPPER = frozenset(n.upper() for n in PW_DFT_SHORT_NAMES)


def check_input_dft(name: str) -> Optional[str]:
    """``None`` for a name pw.x 7.4.1 knows (case-insensitive, as pw.x reads it) or a libxc ``XC-...`` string,
    else R31 with the name."""
    text = name.strip() if isinstance(name, str) else ""
    if text and (text.upper() in _UPPER or LIBXC_RE.match(text)):
        return None
    shown = (text or repr(name))[:60]
    return R31.format(name=shown)
'''.format(tag=TAG, w0=where["qe_dft_list.f90"], d0=digests["qe_dft_list.f90"], w1=where["funct.f90"],
           d1=digests["funct.f90"], n=len(found), rows="\n".join(rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", help="folder holding qe_dft_list.f90 and funct.f90 (else fetch)")
    ap.add_argument("--out", help="write the module here")
    ap.add_argument("--check", action="store_true", help="print the names, one per line")
    args = ap.parse_args(argv)
    texts, where, digests = {}, {}, {}
    for name in FILES:
        raw, src = fetch(name, args.source)
        digest = hashlib.sha256(raw).hexdigest()
        if digest != SHA256[name]:
            print("%s: sha256 %s, expected %s (stop)" % (src, digest, SHA256[name]), file=sys.stderr)
            return 2
        texts[name] = raw.decode("utf-8", errors="replace")
        where[name] = src if src.startswith("http") else "%s/%s (a copy, same sha256)" % (TAG, FILES[name])
        digests[name] = digest
    found = names(texts)
    if args.check:
        print("\n".join(found))
    if args.out:
        Path(args.out).write_text(module_text(found, where, digests), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
