"""EPINET's periodic nets as an opt-in reference set and as topologies for PORMAKE.

EPINET (Euclidean Patterns in Non-Euclidean Tilings, The Australian National University) catalogs 14,645
3-periodic nets, ``sqc1`` to ``sqc14645``. Its record, "Periodic net records from the EPINET database: sqc1 to
sqc14645" (``RECORD_URL``, doi:10.25911/HQ20-MJ54), says: "This data is made available under the Creative Commons
License CC BY-NC-SA" (``LICENSE_TEXT``), so MACE never ships it: ``mace build setup epinet`` downloads the
record's ``snet-cgd-files.zip`` once, after the user's dated acknowledgment, checks it against the size and
SHA-256 pinned here, and unpacks its ``sqc<N>.cgd`` files into ``folder()`` with ``manifest.json`` written last.
Every result made with these nets is tagged "(non-commercial)" by the Builder.

One ``.cgd`` file holds the net three times: a ``PERIODIC_GRAPH`` block (the quotient graph: ``EDGES`` rows
``i j dx dy dz``, vertices from 1) and two ``CRYSTAL`` blocks, ``<id>_maximal`` and ``<id>_relaxed`` (``GROUP``,
``CELL``, ``ATOM <name> <cn> x y z``, ``EDGE x y z x y z``; rows after the first on continuation lines without
the keyword). That is not the RCSR form ``mace.analysis.rcsr.parse_cgd`` reads, hence ``read_cgd`` here.

Identification (``match``) compares coordination sequences (10 shells) as ``rcsr.match`` does, computed from the
graph alone. The full sequences of all 14,645 nets take about ten minutes, so the setup writes only a 3-shell
index (``references.json``: seconds), and a lookup computes the 10 shells of the nets that share the query's
3-shell sequences (at most a few dozen).

For PORMAKE, ``rcsr_style_cgd`` writes one embedding in the RCSR form its reader takes (``NAME``, ``GROUP``,
``CELL``, ``NODE``, ``EDGE``). EPINET writes the two-origin space groups in origin choice 2 and the rhombohedral
ones on hexagonal axes without saying so; PORMAKE's own topology files spell those settings out (``Fd-3m:2``,
``R-3m:H``), so the group is written that way, and the cell is scaled to RCSR's unit edge.

Standard library at module level; ``mace.analysis.topology`` (numpy) and ``mace.analysis.rcsr`` inside the
functions that need them.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = ["RECORD_URL", "DATA_URL", "ARCHIVE_URL", "ARCHIVE_NAME", "ARCHIVE_SHA256", "ARCHIVE_MD5", "ARCHIVE_BYTES",
           "ARCHIVE_DATE", "NETS", "DOI", "LICENSE", "LICENSE_URL", "LICENSE_TEXT", "RELATED", "CITATION", "SOURCE",
           "NET_URL", "MEMBER", "NET_ID", "ASSET_SCHEMA", "INDEX_SCHEMA", "INDEX_SHELLS", "SHELLS", "UA",
           "TWO_ORIGINS", "RHOMBOHEDRAL", "EMBEDDINGS", "EpinetError", "folder", "manifest", "read_cgd", "load",
           "ids", "reference", "references", "match", "pormake_group", "edge_lengths", "rcsr_style_cgd",
           "fetch", "build_index"]

# --- the record (read 2026-11-16) -------------------------------------------------------------------------
RECORD_URL = "https://researchdata.edu.au/periodic-net-records-sqc1-sqc14645/3879526"
DATA_URL = "https://datacommons.anu.edu.au/DataCommons/item/anudc:6420"
ARCHIVE_URL = "https://datacommons.anu.edu.au/DataCommons/rest/records/anudc:6420/data/snet-cgd-files.zip"
ARCHIVE_NAME = "snet-cgd-files.zip"
#: the archive as downloaded on 2026-11-16 (MD5 as the record lists it; Last-Modified 2025-11-05T12:00:20Z)
ARCHIVE_SHA256 = "5e2d8f36dee5e6816e86b50993b40a15ac104247f635620d3ef1be5f6a872fcd"
ARCHIVE_MD5 = "641f7e807de98a6d215947f695c2a5bb"
ARCHIVE_BYTES = 13464130
ARCHIVE_DATE = "2025-11-05"
NETS = 14645
DOI = "10.25911/HQ20-MJ54"
LICENSE = "CC-BY-NC-SA-4.0"
LICENSE_URL = "http://creativecommons.org/licenses/by-nc-sa/4.0/"
LICENSE_TEXT = ("This data is made available under the Creative Commons License CC BY-NC-SA. Details of the license "
                "can be found at http://creativecommons.org.au/licenses.")
#: the record's two related publications
RELATED = ("10.1107/S0108767308040592", "10.1016/j.solidstatesciences.2006.04.001")
CITATION = ("EPINET, Periodic net records from the EPINET database: sqc1 to sqc14645, The Australian National "
            "University (2025), doi:10.25911/HQ20-MJ54; Three-dimensional Euclidean nets from two-dimensional "
            "hyperbolic tilings: kaleidoscopic examples, Acta Cryst. A 65, 81-108 (2009), "
            "doi:10.1107/S0108767308040592; Towards enumeration of crystalline frameworks: the 2D hyperbolic "
            "approach, Solid State Sci. 8, 740-752 (2006), doi:10.1016/j.solidstatesciences.2006.04.001")
SOURCE = "EPINET"
NET_URL = "https://epinet.anu.edu.au/{net}"

#: the archive's net files (``snet-cgd-files/sqc<N>.cgd``); its ``__MACOSX/._sqc<N>.cgd`` members do not match
MEMBER = re.compile(r"^(.*/)?(sqc[0-9]+)\.cgd$")
NET_ID = re.compile(r"^sqc[1-9][0-9]*$")
#: manifest.json's schema (the Builder's fetched-asset manifests); EPINET's lists no ``files``: nothing is served
ASSET_SCHEMA = "mace.builder.assets/1"
INDEX_SCHEMA = "mace.epinet.index/1"
INDEX_SHELLS = 3
SHELLS = 10
UA = "mace-tool-builder-fetch"             # mace.builder.fetch.UA: no user, host or account name
EMBEDDINGS = ("relaxed", "maximal")

#: the centrosymmetric groups with two origin choices (International Tables A; No. 68 under its old and new symbols,
#: Ccca and Ccce); EPINET writes origin choice 2
TWO_ORIGINS = frozenset({"Pnnn", "Pban", "Pmmn", "Ccca", "Ccce", "Fddd", "P4/n", "P42/n", "I41/a", "P4/nbm", "P4/nnc",
                         "P4/nmm", "P4/ncc", "P42/nbc", "P42/nnm", "P42/nmc", "P42/ncm", "I41/amd", "I41/acd",
                         "Pn-3", "Fd-3", "Pn-3n", "Pn-3m", "Fd-3m", "Fd-3c"})
RHOMBOHEDRAL = frozenset({"R3", "R-3", "R32", "R3m", "R3c", "R-3m", "R-3c"})

_CHUNK = 1 << 20


class EpinetError(Exception):
    """A setup step that cannot go on; the message is the reason shown (R-1: one sentence)."""


# --- where the nets are -------------------------------------------------------------------------------------

def folder() -> Path:
    """``<XDG_DATA_HOME or ~/.local/share>/mace-tool/builder/epinet``: the folder ``mace.builder.deps`` probes for
    ``manifest.json`` (its ``_data_dir()`` rule)."""
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return Path(base) / "mace-tool" / "builder" / "epinet"


def _dir(directory: Optional[Path]) -> Path:
    return Path(directory) if directory is not None else folder()


def manifest(directory: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """The fetched set's ``manifest.json``, or None (not fetched, unreadable or another schema)."""
    try:
        man = json.loads((_dir(directory) / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return man if isinstance(man, dict) and man.get("schema") == ASSET_SCHEMA and man.get("tool") == "epinet" else None


def ids(directory: Optional[Path] = None) -> List[str]:
    """The fetched nets' ids in number order."""
    d = _dir(directory) / "nets"
    found = [p.stem for p in d.glob("sqc*.cgd")] if d.is_dir() else []
    return sorted((x for x in found if NET_ID.match(x)), key=lambda x: int(x[3:]))


# --- EPINET's .cgd ------------------------------------------------------------------------------------------

_KEYWORDS = {"PERIODIC_GRAPH", "CRYSTAL", "ID", "NAME", "EDGES", "GROUP", "CELL", "ATOM", "NODE", "EDGE",
             "EDGE_CENTER", "END"}


def _keyword(tok: str) -> bool:
    return tok.upper() in _KEYWORDS or bool(re.match(r"^[A-Z][A-Z_]*$", tok))


def _rows(lines: Sequence[str]) -> Dict[str, List[List[str]]]:
    """A block's rows per keyword: each line is one row of its own keyword or, when it starts with a value, of the
    last keyword (Systre's continuation lines)."""
    out: Dict[str, List[List[str]]] = {}
    key = None
    for line in lines:
        tok = line.split("#")[0].split()
        if not tok:
            continue
        if _keyword(tok[0]):
            key, tok = tok[0].upper(), tok[1:]
            out.setdefault(key, [])
        if key is not None and tok:
            out[key].append(tok)
    return out


def _embedding(rows: Mapping[str, List[List[str]]]) -> Dict[str, Any]:
    cell = [float(x) for x in rows.get("CELL", [[]])[0]]
    atoms = [(str(r[0]), int(r[1]), tuple(float(x) for x in r[2:])) for r in rows.get("ATOM", []) if len(r) >= 4]
    edges = []
    for r in rows.get("EDGE", []):
        v = [float(x) for x in r]
        half = len(v) // 2
        edges.append((tuple(v[:half]), tuple(v[half:])))
    return {"id": rows.get("ID", [[""]])[0][0], "group": rows.get("GROUP", [[""]])[0][0], "cell": cell,
            "atoms": atoms, "edges": edges}


def read_cgd(text: str) -> Dict[str, Any]:
    """One EPINET ``.cgd`` file: ``{"id", "dims", "vertices", "edges", "embeddings"}``; ``edges`` are
    ``(i, j, (dx, dy, dz))`` with 0-based vertices (the file's minus one), ``dims`` the length of the
    translations (3 for EPINET's nets), ``embeddings`` ``{"maximal": {...}, "relaxed": {...}}`` with the blocks
    the file has (``id``, ``group``, ``cell``, ``atoms`` as ``(name, cn, (x, y, z))``, ``edges`` as two points).
    Raises ``ValueError`` for a file without a ``PERIODIC_GRAPH`` block."""
    blocks: List[Tuple[str, List[str]]] = []
    cur: Optional[Tuple[str, List[str]]] = None
    for line in text.splitlines():
        tok = line.split("#")[0].split()
        head = tok[0].upper() if tok else ""
        if cur is None:
            if head in ("PERIODIC_GRAPH", "CRYSTAL"):
                cur = (head, [])
        elif head == "END":
            blocks.append(cur)
            cur = None
        else:
            cur[1].append(line)
    graph = next((b for b in blocks if b[0] == "PERIODIC_GRAPH"), None)
    if graph is None:
        raise ValueError("no PERIODIC_GRAPH block")
    rows = _rows(graph[1])
    net_id = rows.get("ID", [[""]])[0][0]
    edges, dims = [], 0
    for r in rows.get("EDGES", []):
        if len(r) < 3:
            continue
        dims = len(r) - 2
        edges.append((int(r[0]) - 1, int(r[1]) - 1, tuple(int(x) for x in r[2:])))
    n = max((max(u, v) for u, v, _ in edges), default=-1) + 1
    embeddings = {}
    for kind, lines in blocks:
        if kind != "CRYSTAL":
            continue
        emb = _embedding(_rows(lines))
        name = emb["id"].rsplit("_", 1)[-1] if "_" in emb["id"] else "crystal"
        embeddings.setdefault(name, emb)
    return {"id": net_id, "dims": dims, "vertices": n, "edges": edges, "embeddings": embeddings}


def load(net: str, directory: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """A fetched net by id (``read_cgd`` of ``<folder>/nets/<id>.cgd``), or None when it is not there."""
    if not NET_ID.match(str(net)):
        return None
    try:
        text = (_dir(directory) / "nets" / f"{net}.cgd").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return read_cgd(text)


# --- coordination sequences ----------------------------------------------------------------------------------

def _graph(net: Mapping[str, Any]):
    from .topology import PeriodicNet
    return PeriodicNet(net["vertices"], net["edges"])


def _sequences(net: Mapping[str, Any], shells: int) -> List[Tuple[int, ...]]:
    g = _graph(net)
    return [tuple(g.coordination_sequence(v, shells)) for v in range(g.n)]


def _key(seqs: Iterable[Sequence[int]], shells: int = INDEX_SHELLS) -> Tuple[Tuple[int, ...], ...]:
    return tuple(sorted({tuple(s[:shells]) for s in seqs}))


def reference(net: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """A net as ``rcsr.match`` takes a reference: ``{"name", "dims", "cn", "cs", "td10", "source", "url"}``, one
    ``cs`` per distinct coordination sequence of its vertices (10 shells, from the graph); None for a net that is
    not 3-periodic."""
    if net.get("dims") != 3 or not net.get("vertices"):
        return None
    from .topology import td10
    count: Dict[Tuple[int, ...], int] = {}
    for s in _sequences(net, SHELLS):
        count[s] = count.get(s, 0) + 1
    classes = sorted(({"cs": list(s), "cn": s[0], "count": c} for s, c in count.items()),
                     key=lambda g: (g["cn"], g["cs"]))
    return {"name": net["id"], "dims": 3, "cn": [g["cn"] for g in classes], "cs": [g["cs"] for g in classes],
            "td10": td10(classes), "source": SOURCE, "url": NET_URL.format(net=net["id"])}


def _index(directory: Optional[Path] = None) -> Dict[str, List[List[int]]]:
    try:
        data = json.loads((_dir(directory) / "references.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("schema") != INDEX_SCHEMA or data.get("shells") != INDEX_SHELLS:
        return {}
    return dict(data.get("nets") or {})


def references(vertex_classes: Optional[Sequence[Mapping[str, Any]]] = None,
               directory: Optional[Path] = None) -> List[Dict[str, Any]]:
    """The fetched nets as ``rcsr`` references (``reference``): those whose 3-shell sequences equal the
    ``vertex_classes``' (the candidates ``match`` compares), or every net when none are given (about ten minutes
    for all 14,645)."""
    index = _index(directory)
    if vertex_classes is not None:
        want = [list(k) for k in _key(c["cs"] for c in vertex_classes)]
        names = [n for n, k in index.items() if k == want]
    else:
        names = list(index) or ids(directory)
    out = []
    for name in sorted(names, key=lambda x: int(x[3:]) if x[3:].isdigit() else 0):
        net = load(name, directory)
        ref = reference(net) if net is not None else None
        if ref is not None:
            out.append(ref)
    return out


def match(vertex_classes: Sequence[Mapping[str, Any]], dims: int = 3, limit: int = 3,
          directory: Optional[Path] = None) -> List[Dict[str, Any]]:
    """The EPINET nets whose set of coordination sequences (10 shells) equals the net's (``rcsr.match`` against
    EPINET's references), each with its page (``url``)."""
    from . import rcsr
    if int(dims) != 3 or not vertex_classes:
        return []
    refs = references(vertex_classes, directory)
    urls = {r["name"]: r["url"] for r in refs}
    found = rcsr.match(vertex_classes, dims=3, reference=refs, limit=limit)
    return [dict(m, url=urls.get(m["name"], "")) for m in found]


def build_index(directory: Optional[Path] = None, *, progress: Optional[Callable[[int, int], None]] = None
                ) -> Dict[str, Any]:
    """Write ``references.json``: every fetched 3-periodic net's distinct 3-shell coordination sequences."""
    d = _dir(directory)
    names = ids(d)
    nets: Dict[str, List[List[int]]] = {}
    for k, name in enumerate(names, start=1):
        net = load(name, d)
        if net is not None and net["dims"] == 3 and net["vertices"]:
            nets[name] = [list(s) for s in _key(_sequences(net, INDEX_SHELLS))]
        if progress is not None and (k % 1000 == 0 or k == len(names)):
            progress(k, len(names))
    data = {"schema": INDEX_SCHEMA, "shells": INDEX_SHELLS, "nets": nets}
    tmp = d / "references.json.tmp"
    tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, d / "references.json")
    return data


# --- the file PORMAKE reads ------------------------------------------------------------------------------------

def pormake_group(group: str, cell: Sequence[float]) -> str:
    """EPINET's GROUP as PORMAKE's topology files spell its setting: ``:2`` for the two-origin groups, ``:H`` or
    ``:R`` for the rhombohedral ones (hexagonal axes when γ is 120°)."""
    g = str(group)
    if ":" in g:
        return g
    if g in TWO_ORIGINS:
        return g + ":2"
    if g in RHOMBOHEDRAL:
        hexagonal = len(cell) >= 6 and abs(float(cell[5]) - 120.0) < 1e-3
        return g + (":H" if hexagonal else ":R")
    return g


def _num(x: float) -> str:
    return repr(float(x))


def edge_lengths(embedding: Mapping[str, Any]) -> List[float]:
    """The lengths of an embedding's ``EDGE`` rows (one per edge orbit) in its cell's units; empty for a cell that
    is not a 3D one."""
    import math
    cell = [float(x) for x in embedding["cell"]]
    if len(cell) < 6 or min(cell[:3]) <= 0:
        return []
    a, b, c = cell[:3]
    ca, cb, cg = (math.cos(math.radians(x)) for x in cell[3:6])
    sg = math.sin(math.radians(cell[5]))
    cy = (ca - cb * cg) / sg
    rows = ((a, 0.0, 0.0), (b * cg, b * sg, 0.0), (c * cb, c * cy, c * math.sqrt(max(0.0, 1 - cb * cb - cy * cy))))
    out = []
    for p, q in embedding["edges"]:
        d = [float(q[k]) - float(p[k]) for k in range(3)]
        out.append(math.sqrt(sum(sum(d[k] * rows[k][j] for k in range(3)) ** 2 for j in range(3))))
    return out


def rcsr_style_cgd(net: Mapping[str, Any], embedding: str = "relaxed") -> str:
    """One embedding of ``net`` as the RCSR-style ``.cgd`` PORMAKE's reader takes: ``CRYSTAL``, then ``NAME``,
    ``GROUP``, ``CELL`` on the next three lines, a ``NODE <name> <cn> x y z`` line per ``ATOM`` row (PORMAKE's
    node types are the NODE lines in this order), an ``EDGE`` line per ``EDGE`` row, ``END`` last. The cell is
    scaled so that the longest edge is 1, RCSR's unit edge: PORMAKE finds a net's edges from distances (a node
    within 0.5 of an edge's center, then the two nearest nodes within 0.7) and EPINET's cells are in their own
    units; PORMAKE scales the cell to the blocks afterwards. Raises ``KeyError`` when the file has no such
    embedding."""
    emb = net["embeddings"][embedding]
    lengths = [x for x in edge_lengths(emb) if x > 0]
    scale = 1.0 / max(lengths) if lengths else 1.0
    cell = [float(x) * scale for x in emb["cell"][:3]] + [float(x) for x in emb["cell"][3:]]
    lines = ["CRYSTAL", f"  NAME {net['id']}", f"  GROUP {pormake_group(emb['group'], emb['cell'])}",
             "  CELL " + " ".join(_num(round(x, 6)) for x in cell)]
    for name, cn, pos in emb["atoms"]:
        lines.append(f"  NODE {name} {int(cn)} " + " ".join(_num(x) for x in pos))
    for a, b in emb["edges"]:
        lines.append("  EDGE " + " ".join(_num(x) for x in tuple(a) + tuple(b)))
    lines.append("END")
    return "\n".join(lines) + "\n"


# --- the download --------------------------------------------------------------------------------------------

class _SameHost(urllib.request.HTTPRedirectHandler):
    """Redirects only to HTTPS on the same host (refused before it is followed), as mace.builder.fetch's."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old, new = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(newurl)
        if new.scheme != "https" or new.hostname != old.hostname:
            raise urllib.error.URLError("redirected to another host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str, timeout: float, allow_file: bool):
    scheme = urllib.parse.urlsplit(url).scheme
    if scheme == "file" and allow_file:
        return urllib.request.build_opener(urllib.request.FileHandler()).open(url, timeout=timeout)
    if scheme != "https":
        raise EpinetError(f"EPINET's archive address is not https: {url}")
    import ssl
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl.create_default_context()),
                                         _SameHost())
    return opener.open(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=timeout)


def _download(url: str, dest: Path, *, timeout: float, max_bytes: int, allow_file: bool) -> Tuple[str, int]:
    """``url`` into ``dest``: (SHA-256, bytes); more than ``max_bytes`` is refused."""
    h, n = hashlib.sha256(), 0
    try:
        with _open(url, timeout, allow_file) as resp, open(dest, "wb") as fh:
            while True:
                chunk = resp.read(_CHUNK)
                if not chunk:
                    break
                n += len(chunk)
                if n > max_bytes:
                    raise EpinetError(f"EPINET's archive is larger than {max_bytes / 10**6:g} MB "
                                      "(MACE_BUILDER_FETCH_MAX_MB); nothing was unpacked")
                h.update(chunk)
                fh.write(chunk)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise EpinetError(f"EPINET's archive could not be downloaded: HTTP {int(exc.code)}") from None
    except urllib.error.URLError as exc:
        reason = exc.reason if isinstance(exc.reason, str) else type(exc.reason).__name__
        raise EpinetError(f"EPINET's archive could not be downloaded: {reason}") from None
    except OSError as exc:
        raise EpinetError(f"EPINET's archive could not be downloaded: {exc.strerror or type(exc).__name__}") \
            from None
    return h.hexdigest(), n


def _safe(name: str) -> Optional[str]:
    """The net id of an archive member to unpack, or None (not a net file, an absolute path or a ``..`` part)."""
    m = MEMBER.match(name)
    if m is None or name.startswith(("/", "\\")) or ".." in re.split(r"[/\\]", name):
        return None
    return m.group(2) if NET_ID.match(m.group(2)) else None


def fetch(*, url: str = ARCHIVE_URL, sha256: str = ARCHIVE_SHA256, directory: Optional[Path] = None,
          out: Callable[[str], Any] = print, timeout: float = 60.0, max_bytes: int = 200 * 10**6,
          allow_file: bool = False) -> Dict[str, Any]:
    """Download EPINET's archive, check its SHA-256, unpack its net files into ``<directory>/nets`` and write
    ``references.json`` and then ``manifest.json``. Nothing is changed when the folder already holds the set with
    this checksum (``{"fetched": False}``); a failed step leaves the folder as it was (``EpinetError``)."""
    d = _dir(directory)
    man = manifest(d)
    if man is not None and man.get("sha256") == sha256 and (d / "nets").is_dir():
        return {"fetched": False, "nets": int(man.get("nets") or 0), "folder": str(d)}
    d.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".epinet-", dir=str(d.parent)))
    try:
        out(f"Downloading {url}" + (f" (about {ARCHIVE_BYTES / 10**6:.1f} MB)" if url == ARCHIVE_URL else ""))
        archive = work / ARCHIVE_NAME
        got, size = _download(url, archive, timeout=timeout, max_bytes=max_bytes, allow_file=allow_file)
        if got != sha256:
            raise EpinetError(f"EPINET's archive has SHA-256 {got}, not the pinned {sha256}; nothing was unpacked")
        out(f"SHA-256 {got}: as pinned ({size:,} bytes)")
        stage = work / "epinet"
        nets = stage / "nets"
        nets.mkdir(parents=True)
        written = 0
        try:
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    net = None if info.is_dir() else _safe(info.filename)
                    if net is None or (nets / f"{net}.cgd").exists():
                        continue
                    with z.open(info) as src, open(nets / f"{net}.cgd", "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    written += 1
        except zipfile.BadZipFile:
            raise EpinetError("EPINET's archive is not a zip file; nothing was unpacked") from None
        if not written:
            raise EpinetError("EPINET's archive holds no sqc<N>.cgd net file; nothing was unpacked")
        out(f"Unpacked {written:,} nets")
        t0 = time.monotonic()
        index = build_index(stage, progress=lambda k, n: out(f"  indexed {k:,} of {n:,} nets"))
        out(f"Indexed {len(index['nets']):,} nets ({INDEX_SHELLS} shells) in {time.monotonic() - t0:.0f} s")
        data = {"schema": ASSET_SCHEMA, "tool": "epinet", "version": ARCHIVE_DATE, "source": url, "sha256": got,
                "bytes": size, "nets": written, "license": LICENSE, "record": RECORD_URL, "doi": DOI}
        (stage / "manifest.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
        if d.exists():
            shutil.rmtree(d)
        os.replace(stage, d)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"fetched": True, "nets": written, "folder": str(d)}
