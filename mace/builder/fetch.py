"""Fetch structures from open databases (BUILDER §15.3, BK76, BK110, BK112): COD, the PDB (RCSB), AlphaFold DB,
OQMD and the Materials Project, by id, and an element search of COD and OQMD.

Every request goes through one function, ``_open(request, timeout)``, over HTTPS to a host of ``HOSTS`` (the first
host of each component is its ``deps`` probe target); URL building (``url_for``) and parsing (``parse_*``,
``read_atom_site``) are pure, so tests replace ``_open`` with recorded answers. A redirect off the host is refused
before it is followed, and a final URL off the host after the answer (R-fetch-2). Network failures are refusals at
run time and never a component failure (BK80).

The Materials Project key is read from ``MP_API_KEY`` in the process that runs the query and goes only into the
``X-API-KEY`` request header the API documents (decision 47, GMB-Q3 (a), BK76); it is never a parameter, a record
value, an exception text or a log line (this module logs URLs only). ``fetch.mp`` always sends ``license=BY-C``;
``fetch.mp_all`` sends ``license=All`` behind the ``materials-project-nc`` acknowledgment (``setup_nc``).

Area module (BK4): standard library and guarded ``mace.builder`` modules at module level; ``mace.gui.structures``
(the CIF reader) and ASE (the space-group expansion) are imported inside the functions that need them.
"""
from __future__ import annotations

import json
import logging
import os
import re
import socket
import ssl
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import Structure

from . import deps, licenses
from .base import NOCTX, Built
from .naming import ELEMENTS

BUILDER_AREA = True

__all__ = ["UA", "TIMEOUT_S", "SEARCH_TIMEOUT_S", "MAX_BYTES", "HOSTS", "PROVIDERS", "MP_ENDPOINTS", "MP_STRUCTURE_ENDPOINT",
           "MP_FIELDS", "MP_LICENSES", "R_FETCH_1", "R_FETCH_2", "R_FETCH_3", "R_FETCH_4", "R_FETCH_5",
           "R_FETCH_KEY", "R_SEARCH", "url_for", "request_for", "read_atom_site", "parse_cod", "parse_oqmd",
           "parse_mp", "cif_items", "cod", "rcsb", "afdb", "oqmd", "mp", "mp_all", "search", "setup_nc",
           "check_rcsb_id", "check_mp_id", "check_oqmd_id"]

log = logging.getLogger(__name__)

UA = "mace-tool-builder-fetch"            # the mace/preopt/fetch.py UA form; no user or host name
TIMEOUT_S = 60.0                          # s, mace/preopt/fetch.py's TIMEOUT; MACE_BUILDER_FETCH_TIMEOUT overrides
SEARCH_TIMEOUT_S = 180.0                  # s, the element search's own (OQMD's took 37-150 s); the same variable sets it
MAX_BYTES = 200 * 10**6                   # bytes read at most per answer; MACE_BUILDER_FETCH_MAX_MB overrides

#: component -> the HTTPS hosts its URLs may use; the first is deps.COMPONENTS[component].target (BK75 reads it)
HOSTS: Mapping[str, Tuple[str, ...]] = {
    "cod": ("www.crystallography.net",),
    "rcsb": ("files.rcsb.org",),
    "afdb": ("alphafold.ebi.ac.uk",),
    "oqmd": ("oqmd.org",),
    "materials-project": ("api.materialsproject.org",),
    "materials-project-nc": ("api.materialsproject.org",),
}
#: provider -> (its name in the texts, the component whose hosts and license it uses)
PROVIDERS: Mapping[str, Tuple[str, str]] = {
    "cod": ("COD", "cod"), "rcsb": ("RCSB PDB", "rcsb"), "afdb": ("AlphaFold DB", "afdb"),
    "oqmd": ("OQMD", "oqmd"), "mp": ("Materials Project", "materials-project"),
}

#: R-fetch-1 to R-fetch-5 (contracts/BUILDER.md §15.3), and two more (PB-R1 §1.3, §1.7)
R_FETCH_1 = "{provider} has no entry {id}"
R_FETCH_2 = "{provider} did not answer ({reason}); check the network and try again"
R_FETCH_3 = ("Materials Project document {id} is {license}, which needs the non-commercial acknowledgment: "
             "use fetch.mp_all")
R_FETCH_4 = "{provider} returned a file MACE could not read: {error}"
R_FETCH_5 = "This Materials Project endpoint has no license filter; use fetch.mp_all"
R_FETCH_KEY = "Materials Project refused the key in MP_API_KEY (HTTP {code}); check the key"
R_SEARCH = "{provider} has no element search; search cod or oqmd"

#: The Materials Project API's GET endpoints and whether each takes the ``license`` query parameter, read from
#: https://api.materialsproject.org/openapi.json (API 0.88.2.post1.dev0+941129ce, 2026-11-11); an endpoint not
#: listed counts as one without it (R-fetch-5)
MP_ENDPOINTS: Mapping[str, bool] = {p: p in (
    "/materials/core/blessed_tasks/", "/materials/chemenv/", "/materials/core/", "/materials/oxidation_states/",
    "/materials/summary/", "/materials/thermo/") for p in (
    "/materials/core/blessed_tasks/", "/materials/chemenv/", "/materials/core/", "/materials/oxidation_states/",
    "/materials/summary/", "/materials/thermo/", "/doi/", "/materials/absorption/", "/materials/alloys/",
    "/materials/bonds/", "/materials/electronic_structure/bandstructure/", "/materials/conversion_electrodes/",
    "/materials/dielectric/", "/materials/electronic_structure/dos/", "/materials/elasticity/",
    "/materials/tasks/entries/", "/materials/eos/", "/materials/electronic_structure/",
    "/materials/core/formula_autocomplete/", "/materials/grain_boundaries/", "/materials/insertion_electrodes/",
    "/materials/magnetism/", "/materials/phonon/", "/materials/piezoelectric/", "/materials/provenance/",
    "/materials/robocrys/", "/materials/robocrys/text_search/", "/materials/similarity/match/",
    "/materials/similarity/", "/materials/substrates/", "/materials/surface_properties/", "/materials/synthesis/",
    "/materials/tasks/", "/materials/xas/", "/molecules/summary/", "/molecules/jcesr/")}
#: the endpoint the two Materials Project kinds read a material's structure from
MP_STRUCTURE_ENDPOINT = "/materials/summary/"
#: the fields asked for (``_fields``): without it the summary endpoint answers its ``default_fields`` only,
#: ``["material_id"]`` (the recorded answer of 2026-11-11, ``meta.default_fields``)
MP_FIELDS = "builder_meta,material_id,nsites,structure"
#: a document's ``builder_meta.license`` (openapi ``EmmetMeta.license``: "BY-C", "BY-NC" or null) -> SPDX id
MP_LICENSES: Mapping[str, str] = {"BY-C": "CC-BY-4.0", "BY-NC": "CC-BY-NC-4.0"}

#: the Materials Project terms and the GNoME license that ``setup_nc`` shows (BUILDER_LICENSES.md, the two Materials
#: Project rows; the GNoME text read 2026-11-11 from the materials_discovery README)
MP_TERMS_URL = "https://next-gen.materialsproject.org/about/terms"
MP_GNOME_TERMS_URL = "https://next-gen.materialsproject.org/about/terms#gnome"
GNOME_LICENSE_URL = "https://github.com/google-deepmind/materials_discovery#license"
NC_TEXTS = (
    "Materials Project: \"Not all data products provided by the Materials Project are subject to the same terms "
    "of use ... (and as you agree to further terms, e.g., opting into using the GNoME dataset for non-commercial "
    "uses)\" (docs.materialsproject.org, Access-controlled Data; terms: %s)." % MP_GNOME_TERMS_URL,
    "GNoME: \"Data contained in the Graph Networks for Materials Exploration Database is available for use under "
    "the terms of the Creative Commons Attribution Noncommercial 4.0 International "
    "Licence (CC BY NC 4.0).\" (%s)." % GNOME_LICENSE_URL,          # british-ok: the license text, quoted
)

_RCSB_ID = re.compile(r"^(?:[0-9][A-Za-z0-9]{3}|pdb_[A-Za-z0-9]{8})$")
_MP_ID = re.compile(r"^(mp|mvc)-\d+$")
_OQMD_ID = re.compile(r"^[A-Za-z0-9_.:-]+$")
_Z = {s.upper(): i + 1 for i, s in enumerate(ELEMENTS)}


# --- settings (decision 58: adjustable) ---------------------------------------------------------------

def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = -1.0
    if not value > 0:
        log.warning("%s=%r is not a positive number; using %g", name, raw, default)
        return default
    return value


def _timeout(default: float = TIMEOUT_S) -> float:
    """MACE_BUILDER_FETCH_TIMEOUT, else ``default`` (a single entry's TIMEOUT_S, the search's SEARCH_TIMEOUT_S)."""
    return _env_float("MACE_BUILDER_FETCH_TIMEOUT", default)


def _max_bytes() -> int:
    return int(_env_float("MACE_BUILDER_FETCH_MAX_MB", MAX_BYTES / 10**6) * 10**6)


# --- the transport ----------------------------------------------------------------------------------

class _OffHost(urllib.error.URLError):
    """A redirect to another host (refused before it is followed, so no header reaches that host)."""


class _SameHostRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old, new = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(newurl)
        if new.scheme != "https" or new.hostname != old.hostname:
            raise _OffHost("redirected to another host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def request_for(url: str, key: Optional[str] = None) -> urllib.request.Request:
    """The request of ``url``: MACE's user agent, JSON or files accepted, and the Materials Project key header when
    ``key`` is given (``tests/tools/record_builder_fetch.py`` builds the same one)."""
    headers = {"User-Agent": UA}
    if key:
        headers["X-API-KEY"] = key
    return urllib.request.Request(url, headers=headers)


def _open(request: urllib.request.Request, timeout: float):
    """The one network call (tests replace it): HTTPS with the default certificate checks, redirects only on the
    same host."""
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl.create_default_context()),
                                         _SameHostRedirects())
    return opener.open(request, timeout=timeout)


def _on_hosts(url: str, component: str) -> bool:
    parts = urllib.parse.urlsplit(url)
    return parts.scheme == "https" and parts.hostname in HOSTS[component]


def _why(reason: Any) -> str:
    """The reason phrase of a failed connection, from its kind only (never the exception's own text)."""
    if isinstance(reason, (socket.timeout, TimeoutError)):
        return "timed out"
    if isinstance(reason, socket.gaierror):
        return "the host name did not resolve"
    if isinstance(reason, ssl.SSLError):
        return "the secure connection failed"
    if isinstance(reason, ConnectionRefusedError):
        return "the connection was refused"
    if isinstance(reason, OSError):
        return "the connection failed"
    if isinstance(reason, str) and reason == "redirected to another host":
        return reason
    return "the connection failed"


def _fetch(provider: str, component: str, url: str, entry: str, *, key: Optional[str] = None,
           axis: str = "", timeout: float = TIMEOUT_S) -> bytes:
    """The body of ``url``, or a ``RefusedError``: 404 R-fetch-1; 401/403 from the Materials Project R_FETCH_KEY;
    any other status, a timeout, a name or connection failure and a redirect off the host R-fetch-2; an answer
    larger than the limit R-fetch-4."""
    name = PROVIDERS[provider][0]

    def refuse(text: str, category: str = "build") -> RefusedError:
        return RefusedError([Refusal(text, axis=axis, value=entry if axis else None, category=category)])

    if not _on_hosts(url, component):
        raise refuse(R_FETCH_2.format(provider=name, reason="not an https address on its host"))
    log.info("Builder fetch: %s", url)
    limit = _max_bytes()
    try:
        with _open(request_for(url, key), _timeout(timeout)) as resp:
            final = resp.geturl()
            body = resp.read(limit + 1)
    except urllib.error.HTTPError as exc:
        code, phrase = int(exc.code), str(exc.reason or "").strip()
        exc.close()
        if code == 404:
            raise refuse(R_FETCH_1.format(provider=name, id=entry), "input") from None
        if provider == "mp" and code in (401, 403):
            raise refuse(R_FETCH_KEY.format(code=code), "license") from None
        reason = f"HTTP {code} {phrase}".strip() if phrase.isprintable() else f"HTTP {code}"
        raise refuse(R_FETCH_2.format(provider=name, reason=reason)) from None
    except urllib.error.URLError as exc:
        raise refuse(R_FETCH_2.format(provider=name, reason=_why(exc.reason))) from None
    except (socket.timeout, TimeoutError, OSError) as exc:
        raise refuse(R_FETCH_2.format(provider=name, reason=_why(exc))) from None
    if not _on_hosts(final, component):
        raise refuse(R_FETCH_2.format(provider=name, reason="redirected to another host"))
    if len(body) > limit:
        raise refuse(R_FETCH_4.format(provider=name, error=f"the answer is larger than {limit / 10**6:g} MB "
                                                           "(MACE_BUILDER_FETCH_MAX_MB)"))
    return body


def _unreadable(provider: str, exc: BaseException) -> RefusedError:
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    text = text[:120].rstrip(" .") or type(exc).__name__          # R-1: one line, no trailing period
    return RefusedError([Refusal(R_FETCH_4.format(provider=PROVIDERS[provider][0], error=text),
                                 category="build")])


def _json(provider: str, body: bytes) -> Any:
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise _unreadable(provider, ValueError(f"not JSON ({type(exc).__name__})")) from None


def _text(provider: str, body: bytes) -> str:
    try:
        return body.decode("utf-8")
    except UnicodeDecodeError:
        try:
            return body.decode("latin-1")
        except UnicodeDecodeError as exc:            # pragma: no cover - latin-1 decodes every byte
            raise _unreadable(provider, exc) from None


# --- URLs (pure) ------------------------------------------------------------------------------------

def _q(params: Sequence[Tuple[str, Any]]) -> str:
    return urllib.parse.urlencode([(k, str(v)) for k, v in params], quote_via=urllib.parse.quote, safe=",")


def url_for(provider: str, what: str, **kw: Any) -> str:
    """The URL of one request (pure): ``what`` is ``"entry"``, ``"search"`` or, for AlphaFold DB, ``"api"``."""
    if provider == "cod" and what == "entry":
        return f"https://www.crystallography.net/cod/{int(kw['id'])}.cif"
    if provider == "cod" and what == "search":
        params = [(f"el{i}", el) for i, el in enumerate(sorted(kw["elements"]), 1)]
        if kw.get("exclusive"):
            params += [("strictmin", len(kw["elements"])), ("strictmax", len(kw["elements"]))]
        return "https://www.crystallography.net/cod/result?" + _q(params + [("format", "json")])
    if provider == "rcsb" and what == "entry":
        return f"https://files.rcsb.org/download/{_rcsb_norm(kw['id'])}.cif"
    if provider == "afdb" and what == "api":
        return f"https://alphafold.ebi.ac.uk/api/prediction/{urllib.parse.quote(kw['uniprot'])}"
    if provider == "oqmd" and what == "entry":
        return f"https://oqmd.org/optimade/v1/structures/{urllib.parse.quote(str(kw['id']))}"
    if provider == "oqmd" and what == "search":
        els = sorted(kw["elements"])
        flt = "elements HAS ALL " + ",".join(f'"{e}"' for e in els)
        if kw.get("exclusive"):
            flt += f" AND nelements={len(els)}"
        return "https://oqmd.org/optimade/v1/structures?" + _q(
            [("filter", flt), ("page_limit", int(kw["limit"])),
             ("response_fields", "chemical_formula_reduced,_oqmd_prototype,_oqmd_spacegroup")])
    if provider == "mp" and what == "entry":
        endpoint = kw.get("endpoint", MP_STRUCTURE_ENDPOINT)
        params: List[Tuple[str, Any]] = [("material_ids", kw["id"])]
        if MP_ENDPOINTS.get(endpoint, False):
            params.append(("license", kw["license"]))
        return f"https://api.materialsproject.org{endpoint}?" + _q(params + [("_fields", MP_FIELDS)])
    raise ValueError(f"no {what} URL for {provider}")


def _rcsb_norm(pid: str) -> str:
    pid = pid.strip()
    return pid.lower() if pid.lower().startswith("pdb_") else pid.upper()


# --- CIF/mmCIF tokens (stdlib; BK110, X1b-30) ----------------------------------------------------------

_TOKEN = re.compile(r"""\s*(?:'(.*?)'(?=\s|$)|"(.*?)"(?=\s|$)|(\S+))""")


def _tokens(text: str) -> Iterator[Tuple[str, bool]]:
    """``(value, quoted)`` of every CIF token: quoted values (a quote closes only before white space, so
    ``"O5'"`` is ``O5'``), semicolon text fields, and comments skipped."""
    lines = text.splitlines()
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if line.startswith(";"):
            field = [line[1:]]
            i += 1
            while i < n and not lines[i].startswith(";"):
                field.append(lines[i])
                i += 1
            i += 1
            yield "\n".join(field).strip(), True
            continue
        pos = 0
        while pos < len(line):
            m = _TOKEN.match(line, pos)
            if m is None or m.end() == pos:
                break
            pos = m.end()
            if m.group(3) is not None:
                if m.group(3).startswith("#"):
                    break
                yield m.group(3), False
            else:
                yield (m.group(1) if m.group(1) is not None else m.group(2)), True
        i += 1


def cif_items(text: str) -> Tuple[Dict[str, str], List[Tuple[Tuple[str, ...], List[Tuple[str, ...]]]]]:
    """The first data block's single items ``{tag: value}`` (tags in lower case) and loops ``[(tags, rows)]``;
    an unquoted ``.`` or ``?`` reads as ``""``."""
    items: Dict[str, str] = {}
    loops: List[Tuple[Tuple[str, ...], List[Tuple[str, ...]]]] = []
    toks = list(_tokens(text))
    i, n, blocks = 0, len(toks), 0

    def val(tok: Tuple[str, bool]) -> str:
        return "" if (not tok[1] and tok[0] in (".", "?")) else tok[0]

    while i < n:
        tok, quoted = toks[i]
        low = tok.lower()
        if not quoted and low.startswith("data_"):
            blocks += 1
            if blocks > 1:
                break
            i += 1
        elif not quoted and low == "loop_":
            i += 1
            tags = []
            while i < n and not toks[i][1] and toks[i][0].startswith("_"):
                tags.append(toks[i][0].lower())
                i += 1
            values = []
            while i < n and not (not toks[i][1] and (toks[i][0].startswith("_") or toks[i][0].lower() == "loop_"
                                                       or toks[i][0].lower().startswith("data_"))):
                values.append(val(toks[i]))
                i += 1
            if tags:
                if len(values) % len(tags):
                    raise ValueError(f"the loop of {tags[0]} has {len(values)} values for {len(tags)} columns")
                w = len(tags)
                loops.append((tuple(tags), [tuple(values[j:j + w]) for j in range(0, len(values), w)]))
        elif not quoted and tok.startswith("_"):
            if i + 1 >= n:
                raise ValueError(f"{tok} has no value")
            items[low] = val(toks[i + 1])
            i += 2
        else:
            i += 1
    return items, loops


def _column(items: Mapping[str, str], loops, tag: str) -> List[str]:
    """Every value of ``tag``: its loop column, or its single item as a one-value list."""
    for tags, rows in loops:
        if tag in tags:
            k = tags.index(tag)
            return [r[k] for r in rows]
    return [items[tag]] if items.get(tag) else []


def _z(symbol: str) -> int:
    s = symbol.strip().upper()
    if s == "D":                                   # deuterium
        return 1
    if s not in _Z:
        raise ValueError(f"unknown element symbol {symbol!r}")
    return _Z[s]


# --- readers (pure) ------------------------------------------------------------------------------------

def _atom_site_rows(text: str) -> Tuple[Dict[str, str], List[Dict[str, str]]]:
    items, loops = cif_items(text)
    for tags, rows in loops:
        if "_atom_site.cartn_x" in tags:
            names = [t.split(".", 1)[1] for t in tags]
            return items, [dict(zip(names, r)) for r in rows]
    if "_atom_site.cartn_x" in items:              # a one-atom entry has no loop
        return items, [{k.split(".", 1)[1]: v for k, v in items.items() if k.startswith("_atom_site.")}]
    raise ValueError("no _atom_site loop with Cartesian coordinates")


def read_atom_site(text: str, *, model: int = 1, waters: bool = False, b: Optional[list] = None) -> Structure:
    """The 0D structure of an mmCIF ``_atom_site`` loop (BK110): model ``model`` (``pdbx_PDB_model_num``; files
    without it have one), the first alternate location of each atom (``.`` or ``A``), waters (``HOH``) only with
    ``waters``. ``labels`` are ``label_atom_id`` (``"CA"``) and ``groups`` ``"<auth_asym_id>:<label_comp_id>:
    <auth_seq_id><pdbx_PDB_ins_code or ''>"`` (``"A:LEU:8"``). Raises ``ValueError`` for a file it cannot read and
    ``LookupError`` when the model has no atoms."""
    _, rows = _atom_site_rows(text)
    numbers: List[int] = []
    positions: List[Tuple[float, float, float]] = []
    labels: List[str] = []
    groups: List[str] = []
    seen = set()
    for r in rows:
        if int(r.get("pdbx_pdb_model_num") or 1) != int(model):
            continue
        comp = r.get("label_comp_id") or r.get("auth_comp_id") or ""
        if comp == "HOH" and not waters:
            continue
        chain = r.get("auth_asym_id") or r.get("label_asym_id") or ""
        seq = r.get("auth_seq_id") or r.get("label_seq_id") or ""
        ins = r.get("pdbx_pdb_ins_code") or ""
        name = r.get("label_atom_id") or r.get("auth_atom_id") or ""
        group = f"{chain}:{comp}:{seq}{ins}"
        key = (group, name)
        if (r.get("label_alt_id") or "") and key in seen:      # a later alternate location of a kept atom
            continue
        seen.add(key)
        numbers.append(_z(r.get("type_symbol") or name[:1]))
        positions.append((float(r["cartn_x"]), float(r["cartn_y"]), float(r["cartn_z"])))
        labels.append(name)
        groups.append(group)
        if b is not None:                                       # the B-factor column, when asked (PB-G4's colors)
            try:
                b.append(float(r.get("b_iso_or_equiv") or "nan"))
            except ValueError:
                b.append(None)
    if not numbers:
        raise LookupError(f"model {model}")
    return Structure.from_cell(numbers, positions, None, pbc=(False, False, False), labels=tuple(labels),
                               groups=tuple(groups))


def _first_line(text: str) -> str:
    return text.strip().splitlines()[0] if text.strip() else ""


def _authors(items: Mapping[str, str], loops, tag: str) -> List[str]:
    return [a for a in _column(items, loops, tag) if a]


def parse_cod(body: bytes) -> Structure:
    """A COD CIF as a 3D structure, through MACE's CIF reader (``mace.gui.structures.read_cif``, from a file in a
    temporary folder; ASE inside)."""
    from mace.gui import structures
    with tempfile.TemporaryDirectory(prefix="mace-fetch-") as tmp:
        path = Path(tmp) / "entry.cif"
        path.write_bytes(body)
        payload = structures.read_cif(path)
    return Structure.from_cell([int(z) for z in payload["numbers"]], payload["cart"], payload["cell"],
                               pbc=(True, True, True))


def parse_oqmd(doc: Mapping[str, Any]) -> Structure:
    """An OPTIMADE structure entry (``data.attributes``) as a 3D structure: ``lattice_vectors``,
    ``cartesian_site_positions`` and ``species_at_sites`` mapped through ``species``; a disordered site
    (``concentration`` below 1 or two symbols) is refused."""
    a = doc["attributes"]
    if [int(x) for x in a.get("dimension_types") or (1, 1, 1)] != [1, 1, 1]:
        raise ValueError(f"dimension_types {a.get('dimension_types')} is not 3D")
    species = {s["name"]: s for s in a.get("species") or ()}
    numbers = []
    for name in a["species_at_sites"]:
        s = species.get(name, {"chemical_symbols": [name], "concentration": [1.0]})
        syms, conc = list(s.get("chemical_symbols") or ()), list(s.get("concentration") or (1.0,))
        if len(syms) != 1 or abs(float(conc[0]) - 1.0) > 1e-6:
            raise ValueError(f"site species {name} is disordered")
        numbers.append(_z(syms[0]))
    positions = [tuple(float(x) for x in p) for p in a["cartesian_site_positions"]]
    cell = [tuple(float(x) for x in v) for v in a["lattice_vectors"]]
    return Structure.from_cell(numbers, positions, cell, pbc=(True, True, True))


def parse_mp(doc: Mapping[str, Any]) -> Structure:
    """A Materials Project summary document's ``structure`` (pymatgen's dict: ``lattice.matrix``, ``sites[*].xyz``
    and ``species``) as a 3D structure; a partly occupied site is refused."""
    s = doc["structure"]
    numbers, positions = [], []
    for site in s["sites"]:
        sp = site.get("species") or []
        if len(sp) != 1 or abs(float(sp[0].get("occu", 1.0)) - 1.0) > 1e-6:
            raise ValueError(f"site {site.get('label') or len(numbers) + 1} is partly occupied")
        numbers.append(_z(str(sp[0]["element"])))
        positions.append(tuple(float(x) for x in site["xyz"]))
    cell = [tuple(float(x) for x in v) for v in s["lattice"]["matrix"]]
    return Structure.from_cell(numbers, positions, cell, pbc=(True, True, True))


# --- the space-group expansion of rcsb.crystal --------------------------------------------------------------

def _spacegroup(hm: str, number: str):
    """ASE's space group of a PDB H-M symbol. ASE (3.25) reads the short symbols; for the PDB's full monoclinic
    symbols with unique axis b (``P 1 21 1``) and its ``H`` symbols (hexagonal axes of an R group) it reads the
    short symbol, whose ASE setting 1 is the same setting (unique axis b; hexagonal axes, three centering
    translations), and the IT number must agree when the entry gives one."""
    from ase.spacegroup import Spacegroup
    hm = " ".join(hm.split())
    try:
        group = Spacegroup(hm)
    except Exception:  # boundary: ASE raises its own SpacegroupNotFoundError subclasses
        parts = hm.split()
        if parts and parts[0] == "H":
            parts[0] = "R"
        if len(parts) == 4 and parts[1] == "1" and parts[3] == "1":
            parts = [parts[0], parts[2]]
        try:
            group = Spacegroup(" ".join(parts))
        except Exception:  # boundary: as above
            raise ValueError(f"the space group {hm!r} is not in ASE's table") from None
    if number.strip().isdigit() and int(number) != group.no:
        raise ValueError(f"the space group {hm!r} is not number {number}")
    return group


def _crystal(text: str, molecule: Structure) -> Structure:
    """``molecule`` (the deposited atoms) filled into the unit cell of ``_cell`` with the copies of
    ``_symmetry.space_group_name_H-M`` (ASE's space-group table: mmCIF entries carry no list of the crystal's
    operators); fractional coordinates through ``_atom_sites.fract_transf_matrix``/``vector`` when given, else
    the inverse of ASE's cell for ``_cell``'s parameters."""
    import numpy as np
    from ase.geometry import cellpar_to_cell
    from ase.spacegroup import crystal
    items, _ = cif_items(text)
    try:
        cellpar = [float(items[f"_cell.{k}"]) for k in ("length_a", "length_b", "length_c", "angle_alpha",
                                                       "angle_beta", "angle_gamma")]
    except (KeyError, ValueError):
        raise ValueError("the entry has no unit cell (_cell)") from None
    group = _spacegroup(items.get("_symmetry.space_group_name_h-m", ""),
                        items.get("_symmetry.int_tables_number", ""))
    cart = np.asarray(molecule.positions, float)
    m = [items.get(f"_atom_sites.fract_transf_matrix[{i}][{j}]") for i in (1, 2, 3) for j in (1, 2, 3)]
    if all(m):
        mat = np.asarray([float(x) for x in m]).reshape(3, 3)
        vec = np.asarray([float(items.get(f"_atom_sites.fract_transf_vector[{i}]") or 0.0) for i in (1, 2, 3)])
        frac = cart @ mat.T + vec
    else:
        frac = np.linalg.solve(cellpar_to_cell(cellpar).T, cart.T).T
    symbols = [ELEMENTS[z - 1] for z in molecule.numbers]
    atoms = crystal(symbols, basis=frac.tolist(), spacegroup=group, cellpar=cellpar, onduplicates="keep",
                    primitive_cell=False)
    kinds = [int(k) for k in atoms.get_array("spacegroup_kinds")]
    cell = np.asarray(atoms.cell[:], float)
    return Structure.from_cell([int(z) for z in atoms.numbers], np.asarray(atoms.positions, float).tolist(),
                               cell.tolist(), pbc=(True, True, True),
                               labels=tuple(molecule.labels[k] for k in kinds),
                               groups=tuple(molecule.groups[k] for k in kinds))


# --- records ----------------------------------------------------------------------------------------

def _provenance(source_id: str, url: str, license_: str, attribution: str) -> Dict[str, Any]:
    """BK112's four pairs (``record_fields["provenance"]``)."""
    return {"provenance": (("source_id", source_id), ("source_url", url), ("source_license", license_),
                           ("attribution", attribution))}


def _license(component: str) -> str:
    return licenses.COMPONENTS[component].license


def _formula(s: Structure) -> str:
    counts: Dict[str, int] = {}
    for z in s.numbers:
        counts[ELEMENTS[z - 1]] = counts.get(ELEMENTS[z - 1], 0) + 1
    return "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(counts.items()))


# --- the kinds --------------------------------------------------------------------------------------

def _refused(text: str, axis: str = "", value: Any = None, category: str = "input") -> RefusedError:
    return RefusedError([Refusal(text, axis=axis, value=value, category=category)])


def cod(source: Any, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Any = None) -> Built:
    """fetch.cod: a COD entry by its number."""
    cid = int(values["cod.id"])
    url = url_for("cod", "entry", id=cid)
    ctx.check()
    body = _fetch("cod", "cod", url, str(cid), axis="cod.id")
    text = _text("cod", body)
    try:
        items, loops = cif_items(text)
    except ValueError as exc:
        raise _unreadable("cod", exc) from None
    with deps.require("ase", "Crystal from COD"):
        try:
            structure = parse_cod(body)
        except ImportError:
            raise
        except Exception as exc:  # boundary: the CIF reader (ASE) raises many types for a bad file
            raise _unreadable("cod", exc) from None
    authors = _authors(items, loops, "_publ_author_name")
    attribution = (f"COD entry {cid}" + (f"; authors: {'; '.join(authors)}" if authors else "")
                   + "; Crystallography Open Database (CC0)")
    return Built(structure=structure, summary=f"COD {cid}, {_formula(structure)}",
                 record_fields=_provenance(f"cod:{cid}", url, _license("cod"), attribution))


def rcsb(source: Any, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Any = None) -> Built:
    """fetch.rcsb: a PDB entry's deposited atoms (0D), or its unit cell with ``rcsb.crystal`` (3D)."""
    pid = _rcsb_norm(str(values["rcsb.id"]))
    model = int(values.get("rcsb.model") or 1)
    url = url_for("rcsb", "entry", id=pid)
    ctx.check()
    text = _text("rcsb", _fetch("rcsb", "rcsb", url, pid, axis="rcsb.id"))
    try:
        structure = read_atom_site(text, model=model, waters=bool(values.get("rcsb.waters")))
    except LookupError:
        raise _refused(R_FETCH_1.format(provider="RCSB PDB", id=f"{pid} model {model}"), "rcsb.model",
                       model) from None
    except (ValueError, KeyError) as exc:
        raise _unreadable("rcsb", exc) from None
    items, loops = cif_items(text)
    if values.get("rcsb.crystal"):
        with deps.require("ase", "Structure from the PDB"):
            try:
                structure = _crystal(text, structure)
            except ImportError:
                raise
            except Exception as exc:  # boundary: ASE's space-group code raises many types
                raise _unreadable("rcsb", exc) from None
    authors = _authors(items, loops, "_audit_author.name")
    title = items.get("_struct.title", "")
    attribution = (f"PDB entry {pid}" + (f" ({title})" if title else "")
                   + (f"; authors: {'; '.join(authors)}" if authors else "") + "; RCSB PDB (CC0)")
    what = "unit cell" if values.get("rcsb.crystal") else "deposited atoms"
    return Built(structure=structure, summary=f"PDB {pid}, {what}, {structure.n_sites} atoms",
                 record_fields=_provenance(f"rcsb:{pid}", url, _license("rcsb"), attribution))


def afdb(source: Any, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Any = None) -> Built:
    """fetch.afdb: the AlphaFold DB model of a UniProt accession, its latest version unless ``afdb.version``."""
    acc = str(values["afdb.uniprot"]).strip().upper()
    api = url_for("afdb", "api", uniprot=acc)
    ctx.check()
    data = _json("afdb", _fetch("afdb", "afdb", api, acc, axis="afdb.uniprot"))
    entries = [e for e in data if isinstance(e, Mapping)] if isinstance(data, list) else []
    entry = next((e for e in entries if str(e.get("uniprotAccession", "")).upper() == acc), None)
    entry = entry or (entries[0] if entries else None)
    if entry is None:
        raise _refused(R_FETCH_1.format(provider="AlphaFold DB", id=acc), "afdb.uniprot", acc)
    try:
        latest = int(entry["latestVersion"])
        cif = str(entry["cifUrl"])
        known = [int(v) for v in entry.get("allVersions") or (latest,)]
    except (KeyError, TypeError, ValueError) as exc:
        raise _unreadable("afdb", KeyError(f"the API answer has no {exc}")) from None
    asked = values.get("afdb.version")
    version = int(asked) if asked is not None else latest
    label = f"{acc} v{version}"
    if version not in known:
        raise _refused(R_FETCH_1.format(provider="AlphaFold DB", id=label), "afdb.version", version)
    if version != latest:
        cif = re.sub(rf"_v{latest}\.cif$", f"_v{version}.cif", cif)
    ctx.check()
    text = _text("afdb", _fetch("afdb", "afdb", cif, label, axis="afdb.version" if asked is not None else ""))
    try:
        structure = read_atom_site(text)
    except (LookupError, ValueError, KeyError) as exc:
        raise _unreadable("afdb", exc) from None
    model_id = str(entry.get("modelEntityId") or entry.get("entryId") or f"AF-{acc}-F1")
    attribution = (f"{licenses.COMPONENTS['afdb'].attribution}, model {model_id} v{version} "
                   f"({entry.get('toolUsed') or 'AlphaFold'}); CC-BY-4.0")
    resolved = {"afdb.version": version} if asked is None else {}
    return Built(structure=structure, summary=f"AlphaFold DB {model_id} v{version}, {structure.n_sites} atoms",
                 resolved=resolved,
                 record_fields=_provenance(f"afdb:{acc}@v{version}", cif, _license("afdb"), attribution))


def oqmd(source: Any, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Any = None) -> Built:
    """fetch.oqmd: an OQMD structure by its OPTIMADE id."""
    oid = str(values["oqmd.id"]).strip()
    url = url_for("oqmd", "entry", id=oid)
    ctx.check()
    data = _json("oqmd", _fetch("oqmd", "oqmd", url, oid, axis="oqmd.id"))
    doc = data.get("data") if isinstance(data, Mapping) else None
    if isinstance(doc, list):
        doc = doc[0] if doc else None
    if not doc:
        raise _refused(R_FETCH_1.format(provider="OQMD", id=oid), "oqmd.id", oid)
    try:
        structure = parse_oqmd(doc)
    except (KeyError, TypeError, ValueError) as exc:
        raise _unreadable("oqmd", exc) from None
    a = doc.get("attributes", {})
    attribution = (f"OQMD entry {oid}" + (f" ({a.get('_oqmd_prototype')}, {a.get('_oqmd_spacegroup')})"
                                          if a.get("_oqmd_prototype") else "")
                   + "; The Open Quantum Materials Database (CC-BY 4.0): " + "; ".join(_citations("fetch.oqmd")))
    return Built(structure=structure, summary=f"OQMD {oid}, {_formula(structure)}",
                 record_fields=_provenance(f"oqmd:{oid}", url, _license("oqmd"), attribution))


def _citations(kind_id: str) -> Tuple[str, ...]:
    from .kinds import fetch as _kinds
    return {"fetch.oqmd": _kinds.OQMD_CITATIONS, "fetch.mp": _kinds.MP_CITATIONS}[kind_id]


def _mp_number(material_id: Any) -> Optional[Tuple[str, int]]:
    """``(prefix, number)`` of a Materials Project id in either of its forms: ``mp-149`` or the AlphaID
    ``mp-aaaaaaft`` (base 26, a = 0 ... z = 25, left-padded with a; docs.materialsproject.org/data-production/
    identifiers, read 2026-11-11), which the API answers with for ``mp-149``."""
    prefix, _, rest = str(material_id or "").partition("-")
    if rest.isdigit():
        return prefix, int(rest)
    if rest and rest.isascii() and rest.isalpha() and rest.islower():
        n = 0
        for ch in rest:
            n = n * 26 + (ord(ch) - ord("a"))
        return prefix, n
    return None


def _mp_key() -> str:
    return os.environ.get("MP_API_KEY", "").strip()


def _mp(values: Mapping[str, Any], license_: str, ctx: Any) -> Built:
    mid = str(values["mp.id"]).strip()
    endpoint = MP_STRUCTURE_ENDPOINT
    if license_ == "BY-C" and not MP_ENDPOINTS.get(endpoint, False):
        raise _refused(R_FETCH_5, category="license")
    key = _mp_key()
    if not key:
        raise _refused(deps.NEEDS_KEY.format(kind="Crystal from Materials Project"), category="license")
    url = url_for("mp", "entry", id=mid, license=license_, endpoint=endpoint)
    ctx.check()
    data = _json("mp", _fetch("mp", "materials-project", url, mid, key=key, axis="mp.id"))
    del key
    docs = data.get("data") if isinstance(data, Mapping) else None
    doc = next((d for d in docs or () if isinstance(d, Mapping) and _mp_number(d.get("material_id"))
                == _mp_number(mid)), None)
    if doc is None:
        raise _refused(R_FETCH_1.format(provider="Materials Project", id=mid), "mp.id", mid)
    meta = doc.get("builder_meta") if isinstance(doc.get("builder_meta"), Mapping) else {}
    raw = meta.get("license")
    spdx = MP_LICENSES.get(raw) if isinstance(raw, str) else None
    if license_ == "BY-C" and raw != "BY-C":
        raise _refused(R_FETCH_3.format(id=mid, license=raw if isinstance(raw, str) and raw else "not labeled"),
                       "mp.id", mid, "license")
    try:
        structure = parse_mp(doc)
    except (KeyError, TypeError, ValueError) as exc:
        raise _unreadable("mp", exc) from None
    dbv = meta.get("database_version")
    attribution = (f"Materials Project {mid}" + (f" (database {dbv})" if dbv else "")
                   + f"; {raw or 'no license label'} data under the Materials Project terms: "
                   + "; ".join(_citations("fetch.mp")))
    return Built(structure=structure, summary=f"Materials Project {mid}, {_formula(structure)}",
                 record_fields=_provenance(f"mp:{mid}", url, spdx or (raw if isinstance(raw, str) and raw
                                                                       else "not stated"), attribution))


def mp(source: Any, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Any = None) -> Built:
    """fetch.mp: a Materials Project crystal, commercially usable data only (``license=BY-C``, BK76)."""
    return _mp(values, "BY-C", ctx)


def mp_all(source: Any, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Any = None) -> Built:
    """fetch.mp_all: a Materials Project crystal, non-commercial data included (``license=All``; the gate asks for
    the ``materials-project-nc`` acknowledgment and every result carries its tag, BK76, X1b-14)."""
    return _mp(values, "All", ctx)


def search(source: Any, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Any = None) -> Built:
    """fetch.search: the entries of COD or OQMD with the elements given, as a report of ids for the fetch kinds."""
    provider = str(values.get("search.provider") or "cod")
    elements = tuple(values["search.elements"])
    exclusive = bool(values.get("search.exclusive", True))
    limit = int(values.get("search.limit") or 50)
    if provider not in ("cod", "oqmd"):
        raise _refused(R_SEARCH.format(provider=PROVIDERS.get(provider, (provider,))[0]), "search.provider",
                       provider)
    url = url_for(provider, "search", elements=elements, exclusive=exclusive, limit=limit)
    ctx.check()
    data = _json(provider, _fetch(provider, provider, url, ",".join(elements), timeout=SEARCH_TIMEOUT_S))
    rows: List[Dict[str, str]] = []
    try:
        if provider == "cod":
            for r in data:
                formula = " ".join(str(r.get("formula") or "").strip("- ").split())
                title = r.get("mineral") or r.get("chemname") or r.get("commonname") or r.get("title") or ""
                rows.append({"id": str(r["file"]), "formula": formula, "title": " ".join(str(title).split())})
        else:
            for d in data["data"]:
                a = d.get("attributes") or {}
                title = " ".join(x for x in (a.get("_oqmd_prototype"), a.get("_oqmd_spacegroup")) if x)
                rows.append({"id": str(d["id"]), "formula": str(a.get("chemical_formula_reduced") or ""),
                             "title": title})
    except (KeyError, TypeError, AttributeError) as exc:
        raise _unreadable(provider, exc) from None
    total = len(rows)
    rows = rows[:limit]
    report = {"provider": provider, "rows": rows, "kind": f"fetch.{provider}"}
    name = PROVIDERS[provider][0]
    return Built(structure=None, report=report,
                 summary=f"{name}: {len(rows)} of {total} entries with {', '.join(elements)}")


# --- the non-commercial acknowledgment (X1b-04) -----------------------------------------------------

def setup_nc(*, yes: bool, accept_academic: bool, tty: bool, ask: Any, out: Any) -> int:
    """``mace build setup materials-project-nc``: show the Materials Project terms and the GNoME license, then
    record the dated non-commercial acknowledgment through ``license_ack`` (the GUI calls this with ``ask=None``
    and its record says "gui"). Downloads nothing; 2 without consent."""
    from mace.utils import license_ack
    c = licenses.COMPONENTS["materials-project-nc"]
    for line in NC_TEXTS:
        out(line + "\n")
    how = license_ack.consent(label="Materials Project non-commercial data", license=c.license,
                              url=MP_GNOME_TERMS_URL, accept=accept_academic, yes=yes, ask=ask, tty=tty, out=out,
                              texts=licenses.texts_for("materials-project-nc"))
    if how is None:
        return 2
    licenses.acknowledge("materials-project-nc", "gui" if ask is None else how)
    out("acknowledged: fetch.mp_all is available; its results are tagged \"(non-commercial)\"\n")
    return 0


# --- the specs' checks (CODES §8: every surface shows them before a run) --------------------------------

def check_rcsb_id(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    v = (values or {}).get("rcsb.id")
    if v is None or _RCSB_ID.match(str(v).strip()):
        return []
    return [Refusal("PDB ID: four characters starting with a digit (1P9I), or pdb_ and eight characters",
                    axis="rcsb.id", value=str(v), category="setting")]


def check_mp_id(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    v = (values or {}).get("mp.id")
    if v is None or _MP_ID.match(str(v).strip()):
        return []
    return [Refusal("Material ID: mp- or mvc- and a number (mp-149)", axis="mp.id", value=str(v),
                    category="setting")]


def check_oqmd_id(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    v = (values or {}).get("oqmd.id")
    if v is None or _OQMD_ID.match(str(v).strip()):
        return []
    return [Refusal("OQMD ID: letters, digits and - _ . : only, as fetch.search lists it", axis="oqmd.id",
                    value=str(v), category="setting")]
