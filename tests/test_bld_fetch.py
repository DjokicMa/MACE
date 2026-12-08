"""The Builder's fetch kinds (BUILDER §15.3, BK76, BK110, BK112; PB-R1): COD, the PDB (RCSB), AlphaFold DB, OQMD and
the Materials Project, by id, and the element search, on recorded HTTPS answers (``tests/data/builder_fetch/``,
``MANIFEST.json``); no test reaches the network unless ``MACE_NET_TESTS=1`` (the socket guard below).

Sources of the expected values (VERIFY_RULES V2): every count is read here from the recorded file's own fields,
never from ``mace.builder.fetch``:
- COD: ``_chemical_formula_sum`` x ``_cell_formula_units_Z`` (``cod/1000053.cif``: 'Mg O' x 4 = 8);
- RCSB 0D: the ``ATOM``/``HETATM`` lines of model 1 whose ``label_alt_id`` is ``.`` or ``A`` and, unless waters are
  kept, whose ``label_comp_id`` is not ``HOH``, counted by a whitespace split of the ``_atom_site`` columns located
  by header name (``read_atom_site`` uses a quoted-value tokenizer instead); with ``rcsb.crystal`` that count x
  ``_cell.Z_PDB`` (``rcsb/1P9I.cif`` is one chain);
- AlphaFold DB: residues = the API answer's ``uniprotEnd - uniprotStart + 1``, atoms = the model file's lines;
- OQMD and the Materials Project: the document's ``nsites``;
- licenses: ``BUILDER_LICENSES.md`` (the data-source rows: COD and RCSB CC0, AlphaFold DB and OQMD CC-BY-4.0, the
  Materials Project CC BY 4.0 for ``BY-C``, CC BY-NC for its non-commercial data) and ``licenses.COMPONENTS``;
  ``BY-C``/``All``: the ``license`` query parameter of ``/materials/summary/`` in
  https://api.materialsproject.org/openapi.json (read 2026-11-11: enum BY-C, BY-NC, All, default BY-C) and the
  document field ``builder_meta.license`` (``EmmetMeta.license``, enum BY-C, BY-NC);
- refusal texts: ``contracts/BUILDER.md`` §15.3 (R-fetch-1 to R-fetch-5), PB-R1 §1.3 (R_FETCH_KEY), §1.7 (R_SEARCH);
- the key sentinel: ``secrets.token_hex(16)`` drawn here; the property is its absence everywhere searched.
"""
import email.message
import importlib.util
import io
import json
import logging
import os
import re
import secrets
import socket
import sqlite3
import urllib.error
from pathlib import Path

import pytest

import mace.builder as B
from mace.builder import deps, fetch, licenses, record
from mace.core.refusal import NEEDS_ACK, RefusedError

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "tests" / "data" / "builder_fetch"
MANIFEST = json.loads((DATA / "MANIFEST.json").read_text(encoding="utf-8"))
ENTRIES = {e["file"]: e for e in MANIFEST["entries"]}
LIVE = os.environ.get("MACE_NET_TESTS") == "1"
KEY_HEADER = "X-api-key"                     # urllib.request.Request.header_items() capitalizes the name
PHRASES = {401: "Unauthorized", 403: "Forbidden", 404: "Not Found", 500: "Internal Server Error",
           503: "Service Unavailable"}
#: fetch.cod (MACE's CIF reader) and fetch.rcsb (rcsb.crystal's expansion) declare ase (BK105), so without ase both
#: are grayed; their cases skip with this reason on py311 and ci311
needs_ase = pytest.mark.skipif(importlib.util.find_spec("ase") is None,
                               reason="fetch.cod and fetch.rcsb declare ase (the CIF reader, the space-group copies)")


# --- isolation and the guard ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """The config and data dirs under tmp_path (acknowledgments), no key, a fresh probe cache, and the socket guard:
    without ``MACE_NET_TESTS=1`` any connection fails the test, naming the address."""
    for var, sub in (("HOME", "home"), ("XDG_CONFIG_HOME", "xdg-config"), ("MACE_CONFIG_DIR", "mace-config"),
                     ("XDG_DATA_HOME", "xdg-data")):
        (tmp_path / sub).mkdir()
        monkeypatch.setenv(var, str(tmp_path / sub))
    for var in ("MP_API_KEY", "MACE_BUILDER_FETCH_TIMEOUT", "MACE_BUILDER_FETCH_MAX_MB"):
        monkeypatch.delenv(var, raising=False)
    deps.reset()
    if not LIVE:
        def refuse(address):
            pytest.fail(f"network access in an offline test: {address!r}")
        monkeypatch.setattr(socket.socket, "connect", lambda self, address, *a: refuse(address))
        monkeypatch.setattr(socket, "create_connection", lambda address, *a, **k: refuse(address))
        monkeypatch.setattr(socket, "getaddrinfo", lambda host, port, *a, **k: refuse((host, port)))
    yield
    deps.reset()


class _Answer:
    def __init__(self, url, body, final=None):
        self.url, self.body, self.final = url, body, final or url

    def geturl(self):
        return self.final

    def read(self, n=-1):
        return self.body if n is None or n < 0 else self.body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _http_error(url, code, body=b""):
    return urllib.error.HTTPError(url, code, PHRASES.get(code, "Error"), email.message.Message(), io.BytesIO(body))


class Wire:
    """``fetch._open`` replaced by the recordings: each request is answered by the manifest entry of its URL (an
    unknown URL fails the test); ``serve`` routes a URL to another file, status or callable."""

    def __init__(self):
        self.requests = []
        self.routes = {e["url"]: e for e in MANIFEST["entries"]}

    def serve(self, url, file=None, status=200, body=None, action=None, final=None):
        self.routes[url] = {"file": file, "status": status, "body": body, "action": action, "final": final}

    def open(self, request, timeout):
        url = request.full_url
        self.requests.append({"url": url, "headers": dict(request.header_items()), "timeout": timeout})
        route = self.routes.get(url)
        assert route is not None, f"no recording for {url}"
        if route.get("action"):
            return route["action"](request)
        body = route.get("body")
        if body is None:
            body = (DATA / route["file"]).read_bytes()
        if route.get("status", 200) != 200:
            raise _http_error(url, route.get("status"), body)
        return _Answer(url, body, route.get("final"))


@pytest.fixture
def wire(monkeypatch):
    w = Wire()
    monkeypatch.setattr(fetch, "_open", w.open)
    return w


def run(kind, **values):
    return B.run(B.get(kind), values=values)


def refusals(kind, **values):
    with pytest.raises(RefusedError) as exc:
        run(kind, **values)
    return [r.reason for r in exc.value.refusals]


def prov(built):
    return dict(built.info["record"].provenance)


def acknowledge_nc():
    licenses.acknowledge("materials-project-nc", "flag")


# --- the recordings' own numbers (V2: read without mace.builder.fetch) ------------------------------------

def _text(name):
    return (DATA / name).read_text(encoding="utf-8")


def _atom_lines(name, *, waters=False, model="1"):
    """The kept ATOM/HETATM lines of an mmCIF file by a whitespace split of the _atom_site columns."""
    lines = _text(name).splitlines()
    cols = [l.split(".", 1)[1].strip() for l in lines if l.startswith("_atom_site.")]
    alt, comp = cols.index("label_alt_id"), cols.index("label_comp_id")
    mod = cols.index("pdbx_PDB_model_num") if "pdbx_PDB_model_num" in cols else None
    out = []
    for l in lines:
        if not l.startswith(("ATOM ", "HETATM")):
            continue
        f = l.split()
        if (mod is not None and f[mod] != model) or f[alt] not in (".", "A") or (f[comp] == "HOH" and not waters):
            continue
        out.append(f)
    return out, cols


def _cif_item(name, tag):
    m = re.search(r"^%s\s+(.+)$" % re.escape(tag), _text(name), re.M)
    return m.group(1).strip().strip("'\"") if m else None


def _json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


# --- 1. offline, per provider ------------------------------------------------------------------------

@needs_ase
def test_cod_crystal_with_its_license_and_authors(wire):
    built = run("fetch.cod", **{"cod.id": 1000053})
    s = built.structure
    formula = _cif_item("cod/1000053.cif", "_chemical_formula_sum").split()          # 'Mg O'
    z = int(_cif_item("cod/1000053.cif", "_cell_formula_units_Z"))                   # 4
    per_formula = sum(int(re.sub(r"^[A-Za-z]+", "", t) or 1) for t in formula)
    assert s.periodicity == 3 and s.n_sites == per_formula * z == 8
    p = prov(built)
    assert p["source_id"] == "cod:1000053" and p["source_url"] == ENTRIES["cod/1000053.cif"]["url"]
    assert p["source_license"] == licenses.COMPONENTS["cod"].license == "CC0-1.0"
    block = _text("cod/1000053.cif").split("_publ_author_name", 1)[1].split("_publ_section_title", 1)[0]
    authors = re.findall(r"^'(.+)'$", block, re.M)
    assert authors and all(a in p["attribution"] for a in authors)
    assert [r["url"] for r in wire.requests] == [ENTRIES["cod/1000053.cif"]["url"]]


@needs_ase
@pytest.mark.parametrize("waters", [False, True])
def test_rcsb_deposited_atoms_with_labels_and_groups(wire, waters):
    built = run("fetch.rcsb", **{"rcsb.id": "1p9i", "rcsb.waters": waters})
    s = built.structure
    rows, cols = _atom_lines("rcsb/1P9I.cif", waters=waters)
    assert s.periodicity == 0 and s.n_sites == len(rows)
    chain, comp, seq = cols.index("auth_asym_id"), cols.index("label_comp_id"), cols.index("auth_seq_id")
    atom = cols.index("label_atom_id")
    assert list(s.labels) == [r[atom] for r in rows]
    assert list(s.groups) == [f"{r[chain]}:{r[comp]}:{r[seq]}" for r in rows]
    assert ("HOH" in {g.split(":")[1] for g in s.groups}) is waters
    assert re.match(r"^A:[A-Z]{3}:\d+$", s.groups[0])                               # BK110 "A:HIS:64" form
    p = prov(built)
    assert p["source_id"] == "rcsb:1P9I" and p["source_license"] == licenses.COMPONENTS["rcsb"].license == "CC0-1.0"
    assert _cif_item("rcsb/1P9I.cif", "_audit_author.name") in p["attribution"]      # 'Ivaninskii, S.'


@needs_ase
def test_rcsb_model_that_the_entry_lacks_is_refused(wire):
    assert refusals("fetch.rcsb", **{"rcsb.id": "1P9I", "rcsb.model": 2}) == [
        fetch.R_FETCH_1.format(provider="RCSB PDB", id="1P9I model 2")]


@needs_ase
def test_rcsb_crystal_fills_the_unit_cell(wire):
    built = run("fetch.rcsb", **{"rcsb.id": "1P9I", "rcsb.crystal": True})
    s = built.structure
    rows, _ = _atom_lines("rcsb/1P9I.cif")
    z = int(_cif_item("rcsb/1P9I.cif", "_cell.Z_PDB"))                              # 8 (C 2 2 21, one chain)
    assert s.periodicity == 3 and s.n_sites == len(rows) * z
    a = float(_cif_item("rcsb/1P9I.cif", "_cell.length_a"))
    b = float(_cif_item("rcsb/1P9I.cif", "_cell.length_b"))
    c = float(_cif_item("rcsb/1P9I.cif", "_cell.length_c"))
    lengths = sorted(sum(x * x for x in v) ** 0.5 for v in s.lattice)
    assert lengths == pytest.approx(sorted((a, b, c)), abs=1e-6)
    assert len(s.labels) == len(s.groups) == s.n_sites and s.groups[0].startswith("A:")


def test_afdb_latest_version_is_resolved_and_recorded(wire):
    built = run("fetch.afdb", **{"afdb.uniprot": "P01542"})
    api = _json("afdb/P01542.json")[0]
    s = built.structure
    rows, _ = _atom_lines("afdb/AF-P01542-F1-model_v6.cif")
    assert s.periodicity == 0 and s.n_sites == len(rows)
    assert len(dict.fromkeys(s.groups)) == api["uniprotEnd"] - api["uniprotStart"] + 1 == 46
    rec = built.info["record"]
    assert json.loads(rec.recipe)["params"]["afdb.version"] == api["latestVersion"]
    p = prov(built)
    assert p["source_id"] == f"afdb:P01542@v{api['latestVersion']}" and p["source_url"] == api["cifUrl"]
    assert p["source_license"] == licenses.COMPONENTS["afdb"].license == "CC-BY-4.0"
    assert licenses.COMPONENTS["afdb"].attribution in p["attribution"]
    assert [r["url"] for r in wire.requests] == [ENTRIES["afdb/P01542.json"]["url"], api["cifUrl"]]


def test_afdb_pinned_versions(wire):
    latest = _json("afdb/P01542.json")[0]["latestVersion"]
    built = run("fetch.afdb", **{"afdb.uniprot": "P01542", "afdb.version": latest})
    assert prov(built)["source_id"] == f"afdb:P01542@v{latest}"
    # an older version the API lists but the file server no longer has (recorded 404)
    assert refusals("fetch.afdb", **{"afdb.uniprot": "P01542", "afdb.version": 4}) == [
        fetch.R_FETCH_1.format(provider="AlphaFold DB", id="P01542 v4")]
    # a version the API does not list: refused without asking for a file
    n = len(wire.requests)
    assert refusals("fetch.afdb", **{"afdb.uniprot": "P01542", "afdb.version": 99}) == [
        fetch.R_FETCH_1.format(provider="AlphaFold DB", id="P01542 v99")]
    assert len(wire.requests) == n + 1


def test_oqmd_crystal_with_its_citation(wire):
    built = run("fetch.oqmd", **{"oqmd.id": "4061484"})
    doc = _json("oqmd/4061484.json")["data"]
    assert built.structure.periodicity == 3 and built.structure.n_sites == doc["attributes"]["nsites"]
    p = prov(built)
    assert p["source_id"] == "oqmd:4061484" and p["source_license"] == licenses.COMPONENTS["oqmd"].license
    assert "doi:10.1007/s11837-013-0755-4" in p["attribution"]
    assert B.get("fetch.oqmd").citations


# --- 2. the Materials Project terms (BK76) --------------------------------------------------------------

MP_BYC = ENTRIES["mp/mp-149.json"]["url"]
MP_ALL = ENTRIES["mp/mp-149_BY-NC.synthetic.json"]["url"]
MP_DOC = "mp/mp-149.json"                         # the real keyed answer (round 85)


@pytest.fixture
def mp_key(monkeypatch):
    key = secrets.token_hex(16)
    monkeypatch.setenv("MP_API_KEY", key)
    return key


def test_the_recorded_answer_and_the_alpha_id():
    """The two keyed answers: round 43's, asked as the brief wrote it (no ``_fields``), holds the default field only;
    round 85's, asked with ``fetch.MP_FIELDS``, holds the document with its license label. Both name mp-149 by its
    AlphaID. V2: docs.materialsproject.org/data-production/identifiers (read 2026-11-11): base 26, a = 0 ... z = 25,
    "2026 = czy", padded to 8 letters ("mp-aaaaaczy")."""
    body = _json("mp/mp-149_default_fields.json")
    assert body["meta"]["default_fields"] == ["material_id"] and body["data"] == [{"material_id": "mp-aaaaaaft"}]
    (doc,) = _json(MP_DOC)["data"]
    assert sorted(doc) == sorted(fetch.MP_FIELDS.split(",")) and doc["material_id"] == "mp-aaaaaaft"
    assert doc["builder_meta"]["license"] == "BY-C" and doc["nsites"] == len(doc["structure"]["sites"]) == 2
    assert ENTRIES[MP_DOC]["keyed"] and not ENTRIES[MP_DOC]["synthetic"]
    assert fetch._mp_number("mp-aaaaaczy") == fetch._mp_number("mp-2026") == ("mp", 2026)
    assert fetch._mp_number("mp-aaaaaaft") == ("mp", 5 * 26 + 19) == fetch._mp_number("mp-149")
    assert "_fields=" in MP_BYC and "nsites" in fetch.MP_FIELDS and "structure" in fetch.MP_FIELDS


def test_an_answer_without_a_license_label_is_refused(wire, mp_key):
    wire.serve(MP_BYC, "mp/mp-149_default_fields.json")       # the default-fields answer: no builder_meta
    assert refusals("fetch.mp", **{"mp.id": "mp-149"}) == [fetch.R_FETCH_3.format(id="mp-149",
                                                                                  license="not labeled")]
    odd = _json(MP_DOC)
    odd["data"][0]["builder_meta"] = ["BY-C"]           # a malformed answer is refused, never a crash
    wire.serve(MP_BYC, body=json.dumps(odd).encode())
    assert refusals("fetch.mp", **{"mp.id": "mp-149"}) == [fetch.R_FETCH_3.format(id="mp-149",
                                                                                  license="not labeled")]


@pytest.mark.parametrize("acknowledged", [False, True])
def test_mp_always_asks_for_by_c(wire, mp_key, acknowledged):
    if acknowledged:
        acknowledge_nc()
    built = run("fetch.mp", **{"mp.id": "mp-149"})
    doc = _json(MP_DOC)["data"][0]
    assert built.structure.periodicity == 3 and built.structure.n_sites == doc["nsites"]
    (req,) = wire.requests
    assert req["url"] == MP_BYC and "license=BY-C" in req["url"] and req["headers"][KEY_HEADER] == mp_key
    p = prov(built)
    assert doc["builder_meta"]["license"] == "BY-C" and p["source_license"] == "CC-BY-4.0"
    assert f"(database {doc['builder_meta']['database_version']})" in p["attribution"]
    assert p["source_id"] == "mp:mp-149" and "license_tag" not in p and "doi:10.1063/1.4812323" in p["attribution"]


def test_mp_refuses_a_non_commercial_document(wire, mp_key):
    wire.serve(MP_BYC, "mp/mp-149_BY-NC.synthetic.json")
    assert refusals("fetch.mp", **{"mp.id": "mp-149"}) == [fetch.R_FETCH_3.format(id="mp-149", license="BY-NC")]


def test_endpoint_without_a_license_filter(wire, mp_key, monkeypatch):
    monkeypatch.setattr(fetch, "MP_STRUCTURE_ENDPOINT", "/materials/tasks/")
    assert fetch.MP_ENDPOINTS["/materials/tasks/"] is False
    assert refusals("fetch.mp", **{"mp.id": "mp-149"}) == [fetch.R_FETCH_5]
    assert wire.requests == []
    acknowledge_nc()
    url = "https://api.materialsproject.org/materials/tasks/?material_ids=mp-149&_fields=" + fetch.MP_FIELDS
    wire.serve(url, MP_DOC)
    built = run("fetch.mp_all", **{"mp.id": "mp-149"})
    assert built.structure.n_sites == _json(MP_DOC)["data"][0]["nsites"]
    assert [r["url"] for r in wire.requests] == [url]


def test_mp_all_needs_the_acknowledgment_and_tags_every_result(wire, mp_key):
    kind = B.get("fetch.mp_all")
    reasons = refusals("fetch.mp_all", **{"mp.id": "mp-149"})
    assert reasons == [NEEDS_ACK.format(what=kind.title, how=licenses.ACK_HOW.format(tool="materials-project-nc"))]
    assert wire.requests == []
    acknowledge_nc()
    wire.serve(MP_ALL, "mp/mp-149_BY-NC.synthetic.json")
    built = run("fetch.mp_all", **{"mp.id": "mp-149"})
    (req,) = wire.requests
    assert req["url"] == MP_ALL
    p = prov(built)
    assert p["license_tag"] == "(non-commercial)" and p["acknowledged"].startswith("materials-project-nc ")
    assert p["source_license"] == "CC-BY-NC-4.0"
    # BK34a: a build from it keeps the tag
    if importlib.util.find_spec("ase") is not None:
        derived = B.run(B.get("cell.supercell"), source=built.structure,
                        values={"supercell.matrix": ((2, 0, 0), (0, 1, 0), (0, 0, 1))})
        dp = dict(derived.info["record"].provenance)
        assert dp["license_tag"] == "(non-commercial)" and dp["source_license"] == "CC-BY-NC-4.0"


def test_mp_no_such_material_and_the_key_refused(wire, mp_key):
    assert refusals("fetch.mp", **{"mp.id": "mp-0"}) == [fetch.R_FETCH_1.format(provider="Materials Project",
                                                                               id="mp-0")]
    wire.serve(MP_BYC, "mp/401.json", status=401)
    assert refusals("fetch.mp", **{"mp.id": "mp-149"}) == [fetch.R_FETCH_KEY.format(code=401)]


def test_mp_ids_are_checked_before_any_request(wire, mp_key):
    with pytest.raises(RefusedError) as exc:
        run("fetch.mp", **{"mp.id": "149"})
    assert [r.axis for r in exc.value.refusals] == ["mp.id"] and wire.requests == []


# --- 3. the key (BK76, decision 47) ----------------------------------------------------------------

def test_the_key_is_only_in_the_request_header(wire, mp_key, tmp_path, caplog, capfd):
    caplog.set_level(logging.DEBUG, logger="mace")
    built = run("fetch.mp", **{"mp.id": "mp-149"})
    rec = built.info["record"]
    assert wire.requests[0]["headers"][KEY_HEADER] == mp_key                        # the one place it goes
    places = {"record": json.dumps(rec.to_dict()), "recipe": rec.recipe, "built": repr(built.record_fields)}
    side = record.write_sidecar(tmp_path / "Si.cif", rec)
    places["sidecar"] = side.read_text(encoding="utf-8")
    places["sidecar read back"] = json.dumps(record.read_sidecar(side).to_dict())
    if importlib.util.find_spec("ase") is not None:
        from mace.builder import store
        db = tmp_path / "materials.db"
        res = store.save(built.structure, rec, db=db, folder=tmp_path)
        assert not res.refusals, res.refusals
        with sqlite3.connect(str(db)) as c:
            places["materials row"] = json.dumps(c.execute("SELECT * FROM materials").fetchall())
    for code in (401, 500):
        wire.serve(MP_BYC, "mp/401.json", status=code)
        places[f"refusal {code}"] = " ".join(refusals("fetch.mp", **{"mp.id": "mp-149"}))
    out, err = capfd.readouterr()
    places["log"] = caplog.text
    places["output"] = out + err
    found = [name for name, text in places.items() if mp_key in text]
    assert found == []
    assert "api.materialsproject.org" in caplog.text                                 # the log names URLs only


def test_the_key_is_not_in_a_job_folder(wire, mp_key, tmp_path):
    pytest.importorskip("ase")
    from mace.builder import base, jobs
    run_jobs = getattr(jobs, "run", None)
    if run_jobs is None:
        pytest.skip("needs PB-A7's jobs.run")
    built = run("fetch.mp", **{"mp.id": "mp-149"})
    kind = base.BuilderKind(id="test.fetchjob", title="One candidate", group="fetch",
                            fn="test_bld_fetch:_one_candidate", accepts=(3,), produces=(3,), enumerates=True,
                            placement=base.Placement("Build", when="structure"))
    reg = B.Registry([kind])
    out = tmp_path / "job"
    run_jobs(kind, out=out, source=built.structure, values={}, registry=reg)
    for name in ("job.json", "index.jsonl"):
        assert mp_key not in (out / name).read_text(encoding="utf-8")


def _one_candidate(source, values, *, ctx=None, seed=None):
    yield source, {"copy": 1}


def test_without_the_key_the_kind_is_refused_before_any_request(wire):
    kind = B.get("fetch.mp")
    assert refusals("fetch.mp", **{"mp.id": "mp-149"}) == [deps.NEEDS_KEY.format(kind=kind.title)]
    assert wire.requests == []


# --- 4. network refusals (OQMD's kind needs no ase, so these run on every interpreter) -------------------------

COD_URL = ENTRIES["cod/1000053.cif"]["url"]
OQMD_URL = ENTRIES["oqmd/4061484.json"]["url"]
HAS_ASE = importlib.util.find_spec("ase") is not None


def _raise(exc):
    def action(request):
        raise exc
    return action


def test_not_found_is_r_fetch_1(wire):
    assert refusals("fetch.oqmd", **{"oqmd.id": "99999999999"}) == [
        fetch.R_FETCH_1.format(provider="OQMD", id="99999999999")]
    if HAS_ASE:                                   # fetch.cod and fetch.rcsb declare ase (BK105): grayed without it
        assert refusals("fetch.cod", **{"cod.id": 9999999}) == [fetch.R_FETCH_1.format(provider="COD", id="9999999")]
        assert refusals("fetch.rcsb", **{"rcsb.id": "0ZZZ"}) == [
            fetch.R_FETCH_1.format(provider="RCSB PDB", id="0ZZZ")]


@pytest.mark.parametrize("failure,reason", [
    (urllib.error.URLError(socket.timeout("timed out")), "timed out"),
    (TimeoutError("timed out"), "timed out"),
    (urllib.error.URLError(socket.gaierror(-2, "Name or service not known")), "the host name did not resolve"),
    (_http_error(OQMD_URL, 503), "HTTP 503 Service Unavailable"),
    (ConnectionResetError(104, "Connection reset by peer"), "the connection failed"),
])
def test_network_failures_are_r_fetch_2_and_never_cached(wire, failure, reason):
    wire.serve(OQMD_URL, action=_raise(failure))
    assert refusals("fetch.oqmd", **{"oqmd.id": "4061484"}) == [
        fetch.R_FETCH_2.format(provider="OQMD", reason=reason)]
    assert deps.status("oqmd") == (True, "") and B.availability(B.get("fetch.oqmd")) == ()


def test_an_unreadable_body_is_r_fetch_4(wire):
    wire.serve(OQMD_URL, body=b"<html>maintenance</html>")
    assert refusals("fetch.oqmd", **{"oqmd.id": "4061484"}) == [
        fetch.R_FETCH_4.format(provider="OQMD", error="not JSON (JSONDecodeError)")]
    with pytest.raises(ValueError, match="no _atom_site loop"):
        fetch.read_atom_site("data_1P9I\n_cell.length_a 1.0\n")
    if HAS_ASE:
        wire.serve(COD_URL, body=b"<html>maintenance</html>")
        (reason,) = refusals("fetch.cod", **{"cod.id": 1000053})
        assert reason.startswith(fetch.R_FETCH_4.format(provider="COD", error="")) and "\n" not in reason
        wire.serve(ENTRIES["rcsb/1P9I.cif"]["url"], body=b"data_1P9I\n_cell.length_a 1.0\n")
        assert refusals("fetch.rcsb", **{"rcsb.id": "1P9I"}) == [
            fetch.R_FETCH_4.format(provider="RCSB PDB", error="no _atom_site loop with Cartesian coordinates")]


def test_other_hosts_are_refused_before_and_after_the_call(wire):
    api = _json("afdb/P01542.json")
    api[0]["cifUrl"] = "https://files.example.org/AF-P01542-F1-model_v6.cif"
    wire.serve(ENTRIES["afdb/P01542.json"]["url"], body=json.dumps(api).encode())
    assert refusals("fetch.afdb", **{"afdb.uniprot": "P01542"}) == [
        fetch.R_FETCH_2.format(provider="AlphaFold DB", reason="not an https address on its host")]
    assert len(wire.requests) == 1                                                   # the file was never asked for
    wire.serve(OQMD_URL, "oqmd/4061484.json", final="https://mirror.example.org/structures/4061484")
    assert refusals("fetch.oqmd", **{"oqmd.id": "4061484"}) == [
        fetch.R_FETCH_2.format(provider="OQMD", reason="redirected to another host")]
    wire.serve(OQMD_URL, action=_raise(fetch._OffHost("redirected to another host")))    # the handler's refusal
    assert refusals("fetch.oqmd", **{"oqmd.id": "4061484"}) == [
        fetch.R_FETCH_2.format(provider="OQMD", reason="redirected to another host")]
    n = len(wire.requests)
    for url in ("http://www.crystallography.net/cod/1.cif", "https://example.org/cod/1.cif"):
        with pytest.raises(RefusedError):
            fetch._fetch("cod", "cod", url, "1")
    assert len(wire.requests) == n                                                   # refused before the call


def test_the_redirect_handler_stays_on_the_host():
    import urllib.request
    handler = fetch._SameHostRedirects()
    req = fetch.request_for(MP_BYC, "k")
    with pytest.raises(fetch._OffHost):
        handler.redirect_request(req, None, 302, "Found", email.message.Message(), "https://example.org/x")
    with pytest.raises(fetch._OffHost):
        handler.redirect_request(req, None, 302, "Found", email.message.Message(),
                                 MP_BYC.replace("https:", "http:"))
    same = handler.redirect_request(req, None, 302, "Found", email.message.Message(), MP_BYC + "&x=1")
    assert isinstance(same, urllib.request.Request) and same.full_url == MP_BYC + "&x=1"


def test_the_two_limits_are_adjustable(wire, monkeypatch):
    monkeypatch.setenv("MACE_BUILDER_FETCH_TIMEOUT", "7.5")
    monkeypatch.setenv("MACE_BUILDER_FETCH_MAX_MB", "0.001")         # 1000 bytes; the recorded answer has 1777
    assert len((DATA / "oqmd/4061484.json").read_bytes()) > 1000
    (reason,) = refusals("fetch.oqmd", **{"oqmd.id": "4061484"})
    assert wire.requests[0]["timeout"] == 7.5
    assert reason == fetch.R_FETCH_4.format(provider="OQMD", error="the answer is larger than 0.001 MB "
                                                                    "(MACE_BUILDER_FETCH_MAX_MB)")
    monkeypatch.delenv("MACE_BUILDER_FETCH_TIMEOUT")
    monkeypatch.setenv("MACE_BUILDER_FETCH_MAX_MB", "nonsense")      # an unreadable value: the default, logged
    assert run("fetch.oqmd", **{"oqmd.id": "4061484"}).structure.n_sites == 2
    assert wire.requests[-1]["timeout"] == fetch.TIMEOUT_S == 60.0


# --- 5. the search and the non-commercial setup ------------------------------------------------------------

def test_search_cod_rows_and_limit(wire):
    built = run("fetch.search", **{"search.elements": ("Sc", "N")})
    rows = built.report["rows"]
    recorded = _json("cod/search_N_Sc_exclusive.json")
    assert built.report["provider"] == "cod" and built.report["kind"] == "fetch.cod"
    assert [r["id"] for r in rows] == [r["file"] for r in recorded]
    assert all(r["formula"] == "N Sc" for r in rows)
    capped = run("fetch.search", **{"search.elements": ("Sc", "N"), "search.limit": 2})
    assert [r["id"] for r in capped.report["rows"]] == [r["file"] for r in recorded][:2]


def test_search_oqmd_rows(wire):
    if ENTRIES["oqmd/search_N_Sc_exclusive.json"].get("status") != 200:
        pytest.skip("the OQMD search answer was not recorded (status %s)"
                    % ENTRIES["oqmd/search_N_Sc_exclusive.json"].get("status"))
    built = run("fetch.search", **{"search.provider": "oqmd", "search.elements": ("Sc", "N")})
    recorded = _json("oqmd/search_N_Sc_exclusive.json")["data"]
    assert [r["id"] for r in built.report["rows"]] == [d["id"] for d in recorded][:50]
    assert built.report["kind"] == "fetch.oqmd"


def test_search_rcsb_has_no_element_query(wire):
    # RCSB PDB has no element search, so the search kind does not list it (the PDB is fetched by id: fetch.rcsb)
    assert refusals("fetch.search", **{"search.provider": "rcsb", "search.elements": ("Fe",)}) == [
        "'search.provider' must be one of cod, oqmd"]
    assert wire.requests == []


def test_setup_nc_records_only_with_consent(wire):
    hook = B.resolve(B.setup_hooks()["materials-project-nc"])
    lines = []
    assert hook(yes=False, accept_academic=False, tty=False, ask=None, out=lines.append) == 2
    assert licenses.acknowledgment("materials-project-nc") is None
    text = "".join(lines)
    assert fetch.MP_GNOME_TERMS_URL in text and "CC BY NC 4.0" in text
    assert hook(yes=True, accept_academic=True, tty=False, ask=None, out=lines.append) == 0     # the GUI's call
    rec = licenses.acknowledgment("materials-project-nc")
    assert rec["how"] == "gui" and rec["license"] == "CC-BY-NC-4.0"
    assert wire.requests == []                                                       # nothing downloaded
    assert B.availability(B.get("fetch.mp_all")) != ()                               # still needs the key


# --- 6. the guard, the recorder, rebuild ----------------------------------------------------------------

@pytest.mark.skipif(LIVE, reason="MACE_NET_TESTS=1: the guard is off")
def test_the_socket_guard_is_armed():
    with pytest.raises(pytest.fail.Exception, match="network access in an offline test"):
        run("fetch.oqmd", **{"oqmd.id": "4061484"})


def _recorder():
    spec = importlib.util.spec_from_file_location("record_builder_fetch", REPO / "tests" / "tools" /
                                                  "record_builder_fetch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_recorder_builds_the_requests_fetch_builds(tmp_path, monkeypatch):
    rec = _recorder()
    sentinel = secrets.token_hex(16)
    monkeypatch.setenv("MP_API_KEY", sentinel)
    captured = []
    monkeypatch.setattr(rec, "_open", lambda request, timeout: captured.append(request) or (200, "x/y", b"{}"))
    assert rec.UA == fetch.UA
    for entry in MANIFEST["entries"]:
        if entry["synthetic"]:
            continue
        rec.record(entry, data=tmp_path)
        r = captured[-1]
        mine = fetch.request_for(entry["url"], sentinel if entry["keyed"] else None)
        assert (r.full_url, sorted(r.header_items())) == (mine.full_url, sorted(mine.header_items()))
        assert ("X-api-key" in dict(r.header_items())) is entry["keyed"]
        assert sentinel not in (tmp_path / entry["file"]).read_text()


def test_the_manifest_matches_its_files():
    import hashlib
    total = 0
    for e in MANIFEST["entries"]:
        body = (DATA / e["file"]).read_bytes()
        total += len(body)
        assert b"\r\n" not in body or e["file"].endswith((".html", ".xml")), e["file"]
        assert e["license"] in ("CC0-1.0", "CC-BY-4.0"), e["file"]                    # commercial-safe only
        if not e["synthetic"]:
            assert e.get("sha256") == hashlib.sha256(body).hexdigest() and e["size"] == len(body), e["file"]
        assert "api_key" not in e["url"].lower() and "x-api-key" not in json.dumps(e).lower()
    assert total + len((DATA / "MANIFEST.json").read_bytes()) + len((DATA / "README.md").read_bytes()) <= 600_000


@needs_ase
def test_rebuild_fetches_again_and_compares(wire):
    built = run("fetch.cod", **{"cod.id": 1000053})
    rec = built.info["record"]
    report = record.rebuild(rec)
    assert report.verdict == "same"
    changed = _text("cod/1000053.cif").replace("_cell_length_a                   4.217",
                                                 "_cell_length_a                   4.300")
    assert changed != _text("cod/1000053.cif")
    wire.serve(COD_URL, body=changed.encode())
    report = record.rebuild(rec)
    assert report.verdict == "different" and dict(report.record.provenance)["source_id"] == "cod:1000053"


# --- the module's own rules ----------------------------------------------------------------------------

def test_hosts_reasons_and_kinds():
    from mace.codes.base import lint_reason
    for component, hosts in fetch.HOSTS.items():
        assert hosts[0] == deps.COMPONENTS[component].target
    texts = [fetch.R_FETCH_1.format(provider="RCSB PDB", id="pdb_00001p9i model 12"),
             fetch.R_FETCH_2.format(provider="AlphaFold DB", reason="HTTP 503 Service Unavailable"),
             fetch.R_FETCH_3.format(id="mvc-12345678", license="BY-NC"),
             fetch.R_FETCH_4.format(provider="Materials Project", error="x" * 60), fetch.R_FETCH_5,
             fetch.R_FETCH_KEY.format(code=403), fetch.R_SEARCH.format(provider="RCSB PDB")]
    assert [lint_reason(t) for t in texts] == [[]] * len(texts)
    kinds = {k.id: k for k in B.kinds() if k.group == "fetch"}
    assert sorted(kinds) == ["fetch.afdb", "fetch.cod", "fetch.mp", "fetch.mp_all", "fetch.oqmd", "fetch.rcsb",
                             "fetch.search"]
    assert all(k.pool and k.accepts == () and k.placement.category == "Build: Fetch" for k in kinds.values())
    assert kinds["fetch.search"].replay == "stored" and kinds["fetch.search"].produces == ()
    assert B.setup_hooks()["materials-project-nc"] == "mace.builder.fetch:setup_nc"


def test_read_atom_site_reads_quoted_names():
    # X1b-30: a nucleic-acid atom name holds a quote, so mmCIF quotes it ("O5'"); one line by hand, the
    # columns of _atom_site as in the PDB's files
    text = ("data_x\nloop_\n_atom_site.group_PDB\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
            "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
            "_atom_site.Cartn_z\n_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n"
            "ATOM O \"O5'\" . DG 1.0 2.0 3.0 1 B\nATOM C \"C5'\" . DG 1.5 2.0 3.0 1 B\n")
    s = fetch.read_atom_site(text)
    assert s.labels == ("O5'", "C5'") and s.groups == ("B:DG:1", "B:DG:1") and s.numbers == (8, 6)


@pytest.mark.parametrize("value,ok", [("1P9I", True), ("1p9i", True), ("pdb_00001p9i", True), ("P9I", False),
                                      ("ABCD", False), ("pdb_1p9i", False)])
def test_pdb_ids(value, ok):
    assert (fetch.check_rcsb_id({"rcsb.id": value}, None, None) == []) is ok


# --- 7. live (MACE_NET_TESTS=1 only) ------------------------------------------------------------------

live = pytest.mark.skipif(not LIVE, reason="MACE_NET_TESTS=1 not set")


@live
@needs_ase
def test_live_cod():
    assert run("fetch.cod", **{"cod.id": 1000053}).structure.n_sites == 8           # 'Mg O' x Z 4


@live
def test_live_rcsb_afdb_oqmd():
    rows, _ = _atom_lines("rcsb/1P9I.cif")
    assert run("fetch.rcsb", **{"rcsb.id": "1P9I"}).structure.n_sites == len(rows)
    api = _json("afdb/P01542.json")[0]
    s = run("fetch.afdb", **{"afdb.uniprot": "P01542"}).structure
    assert len(set(s.groups)) == api["uniprotEnd"] - api["uniprotStart"] + 1
    doc = _json("oqmd/4061484.json")["data"]
    assert run("fetch.oqmd", **{"oqmd.id": "4061484"}).structure.n_sites == doc["attributes"]["nsites"]


@pytest.mark.skipif(not LIVE or not os.environ.get("MP_API_KEY"),
                    reason="MACE_NET_TESTS=1 not set" if not LIVE else "MP_API_KEY not set")
def test_live_mp():
    """Marcus's own run only: round 43 allowed one keyed recording request, made by PB-R1; no agent, INT or REV
    runs this case (CRT-P1-2 M10)."""
    doc = _json(MP_DOC)["data"][0]
    assert run("fetch.mp", **{"mp.id": "mp-149"}).structure.n_sites == doc["nsites"]


def test_the_search_waits_longer_than_a_single_fetch_and_both_are_adjustable(wire, monkeypatch):
    """The element search has its own default timeout, 180 s, and a single entry keeps 60 s; MACE_BUILDER_FETCH_TIMEOUT
    sets both (decision 58, 2026-10-29: "make sure users have sensible ways or options to modify those things"). The
    180 s is a design default with no independent source: OQMD's element search took 37 to 150 s in PB-R1's live
    runs of 2026-11-11, so 60 s cut it off. The recorded wire answers here, no network."""
    monkeypatch.delenv("MACE_BUILDER_FETCH_TIMEOUT", raising=False)
    run("fetch.search", **{"search.elements": ("Sc", "N")})
    assert wire.requests[-1]["timeout"] == fetch.SEARCH_TIMEOUT_S == 180.0
    run("fetch.oqmd", **{"oqmd.id": "4061484"})
    assert wire.requests[-1]["timeout"] == fetch.TIMEOUT_S == 60.0
    monkeypatch.setenv("MACE_BUILDER_FETCH_TIMEOUT", "12")
    run("fetch.search", **{"search.elements": ("Sc", "N")})
    run("fetch.oqmd", **{"oqmd.id": "4061484"})
    assert [r["timeout"] for r in wire.requests[-2:]] == [12.0, 12.0]
