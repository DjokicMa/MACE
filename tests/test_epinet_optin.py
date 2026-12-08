"""EPINET as an acknowledged non-commercial opt-in (BUILDER §15.5, BK17, BK25, BK76a, BK77, BK79): the two kinds
``topology.epinet`` and ``framework.build_epinet``, the setup ``mace build setup epinet`` (the dated acknowledgment,
then the download) and the "(non-commercial)" tag on every result.

No network and no EPINET data: the archive is a synthetic two-net zip in EPINET's form, written by
``tests/data/builder_epinet/make_nets.py`` into each test's own folder and read through the test seam
``MACE_EPINET_ARCHIVE_URL`` (a ``file://`` address, honored only with ``MACE_BUILDER_TEST_HOOKS=1``); the PORMAKE
worker is ``tests/data/builder_epinet/fake_worker.py``. Every case keeps ``XDG_DATA_HOME`` and the config folder
inside ``tmp_path``.

Sources of the expected values (VERIFY_RULES V2):
- the license sentence, the rights URL, the DOI, the two related works, the archive's address, name, size, MD5
  and Last-Modified date: the record pages read on 2026-11-16 (Research Data Australia
  ``https://researchdata.edu.au/periodic-net-records-sqc1-sqc14645/3879526``; the ANU Data Commons file list of
  ``anudc:6420``: "snet-cgd-files.zip", MD5 ``641f7e807de98a6d215947f695c2a5bb``, Last Modified
  2025-11-05T12:00:20Z), copied here as literals from the PB-EPI brief and the download of that day (13,464,130
  bytes; SHA-256 ``5e2d8f36…72fcd`` computed from the downloaded file), never read from the module under test;
- the kinds' ids, titles, menu titles, orders, components and keys: BUILDER §15.5 and the PB-EPI brief §1.1;
  R-epi-1's text: §15.5's refusal list; NEEDS_ACK and ACK_HOW: ``mace.core.refusal`` and ``licenses.ACK_HOW``
  (the gate's own texts, compared, not re-derived);
- the nets: ``pcu`` and ``dia`` written by hand from their definitions (``make_nets.py``); rock salt is ``pcu``
  and diamond ``dia`` (the textbook nets, as ``tests/test_analysis_structure_tools.py`` names them), so their
  EPINET ids here are the synthetic ``sqc1`` and ``sqc90002``; ``pcu``'s coordination sequence 6, 18, 38, 66, 102,
  146, 198, 258, 326, 402 is EPINET's sqc1 page's and RCSR's (``rcsr_data/3dall.txt``, bundled), as is ``dia``'s;
- the settings PORMAKE needs (``:2`` for the two-origin groups, ``:H`` on hexagonal axes): PORMAKE's own topology
  files spell them so (``dia.cgd``: ``GROUP Fd-3m:2``); the list of two-origin groups is compared with spglib's
  Hall-symbol table (the settings with an origin ``choice`` of "1" and "2"), an independent source.
"""
import hashlib
import importlib.util
import json
import os
import re
import stat
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

DATA = REPO_ROOT / "tests" / "data" / "builder_epinet"
FAKE_WORKER = DATA / "fake_worker.py"
IDS = ("topology.epinet", "framework.build_epinet")
TITLES = {"topology.epinet": "Identify topology against EPINET (non-commercial)",
          "framework.build_epinet": "Framework from an EPINET net (non-commercial)"}
MENU = {"topology.epinet": ("Identify Topology (EPINET, non-commercial)…", 70, "structure"),
        "framework.build_epinet": ("Framework from an EPINET Net (non-commercial)…", 40, "always")}
R_EPI_1 = "{net} is not in the downloaded EPINET list"
SETUP_HOW = "mace build setup epinet --accept-academic-license"
TAG = "(non-commercial)"
# the record, copied (V2)
LICENSE_TEXT = ("This data is made available under the Creative Commons License CC BY-NC-SA. Details of the license "
                "can be found at http://creativecommons.org.au/licenses.")
RIGHTS_URL = "http://creativecommons.org/licenses/by-nc-sa/4.0/"
RECORD_URL = "https://researchdata.edu.au/periodic-net-records-sqc1-sqc14645/3879526"
DOI = "10.25911/HQ20-MJ54"
RELATED = ("10.1107/S0108767308040592", "10.1016/j.solidstatesciences.2006.04.001")
ARCHIVE_URL = "https://datacommons.anu.edu.au/DataCommons/rest/records/anudc:6420/data/snet-cgd-files.zip"
ARCHIVE = {"bytes": 13464130, "md5": "641f7e807de98a6d215947f695c2a5bb",
           "sha256": "5e2d8f36dee5e6816e86b50993b40a15ac104247f635620d3ef1be5f6a872fcd", "date": "2025-11-05"}
PCU_CS = [6, 18, 38, 66, 102, 146, 198, 258, 326, 402]
PORMAKE_DOIS = ("10.1021/acsami.1c02471", "10.1021/ar800124u", "10.5281/zenodo.3370144")


def _make_nets():
    spec = importlib.util.spec_from_file_location("bld_epinet_make_nets", DATA / "make_nets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


NETS = _make_nets()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _today():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class Paths:
    def __init__(self, tmp):
        self.tmp = Path(tmp)
        self.data = self.tmp / "data"
        self.config = self.tmp / "xdg" / "mace"
        self.folder = self.data / "mace-tool" / "builder" / "epinet"
        self.ack = self.config / "licenses" / "epinet.json"
        self.archive = self.tmp / "snet-cgd-files.zip"

    def env(self, archive=None, sha=None):
        e = {"XDG_DATA_HOME": str(self.data), "MACE_CONFIG_DIR": str(self.config), "MACE_BUILDER_TEST_HOOKS": "1",
             "MACE_EPINET_ARCHIVE_URL": Path(archive or self.archive).resolve().as_uri()}
        e["MACE_EPINET_ARCHIVE_SHA256"] = sha or _sha(archive or self.archive)
        return e


@pytest.fixture
def epi(tmp_path, monkeypatch):
    """A fresh state: no acknowledgment, no nets; the synthetic archive written; the seams set."""
    from mace.builder import deps
    p = Paths(tmp_path)
    NETS.write(p.archive)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    for k, v in p.env().items():
        monkeypatch.setenv(k, v)
    deps.reset()
    yield p
    deps.reset()


def _setup(accept=True, yes=True):
    from mace.builder import deps, frameworks
    lines = []
    rc = frameworks.setup_epinet(yes=yes, accept_academic=accept, tty=False, ask=input, out=lines.append)
    deps.reset()
    return rc, "".join(lines)


@pytest.fixture
def ready(epi):
    rc, text = _setup()
    assert rc == 0, text
    return epi


def _kind(kid):
    from mace import builder
    return builder.get(kid)


def _run(kid, source=None, values=None):
    from mace import builder
    return builder.run(_kind(kid), source=source, values=values or {})


def _core(atoms):
    from mace.core.structure import Structure
    return Structure.from_cell([int(z) for z in atoms.numbers], atoms.positions.tolist(), atoms.cell[:].tolist(),
                               pbc=(True, True, True))


def _nacl():
    build = pytest.importorskip("ase.build")
    return _core(build.bulk("NaCl", "rocksalt", a=5.64, cubic=True))


def _diamond():
    build = pytest.importorskip("ase.build")
    return _core(build.bulk("C", "diamond", a=3.567, cubic=True))


# --- declarations (BUILDER §15.5, the brief §1.1) ------------------------------------------------------------

def test_declarations():
    from mace import builder
    from mace.builder.kinds import topology as kt
    kinds = {k.id: k for k in kt.KINDS if k.id in IDS}
    assert tuple(kinds) == IDS
    for kid, k in kinds.items():
        menu, order, when = MENU[kid]
        assert k.title == TITLES[kid] and k.group == "frameworks" and k.pool is True and k.seeded is False
        assert (k.placement.category, k.placement.order, k.placement.when, k.placement.menu_title) == \
            ("Build: Frameworks", order, when, menu)
        assert set(RELATED) <= set(k.citations)
    t, f = kinds["topology.epinet"], kinds["framework.build_epinet"]
    assert t.components == ("epinet",) and t.accepts == (3,) and t.produces == () and t.replay == "exact"
    assert t.fn == "mace.builder.frameworks:identify_epinet" and t.panel == "builder_topology"
    assert [s.key for s in t.params] == ["topology.mode", "topology.tolerance"]
    assert f.components == ("pormake", "epinet") and f.accepts == () and f.produces == (3,)
    assert f.replay == "tolerance" and f.replay_tol == 0.1 and f.fn == "mace.builder.frameworks:build_epinet"
    assert set(PORMAKE_DOIS) <= set(f.citations)
    specs = {s.key: s for s in f.params}
    assert list(specs) == ["epinet.net", "framework.nodes", "framework.edges", "framework.blocks",
                           "framework.rmsd_max", "framework.overlap", "epinet.embedding"]
    net, emb = specs["epinet.net"], specs["epinet.embedding"]
    assert (net.type, net.default, net.required, net.check_fn) == \
        ("str", None, True, "mace.builder.frameworks:check_epinet_net")
    assert (emb.type, emb.default, tuple(emb.choices), emb.advanced) == \
        ("choice", "relaxed", ("relaxed", "maximal"), True)
    fb = {s.key: s for s in builder.get("framework.build").params}
    for key in ("framework.edges", "framework.blocks", "framework.rmsd_max", "framework.overlap"):
        assert specs[key].to_dict() == fb[key].to_dict()
    assert kt.SETUP == {"epinet": "mace.builder.frameworks:setup_epinet"}
    assert builder.default_registry().setup_hooks()["epinet"] == "mace.builder.frameworks:setup_epinet"


def test_constants_are_the_records():
    from mace.analysis import epinet
    from mace.builder import frameworks, licenses
    assert epinet.LICENSE_TEXT == LICENSE_TEXT and epinet.LICENSE_URL == RIGHTS_URL
    assert epinet.RECORD_URL == RECORD_URL and epinet.DOI == DOI and epinet.RELATED == RELATED
    assert epinet.ARCHIVE_URL == ARCHIVE_URL and epinet.ARCHIVE_NAME == "snet-cgd-files.zip"
    assert (epinet.ARCHIVE_BYTES, epinet.ARCHIVE_MD5, epinet.ARCHIVE_SHA256, epinet.ARCHIVE_DATE) == \
        (ARCHIVE["bytes"], ARCHIVE["md5"], ARCHIVE["sha256"], ARCHIVE["date"])
    assert epinet.NETS == 14645
    assert frameworks.R_EPI_1 == R_EPI_1
    c = licenses.COMPONENTS["epinet"]
    assert (c.license, c.verdict, c.commercial, c.ack_required, c.tag, c.noun, c.url) == \
        ("CC-BY-NC-SA-4.0", "opt-in", False, True, TAG, "data", RECORD_URL)
    terms = "\n".join(frameworks.EPINET_TERMS)
    for text in (LICENSE_TEXT, RIGHTS_URL, RECORD_URL, DOI) + RELATED:
        assert text in terms
    assert '"(non-commercial)"' in terms


def test_two_origin_groups_are_spglibs():
    spglib = pytest.importorskip("spglib")
    from mace.analysis import epinet
    two = set()
    for hall in range(1, 531):
        with warnings.catch_warnings():                     # older spglib warns about its error handling
            warnings.simplefilter("ignore", DeprecationWarning)
            t = spglib.get_spacegroup_type(hall)
        get = (lambda k: getattr(t, k)) if hasattr(t, "choice") else (lambda k: t[k])
        if get("choice") == "2":
            two.add(get("international_short").replace(" ", "").replace("_", ""))
    assert epinet.TWO_ORIGINS - two == {"Ccca"} and two <= epinet.TWO_ORIGINS   # No. 68's old symbol too
    assert epinet.pormake_group("Fd-3m", [1, 1, 1, 90, 90, 90]) == "Fd-3m:2"
    assert epinet.pormake_group("R-3m", [3.7, 3.7, 7.2, 90, 90, 120]) == "R-3m:H"
    assert epinet.pormake_group("R-3m", [3.0, 3.0, 3.0, 70, 70, 70]) == "R-3m:R"
    assert epinet.pormake_group("C12/c1", [2, 2, 2, 90, 92, 90]) == "C12/c1"
    assert epinet.pormake_group("Pm-3m", [1, 1, 1, 90, 90, 90]) == "Pm-3m"


# --- (1) fresh state: listed, grayed, the acknowledgment first ------------------------------------------------

def test_fresh_state_grays_both_kinds_with_the_acknowledgment_first(epi):
    from mace import builder
    from mace.builder import deps, licenses
    from mace.core.refusal import NEEDS_ACK
    assert SETUP_HOW in licenses.ACK_HOW.format(tool="epinet")
    man = {k["id"]: k for k in builder.manifest()["kinds"]}
    for kid in IDS:
        e = man[kid]
        assert e["available"] is False
        reasons = [r["reason"] for r in e["refusals"]]
        assert reasons[0] == NEEDS_ACK.format(what=TITLES[kid], how=licenses.ACK_HOW.format(tool="epinet"))
        assert SETUP_HOW in reasons[0]
        assert deps.MISSING_ASSET.format(kind=TITLES[kid], tool="epinet") in reasons
        assert e["placement"]["category"] == "Build: Frameworks"


def test_mcp_lists_both_tools_grayed_and_names_the_cli_setup(epi, tmp_path):
    from mace.builder import licenses, mcp
    from mace.core.refusal import NEEDS_ACK
    assert {k: mcp.builder_describe(k)["run_with"] for k in ("topology.epinet", "framework.build_epinet")} == {
        "topology.epinet": "builder_report", "framework.build_epinet": "builder_run"}
    listed = {k["id"]: k for k in mcp.builder_list(full=True)["kinds"]}
    for kid in IDS:
        assert listed[kid]["available"] is False
        assert listed[kid]["refusals"][0]["reason"] == NEEDS_ACK.format(what=TITLES[kid],
                                                                         how=licenses.ACK_HOW.format(tool="epinet"))
    pytest.importorskip("ase")
    from ase.build import bulk
    from ase.io import write
    from mace.mcp_server.context import ServerConfig, ToolContext, ToolError
    write(str(tmp_path / "NaCl.cif"), bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    with pytest.raises(ToolError) as e:
        mcp._run_tool(ToolContext(ServerConfig(root=tmp_path)), "topology.epinet", {"path": "NaCl.cif"})
    assert SETUP_HOW in str(e.value)


# --- (2) the setup refused, (3) accepted -------------------------------------------------------------------------

def _cli(p, *args, archive=None, sha=None, timeout=300):
    env = mace_env(p.tmp, **p.env(archive, sha))
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(p.tmp), env=env,
                          capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)


def test_cli_setup_without_the_flag_refuses_and_writes_nothing(epi):
    r = _cli(epi, "build", "setup", "epinet")
    assert r.returncode == 2, r.stdout + r.stderr
    assert LICENSE_TEXT in r.stdout and RECORD_URL in r.stdout and "--accept-academic-license" in r.stdout
    assert not epi.ack.exists() and not epi.folder.exists()
    assert not (epi.data / "mace-tool" / "builder").exists() or \
        not [x for x in (epi.data / "mace-tool" / "builder").iterdir() if "epinet" in x.name]


def test_cli_setup_with_the_flag_acknowledges_and_fetches(epi):
    r = _cli(epi, "build", "setup", "epinet", "--accept-academic-license", "--yes")
    assert r.returncode == 0, r.stdout + r.stderr
    rec = json.loads(epi.ack.read_text())
    assert set(rec) == {"id", "license", "how", "acknowledged_utc", "statement"}
    assert (rec["id"], rec["license"], rec["how"]) == ("epinet", "CC-BY-NC-SA-4.0", "flag")
    assert rec["acknowledged_utc"][:10] == _today()
    assert "this data" in rec["statement"] and TAG in rec["statement"]
    man = json.loads((epi.folder / "manifest.json").read_text())
    assert man["schema"] == "mace.builder.assets/1" and man["tool"] == "epinet" and "files" not in man
    assert man["sha256"] == _sha(epi.archive) and man["nets"] == 2 and man["version"] == ARCHIVE["date"]
    assert man["source"] == epi.archive.resolve().as_uri()
    assert sorted(x.name for x in (epi.folder / "nets").iterdir()) == ["sqc1.cgd", "sqc90002.cgd"]
    assert (epi.folder / "nets" / "sqc1.cgd").read_text() == NETS.PCU
    index = json.loads((epi.folder / "references.json").read_text())
    assert index["shells"] == 3 and index["nets"]["sqc1"] == [[6, 18, 38]]
    assert "2 nets" in r.stdout and TAG in r.stdout
    leftovers = [x.name for x in epi.folder.parent.iterdir() if x.name != "epinet"]
    assert leftovers == []
    stamp = (epi.folder / "manifest.json").stat().st_mtime_ns
    again = _cli(epi, "build", "setup", "epinet")
    assert again.returncode == 0, again.stdout + again.stderr
    assert "EPINET is set up: 2 nets" in again.stdout and LICENSE_TEXT not in again.stdout
    assert (epi.folder / "manifest.json").stat().st_mtime_ns == stamp


def test_a_wrong_checksum_unpacks_nothing_and_keeps_the_acknowledgment(epi, monkeypatch):
    want = "0" * 64
    monkeypatch.setenv("MACE_EPINET_ARCHIVE_SHA256", want)
    rc, text = _setup()
    assert rc == 1, text
    assert _sha(epi.archive) in text and want in text and "nothing was unpacked" in text
    assert not epi.folder.exists()
    assert [x.name for x in epi.folder.parent.iterdir()] == []
    assert json.loads(epi.ack.read_text())["id"] == "epinet"


def test_members_outside_the_folder_or_not_nets_are_not_written(epi, monkeypatch):
    bad = epi.tmp / "bad.zip"
    NETS.write(bad, extra={"../x.cgd": "not a net", "../sqc5.cgd": NETS.PCU, "/sqc6.cgd": NETS.PCU,
                           "snet-cgd-files/notes.txt": "x", "snet-cgd-files/sub/../../sqc7.cgd": NETS.PCU})
    monkeypatch.setenv("MACE_EPINET_ARCHIVE_URL", bad.resolve().as_uri())
    monkeypatch.setenv("MACE_EPINET_ARCHIVE_SHA256", _sha(bad))
    rc, text = _setup()
    assert rc == 0, text
    assert sorted(x.name for x in (epi.folder / "nets").iterdir()) == ["sqc1.cgd", "sqc90002.cgd"]
    written = sorted(str(x.relative_to(epi.tmp)) for x in epi.tmp.rglob("*") if x.is_file())
    assert not [w for w in written if w.endswith(("x.cgd", "sqc5.cgd", "sqc6.cgd", "sqc7.cgd", "notes.txt"))]


# --- (4) acknowledged, not fetched ---------------------------------------------------------------------------------

def test_acknowledged_without_the_nets_is_missing_asset(ready):
    import shutil
    from mace import builder
    from mace.builder import deps
    shutil.rmtree(ready.folder)
    deps.reset()
    for kid in IDS:
        refusals = builder.default_registry().availability(_kind(kid))
        reasons = [r.reason for r in refusals]
        assert reasons[-1] == deps.MISSING_ASSET.format(kind=TITLES[kid], tool="epinet")
        assert "mace build setup epinet" in reasons[-1]
        assert not any("acknowledge" in x for x in reasons)


# --- (5) topology.epinet ---------------------------------------------------------------------------------------------

def test_rock_salt_is_sqc1_and_diamond_the_second_net_tagged(ready):
    out = _run("topology.epinet", _nacl())
    rep = out.report
    assert rep["source"] == "EPINET" and rep["summary"]["topologies"] == ["sqc1"]
    net = rep["nets"][0]
    assert net["topology"] == "sqc1" and net["matches"][0]["source"] == "EPINET"
    assert net["matches"][0]["url"] == "https://epinet.anu.edu.au/sqc1"
    assert [c["cs"] for c in net["vertex_classes"]] == [PCU_CS]
    assert rep["license_tag"] == TAG and rep["acknowledged"] == _today()
    assert TAG.strip("()") in out.summary and _today() in out.summary
    assert set(RELATED) <= set(re.findall(r"doi:(\S+?)[;)]?(?:\s|$)", rep["citation"] + " "))
    pairs = out.info["record"].provenance
    assert ("license_tag", TAG) in pairs and ("acknowledged", f"epinet {_today()}") in pairs
    assert len(rep["overlay"]["frac"]) == 8
    dia = _run("topology.epinet", _diamond()).report
    assert dia["summary"]["topologies"] == ["sqc90002"] and dia["nets"][0]["topology"] == "sqc90002"


def test_a_net_epinet_lacks_is_a_result_not_a_refusal(ready):
    build = pytest.importorskip("ase.build")
    bcc = _core(build.bulk("Fe", "bcc", a=2.87, cubic=True))
    rep = _run("topology.epinet", bcc, {"topology.tolerance": 1.5}).report
    assert rep["summary"]["topologies"] == ["unknown"]
    assert "No EPINET net has these coordination sequences" in rep["summary"]["note"]


def test_rcsr_identify_is_unchanged_and_untagged(ready):
    pytest.importorskip("rdkit", reason="topology.identify declares RDKit")
    out = _run("topology.identify", _nacl())
    assert out.report["summary"]["topologies"] == ["pcu"] and "license_tag" not in out.report
    assert not [p for p in out.info["record"].provenance if p[0] in ("license_tag", "acknowledged")]


def test_cli_run_prints_the_tagged_report(ready):
    io = pytest.importorskip("ase.io")
    build = pytest.importorskip("ase.build")
    cif = ready.tmp / "NaCl.cif"
    io.write(str(cif), build.bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    r = _cli(ready, "build", "run", "topology.epinet", "--input", str(cif), "--no-input", timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    out = json.loads(r.stdout[r.stdout.index("{"):])
    assert out["report"]["summary"]["topologies"] == ["sqc1"] and out["report"]["license_tag"] == TAG
    assert TAG in r.stdout


# --- (6) framework.build_epinet --------------------------------------------------------------------------------------

def _make_env(data, blocks):
    from mace.builder import envs
    d = Path(data) / "mace-tool" / "builder" / "envs" / "pormake"
    (d / "bin").mkdir(parents=True)
    py = d / "bin" / "python"
    py.write_text("#!/bin/sh\nexit 1\n")
    py.chmod(py.stat().st_mode | stat.S_IXUSR)
    (d / "pins.json").write_text(json.dumps({
        "packages": list(envs.PORMAKE_PINS), "python": "3.12.16", "created_utc": "2026-11-16T00:00:00Z",
        "pormake": "0.2.3", "topologies": ["pcu", "dia"], "nodes": {"pcu": [6], "dia": [4]}, "blocks": blocks}))


@pytest.fixture
def worker(ready, monkeypatch):
    from mace.builder import deps, frameworks
    _make_env(ready.data, {"N6": 6, "N4": 4, "E2": 2, "UNREADABLE": 6})
    log = ready.tmp / "requests.jsonl"
    monkeypatch.setattr(frameworks, "WORKER_ARGV", [sys.executable, str(FAKE_WORKER), str(log)])
    deps.reset()
    ready.log = log
    return ready


def _requests(p):
    return [json.loads(x) for x in p.log.read_text().splitlines() if x.strip()]


def _rows(text, block):
    """The (keyword, values) rows of one CRYSTAL block of a synthetic EPINET file, continuation lines read as rows
    of the keyword above (the format of the README), written here without the module under test."""
    body = text.split(f"ID {block}", 1)[1].split("END", 1)[0]
    out, key = [], None
    for line in body.splitlines():
        tok = line.split()
        if not tok:
            continue
        if tok[0].isalpha():
            key, tok = tok[0], tok[1:]
        out.append((key, [float(x) if re.match(r"^-?\d", x) and "." in x else x for x in tok]))
    return out


def _unit_cell(rows):
    """The CELL row scaled so that the longest EDGE row is 1 (RCSR's unit edge, which PORMAKE's reader needs:
    it finds edges from node-to-edge-center distances up to 0.5 and 0.7); the synthetic cells are orthogonal, so an
    edge's length is the root of the summed squares of its fractional steps times the cell lengths."""
    cell = [r for k, r in rows if k == "CELL"][0]
    longest = max(sum(((e[3 + k] - e[k]) * cell[k]) ** 2 for k in range(3)) ** 0.5 for e in [r for k, r in rows
                                                                                       if k == "EDGE"])
    return [round(x / longest, 6) for x in cell[:3]] + cell[3:]


def test_the_worker_reads_the_chosen_embedding(worker):
    built = _run("framework.build_epinet", values={"epinet.net": "sqc1", "framework.nodes": "N6"})
    req = _requests(worker)[-1]
    assert req["request"]["op"] == "build" and req["request"]["nodes"] == ["N6"] and req["request"]["cgd"]
    assert not Path(req["request"]["cgd"]).exists()                      # the temporary file is gone
    lines = [x.split() for x in req["cgd"].splitlines()]
    assert lines[0] == ["CRYSTAL"] and lines[1] == ["NAME", "sqc1"] and lines[-1] == ["END"]
    rows = _rows(NETS.PCU, "sqc1_relaxed")
    assert [float(x) for x in lines[3][1:]] == _unit_cell(rows)
    assert lines[2] == ["GROUP", [r for k, r in rows if k == "GROUP"][0][0]]
    nodes = [[x[1], int(x[2])] + [float(v) for v in x[3:]] for x in lines if x[0] == "NODE"]
    assert nodes == [[r[0], int(r[1])] + r[2:] for k, r in rows if k == "ATOM"]
    edges = [[float(v) for v in x[1:]] for x in lines if x[0] == "EDGE"]
    assert edges == [r for k, r in rows if k == "EDGE"]
    rec = built.structure.origin
    assert rec.topology == "epinet:sqc1" and rec.building_blocks[0] == "node:0=N6"
    assert rec.provenance.count(("license_tag", TAG)) == 1
    assert rec.provenance.count(("acknowledged", f"epinet {_today()}")) == 1
    assert ("source_license", "CC-BY-NC-SA-4.0 (EPINET nets)") in rec.provenance
    assert "epinet:sqc1" in built.summary and "non-commercial" in built.summary
    _run("framework.build_epinet", values={"epinet.net": "sqc1", "framework.nodes": "N6",
                                           "epinet.embedding": "maximal"})
    lines = [x.split() for x in _requests(worker)[-1]["cgd"].splitlines()]
    rows = _rows(NETS.PCU, "sqc1_maximal")
    assert lines[2] == ["GROUP", "P4/mmm"] and [float(x) for x in lines[3][1:]] == _unit_cell(rows)
    assert [float(x) for x in lines[3][1:4]] == [round(1 / 1.2, 6), round(1 / 1.2, 6), 1.0]
    _run("framework.build_epinet", values={"epinet.net": "sqc90002", "framework.nodes": "N4"})
    assert "  GROUP Fd-3m:2" in _requests(worker)[-1]["cgd"].splitlines()


def test_refusals_unknown_net_wrong_count_wrong_points(worker):
    from mace.core.refusal import RefusedError
    from mace.builder import frameworks
    with pytest.raises(RefusedError) as e:
        _run("framework.build_epinet", values={"epinet.net": "sqc77", "framework.nodes": "N6"})
    assert R_EPI_1.format(net="sqc77") in [r.reason for r in e.value.refusals]
    with pytest.raises(RefusedError) as e:
        _run("framework.build_epinet", values={"epinet.net": "sqc1", "framework.nodes": "N6, N6"})
    assert frameworks.R_FW_1.format(t="sqc1", n=1) in [r.reason for r in e.value.refusals]
    with pytest.raises(RefusedError) as e:
        _run("framework.build_epinet", values={"epinet.net": "sqc1", "framework.nodes": "N4"})
    assert frameworks.R_FW_2.format(b="N4", c=4, i=0, t="sqc1", k=6) in [r.reason for r in e.value.refusals]
    with pytest.raises(RefusedError) as e:
        _run("framework.build_epinet", values={"epinet.net": "pcu", "framework.nodes": "N6"})
    assert frameworks.EPINET_ID in [r.reason for r in e.value.refusals]
    assert not worker.log.exists() or not _requests(worker)
    with pytest.raises(RefusedError) as e:              # PORMAKE's reader cannot place the net's edges
        _run("framework.build_epinet", values={"epinet.net": "sqc1", "framework.nodes": "UNREADABLE"})
    assert [r.reason for r in e.value.refusals] == [frameworks.NO_READ.format(
        net="sqc1", embedding="relaxed", message="Exception: Invalid cgd file: sqc1")]


# The net guard (EPI-R0): PORMAKE finds a net's edges from distances and can hold another net than the file's. The
# fake worker answers the reading named here; the graphs are written by hand and explained in
# tests/test_netcover.py (pcu with the cell doubled along x: nodes a and b, k = 2).
def _pcu_doubled():
    return [[0, 1, [0, 0, 0]], [1, 0, [1, 0, 0]], [0, 0, [0, 1, 0]], [0, 0, [0, 0, 1]],
            [1, 1, [0, 1, 0]], [1, 1, [0, 0, 1]]]


def _g(n, edges, cn=6):
    return {"n": n, "types": [0] * n, "cn": [cn], "edges": edges}


def _repeated():                 # the right slot count (2 nodes + 6 edge slots = 2 x pcu's 4), one edge twice
    e = _pcu_doubled()
    e[1] = [0, 1, [0, 0, 0]]
    return _g(2, e)


def _translated():               # right counts and degrees, b's edge along y through the cell at (1, 1, 0)
    e = _pcu_doubled()
    e[4] = [1, 1, [1, 1, 0]]
    return _g(2, e)


ANOTHER_NET = {
    "a repeated edge": _repeated(),
    "another translation": _translated(),
    "two interpenetrating copies": _g(1, [[0, 0, [2, 0, 0]], [0, 0, [0, 1, 0]], [0, 0, [0, 0, 1]]]),
    "disconnected": _g(2, [[0, 0, [1, 0, 0]], [0, 0, [0, 1, 0]], [0, 0, [0, 0, 1]],
                           [1, 1, [1, 0, 0]], [1, 1, [0, 1, 0]], [1, 1, [0, 0, 1]]]),
    "an edge lost": _g(2, _pcu_doubled()[:5]),
    "the diamond net": {"n": 2, "types": [0, 0], "cn": [4],
                        "edges": [[0, 1, [0, 0, 0]], [0, 1, [1, 0, 0]], [0, 1, [0, 1, 0]], [0, 1, [0, 0, 1]]]},
}
THE_NET = {
    "another basis": _g(1, [[0, 0, [1, 0, 0]], [0, 0, [1, 1, 0]], [0, 0, [1, 1, 1]]]),
    "a doubled cell": _g(2, _pcu_doubled()),
}


def _reads(worker, monkeypatch, **reading):
    from mace.builder import frameworks
    path = worker.tmp / "reading.json"
    path.write_text(json.dumps(reading), encoding="utf-8")
    monkeypatch.setattr(frameworks, "WORKER_ARGV", [sys.executable, str(FAKE_WORKER), str(worker.log), str(path)])


def _refused_epinet(values=None):
    from mace.core.refusal import RefusedError
    with pytest.raises(RefusedError) as e:
        _run("framework.build_epinet", values=values or {"epinet.net": "sqc1", "framework.nodes": "N6"})
    assert [r.axis for r in e.value.refusals] == ["epinet.embedding"]
    return [r.reason for r in e.value.refusals]


@pytest.mark.parametrize("case", sorted(ANOTHER_NET))
def test_a_net_pormake_reads_as_another_is_refused(worker, monkeypatch, case):
    graph = ANOTHER_NET[case]
    _reads(worker, monkeypatch, describe=graph, build=graph)
    assert _refused_epinet() == ["PORMAKE reads the relaxed embedding of sqc1 as another net; try the other "
                                 "embedding"]
    assert not worker.log.exists()                                      # nothing was built
    assert _refused_epinet({"epinet.net": "sqc1", "framework.nodes": "N6", "epinet.embedding": "maximal"}) == [
        "PORMAKE reads the maximal embedding of sqc1 as another net; try the other embedding"]


def test_the_guard_that_counted_slots_passed_these_readings():
    # PB-EPI's guard (ea27f2f65): PORMAKE's nodes and edge centers must be 1 to 4 times the net's vertices and
    # edges (pcu: 1 + 3). It passes the repeated edge, the other translation, the copies and the unjoined pair
    for case in ("a repeated edge", "another translation", "two interpenetrating copies", "disconnected"):
        g = ANOTHER_NET[case]
        n = g["n"] + len(g["edges"])
        assert n % 4 == 0 and 1 <= n // 4 <= 4, case


@pytest.mark.parametrize("case", sorted(THE_NET))
def test_the_net_in_another_cell_is_built(worker, monkeypatch, case):
    graph = THE_NET[case]
    _reads(worker, monkeypatch, describe=graph, build=graph)
    built = _run("framework.build_epinet", values={"epinet.net": "sqc1", "framework.nodes": "N6"})
    assert built.structure.origin.topology == "epinet:sqc1"
    assert [r["request"]["op"] for r in _requests(worker)] == ["build"]


@pytest.mark.parametrize("reading", [
    {"describe": None},                                           # the worker could not tell its graph
    {"describe": {"n": 1}},                                       # not a graph
    {"describe": "not a graph"},
    {"describe": {"n": 1, "types": [0], "cn": [6], "edges": [[0, 0, [1, 0]]]}},
])
def test_a_reading_that_cannot_be_proven_is_refused_and_nothing_is_built(worker, monkeypatch, reading):
    _reads(worker, monkeypatch, **reading)
    assert _refused_epinet() == ["MACE cannot prove that PORMAKE read sqc1 as EPINET's net; nothing was built"]
    assert not worker.log.exists()


def test_right_invariants_without_the_proof_are_refused(worker, monkeypatch):
    # Marcus, round 129 "5 a": a net that passes the invariants but cannot be proven exactly is refused
    from mace.analysis import netcover
    monkeypatch.setattr(netcover, "_find_cover", lambda *a, **k: None)
    assert _refused_epinet() == ["MACE cannot prove that PORMAKE read sqc1 as EPINET's net; nothing was built"]
    assert not worker.log.exists()


def test_an_error_inside_the_check_is_a_refusal_not_a_traceback(worker, monkeypatch):
    from mace.analysis import netcover

    def boom(*a, **k):
        raise RuntimeError("inside the check")
    monkeypatch.setattr(netcover, "components", boom)
    assert _refused_epinet() == ["MACE cannot prove that PORMAKE read sqc1 as EPINET's net; nothing was built"]
    assert not worker.log.exists()


@pytest.mark.parametrize("built_on", [None, "missing", "another"])
def test_a_structure_built_on_another_reading_is_not_returned(worker, monkeypatch, built_on):
    # the build answer carries the graph it was built on: it must be the proven one
    reading = {"describe": THE_NET["a doubled cell"]}
    if built_on is None:
        reading["build"] = None
    elif built_on == "another":
        reading["build"] = THE_NET["another basis"]              # the net, but not the reading that was proven
    else:
        reading["build"] = {"n": 1}
    _reads(worker, monkeypatch, **reading)
    assert _refused_epinet() == ["MACE cannot prove that PORMAKE read sqc1 as EPINET's net; nothing was built"]


def test_the_refusal_texts_are_the_modules(worker):
    from mace.builder import frameworks
    assert frameworks.NO_NET == "PORMAKE reads the {embedding} embedding of {net} as another net; try the other " \
                                "embedding"
    assert frameworks.NOT_PROVEN == "MACE cannot prove that PORMAKE read {net} as EPINET's net; nothing was built"


def test_a_derived_structure_keeps_the_tag(worker):
    pytest.importorskip("ase")
    built = _run("framework.build_epinet", values={"epinet.net": "sqc1", "framework.nodes": "N6"})
    sup = _run("cell.supercell", built.structure, {"supercell.matrix": [[2, 0, 0], [0, 1, 0], [0, 0, 1]]})
    pairs = sup.structure.origin.provenance
    assert ("license_tag", TAG) in pairs and ("acknowledged", f"epinet {_today()}") in pairs


# --- (7) BK77: nothing EPINET is a default, a preset, an example or a shipped file -----------------------------------

ALLOWED = {"mace/analysis/epinet.py", "mace/builder/frameworks.py", "mace/builder/kinds/frameworks.py",
           "mace/builder/kinds/topology.py", "mace/builder/licenses.py", "mace/builder/deps.py"}
EPINET_NAMES = re.compile(r"\bsqc[0-9]+\b|epinet\.anu\.edu\.au|anudc:6420|snet-cgd-files|researchdata\.edu\.au/"
                          r"periodic-net")


def test_no_default_preset_example_or_shipped_net_names_epinet(worker):
    from mace import builder
    from mace.builder import frameworks
    from mace.codes import labels
    for k in builder.kinds(include_hidden=True):
        if k.id in IDS:
            continue
        assert "epinet" not in k.components, k.id
        for s in k.params:
            for v in (s.default,) + tuple(s.choices or ()):
                assert not (isinstance(v, str) and (EPINET_NAMES.search(v) or "epinet" in v.lower())), (k.id, s.key)
    assert not [c for c in frameworks.topology_choices({}, None) if EPINET_NAMES.search(c.value)]
    assert not [key for key in labels.BUILDER_PRESETS if key.startswith("epinet.")]
    assert not [key for key in labels.BUILDER_NOT_SET if key.startswith("epinet.")]
    hits = []
    for root in ("mace", "examples"):
        for p in (REPO_ROOT / root).rglob("*"):
            rel = p.relative_to(REPO_ROOT).as_posix()
            if not p.is_file() or rel in ALLOWED or p.suffix not in (".py", ".js", ".json", ".yaml", ".yml",
                                                                    ".toml", ".txt", ".md", ".d12", ".cif"):
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            if EPINET_NAMES.search(text) or (root == "examples" and "epinet" in text.lower()):
                hits.append(rel)
    assert hits == []
    if (REPO_ROOT / ".git").exists():
        r = subprocess.run(["git", "ls-files"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120)
        if r.returncode == 0:
            assert not [x for x in r.stdout.splitlines() if re.search(r"(^|/)sqc[0-9]+\.cgd$", x)]
            assert not [x for x in r.stdout.splitlines() if x.endswith("snet-cgd-files.zip")]


# --- (8) the reader ---------------------------------------------------------------------------------------------------

CONTINUED = """PERIODIC_GRAPH
ID sqc90003
EDGES
  1 2 0 0 0
  1 2 0 0 1
  2 2 1 0 0
  2 2 0 1 0
END

CRYSTAL
  ID sqc90003_maximal
  GROUP P4/mmm
  CELL 1.0 1.0 2.0 90.0 90.0 90.0
  ATOM\t1 2 0.0 0.0 0.25
\t2 6 0.5 0.5 0.0
  EDGE\t0.0 0.0 0.25 0.5 0.5 0.0
\t0.5 0.5 0.0 1.5 0.5 0.0
END
"""

FLAT = """PERIODIC_GRAPH
ID sqc90004
EDGES
  1 1 1 0
  1 1 0 1
END
"""


def test_read_cgd_continuations_embeddings_and_a_flat_graph():
    from mace.analysis import epinet
    net = epinet.read_cgd(NETS.PCU)
    assert net["id"] == "sqc1" and net["dims"] == 3 and net["vertices"] == 1
    assert net["edges"] == [(0, 0, (1, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (0, 0, 1))]
    assert sorted(net["embeddings"]) == ["maximal", "relaxed"]
    assert net["embeddings"]["maximal"]["cell"] == [1.0, 1.0, 1.2, 90.0, 90.0, 90.0]
    assert net["embeddings"]["maximal"]["edges"] == [((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
                                                     ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))]
    assert net["embeddings"]["relaxed"]["atoms"] == [("1", 6, (0.0, 0.0, 0.0))]
    two = epinet.read_cgd(CONTINUED)
    emb = two["embeddings"]["maximal"]
    assert list(two["embeddings"]) == ["maximal"]                      # a file with one embedding
    assert emb["atoms"] == [("1", 2, (0.0, 0.0, 0.25)), ("2", 6, (0.5, 0.5, 0.0))]
    assert emb["edges"] == [((0.0, 0.0, 0.25), (0.5, 0.5, 0.0)), ((0.5, 0.5, 0.0), (1.5, 0.5, 0.0))]
    assert two["vertices"] == 2 and two["edges"][1] == (0, 1, (0, 0, 1))
    with pytest.raises(KeyError):
        epinet.rcsr_style_cgd(two, "relaxed")
    flat = epinet.read_cgd(FLAT)
    assert flat["dims"] == 2 and epinet.reference(flat) is None
    with pytest.raises(ValueError):
        epinet.read_cgd("CRYSTAL\n  NAME x\nEND\n")


def test_edge_lengths_on_hexagonal_axes():
    from mace.analysis import epinet
    hexagonal = {"cell": [1.0, 1.0, 2.0, 90.0, 90.0, 120.0],
                 "edges": [((0, 0, 0), (1, 1, 0)), ((0, 0, 0), (1, -1, 0)), ((0, 0, 0), (0, 0, 1))]}
    # |a + b| = 1 and |a - b| = sqrt(3) for two unit vectors 120 degrees apart; c is 2
    assert [round(x, 9) for x in epinet.edge_lengths(hexagonal)] == [1.0, round(3 ** 0.5, 9), 2.0]
    assert epinet.edge_lengths({"cell": [1.0, 1.0, 1.0], "edges": [((0, 0, 0), (1, 0, 0))]}) == []


def test_reference_is_in_rcsrs_form_and_matches_rcsrs_pcu_and_dia():
    pytest.importorskip("numpy")
    from mace.analysis import epinet, rcsr
    ref = epinet.reference(epinet.read_cgd(NETS.PCU))
    assert (ref["name"], ref["dims"], ref["cn"], ref["cs"], ref["source"]) == ("sqc1", 3, [6], [PCU_CS], "EPINET")
    bundled = {r["name"]: r for r in rcsr.bundled()}             # RCSR's 3dall.txt as MACE ships it (no ASE)
    assert ref["cs"] == [c[:10] for c in bundled["pcu"]["cs"]]
    dia = epinet.reference(epinet.read_cgd(NETS.DIA))
    assert dia["cs"] == [c[:10] for c in bundled["dia"]["cs"]]


# --- (9) the GUI route (in process) --------------------------------------------------------------------------------

class _State:
    test_hooks = False


class _Handler:
    """What ``builder_routes._setup`` reads of a request handler before it starts a task."""

    def __init__(self):
        self.state = _State()
        self.headers = {}

    def _json(self, obj, status=200):
        return status, json.loads(json.dumps(obj))

    def _error(self, status, text):
        return status, {"error": text}


def test_gui_setup_route_license_first_then_the_hook(epi):
    from mace.gui import builder_routes
    st, body = builder_routes._setup(_Handler(), "epinet", {})
    assert st == 409
    lic = body["license"]
    assert lic["component"] == "epinet" and lic["ack_required"] is True and lic["tag"] == TAG
    assert lic["url"] == RECORD_URL and "CC-BY-NC-SA-4.0" in lic["text"]
    assert not epi.ack.exists() and not epi.folder.exists()
    no = builder_routes._setup_job(None, "epinet", accept_academic=False)
    assert no["rc"] == 2 and LICENSE_TEXT in no["output"] and not epi.ack.exists() and not epi.folder.exists()
    yes = builder_routes._setup_job(None, "epinet", accept_academic=True)
    assert yes["rc"] == 0, yes["output"]
    assert json.loads(epi.ack.read_text())["how"] == "gui"
    assert (epi.folder / "manifest.json").is_file()
    builder_routes.forget("epinet")
    table, keep = builder_routes._verify("epinet")
    assert table is None and keep is True                       # a data asset: nothing of it is ever served
