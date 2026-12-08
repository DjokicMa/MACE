"""The generated version tables (contracts/CODES.md §15, decision 50: "generated from those checks, not guessed").

``mace/codes/<code>/versions.json`` is written by ``tests/tools/gen_version_tables.py`` from the verdict file
``tests/data/crystal17/VERDICTS.json``, ``tests/data/code_versions/manual_rows.json`` and the Quantum ESPRESSO
fixtures, and read by ``mace.codes.versions.load_table``. Each expectation here is formed from the evidence (the
verdict rows, the manual rows, the committed outputs they name), not from the table. The codes' own table functions
return the loaded tables (test 8); the verdict cases also put them on the backend explicitly (``live``).

1. ``--check`` equals the committed tables; a changed verdict row is named;
2. the loader: references, no floor, ``pending=False``; a missing or broken file gives the fallback and one
   warning; ``import mace`` and ``mace_cli --help`` load no table;
3. the schema, the C1 ids, the statuses, the notes, the evidence and the sources' sha256;
4. CRYSTAL17 and CRYSTAL14; 5. CRYSTAL23, the module-only "23" and no version; 6. QE; 7. LAMMPS;
8. the tables are live; the completeness of the properties kinds;
9. one verdict on every route, the record, the parent's banner and the pinned version; 10. without a record the
   unknown-version note once per form; the version note on an offered choice; the handoff checks.
"""
import dataclasses
import importlib.util
import json
import logging
import lzma
import os
import re
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

TOOL = REPO_ROOT / "tests" / "tools" / "gen_version_tables.py"
VERDICTS = REPO_ROOT / "tests" / "data" / "crystal17" / "VERDICTS.json"
ROWS = REPO_ROOT / "tests" / "data" / "code_versions" / "manual_rows.json"
QE_MANIFEST = REPO_ROOT / "tests" / "data" / "qe" / "MANIFEST.json"
QE_VERDICTS = REPO_ROOT / "tests" / "data" / "qe" / "versions" / "VERDICTS.json"
CODES = ("crystal", "qe", "lammps")
REFERENCES = {"crystal": "23 v1.0.1", "qe": "7.4.1", "lammps": "2Aug2023_update2"}
_VERSION_NOTE = re.compile(r"MACE validates it on|MACE assumes the reference")


def _tool():
    spec = importlib.util.spec_from_file_location("gen_version_tables", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _text(path):
    if not path.exists() and path.with_name(path.name + ".xz").exists():
        path = path.with_name(path.name + ".xz")
    data = lzma.decompress(path.read_bytes()) if path.suffix == ".xz" else path.read_bytes()
    return data.decode("utf-8", errors="replace")


def _committed(code):
    return _json(REPO_ROOT / "mace" / "codes" / code / "versions.json")


def _rows(code):
    return [r for r in _json(ROWS)["rows"] if r["code"] == code]


def _env():
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def _run_tool(*args):
    return subprocess.run([sys.executable, str(TOOL)] + list(args), cwd=REPO_ROOT, capture_output=True, text=True,
                          timeout=300, env=_env())


@pytest.fixture
def live(monkeypatch):
    """The three backends with their loaded tables (this test only)."""
    from mace import codes
    from mace.codes import versions

    def put(code):
        backend = codes.get(code)
        caps = backend.capabilities
        monkeypatch.setattr(backend, "_capabilities", dataclasses.replace(caps, versions=versions.load_table(code)))
        return backend
    return {code: put(code) for code in CODES}


def _verdict(sel, ctx):
    """(version and build refusal texts, version note texts) of one selection."""
    from mace.codes import base
    refusals, notes, _ = base.evaluate(sel, ctx)
    return ([r.reason for _, r in refusals if r.category in ("version", "build")],
            [n for n in notes if _VERSION_NOTE.search(n)])


def _sel(code, fid):
    """(selection, context extras) that reach the feature id ``fid``."""
    from mace.core.selection import PartialSelection
    axis, _, value = fid.partition(":")
    kw = dict(code=code, calc_type="SP", method={"crystal": "B3LYP", "qe": "PBE", "lammps": "UFF4MOF"}[code],
              dimensionality=3)
    extra = {"include_hidden": True} if code == "lammps" else {}
    if axis == "calc_type":
        kw["calc_type"] = value
    elif axis == "method":
        kw["method"] = value
    elif axis == "spin_mode":
        extra["spin_mode"] = value
    return PartialSelection(**kw), extra


def _ctx(extra, **kw):
    from mace.core.selection import OfferContext
    return OfferContext(**dict(extra, **kw))


def _selectable(code, fid):
    """True for a feature id a selection can reach: a ``calc_type`` id names one of the code's kinds, a ``method``
    id one of its tables' names (QE's TB09 row is a libxc name pw.x is not offered for)."""
    from mace import codes
    from mace.codes import base
    axis, _, value = fid.partition(":")
    caps = codes.get(code).capabilities
    if axis == "keyword":
        return False
    if axis == "method":
        return base._in_tables(caps, value) is not None
    return axis != "calc_type" or value in caps.calc_kinds


# ---------------------------------------------------------------- 1. the generator
def test_check_equals_the_committed_tables():
    r = _run_tool("--check")
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout == ""


def _copy_sources(tmp_path):
    root = tmp_path / "root"
    shutil.copytree(REPO_ROOT / "tests" / "data" / "crystal17", root / "tests" / "data" / "crystal17")
    (root / "tests" / "data" / "code_versions").mkdir(parents=True)
    shutil.copy(ROWS, root / "tests" / "data" / "code_versions" / ROWS.name)
    (root / "tests" / "data" / "qe").mkdir(parents=True)
    shutil.copy(QE_MANIFEST, root / "tests" / "data" / "qe" / "MANIFEST.json")
    for name, _ in _tool().QE_CHECKS:
        shutil.copytree(REPO_ROOT / "tests" / "data" / "qe" / name, root / "tests" / "data" / "qe" / name)
    (root / "tests" / "data" / "qe" / "versions").mkdir()
    shutil.copy(QE_VERDICTS, root / "tests" / "data" / "qe" / "versions" / QE_VERDICTS.name)
    for code in CODES:
        (root / "mace" / "codes" / code).mkdir(parents=True)
        shutil.copy(REPO_ROOT / "mace" / "codes" / code / "versions.json", root / "mace" / "codes" / code)
    return root


def test_check_names_a_changed_verdict_row(tmp_path):
    root = _copy_sources(tmp_path)
    assert _run_tool("--check", "--root", str(root)).returncode == 0
    path = root / "tests" / "data" / "crystal17" / "VERDICTS.json"
    data = _json(path)
    row = next(r for r in data["rows"] if r["feature"] == "ORBITALS" and r["verdict"] == "supported")
    row.update(verdict="difference", reason="CRYSTAL17 prints the orbitals in another order; the rest the same")
    path.write_text(json.dumps(data), encoding="utf-8")
    r = _run_tool("--check", "--root", str(root))
    assert r.returncode == 1
    assert "crystal: feature calc_type:ORBITALS differs" in r.stdout
    assert "CRYSTAL17 prints the orbitals in another order" in r.stdout


def test_a_refused_row_the_rules_cannot_map_stops_the_tool(tmp_path):
    root = _copy_sources(tmp_path)
    path = root / "tests" / "data" / "crystal17" / "VERDICTS.json"
    data = _json(path)
    row = next(r for r in data["rows"] if r["verdict"] == "refused")
    row["reason"] = "CRYSTAL17 stops on another keyword"
    path.write_text(json.dumps(data), encoding="utf-8")
    r = _run_tool("--check", "--root", str(root))
    assert r.returncode == 2
    assert "%s/%s: the refusing input is not one of" % (row["feature"], row["material"]) in r.stderr


def test_the_output_is_deterministic():
    tool = _tool()
    for code in CODES:
        table = tool.build(code)
        assert tool.dump(table) == tool.dump(tool.build(code))
        assert list(table) == ["schema", "code", "reference", "floor", "sources", "checks", "features"]
        assert list(table["features"]) == sorted(table["features"])
        for f in table["features"].values():
            assert tuple(f) == tool.FEATURE_KEYS
            assert f["requires"] == sorted(f["requires"]) and f["evidence"] == sorted(f["evidence"])
            keys = [tool.version_key(code, v) for v in f["status_at"]]
            assert keys == sorted(keys)


# ---------------------------------------------------------------- 2. the loader
@pytest.mark.parametrize("code", CODES)
def test_each_table_loads_live_with_the_reference_and_no_floor(code):
    from mace import codes
    from mace.codes import base, versions
    t = versions.load_table(code)
    assert isinstance(t, base.VersionTable) and t.pending is False
    assert t.reference == REFERENCES[code] == codes.get(code).capabilities.versions.reference
    assert t.floor is None
    assert set(t.features) == set(_committed(code)["features"])
    caps = dataclasses.replace(codes.get(code).capabilities, versions=t)
    base.validate_capabilities(caps)                       # C1 on every id, status and status_at


@pytest.mark.parametrize("content", [None, "{not json", json.dumps({"schema": "mace.code_versions/0"}),
                                     "ID", "STATUS", "AT", "KEY"])
def test_a_missing_or_broken_file_gives_the_fallback_and_one_warning(tmp_path, monkeypatch, caplog, content):
    from mace.codes import versions
    from mace.codes.crystal import backend
    monkeypatch.setattr(versions, "_WARNED", set())
    path = tmp_path / "versions.json"
    if content is not None:
        data = _committed("crystal")
        fid = "calc_type:BAND"
        if content == "ID":
            data["features"]["band"] = data["features"].pop(fid)
        elif content == "STATUS":
            data["features"][fid]["status"] = "works"
        elif content == "AT":
            data["features"][fid]["status_at"] = {"17": "fine"}
        elif content == "KEY":
            data["features"][fid]["since"] = "17"
        path.write_text(content if content[0] in "{" else json.dumps(data), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="mace.codes.versions"):
        first = versions.load_table("crystal", path=path, fallback=backend._builtin_versions)
        second = versions.load_table("crystal", path=path, fallback=backend._builtin_versions)
        assert versions.load_table("crystal", path=path) is None
    assert first.pending is True and second.pending is True
    assert set(first.features) == set(backend._builtin_versions().features)
    warnings = [r for r in caplog.records if r.name == "mace.codes.versions"]
    assert len(warnings) == 1 and str(path) in warnings[0].getMessage()
    assert "MACE uses its built-in version rows for crystal" in warnings[0].getMessage()


_COUNT = r"""
import runpy, sys
import mace.codes.versions as v
calls = []
real = v.load_table
v.load_table = lambda *a, **k: calls.append(a) or real(*a, **k)
sys.argv = [%r, "--help"]
try:
    runpy.run_path(%r, run_name="__main__")
except SystemExit:
    pass
print("LOADED", len(calls))
"""


def test_startup_loads_no_table():
    r = subprocess.run([sys.executable, "-c", "import sys, mace; print('mace.codes.versions' in sys.modules)"],
                       cwd=REPO_ROOT, capture_output=True, text=True, timeout=120, env=_env())
    assert r.returncode == 0 and r.stdout.strip() == "False", r.stderr
    cli = str(REPO_ROOT / "mace_cli")
    r = subprocess.run([sys.executable, "-c", _COUNT % (cli, cli)], cwd=REPO_ROOT, capture_output=True, text=True,
                       timeout=300, env=_env())
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().splitlines()[-1] == "LOADED 0"


_NO_LZMA = r"""
import sys
sys.modules["lzma"] = None                   # a Python built without lzma (tests/test_codes_qe_pseudo.py's block)
from mace.codes import versions
print([versions.load_table(c).pending for c in ("crystal", "qe", "lammps")])
"""


def test_the_loader_needs_no_lzma():
    """QE's record must load where lzma is missing (``test_codes_qe_pseudo.py::test_import_budget``), so the
    module the table functions import reads ``.xz`` parents only when one is given."""
    r = subprocess.run([sys.executable, "-c", _NO_LZMA], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
                       env=_env())
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "[False, False, False]"


# ---------------------------------------------------------------- 3. the schema and the evidence
def _evidence_ok(code, entry, table):
    verdict_rows = {"%s/%s" % (r["feature"], r["material"]) for r in _json(VERDICTS)["rows"]}
    sid, _, ref = entry.partition(":")
    if not ref:
        return sid in {s["id"] for s in table["sources"]}
    if sid == "crystal17":
        return ref in verdict_rows
    if sid == "rows":
        return ref in {r["id"] for r in _rows(code)}
    if sid == "qe":
        return ref in _json(QE_MANIFEST)["fixtures"]
    if sid == "qe_versions":
        return ref in {"%s/%s" % (r["feature"], r["material"]) for r in _json(QE_VERDICTS)["rows"]}
    if sid == "offered":                         # an offered list the generator reads from the product (B12)
        return ref in {list_id for _, list_id, _ in _tool().OFFERED.get(code, ())}
    return False


@pytest.mark.parametrize("code", CODES)
def test_the_schema(code):
    from mace.codes.base import FEATURE_STATUS
    table = _committed(code)
    assert table["schema"] == "mace.code_versions/1" and table["code"] == code
    for s in table["sources"]:
        assert __import__("hashlib").sha256((REPO_ROOT / s["path"]).read_bytes()).hexdigest() == s["sha256"], s
    for fid, f in table["features"].items():
        assert f["status"] in FEATURE_STATUS and set(f["status_at"].values()) <= set(FEATURE_STATUS), fid
        assert len(f["note"]) <= 80, fid
        assert f["evidence"] and all(_evidence_ok(code, e, table) for e in f["evidence"]), fid
    for c in table["checks"]:
        assert c["evidence"] and all(_evidence_ok(code, e, table) for e in c["evidence"]), c


def test_the_built_in_requirements_are_the_codes_own():
    from mace.codes.lammps import capabilities as lmp
    from mace.codes.qe import capabilities as qe
    q = _committed("qe")["features"]
    built = sorted(f for f in q if f.startswith("method:") and q[f]["requires"])
    assert built == sorted("method:" + n for n in qe.LIBXC_FUNCTIONALS)
    assert all(q["method:" + n]["requires"] == ["libxc"] for n in qe.LIBXC_FUNCTIONALS)
    # every other method row is an offered functional no check ran (F-PVH-V1-02), with no build requirement
    assert all(q[f]["evidence"] == ["offered:functionals"] for f in q if f.startswith("method:") and f not in built)
    lf = _committed("lammps")["features"]
    assert lf["method:UFF"]["requires"] == lf["method:UFF4MOF"]["requires"] == sorted(lmp.UFF_PACKAGES)


@pytest.mark.parametrize("code", CODES)
def test_each_run_row_names_reference_outputs_that_used_the_feature(code):
    """V2: a ``status_at`` "validated" from a manual row is backed by committed outputs of that version which
    hold the feature's text."""
    from mace import codes
    backend = codes.get(code)
    for row in _rows(code):
        if "outputs" not in row:
            continue
        (version, status), = row["set"]["status_at"].items()
        assert status == "validated"
        for rel in row["outputs"]:
            text = _text(REPO_ROOT / rel)
            found = backend.detect_version(text)
            assert found is not None and tuple(backend.version_key(found)) == tuple(backend.version_key(
                REFERENCES[code])), (rel, found)
            assert version == REFERENCES[code].split(" ")[0] or version == REFERENCES[code]
            assert row["marker"] in text, rel


def test_the_crystal17_outputs_are_crystal17():
    from mace import codes
    rows = [r for r in _json(VERDICTS)["rows"] if r.get("output")]
    assert rows
    for r in rows:
        found = codes.get("crystal").detect_version(_text(REPO_ROOT / "tests" / "data" / "crystal17" / r["output"]))
        assert found.split(" ")[0] == "17", (r["output"], found)


# ---------------------------------------------------------------- 4. CRYSTAL17 and CRYSTAL14
def _verdict_types(*verdicts):
    return sorted(r["feature"] for r in _json(VERDICTS)["rows"] if r["verdict"] in verdicts)


def _min17():
    """The calculation types the CRYSTAL17 manual marks as new (manual rows with min_version "17")."""
    return {f.partition(":")[2] for r in _rows("crystal") for f in r["features"]
            if r["set"].get("min_version") == "17" and f.startswith("calc_type:")}


def test_the_verdict_rows_are_the_features():
    """The mapping, from the verdict file: supported and difference -> calc_type rows (checked from 17, validated
    from 23), every refused row stops on the sol-3c basis -> the three sol-3c methods need 23."""
    rows = _json(VERDICTS)["rows"]
    feats = _committed("crystal")["features"]
    for kind in _verdict_types("supported", "difference"):
        f = feats["calc_type:" + kind]
        assert f["status"] == "untested" and f["status_at"] == {"17": "checked", "23": "validated"}, kind
    for kind in _verdict_types("difference"):
        reason = next(r["reason"] for r in rows if r["feature"] == kind and r["verdict"] == "difference")
        assert feats["calc_type:" + kind]["note"] and reason.startswith(feats["calc_type:" + kind]["note"][:20])
    refused = [r for r in rows if r["verdict"] == "refused"]
    assert len(refused) == 27 and all("BASISSET SOLDEF2MSVP" in r["reason"] for r in refused)
    for m in ("HFSOL3C", "PBESOL03C", "HSESOL3C"):
        f = feats["method:" + m]
        assert f["min_version"] == "23"
        assert {"crystal17:%s/%s" % (r["feature"], r["material"]) for r in refused} <= set(f["evidence"])
    untested_only = set(_verdict_types("untested")) - set(_verdict_types("supported", "difference"))
    assert not {"calc_type:" + k for k in untested_only} & set(feats)


def test_crystal17_checked_types_carry_the_checked_note(live):
    from mace.codes.base import NOTE_UNVALIDATED, _what
    for kind in _verdict_types("supported", "difference"):
        if not _selectable("crystal", "calc_type:" + kind):
            continue
        sel, extra = _sel("crystal", "calc_type:" + kind)
        refusals, notes = _verdict(sel, _ctx(extra, versions={"crystal": "17 v1.0.2"}))
        assert refusals == [], kind
        assert notes == [NOTE_UNVALIDATED.format(what=_what("calc_type", kind), code="CRYSTAL",
                                                 installed="17 v1.0.2", status="checked",
                                                 reference="23 v1.0.1")], kind


def test_crystal14_is_untested_or_needs_17(live):
    from mace.codes.base import NOTE_UNVALIDATED, _what
    from mace.core.refusal import NEEDS_VERSION
    new = _min17()
    assert {"QHA", "TRANSPORT"} <= new
    for kind in _verdict_types("supported", "difference"):
        if not _selectable("crystal", "calc_type:" + kind):
            continue
        sel, extra = _sel("crystal", "calc_type:" + kind)
        refusals, notes = _verdict(sel, _ctx(extra, versions={"crystal": "14"}))
        if kind in new:
            assert refusals == [NEEDS_VERSION.format(what=_what("calc_type", kind), code="CRYSTAL", min="17",
                                                     installed="14")], kind
        else:
            assert refusals == [] and notes == [NOTE_UNVALIDATED.format(
                what=_what("calc_type", kind), code="CRYSTAL", installed="14", status="untested",
                reference="23 v1.0.1")], kind


@pytest.mark.parametrize("method", ["HFSOL3C", "PBESOL03C", "HSESOL3C"])
def test_crystal17_refuses_the_sol3c_methods(live, method):
    from mace.codes import base
    from mace.core.refusal import NEEDS_VERSION
    sel, extra = _sel("crystal", "method:" + method)
    want = NEEDS_VERSION.format(what=method, code="CRYSTAL", min="23", installed="17 v1.0.2")
    assert _verdict(sel, _ctx(extra, versions={"crystal": "17 v1.0.2"}))[0] == [want]
    from mace.core.selection import PartialSelection
    choices = base.options(PartialSelection(code="crystal", calc_type="SP", dimensionality=3),
                           ctx=_ctx({}, versions={"crystal": "17 v1.0.2"}))["method"]
    ch = next(c for c in choices if c.value == method)
    assert not ch.offered and ch.reason == want


def test_crystal17_refuses_the_2c_spin_mode(live):
    from mace.codes.base import _what
    from mace.core.refusal import NEEDS_VERSION
    sel, extra = _sel("crystal", "spin_mode:2c")
    assert _verdict(sel, _ctx(extra, versions={"crystal": "17 v1.0.2"}))[0] == [NEEDS_VERSION.format(
        what=_what("spin_mode", "2c"), code="CRYSTAL", min="23", installed="17 v1.0.2")]


def _new_in_23_methods():
    """V2: the methods the CRYSTAL23 manual marks as new whose family the CRYSTAL17 manual lists without them."""
    return sorted(fid.partition(":")[2] for row in _rows("crystal") if row.get("manual") == "crystal23"
                  and row.get("absent", {}).get("manual") == "crystal17" for fid in row["features"])


def test_the_new_in_23_rows_cite_both_manuals():
    names = _new_in_23_methods()
    assert {"revM06", "revM06L", "SCAN", "r2SCAN"} <= set(names)
    manuals = _json(REPO_ROOT / "tests" / "data" / "code_versions" / "manual_rows.json")["manuals"]
    for row in _rows("crystal"):
        if row.get("absent"):
            assert row["manual"] in manuals and row["pdf_page"] and row["text"], row["id"]
            assert row["absent"]["manual"] in manuals and row["absent"]["pdf_pages"] and row["absent"]["text"]


@pytest.mark.parametrize("method", _new_in_23_methods())
def test_crystal17_refuses_the_methods_crystal23_added(live, method):
    from mace.core.refusal import NEEDS_VERSION
    sel, extra = _sel("crystal", "method:" + method)
    assert _verdict(sel, _ctx(extra, versions={"crystal": "17 v1.0.2"}))[0] == [NEEDS_VERSION.format(
        what=method, code="CRYSTAL", min="23", installed="17 v1.0.2")]
    assert _verdict(sel, _ctx(extra, versions={"crystal": "23 v1.0.1"})) == ([], [])


# ---------------------------------------------------------------- 5. CRYSTAL23
def _validated_at_23():
    """From the evidence: the types the verdict file compared with a CRYSTAL23 twin, and the features of the
    manual rows whose committed outputs are CRYSTAL23 runs."""
    rows = _json(VERDICTS)["rows"]
    out = {"calc_type:" + r["feature"] for r in rows if r["verdict"] in ("supported", "difference") and r["twin"]}
    for row in _rows("crystal"):
        if "outputs" in row and row["set"]["status_at"].get("23") == "validated":
            out.update(row["features"])
    return out


@pytest.mark.parametrize("fid", sorted(_json(REPO_ROOT / "mace" / "codes" / "crystal" / "versions.json")["features"]))
def test_crystal23_verdicts(live, fid):
    from mace.codes.base import NOTE_REFERENCE_ASSUMED, NOTE_UNVALIDATED, _what
    if not _selectable("crystal", fid):
        pytest.skip("no CRYSTAL selection names %s (a calculation type the database records)" % fid)
    sel, extra = _sel("crystal", fid)
    assert _verdict(sel, _ctx(extra, versions={"crystal": "23 v1.0.1"})) == ([], [])
    refusals, notes = _verdict(sel, _ctx(extra, versions={"crystal": "23"}))
    assert refusals == []
    axis, _, value = fid.partition(":")
    what = _what(axis, value) if axis != "method" else value
    want = [] if fid in _validated_at_23() else [NOTE_UNVALIDATED.format(
        what=what, code="CRYSTAL", installed="23", status="untested", reference="23 v1.0.1")]
    assert notes == want
    assert _verdict(sel, _ctx(extra)) == ([], [NOTE_REFERENCE_ASSUMED.format(code="CRYSTAL",
                                                                              reference="23 v1.0.1")])


def test_the_2c_case_of_test_code_versions_follows_the_evidence():
    """``tests/test_code_versions.py`` pins "the 2c spin mode on CRYSTAL 23 is untested" on the built-in rows;
    the generated table has committed two-component CRYSTAL23 outputs, so its 2c row is validated from 23."""
    assert "spin_mode:2c" in _validated_at_23()
    assert _committed("crystal")["features"]["spin_mode:2c"]["status_at"] == {"23": "validated"}


def test_status_at_reads_from_the_greatest_version_not_above_the_install():
    from mace import codes
    from mace.codes import base
    from mace.core.selection import OfferContext, PartialSelection
    backend = codes.get("crystal")

    def notes(fs, installed):
        t = base.VersionTable("23 v1.0.1", features={"calc_type:SP": fs}, pending=False)
        caps = dataclasses.replace(backend.capabilities, versions=t)
        orig = backend._capabilities
        backend._capabilities = caps
        try:
            sel = PartialSelection(code="crystal", calc_type="SP", method="B3LYP", dimensionality=3)
            return _verdict(sel, OfferContext(versions={"crystal": installed}))[1]
        finally:
            backend._capabilities = orig
    plain = base.FeatureSupport(status="checked")
    at = base.FeatureSupport(status="untested", status_at=(("23", "validated"), ("17", "checked")))
    for installed in ("14", "17 v1.0.2", "23"):            # no status_at: one status for every version (as before)
        assert notes(plain, installed) == ["SP on CRYSTAL %s is checked (MACE validates it on CRYSTAL 23 v1.0.1)"
                                           % installed]
    assert notes(at, "14") == ["SP on CRYSTAL 14 is untested (MACE validates it on CRYSTAL 23 v1.0.1)"]
    assert notes(at, "17 v1.0.2") == ["SP on CRYSTAL 17 v1.0.2 is checked (MACE validates it on CRYSTAL 23 v1.0.1)"]
    assert notes(at, "23") == notes(at, "23 v1.0.1") == notes(at, "24") == []
    assert notes(base.FeatureSupport(status="validated"), "14") == []


# ---------------------------------------------------------------- 6. QE
def test_qe_reference_is_clean_and_libxc_needs_the_build(live):
    from mace.codes.qe import capabilities
    for fid in _committed("qe")["features"]:
        if not _selectable("qe", fid):
            continue
        sel, extra = _sel("qe", fid)
        assert _verdict(sel, _ctx(extra, versions={"qe": "7.4.1"})) == ([], []), fid
        if not fid.startswith("method:"):
            continue
        refusals, _ = _verdict(sel, _ctx(extra, versions={"qe": "7.2"}, site_features={"qe": frozenset()}))
        name = fid.partition(":")[2]                 # a libxc row needs the build; an offered row (B12) needs none
        assert refusals == ([capabilities.needs_libxc(name)] if name in capabilities.LIBXC_FUNCTIONALS else []), fid
        assert _verdict(sel, _ctx(extra, versions={"qe": "7.2"}, site_features={"qe": frozenset({"libxc"})}))[0] == []


def test_qe_keyword_rows_give_no_verdict(live, monkeypatch):
    """No check enforces a ``keyword:`` row: the offers on 7.2 equal those of the same table without them."""
    from mace.codes import base
    from mace.core.selection import OfferContext, PartialSelection
    backend = live["qe"]
    t = backend.capabilities.versions
    assert any(f.startswith("keyword:") for f in t.features)
    sels = [PartialSelection(code="qe", calc_type=k, method=m, dimensionality=3)
            for k in ("SP", "OPT") for m in ("PBE", "SCAN")]
    ctx = OfferContext(versions={"qe": "7.2"}, spin_mode="collinear")
    with_rows = [base.evaluate(s, ctx)[:2] for s in sels]
    bare = dataclasses.replace(t, features={f: v for f, v in t.features.items() if not f.startswith("keyword:")})
    monkeypatch.setattr(backend, "_capabilities", dataclasses.replace(backend.capabilities, versions=bare))
    assert [base.evaluate(s, ctx)[:2] for s in sels] == with_rows


def test_qe_names_checked_only_the_builds_its_fixtures_ran_on(live):
    from mace import codes
    fixtures = _json(QE_MANIFEST)["fixtures"]
    ran = set()
    for name, f in fixtures.items():
        pwo = REPO_ROOT / "tests" / "data" / "qe" / name / ("%s.pwo" % name)
        if pwo.exists():
            v = codes.get("qe").detect_version(_text(pwo))
            if v and v != REFERENCES["qe"]:
                ran.add(v)
    table = _committed("qe")
    assert {c["version"] for c in table["checks"]} == ran == {"7.2", "7.3", "7.3.1"}
    rows = [r for r in _json(QE_VERDICTS)["rows"] if r["verdict"] in ("supported", "difference")]
    for fid, f in table["features"].items():
        named = [r for r in rows if "calc_type:" + r["feature"] == fid]
        assert f["status"] != "checked", fid
        assert {v for v, s in f["status_at"].items() if s == "checked"} == {r["version"] for r in named}, fid
        assert {"qe_versions:%s/%s" % (r["feature"], r["material"]) for r in named} <= set(f["evidence"]), fid
    # the lookup: each checked build reads "checked", a build older than every row reads the row's own status; a
    # check holds for its build and that build's patch builds only (F-PVH-V1-01, D1 option A: 7.3 covers 7.3.2),
    # so 7.4, which no check ran on, reads the row's own status
    from mace.codes.base import NOTE_UNVALIDATED, _what
    sel, extra = _sel("qe", "calc_type:SP")
    for installed, status in (("7.2", "checked"), ("7.3", "checked"), ("7.3.1", "checked"), ("7.1", "untested"),
                              ("7.4", "untested"), ("7.3.2", "checked")):
        assert _verdict(sel, _ctx(extra, versions={"qe": installed}))[1] == [NOTE_UNVALIDATED.format(
            what=_what("calc_type", "SP"), code="QE", installed=installed, status=status, reference="7.4.1")]


# ---------------------------------------------------------------- 7. LAMMPS
def _lmp_features():
    from mace.codes.lammps.capabilities import parse_help
    return frozenset(parse_help((REPO_ROOT / "tests" / "data" / "code_versions"
                                 / "lmp_h_2Aug2023_update2.txt").read_text(encoding="utf-8"))[2])


def test_lammps_reference_build_and_older_builds(live):
    from mace.codes.lammps import capabilities
    full = _lmp_features()
    sel, extra = _sel("lammps", "method:UFF4MOF")
    assert _verdict(sel, _ctx(extra, versions={"lammps": "2Aug2023_update2"}, site_features={"lammps": full})) \
        == ([], [])
    assert _verdict(sel, _ctx(extra, versions={"lammps": "2Aug2023_update2"},
                              site_features={"lammps": full - {"pkg:EXTRA-MOLECULE"}}))[0] == [
        capabilities.needs_build("UFF4MOF", "pkg:EXTRA-MOLECULE")]
    from mace.codes import base
    refusals, notes, _ = base.evaluate(sel, _ctx(extra, versions={"lammps": "15Jun2023"}))
    assert refusals == []                                    # B12: no floor, a note
    assert [n for n in notes if _VERSION_NOTE.search(n)] == [
        "UFF4MOF on LAMMPS 15Jun2023 is untested (MACE validates it on LAMMPS 2Aug2023_update2)"]


# ---------------------------------------------------------------- the version note on an offered choice
def _all_options(code, ctx):
    """``options()`` as dicts for the code alone and for each of its calculation kinds in 3D."""
    from mace import codes
    from mace.codes import base
    from mace.core.selection import PartialSelection
    sels = [PartialSelection(code=code)] + [PartialSelection(code=code, calc_type=k, dimensionality=3)
                                            for k in codes.get(code).capabilities.calc_kinds]
    return [{a: [c.to_dict() for c in cs] for a, cs in base.options(s, ctx=ctx).items()} for s in sels]


@pytest.mark.parametrize("code", CODES)
def test_choices_at_the_reference_or_no_version_equal_the_pending_table(live, monkeypatch, code):
    """At the reference version, and with no version known, every choice is what the pending table gave (a pending
    table gives no version verdict at all), so the live tables change no listing on a machine without a record."""
    backend = live[code]
    extra = {"include_hidden": True} if code == "lammps" else {}
    for versions_ in ({}, {code: REFERENCES[code]}):
        now = _all_options(code, _ctx(extra, versions=versions_))
        caps = backend.capabilities
        monkeypatch.setattr(backend, "_capabilities", dataclasses.replace(
            caps, versions=dataclasses.replace(caps.versions, pending=True)))
        assert now == _all_options(code, _ctx(extra, versions=versions_)), versions_
        monkeypatch.setattr(backend, "_capabilities", caps)


def test_an_offered_choice_carries_the_version_note(live):
    from mace.codes import base
    from mace.codes.base import NOTE_UNVALIDATED, _what
    from mace.core.selection import PartialSelection
    ctx = _ctx({}, versions={"crystal": "17 v1.0.2"})
    ch = {c.value: c for c in base.options(PartialSelection(code="crystal", dimensionality=3), ctx=ctx)["calc_type"]}
    want = NOTE_UNVALIDATED.format(what=_what("calc_type", "OPT"), code="CRYSTAL", installed="17 v1.0.2",
                                   status="checked", reference="23 v1.0.1")
    assert ch["OPT"].offered and ch["OPT"].status == "supported" and ch["OPT"].note == want
    assert base.evaluate(PartialSelection(code="crystal", calc_type="OPT", dimensionality=3), ctx)[1] == (want,)
    code_ch = base.options(PartialSelection(code="crystal"), ctx=_ctx({}))["code"]
    assert all(c.note == "" for c in code_ch)               # the unknown-version note is the listing's, not a choice's


def test_an_experimental_note_keeps_priority_over_the_version_note(monkeypatch):
    from mace import codes
    from mace.codes import base
    from mace.codes.base import FeatureSupport, NOTE_UNVALIDATED, VersionTable
    from mace.core.selection import PartialSelection
    backend = codes.get("lammps")
    caps = backend.capabilities
    kinds = dict(caps.calc_kinds)
    kinds["SP"] = ("experimental", "an experimental entry")
    table = VersionTable(reference=REFERENCES["lammps"], floor=None, pending=False,
                         features={"calc_type:SP": FeatureSupport(status="untested"),
                                   "calc_type:OPT": FeatureSupport(status="untested")})
    monkeypatch.setattr(backend, "_capabilities", dataclasses.replace(caps, calc_kinds=kinds, versions=table))
    ctx = _ctx({"include_hidden": True}, versions={"lammps": "15Jun2023"})
    ch = {c.value: c for c in base.options(PartialSelection(code="lammps", dimensionality=3), ctx=ctx)["calc_type"]}
    assert (ch["SP"].status, ch["SP"].note) == ("experimental", "an experimental entry")
    assert (ch["OPT"].status, ch["OPT"].note) == ("supported", NOTE_UNVALIDATED.format(
        what="OPT", code="LAMMPS", installed="15Jun2023", status="untested", reference=REFERENCES["lammps"]))


# ---------------------------------------------------------------- the handoff checks read the record
HANDOFF_FIELDS = ("status", "intent", "kmesh", "substitutions", "not_carried", "asks", "refusals", "inserts", "notes")


def _record(tmp_path, monkeypatch, data=None):
    """A site file folder for this test; ``data`` is its ``site_detected.json`` (none: no record)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MACE_SITE_CONFIG", str(tmp_path / "site.toml"))
    if data is not None:
        (tmp_path / "site_detected.json").write_text(json.dumps(dict({"schema": "mace.site_detected/1"}, **data)),
                                                     encoding="utf-8")


def _handoff_verdicts(tmp_path):
    from mace.codes import handoff as H
    from test_core_handoff_codes import crystal_run, qe_run, spec
    tmp_path.mkdir(parents=True, exist_ok=True)
    return [H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt"), spec("qe", "OPT", "HSE06")),
            H.check_handoff(qe_run(tmp_path, "F04_diamond_relax"), spec("crystal", "SP", "HSE06-D3")),
            H.check_edge("qe", "OPT", spec("crystal", "SP", "HSE06-D3")),
            H.check_edge("crystal", "OPT", spec("lammps", "OPT", "UFF4MOF"))]


def test_handoff_verdicts_without_a_record_are_unchanged(tmp_path, monkeypatch):
    """No record and no context: every check_handoff and check_edge verdict is the one the plain context gave."""
    from mace.codes import versions
    from mace.core.selection import OfferContext
    _record(tmp_path / "site", monkeypatch)
    now = _handoff_verdicts(tmp_path / "a")
    monkeypatch.setattr(versions, "offer_context", lambda base=None, **kw: base if base is not None else OfferContext())
    before = _handoff_verdicts(tmp_path / "b")
    for a, b in zip(now, before):
        assert [getattr(a, f) for f in HANDOFF_FIELDS] == [getattr(b, f) for f in HANDOFF_FIELDS]


def test_a_plan_edge_reads_the_record_and_a_parent_run_its_banner(live, tmp_path, monkeypatch):
    from mace.codes import handoff as H
    from mace.core.refusal import NEEDS_VERSION
    from test_core_handoff_codes import crystal_run, spec
    _record(tmp_path / "site", monkeypatch, {"codes": {"crystal": {"version": "17 v1.0.2", "source": "module"}}})
    want = NEEDS_VERSION.format(what="HFSOL3C", code="CRYSTAL", min="23", installed="17 v1.0.2")
    edge = H.check_edge("qe", "OPT", spec("crystal", "SP", "HFSOL3C"))
    assert edge.status == "refused" and [r.reason for r in edge.refusals] == [want]
    (tmp_path / "r").mkdir()
    run = crystal_run(tmp_path / "r", "existing_calcs", "dia_opt")      # a CRYSTAL 23 output: its banner wins
    assert H.check_handoff(run, spec("crystal", "SP", "HFSOL3C")).status != "refused"


# ---------------------------------------------------------------- 9, 10. every surface reads the installed version
#: a site record: CRYSTAL 17 v1.0.2 and QE 7.2 (a build whose stored features name no libxc)
RECORD = {"codes": {"crystal": {"version": "17 v1.0.2", "source": "module"},
                    "qe": {"version": "7.2", "source": "module", "features": []}}}


def _site(tmp_path, monkeypatch, data):
    """The CLI child's environment (``tests/test_cli_code_qe.py``) with ``data`` as its site record, also read by
    this process's GUI, MCP and plan routes."""
    from test_cli_code_qe import child_env, user_site
    env = child_env(tmp_path, user_site(tmp_path))
    if data is not None:
        (tmp_path / "site_detected.json").write_text(json.dumps(dict({"schema": "mace.site_detected/1"}, **data)),
                                                     encoding="utf-8")
    monkeypatch.setenv("MACE_SITE_CONFIG", env["MACE_SITE_CONFIG"])
    return env


def _crystal_parent(tmp_path):
    d = tmp_path / "parent"
    d.mkdir()
    for suffix in (".d12", ".out"):
        shutil.copy(REPO_ROOT / "tests" / "data" / "existing_calcs" / ("dia_opt" + suffix), d / ("dia_opt" + suffix))
    return d / "dia_opt.out"


def test_one_verdict_on_every_route(tmp_path, monkeypatch):
    """Test 9: one selection, one refusal text on ``mace convert --code`` (subprocess), Setup's form, the MCP tool and
    a plan's ``check_edge``; a pinned version wins over the record and a parent's banner over the stored one."""
    from mace.codes import handoff as H
    from mace.codes.base import NOTE_UNVALIDATED, _what
    from mace.codes.qe import capabilities as qe_caps
    from mace.core.refusal import NEEDS_VERSION
    from mace.core.selection import PartialSelection
    from test_cli_code_qe import DIAMOND_CIF, mace
    from test_core_handoff_codes import spec
    from test_surface_parity import mcp_axes, setup_form
    env = _site(tmp_path, monkeypatch, RECORD)
    want = qe_caps.needs_libxc("SCAN")
    work = tmp_path / "w"
    work.mkdir()
    r = mace(env, "convert", "--code", "qe", "--calc-type", "SP", "--method-functional", "SCAN", "--batch",
             str(DIAMOND_CIF), cwd=work)
    assert r.returncode == 2 and want in r.stderr, r.stdout + r.stderr
    sel = PartialSelection(code="qe", calc_type="SP", dimensionality=3)
    gui = {c["value"]: c for c in setup_form(sel)[1]["subject"]["axes"]["method"]}
    assert (gui["SCAN"]["offered"], gui["SCAN"]["reason"]) == (False, want)
    assert mcp_axes(sel.with_("method", "SCAN"), "method")["SCAN"] == (False, want)
    assert [x.reason for x in H.check_edge("crystal", "OPT", spec("qe", "SP", "SCAN")).refusals] == [want]
    sol = NEEDS_VERSION.format(what="HFSOL3C", code="CRYSTAL", min="23", installed="17 v1.0.2")
    assert [x.reason for x in H.check_edge("qe", "OPT", spec("crystal", "SP", "HFSOL3C")).refusals] == [sol]
    # mace next on a CRYSTAL 23 run: its banner wins over the stored 17, so the rows carry no version note
    parent = _crystal_parent(tmp_path)
    r = mace(env, "next", "--list", "--json", str(parent), cwd=work)
    rows = [x for x in json.loads(r.stdout)["rows"] if x["code"] == "crystal"]
    assert rows and all(x["note"] == "" for x in rows), rows
    # a pinned version wins over the banner and the record
    _site(tmp_path, monkeypatch, dict(RECORD, pinned={"crystal": "17 v1.0.2"}))
    r = mace(env, "next", "--list", "--json", str(parent), cwd=work)
    opt = next(x for x in json.loads(r.stdout)["rows"] if x["code"] == "crystal" and x["kind"] == "OPT")
    assert opt["note"] == NOTE_UNVALIDATED.format(what=_what("calc_type", "OPT"), code="CRYSTAL",
                                                  installed="17 v1.0.2", status="checked", reference="23 v1.0.1")
    _site(tmp_path, monkeypatch, dict(RECORD, pinned={"crystal": "23 v1.0.1"}))
    assert H.check_edge("qe", "OPT", spec("crystal", "SP", "HFSOL3C")).status != "refused"


def test_without_a_record_the_unknown_version_note_is_once_per_form(tmp_path, monkeypatch):
    """Test 10: no record and no parent: Setup's form says the unknown-version note once, as the sentence under the Code
    row (``subject["code_note"]``, R456-F-8; before, the Structure section's note line), and the MCP tool's note ends
    with it; no choice carries it; an offered choice's version note has one text on the CLI row, GUI and MCP."""
    from mace import codes
    from mace.codes import cli
    from mace.codes.base import NOTE_UNVALIDATED
    from mace.gui.code_setup import VERSION_SENTENCE
    from mace.core.selection import PartialSelection
    from mace.mcp_server.context import ServerConfig, ToolContext
    from mace.mcp_server.tools import codes as mcp_codes
    from test_cli_code_qe import DIAMOND_CIF
    from test_surface_parity import setup_form
    _site(tmp_path, monkeypatch, None)
    q6 = VERSION_SENTENCE.format(code=codes.entry("qe").display_name, reference="7.4.1")
    status, form = setup_form(PartialSelection(code="qe", calc_type="SP", dimensionality=3))
    assert status == 200 and form["subject"]["code_note"] == q6 and "note" not in form["subject"]
    assert all(c["note"] == "" for cs in form["subject"]["axes"].values() for c in cs)
    shutil.copy(DIAMOND_CIF, tmp_path / "diamond.cif")
    answer = mcp_codes.setup_code_options(ToolContext(ServerConfig(root=tmp_path)),
                                          {"code": "qe", "calc_type": "SP", "structure": "diamond.cif"})
    assert answer["note"].endswith(q6) and answer["note"].count(q6) == 1   # after the reader's note, if any
    # with QE 7.2 recorded (libxc in its build), SCAN is offered with one note on every surface
    _site(tmp_path, monkeypatch, {"codes": {"qe": {"version": "7.2", "source": "module", "features": ["libxc"]}}})
    note = NOTE_UNVALIDATED.format(what="SCAN", code=codes.get("qe").label, installed="7.2", status="untested",
                                   reference="7.4.1")
    status, form = setup_form(PartialSelection(code="qe", calc_type="SP", dimensionality=3))
    gui = {c["value"]: c for c in form["subject"]["axes"]["method"]}
    assert gui["SCAN"]["offered"] and gui["SCAN"]["note"] == note and "note" not in form["subject"]
    # the selection's own version note under the Code row (F-PVH-CAP-1): its SP is checked on 7.2; HSE06, the
    # method its command writes, has no row
    sp = NOTE_UNVALIDATED.format(what="SP", code=codes.get("qe").label, installed="7.2", status="checked",
                                 reference="7.4.1")
    assert form["subject"]["code_note"] == sp[:1].upper() + sp[1:] + "."
    answer = mcp_codes.setup_code_options(ToolContext(ServerConfig(root=tmp_path)), {"code": "qe", "calc_type": "SP"})
    assert next(c for c in answer["axes"]["method"] if c["value"] == "SCAN")["note"] == note
    items = cli._axis_items(_axis_options("qe", "method", cli.version_context("qe")))
    assert next(i for i in items if i[0] == "SCAN")[5] == note


def _axis_options(code, axis, ctx):
    from mace.codes import base
    from mace.core.selection import PartialSelection
    return base.options(PartialSelection(code=code, calc_type="SP", dimensionality=3), ctx=ctx)[axis]


# ---------------------------------------------------------------- 8. the tables are live
@pytest.mark.parametrize("code", CODES)
def test_the_code_tables_are_live(code):
    from mace import codes
    from mace.codes import versions
    assert codes.get(code).capabilities.versions == versions.load_table(code)
    assert codes.get(code).capabilities.versions.pending is False
    assert versions.PENDING == "version table pending feature checks"


def test_every_crystal_properties_kind_has_a_row():
    """A properties-stage kind CRYSTAL runs needs a verdict row or a manual row (no kind ships without one)."""
    from mace import codes
    from mace.core import calc_types
    caps = codes.get("crystal").capabilities
    kinds = [k.name for k in calc_types.kinds() if k.stage == "properties" and k.name in caps.calc_kinds]
    assert kinds
    feats = _committed("crystal")["features"]
    assert [k for k in kinds if "calc_type:" + k not in feats] == []


# ---------------------------------------------------------------- 11. docs/versions.md
DOC = REPO_ROOT / "docs" / "versions.md"


@pytest.mark.parametrize("code", CODES)
def test_the_docs_tables_are_the_generated_ones(code):
    tool = _tool()
    assert tool.docs_blocks(DOC.read_text(encoding="utf-8"))[code] == tool.render(_committed(code))


def test_the_docs_state_the_contract_sentences():
    text = " ".join(DOC.read_text(encoding="utf-8").split())
    from mace.codes.base import NOTE_REFERENCE_ASSUMED
    for sentence in ("CRYSTAL's own Setup questions and GUI pane show no version refusals in 1.2.0; they appear in "
                     "the planner, between workflow steps, in `mace next` and in listings",
                     NOTE_REFERENCE_ASSUMED.format(code="CRYSTAL", reference="23 v1.0.1"),
                     "The `keyword:` rows are information: no refusal or note follows from them",
                     "no CRYSTAL 14 build was run",
                     "so `calc_type:SP` and `calc_type:OPT` are checked there"):
        assert sentence in text, sentence
    for code, ref in REFERENCES.items():
        assert ref in text
