"""P8-E: the reserved step key ``code``, the ``BuildRecord``/``material_class`` reader seam in
``materials.db`` and the visible ``mace codes --list`` (``mace/codes/listing.py``).

1. A workflow spec step accepts ``code: crystal`` (the default code) and its plan equals the plan
   without the key; any other registered code (hidden, or a development fake) is refused because
   1.1.7 plans run one code; an unknown name gets the registry's own text.
2. ``listing.rows()``: one row of strings per code ``mace.codes.names()`` lists; a code that cannot be
   loaded is listed with the registry's reason as its status.
3. The calculation kinds the listing prints for a code are the ones ``options()`` offers for it.
4. ``mace codes``, ``--list``, ``--json`` and ``--help`` through ``mace_cli``; the general help lists
   the command in the setup group.
5. ``mace --help`` never imports the listing.
6. ``get_build_record``, ``get_material_class`` and ``materials_with_class`` read what a save stores
   (BUILDER BK47, BK55) and change neither the tables nor ``PRAGMA user_version``.
7. The listed-change pin loads through the existing loader.
"""
import json
import os
import sqlite3
import subprocess
import sys
import textwrap

import pytest

from fake_code import dev_fakes  # noqa: F401 (a fixture)
from helpers import MACE_CLI, REPO_ROOT, minimal_env
from mace import codes
from mace.codes import base
from mace.core.selection import PartialSelection

DEV_VAR = "MACE_DEV_FAKE_CODES"
D12 = """TESTGEOM
CRYSTAL
0 0 0
227
3.5
1
6 0.125 0.125 0.125
OPTGEOM
FULLOPTG
ENDOPT
END
6 2
0 0 2 2. 1.
 8.0 1.0
 2.0 1.0
99 0
END
DFT
B3LYP
END
SHRINK
8 8
END
"""


@pytest.fixture
def plain_site(monkeypatch, tmp_path):
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for k in list(os.environ):
        if k.startswith("MACE_SLURM_") or k in ("MACE_WORKFLOW_ID", "MACE_CRYSTAL_MODULE"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _env():
    env = minimal_env()
    env.pop(DEV_VAR, None)
    return env


def _mace(*args):
    p = subprocess.run([sys.executable, str(MACE_CLI), *args], cwd=str(REPO_ROOT), env=_env(),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
    return p.returncode, p.stdout, p.stderr


# --- 1: the step key `code` ----------------------------------------------------------------------

def _plan(folder, body, monkeypatch):
    """The plan of ``body`` built in ``folder`` (the working directory; one spec file, same name every
    time) as sorted JSON text, and the job scripts the workflow keeps; the workflow id and the folder
    are replaced in both."""
    from mace.workflow.spec import build_plan, load_spec
    monkeypatch.chdir(folder)
    path = folder / "spec.json"
    path.write_text(json.dumps(body))
    _, wid, plan = build_plan(load_spec(path), folder)
    plan.pop("created", None)
    assert not [k for k, s in plan["step_configurations"].items() if "code" in s]

    def clean(text):
        text = text.replace(wid, "WID").replace(wid[len("workflow_"):], "WID")
        return text.replace(str(folder.resolve()), "DIR").replace(str(folder), "DIR")

    scripts = folder / f".mace_context_{wid}" / "workflow_scripts"
    own = {p.name: clean(p.read_text()) for p in sorted(scripts.glob("*.sh"))}
    return clean(json.dumps(plan, sort_keys=True)), own


def _refusal(folder, steps, kind="d12"):
    from mace.workflow.spec import SpecError, load_spec
    inputs = {"type": "d12", "files": ["mat_opt.d12"]} if kind == "d12" else {"type": "cif", "directory": "."}
    path = folder / "refused.json"
    path.write_text(json.dumps({"version": 1, "inputs": inputs, "template": "opt_sp", "steps": steps}))
    with pytest.raises(SpecError) as info:
        load_spec(path)
    return str(info.value)


def test_step_code_key(plain_site, dev_fakes, monkeypatch):
    from mace.workflow import spec as spec_mod
    tmp = plain_site
    (tmp / "mat_opt.d12").write_text(D12)
    (tmp / "A.cif").write_text("data_A\n")
    d12 = {"version": 1, "inputs": {"type": "d12", "files": ["mat_opt.d12"]}, "template": "opt_sp"}
    plain = dict(d12, steps={"SP_2": {"resources": {"ntasks": 4}}})
    tagged = dict(d12, steps={"OPT_1": {"code": "crystal"},
                              "SP_2": {"resources": {"ntasks": 4}, "code": "crystal"}})
    a, b = (tmp / "a"), (tmp / "b")
    a.mkdir()
    b.mkdir()
    for folder in (a, b):
        (folder / "mat_opt.d12").write_text(D12)
    plan_a, scripts_a = _plan(a, plain, monkeypatch)
    plan_b, scripts_b = _plan(b, tagged, monkeypatch)
    assert plan_a == plan_b
    assert scripts_a == scripts_b and scripts_a

    c, d = (tmp / "c"), (tmp / "d")
    for folder in (c, d):
        folder.mkdir()
        (folder / "A.cif").write_text("data_A\n")
    cif = {"version": 1, "inputs": {"type": "cif", "directory": "."}, "template": "opt_sp"}
    plan_c, scripts_c = _plan(c, dict(cif, steps={"SP_2": {"note": "sp"}}), monkeypatch)
    plan_d, scripts_d = _plan(d, dict(cif, steps={"OPT_1": {"code": "crystal"},
                                                  "SP_2": {"note": "sp", "code": "crystal"}}), monkeypatch)
    assert plan_c == plan_d and scripts_c == scripts_d

    v2 = 'needs a version 2 spec ("version": 2)'          # S1, the mixed-code contract's strings
    assert codes.entry("xtb").hidden and codes.entry("fake").dev
    assert _refusal(tmp, {"SP_2": {"code": "xtb"}}) == "steps.SP_2: " + base.offer("xtb", "SP", None, None).reason
    assert _refusal(tmp, {"SP_2": {"code": "fake"}}) == "steps.SP_2: code fake " + v2
    assert _refusal(tmp, {"OPT_1": {"code": "fake_md"}}, kind="cif") == "steps.OPT_1: code fake_md " + v2
    with pytest.raises(codes.UnknownCode) as unknown:
        codes.entry("nope")
    assert _refusal(tmp, {"SP_2": {"code": "nope"}}) == "steps.SP_2: " + str(unknown.value)
    assert str(unknown.value).startswith("unknown code 'nope' (known: crystal")
    for bad in (3, "", None, ["crystal"], True):
        assert _refusal(tmp, {"SP_2": {"code": bad}}) == "steps.SP_2.code must be a code name such as crystal"
    assert _refusal(tmp, {"SP_2": {"bogus": 1}}).endswith(
        "(allowed: settings_file, overrides, resources, note, code)")
    assert spec_mod.STEP_KEYS[-1] == "code" and spec_mod.SPEC_VERSION == 1


# --- 2, 3: the listing ---------------------------------------------------------------------------

def _kinds(row):
    from mace.codes.listing import EMPTY
    if row["calc_kinds"] == EMPTY:
        return []
    return [k.replace(" (experimental)", "") for k in row["calc_kinds"].split(", ")]


def _expected_status(name):
    try:
        codes.get(name)
    except codes.CodeUnavailable as exc:
        return exc.reason
    return "available"


def test_listing_rows(capsys, monkeypatch, tmp_path):
    from mace.codes import listing, versions
    monkeypatch.setenv("MACE_SITE_CONFIG", str(tmp_path / "site.toml"))     # no stored versions (PV-A)
    listed = listing.rows()
    assert [r["name"] for r in listed] == codes.names() == codes.names(include_dev=False)
    assert "crystal" in codes.names()
    assert not {r["name"] for r in listed} & set(codes.names(include_hidden=True)) - set(codes.names())
    keys = [c.key for c in listing.COLUMNS]
    for row in listed:
        # the strings of mace.codes.list/1 (kept), then the typed values of /2 (listing.TYPED)
        assert list(row) == keys + [k for k, _ in listing.TYPED], row
        assert all(isinstance(row[k], str) and row[k] for k in keys), row
        assert row["status"] == _expected_status(row["name"])
        assert row["label"] == codes.entry(row["name"]).label
    crystal = next(r for r in listed if r["name"] == "crystal")
    if crystal["status"] == "available":
        caps = codes.get("crystal").capabilities
        assert crystal["reference"] == (listing.EMPTY if caps.versions is None else caps.versions.reference)
        assert crystal["installed"] == versions.NOT_DETECTED.format(reference=caps.versions.reference)

    assert listing.main(["--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"schema": "mace.codes.list/2", "codes": listing.rows()}
    assert listing.main([]) == 0
    default = capsys.readouterr().out
    assert listing.main(["--list"]) == 0
    assert capsys.readouterr().out == default
    assert default.startswith("Calculation codes in this installation\n")
    assert "CRYSTAL23 (crystal): DFT, Hartree-Fock" in default
    assert "    Runs: " + ", ".join(crystal["calc_types"]) + " on 0D to 3D structures" in default   # piped: whole
    with pytest.raises(SystemExit) as stop:
        listing.main(["--list", "--json"])
    assert stop.value.code == 2
    capsys.readouterr()

    reason = "CRYSTAL is not available in this installation (No module named 'seekpath')"
    real_get = codes.get

    def get(name="crystal"):
        if name == "crystal":
            raise codes.CodeUnavailable(reason)
        return real_get(name)

    monkeypatch.setattr(codes, "get", get)
    row = next(r for r in listing.rows() if r["name"] == "crystal")
    assert row["status"] == reason
    assert row["calc_kinds"] == row["periodicity"] == row["reference"] == listing.EMPTY
    assert listing.main(["--list"]) == 0
    assert "CRYSTAL23 (crystal): " + reason in " ".join(capsys.readouterr().out.split())   # the line wraps


def test_listing_rows_with_dev_fakes(dev_fakes, capsys):
    from mace.codes import listing
    listed = listing.rows()
    names = [r["name"] for r in listed]
    assert names == codes.names()
    assert set(dev_fakes) <= set(names) and {"fake", "fake_md", "fake_mc"} <= set(dev_fakes)
    for row in listed:
        if codes.entry(row["name"]).dev:
            assert row["status"] == listing.DEV_STATUS, row
        else:
            assert row["status"] == _expected_status(row["name"]), row
    assert listing.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "FAKE (fake): " + listing.DEV_STATUS in out and DEV_VAR not in out
    from mace.core.selection import OfferContext
    assert [r["name"] for r in listing.rows(ctx=OfferContext(include_dev=False))] == codes.names(include_dev=False)


def _compare_kinds():
    from mace.codes import listing
    compared = []
    for row in listing.rows():
        if row["status"] not in ("available", listing.DEV_STATUS):
            continue
        offered = [c.value for c in base.options(PartialSelection(code=row["name"]))["calc_type"] if c.offered]
        assert set(_kinds(row)) == set(offered), (row["name"], _kinds(row), offered)
        assert len(_kinds(row)) == len(set(_kinds(row)))
        compared.append(row["name"])
    return compared


def test_listing_kinds_match_options(dev_fakes):
    compared = _compare_kinds()
    print("kinds compared with options(): %s" % compared)
    assert {"fake", "fake_md", "fake_mc"} <= set(compared)
    assert len(compared) >= 3


def test_listing_kinds_match_options_without_fakes():
    compared = _compare_kinds()
    print("kinds compared with options(): %s" % compared)
    assert compared, "no code was compared"


# --- 4: through mace_cli ---------------------------------------------------------------------------

SETUP_LINE = "  codes       Installed codes - versions and what each can run"


def test_codes_command_through_mace_cli():
    rc, out, err = _mace("codes")
    assert rc == 0, err
    assert out.startswith("Calculation codes in this installation\n"), out
    assert "CRYSTAL23 (crystal): " in out and DEV_VAR not in out + err
    rc, listed, err = _mace("codes", "--list")
    assert rc == 0 and listed == out, err
    rc, js, err = _mace("codes", "--json")
    assert rc == 0, err
    data = json.loads(js)
    assert data["schema"] == "mace.codes.list/2" and "crystal" in [r["name"] for r in data["codes"]]
    assert not [r for r in data["codes"] if r["status"].startswith("development fake")]
    rc, js2, err = _mace("--no-banner", "codes", "--json")
    assert rc == 0 and json.loads(js2) == data, err
    rc, text, err = _mace("codes", "--help")
    assert rc == 0 and "mace codes" in text and "--json" in text and "Command to run" not in text, err
    rc, text2, err = _mace("help", "codes")
    assert rc == 0 and text2 == text, err
    rc, out, err = _mace("codes", "--bogus")
    assert rc == 2 and "mace codes" in err

    rc, general, err = _mace("--no-banner", "--help")
    assert rc == 0, err
    lines = general.splitlines()
    assert lines.count(SETUP_LINE) == 1 and len(SETUP_LINE) < 80
    setup = next(i for i, ln in enumerate(lines) if ln.startswith("Setup and information"))
    version = next(i for i, ln in enumerate(lines) if ln.startswith("  version     "))
    update = next(i for i, ln in enumerate(lines) if ln.startswith("  update      "))
    assert setup < version < lines.index(SETUP_LINE) < update
    rc, group, err = _mace("help", "setup")
    assert rc == 0 and SETUP_LINE in group.splitlines(), err


# --- 5: never at startup ----------------------------------------------------------------------------

_STARTUP = """
import json, runpy, sys
sys.argv = [%r, "--help"]
try:
    runpy.run_path(%r, run_name="__main__")
except SystemExit:
    pass
print()
print(json.dumps({"listing": "mace.codes.listing" in sys.modules, "help": True}))
"""


def test_listing_import_is_lazy():
    source = textwrap.dedent(_STARTUP % (str(MACE_CLI), str(MACE_CLI)))
    p = subprocess.run([sys.executable, "-c", source], cwd=str(REPO_ROOT), env=_env(),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
    assert p.returncode == 0, p.stderr[-3000:]
    got = json.loads(p.stdout.strip().splitlines()[-1])
    assert got == {"listing": False, "help": True}, got
    assert "  codes       " in p.stdout


# --- 6: the reader seam -----------------------------------------------------------------------------

def _schema(path):
    con = sqlite3.connect(str(path))
    try:
        tables = sorted(r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'"))
        return tables, con.execute("PRAGMA user_version").fetchone()[0]
    finally:
        con.close()


def test_build_record_seam(tmp_path):
    from mace.core.structure import BuildRecord
    from mace.database.materials import MaterialDatabase
    db_path = tmp_path / "materials.db"
    db = MaterialDatabase(str(db_path), str(tmp_path / "structures.db"))
    record = BuildRecord(material_class="mof", topology="pcu", building_blocks=("zn4o", "bdc"), site_block=(0, 1),
                         modifications=("ligand-swap",), tool="mace build", parent=None, variant="v1",
                         provenance=(("python", "3.12"),))
    klass = {"name": "IRMOF", "topology": "pcu", "building_blocks": ["zn4o", "bdc"]}
    other = {"name": "ZIF", "topology": "sod"}
    db.create_material("m_b", "C8H4O4Zn", 225, source_type="builder", source_file="m_b.cif",
                       metadata={"build": record.to_dict(), "build_schema": 1, "material_class": klass})
    db.create_material("m_a", "C4H6N2Zn", source_type="builder", metadata={"material_class": other})
    db.create_material("m_plain", "C", 227)
    db.create_material("m_other", "Si", 227, metadata={"note": "no build"})
    db.create_material("m_v2", "Si", 227, metadata={"build": record.to_dict(), "build_schema": 2})
    db.add_material_alias("m_old", "m_b")
    before = _schema(db_path)

    assert db.get_build_record("m_b") == record
    assert db.get_build_record("m_old") == record
    assert db.get_build_record("m_build_less") is None
    for mid in ("m_a", "m_plain", "m_other"):
        assert db.get_build_record(mid) is None, mid
    with pytest.raises(ValueError, match=r"^material m_v2: build record schema 2 is newer than this MACE reads$"):
        db.get_build_record("m_v2")
    assert db.get_material_class("m_b") == klass and db.get_material_class("m_a") == other
    for mid in ("m_plain", "m_other", "m_v2", "missing"):
        assert db.get_material_class(mid) is None, mid
    assert db.materials_with_class() == [("m_a", other), ("m_b", klass)]
    assert _schema(db_path) == before
    assert db.get_material("m_b")["metadata"]["build"] == record.to_dict()


# --- 7: the pin -------------------------------------------------------------------------------------

def test_listed_changes_present():
    from test_listed_changes import LISTED_DIR, _call, _case_text, _load, _schema_problems
    path = REPO_ROOT / "tests" / "data" / "added_cases" / "P8-E-codes-list.json"
    assert _schema_problems(path) == []
    pin = _load(path)
    assert pin["status"] == "listed" and pin["needs_approval"] is True and pin["golden"] == {}
    assert pin["approval"]["quote"] == "yes"
    for case in pin["cases"]:
        got = json.loads(json.dumps(_call(case["call"])(_case_text(case), *case["args"], **case["kwargs"])))
        assert got == case["expect"], (case["id"], got)
    assert not (LISTED_DIR / "P8-E-step-code.json").exists()
