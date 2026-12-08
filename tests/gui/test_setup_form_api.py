"""The generic Setup form's server side (CODES contract section 11, J4 and J5): ``setup/codes``
lists the codes Setup can show without building the default code's record, and ``setup/form``
answers a ``mace.optionform/1`` form for a code with option specs, never for the default's own
pane. Neither route writes a file or submits anything.

The development fakes are registered in this process by the ``dev_fakes`` fixture and, for the
HTTP cases, in a server process started with the development switch."""
import json
import sys
import time
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

sys.path.insert(0, str(H.REPO_ROOT))
from fake_code import dev_fakes  # noqa: E402,F401 (a fixture)

FORM_SCHEMA = H.REPO_ROOT / "tests" / "data" / "form_schema.json"
SWITCH = {"MACE_DEV_FAKE_CODES": "1"}


class Handler:
    """What a route function reads of the request handler: the state, the headers, the answer."""

    def __init__(self, state=None):
        self.state = state
        self.headers = {}
        self.out = None

    def _json(self, obj, status=200, timing=""):
        self.out = (status, json.loads(json.dumps(obj)))

    def _error(self, status, message):
        self._json({"error": message}, status)


def _valid(form):
    """Valid against tests/data/form_schema.json (with jsonschema), else its top-level shape."""
    shape = json.loads(FORM_SCHEMA.read_text())
    try:
        import jsonschema
    except ImportError:
        assert set(form) == set(shape["required"]) and form["schema"] == shape["properties"]["schema"]["const"], form
        assert set(shape["properties"]["selection"]["required"]) <= set(form["selection"]), form["selection"]
        return
    jsonschema.validate(form, shape)


def _tree(root: Path):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


# ------------------------------------------------------------ setup/codes never builds the default's record
def test_codes_without_the_switch_list_the_default_alone(monkeypatch):
    from mace import codes
    from mace.codes import base
    from mace.gui import server
    default = codes.code_or_default(None)
    real = codes.get

    def get(name="crystal"):
        if name == default:
            raise AssertionError("setup/codes built the default code's record")
        return real(name)

    def options(*a, **k):
        raise AssertionError("setup/codes asked options()")

    monkeypatch.setattr(codes, "get", get)
    monkeypatch.setattr(base, "options", options)
    assert codes.names() == [default, "qe", "lammps"]
    r = server._setup_codes()
    assert r == {"codes": [{"name": default, "label": codes.entry(default).label, "offered": True, "reason": "",
                            "schema": None, "product_name": "CRYSTAL23", "category": "gto",
                            "category_label": "Gaussian-type orbitals (DFT/HF)", "scope": []},
                           {"name": "qe", "label": "QE", "offered": True, "reason": "", "schema": "optionspec",
                            "product_name": "Quantum ESPRESSO", "category": "pw",
                            "category_label": "Plane waves (DFT)", "scope": []},
                           {"name": "lammps", "label": "LAMMPS", "offered": True, "reason": "",
                            "schema": "optionspec", "product_name": "LAMMPS", "category": "ff",
                            "category_label": "Classical force fields (MD)", "scope": []}],
                 "default": default}


@pytest.mark.parametrize("dev_fakes", [{"with_py": False}], indirect=True)
def test_codes_with_the_fakes_list_them_after_the_default(dev_fakes, monkeypatch):
    from mace import codes
    from mace.codes import base
    from mace.gui import server
    default = codes.code_or_default(None)
    real, asked = codes.get, []

    def get(name="crystal"):
        asked.append(name)
        if name == default:
            raise AssertionError("setup/codes built the default code's record")
        return real(name)

    monkeypatch.setattr(codes, "get", get)
    monkeypatch.setattr(base, "options", lambda *a, **k: pytest.fail("setup/codes asked options()"))
    r = server._setup_codes()
    assert r["default"] == default and r["codes"][0]["name"] == default and r["codes"][0]["schema"] is None
    rows = {c["name"]: c for c in r["codes"][1:]}
    assert set(rows) == {"qe", "lammps", "fake", "fake_md", "fake_mc"}, r
    assert [rows[n]["label"] for n in ("fake", "fake_md", "fake_mc")] == ["FAKE", "FAKEMD", "FAKEMC"]
    assert all(c["offered"] and c["reason"] == "" and c["schema"] == "optionspec" for c in rows.values()), r
    assert default not in asked


@pytest.mark.parametrize("dev_fakes", [{"with_py": False}], indirect=True)
def test_a_code_that_does_not_load_is_grayed_with_its_reason(dev_fakes, monkeypatch):
    from mace import codes
    from mace.gui import server
    real = codes.get

    def get(name="crystal"):
        if name == "fake_mc":
            raise codes.CodeUnavailable("FAKEMC is not available in this installation (no such module)")
        return real(name)

    monkeypatch.setattr(codes, "get", get)
    row = next(c for c in server._setup_codes()["codes"] if c["name"] == "fake_mc")
    assert row == {"name": "fake_mc", "label": "FAKEMC", "offered": False,
                   "reason": "FAKEMC is not available in this installation (no such module)", "schema": None,
                   "product_name": "FAKEMC", "category": "", "category_label": "", "scope": []}


# ------------------------------------------------------------ setup/form, in this process
@pytest.mark.parametrize("dev_fakes", [{"with_py": False}], indirect=True)
def test_form_of_fake_opt_is_an_optionform(dev_fakes):
    from mace.gui import server
    h = Handler()
    server._setup_form_route(h, {"selection": {"code": "fake", "calc_type": "OPT", "method": "PBE"}, "values": {}})
    status, form = h.out
    assert status == 200, form
    _valid(form)
    assert form["subject"]["code"] == "fake" and form["selection"]["axis:method_class"] == "dft"
    keys = [f["key"] for f in form["fields"]]
    assert "scf.energy_tol" in keys and "fake.cutoff" in keys, keys
    # the host's calculation and method menus: every candidate with its offered state
    assert [c["value"] for c in form["subject"]["axes"]["calc_type"]] == ["OPT", "SP"]
    # the selection posted back as the form gives it (axis: names) is the same form
    h2 = Handler()
    server._setup_form_route(h2, {"selection": form["selection"], "values": {}, "host": "setup"})
    assert h2.out == (200, form)


@pytest.mark.parametrize("dev_fakes", [{"with_py": False}], indirect=True)
def test_a_bad_posted_value_comes_back_in_refusals(dev_fakes):
    from mace.gui import server
    h = Handler()
    server._setup_form_route(h, {"selection": {"code": "fake", "calc_type": "OPT", "method": "PBE"},
                                 "values": {"scf.energy_tol": "lots", "nonsense.key": 1, "fake.cutoff": 40}})
    status, form = h.out
    assert status == 200, form
    _valid(form)
    reasons = [r["reason"] for r in form["refusals"]]
    assert any("scf.energy_tol" in r and "number" in r for r in reasons), reasons
    assert any("unknown setting 'nonsense.key'" in r for r in reasons), reasons
    # a good value is kept as the user's, the bad one is not
    assert form["values"]["fake.cutoff"] == 40
    tol = next(f for f in form["fields"] if f["key"] == "scf.energy_tol")
    assert form["values"]["scf.energy_tol"] == tol["default"]["value"]


@pytest.mark.parametrize("dev_fakes", [{"with_py": False}], indirect=True)
def test_a_refused_calc_kind_is_grayed_and_a_method_change_regrays(dev_fakes):
    from mace.gui import server
    h = Handler()
    server._setup_form_route(h, {"selection": {"code": "fake_md", "calc_type": "MD", "method": "PBE"}})
    status, form = h.out
    assert status == 200, form
    md = next(c for c in form["subject"]["axes"]["calc_type"] if c["value"] == "MD")
    assert not md["offered"] and "FAKEMD does not run MD with dft methods" in md["reason"], md
    assert form["refusals"], form
    server._setup_form_route(h, {"selection": {"code": "fake_md", "calc_type": "MD", "method": "UFF"}})
    md = next(c for c in h.out[1]["subject"]["axes"]["calc_type"] if c["value"] == "MD")
    assert md["offered"] and md["reason"] == "", md


@pytest.mark.parametrize("dev_fakes", [{"with_py": False}], indirect=True)
def test_the_default_code_and_an_unknown_code_are_400(dev_fakes):
    from mace import codes
    from mace.codes import schema
    from mace.core.selection import PartialSelection
    from mace.gui import server
    default = codes.code_or_default(None)
    with pytest.raises(schema.LegacySchemaError) as exc:
        schema.specs_for(PartialSelection(code=default, calc_type="OPT"))
    h = Handler()
    server._setup_form_route(h, {"selection": {"code": default, "calc_type": "OPT"}, "values": {}})
    assert h.out == (400, {"error": str(exc.value)})
    with pytest.raises(codes.UnknownCode) as unknown:
        codes.get("nope")
    server._setup_form_route(h, {"selection": {"code": "nope", "calc_type": "OPT"}})
    assert h.out == (400, {"error": str(unknown.value)}) and "unknown code 'nope' (known: " in h.out[1]["error"]


# ------------------------------------------------------------ over HTTP
@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """(base without the switch, base with it, the two served roots, first-call seconds of setup/codes)."""
    tmp = tmp_path_factory.mktemp("setup_form_api")
    out = {}
    procs = []
    try:
        for name, extra in (("plain", {}), ("fakes", SWITCH)):
            root = H.examples_copy(tmp / name)
            proc, base, _ = H.start_server(root, tmp / name / "xdg", MACE_GUI_NO_WARMUP="1", **extra)
            procs.append(proc)
            t0 = time.perf_counter()
            st, _, codes = U.req(base, "api/setup/codes")
            out[name] = (base, root, codes, time.perf_counter() - t0, st)
        yield out
    finally:
        for proc in procs:
            proc.terminate()
            proc.wait(timeout=15)


def test_http_codes_and_their_first_call_time(served):
    base, _, r, s, st = served["plain"]
    assert st == 200 and [c["name"] for c in r["codes"]] == [r["default"], "qe", "lammps"], r
    print("setup/codes first call without the switch: %.3f s" % s)
    base, _, r, s, st = served["fakes"]
    assert st == 200 and [c["name"] for c in r["codes"]] == [r["default"], "qe", "lammps", "fake", "fake_md",
                                                              "fake_mc"], r
    print("setup/codes first call with the switch: %.3f s" % s)


def test_http_form_round_trip_writes_nothing(served):
    base, root, codes, _, _ = served["fakes"]
    before = _tree(root)
    st, _, form = U.post(base, "api/setup/form", {"selection": {"code": "fake", "calc_type": "OPT", "method": "PBE"},
                                                 "values": {"scf.max_cycles": "many"}, "host": "setup"})
    assert st == 200, form
    _valid(form)
    assert any("scf.max_cycles" in r["reason"] for r in form["refusals"]), form["refusals"]
    st, _, err = U.post(base, "api/setup/form", {"selection": {"code": codes["default"], "calc_type": "OPT"}})
    assert st == 400 and "keeps its own Setup path" in err["error"], err
    st, _, err = U.post(base, "api/setup/form", {"selection": {"code": "nope"}})
    assert st == 400 and "unknown code 'nope'" in err["error"], err
    assert _tree(root) == before
    # without the switch the fakes are unknown there
    base, root, _, _, _ = served["plain"]
    st, _, err = U.post(base, "api/setup/form", {"selection": {"code": "fake", "calc_type": "OPT"}})
    assert st == 400 and "unknown code 'fake'" in err["error"], err
