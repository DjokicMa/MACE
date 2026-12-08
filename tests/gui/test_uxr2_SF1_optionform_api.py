"""CRYSTAL's Setup form as a mace.optionform/1 document (UXR2-SF1 row 0; CODES section 11 J4 and J6, section 12 A6).

run_setup's result carries ``optionform``, the rows build_form makes adapted to the shape schema_form.js draws for
every code, and ``post``, the request field each value is posted in; the modules' forms come with elastic/modes and
phonopy/info. The document is a view: posting its default values writes the same settings file and deck as posting
nothing. Real CLI runs on the GUI examples, for each mode and calculation type of test_setup_api.py's question list
(and the two single points, where Spin-orbit coupling applies); no browser."""
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

import guiharness as H

pytest.importorskip("numpy")
sys.path.insert(0, str(H.REPO_ROOT))
from mace.gui import setup as S  # noqa: E402

SCHEMA_FORM = H.REPO_ROOT / "mace" / "gui" / "static" / "js" / "setup" / "schema_form.js"
MODULES_JS = H.REPO_ROOT / "mace" / "gui" / "static" / "js" / "setup" / "modules.js"
CASES = [("cif2d12", "OPT", "structures/MgO.cif"), ("cif2d12", "SP", "structures/MgO.cif"),
         ("cif2d12", "FREQ", "structures/Si.cif"), ("opt2d12", "OPT", "outputs/Si_sp.out"),
         ("opt2d12", "SP", "outputs/Si_sp.out"), ("opt2d12", "FREQ", "outputs/Si_sp.out"),
         ("opt2d3", "BAND", "outputs/Si_sp.out"), ("opt2d3", "DOSS", "outputs/Si_sp.out")]
IDS = ["-".join(c[:2]) for c in CASES]
_RUNS = {}


def _types():
    """The field types schema_form.js's control() draws (its t === "..." tests and its NUMBERS and TRIPLES kinds)."""
    src = SCHEMA_FORM.read_text()
    body = src[src.index("function control("):]
    body = body[:body.index("\n}\n")]
    kinds = set(re.findall(r't === "(\w+)"', body))
    for table in ("NUMBERS", "TRIPLES"):
        m = re.search(r"const %s = \{([^}]*)\}" % table, src)
        kinds |= set(re.findall(r"(\w+):", m.group(1)))
    return kinds


def _run(tmp, mode, calc, src, answers=None, patches=None, flags=None, sources=None):
    d = tmp / "src"
    if not d.exists():
        shutil.copytree(H.EXAMPLES / Path(src).parent, d)
        if mode == "opt2d3":
            (d / "Si_sp.f9").write_text("x")
    store = {}
    req = S.Request({"answers": answers or {}, "patches": patches or {}, "flags": flags or {}, "preview": True,
                     "host": "setup", **({"default_sources": sources} if sources else {})})
    n = len(list(tmp.glob("w*")))
    return S.run_setup(req, mode, calc, tmp / f"w{n}", d / Path(src).name, Path(src).name,
                       S.source_key(mode, d / Path(src).name), lambda k: store.get(json.dumps(k, default=str)),
                       lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v), None, schema_info=S.schema())


@pytest.fixture(params=CASES, ids=IDS)
def case(request, tmp_path_factory):
    mode, calc, src = request.param
    if mode == "cif2d12":
        pytest.importorskip("ase")
    if request.param not in _RUNS:
        tmp = tmp_path_factory.mktemp("sf1_" + "_".join(request.param[:2]))
        _RUNS[request.param] = (tmp, _run(tmp, mode, calc, src))
    tmp, r = _RUNS[request.param]
    return mode, calc, src, tmp, r


def _shape(doc, types):
    """(a): what the renderer reads, checked here because its own refuse() looks at the schema's name only."""
    assert doc["schema"] == "mace.optionform/1"
    sections = {s["id"] for s in doc["sections"]}
    keys = [f["key"] for f in doc["fields"]]
    assert len(keys) == len(set(keys)), keys
    for f in doc["fields"]:
        assert {"key", "type", "label", "section", "default"} <= set(f), f
        assert f["type"] in types, (f["key"], f["type"], sorted(types))
        assert f["section"] in sections, (f["key"], f["section"], sections)
        assert isinstance(f["default"], dict) and "value" in f["default"], f
        if f["type"] == "choice":
            assert f["choices"], f
            for c in f["choices"]:
                assert {"value", "label", "offered"} <= set(c), (f["key"], c)
                assert "(not available" not in c["label"] and not re.match(r"\d+ - ", c["label"]), (f["key"], c)
        when = f.get("visible_when")
        if when:
            assert when["ref"].startswith("field:") and when["ref"][6:] in keys, (f["key"], when)
    assert json.loads(json.dumps(doc)) == doc


# ------------------------------------------------------------ (a), (b): the document's shape and its keys
def test_the_document_has_the_shape_the_renderer_draws(case):
    mode, calc, _, _, r = case
    assert r["form"], r.get("problems")
    _shape(r["optionform"], _types())
    assert r["optionform"]["host"] == "setup" and r["optionform"]["subject"]["calc_type"] == calc
    assert not any("how" in f or "question" in f for f in r["optionform"]["fields"])   # J1: no host routing in it
    assert set(r["post"].values()) <= {"answers", "patches", "flags"}


def test_the_fields_are_the_rows_and_the_charged_system_and_soc_switches(case):
    mode, calc, _, _, r = case
    rows = [x["id"] for x in r["form"]]
    # one Locked spin control (T5): the form's SPINLOCK row when the CLI asks it, the --spinlock switch otherwise
    charge = ["charged"] + [S.CHARGE_FIELD + e["id"] for e in S.charge_schema() if e["id"] != "atomspin"
                            and not (e["id"] == "spinlock" and "spinlock" in rows)] \
        if mode in S.CHARGE_MODES else []
    soc = list(S.SOC_KEYS) if mode in S.SOC_MODES and calc in S.SOC_CALCS else []
    keys = [f["key"] for f in r["optionform"]["fields"]]
    assert sorted(keys) == sorted(rows + charge + soc)
    # within each section in the rows' order; each row's posted field is its "how"
    sec = {f["key"]: f["section"] for f in r["optionform"]["fields"]}
    for s in set(sec.values()):
        assert [k for k in keys if sec[k] == s] == [k for k in rows + charge + soc if sec[k] == s], s
    for x in r["form"]:
        assert r["post"][x["id"]] == {"cli": "answers", "patch": "patches"}[x["how"]], x["id"]
    assert all(r["post"][k] == "flags" for k in charge[1:]) and "charged" not in r["post"]
    assert all(r["post"][k] == "patches" for k in soc)
    # the sections in the form's order, the magnetic order's reserved, Other questions starting shut
    order = [s[0] for s in S.FORM_SECTIONS]
    ids = [s["id"] for s in r["optionform"]["sections"]]
    assert ids == sorted(ids, key=order.index) and "magnetic" in order
    assert all(s.get("advanced") for s in r["optionform"]["sections"] if s["id"] == "other")
    if mode in S.SOC_MODES and calc not in S.SOC_CALCS:
        assert next(s for s in r["optionform"]["sections"] if s["id"] == "soc")["note"] == \
            "Spin-orbit coupling is not offered for an optimization: CRYSTAL23 refuses such a deck."
    if mode == "opt2d3":
        assert next(s for s in r["optionform"]["sections"] if s["id"] == "soc")["note"] == \
            "Spin-orbit coupling follows the parent run."


# ------------------------------------------------------------ (c): the default line, as the pane printed it
def _short(fid, o):
    """panel.js shortText at $BASE."""
    return str(o["text"] if fid == "dimensionality" and o.get("text") else o.get("short") or o.get("shown") or o["head"])


def _badge(field, follow, parent=None):
    """model.js badge at $BASE, word for word (the reference the server's line is checked against)."""
    src = field.get("source") or ""
    old = f"parent .{parent}" if parent in ("out", "d12") else "parent"
    if field.get("changed"):
        frm = (src or old) if follow and (not src or src.startswith("parent")) else "default"
        was = "not set" if field.get("default") == "" else "—" if field.get("default") is None else field["default"]
        return f"changed from {frm} (was {was})"
    if not src:
        return f"from {old}" if follow else "default"
    v = field.get("shown") if field.get("shown") is not None else field.get("default")
    if v is None or v == "":
        return f"Not set: {field['unset']}" if field.get("unset") else f"Not set · {src}"
    return f"Default {v}{' ' + field['unit'] if field.get('unit') else ''} · {src}"


def _pane_line(row, mode):
    """The line panel.js row() printed for a legacy row at $BASE (its shown: the default as the list names it)."""
    dopt = next((o for o in row.get("options") or [] if o["head"] == row.get("default")), None) \
        if row["kind"] == "menu" else None
    shown = _short(row["id"], dopt) if dopt else row["shown"] if row.get("shown") is not None else row.get("default")
    return _badge({**row, "shown": shown, "changed": False}, mode == "opt2d12", "out"), shown


def test_each_default_line_is_the_one_the_pane_printed_but_for_the_menu_number(case):
    mode, _, _, _, r = case
    by = {f["key"]: f for f in r["optionform"]["fields"]}
    seen = 0
    for row in r["form"]:
        d = by[row["id"]]["default"]
        want, shown = _pane_line(row, mode)
        want = re.sub(r"(Default )\d+ - ", r"\1", want)          # the k-point mesh's "1 - From the structure"
        shown = re.sub(r"^\d+ - ", "", shown) if isinstance(shown, str) else shown
        if row.get("changed"):
            # a changed row (U-032 b, d's form): your value, then the default it replaces (default.initial)
            assert d["line"].startswith("Default ") and d["line"].endswith(" · yours"), (row["id"], d)
            assert d["initial"] == (str(shown) if shown not in (None, "") else want), (row["id"], d)
        elif row.get("detected"):
            # SF3c row 7: the detected dimensionality's line names the structure, not "Default ... · MACE"
            assert d["line"] == f"{shown} · detected from the structure", (row["id"], d["line"])
        else:
            assert d["line"] == want, (row["id"], d["line"], want)
            seen += 1
    assert seen >= 4


def test_a_settings_default_and_a_detected_dimensionality_say_where_they_come_from(tmp_path):
    pytest.importorskip("ase")
    r = _run(tmp_path, "cif2d12", "OPT", "structures/MgO.cif", answers={"functional": "PBE0", "dimensionality": "SLAB"},
             sources={"dimensionality": "detected", "basis_set": "folder"})
    by = {f["key"]: f for f in r["optionform"]["fields"]}
    assert by["dimensionality"]["default"]["line"] == "2D (slab): SLAB · detected from the structure"
    assert by["functional"]["default"]["line"] == "Default PBE0 · yours"
    assert by["functional"]["default"]["initial"] == "HSE06"
    assert by["basis_set"]["default"]["line"].endswith(" · this folder"), by["basis_set"]["default"]
    with pytest.raises(S.SetupError, match="default_sources"):
        S.Request({"default_sources": {"functional": "elsewhere"}})


# ------------------------------------------------------------ (d): the document posts what the pane posts
def _is_default(row, value):
    """model.js isDefault at $BASE: the pane posts no answer equal to the row's default (the CLI's own Enter)."""
    if row.get("default") is None:
        return False
    if row["kind"] == "yesno":
        return (value in (True, "y", "Yes")) == (row["default"] == "Yes")
    return str(value).strip() == str(row["default"]).strip()


def _posted(r, change=None):
    """The request a host makes of the document: each value (the defaults, then ``change``) in its post field, but a
    value equal to its row's default (the pane's rule, model.js isDefault: answering a question with its default
    opens the CLI's gates, and the CLI then records more keys in its settings file and, for opt2d12 OPT, writes
    TOLDEG, TOLDEX and TOLDEE into the deck); a yes/no as y or n (as the pane posts it); a value left unset (None) is
    not posted."""
    out = {"answers": {}, "patches": {}, "flags": {}}
    vals = {**r["optionform"]["values"], **(change or {})}
    rows = {x["id"]: x for x in r["form"]}
    for k, v in vals.items():
        where = r["post"].get(k)
        if where is None or v is None or (k in rows and k not in (change or {}) and _is_default(rows[k], v)):
            continue
        if where == "answers" and isinstance(v, bool):
            v = "y" if v else "n"
        out[where][k[len(S.CHARGE_FIELD):] if where == "flags" else k] = v
    return out


def test_posting_the_default_values_writes_the_same_settings_and_deck(case):
    mode, calc, src, tmp, r = case
    assert r["deck"], r.get("problems")
    # every unchanged row's value is its default as the pane reads it, so the pane's rule posts none of them
    for row in r["form"]:
        v = r["optionform"]["values"][row["id"]]
        if not row.get("changed") and v is not None:
            assert _is_default(row, v), (row["id"], v, row.get("default"))
    body = _posted(r)
    assert set(body["answers"]) == {x["id"] for x in r["form"] if x.get("changed")} and not body["flags"], body
    got = _run(tmp, mode, calc, src, **body)
    assert got["json_sha256"] == r["json_sha256"], (got["json_text"], r["json_text"])
    assert got["deck"] == r["deck"]


def test_three_changed_values_write_the_deck_their_answers_write(tmp_path):
    pytest.importorskip("ase")
    r = _run(tmp_path, "cif2d12", "OPT", "structures/hBN.cif")
    by = {f["key"]: f for f in r["optionform"]["fields"]}
    # Functional, Dimensionality and a tolerance; Symmetry handling P1 with them, as Setup's own slab route writes it
    # (the CLI refuses a SLAB of a symmetric 3D cell without its layer group)
    pick = {"functional": "PBE0", "dimensionality": "SLAB", "tolerance": "Tight", "symmetry": "P1"}
    for k, v in pick.items():
        assert v in [c["value"] for c in by[k]["choices"]], (k, by[k]["choices"])
    body = {"answers": {}, "patches": {}, "flags": {}}
    for k, v in pick.items():
        body[r["post"][k]][k] = v
    assert body["answers"] == pick
    got = _run(tmp_path, "cif2d12", "OPT", "structures/hBN.cif", **body)
    plain = _run(tmp_path, "cif2d12", "OPT", "structures/hBN.cif", answers=pick)
    assert got["deck"] and got["deck"] == plain["deck"], (got.get("problems"), plain.get("problems"))
    assert "SLAB" in got["deck"].splitlines() and "PBE0" in got["deck"]


# ------------------------------------------------------------ (e): the modules' forms
def test_the_module_forms_have_the_keys_elastic_generate_reads():
    from mace.codes.crystal.d12 import d12_calc_elastic as E
    from mace.gui import mechanics_routes as MR, phonopy_routes as PR
    meta = MR.modes()
    forms = S.module_forms(meta)
    assert sorted(forms) == ["CPHF", "ELASTIC", "EOS", "QHA"]
    js = MODULES_JS.read_text()
    table = set(re.findall(r'\["(\w+)", "', js[js.index("const FIELDS = ["):js.index("const LISTS")]))
    types = _types()
    for calc, doc in forms.items():
        _shape(doc, types)
        keys = {f["key"] for f in doc["fields"]}
        modes = [m for m in E.MODES if (m == calc if calc != "ELASTIC" else m in E.ELASTIC_MODES)]
        reads = set().union(*(E.MODES[m]["keys"] for m in modes)) | ({"mode"} if calc == "ELASTIC" else set())
        # what the pane's table offers for these modes, but DEFORM (six tick boxes, the pane's own)
        offered = {k for k in table if k in reads or (k == "relax" and {"nuchess", "clampion"} & reads)} - {"deform"}
        assert keys - {"output_dir", "mode"} == offered, (calc, sorted(keys ^ offered))
        settings = (keys - {"relax", "output_dir"}) | ({"nuchess", "clampion"} & reads if "relax" in keys else set())
        assert settings <= reads, (calc, sorted(settings - reads))
        relax = next((f for f in doc["fields"] if f["key"] == "relax"), None)
        if relax:
            assert [c["value"] for c in relax["choices"]] == ["opt", "nuchess", "clampion"]
        for f in doc["fields"]:
            assert not re.search(r", (Å|GPa|nm|Ha|%)\b|\b(Å|GPa|nm|Ha) \(|% \(", f["label"]), f["label"]
    assert forms["CPHF"]["sections"][0]["note"] == (
        "Two-component (SOC) parents are refused. Read the finished run with Analysis › "
        "Results (it shows the dielectric tensor and the polarizability).")
    hess = next(f for f in forms["ELASTIC"]["fields"] if f["key"] == "hessstep")
    assert (hess["label"], hess["units"]) == ("Hessian step (HESSSTEP)", "Å")
    numd = next(f for f in forms["ELASTIC"]["fields"] if f["key"] == "numderiv")
    assert numd["default"]["line"] == "Not set: 3 (including the central one)"
    ph = S.phonopy_form()
    _shape(ph, types)
    src = Path(PR.__file__).read_text()
    body = src[src.index("def generate_argv("):src.index("def collect_argv(")]
    read = set(re.findall(r'body(?:\.get\(|\[)"(\w+)"', body)) | set(re.findall(r'\("(\w+)", "--[\w-]+"\)', body))
    assert {f["key"] for f in ph["fields"]} == read - {"parent"}


def test_the_module_routes_answer_their_forms():
    from mace.gui import mechanics_routes as MR, phonopy_routes as PR

    class Handler:
        state, headers, out = None, {}, None

        def _json(self, obj, status=200):
            self.out = json.loads(json.dumps(obj))

    h = Handler()
    MR.get(h, "elastic/modes", {})
    assert {k: v for k, v in h.out.items() if k != "forms"} == json.loads(json.dumps(MR.modes()))
    assert h.out["forms"] == json.loads(json.dumps(S.module_forms(MR.modes())))
    PR.get(h, "phonopy/info", {})
    assert h.out["form"] == json.loads(json.dumps(S.phonopy_form())) and "phonopy" in h.out
