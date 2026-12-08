"""The Magnetic order rows of Calculation Setup, server side, without a browser (MAG-SPEC §4.1 to §4.3, §5.2;
CODES §12 "Magnetic order").

CRYSTAL's form document holds the eight fields of ``mace.magnetic.specs.FIELDS`` directly after Spin polarized; their
values go to ``mace convert`` as flags, never as answers: with the row unset every command holds ``--magnetic-order
not-set`` and writes the deck the command line writes with Enter at every question. An order with its orderings
ticked writes one folder per ordering, each file on the structure's own stem, and the study file; Quantum
ESPRESSO's launch does the same through ``mace convert --code qe``.
"""
import json
import shutil
from pathlib import Path

import pytest

import guiharness as H
import setup_routes as R
import submit_util as SU

pytestmark = H.needs_ase
pytest.importorskip("spglib")

from mace.gui import setup as S  # noqa: E402
from mace.magnetic import specs, texts  # noqa: E402

NIO_CIF = """data_NiO
_cell_length_a 4.17
_cell_length_b 4.17
_cell_length_c 4.17
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F m -3 m'
_symmetry_Int_Tables_number 225
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ni1 Ni 0 0 0
O1 O 0.5 0.5 0.5
"""
KEYS = [f.key for f in specs.FIELDS if getattr(f, "codes", None) is None or "crystal" in f.codes]     # CRYSTAL's
AFM = {"magnetic.order": "antiferromagnetic", "magnetic.cell": "2x", "magnetic.pick": ["AFM-1", "AFM-2"]}


@pytest.fixture(scope="module")
def nio(tmp_path_factory):
    d = tmp_path_factory.mktemp("nio")
    p = d / "NiO.cif"
    p.write_text(NIO_CIF)
    return p


def _run(nio, work, answers=None, host="setup", calc="OPT"):
    store = {}
    body = {"source": {"path": nio.name}, "answers": answers or {}, "patches": {}, "preview": True}
    if host:
        body["host"] = host
    req = S.Request(body)
    return S.run_setup(req, "cif2d12", calc, work, nio, nio.name, S.source_key("cif2d12", nio),
                       lambda k: store.get(json.dumps(k, default=str)),
                       lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v), None, schema_info=S.schema())


def _manual(nio, tmp):
    """The command line: mace convert with Enter at every question (Magnetic order's among them)."""
    d = tmp / "manual"
    (d / "cif").mkdir(parents=True)
    shutil.copyfile(nio, d / "cif" / nio.name)
    R.run_cli_manual(["convert", "--cif_dir", "cif", "--output_dir", "out", "--save_options", "--options_file",
                      "m.json"], R.ENTER, d)
    return d


def test_the_eight_rows_follow_spin_polarized(nio, tmp_path):
    r = _run(nio, tmp_path / "w")
    doc = r["optionform"]
    keys = [f["key"] for f in doc["fields"]]
    at = keys.index("spin")
    assert keys[at + 1:at + 1 + len(KEYS)] == KEYS
    by = {f["key"]: f for f in doc["fields"]}
    assert all(by[k]["section"] == "method" for k in KEYS)
    order = by["magnetic.order"]
    assert order["type"] == "choice" and [c["value"] for c in order["choices"]] == list(specs.ORDER_VALUES)
    assert [c["label"] for c in order["choices"]] == ["Nonmagnetic", "Ferromagnetic", "Antiferromagnetic",
                                                       "Ferrimagnetic", "Custom"]
    assert order["default"]["value"] is None and order["default"]["line"] == texts.for_code("crystal")["T16"]
    assert order["help"] == texts.HINT["gui"] and "advanced" not in order
    pick = by["magnetic.pick"]
    assert pick["type"] == "orderings" and pick["source"] == "magnetic" and "choices" not in pick
    assert pick["request"] == {"path": nio.name}
    assert pick["visible_when"] == {"op": "in", "ref": "field:magnetic.order",
                                    "value": ["antiferromagnetic", "ferrimagnetic"]}
    assert [k for k in KEYS if by[k].get("advanced")] == ["magnetic.moments", "magnetic.symprec"] + [
        k for k in KEYS[8:] if specs.field(k).advanced]
    assert all(r["post"][k] == "answers" for k in KEYS)
    # the page writes each value through a row of the form (model.js applyValues): one per field
    assert [x["id"] for x in r["form"] if x.get("magnetic")] == KEYS


def test_the_schema_and_the_known_questions_are_unchanged():
    assert "magnetic." not in json.dumps(S.schema())
    assert "agnetic" not in json.dumps(S.KNOWN_QUESTIONS)


def test_unset_passes_not_set_and_writes_the_command_lines_deck(nio, tmp_path):
    r = _run(nio, tmp_path / "w")
    a = r["argv"]
    assert a[a.index("--batch") + 1:a.index("--batch") + 3] == ["--magnetic-order", "not-set"], a
    assert a[-2] == "--output_dir", a                    # the command's own paths and switches keep the end
    assert sum(1 for a in r["argv"] if a.startswith("--magnetic")) == 1
    assert "--magnetic-order not-set" in r["command"]
    m = next((_manual(nio, tmp_path) / "out").glob("*.d12"))
    assert (r["deck_name"], r["deck"]) == (m.name, m.read_text())
    assert "magnetic" not in r["json_text"]


def test_no_question_stops_setup_and_batch_routes_pass_not_set_too(nio, tmp_path):
    r = _run(nio, tmp_path / "w", host=None)
    assert "--magnetic-order not-set" in r["command"] and r["deck"]
    assert not [x for x in r["form"] if x.get("magnetic")]          # the rows are Calculation Setup's own


def test_an_order_with_its_orderings_previews_one_deck_each(nio, tmp_path):
    r = _run(nio, tmp_path / "w", dict(AFM))
    assert "--magnetic-order antiferromagnetic --magnetic-cell 2x --magnetic-pick AFM-1,AFM-2" in r["command"]
    names = [d["name"] for d in r["decks"]]
    assert [n.split("/")[0] for n in names] == ["AFM-1", "AFM-2"], names
    assert all("AFM" not in n.split("/")[1] for n in names)
    for d in r["decks"]:
        assert "ATOMSPIN" in d["text"].splitlines()
    by = {f["key"]: f for f in r["optionform"]["fields"]}
    assert by["magnetic.order"]["note"] == "Moments start up and down and cancel."


def test_nothing_ticked_waits_for_a_tick(nio, tmp_path):
    r = _run(nio, tmp_path / "w", {"magnetic.order": "antiferromagnetic", "magnetic.cell": "2x"})
    assert r["save_blocked"] == "Tick at least one ordering."
    assert "--magnetic-order not-set" in r["command"]


def test_one_ordering_that_fits_needs_no_tick(nio, tmp_path):
    r = _run(nio, tmp_path / "w", {"magnetic.order": "antiferromagnetic", "magnetic.cell": "this"})
    assert not r.get("save_blocked"), r.get("save_blocked")
    assert "--magnetic-order antiferromagnetic --magnetic-cell this" in r["command"]
    assert [d["name"].split("/")[0] for d in r["decks"]] == ["AFM-1"]


def test_t17_is_in_the_problems_while_the_order_is_unset(nio, tmp_path):
    t17 = texts.for_code("crystal")["T17"].format(El="Ni")
    r = _run(nio, tmp_path / "w")
    hit = [p for p in r["problems"] if p["message"] == t17]
    assert hit and hit[0]["severity"] == "info" and hit[0]["field"] == "magnetic.order"
    r = _run(nio, tmp_path / "w2", {"magnetic.order": "ferromagnetic"})
    assert not [p for p in r["problems"] if p["message"] == t17]


def test_a_value_of_the_wrong_shape_is_refused():
    with pytest.raises(S.SetupError) as exc:
        S.Request({"answers": {"magnetic.order": "sideways"}})
    assert "Magnetic order is one of" in str(exc.value)


def test_a_yes_or_no_comes_as_the_pane_posts_it():
    got = S.Request({"answers": {"magnetic.order": "ferromagnetic", "magnetic.with_nm": "y", "magnetic.with_fm": "n"}})
    assert got.magnetic == {"magnetic.order": "ferromagnetic", "magnetic.with_nm": True, "magnetic.with_fm": False}


def test_each_row_s_default_is_its_field_s(nio, tmp_path):
    """The pane's rows of the magnetic fields give their defaults as the other rows do: an unchanged value is not
    posted, and the row's line is the field's default line (CRYSTAL's rows' "Default ... · MACE")."""
    r = _run(nio, tmp_path / "w")
    rows = {x["id"]: x for x in r["form"] if x.get("magnetic")}
    by = {f["key"]: f for f in r["optionform"]["fields"]}
    assert rows["magnetic.with_nm"]["default"] == "No" and by["magnetic.with_nm"]["default"]["line"] == "Default No · MACE"
    assert rows["magnetic.order"]["unset"] == by["magnetic.order"]["default"]["line"][len("Not set: "):]
    assert (rows["magnetic.symprec"]["shown"], rows["magnetic.symprec"]["unit"]) == ("1e-05", "Å")
    assert by["magnetic.symprec"]["default"]["line"] == "Default 1e-05 Å · MACE"
    assert by["magnetic.moments"]["default"]["line"] == "Not set · MACE"
    assert all(x["source"] == "MACE" for x in rows.values())


def _lock_row(nio, work, calc, answers):
    """The Hold the starting net spin field of CRYSTAL's form (the declaration holds it once the spin lock is in)."""
    if "magnetic.lock_cycles" not in [f.key for f in specs.FIELDS]:
        pytest.skip("this build declares no Hold the starting net spin")
    r = _run(nio, work, answers=answers, calc=calc)
    return next(f for f in r["optionform"]["fields"] if f["key"] == "magnetic.lock_cycles")


def test_the_lock_is_off_for_an_optimization_unless_typed(nio, tmp_path):
    from mace.magnetic import form
    f = _lock_row(nio, tmp_path / "w", "OPT", {"magnetic.order": "ferromagnetic", "magnetic.moments": {"Ni": 2}})
    assert f["default"]["line"] == "Default off · MACE" and f["note"] == form.LOCK_OFF_OPT
    assert f["default"]["value"] is None


def test_the_lock_holds_the_default_cycles_with_explicit_moments(nio, tmp_path):
    from mace.magnetic import form
    f = _lock_row(nio, tmp_path / "w", "SP", {"magnetic.order": "ferromagnetic", "magnetic.moments": {"Ni": 2}})
    assert f["default"]["line"] == "Default %d SCF cycles · MACE" % specs.LOCK_CYCLES and "note" not in f
    f = _lock_row(nio, tmp_path / "w2", "SP", {"magnetic.order": "ferromagnetic"})        # MACE's default ion
    assert f["default"]["line"] == "Default off · MACE" and f["note"] == form.LOCK_OFF_MOMENTS


def _with_field(monkeypatch, **kw):
    """``specs.FIELDS`` with one more field of the declaration's shape (``codes``: the codes it is for)."""
    import dataclasses
    import types
    base = dataclasses.asdict(specs.FIELDS[-1])
    base.update(kw)
    monkeypatch.setattr(specs, "FIELDS", specs.FIELDS + (types.SimpleNamespace(**base),))


def test_a_field_of_another_code_is_not_crystal_s(monkeypatch):
    from mace.magnetic import form
    _with_field(monkeypatch, key="magnetic.qe_only", type="float", label="Q", cli_flag="--magnetic-qe-only",
                codes=("qe",))
    assert "magnetic.qe_only" not in [f["key"] for f in form.fields("crystal")]
    assert "magnetic.qe_only" in [f["key"] for f in form.fields("qe")]
    assert [f["key"] for f in form.fields("crystal")][:8] == KEYS[:8]


def test_a_whole_number_field_is_checked_and_passed_as_its_flag(monkeypatch):
    from mace.magnetic import form
    _with_field(monkeypatch, key="magnetic.cycles", type="int", label="Cycles", cli_flag="--magnetic-cycles",
                codes=("crystal",), advanced=True)
    by = {f["key"]: f for f in form.fields("crystal")}
    assert by["magnetic.cycles"]["type"] == "int" and by["magnetic.cycles"]["advanced"] is True
    for bad in (2.5, "10", True):
        with pytest.raises(ValueError) as exc:
            form.clean({"magnetic.cycles": bad})
        assert "Cycles is a whole number" in str(exc.value)
    values = form.clean({"magnetic.order": "ferromagnetic", "magnetic.cycles": 0})
    assert form.flags(values) == ["--magnetic-order", "ferromagnetic", "--magnetic-cycles", "0"]


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mag_e")
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    s = SU.Served(tmp, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    (s.root / "NiO.cif").write_text(NIO_CIF)
    try:
        yield s
    finally:
        s.stop()


def _files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in Path(folder).rglob("*")
                  if p.is_file() and not p.name.startswith("."))


def test_write_input_writes_the_study_tree(srv):
    st, _, r = srv.req("api/setup/run", {"source": {"path": "NiO.cif"}, "calc_type": "OPT", "answers": dict(AFM),
                                         "host": "setup", "wait": 300})
    assert st == 200 and not r.get("save_blocked"), r.get("save_blocked")
    st, _, s = srv.req("api/setup/save", {"source": {"path": "NiO.cif"}, "calc_type": "OPT", "json_text": r["json_text"],
                                          "layout": "own", "write_decks": True})
    if st == 202:
        st, s = srv.task_result((st, None, s))
    assert st == 200 and s["code"] == 0, s
    assert "--magnetic-order antiferromagnetic --magnetic-cell 2x --magnetic-pick AFM-1,AFM-2" in s["command"]
    folder = srv.root / "setup" / "NiO"
    files = _files(folder)
    for i in ("AFM-1", "AFM-2"):
        assert "%s/NiO.mcif" % i in files
        decks = [f for f in files if f.startswith(i + "/") and f.endswith(".d12")]
        assert len(decks) == 1 and decks[0].split("/")[1].startswith("NiO_"), files
    assert "magnetic_orderings.json" in files
    assert not [f for f in files if "AFM" in f.split("/")[-1]], files           # no file name holds an id
    for f in files:
        if f.startswith("AFM-"):
            assert "setup/NiO/" + f in s["written"], (f, s["written"])
    assert "setup/NiO/magnetic_orderings.json" in s["written"]
    from mace.magnetic import study
    found = study.find(folder / [f for f in files if f.startswith("AFM-2/") and f.endswith(".d12")][0])
    assert found is not None and found[1]["id"] == "AFM-2"


def test_quantum_espresso_passes_not_set_and_writes_its_study(srv):
    body = {"selection": {"code": "qe", "calc_type": "SP"}, "values": {}, "path": "NiO.cif", "layout": "own"}
    st, _, c = srv.req("api/setup/code/command", body)
    assert st == 200 and c["argv"][5:7] == ["--magnetic-order", "not-set"], c            # right after the CIF
    assert c["argv"][:5] == ["convert", "--code", "qe", "--batch", "NiO.cif"], c
    values = {"magnetic.order": "antiferromagnetic", "magnetic.cell": "2x", "magnetic.pick": ["AFM-1", "AFM-2"]}
    st, _, c = srv.req("api/setup/code/command", {**body, "values": values})
    assert st == 200 and "--magnetic-pick AFM-1,AFM-2" in c["command"], c
    shutil.rmtree(srv.root / "setup", ignore_errors=True)
    st, w = srv.task_result(srv.req("api/setup/code/write", {**body, "values": values, "wait": 120}), timeout=300)
    assert st == 200 and w["code"] == 0, w
    files = _files(srv.root / "setup" / "NiO")
    for i in ("AFM-1", "AFM-2"):
        assert "%s/NiO.mcif" % i in files and [f for f in files if f.startswith(i + "/") and f.endswith(".pwi")], files
    assert "magnetic_orderings.json" in files
    assert "setup/NiO/magnetic_orderings.json" in w["written"]


def test_the_page_asks_the_list_at_a_route_the_server_knows(srv):
    """The list's request as the page makes it: magnetic.js's endpoint through MACE.api (app.js fetches "api/" +
    the route), answered by the route, never "unknown API route"."""
    import re
    static = H.REPO_ROOT / "mace" / "gui" / "static"
    assert 'fetch("api/" + path' in (static / "app.js").read_text(encoding="utf-8")
    js = (static / "js" / "setup" / "magnetic.js").read_text(encoding="utf-8")
    routes = re.findall(r'(\w+): "([^"]+)"', re.search(r"const ENDPOINTS = \{([^}]*)\}", js).group(1))
    assert routes and dict(routes)["magnetic"]
    for _, route in routes:
        st, _, r = srv.req("api/" + route, {"path": "NiO.cif", "code": "crystal", "order": "antiferromagnetic",
                                           "cell": "2x"})
        assert st == 200 and [o["id"] for o in r["orderings"]] == ["AFM-1", "AFM-2"], (route, st, r)


def test_the_form_names_its_document_for_the_list(srv):
    st, _, f = srv.req("api/setup/form", {"selection": {"code": "qe", "calc_type": "SP"}, "values": {},
                                          "path": "NiO.cif"})
    assert st == 200, f
    pick = next(x for x in f["fields"] if x["key"] == "magnetic.pick")
    assert pick["source"] == "magnetic" and pick["request"] == {"path": "NiO.cif"}


def test_no_sleep_and_no_color_literal():
    """The lines this work added to CSS and JavaScript name colors only through the theme's tokens."""
    import re
    static = H.REPO_ROOT / "mace" / "gui" / "static"
    js = (static / "js" / "setup" / "magnetic.js").read_text(encoding="utf-8")
    css = (static / "css" / "setup.css").read_text(encoding="utf-8")
    css = css[css.index("/* Magnetic order (setup/magnetic.js)"):]
    literal = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|:\s*(red|green|blue|black|white|gr[ae]y)\b")
    for name, text in (("magnetic.js", js), ("setup.css", css)):
        assert not literal.search(text), (name, literal.search(text).group(0))
    assert "sleep(" not in (Path(__file__).parent / "test_mag_e_setup_e2e.py").read_text()
    assert "sleep(" not in (Path(__file__).parent / "test_mag_e_keys_e2e.py").read_text()


def test_no_row_s_help_only_repeats_its_label():
    """A help line that says the label again is left out (the two yes/no rows' flag help is their label)."""
    from mace.magnetic import form
    for code in ("crystal", "qe"):
        for f in form.fields(code):
            h = f.get("help") or ""
            assert h.rstrip(".").lower() != f["label"].rstrip(".").lower(), (code, f["key"], h)
    by = {f["key"]: f for f in form.fields("crystal")}
    assert by["magnetic.order"]["help"]                                     # the hint stays


@pytest.mark.parametrize("code, values", [("qe", {"qe.ecutwfc": 61}), ("lammps", {})])
def test_a_batch_plan_of_another_code_reads_the_unset_order(srv, code, values):
    """Batch Setup's plan reads the form's command back through the code's own options: an unset order is no key of
    the options file (Quantum ESPRESSO's command passes --magnetic-order not-set, LAMMPS's none: the row does not
    apply), never a refused value."""
    folder = srv.root / "mag_batch"
    folder.mkdir(exist_ok=True)
    (folder / "NiO.cif").write_text(NIO_CIF)
    st, _, r = srv.req("api/batch/scan", {"folder": "mag_batch", "filter": "cif", "code": code})
    assert st == 200, r
    st, plan = srv.task_result(srv.req("api/batch/plan", {"folder": "mag_batch", "files": ["mag_batch/NiO.cif"],
                                                          "calc": "SP", "code": code, "selection": {}, "values": values,
                                                          "representative": "mag_batch/NiO.cif"}), timeout=300)
    assert st == 200, plan
    data = json.loads(plan["template"])
    assert not [k for k in data["values"] if k.startswith("magnetic.")], data


def test_a_row_you_set_says_your_value_and_yours():
    """A switch or list of the magnetic rows you set: its line names your value and "yours", so the pane reads
    "Yes · yours (default: No)", never the default's "No · MACE"; an unset or default value keeps MACE's line."""
    from mace.magnetic import form
    by = {f["key"]: f for f in form.fields("crystal", None, {"magnetic.order": "ferromagnetic", "magnetic.with_nm": True,
                                                             "magnetic.with_fm": "n", "magnetic.cell": "2x"})}
    assert by["magnetic.with_nm"]["default"]["line"] == "Default Yes · yours"
    assert by["magnetic.with_nm"]["default"]["initial"] == "No"
    assert by["magnetic.with_fm"]["default"]["line"] == "Default No · MACE"
    assert by["magnetic.cell"]["default"]["line"] == "Default Cells up to 2× the primitive cell · yours"
    assert by["magnetic.symprec"]["default"]["line"] == "Default 1e-05 Å · MACE"
