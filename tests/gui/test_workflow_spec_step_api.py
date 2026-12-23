"""A workflow opened from a spec: every step's form shows the settings that are written.

For each kind of setting a spec can put on a step: the form's row holds the spec's value and says "from the spec", the
form's projected deck is the deck the workflow previews for that step, the untouched draft writes the spec's own steps
back, and with one setting changed the others stay the spec's word for word."""
import copy
import json
import re
import shutil
import urllib.parse

import pytest

import guiharness as H
import submit_util as SU

pytestmark = pytest.mark.gui
pytest.importorskip("ase", reason="the previews convert the CIF with ASE")
from test_setup_soc_api import PBTE_CIF  # noqa: E402
from test_workflow_builder_api import _preview, _task  # noqa: E402

MGO = H.REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"
KMESH = "k_points_for_all_files"
SPEC = "From the spec"


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp("wfspecstep"), MACE_SITE_CONFIG="none")
    d = s.root / "c"
    d.mkdir()
    shutil.copyfile(MGO, d / "MgO.cif")
    (d / "PbTe.cif").write_text(PBTE_CIF)
    yield s
    s.stop()


def _spec(srv, name, sequence, steps, cif="MgO.cif", version=1, inputs=None, files=None, **more):
    spec = {"version": version, "label": name, "inputs": {"type": "cif", "files": [cif], **(inputs or {})},
            "sequence": sequence, "steps": steps, **more}
    (srv.root / "c" / f"{name}.json").write_text(json.dumps(spec))
    for n, data in (files or {}).items():
        (srv.root / "c" / n).write_text(json.dumps(data))
    st, _, r = srv.req("api/workflow/open-spec?path=" + urllib.parse.quote(f"c/{name}.json"))
    assert st == 200 and r["available"], r
    entries = [{"file": t, "name": r["names"][t]} if t in (r.get("names") or {}) else t for t in r["targets"]]
    return spec, {**r["draft"], "inputs": {"type": "cif", "files": entries}}


def _form(srv, draft, step):
    s = draft["steps"].get(step) or {}
    st, r = _task(srv, "workflow/step-form", {"draft": draft, "step": step, "answers": s.get("answers") or {},
                                              "patches": s.get("soc") or {}})
    assert st == 200, r
    return r


def _field(form, key):
    return next(f for f in form["optionform"]["fields"] if f["key"] == key)


def _written(srv, draft):
    st, p = _preview(srv, draft)
    assert st == 200 and p["code"] == 0, (p.get("error"), p.get("refused"), (p.get("cli_log") or "")[-1500:])
    return json.loads(p["spec"]["text"]), {x["step"]: x["deck_text"] for x in p["projected"]}, p


def _body(deck):
    """The deck without its title and trailing blanks (the title names the run)."""
    return [ln.rstrip() for ln in deck.splitlines()[1:] if ln.strip()]


TOL = {"custom_tolerances": {"TOLINTEG": "9 9 9 9 20", "TOLDEE": 10}}
SCF = {"MAXCYCLE": 321, "FMIXING": 55, "METHOD": "BROYDEN", "LEVSHIFT": [4, 1], "SMEAR": 0.004, "PPAN": False,
       "HISTDIIS": 7, "BIPOSIZE": 5000000, "SPIN": False}
# (sequence, the later step, its overrides, {row: the answer the form holds}, a record of the deck)
LATER = {
    "method": (["OPT", "SP"], "SP_2", {"method_modifications": {"new_functional": "PBE0", "use_dispersion": False}},
               {"functional": "PBE0", "dispersion": "No"}, "PBE0"),
    "method-alone": (["OPT", "SP"], "SP_2", {"method_modifications": {"new_functional": "PBE0"}},
                     {"functional": "PBE0"}, "PBE0-D3"),
    "hartree-fock": (["OPT", "SP"], "SP_2", {"method_modifications": {"new_functional": "RHF"}},
                     {"method": "Hartree-Fock (HF)", "functional": "RHF"}, None),
    "basis": (["OPT", "SP"], "SP_2", {"basis_modifications": {"new_basis": "POB-DZVP-REV2"}},
              {"basis_set": "POB-DZVP-REV2"}, "POB-DZVP-REV2"),
    "basis-library": (["OPT", "SP"], "SP_2", {"basis_modifications": {"new_basis": "full.basis.doublezeta",
                                                                      "basis_set_type": "EXTERNAL"}},
                      {"basis_set": "DZVP-REV2"}, None),
    "k-mesh": (["OPT", "SP"], "SP_2", {"kpoint_modifications": {"new_k_points": "6 12"}}, {KMESH: "6 12"}, "6 12"),
    "tolerances": (["OPT", "SP"], "SP_2", {"tolerance_modifications": TOL}, {"tolerance": SPEC}, "9 9 9 9 20"),
    "tolerance-level": (["OPT", "SP"], "SP_2",
                        {"tolerance_modifications": {"custom_tolerances": {"TOLINTEG": "8 8 8 9 24", "TOLDEE": 9}}},
                        {"tolerance": "Tight"}, "8 8 8 9 24"),
    "grid": (["OPT", "SP"], "SP_2", {"grid_modifications": {"new_grid": "XXLGRID"}}, {"dft_grid": "XXLGRID"}, "XXLGRID"),
    "scf": (["OPT", "SP"], "SP_2", {"scf_modifications": SCF},
            {"maxcycle": "321", "fmixing": "55", "scf_method": "Broyden", "levshift": "Yes", "levshift_values": "4 1",
             "smearing": "Yes", "smear_width": "0.004", "ppan": "No", "histdiis": "Yes", "histdiis_size": "7",
             "memory_sizes": "Yes", "biposize": "5000000", "spin": "No"}, "BROYDEN"),
    "anderson": (["OPT", "SP"], "SP_2", {"scf_modifications": {"METHOD": "ANDERSON"}}, {"scf_method": SPEC}, "ANDERSON"),
    "opt-type": (["OPT", "OPT2"], "OPT2_2", {"optimization_type": "ATOMONLY"}, {"opt_type": "ATOMONLY"}, "ATOMONLY"),
    "opt-values": (["OPT", "OPT2"], "OPT2_2", {"optimization_settings": {"type": "CELLONLY", "toldeg": 0.0002}},
                   {"opt_type": "CELLONLY", "opt_convergence": SPEC}, "0.0002"),
    "frequency": (["OPT", "FREQ"], "FREQ_2", {"frequency_settings": {"mode": "GAMMA", "numderiv": 2, "intensities": True}},
                  {"freq_template": SPEC, "numderiv": SPEC, "ir": "Yes"}, "NUMDERIV"),
}


@pytest.mark.parametrize("name", list(LATER))
def test_a_later_step_shows_what_is_written(srv, name):
    seq, step, ov, rows, record = LATER[name]
    spec, draft = _spec(srv, name, seq, {step: {"overrides": ov, "note": "why"}})
    assert draft["steps"][step]["answers"] == rows
    form = _form(srv, draft, step)
    values = {f["id"]: f.get("value") for f in form["form"]}
    for key, value in rows.items():
        assert str(values[key]) == value, (key, values[key])
        assert _field(form, key)["default"]["line"].endswith("from the spec"), _field(form, key)
    out, decks, _ = _written(srv, draft)
    assert out["steps"] == spec["steps"]
    assert _body(form["deck"]) == _body(decks[step])
    if record:
        assert record in decks[step]


@pytest.mark.parametrize("name", list(LATER))
def test_one_setting_changed_keeps_the_specs_others(srv, name):
    seq, step, ov, rows, _ = LATER[name]
    _, draft = _spec(srv, f"{name}-1", seq, {step: {"overrides": ov, "note": "why", "resources": {"ntasks": 7}}})
    row, value, path = ("fmixing", "44", "FMIXING") if name != "scf" else ("maxcycle", "222", "MAXCYCLE")
    draft["steps"][step]["answers"][row] = value
    form = _form(srv, draft, step)
    assert "from the spec" not in str(_field(form, row)["default"]["line"])
    out, decks, _ = _written(srv, draft)
    want = copy.deepcopy(ov)
    want.setdefault("scf_modifications", {})[path] = int(value)
    assert out["steps"][step] == {"overrides": want, "note": "why", "resources": {"ntasks": 7}}
    assert _body(form["deck"]) == _body(decks[step])


def test_a_setting_back_to_the_parents_leaves_only_its_key(srv):
    ov = {"tolerance_modifications": TOL, "scf_modifications": {"MAXCYCLE": 321, "FMIXING": 55}}
    _, draft = _spec(srv, "back", ["OPT", "SP"], {"SP_2": {"overrides": ov}})
    del draft["steps"]["SP_2"]["answers"]["maxcycle"]
    out, _, _ = _written(srv, draft)
    assert out["steps"]["SP_2"]["overrides"] == {**ov, "scf_modifications": {"FMIXING": 55}}
    del draft["steps"]["SP_2"]["answers"]["tolerance"]
    out, _, _ = _written(srv, draft)
    assert out["steps"]["SP_2"]["overrides"] == {"scf_modifications": {"FMIXING": 55}}


def test_a_frequency_row_changed_keeps_the_other_frequency_settings(srv):
    fs = {"mode": "GAMMA", "numderiv": 2, "intensities": True, "temprange": [5, 100, 500]}
    _, draft = _spec(srv, "freqrow", ["OPT", "FREQ"], {"FREQ_2": {"overrides": {"frequency_settings": fs}}})
    draft["steps"]["FREQ_2"]["answers"]["ir"] = "No"
    form = _form(srv, draft, "FREQ_2")
    out, decks, _ = _written(srv, draft)
    assert out["steps"]["FREQ_2"]["overrides"] == {"frequency_settings": {**fs, "intensities": False}}
    assert _body(form["deck"]) == _body(decks["FREQ_2"])


def test_a_phonon_band_step_and_its_supercell(srv):
    answers = {"freq_template": "Phonon band structure", "phonon_supercell": "auto"}
    draft = {"inputs": {"type": "cif", "files": ["c/MgO.cif"]}, "label": "ph", "sequence": ["OPT", "FREQ"],
             "steps": {"FREQ_2": {"answers": answers}}}
    assert _body(_form(srv, draft, "FREQ_2")["deck"]) == _body(_written(srv, draft)[1]["FREQ_2"])     # made here
    made, _, _ = _written(srv, draft)
    spec, draft = _spec(srv, "ph", ["OPT", "FREQ"], made["steps"])                                    # and reopened
    form = _form(srv, draft, "FREQ_2")
    out, decks, _ = _written(srv, draft)
    assert out["steps"] == spec["steps"] and "SCELPHONO" in form["deck"]
    assert _body(form["deck"]) == _body(decks["FREQ_2"])


def test_the_next_steps_form_starts_from_the_specs_settings(srv):
    """OPT, OPT2 with the spec's tolerances and k mesh, SP: SP's inherited values are that OPT2's."""
    ov = {"tolerance_modifications": TOL, "kpoint_modifications": {"new_k_points": "6 12"}}
    _, draft = _spec(srv, "next", ["OPT", "OPT2", "SP"], {"OPT2_2": {"overrides": ov}})
    form = _form(srv, draft, "SP_3")
    assert _field(form, KMESH)["default"]["display"] in ("6 12", "SHRINK 6 12"), _field(form, KMESH)
    assert "9 9 9 9 20" in form["deck"] and "\n6 12\n" in form["deck"]


SOC = {"soc": True, "soc_basis": "pob-tzvp-rev2-soc", "smear": 0.003,
       "basis_modifications": {"new_basis": "full.basis.triplezeta", "basis_set_type": "EXTERNAL"}}


def test_a_soc_step_shows_spin_orbit_on(srv):
    spec, draft = _spec(srv, "soc", ["OPT", "SP"], {"SP_2": {"overrides": SOC}}, cif="PbTe.cif")
    s = draft["steps"]["SP_2"]
    assert s["soc"] == {"soc": True, "soc_basis": "pob-tzvp-rev2-soc", "smear": 0.003}
    assert s["answers"] == {"basis_set": "TZVP-REV2"}
    form = _form(srv, draft, "SP_2")
    assert _field(form, "soc")["default"]["line"] == "Default On · from the spec"
    out, decks, _ = _written(srv, draft)
    assert out["steps"] == spec["steps"] and "TWOCOMPON" in decks["SP_2"]
    assert _body(form["deck"]) == _body(decks["SP_2"])
    # another setting changed: still the same spin-orbit deck settings
    s["answers"]["maxcycle"] = "222"
    out, decks, _ = _written(srv, draft)
    assert out["steps"]["SP_2"]["overrides"] == {**SOC, "scf_modifications": {"MAXCYCLE": 222}}
    # switched off: no spin-orbit key is left
    s["soc"] = None
    del s["answers"]["basis_set"]
    out, decks, _ = _written(srv, draft)
    assert out["steps"]["SP_2"]["overrides"] == {"scf_modifications": {"MAXCYCLE": 222}}
    assert "TWOCOMPON" not in decks["SP_2"]


def test_the_soc_keys_no_row_sets_stay_while_soc_is_on(srv):
    ov = {**SOC, "soc_fmixing": 70}
    spec, draft = _spec(srv, "socmix", ["OPT", "SP"], {"SP_2": {"overrides": ov}}, cif="PbTe.cif")
    s = draft["steps"]["SP_2"]
    form = _form(srv, draft, "SP_2")
    out, decks, _ = _written(srv, draft)
    assert out["steps"] == spec["steps"] and "FMIXING\n70\n" in decks["SP_2"]
    assert _body(form["deck"]) == _body(decks["SP_2"])
    s["answers"]["maxcycle"] = "222"
    out, _, _ = _written(srv, draft)
    assert out["steps"]["SP_2"]["overrides"] == {**ov, "scf_modifications": {"MAXCYCLE": 222}}
    s["soc"] = None
    out, _, _ = _written(srv, draft)
    assert not {k for k in out["steps"]["SP_2"]["overrides"] if k.startswith("soc") or k == "smear"}


def test_a_soc_restart_no_deck_can_be_made_for_says_so_in_the_form(srv):
    ov = {**SOC, "soc_guess": "guesspnoso"}
    spec, draft = _spec(srv, "socguess", ["OPT", "SP"], {"SP_2": {"overrides": ov}}, cif="PbTe.cif")
    form = _form(srv, draft, "SP_2")
    assert not form.get("deck") and "GUESSPNOSO needs" in form["problems"][0]["message"]
    out, decks, p = _written(srv, draft)
    assert out["steps"] == spec["steps"] and not decks and p["not_projected"] == ["SP_2"]


def test_a_transport_steps_deck_has_its_relaxation_time(srv):
    spec, draft = _spec(srv, "relax", ["OPT", "SP", "TRANSPORT"], {"TRANSPORT_3": {"overrides": {"relaxation_time": 14}}})
    form = _form(srv, draft, "TRANSPORT_3")
    assert form["relaxation"]["value"] == 14
    out, decks, _ = _written(srv, draft)
    assert out["steps"] == spec["steps"]
    assert "RELAXTIM" in form["deck"] and _body(form["deck"]) == _body(decks["TRANSPORT_3"])


def test_a_draft_saved_by_an_older_builder_writes_the_spec_back(srv):
    spec, draft = _spec(srv, "older", ["OPT", "SP"], {"SP_2": {"overrides": {"scf_modifications": {"FMIXING": 55}}}})
    s = draft["steps"]["SP_2"]
    draft["steps"]["SP_2"] = {"kept": {"entry": s["kept"]["entry"]}}
    assert _written(srv, draft)[0]["steps"] == spec["steps"]


def test_a_cif_starts_first_step_shows_the_specs_conversion_settings(srv):
    ov = {"functional": "PBE0", "dft_functional": "PBE0", "fmixing": 41}
    spec, draft = _spec(srv, "first", ["OPT", "SP"], {"OPT_1": {"overrides": ov}})
    form = _form(srv, draft, "OPT_1")
    fld = _field(form, "functional")
    assert {f["id"]: f.get("value") for f in form["form"]}["functional"] == "PBE0"
    assert fld["default"]["value"] == "PBE0" and fld["default"]["line"].endswith("from the spec"), fld
    assert _field(form, "basis_set")["default"]["line"].endswith("workflow default")
    out, _, p = _written(srv, draft)
    assert out["steps"] == spec["steps"]
    assert _body(form["deck"]) == _body(p["first_step"][0]["deck_text"])
    draft["steps"]["OPT_1"].setdefault("answers", {})["maxcycle"] = "222"
    form = _form(srv, draft, "OPT_1")
    out, _, p = _written(srv, draft)
    got = out["steps"]["OPT_1"]["overrides"]
    assert {k: got[k] for k in ov} == ov and "222" in json.dumps(got), got
    assert _body(form["deck"]) == _body(p["first_step"][0]["deck_text"])
    assert "PBE0" in p["first_step"][0]["deck_text"] and "222" in p["first_step"][0]["deck_text"]


def test_a_properties_steps_settings_file_is_the_forms(srv):
    base = _task(srv, "workflow/step-form", {"draft": {"inputs": {"type": "cif", "files": ["c/MgO.cif"]}, "steps": {},
                                                       "sequence": ["OPT", "SP", "DOSS"]}, "step": "DOSS_3"})[1]
    data = json.loads(base["json_text"])
    conf = data.get("configuration", data)
    assert conf["n_points"] != 777
    conf.update(energy_resolution="points", n_points=777)
    spec, draft = _spec(srv, "doss", ["OPT", "SP", "DOSS"], {"DOSS_3": {"settings_file": "doss_in.json"}},
                        files={"doss_in.json": data})
    form = _form(srv, draft, "DOSS_3")
    row = next(f for f in form["form"] if f["id"] == "doss_points")
    assert str(row["value"]) == "777" and _field(form, "doss_points")["default"]["line"] == "777 · from the spec"
    out, _, p = _written(srv, draft)
    assert out["steps"] == spec["steps"]
    # another row changed: the file keeps 777; and its own row back to MACE's value: that value, not the file's
    s = draft["steps"]["DOSS_3"]
    for answers, points in (({"npol": "10"}, 777), ({"npol": "10", "doss_points": "1000"}, 1000)):
        s["answers"] = answers
        form = _form(srv, draft, "DOSS_3")
        s["settings_text"] = form["file_text"]
        got = json.loads(form["file_text"])["configuration"]
        assert (got["n_points"], got["npol"]) == (points, 10), got
        out, _, p = _written(srv, draft)
        assert out["steps"]["DOSS_3"] == {"settings_file": "DOSS_3_settings.json"}
        # as the page posts it: the file without the answers
        out, _, _ = _written(srv, {**draft, "steps": {"DOSS_3": {k: v for k, v in s.items() if k != "answers"}}})
        assert out["steps"]["DOSS_3"] == {"settings_file": "DOSS_3_settings.json"}


def test_a_module_step_holds_the_specs_block(srv):
    block = {"mode": "ELASTCON", "numderiv": 5}
    spec, draft = _spec(srv, "module", ["OPT", "ELASTIC"], {"ELASTIC_2": {"overrides": {"elastic_settings": block}}})
    s = draft["steps"]["ELASTIC_2"]
    assert s["module"] == {**block, "print": False}
    assert "NUMDERIV\n5" in _form(srv, draft, "ELASTIC_2")["deck"]
    out, _, _ = _written(srv, draft)
    assert out["steps"] == spec["steps"]
    s["module"] = {**block, "stepsize": 0.02, "print": True}
    out, _, _ = _written(srv, draft)
    assert out["steps"]["ELASTIC_2"]["overrides"]["elastic_settings"] == s["module"]


def test_an_scf_steps_settings_file_is_shown_with_its_deck_and_no_fields(srv):
    _, draft0 = _spec(srv, "sp0", ["OPT", "SP"], {})
    data = json.loads(_form(srv, draft0, "SP_2")["json_text"])
    data["fmixing"] = 41
    if isinstance(data.get("scf_settings"), dict):
        data["scf_settings"]["fmixing"] = 41
    spec, draft = _spec(srv, "spfile", ["OPT", "SP"], {"SP_2": {"settings_file": "sp_in.json"}}, files={"sp_in.json": data})
    form = _form(srv, draft, "SP_2")
    assert form["mode"] == "spec" and form["form"] == [] and re.search(r"FMIXING\n41\b", form["deck"])
    out, decks, _ = _written(srv, draft)
    assert out["steps"] == spec["steps"] and _body(form["deck"]) == _body(decks["SP_2"])


def test_a_qe_steps_options_are_its_forms(srv):
    pytest.importorskip("spglib")
    options = {"method.dispersion": "D3BJ", "scf.max_cycles": 77}
    spec, draft = _spec(srv, "qe", ["OPT", "SP"], {"SP_2": {"code": "qe", "options": options}}, version=2)
    form = _form(srv, draft, "SP_2")
    assert form["mode"] == "code" and draft["steps"]["SP_2"]["options"] == options
    out, _, _ = _written(srv, draft)
    assert out["steps"] == spec["steps"]
    draft["steps"]["SP_2"]["options"]["scf.max_cycles"] = 88
    out, _, _ = _written(srv, draft)
    assert out["steps"]["SP_2"]["options"] == {**options, "scf.max_cycles": 88}


def test_the_magnetic_order_rule_is_kept(srv):
    rule = {"order": "ferromagnetic"}
    spec, draft = _spec(srv, "magnetic", ["OPT", "SP"], {}, version=2, inputs={"magnetic": rule})
    assert draft["steps"]["OPT_1"]["answers"] == {"magnetic.order": "ferromagnetic"}
    assert _field(_form(srv, draft, "OPT_1"), "magnetic.order")["value"] == "ferromagnetic"
    out, _, _ = _written(srv, draft)
    assert out["inputs"]["magnetic"] == rule
    draft["steps"]["OPT_1"]["answers"]["magnetic.order"] = "nonmagnetic"
    out, _, _ = _written(srv, draft)
    assert out["inputs"]["magnetic"]["order"] == "nonmagnetic"


def test_resources_and_given_names_are_kept(srv):
    res = {"ntasks": 7, "walltime": "0-03:00:00", "memory": "9G", "account_source": "none"}
    spec, draft = _spec(srv, "res", ["OPT", "SP"], {"SP_2": {"resources": res}},
                        inputs={"files": [{"file": "MgO.cif", "name": "Rocksalt"}]})
    out, _, _ = _written(srv, draft)
    assert out["steps"] == spec["steps"] and out["inputs"]["files"][0]["name"] == "Rocksalt"
