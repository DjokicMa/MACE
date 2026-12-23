"""A workflow opened from a spec, part 2 (part 1: test_workflow_spec_step_api.py): the settings no menu names, the
spellings a spec may use, the steps MACE puts in, a clone's saved draft, and every key a change must leave alone."""
import copy
import json

import pytest

from test_workflow_spec_step_api import (SCF, SOC, SPEC, TOL, _body, _field, _form, _spec, _task, _written,  # noqa: F401
                                         srv)

pytestmark = pytest.mark.gui

LOOSE = {"custom_tolerances": {"TOLINTEG": "6 6 6 6 12", "TOLDEE": 6}}
TIGHT = {"custom_tolerances": {"TOLINTEG": "8 8 8 9 24", "TOLDEE": 9}}
D3BJ = {"method_modifications": {"new_functional": "PBE0", "use_dispersion": True}}


def _values(form):
    return {f["id"]: f.get("value") for f in form["form"]}


# ------------------------------------------------------------------ a CIF start's first step
FIRST = {   # overrides, the menu, words of its line, a record of the input, the level picked instead, what is written then
    "tolerances": ({"tolerances": {"TOLINTEG": "9 9 9 9 20", "TOLDEE": 10}}, "tolerance",
                   "TOLINTEG: 9 9 9 9 20, TOLDEE: 10", "9 9 9 9 20", "Standard",
                   {"tolerances": {"TOLINTEG": "7 7 7 7 14", "TOLDEE": 7}}),
    "opt-values": ({"optimization_settings": {"toldeg": 0.0002, "maxcycle": 33}}, "opt_convergence", "toldeg 0.0002",
                   "0.0002", "Tight", {"optimization_settings": {"convergence": "Tight", "toldeg": 0.0001, "toldex": 0.0004,
                                                                 "toldee": 8, "maxcycle": 800}}),
    "opt-type": ({"optimization_settings": {"type": "ATOMONLY"}}, "opt_type", "ATOMONLY", "ATOMONLY", "CELLONLY",
                 {"optimization_type": "CELLONLY"}),
    "scf-method": ({"scf_method": "ANDERSON"}, "scf_method", "ANDERSON", "ANDERSON", "Broyden", {"scf_method": "BROYDEN"}),
    "level-name-alone": ({"optimization_settings": {"convergence": "Tight"}}, "opt_convergence", "maxcycle 800", None,
                         None, None),
}


@pytest.mark.parametrize("name", list(FIRST))
def test_a_first_steps_menu_shows_the_value_the_input_has(srv, name):
    ov, row, words, record, level, want = FIRST[name]
    spec, draft = _spec(srv, f"f-{name}", ["OPT", "SP"], {"OPT_1": {"overrides": ov}})
    form = _form(srv, draft, "OPT_1")
    line = _field(form, row)["default"]["line"]
    assert _values(form)[row] == SPEC and words in line and line.endswith("from the spec"), line
    assert _field(form, row)["choices"][0]["value"] == SPEC and form["base_values"][row] == SPEC
    out, _, p = _written(srv, draft)
    deck = p["first_step"][0]["deck_text"]
    assert out["steps"] == spec["steps"] and _body(form["deck"]) == _body(deck)
    assert record is None or record in deck
    if level is None:
        return
    draft["steps"]["OPT_1"].setdefault("answers", {})[row] = level          # a level picked: all of its keys are written
    form = _form(srv, draft, "OPT_1")
    out, _, p = _written(srv, draft)
    got, deck = out["steps"]["OPT_1"]["overrides"], p["first_step"][0]["deck_text"]
    for key, value in want.items():
        assert (got[key] if not isinstance(value, dict) else {k: got[key].get(k) for k in value}) == value, got
    assert _body(form["deck"]) == _body(deck) and record not in deck


def test_a_first_steps_spin_orbit_switched_off(srv):
    ov = {"soc": True, "smear": 0.002, "soc_fmixing": 70, "basis_set_type": "EXTERNAL", "fmixing": 41,
          "basis_set": "full.basis.triplezeta", "basis_set_path": "full.basis.triplezeta",
          "functional": "PBE", "dft_functional": "PBE"}
    spec, draft = _spec(srv, "f-soc", ["SP", "DOSS"], {"SP_1": {"overrides": ov}}, cif="PbTe.cif")
    assert draft["steps"]["SP_1"]["kept"]["labels"] == ["Spin-orbit coupling", "Basis set", "Fock mixing", "Functional"]
    form = _form(srv, draft, "SP_1")
    assert "TWOCOMPON" in (form["deck"] or ""), form["problems"]
    draft["steps"]["SP_1"]["soc"] = None
    out, _, p = _written(srv, draft)
    assert not {"soc", "smear", "soc_fmixing"} & set(out["steps"]["SP_1"]["overrides"])
    assert out["steps"]["SP_1"]["overrides"]["fmixing"] == 41 and "TWOCOMPON" not in p["first_step"][0]["deck_text"]


# ------------------------------------------------------------------ a later step
def _later(srv, name, ov, step="SP_2", seq=("OPT", "SP"), **more):
    spec, draft = _spec(srv, name, list(seq), {step: {"overrides": ov}}, **more)
    form = _form(srv, draft, step)
    out, decks, _ = _written(srv, draft)
    assert out["steps"] == spec["steps"]
    assert _body(form["deck"]) == _body(decks[step])
    return draft, form, decks[step]


@pytest.mark.parametrize("mesh,shown,record", [([6, 6, 6], "6 6 6", "\n6 6 6\n"), (6, "6", None), ([5, 5, 7], "5 5 7", None)])
def test_a_k_mesh_as_a_list_or_one_number(srv, mesh, shown, record):
    ov = {"kpoint_modifications": {"new_k_points": mesh}}
    draft, form, _ = _later(srv, "k-" + shown.replace(" ", ""), ov)
    assert str(_values(form)["k_points_for_all_files"]).startswith(shown)
    draft["steps"]["SP_2"]["answers"]["fmixing"] = "44"              # another change of the step is written beside it
    out, decks, _ = _written(srv, draft)
    assert out["steps"]["SP_2"]["overrides"] == {**ov, "scf_modifications": {"FMIXING": 44}}
    assert _body(_form(srv, draft, "SP_2")["deck"]) == _body(decks["SP_2"])


WRITTEN = {     # what the engine does with the spec is what the row says
    "level-name-alone": (("OPT", "OPT2"), "OPT2_2", {"optimization_settings": {"convergence": "Tight"}},
                         {"opt_convergence": SPEC}),
    "level-with-another-value": (("OPT", "OPT2"), "OPT2_2",
                                 {"optimization_settings": {"convergence": "Tight", "toldeg": 0.0001, "toldex": 0.0004,
                                                            "toldee": 8, "maxcycle": 55}}, {"opt_convergence": SPEC}),
    "level": (("OPT", "OPT2"), "OPT2_2",
              {"optimization_settings": {"convergence": "Tight", "toldeg": 0.0001, "toldex": 0.0004, "toldee": 8,
                                         "maxcycle": 800}}, {"opt_convergence": "Tight"}),
    "two-types": (("OPT", "OPT2"), "OPT2_2", {"optimization_type": "CELLONLY", "optimization_settings": {"type": "ATOMONLY"}},
                  {"opt_type": "ATOMONLY"}),
    "dispersion-alone": (("OPT", "SP"), "SP_2", {"method_modifications": {"use_dispersion": False}}, {}),
    "d3-in-the-name": (("OPT", "SP"), "SP_2", {"method_modifications": {"new_functional": "PBE0-D3", "use_dispersion": False}},
                       {"functional": "PBE0", "dispersion": "Yes"}),
    "any-case": (("OPT", "SP"), "SP_2", {"method_modifications": {"new_functional": "uhf"}},
                 {"method": "Hartree-Fock (HF)", "functional": "UHF"}),
    "dispersion-form": (("OPT", "SP"), "SP_2", {**D3BJ, "dispersion_form": "D3ZERO"},
                        {"functional": "PBE0", "dispersion": "Yes", "dispersion_form": "D3(zero)"}),
    "gcp": (("OPT", "SP"), "SP_2", {"method_modifications": {"new_functional": "PBE", "use_dispersion": True}, "gcp": "GCPAUTO",
                                    "basis_modifications": {"new_basis": "def2-SVP"}},
            {"functional": "PBE", "dispersion": "Yes", "gcp": "gCP (automatic, GCPAUTO)", "basis_set": "def2-SVP"}),
    "scf-toldee": (("OPT", "SP"), "SP_2", {"scf_modifications": {"TOLDEE": 10}, "tolerance_modifications": TIGHT},
                   {"tolerance": SPEC}),
    "loose-frequency": (("OPT", "FREQ"), "FREQ_2", {"tolerance_modifications": LOOSE}, {"tolerance": SPEC}),
    "loose": (("OPT", "SP"), "SP_2", {"tolerance_modifications": LOOSE}, {"tolerance": "Loose"}),
}


@pytest.mark.parametrize("name", list(WRITTEN))
def test_a_later_steps_rows_say_what_is_written(srv, name):
    seq, step, ov, rows = WRITTEN[name]
    draft, form, deck = _later(srv, f"w-{name}", ov, step, seq)
    assert (draft["steps"][step].get("answers") or {}) == rows
    for key, value in rows.items():
        assert str(_values(form)[key]) in (value, "True" if value == "Yes" else value), key
    if name == "dispersion-alone":
        assert _values(form)["dispersion"] in ("Yes", True) and "HSE06-D3" in deck
    if name in ("dispersion-form", "gcp"):
        assert ("VERSION\n3" if name == "dispersion-form" else "GCPAUTO") in deck
    if name == "scf-toldee":
        assert "TOLINTEG: 8 8 8 9 24, TOLDEE: 10" in _field(form, "tolerance")["default"]["line"]
    if name == "any-case":
        assert "\nUHF\n" in deck and "uhf" not in deck.split("\n", 1)[1] and "\nDFT\n" not in deck


KEPT = {        # (sequence, step, overrides, the row changed, its value, what the change puts in or takes out)
    "dispersion-form": (("OPT", "SP"), "SP_2", {**D3BJ, "dispersion_form": "D3ZERO"}, "fmixing", "44",
                        lambda o: o.update(scf_modifications={"FMIXING": 44})),
    "gcp": (("OPT", "SP"), "SP_2", {"method_modifications": {"new_functional": "PBE", "use_dispersion": True},
                                    "gcp": "GCPAUTO", "basis_modifications": {"new_basis": "def2-SVP"}}, "fmixing", "44",
            lambda o: o.update(scf_modifications={"FMIXING": 44})),
    "scf-toldee": (("OPT", "SP"), "SP_2", {"scf_modifications": {"TOLDEE": 10, "FMIXING": 55}}, "fmixing", "44",
                   lambda o: o["scf_modifications"].update(FMIXING=44)),
    "convergence": (("OPT", "OPT2"), "OPT2_2", {"optimization_settings": {"type": "CELLONLY", "toldeg": 0.0002, "maxcycle": 44}},
                    "opt_type", "ATOMONLY",
                    lambda o: (o["optimization_settings"].update(type="ATOMONLY"), o.update(optimization_type="ATOMONLY"))),
    "no-row": (("OPT", "FREQ"), "FREQ_2", {"freq_rod_group": "keep", "scf_modifications": {"FMIXING": 55}}, "fmixing", "44",
               lambda o: o["scf_modifications"].update(FMIXING=44)),
}


@pytest.mark.parametrize("name", list(KEPT))
def test_a_change_leaves_every_other_key(srv, name):
    seq, step, ov, row, value, change = KEPT[name]
    _, draft = _spec(srv, f"o-{name}", list(seq), {step: {"overrides": ov}})
    draft["steps"][step].setdefault("answers", {})[row] = value
    form = _form(srv, draft, step)
    out, decks, _ = _written(srv, draft)
    want = copy.deepcopy(ov)
    change(want)
    assert out["steps"][step]["overrides"] == want
    assert _body(form["deck"]) == _body(decks[step])


def test_a_key_no_row_shows_is_named_in_the_note(srv):
    _, draft = _spec(srv, "more", ["OPT", "FREQ"], {"FREQ_2": {"overrides": {"freq_rod_group": "keep"}}})
    assert draft["steps"]["FREQ_2"]["kept"]["more"] == {"freq_rod_group": "keep"}
    _, draft = _spec(srv, "words", ["OPT", "SP"], {"OPT_1": {"overrides": {
        "tolerances": {"TOLDEE": 8}, "optimization_settings": {"maxcycle": 33}, "k_points_for_all_files": "6 12"}}})
    assert draft["steps"]["OPT_1"]["kept"]["labels"] == ["SCF tolerances", "Convergence", "k-point mesh"]


def test_a_supercell_typed_over_the_specs(srv):
    from mace.gui import workflow_build as wb
    fs = {"mode": "DISPERSION", "dispersion": True, "scelphono": [2, 2, 2]}
    _, draft = _spec(srv, "cell", ["OPT", "FREQ"], {"FREQ_2": {"overrides": {"frequency_settings": fs}}})
    draft["steps"]["FREQ_2"]["answers"].update(freq_template=wb.PHONON_TEMPLATES[0], phonon_supercell="3 3 3")
    got = _written(srv, draft)[0]["steps"]["FREQ_2"]["overrides"]["frequency_settings"]
    assert got["scelphono"] == [3, 3, 3], got


def test_a_basis_library_only_the_spec_names(srv):
    name = "stuttgart"
    ov = {"basis_modifications": {"new_basis": name, "basis_set_type": "EXTERNAL"}}
    draft, form, _ = _later(srv, "lib", ov)
    assert _values(form)["basis_set"] == SPEC and name in _field(form, "basis_set")["default"]["line"]


def test_a_properties_steps_other_overrides_stay(srv):
    ov = {"relaxation_time": 14, "d3_config": {"n_points": 777}}
    _, draft = _spec(srv, "props", ["OPT", "SP", "TRANSPORT"], {"TRANSPORT_3": {"overrides": ov, "note": "n"}})
    draft["steps"]["TRANSPORT_3"]["relaxation_time"] = 20
    assert _written(srv, draft)[0]["steps"]["TRANSPORT_3"] == {"overrides": {**ov, "relaxation_time": 20}, "note": "n"}


def test_a_settings_file_stays_when_the_relaxation_time_changes(srv):
    seq = ["OPT", "SP", "TAU", "TRANSPORT"]
    base = _form(srv, {"inputs": {"type": "cif", "files": ["c/MgO.cif"]}, "steps": {}, "sequence": seq}, "TRANSPORT_4")
    _, draft = _spec(srv, "tfile", seq, {"TRANSPORT_4": {"settings_file": "t_in.json", "note": "n"}},
                     files={"t_in.json": json.loads(base["json_text"])})
    draft["steps"]["TRANSPORT_4"]["relaxation_time"] = "auto"
    out, _, _ = _written(srv, draft)
    assert out["steps"]["TRANSPORT_4"] == {"settings_file": "t_in.json", "note": "n",
                                           "overrides": {"relaxation_time": "auto"}}


# ------------------------------------------------------------------ modules, TAU, the steps MACE puts in
def test_a_modules_rows_say_from_the_spec_and_its_print_stays_off(srv):
    block = {"NUMDERIV": 5}                                  # the CLI reads the keys in any case
    draft, form, deck = _later(srv, "mod", {"elastic_settings": block}, "ELASTIC_2", ("OPT", "ELASTIC"))
    assert _field(form, "numderiv")["default"]["line"].endswith("from the spec") and "NUMDERIV\n5" in deck
    assert draft["steps"]["ELASTIC_2"]["module"] == {"numderiv": 5, "print": False}
    assert "PRINT" not in deck.split()


def test_a_step_mace_puts_in_keeps_the_specs_settings(srv):
    steps = {"TAU_3": {"overrides": {"temperature": 350}}, "TRANSPORT_3": {"overrides": {"relaxation_time": "auto"}}}
    _, draft = _spec(srv, "tau", ["OPT", "SP", "TRANSPORT"], steps)
    assert draft["sequence"] == ["OPT", "SP", "TAU", "TRANSPORT"]
    assert draft["steps"]["TAU_3"]["tau"] == {"temperature": 350}
    out, _, _ = _written(srv, draft)
    assert out["sequence"] == draft["sequence"]
    assert out["steps"] == {"TAU_3": steps["TAU_3"], "TRANSPORT_4": steps["TRANSPORT_3"]}
    draft["steps"]["TAU_3"]["tau"] = {"temperature": 400}
    assert _written(srv, draft)[0]["steps"]["TAU_3"] == {"overrides": {"temperature": 400}}


def test_an_optimization_mace_puts_before_a_frequency_step(srv):
    pytest.importorskip("spglib")
    steps = {"OPT_1": {"code": "qe"}, "OPT2_2": {"overrides": {"scf_modifications": {"FMIXING": 55}}},
             "FREQ_2": {"overrides": {"scf_modifications": {"FMIXING": 44}}}}
    _, draft = _spec(srv, "freqopt", ["OPT", "FREQ"], steps, version=2)
    assert draft["sequence"] == ["OPT", "OPT2", "FREQ"]
    assert draft["steps"]["OPT2_2"]["kept"]["entry"] == steps["OPT2_2"]
    assert draft["steps"]["FREQ_3"]["kept"]["entry"] == steps["FREQ_2"]


# ------------------------------------------------------------------ the rest of the spec
def test_arrays_switched_off_stay_off(srv):
    _, draft = _spec(srv, "noarray", ["OPT", "SP"], {}, execution={"job_arrays": {"first_step": False}})
    assert "array" not in draft["execution"]
    _, draft = _spec(srv, "array", ["OPT", "SP"], {}, execution={"job_arrays": {"first_step": True, "max_running": 4}})
    assert draft["execution"] == {"array": True, "max_running": "4"}


@pytest.mark.parametrize("there", [True, False])
@pytest.mark.parametrize("inputs", [{"files": [{"file": "@"}]}, {"files": ["@"]}, {"magnetic": {"studies": ["@"]}}])
def test_a_file_outside_the_folder_gives_one_answer(srv, inputs, there):
    """The same words whether it exists or not."""
    from mace.gui import workflow_actions as wa
    out = srv.tmp / ("outside.cif" if there else "none.cif")
    (srv.tmp / "outside.cif").write_text("data_x\n")
    text = json.dumps({"version": 2, "inputs": {"type": "cif", "files": ["MgO.cif"], **inputs}, "template": "opt_sp"})
    path = srv.root / "c" / "out.json"
    path.write_text(text.replace("@", str(out)))
    assert wa.open_spec(srv.root, path) == {"available": False, "reason": wa.OUTSIDE_INPUTS.format(names=str(out))}


def test_a_rule_with_another_codes_first_step_goes_along(srv):
    pytest.importorskip("spglib")
    rule = {"order": "ferromagnetic"}
    _, draft = _spec(srv, "qemag", ["OPT", "SP"], {"OPT_1": {"code": "qe"}}, version=2, inputs={"magnetic": rule})
    assert "answers" not in draft["steps"]["OPT_1"] and draft["magnetic_spec"]["rule"] == rule
    assert _written(srv, draft)[0]["inputs"]["magnetic"] == rule


def test_the_specs_choice_between_orderings():
    from mace.gui import workflow_actions as wa
    for choice, shown in (({"rule": "lowest", "within_mev": 25}, {"rule": "within", "within_mev": 25}),
                          ({"rule": "all"}, {"rule": "all"})):
        draft = {"steps": {}}
        wa._magnetic_of_spec({"magnetic": {"order": "all"}}, {"magnetic_choice": choice}, draft, "OPT_1")
        assert draft["steps"]["OPT_1"]["magnetic_choice"] == draft["magnetic_spec"]["shown"] == shown
        assert draft["magnetic_spec"]["choice"] == choice


def test_studies_mace_wrote_are_not_opened(srv, monkeypatch):
    from mace.gui import workflow_actions as wa
    from mace.workflow import spec as S
    path = srv.root / "c" / "study.json"
    path.write_text(json.dumps({"version": 2, "inputs": {"type": "cif", "magnetic": {"studies": ["s"]}}, "template": "opt_sp"}))
    monkeypatch.setattr(S, "load_spec", lambda *a, **k: {"inputs": {"type": "cif", "files": ["x"], "magnetic": {"studies": ["s"]}}})
    assert wa.open_spec(srv.root, path) == {"available": False, "reason": wa.STUDY_INPUTS}


@pytest.mark.parametrize("saved", ["now", "by an older builder", "none"])
def test_a_clone_has_the_specs_settings_and_names(tmp_path, saved):
    from mace.gui import workflow_actions as wa
    from mace.workflow.spec import spec_dir
    wid, sp = "workflow_20261222_120000_abcd", {"overrides": {"scf_modifications": {"FMIXING": 55}}, "note": "why"}
    (tmp_path / "MgO.cif").write_text("data_x\n")
    spec = {"version": 1, "label": "x", "sequence": ["OPT", "SP"], "steps": {"SP_2": sp},
            "inputs": {"type": "cif", "files": [{"file": "MgO.cif", "name": "Rocksalt"}]}}
    d = spec_dir(tmp_path, wid)
    d.mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps(spec))
    plan = {"workflow_sequence": ["OPT", "SP"]}
    if saved != "none":
        s = {"kept": {"entry": sp, "note": "SP_2: its changed settings are not copied"}, "answers": {"functional": "PBE0"},
             "method": {"functional": "PBE0"}, "settings_text": "{}", "from_clone": True}
        if saved == "now":
            s = wa.spec_step(sp, {}, "SP", 1, "cif")
        (tmp_path / "b").mkdir()
        (tmp_path / "b" / wa.DRAFT_NAME).write_text(json.dumps({"sequence": ["OPT", "SP"], "steps": {"SP_2": s}}))
        plan["spec"] = {"source": str(tmp_path / "b" / "spec.json")}
    r = wa.clone(tmp_path, tmp_path, wid, plan)
    assert r["source"] == ("spec" if saved == "none" else "builder") and r["names"] == {"MgO.cif": "Rocksalt"}
    got = r["draft"]["steps"]["SP_2"]
    assert got["answers"] == got["kept"]["seed"]["answers"] == {"fmixing": "55"} and got["kept"]["entry"] == sp
    assert not {"method", "settings_text", "from_clone"} & set(got)
