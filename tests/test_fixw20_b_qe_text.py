"""FIX-W20 group B: QE's tiers, toggles, display policies, help lines and the defaults banner (REV-b 3, 34, 35;
UX-2 carries (i), (ii); UX-4b carries (1)-(3); AUD-UNIFY U6, U8, U9, U10; round 70 Q1, round 71 item 3).

``qe_conv_thr`` is the adapter of ``tests/data/listed_changes/FIX-W20B-qe-opt-loose-scf.json``: QE's default
``conv_thr`` for a base kind and an SCF tier, as the writer prints it (``write._fmt_float`` of the value in Ry).
Everything here is in-process (no subprocess, no structure file): the walks themselves are the transcripts under
``tests/data/ux/`` (``tests/test_ux_contract.py``).
"""
import pytest

from mace.codes import labels, schema
from mace.codes.qe import defaults as qdefaults
from mace.codes.qe import prompts, write
from mace.core.selection import PartialSelection
from mace.core.units import RY_TO_EV


def _sel(kind="OPT", functional=None, dim=3):
    return PartialSelection(code="qe", calc_type=kind, dimensionality=dim, extra={"method_class": "dft"})


def _spec(sel, key):
    return next(s for s in schema.specs_for(sel) if s.key == key)


def qe_conv_thr(text, kind, tier):
    """``{"value", "origin", "note"}`` of the ``conv_thr`` QE writes for ``kind`` at SCF tier ``tier``."""
    assert text.strip() == "conv_thr"
    sel = _sel(kind)
    r = schema.resolve_default(_spec(sel, "scf.energy_tol"), code="qe", selection=sel, tier=tier)
    return {"value": write._fmt_float(r.value / RY_TO_EV), "origin": r.origin, "note": r.note}


# --- round 71 item 3 / UX-4b carry (2): the four OPT SCF tiers differ, the default tier and SP are unchanged ------

def test_qe_opt_scf_tiers_differ_and_only_loose_moved():
    got = {t: qe_conv_thr("conv_thr", "OPT", t)["value"] for t in ("Loose", "Standard", "Tight", "VeryTight")}
    assert got == {"Loose": "1e-05", "Standard": "1e-06", "Tight": "1e-08", "VeryTight": "1e-10"}
    assert qe_conv_thr("conv_thr", "OPT", "Standard")["origin"] == "manual"          # pw.x's own 1e-6 Ry
    sp = {t: qe_conv_thr("conv_thr", "SP", t)["value"] for t in ("Loose", "Standard", "Tight", "VeryTight")}
    assert sp == {"Loose": "1e-06", "Standard": "1e-07", "Tight": "1e-09", "VeryTight": "1e-11"}


def test_tier_lists_name_only_what_differs():
    lay = prompts.layout(_sel("OPT"))
    scf = next(m for m in lay.merged if m.id == "scf.tolerances")
    labels_ = [o.label for o in schema.merged_options(scf, 3, {}, None)]
    assert labels_[:4] == ["Loose (1e-5 Ry)", "Standard (1e-6 Ry)", "Tight (1e-8 Ry)", "Very tight (1e-10 Ry)"]
    assert len(set(labels_)) == len(labels_)


# --- UX-2 carries (i), (ii): asked only when it applies; resolution and records unchanged ---------------------------

def test_ask_when_gates_smearing_width_and_hybrid_cell_rows():
    lay = prompts.layout(_sel("OPT"))
    width = lay.ask_when["scf.smearing_width"]
    assert width({"field:scf.smearing": True}) and not width({"field:scf.smearing": False})
    for key in prompts.CELL_ROWS:
        gate = lay.ask_when[key]
        assert not gate({"field:method.functional": "HSE06"}) and gate({"field:method.functional": "PBE"})


def test_ask_when_leaves_resolution_alone():
    """The gated keys still resolve (so job.mace.json keeps them; a visible_when would drop them)."""
    sel = _sel("OPT")
    specs = schema.specs_for(sel)
    resolved, _ = schema.validate_with_origins(specs, {"method.functional": "HSE06"}, sel)
    assert "scf.smearing_width" in resolved and resolved["scf.smearing_width"].value is not None
    assert "qe.press_conv_thr" in resolved


def test_form_draws_the_gate_as_visible_when():
    sel = _sel("OPT")
    form = schema.to_form_json(schema.specs_for(sel), sel)
    f = next(x for x in form["fields"] if x["key"] == "scf.smearing_width")
    assert f["visible_when"]["op"] == "all"
    assert f["visible_when"]["parts"][-1] == {"op": "true", "ref": "field:scf.smearing"}


# --- REV-b 34 / U9: a merged question is listed once, by its label; a hybrid OPT says Atoms only -------------------

def test_banner_lists_a_merged_question_once():
    sel = _sel("OPT")
    specs = schema.specs_for(sel)
    lines = schema.banner_lines(specs, sel, label="QE", values={"method.functional": "HSE06"},
                                layout=prompts.layout(sel))
    text = "\n".join(lines)
    assert "Wavefunction cutoff hint" not in text and "SCF energy tolerance" not in text
    assert "    SCF tolerances: Standard (1e-6 Ry) · MACE" in lines
    assert "    What to optimize: Atoms only · %s" % prompts.HYBRID_ATOMS_ONLY in lines
    assert "Cell freedom" not in text and "Smearing width" not in text


def test_merged_line_names_mace_s_choice_for_a_non_hybrid():
    sel = _sel("OPT")
    what = next(m for m in prompts.layout(sel).merged if m.id == "opt.what")
    assert schema.merged_line(what, sel, {"method.functional": "PBE"}) == \
        "Default 2 - Cell and atoms · MACE (pw.x: no default)"


# --- U6: the toggles' default texts agree --------------------------------------------------------------------------

@pytest.mark.parametrize("key,bracket,text", [("qe.x_gamma_extrapolation", "[Y/n]", "pw.x uses Yes"),
                                               ("qe.scf_must_converge", "[Y/n]", "pw.x uses Yes"),
                                               ("qe.noinv", "[y/N]", "pw.x uses No"),
                                               ("qe.use_all_frac", "[y/N]", "pw.x uses No")])
def test_unset_toggles_read_the_same_on_both_surfaces(key, bracket, text):
    sel = _sel("SP")
    spec = _spec(sel, key)
    assert schema._prompt(spec, "QE", None).endswith(bracket + " ")
    assert labels.not_set_text(spec, "qe") == "Not set: " + text
    assert qdefaults.UNSET_TOGGLES[key] is (bracket == "[Y/n]")


# --- UX-4b carry (3) / U8: the display policies select their value in the form --------------------------------------

def test_display_policies_select_their_value():
    sel = _sel("SP", dim=2)
    form = schema.to_form_json(schema.specs_for(sel), sel)
    by = {f["key"]: f for f in form["fields"]}
    assert by["qe.assume_isolated"]["default"]["value"] == "2D"
    assert "Primitive" not in by["qe.cell"]["default"]["line"]
    sel3 = _sel("SP", dim=3)
    cell = next(f for f in schema.to_form_json(schema.specs_for(sel3), sel3)["fields"] if f["key"] == "qe.cell")
    assert cell["default"]["value"] == "primitive"


# --- REV-b 35, round 70 Q1: help without a doubled unit, with the pw.x key; the charge-density cutoff is Basic ------

def test_help_has_one_unit_and_the_pw_x_key():
    import argparse
    sel = _sel("OPT")
    p = argparse.ArgumentParser()
    schema.add_arguments(p, schema.specs_for(sel), selection=sel)
    text = " ".join(p.format_help().split())            # the line breaks fall where the texts before put them
    for doubled in ("(Ry) (Ry)", "(Ry; ", "(bohr) (bohr)", "(amu) (amu)", "(kbar; ", "(Å, total) (Å)"):
        assert doubled not in text, doubled
    assert "pw.x: ecutrho" in text and "pw.x: press_conv_thr" in text


def test_charge_density_cutoff_is_basic():
    lay = prompts.layout(_sel("SP"))
    assert lay.advanced["qe.ecutrho"] is False


# --- REV-b 15: a nonlocal vdW functional grays every dispersion correction, in the CLI list and the form ------------

def test_vdw_df_grays_every_dispersion_correction_on_both_surfaces():
    sel = _sel("SP")
    spec = _spec(sel, "method.dispersion")
    listed = schema._offered_choices(spec, {"method.functional": "vdW-DF"}, None, "qe")
    assert [c.value for c in listed if c.offered] == ["none"]
    lines = schema._list_lines(spec, listed, "QE")
    assert all(line.endswith("(not available: the functional has its own dispersion)") for line in lines[1:]), lines
    form = schema.to_form_json(schema.specs_for(sel), sel,
                               values={"method.functional": "vdW-DF", "method.dispersion": "none"})
    f = next(x for x in form["fields"] if x["key"] == "method.dispersion")
    assert [c["value"] for c in f["choices"] if c["offered"]] == ["none"]
    assert {c["short"] for c in f["choices"] if not c["offered"]} == {"the functional has its own dispersion"}
    hse = schema._offered_choices(spec, {"method.functional": "HSE06"}, None, "qe")
    assert [c.offered for c in hse if c.value in ("none", "D3BJ", "D3ZERO")] == [True, True, True]


# --- FIX-W20 ruling 1: a nonlocal vdW functional resolves the dispersion default to none; PBE and HSE06 keep D3(BJ) --

class _Answer:
    """What ``mace.gui.server._setup_form_route`` reads of its request handler: the answer."""

    out = None

    def _json(self, obj, status=200, timing=""):
        self.out = (status, obj)

    def _error(self, status, message):
        self.out = (status, {"error": message})


@pytest.mark.parametrize("functional,default,shown", [("vdW-DF", "none", "None"), ("rVV10", "none", "None"),
                                                       ("PBE", "D3BJ", "D3(BJ)"), (None, "D3BJ", "D3(BJ)")])
def test_dispersion_default_follows_a_nonlocal_functional(functional, default, shown):
    from mace.gui.server import _setup_form_route
    values = {} if functional is None else {"method.functional": functional}
    sel = _sel("SP")
    specs = schema.specs_for(sel)
    spec = _spec(sel, "method.dispersion")
    # the CLI: the resolved default and the prompt's bracket
    resolved, _ = schema.validate_with_origins(specs, values, sel)
    assert resolved["method.dispersion"].value == default
    current = {k: r.value for k, r in resolved.items()}
    listed = schema._offered_choices(spec, current, None, "qe")
    assert schema._prompt(spec, "QE", default, listed).endswith("[%s]: " % shown)
    # the Setup form (layout JSON): the same default, offered, so no line says the current value is not available
    handler = _Answer()
    _setup_form_route(handler, {"selection": {k: v for k, v in sel.as_mapping().items() if v is not None},
                                "values": values})
    status, form = handler.out
    assert status == 200, form
    f = next(x for x in form["fields"] if x["key"] == "method.dispersion")
    assert f["default"]["value"] == default and f["default"]["display"] == shown
    assert next(c for c in f["choices"] if c["value"] == default)["offered"] is True


def test_a_nonlocal_functional_writes_the_same_keys_with_either_dispersion():
    # the pw.x deck is unchanged by the new default: the writer drops D3(BJ) under vdW-DF
    keys_d3, notes_d3, _ = write._method_keys("vdW-DF", "D3BJ", None, None)
    keys_none, notes_none, _ = write._method_keys("vdW-DF", None, None, None)
    assert keys_d3 == keys_none and notes_none == [] and len(notes_d3) == 1


def test_explain_defaults_names_the_dispersion_default(tmp_path):
    from test_cli_code_qe import _ase, cells, child_env, mace, p1_cif, user_site
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    p1_cif(cells.diamond_primitive(), work / "diamond.cif")
    env = child_env(tmp_path, user_site(tmp_path))
    text = schema._text(_spec(_sel("OPT"), "method.dispersion"), "qe")
    for functional, shown in (("vdW-DF", "None"), ("PBE", "D3(BJ)")):
        proc = mace(env, "convert", "--code", "qe", "--explain-defaults", "--method-functional", functional,
                    "diamond.cif", cwd=work)
        assert proc.returncode == 0, proc.stderr[-2000:]
        line = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith(text + ":")]
        # "<label>: <n> - <value> (<origin>; <note>)"
        assert line and line[0].split(" (")[0].endswith(" " + shown), (functional, line)
