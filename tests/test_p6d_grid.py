"""D58-G1 (P6-D2, W13): the HSEsol-3c grid is written as the user chose it, finer or coarser, with a
warning when it is coarser than XLGRID (CLI and GUI Setup); with no grid chosen it stays XLGRID.

Marcus, 2026-11-01: "HSEsol-3c grid: honor any grid the user picks, warn if coarser than XLGRID".

The grid order and the meaning of "no grid keyword" come from the CRYSTAL23 manual (PDF pages, equal to
the printed ones):
  * DFT integration grid, pp. 144-146: OLDGRID "a pruned (55,434) grid", LGRID "a smaller grid than
    default ... a pruned (75,434) grid", "[XLGRID] Extra large grid (default)" (the default grid is "a
    pruned (75,974) grid", p. 144), XXLGRID "a pruned (99,1454) grid", XXXLGRID "a pruned (150,1454)
    grid", HUGEGRID "a pruned (300,1454) grid".
  * HSESOL-3C, section 5.4.3, pp. 163-164: the keyword sets D3 and gCP and the sol-def2-mSVP basis and
    names no grid; its alpha-quartz example deck has no grid keyword. With no grid keyword CRYSTAL uses its
    default grid: "The default choice for DFT grid, when a DFT Hamiltonian is used, corresponds to XLGRID
    (page 145)" (p. 213). Only meta-GGAs get a larger default (p. 477), and HSEsol is not one. So DEFAULT
    (no grid keyword) is XLGRID for HSEsol-3c and does not warn.
"""
import json
import sys
from pathlib import Path

import pytest

import listed_p6d2 as A

REPO = Path(__file__).resolve().parent.parent
from mace.codes.crystal.d12 import d12_constants as C  # noqa: E402

#: the manual's grids from the coarsest to the finest (pp. 144-146, the radial and angular points above)
MANUAL_ORDER = ["OLDGRID", "LGRID", "XLGRID", "XXLGRID", "XXXLGRID", "HUGEGRID"]
WARN_LGRID = ("HSEsol-3c's default grid is XLGRID; LGRID is coarser, which may change energies and "
              "geometries. MACE writes the grid you chose.")


# ------------------------------------------------------------------ 1. the writer
@pytest.mark.parametrize("grid, expect", [
    (None, ["XLGRID"]),          # no grid chosen: XLGRID, as before
    ("XLGRID", ["XLGRID"]),
    ("XXLGRID", ["XXLGRID"]),    # finer: written (before: XLGRID)
    ("LGRID", ["LGRID"]),        # coarser: written (before: XLGRID)
    ("OLDGRID", ["OLDGRID"]),
    ("DEFAULT", []),             # no grid keyword: CRYSTAL's default grid, XLGRID (manual p. 145, p. 213)
])
def test_writer_writes_the_hsesol3c_grid_as_chosen(grid, expect):
    block = A.writer_dft("HSESOL3C", grid)
    assert block == ["DFT", "SPIN", "HSESOL3C", *expect, "ENDDFT"]


def test_writer_without_a_grid_is_todays_block():
    # the hBN suite deck, written by 1.1.6 (examples/suite/3-slab-2d/hBN/OPT/hBN_opt.d12)
    assert A.writer_dft("HSESOL3C") == ["DFT", "SPIN", "HSESOL3C", "XLGRID", "ENDDFT"]


@pytest.mark.parametrize("functional", ["PBEH3C", "HSE3C", "B973C", "PBESOL03C"])
def test_other_3c_methods_are_unchanged(functional):
    assert A.writer_dft(functional) == ["DFT", "SPIN", functional, "ENDDFT"]
    assert A.writer_dft(functional, "LGRID") == ["DFT", "SPIN", functional, "LGRID", "ENDDFT"]
    assert A.writer_dft(functional, "DEFAULT") == ["DFT", "SPIN", functional, "ENDDFT"]


# ------------------------------------------------------------------ 2. the warning
def test_grid_order_is_the_manuals():
    assert list(C.GRID_ORDER) == MANUAL_ORDER


@pytest.mark.parametrize("grid", ["OLDGRID", "LGRID", "lgrid"])
def test_coarser_grids_warn(grid):
    assert A.warning("HSESOL3C", grid) == WARN_LGRID.replace("LGRID is", f"{grid.upper()} is")


@pytest.mark.parametrize("grid", ["XLGRID", "XXLGRID", "XXXLGRID", "HUGEGRID", "DEFAULT", None, ""])
def test_xlgrid_finer_and_default_do_not_warn(grid):
    assert A.warning("HSESOL3C", grid) is None


@pytest.mark.parametrize("functional", ["HSE3C", "PBESOL03C", "PBEH3C", "B973C", "HSE06", "SCAN", "PBE0", None])
def test_other_functionals_never_warn(functional):
    assert all(A.warning(functional, g) is None for g in MANUAL_ORDER + ["DEFAULT"])


# ------------------------------------------------------------------ 3. the TUI (cif2d12's grid menu)
def test_tui_enter_is_xlgrid():
    assert A.tui_grid("") == {"grid": "XLGRID", "asked": True, "warned": False}


@pytest.mark.parametrize("reply, grid, warned", [
    ("3", "LGRID", True), ("1", "OLDGRID", True), ("5", "XXLGRID", False), ("2", "DEFAULT", False)])
def test_tui_choice_is_kept(reply, grid, warned):
    assert A.tui_grid(reply) == {"grid": grid, "asked": True, "warned": warned}


@pytest.mark.parametrize("functional", ["HSE3C", "PBESOL03C", "PBEH3C", "B973C"])
def test_tui_other_3c_methods_ask_no_grid(functional):
    assert A.tui_grid("3", functional) == {"grid": None, "asked": False, "warned": False}


# ------------------------------------------------------------------ 4. opt2d12 (hBN: an HSEsol-3c parent)
def test_opt2d12_follow_up_keeps_xlgrid():
    assert A.opt2d12_grid("follow-up") == {"grid": ["XLGRID"], "warned": False}


@pytest.mark.parametrize("grid, warned", [("LGRID", True), ("XXLGRID", False)])
def test_opt2d12_config_grid_is_written(grid, warned):
    assert A.opt2d12_grid("config", config={"calculation_type": "SP", "dft_grid": grid}) == \
        {"grid": [grid], "warned": warned}


def test_opt2d12_switch_to_hsesol3c_keeps_xlgrid_without_a_choice():
    deck, log = A.opt2d12_deck("switch", "diamond", {"calculation_type": "SP",
                                                    "method_modifications": {"new_functional": "HSESOL3C"}})
    assert deck is not None, log[-2000:]
    assert A.grid_lines(deck.splitlines()) == ["XLGRID"]
    assert "DFT grid: XLGRID (HSEsol-3c's default)" in log
    assert "required for HSESOL3C" not in log


@pytest.mark.parametrize("grid, warned", [("LGRID", True), ("XXLGRID", False)])
def test_opt2d12_switch_to_hsesol3c_honors_the_configs_grid(grid, warned):
    assert A.opt2d12_grid("switch", "diamond", {"calculation_type": "SP", "dft_grid": grid,
                                                "method_modifications": {"new_functional": "HSESOL3C"}}) == \
        {"grid": [grid], "warned": warned}


def test_opt2d12_enter_through_keeps_xlgrid(tmp_path):
    import listed_p6d
    name = A.suite_parent("hBN", tmp_path)
    lines, log = listed_p6d.opt2d12_deck(tmp_path, name, {"exact settings": "n"})
    assert lines is not None, log[-2000:]
    assert lines[lines.index("DFT"):lines.index("ENDDFT") + 1] == ["DFT", "SPIN", "HSESOL3C", "XLGRID", "ENDDFT"]


# ------------------------------------------------------------------ 6. the planner's grid (workflow engine)
def test_planner_step_without_a_grid_keeps_xlgrid():
    assert A.planner_grid("") == {"grid": ["XLGRID"], "warned": False}


@pytest.mark.parametrize("grid, warned", [("LGRID", True), ("XXLGRID", False)])
def test_planner_step_grid_is_written(grid, warned):
    assert A.planner_grid(grid) == {"grid": [grid], "warned": warned}


def test_planner_switch_to_hsesol3c_with_a_grid():
    step = {"method_modifications": {"new_functional": "HSESOL3C"}}
    assert A.planner_grid("LGRID", "diamond", step) == {"grid": ["LGRID"], "warned": True}


# ------------------------------------------------------------------ 5. GUI Setup (cif2d12)
def _gui():
    pytest.importorskip("numpy")
    pytest.importorskip("ase")
    sys.path.insert(0, str(REPO / "tests" / "gui"))
    import guiharness as H
    from mace.gui import setup as S
    return H, S


def _setup(S, work, src, answers):
    req = S.Request({"answers": answers, "patches": {}, "preview": True, "json_text": None})
    store = {}
    return S.run_setup(req, "cif2d12", "OPT", work, src, "structures/MgO.cif", S.source_key("cif2d12", src),
                       lambda k: store.get(json.dumps(k, default=str)),
                       lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v), None,
                       schema_info=S.schema())


def _row(r, fid):
    return next((x for x in r["form"] if x["id"] == fid), None)


def test_gui_setup_hsesol3c_grid_row(tmp_path):
    H, S = _gui()
    src = H.EXAMPLES / "structures" / "MgO.cif"
    r = _setup(S, tmp_path / "w1", src, {"functional": "HSESOL3C"})
    row = _row(r, "dft_grid")
    assert row is not None and row["value"] == "XLGRID" and not row.get("note"), row
    assert A.grid_lines(r["deck"].splitlines()) == ["XLGRID"]

    answers = {"functional": "HSESOL3C", "dft_grid": "LGRID"}
    r = _setup(S, tmp_path / "w2", src, answers)
    row = _row(r, "dft_grid")
    assert row["value"] == "LGRID" and row["note"] == WARN_LGRID, row
    assert A.grid_lines(r["deck"].splitlines()) == ["LGRID"]
    # the CLI asked with the same answers (the answer-driver route) writes the same deck
    st = S.stage("cif2d12", "OPT", tmp_path / "w3", src, "structures/MgO.cif", None, None)
    asked = S.ask(st, tmp_path / "w3", S.answer_rules("cif2d12", answers), "p6d2")
    assert asked["error"] is None, asked["error"]
    assert asked["deck"] == r["deck"]
    assert f"Warning: {A.WARNING_START}" in asked["log"]


@pytest.mark.parametrize("functional", ["HSE3C", "PBESOL03C"])
def test_gui_setup_other_3c_methods_have_no_grid_row(tmp_path, functional):
    H, S = _gui()
    src = H.EXAMPLES / "structures" / "MgO.cif"
    r = _setup(S, tmp_path / "w", src, {"functional": functional})
    assert _row(r, "dft_grid") is None


# ------------------------------------------------------------------ 7. opt2d12's interactive route (REV-W13 finding 1)
def test_interactive_switch_to_hsesol3c_asks_with_xlgrid_as_the_default():
    # a B3LYP-D3 parent with LGRID switched to HSEsol-3c: asked, and Enter is XLGRID, not the parent's LGRID
    assert A.interactive_grid("", "LGRID") == {"grid": "XLGRID", "asked": True, "warned": False}


def test_interactive_coarser_choice_is_written_with_the_warning():
    assert A.interactive_grid("3", "LGRID") == {"grid": "LGRID", "asked": True, "warned": True}
    assert A.interactive_grid("1", "XLGRID") == {"grid": "OLDGRID", "asked": True, "warned": True}


def test_interactive_hsesol3c_parent_keeps_its_own_grid():
    # the follow-up law: an HSEsol-3c parent's grid is the default
    assert A.interactive_grid("", "XXLGRID", "HSESOL3C") == {"grid": "XXLGRID", "asked": True, "warned": False}
    assert A.interactive_grid("", "LGRID", "HSESOL3C") == {"grid": "LGRID", "asked": True, "warned": True}


@pytest.mark.parametrize("functional", ["HSE3C", "PBEH3C"])
def test_interactive_other_3c_methods_keep_the_parents_grid_unasked(functional):
    assert A.interactive_grid("3", "XXLGRID", "B3LYP-D3", functional) == \
        {"grid": "XXLGRID", "asked": False, "warned": False}


def test_interactive_warning_text(capsys):
    A._crystal_d12()
    import builtins
    from mace.codes.crystal.d12 import menu_nav
    from mace.codes.crystal.d12 import d12_interactive
    real, real_nav = builtins.input, menu_nav._REAL_INPUT
    builtins.input = menu_nav._REAL_INPUT = lambda prompt="": "3"
    try:
        d12_interactive.configure_dft_grid_with_defaults("HSESOL3C", "XLGRID", parent_functional="PBE0")
    finally:
        builtins.input, menu_nav._REAL_INPUT = real, real_nav
    assert f"Warning: {WARN_LGRID}" in capsys.readouterr().out


@pytest.mark.parametrize("reply, parent_grid, expect", [
    ("", None, {"grid": ["XLGRID"], "asked": True, "warned": False}),
    ("3", None, {"grid": ["LGRID"], "asked": True, "warned": True}),
    ("", "LGRID", {"grid": ["XLGRID"], "asked": True, "warned": False}),   # W13 wrote the parent's LGRID unasked
])
def test_opt2d12_interactive_switch_to_hsesol3c(reply, parent_grid, expect):
    assert A.opt2d12_interactive(reply, "diamond", parent_grid) == expect


# ------------------------------------------------------------------ 8. GUI Setup in opt2d12 mode
def _setup_opt2d12(S, work, out, answers):
    req = S.Request({"answers": answers, "patches": {}, "preview": True, "json_text": None})
    store = {}
    return S.run_setup(req, "opt2d12", "SP", work, out, f"outputs/{out.name}", S.source_key("opt2d12", out),
                       lambda k: store.get(json.dumps(k, default=str)),
                       lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v), None,
                       schema_info=S.schema())


def _si_parent(H, where, grid=None):
    """examples/gui/outputs/Si_sp (PBE0, no grid keyword) in ``where``, with ``grid`` after PBE0 when given."""
    where.mkdir(parents=True)
    src = H.EXAMPLES / "outputs"
    (where / "Si_sp.out").write_bytes((src / "Si_sp.out").read_bytes())
    lines = (src / "Si_sp.d12").read_text().splitlines()
    if grid:
        lines.insert(lines.index("PBE0") + 1, grid)
    (where / "Si_sp.d12").write_text("\n".join(lines) + "\n")
    return where / "Si_sp.out"


@pytest.mark.parametrize("parent_grid", [None, "LGRID"])
def test_gui_setup_opt2d12_switch_to_hsesol3c_has_a_grid_row(tmp_path, parent_grid):
    H, S = _gui()
    out = _si_parent(H, tmp_path / "p", parent_grid)
    r = _setup_opt2d12(S, tmp_path / "w1", out, {"functional": "HSESOL3C"})
    row = _row(r, "dft_grid")
    assert row is not None and row["value"] == "XLGRID" and not row.get("note"), row
    assert A.grid_lines(r["deck"].splitlines()) == ["XLGRID"]

    r = _setup_opt2d12(S, tmp_path / "w2", out, {"functional": "HSESOL3C", "dft_grid": "LGRID"})
    row = _row(r, "dft_grid")
    assert row["value"] == "LGRID" and row["note"] == WARN_LGRID, row
    assert A.grid_lines(r["deck"].splitlines()) == ["LGRID"]


# ------------------------------------------------------------------ 9. the GUI workflow builder (drives Setup)
def test_builder_step_switched_to_hsesol3c_with_lgrid(tmp_path):
    _gui()
    sys.path.insert(0, str(REPO / "tests" / "gui"))
    import submit_util as SU
    from test_workflow_builder_api import CIF, _cifs, _draft, _preview, _task
    if not CIF.exists():
        pytest.skip("test/ data corpus not present")
    srv = SU.Served(tmp_path / "srv", MACE_SITE_CONFIG="none")
    try:
        _cifs(srv, "g1")
        steps = {"SP_2": {"method": {"functional": "HSESOL3C", "dispersion": False},
                          "answers": {"dft_grid": "LGRID"}}}
        draft = _draft("g1", template=None, sequence=["OPT", "SP"], steps=steps)
        # the step form sends the method with the step's answers, as the page does
        answers = {"functional": "HSESOL3C", "dft_grid": "LGRID"}
        st, form = _task(srv, "workflow/step-form", {"draft": draft, "step": "SP_2", "answers": answers})
        assert st == 200, form
        row = _row(form, "dft_grid")
        assert row is not None and row["value"] == "LGRID" and row.get("note") == WARN_LGRID, row
        st, prev = _preview(srv, draft)
        assert st == 200 and prev["code"] == 0, (prev.get("refused"), (prev.get("cli_log") or "")[-1500:])
        ov = json.loads(prev["spec"]["text"])["steps"]["SP_2"]["overrides"]
        assert ov["grid_modifications"] == {"new_grid": "LGRID"}, ov
    finally:
        srv.stop()


# ------------------------------------------------------------------ 10. the CLI planner warns at plan time (nit 15)
def _plan_grid(reply, functional, capsys):
    import builtins
    from mace.workflow.planner import WorkflowPlanner
    import tempfile
    with tempfile.TemporaryDirectory(prefix="p6d2-plan-") as tmp:
        planner = WorkflowPlanner(work_dir=Path(tmp) / "plan")
        real, builtins.input = builtins.input, (lambda prompt="": reply)
        try:
            mods = planner._get_grid_modifications(functional)
        finally:
            builtins.input = real
    out = capsys.readouterr()
    return mods, f"Warning: {WARN_LGRID}" in out.out + out.err


def test_planner_warns_for_a_coarse_hsesol3c_grid_when_planned(capsys):
    sys.path.insert(0, str(REPO))
    assert _plan_grid("4", "HSESOL3C", capsys) == ({"new_grid": "LGRID"}, True)
    assert _plan_grid("3", "HSESOL3C", capsys) == ({"new_grid": "XXLGRID"}, False)
    assert _plan_grid("1", "HSESOL3C", capsys) == ({}, False)
    assert _plan_grid("4", "PBE0", capsys) == ({"new_grid": "LGRID"}, False)
    assert _plan_grid("4", None, capsys) == ({"new_grid": "LGRID"}, False)


# ------------------------------------------------------------------ 10. opt2d12 on several files (shared mode)
@pytest.mark.parametrize("reply, parent_grid, parent_functional, switch, expect", [
    # a switch to HSEsol-3c: XLGRID, named as the current grid (the config route's rule; 1.1.6 wrote XLGRID)
    ("n", "LGRID", "PBE0", True, {"grid": ["XLGRID"], "current": "XLGRID", "warned": False}),
    # an HSEsol-3c parent's coarser grid kept by "no": written, with the warning (W14 wrote XLGRID silently)
    ("n", "LGRID", None, False, {"grid": ["LGRID"], "current": "LGRID", "warned": True}),
    # an HSEsol-3c parent's finer grid kept: written (W14 wrote XLGRID)
    ("n", "XXLGRID", None, False, {"grid": ["XXLGRID"], "current": "XXLGRID", "warned": False}),
    # a coarser grid chosen (menu 3, LGRID): written as chosen, with the warning (W14 printed the warning,
    # "MACE writes the grid you chose", and wrote XLGRID)
    ("y,3", None, None, False, {"grid": ["LGRID"], "current": "XLGRID", "warned": True}),
])
def test_opt2d12_shared_mode_hsesol3c_grid(reply, parent_grid, parent_functional, switch, expect):
    """REV-W14 finding 2: a real two-file `mace opt2d12` batch in shared mode (hBN's suite OPT run twice)."""
    assert A.opt2d12_shared(reply, "hBN", parent_grid, switch, parent_functional) == expect


def _shared_options(parent_functional, parent_grid, new_functional, grid_reply="n", capsys=None):
    """get_calculation_options_from_current in shared mode (opt2d12 on several files): "Change method/
    functional?" y and ``new_functional`` (or n when it is None), "Change DFT grid?" ``grid_reply``, every
    other question at its default. (dft_grid, whether the coarser-grid warning was printed)."""
    import builtins
    from mace.codes.crystal.d12 import menu_nav
    from mace.codes.crystal.d12 import d12_interactive as I
    real = I.yes_no_prompt, I.configure_method, builtins.input, menu_nav._REAL_INPUT

    def fake_yes_no(q, default="no"):
        if q.strip().startswith("Change method/functional"):
            return new_functional is not None
        if q.strip().startswith("Change DFT grid"):
            return grid_reply == "y"
        return default.lower().startswith("y")

    def fake_method(options):
        options = dict(options, functional=new_functional, method_type="DFT")
        return options

    I.yes_no_prompt, I.configure_method = fake_yes_no, fake_method
    builtins.input = menu_nav._REAL_INPUT = lambda prompt="": ""
    cur = {"calculation_type": "SP", "functional": parent_functional, "method_type": "DFT",
           "dft_grid": parent_grid, "basis_set": "SOLDEF2MSVP", "basis_set_type": "INTERNAL",
           "dimensionality": "CRYSTAL", "spin_polarized": True,
           "tolerances": {"TOLINTEG": "7 7 7 7 14", "TOLDEE": 7}, "k_points": "8 8 8"}
    try:
        opts = I.get_calculation_options_from_current(cur, shared_mode=True, calc_type="SP")
    finally:
        I.yes_no_prompt, I.configure_method, builtins.input, menu_nav._REAL_INPUT = real
    return opts.get("dft_grid"), "Warning: HSEsol-3c's default grid is XLGRID" in capsys.readouterr().out


def test_shared_options_switch_and_kept_grids(capsys):
    assert _shared_options("B3LYP", "LGRID", "HSESOL3C", capsys=capsys) == ("XLGRID", False)
    assert _shared_options("HSESOL3C", "LGRID", None, capsys=capsys) == ("LGRID", True)
    assert _shared_options("HSESOL3C", "XXLGRID", None, capsys=capsys) == ("XXLGRID", False)
    # another 3c method is unchanged: no grid set on the switch (opt2d12 drops a 3c method's grid, which
    # sets its own), no warning
    assert _shared_options("B3LYP", "LGRID", "HSE3C", capsys=capsys) == ("LGRID", False)
