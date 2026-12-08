"""FIX-P456k k2: a chain's frequency deck and its option on every route (R456-A-1, question 17 a), the GUESSP
restart of such a deck (F456-192), and the converter's other symmetry lines.

A chain's FREQ and QHA decks are written in rod group 1 with every atom by default (CRYSTAL23 gave wrong modes in
rod groups 21 and 30, both with a screw axis along the chain: ``tests/data/lowdim_groups/freq_chains/README.md``);
``freq_rod_group: KEEP`` (``--freq-rod-group keep``, Setup's row "Symmetry of the frequency deck") keeps the group.
Every route case runs ``mace_cli`` or the real tool (Setup's ``run_setup``, the MCP server). The parent is
PB-SYM-c2's CRYSTAL23 run of polyacetylene in rod group 14 (``tests/data/lowdim_groups/parents/
c2_polyacetylene14_opt``: its output's ``POLYMER GROUP N. 14 : P 1 2/M 1`` and ``ATOMS IN THE ASYMMETRIC UNIT 2 -
ATOMS IN THE UNIT CELL: 4``); the rod groups' symbols are CRYSTAL23 manual Appendix A.3's.
"""
import json
import shutil
from pathlib import Path

import pytest

from helpers import REPO_ROOT, run_mace
from test_lowdim_followups import PARENTS, env, follow_up

PA14 = "c2_polyacetylene14_opt"
CHAINS = REPO_ROOT / "tests" / "data" / "lowdim_groups" / "chains"
SUITE = REPO_ROOT / "examples" / "suite"
CONFIG = REPO_ROOT / "mace" / "codes" / "crystal" / "d12" / "example_configs" / "3c_composite.json"
#: the default line (NewCifToD12.ROD_FREQ_GROUP1 for this parent: 2 unique atoms, 4 in the cell)
GROUP1 = ("Frequencies: written in rod group 1 with every atom (rod group 14's 2 unique atoms expanded by its "
          "operations to 4): CRYSTAL23's frequency calculation in a rod group was found to give wrong modes "
          "(tests/data/lowdim_groups/freq_chains); `freq_rod_group: KEEP` keeps the group")
#: the line of the kept group: rod group 14 (P 1 2/m 1) has no screw axis along x
KEPT14 = ("Frequencies: written in rod group 14 (P 1 2/m 1), as `freq_rod_group: KEEP` asks: of the rod groups "
          "without a screw axis only rod group 14 was compared with rod group 1 (within 0.13 cm-1, "
          "tests/data/lowdim_groups/freq_chains); MACE checks the output's zero modes as for every chain")


def _one(text):
    return " ".join(text.split())


def _config(tmp_path, **values):
    path = tmp_path / ("cfg_%d.json" % len(list(tmp_path.glob("cfg_*.json"))))
    path.write_text(json.dumps(values))
    return path


# ================================================================================================================
# R456-A-1: mace opt2d12 (flag, config key), the default unchanged
# ================================================================================================================

@pytest.mark.parametrize("calc", ["FREQ", "QHA"])
def test_the_default_frequency_deck_is_rod_group_1_and_its_line_names_the_option(tmp_path, calc):
    proc, out, lines = follow_up(tmp_path, PA14, calc=calc)
    assert proc.returncode == 0 and lines, out
    assert lines[1:3] == ["POLYMER", "1"] and lines[4] == "4"
    assert GROUP1 in _one(out)


@pytest.mark.parametrize("calc", ["FREQ", "QHA"])
def test_the_flag_keeps_the_parent_s_rod_group(tmp_path, calc):
    """The parent's group and its two records (the output's asymmetric unit, quoted in the module docstring),
    as an SP follow-up of the same parent writes them (test_lowdim_followups)."""
    proc, out, lines = follow_up(tmp_path, PA14, calc=calc, extra=("--freq-rod-group", "keep"))
    assert proc.returncode == 0 and lines, out
    assert lines[1:3] == ["POLYMER", "14"] and lines[4] == "2"
    assert (lines[5].split()[0], lines[6].split()[0]) == ("6", "1")
    assert KEPT14 in _one(out) and "rod group 1 with every atom" not in out
    sp = follow_up(tmp_path / "sp", PA14, calc="SP")[2]
    assert lines[1:7] == sp[1:7]


def test_the_config_key_keeps_it_and_none_is_the_default(tmp_path):
    for value, group, n in (("KEEP", "14", "2"), ("keep", "14", "2"), ("NONE", "1", "4")):
        cfg = _config(tmp_path, calculation_type="FREQ", freq_rod_group=value)
        proc, out, lines = follow_up(tmp_path / value, PA14, calc="FREQ", extra=("--config-file", str(cfg), "--yes"))
        assert proc.returncode == 0 and lines, out
        assert (lines[2], lines[4]) == (group, n), value
    # the flag wins over the config
    cfg = _config(tmp_path, calculation_type="FREQ", freq_rod_group="KEEP")
    proc, out, lines = follow_up(tmp_path / "flag", PA14, calc="FREQ",
                                 extra=("--config-file", str(cfg), "--yes", "--freq-rod-group", "none"))
    assert proc.returncode == 0 and (lines[2], lines[4]) == ("1", "4"), out


def test_a_value_that_is_not_a_choice_is_refused(tmp_path):
    cfg = _config(tmp_path, calculation_type="FREQ", freq_rod_group="maybe")
    proc, out, lines = follow_up(tmp_path, PA14, calc="FREQ", extra=("--config-file", str(cfg), "--yes"))
    assert lines is None, lines
    assert "freq_rod_group must be one of NONE, KEEP (got 'maybe')" in _one(out)
    proc = run_mace("opt2d12", "--out-file", "x.out", "--freq-rod-group", "maybe", cwd=tmp_path, env=env(tmp_path))
    assert proc.returncode == 2 and "invalid choice: 'maybe'" in proc.stderr


def test_an_sp_or_a_molecule_is_not_touched_by_the_option(tmp_path):
    for calc in ("SP", "OPT"):
        plain = follow_up(tmp_path / ("p" + calc), PA14, calc=calc)[2]
        kept = follow_up(tmp_path / ("k" + calc), PA14, calc=calc, extra=("--freq-rod-group", "keep"))[2]
        assert plain == kept
    proc, out, lines = follow_up(tmp_path / "m", "ru_methane44", calc="FREQ", extra=("--freq-rod-group", "keep"))
    assert proc.returncode == 0 and lines[1:4] == ["MOLECULE", "44", "2"], out


# ================================================================================================================
# R456-A-1: the line by what was measured (a screw axis along the chain: rod groups 21 and 30 measured wrong)
# ================================================================================================================

@pytest.mark.parametrize("number, symbol, screw", [
    (30, "P 21/m 2/m 2/a", True), (21, "P 21 a m", True), (4, "P 21 1 1", True), (56, "P 31", True),
    (99, "P 63/m 2/m 2/a", True), (14, "P 1 2/m 1", False), (51, "P 4/m 2/m 2/m", False), (36, "P -4", False),
    (9, "P 1 a 1", False)])
def test_the_kept_line_says_what_was_measured_for_the_group(number, symbol, screw):
    """Manual Appendix A.3's symbols: the first part after P is the chain's axis (x); n_m (21, 31, 63) is a
    screw axis. freq_chains/README.md: rod groups 30 and 21 wrong, 14 within 0.13 cm-1."""
    from mace.codes.crystal.d12 import NewCifToD12 as c
    line = c.rod_freq_kept(number)
    assert line.startswith("Frequencies: written in rod group %d (%s), as `freq_rod_group: KEEP` asks: "
                           % (number, symbol))
    assert (c.ROD_FREQ_KEPT_SCREW in line) is screw and (c.ROD_FREQ_KEPT_PLAIN in line) is (not screw)
    assert line.startswith(c.ROD_LINE_STARTS[-1])


# ================================================================================================================
# R456-A-1: mace convert (flag, options-file key)
# ================================================================================================================

def _convert(tmp_path, *flags, **changes):
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    folder = tmp_path / "work"
    folder.mkdir(parents=True)
    shutil.copy(CHAINS / "polyacetylene_on_axis.cif", folder)
    data = json.loads(CONFIG.read_text())
    data["configuration"].update(dimensionality="POLYMER", calculation_type="FREQ", **changes)
    (folder / "options.json").write_text(json.dumps(data))
    proc = run_mace("convert", "--batch", "--options-file", "options.json", *flags, cwd=folder, env=env(tmp_path),
                    stdin=None)
    decks = sorted(folder.glob("*.d12"))
    return proc, _one(proc.stdout + proc.stderr), (decks[0].read_text().splitlines() if decks else None)


@pytest.mark.parametrize("how", ["flag", "key"])
def test_the_converter_keeps_a_named_or_found_rod_group(tmp_path, how):
    """The chain named in rod group 14 (A's case: the tip wrote 1/4, 1.1.6 14/2 records... of 4 cell atoms)."""
    flags, keys = ((("--freq-rod-group", "keep"), {}) if how == "flag" else ((), {"freq_rod_group": "KEEP"}))
    proc, out, lines = _convert(tmp_path / "named", *flags, rod_group=14, **keys)
    assert proc.returncode == 0 and lines, out
    assert lines[1:3] == ["POLYMER", "14"] and lines[4] == "2", lines[:8]
    assert "Frequencies: written in rod group 14 (P 1 2/m 1), as `freq_rod_group: KEEP` asks" in out
    proc, out, lines = _convert(tmp_path / "found", *flags, low_dim_symmetry="AUTO", **keys)
    assert proc.returncode == 0 and lines[1:3] == ["POLYMER", "14"] and lines[4] == "2", out


def test_the_converter_default_is_rod_group_1(tmp_path):
    proc, out, lines = _convert(tmp_path / "named", rod_group=14)
    assert proc.returncode == 0 and lines[1:3] == ["POLYMER", "1"] and lines[4] == "4", out
    assert "`freq_rod_group: KEEP` keeps the group" in out
    proc, out, lines = _convert(tmp_path / "bad", rod_group=14, freq_rod_group="always")
    assert lines is None and "freq_rod_group must be one of NONE, KEEP (got 'always')" in out


def test_the_interactive_question_is_asked_for_a_chain_in_a_rod_group_only(monkeypatch, capsys):
    import io
    from mace.codes.crystal.d12 import d12_interactive as di
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    assert di.ask_freq_rod_group() == {"freq_rod_group": "NONE"}
    assert "Symmetry of the frequency deck (default: 1): " in capsys.readouterr().out
    monkeypatch.setattr("sys.stdin", io.StringIO("2\n"))
    assert di.ask_freq_rod_group() == {"freq_rod_group": "KEEP"}


# ================================================================================================================
# R456-A-1: mace next (a CRYSTAL run: handed to opt2d12; a QE run: the cross-code deck), the workflow, Setup, MCP
# ================================================================================================================

def test_mace_next_hands_the_flag_to_opt2d12(tmp_path):
    folder = tmp_path / "work"
    folder.mkdir()
    shutil.copy(PARENTS / f"{PA14}.out.txt", folder / f"{PA14}.out")
    shutil.copy(PARENTS / f"{PA14}.deck", folder / f"{PA14}.d12")
    r = run_mace("next", f"{PA14}.out", "--calc-type", "FREQ", "--batch", "--freq-rod-group", "keep",
                 cwd=folder, env=env(tmp_path), stdin=None)
    assert r.returncode == 0, r.stdout + r.stderr
    (deck,) = [p for p in folder.glob("*.d12") if p.name != f"{PA14}.d12"]
    assert deck.read_text().splitlines()[1:3] == ["POLYMER", "14"]
    assert KEPT14 in _one(r.stdout + r.stderr)


def test_mace_next_after_qe_keeps_the_found_rod_group(tmp_path):
    """The suite's QE polyacetylene OPT (k1's case: --low-dim-symmetry auto finds rod group 14, 2 of 4 atoms)."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    from test_fix_p456k_routes import _block, _env, _suite_qe
    pwo = _suite_qe(tmp_path, "4-polymer-1d/polyacetylene/OPT-atoms-only", "polyacetylene_dft_qe_opt_HSE06-D3_pdnc04")
    for i, (flags, group, n) in enumerate(((("--low-dim-symmetry", "auto"), "1", "4"),
                                           (("--low-dim-symmetry", "auto", "--freq-rod-group", "keep"), "14", "2"))):
        r = run_mace("next", "--code", "crystal", "--calc-type", "FREQ", "--freq-geometry", "direct", "--batch", "--output-dir",
                     str(tmp_path / ("o%d" % i)), *flags, str(pwo), cwd=tmp_path, env=_env(tmp_path), timeout=600)
        assert r.returncode == 0, r.stderr
        (deck,) = sorted((tmp_path / ("o%d" % i)).glob("*.d12"))
        lines = _block(deck)
        assert (lines[0], lines[1], lines[3]) == ("POLYMER", group, n), flags
    (tmp_path / "keep.json").write_text(json.dumps({"low_dim_symmetry": "AUTO", "freq_rod_group": "KEEP"}))
    r = run_mace("next", "--code", "crystal", "--calc-type", "FREQ", "--freq-geometry", "direct", "--batch", "--output-dir", str(tmp_path / "o3"),
                 "--options-file", str(tmp_path / "keep.json"), str(pwo), cwd=tmp_path, env=_env(tmp_path),
                 timeout=600)
    assert r.returncode == 0, r.stderr
    assert _block(next((tmp_path / "o3").glob("*.d12")))[1] == "14"


def test_a_workflow_settings_file_keeps_the_group_through_opt2d12(tmp_path):
    """A workflow's FREQ step after CRYSTAL reads its settings file as opt2d12's --config-file (spec.py
    apply_spec: expert_config_file; the engine passes it as --config-file), so the key reaches the deck as on
    the command line: the same config file through mace opt2d12 --config-file."""
    from mace.workflow import spec as S
    from test_fix_p456k_routes import SMOKE
    cfg = _config(tmp_path, calculation_type="FREQ", freq_rod_group="KEEP")
    (tmp_path / "in").mkdir()
    shutil.copyfile(SMOKE / "water.cif", tmp_path / "in" / "water.cif")
    spec = S.validate_spec({"version": 1, "inputs": {"type": "cif", "files": ["in/water.cif"]},
                            "sequence": ["OPT", "FREQ"], "steps": {"FREQ_2": {"settings_file": cfg.name}}}, tmp_path)
    plan = {"step_configurations": {"OPT_1": {}, "FREQ_2": {}}}
    S.apply_spec(plan, spec)
    expert = plan["step_configurations"]["FREQ_2"]["expert_config_file"]
    assert json.loads(open(expert).read())["freq_rod_group"] == "KEEP"
    proc, out, lines = follow_up(tmp_path / "run", PA14, calc="FREQ", extra=("--config-file", expert, "--yes"))
    assert proc.returncode == 0 and lines[1:3] == ["POLYMER", "14"], out


def _workflow_step(tmp_path, target, overrides):
    """The deck a workflow writes for its FREQ or QHA step after PA14's run: the plan from the spec (validate_spec,
    apply_spec, as mace workflow --spec builds it) and the step from the engine (generate_numbered_calculation,
    which runs mace opt2d12 with the step's config file)."""
    from mace.workflow import spec as S
    from mace.workflow.engine import WorkflowEngine
    from test_fix_p456k_routes import SMOKE
    from test_guessp_engine_chain import _FakeDB
    (tmp_path / "in").mkdir(parents=True)
    shutil.copyfile(SMOKE / "water.cif", tmp_path / "in" / "water.cif")
    steps = {f"{target}_2": {"overrides": overrides}} if overrides else {}
    spec = S.validate_spec({"version": 1, "inputs": {"type": "cif", "files": ["in/water.cif"]},
                            "sequence": ["OPT", target], "steps": steps}, tmp_path)
    plan = {"workflow_id": "workflow_k3rod", "workflow_sequence": ["OPT", target],
            "step_configurations": {"OPT_1": {}, f"{target}_2": {}}}
    S.apply_spec(plan, spec)
    (tmp_path / "workflow_configs").mkdir()
    (tmp_path / "workflow_configs" / "workflow_plan_k3rod.json").write_text(json.dumps(plan))
    src = tmp_path / "parent"
    src.mkdir()
    shutil.copy(PARENTS / f"{PA14}.out.txt", src / f"{PA14}.out")
    shutil.copy(PARENTS / f"{PA14}.deck", src / f"{PA14}.d12")
    calc = {"calc_id": "c1", "material_id": "pa14", "status": "completed", "calc_type": "OPT",
            "output_file": str(src / f"{PA14}.out"), "input_file": str(src / f"{PA14}.d12"), "work_dir": str(src),
            "settings_json": json.dumps({"workflow_id": "workflow_k3rod", "workflow_step": 1})}
    eng = WorkflowEngine(db_path=str(tmp_path / "m.db"), base_work_dir=str(tmp_path), auto_submit=False)
    eng.db = _FakeDB(calc)
    assert eng.generate_numbered_calculation("c1", target), "the engine generated no step"
    return (Path(eng.db.created[-1]["input_file"]).read_text().splitlines(),
            json.loads((tmp_path / "workflow_configs" / "workflow_plan_k3rod.json").read_text()))


@pytest.mark.parametrize("calc", ["FREQ", "QHA"])
def test_a_workflow_step_s_override_keeps_the_group_and_the_default_is_rod_group_1(tmp_path, calc):
    """The step's overrides.freq_rod_group reaches the engine's config for opt2d12, as the settings file does."""
    lines, plan = _workflow_step(tmp_path / "keep", calc, {"freq_rod_group": "KEEP"})
    assert plan["step_configurations"][f"{calc}_2"]["freq_rod_group"] == "KEEP"
    assert lines[1:3] == ["POLYMER", "14"] and lines[4] == "2", lines[:8]
    lines, _ = _workflow_step(tmp_path / "default", calc, None)
    assert lines[1:3] == ["POLYMER", "1"] and lines[4] == "4", lines[:8]


def test_a_workflow_step_s_override_is_checked_and_only_on_a_frequency_step(tmp_path):
    from mace.workflow import spec as S
    from test_fix_p456k_routes import SMOKE
    (tmp_path / "in").mkdir()
    shutil.copyfile(SMOKE / "water.cif", tmp_path / "in" / "water.cif")

    def spec(seq, key, value):
        return S.validate_spec({"version": 1, "inputs": {"type": "cif", "files": ["in/water.cif"]}, "sequence": seq,
                                "steps": {key: {"overrides": {"freq_rod_group": value}}}}, tmp_path)
    spec(["OPT", "FREQ"], "FREQ_2", "keep")
    with pytest.raises(S.SpecError, match=r"steps\.FREQ_2\.overrides\.freq_rod_group: 'always' is not NONE or KEEP"):
        spec(["OPT", "FREQ"], "FREQ_2", "always")
    with pytest.raises(S.SpecError, match=r"steps\.SP_2\.overrides: freq_rod_group are not read for an SP step"):
        spec(["OPT", "SP"], "SP_2", "KEEP")


def _setup_follow_up(tmp_path, answers):
    """One Setup run on the parent's output (mace/gui/setup.py run_setup, mode opt2d12, FREQ)."""
    from mace.gui import setup as S
    d = tmp_path / "src"
    d.mkdir(parents=True)
    shutil.copy(PARENTS / f"{PA14}.out.txt", d / f"{PA14}.out")
    shutil.copy(PARENTS / f"{PA14}.deck", d / f"{PA14}.d12")
    store = {}
    get = lambda k: store.get(json.dumps(k, default=str))                     # noqa: E731
    put = lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v)    # noqa: E731
    body = {"answers": answers, "patches": {}, "preview": True, "json_text": None}
    src = d / f"{PA14}.out"
    r = S.run_setup(S.Request(body), "opt2d12", "FREQ", tmp_path / "w", src, src.name,
                    S.source_key("opt2d12", src), get, put, None, schema_info=S.schema())
    return r, {f["id"]: f for f in r["form"]}


def _record(deck):
    lines = deck.splitlines()
    i = lines.index("POLYMER")
    return lines[i + 1], lines[i + 3]


def test_setup_has_the_row_for_a_chain_follow_up(tmp_path):
    r, form = _setup_follow_up(tmp_path / "a", {})
    row = form["freq_rod_group"]
    assert (row["label"], row["section"], row["kind"]) == ("Symmetry of the frequency deck", "Frequencies", "menu")
    assert _record(r["deck"]) == ("1", "4")
    r, form = _setup_follow_up(tmp_path / "b", {"freq_rod_group": "KEEP - The chain's rod group"})
    assert json.loads(r["json_text"])["freq_rod_group"] == "KEEP" and form["freq_rod_group"]["changed"]
    assert _record(r["deck"]) == ("14", "2")


def test_the_mcp_tool_takes_the_key_in_its_options(tmp_path):
    from test_mcp_server import TRANSPORT, Client
    root = tmp_path / "root"
    root.mkdir()
    shutil.copy(PARENTS / f"{PA14}.out.txt", root / f"{PA14}.out")
    shutil.copy(PARENTS / f"{PA14}.deck", root / f"{PA14}.d12")
    client = Client(root, "--transport", TRANSPORT)
    client.initialize()
    try:
        for value, group in (("KEEP", "14"), ("NONE", "1")):
            got = client.call("setup_d12_preview", {"structure": f"{PA14}.out",
                                                    "options": {"calculation_type": "FREQ", "freq_rod_group": value}})
            assert not got["isError"], got["content"][0]["text"]
            lines = got["structuredContent"]["decks"][0]["text"].splitlines()
            assert lines[1:3] == ["POLYMER", group], value
    finally:
        assert client.close() == 0


# ================================================================================================================
# F456-192: the GUESSP restart of a chain's frequency deck (CRYSTAL23 manual p. 114: "same symmetry")
# ================================================================================================================

def test_guessp_names_the_rod_group_case_on_the_parent(tmp_path):
    from mace.workflow import guessp_chain
    parent = (PARENTS / f"{PA14}.deck").read_text()
    lines = follow_up(tmp_path / "d", PA14, calc="FREQ")[2]
    assert guessp_chain.refusal(parent, "\n".join(lines) + "\n") == guessp_chain.ROD_FREQ_FRESH.format(n=14)
    kept = follow_up(tmp_path / "k", PA14, calc="FREQ", extra=("--freq-rod-group", "keep"))[2]
    assert guessp_chain.refusal(parent, "\n".join(kept) + "\n") is None


# ================================================================================================================
# Question 7 a (F456-89 a): a chain found metallic gets one line; no default changes
# ================================================================================================================
LOW_DIM = REPO_ROOT / "tests" / "data" / "low_dim_groups"


def _polyyne(tmp_path, **cfg):
    """An SP follow-up of the polyyne run in rod group 51 (HSEsol-3c; its last SCF cycle, quoted from
    polyyne_rg51.out: "POSSIBLY CONDUCTING STATE - EFERMI(AU) -1.8114502E-01")."""
    folder = tmp_path / "work"
    folder.mkdir(parents=True)
    shutil.copy(LOW_DIM / "polyyne_rg51.out", folder)
    shutil.copy(LOW_DIM / "polyyne_rg51.d12", folder)
    extra = ()
    if cfg:
        (folder / "cfg.json").write_text(json.dumps(dict(calculation_type="SP", **cfg)))
        extra = ("--config-file", "cfg.json", "--yes")
    proc = run_mace("opt2d12", "--out-file", "polyyne_rg51.out", "--non-interactive", "--calc-type", "SP", *extra,
                    cwd=folder, env=env(tmp_path), stdin=None)
    decks = [p for p in folder.glob("*.d12") if p.name != "polyyne_rg51.d12"]
    return proc, _one(proc.stdout + proc.stderr), (decks[0].read_text().splitlines() if decks else None)


def test_a_metallic_chain_spin_polarized_without_smear_gets_the_line(tmp_path):
    from mace.codes.crystal.d12.CRYSTALOptToD12 import CHAIN_METAL_NOTE
    proc, out, lines = _polyyne(tmp_path, spin_polarized=True)
    assert proc.returncode == 0 and lines, out
    assert "SPIN" in lines and "SMEAR" not in lines                 # the defaults kept: nothing added
    want = CHAIN_METAL_NOTE.format(evidence='its last SCF cycle reports "POSSIBLY CONDUCTING STATE"')
    assert out.count(want) == 1, out


@pytest.mark.parametrize("cfg", [{}, {"spin_polarized": True, "use_smearing": True, "smearing_width": 0.005},
                                 {"spin_polarized": True, "spinlock": 0}], ids=["closed-shell", "smear", "spinlock"])
def test_no_line_without_spin_or_with_smear_or_a_fixed_spin(tmp_path, cfg):
    proc, out, lines = _polyyne(tmp_path, **cfg)
    assert proc.returncode == 0 and lines, out
    assert "looks metallic" not in out


def test_no_line_for_a_chain_with_a_gap(tmp_path):
    """c2_polyacetylene14_opt.out: "DIRECT ENERGY BAND GAP: 6.9873 eV"."""
    cfg = _config(tmp_path, calculation_type="SP", spin_polarized=True)
    proc, out, lines = follow_up(tmp_path, PA14, calc="SP", extra=("--config-file", str(cfg), "--yes"))
    assert proc.returncode == 0 and "Spin polarization on" in out and "looks metallic" not in _one(out), out


# ================================================================================================================
# F456-177: a config's dispersion_form beside a functional named without -D3 (mace opt2d12 --config-file, and mace
# next after a CRYSTAL run, which hands the config to it)
# ================================================================================================================
DIA = REPO_ROOT / "tests" / "data" / "existing_calcs"


def _diamond(tmp_path, cfg, route="opt2d12"):
    """An SP follow-up of the diamond OPT (dia_opt.d12: B3LYP-D3, SPIN) with the config ``cfg``."""
    folder = tmp_path / "work"
    folder.mkdir(parents=True)
    for suffix in (".out", ".d12"):
        shutil.copy(DIA / ("dia_opt" + suffix), folder)
    (folder / "cfg.json").write_text(json.dumps(cfg))
    args = (("opt2d12", "--out-file", "dia_opt.out", "--non-interactive", "--calc-type", "SP") if route == "opt2d12"
            else ("next", "dia_opt.out", "--calc-type", "SP", "--batch"))
    proc = run_mace(*args, "--config-file", "cfg.json", cwd=folder, env=env(tmp_path), stdin=None)
    decks = [p for p in folder.glob("*.d12") if p.name != "dia_opt.d12"]
    text = decks[0].read_text() if len(decks) == 1 else None
    return proc, _one(proc.stdout + proc.stderr), text


def _dft(text):
    """The DFT block and the DFTD3 block of a deck (manual pp. 150-152)."""
    lines = text.splitlines()
    i = lines.index("DFT")
    block = lines[i:lines.index("ENDDFT", i) + 1]
    if "DFTD3" in lines:
        j = lines.index("DFTD3")
        block += lines[j:lines.index("END", j) + 1]
    return block


@pytest.mark.parametrize("route", ["opt2d12", "next"])
def test_the_form_beside_a_functional_without_d3_reaches_the_deck(tmp_path, route):
    """The same deck as the functional named with -D3 and the form (the route that wrote the form already):
    PBE0 and DFTD3 / VERSION / 3 (D3ZERO, manual p. 152)."""
    proc, out, text = _diamond(tmp_path / "a", {"functional": "PBE0", "dispersion_form": "D3ZERO"}, route)
    assert proc.returncode == 0 and text, out
    ref = _diamond(tmp_path / "b", {"functional": "PBE0-D3", "dispersion_form": "D3ZERO"}, route)[2]
    assert _dft(text) == _dft(ref) == ["DFT", "SPIN", "PBE0", "XLGRID", "ENDDFT", "DFTD3", "VERSION", "3", "END"]
    assert "D3 (D3ZERO) on for PBE0: the config names dispersion_form D3ZERO" in out


def test_the_form_is_refused_when_d3_is_off_or_has_no_parameters(tmp_path):
    from mace.codes.crystal.d12.d12_constants import D3_FUNCTIONALS
    proc, out, text = _diamond(tmp_path / "off", {"functional": "PBE0", "dispersion": False,
                                                  "dispersion_form": "D3ZERO"})
    assert text is None, text
    assert 'dispersion_form D3ZERO names a D3 form, but "dispersion" is false: give one of them' in out
    plain = next(f for f in ("SVWN", "BLYP", "PWGGA", "SOGGAXC") if f not in D3_FUNCTIONALS)
    proc, out, text = _diamond(tmp_path / "none", {"functional": plain, "dispersion_form": "D3ZERO"})
    assert text is None, text
    assert ("dispersion_form D3ZERO names a D3 form, but %s has no D3 parameters in CRYSTAL23 (manual p. 150)"
            % plain) in out


def test_a_form_with_d3_on_or_alone_is_written_as_before(tmp_path):
    """Guard (green at the base): the parent's B3LYP-D3 with the form alone, and PBE0 with "dispersion": true."""
    for name, cfg, functional in (("alone", {"dispersion_form": "D3ZERO"}, "B3LYP"),
                                  ("on", {"functional": "PBE0", "dispersion": True, "dispersion_form": "D3ZERO"},
                                   "PBE0")):
        proc, out, text = _diamond(tmp_path / name, cfg)
        assert proc.returncode == 0 and _dft(text)[2] == functional and _dft(text)[-4:] == ["DFTD3", "VERSION", "3",
                                                                                            "END"], out
        assert "on for" not in out


# ================================================================================================================
# F456-178: a slab off its layer group's origin by an in-plane shift is moved onto it by the hand-off
# ================================================================================================================
#: MACE's own 4-layer MgO (001) slab (example suite examples/suite/builder/cell/mgo-001-slab/Mg8O8_slab.extxyz:
#: cell.standardize conventional, then cell.slab 001 4 layers), the case of the refusal
MGO_SLAB = REPO_ROOT / "tests" / "data" / "handoff_structures" / "mgo_001_slab.extxyz"


def _mgo_deck(tmp_path):
    """``handoff_in.write_deck`` (the deck every cross-code route writes: mace next, a workflow's CRYSTAL step) for
    the slab, SP with MACE's CRYSTAL default (HSE06-D3): (deck lines, the converter's log, the hand-off CIF)."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    import ase.io
    from mace.codes.crystal import handoff_in
    from mace.core.calculation import CalculationSpec
    from mace.core.structure import Structure
    from mace.methods import dft
    s = Structure.from_ase(ase.io.read(str(MGO_SLAB)), pbc=(True, True, False))
    calc = CalculationSpec(method=dft.descriptor("HSE06-D3"), calc_type="SP", code="crystal", settings={})
    deck = handoff_in.write_deck(calc, s, tmp_path, "mgo")
    folder = tmp_path / "mgo.handoff"
    return deck.read_text().splitlines(), (folder / handoff_in.LOG_FILE).read_text(), folder / "mgo.cif"


def test_the_shifted_slab_gets_its_layer_group_deck(tmp_path):
    """Layer group 64, P 4/nmm (CRYSTAL23 manual Appendix A.2, p. 421: "64 P 4/nmm D4h 129"); the deck's atoms,
    expanded by CRYSTAL's operators of group 64 (setting.LAYER_SETTING_PROVED), are the hand-off CIF's atoms moved
    by the stated (3/4, 1/4, 0): the same in-plane fractions and the same z up to the slab's centering."""
    pytest.importorskip("ase")
    import ase.io
    import numpy as np
    from mace.utils import setting
    lines, log, cif = _mgo_deck(tmp_path)
    assert lines[1:3] == ["SLAB", "64"], lines[:6]
    said = " ".join(log.split())
    assert ("Layer group 64 (P4/nmm): the slab was moved onto the group's origin as CRYSTAL reads it, by "
            "(3/4, 1/4, 0) of this cell's own axes a and b") in said, said[-1500:]
    a = float(lines[3].split()[0])
    at = ase.io.read(str(cif))
    assert a == pytest.approx(at.cell.cellpar()[0], abs=1e-6)       # the cell is unchanged
    n = int(lines[4])
    listed = [(int(w[0]) % 100, np.array([float(w[1]), float(w[2]), float(w[3])]))
              for w in (ln.split() for ln in lines[5:5 + n])]
    built = []
    for zz, p in listed:
        for r, t in setting.operators(setting.LAYER_SETTING_PROVED[64]):
            q = np.asarray(r, float) @ np.array([p[0], p[1], 0.0]) + np.asarray(t, float)
            zq = p[2] * float(np.asarray(r, float)[2][2])
            key = (zz, round(q[0] % 1.0, 6) % 1.0, round(q[1] % 1.0, 6) % 1.0, round(zq, 5))
            if key not in built:
                built.append(key)
    cz = at.positions[:, 2]
    want = sorted((int(zz), round((f[0] + 0.75) % 1.0, 6) % 1.0, round((f[1] + 0.25) % 1.0, 6) % 1.0,
                   round(z0 - (cz.max() + cz.min()) / 2, 5))
                  for zz, f, z0 in zip(at.numbers, at.get_scaled_positions(), cz))
    assert sorted(built) == want


def test_the_inspector_and_the_hand_off_name_two_equivalent_origins():
    """The Inspector's sentence (layer_setting_of on the slab as built: a' = 1/2 a - 1/2 b, b' = 1/2 a + 1/2 b;
    origin moved by (3/4, 3/4, 0) in the new axes) and the hand-off's ((3/4, 1/4, 0) of the hand-off CIF's cell,
    spglib's standard cell: x_s = P x + (1/2, 0, 0) first) are moves onto two origins of group 64 that differ by
    (1/2, 1/2, 0) of the new cell, a translation that keeps the slab on CRYSTAL's axes (both checked by
    setting.layer_setting_of), not a wrong move."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    import ase.io
    import numpy as np
    import spglib
    from mace.utils import setting as S
    at = ase.io.read(str(MGO_SLAB))
    L, f, z = np.array(at.cell), at.get_scaled_positions(), [int(x) for x in at.numbers]
    ins = S.layer_setting_of(L, f, z, 1e-5)
    assert S.change_text(ins.matrix, ins.shift) == ("a' = 1/2 a - 1/2 b, b' = 1/2 a + 1/2 b, c' = c; "
                                                     "origin moved by (3/4, 3/4, 0)")
    ds = spglib.get_symmetry_dataset((L, f, z), symprec=1e-5)
    std = spglib.standardize_cell((L, f, z), to_primitive=False, no_idealize=False, symprec=1e-5)
    Ls, fs, zs = (np.asarray(v) for v in std)
    hand = S.layer_setting_of(Ls, fs, [int(x) for x in zs], 1e-5, group=64)
    assert S.change_text(hand.matrix, hand.shift) == "origin moved by (3/4, 1/4, 0)"
    P, p = np.asarray(ds.transformation_matrix, float), np.asarray(ds.origin_shift, float)
    assert np.allclose(P, ins.matrix)                                   # the same new axes
    diff = (np.asarray(ins.shift, float) - (p + np.asarray(hand.shift, float))) % 1.0
    assert np.allclose(diff, [0.5, 0.5, 0.0])
    for shift in (hand.shift, np.asarray(hand.shift, float) + diff):     # each placement is on CRYSTAL's axes
        moved = S.layer_setting_of(Ls, (fs + shift) % 1.0, [int(x) for x in zs], 1e-5, group=64)
        assert moved.in_plane_standard is True


# ================================================================================================================
# R456-F-12: a chain's output is not read as a space group; R456-F-6: Setup names its rows, the command line its keys
# ================================================================================================================
FREQ_CHAINS = REPO_ROOT / "tests" / "data" / "lowdim_groups" / "freq_chains"


def test_a_chain_output_does_not_warn_of_its_rod_group_symbol(tmp_path):
    """polyethylene_C_freq_nd2.out.txt's lines 53-54: "POLYMER GROUP N. 30 : P 21/M 2/M 2/A" and "CORRESPONDING
    SPACE GROUP : P C M M" (CRYSTAL's z-oriented symbol, not a space group of the deck); the rod group is read."""
    folder = tmp_path / "work"
    folder.mkdir()
    shutil.copy(FREQ_CHAINS / "polyethylene_C_freq_nd2.out.txt", folder / "pe.out")
    proc = run_mace("opt2d12", "--out-file", "pe.out", "--non-interactive", "--calc-type", "SP", cwd=folder,
                    env=env(tmp_path), stdin=None)
    out = _one(proc.stdout + proc.stderr)
    assert proc.returncode == 0, out
    assert "Could not find space group number" not in out
    assert "crystallographic coordinates not found" not in out
    (deck,) = [p for p in folder.glob("*.d12")]
    assert deck.read_text().splitlines()[1:3] == ["POLYMER", "30"]
    proc, out, lines = follow_up(tmp_path / "pa", PA14, calc="SP")
    assert "Could not find space group number" not in out and "crystallographic coordinates not found" not in out


def test_setup_shows_the_frequency_line_in_its_rows_words(tmp_path):
    """The follow-up's line in Setup's Problems names the row, without backticks; mace opt2d12 prints the key."""
    r, form = _setup_follow_up(tmp_path / "a", {})
    said = [p["message"] for p in r["problems"] if p["severity"] == "info"]
    want = GROUP1.replace("`freq_rod_group: KEEP`", "Symmetry of the frequency deck: KEEP")
    assert want in said, r["problems"]
    assert not any("`" in m for m in said)


def test_setup_names_the_symmetry_row_and_the_command_line_the_key(tmp_path):
    """The chain written without symmetry (the POLYMER default): Setup says which row to set, the CLI which key."""
    from mace.gui import setup as S
    log = ("Rod group 14 (P 1 2/m 1) found: 2 unique atoms of 4; written without symmetry; set "
           "`low_dim_symmetry: AUTO` to use it\n")
    gui = S.problems_from(log, row_words=True)[0]["message"]
    assert gui.endswith("written without symmetry; set Symmetry of the molecule or chain to AUTO to use it")
    assert S.problems_from(log)[0]["message"] == log.strip()           # MCP's notes keep the command line's words
    assert S.in_row_words("name `point_group` to write it") == "name Point group to write it"
    assert S.in_row_words("raise `symmetry_tolerance`") == "raise symmetry_tolerance"   # no row: no backticks



# ================================================================================================================
# R456-A-2, R456-F-7: a molecule written in its point group gets neither the group-1 line nor the space-group
# warnings, which describe a deck it is not; one line says the CIF's group is not used. Group-1 molecules and
# CRYSTAL decks print what they printed.
# ================================================================================================================
WHOLE = REPO_ROOT / "tests" / "data" / "whole"
MOLECULES = REPO_ROOT / "tests" / "data" / "lowdim_groups" / "molecules"
EVERY_ATOM = "MOLECULE deck: every atom of the cell is written (point group 1)"
#: water_sym.cif's molecule (O at the origin, the two H at y = +-0.05048, z = 0.96872 of a 15 Å cube) with every
#: atom listed in P1: spglib finds the cell's own group, so the CIF's group 1 and spglib's disagree
WATER_P1 = """data_water_p1
_cell_length_a 15.0
_cell_length_b 15.0
_cell_length_c 15.0
_cell_angle_alpha 90.0
_cell_angle_beta 90.0
_cell_angle_gamma 90.0
_symmetry_space_group_name_H-M 'P 1'
_symmetry_Int_Tables_number 1
loop_
_symmetry_equiv_pos_as_xyz
'x, y, z'
loop_
_atom_site_type_symbol
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
O O1 0.0 0.0 0.00782
H H1 0.0 0.05048 0.96872
H H2 0.0 0.94952 0.96872
"""


def _molecule(tmp_path, cif, text=None, dim="MOLECULE", **changes):
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    folder = tmp_path / "work"
    folder.mkdir(parents=True)
    if text is None:
        shutil.copy(cif, folder)
    else:
        (folder / cif).write_text(text)
    data = json.loads(CONFIG.read_text())
    data["configuration"].update(dimensionality=dim, calculation_type="SP", **changes)
    (folder / "options.json").write_text(json.dumps(data))
    proc = run_mace("convert", "--batch", "--options-file", "options.json", cwd=folder, env=env(tmp_path), stdin=None)
    decks = sorted(folder.glob("*.d12"))
    return proc, proc.stdout + proc.stderr, (decks[0].read_text().splitlines() if decks else None)


def test_a_molecule_in_its_point_group_gets_no_every_atom_line(tmp_path):
    """water_sym.cif (P m m 2, two records): point group 15 (C_2v) with 2 records at the default; NONE writes every
    atom and says so (test_molecule_point_groups pins the groups)."""
    proc, out, lines = _molecule(tmp_path / "auto", WHOLE / "water_sym.cif")
    assert proc.returncode == 0 and lines[1:4] == ["MOLECULE", "15", "2"], out
    assert EVERY_ATOM not in out
    proc, out, lines = _molecule(tmp_path / "none", WHOLE / "water_sym.cif", low_dim_symmetry="NONE")
    assert proc.returncode == 0 and lines[1:4] == ["MOLECULE", "1", "3"], out
    assert EVERY_ATOM in out


def test_a_molecule_in_its_point_group_gets_one_line_for_the_asymmetric_unit_warning(tmp_path):
    """methane.cif (P1, 5 atoms): spglib finds P1 at 1e-5, so every atom is its own orbit; the deck is point group
    44 (T_d) with 2 records."""
    proc, out, lines = _molecule(tmp_path / "auto", MOLECULES / "methane.cif")
    assert proc.returncode == 0 and lines[1:4] == ["MOLECULE", "44", "2"], out
    assert "Asymmetric unit contains all" not in out and "WARNING" not in out, out
    assert "Point group 44 (T_d) is used for the molecule, not the CIF's space group 1" in out
    proc, out, lines = _molecule(tmp_path / "none", MOLECULES / "methane.cif", low_dim_symmetry="NONE")
    assert proc.returncode == 0 and lines[1:4] == ["MOLECULE", "1", "5"], out
    assert "WARNING: Asymmetric unit contains all or almost all atoms." not in out   # U-339
    assert "is used for the molecule" not in out


def test_a_molecule_in_its_point_group_gets_one_line_for_the_space_group_mismatch(tmp_path):
    proc, out, lines = _molecule(tmp_path / "auto", "water_p1.cif", WATER_P1)
    assert proc.returncode == 0 and lines[1:4] == ["MOLECULE", "15", "2"], out
    assert "Space group mismatch" not in out and "WARNING" not in out, out
    assert "Point group 15 (C_2v) is used for the molecule, not the CIF's space group 1" in out
    for dim, changes in (("MOLECULE", {"low_dim_symmetry": "NONE"}), ("CRYSTAL", {})):
        proc, out, lines = _molecule(tmp_path / dim, "water_p1.cif", WATER_P1, dim=dim, **changes)
        assert proc.returncode == 0 and lines, out
        assert "WARNING: Space group mismatch!" in out and "is used for the molecule" not in out, dim


def test_setup_shows_the_point_group_line_and_no_warning(tmp_path):
    """GUI Setup (run_setup, cif2d12) on methane.cif as MOLECULE: no warning in Problems, the line as info."""
    from mace.gui import setup as S
    pytest.importorskip("ase", reason="the converter reads the CIF with ASE")
    d = tmp_path / "src"
    d.mkdir(parents=True)
    shutil.copy(MOLECULES / "methane.cif", d)
    store = {}
    get = lambda k: store.get(json.dumps(k, default=str))                     # noqa: E731
    put = lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v)    # noqa: E731
    body = {"answers": {"dimensionality": "MOLECULE"}, "patches": {}, "preview": True, "json_text": None}
    r = S.run_setup(S.Request(body), "cif2d12", "SP", tmp_path / "w", d / "methane.cif", "methane.cif",
                    S.source_key("cif2d12", d / "methane.cif"), get, put, None, schema_info=S.schema())
    assert [p for p in r["problems"] if p["severity"] in ("warning", "error")] == [], r["problems"]
    said = [p["message"] for p in r["problems"] if p["severity"] == "info"]
    assert "Point group 44 (T_d) is used for the molecule, not the CIF's space group 1" in said, r["problems"]


# ================================================================================================================
# R456-A-6: a named rod group's refusal tells a chain that has the group off the origin from a noisy one
# ================================================================================================================
#: polyacetylene_on_axis.cif with C2 alone moved 1.4e-4 Å along z (1.4e-4 / 15 of c): no longer rod group 14 at
#: 1e-5 Å about any axis (reviewer A's out/noisy2: refused when named, its subgroup 8 at AUTO)
NOISY = (CHAINS / "polyacetylene_on_axis.cif").read_text().replace(
    "C2 C 0.240746249000 0.000000000000 -0.022276723267", "C2 C 0.240746249000 0.000000000000 -0.022267390000")


def _chain(tmp_path, name, text=None, **changes):
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    folder = tmp_path / "work"
    folder.mkdir(parents=True)
    if text is None:
        shutil.copy(CHAINS / name, folder)
    else:
        (folder / name).write_text(text)
    data = json.loads(CONFIG.read_text())
    data["configuration"].update(dimensionality="POLYMER", calculation_type="SP", **changes)
    (folder / "options.json").write_text(json.dumps(data))
    proc = run_mace("convert", "--batch", "--options-file", "options.json", cwd=folder, env=env(tmp_path), stdin=None)
    decks = sorted(folder.glob("*.d12"))
    return proc, _one(proc.stdout + proc.stderr), (decks[0].read_text().splitlines() if decks else None)


def test_the_named_rod_group_off_the_origin_names_auto(tmp_path):
    """polyacetylene_on_axis_noisy.cif: C2 and H2 are exact images of C1 and H1 about an axis 1.0e-4 Å from
    y = z = 0 (reviewer A, by hand: z sum 1.333e-5 x 15 Å = 2.0e-4 Å, half of it the axis' offset); AUTO writes it in
    rod group 14 with 2 records."""
    text = (CHAINS / "polyacetylene_on_axis_noisy.cif").read_text()
    assert "C2 C 0.240786899000 0.000000000000 -0.022263389934" in text
    proc, out, lines = _chain(tmp_path / "named", "polyacetylene_on_axis_noisy.cif", rod_group=14)
    assert proc.returncode == 1 and lines is None, out
    assert ("rod group 14 (P 1 2/m 1) was named, but the chain's atoms are its images only within 2.2e-04 Å" in out)
    assert ("the chain has rod group 14 exactly about an axis 1.0e-04 Å from y = z = 0, where CRYSTAL puts it: set "
            "`low_dim_symmetry: AUTO` to write it on CRYSTAL's axes") in out
    proc, out, lines = _chain(tmp_path / "auto", "polyacetylene_on_axis_noisy.cif", low_dim_symmetry="AUTO")
    assert proc.returncode == 0 and lines[1:3] == ["POLYMER", "14"] and lines[4] == "2", out


def test_a_noisy_named_rod_group_keeps_the_tolerance_remedy(tmp_path):
    proc, out, lines = _chain(tmp_path / "named", "noisy2.cif", NOISY, rod_group=14)
    assert proc.returncode == 1 and lines is None, out
    assert "raise `symmetry_tolerance` to at least 1.4e-04 Å if that is meant" in out
    assert "low_dim_symmetry: AUTO" not in out and "exactly about an axis" not in out
    proc, out, lines = _chain(tmp_path / "auto", "noisy2.cif", NOISY, low_dim_symmetry="AUTO")
    assert proc.returncode == 0 and lines[1:3] == ["POLYMER", "8"], out


# ================================================================================================================
# R456-A-7: mace convert's interactive "Non-standard setting" question answered REFUSE
# ================================================================================================================
def test_the_interactive_refuse_answer_writes_no_deck(tmp_path):
    """pbnm_ops.cif (P b n m with its operators; the structure of briefs/P456/evidence-setting-probe/pbnm_ops.cif):
    the answers are No to the default settings, No to the default symmetry settings, Enter to symmetry handling,
    atom writing, validation and trigonal axes, then "2" (REFUSE); Enter to every later question."""
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    folder = tmp_path / "work"
    folder.mkdir()
    shutil.copy(REPO_ROOT / "tests" / "data" / "sym_settings" / "pbnm_ops.cif", folder)
    proc = run_mace("convert", "--cif-dir", ".", cwd=folder, env=env(tmp_path),
                    stdin="n\nn\n\n\n\n\n2\n" + "\n" * 300)
    out = _one(proc.stdout + proc.stderr)
    assert "Non-standard setting (default: 1):" in out and "Non-standard setting: REFUSE" in out, out
    assert proc.returncode == 1, out
    assert "this CIF is in P b n m; CRYSTAL reads No. 62 as P n m a, and nonstandard_setting is REFUSE" in out
    assert not list(folder.glob("*.d12"))
