"""A later workflow step's PPAN follows the step it is built from, and can be set per step (1.1.7, REV-W14 1).

Marcus, round 20: "PPAN a" (opt2d12 and cif2d12 honor the "Enable PPAN?" answer, default yes). The plan key
is ``scf_modifications`` ``PPAN`` (true or false; d12_constants.check_scf_modifications). opt2d12's config
route writes it (no PPAN record when false); the CLI planner asks it beside the step's spin question; a
later OPT, SP or FREQ step whose plan sets none gets its structure parent step's false (the follow-up rule,
through the plan: propagate_step_ppan). A plan without the key is unchanged, so every deck keeps PPAN.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
# a real 1.1.6 parent pair; its deck has PPAN (grep -c '^PPAN' tqc_agbr.d12 = 1)
PARENT = REPO_ROOT / "tests" / "data" / "opt_restart" / "tqc_agbr"
from mace.codes.crystal.d12 import d12_constants as C  # noqa: E402


@pytest.fixture(autouse=True)
def _plain_site(monkeypatch, tmp_path):
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def _env():
    return {k: v for k, v in os.environ.items()
            if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}


def _ppan(deck):
    return "PPAN" in [line.strip() for line in deck.splitlines()]


def test_the_key_is_checked_described_and_applied():
    assert "PPAN" in C.SCF_MODIFICATION_KEYS
    assert C.check_scf_modifications({"PPAN": False}) == {"PPAN": False}
    assert C.check_scf_modifications({"PPAN": True, "FMIXING": 40}) == {"PPAN": True, "FMIXING": 40}
    for bad in ("no", 0, None):
        with pytest.raises(ValueError, match="PPAN is true or false"):
            C.check_scf_modifications({"PPAN": bad})
    assert C.describe_scf_modifications({"PPAN": False}) == "no PPAN"
    assert C.describe_scf_modifications({"PPAN": True}) == "PPAN"
    opts = {"scf_settings": {"maxcycle": 800}}
    C.apply_scf_modifications(opts, {"PPAN": False})
    assert opts["scf_settings"] == {"maxcycle": 800, "ppan": False}


@pytest.mark.parametrize("mods, want", [({"PPAN": False}, False), ({"PPAN": True}, True), (None, True)])
def test_opt2d12_config_route_writes_the_plans_ppan(tmp_path, mods, want):
    for ext in (".d12", ".out"):
        shutil.copy(str(PARENT) + ext, tmp_path / f"p{ext}")
    cfg = {"calculation_type": "SP", **({"scf_modifications": mods} if mods is not None else {})}
    (tmp_path / "c.json").write_text(json.dumps(cfg))
    r = subprocess.run([sys.executable, str(MACE_CLI), "opt2d12", "--out-file", "p.out", "--d12-file", "p.d12",
                        "--config-file", "c.json", "--non-interactive", "--output-dir", "o"],
                       cwd=tmp_path, capture_output=True, text=True, timeout=300, env=_env(),
                       stdin=subprocess.DEVNULL)
    decks = list((tmp_path / "o").glob("*.d12"))
    assert r.returncode == 0 and decks, (r.stdout + r.stderr)[-3000:]
    assert _ppan(decks[0].read_text()) is want
    if mods == {"PPAN": False}:
        assert "SCF settings changed: no PPAN" in r.stdout + r.stderr


def test_propagate_follows_the_structure_parent_step():
    from mace.workflow.planner import propagate_step_ppan
    seq = ["OPT", "SP", "BAND", "DOSS", "FREQ"]
    # a CIF start whose conversion answered "Enable PPAN?" no: SP and FREQ (built from OPT) write none
    cfgs = {"OPT_1": {"source": "cif_conversion"}, "SP_2": {"customization_level": 0},
            "BAND_3": {}, "DOSS_4": {}, "FREQ_5": {"scf_modifications": {"MAXCYCLE": 300}}}
    propagate_step_ppan(seq, cfgs, {"scf_settings": {"ppan": False}})
    assert cfgs["SP_2"]["scf_modifications"] == {"PPAN": False}
    assert cfgs["FREQ_5"]["scf_modifications"] == {"MAXCYCLE": 300, "PPAN": False}
    assert "scf_modifications" not in cfgs["BAND_3"]
    # a step that turns it back on: the step built from it inherits yes (nothing written)
    seq = ["OPT", "OPT2", "SP"]
    cfgs = {"OPT_1": {"source": "cif_conversion"}, "OPT2_2": {"scf_modifications": {"PPAN": True}}, "SP_3": {}}
    propagate_step_ppan(seq, cfgs, {"scf_settings": {"ppan": False}})
    assert cfgs["OPT2_2"]["scf_modifications"] == {"PPAN": True} and cfgs["SP_3"] == {}
    # a later step's own no reaches the steps built from it
    cfgs = {"OPT_1": {"source": "cif_conversion"}, "OPT2_2": {"scf_modifications": {"PPAN": False}}, "SP_3": {}}
    propagate_step_ppan(seq, cfgs, None)
    assert cfgs["SP_3"] == {"scf_modifications": {"PPAN": False}}


@pytest.mark.parametrize("cif_config", [None, {}, {"scf_settings": {"ppan": True}}, {"scf_settings": {}}])
def test_a_plan_without_the_key_is_unchanged(cif_config):
    """Default yes: a CIF start without an answer and a deck start (its decks are not read for PPAN) leave
    every step's configuration as the planner wrote it."""
    from mace.workflow.planner import propagate_step_ppan
    seq = ["OPT", "SP", "FREQ", "BAND"]
    cfgs = {"OPT_1": {"source": "existing_d12"}, "SP_2": {"customization_level": 2}, "FREQ_3": {}, "BAND_4": {}}
    before = json.loads(json.dumps(cfgs))
    propagate_step_ppan(seq, cfgs, cif_config)
    assert cfgs == before


@pytest.mark.parametrize("answer, want", [("n", {"PPAN": False}), ("yes", {"PPAN": True}), ("", None)])
def test_the_planner_asks_it_beside_spin(tmp_path, monkeypatch, answer, want):
    from mace.workflow.planner import WorkflowPlanner
    planner = WorkflowPlanner(work_dir=tmp_path)
    answers = iter(["maybe", answer])
    prompts = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    cfg = {}
    planner._ask_step_ppan(cfg)
    assert cfg.get("scf_modifications") == want
    assert len(prompts) == 2 and "Enable PPAN (Mulliken population analysis)?" in prompts[0]


def test_the_advanced_sp_and_opt_setups_ask_it(tmp_path, monkeypatch):
    from mace.workflow.planner import WorkflowPlanner
    planner = WorkflowPlanner(work_dir=tmp_path)
    monkeypatch.setattr("mace.workflow.planner.yes_no_prompt", lambda *a, **k: False)
    for name in ("_ask_step_spin", "_ask_step_kpoints"):
        monkeypatch.setattr(planner, name, lambda config, **k: None)
    monkeypatch.setattr(planner, "_get_basic_sp_config", lambda: {})
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    assert planner._get_advanced_sp_config()["scf_modifications"] == {"PPAN": False}
    monkeypatch.setattr(planner, "_get_basic_opt_config", lambda: {})
    monkeypatch.setattr(planner, "_get_method_modifications", lambda: {"custom_functional": "B3LYP"})
    monkeypatch.setattr(planner, "_get_basis_modifications", lambda: {"inherit_basis": True})
    monkeypatch.setattr(planner, "_get_custom_tolerances", lambda: {})
    assert planner._get_advanced_opt_config()["scf_modifications"] == {"PPAN": False}
