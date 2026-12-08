"""P6-B: the workflow engine writes decks and stages restarts through ``CrystalBackend`` (CODES §4 B6a).

The engine's dispatch sites call ``self._write(route, ...)``, which hands a CRYSTAL-internal
``EngineStep`` to ``CrystalBackend.write_input``; that returns the engine generator's own value. The
generators and restart helpers are looked up by name on every call (tests replace them on the
instance). This file pins the route table against the dispatch calls the engine made before the
change, checks that no direct call is left, the late binding, the code resolution, the two census
constants, the backend's refusal of anything else, and that a whole workflow writes the same files,
rows and plan as before.

Refactor oracle (README §3, RM-4): the literals marked "AST scan at the W12 base, refactor oracle" and
the digests in ``CHAIN_AT_BASE`` were recorded from the engine before the change (the commit is named
in the hand-off), so byte identity with that tree is the expectation, not a new number.
The digests are re-recorded only for accepted classes, each named beside its digest.

    python tests/test_p6b_engine_facade.py --record <folder>   # prints the chain digests of this tree
"""
import ast
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ENGINE = REPO_ROOT / "mace" / "workflow" / "engine.py"
SUITE = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"

# AST scan at the W12 base, refactor oracle: the generator each dispatch call named, in source order
DISPATCH_AT_BASE = {
    "_check_and_trigger_pending_calculations": [
        "generate_numbered_calculation", "generate_freq_from_opt", "generate_d3_calculation_new",
        "generate_property_calculation", "generate_numbered_calculation", "generate_numbered_calculation"],
    "_execute_workflow_step": [
        "generate_numbered_calculation", "generate_numbered_calculation", "generate_freq_from_opt",
        "generate_sp_from_opt", "generate_property_calculation", "generate_property_calculation",
        "generate_property_calculation", "generate_property_calculation", "generate_numbered_calculation",
        "generate_numbered_calculation", "generate_numbered_calculation", "generate_freq_from_opt",
        "generate_doss_from_sp", "generate_band_from_sp", "generate_numbered_calculation",
        "generate_freq_from_opt"],
}
# AST scan at the W12 base, refactor oracle: the restart helpers generate_numbered_calculation called
RESTARTS_AT_BASE = {"guessp": "_stage_guessp_restart", "move_2c": "_move_staged_2c_guess"}


def _engine_class(tree):
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "WorkflowEngine")


def _self_calls(fn, pred):
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "self" and pred(n.func.attr)]
    return sorted(calls, key=lambda n: (n.lineno, n.col_offset))


def _bare_engine():
    from mace.workflow.engine import WorkflowEngine
    return WorkflowEngine.__new__(WorkflowEngine)


# ---------------------------------------------------------------- 1. the route table

def test_routes_name_the_generators_the_dispatch_sites_called():
    from mace.codes.crystal.calculations import engine_writers as ew
    from mace.workflow.engine import WorkflowEngine
    wanted = {g for names in DISPATCH_AT_BASE.values() for g in names}
    assert set(ew.ROUTES.values()) == wanted and len(ew.ROUTES) == len(wanted)
    assert {k: ew.RESTARTS[k] for k in RESTARTS_AT_BASE} == RESTARTS_AT_BASE
    assert ew.RESTARTS["d3_wavefunction"] == "_copy_d3_wavefunction" and len(ew.RESTARTS) == 3
    for name in list(ew.ROUTES.values()) + list(ew.RESTARTS.values()):
        assert callable(getattr(WorkflowEngine, name, None)), name


def test_each_dispatch_site_takes_the_route_of_its_old_call():
    """In each dispatch method the routes, in source order, map to the generators it called before."""
    from mace.codes.crystal.calculations.engine_writers import ROUTES
    cls = _engine_class(ast.parse(ENGINE.read_text(encoding="utf-8")))
    for fn in cls.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in DISPATCH_AT_BASE:
            calls = _self_calls(fn, lambda a: a == "_write")
            assert all(isinstance(c.args[0], ast.Constant) for c in calls), fn.name
            assert [ROUTES[c.args[0].value] for c in calls] == DISPATCH_AT_BASE[fn.name], fn.name


# ---------------------------------------------------------------- 2. no direct calls left

# the generator-to-generator calls that stay (the _from_sp wrappers, the legacy property path, the
# FREQ/OPT2 delegations, and the DOSS a TRANSPORT without E_F inserts first)
STAYS = {
    "generate_doss_from_sp": ["generate_d3_calculation_new", "generate_property_calculation"],
    "generate_band_from_sp": ["generate_d3_calculation_new", "generate_property_calculation"],
    "generate_transport_from_sp": ["generate_d3_calculation_new"],
    "generate_charge_potential_from_sp": ["generate_d3_calculation_new"],
    "generate_orbitals_from_sp": ["generate_d3_calculation_new"],
    "generate_coop_from_sp": ["generate_d3_calculation_new"],
    "generate_xfac_from_sp": ["generate_d3_calculation_new"],
    "generate_spolbp_from_sp": ["generate_d3_calculation_new"],
    "generate_d3_calculation_new": ["generate_d3_calculation_new"],
    "generate_property_calculation": ["generate_d3_calculation_new"],
    "generate_freq_from_sp": ["generate_numbered_calculation"],
    "generate_freq_from_opt": ["generate_numbered_calculation"],
    "generate_opt2_from_opt": ["generate_numbered_calculation"],
}
_DIRECT = ("_stage_guessp_restart", "_move_staged_2c_guess", "_copy_d3_wavefunction")


def test_no_direct_generator_or_restart_call_is_left():
    tree = ast.parse(ENGINE.read_text(encoding="utf-8"))
    cls = _engine_class(tree)
    seen = {}
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names = [c.func.attr for c in _self_calls(
                fn, lambda a: a.startswith("generate_") or a in _DIRECT)]
            if names:
                seen[fn.name] = names
    assert seen == STAYS
    insert = _self_calls(next(f for f in cls.body if getattr(f, "name", "") == "generate_d3_calculation_new"),
                         lambda a: a == "generate_d3_calculation_new")
    assert [c.args[1].value for c in insert] == ["DOSS"]
    restarts = [c.args[0].value for f in cls.body if isinstance(f, ast.FunctionDef)
                for c in _self_calls(f, lambda a: a == "_restart")]
    # call sites: engine.py's d3 step and SPOLBP's parts (never both in one step; V1-P456)
    assert sorted(restarts) == ["d3_wavefunction", "d3_wavefunction", "guessp", "move_2c"]


# ---------------------------------------------------------------- 3. late binding

def test_a_generator_replaced_after_construction_is_reached():
    eng = _bare_engine()
    eng.generate_freq_from_opt = lambda src, t: ("first", src, t)
    assert eng._write("freq_from_opt", "opt_1", "FREQ") == ("first", "opt_1", "FREQ")
    eng.generate_freq_from_opt = lambda src, t: ("second", src, t)
    assert eng._write("freq_from_opt", "opt_2", "FREQ2") == ("second", "opt_2", "FREQ2")
    eng.generate_sp_from_opt = lambda src: ("sp", src)                 # one-argument generators get one
    assert eng._write("sp_from_opt", "opt_3") == ("sp", "opt_3")


def test_a_restart_helper_replaced_on_the_instance_is_reached():
    eng = _bare_engine()
    eng._move_staged_2c_guess = lambda generated, final: ("moved", generated, final)
    assert eng._restart("move_2c", "src", "SP2", "a.d12", "b.d12") == ("moved", "a.d12", "b.d12")


# ---------------------------------------------------------------- 4. code resolution

def _recording_engine():
    eng = _bare_engine()
    eng.calls = []
    eng.generate_numbered_calculation = lambda src, t: eng.calls.append((src, t)) or "new_" + t
    return eng


@pytest.mark.parametrize("step_cfg", [None, {}, {"code": "crystal"}, {"code": "qe"}, {"code": ""}])
def test_every_step_is_written_by_crystal_and_a_code_key_is_ignored(step_cfg, capsys):
    eng = _recording_engine()
    assert eng._write("numbered", "mat_SP_1", "SP2", step_cfg=step_cfg) == "new_SP2"
    assert eng.calls == [("mat_SP_1", "SP2")]
    assert capsys.readouterr().out == ""


def test_the_default_code_is_the_crystal_backends_name():
    from mace.codes.crystal.backend import CrystalBackend
    from mace.core.selection import resolve_code
    assert resolve_code(None, None, None, None)[0] == CrystalBackend.name


def _plan_engine(monkeypatch, steps):
    import test_manual_no_autoprogression as manual
    calc = manual._completed("OPT", {"workflow_id": "workflow_20260727_120000"})
    plan = {"workflow_sequence": ["OPT", "SP"], "step_configurations": steps}
    eng = manual._engine_without_init(monkeypatch, calc, plan=plan)
    monkeypatch.setattr(eng, "_calculation_already_exists", lambda m, t: False, raising=False)
    monkeypatch.setattr(eng, "_check_dependencies_met", lambda *a, **kw: (True, None), raising=False)
    calls = []
    monkeypatch.setattr(eng, "generate_numbered_calculation",
                        lambda parent, ct: calls.append((parent, ct)) or f"mat_{ct}_new", raising=False)
    return eng, calls


def test_a_hand_edited_plan_code_key_makes_the_same_call(monkeypatch, tmp_path):
    monkeypatch.delenv("MACE_WORKFLOW_ID", raising=False)
    results = []
    for steps in ({}, {"SP_2": {"code": "qe"}}, {"SP_2": {"code": "crystal"}}):
        eng, calls = _plan_engine(monkeypatch, steps)
        results.append((eng.execute_workflow_step("mat", "mat_OPT_1"), calls))
    site = tmp_path / "site.toml"
    site.write_text('code = "qe"\n\n[crystal]\ncode = "qe"\n')
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site))
    eng, calls = _plan_engine(monkeypatch, {})
    results.append((eng.execute_workflow_step("mat", "mat_OPT_1"), calls))
    assert results[0][0] == ["mat_SP_new"] and set(results[0][1]) == {("mat_OPT_1", "SP")}
    assert results == [results[0]] * 4                           # each the same as without the key


# ---------------------------------------------------------------- 6. the census constants

def test_the_census_constants_are_the_engines():
    from mace.codes.crystal.calculations import engine_writers as ew
    assert ew.FERMI_SOURCE_KINDS == ("TRANSPORT", "DOSS")       # the steps that record their Fermi source
    assert ew.OWN_SCF_FERMI_KINDS == ("BAND", "DOSS")           # the own SCF's runs read first
    src = ENGINE.read_text(encoding="utf-8")
    assert src.count("engine_writers.FERMI_SOURCE_KINDS") == 1
    assert src.count("engine_writers.OWN_SCF_FERMI_KINDS") == 1


class _Spy(tuple):
    """A kinds tuple that records what the engine asks it."""
    asked = None

    def __contains__(self, item):
        type(self).asked.append(item)
        return tuple.__contains__(self, item)


def _transport_after_doss(tmp_path, monkeypatch):
    import test_p6w_workflow_fixes as p6w
    wf = p6w._WF(tmp_path, monkeypatch)
    wf.sp_spinlocked()
    wf.done("DOSS", p6w.DIA / "DOSS" / "diamond_doss.out.xz", "diamond_doss.out", 4,
            [p6w.DIA / "DOSS" / "diamond_doss.DOSS.DAT.xz"])
    band = wf.base / "step_005_BAND" / "diamond_band"
    out = p6w._put(p6w.DIA / "BAND" / "diamond_band.out.xz", band / "diamond_band.out")
    cid = wf.db.create_calculation(material_id="diamond", calc_type="BAND", work_dir=str(band),
                                   prerequisite_calc_id=wf.ids["SP"], settings={"workflow_id": p6w.WID})
    wf.db.update_calculation_status(cid, "completed", output_file=str(out))
    return wf


@pytest.mark.parametrize("patched", [False, True])
def test_a_patched_constant_changes_which_steps_record_their_source(tmp_path, monkeypatch, patched):
    from mace.codes.crystal.calculations import engine_writers as ew
    _Spy.asked = []
    monkeypatch.setattr(ew, "OWN_SCF_FERMI_KINDS", _Spy(ew.OWN_SCF_FERMI_KINDS))
    if patched:
        monkeypatch.setattr(ew, "FERMI_SOURCE_KINDS", ("DOSS",))
    wf = _transport_after_doss(tmp_path, monkeypatch)
    cid = wf.eng.generate_d3_calculation_new(wf.ids["SP"], "TRANSPORT")
    assert cid
    settings = wf.settings(wf.db.get_calculation(cid))
    assert ("fermi_source" in settings) is not patched
    assert "BAND" in _Spy.asked                                   # the own SCF's BAND row was asked about


# ---------------------------------------------------------------- 7. the backend's refusal

def test_the_backend_refuses_anything_but_an_engine_step(tmp_path):
    from types import SimpleNamespace
    from mace.codes.crystal.backend import CrystalBackend
    from mace.codes.crystal.calculations.engine_writers import EngineStep, EngineWriters
    b = CrystalBackend()
    spec = SimpleNamespace(code="crystal", calc_type="SP", settings={})       # a CalculationSpec stand-in
    writers = EngineWriters(_bare_engine())
    # PX-B: a CalculationSpec takes its own branch; a stand-in, or an EngineStep without writers, is refused
    write = "write_input takes an EngineStep with writers, or a CalculationSpec"
    stage = "stage_restart takes an EngineStep with writers, or a CalculationSpec"
    for call, text in ((lambda: b.write_input(spec, tmp_path), write),
                       (lambda: b.write_input(spec, tmp_path, structure=None, parent=None, job_name="job"), write),
                       (lambda: b.write_input(spec, tmp_path, writers=writers), write),
                       (lambda: b.write_input(EngineStep("numbered", "x", "SP"), tmp_path), write),
                       (lambda: b.stage_restart(spec, None, tmp_path, "job"), stage),
                       (lambda: b.stage_restart(spec, None, tmp_path, "job", writers=writers), stage)):
        with pytest.raises(ValueError) as err:
            call()
        assert str(err.value) == text
        assert "P6-B" not in str(err.value)
    assert list(tmp_path.iterdir()) == []


def test_the_engine_path_never_reads_capabilities(monkeypatch):
    from mace.codes.crystal import backend as backend_mod

    def _no(*a, **k):
        raise AssertionError("the engine path read capabilities")
    monkeypatch.setattr(backend_mod.CrystalBackend, "capabilities", property(_no))
    monkeypatch.setattr(backend_mod.capabilities, "tables", _no)
    eng = _recording_engine()
    eng._move_staged_2c_guess = lambda generated, final: True
    assert eng._write("numbered", "a", "SP2") == "new_SP2"
    assert eng._restart("move_2c", "a", "SP2", "x.d12", "y.d12") is True


def test_engine_step_and_writers_stay_inside_the_crystal_package():
    base = (REPO_ROOT / "mace" / "codes" / "base.py").read_text(encoding="utf-8")
    for word in ("EngineStep", "writers=", "engine_writers", "d3_wavefunction", "move_2c"):
        assert word not in base, word


# ---------------------------------------------------------------- 5. same decks, same chain

CHAIN_SPEC = {"version": 1, "inputs": {"type": "d12", "files": ["in/diamond_sp.d12"]},
              "sequence": ["SP", "OPT2", "SP2", "BAND"]}
CHAIN_AT_BASE = {    # recorded with --record at the W12 base (py312, py311 and popt agree)
    # 2026-11-20 (V1-P456, re-recorded with --record): the 8 workflow_scripts/ copies (G5: the account line is the
    # marker comment; CPb-TPL: submit_prop's SPOLBP lines), the BAND job script (CPb-TPL), the plan JSON (G6:
    # account_source); nothing else moved
    # 2026-11-27 (V1-UXR2 w3): three "Held under the queue budget ..." lines read "Queued: submitted at the end of
    # this step" (U-456) and the two SP completions extract 96 properties, not 88 (UXR2-aa row 5: density and the
    # conventional cell); nothing else of the printed text moved
    # 2026-11-28 (V1-UXR2 w4, class MAG-G-NEW): the three "Extracted and saved N properties" lines count the five
    # derived magnetic rows of each run (96 -> 101 twice, 88 -> 93); nothing else of the printed text moved
    "<printed>":
        "9a888cb85417b75570b0b4bd40d2612b3bcac4165e9880ec71aeb585e115aa07",
    # 2026-11-04 (FIX-W16b, REV-W16 finding 4): listed change PQ-db-migration (W16 PQ-G, golden class (b)): each of
    # the 4 rows gains exactly the six run columns, "code": "crystal" and five nulls, nothing else (REV's row
    # snapshots at 33c60392 and af95cba4, rev-w16/logs/p6b_{base,tip}.json); was 8f0e7ca4...0d1 before
    # 2026-11-14 (FIX-P2i, BARRIER-P2 B5): FA-18, the queue callback writes the folder build's run
    # record (listed change PG-DB0-record): each of the 4 rows gains code_version "23 v1.0.1",
    # method_json and method_fingerprint, BAND's flags_json {"method_source":"parent"}; nothing
    # else moved; was 7f2e8386...531
    "<rows>":
        "cc6a9056e81431114fd013c971958034454c419bcdbaa1e4fd95fae4f6dacd44",
    "in/workflow_outputs/workflow_<ID>/step_002_OPT2/diamond_opt2/diamond_opt2.handoff/handoff.json":
        "1b5668bdab9a9bc56bab6894bc05bafc7d882f8e00e8bbc95242af335b6e1a30",
    "in/workflow_outputs/workflow_<ID>/step_003_SP2/diamond_sp2/diamond_sp2.handoff/handoff.json":
        "0c9606c99c9ffa58c000ccc58b15e13a155a7339106547e5fdbb79210b0b81d5",
    "in/workflow_outputs/workflow_<ID>/step_004_BAND/diamond_band/diamond_band.handoff/handoff.json":
        "42f4e7f6eac14aa67d07f6fdcbdb5ba7882edc579fcd9883d4678f4162163163",
    "in/.mace_context_workflow_<ID>/.queue_locks/queue_state.lock":
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "in/.mace_context_workflow_<ID>/calculation_storage/crystal_job_status.json":
        "d48774624bbe2135fe261668f41afb4f01ceba54c89c0f781990454b937506b4",
    "in/.mace_context_workflow_<ID>/context_config.json":
        "7663ba9d71b67aa9de022d2ccf2825b506d184ce43a66534c5c20fd3b78cedcb",
    # 2026-11-14 (FIX-P2i, BARRIER-P2 B5): BG-4c (BUG-1), strict normalization equal; was d951b0f4...7da
    "in/.mace_context_workflow_<ID>/workflow_scripts/submit_prop_band_4.sh":
        "beb6c74a54cd2b0c7bee2c83aaf3e1de8927e4c0c3637929bc0d6834702c8c23",
    # 2026-11-14 (FIX-P2i, BARRIER-P2 B5): BG-4b, BG-4c (BUG-1), strict normalization equal; was 1ad718be...b70
    "in/.mace_context_workflow_<ID>/workflow_scripts/submitcrystal23_opt2_2.sh":
        "e2542318b9f7607ebc52a1d0e2723d5b3d27c98941ba3be25f8644cb164a87ba",
    # 2026-11-14 (FIX-P2i, BARRIER-P2 B5): BG-4b, BG-4c (BUG-1), strict normalization equal; was 6656d604...2ac
    "in/.mace_context_workflow_<ID>/workflow_scripts/submitcrystal23_sp2_3.sh":
        "ab09e2cee31512821e2ee3f9cd5d9a1180e65879cd3a59508c2fafba2e2a3e72",
    # 2026-11-14 (FIX-P2i, BARRIER-P2 B5): BG-4b, BG-4c (BUG-1), strict normalization equal; was 6656d604...2ac
    "in/.mace_context_workflow_<ID>/workflow_scripts/submitcrystal23_sp_1.sh":
        "ab09e2cee31512821e2ee3f9cd5d9a1180e65879cd3a59508c2fafba2e2a3e72",
    "in/workflow_configs/.workflow_ids/workflow_<ID>":
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "in/workflow_configs/spec_<TS>/spec.json":
        "1eac11f1d5e82f82ff541563e2288d7f8cb679aeb5ea74a394105a5f3d71ade5",
    "in/workflow_configs/workflow_plan_<TS>.json":
        "73f33001a4e10a5fc25bb882ae54108e9d3f969e79d064babbd31959a821ec6d",
    "in/workflow_outputs/workflow_<ID>/step_001_SP/diamond/diamond_sp.d12":
        "7c707d07b2271f06c40b23dde6e04ca2bb51989428538999ef374ac84ee178a6",
    "in/workflow_outputs/workflow_<ID>/step_001_SP/diamond/diamond_sp.f9":
        "7a3ebcdaabe4c3545cd607461655ef349e73f8aba1b2f0739fe6fc9e170ad866",
    # 2026-11-04 (FIX-W16b): was 160f651e...c9ef, recorded in P6-B's sandbox whose host name was "ws-w"
    # (p6-b/base0/chain.snapshot.json.xz on HPCC: its line 27 reads "does not load on ws-w;"; that line was the
    # only difference): the module notice named the real host, not MACE_HOSTNAME. Since site._hostname honors
    # MACE_HOSTNAME (login1 here) the file is the same on Zoro (workstation) and on dev-amd20 (HPCC)
    # 2026-11-14 (FIX-P2i, BARRIER-P2 B5): BG-4b, BG-4c (BUG-1), strict normalization equal; was 3e26e0b4...1d7
    "in/workflow_outputs/workflow_<ID>/step_001_SP/diamond/diamond_sp.sh":
        "35a4865570bc6181121cb52253006ac9ad6185467b0662da37114fd549dff171",
    "in/workflow_outputs/workflow_<ID>/step_002_OPT2/diamond_opt2/.workflow_metadata.json":
        "acfe6dd10a8eebf473a95fbe9ecb754e13870126fbbeb6323091d758623c6091",
    "in/workflow_outputs/workflow_<ID>/step_002_OPT2/diamond_opt2/diamond_opt2.d12":
        "59fd84428a89c2200936b9c392a1b330a7feeec23ebc40a0451af9d0aab0b01d",
    "in/workflow_outputs/workflow_<ID>/step_002_OPT2/diamond_opt2/diamond_opt2.f20":
        "7a3ebcdaabe4c3545cd607461655ef349e73f8aba1b2f0739fe6fc9e170ad866",
    "in/workflow_outputs/workflow_<ID>/step_002_OPT2/diamond_opt2/diamond_opt2.f9":
        "7a3ebcdaabe4c3545cd607461655ef349e73f8aba1b2f0739fe6fc9e170ad866",
    # 2026-11-14 (FIX-P2i, BARRIER-P2 B5): BG-4b, BG-4c (BUG-1), strict normalization equal; was 57e7d20b...e2d
    "in/workflow_outputs/workflow_<ID>/step_002_OPT2/diamond_opt2/diamond_opt2.sh":
        "2d02467baf35a5d3c126114177b4eb5ef9e49ceab3a55632741a39a8146de1f4",
    "in/workflow_outputs/workflow_<ID>/step_003_SP2/diamond_sp2/.workflow_metadata.json":
        "a69988c7e69595950607954a1e08d0616237bad22f325377ca60d4dc488c49b5",
    "in/workflow_outputs/workflow_<ID>/step_003_SP2/diamond_sp2/diamond_sp2.d12":
        "5fdced36f684bba0e4d2eb3211f906a6e64598bd11ae7e3e18a7fc11e4a07707",
    "in/workflow_outputs/workflow_<ID>/step_003_SP2/diamond_sp2/diamond_sp2.f20":
        "7a3ebcdaabe4c3545cd607461655ef349e73f8aba1b2f0739fe6fc9e170ad866",
    "in/workflow_outputs/workflow_<ID>/step_003_SP2/diamond_sp2/diamond_sp2.f9":
        "7a3ebcdaabe4c3545cd607461655ef349e73f8aba1b2f0739fe6fc9e170ad866",
    # 2026-11-14 (FIX-P2i, BARRIER-P2 B5): BG-4b, BG-4c (BUG-1), strict normalization equal; was 649925ac...08c
    "in/workflow_outputs/workflow_<ID>/step_003_SP2/diamond_sp2/diamond_sp2.sh":
        "90fe2d5623a671d9ff3c8c0209a3ada87487fa2d11bc3773b28f51f737c1eb31",
    "in/workflow_outputs/workflow_<ID>/step_004_BAND/diamond_band/diamond_band.d3":
        "bf6f78312855e6eb1f3ef07779c3150667c00b7c66053f56223dff1f22256e0c",
    "in/workflow_outputs/workflow_<ID>/step_004_BAND/diamond_band/diamond_band.f9":
        "7a3ebcdaabe4c3545cd607461655ef349e73f8aba1b2f0739fe6fc9e170ad866",
    # 2026-11-14 (FIX-P2i, BARRIER-P2 B5): BG-4c (BUG-1), strict normalization equal; was 0eb60353...f1c
    "in/workflow_outputs/workflow_<ID>/step_004_BAND/diamond_band/diamond_band.sh":
        "47ed0c393263065af6abd85d071dbcc6dcac80a863e3999feb718f2780b9c7db",
    # 2026-11-14 (FIX-P2i, BARRIER-P2 B5): BG-4c (BUG-1), strict normalization equal; was d951b0f4...7da
    "in/workflow_scripts/submit_prop_band_4.sh":
        "beb6c74a54cd2b0c7bee2c83aaf3e1de8927e4c0c3637929bc0d6834702c8c23",
    # 2026-11-14 (FIX-P2i, BARRIER-P2 B5): BG-4b, BG-4c (BUG-1), strict normalization equal; was 1ad718be...b70
    "in/workflow_scripts/submitcrystal23_opt2_2.sh":
        "e2542318b9f7607ebc52a1d0e2723d5b3d27c98941ba3be25f8644cb164a87ba",
    # 2026-11-14 (FIX-P2i, BARRIER-P2 B5): BG-4b, BG-4c (BUG-1), strict normalization equal; was 6656d604...2ac
    "in/workflow_scripts/submitcrystal23_sp2_3.sh":
        "ab09e2cee31512821e2ee3f9cd5d9a1180e65879cd3a59508c2fafba2e2a3e72",
    # 2026-11-14 (FIX-P2i, BARRIER-P2 B5): BG-4b, BG-4c (BUG-1), strict normalization equal; was 6656d604...2ac
    "in/workflow_scripts/submitcrystal23_sp_1.sh":
        "ab09e2cee31512821e2ee3f9cd5d9a1180e65879cd3a59508c2fafba2e2a3e72",
    "spec.json":
        "92c5b10adb1e1700bdf7b401aa52ae7ccaa09c372a9e5b111b407532aa8ddfa6",
}
# 2026-11-14 (FIX-P2i, BARRIER-P2 B5): "<printed>" where ASE does not import (CI installs requirements-test.txt,
# which has no ASE): the completion step of the SP, OPT2 and SP2 runs prints one more line, DBA-1's "no geometry
# arrays in the database: No module named 'ase' (the reader needs it)" (listed change DBA-arrays); without those
# 3 lines the text is the one above (recorded with --record on py311 and ci311 at the INT-FIX-P2 base)
# re-recorded with --record on ci311 and py311 at the third UI/UX wave: the same lines move as "<printed>" above
# re-recorded with --record on ci311 and py311 at the fourth UI/UX wave (MAG-G-NEW): the same lines as "<printed>"
CHAIN_PRINTED_WITHOUT_ASE = "911297aa44be005c7975af07964a25aae58206266eb612788086ae19516ef39c"


def _chain_norm(text, roots):
    for root, tag in roots:
        text = text.replace(root, tag)
    text = re.sub(r"workflow_\d{8}_\d{6}(?:_[0-9a-f]{4})?", "workflow_<ID>", text)
    text = re.sub(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(\.\d+)?", "<ISO>", text)
    text = re.sub(r"\d{8}_\d{6}\d*(?:_[0-9a-f]{4}(?![0-9A-Za-z]))?", "<TS>", text)
    text = re.sub(r"(cksum of the lines above: )\d+ \d+", r"\1<CKSUM>", text)
    return text


def run_chain(base):
    """SP -> OPT2 -> SP2 -> BAND on diamond with the plan's GUESSP restart on: launch, then one
    completion callback per submitted row (diamond's suite outputs as stand-ins) until nothing new is
    submitted. Returns {normalized path: normalized text} for every file the workflow wrote, the
    database rows and the callbacks' printed lines."""
    import test_workflow_116_resume as r116
    base = Path(base)
    wf = base / "wf"
    (wf / "in").mkdir(parents=True)
    shutil.copyfile(SUITE / "SP" / "diamond_sp.d12", wf / "in" / "diamond_sp.d12")
    (wf / "spec.json").write_text(json.dumps(CHAIN_SPEC))
    r116.ancestor_guard(wf)
    env, fake = r116.setup_env(base)
    p = r116.mace(REPO_ROOT, env, wf, "workflow", "--spec", "spec.json", "--write-plan", "--json")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    doc = json.loads(p.stdout)
    wid = doc["workflow_id"]
    (plan_file,) = wf.glob("**/workflow_configs/workflow_plan_%s.json" % wid[len("workflow_"):])
    plan = json.loads(plan_file.read_text())
    plan.setdefault("execution_settings", {})["guessp_restart"] = True
    plan_file.write_text(json.dumps(plan, indent=2))
    p = r116.mace(REPO_ROOT, env, wf, *[str(a) for a in doc["launch"][1:]], stdin="y\n" * 20)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    db = plan_file.parent.parent / (".mace_context_%s" % wid) / "materials.db"
    roots = [(str(wf.resolve()), "<WF>"), (str(wf), "<WF>"), (str(base.resolve()), "<BASE>"),
             (str(base), "<BASE>"), (str(REPO_ROOT.resolve()), "<REPO>"), (str(REPO_ROOT), "<REPO>"),
             (sys.executable, "<PY>")]
    printed, done, order = [], set(), {t: i for i, t in enumerate(CHAIN_SPEC["sequence"])}
    for _ in range(len(CHAIN_SPEC["sequence"]) + 1):
        todo = [r for r in r116.db_rows(db) if r["status"] == "submitted" and r["calc_id"] not in done]
        if not todo:
            break
        todo.sort(key=lambda r: (order.get(r["calc_type"], 99), r["input_file"]))
        for r in todo:
            q = r116.complete_row(env, fake, REPO_ROOT, r)
            assert q.returncode == 0, (q.stdout + q.stderr)[-3000:]
            printed.append("== %s\n%s" % (r["calc_type"], q.stdout))
            done.add(r["calc_id"])
    snap = {}
    for f in sorted(wf.rglob("*")):
        rel = f.relative_to(wf)
        if not f.is_file() or rel == Path("in", "diamond_sp.d12") or f.name.endswith(".out") \
                or f.suffix in (".db", ".db-wal", ".db-shm"):
            continue
        data = f.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = "sha256:" + hashlib.sha256(data).hexdigest()
        snap[_chain_norm(str(rel), roots)] = _chain_norm(text, roots)
    rows = []
    for r in r116.db_rows(db):
        r = {k: v for k, v in r.items() if not k.endswith("_at") and "time" not in k}
        rows.append(_chain_norm(json.dumps(r, sort_keys=True), roots))
    snap["<rows>"] = "\n".join(sorted(rows))
    snap["<printed>"] = _chain_norm("\n".join(printed), roots)
    return snap


def chain_digests(snap):
    return {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in sorted(snap.items())}


def test_the_chain_writes_what_it_wrote_before(isolated_dir):
    import importlib.util
    want = dict(CHAIN_AT_BASE)
    if importlib.util.find_spec("ase") is None:             # the chain's mace runs on this interpreter
        want["<printed>"] = CHAIN_PRINTED_WITHOUT_ASE
    snap = run_chain(isolated_dir)
    got = chain_digests(snap)
    assert sorted(got) == sorted(want)
    assert {k: v for k, v in got.items() if want[k] != v} == {}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--record":
        out = Path(sys.argv[2])
        snap = run_chain(out / "chain")
        (out / "chain.snapshot.json").write_text(json.dumps(snap, indent=1, sort_keys=True) + "\n")
        print(json.dumps(chain_digests(snap), indent=1, sort_keys=True))
    else:
        raise SystemExit(__doc__)
