"""FIX-R3 (1.1.7): every single temperature default is 298.15 K (Marcus's B1), the NPT (Berendsen) coupling
times are settings with GUI and MCP parity (C12), the quick start writes HSE06-D3 (C8), and the DFT 3c
composites record the three-body D3 term as D3BJ-3B (audit M1). Pins: tests/data/listed_changes/
{B1-temperature,C12-npt-times,C8-quickstart,M1-3c-dispersion}.json."""
import inspect
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import listed_fix_r3 as A
from helpers import REPO_ROOT, mace_env, minimal_env, run_mace

STRUCTURES = REPO_ROOT / "examples" / "gui" / "structures"
LAZY = REPO_ROOT / "mace" / "gui" / "static" / "js" / "lazy"
PINS = REPO_ROOT / "tests" / "data" / "listed_changes"


def _flat(text):
    return " ".join(text.split())


# ------------------------------------------------------------------ B1: 298.15 K

def test_calc_md_and_freq_default_to_298_15(tmp_path):
    for task in ("md", "freq"):
        p = run_mace("calc", task, "--help", cwd=tmp_path, env=minimal_env())
        assert p.returncode == 0, p.stderr
        assert "K (default 298.15)" in _flat(p.stdout), p.stdout
        assert A.temperature_default("mace calc " + task) == 298.15


def test_tau_cli_defaults_to_298_15(tmp_path):
    for action in ("estimate", "fit"):
        p = run_mace("tau", action, "--help", cwd=tmp_path, env=minimal_env())
        assert p.returncode == 0, p.stderr
        assert "K (default 298.15)" in _flat(p.stdout), p.stdout
        assert A.temperature_default("mace tau " + action) == 298.15


def test_dpt_and_the_tau_step_share_one_constant():
    from mace.transport import dpt
    from mace.workflow import tau_step
    assert dpt.DEFAULT_TEMPERATURE_K == 298.15
    for fn in (dpt.dp_mobility, dpt.tau0_3d, dpt.tau_energy_table, dpt.estimate):
        assert inspect.signature(fn).parameters["temperature_k"].default == dpt.DEFAULT_TEMPERATURE_K, fn
    assert tau_step.DEFAULTS["temperature"] == dpt.DEFAULT_TEMPERATURE_K
    assert tau_step.check_options({})["temperature"] == 298.15
    assert tau_step.DEFAULTS["fallback_fs"] == 10.0                     # CRYSTAL's RELAXTIM: unchanged


def test_gui_tau_routes_and_fields_default_to_298_15():
    from mace.gui import mechanics_routes
    assert A.temperature_default("gui tau estimate") == 298.15
    src = inspect.getsource(mechanics_routes)
    assert "or 300" not in src and src.count("or dpt.DEFAULT_TEMPERATURE_K") == 2
    for site in ("calc panel md", "tau dialog estimate", "tau dialog fit"):
        assert A.temperature_default(site) == 298.15, site
    assert A._js_value("calc_panel.js", "ftemp") == 298.15                # the thermochemistry field: unchanged


@pytest.mark.parametrize("dim, args, power", [(3, (0.3, 5.0, 100.0), 1.5), (2, (0.17, 2.72, 28.94), 1.0),
                                              (1, (0.3, 5.0, 1e-7), 0.5)])
def test_relaxtim_follows_the_default_temperature(dim, args, power):
    # dpt.py's formulas: tau ~ T^(-3/2) (3D), T^(-1) (2D), T^(-1/2) (1D)
    from mace.transport import dpt
    at300 = dpt.estimate(dim, *args, 300.0)
    now = dpt.estimate(dim, *args)
    assert now["temperature_k"] == 298.15 and at300["temperature_k"] == 300.0
    assert now["tau_fs"] == pytest.approx(at300["tau_fs"] * (300.0 / 298.15) ** power, rel=1e-12)
    assert now["relaxtim"] == "RELAXTIM\n%.4g" % now["tau_fs"] == A.relaxtim(str(dim), *args)


# ------------------------------------------------------------------ C12: NPT coupling times

def test_calcspec_has_the_npt_times_and_every_provenance_records_them():
    from mace.calculators.base import CalcSpec
    s = CalcSpec(backend="uff", task="md")
    assert (s.taut, s.taup) == (100.0, 1000.0)
    for task in ("sp", "opt", "freq", "md", "charges"):
        assert A.npt_times("provenance " + task) == {"taut": 100.0, "taup": 1000.0}, task


def test_calcspec_round_trip_keeps_the_npt_times():
    pytest.importorskip("numpy")
    from mace.calculators.base import CalcSpec
    from mace.core import calculation
    from mace.methods import calculation_from_calcspec
    for task in ("md", "sp"):
        s = CalcSpec(backend="uff", task=task, ensemble="npt", taut=50.0, taup=2500.0)
        cs = calculation_from_calcspec(s, code="ase")
        assert CalcSpec(**calculation.to_calcspec_kwargs(cs)) == s, task


def test_cli_flags_and_their_check(tmp_path):
    assert A.npt_times("cli --taut 50 --taup 500") == {"taut": 50.0, "taup": 500.0}
    assert A.npt_times("cli") == {"taut": None, "taup": None}           # not given: CalcSpec's defaults
    p = run_mace("calc", "md", "--help", cwd=tmp_path, env=minimal_env())
    help_text = _flat(p.stdout)
    assert "NPT (Berendsen): temperature coupling time, fs (default 100)" in help_text
    assert "NPT (Berendsen): pressure coupling time, fs (default 1000)" in help_text


def test_gui_route_panel_and_mcp_carry_the_npt_times():
    assert A.npt_times('gui {"backend": "uff", "task": "md", "ensemble": "npt", "taut": 50, "taup": "500"}') \
        == {"taut": 50.0, "taup": 500.0}
    assert A.npt_times('gui {"backend": "uff", "task": "md"}') == {"taut": 100.0, "taup": 1000.0}
    from mace.gui import calc_routes
    for bad in ({"taut": 0}, {"taup": -1}):
        with pytest.raises(ValueError, match="must be positive"):
            calc_routes._spec(dict({"backend": "uff", "task": "md"}, **bad))
    panel = (LAZY / "calc_panel.js").read_text(encoding="utf-8")
    assert A._js_value("calc_panel.js", "taut") == 100.0 and A._js_value("calc_panel.js", "taup") == 1000.0
    for row in ("taut-row", "taup-row"):
        assert 'data-k="%s" data-tier="advanced" hidden' % row in panel
    assert 'for (const k of ["pressure-row", "taut-row", "taup-row"])' in panel
    assert 'taut: num("taut"), taup: num("taup")' in panel
    assert A.npt_times("mcp") == {"taut": True, "taup": True}


def _md(tmp_path, name, *flags):
    pytest.importorskip("ase")
    out = tmp_path / name
    cif = tmp_path / "NaCl.cif"
    if not cif.is_file():
        shutil.copy(STRUCTURES / "NaCl.cif", cif)
    env = mace_env(tmp_path / "env", TMPDIR=str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir(exist_ok=True)
    p = run_mace("calc", "md", str(cif), "-b", "uff", "--ensemble", "npt", "--md-steps", "10", "--interval", "1",
                 "--seed", "7", "-o", str(out), *flags, cwd=tmp_path, env=env, timeout=300)
    return p, out


def test_npt_run_default_flags_equal_the_old_fixed_times(tmp_path):
    p0, d0 = _md(tmp_path, "default")
    assert p0.returncode == 0, p0.stderr[-3000:]
    p1, d1 = _md(tmp_path, "explicit", "--taut", "100", "--taup", "1000")
    assert p1.returncode == 0, p1.stderr[-3000:]
    p2, d2 = _md(tmp_path, "taut50", "--taut", "50")
    assert p2.returncode == 0, p2.stderr[-3000:]
    (log0,) = d0.glob("*_md_log.csv")
    log1, log2 = d1 / log0.name, d2 / log0.name
    assert log0.read_text() == log1.read_text()
    assert log0.read_text() != log2.read_text()
    assert len(log0.read_text().splitlines()) == 11
    import ase.io
    (traj0,) = d0.glob("*.traj")
    f0, f1 = ase.io.read(str(traj0), ":"), ase.io.read(str(d1 / traj0.name), ":")
    assert len(f0) == len(f1) == 11
    for a, b in zip(f0, f1):
        assert (a.positions == b.positions).all() and (a.cell[:] == b.cell[:]).all()
    (rep,) = [json.loads(q.read_text()) for q in d0.glob("*_md.json")]
    assert {k: rep["provenance"]["settings"][k] for k in ("taut", "taup")} == {"taut": 100.0, "taup": 1000.0}
    (rep2,) = [json.loads(q.read_text()) for q in d2.glob("*_md.json")]
    assert rep2["provenance"]["settings"]["taut"] == 50.0


def test_a_zero_coupling_time_is_a_usage_error(tmp_path):
    for flag in ("--taut", "--taup"):
        p, _ = _md(tmp_path, "bad" + flag, flag, "0")
        assert p.returncode == 2 and "mace calc: error: %s must be positive" % flag in p.stderr, p.stderr


# ------------------------------------------------------------------ C8: quick start HSE06-D3

@pytest.fixture
def plain_site(monkeypatch, tmp_path):
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for k in list(os.environ):
        if k.startswith("MACE_SLURM_") or k in ("MACE_WORKFLOW_ID", "MACE_CRYSTAL_MODULE"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)


def test_quick_start_cif_plan_is_hse06_d3(plain_site, tmp_path):
    from mace.run_mace import create_quick_workflow_plan
    assert A.quick_start("cif") == {"method": "DFT", "dft_functional": "HSE06", "use_dispersion": True}
    assert A.quick_start("d12") is None                                 # a deck start keeps the user's decks
    cif = tmp_path / "A.cif"
    cif.write_text("data_A\n")
    cfg = create_quick_workflow_plan(tmp_path, [cif], "cif", ["OPT", "SP"],
                                     SimpleNamespace(max_jobs=None, work_dir=str(tmp_path)))["cif_conversion_config"]
    assert cfg["basis_set"] == "POB-TZVP-REV2" and cfg["is_spin_polarized"] is True    # nothing else moved


def test_spec_route_with_cif_inputs_is_hse06_d3(plain_site, tmp_path):
    from mace.workflow.spec import build_plan, load_spec
    (tmp_path / "A.cif").write_text("data_A\n")
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps({"version": 1, "inputs": {"type": "cif", "directory": "."}, "template": "opt_sp"}))
    _, _, plan = build_plan(load_spec(sp), tmp_path)
    cfg = plan["cif_conversion_config"]
    assert (cfg["dft_functional"], cfg["use_dispersion"]) == ("HSE06", True)


def test_quick_start_first_deck_says_hse06_d3(plain_site, tmp_path):
    pytest.importorskip("ase", reason="NewCifToD12 reads CIFs with ase")
    from mace.run_mace import create_quick_workflow_plan
    cif = tmp_path / "in" / "MgO.cif"
    cif.parent.mkdir()
    shutil.copy(STRUCTURES / "MgO.cif", cif)
    cfg = create_quick_workflow_plan(tmp_path, [cif], "cif", ["OPT", "SP"],
                                     SimpleNamespace(max_jobs=None, work_dir=str(tmp_path)))["cif_conversion_config"]
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    p = subprocess.run([sys.executable, str(REPO_ROOT / "Crystal_d12" / "NewCifToD12.py"), "--batch", "--options_file",
                        str(tmp_path / "cfg.json"), "--cif_dir", str(cif.parent), "--output_dir", str(tmp_path / "out")],
                       capture_output=True, text=True, timeout=300, env=env, cwd=str(tmp_path))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    (deck,) = (tmp_path / "out").glob("*.d12")
    lines = [ln.strip() for ln in deck.read_text().splitlines()]
    dft = lines[lines.index("DFT"):lines.index("ENDDFT") if "ENDDFT" in lines else None]
    assert "HSE06-D3" in dft and "B3LYP-D3" not in lines, dft


# ------------------------------------------------------------------ the pins

@pytest.mark.parametrize("pin", ["B1-temperature", "C12-npt-times", "C8-quickstart"])
def test_pins_load(pin):
    data = json.loads((PINS / f"{pin}.json").read_text(encoding="utf-8"))
    assert data["id"] == pin and data["status"] == "listed" and data["needs_approval"] is True
    assert data["wp"] == "FIX-R3" and data["approval"]["by"] == "Marcus Djokic"
    for case in data["cases"]:
        assert case["call"].startswith(("listed_fix_r3:", "listed_ver_fix:", "listed_fix_w11c:")), case["id"]


# ------------------------------------------------------------------ M1: D3BJ-3B for the DFT 3c composites

DFT_3C = ("PBEH3C", "HSE3C", "B973C", "PBESOL03C", "HSESOL3C")


def test_dft_3c_composites_carry_the_three_body_term():
    from mace.methods import descriptor
    for n in DFT_3C:
        assert descriptor(n).dispersion == "D3BJ-3B", n
    for n in ("HF3C", "HFSOL3C"):
        assert descriptor(n).dispersion == "D3BJ", n
    assert descriptor("HSE06-D3").dispersion == descriptor("B3LYP-D3").dispersion == "D3BJ"


@pytest.mark.parametrize("name", ["D3BJ", "D3BJ-3B", "D3ZERO", "D3ZERO-3B", "D3"])
def test_one_dispersion_family(name):
    assert A.family(name) == "D3"


@pytest.mark.parametrize("source, supported, kept, step, change", [
    ("D3BJ-3B", ["D3BJ"], "D3BJ", "variant", "dropped"),          # CORE's first example
    ("D3BJ", ["D3BJ-3B", "D3BJ"], "D3BJ", None, None),            # CORE's second example: identical
    ("D3BJ-3B", ["D3BJ-3B", "D3BJ"], "D3BJ-3B", None, None),
    ("D3BJ-3B", ["D3ZERO", "D3ZERO-3B", "D3BJ"], "D3ZERO-3B", "variant", None),   # the flag first, then damping
    ("D3BJ", ["D3BJ-3B"], "D3BJ-3B", "variant", "added"),
    ("D3BJ-3B", ["D4"], None, "dropped", None),
])
def test_three_body_flag_leads_the_carry(source, supported, kept, step, change):
    from mace.codes.base import lint_reason
    got = A.closest_dispersion(source, *supported)
    assert (got["dispersion"], got["step"]) == (kept, step)
    if step == "variant":
        reason = "QE has no %s dispersion: %s from the same family is used instead" % (source, kept)
        assert got["reason"] == (reason + "; the three-body dispersion term is " + change if change else reason)
        assert lint_reason(got["reason"]) == []


def test_crystal_record_offers_3b_only_with_a_3c_keyword():
    # CRY-KW1 (pin CRY-KW1-dispersion-record, superseding M1-3c-dispersion item (4)): the record lists the five
    # forms MACE writes, and a -D3 functional takes D3BJ-3B through the DFTD3 ABC block (manual p. 152)
    forms = ["D2", "D3BJ", "D3BJ-3B", "D3ZERO", "D3ZERO-3B"]
    got = A.crystal_dispersion("", *DFT_3C, "HF3C", "HFSOL3C", "B3LYP-D3", "HSE06-D3")
    assert got.pop("dispersion") == forms
    assert all(got.values()), got
    got = A.crystal_dispersion("", "PBE", "HSE06", "B3LYP", "PBESOL", dispersion="D3BJ-3B")
    assert got.pop("dispersion") == forms and got == {"PBE": True, "HSE06": True, "B3LYP": True, "PBESOL": False}
    from mace import codes
    caps = codes.get("crystal").capabilities
    assert ("D3BJ-3B", "HSESOL3C") not in caps.dispersion_limits and ("D3BJ-3B", "HF3C") in caps.dispersion_limits
    assert ("D3BJ-3B", "PBE") not in caps.dispersion_limits
    assert caps.dispersion_limits[("D3BJ-3B", "PBESOL")].startswith(
        "CRYSTAL does not run the D3BJ-3B dispersion with PBESOL (it runs: PBEH3C, HSE3C, B973C, PBESOL03C, HSESOL3C, ")


def _energies(path):
    import contextlib
    import io
    from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor
    x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
    with contextlib.redirect_stdout(io.StringIO()):
        props = x.extract_all_properties(Path(path))
    return {k: v for k, v in props.items() if "energy" in k.lower() and isinstance(v, (int, float))}


def test_no_energy_or_deck_byte_moves_with_the_label(tmp_path, monkeypatch):
    # the suite's HSEsol-3c outputs read with the D3BJ-3B table and with the old D3BJ one give the same energies
    pytest.importorskip("numpy")
    from mace import examples_suite as ES
    from mace.methods import dft
    suite = ES.copy_suite(tmp_path / "s")
    outs = [suite / "1-porous" / "SOD" / "SP" / "SOD_sp.out", suite / "3-slab-2d" / "hBN" / "SP" / "hBN_sp.out"]
    outs = [p for p in outs if p.is_file()]
    assert outs
    now = [_energies(p) for p in outs]
    assert all(now) and any("d3" in k.lower() or "dispersion" in k.lower() for e in now for k in e), now
    try:
        for n in DFT_3C:
            base, _, corr = dft.COMPOSITES_3C[n]
            monkeypatch.setitem(dft.COMPOSITES_3C, n, (base, "D3BJ", corr))
        dft._table.cache_clear()
        assert dft.descriptor("HSESOL3C").dispersion == "D3BJ"
        before = [_energies(p) for p in outs]
    finally:
        monkeypatch.undo()
        dft._table.cache_clear()
    assert before == now
    assert dft.descriptor("HSESOL3C").dispersion == "D3BJ-3B"
    # MACE's HSESOL3C deck names the keyword alone: no DFTD3 or ABC block carries the label
    deck = (suite / "1-porous" / "SOD" / "SP" / "SOD_sp.d12").read_text()
    lines = [ln.strip() for ln in deck.splitlines()]
    assert "HSESOL3C" in lines and "DFTD3" not in lines and "ABC" not in lines


def test_m1_pin_loads():
    data = json.loads((PINS.parent / "added_cases" / "M1-3c-dispersion.json").read_text(encoding="utf-8"))
    assert data["approval"]["quote"] == "Approve (Recommended)" and data["golden"] == {}
    assert data["approval"]["answered_at"] == "2026-11-01T05:04:15Z"
