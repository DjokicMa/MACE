"""The rejoin setting on every route (FIX-P456g, F456-68; decision 58: "Yes they should be adjustable like everything
else. Ideally nothing with multiple options should be hard coded, just set as default and there should be some way to
edit it"), and the cross-code dispersion choice on MCP (R456-E-4 = F456-159).

One setting, ``rejoin`` (touching | nearest | off) and ``rejoin_margin`` (Å), read by one reader
(``core.whole.rejoin_setting``) in this order: a flag or an options file's key, then MACE_REJOIN / MACE_REJOIN_MARGIN,
then the folder file's ``[setup] rejoin`` / ``rejoin_margin``, then touching and 2.5 Å. Each case here sets it on one
route and checks what the writer wrote, through ``mace_cli`` as a subprocess (the options file, the folder file, the
workflow spec, the CRYSTAL TUI with piped answers) or the MCP server's real tool call.

Expected positions are the CIF's own (tests/data/whole/README.md): ``water_neg.cif`` is water on the cell origin of a
15 Å cube, O at fractional (0, 0, 0.00782), H at (0, 0.05048, 0.96872) and (0, 0.94952, 0.96872); as the file places
them O-H is 15 × √(0.05048² + 0.0391²) = 0.9578 Å for neither H (the H sit across the c face): 14.4334 and 20.2633 Å
(the hand values of ``test_fix_p3b_whole.test_off_writes_the_files_positions``), which is what ``off`` writes, byte for
byte the M_P3 inputs in ``tests/data/whole/base/`` (``water_neg.pwi``, ``water_neg.data``). ``touching`` and
``nearest`` join them (O-H 0.9578 Å). ``pair_far.cif``: two N2 10 Å apart across the c face of a 30 Å cell, 20 Å inside
it: ``nearest`` writes 10 Å (``base/pair_far_nearest.pwi``), ``touching`` 20 Å; margin 8.7 Å joins them
(2 × 0.71 + 8.7 = 10.12 Å).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from test_fix_p3b_whole import (BASE, DATA, MACE_CLI, TIMEOUT, _ase, _env, _same_input, bonds,
                                data_atoms, layer_gaps, pwi_atoms)

WATER = DATA / "water_neg.cif"
PAIR = DATA / "pair_far.cif"
OFF_BONDS = [14.4334, 20.2633]                     # O-H of water_neg.cif as the file places it (by hand, above)
JOINED_BONDS = [0.9578, 0.9578]
READ = {"qe": pwi_atoms, "lammps": data_atoms}
BAD = "must be touching, nearest or off, got 'sometimes'"
SOD = REPO_ROOT / "examples" / "suite" / "1-porous" / "SOD" / "SP" / "SOD_sp.out.xz"


def _options(work, code, **values):
    p = work / ("%s_options.json" % code)
    p.write_text(json.dumps({"schema": "mace.convert-options/1", "code": code, "calc_type": "SP", "values": values}))
    return p


def _folder(work, **keys):
    lines = ["[setup]"] + ["%s = %s" % (k, json.dumps(v)) for k, v in keys.items()]
    (work / "mace-folder.toml").write_text("\n".join(lines) + "\n")


def _clean_env(tmp_path, **setting):
    """``test_fix_p3b_whole``'s environment without the setting's variables and the folder file's pin, then
    ``setting``."""
    env = _env(tmp_path)
    for key in ("MACE_REJOIN", "MACE_REJOIN_MARGIN", "MACE_FOLDER_SETTINGS"):
        env.pop(key, None)
    env.update(setting)
    return env


def _run(tmp_path, cif, code, name, flags=(), folder=None, options=None, **setting):
    """``mace convert --code <code> --batch <cif> --calc-type SP <flags>`` in a folder of its own with the folder file
    and the options file given (``--options-file`` added for the latter) and the variables ``setting``: (process,
    folder); the process is not checked."""
    _ase()
    work = tmp_path / name
    work.mkdir()
    shutil.copyfile(cif, work / Path(cif).name)
    if folder is not None:
        _folder(work, **folder)
    if options is not None:
        flags = tuple(flags) + ("--options-file", _options(work, code, **options).name)
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--code", code, "--batch",
                        Path(cif).name, "--calc-type", "SP", *flags], cwd=str(work), env=_clean_env(tmp_path, **setting),
                       capture_output=True, text=True, timeout=TIMEOUT)
    return p, work


# ---------------------------------------------------------------- (3) the QE/LAMMPS options file
@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_the_options_file_s_rejoin_off_writes_the_file_s_positions(tmp_path, code):
    p, work = _run(tmp_path, WATER, code, "opts", options={"rejoin": "off"})
    assert p.returncode == 0, p.stdout + p.stderr
    assert bonds(READ[code](work)) == pytest.approx(OFF_BONDS, abs=1e-3)
    assert _same_input(work, "water_neg", code)


def test_the_options_file_s_margin_is_read(tmp_path):
    p, work = _run(tmp_path, PAIR, "qe", "margin", options={"rejoin_margin": 8.7})
    assert p.returncode == 0, p.stdout + p.stderr
    assert layer_gaps(pwi_atoms(work)) == pytest.approx([10.0], abs=1e-4)


def test_a_bad_options_file_value_is_refused_naming_the_file(tmp_path):
    p, work = _run(tmp_path, PAIR, "qe", "bad", options={"rejoin": "sometimes"})
    assert p.returncode == 2 and not list(work.glob("*.pwi")), p.stdout + p.stderr
    assert "qe_options.json: rejoin %s" % BAD in p.stderr, p.stderr


def test_save_options_keeps_the_rejoin_flag(tmp_path):
    p, work = _run(tmp_path, WATER, "qe", "save", flags=("--rejoin", "off", "--save-options"))
    assert p.returncode == 0, p.stdout + p.stderr
    saved = json.loads((work / "qe_options.json").read_text())
    assert saved["values"]["rejoin"] == "off", saved
    again, work2 = _run(tmp_path, WATER, "qe", "again", options=saved["values"])
    assert again.returncode == 0 and _same_input(work2, "water_neg", "qe"), again.stderr


# ---------------------------------------------------------------- (4) the folder file
@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_the_folder_file_s_rejoin_off_writes_the_file_s_positions(tmp_path, code):
    p, work = _run(tmp_path, WATER, code, "folder", folder={"rejoin": "off"})
    assert p.returncode == 0, p.stdout + p.stderr
    assert "unknown keys ignored" not in p.stderr, p.stderr
    assert bonds(READ[code](work)) == pytest.approx(OFF_BONDS, abs=1e-3) and _same_input(work, "water_neg", code)


def test_the_folder_file_s_margin_is_read(tmp_path):
    p, work = _run(tmp_path, PAIR, "qe", "fmargin", folder={"rejoin_margin": 8.7})
    assert p.returncode == 0, p.stdout + p.stderr
    assert layer_gaps(pwi_atoms(work)) == pytest.approx([10.0], abs=1e-4)


def test_a_bad_folder_value_is_refused_naming_the_key_and_the_file(tmp_path):
    p, work = _run(tmp_path, PAIR, "qe", "fbad", folder={"rejoin": "sometimes"})
    assert p.returncode == 2 and not list(work.glob("*.pwi")), p.stdout + p.stderr
    assert "setup.rejoin in %s %s" % (work / "mace-folder.toml", BAD) in p.stderr, p.stderr


# ---------------------------------------------------------------- the order, one case per pair
def test_a_flag_wins_over_the_options_file(tmp_path):
    p, work = _run(tmp_path, WATER, "qe", "flag_opts", flags=("--rejoin", "nearest"), options={"rejoin": "off"})
    assert p.returncode == 0, p.stderr
    assert bonds(pwi_atoms(work))[:2] == pytest.approx(JOINED_BONDS, abs=1e-3)


def test_the_options_file_wins_over_the_variable(tmp_path):
    p, work = _run(tmp_path, WATER, "qe", "opts_env", options={"rejoin": "off"}, MACE_REJOIN="nearest")
    assert p.returncode == 0 and _same_input(work, "water_neg", "qe"), p.stderr
    p, work = _run(tmp_path, PAIR, "qe", "opts_env_m", options={"rejoin_margin": 8.7}, MACE_REJOIN_MARGIN="1")
    assert p.returncode == 0 and layer_gaps(pwi_atoms(work)) == pytest.approx([10.0], abs=1e-4), p.stderr


def test_the_variable_wins_over_the_folder_file(tmp_path):
    p, work = _run(tmp_path, WATER, "qe", "env_folder", folder={"rejoin": "nearest"}, MACE_REJOIN="off")
    assert p.returncode == 0 and _same_input(work, "water_neg", "qe"), p.stderr
    p, work = _run(tmp_path, PAIR, "qe", "env_folder_m", folder={"rejoin_margin": 1.0}, MACE_REJOIN_MARGIN="8.7")
    assert p.returncode == 0 and layer_gaps(pwi_atoms(work)) == pytest.approx([10.0], abs=1e-4), p.stderr


def test_the_folder_file_wins_over_the_default(tmp_path):
    p, work = _run(tmp_path, PAIR, "qe", "folder_default", folder={"rejoin": "nearest"})
    assert p.returncode == 0, p.stderr
    assert layer_gaps(pwi_atoms(work)) == pytest.approx([10.0], abs=1e-4)
    assert (next(work.glob("*.pwi"))).read_bytes() == (BASE / "pair_far_nearest.pwi").read_bytes()


def test_explain_defaults_names_the_setting_and_where_it_comes_from(tmp_path):
    p, work = _run(tmp_path, WATER, "qe", "explain", flags=("--explain-defaults",), folder={"rejoin": "off"})
    assert p.returncode == 0, p.stderr
    out = p.stdout + p.stderr
    assert "  Atoms across a cell boundary: off (setup.rejoin in %s)" % (work / "mace-folder.toml") in out, out
    assert "  Contact margin: 2.5 Å (default)" in out, out


# ---------------------------------------------------------------- the CRYSTAL deck: the folder file and the TUI
def _crystal(tmp_path, name, cif, flags=(), folder=None, **setting):
    """``mace convert --batch --cif-dir`` with the hand-off's MOLECULE SP options (``test_fix_p3b_whole``'s), in a
    folder with the folder file given: (process, deck text)."""
    from test_fix_p3b_whole import _crystal_options
    _ase()
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    work = tmp_path / name
    work.mkdir()
    shutil.copyfile(cif, work / Path(cif).name)
    if folder is not None:
        _folder(work, **folder)
    (tmp_path / (name + "-o")).mkdir()
    opts = _crystal_options(tmp_path / (name + "-o"), "MOLECULE")
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--batch", "--cif-dir", str(work),
                        "--options-file", str(opts), *flags], cwd=str(work), env=_clean_env(tmp_path, **setting),
                       capture_output=True, text=True, timeout=TIMEOUT)
    decks = sorted(work.glob("*.d12"))
    return p, (decks[0].read_text() if len(decks) == 1 else None)


def test_the_folder_file_reaches_the_crystal_deck(tmp_path):
    p, folder = _crystal(tmp_path, "folder", WATER, folder={"rejoin": "off"})
    q, flag = _crystal(tmp_path, "flag", WATER, flags=("--rejoin", "off"))
    r, default = _crystal(tmp_path, "default", WATER)
    assert folder is not None and flag is not None and default is not None, p.stderr + q.stderr + r.stderr
    assert folder == flag and folder != default


def test_a_bad_folder_value_refuses_the_crystal_deck_with_the_same_text(tmp_path):
    p, deck = _crystal(tmp_path, "bad", WATER, folder={"rejoin": "sometimes"})
    assert deck is None, p.stdout + p.stderr
    assert "setup.rejoin in %s %s" % (tmp_path / "bad" / "mace-folder.toml", BAD) in p.stdout + p.stderr, p.stderr


# the decks 85a721519 (this package's base) wrote for these piped answers: the 1.1.6 sequence of the CRYSTAL TUI, all
# defaults (diamond), and "n" (not the default settings), Enter (the symmetry), 4 (MOLECULE), then all defaults
# (water_neg, whose H are joined: the two "moved by one cell" lines); sha256 of each deck recorded at that commit
TUI_CASES = [
    (REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif", "",
     "58a93fbec3a17c7f77daf1f8a196e97408d887b89610d9baf2c3c2046b9bd6c1"),
    (WATER, "n\n\n4\n", "7fa1f8c8720be55e25d7a24b5b1106f92bfec80375cec0aff4cd4735b68d2412"),
]


@pytest.mark.parametrize("cif, head, sha", TUI_CASES, ids=["diamond", "water_molecule"])
def test_guard_the_crystal_tui_asks_no_new_question_and_writes_the_base_deck(tmp_path, cif, head, sha):
    """CRT-FIX-P456-fghi B2: piped 1.1.6 answers give the base's deck bytes; no prompt names the setting."""
    import hashlib
    _ase()
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    work = tmp_path / "tui"
    work.mkdir()
    shutil.copyfile(cif, work / cif.name)
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--cif-dir", "."], cwd=str(work),
                       env=_clean_env(tmp_path), input=head + "\n" * 300, capture_output=True, text=True, timeout=TIMEOUT)
    assert p.returncode == 0, p.stdout + p.stderr
    (deck,) = work.glob("*.d12")
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == sha
    prompts = [line for line in p.stdout.splitlines() if line.rstrip().endswith((":", "]", "?"))]
    assert not [line for line in prompts if "rejoin" in line.lower() or "cell boundary" in line.lower()], prompts


# ---------------------------------------------------------------- (7) the workflow spec
def _spec(tmp_path, steps, sequence=("SP",)):
    root = tmp_path / "wf"
    (root / "in").mkdir(parents=True)
    shutil.copyfile(WATER, root / "in" / WATER.name)
    spec = {"version": 2, "inputs": {"type": "cif", "files": ["in/" + WATER.name]}, "sequence": list(sequence),
            "steps": steps}
    (root / "chain.json").write_text(json.dumps(spec, indent=1))
    return root


def _workflow(root, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--spec", "chain.json", *args],
                          cwd=str(root), env=_clean_env(root.parent), capture_output=True, text=True, timeout=TIMEOUT)


def test_a_spec_s_rejoin_on_another_code_s_first_step_is_taken_and_written(tmp_path, monkeypatch):
    _ase()
    root = _spec(tmp_path, {"SP_1": {"code": "qe", "options": {"rejoin": "off"}}})
    p = _workflow(root, "--json")
    assert p.returncode == 0, p.stdout + p.stderr
    p = _workflow(root, "--write-plan", "--json")
    assert p.returncode == 0, p.stdout + p.stderr
    plan = json.loads(Path(json.loads(p.stdout)["plan_file"]).read_text())
    cfg = plan["step_configurations"]["SP_1"]
    assert cfg["options"]["rejoin"] == "off", cfg
    # the launch's conversion: the executor's one writer (mace convert --code qe --batch with the step's options
    # file), here in process with the plan the spec wrote
    for key in ("MACE_REJOIN", "MACE_REJOIN_MARGIN", "MACE_FOLDER_SETTINGS"):
        monkeypatch.delenv(key, raising=False)
    from mace.workflow.executor import WorkflowExecutor
    ex = WorkflowExecutor.__new__(WorkflowExecutor)          # only the conversion: its folder and material names
    ex.outputs_dir = tmp_path / "out"
    ex.create_material_id_from_file = lambda f: Path(f).stem
    plan["input_files"] = {"cif": [str(root / "in" / WATER.name)]}
    WorkflowExecutor._convert_cifs_for_code(ex, plan, "wf1", "qe", "SP", "QE", cfg)
    (pwi,) = (tmp_path / "out" / "wf1" / "step_001_SP" / "water_neg").glob("*.pwi")
    assert pwi.read_bytes() == (BASE / "water_neg.pwi").read_bytes()


def test_a_spec_s_bad_rejoin_and_a_later_step_s_rejoin_are_refused(tmp_path):
    root = _spec(tmp_path, {"SP_1": {"code": "qe", "options": {"rejoin": "sometimes"}}})
    p = _workflow(root, "--json")
    assert p.returncode != 0 and "steps.SP_1.options.rejoin %s" % BAD in p.stdout + p.stderr, p.stdout + p.stderr
    root = _spec(tmp_path / "later", {"OPT_1": {"code": "qe"}, "SP_2": {"code": "qe", "options": {"rejoin": "off"}}},
                 sequence=("OPT", "SP"))
    p = _workflow(root, "--json")
    assert p.returncode != 0 and ("steps.SP_2.options.rejoin: read where the CIF is read, so only on a CIF start's "
                                  "first step") in p.stdout + p.stderr, p.stdout + p.stderr


def test_guard_a_crystal_first_step_s_overrides_carry_rejoin_into_the_conversion(tmp_path):
    root = _spec(tmp_path, {"SP_1": {"overrides": {"rejoin": "off"}}})
    p = _workflow(root, "--write-plan", "--json")
    assert p.returncode == 0, p.stdout + p.stderr
    plan = json.loads(Path(json.loads(p.stdout)["plan_file"]).read_text())
    assert plan["cif_conversion_config"]["rejoin"] == "off"


# ---------------------------------------------------------------- (8) MCP
@pytest.fixture
def mcp(tmp_path):
    from test_mcp_codes import _base_env
    from test_mcp_server import Client
    root = tmp_path / "root"
    root.mkdir()
    env = _base_env(tmp_path)
    env["MACE_FOLDER_SETTINGS"] = "none"
    c = Client(root, "--transport", "builtin", env=env)
    c.initialize()
    yield c, root
    assert c.close() == 0


def _ok(r):
    assert not r["isError"], r["content"][0]["text"]
    return r["structuredContent"]


def test_mcp_setup_code_preview_takes_rejoin(mcp):
    _ase()
    c, root = mcp
    shutil.copyfile(WATER, root / WATER.name)
    sc = _ok(c.call("setup_code_preview", {"code": "qe", "structure": WATER.name, "calc_type": "SP",
                                           "rejoin": "off"}))
    assert "--rejoin off" in sc["command"], sc["command"]
    assert sc["text"] == (BASE / "water_neg.pwi").read_text()
    opts = _ok(c.call("setup_code_options", {"code": "qe", "structure": WATER.name, "calc_type": "SP"}))
    rows = {f["key"]: f for f in opts["fields"]}
    assert "rejoin" in rows and "rejoin_margin" in rows, sorted(rows)


def test_mcp_setup_d12_preview_takes_rejoin(mcp, tmp_path):
    _ase()
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    from test_fix_p3b_whole import _crystal_options
    c, root = mcp
    shutil.copyfile(WATER, root / WATER.name)
    options = json.loads(_crystal_options(tmp_path, "MOLECULE").read_text())
    off = _ok(c.call("setup_d12_preview", {"structure": WATER.name, "options": options, "rejoin": "off"}))
    default = _ok(c.call("setup_d12_preview", {"structure": WATER.name, "options": options}))
    _, flag = _crystal(tmp_path, "flag", WATER, flags=("--rejoin", "off"))
    assert off["decks"][0]["text"] == flag and default["decks"][0]["text"] != flag


def _sod(root):
    import lzma
    (root / "SOD_sp.out").write_bytes(lzma.decompress(SOD.read_bytes()))
    shutil.copyfile(SOD.parent / "SOD_sp.d12", root / "SOD_sp.d12")


def test_mcp_setup_code_preview_takes_the_dispersion_choice(mcp, tmp_path):
    """R456-E-4: SOD_sp (the suite's CRYSTAL HSEsol-3c SP) into QE: QE has no D3 parameters for HSEsol, so the
    hand-off drops the correction (the default, ruling 5) or, with refuse, stops with mace convert's own refusal."""
    _ase()                                         # the QE writer types its masses with ASE
    c, root = mcp
    _sod(root)
    work = tmp_path / "cli"
    work.mkdir()
    _sod(work)
    env = _clean_env(tmp_path)
    cli = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--code", "qe", "--calc-type", "SP",
                          "--batch", "SOD_sp.out", "--handoff-dispersion-drop", "refuse"], cwd=str(work), env=env,
                         capture_output=True, text=True, timeout=TIMEOUT)
    assert cli.returncode == 2, cli.stdout + cli.stderr
    want = cli.stderr.strip().splitlines()[-1]
    r = c.call("setup_code_preview", {"code": "qe", "structure": "SOD_sp.out", "calc_type": "SP",
                                      "dispersion_drop": "refuse"})
    assert r["isError"] and r["content"][0]["text"] == want, (r, want)
    sc = _ok(c.call("setup_code_preview", {"code": "qe", "structure": "SOD_sp.out", "calc_type": "SP",
                                           "dispersion_drop": "drop"}))
    assert "vdw_corr" not in sc["text"]
    opts = _ok(c.call("setup_code_options", {"code": "qe", "structure": "SOD_sp.out", "calc_type": "SP"}))
    row = next(f for f in opts["fields"] if f["key"] == "dispersion_drop")
    assert row["choices"] == ["drop", "refuse"] and row["default"] == "drop" and row["flag"] == "--handoff-dispersion-drop", row
