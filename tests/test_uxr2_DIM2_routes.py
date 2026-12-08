"""Route parity of the detected dimensionality (UXR2-DIM2 row 4; rounds 67, 68: a difference between routes is a
defect).

The suite's hBN.cif (a slab with its vacuum along c) through every route that converts a CIF for CRYSTAL, each
answered with nothing about the dimensionality: the first deck is a SLAB deck, as ``mace convert`` writes it (DIM1:
``NewCifToD12.detected_kind``, the rule ``--code qe`` and ``--code lammps`` read):

- ``mace workflow --spec``: the plan's CIF conversion settings (``run_mace.create_quick_workflow_plan``, which named
  ``"dimensionality": "CRYSTAL"`` as 1.1.6 did), converted by the launch's ``mace convert --batch`` command;
- MCP ``setup_d12_preview`` and ``setup_d12_write`` over stdio, with a template that names no dimensionality;
- ``mace convert --code qe``: the same count of periodic directions (2) in its run record;
- GUI Setup's preview with nothing answered, which is the command line's own deck (round 267): the same geometry
  lines as ``mace convert`` with Enter at its defaults screen.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT

HBN = REPO_ROOT / "examples" / "suite" / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"
GUI_DIR = Path(__file__).resolve().parent / "gui"


def _env(tmp_path):
    (tmp_path / "home").mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME",
                                                            "PYTHONPATH")}
    env.update(MACE_NO_BANNER="1", MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", HOME=str(tmp_path / "home"))
    return env


def _mace(tmp_path, cwd, *args, answers=""):
    return subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), *args], cwd=str(cwd), input=answers,
                          capture_output=True, text=True, timeout=600, env=_env(tmp_path))


def _folder(tmp_path, name):
    folder = tmp_path / name
    folder.mkdir()
    shutil.copyfile(HBN, folder / HBN.name)
    return folder


def _geometry(deck_text):
    """The deck's kind and geometry lines, down to its last atom (a 3D deck has its origin line before its group)."""
    lines = [x.strip() for x in deck_text.splitlines()]
    k = 5 if lines[1] == "CRYSTAL" else 4
    return lines[1:k + 1 + int(lines[k])]


def _cli_deck(tmp_path):
    """The deck mace convert writes for hBN.cif with Enter at its defaults screen."""
    folder = _folder(tmp_path, "cli")
    p = _mace(tmp_path, folder, "convert", answers="\n" * 40)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    decks = sorted(folder.glob("*.d12"))
    assert len(decks) == 1, decks
    return decks[0].read_text()


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")


def test_mace_convert_writes_a_slab_deck(tmp_path):
    assert _geometry(_cli_deck(tmp_path))[0] == "SLAB"


def test_the_spec_route_writes_a_slab_deck(tmp_path):
    folder = _folder(tmp_path, "in")
    (tmp_path / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "cif", "directory": "in"},
                                                    "template": "basic_opt"}))
    p = _mace(tmp_path, tmp_path, "workflow", "--spec", "spec.json", "--write-plan", "--json")
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    plan = json.loads(Path(json.loads(p.stdout)["plan_file"]).read_text())
    (tmp_path / "cfg.json").write_text(json.dumps(plan["cif_conversion_config"]))
    out = tmp_path / "step_001_OPT"
    # the launch's conversion command (executor.convert_cifs_with_config)
    q = subprocess.run([sys.executable, str(REPO_ROOT / "Crystal_d12" / "NewCifToD12.py"), "--batch", "--options_file",
                        str(tmp_path / "cfg.json"), "--cif_dir", str(folder), "--output_dir", str(out)],
                       capture_output=True, text=True, timeout=600, env=_env(tmp_path))
    assert q.returncode == 0, (q.stdout + q.stderr)[-3000:]
    decks = sorted(out.glob("*.d12"))
    assert len(decks) == 1 and _geometry(decks[0].read_text())[0] == "SLAB", [d.name for d in decks]


def test_mcp_setup_d12_preview_and_write_give_a_slab_deck(tmp_path):
    import test_mcp_server as M
    root = _folder(tmp_path, "root")
    c = M.Client(root, "--transport", "builtin")
    c.initialize()
    try:
        r = c.call("setup_d12_preview", {"structure": HBN.name, "template": "standard_dft_opt"})
        assert not r["isError"], r
        decks = r["structuredContent"]["decks"]
        assert len(decks) == 1 and _geometry(decks[0]["text"])[0] == "SLAB", decks
        preview = _geometry(decks[0]["text"])
        w = c.call("setup_d12_write", {"structure": HBN.name, "template": "standard_dft_opt"})
        assert not w["isError"], w
    finally:
        assert c.close() == 0
    written = sorted(root.glob("*.d12"))
    assert len(written) == 1 and _geometry(written[0].read_text()) == preview, [x.name for x in written]


def _periodicity(record):
    if isinstance(record, dict):
        if isinstance(record.get("periodicity"), int):
            return record["periodicity"]
        for value in record.values():
            found = _periodicity(value)
            if found is not None:
                return found
    return None


def test_quantum_espresso_reads_the_same_periodic_directions(tmp_path):
    folder = _folder(tmp_path, "qe")
    p = _mace(tmp_path, folder, "convert", "--code", "qe", "--batch", HBN.name)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    records = sorted(folder.glob("*.mace.json"))
    assert len(records) == 1, sorted(x.name for x in folder.iterdir())
    assert _periodicity(json.loads(records[0].read_text())) == 2
    from mace.codes.crystal.d12.NewCifToD12 import detected_kind
    assert detected_kind(str(folder / HBN.name))[0] == "SLAB"


@pytest.mark.gui
def test_gui_setup_previews_the_command_lines_slab_deck(tmp_path):
    """GUI Setup's preview at hBN.cif with nothing answered (round 267: the converter's own deck first) is the deck
    mace convert writes with Enter: a SLAB deck with the same geometry lines. Setup's own vacuum setting
    (structure.vacuumGap) reaches only its P1 fallback, where the converter refuses a file."""
    if str(GUI_DIR) not in sys.path:
        sys.path.insert(0, str(GUI_DIR))
    import guiharness as H
    import p4util as U
    cli = _geometry(_cli_deck(tmp_path))
    root = _folder(tmp_path, "served")
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
    try:
        st, _, r = U.post(base, "api/setup/run", {"source": {"path": HBN.name}, "calc_type": "OPT", "answers": {},
                                                  "patches": {}, "preview": True, "wait": 300}, timeout=400)
    finally:
        proc.terminate()
        proc.wait(timeout=15)
    assert st == 200 and r.get("deck"), r
    assert _geometry(r["deck"]) == cli, (r["deck"][:600], cli)
