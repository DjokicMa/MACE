"""`mace convert`'s custom path: the "DEFAULT SYMMETRY SETTINGS" screen says what is used (U-338).

The screen said "Origin choice: ALTERNATE - Force alternate origin (ITA Origin 1)" and accepting it stored
"origin_choice": "ALTERNATE" in cif2d12_options.json, a key the deck writer never reads (it reads the origin
setting, AUTO by default: the origin follows the CIF's atom positions). The screen now names AUTO, the saved
options carry no "origin_choice", and the deck is the one the old options file writes.

Every run is `mace_cli` as a subprocess on the example suite's diamond CIF.
"""
import json
import re
import shutil

import pytest

from helpers import REPO_ROOT, mace_env, run_mace

pytest.importorskip("ase")
pytest.importorskip("spglib")

DIAMOND_CIF = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain(proc):
    return ANSI.sub("", proc.stdout + proc.stderr)


def test_the_default_symmetry_screen_names_the_origin_that_is_used(tmp_path):
    folder = tmp_path / "ask"
    folder.mkdir()
    shutil.copy(DIAMOND_CIF, folder / DIAMOND_CIF.name)
    env = mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none")
    # "n" at the first screen takes the custom path; Enter accepts the default symmetry settings and the rest
    proc = run_mace("convert", cwd=folder, env=env, stdin="n\n" + "\n" * 300)
    out = plain(proc)
    decks = sorted(folder.glob("*.d12"))
    assert proc.returncode == 0 and len(decks) == 1, out
    screen = out.split("DEFAULT SYMMETRY SETTINGS", 1)[1].split("Use these default symmetry settings?", 1)[0]
    assert "Origin choice: AUTO - as the CIF's atom positions determine it" in screen, screen
    assert "ALTERNATE" not in screen and "Force alternate origin" not in screen
    saved = json.loads((folder / "cif2d12_options.json").read_text())
    assert "origin_choice" not in saved, saved
    # the options file as 1.1.6 saved it (the unread key in it) writes the same deck
    old = tmp_path / "old"
    old.mkdir()
    shutil.copy(DIAMOND_CIF, old / DIAMOND_CIF.name)
    (old / "cif2d12_options.json").write_text(json.dumps(dict(saved, origin_choice="ALTERNATE"), indent=2))
    batch = run_mace("convert", "--batch", cwd=old, env=env, stdin=None)
    written = sorted(old.glob("*.d12"))
    assert batch.returncode == 0 and len(written) == 1, plain(batch)
    assert written[0].name == decks[0].name and written[0].read_bytes() == decks[0].read_bytes()
