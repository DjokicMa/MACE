"""`mace convert` does not ask "Use the 'reduced' structure anyway?" for a cell without symmetry-equivalent atoms
(U-339; Upgrading sentence S-24).

Before: for the example suite's hBN (2 atoms, each on its own site of P -6 m 2) and EC (a P1 molecule) every run
printed "WARNING: Asymmetric unit contains all or almost all atoms. ..." with a warning sign and asked the question,
whose answer could not change anything (every atom is its own orbit, so the reduced set is the whole cell).

Now nothing is printed or asked there, and the deck is the one --batch writes from the options the same run saved
(the unattended route, which never asked). Every run is `mace_cli convert` as a subprocess.
"""
import shutil

import pytest

from helpers import REPO_ROOT, mace_env, run_mace

pytest.importorskip("ase")
pytest.importorskip("spglib")

SUITE = REPO_ROOT / "examples" / "suite"
CIFS = {"hBN": SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif",
        "EC": SUITE / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif"}
QUESTION = "Use the 'reduced' structure anyway?"


@pytest.mark.parametrize("name", sorted(CIFS))
def test_no_question_for_a_cell_without_equivalent_atoms(tmp_path, name):
    folder = tmp_path / "ask"
    folder.mkdir()
    shutil.copy(CIFS[name], folder / CIFS[name].name)
    env = mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none")
    proc = run_mace("convert", cwd=folder, env=env, stdin="\n" * 300)
    out = proc.stdout + proc.stderr
    decks = sorted(folder.glob("*.d12"))
    assert proc.returncode == 0 and len(decks) == 1, out
    assert QUESTION not in out
    assert "Asymmetric unit contains all or almost all atoms" not in out and "⚠" not in out
    # the deck --batch writes from the saved answers
    again = tmp_path / "batch"
    again.mkdir()
    shutil.copy(CIFS[name], again / CIFS[name].name)
    shutil.copy(folder / "cif2d12_options.json", again / "cif2d12_options.json")
    batch = run_mace("convert", "--batch", cwd=again, env=env, stdin=None)
    written = sorted(again.glob("*.d12"))
    assert batch.returncode == 0 and len(written) == 1, batch.stdout + batch.stderr
    assert decks[0].read_text() == written[0].read_text()
