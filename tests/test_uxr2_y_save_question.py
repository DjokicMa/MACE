"""`mace convert`'s closing question says what it does (U-313, the CRYSTAL line).

"Save these options for future batch processing? [Y/n]" is now "Save these options to cif2d12_options.json? Later
--batch runs in this folder use them. [Y/n]" (the options file it writes; default Yes as before). GUI Setup knows the
question by its pattern (mace/gui/setup.py KNOWN_QUESTIONS), which matches the new text.

The run is `mace_cli` as a subprocess on the example suite's diamond CIF.
"""
import json
import re
import shutil

import pytest

from helpers import REPO_ROOT, mace_env, run_mace

pytest.importorskip("ase")

DIAMOND_CIF = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
QUESTION = "Save these options to cif2d12_options.json? Later --batch runs in this folder use them. [Y/n] "


def test_the_save_question_names_its_file_and_setup_knows_it(tmp_path):
    folder = tmp_path / "here"
    folder.mkdir()
    shutil.copy(DIAMOND_CIF, folder / DIAMOND_CIF.name)
    proc = run_mace("convert", cwd=folder, env=mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none"),
                    stdin="\n" * 300)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert QUESTION in proc.stdout and "future batch processing" not in proc.stdout
    assert json.loads((folder / "cif2d12_options.json").read_text())
    from mace.gui import setup
    assert [p for p in setup.KNOWN_QUESTIONS["cif2d12"] if re.search(p, QUESTION)], setup.KNOWN_QUESTIONS["cif2d12"]


def test_another_options_file_is_named_with_its_flag(tmp_path):
    """--options-file names another file (GUI Setup passes a path with folders, which may hold spaces): the question
    says which flag reads it back, and Setup's pattern still knows it."""
    folder = tmp_path / "with space"
    folder.mkdir()
    shutil.copy(DIAMOND_CIF, folder / DIAMOND_CIF.name)
    target = folder / "my answers.json"
    proc = run_mace("convert", "--options-file", str(target), cwd=folder,
                    env=mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none"), stdin="\n" * 300)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    question = (f"Save these options to {target}? Later --batch runs with --options-file {target} use them. "
                "[Y/n] ")
    assert question in proc.stdout and target.is_file()
    from mace.gui import setup
    assert [p for p in setup.KNOWN_QUESTIONS["cif2d12"] if re.search(p, question)], setup.KNOWN_QUESTIONS["cif2d12"]
