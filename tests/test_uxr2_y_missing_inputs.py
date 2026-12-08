"""A missing folder or options file is said in one sentence (U-352, U-319's CRYSTAL half).

Before: `mace opt2d12 --directory DIR` on a folder that does not exist ended in a Python traceback
(`FileNotFoundError: ... 'DIR'`); `mace convert --batch` without its options file printed "[ERROR] Error loading
options from cif2d12_options.json: [Errno 2] No such file or directory: ..." and "Please run the script without
--batch to create options file first". Now one line each, on stderr:

    mace opt2d12: DIR: no such folder
    mace convert: --batch needs cif2d12_options.json in this folder (run once without --batch to write it)

The exit statuses are test_uxr2_y_converter_statuses.py's. Every run is `mace_cli` as a subprocess.
"""
import shutil

import pytest

from helpers import REPO_ROOT, mace_env, run_mace

DIAMOND_CIF = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"


def test_opt2d12_on_a_missing_folder_is_one_line(tmp_path):
    proc = run_mace("opt2d12", "--directory", "missingdir", cwd=tmp_path,
                    env=mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none"), stdin=None)
    assert "Traceback" not in proc.stderr, proc.stderr
    assert "mace opt2d12: missingdir: no such folder" in proc.stderr


@pytest.mark.parametrize("form", ["empty", "cif", "cif_dir", "options_file"])
def test_convert_batch_without_its_options_file_is_one_line(tmp_path, form):
    pytest.importorskip("ase")
    folder = tmp_path / "work"
    folder.mkdir()
    args = ["convert", "--batch"]
    name = "cif2d12_options.json"
    if form == "cif":
        shutil.copy(DIAMOND_CIF, folder / DIAMOND_CIF.name)
    elif form == "cif_dir":
        (folder / "cifs").mkdir()
        shutil.copy(DIAMOND_CIF, folder / "cifs" / DIAMOND_CIF.name)
        args += ["--cif_dir", "cifs"]
    elif form == "options_file":
        name = "nosuch.json"
        args += ["--options_file", name]
    proc = run_mace(*args, cwd=folder, env=mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none"), stdin=None)
    line = f"mace convert: --batch needs {name} in this folder (run once without --batch to write it)"
    assert line in proc.stderr, proc.stdout + proc.stderr
    assert "Errno" not in proc.stdout + proc.stderr and "Please run the script" not in proc.stdout
    assert not list(folder.rglob("*.d12"))
