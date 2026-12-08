"""The exit statuses of CRYSTAL's converters follow the rule: 2 for a wrong use or a refusal, 1 for a failure while
working, 0 when the work was done (Upgrading sentence S-20c; each status before the arrow was measured at 1.1.6 and
before this change).

    mace opt2cif DIR, an output that should convert failed       0 -> 1
    mace opt2cif DIR, only properties outputs (skipped)          0 -> 0
    mace opt2cif DIR, the suite's diamond outputs (4 + 4)        0 -> 0
    mace opt2cif in a folder with no output                      0 -> 2
    mace convert --batch without its options file (four forms)   1 -> 2
    mace opt2d12 --directory on a missing folder                 1 -> 2 (1.1.6 and before: a traceback)

Every run is `mace_cli` as a subprocess; the folders are test_uxr2_y_opt2cif.py's and test_uxr2_y_missing_inputs.py's.
"""
import lzma
import shutil

import pytest

from helpers import REPO_ROOT, mace_env, run_mace
from test_uxr2_y_opt2cif import DIAMOND, PROPERTIES, diamond_folder

DIAMOND_CIF = DIAMOND / "OPT" / "diamond_opt.cif"


def status(tmp_path, folder, *args):
    proc = run_mace(*args, cwd=folder, env=mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none"), stdin=None)
    return proc.returncode, proc.stdout + proc.stderr


def test_opt2cif_statuses(tmp_path):
    pytest.importorskip("ase")
    rc, out = status(tmp_path, diamond_folder(tmp_path / "all"), "opt2cif", ".")
    assert rc == 0, out
    rc, out = status(tmp_path, diamond_folder(tmp_path / "props", PROPERTIES), "opt2cif", ".")
    assert rc == 0 and "Converted 0, skipped 4" in out, out
    cut = diamond_folder(tmp_path / "cut")
    with lzma.open(DIAMOND / "SP" / "diamond_sp.out.xz", "rt") as fh:
        (cut / "cut_sp.out").write_text("".join(fh.readlines()[:60]))
    rc, out = status(tmp_path, cut, "opt2cif", ".")
    assert rc == 1 and "failed 1" in out, out
    empty = tmp_path / "empty"
    empty.mkdir()
    rc, out = status(tmp_path, empty, "opt2cif", ".")
    assert rc == 2 and "No CRYSTAL output files found in ." in out, out


@pytest.mark.parametrize("form", ["empty", "cif", "cif_dir", "options_file"])
def test_convert_batch_without_its_options_file_is_status_2(tmp_path, form):
    pytest.importorskip("ase")
    folder = tmp_path / "work"
    folder.mkdir()
    args = ["convert", "--batch"]
    if form == "cif":
        shutil.copy(DIAMOND_CIF, folder / DIAMOND_CIF.name)
    elif form == "cif_dir":
        (folder / "cifs").mkdir()
        shutil.copy(DIAMOND_CIF, folder / "cifs" / DIAMOND_CIF.name)
        args += ["--cif_dir", "cifs"]
    elif form == "options_file":
        args += ["--options_file", "nosuch.json"]
    rc, out = status(tmp_path, folder, *args)
    assert rc == 2, out


def test_opt2d12_on_a_missing_folder_is_status_2(tmp_path):
    rc, out = status(tmp_path, tmp_path, "opt2d12", "--directory", "missingdir")
    assert rc == 2, out
