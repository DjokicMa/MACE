"""`mace opt2cif DIR` reports a properties output as skipped, one line per file, and ends with a count line (U-351).

Before, on the example suite's diamond outputs: "[1/8] Error processing ./diamond_band.out: Unexpected error: Could
not find geometry in output file", the counters of the files that converted run together on one line ("[4/8] [5/8]
[6/8] ..."), then "Conversion completed: / Successful: 4/8 / Failed: 4". A properties run (BAND, DOSS, a map, the
orbitals) prints no geometry: that is expected, not an error. Now each file has its line, a properties output says
"skipped (a properties run has no geometry)" and the summary is "Converted 4, skipped 4", with ", failed N" when an
output that should convert did not (here the first 60 lines of the SCF output). The exit statuses are
test_uxr2_y_converter_statuses.py's.

Every run is `mace_cli opt2cif` as a subprocess on the suite's outputs (unpacked from their .xz).
"""
import lzma
import re
import shutil

import pytest

from helpers import REPO_ROOT, mace_env, run_mace

pytest.importorskip("ase")

DIAMOND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"
SCF = ("OPT/diamond_opt.out.xz", "SP/diamond_sp.out.xz", "FREQ/diamond_freq.out.xz", "CPHF/diamond_cphf.out.xz")
PROPERTIES = ("BAND/diamond_band.out.xz", "DOSS/diamond_doss.out.xz", "CHARGE+POTENTIAL/diamond_charge+potential.out",
              "ORBITALS/diamond_orbitals.out")
SKIPPED = "skipped (a properties run has no geometry)"


def diamond_folder(path, names=SCF + PROPERTIES):
    path.mkdir()
    for rel in names:
        src = DIAMOND / rel
        if src.suffix == ".xz":
            with lzma.open(src) as fh:
                (path / src.name[:-3]).write_bytes(fh.read())
        else:
            shutil.copy(src, path / src.name)
    return path


def opt2cif(tmp_path, folder):
    return run_mace("opt2cif", ".", cwd=folder, env=mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none"),
                    stdin=None)


def test_properties_outputs_are_skipped_one_line_per_file(tmp_path):
    folder = diamond_folder(tmp_path / "dia")
    proc = opt2cif(tmp_path, folder)
    out = proc.stdout
    counted = [ln for ln in out.splitlines() if re.match(r"\[\d+/8\] ", ln)]
    assert len(counted) == 8 and all(len(re.findall(r"\[\d+/8\]", ln)) == 1 for ln in counted), out
    assert sum(ln.endswith(": " + SKIPPED) for ln in counted) == 4, out
    assert sum(" -> " in ln and ln.endswith(".cif") for ln in counted) == 4, out
    assert "Unexpected error" not in out and "Converted 4, skipped 4" in out.splitlines(), out
    assert len(list(folder.glob("*.cif"))) == 4


def test_an_scf_output_that_does_not_convert_is_counted_as_failed(tmp_path):
    folder = diamond_folder(tmp_path / "cut")
    with lzma.open(DIAMOND / "SP" / "diamond_sp.out.xz", "rt") as fh:
        (folder / "cut_sp.out").write_text("".join(fh.readlines()[:60]))
    proc = opt2cif(tmp_path, folder)
    out = proc.stdout
    assert "Converted 4, skipped 4, failed 1" in out.splitlines(), out
    assert sum("cut_sp.out" in ln for ln in out.splitlines() if re.match(r"\[\d+/9\] ", ln)) == 1, out
