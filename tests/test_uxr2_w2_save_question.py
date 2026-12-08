"""The save question says what it writes, and "keep these default settings?" Yes asks nothing more (U-313,
UXR-CLI-314; round 228 item 12 b, without the flip).

(a) A line before the question (not part of it) says what the file changes; the question names the file:
"QE save these options to qe_options.json? [Y/n] " (default Yes, as before), its pattern apart from CRYSTAL's Setup
question. (b) Quantum ESPRESSO: Enter at the defaults gate writes the input with the family the banner names, asking
no pseudopotential question; "n" still reaches it. LAMMPS is not changed. ``mace_cli`` as a subprocess.
"""
import re
import shutil

from mace.codes import cli

from test_cli_code_qe import DIAMOND_CIF, _ase, child_env, mace

LINE = "  Later --batch runs in this folder read %s.\n"


def _run(tmp_path, code, *args, stdin, folder="w"):
    _ase()
    work = tmp_path / folder
    work.mkdir()
    shutil.copy(DIAMOND_CIF, work / DIAMOND_CIF.name)
    proc = mace(child_env(tmp_path), "convert", "--code", code, "--calc-type", "SP", *args, DIAMOND_CIF.name,
                cwd=work, stdin=stdin)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return proc.stdout, work


def test_qe_enter_keeps_the_defaults_and_names_the_file(tmp_path):
    out, work = _run(tmp_path, "qe", stdin="\n" * 12)
    assert "Select QE pseudopotentials" not in out, out[-3000:]
    assert LINE % "qe_options.json" + "QE save these options to qe_options.json? [Y/n] " in out, out[-3000:]
    assert (work / "qe_options.json").is_file()
    (pwi,) = work.glob("*.pwi")
    # the same input as the batch route's defaults: the family the banner names is the one written
    _, batch = _run(tmp_path, "qe", "--batch", stdin="", folder="b")
    (pwb,) = batch.glob("*.pwi")
    assert pwi.read_bytes() == pwb.read_bytes()


def test_qe_n_still_reaches_the_family(tmp_path):
    out, _ = _run(tmp_path, "qe", stdin="\nn\n" + "\n" * 80)
    assert "Select QE pseudopotentials category (1-2) [" in out, out[-3000:]


def test_lammps_names_its_file(tmp_path):
    out, _ = _run(tmp_path, "lammps", stdin="\n" * 12)
    assert LINE % "lammps_options.json" + "LAMMPS save these options to lammps_options.json? [Y/n] " in out


def test_the_pattern_and_crystal_setup():
    rx = cli.axis_regexes("QE")["save"]
    assert re.search(rx, "x\nQE save these options to qe_options.json? [Y/n] ")
    assert re.search(rx, "QE save these options to sub/my opts.json? [Y/n] ")
    assert not re.search(rx, "Save these options for future batch processing? [Y/n] ")
    assert cli._save_prompt("QE", "x.json") == "QE save these options to x.json? [Y/n] "
    assert cli._save_prompt("LAMMPS") == "LAMMPS save these options to lammps_options.json? [Y/n] "
