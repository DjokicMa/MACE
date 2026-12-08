"""What a question prints after a wrong answer (U-309, UXR-CLI-305; the QE, LAMMPS and ``mace next`` half).

One form: "Enter a number from 1 to 4." at a list, "Enter y or n." at a yes/no question, "<label> must be <what>
(you typed '<answer>')." at a value; never an option key. ``coerce``'s own text (flags, options files, MCP, the form)
is unchanged: a wrong flag value prints the refusal it printed before. ``mace_cli`` as a subprocess.
"""
import shutil

from test_cli_code_qe import DIAMOND_CIF, HBN_CIF, _ase, child_env, mace


def _run(tmp_path, cif, stdin, *extra, code="qe"):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(cif, work / cif.name)
    return mace(child_env(tmp_path), "convert", "--code", code, "--calc-type", "SP", *extra, cif.name, cwd=work,
                stdin=stdin)


def test_a_list(tmp_path):
    p = _run(tmp_path, DIAMOND_CIF, "9\n" + "\n" * 12)
    assert p.returncode == 2 and "piped answer was refused" in p.stderr, p.stderr[-3000:]
    assert "Enter a number from 1 to 4.\n" in p.stdout, p.stdout[-3000:]
    assert "type one of" not in p.stdout


def test_a_gate(tmp_path):
    p = _run(tmp_path, DIAMOND_CIF, "\nx\n" + "\n" * 12)
    assert p.returncode == 2 and "piped answer was refused" in p.stderr, p.stderr[-3000:]
    assert "Enter y or n.\n" in p.stdout, p.stdout[-3000:]
    assert "type y or n" not in p.stdout


def test_a_value_names_its_label(tmp_path):
    p = _run(tmp_path, HBN_CIF, "\nn\ny\n" + "\n" * 80)
    assert p.returncode == 2 and "piped answer was refused" in p.stderr, p.stderr[-3000:]
    assert "Vacuum must be a number (you typed 'y').\n" in p.stdout, p.stdout[-3000:]
    assert "'qe.vacuum'" not in p.stdout


def test_a_lammps_list(tmp_path):
    p = _run(tmp_path, DIAMOND_CIF, "\n7\n" + "\n" * 12, code="lammps")
    assert p.returncode == 2 and "piped answer was refused" in p.stderr, p.stderr[-3000:]
    assert "Enter a number from 1 to 2.\n" in p.stdout, p.stdout[-3000:]


def test_a_flag_keeps_its_refusal(tmp_path):
    p = _run(tmp_path, HBN_CIF, "", "--batch", "--qe-vacuum", "y")
    assert p.returncode == 2
    assert "'qe.vacuum' must be a number, not 'y'" in p.stderr, p.stderr
