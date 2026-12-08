"""The defaults banner and ``--explain-defaults`` print a choice by its label (U-307, UXR-CLI-302).

The menu position ("1 - 3D", "Hybrid 4 - HSE06") belongs to the menu, which the user has not seen when the banner
prints; the tier menus keep their 0-based numbers. Every case is ``mace_cli`` as a subprocess.
"""
import re
import shutil

from test_cli_code_qe import DIAMOND_CIF, HBN_CIF, _ase, child_env, mace

#: a row whose value starts with a menu position (with a group's short name before it)
POSITION = re.compile(r"^\s+[^:]+: (?:[A-Za-z()3 -]+ )?\d+ - ")


def banner(out, label):
    head = "%s settings MACE sets or you changed:\n" % label
    assert head in out, out[-3000:]
    return out.split(head, 1)[1].split("%s keep these default settings?" % label, 1)[0].splitlines()


def _run(tmp_path, code, kind, cif, *extra, stdin="\n" * 12):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(cif, work / cif.name)
    proc = mace(child_env(tmp_path), "convert", "--code", code, "--calc-type", kind, *extra, cif.name, cwd=work,
                stdin=stdin)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return proc.stdout


def test_qe_banner_rows_name_the_choice_only(tmp_path):
    rows = banner(_run(tmp_path, "qe", "OPT", DIAMOND_CIF), "QE")
    assert [r for r in rows if POSITION.match(r)] == []
    assert any(r.startswith("    Periodic directions written: 3D · ") for r in rows), rows
    assert any(r.startswith("    Wavefunction cutoff: Family hint: ") for r in rows), rows
    assert any(r.startswith("    k-point mesh: Automatic from the cell (") for r in rows), rows
    assert any(r.startswith("    SCF tolerances: Standard (") for r in rows), rows
    assert any(r.startswith("    What to optimize: Atoms only · ") for r in rows), rows


def test_lammps_banner_rows_name_the_choice_only(tmp_path):
    rows = banner(_run(tmp_path, "lammps", "MD", DIAMOND_CIF), "LAMMPS")
    assert [r for r in rows if POSITION.match(r)] == []
    assert "    Thermostat: Langevin (stochastic) · MACE" in rows, rows
    assert "    Initial velocities: Maxwell-Boltzmann (gaussian) · MACE (LAMMPS: Uniform)" in rows, rows


def test_explain_defaults_names_the_choice_only(tmp_path):
    out = _run(tmp_path, "qe", "SP", HBN_CIF, "--explain-defaults", stdin="")
    rows = out.split("QE defaults (value, origin):\n", 1)[1].splitlines()
    assert [r for r in rows if POSITION.match(r)] == []
    assert any(r.startswith("  Functional: HSE06 (") for r in rows), rows
    assert any(r.startswith("  Periodic directions written: 2D (") for r in rows), rows
    assert any(r.startswith("  SCF tolerances: Standard (") for r in rows), rows
