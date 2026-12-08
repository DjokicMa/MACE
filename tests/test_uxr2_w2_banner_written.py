"""The banner lists what the writer writes for a key left unset (U-308, UXR-CLI-303, INBOX F3-75 option A).

hBN's input gets ``assume_isolated = '2D'`` with nothing set, and every input gets the family and (3D) the primitive
cell: the banner and ``--explain-defaults`` name them through the code's display policies (``DISPLAY_POLICIES``,
G4), never "- (none)". Every case is ``mace_cli`` as a subprocess.
"""
import shutil

from test_cli_code_qe import DIAMOND_CIF, HBN_CIF, _ase, child_env, mace
from test_uxr2_w2_banner_labels import banner


def _run(tmp_path, cif, *extra, stdin="\n" * 12):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(cif, work / cif.name)
    proc = mace(child_env(tmp_path), "convert", "--code", "qe", "--calc-type", "SP", *extra, cif.name, cwd=work,
                stdin=stdin)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return proc.stdout, work


def test_a_slab_banner_lists_its_coulomb_cutoff(tmp_path):
    out, work = _run(tmp_path, HBN_CIF)
    rows = banner(out, "QE")
    assert "    Isolated-system treatment: 2D (slab Coulomb cutoff) · from the structure" in rows, rows
    (pwi,) = work.glob("*.pwi")
    assert "assume_isolated = '2D'" in pwi.read_text(encoding="utf-8")


def test_a_crystal_banner_lists_the_family_and_the_cell(tmp_path):
    rows = banner(_run(tmp_path, DIAMOND_CIF)[0], "QE")
    assert "    Pseudopotentials: PBE v0.4.1 · MACE's default for the functional" in rows, rows
    assert "    Written cell: Primitive · MACE" in rows, rows
    assert not any(r.startswith("    Isolated-system treatment:") for r in rows), rows


def test_explain_defaults_gives_the_written_values(tmp_path):
    out = _run(tmp_path, DIAMOND_CIF, "--explain-defaults", stdin="")[0]
    rows = out.split("QE defaults (value, origin):\n", 1)[1].splitlines()
    assert any(r.startswith("  Written cell: Primitive (") for r in rows), rows
    assert any(r.startswith("  Pseudopotentials: PBE v0.4.1 (") for r in rows), rows
