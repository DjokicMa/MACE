"""A structure with moments: the banner prints the moments the input gets (U-312, UXR-CLI-308).

NiO's magnetic CIF writes ``starting_magnetization(1) = 0.1055555556``, ``(2) = -0.1055555556``, ``(3) = 0`` (the
file's ±1.9 μB over nickel's 18 valence electrons of the PseudoDojo family), not the uniform 0.1 the banner named.
Every case is ``mace_cli`` as a subprocess.
"""
import shutil

from test_cli_code_qe import DIAMOND_CIF, REPO_ROOT, _ase, child_env, mace
from test_uxr2_w2_banner_labels import banner

NIO = REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif"


def _run(tmp_path, cif):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(cif, work / cif.name)
    proc = mace(child_env(tmp_path), "convert", "--code", "qe", "--calc-type", "SP", cif.name, cwd=work,
                stdin="\n" * 12)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return banner(proc.stdout, "QE"), work


def test_the_banner_names_the_file_moments(tmp_path):
    rows, work = _run(tmp_path, NIO)
    assert "    Starting magnetization: Ni1 +0.106, Ni2 −0.106, O 0 · from the file's moments" in rows, rows
    assert not any(r.startswith("    Starting magnetization: 0.1") for r in rows), rows
    (pwi,) = work.glob("*.pwi")
    text = pwi.read_text(encoding="utf-8")
    for line in ("starting_magnetization(1) = 0.1055555556", "starting_magnetization(2) = -0.1055555556",
                 "starting_magnetization(3) = 0"):
        assert line in text, text


def test_without_moments_the_uniform_value_stays(tmp_path):
    rows, _ = _run(tmp_path, DIAMOND_CIF)
    assert "    Starting magnetization: 0.1 · MACE (pw.x: 0)" in rows, rows
