"""MAG-d row 6: ``mace convert --code qe --explain-defaults`` gains the lines of Magnetic order (MAG-SPEC §6.1) only
for a structure the question is asked about, or with an order set, right after Spin polarized; a structure without a
magnetic site keeps today's text; LAMMPS's row reads its grayed reason. ``mace_cli`` as a subprocess."""
import pytest

from mace.magnetic import texts
from test_cli_code_qe import DIAMOND_CIF, child_env, mace
from test_mag_b_study import NIO_CIF

SPIN = "  Spin polarized: "


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")


def _explain(tmp_path, *args, code="qe", cif=None):
    work = tmp_path / "w"
    work.mkdir(exist_ok=True)
    if cif is None:
        (work / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
        cif = "NiO.cif"
    else:
        (work / cif.name).write_bytes(cif.read_bytes())
        cif = cif.name
    p = mace(child_env(tmp_path), "convert", "--code", code, "--calc-type", "SP", "--explain-defaults", cif, *args,
             cwd=work)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-2000:])
    assert sorted(x.name for x in work.iterdir()) == [cif]
    return p.stdout.splitlines()


def _after_spin(lines, n):
    at = next(i for i, ln in enumerate(lines) if ln.startswith(SPIN))
    return lines[at + 1:at + 1 + n]


def test_nio_unset_names_the_starting_moments(tmp_path):
    lines = _explain(tmp_path)
    assert _after_spin(lines, 2) == ["  Magnetic order: Not set (spin-polarized, no starting pattern)",
                                     "  Starting moments: Ni 2 μB (MACE's table: high-spin Ni2+); O not magnetic"]


def test_nio_with_an_order(tmp_path):
    lines = _explain(tmp_path, "--magnetic-order", "antiferromagnetic", "--magnetic-pick", "AFM-1")
    assert _after_spin(lines, 3) == ["  Magnetic order: Antiferromagnetic (user)",
                                     "  Search in: This cell (default)",
                                     "  Orderings: AFM-1 (user: --magnetic-pick)"]


def test_diamond_has_no_magnetic_line(tmp_path):
    lines = _explain(tmp_path, cif=DIAMOND_CIF)
    assert not [ln for ln in lines if "agnetic order" in ln or "Starting moments" in ln]


def test_lammps_reads_the_grayed_reason(tmp_path):
    lines = _explain(tmp_path, code="lammps")
    assert "  Magnetic order: - (%s)" % texts.GRAYED_LAMMPS in lines
