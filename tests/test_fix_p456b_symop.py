"""FIX-P456b F456-73: ``mace opt2cif --preserve-symmetry`` writes the space group's symmetry operators, so the CIF
reads back to the output's own atoms.

Each case is a committed CRYSTAL output; the reference is the output's own last "CARTESIAN COORDINATES - PRIMITIVE
CELL" block and "DIRECT LATTICE VECTORS CARTESIAN COMPONENTS (ANGSTROM)" (every atom of the cell as CRYSTAL built
it). The CIF is read back by MACE's reader (``mace.utils.cif_symbols.read_cif``, which expands the operator loop) and
compared with it: the same composition and atoms per volume, and every atom's sorted neighbor distances (to 4.5 A,
0.01 A) those of an atom of the same element in the output. The coordinate branches of ``write_cif_file``:
crystallographic coordinates of a centered cell (diamond, Fd-3m, origin choice 2 after CRYSTAL's "SHIFT OF THE
ORIGIN"; a carbon R-3m cell on hexagonal axes) and the primitive cell's coordinates of a P lattice (TiSe, Pnma). The
two added outputs are corpus files, compressed: ``test/OPT/2_dia2_opt_BULK_OPTGEOM.out`` and
``test/SP/TiSe_mp-571651_sg62_sym_CRYSTAL_OPT_symm_PBE-D3_full.basis.triplezeta_opt_B3LYP-D3-D3_optimized_sp_B3LYP-
D3-D3_optimized.out``. The corpus sweep of the hand-off (118 3D outputs) is the wider check.

Before F456-73 the file had no operator loop: for diamond MACE's own reader then expanded the symbol in the other
origin choice and built 16 atoms per 8 (asserted below as the file's ``before``): the listed change SYMOP.
"""
import lzma
import shutil
import subprocess
import sys

import numpy as np
import pytest

from helpers import REPO_ROOT

pytest.importorskip("ase", reason="the CIF is read back with ase")
pytest.importorskip("spglib", reason="the operators are spglib's table")

MACE_CLI = REPO_ROOT / "mace_cli"
DATA = REPO_ROOT / "tests" / "data" / "fix_p456b"
CASES = {
    "diamond-Fd-3m": REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.out.xz",
    "dia2-R-3m": DATA / "dia2_R-3m_opt.out.xz",
    "TiSe-Pnma": DATA / "TiSe_Pnma_sp.out.xz",
}


def output_atoms(text):
    lines = text.splitlines()
    vi = max(i for i, x in enumerate(lines) if "DIRECT LATTICE VECTORS CARTESIAN COMPONENTS" in x)
    cell = np.array([[float(v) for v in x.split()[:3]] for x in lines[vi + 2:vi + 5]])
    ci = max(i for i, x in enumerate(lines) if "CARTESIAN COORDINATES - PRIMITIVE CELL" in x)
    zs, pos = [], []
    for x in lines[ci + 1:]:
        p = x.split()
        if len(p) >= 6 and p[0].isdigit():
            zs.append(int(p[1]) % 100)
            pos.append([float(v) for v in p[3:6]])
        elif zs:
            break
    return cell, np.array(zs), np.array(pos)


def fingerprint(cell, numbers, positions):
    from ase import Atoms
    from ase.neighborlist import neighbor_list
    a = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=True)
    i, d = neighbor_list("id", a, 4.5)
    shells = {}
    for k in range(len(a)):
        shells.setdefault(int(numbers[k]), set()).add(tuple(np.round(np.sort(d[i == k]), 2)))
    return shells, abs(a.get_volume()) / len(a)


def export(case, tmp_path):
    src = CASES[case]
    out = tmp_path / src.name.replace(".xz", "")
    out.write_bytes(lzma.decompress(src.read_bytes()) if src.suffix == ".xz" else src.read_bytes())
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "opt2cif", str(out), "--preserve-symmetry"],
                       cwd=str(tmp_path), capture_output=True, text=True, timeout=300)
    cifs = sorted(tmp_path.glob("*.cif"))
    assert p.returncode == 0 and len(cifs) == 1, p.stdout[-2000:] + p.stderr[-2000:]
    return out.read_text(errors="replace"), cifs[0]


def same_atoms(cif, text):
    from mace.utils.cif_symbols import read_cif
    a = read_cif(str(cif))
    ref, ref_vol = fingerprint(*output_atoms(text))
    got, vol = fingerprint(a.cell, a.numbers, a.positions)
    return set(got) == set(ref) and all(got[z] <= ref[z] for z in got) and abs(vol - ref_vol) < 1e-3 * ref_vol, len(a)


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_exported_cif_lists_the_operators_and_reads_back_to_the_outputs_atoms(case, tmp_path):
    text, cif = export(case, tmp_path)
    body = cif.read_text()
    assert "_space_group_symop_operation_xyz" in body, body
    ops = body.split("_space_group_symop_operation_xyz\n", 1)[1].split("\n\n", 1)[0].splitlines()
    from mace.utils.setting import deck_hall, operators
    import re
    number = int(re.search(r"_space_group_IT_number\s+(\d+)", body).group(1))
    assert len(ops) == len(operators(deck_hall(number))) and ops[0].strip() == "'x,y,z'", ops[:3]
    ok, n = same_atoms(cif, text)
    assert ok, (case, n)


def test_before_the_loop_the_diamond_file_read_back_wrong(tmp_path):
    """The file without its loop (1.1.6's): MACE's reader expands Fd-3m in origin choice 1 and builds 16 atoms in the
    cell of 8, so the loop is what makes the file right (the listed change's ``before``)."""
    text, cif = export("diamond-Fd-3m", tmp_path)
    body = cif.read_text()
    k = body.index("loop_\n_space_group_symop_operation_xyz")
    old = tmp_path / "old.cif"
    old.write_text(body[:k] + body[body.index("\n\n", k) + 2:])
    ok, n = same_atoms(old, text)
    assert not ok and n == 16, n
    assert same_atoms(cif, text) == (True, 8)


def listed_read_back(case):
    """The call of the listed-change pin SYMOP (tests/data/listed_changes/SYMOP.json): ``case`` (a key of CASES)
    exported with ``mace opt2cif --preserve-symmetry`` and read back by MACE's reader: [the atoms it builds, whether
    they are the output's own atoms]. Without the operator loop the diamond file gave [16, False] (the test above)."""
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory(prefix="symop-") as tmp:
        text, cif = export(case, Path(tmp))
        ok, n = same_atoms(cif, text)
    return [int(n), bool(ok)]
