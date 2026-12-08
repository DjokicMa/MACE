"""F456-202 (SYMOP-2): the outputs whose ``mace opt2cif --preserve-symmetry`` CIF read back wrong with and without
F456-73's operator loop. Each now reads back to the output's own atoms, or no CIF is written and the export says why
(CrystalOutToCif reads its own file back before keeping it). The reference is the output's own last "CARTESIAN
COORDINATES - PRIMITIVE CELL" block and "DIRECT LATTICE VECTORS CARTESIAN COMPONENTS" (``test_fix_p456b_symop``'s
check, the round-1 corpus sweep's). The four corpus outputs (FIX-P456b's sweep, ``test/`` paths in the names below)
are committed compressed; the NiO one is ``tests/data/handoff_structures/nio_afm_scf_start.out``:

- ``dia_supercell222_freq``: ``FREQ/1_dia_opt_rev1_freq_B3LYP-D3-D3_optimized_supercel222.out``, a 2x2x2 supercell of
  diamond that CRYSTAL still heads "F D 3 M" (no crystallographic block: primitive coordinates in a 60 degree cell);
- ``Ti6O11_C2m_opt``: ``OPT/Ti6O11_mp-559964_sg12_sym_CRYSTAL_OPT_symm_PBE-D3_full.basis.triplezeta_opt_B3LYP-D3-
  D3_optimized.out`` (C2/m);
- ``T7_Pm-3_sp``: ``SP/3,4^2T7_CA_BULK_OPTGEOM_TZ_opt_B3LYP-D3-D3_optimized_rev1_sp_B3LYP-D3-D3_optimized.out``;
- ``T137_Fm-3_sp``: ``SP/3.4^2T137_rev1_sp_B3LYP-D3-D3_optimized.out``;
- ``nio_afm``: R-3m with no crystallographic block.

Ti6O11 and NiO already read back to their outputs' atoms (to 2e-5 A): the sweep's verdicts for them came from its
0.01 A rounding (``_same_atoms``); they stay here as cases the read-back check must keep.
"""
import subprocess
import sys

import pytest

from helpers import REPO_ROOT

pytest.importorskip("ase", reason="the CIF is read back with ase")
pytest.importorskip("spglib", reason="the operators are spglib's table")

DATA = REPO_ROOT / "tests" / "data" / "fix2_p456b"
CASES = {
    "dia_supercell222_freq": DATA / "dia_supercell222_freq.out.xz",
    "Ti6O11_C2m_opt": DATA / "Ti6O11_C2m_opt.out.xz",
    "T7_Pm-3_sp": DATA / "T7_Pm-3_sp.out.xz",
    "T137_Fm-3_sp": DATA / "T137_Fm-3_sp.out.xz",
    "nio_afm": REPO_ROOT / "tests" / "data" / "handoff_structures" / "nio_afm_scf_start.out",
    # SP/Ag2S_mp-2025704_sg11_sym_CRYSTAL_OPT_symm_PBE-D3_full.basis.triplezeta_opt_B3LYP-D3-D3_optimized_sp_B3LYP-
    # D3-D3_optimized.out: its Cartesian block writes Fortran's E-less exponents ("-1.213352918592-100"), which the
    # round-1 sweep could not read; its CIF reads back and must be kept
    "Ag2S_P21m_sp": DATA / "Ag2S_P21m_sp.out.xz",
}
#: the cases whose CIF must be written (they read back at the base)
KEPT = {"Ti6O11_C2m_opt", "nio_afm", "Ag2S_P21m_sp"}


def output_atoms(text):
    """test_fix_p456b_symop.output_atoms, reading a Fortran number with no E before a three-digit exponent."""
    import re
    import numpy as np

    def number(v):
        return float(re.sub(r"(?<=\d)([+-]\d{3})$", r"E\1", v))
    lines = text.splitlines()
    vi = max(i for i, x in enumerate(lines) if "DIRECT LATTICE VECTORS CARTESIAN COMPONENTS" in x)
    cell = np.array([[number(v) for v in x.split()[:3]] for x in lines[vi + 2:vi + 5]])
    ci = max(i for i, x in enumerate(lines) if "CARTESIAN COORDINATES - PRIMITIVE CELL" in x)
    zs, pos = [], []
    for x in lines[ci + 1:]:
        p = x.split()
        if len(p) >= 6 and p[0].isdigit():
            zs.append(int(p[1]) % 100)
            pos.append([number(v) for v in p[3:6]])
        elif zs:
            break
    return cell, np.array(zs), np.array(pos)


def _export(src, tmp_path):
    import lzma
    out = tmp_path / src.name.replace(".xz", "")
    out.write_bytes(lzma.decompress(src.read_bytes()) if src.suffix == ".xz" else src.read_bytes())
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "opt2cif", str(out),
                        "--preserve-symmetry"], cwd=str(tmp_path), capture_output=True, text=True, timeout=300)
    return out.read_text(errors="replace"), sorted(tmp_path.glob("*.cif")), p


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_cif_reads_back_to_the_outputs_atoms_or_is_not_written(case, tmp_path):
    from mace.utils.cif_symbols import read_cif
    text, cifs, p = _export(CASES[case], tmp_path)
    out = " ".join((p.stdout + p.stderr).split())
    if not cifs:
        assert case not in KEPT, out[-2000:]
        assert "do not rebuild the output's atoms" in out and "without --preserve-symmetry" in out, out[-2000:]
        return
    assert len(cifs) == 1, out[-2000:]
    a = read_cif(str(cifs[0]))
    assert _same_atoms(a, *output_atoms(text)), (case, len(a))


def listed_preserve_symmetry(case):
    """The call of the listed-change pin F456-202-preserve-symmetry-read-back: ``case`` (a key of CASES) through
    ``mace opt2cif --preserve-symmetry``: [exit status, CIFs written, whether the CIF reads back to the output's atoms
    (None when none is written), whether the refusal says why]."""
    import tempfile
    from pathlib import Path
    from mace.utils.cif_symbols import read_cif
    with tempfile.TemporaryDirectory(prefix="f456-202-") as tmp:
        text, cifs, p = _export(CASES[case], Path(tmp))
        out = " ".join((p.stdout + p.stderr).split())
        ok = _same_atoms(read_cif(str(cifs[0])), *output_atoms(text)) if len(cifs) == 1 else None
    said = "do not rebuild the output's atoms" in out and "without --preserve-symmetry" in out
    return [p.returncode, len(cifs), ok, said]

def _same_atoms(a, cell, numbers, positions, cutoff=4.5, tol=1e-3):
    """The atoms of each element per volume (1e-4) and every atom's distances to its neighbors within ``cutoff`` those
    of an atom of the same element in the output, within ``tol`` A (``test_fix_p456b_symop.fingerprint`` rounds to
    0.01 A, so two distances on either side of a rounding edge differ there: the round-1 sweep's Ti6O11 and NiO
    verdicts, which read back to 2e-5 A)."""
    import numpy as np
    from ase import Atoms
    from ase.neighborlist import neighbor_list
    ref = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=True)
    a = a.copy()
    a.pbc = True

    def per_volume(x):
        return {int(z): n / abs(x.get_volume()) for z, n in zip(*np.unique(x.numbers, return_counts=True))}

    def lists(x, cut):
        i, d = neighbor_list("id", x, cut)
        return [np.sort(d[i == k]) for k in range(len(x))]

    mine, theirs = per_volume(a), per_volume(ref)
    if set(mine) != set(theirs) or any(abs(mine[z] - theirs[z]) > 1e-4 * theirs[z] for z in theirs):
        return False
    own = list(zip(ref.numbers, lists(ref, cutoff + tol)))
    for z, f in zip(a.numbers, lists(a, cutoff)):
        if not any(zr == z and len(r) >= len(f) and float(np.max(np.abs(r[:len(f)] - f), initial=0.0)) <= tol
                   and all(x >= cutoff - tol for x in r[len(f):]) for zr, r in own):
            return False
    return True
