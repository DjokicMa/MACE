"""A fractional coordinate a few ulps from 0 or 1 is written 0.0000000000 in a deck (FIXCI2 row 2).

The QE CrI3 example CIFs hold an iodine at x = -6e-17. Read back through ASE, it became 1 - 1e-16 on AMD
(the deck said 1.0000000000) and 0.0 on Intel (0.0000000000): the corpus golden item_01 cases of both CIFs
failed on GitHub's runner only. The deck writer now writes a periodic fraction that prints as 1.0000000000
or -0.0000000000 as 0.0000000000, on every CPU."""
import pytest

from helpers import REPO_ROOT, mace_env, run_mace
from mace.codes.crystal.d12.NewCifToD12 import periodic_fraction_text

CIF = (REPO_ROOT / "examples" / "suite" / "qe" / "3-slab-2d" / "CrI3" / "MAGNETIC" / "CrI3" / "FM"
       / "CrI3_dft_qe_sp_PBE_pdnc04_FM.final.cif")


@pytest.mark.parametrize("value, text", [
    (0.9999999999999998, "0.0000000000"), (0.99999999996, "0.0000000000"), (1.0, "0.0000000000"),
    (-6.467e-17, "0.0000000000"), (-1e-12, "0.0000000000"), (0.0, "0.0000000000"),
    (0.3180000000000001, "0.3180000000"), (0.9999999999, "0.9999999999"), (0.6666666667, "0.6666666667"),
    (-0.25, "-0.2500000000"), (1.25, "1.2500000000"),
])
def test_periodic_fraction_text(value, text):
    assert periodic_fraction_text(value) == text


def test_slab_deck_writes_no_one_and_no_negative_zero(tmp_path):
    """The CrI3 slab with its two iodines at x = 1 - 2e-14 and x = -2e-14 (on every CPU what the CIF's
    -6e-17 became on some): both are written 0.0000000000 by `mace convert` (defaults)."""
    pytest.importorskip("ase")
    text = CIF.read_text(encoding="utf-8")
    assert text.count("-6.467004657784516e-17") == 1 and text.count("-3.233502328892258e-17") == 1
    text = text.replace("-6.467004657784516e-17", "0.99999999999998").replace(
        "-3.233502328892258e-17", "-0.00000000000002")
    (tmp_path / "cif").mkdir()
    (tmp_path / "cif" / "CrI3.cif").write_text(text, encoding="utf-8")
    proc = run_mace("convert", "--cif_dir", "cif", "--output_dir", "out", cwd=tmp_path,
                    env=mace_env(tmp_path, USER="tester"), stdin="\n" * 300, timeout=290)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    decks = sorted((tmp_path / "out").glob("*.d12"))
    assert len(decks) == 1, decks
    lines = decks[0].read_text(encoding="utf-8").splitlines()
    assert lines[1] == "SLAB", lines[:3]
    atoms = [ln.split() for ln in lines[5:5 + int(lines[4])]]
    assert len(atoms) == 8 and all(a[4] == "Biso" for a in atoms), atoms
    fractions = [a[k] for a in atoms for k in (1, 2)]
    assert "1.0000000000" not in fractions and "-0.0000000000" not in fractions, atoms
    iodine_x = sorted(a[1] for a in atoms if a[-1] == "I")
    assert iodine_x == ["0.0000000000", "0.0000000000", "0.3180000000", "0.3180000000",
                        "0.6820000000", "0.6820000000"], atoms
