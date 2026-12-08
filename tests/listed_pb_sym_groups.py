"""The adapter of the listed-change pin PB-SYM-lowdim-groups (tests/data/listed_changes/): a structure file's
MOLECULE deck as [keyword, group, [[Z, x, y, z], ...]] with the hand-off's SP options and nothing else set, so
the pin shows what a user gets by default."""
import contextlib
import io
import tempfile
from pathlib import Path


def molecule_deck(text, **options):
    import pytest
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    from mace.codes.crystal import handoff_in
    from mace.codes.crystal.d12 import NewCifToD12
    from mace.core.calculation import CalculationSpec
    from mace.methods import dft
    calc = CalculationSpec(method=dft.descriptor("HSE06-D3"), calc_type="SP", code="crystal", settings={})
    opts = dict(handoff_in.options_for(calc, "MOLECULE"), **options)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "s.cif").write_text(text, encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            NewCifToD12.process_cifs(str(folder), opts, str(folder), interactive=False)
        (deck,) = folder.glob("*.d12")
        lines = deck.read_text(encoding="utf-8").splitlines()
    i = lines.index("MOLECULE")
    n = int(lines[i + 2].split()[0])
    return ["MOLECULE", int(lines[i + 1]),
            [[int(w[0]), round(float(w[1]), 6) + 0.0, round(float(w[2]), 6) + 0.0, round(float(w[3]), 6) + 0.0]
             for w in (line.split() for line in lines[i + 3:i + 3 + n])]]
