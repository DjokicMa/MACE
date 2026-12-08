"""Adapter for tests/data/listed_changes/FP3-whole-structure.json and FP3-atomspin-follow-up.json (FIX-P3b).

`deck_atoms(text, dimensionality)`: the atom records ``mace convert`` writes for the CIF ``text`` as a MOLECULE or
POLYMER deck with the hand-off's SP options (HSE06-D3, POB-TZVP-REV2), each ``[Z, x, y, z]`` as the deck has it
(6 decimals).

`follow_up_atomspin(text, calc_type)`: the ATOMSPIN lines of the child ``mace opt2d12`` writes for the parent deck
``text``, or None.
"""
import contextlib
import io
import tempfile
from pathlib import Path


def _options(dimensionality):
    from mace.codes.crystal import handoff_in
    from mace.core.calculation import CalculationSpec
    from mace.methods import dft
    calc = CalculationSpec(method=dft.descriptor("HSE06-D3"), calc_type="SP", code="crystal", settings={})
    # the every-atom deck these pins are about (a molecule's default is its point group: PB-SYM-lowdim-groups)
    return dict(handoff_in.options_for(calc, dimensionality), **({"low_dim_symmetry": "NONE"} if dimensionality in ("MOLECULE", "POLYMER") else {}))


def deck_atoms(text, dimensionality):
    import pytest
    pytest.importorskip("ase")  # NewCifToD12 reads the CIF with ase
    from mace.codes.crystal.d12 import NewCifToD12
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "s.cif").write_text(text, encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            written, _ = NewCifToD12.process_cifs(str(folder), _options(dimensionality), str(folder),
                                                  interactive=False)
        (deck,) = folder.glob("*.d12")
        lines = deck.read_text(encoding="utf-8").splitlines()
    i = lines.index(dimensionality) + (2 if dimensionality == "MOLECULE" else 3)
    n = int(lines[i].split()[0])
    return [[int(p[0]), round(float(p[1]), 6), round(float(p[2]), 6), round(float(p[3]), 6)]
            for p in (line.split() for line in lines[i + 1:i + 1 + n])]


def follow_up_atomspin(text, calc_type):
    """The ATOMSPIN lines of the deck ``mace opt2d12 --d12-file <parent> --non-interactive --calc-type <calc_type>``
    writes for the parent deck ``text`` (a subprocess, as the command runs), or None when it has none."""
    import subprocess
    import sys
    from helpers import MACE_CLI, mace_env
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "parent.d12").write_text(text, encoding="utf-8")
        env = mace_env(work / "env", USER="tester")
        env.pop("PYTHONPATH", None)
        subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "opt2d12", "--d12-file", "parent.d12",
                        "--non-interactive", "--calc-type", calc_type], cwd=str(work), env=env,
                       capture_output=True, text=True, timeout=300, check=True)
        (child,) = [d for d in work.glob("*.d12") if d.name != "parent.d12"]
        lines = child.read_text(encoding="utf-8").splitlines()
    if "ATOMSPIN" not in lines:
        return None
    i = lines.index("ATOMSPIN")
    return lines[i:i + 3]
