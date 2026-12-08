"""CRYSTAL's Fortran number tokens (ruling 4b).

CRYSTAL prints a real with a three-digit exponent without the ``E``: Fortran's
``Ew.d`` edit descriptor drops the letter when the exponent needs three digits,
so ``-3.272223981519E-101`` appears as ``-3.272223981519-101``. A real output
shows it in an atom table (``test/SP/Ag2S_mp-2025704_sg11_..._sp_B3LYP-D3-D3_optimized.out``,
line 177: ``1 T 247 AG   -3.272223981519-101  1.381756980005E-68  2.222358646943-101``).
Python's ``float()`` rejects that token, so before this module the CIF converter
reported "Invalid coordinate data" and the optimization-restart reader raised
``ValueError`` on that output.

``fortran_token`` puts the ``E`` back and leaves every other token byte-identical;
``fortran_float`` is ``float`` of that, so any other bad token (``*******``) raises
exactly as ``float()`` does.

Standard library only, and this module imports nothing from ``mace``, so the
``Crystal_d12``/``Crystal_d3`` scripts load it by file path (as
``_mace_crystal_numbers``) where ``mace`` cannot be imported. A flat job-directory
copy (``copy_dependencies``) holds it as ``crystal_numbers.py``: a ``numbers.py``
there would hide the standard library's ``numbers``.
"""
import re

__all__ = ["FORTRAN_EXP", "fortran_token", "fortran_float"]

FORTRAN_EXP = re.compile(r"^([+-]?(?:\d+\.\d*|\.\d+))([+-]\d{3})$")


def fortran_token(tok: str) -> str:
    """``"<mantissa>E<exponent>"`` for a three-digit exponent printed without ``E``;
    any other token unchanged."""
    m = FORTRAN_EXP.match(tok)
    if m is None:
        return tok
    return "%sE%s" % (m.group(1), m.group(2))


def fortran_float(tok: str) -> float:
    """``float(fortran_token(tok))``: CRYSTAL's ``-3.27-101`` reads as ``-3.27E-101``."""
    return float(fortran_token(tok))
