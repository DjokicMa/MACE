"""The check in front of spglib, which ends the whole process (a segmentation fault that no ``try`` can catch) when a
number of the cell or of a position is infinite or NaN. Every reader of a file a user opens calls ``check_cell``.

Standard library at import; numpy is imported when it is used.
"""

NOT_FINITE = "the cell or the position of an atom is not a finite number"


#: the words every refusal of impossible angles holds (``check_angles``)
NO_CELL = "form no cell"


class NotFinite(ValueError):
    """A cell or positions spglib cannot be given: an infinite or NaN number (``NOT_FINITE``), or angles that give one
    (``NO_CELL``)."""


def _finite(values) -> bool:
    import numpy as np
    try:
        return bool(np.isfinite(np.asarray(values, float)).all())
    except (TypeError, ValueError):          # not an array of numbers: spglib's own message says so
        return True


def check_cell(cell, positions=()) -> None:
    """NotFinite, a ValueError, when a number of the cell or of a position is infinite or NaN."""
    if not (_finite(cell) and _finite(positions)):
        raise NotFinite(NOT_FINITE)


def check_cellpar(cellpar) -> None:
    """:func:`check_cell` for a, b, c, alpha, beta, gamma, and NotFinite when the angles leave the cell no volume
    (gamma 180; 10, 10 and 170): the vectors made from them hold NaN. Also when a length is not above 0 (three
    zeros are a structure without a cell)."""
    import math
    values = [float(x) for x in cellpar]
    check_cell(values)
    if any(x <= 0 for x in values[:3]) and any(values[:3]):
        raise NotFinite("the lengths a %g, b %g and c %g %s" % (*values[:3], NO_CELL))
    ca, cb, cg = (math.cos(math.radians(x)) for x in values[3:])
    if 1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg < 1e-10:         # (V / abc) squared
        raise NotFinite("the angles alpha %g, beta %g and gamma %g %s" % (*values[3:], NO_CELL))
