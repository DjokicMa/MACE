"""Magnetic order: the symmetry-distinct collinear spin orderings of a structure (MAG-SPEC §3).

``sites`` decides which atoms carry a starting moment and which structures are asked about magnetic order;
``cells`` builds the parent (the marked primitive cell, its operations) and the cells that are searched;
``symmetry`` gives the operations of a cell and the space group an ordering leaves; ``orderings`` lists, counts
and sorts the orderings; ``describe`` writes the one-line description of an ordering.

Nothing is imported here: ``import mace.magnetic`` loads the standard library only, and numpy, spglib and the
code packages are imported inside the functions that need them.

What differs per code (its typing of the atoms, its texts, its facts) is a member of that code's backend, reached
through ``code_backend`` (CODES L5): nothing here names a code.
"""


def code_backend(code):
    """The backend of ``code`` (``mace.codes.get``); None for None and for a name no code is registered under."""
    if code is None:
        return None
    from mace import codes
    try:
        return codes.get(code)
    except codes.UnknownCode:
        return None
