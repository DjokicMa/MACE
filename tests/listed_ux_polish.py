"""Adapters of the UX polish's listed-change pins (tests/data/listed_changes/UX-POLISH-*.json): each takes the case's
text first (unused here: the cases read the repository) and returns a JSON value."""


def lammps_box_gap(text, dimensionality):
    """The LAMMPS box gap's label, flag and help on a structure of ``dimensionality``."""
    from mace.codes import schema
    from mace.core.selection import PartialSelection
    sel = PartialSelection(code="lammps", calc_type="MD", dimensionality=dimensionality,
                           extra={"method_class": "forcefield"})
    spec = next(s for s in schema.specs_for(sel) if s.key == "lammps.box_margin")
    return {"label": spec.label, "flag": spec.cli_flag, "units": spec.units}


def listing_code(text, *names):
    """The code column of ``mace analyze --list-properties --json`` for ``names`` (None: not listed)."""
    from mace.properties import inventory
    rows = {r["name"]: r for r in inventory.everything()}
    return {n: (rows[n].get("code") if n in rows else None) for n in names}
