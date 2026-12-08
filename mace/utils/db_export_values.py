"""The property values of a materials export, shared by `mace database
--action export` and the GUI's Database view export (which never opens the
database read-write), so both write the same cells.

Standard library only: the GUI imports it without the mace.database package.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence

from mace.utils.property_keys import canonical

# Large structure fields an export leaves out (ExportFormatter's list)
STRUCTURE_FIELDS = ('structure_json', 'structure_ase', 'atomic_positions',
                    'initial_atomic_positions', 'final_atomic_positions',
                    # doubled names earlier builds wrote (the same values as the
                    # names above); an existing database can still hold them
                    'initial_initial_atomic_positions', 'final_final_atomic_positions',
                    'initial_initial_atoms_count', 'final_final_atoms_count',
                    'final_final_atomic_position_axes')

#: the column of a materials export that names the method its values are from
METHOD_COLUMN = 'method'

def _selected(conn, material_ids: Iterable[str], names: Optional[Sequence[str]] = None):
    """The rule's cells (mace.properties.select) of ``names`` for each material, with its method, in one read; then
    the export columns that hold a Key result family's cell, the value the Database view shows, where the family gives
    one for the material (F456-213, RF456-R1-7, ruling 14a: the export follows the view; the table is
    ``mace.properties.rows.view_columns``): ``band_gap`` and ``direct_band_gap`` are the view's Band gap and Direct gap
    (a BAND or DOSS run's), not the stored keys of an OPT or SP run's last SCF; ``fermi_energy_au`` the SP's or OPT's
    the view shows. ``names`` limits the columns (None: every stored key, and every such column)."""
    from mace.properties import select
    ids = list(dict.fromkeys(material_ids))
    if not ids:
        return {}
    fam = select.families()
    table = select.view_columns()
    if names is None:
        wanted = select.stored_names(conn, ids)
        cols = list(table)
    else:
        # a name renamed in 1.1.6 is asked for and written under its
        # current name (property_keys); a Key result family by its own
        wanted = list(dict.fromkeys(n if n in fam else canonical(n) for n in names))
        asked = {canonical(n) for n in names}
        cols = [c for c in table if c in asked]
    extra = [f for f in dict.fromkeys(table[c][0] for c in cols) if f not in wanted]   # read for the columns only
    got = select.material_values(conn, wanted + extra, ids, with_method=True)
    for entry in got.values():
        shown = {f: entry[f] for f in dict.fromkeys(table[c][0] for c in cols) if f in entry}
        for f in extra:
            entry.pop(f, None)
        for c in cols:
            cell = select.view_cell(c, shown)
            if cell is not None:
                entry[c] = cell
    return got


def property_values(conn, material_ids: Iterable[str],
                    names: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, object]]:
    """{material_id: {property_name: value}} for ``material_ids`` from any
    sqlite3 connection, each value the one the Database view shows for the
    material (mace.properties.select: a finished run of its primary method,
    in its cell, by the order of calculation types): property_value, or
    property_value_text when the number is NULL (a text property such as
    electronic_classification). A name no run of the primary method stores
    is left out (an empty cell). ``names`` limits the properties (None: every
    stored key of the materials, without the large JSON values; a Key result
    family such as ``gap`` by its name; a stored key of a family as the
    export writes it, ``_selected``)."""
    from mace.properties import select
    out: Dict[str, Dict[str, object]] = {}
    for mid, entry in _selected(conn, material_ids, names).items():
        cells = select.values(entry)
        if cells:
            out[mid] = {name: cell['value'] for name, cell in cells.items()}
    return out


def add_property_values(conn, records, names: Optional[Sequence[str]] = None) -> None:
    """Add each record's property values (property_values) and the method
    they are from (METHOD_COLUMN) to the materials rows ``records`` in place:
    what both exports do before writing."""
    from mace.properties import select
    ids = [r['material_id'] for r in records]
    got = _selected(conn, ids, names)
    for r in records:
        entry = got.get(r['material_id'], {})
        cells = select.values(entry)
        # a value stored on the material itself (no run stores its key) is the material's record's, not the method's
        loose = [name for name, cell in cells.items() if cell.get('cell') == 'material']
        source = [select.method_of(entry)] if len(loose) < len(cells) or not cells else []
        if loose:
            source.append(f"{', '.join(loose)}: the material's own record")
        r[METHOD_COLUMN] = '; '.join(s for s in source if s) or None
        r.update({name: cell['value'] for name, cell in cells.items()})
