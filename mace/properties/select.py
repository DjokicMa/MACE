"""Which calculation gives a material's value: the one rule every route uses (the Database view's Key results, the
export, the property filters, ``compare --materials``, ``correlate``, ``aggregate`` and ``distribution``).

For a material and a name (a Key result family of ``mace.properties.rows.KEY_RESULTS``, else a stored key):

1. only finished calculation runs count (``status = completed``; never a failed or running run, never a
   machine-learned pre-screen, ``mace.core.screen_rows``, never a displaced supercell of a phonon calculation,
   ``mace.core.displaced_rows``);
2. only runs of one method: the material's primary method (``rows.primary_method``, taken as it is), or the method
   asked for; another method's values are never mixed in;
3. one cell: the material's reference cell is the atom count of the primary method's newest finished OPT, else SP,
   else of the first type in the Setup menu's order (``inventory.CALC_TYPES``) that stores one. A run's own
   ``atoms_in_unit_cell`` places it; a run that stores none (BAND, DOSS, TRANSPORT, ...) is in the cell of the run it
   was made from (``geometry_source_calc_id``, else ``prerequisite_calc_id``, followed upward), and in the material's
   cell when no parent is recorded. The thermodynamic keys of a FREQ run (category ``thermodynamics``) are per
   primitive cell: a supercell phonon run (SCELPHONO) prints them for the cell its supercell was built from
   (CRYSTAL23 manual, SCELPHONO p. 73 and section 9.1.1 p. 250; ``diamond_phonon_dos.out``: "EV/CELL", EL
   -2073.986966 against the 16-atom SCF energy -16586.875), so they are placed by ``units.thermo_cell_factor``;
4. the order of calculation types, not of time: a family walks its own types; a stored key the types the property
   inventory holds for it (``inventory``), then OPT, SP, the Setup menu's order, any other type by name;
5. the pick: the first type in which a run of the method in the material's cell stores the name; within the type the
   newest run (its end date, then its id), except that for the thermodynamic keys the phonon-DOS (dispersion) run
   comes first (it samples the phonons at several k points where the plain run has Gamma only) and for every other
   key of a FREQ run the plain run comes first;
6. only when no run in the material's cell stores the name is a run in another cell used (the same walk), and the
   cell says so (``cell`` "other", ``note``); no value is ever divided by a supercell's atom count here.
7. a stored key no run of the method stores: the value stored on the material itself (a row that names no
   calculation, as ``MaterialDatabase.store_material_property`` writes one), marked (``cell`` "material").

``material_values`` is set-based: it reads the rows of the names asked for (``idx_properties_name``), the atom counts
the cell needs and the calculations of the materials, never the whole properties table.

Standard library; importable by the GUI server and by ``mace.utils.db_export_values`` without ``mace.database``.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

#: the keys that place a run in its cell (``atoms_in_unit_cell``) and, for a FREQ run's thermodynamic keys, find the
#: primitive cell of a supercell phonon run (``units.thermo_cell_factor``)
CELL_KEYS = ("atoms_in_unit_cell", "electronic_energy_au", "total_energy_corrected_au")
#: the order inside the FREQ type: the thermodynamic keys from the dispersion run first, every other key from the
#: plain (Gamma) run first
_THERMO_RANK = {"PHONON_DOS": 0, None: 1, "": 1, "PHONON_BAND": 2}
_PLAIN_RANK = {None: 0, "": 0, "PHONON_BAND": 1, "PHONON_DOS": 2}
_CHUNK = 500
#: ``material_values(method=PRIMARY)``: each material's primary method (another value names one method; None the
#: runs that record none)
PRIMARY = object()


_FAMILIES: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[int, ...]]] = {}


def families() -> Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[int, ...]]]:
    """Each Key result family -> (its stored keys in order, its calculation types in order, its dimensionalities)."""
    if not _FAMILIES:
        from mace.properties import rows
        _FAMILIES.update({f: (tuple(ks), tuple(ts), tuple(ds)) for f, ks, ts, ds in rows.KEY_RESULTS})
    return _FAMILIES


def _known() -> None:
    """The derived properties' output keys registered (``registry.load``): a key's category, and with it the
    calculation types it is walked in, is the same in every process, whether or not it drew the Database view first."""
    from mace.properties import registry
    registry.load()


def is_thermo(name: str) -> bool:
    """A FREQ run's thermodynamic key (category ``thermodynamics``), or a family of them (``zpe``, ``gibbs``)."""
    from mace.utils import property_keys
    _known()
    fam = families().get(name)
    if fam:
        return all(property_keys.category(k) == "thermodynamics" for k in fam[0])
    return property_keys.category(property_keys.canonical(name, warn=False)) == "thermodynamics"


def type_order(name: str) -> List[str]:
    """The calculation types a name is looked for in, in order (rule step 4)."""
    from mace.properties import inventory
    fam = families().get(name)
    if fam:
        return list(fam[1])
    from mace.utils import property_keys
    _known()
    rule = inventory._rule(property_keys.canonical(name, warn=False))["calc_types"]
    return list(dict.fromkeys([*rule, "OPT", "SP", *inventory.CALC_TYPES]))


def _resolved(names: Iterable[str]) -> List[Tuple[str, str, Tuple[str, ...]]]:
    """(name as asked, "family" or "key", the stored keys it reads) for each name: a Key result family first, then a
    stored key under its current name (a name renamed in 1.1.6 is asked for under its new one)."""
    from mace.utils import property_keys
    fam = families()
    out = []
    for n in dict.fromkeys(names):
        if n in fam:
            out.append((n, "family", fam[n][0]))
        else:
            out.append((n, "key", (property_keys.canonical(n, warn=False),)))
    return out


def _chunks(ids: Sequence[str]):
    for k in range(0, len(ids), _CHUNK):
        yield ids[k:k + _CHUNK]


def _calcs(conn, material_ids: Optional[Sequence[str]]):
    """The calculation runs of each material (pre-screens and displaced supercells left out), oldest first by their
    end as ``rows.calculations`` orders them, each with what the rule reads; and the ids of the rows left out."""
    from mace.core import displaced_rows
    from mace.properties import rows
    have = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
    cols = [c for c in ("calc_id", "material_id", "calc_type", "calc_subtype", "status", "code", "method_json",
                        "settings_json", "started_at", "completed_at", "prerequisite_calc_id",
                        "geometry_source_calc_id", "output_file", "input_file") if c in have]
    sql = f"SELECT {', '.join(cols)} FROM calculations"
    parts = [None] if material_ids is None else list(_chunks(list(material_ids)))
    out: Dict[str, List[Dict[str, Any]]] = {}
    # a database holds few methods and few licensed rows: each method record and license read once
    methods: Dict[Any, Tuple[Optional[str], Optional[str], Optional[str]]] = {}
    for part in parts:
        where, args = ("", ()) if part is None else (f" WHERE material_id IN ({','.join('?' * len(part))})", part)
        for r in conn.execute(sql + where, args):
            c = {k: None for k in ("calc_subtype", "code", "method_json", "settings_json", "started_at",
                                   "prerequisite_calc_id", "geometry_source_calc_id")}
            c.update(zip(cols, r))
            sj, mj = c.pop("settings_json"), c.pop("method_json")
            if mj not in methods:
                methods[mj] = rows.method_parts(mj)
            name, c["method_class"], c["method_rung"] = methods[mj]     # rows.primary_method reads the rung
            lic = rows.license_of(sj) if sj and "license_tag" in str(sj) else {}
            c["method"] = rows.tagged(name, lic)
            out.setdefault(c["material_id"], []).append(c)
    screens = set()
    for mid, cs in out.items():
        cs.sort(key=lambda c: (c["completed_at"] or c.get("started_at") or "", c["calc_id"]))
        out[mid] = displaced_rows.own_runs(cs)
        if len(out[mid]) != len(cs):
            screens.update({c["calc_id"] for c in cs} - {c["calc_id"] for c in out[mid]})
    return out, screens


def _rows(conn, keys: Sequence[str], material_ids: Optional[Sequence[str]]):
    """(material_id, calc_id, current name, value, text, unit) of the stored rows of ``keys`` (and their names
    before 1.1.6), from the property_blobs table too for a large JSON key."""
    from mace.utils import property_keys
    by_old: Dict[str, str] = {}
    for k in keys:
        for n in property_keys.query_names(k, warn=False):
            by_old.setdefault(n, k)
    names = list(by_old)
    if not names:
        return []
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    blob_names = [n for n in names if property_keys.is_blob(by_old[n])] if "property_blobs" in tables else []
    got = []
    parts = [None] if material_ids is None else list(_chunks(list(material_ids)))
    for part in parts:
        m_sql, m_args = ("", []) if part is None else (f" AND material_id IN ({','.join('?' * len(part))})", list(part))
        got += conn.execute(
            "SELECT material_id, calc_id, property_name, property_value, property_value_text, property_unit "
            f"FROM properties WHERE property_name IN ({','.join('?' * len(names))}){m_sql} ORDER BY property_id",
            [*names, *m_args]).fetchall()
        if blob_names:
            got += conn.execute(
                "SELECT material_id, calc_id, property_name, NULL, property_value_text, property_unit FROM "
                f"property_blobs WHERE property_name IN ({','.join('?' * len(blob_names))}){m_sql}",
                [*blob_names, *m_args]).fetchall()
    # a run that holds a name under its current and its old name: the current one (property_keys.normalize_rows);
    # of two rows of one name and run (a value stored on the material, no run), the later
    rank = {n: (0 if by_old[n] == n else 1 + property_keys.query_names(by_old[n], warn=False).index(n)) for n in names}
    best: Dict[Tuple[Any, Any, str], Tuple[int, tuple]] = {}
    for mid, cid, name, value, text, unit in got:
        k = (mid, cid, by_old[name])
        if k not in best or rank[name] <= best[k][0]:
            best[k] = (rank[name], (mid, cid, by_old[name], value, text, property_keys.stored_unit(name, unit)))
    return [v for _, v in best.values()]


def _newest(c) -> Tuple[str, str]:
    return (c["completed_at"] or c.get("started_at") or "", c["calc_id"])


class _Material:
    """One material's runs and stored rows, and the cell each run is in."""

    def __init__(self, calcs: List[Dict[str, Any]], stored: Dict[Tuple[str, str], Tuple[Any, Any, Any]],
                 screens=frozenset()):
        self.calcs = calcs
        self.by_id = {c["calc_id"]: c for c in calcs}
        self.screens = screens
        self.stored = stored
        self.done = [c for c in calcs if str(c.get("status") or "").lower() == "completed"]
        # the finished runs that store each key, newest first (by the end date, then the id: rows.calculations)
        done = {c["calc_id"]: c for c in self.done}
        self.by_key: Dict[str, List[Dict[str, Any]]] = {}
        for cid, key in stored:
            if cid in done:
                self.by_key.setdefault(key, []).append(done[cid])
        for runs in self.by_key.values():
            runs.sort(key=_newest, reverse=True)

    def _num(self, cid, key):
        v = self.stored.get((cid, key))
        v = v[0] if v else None
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    def atoms(self, c) -> Optional[int]:
        """A run's atom count: its own, else its parent's (followed upward), else None (no parent recorded)."""
        seen = set()
        while c is not None and c["calc_id"] not in seen:
            seen.add(c["calc_id"])
            n = self._num(c["calc_id"], "atoms_in_unit_cell")
            if n:
                return int(n)
            parent = c.get("geometry_source_calc_id") or c.get("prerequisite_calc_id")
            c = self.by_id.get(parent) if parent else None
        return None

    def thermo_atoms(self, c) -> Optional[int]:
        """The atoms of the cell a FREQ run's thermodynamic keys are given for (its primitive cell)."""
        from mace.properties import units
        n = self._num(c["calc_id"], "atoms_in_unit_cell")
        if not n:
            return self.atoms(c)
        k = units.thermo_cell_factor({key: self._num(c["calc_id"], key) for key in CELL_KEYS})
        return int(round(n / k)) if k else int(n)

    def reference(self, method) -> Optional[int]:
        """The material's cell (rule step 3): the atom count of ``method``'s newest finished OPT, else SP, else the
        first type of the Setup menu's order whose run stores one."""
        from mace.properties import inventory
        runs = [c for c in self.done if c.get("method") == method]
        for t in ("OPT", "SP", *inventory.CALC_TYPES):
            for c in reversed(runs):
                if c["calc_type"] == t:
                    n = self._num(c["calc_id"], "atoms_in_unit_cell")
                    if n:
                        return int(n)
        return None

    def pick(self, name: str, keys: Sequence[str], types: Sequence[str], method, ref: Optional[int],
             thermo: bool, any_type: bool) -> Optional[Dict[str, Any]]:
        """Rule steps 4-6 for one name and one method; ``any_type``: after ``types`` any other type by name (a
        stored key; a family walks its own types only)."""
        holders: Dict[str, Dict[str, Any]] = {}
        for k in keys:
            for c in self.by_key.get(k, ()):
                if c.get("method") == method:
                    holders.setdefault(c["calc_id"], c)
        if not holders:
            return None
        pos = {t: i for i, t in enumerate(types)}
        rank = _THERMO_RANK if thermo else _PLAIN_RANK

        def place(c):
            t = c["calc_type"]
            sub = rank.get(c.get("calc_subtype"), 3) if t == "FREQ" else 0
            return ((0, pos[t], "") if t in pos else (1, 0, str(t)), sub)
        cands = sorted(sorted(holders.values(), key=_newest, reverse=True), key=place)    # stable: newest first
        other = None
        for c in cands:
            if c["calc_type"] not in pos and not any_type:
                continue
            key = next(k for k in keys if (c["calc_id"], k) in self.stored)
            n = self.thermo_atoms(c) if thermo and c["calc_type"] == "FREQ" else self.atoms(c)
            if ref is None or n is None or n == ref:
                return self._cell(name, key, c, "own" if n is not None or ref is None else "unrecorded", ref, n)
            if other is None:
                other = (key, c, n)
        if other:
            key, c, n = other
            return self._cell(name, key, c, "other", ref, n)
        return None

    def loose(self, name: str, key: str) -> Optional[Dict[str, Any]]:
        """A value stored on the material itself (a row that names no calculation of it, as
        ``MaterialDatabase.store_material_property`` writes one): the stored key's value when no run of the material
        stores it (a run's row, of any method, is the rule's or nothing), marked so (``cell`` "material")."""
        if any(cid in self.by_id for (cid, k) in self.stored if k == key):
            return None
        got = [cid for (cid, k) in self.stored if k == key and cid not in self.by_id and cid not in self.screens]
        if not got:
            return None
        value, text, unit = self.stored[(got[-1], key)]
        return {"name": name, "key": key, "value": text if value is None and text else value, "stored": value,
                "text": text, "unit": unit, "calc_id": got[-1], "calc_type": None, "calc_subtype": None,
                "type_label": "", "method": None, "completed_at": None, "cell": "material",
                "note": "stored on the material, not by a calculation"}

    def _cell(self, name, key, c, where, ref, n) -> Dict[str, Any]:
        from mace.properties import rows
        value, text, unit = self.stored[(c["calc_id"], key)]
        note = None
        if where == "other":
            note = f"from a {n}-atom cell (the material's cell has {ref})"
        elif where == "unrecorded":
            note = "cell not recorded for this run: taken as the material's"
        return {"name": name, "key": key, "value": text if value is None and text else value, "stored": value,
                "text": text, "unit": unit, "calc_id": c["calc_id"], "calc_type": c["calc_type"],
                "calc_subtype": c.get("calc_subtype"), "type_label": rows.type_label(c["calc_type"],
                                                                                    c.get("calc_subtype")),
                "method": c.get("method"), "completed_at": c.get("completed_at"), "cell": where, "note": note}


def material_values(conn, names: Iterable[str], material_ids: Optional[Iterable[str]] = None, *,
                    method: Any = PRIMARY, with_method: bool = False) -> Dict[str, Dict[str, Any]]:
    """{material_id: {name: cell}} by the rule (module docstring) for each name (a Key result family or a stored
    key) and material (None: every material of the ``materials`` table). A cell: ``value`` (the stored number, else
    its text), ``stored``, ``text``, ``unit``, ``key`` (the stored name it came from), ``calc_id``, ``calc_type``,
    ``calc_subtype``, ``type_label``, ``method``, ``completed_at``, ``cell`` ("own", "unrecorded" or "other") and
    ``note``. A name no run of the method stores is left out. ``method``: one method instead of each material's
    primary method (``PRIMARY``). ``with_method``: each material's entry also holds ``"\\x00method"``, the method its
    values are from (None when no run records one)."""
    from mace.properties import rows
    names = [n for n in dict.fromkeys(names) if n]
    if material_ids is None:
        ids = [r[0] for r in conn.execute("SELECT material_id FROM materials")]
    else:
        ids = list(dict.fromkeys(material_ids))
    if not ids:
        return {}
    every = material_ids is None
    resolved = _resolved(names)
    fam = families()
    keys = sorted({k for _n, _kind, ks in resolved for k in ks})
    need_thermo = any(is_thermo(n) for n, _k, _ks in resolved)
    cell_keys = list(CELL_KEYS) if need_thermo else ["atoms_in_unit_cell"]
    stored: Dict[str, Dict[Tuple[str, str], Tuple[Any, Any, Any]]] = {}
    for mid, cid, name, value, text, unit in _rows(conn, sorted(set(keys) | set(cell_keys)),
                                                    None if every else ids):
        stored.setdefault(mid, {})[(cid, name)] = (value, text, unit)
    calcs, screens = _calcs(conn, None if every else ids)
    dims: Dict[str, Optional[int]] = {}
    if any(kind == "family" for _n, kind, _ks in resolved):
        dim_number = {"CRYSTAL": 3, "SLAB": 2, "POLYMER": 1, "MOLECULE": 0}
        for part in _chunks(ids):
            for mid, word in conn.execute(f"SELECT material_id, dimensionality FROM materials WHERE material_id IN "
                                          f"({','.join('?' * len(part))})", part):
                dims[mid] = dim_number.get(str(word or "").upper(), 3)
    facts = [(n, kind, ks, type_order(n), is_thermo(n), kind == "key") for n, kind, ks in resolved]
    out: Dict[str, Dict[str, Any]] = {}
    for mid in ids:
        m = _Material(calcs.get(mid, []), stored.get(mid, {}), screens)
        primary = rows.primary_method(m.calcs)
        use = primary if method is PRIMARY else method
        entry: Dict[str, Any] = {}
        if with_method:
            entry["\x00method"] = use
        ref = m.reference(primary)
        for n, kind, ks, types, thermo, any_type in facts:
            if kind == "family" and dims.get(mid, 3) not in fam[n][2]:
                continue
            cell = m.pick(n, ks, types, use, ref, thermo, any_type)
            if cell is None and kind == "key":
                cell = m.loose(n, ks[0])
            if cell:
                entry[n] = cell
        out[mid] = entry
    return out


def method_of(entry: Dict[str, Any]) -> Optional[str]:
    """The method of a ``material_values(..., with_method=True)`` entry."""
    return entry.get("\x00method")


def values(entry: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """The cells of a ``material_values`` entry (without its method)."""
    return {k: v for k, v in entry.items() if k != "\x00method"}


def stored_names(conn, material_ids: Optional[Iterable[str]] = None) -> List[str]:
    """The stored keys (current names) of the materials' rows, in (category, name) order as the export lists them,
    without the large JSON values of the property_blobs table."""
    from mace.utils import property_keys
    if material_ids is None:
        got = conn.execute("SELECT DISTINCT property_category, property_name FROM properties").fetchall()
    else:
        ids, got = list(material_ids), []
        for part in _chunks(ids):
            got += conn.execute(f"SELECT DISTINCT property_category, property_name FROM properties WHERE material_id "
                                f"IN ({','.join('?' * len(part))})", part).fetchall()
    seen: Dict[str, Tuple[str, str]] = {}
    for cat, name in got:
        new = property_keys.canonical(name, warn=False)
        k = (str(cat or ""), new)
        if new not in seen or k < seen[new]:
            seen[new] = k
    return [n for n, _ in sorted(seen.items(), key=lambda kv: kv[1])]


_VIEW_COLUMNS: Dict[str, Tuple[str, bool]] = {}


def view_columns() -> Dict[str, Tuple[str, bool]]:
    """Each stored key of a Key result family -> (the family, whether any of the family's keys' cells is the key's):
    ``rows.view_columns``, the one table of the export columns, filter names and analysis readers that follow the
    Database view (ruling 14a)."""
    if not _VIEW_COLUMNS:
        from mace.properties import rows
        _VIEW_COLUMNS.update(rows.view_columns())
    return _VIEW_COLUMNS


def view_cell(column: str, cells: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The Database view's cell of the stored key ``column`` among one material's cells ``cells`` (``values`` of a
    ``material_values`` entry that read the column's family), or None where the column keeps its stored key: the
    family's cell when it is of ``column``, or of any key of a family whose keys are one quantity (``view_columns``)."""
    got = view_columns().get(column)
    if got is None:
        return None
    family, any_key = got
    cell = cells.get(family)
    return cell if cell is not None and (any_key or cell.get("key") == column) else None


def stored_keys(name: str) -> Tuple[str, ...]:
    """The stored keys whose value a typed name reads, as ``rows_for`` reads it: a Key result family's keys; a stored
    key whose column shows its family's cell whichever key the cell is of (``view_columns``: ``band_gap`` reads
    ``band_fundamental_gap_ev`` too) itself, then its family's keys; any other name its stored key (current name)."""
    from mace.utils import property_keys
    fam = families()
    if name in fam:
        return fam[name][0]
    key = property_keys.canonical(name, warn=False)
    got = view_columns().get(key)
    if got is not None and got[1]:
        return tuple(dict.fromkeys((key, *fam[got[0]][0])))
    return (key,)


def rows_for(conn, names: Iterable[str], material_ids: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """The selected values as property rows ``{material_id, calc_id, property_name, property_value}``, one per
    material and name (a stored key under its current name): what the filters and the analysis readers evaluate (a
    text value as ``property_value``, as ``MaterialDatabase.get_all_properties`` gives it). A stored key of a Key
    result (``view_columns``: ``band_gap``, ``direct_band_gap``, ``fermi_energy_au``, ...) is the view's cell
    (``view_cell``) where the view shows one, as the export writes it (F456-213, RF456-R1-7), else the stored key."""
    from mace.utils import property_keys
    fam = families()
    table = view_columns()
    names = list(dict.fromkeys(names))
    asked = {property_keys.canonical(n, warn=False) for n in names if n not in fam}
    view = [col for col in table if col in asked]
    extra = [f for f in dict.fromkeys(table[c][0] for c in view) if f not in names]   # read for the view columns only
    out = []
    for mid, entry in material_values(conn, names + extra, material_ids).items():
        cells = values(entry)
        for col in view:
            cell = view_cell(col, cells)
            if cell is not None:
                cells = {k: v for k, v in cells.items()
                         if k in fam or property_keys.canonical(k, warn=False) != col}
                cells[col] = cell
        for f in extra:
            cells.pop(f, None)
        for name, cell in cells.items():
            name = name if name in fam else property_keys.canonical(name, warn=False)   # as the filters name it
            out.append({"material_id": mid, "calc_id": cell["calc_id"], "property_name": name,
                        "property_value": cell["value"], "property_unit": cell["unit"],
                        "property_category": None, "calc_type": cell["calc_type"], "method": cell["method"]})
    return out
