"""Structures for the GUI: read CIF / .d12 / CRYSTAL .out, symmetry, comparison.

Everything here returns plain JSON-able dicts, so the browser only draws.
The readers reuse what MACE already has: ase for CIF, ``CrystalInputParser``
for decks and ``seekpath_interface._geometry_blocks`` for every geometry a
CRYSTAL output prints (initial, each OPT point, final).

Positions CRYSTAL prints for the non-periodic directions of a SLAB, POLYMER
or MOLECULE are Cartesian (Angstrom); they are kept Cartesian here and the
cell vector along such a direction is only a drawing aid (``pbc`` False).
"""
from __future__ import annotations

import contextlib
import io
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np







# Moved to mace.preopt.structure_util in MACE 1.1.7; every name stays importable from here.
from mace.preopt.structure_util import (  # noqa: E402,F401
    OpenInstead, _LOW_GROUP_KEY, _LOW_GROUP_WORD, _PYYKKO_HEAVY, _RHOMBOHEDRAL, _TWO_ORIGINS,
    _block_structure, _covalent, _deck_spacegroup, _low_dim_deck_atoms, _missing_external_message,
    cellpar_to_cell, d12_atoms, external_keyword,
)

# The bond table (Compare, the run's bonds) keeps BOND_SCALE x the sum of the bond radii; the drawn
# bonds, Clean and mace analyze use the viewer's rule (bond_pairs: BOND_TOLERANCE, Calculate Bonds…).
BOND_SCALE = 1.2

# CRYSTAL's dummy length for a non-periodic direction
_DUMMY = 500.0

# CRYSTAL23 prints "MOLECULAR CALCULATION" for a molecule (all 331 corpus molecule outputs)
_DIM_BANNERS = (("MOLECULAR CALCULATION", 0), ("POLYMER CALCULATION", 1),
                ("SLAB CALCULATION", 2), ("CRYSTAL CALCULATION", 3))
_DIM_NAMES = {3: "CRYSTAL", 2: "SLAB", 1: "POLYMER", 0: "MOLECULE"}

_ENERGY = re.compile(r"TOTAL ENERGY\((?:DFT|HF)\)\(AU\)\(\s*\d+\)\s+(\S+)")


def _symbols():
    from ase.data import chemical_symbols
    return chemical_symbols


def _lattice(cell: np.ndarray) -> Dict[str, float]:
    from ase.geometry import cell_to_cellpar
    a, b, c, al, be, ga = cell_to_cellpar(cell)
    return {"a": a, "b": b, "c": c, "alpha": al, "beta": be, "gamma": ga,
            "volume": float(abs(np.linalg.det(cell)))}


def symmetry(cell, frac, numbers, pbc=(True, True, True),
             symprec: float = 1e-3, with_ops: bool = False) -> Dict[str, Any]:
    """Space group from spglib (3D only; low-dimensional cells are reported
    as such, since a layer/rod group needs CRYSTAL's own tables), with the
    rows of the setting tool (PB-SYM §3.4: ``setting_rows``; a slab's layer
    group, a chain's rod group, a molecule's point group: ``low_dim_rows``).
    ValueError for a cell or a position that is not finite: spglib ends the
    whole process on one."""
    from mace.utils.spg import check_cell
    check_cell(cell, frac)
    if not all(pbc):
        out = {"available": False,
               "note": "Space groups apply to 3D cells. A slab has a layer group, a chain a rod group, a molecule a "
                       "point group."}
        out.update(low_dim_rows(cell, frac, numbers, pbc, symprec))
        return out
    try:
        import spglib
        from mace.codes.crystal.d12.spglib_compat import attribute_dataset
    except Exception as exc:  # pragma: no cover - spglib is a requirement
        return {"available": False, "note": f"spglib unavailable: {exc}"}
    ds = attribute_dataset(spglib.get_symmetry_dataset(
        (np.asarray(cell), np.asarray(frac) % 1.0, list(numbers)), symprec=symprec))
    if ds is None:
        return {"available": False, "note": "spglib found no symmetry"}
    get = lambda name: getattr(ds, name)  # noqa: E731
    wyck = list(get("wyckoffs"))
    equiv = [int(x) for x in get("equivalent_atoms")]
    try:
        site = [str(x) for x in get("site_symmetry_symbols")]
    except AttributeError:   # a very old spglib
        site = []
    # spglib counts the operations and an orbit's atoms in the cell it was
    # given; the tables (and the user) count them in the conventional cell.
    # So a supercell or a primitive cell is scaled by the volume ratio: MgO
    # stays 192 operations and 4a, as a 10x10x10 or a primitive cell too.
    try:
        ratio = abs(float(np.linalg.det(np.asarray(get("std_lattice"), float)))) / abs(float(np.linalg.det(np.asarray(cell, float))))
    except Exception:
        ratio = 1.0
    if not np.isfinite(ratio) or ratio <= 0:
        ratio = 1.0
    count: Dict[int, int] = {}
    for e in equiv:
        count[e] = count.get(e, 0) + 1
    n_ops = int(len(get("rotations")))
    out = {
        "available": True,
        "number": int(get("number")),
        "international": str(get("international")),
        "hall": str(get("hall")),
        "pointgroup": str(get("pointgroup")),
        "n_operations": n_ops,
        "n_operations_conventional": max(1, int(round(n_ops * ratio))),
        "multiplicity": [max(1, int(round(count[e] * ratio))) for e in equiv],
        "unique_atoms": len(set(equiv)),
        "wyckoffs": wyck,
        "equivalent_atoms": equiv,
        "site_symmetry": site,
        "symprec": symprec,
    }
    out.update(setting_rows(cell, frac, numbers, symprec, n_ops=n_ops))
    if with_ops:     # the operations themselves, for the browser's orbit previews
        out["rotations"] = np.asarray(get("rotations")).astype(int).tolist()
        out["translations"] = np.asarray(get("translations"), float).tolist()
    return out


SETTING_ROWS_MAX = 5000     # atoms: the setting rows ask spglib twice more; above this they say so
SETTING_OPS_MAX = 4096      # operations in the cell (a supercell has its lattice's too): the subset test is
                            # quadratic in them, about 0.2 s here, so a bigger supercell's rows say so instead
LOW_DIM_ROWS_MAX = 500      # atoms: MACE's rod and point group finder on a bigger chain or molecule is a task


def _not_computed(limit: int, n: int) -> Dict[str, Any]:
    return {"label": f"not computed above {limit:,} atoms ({n:,} here)"}


def setting_rows(cell, frac, numbers, symprec: float = 1e-3, n_ops: int = 0) -> Dict[str, Any]:
    """The setting tool's rows of a 3D cell (PB-SYM §3.4), the same in the Inspector, Transform Cell, `mace analyze
    symmetry` and MCP ``structure_inspect``: ``setting`` (the cell's own entry of the Hall table, "standard", "origin
    shifted by …", "non-standard axes", "N times the conventional cell"), ``origin_choice``, ``axes``,
    ``crystal_reads_as`` (the setting a CRYSTAL deck of this cell declares, found as the converter finds it:
    NewCifToD12._deck_hall and deck_setting_step's choice of origin 2 for a moved cell; the flags IFLAG IFHR IFSO;
    the tolerance), ``settings`` (the list Transform Cell offers) and ``type_symbol``."""
    if len(numbers) > SETTING_ROWS_MAX:
        return {"setting": _not_computed(SETTING_ROWS_MAX, len(numbers))}
    if n_ops > SETTING_OPS_MAX:
        return {"setting": {"label": f"not computed for a cell with {n_ops:,} symmetry operations (a supercell): "
                                     "transform its conventional cell"}}
    from ase.geometry import cell_to_cellpar
    from mace.codes.crystal.d12 import NewCifToD12 as C
    from mace.utils import setting as S
    L = np.asarray(cell, float).reshape(3, 3)
    f = np.asarray(frac, float).reshape(-1, 3) % 1.0
    z = [int(x) for x in numbers]
    try:
        default = S.setting_of(L, f, z, symprec)
        if default is None:
            return {}
        number = default.number
        a, b, c, al, be, ga = cell_to_cellpar(L)
        cif = {"spacegroup": number, "positions": f.tolist(), "alpha": al, "beta": be, "gamma": ga,
               "cif_origin_choice": None}
        deck = C._deck_hall(cif, {})
        found = default if deck == default.deck_hall else S.setting_of(L, f, z, symprec, deck=deck)
        if found is not None and found.kind not in ("standard", "larger_cell") and number in C.MULTI_ORIGIN_SPACEGROUPS:
            deck = C._deck_hall(cif, {}, origin=2)           # a moved cell declares CRYSTAL's default origin
            found = S.setting_of(L, f, z, symprec, deck=deck)
    except S.spglib_errors():
        return {}
    found = found or default
    entries = {e[0]: e for e in S.hall_settings(number)}
    standard = S._standard_hall(number)
    current = found.deck_hall if found.kind in ("standard", "larger_cell") else found.hall
    # a primitive cell of a centered group (what CRYSTAL prints for one) moves to the conventional cell with a
    # change of volume: it is another cell, not another setting
    smaller = 0
    if found.matrix is not None and found.kind not in ("standard", "larger_cell"):
        det = abs(float(np.linalg.det(found.matrix)))
        if det < 1.0 - 1e-6:
            smaller = int(round(1.0 / det))
    if smaller:
        label = f"primitive cell, 1/{smaller} of the conventional cell"
    elif found.kind == "origin":
        label = "origin shifted by (%s)" % ", ".join(S._fraction(v) for v in np.asarray(found.shift) % 1.0)
    elif current is None:
        label = "non-standard axes"
    elif current == standard:
        label = "standard"
    else:
        label = S.setting_label(number, current)
    if found.kind == "larger_cell" or (found.times or 1) > 1:
        label += f"; {found.times} times the conventional cell"
    choice = entries[current][1] if current in entries else ""
    two_origins = any(e[1][:1] == "1" for e in entries.values()) and any(e[1][:1] == "2" for e in entries.values())
    origin = int(choice[0]) if two_origins and choice[:1] in ("1", "2") else None
    r_group = any(e[1] == "R" for e in entries.values())
    axes = None
    if r_group:
        axes = "rhombohedral" if (choice == "R" or (current is None and S._rhombohedral_cell(L))) else "hexagonal"
    deck_choice = entries[deck][1]
    name = S.setting_name(number, deck) if deck_choice in ("1", "2", "H", "R") else S.type_symbol(number)
    if deck_choice == "H":
        name = S.type_symbol(number)
    reads = {"label": f"No. {number} as {name}", "symprec": symprec,
             "flags": f"0 {1 if deck_choice == 'R' else 0} {1 if deck_choice == '1' else 0}",
             "moved": "" if found.kind in ("standard", "larger_cell") or found.matrix is None or smaller
             else S.change_text(found.matrix, found.shift)}
    reads["text"] = f"{reads['label']} (at {symprec:g} Å)"
    return {"type_symbol": S.type_symbol(number),
            "setting": {"label": label, "kind": found.kind, "value": None if current is None else S.setting_value(number, current),
                        "symbol": None if current is None else entries[current][2], "choice": choice or None,
                        "times": int(found.times or 1)},
            "origin_choice": origin, "axes": axes, "crystal_reads_as": reads,
            "settings": [{"value": v, "label": lab, "name": S.setting_name(number, h), "current": h == current}
                         for v, lab, h in S.setting_choices(number)]}


def low_dim_rows(cell, frac, numbers, pbc, symprec: float = 1e-3) -> Dict[str, Any]:
    """A slab's layer group against CRYSTAL's axes for it (mace.utils.setting.layer_setting_of, at ``symprec``), a
    chain's rod group and a molecule's point group with what MACE writes in the deck: the converter's own decision
    (NewCifToD12.chain_rod_group through its _chain_choice, molecule_point_group) with the default options and
    their lines, as `mace convert` prints them."""
    pbc = tuple(bool(p) for p in pbc)
    try:
        if pbc == (True, True, False):
            return {"layer_group": _layer_row(cell, frac, numbers, symprec)}
        if pbc == (True, False, False):
            return {"rod_group": _rod_row(cell, frac, numbers)}
        if pbc == (False, False, False):
            return {"point_group": _point_row(cell, frac, numbers)}
    except (ImportError, ValueError) as exc:
        key = {2: "layer_group", 1: "rod_group", 0: "point_group"}.get(sum(pbc))
        return {key: {"label": f"not determined: {exc}"}} if key else {}
    return {}


def _layer_row(cell, frac, numbers, symprec):
    from mace.builder.cell import SETTING_LAYER, SETTING_NO_LAYER
    from mace.utils import setting as S
    if S._layer_finder() is None:
        return {"label": SETTING_NO_LAYER, "number": None}
    try:
        ls = S.layer_setting_of(np.asarray(cell, float), np.asarray(frac, float), [int(z) for z in numbers], symprec)
    except S.spglib_errors():
        ls = None
    if ls is None:
        return {"label": f"layer group: none found at {symprec:g} Å", "number": None}
    head = f"layer group {ls.number_crystal} ({ls.symbol})"
    if ls.in_plane_standard:
        label = head + ": on CRYSTAL's axes"
    elif ls.matrix is not None:
        label = head + ": not on CRYSTAL's axes; " + S.change_text(ls.matrix, ls.shift)
    else:
        label = head + ": not on CRYSTAL's axes"
    if not ls.z_ok:
        label += "; the layer is not centered on z = 0 or 1/2 of the cell"
    return {"label": label, "number": int(ls.number_crystal), "symbol": ls.symbol,
            "standard": bool(ls.in_plane_standard) if ls.in_plane_standard is not None else None,
            "z_ok": bool(ls.z_ok), "symprec": symprec,
            "settings": [{"value": "standard", "label": SETTING_LAYER, "name": SETTING_LAYER,
                          "current": bool(ls.in_plane_standard)}]}


def _species(numbers):
    from ase.data import chemical_symbols
    return [chemical_symbols[int(z)] for z in numbers]


def _rod_row(cell, frac, numbers):
    """The chain as handoff_in writes its deck (the box, x modulo the cell, the converter's whole-chain rule)."""
    from types import SimpleNamespace
    from mace.codes.crystal import handoff_in
    from mace.codes.crystal.d12 import NewCifToD12 as C
    from mace.utils import lowdim_groups as lg
    if len(numbers) > LOW_DIM_ROWS_MAX:
        return _not_computed(LOW_DIM_ROWS_MAX, len(numbers))
    L = np.asarray(cell, float).reshape(3, 3)
    pos = np.asarray(frac, float).reshape(-1, 3) @ L
    st = SimpleNamespace(pbc=(True, False, False), numbers=[int(z) for z in numbers], positions=pos.tolist(),
                         lattice=[L[0].tolist(), None, None])
    rows, positions = handoff_in._boxed(st)
    fr = np.asarray(handoff_in._fractions(rows, positions), float)
    fr[:, 0] %= 1.0
    z = [int(x) for x in numbers]
    symbols = _species(z)
    cif_data = {"cell_atoms": (z, fr.tolist()), "cell_symbols": symbols, "spacegroup": 1}
    lengths = tuple(float(np.linalg.norm(r)) for r in rows)
    from mace.utils.folder_settings import rejoin_setting
    rejoin, margin = rejoin_setting(None, None)          # the converter's (MACE_REJOIN's, the folder file's, its default)
    choice, joined = C._chain_choice(cif_data, {}, z, symbols, fr.tolist(), lengths, False, rejoin, margin)
    if choice is None:
        return {"label": "rod group: not determined", "found": None, "written": 1, "lines": []}
    found = lg.find(joined.positions, list(zip(z, symbols)), pbc=(True, False, False), cell=lengths[0],
                    tolerance=lg.DEFAULT_TOLERANCE)
    lines = list(choice.lines)
    return {"label": lines[0] if lines else ("rod group 1 (P 1): no symmetry found at %g Å" % lg.DEFAULT_TOLERANCE),
            "found": int(found.number), "symbol": found.symbol, "written": int(choice.number), "lines": lines,
            "refusal": choice.refusal, "symprec": lg.DEFAULT_TOLERANCE}


def _point_row(cell, frac, numbers):
    from mace.codes.crystal.d12 import NewCifToD12 as C
    from mace.utils import lowdim_groups as lg
    if len(numbers) > LOW_DIM_ROWS_MAX:
        return _not_computed(LOW_DIM_ROWS_MAX, len(numbers))
    z = [int(x) for x in numbers]
    symbols = _species(z)
    xyz = np.asarray(frac, float).reshape(-1, 3) @ np.asarray(cell, float).reshape(3, 3)
    choice = C.molecule_point_group(z, symbols, xyz, {})
    found = lg.find(xyz, list(zip(z, symbols)), tolerance=lg.DEFAULT_TOLERANCE)
    lines = list(choice.lines)
    return {"label": lines[0] if lines else ("point group 1 (C_1): no symmetry found at %g Å" % lg.DEFAULT_TOLERANCE),
            "found": int(found.number), "schoenflies": found.schoenflies, "written": int(choice.number),
            "lines": lines, "refusal": choice.refusal, "symprec": lg.DEFAULT_TOLERANCE}


def _gated_symmetry(cell, frac, numbers, pbc):
    """symmetry() through the GUI's compute gate (section 9: the core cap, and
    one big structure at a time, since spglib needs tens of MB on a large
    supercell). Never called from inside the gate (the editor passes its own)."""
    from .compute import GATE, HEAVY_ATOMS
    return GATE.run(None, lambda: symmetry(cell, frac, numbers, pbc), heavy=len(numbers) > HEAVY_ATOMS)


SYMMETRY_INLINE_MAX = 20000     # atoms: spglib on more (minutes, gigabytes) is a task the user asks for


def _deferred_symmetry(n: int) -> Dict[str, Any]:
    return {"available": False, "not_computed": True,
            "note": f"Not computed above {SYMMETRY_INLINE_MAX:,} atoms ({n:,} here): spglib would take minutes"}


def _payload(cell, frac_or_none, cart, numbers, pbc, source, extra=None, symmetry_data=None):
    """The structure as JSON-able lists; ``symmetry_data`` is a symmetry() result the
    caller already has (the editor's), so spglib does not run twice."""
    cell = np.asarray(cell, float)
    cart = np.asarray(cart, float)
    numbers = [int(n) for n in numbers]
    if frac_or_none is None:
        frac = np.linalg.solve(cell.T, cart.T).T
    else:
        frac = np.asarray(frac_or_none, float)
    from mace.utils.spg import check_cell
    check_cell(cell, (cart, frac))               # also when the symmetry is not computed here (a large frame)
    sym = _symbols()
    out = {
        "source": source,
        "cell": cell.tolist(),
        "pbc": [bool(p) for p in pbc],
        "dimensionality": _DIM_NAMES[int(sum(pbc))],
        "numbers": numbers,
        "symbols": [sym[n] for n in numbers],
        "radii": [float(r) for r in _bond_radii(numbers)],
        "metal": [bool(m) for m in _is_metal(numbers)],
        "cart": cart.tolist(),
        "frac": frac.tolist(),
        "lattice": _lattice(cell),
        "formula": _formula(numbers),
        "reduced_formula": display_formula(numbers)[0],
        "z": display_formula(numbers)[1],
        "bond_scale": BOND_SCALE,
        "symmetry": symmetry_data if symmetry_data is not None else (
            _deferred_symmetry(len(numbers)) if len(numbers) > SYMMETRY_INLINE_MAX and all(pbc)
            else _gated_symmetry(cell, frac, numbers, pbc)),
        "origin": [0.0, 0.0, 0.0],
    }
    if extra:
        out.update(extra)
    return out


# --------------------------------------------------------------------------
# chain and residue names (BK110): the ASE per-atom string arrays labels (atom
# names) and groups ("<chain>:<resName>:<resSeq><iCode>", "A:LEU:8"), "" for an
# unnamed atom; "." stands for "" in a file (an empty extended-XYZ column cannot
# be read back). On the wire a payload's ``residues``: {groups: the unique
# groups in file order, of: each atom's index there (-1 unnamed), labels}.
# --------------------------------------------------------------------------
NAMES = ("labels", "groups")


def residues_payload(labels, groups) -> Optional[Dict[str, Any]]:
    """The payload's ``residues`` key for per-atom names; None when no atom has a group."""
    if labels is None or groups is None or len(labels) != len(groups):
        return None
    name = lambda x: x if isinstance(x, str) else ""  # noqa: E731
    groups = [name(g) for g in groups]
    if not any(groups):
        return None
    order: Dict[str, int] = {}
    of = [order.setdefault(g, len(order)) if g else -1 for g in groups]
    return {"groups": list(order), "of": of, "labels": [name(x) for x in labels]}


def residues_of(atoms) -> Optional[Dict[str, Any]]:
    """``residues`` of an ase.Atoms that carries both arrays, read by the Builder's one rule (``bio.unpack_names``: a
    file's "." is unnamed; R456-D-7)."""
    if not all(atoms.has(k) for k in NAMES):
        return None
    from mace.builder import bio
    a = bio.unpack_names(atoms.copy())
    return residues_payload(list(a.arrays["labels"]), list(a.arrays["groups"]))


def names_of(p: Dict[str, Any]) -> Optional[Tuple[List[str], List[str]]]:
    """(labels, groups) per atom from a payload's ``residues`` (a packed one too); None without one, or for other
    atoms."""
    r = p.get("residues") if isinstance(p, dict) else None
    n = (len(p["numbers"]) if "numbers" in p else int(p.get("n") or 0)) if isinstance(p, dict) else 0
    if not r or len(r.get("of") or []) != n or len(r.get("labels") or []) != n:
        return None
    groups = [r["groups"][k] if 0 <= k < len(r["groups"]) else "" for k in r["of"]]
    return [str(x) for x in r["labels"]], groups


def set_names(atoms, labels, groups) -> None:
    """The two arrays on ``atoms`` (object strings, as Structure.to_ase makes them)."""
    for k, v in zip(NAMES, (labels, groups)):
        if atoms.has(k):
            atoms.set_array(k, None)
        atoms.new_array(k, np.array([str(x) for x in v], dtype=object))


def names_for_disk(atoms):
    """A copy of ``atoms`` with its names in their on-disk form (what Save As writes to an extended XYZ): the Builder's
    one rule, ``bio.pack_names`` (an empty name is ".", a run of whitespace inside one is "_"; R456-D-7)."""
    if not any(atoms.has(k) for k in NAMES):
        return atoms
    from mace.builder import bio
    return bio.pack_names(atoms.copy())


def b_factors(residues: Optional[Dict[str, Any]], b, path: Path) -> None:
    """``residues`` gains ``b`` (one B-factor per atom, the file's tempFactor or ``B_iso_or_equiv``) when the file
    gives every named atom one, and ``b_name`` "pLDDT" for an AlphaFold model (its B column holds the per-residue
    confidence, ``_ma_qa_metric``), else "B-factor" (1.1.7: the protein cartoon's B-factor colors)."""
    if not residues or b is None or len(b) != len(residues["of"]):
        return
    if any(v is None or v != v for v, k in zip(b, residues["of"]) if k >= 0):
        return
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    plddt = re.search(r"^_ma_qa_metric\.", text, re.M) is not None and "pLDDT" in text
    residues["b"] = [round(float(v), 2) if v is not None and v == v else None for v in b]
    residues["b_name"] = "pLDDT" if plddt else "B-factor"


def macromolecular_cif(path: Path) -> bool:
    """A CIF whose atoms are an mmCIF ``_atom_site`` loop with residue names (``label_comp_id``): a protein or a
    nucleic acid from the PDB or AlphaFold DB, not a crystal CIF (``_atom_site_label``)."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return re.search(r"^\s*_atom_site\.label_comp_id\b", text, re.M) is not None


def read_residue_file(path: Path) -> Dict[str, Any]:
    """A protein's mmCIF as the viewer draws it: its deposited atoms (model 1, the first alternate location of
    each, waters kept) as a molecule, with their names (``mace.builder.bio.read_residues``, BK110)."""
    from mace.builder import bio
    b: List[Any] = []
    try:
        s = bio.read_residues(path, waters=True, b=b)
    except LookupError:
        raise ValueError(f"no atoms in model 1 of {Path(path).name}") from None
    pos = np.asarray(s.positions, float).reshape(-1, 3)
    span = np.ptp(pos, axis=0) if len(pos) else np.ones(3)
    out = _payload(np.diag(np.maximum(span, 0.5)), None, pos - pos.min(0), s.numbers, (False, False, False),
                   {"kind": "cif", "path": str(path)},
                   symmetry_data={"available": False, "note": "A protein's deposited atoms are drawn as a molecule"})
    out["residues"] = residues_payload(s.labels, s.groups)
    b_factors(out["residues"], b, path)
    return out


def pdb_names(payload: Dict[str, Any], path: Path) -> Dict[str, Any]:
    """A PDB file's payload (ASE's geometry, as 1.1.6 read it) with the names of its atoms: each atom that the
    residue reader reads at the same position (``bio.read_residues``: model 1, the first alternate location of each
    atom, waters kept) gets its names; a later alternate location is unnamed. When an atom of the residue reader is
    not among ASE's (another model), the names are left out. A file without CRYST1 is drawn from its lowest
    corner (the molecule branch of _read_any), so its positions are compared from there."""
    from mace.builder import bio
    b_read: List[Any] = []
    try:
        s = bio.read_residues(path, waters=True, b=b_read)
    except (ValueError, LookupError, OSError):
        return payload
    pos = np.asarray(s.positions, float).reshape(-1, 3)
    if payload.get("no_cell") and len(pos):
        pos = pos - pos.min(0)
    where = {(int(z), tuple(np.round(np.asarray(p, float), 3))): k
             for k, (z, p) in enumerate(zip(payload["numbers"], payload["cart"]))}
    labels, groups = [""] * len(payload["numbers"]), [""] * len(payload["numbers"])
    b: List[Any] = [None] * len(payload["numbers"])
    for z, p, label, group, bv in zip(s.numbers, pos, s.labels, s.groups, b_read):
        k = where.get((int(z), tuple(np.round(p, 3))))
        if k is None:
            return payload
        labels[k], groups[k], b[k] = label, group, bv
    res = residues_payload(labels, groups)
    if res:
        b_factors(res, b, path)
        payload["residues"] = res
    return payload


def reduced_formula(numbers: Sequence[int]) -> Tuple[str, int]:
    """(reduced formula, Z): elements in ascending Pauling electronegativity,
    as pymatgen writes them (SiO2, GaAs, CsPbI3, NaHCO3), with the number of
    formula units in the cell. A single element reads C with Z = 8.
    (mace.utils.formula, which the CLI uses too)"""
    from mace.utils.formula import count_symbols, reduced_formula as _reduced
    sym = _symbols()
    return _reduced(count_symbols(sym[int(n)] for n in numbers))


def display_formula(numbers: Sequence[int]) -> Tuple[str, int]:
    """(reduced formula, Z) as the viewer shows it: ``reduced_formula``'s order, an organic formula in Hill order
    (mace.utils.formula.display_reduced, the Materials list's rule)."""
    from mace.utils.formula import count_symbols, display_reduced
    sym = _symbols()
    return display_reduced(count_symbols(sym[int(n)] for n in numbers))


def reduce_formula_text(formula: str) -> Optional[Tuple[str, int]]:
    """'F4Li4' (a cell formula, as materials.db stores it) -> ('LiF', 4).
    None when the text is not a plain formula (brackets, charges, ...)."""
    from mace.utils.formula import parse_formula, reduced_formula as _reduced
    counts = parse_formula(formula)
    return _reduced(counts) if counts else None


def _formula(numbers: Sequence[int]) -> str:
    """The cell's full formula in Hill order, as ase writes it (C and H first)."""
    from mace.utils.formula import count_symbols, format_formula
    sym = _symbols()
    return format_formula(count_symbols(sym[int(n)] for n in numbers), "hill-ase")


# --------------------------------------------------------------------------
# readers
# --------------------------------------------------------------------------

def _p1_cif_atoms(path: Path, warn=None):
    """A P1 CIF with full occupancies, read without ase's symmetry expansion:
    ase.io.read checks every atom against every other one for duplicates,
    which takes minutes for a few thousand atoms (8000: 190 s), and with one
    operation and no partial sites it gives the very same atoms. None for
    anything else, which then takes ase's own path. ``warn`` gets the line
    about missing atoms (``cif_symbols.missing_atoms``)."""
    try:
        from ase.io.cif import parse_cif
        from mace.utils.cif_symbols import _check_cell_tags, _missing, check_rows, normalize_block
        check_rows(path)
        blocks = [b for b in map(normalize_block, parse_cif(str(path))) if b.has_structure()]
        if not blocks:
            return None
        b = blocks[-1]                                # ase.io.read's default: the last one
        if len(b.get_spacegroup(True).get_symop()) != 1:
            return None
        occ = b.get("_atom_site_occupancy")
        if occ is not None and any(abs(float(x) - 1.0) > 1e-6 for x in occ):
            return None
        _check_cell_tags(b)
        atoms = b.get_unsymmetrized_structure()
        line = _missing(path, b, atoms)
        if line and warn:
            warn(line)
        return atoms
    except Exception:
        return None


def cif_deck_origin(path: Path, atoms):
    """``atoms`` as cif2d12 writes them for the deck (the GUI and
    ``mace preopt`` both read CIFs through this).

    Without listed operators ase expands a CIF in origin choice 1. For the
    24 space groups with two origins cif2d12 reads which origin the CIF
    uses (its tags, else its atoms: NewCifToD12.resolve_cif_origin) and
    expands the records in that one. Same rule here, so the GUI shows the
    8-atom diamond and the 4-atom FeSe the decks describe, not ase's
    overlapping atoms. A CIF whose origin cannot be told raises
    ValueError, as cif2d12 refuses it."""
    sg = atoms.info.get("spacegroup")
    no = getattr(sg, "no", None)
    if no not in _TWO_ORIGINS:
        return atoms
    try:
        from mace.codes.crystal.d12 import NewCifToD12 as cif2d12
    except Exception:
        return atoms
    try:
        if cif2d12._cif_lists_symops(str(path)):
            return atoms
        records = cif2d12._parse_cif_atom_site_records(str(path))
        if not records:
            return atoms
        cellpar = atoms.cell.cellpar()
        with contextlib.redirect_stdout(io.StringIO()):
            choice, _ = cif2d12.resolve_cif_origin(str(path), no, records, cellpar,
                                                   None, False)
    except cif2d12.AmbiguousOriginError as exc:
        raise ValueError(f"{Path(path).name}: {exc}") from None
    except Exception:
        return atoms
    if choice is None or choice == getattr(sg, "setting", 1):
        return atoms
    # The same expansion cif2d12 writes, rebuilt with ase's crystal so the
    # atoms keep the group and spacegroup_kinds that mace preopt writes its
    # CIF from.
    from ase.spacegroup import crystal
    return crystal(records[0], records[1], spacegroup=no, setting=choice,
                   cellpar=cellpar, onduplicates="keep")


def read_cif(path: Path, setting: Optional[str] = None) -> Dict[str, Any]:
    """A CIF's payload; ``setting`` (Read as..., ``cif_setting``): the setting a file without symmetry operators
    is in, instead of the one it names (``mace.utils.read_as``; the source then carries ``read_as``)."""
    import warnings
    from mace.utils.cif_symbols import read_cif as _read_cif
    from mace.utils.spg import check_cellpar
    source = {"kind": "cif", "path": str(path)}
    if setting is not None:
        from mace.utils import read_as
        atoms, line = read_as.read_atoms(path, setting)
        source["read_as"] = dict(atoms.info["read_as"], line=line)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            missing: List[str] = []
            atoms = _p1_cif_atoms(path, missing.append)
            if atoms is None:
                atoms = cif_deck_origin(path, _read_cif(path, warn=missing.append))
            if missing:
                from mace.utils.cif_symbols import HYDROGEN_LEFT
                source["note" if HYDROGEN_LEFT in missing[-1] else "warning"] = missing[-1]
            check_cellpar(atoms.cell.cellpar())
    from mace.utils.mcif import site_labels     # the file's site labels, by the rule `mace convert` reads them with
    labels = site_labels(path, atoms)
    return _payload(atoms.cell.array, atoms.get_scaled_positions(wrap=False),
                    atoms.positions, atoms.numbers, (True, True, True), source,
                    {"site_labels": labels} if labels else None)


def read_as_choices(path: Path, now=None) -> Dict[str, Any]:
    """Read this file as...'s rows for ``path`` (``mace.utils.read_as.choices``; ``now``: the document's atoms,
    whose row is marked) and why the group is disabled (None when it is not)."""
    from mace.utils import read_as
    reason = read_as.refusal(path) if Path(path).suffix.lower() in (".cif", ".mcif") else READ_AS_NO_CIF
    if reason and read_as.KEY in reason and "symmetry operators" not in reason:
        reason = READ_AS_NO_CIF if "not one" in reason else READ_AS_NO_GROUP
    if reason and "symmetry operators" in reason:
        reason = READ_AS_OPERATORS
    return {"rows": [] if reason else read_as.choices(path, now), "reason": reason}


#: Read this file as...'s disabled reasons (the GUI's words)
READ_AS_NO_CIF = "Read as… needs a structure opened from a CIF file"
READ_AS_OPERATORS = "This file lists its symmetry operators and is read by them"
READ_AS_NO_GROUP = "This file names no space group above 1: there is no setting to choose"
READ_AS_EDITED = "Undo your edits first: Read as… builds the atoms again from the file"


def read_d12(path: Path) -> Dict[str, Any]:
    """A 3D deck: asymmetric unit + space group expanded with ase (d12_atoms).

    An EXTERNAL / DLVINPUT deck has no geometry of its own: it is drawn from
    the file its job would stage as fort.34, else from its run's .out, and the
    payload's source says which (``geometry_from``, ``geometry_staged``)."""
    if external_keyword(path):
        return _read_external_d12(Path(path))
    atoms, sg = d12_atoms(path)
    source = {"kind": "d12", "path": str(path), "deck_spacegroup": sg}
    # records that edit this geometry (a supercell, substituted atoms, ...):
    # CRYSTAL runs the edited structure; the drawing is the one before them
    from mace.preopt import deckscan
    edits = deckscan.scan(Path(path).read_text(errors="replace"))["geometry_edits"]
    if edits:
        source["geometry_edits"] = edits
    pbc = tuple(bool(x) for x in atoms.pbc)
    out = _payload(atoms.cell.array, atoms.get_scaled_positions(wrap=False),
                   atoms.positions, atoms.numbers, pbc, source)
    if not all(pbc):
        out.update(nonperiodic_payload(atoms))
    return out


def companion_stamp(path: Path) -> Tuple:
    """For an EXTERNAL / DLVINPUT deck, the (name, mtime_ns, size) of every
    file its drawing may come from (and of its job script, which names the
    staged one), None for a missing one; () for any other file. Part of the
    parse-cache key, so a changed .ext or .out redraws the deck."""
    path = Path(path)
    if path.suffix.lower() != ".d12" or not external_keyword(path):
        return ()
    from mace.submission.external_geometry import UNSTAGED_SUFFIXES, fort34_sources
    files = fort34_sources(path) + [path.with_suffix(x) for x in UNSTAGED_SUFFIXES] + [
        path.parent / "fort.34", path.with_suffix(".out"), path.with_suffix(".sh")]
    out = []
    for f in dict.fromkeys(files):
        try:
            st = f.stat()
            out.append((str(f), int(st.st_mtime_ns), int(st.st_size)))
        except OSError:
            out.append((str(f), None))
    return ("companions",) + tuple(out)


def _read_external_d12(path: Path) -> Dict[str, Any]:
    from mace.submission.external_geometry import fort34_source, unstaged_geometry_files
    staged = fort34_source(path)
    if staged is not None:
        candidates = [(staged, True)]
    else:
        candidates = [(p, False) for p in unstaged_geometry_files(path)]
    out = path.with_suffix(".out")
    if out.is_file():
        candidates.append((out, False))
    if not candidates:
        raise ValueError(_missing_external_message(path))
    src, is_staged = candidates[0]
    if src.suffix.lower() == ".out":
        data = read_out(src, -1)
    else:
        try:
            data = read_any(src, "fort34", box=False)
        except Exception as exc:  # noqa: BLE001 - read_fort34 says which record is wrong
            why = str(exc)
            if why.startswith(f"{src.name} is not a readable fort.34: "):
                why = why[len(f"{src.name} is not a readable fort.34: "):]
            raise ValueError(f"{path.name} reads its geometry from {src.name} (fort.34), "
                             f"which cannot be read: {why}") from exc
    data["source"] = {"kind": "d12", "path": str(path), "geometry_from": str(src),
                      "geometry_staged": is_staged,
                      "geometry_keyword": external_keyword(path)}
    return data


_DIM_LINE = re.compile(r"DIMENSIONALITY OF THE SYSTEM\s+(\d)\s*$")


def _out_dimensionality(lines: List[str]) -> int:
    """The dimensionality of a CRYSTAL output's ``lines`` from the one reader,
    ``mace.codes.crystal.dimensionality.from_text`` (the first DIMENSIONALITY
    line, else a properties run's primitive cell, else the banner; decision 23),
    or 3 when it finds none. ``_DIM_BANNERS`` and ``_DIM_LINE`` no longer decide."""
    from mace.codes.crystal.dimensionality import from_text
    value, _ = from_text("\n".join(lines))
    return value if value is not None else 3


# A molecule (dimensionality 0) prints no PRIMITIVE CELL block: its geometry is
# the "ATOMS IN THE ASYMMETRIC UNIT" table in Angstrom under one of these headers.
MOLECULE_BLOCK_START = re.compile(
    r"^\s*(GEOMETRY FOR WAVE FUNCTION|FINAL OPTIMIZED GEOMETRY) - DIMENSIONALITY OF THE SYSTEM\s+0\s*$")
_UNIT_CELL_ATOMS = re.compile(r"ATOMS IN THE UNIT CELL:\s*(\d+)")
_MPI_NOISE = re.compile(r"\s*PROCESS\s+\d+\s+OF\s+\d+\s+WORKING\s*")


def molecule_blocks(lines: List[str]) -> List[Dict[str, Any]]:
    """Every molecule geometry table of a CRYSTAL output, in order, as blocks
    shaped like ``seekpath_interface._geometry_blocks``' (``line``, ``params``,
    ``numbers``, ``positions`` in Angstrom, ``final``, ``opt_point``,
    ``n_atoms``) plus ``complete``: the table has ended (the blank line after
    its last row) with as many rows as CRYSTAL announced. Atom rows are read
    by the same ``_atom_row`` the periodic parser uses. A table cut by the end
    of ``lines`` (a run still writing it) is returned with ``complete`` False."""
    from mace.codes.crystal.d3.seekpath_interface import _atom_row
    out: List[Dict[str, Any]] = []
    n = len(lines)
    i = 0
    while i < n:
        m = MOLECULE_BLOCK_START.match(lines[i])
        if not m:
            i += 1
            continue
        block = {"line": i, "params": {"a": _DUMMY, "b": _DUMMY, "c": _DUMMY, "alpha": 90.0, "beta": 90.0,
                                       "gamma": 90.0},
                 "numbers": [], "positions": [], "final": m.group(1).startswith("FINAL"),
                 "opt_point": False, "n_atoms": None, "complete": False, "molecule": True}
        j = i + 1
        header = False
        while j < n and j < i + 8:
            mm = _UNIT_CELL_ATOMS.search(lines[j])
            if mm:
                block["n_atoms"] = int(mm.group(1))
            if "X(ANGSTROM)" in lines[j]:
                header = True
                j += 1
                break
            j += 1
        if not header:
            i += 1
            continue
        while j < n and lines[j].lstrip().startswith("*"):
            j += 1
        while j < n:
            row = _atom_row(lines[j])
            if row is None and "PROCESS" in lines[j] and j + 1 < n:
                # another MPI rank's "PROCESS n OF m WORKING" written into the middle of a row: the
                # rest of the row went to the next line (seen in real Pcrystal outputs)
                fixed = _MPI_NOISE.sub(" ", lines[j]).rstrip() + " " + lines[j + 1].strip()
                row = _atom_row(fixed)
                if row is not None:
                    j += 1
            if row is None:
                break
            block["numbers"].append(row[0])
            block["positions"].append(row[1])
            j += 1
        ended = j < n            # a line after the last row: the table is over
        block["complete"] = bool(ended and block["numbers"]
                                 and (block["n_atoms"] is None or len(block["numbers"]) >= block["n_atoms"]))
        block["end_line"] = j
        out.append(block)
        i = j
    return out


def read_out_frames(path: Path) -> Dict[str, Any]:
    """Every geometry block of a CRYSTAL output, with the SCF energy of each."""
    from mace.codes.crystal.d3.seekpath_interface import _geometry_blocks

    text = Path(path).read_text(errors="replace")
    lines = text.splitlines()
    dim = _out_dimensionality(lines)
    blocks = _geometry_blocks(lines)
    frames = []
    for n, block in enumerate(blocks):
        stop = blocks[n + 1]["line"] if n + 1 < len(blocks) else len(lines)
        energy = None
        for j in range(block["line"], stop):
            m = _ENERGY.search(lines[j])
            if m:
                try:
                    energy = float(m.group(1))
                except ValueError:
                    pass
                break
        s = _block_structure(block, dim)
        if s is None:
            continue
        label = ("final" if block["final"] else
                 "OPT point" if block["opt_point"] else "initial")
        frames.append({"structure": s, "energy_au": energy, "label": label,
                       "line": block["line"] + 1})
    if not frames:
        # a molecule: no PRIMITIVE CELL block, its Angstrom tables instead (only whole ones)
        mol = [b for b in molecule_blocks(lines) if b["complete"]]
        if mol:
            dim = 0
        for n, block in enumerate(mol):
            stop = mol[n + 1]["line"] if n + 1 < len(mol) else len(lines)
            energy = None
            for j in range(block["line"], stop):
                m = _ENERGY.search(lines[j])
                if m:
                    try:
                        energy = float(m.group(1))
                    except ValueError:
                        pass
                    break
            s = _block_structure(block, 0)
            if s is not None:
                frames.append({"structure": s, "energy_au": energy, "label": "final" if block["final"] else "initial",
                               "line": block["line"] + 1})
    status = None
    for line in reversed(lines):
        if "OPT END" in line:
            status = line.strip()
            break
    return {"frames": frames, "dimensionality": _DIM_NAMES[dim], "opt_status": status,
            "is_opt": any(f["label"] != "initial" for f in frames)}


def frame_payload(frame: Dict[str, Any], source: Dict[str, Any]) -> Dict[str, Any]:
    s = frame["structure"]
    return _payload(s["cell"], s["frac"], s["cart"], s["numbers"], s["pbc"], source,
                    {"energy_au": frame["energy_au"], "frame_label": frame["label"],
                     "origin": np.asarray(s.get("origin", np.zeros(3))).tolist(),
                     **_vacuum_vectors_of(s)})


def read_out(path: Path, frame: int = -1) -> Dict[str, Any]:
    data = read_out_frames(path)
    if not data["frames"]:
        raise ValueError("No geometry in this output: CRYSTAL stopped before printing one (see the end of the output)")
    f = data["frames"][frame]
    out = frame_payload(f, {"kind": "out", "path": str(path)})
    out["n_frames"] = len(data["frames"])
    out["opt_status"] = data["opt_status"]
    return out


class UnreadableStructure(ValueError):
    """A parser stopped on the file (a missing record, a bad number): said in
    words, as a ValueError, so the server answers 400 with the reason instead
    of a parser's bare KeyError text."""


def _unreadable(path: Path, exc: Exception) -> UnreadableStructure:
    detail = str(exc).strip("'\"") or type(exc).__name__
    if isinstance(exc, KeyError):
        detail = f"no {detail} in it"
    return UnreadableStructure(f"cannot read the structure in {Path(path).name}: {detail}")


def read_structure(path: Path, frame: int = -1) -> Dict[str, Any]:
    """The structure in a file, as the payload the viewer draws."""
    try:
        return _read_structure(path, frame)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise _unreadable(path, exc) from exc


def _read_structure(path: Path, frame: int = -1) -> Dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix == ".cif":
        # a protein's mmCIF (its _atom_site loop names the residues) before the crystal CIF reader
        return read_residue_file(path) if macromolecular_cif(path) else read_cif(path)
    if suffix == ".d12":
        return read_d12(path)
    if suffix in (".out", ".o", ".log"):
        return read_out(path, frame)
    from .filekind import CODE_STRUCTURE_KINDS, kind_by_name
    kind = kind_by_name(path.name)
    if kind in ("xyz", "poscar"):
        with open(path, "rb") as fh:
            fmt = sniff(path.name, fh.read(4096)) or ("poscar" if kind == "poscar" else "xyz")
        return read_any(path, fmt, box=False)
    if kind == "fort34":
        return read_any(path, kind, box=False)
    if kind in ASE_ONLY:
        out = read_any(path, kind, box=False)
        return pdb_names(out, path) if kind == "pdb" else out
    if kind in CODE_STRUCTURE_KINDS:
        return _code_structure(path, kind, frame)
    raise ValueError(f"not a structure file: {path.name}")


def moments_extra(moments) -> Dict[str, Any]:
    """A payload's ``moments`` key: one signed magnetic moment per atom (muB, the payload's atom order), only when at
    least one atom has a moment; {} otherwise, so a structure without moments keeps its payload as it was."""
    m = [float(x) for x in (moments if moments is not None else [])]
    return {"moments": m} if any(x != 0.0 for x in m) else {}


def _code_structure(path: Path, kind: str, frame: int = -1) -> Dict[str, Any]:
    """A QE or LAMMPS file's structure, read by its code's own reader (no parser here): a .pwi by
    ``qe.read.input_structure``, a .pwo by ``qe.read.final_structure`` (the final structure), a .lmp by
    ``lammps.read.input_structure`` (its .data and run record), a .lammpstrj frame (the last by default) by
    ``lammps.read.dump_frames`` and ``frame_structure`` (the run's record beside it). A ValueError says why
    there is none (the explorer then opens the file as text). A magnetic CIF (.mcif) is the cell
    ``mace.utils.mcif.read_mcif`` expands, as the codes' setup reads it (``codes.cli._read_cif``)."""
    if kind == "mcif":
        from mace.codes import cli
        try:
            atoms = cli._read_cif(path)
        except cli._Refused as exc:
            raise ValueError(str(exc)) from None
        source = {"kind": kind, "path": str(path)}
        return _payload([list(v) for v in atoms.cell[:]], None, [list(p) for p in atoms.positions],
                        [int(z) for z in atoms.numbers], (True, True, True), source,
                        {**({"site_labels": [str(x) for x in atoms.arrays["labels"]]} if atoms.has("labels") else {}),
                         **moments_extra(atoms.get_initial_magnetic_moments())})
    if kind in ("pwi", "pwo"):
        from mace.codes.qe import read as qe_read
        s = qe_read.input_structure(path) if kind == "pwi" else qe_read.final_structure(path)
    else:
        from mace.codes.lammps import read as lmp_read
        if kind == "lmp":
            s = lmp_read.input_structure(path)
            # an MD run's input: its box is M copies of this input cell (LK17); the run's atoms and its dump beside
            # the input (by name), read from the run's own files, for the Inspector's line and its Open button
            if lmp_read.kind_of(lmp_read.read_text(path), None) == "MD":
                fr = lmp_read.Frame(lmp_read.sidecar_of(path))
                extra = {"run_atoms": fr.M * fr.N}
                if path.with_suffix(".lammpstrj").is_file():
                    extra["run_dump"] = path.with_suffix(".lammpstrj").name
                return code_payload(s, {"kind": kind, "path": str(path)}, extra=extra)
        else:
            # one frame read: the last from the file's end, any other through the dump's frame index
            head = ""
            try:
                head, rec = lmp_read.dump_frame(path, frame)
                if rec is None:
                    raise ValueError(f"no frame in {path.name}")
                # <name>.lammpstrj and <name>_final.lammpstrj are run <name>'s (lammps/read.py's file names)
                stem = path.stem[:-len("_final")] if path.stem.endswith("_final") else path.stem
                run = lmp_read.Run(path.with_name(stem + ".log"))
                if not run.path(".mace.json").is_file() and lmp_read.dump_has_elements(head):
                    # no run record: the dump's own element names (U-200)
                    s = lmp_read.frame_structure_alone(rec, lmp_read.dump_pbc(head))
                    return code_payload(s, {"kind": kind, "path": str(path)}, extra={"run_record": False},
                                        symmetry_data=frame_symmetry(len(s.numbers)))
                s = lmp_read.frame_structure(run, rec)
            except MemoryError:
                from mace.core.trajectory import out_of_memory
                try:
                    atoms = lmp_read.dump_atoms(head or lmp_read.dump_head(path))
                except (OSError, MemoryError):
                    atoms = None
                raise ValueError(out_of_memory(path, atoms)) from None
            return code_payload(s, {"kind": kind, "path": str(path)}, symmetry_data=frame_symmetry(len(s.numbers)))
    if s is None:
        raise ValueError(f"no structure in {path.name}")
    return code_payload(s, {"kind": kind, "path": str(path)})


def code_payload(s, source, extra=None, symmetry_data=None) -> Dict[str, Any]:
    """A code reader's ``Structure`` as the payload the viewer draws: a 3D cell as it is, a slab, polymer or molecule
    in the box ``to_ase`` gives it, read by the low-dimensional rule."""
    if all(s.pbc):
        return _payload([list(v) for v in s.lattice], None, [list(p) for p in s.positions], s.numbers, s.pbc, source,
                        extra, symmetry_data)
    atoms = s.to_ase(vacuum=SAVE_VACUUM)
    out = _low_dim_extxyz(atoms.cell.array, atoms.positions, atoms.numbers, s.pbc, source, symmetry_data)
    if extra:
        out.update(extra)
    return out


#: atoms of all a trajectory's frames together up to which each frame's symmetry is computed; above it the first and
#: the last frame only (spglib or the point group finder once per frame of a long run would hold the Timeline back)
FRAME_SYMMETRY_ATOMS = 20000
FRAME_SYMMETRY_NOTE = "Symmetry is computed for the first and the last frame of a trajectory this large"
#: atoms of one LAMMPS dump frame above which its symmetry is not computed when it is shown or listed (spglib took
#: 0.4 s at 1,000 atoms, 1.6 s at 2,000, 11 s at 5,000 and 54 s at 10,000); Settings › Files changes it
#: (``files.frameSymmetryAtoms``) and the Inspector's Compute Now asks for it
FRAME_SYMMETRY_MAX = 2000


def frame_symmetry_max() -> int:
    """``FRAME_SYMMETRY_MAX``, or the GUI setting that changes it."""
    try:
        from . import settings as gui_settings
        value = gui_settings.load().get("files.frameSymmetryAtoms")
    except Exception:  # boundary: an unreadable settings file keeps the default
        value = None
    return int(value) if value is not None else FRAME_SYMMETRY_MAX


def frame_symmetry(n: int, limit: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """None (computed as any structure's) for a dump frame of at most the limit's atoms, else the symmetry left to a
    request: the Inspector's Compute Now."""
    limit = frame_symmetry_max() if limit is None else limit
    if n <= limit:
        return None
    return {"available": False, "not_computed": True,
            "note": f"Not computed for a trajectory frame of {n:,} atoms (more than {limit:,}): Compute Now finds it"}


def frame_payloads(frames, source, symmetry_max: Optional[int] = None) -> List[Dict[str, Any]]:
    """A trajectory's frames (animexport's document frames: numbers, cart, cell rows, pbc, label) as the payloads
    the viewer draws, each read as the file's own frame opens (``code_payload``): the Timeline steps them (F456-66).
    Each frame's symmetry while all the frames hold at most FRAME_SYMMETRY_ATOMS atoms together, else the first's
    and the last's only. ``symmetry_max`` (a dump's frames): a frame of more atoms has none computed (``frame_symmetry``)."""
    from mace.core.structure import Structure
    n = len(frames)
    each = sum(len(f["numbers"]) for f in frames) <= FRAME_SYMMETRY_ATOMS
    out = []
    for k, f in enumerate(frames):
        pbc = tuple(bool(p) for p in f["pbc"])
        rows = list(f["cell"]) if f["cell"] is not None else [None, None, None]
        s = Structure.from_cell([int(z) for z in f["numbers"]], np.asarray(f["cart"], float).tolist(),
                                [list(r) if p else None for r, p in zip(rows, pbc)], pbc=pbc)
        sym = None if each or k in (0, n - 1) else {"available": False, "note": FRAME_SYMMETRY_NOTE}
        if symmetry_max is not None and sym is None:
            sym = frame_symmetry(len(f["numbers"]), symmetry_max)
        out.append(code_payload(s, source, None, sym))
    return out


# molecular and other formats ase reads (plan E10): explorer kind -> ase format.
# A fort.34 is not one of them: ase's reader refuses any symmetry beyond P1 (read_fort34)
ASE_ONLY = {"mol": "mol", "pdb": "proteindatabank", "gen": "gen"}


# --------------------------------------------------------------------------
# before / after comparison (VESTA-style)
# --------------------------------------------------------------------------

# The bond radius of the heavy cations whose ionic bonds are much longer than their covalent
# radius (Ag-Cl 2.89 Å in AgCl, Pb-O 2.8 Å in PbTiO3: 1.17-1.35 x the covalent sum): Shannon's
# six-coordinate ionic radius + 0.785 Å, the mean (Shannon - Cordero) of the common anions, so a
# cation-anion pair reaches the ionic sum. The same values as geom/core.js BOND_EXTRA (whose
# third decimal tells them from the covalent radii there); metal-metal pairs are never bonds here.
BOND_EXTRA = {46: 1.645, 47: 1.935, 48: 1.735, 49: 1.585, 78: 1.586, 79: 1.635, 80: 1.805, 81: 2.285,
              82: 1.975, 83: 1.815}


def _bond_radii(numbers):
    """The radii bonds are drawn and tabulated with: covalent, or BOND_EXTRA for a heavy cation."""
    rad = _covalent(numbers)
    for k, n in enumerate(numbers):
        z = int(n) % 100 or int(n) if int(n) > 118 else int(n)
        if z in BOND_EXTRA:
            rad[k] = BOND_EXTRA[z]
    return rad


# H, He, B, C, N, O, F, Ne, Si, P, S, Cl, Ar, Ge, As, Se, Br, Kr, Sb, Te, I,
# Xe, At, Rn: everything else counts as a metal for drawing bonds.
_NONMETALS = frozenset({1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34,
                        35, 36, 51, 52, 53, 54, 85, 86})


def _is_metal(numbers):
    """Metal-metal pairs get no bond, as VESTA draws ionic solids: covalent
    radii alone would join the cations of MgO, NaCl or LiF (Mg-Mg 2.98 A
    is inside 1.2 x 2 x 1.41 A)."""
    return np.array([int(n) not in _NONMETALS for n in numbers], bool)


# --------------------------------------------------------------------------
# slabs, polymers and molecules (1.1.6): what the editor keeps beside the atoms
# --------------------------------------------------------------------------
SAVE_VACUUM = 15.0     # Å of vacuum a CIF or POSCAR of a slab, polymer or molecule gets (the slab builder's default)


def _vacuum_vectors_of(s: Dict[str, Any]) -> Dict[str, Any]:
    vv = s.get("vacuum_vectors")
    if not vv or not any(v is not None for v in vv):
        return {}
    return {"vacuum_vectors": [None if v is None else np.asarray(v, float).tolist() for v in vv]}


def nonperiodic_info(p: Dict[str, Any]) -> Dict[str, Any]:
    """What an edit session of a non-3D payload keeps in ``atoms.info``: the drawing
    box's origin and the file's own vacuum vectors."""
    out = {"mace_origin": [float(x) for x in (p.get("origin") or [0.0, 0.0, 0.0])]}
    vv = p.get("vacuum_vectors")
    if vv and any(v is not None for v in vv):
        out["mace_vacuum_vectors"] = [None if v is None else [float(x) for x in v] for v in vv]
    return out


def nonperiodic_payload(atoms) -> Dict[str, Any]:
    """The payload keys of a non-3D session's structure (the inverse of nonperiodic_info)."""
    info = atoms.info or {}
    out = {"origin": [float(x) for x in info.get("mace_origin", [0.0, 0.0, 0.0])]}
    if info.get("mace_vacuum_vectors"):
        out["vacuum_vectors"] = info["mace_vacuum_vectors"]
    return out


def repeated_info(info, repeats, spacing) -> Dict[str, Any]:
    """The ``mace_`` keys of a slab, polymer or molecule repeated along its non-periodic axes
    (builders.supercell's info: repeats, spacing): along a repeated axis the vacuum vector becomes the
    new block's period (repeats x the spacing used), so a further repeat continues the same lattice
    instead of landing on the copies already made."""
    out = {k: v for k, v in (info or {}).items() if str(k).startswith("mace_")}
    if not any(int(r) > 1 and spacing[k] is not None for k, r in enumerate(repeats or [])):
        return out
    vv = list(out.get("mace_vacuum_vectors") or [None, None, None])
    for k in range(3):
        if int(repeats[k]) > 1 and spacing[k] is not None:
            vv[k] = [float(x) * int(repeats[k]) for x in spacing[k]]
    out["mace_vacuum_vectors"] = vv
    return out


def vacuum_cell(atoms, vacuum: float = SAVE_VACUUM):
    """A copy of a slab, polymer or molecule for an extended XYZ (which keeps the pbc): each
    non-periodic cell vector is the structure's vacuum vector (the file's own, a CRYSTAL output's 500 Å,
    when it holds the atoms), else spans the atoms plus ``vacuum`` Å as boxed() does; the positions
    stay. read_any reads it back as the same slab with that vacuum. The ``mace_`` keys are dropped."""
    a = atoms.copy()
    a.info = {k: v for k, v in (atoms.info or {}).items() if not str(k).startswith("mace_")}
    pbc = [bool(x) for x in atoms.pbc]
    if all(pbc):
        return a
    box = np.array(atoms.cell.array, float)
    cell = box.copy()
    file_vectors = (atoms.info or {}).get("mace_vacuum_vectors") or [None, None, None]
    cart = np.asarray(atoms.positions, float)
    for k in range(3):
        if pbc[k]:
            continue
        v = vacuum_vector(box, cart, k, "cell", file_vectors=file_vectors) if file_vectors[k] is not None else None
        held = v is not None and np.allclose(v, file_vectors[k])
        cell[k] = v if held else vacuum_vector(box, cart, k, "gap", vacuum)
    a.set_cell(cell, scale_atoms=False)
    return a


def _low_dim_extxyz(cell, cart, numbers, pbc, source, symmetry_data=None) -> Dict[str, Any]:
    """An extended XYZ slab, polymer or molecule (pbc not all T) drawn as its CRYSTAL output is: each
    non-periodic cell vector keeps its direction and spans the atoms (from the lowest one, the drawing
    box's origin), the file's own vector kept as the vacuum vector when it holds the atoms."""
    cell = np.array(cell, float)
    cart = np.asarray(cart, float)
    box, vv = cell.copy(), [None, None, None]
    origin = np.zeros(3)
    rec = np.linalg.inv(cell).T
    for k in range(3):
        if pbc[k]:
            continue
        u = cell[k] / np.linalg.norm(cell[k])
        nu = rec[k] / np.linalg.norm(rec[k])
        cos = float(u @ nu) or 1.0
        h = cart @ nu if len(cart) else np.zeros(1)
        height = float(h.max() - h.min())
        if float(cell[k] @ nu) > height + 1e-6:
            vv[k] = cell[k].tolist()
        box[k] = u * max(height, 0.5) / cos
        origin += u * float((cart @ u).min() if len(cart) else 0.0)
    out = _payload(box, None, cart, numbers, pbc, source, symmetry_data=symmetry_data)
    out["origin"] = origin.tolist()
    if any(v is not None for v in vv):
        out["vacuum_vectors"] = vv
    return out


def _open_directions(cell: np.ndarray, pbc) -> np.ndarray:
    """``cell`` with each zero vector along a non-periodic axis replaced by a unit
    vector normal to the other two (right-handed), or to the one that is there,
    or the Cartesian axis when there is none: a zero vector cannot be stretched
    into a vacuum box."""
    cell = np.array(cell, float)
    for k in range(3):
        if pbc[k] or np.linalg.norm(cell[k]) > 1e-6:
            continue
        d = np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3])
        if np.linalg.norm(d) < 1e-6:
            there = [v / np.linalg.norm(v) for v in cell if np.linalg.norm(v) > 1e-6]
            if there:
                v = there[0]
                e = np.eye(3)[int(np.argmin(np.abs(v)))]
                d = e - (e @ v) * v
            else:
                d = np.eye(3)[k]
        cell[k] = d / np.linalg.norm(d)
    return cell


def boxed(atoms, vacuum: float = SAVE_VACUUM):
    """A 3D-periodic copy of a slab, polymer or molecule for a format that has no
    pbc (CIF, POSCAR): each non-periodic cell vector keeps its direction and spans
    the atoms plus ``vacuum`` Å (measured perpendicular to the other two vectors),
    the atoms centered in it. A non-periodic vector that is missing (a plain XYZ
    has no cell at all) gets the direction normal to the other two. A periodic
    copy comes back unchanged."""
    a = atoms.copy()
    a.info = {k: v for k, v in (atoms.info or {}).items() if not str(k).startswith("mace_")}
    pbc = [bool(x) for x in atoms.pbc]
    if all(pbc):
        return a
    cell = _open_directions(np.array(atoms.cell.array, float), pbc)
    pos = np.array(atoms.positions, float)
    for k in range(3):
        if pbc[k]:
            continue
        u = cell[k] / max(np.linalg.norm(cell[k]), 1e-12)
        j, m = [x for x in range(3) if x != k]
        nrm = np.cross(cell[j], cell[m])
        nrm = nrm / np.linalg.norm(nrm) if np.linalg.norm(nrm) > 1e-9 else u
        if float(u @ nrm) < 0:
            nrm = -nrm
        cos = float(u @ nrm) or 1.0
        h = pos @ nrm
        height = float(h.max() - h.min()) if len(h) else 0.0
        cell[k] = u * (height + vacuum) / cos
        # the atoms' lowest point at vacuum/2 along the normal (from the cell origin)
        pos -= u * ((float(h.min()) if len(h) else 0.0) - vacuum / 2) / cos
    a.set_cell(cell, scale_atoms=False)
    a.positions = pos
    a.pbc = True
    return a


# Pauling electronegativities by atomic number (0: none), as geom/core.js PAULING
PAULING = (0.0,
           2.2, 0, 0.98, 1.57, 2.04, 2.55, 3.04, 3.44, 3.98, 0, 0.93, 1.31, 1.61, 1.9, 2.19, 2.58, 3.16, 0,
           0.82, 1, 1.36, 1.54, 1.63, 1.66, 1.55, 1.83, 1.88, 1.91, 1.9, 1.65, 1.81, 2.01, 2.18, 2.55, 2.96, 3,
           0.82, 0.95, 1.22, 1.33, 1.6, 2.16, 1.9, 2.2, 2.28, 2.2, 1.93, 1.69, 1.78, 1.96, 2.05, 2.1, 2.66, 2.6,
           0.79, 0.89, 1.1, 1.12, 1.13, 1.14, 1.13, 1.17, 1.2, 1.2, 1.1, 1.22, 1.23, 1.24, 1.25, 1.1, 1.27,
           1.3, 1.5, 2.36, 1.9, 2.2, 2.2, 2.28, 2.54, 2, 1.62, 2.33, 2.02, 2, 2.2, 2.2,
           0.7, 0.9, 1.1, 1.3, 1.5, 1.38, 1.36, 1.28, 1.3, 1.3)


# The Vacuum modes of a slab, polymer or molecule (geom/core.js vacuumAxis is the same rule): the
# spacing vector a repeat along a non-periodic direction uses. bbox: the atoms' extent + 1 Å each
# side; open: none (nothing repeats); cell: the file's own vector there; crystal: 500 Å; gap: the
# atoms' extent + gap Å.
VACUUM_MODES = ("bbox", "open", "cell", "crystal", "gap")
BBOX_PAD, CRYSTAL_VACUUM = 1.0, 500.0


def vacuum_vector(cell, cart, k: int, mode: str = "bbox", gap: float = 10.0, file_vectors=None):
    """The spacing vector (Å, along cell vector k) of non-periodic axis k, None in open mode."""
    cell = np.asarray(cell, float)
    if abs(np.linalg.det(cell)) < 1e-12:
        cell = np.eye(3)
    rec = np.linalg.inv(cell).T
    u = cell[k] / np.linalg.norm(cell[k])
    nu = rec[k] / np.linalg.norm(rec[k])
    cos = float(u @ nu) or 1.0
    h = np.asarray(cart, float).reshape(-1, 3) @ nu
    height = float(h.max() - h.min()) if len(h) else 0.0
    if mode == "open":
        return None
    if mode == "crystal":
        return u * CRYSTAL_VACUUM
    if mode == "gap":
        return u * (height + float(gap)) / cos
    if mode == "cell":
        f = file_vectors[k] if file_vectors else None
        # the file's vector when it holds the atoms (its height along the normal beyond their extent: a
        # stale one, shorter than a repeated structure, would put the copies on top of each other)
        if f is not None and np.linalg.norm(f) > 1e-6 and float(np.asarray(f, float) @ nu) > height + 1e-6:
            return np.asarray(f, float)
        ch = float(np.linalg.norm(cell[k])) * cos
        return cell[k].copy() if height + 1e-6 < ch < 499 else u * (height + 10.0) / cos
    return u * (height + 2 * BBOX_PAD) / cos


def bonded_shells(atoms, scale: float = 1.15, shifts: bool = False) -> List[List[Tuple]]:
    """Each atom's bonded neighbors [(j, d)] as geom/core.js bondedShells finds them: bond radii,
    metal-metal pairs at their covalent radii, and an atom with any metal/non-metal bond keeps
    only those (Mg in MgO its six O, Cu in Cu its twelve Cu); the atoms' own pbc. shifts:
    [(j, d, (s1, s2, s3))], the cell offset of each neighbor's image."""
    nums = [int(n) for n in atoms.numbers]
    metal = _is_metal(nums)
    pos, cell = atoms.positions, atoms.cell.array
    adj: List[List[Tuple]] = [[] for _ in nums]
    # the bond rule with every metal-metal pair (kept below only for an atom with no other bond)
    for i, j, t in bond_pairs(cell, pos, nums, atoms.pbc, tolerance=scale, metal_metal=True):
        d = float(np.linalg.norm(pos[j] + np.asarray(t) @ cell - pos[i]))
        adj[i].append((j, d, t))
        adj[j].append((i, d, tuple(-x for x in t)))
    for i in range(len(nums)):
        if any(bool(metal[i]) != bool(metal[x[0]]) for x in adj[i]):
            adj[i] = [x for x in adj[i] if not (metal[i] and metal[x[0]])]
        adj[i].sort(key=lambda x: x[1])
    return adj if shifts else [[(j, d) for j, d, _ in nb] for nb in adj]


# the nonmetals a polyhedron's vertices can be (geom/core.js ANION_Z): H, C, N, O, F, P, S, Cl, As, Se, Br, Te, I
ANION_Z = frozenset((1, 6, 7, 8, 9, 15, 16, 17, 33, 34, 35, 52, 53))


def _en(z: int) -> float:
    return PAULING[z] if 0 <= z < len(PAULING) else 0.0


def polyhedron_ligands(nums, adj, i: int) -> list:
    """A candidate center's ligands (geom/core.js ligandsOf): its bonded neighbors more
    electronegative than itself that are anions (ANION_Z), with no neighbor more electronegative
    than they are; any other neighbor is a cation-cation contact (Si 2.7 Å from an olivine's Mg)."""
    e = _en(nums[i])
    if e <= 0:
        return []
    return [x for x in adj[i] if _en(nums[x[0]]) > e and nums[x[0]] in ANION_Z
            and all(_en(nums[y[0]]) <= _en(nums[x[0]]) for y in adj[x[0]])]


def polyhedron_candidates(nums, adj) -> List[int]:
    """The atoms with 4 to 12 ligands (geom/core.js polyhedronCandidates)."""
    return [i for i in range(len(nums)) if 4 <= len(polyhedron_ligands(nums, adj, i)) <= 12]


def polyhedron_spacers(nums, adj, cand=None) -> set:
    """The candidate elements left out by default (geom/core.js polyhedronSpacers): an atom whose
    ligands include three (a face) of a candidate of another element with fewer ligands, the A
    site of a perovskite. ``adj`` with shifts."""
    cand = set(polyhedron_candidates(nums, adj) if cand is None else cand)
    lig = {i: polyhedron_ligands(nums, adj, i) for i in cand}
    around: Dict[int, list] = {}
    for i in cand:
        for j, _, t in lig[i]:
            around.setdefault(j, []).append((i, tuple(-x for x in t)))
    out = set()
    for i in sorted(cand):
        if nums[i] in out:
            continue
        shared: Dict[tuple, int] = {}
        for j, _, t in lig[i]:
            for c, tc in around.get(j, ()):
                if nums[c] == nums[i] or len(lig[c]) >= len(lig[i]):
                    continue
                key = (c, t[0] + tc[0], t[1] + tc[1], t[2] + tc[2])
                shared[key] = shared.get(key, 0) + 1
        if any(m >= 3 for m in shared.values()):
            out.add(nums[i])
    return out


def polyhedron_centers(atoms, scale: float = 1.15, only=None) -> List[int]:
    """The atoms a coordination polyhedron is drawn around: the rule of geom/core.js
    polyhedronCenters, the single definition the viewer's Polyhedral style and the analyses
    share. Cations with 4-12 ligands (bonded neighbors more electronegative); by default
    neither carbon nor the large cations whose polyhedra share faces with a smaller one of
    another element (a perovskite's A site). only: the center elements (atomic numbers) to
    draw from the candidates."""
    nums = [int(n) for n in atoms.numbers]
    adj = bonded_shells(atoms, scale, shifts=True)
    cand = polyhedron_candidates(nums, adj)
    if only is not None:
        keep = set(only)
        return [i for i in cand if nums[i] in keep]
    spacers = polyhedron_spacers(nums, adj, cand)
    return [i for i in cand if nums[i] != 6 and nums[i] not in spacers]


# --------------------------------------------------------------------------
# the bond rule (1.1.6): the server's twin of geom/core.js bondRule, bondedPair and periodicBonds
# --------------------------------------------------------------------------
BOND_TOLERANCE = 1.15     # geom/core.js BOND_TOL.default: Settings › Viewport › Bond tolerance
BOND_MIN = 0.1            # geom/core.js BOND_MIN: the shortest bond, Å
BOND_PAIR_MAX = 10.0      # geom/core.js PAIR_MAX: the longest pair rule, Å


def _element_z(sym) -> int:
    """geom/core.js zOf: "fe", "Fe" -> 26; anything else (or past Lr) -> 0."""
    t = str(sym or "").strip().lower()
    return next((z for z, x in enumerate(_symbols()) if 0 < z <= 103 and x.lower() == t), 0)


def bond_rule(values: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A document's bond rule from its settings values (the browser's keys bondTolerance, bondMin,
    bondMetalMetal, bondPairs, as Build › Calculate Bonds… sets them) -> the keyword arguments of
    bond_pairs. A missing or malformed value takes the default, a malformed pair rule is skipped
    (geom/core.js bondRule and pairRules)."""
    v = values if isinstance(values, dict) else {}
    num = lambda x: x if isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x) else None  # noqa: E731
    t, m = num(v.get("bondTolerance")), num(v.get("bondMin"))
    pairs = {}
    for name, r in (v.get("bondPairs") or {}).items() if isinstance(v.get("bondPairs"), dict) else ():
        a, _, b = str(name).partition("-")
        za, zb = _element_z(a), _element_z(b)
        if not za or not zb or not isinstance(r, dict):
            continue
        lim = lambda x: x if num(x) is not None and 0 <= x <= BOND_PAIR_MAX else None  # noqa: E731
        e = {"never": r.get("never") is True, "min": lim(r.get("min")), "max": lim(r.get("max")) or None}
        if e["never"] or e["min"] is not None or e["max"] is not None:
            pairs[(min(za, zb), max(za, zb))] = e
    return {"tolerance": t if t is not None and t > 0 else BOND_TOLERANCE,
            # the browser's "Bonds between metals": on, or (off) a structure of metals only
            "metal_metal": True if v.get("bondMetalMetal") is True else None,
            "bond_min": m if m is not None and m >= 0 else BOND_MIN, "pairs": pairs}


def bond_pairs(cell, cart, numbers, pbc, tolerance: float = BOND_TOLERANCE, metal_metal: Optional[bool] = None,
               bond_min: float = BOND_MIN, pairs: Optional[Dict] = None,
               max_pairs: Optional[int] = None) -> List[Tuple[int, int, Tuple[int, int, int]]]:
    """(i, j, image) for each bond, each pair once: |r_j + image.cell - r_i| = d with
    bond_min < d < tolerance x (R_i + R_j), as the viewer draws them (geom/core.js bondedPair).
    R: the bond radii (_bond_radii); two metals take their covalent radii and are bonded only with
    ``metal_metal`` (True: always; None: in a structure of metals only, an alloy; False: never).
    ``pairs`` {(z_a, z_b): {never, min, max}} (bond_rule) replaces that for one pair of elements:
    never bonded, or bonded from its min (else bond_min) to its max (else the formula, metal
    pairs excepted as above). Images only along the periodic directions of ``pbc``.
    mace analyze (topology.bonds), Clean and Compare's bond table share this one rule; the
    parity test pins it to core.js periodicBonds (tests/test_bond_rule.py)."""
    from ase import Atoms
    from ase.neighborlist import neighbor_list
    nums = [int(n) for n in numbers]
    if not nums:
        return []
    z = np.array([n % 100 or n if n > 118 else n for n in nums])
    rb, rc, metal = _bond_radii(nums), _covalent(nums), _is_metal(nums)
    mm_on = metal.all() if metal_metal is None else bool(metal_metal)
    pairs = pairs or {}
    reach = max([e["max"] for e in pairs.values() if not e["never"] and e["max"]] or [0.0])
    cutoff = max(tolerance * 2 * float(rb.max()), reach) or 1.0
    ii, jj, dd, SS = neighbor_list("ijdS", Atoms(positions=np.asarray(cart, float), cell=np.asarray(cell, float),
                                                 pbc=[bool(p) for p in pbc]), cutoff)
    mm = metal[ii] & metal[jj]
    ok = ~mm | mm_on
    lo = np.full(len(ii), float(bond_min))
    hi = tolerance * np.where(mm, rc[ii] + rc[jj], rb[ii] + rb[jj])
    for (za, zb), e in pairs.items():
        sel = ((z[ii] == za) & (z[jj] == zb)) | ((z[ii] == zb) & (z[jj] == za))
        if e["never"]:
            ok[sel] = False
            continue
        if e["max"]:
            hi[sel], ok[sel] = e["max"], True
        if e["min"] is not None:
            lo[sel] = e["min"]
    ok &= (dd > lo) & (dd < hi)
    out = []
    for i, j, t in zip(ii[ok], jj[ok], SS[ok]):
        key = (int(i), int(j), tuple(int(x) for x in t))
        # each bond once, as core.js lists it: i < j, or the atom's own image on the positive side
        if key[0] < key[1] or (key[0] == key[1] and key[2] > (0, 0, 0)):
            out.append(key)
    # In (i, j, image) order: ASE sorts its pairs by i with numpy's unstable argsort, whose
    # AVX-512 kernels order the ties differently from AVX2 ones (F456-224).
    out.sort()
    return out[:max_pairs] if max_pairs is not None else out


def _neighbor_pairs(cell, cart, numbers, pbc, scale=BOND_SCALE, max_pairs=4000):
    """(i, j, image) with |r_j + image.cell - r_i| < scale * (R_i + R_j): the bond rule (bond_pairs) at
    the bond table's BOND_SCALE, metal-metal pairs only in a structure of metals only."""
    return bond_pairs(cell, cart, numbers, pbc, tolerance=scale, max_pairs=max_pairs)


def _kabsch(x0, x1):
    """``x1`` moved onto ``x0``: centroids together, then the proper rotation
    that fits them best (Kabsch)."""
    m0, m1 = x0.mean(axis=0), x1.mean(axis=0)
    a, b = x0 - m0, x1 - m1
    if len(a) >= 3:
        u, _, vt = np.linalg.svd(b.T @ a)
        d = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
        b = b @ (u @ np.diag([1.0, 1.0, d]) @ vt)
    return b + m0


def align_molecule(x0, x1):
    """``x1`` in ``x0``'s frame without its rigid translation and rotation. The
    fit is done again without the atoms that clearly moved, so one moved atom
    does not spread a little of its move over all the others."""
    x0, x1 = np.asarray(x0, float), np.asarray(x1, float)
    if not len(x0):
        return x1
    y = _kabsch(x0, x1)
    d = np.linalg.norm(y - x0, axis=1)
    keep = d <= max(0.05, 3.0 * float(np.median(d)))
    if 3 <= keep.sum() < len(d):
        m0, m1 = x0[keep].mean(axis=0), x1[keep].mean(axis=0)
        a, b = x0[keep] - m0, x1[keep] - m1
        u, _, vt = np.linalg.svd(b.T @ a)
        sgn = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
        y = (x1 - m1) @ (u @ np.diag([1.0, 1.0, sgn]) @ vt) + m0
    return y


def _nearest_shared_images(before, after):
    """``after``'s Cartesian positions, each atom moved by whole lattice
    vectors along the axes periodic in BOTH ends to its image nearest its
    ``before`` position (a slab against its own 3D CIF: an atom wrapped by +a
    in one of them is not a displacement). The common shift of the whole
    structure along each such axis (a different cell origin) is kept, so only
    a per-atom wrap is undone."""
    x1 = np.asarray(after["cart"], float)
    shared = [i for i in range(3) if before.get("pbc") and after.get("pbc")
              and bool(before["pbc"][i]) and bool(after["pbc"][i])]
    cell = after.get("cell")
    if not shared or not len(x1) or cell is None or len(cell) != 3:
        return x1
    c1 = np.asarray(cell, float)
    if not all(np.linalg.norm(c1[i]) > 1e-8 for i in shared):
        return x1
    d = (x1 - np.asarray(before["cart"], float)) @ np.linalg.pinv(c1)
    n = np.zeros_like(d)
    for i in shared:
        ang = 2 * np.pi * d[:, i]
        common = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2 * np.pi)
        n[:, i] = np.round(d[:, i] - common)
    return x1 - n @ c1


def _compare_molecule(before, after) -> Dict[str, Any]:
    """compare() when either end is a molecule (no periodic direction) or the
    two differ in periodicity (a CIF's box against a MOLECULE output's
    bounding box): Cartesian displacements once the rigid translation and
    rotation are taken out; there is no cell to compare. Along the axes
    periodic in both ends (a slab against its 3D CIF) each atom is first
    taken at its nearest periodic image."""
    x0 = np.asarray(before["cart"], float)
    x1 = align_molecule(x0, _nearest_shared_images(before, after))
    disp = x1 - x0
    dist = np.linalg.norm(disp, axis=1)
    sym = _symbols()
    numbers = [int(n) for n in before["numbers"]]
    bonds = {}
    for i, j, _img in _neighbor_pairs(np.eye(3), x0, numbers, (False, False, False)):
        d0, d1 = float(np.linalg.norm(x0[j] - x0[i])), float(np.linalg.norm(x1[j] - x1[i]))
        a, b = sorted((sym[numbers[i]], sym[numbers[j]]))
        row = bonds.setdefault((a, b, round(d0, 3), round(d1, 3)), {"pair": f"{a}-{b}", "before": d0, "after": d1,
                                                                    "delta": d1 - d0, "count": 0, "example": [i + 1, j + 1]})
        row["count"] += 1
    return {
        "displacements": [{"atom": k + 1, "symbol": sym[numbers[k]], "vector": disp[k].tolist(), "length": float(dist[k])}
                          for k in range(len(numbers))],
        "before_cart": x0.tolist(),
        "after_unwrapped_cart": x1.tolist(),
        "max_displacement": float(dist.max()) if len(dist) else 0.0,
        "rms_displacement": float(np.sqrt((dist ** 2).mean())) if len(dist) else 0.0,
        "cell": [],
        "bonds": sorted(bonds.values(), key=lambda r: (r["pair"], r["before"])),
        "aligned": "molecule",
    }


def compare(before: Dict[str, Any], after: Dict[str, Any], images: str = "nearest",
            bonds: str = "carried") -> Dict[str, Any]:
    """Displacements, cell-parameter and bond-length changes between two
    structures with the same atoms in the same order.

    Displacements are the change of fractional coordinates expressed in the
    final cell (non-periodic directions: Cartesian), so a cell change alone
    displaces nothing ("internal": the relaxation relative to the cell).
    ``displacements_cart`` are r_final - r_initial in Angstrom with the cell
    change included and the mean shift removed (see below); the GUI shows
    them by default when ``cell_changed``. A molecule, or two ends that
    differ in periodicity, is compared in Cartesian coordinates with its rigid
    translation and rotation taken out (_compare_molecule, which has no cell,
    so no ``displacements_cart`` and no "relative to the cell" choice).

    ``before``/``after`` are the internal frame structures (cell, frac or
    None, cart, numbers, pbc). Each atom of ``after`` is taken at the periodic
    image nearest its ``before`` position, so a wrap across the cell is not a
    displacement. ``images="as_read"`` (frames of a trajectory whose
    positions are unwrapped): each atom of ``after`` is taken as read, moved
    by the lattice vector that brought its ``before`` atom into the cell, so a
    move of more than half the cell is measured whole. ``bonds="nearest"``
    (frames of a trajectory): each bonded pair of ``before`` is measured in
    ``after`` at its minimum image, however far its atoms moved; "carried"
    keeps the pair's ``before`` image.
    """
    if images not in ("nearest", "as_read") or bonds not in ("carried", "nearest"):
        raise ValueError(f"images={images!r}, bonds={bonds!r}: no such comparison")
    if list(before["numbers"]) != list(after["numbers"]):
        raise ValueError("the two structures do not hold the same atoms in the same order")
    pbc = before["pbc"]
    if not any(pbc) or [bool(v) for v in pbc] != [bool(v) for v in after["pbc"]]:
        return _compare_molecule(before, after)
    c0, c1 = np.asarray(before["cell"]), np.asarray(after["cell"])
    x0, x1 = np.asarray(before["cart"]), np.asarray(after["cart"])
    # fractional along periodic axes, Cartesian elsewhere
    f0 = np.linalg.solve(c0.T, x0.T).T
    f1 = np.linalg.solve(c1.T, x1.T).T
    # draw inside the cell: wrap the initial atoms into [0, 1) along the
    # periodic axes and move each final atom by the same lattice vector
    shift = np.zeros_like(f1)
    for i in range(3):
        if pbc[i]:
            home = np.floor(f0[:, i] + 1e-9)
            f0[:, i] -= home
            shift[:, i] = home if images == "as_read" else np.round(f1[:, i] - home - f0[:, i]) + home
    x0 = f0 @ c0
    f1u = f1 - shift
    x1u = f1u @ c1
    # The atomic relaxation, measured in the final cell: origin- and
    # wrap-independent. (A Cartesian difference x1 - x0 would mix in the cell
    # strain, which grows with the distance from the cell origin; the strain
    # is reported separately in the cell table.)
    disp = (f1u - f0) @ c1
    dist = np.linalg.norm(disp, axis=1)
    # The Cartesian displacement, cell change included: each final atom at the
    # image nearest its initial position (x1u), minus the mean shift, so the
    # answer does not depend on where the cell origin sits (a cell that only
    # shrinks moves the atoms toward their common center, not toward the
    # origin). Atoms fixed in fractional terms by symmetry (graphite's layers
    # along c) move here and not above.
    dcart = x1u - x0
    if len(dcart):
        dcart = dcart - dcart.mean(axis=0)
    dist_cart = np.linalg.norm(dcart, axis=1)
    sym = _symbols()
    numbers = [int(n) for n in before["numbers"]]

    l0, l1 = _lattice(c0), _lattice(c1)
    keys = [k for k, p in (("a", pbc[0]), ("b", pbc[1]), ("c", pbc[2])) if p]
    keys += {3: ["alpha", "beta", "gamma", "volume"], 2: ["gamma"]}.get(sum(pbc), [])
    cell_rows = []
    for k in keys:
        v0, v1 = l0[k], l1[k]
        cell_rows.append({"param": k, "before": v0, "after": v1, "delta": v1 - v0,
                          "percent": (v1 - v0) / v0 * 100 if v0 else None})

    nearest_pairs, periodic = bonds == "nearest", np.asarray([bool(v) for v in pbc])
    bonds = {}
    for i, j, img in _neighbor_pairs(c0, x0, numbers, pbc):
        d0 = float(np.linalg.norm(x0[j] + np.asarray(img) @ c0 - x0[i]))
        if nearest_pairs:
            df = f1u[j] - f1u[i]
            d1 = float(np.linalg.norm(np.where(periodic, df - np.round(df), df) @ c1))
        else:
            d1 = float(np.linalg.norm(x1u[j] + np.asarray(img) @ c1 - x1u[i]))
        a, b = sorted((sym[numbers[i]], sym[numbers[j]]))
        key = (a, b, round(d0, 3), round(d1, 3))
        row = bonds.setdefault(key, {"pair": f"{a}-{b}", "before": d0, "after": d1,
                                     "delta": d1 - d0, "count": 0, "example": [i + 1, j + 1]})
        row["count"] += 1
    bond_rows = sorted(bonds.values(), key=lambda r: (r["pair"], r["before"]))

    return {
        "displacements": [{"atom": k + 1, "symbol": sym[numbers[k]],
                           "vector": disp[k].tolist(), "length": float(dist[k])}
                          for k in range(len(numbers))],
        "before_cart": x0.tolist(),
        "after_unwrapped_cart": x1u.tolist(),
        "max_displacement": float(dist.max()) if len(dist) else 0.0,
        "rms_displacement": float(np.sqrt((dist ** 2).mean())) if len(dist) else 0.0,
        "displacements_cart": [{"atom": k + 1, "symbol": sym[numbers[k]],
                                "vector": dcart[k].tolist(), "length": float(dist_cart[k])}
                               for k in range(len(numbers))],
        "max_displacement_cart": float(dist_cart.max()) if len(dist_cart) else 0.0,
        "rms_displacement_cart": float(np.sqrt((dist_cart ** 2).mean())) if len(dist_cart) else 0.0,
        # the cell changed (a length or the volume by more than 1e-6 relative, an angle by 1e-6 degrees)
        "cell_changed": any(abs(r["delta"]) > (1e-6 * abs(r["before"]) if r["param"] in ("a", "b", "c", "volume") else 1e-6)
                            for r in cell_rows),
        "cell": cell_rows,
        "bonds": bond_rows,
    }


def trajectory(path: Path) -> Dict[str, Any]:
    """Frames of an output plus the initial-vs-last comparison."""
    data = read_out_frames(path)
    frames = data["frames"]
    if not frames:
        raise ValueError("No geometry in this output: CRYSTAL stopped before printing one (see the end of the output)")
    source = {"kind": "out", "path": str(path)}
    payloads = [frame_payload(f, source) for f in frames]
    result = {
        "path": str(path),
        "opt_status": data["opt_status"],
        "is_opt": data["is_opt"],
        "dimensionality": data["dimensionality"],
        "frames": payloads,
        "energies_au": [f["energy_au"] for f in frames],
        "labels": [f["label"] for f in frames],
    }
    if len(frames) > 1:
        result["comparison"] = compare(frames[0]["structure"], frames[-1]["structure"])
    return result


class MatchError(ValueError):
    """Two structures that cannot be compared atom by atom (shown with the reason)."""


# position matching builds one distance matrix per element: past this many atoms of one
# element (a 3000 x 3000 x 3 float64 difference is 216 MB) the order is taken as it is
MATCH_MAX_PER_ELEMENT = 3000


def match_atoms(before: Dict[str, Any], after: Dict[str, Any]) -> Tuple[List[int], float, str]:
    """The order of ``after``'s atoms that pairs each with one of ``before``'s.

    Two files can list the same species in the same sequence and still put
    the atoms in a different order (two CIF writers, a d12 against its run),
    so the atoms are paired by position whenever the counts allow: species by
    species, each ``after`` atom to the nearest ``before`` atom of its element
    under the minimum image, measured in fractional coordinates (so two files
    in different Cartesian orientations still pair) with ``after``'s metric
    (the Hungarian assignment when scipy is here, else greedy). When that
    pairing is the identity, or an element has more than
    MATCH_MAX_PER_ELEMENT atoms, the order is by index.
    Returns (order, max mismatch in Å, "index" | "position")."""
    n0, n1 = list(before["numbers"]), list(after["numbers"])
    if len(n0) != len(n1):
        raise MatchError(f"{len(n0)} atoms vs {len(n1)}: compare a supercell with Build › Supercell first")
    if sorted(n0) != sorted(n1):
        sym = _symbols()
        from collections import Counter
        a, b = Counter((sym[z] if 0 < z < len(sym) else str(z)) for z in n0), Counter((sym[z] if 0 < z < len(sym) else str(z)) for z in n1)
        raise MatchError(f"the two structures need the same atoms: {' '.join(f'{k}{v}' for k, v in sorted(a.items()))} vs "
                         f"{' '.join(f'{k}{v}' for k, v in sorted(b.items()))}")
    from collections import Counter
    if max(Counter(n0).values(), default=0) > MATCH_MAX_PER_ELEMENT:
        if n0 == n1:
            return list(range(len(n0))), 0.0, "index"
        raise MatchError(f"too many atoms of one element to match by position (over {MATCH_MAX_PER_ELEMENT}); "
                         f"list the atoms in the same order in both files")
    c1 = np.asarray(after["cell"], float)
    periodic = all(after["pbc"]) and all(before["pbc"]) and abs(np.linalg.det(c1)) > 1e-8
    if periodic:
        x0, x1 = np.asarray(before["frac"], float), np.asarray(after["frac"], float)
    else:
        # a molecule (or a box against a bounding box): positions about each one's center
        x0, x1 = np.asarray(before["cart"], float), np.asarray(after["cart"], float)
        if len(x0):
            x0, x1 = x0 - x0.mean(axis=0), x1 - x1.mean(axis=0)
    order = [-1] * len(n0)
    worst = 0.0
    same_seq = n0 == n1
    cost_found = cost_index = 0.0
    for z in sorted(set(n0)):
        i0 = [i for i, v in enumerate(n0) if v == z]
        i1 = [i for i, v in enumerate(n1) if v == z]
        d = x1[i1][None, :, :] - x0[i0][:, None, :]          # before x after
        if periodic:
            d -= np.round(d)
            d = d @ c1
        dist = np.linalg.norm(d, axis=2)
        del d
        try:
            from scipy.optimize import linear_sum_assignment
            r, c = linear_sum_assignment(dist)
            pairs = list(zip(r.tolist(), c.tolist()))
        except ImportError:                                 # greedy: closest pairs first
            pairs, used_r, used_c = [], set(), set()
            for flat in np.argsort(dist, axis=None):
                rr, cc = divmod(int(flat), dist.shape[1])
                if rr in used_r or cc in used_c:
                    continue
                pairs.append((rr, cc))
                used_r.add(rr)
                used_c.add(cc)
        for rr, cc in pairs:
            order[i0[rr]] = i1[cc]
            worst = max(worst, float(dist[rr, cc]))
            cost_found += float(dist[rr, cc])
        if same_seq:
            cost_index += float(np.trace(dist))
    # the files' own order wins whenever it pairs the atoms as well as any other order does
    # (a relaxation that moves atoms far stays by index rather than being re-paired)
    if order == list(range(len(n0))) or (same_seq and cost_index <= cost_found + 1e-6 * len(n0)):
        idx = list(range(len(n0)))
        if same_seq and order != idx:
            worst = _index_worst(x0, x1, c1 if periodic else None)
        return idx, worst, "index"
    return order, worst, "position"


def _index_worst(x0, x1, cell) -> float:
    d = x1 - x0
    if cell is not None:
        d -= np.round(d)
        d = d @ cell
    return float(np.linalg.norm(d, axis=1).max()) if len(d) else 0.0


def compare_payloads(a: Dict[str, Any], b: Dict[str, Any], match: str = "auto") -> Dict[str, Any]:
    """compare() for two read_structure() payloads (e.g. two CIFs); the atoms of
    ``b`` are matched to ``a``'s by index, or by position when their order differs."""
    def internal(p):
        return {"cell": p["cell"], "frac": p["frac"], "cart": p["cart"],
                "numbers": p["numbers"], "pbc": p["pbc"]}
    ia, ib = internal(a), internal(b)
    if match == "index":
        order, worst, how = list(range(len(ib["numbers"]))), 0.0, "index"
    else:
        order, worst, how = match_atoms(ia, ib)
    if how == "position":
        ib = {"cell": ib["cell"], "frac": [ib["frac"][k] for k in order], "cart": [ib["cart"][k] for k in order],
              "numbers": [ib["numbers"][k] for k in order], "pbc": ib["pbc"]}
    out = compare(ia, ib)
    out["match"] = how
    out["max_mismatch"] = worst
    out["order"] = order if how == "position" else None
    return out


def same_crystal(a: Dict[str, Any], b: Dict[str, Any], tol: float = 0.01) -> bool:
    """True when ``b`` can be the primitive cell of ``a`` (or the same cell): the same
    composition ratio and volume per atom within ``tol``, and the same space group
    when spglib can tell (a centered .d12 against the cell CRYSTAL ran)."""
    from collections import Counter
    na, nb = Counter(a["numbers"]), Counter(b["numbers"])
    if not na or set(na) != set(nb) or len(a["numbers"]) % len(b["numbers"]):
        return False
    k = len(a["numbers"]) // len(b["numbers"])
    if any(na[z] != k * nb[z] for z in na):
        return False
    va, vb = abs(np.linalg.det(np.asarray(a["cell"], float))), abs(np.linalg.det(np.asarray(b["cell"], float)))
    if vb <= 0 or abs(va / vb - k) > tol * k:
        return False
    g = symmetry_change(a, b)
    return not (g["before"] and g["after"] and g["before"] != g["after"])


def symmetry_change(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """The space group of each end ("Fm-3m (225) → Fm-3m (225)"), when both are 3D and small enough."""
    out = {}
    for k, p in (("before", a), ("after", b)):
        y = p.get("symmetry") if isinstance(p.get("symmetry"), dict) else None
        if not y or not y.get("available"):
            if all(p["pbc"]) and len(p["numbers"]) <= 2000:
                try:
                    y = symmetry(p["cell"], p["frac"], p["numbers"], p["pbc"])
                except Exception:
                    y = None
        out[k] = f"{y['international']} ({y['number']})" if y and y.get("available") else None
    return out


# --------------------------------------------------------------------------
# dropped and pasted files (Phase 4, plan B8/B9)
# --------------------------------------------------------------------------

FORMAT_NAMES = {"cif": "CIF", "poscar": "POSCAR", "xyz": "XYZ", "extxyz": "extXYZ", "d12": "d12", "out": "CRYSTAL output"}
_FLOAT = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


def _floats(line: str, n: int) -> bool:
    parts = line.split()
    return len(parts) >= n and all(_FLOAT.match(p) for p in parts[:n])


def sniff(name: str, head: bytes) -> Optional[str]:
    """The format of a dropped or pasted file: the extension when it has a
    known one, else what the first lines look like. None when neither tells."""
    base = Path(str(name)).name
    low = base.lower()
    if low.endswith(".xyz"):
        # an extended XYZ saved as .xyz (ase writes one): its cell and pbc are on the comment line
        lines = head.decode("utf-8", "replace").splitlines()
        return "extxyz" if len(lines) > 1 and 'Lattice="' in lines[1] else "xyz"
    for ext, fmt in ((".cif", "cif"), (".d12", "d12"), (".out", "out"), (".log", "out"), (".extxyz", "extxyz"),
                     (".xyz", "xyz"), (".vasp", "poscar"), (".poscar", "poscar")):
        if low.endswith(ext):
            return fmt
    if low == "fort.34" or low.endswith((".f34", ".gui", ".fort.34")):
        return "fort34"
    if re.match(r"^(POSCAR|CONTCAR)([._-]|$)", base):
        return "poscar"
    text = head.decode("utf-8", "replace")
    lines = [ln.rstrip() for ln in text.splitlines()]
    if re.search(r"^\s*data_", text, re.M) or "_cell_length_a" in text:
        return "cif"
    if len(lines) >= 5 and _floats(lines[1], 1) and all(_floats(lines[k], 3) for k in (2, 3, 4)):
        return "poscar"
    if lines and lines[0].strip().isdigit():
        return "extxyz" if len(lines) > 1 and 'Lattice="' in lines[1] else "xyz"
    if re.search(r"^\s*(CRYSTAL|SLAB|POLYMER|MOLECULE)\s*$", text, re.M) and re.search(r"^\s*END", text, re.M):
        return "d12"
    if "CRYSTAL" in text and ("EEEEEEEEEE" in text or "TOTAL ENERGY" in text or "PROCESS" in text):
        return "out"
    return None


def read_any(path: Path, fmt: str, box: bool = True) -> Dict[str, Any]:
    """A dropped or pasted file read with the format sniff() found. A plain XYZ
    has no cell: with ``box`` it gets one with 10 Å of vacuum between images,
    else it is a molecule (view-only)."""
    try:
        return _read_any(path, fmt, box)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise _unreadable(path, exc) from exc


def read_fort34(path: Path) -> Dict[str, Any]:
    """A CRYSTAL fort.34 (.f34 / .gui / .ext / EXTERNAL geometry), its asymmetric
    unit expanded by its symmetry operators (mace.utils.fort34). A SLAB / POLYMER /
    MOLECULE is drawn as its .out is: periodic directions fractional, the
    non-periodic ones (CRYSTAL's 500 Å vectors) spanning the atoms."""
    from mace.utils import fort34
    try:
        f = fort34.read(path)
    except fort34.Fort34Error as exc:
        raise ValueError(f"{Path(path).name} is not a readable fort.34: {exc}") from exc
    dim, lat, cart = f["dim"], f["lattice"], np.asarray(f["cart"], float)
    source = {"kind": "fort34", "path": str(path), "symmetry_operators": f["nsym"],
              "asymmetric_atoms": f["nirr"], "operator_convention": f.get("convention")}
    if f.get("convention_ambiguous"):
        g = f.get("groups") or {}
        source["warning"] = ("its screw-axis operators read either way round give the two enantiomorphs "
                             f"(space groups {g.get('row') or '?'} and {g.get('column') or '?'}) and the file "
                             "names no group to choose: drawn with x' = R x + t (CRYSTAL23's convention); check the handedness "
                             "against the run's .out")
    if dim == 3:
        return _payload(lat, None, cart, [n % 100 for n in f["numbers"]], (True,) * 3, source)
    pos = cart.copy()
    if dim:
        frac = np.linalg.solve(lat[:dim, :dim].T, cart[:, :dim].T).T
        pos[:, :dim] = frac
    _, _, _, al, be, ga = (list(_lattice(lat).values()) + [0])[:6]
    params = {"a": float(np.linalg.norm(lat[0])), "b": float(np.linalg.norm(lat[1])),
              "c": float(np.linalg.norm(lat[2])), "alpha": al, "beta": be, "gamma": ga}
    s = _block_structure({"params": params, "numbers": f["numbers"], "positions": pos}, dim)
    out = _payload(s["cell"], s["frac"], s["cart"], s["numbers"], s["pbc"], source)
    out["origin"] = np.asarray(s.get("origin", np.zeros(3))).tolist()
    out.update(_vacuum_vectors_of(s))
    return out


def _read_any(path: Path, fmt: str, box: bool = True) -> Dict[str, Any]:
    import warnings
    path = Path(path)                 # a str from a caller outside the GUI (path.suffix below)
    if fmt == "fort34":
        return read_fort34(path)
    if fmt == "cif":
        return read_residue_file(path) if macromolecular_cif(path) else read_cif(path)
    if fmt == "d12":
        return read_d12(path)
    if fmt == "out":
        return read_out(path, -1)
    if fmt not in ("poscar", "xyz", "extxyz") and fmt not in ASE_ONLY:
        raise ValueError(f"no reader for {fmt}")
    import ase.io
    ase_fmt = {"poscar": "vasp", "xyz": "xyz", "extxyz": "extxyz"}.get(fmt) or ASE_ONLY[fmt]
    if fmt == "mol" and path.suffix.lower() == ".sdf":
        ase_fmt = "sdf"
    source = str(path)
    if fmt == "poscar":
        # "BI S" on the species line: ase looks it up exactly (KeyError).
        import io
        from mace.utils.cif_symbols import normalize_poscar_species
        text = path.read_text(errors="replace")
        fixed = normalize_poscar_species(text)
        if fixed != text:
            source = io.StringIO(fixed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms = ase.io.read(source, format=ase_fmt)
    # before the box or the open directions are made: they hide such a cell
    from mace.utils.spg import check_cell
    check_cell(atoms.cell.array, atoms.positions)
    numbers = [int(n) for n in atoms.numbers]
    # an extended XYZ saved with chain and residue names (Save As of a protein document) keeps them
    named = residues_of(atoms) if fmt in ("xyz", "extxyz") else None
    names = {"residues": named} if named else None
    has_cell = atoms.cell.rank == 3 and abs(atoms.cell.volume) > 1e-6
    cell = atoms.cell.array
    pbc = [bool(x) for x in atoms.pbc]
    made = []                                  # open directions made here: no vacuum vector of the file's
    if not has_cell and fmt == "extxyz" and any(pbc) and not all(pbc):
        # a slab or polymer whose non-periodic vectors are zero (ase.build.graphene() writes c = 0): the periodic
        # vectors hold its lattice, the open directions are made as boxed() makes them (F456-189)
        periodic = np.asarray(cell, float)[[k for k in range(3) if pbc[k]]]
        if np.linalg.matrix_rank(periodic, tol=1e-6) == len(periodic):
            made = [k for k in range(3) if not pbc[k] and np.linalg.norm(cell[k]) <= 1e-6]
            cell, has_cell = _open_directions(cell, pbc), True
    if has_cell and fmt == "extxyz" and not atoms.pbc.all():
        # an extended XYZ that says pbc="T T F" (1.1.6), or "F F F" with a Lattice: a slab, polymer or
        # molecule, its non-periodic cell vectors the file's own vacuum (before, it opened as a 3D crystal)
        out = _low_dim_extxyz(cell, atoms.positions, numbers, pbc, {"kind": fmt, "path": str(path)})
        vv = [None if k in made else v for k, v in enumerate(out.get("vacuum_vectors") or [])]
        if any(v is not None for v in vv):
            out["vacuum_vectors"] = vv
        else:
            out.pop("vacuum_vectors", None)
        return {**out, **names} if names else out
    if not has_cell and box:
        atoms.center(vacuum=5.0)               # 5 Å each side: 10 Å between periodic images
        atoms.pbc = True
        has_cell = True
    if has_cell:
        return _payload(atoms.cell.array, atoms.get_scaled_positions(wrap=False), atoms.positions, numbers,
                        (True, True, True), {"kind": fmt, "path": str(path)}, names)
    # no cell: a molecule, drawn in the box that holds it
    span = np.ptp(atoms.positions, axis=0) if len(atoms) else np.ones(3)
    cell = np.diag(np.maximum(span, 0.5))
    cart = atoms.positions - atoms.positions.min(0)
    # its point group row, as a molecule in a box has (low_dim_rows); the note says why it has no cell (F456-168)
    sym = _gated_symmetry(cell, np.linalg.solve(cell.T, cart.T).T, numbers, (False, False, False))
    sym["note"] = "No cell: a molecule file has none"
    out = _payload(cell, None, cart, numbers, (False, False, False), {"kind": fmt, "path": str(path)}, names,
                   symmetry_data=sym)
    out["no_cell"] = True
    return out


# --------------------------------------------------------------------------
# dimensionality (plan E10): a hint from the vacuum, and the cell CRYSTAL's
# SLAB / POLYMER / MOLECULE decks need, written by the CLI's own writer
# --------------------------------------------------------------------------
# the cell CRYSTAL's decks need: mace.codes.crystal.orient (moved there; these names keep working)
from mace.codes.crystal.orient import (  # noqa: E402,F401
    DIM_GAP, OrientError, _rotation_to, _unwrap_through_vacuum, standardize_for_dim,
)
_AXIS = "abc"


def dimensionality_hint(cell, cart, pbc=(True, True, True), vacuum_A: Optional[float] = None, *,
                        numbers) -> Dict[str, Any]:
    """What a structure looks like: {dim, vacuum_axes, vacuum (Å per axis), oriented}.
    A molecule in a box has vacuum along all three cell vectors, a slab along exactly
    one, a polymer along two; a molecular crystal (no vacuum) stays CRYSTAL. The rule
    of ``mace calc`` and ``mace preopt``: ``core.dimensionality.detect``, at least
    ``vacuum_A`` Å (None: 5, Settings › structure.dimVacuum) of empty space between atom
    surfaces; ``vacuum`` is that surface gap per axis (the gap minus the covalent radii of
    the two atoms that bound it, rounded to 0.01 Å for display). ``numbers`` (atomic
    numbers) give the radii. Only a suggestion: the file never changes."""
    cart = np.asarray(cart, float).reshape(-1, 3)
    if not all(pbc):
        dim = int(sum(bool(p) for p in pbc))
        return {"dim": _DIM_NAMES[dim], "vacuum_axes": [_AXIS[i] for i in range(3) if not pbc[i]], "vacuum": {},
                "oriented": True, "from": "pbc"}
    from mace.core.dimensionality import detect, gaps
    if vacuum_A is None:
        from mace.core.dimensionality import DIM_VACUUM_A as vacuum_A
    cell = np.asarray(cell, float)
    rad = _covalent(numbers)
    flags = detect(cell, cart, rad, vacuum_A)
    # the surface gap per axis, as detect and preopt.core._gaps measure it, for display
    vac = {_AXIS[i]: round(g, 2) for i, g in enumerate(gaps(cell, cart, rad))}
    axes = [_AXIS[i] for i in range(3) if not flags[i]]
    dim = {0: "CRYSTAL", 1: "SLAB", 2: "POLYMER", 3: "MOLECULE"}[len(axes)]
    # CRYSTAL's SLAB has its vacuum along c, a POLYMER its chain along a
    oriented = (dim == "SLAB" and axes == ["c"]) or (dim == "POLYMER" and axes == ["b", "c"]) or dim in ("CRYSTAL", "MOLECULE")
    return {"dim": dim, "vacuum_axes": axes, "vacuum": vac, "oriented": bool(oriented), "from": "vacuum"}
