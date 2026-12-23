"""A magnetic study: the orderings planned, picked and written for one structure (MAG-SPEC §5.2, §5.3, §6.3, §4.4,
§7.1, §11.3).

``plan`` runs MAG-a's search for a ``Request`` and adds the texts; ``pick`` names the orderings to write (no
default when several fit: ``PickNeeded``); ``write`` makes the study's tree, every file on the structure's own
stem and the ordering's id in the folder, so that every input of a study is one material::

    <target>/<name>/magnetic_orderings.json     the study file
    <target>/<name>/FM/<name>.mcif
    <target>/<name>/AFM-2/<name>.mcif
    <target>/<name>/NM/                         (no .mcif: written from the source structure, spin off)

``find``, ``point`` and ``carry`` are the only way any package learns that an input belongs to an ordering: the
study file one folder up lists it (rule 1), or a pointer file ``magnetic_ordering.json`` in the input's own folder
names it (rule 2; a workflow's ordering folder, ``--copy-to``, every follow-up that keeps the parent's pattern).

Standard library at import; MAG-a's modules, numpy and ``mace.utils.mcif`` inside the functions.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from mace.magnetic import texts

__all__ = ["SCHEMA", "POINTER_SCHEMA", "ANSWER_SCHEMA", "STUDY_FILE", "POINTER_FILE", "Request", "Study",
           "PickNeeded", "Refused", "Exists", "plan", "pick", "write", "add_inputs", "identify", "find", "point",
           "carry", "rebase_pointer", "check", "parse_moments", "parse_pick", "mcif_cell", "MAX_WRITE", "lock_basis",
           "say_note"]

SCHEMA = "mace.magnetic-study/1"
POINTER_SCHEMA = "mace.magnetic-ordering/1"
ANSWER_SCHEMA = "mace.magnetic-orderings/1"
STUDY_FILE = "magnetic_orderings.json"
POINTER_FILE = "magnetic_ordering.json"
#: inputs for one structure in one write (``orderings.MAX_WRITE``, restated so that no import is needed)
MAX_WRITE = 24
ORDERS = ("nonmagnetic", "ferromagnetic", "antiferromagnetic", "ferrimagnetic", "custom")
_FIELDS = ("order", "cell", "supercell", "pick", "with_fm", "with_nm", "moments", "symprec", "lock_cycles")


class PickNeeded(ValueError):
    """Several orderings of the asked class fit and none was named (T-26)."""

    def __init__(self, count: int):
        self.count = int(count)
        super().__init__(texts.T26.format(n=self.count))


class Refused(ValueError):
    """A request MACE does not carry out; the message is the sentence printed after ``mace <command>:``."""


class Exists(Refused):
    """The ordering is already in the study (equal ``key``) and Overwrite was not asked."""


# --- the request ------------------------------------------------------------------------------------------------

def parse_moments(value: Any) -> Optional[Dict[Any, float]]:
    """Starting moments as given on any route: a mapping, ``"Ni=2,Fe1=-3,4=1"`` or a list of such strings; keys an
    element, a site label or a 1-based atom number (int); values in μB. None for nothing given."""
    if value is None or value == "" or value == {}:
        return None
    if isinstance(value, Mapping):
        items = list(value.items())
    else:
        parts = [value] if isinstance(value, str) else list(value)
        items = []
        for part in parts:
            for token in str(part).split(","):
                token = token.strip()
                if not token:
                    continue
                key, sep, val = token.partition("=")
                if not sep:
                    raise Refused(texts.BAD_MOMENT.format(value=token))
                items.append((key.strip(), val.strip()))
    out: Dict[Any, float] = {}
    for key, val in items:
        key = int(key) if isinstance(key, str) and key.isdigit() else key
        try:
            out[key] = float(val)
        except (TypeError, ValueError):
            raise Refused(texts.BAD_MOMENT.format(value="%s=%s" % (key, val))) from None
    return out


def element_key(key: Any) -> Optional[str]:
    """The element a moment's key names, in any case ("ni": Ni), else None (a site label or an atom number)."""
    from mace.codes import schema
    return schema._BY_LOWER.get(key.lower()) if isinstance(key, str) else None


#: a key that names a site and, in another case, an element of the same structure
TWO_NAMES = ("'magnetic-moment': {key} is a site of this structure and could also be the element {el}: give {el} for "
             "the element, or the atom numbers of the site")


def moment_key(key: Any, structure: Any) -> Any:
    """What a moment's key names in ``structure``, for every code: an element symbol in its own case the element;
    in another case ("ni", "NI") the element too when no site has that label, the site when the element is not there
    or is that site and no more, else ``Refused`` (``TWO_NAMES``). Anything else as given."""
    from mace.codes import schema
    el = element_key(key)
    if el is None or el == key:
        return key
    labels = list(getattr(structure, "labels", None) or ())
    if key not in labels:
        return el
    z = schema._SYMBOLS.index(el) + 1
    atoms = {i for i, n in enumerate(structure.numbers) if int(n) == z}
    if not atoms or atoms == {i for i, label in enumerate(labels) if label == key}:
        return key
    raise Refused(TWO_NAMES.format(key=key, el=el))


def settle_moments(moments: Optional[Mapping[Any, Any]], structure: Any) -> Optional[Dict[Any, Any]]:
    """``moments`` with each key as ``moment_key`` reads it in ``structure``; one name given twice is refused."""
    if not moments:
        return moments
    out: Dict[Any, Any] = {}
    for given, value in moments.items():
        key = moment_key(given, structure)
        if key in out:
            raise Refused("'magnetic-moment' names %s twice" % key)
        out[key] = value
    return out


def parse_pick(value: Any) -> Any:
    """``"all"``, ``"first:N"``, or a tuple of ids (str) and list numbers (int); None for nothing given."""
    if value is None or value == "" or value == ():
        return None
    if isinstance(value, str):
        text = value.strip()
        low = text.lower()
        if low == "all":
            return "all"
        m = re.match(r"^first[: ]\s*(\d+)$", low)
        if m and int(m.group(1)) >= 1:
            return "first:%d" % int(m.group(1))
        tokens = [t.strip() for t in text.replace(" ", ",").split(",") if t.strip()]
    else:
        tokens = list(value)
    out = []
    for t in tokens:
        if isinstance(t, int) and not isinstance(t, bool):
            out.append(t)
        elif str(t).isdigit():
            out.append(int(t))
        else:
            out.append(str(t))
    if len(out) == 1 and out[0] in ("all",):
        return "all"
    return tuple(out)


@dataclasses.dataclass(frozen=True)
class Request:
    """What the user asked: the order (one of ``ORDERS``), where to search, which orderings, the two "also write"
    switches, starting moments (element, site label or atom number -> μB; signed only under Custom), the
    symmetry tolerance (Å) and the SCF cycles CRYSTAL holds the starting net spin (None: its default)."""
    order: str
    cell: str = "this"
    supercell: Any = None
    pick: Any = None
    with_fm: bool = False
    with_nm: bool = False
    moments: Any = None
    symprec: float = 1e-5
    lock_cycles: Optional[int] = None

    def __post_init__(self):
        if self.order not in ORDERS:
            raise Refused(texts.BAD_ORDER.format(value=self.order))
        object.__setattr__(self, "moments", parse_moments(self.moments))
        object.__setattr__(self, "pick", parse_pick(self.pick))
        if self.supercell is not None and self.cell == "this":
            object.__setattr__(self, "cell", "supercell")

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> Optional["Request"]:
        """The request of a mapping in any spelling: the command line's (``magnetic_order``, also CRYSTAL's options
        files), the form's and Quantum ESPRESSO's options files' (``magnetic.order``). None when no order is given
        or it is "not-set"."""
        values = {}
        for name in _FIELDS:
            for key in ("magnetic_" + name, "magnetic." + name, "magnetic-" + name):
                if key in m and m[key] is not None:
                    values[name] = m[key]
                    break
        if "moments" not in values:
            for key in ("magnetic_moment", "magnetic.moment"):
                if m.get(key) is not None:
                    values["moments"] = m[key]
        order = values.pop("order", None)
        if order is None or order in ("not-set", "not_set"):
            return None
        for name in ("with_fm", "with_nm"):
            if name in values:
                values[name] = values[name] is True or str(values[name]).lower() in ("1", "true", "yes", "y")
        if "symprec" in values:
            values["symprec"] = float(values["symprec"])
        if "lock_cycles" in values:
            try:
                values["lock_cycles"] = int(values["lock_cycles"])
            except (TypeError, ValueError):
                raise Refused(texts.LOCK_WRONG.rstrip(".")) from None
        return cls(order=str(order), **values)

    def saved(self, sep: str = ".") -> Tuple[Dict[str, Any], List[str]]:
        """(the keys an options file keeps, what it leaves out): the order, the cell choice, the two switches, the
        tolerance, element-keyed moments, and the pick when it is ``all`` or ``first:N`` (MAG-SPEC §6.1). Ids,
        numbers, a supercell and site- or atom-keyed moments name atoms or list positions of one structure: they
        are listed for the Note. ``sep``: "." (Quantum ESPRESSO, the form) or "_" (CRYSTAL)."""
        key = lambda name: "magnetic" + sep + name            # noqa: E731
        out: Dict[str, Any] = {key("order"): self.order, key("cell"): "this" if self.cell == "supercell" else
                               self.cell, key("with_fm"): self.with_fm, key("with_nm"): self.with_nm,
                               key("symprec"): self.symprec}
        if self.lock_cycles is not None:
            out[key("lock_cycles")] = self.lock_cycles
        left: List[str] = []
        if self.cell == "supercell" or self.supercell is not None:
            left.append(texts.LEFT_OUT["supercell"])
        if self.pick in ("all",) or (isinstance(self.pick, str) and self.pick.startswith("first:")):
            out[key("pick")] = self.pick
        elif self.pick:
            left.append(texts.LEFT_OUT["pick"].format(value=",".join(str(p) for p in self.pick)))
        if self.moments:
            elements = {element_key(k): v for k, v in self.moments.items() if element_key(k)}
            others = [k for k in self.moments if not element_key(k)]
            if elements:
                out[key("moments")] = dict(elements)
            if others:
                left.append(texts.LEFT_OUT["moments"].format(value=", ".join(str(k) for k in others)))
        return out, left


# --- the plan ---------------------------------------------------------------------------------------------------

@dataclasses.dataclass
class Study:
    """The plan for one structure: the asked class's orderings (``orderings``), the ferromagnetic state (``fm``),
    whether the nonmagnetic calculation is wanted (``nm``), the texts, and ``plain`` (Nonmagnetic for a structure
    with no magnetic site: the caller writes a plain input, spin off)."""
    request: Request
    code: str
    structure: Any
    source: Optional[str]
    oxidation: Any
    asks: List[str]
    table: Any
    result: Any = None
    orderings: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    fm: Optional[Dict[str, Any]] = None
    nm: bool = False
    plain: bool = False
    parent: Dict[str, Any] = dataclasses.field(default_factory=dict)
    header: List[str] = dataclasses.field(default_factory=list)
    footer: List[str] = dataclasses.field(default_factory=list)
    blocked: Optional[Dict[str, Any]] = None
    capped: Optional[Dict[str, Any]] = None
    more_at_2x: Optional[Dict[str, Any]] = None
    equals: Optional[Dict[str, Any]] = None
    notes: List[str] = dataclasses.field(default_factory=list)
    study: str = ""
    magnetic_sites: int = 0

    def listed(self) -> List[Dict[str, Any]]:
        """The entries of the printed table, in order (their numbers are the positions here): the ferromagnetic
        state first when the asked class is another, then the asked class."""
        if self.fm is not None and self.request.order in ("antiferromagnetic", "ferrimagnetic"):
            return [self.fm] + list(self.orderings)
        return list(self.orderings)

    def to_json(self, preview: bool = False) -> Dict[str, Any]:
        """The orderings answer of MAG-SPEC §6.3 (the GUI route and the MCP tool), key for key; ``preview`` adds
        each ordering's atoms, cell and arrows."""
        par = self.parent
        out = {"schema": ANSWER_SCHEMA,
               "parent": {"symbol": par.get("symbol"), "number": par.get("number"),
                          "tolerance": par.get("tolerance", self.request.symprec), "loose": par.get("loose")},
               "asks": list(self.asks), "sites": _sites_json(self),
               "search": dict(self.result.search) if self.result is not None else {},
               "orderings": [_ordering_json(o, preview) for o in self.orderings],
               "counts": dict(self.result.counts) if self.result is not None else {},
               "more_at_2x": self.more_at_2x, "equals": self.equals, "capped": self.capped,
               "blocked": self.blocked, "header": list(self.header), "footer": list(self.footer)}
        return out


def _nm_entry() -> Dict[str, Any]:
    return {"id": "NM", "cls": "nonmagnetic", "structure": None, "fingerprint": None, "key": None,
            "multiple": None, "symmetry": None, "description": "", "notes": []}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_sha(study: Study) -> str:
    if study.source and Path(study.source).is_file():
        return _sha(Path(study.source).read_bytes())
    from mace.core.identity import canonical_json
    return _sha(canonical_json(study.structure.to_dict()).encode("utf-8"))


def _moment_sizes(table) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for row in table.rows:
        if row.magnetic:
            out[row.label or row.element] = round(float(row.moment), 4) + 0.0
    return out


def _operations_text(o: Mapping[str, Any], parent_ops: Any) -> str:
    sym = o.get("symmetry") or {}
    if sym.get("number"):
        return "%s (%d)" % (sym["symbol"], sym["number"])
    return texts.TABLE["operations"].format(n=sym.get("operations"), total=parent_ops)


def _entry_notes(study: Study, o: Dict[str, Any]) -> List[str]:
    notes = []
    sym = o.get("symmetry") or {}
    par = study.parent
    if sym.get("lower"):
        if sym.get("number") and par.get("number"):
            notes.append(texts.T4.format(G=par.get("symbol"), number=par.get("number"), H=sym.get("symbol")))
        else:
            ops = par.get("operations")
            notes.append(texts.T4.format(G="the structure's", number="%s operations" % ops,
                                         H=_operations_text(o, ops)).replace("'s (", "'s ").replace(
                                             " operations)", " operations"))
    if _drops_symmetry_below_3d(study.code) and study.structure.periodicity < 3:
        notes.append(texts.T13)
    return notes


def _drops_symmetry_below_3d(code) -> bool:
    """T-13's fact of the code (its backend's ``magnetic_without_symmetry_below_3d``): a slab, chain or molecule
    with starting spins is written without symmetry. False for no code and a code without the member."""
    from mace.magnetic import code_backend
    return bool(getattr(code_backend(code), "magnetic_without_symmetry_below_3d", False))


def _search(structure, request, code, oxidation, order=None, cell=None):
    from mace.magnetic import orderings
    try:
        return orderings.search(structure, order=order or request.order, cell=cell or request.cell,
                                supercell=request.supercell, moments=request.moments, oxidation=oxidation,
                                symprec=request.symprec, code=code)
    except ValueError as exc:           # a supercell across the vacuum or of a molecule, a cell it cannot reduce
        raise Refused(str(exc)) from None


def _ferromagnetic(structure, request, code, oxidation) -> Optional[Dict[str, Any]]:
    """The ferromagnetic state: MAG-a's search returns it for any cell size (its search does not enumerate for it),
    so nothing is built here."""
    res = _search(structure, request, code, oxidation, order="ferromagnetic", cell="this")
    return res.orderings[0] if res.orderings else None


def plan(structure, request: Request, *, code: str, source: Any = None, oxidation: Any = None) -> Study:
    """The study for ``structure`` (MAG-SPEC §5.2, §6.3): MAG-a's ``orderings.search`` with the request, the
    notes T-4 and T-13 per ordering, ``header``, ``footer``, ``blocked``, ``capped``, ``more_at_2x`` (T-22), for
    Custom also ``equals`` (``identify``) and T-21 when the pattern was flipped. Nonmagnetic gives the one entry
    ``NM``, or ``plain`` when ``sites.asks`` is empty. ``oxidation``: ``mcif.oxidation_numbers`` of the source,
    read here from a ``.cif`` source when not given."""
    from mace.magnetic import sites as sites_mod
    if oxidation is None and source is not None and str(source).lower().endswith(".cif"):
        from mace.utils.mcif import oxidation_numbers
        oxidation = oxidation_numbers(Path(source)) or None
    settled = settle_moments(request.moments, structure)
    if settled != request.moments:
        request = dataclasses.replace(request, moments=settled)
    asks = sites_mod.asks(structure, oxidation)
    table = sites_mod.sites(structure, request.moments, oxidation=oxidation)
    st = Study(request, code, structure, str(source) if source is not None else None, oxidation, asks, table)
    st.magnetic_sites = len(table.magnetic_atoms())
    order = request.order
    if order == "nonmagnetic":
        st.nm = bool(asks)
        st.plain = not asks
        st.orderings = [_nm_entry()] if asks else []
        st.parent = _parent_of(structure, request)
        st.study = _study_id(st)
        return st
    res = _search(structure, request, code, oxidation)
    st.result = res
    st.parent = dict(res.parent)
    st.orderings = list(res.orderings)
    if order in ("antiferromagnetic", "ferrimagnetic") or (order == "custom" and request.with_fm):
        st.fm = _ferromagnetic(structure, request, code, oxidation)
    elif order == "ferromagnetic":
        st.fm = st.orderings[0] if st.orderings else None
    st.nm = request.with_nm
    for o in st.orderings + ([st.fm] if st.fm is not None and st.fm not in st.orderings else []):
        o["notes"] = _entry_notes(st, o)
    st.header = [texts.T32]
    if res.parent.get("loose"):
        loose = res.parent["loose"]
        st.header.append(texts.T12.format(loose="%s (%s)" % (loose.get("symbol"), loose.get("number")),
                                          tol=request.symprec, G="%s (%s)" % (res.parent.get("symbol"),
                                                                             res.parent.get("number"))))
    for b in res.blocked:
        if b.get("class") == order:
            st.blocked = texts.block(b["reason"], b)
            break
    for c in res.capped:
        if c["reason"] == "list_cut" and c.get("class") != order:
            continue
        made = texts.block(c["reason"], c)
        st.capped = {"count": c.get("count", c.get("sites")), "text": made["text"], "reason": c["reason"]}
        break
    if res.more_at_2x and request.cell == "this":
        st.more_at_2x = {"count": int(res.more_at_2x), "text": texts.T22["gui"].format(n=int(res.more_at_2x)),
                         "action": {"label": texts.BUTTONS["T22"], "set": {"magnetic.cell": "2x"}}}
    if order == "custom" and st.orderings:
        o = st.orderings[0]
        if o.get("flipped"):
            st.notes.append(texts.T21)
        pattern = [float(m) for m in o["structure"].magmoms] if request.cell == "this" else None
        if pattern is not None:
            st.equals = identify(structure, pattern, moments=request.moments, symprec=request.symprec)
    n = len(st.orderings)
    if order in ("antiferromagnetic", "ferrimagnetic") and n:
        form = texts.T7["one"] if n == 1 else texts.T7["several"]
        st.footer.append(form.format(n=n, where=texts.where(request.cell, request.supercell),
                                     **{"class": order}))
    st.footer.append(texts.T8)
    st.study = _study_id(st)
    return st


def _parent_of(structure, request) -> Dict[str, Any]:
    from mace.magnetic import symmetry
    try:
        g = symmetry.parent_group(structure, request.symprec)
    except Exception:  # boundary: a structure spglib cannot type has no group to name
        return {"symbol": None, "number": None, "operations": None, "tolerance": request.symprec, "loose": None}
    return {"symbol": g["symbol"], "number": g["number"], "operations": g["operations"],
            "tolerance": request.symprec, "loose": g["loose"]}


def _study_id(st: Study) -> str:
    from mace.core.identity import canonical_json
    text = canonical_json({"source": _source_sha(st), "code": st.code, "moments": _moment_sizes(st.table)})
    return _sha(text.encode("utf-8"))[:8]


def _sites_json(st: Study) -> List[Dict[str, Any]]:
    linked, letters = _site_orbits(st)
    out = []
    for k, row in enumerate(st.table.rows):
        d = {"element": row.element, "atoms": list(row.atoms), "moment": float(row.moment),
             "magnetic": bool(row.magnetic), "source": row.source, "wyckoff": letters[k], "linked": linked[k]}
        if row.label is not None:
            d["label"] = row.label
        out.append(d)
    return out


def _site_orbits(st: Study):
    """Per site row: whether its atoms are one orbit of the structure's symmetry (with the starting moments as
    marks), and that orbit's Wyckoff position ("4a") in 3D."""
    n = len(st.table.rows)
    try:
        import numpy as np
        from mace.magnetic import cells, describe
        par = cells.parent(st.structure, st.table.marks(), st.request.symprec)
        orbit = describe.orbits(par)
        letters = par.wyckoffs if par.periodicity == 3 else ()
        points = 1
        if par.to_conventional is not None and par.periodicity == 3:
            dp = abs(float(np.linalg.det(np.asarray(par.to_conventional, float))))
            points = int(round(1.0 / dp)) if dp > 0 else 1
    except Exception:  # boundary: no parent (a refused cell) leaves the rows unlinked
        return [False] * n, [None] * n
    linked, wy = [], []
    for row in st.table.rows:
        roots = {orbit[par.opened[a - 1][0]] for a in row.atoms} if par.opened else set()
        one = len(roots) == 1
        linked.append(one)
        if one and letters:
            o = next(iter(roots))
            wy.append("%d%s" % (sum(1 for x in orbit if x == o) * points, letters[o]))
        else:
            wy.append(None)
    return linked, wy


def _ordering_json(o: Mapping[str, Any], preview: bool) -> Dict[str, Any]:
    if o.get("cls") == "nonmagnetic":
        return {"id": "NM", "class": "nonmagnetic"}
    sym = o.get("symmetry") or {}
    d = {"id": o["id"], "class": o["cls"], "fingerprint": o["fingerprint"], "key": o["key"],
         "multiple": o["multiple"], "cell": [list(r) for r in o["cell"]], "signs": list(o["signs"]),
         "up": o["up"], "down": o["down"], "net_mub": o["net_mub"], "compensated": o.get("compensated"),
         "symmetry": {"symbol": sym.get("symbol"), "number": sym.get("number"),
                      "operations": sym.get("operations"), "lower": sym.get("lower")},
         "description": o.get("description", ""), "notes": list(o.get("notes", []))}
    if preview:
        st = o["structure"]
        cell = [list(r) if r is not None else None for r in st.lattice]
        arrows = [[i, 1 if m > 0 else -1] for i, m in enumerate(st.magmoms or ()) if m]
        d["preview"] = {"numbers": list(st.numbers), "cart": [list(p) for p in st.positions], "cell": cell,
                        "arrows": arrows}
    return d


# --- pick -------------------------------------------------------------------------------------------------------

def pick(study: Study, value: Any = None) -> List[Dict[str, Any]]:
    """The orderings to write: ids, numbers (positions in the printed table), ``all`` or ``first:N`` (of the asked
    class); with no value, the one ordering of the class, or ``PickNeeded`` when several fit (no default: Question
    C, decided (b)). ``with_fm`` and ``with_nm`` add ``FM`` and ``NM``. More than 24: refused (T-14)."""
    value = parse_pick(value) if value is not None else study.request.pick
    order = study.request.order
    listed = study.listed()
    if order == "nonmagnetic":
        chosen = list(study.orderings)
    elif value is None:
        if len(study.orderings) > 1:
            raise PickNeeded(len(study.orderings))
        chosen = list(study.orderings)
    elif value == "all":
        chosen = list(study.orderings)
    elif isinstance(value, str) and value.startswith("first:"):
        chosen = list(study.orderings)[:int(value.split(":")[1])]
    else:
        chosen = []
        ids = [o["id"] for o in listed]
        for token in value:
            if isinstance(token, int):
                if not 1 <= token <= len(listed):
                    raise Refused(texts.UNKNOWN_PICK.format(value=token, ids=", ".join(ids)))
                o = listed[token - 1]
            else:
                o = next((x for x in listed if x["id"].lower() == token.lower()), None)
                if o is None:
                    raise Refused(texts.UNKNOWN_PICK.format(value=token, ids=", ".join(ids)))
            if o not in chosen:
                chosen.append(o)
    if study.request.with_fm and study.fm is not None and study.fm not in chosen:
        chosen.insert(0, study.fm)
    if study.nm and not any(o.get("cls") == "nonmagnetic" for o in chosen):
        chosen.append(_nm_entry())
    if len(chosen) > MAX_WRITE:
        raise Refused(texts.T14["cli"].format(n=len(chosen)))
    return chosen


# --- write ------------------------------------------------------------------------------------------------------

def mcif_cell(structure) -> Tuple[Tuple[float, ...], List[str], List[Tuple[float, float, float]], List[str],
                                  List[float]]:
    """(cellpar, symbols, fractions, labels, moments) of a cell for ``mcif.write_mcif``: a slab, chain or molecule
    boxed as the Builder boxes it, fractions in [0, 1), labels Ni1, Ni2, O1 ... per element, signed moments."""
    import math
    import numpy as np
    from mace.magnetic import cells, sites as sites_mod
    rows, frac, _ = cells.boxed(structure)
    r = np.asarray(rows, float)
    lengths = [float(np.linalg.norm(v)) for v in r]

    def angle(i, j):
        c = float(np.dot(r[i], r[j]) / (lengths[i] * lengths[j]))
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))
    cellpar = (lengths[0], lengths[1], lengths[2], angle(1, 2), angle(0, 2), angle(0, 1))
    symbols = [sites_mod.symbol(z) for z in structure.numbers]
    counter: Dict[str, int] = {}
    labels = []
    for s in symbols:
        counter[s] = counter.get(s, 0) + 1
        labels.append("%s%d" % (s, counter[s]))
    fractions = []
    for f in frac:
        g = []
        for x in f:
            x = float(x) % 1.0
            g.append(0.0 if x < 1e-9 or 1.0 - x < 1e-9 else x)
        fractions.append(tuple(g))
    moments = [float(m) for m in structure.magmoms] if structure.magmoms else [0.0] * len(symbols)
    return cellpar, symbols, fractions, labels, moments


def _dump(obj: Any) -> str:
    from mace.core.identity import canonical_json
    return canonical_json(obj) + "\n"


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(".%s.tmp-%d" % (path.name, os.getpid()))
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _read_json(path: Path, schema: str) -> Optional[Dict[str, Any]]:
    from mace.utils.recorded_files import may_open
    if not may_open(path):
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict) or data.get("schema") != schema:
        return None
    return data


def _study_entry(study: Study, o: Mapping[str, Any], name: str, folder: str, listed_as: str) -> Dict[str, Any]:
    req = study.request
    if o.get("cls") == "nonmagnetic":
        return {"id": folder, "class": "nonmagnetic", "folder": folder, "structure": None,
                "request": {"order": "nonmagnetic"}, "inputs": []}
    sym = o.get("symmetry") or {}
    request = {"order": "ferromagnetic" if o["cls"] == "ferromagnetic" and req.order != "custom" else req.order,
               "cell": req.cell if o["cls"] != "ferromagnetic" else "this", "listed_as": listed_as}
    if req.supercell is not None and o["cls"] != "ferromagnetic":
        request["supercell"] = req.supercell
    return {"id": folder, "class": o["cls"], "fingerprint": o["fingerprint"], "key": o["key"],
            "multiple": o["multiple"], "cell": [list(r) for r in o["cell"]], "signs": list(o["signs"]),
            "net_mub": o["net_mub"], "compensated": o.get("compensated"),
            "symmetry": {"number": sym.get("number"), "symbol": sym.get("symbol"),
                         "operations": sym.get("operations")},
            "description": o.get("description", ""), "request": request, "folder": folder,
            "structure": "%s/%s.mcif" % (folder, name), "inputs": []}


def _next_free(prefix: str, taken: Sequence[str]) -> str:
    if prefix in ("FM", "NM"):
        return prefix
    if prefix == "CUSTOM":
        if "CUSTOM" not in taken:
            return "CUSTOM"
        k = 2
        while "CUSTOM-%d" % k in taken:
            k += 1
        return "CUSTOM-%d" % k
    k = 1
    while "%s-%d" % (prefix, k) in taken:
        k += 1
    return "%s-%d" % (prefix, k)


def _prefix(o: Mapping[str, Any]) -> str:
    if o.get("cls") == "nonmagnetic":
        return "NM"
    if o["id"] == "CUSTOM" or str(o["id"]).startswith("CUSTOM"):
        return "CUSTOM"
    return {"ferromagnetic": "FM", "antiferromagnetic": "AFM", "ferrimagnetic": "FiM"}[o["cls"]]


def _study_dir(study: Study, target: Path, name: str) -> Tuple[Path, Optional[Dict[str, Any]], Dict[str, Any]]:
    """The study folder for this source, code and moments: ``<target>/<name>`` when it holds no study or the same
    one, else ``<name>-2``, ``<name>-3`` ... (the existing rule for a taken name). A study of **another source
    structure** (another sha256) in ``<target>/<name>`` is another material (N-32): the new study takes the name
    ``mace.core.names`` gives the two sources (``NiO_B`` for ``B/NiO.cif``), for its folder, its files' stem and its
    material (``head["material"]``, which ``write`` writes the files on), and the rule above goes on from there."""
    head = {"schema": SCHEMA, "study": study.study, "material": name,
            "source": {"file": Path(study.source).name if study.source else None, "sha256": _source_sha(study)},
            "code": study.code,
            "parent": {"space_group": study.parent.get("number"), "symbol": study.parent.get("symbol"),
                       "tolerance": study.request.symprec},
            "moments": _moment_sizes(study.table)}
    base, k = name, 1
    while True:
        folder = target / (base if k == 1 else "%s-%d" % (base, k))
        old = _read_json(folder / STUDY_FILE, SCHEMA)
        if (folder / STUDY_FILE).exists() and old is None:
            k += 1
            continue
        if old is None:
            return folder, None, head
        same_source = old.get("source", {}).get("sha256") == head["source"]["sha256"]
        if same_source and old.get("code") == study.code and old.get("moments") == head["moments"]:
            return folder, old, head
        if not same_source and base == name and k == 1 and study.source:
            from mace.core import names
            # the taken study's source as it lies in its folder, the new one where it is: what tells them apart
            here = folder / (old.get("source", {}).get("file") or name)
            mine = str(Path(study.source).resolve())
            base = names._distinct([(str(here), name), (mine, name)], set(), True)[0][mine]
            head["material"] = base
            continue
        k += 1


def _layout(study: Study, picked: Sequence[Mapping[str, Any]], target: Path, name: str, overwrite: bool):
    """What ``write`` will do, decided before any file is written: the study folder, its new head, the entries,
    per picked ordering (ordering, id, the entry it replaces), and the Notes; raises ``Exists``."""
    folder, old, head = _study_dir(study, target, name)
    entries = list(old["orderings"]) if old else []
    taken = [e["id"] for e in entries]
    rows, notes = [], []
    for o in picked:
        key = o.get("key")
        same = next((e for e in entries if (key is not None and e.get("key") == key) or
                     (o.get("cls") == "nonmagnetic" and e.get("class") == "nonmagnetic")), None)
        if same is not None and not overwrite:
            raise Exists(texts.EXISTS.format(id=same["id"], folder=_shown(folder / same["folder"])))
        if same is not None:
            new_id = same["id"]
        elif o["id"] in taken or (o.get("cls") == "nonmagnetic" and "NM" in taken):
            new_id = _next_free(_prefix(o), taken)
            notes.append(texts.RENAMED.format(listed=o["id"], id=new_id, article=_article(o["id"])))
        else:
            new_id = o["id"] if o.get("cls") != "nonmagnetic" else "NM"
        taken.append(new_id)
        rows.append((o, new_id, same))
    return folder, head, entries, rows, notes


def check(study: Study, picked: Sequence[Mapping[str, Any]], target: Any, *, name: str,
          overwrite: bool = False) -> Dict[str, Any]:
    """``write`` without writing: ``{"folder", "ids", "notes"}``, or ``Exists`` as ``write`` would raise it (a
    folder of files is checked whole before its first file is written)."""
    folder, _, _, rows, notes = _layout(study, picked, Path(target), name, overwrite)
    return {"folder": folder, "ids": [new_id for _, new_id, _ in rows], "notes": notes}


def write(study: Study, picked: Sequence[Mapping[str, Any]], target: Any, *, name: str,
          overwrite: bool = False) -> List[Tuple[Dict[str, Any], Optional[Path], Path]]:
    """Write the picked orderings as the tree of MAG-SPEC §5.2 under ``<target>/<name>/``: one folder per ordering
    named by its id, ``<name>.mcif`` in it (none for ``NM``), and the study file ``magnetic_orderings.json``
    written or extended by the rules of §5.2 "Adding to a study" (an equal ``key``: ``Exists`` unless
    ``overwrite``; a taken id with another key: the next free id of the class and a Note). Returns
    (the study file's entry, the ``.mcif`` path or None, the folder) per ordering; Notes go to ``study.notes``."""
    from mace.utils.mcif import write_mcif
    target = Path(target)
    folder, head, entries, plan_rows, notes = _layout(study, picked, target, name, overwrite)
    name = head["material"]                  # another source structure's own name (_study_dir, N-32)
    study.notes.extend(notes)
    out = []
    for o, new_id, same in plan_rows:
        sub = folder / new_id
        sub.mkdir(parents=True, exist_ok=True)
        entry = _study_entry(study, o, name, new_id, o["id"] if o.get("cls") != "nonmagnetic" else "NM")
        path = None
        if o.get("cls") != "nonmagnetic":
            path = sub / ("%s.mcif" % name)
            write_mcif(path, *mcif_cell(o["structure"]), header=_header(study, o, new_id))
        if same is not None:
            entry["inputs"] = list(same.get("inputs", []))
            entries[entries.index(same)] = entry
        else:
            entries.append(entry)
        out.append((entry, path, sub))
    head["orderings"] = entries
    folder.mkdir(parents=True, exist_ok=True)
    _write_atomic(folder / STUDY_FILE, _dump(head))
    return out


def forget(written: Sequence[Tuple[Mapping[str, Any], Optional[Path], Path]]) -> None:
    """Take back what ``write`` returned, for the orderings that got no input: each one's ``.mcif`` and entry, its
    folder when empty, and the study when nothing is left in it. Without this the next run is told that the ordering
    is already written. An ordering with an input, of this run or an earlier one, stays."""
    for entry, path, sub in written:
        file = sub.parent / STUDY_FILE
        data = _read_json(file, SCHEMA)
        left = next((e for e in (data or {}).get("orderings", []) if e.get("id") == entry["id"]), None)
        if left is None or left.get("inputs"):
            continue
        data["orderings"].remove(left)
        try:
            if path is not None:
                Path(path).unlink()
            if data["orderings"]:
                _write_atomic(file, _dump(data))
            else:
                file.unlink()
            sub.rmdir()                         # not empty: something else is in it, and it stays
            sub.parent.rmdir()
        except OSError:
            continue


def _article(ident: str) -> str:
    return "an" if str(ident)[:1] in ("A", "F", "N") and not str(ident).startswith("FiM") else "a"


def _shown(path: Path) -> str:
    """A path as the caller gave its folder (``<target>/<name>/<id>``), never resolved (rule 7)."""
    return Path(path).as_posix()


def _header(study: Study, o: Mapping[str, Any], new_id: str) -> List[str]:
    req = study.request
    source = Path(study.source).name if study.source else "the structure"
    request = "order %s, cell %s" % (req.order, req.cell)
    return [texts.MCIF_HEADER["made"].format(id=new_id, **{"class": o["cls"]}, source=source),
            texts.MCIF_HEADER["request"].format(request=request, listed_as=o["id"])]


def lock_basis(study: Study) -> Dict[str, Any]:
    """What holding the starting net spin needs of the study: whether every magnetic site's starting moment is
    explicit (yours or the file's moments), else where they come from (``from``: table or oxidation, ``ions``),
    the first magnetic element, and the cycles you set (None: the default)."""
    from mace.magnetic import sites as sites_mod
    rows = [r for r in study.table.rows if r.magnetic]
    explicit = bool(rows) and all(r.source in (sites_mod.SOURCE_YOURS, sites_mod.SOURCE_FILE) for r in rows)
    oxidation = sites_mod.SOURCE_OXIDATION.split("{")[0]
    ions: List[str] = []
    for r in rows:
        if r.source in (sites_mod.SOURCE_YOURS, sites_mod.SOURCE_FILE):
            continue
        text = "%s %g μB" % (r.source.split(": ", 1)[-1], r.moment)
        if text not in ions:
            ions.append(text)
    return {"explicit": explicit, "from": "oxidation" if any(r.source.startswith(oxidation) for r in rows)
            else "table", "ions": ", ".join(ions), "first": rows[0].element if rows else "",
            "cycles": study.request.lock_cycles}


def add_inputs(study_folder: Any, ordering_id: str, files: Sequence[Any],
               lock: Optional[Mapping[str, Any]] = None) -> None:
    """Record ``files`` (the inputs a writer made for ``ordering_id``) in the study file of ``study_folder``, as
    paths relative to that folder; a file already listed is not listed twice. ``lock``: ``{"lock": ...}``, the
    spin lock the writer wrote for the ordering (CRYSTAL's SPINLOCK), or None."""
    folder = Path(study_folder)
    data = _read_json(folder / STUDY_FILE, SCHEMA)
    if data is None:
        raise Refused(texts.NO_STUDY.format(folder=_shown(folder)))
    for e in data["orderings"]:
        if e["id"] == ordering_id:
            for f in files:
                rel = Path(os.path.relpath(os.path.abspath(f), os.path.abspath(folder))).as_posix()
                if rel not in e["inputs"]:
                    e["inputs"].append(rel)
            if lock is not None:
                e.update(lock)
            break
    else:
        raise Refused(texts.UNKNOWN_PICK.format(value=ordering_id, ids=", ".join(e["id"] for e in data["orderings"])))
    _write_atomic(folder / STUDY_FILE, _dump(data))


def identify(structure, pattern: Sequence[float], *, moments: Any = None,
             symprec: float = 1e-5) -> Optional[Dict[str, Any]]:
    """The listed ordering a signed per-atom pattern equals, in the smallest sweep up to 4x that holds it
    (MAG-a's ``orderings.find``): ``{"id", "cells", "text"}`` (T-31), or None."""
    from mace.magnetic import orderings
    hit = orderings.find(structure, pattern, moments=parse_moments(moments), symprec=symprec)
    if hit is None:
        return None
    ident, cells = hit
    if ident == "FM":
        return {"id": "FM", "cells": cells, "text": texts.T31["ferromagnetic"]}
    cls = "antiferromagnetic" if ident.startswith("AFM") else "ferrimagnetic"
    user = dict(parse_moments(moments) or {})
    user.update({i + 1: abs(float(p)) for i, p in enumerate(pattern)})
    res = orderings.search(structure, order=cls, cell=cells, moments=user, symprec=symprec, code=None)
    o = next((x for x in res.orderings if x["id"] == ident), None)
    text = texts.T31["ordering"].format(id=ident, n=cells[0], description=o.get("description", "") if o else "")
    return {"id": ident, "cells": cells, "text": text}


# --- a study copied under another run name ----------------------------------------------------------------------

#: the refusal of a copy into a folder that already holds a study
COPY_EXISTS = "{file} already holds a magnetic study; a copy never writes over it"


def copy(study_file: Any, target: Any, *, name: str) -> Path:
    """Copy the study ``study_file`` into ``<target>/<name>/`` under the run name ``name``, without planning again
    (a workflow's own copy of a study whose run name differs from its ``material``, MAG-SPEC §12.2 "Names"): the
    whole record is kept as it is (the study id, every ordering and every field, those this version does not know
    included); ``material`` becomes ``name``; each ordering's ``.mcif`` is copied byte for byte onto the stem
    ``name`` in its folder and its ``structure`` names it; ``copied_from`` records the source (its absolute path and
    its ``material``). The source is not touched. A target study file that exists is refused (``Exists``), never
    written over. Returns the new study file."""
    import shutil
    src = Path(study_file)
    data = _read_json(src, SCHEMA) if src.is_file() else None
    if data is None:
        raise Refused(texts.NO_STUDY.format(folder=_shown(src.parent)))
    folder = Path(target) / name
    dest = folder / STUDY_FILE
    if dest.exists():
        raise Exists(COPY_EXISTS.format(file=_shown(dest)))
    out = json.loads(json.dumps(data))
    out["material"] = name
    out["copied_from"] = {"file": os.path.abspath(str(src)), "material": data.get("material")}
    for o in out.get("orderings", []):
        old = o.get("structure")
        if not old:
            continue
        new = "%s/%s.mcif" % (Path(old).parent.as_posix(), name)
        (folder / new).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src.parent / old, folder / new)
        o["structure"] = new
    folder.mkdir(parents=True, exist_ok=True)
    _write_atomic(dest, _dump(out))
    return dest


# --- which study a run belongs to -------------------------------------------------------------------------------

def _rel(path: Any, start: Any) -> str:
    return Path(os.path.relpath(os.path.abspath(path), os.path.abspath(start))).as_posix()


def find(input_path: Any) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """(study, ordering) of the input ``input_path``, or None; never raises (it is called while results are
    stored). Rule 1: the study file one folder up lists the input (in an ordering's ``inputs``, or as its
    ``structure``). Rule 2: a pointer file ``magnetic_ordering.json`` in the input's folder has the input's name
    or ``"*"``: the study its ``study_file`` names when that file still holds the ordering, else a study made from
    the pointer (``study``, ``parent.space_group``, the ordering's ``id``, ``class``, ``fingerprint``,
    ``multiple``); the ordering also carries ``carried_from``."""
    try:
        return _find(Path(input_path))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _find(path: Path):
    folder = path.parent
    study_file = folder.parent / STUDY_FILE
    data = _read_json(study_file, SCHEMA) if study_file.is_file() else None
    if data is not None:
        rel = _rel(path, folder.parent)
        for o in data.get("orderings", []):
            if rel in (o.get("inputs") or []) or rel == o.get("structure"):
                return data, _four(o)
    pointer = _read_json(folder / POINTER_FILE, POINTER_SCHEMA) if (folder / POINTER_FILE).is_file() else None
    if pointer is None:
        return None
    inputs = pointer.get("inputs") or {}
    entry = inputs.get(path.name) or inputs.get("*")
    if not isinstance(entry, dict):
        return None
    ordering = {"id": entry["id"], "class": entry["class"], "fingerprint": entry.get("fingerprint"),
                "multiple": entry.get("multiple"), "carried_from": entry.get("carried_from"),
                **({"reached": entry["reached"]} if "reached" in entry else {})}
    if entry.get("study_file"):
        linked = folder / entry["study_file"]
        data = _read_json(linked, SCHEMA) if linked.is_file() else None
        if data is not None and data.get("study") == entry["study"]:
            o = next((x for x in data.get("orderings", []) if x.get("id") == entry["id"]), None)
            if o is not None:
                return data, dict(_four(o), carried_from=entry.get("carried_from"),
                                  **({"reached": entry["reached"]} if "reached" in entry else {}))
    study = {"schema": SCHEMA, "study": entry["study"], "parent": {"space_group": entry.get("parent_space_group")},
             "orderings": [ordering]}
    return study, ordering


def _four(o: Mapping[str, Any]) -> Dict[str, Any]:
    """The study file's entry with the four keys every caller reads (the ``NM`` entry has no fingerprint or
    multiple: None)."""
    out = dict(o)
    out.setdefault("fingerprint", None)
    out.setdefault("multiple", None)
    return out


def _get(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def point(folder: Any, study: Any, ordering: Mapping[str, Any], *, inputs: Optional[Sequence[str]] = None,
          study_file: Any = None, carried_from: Any = None, reached: Any = None) -> Path:
    """Write or extend the pointer file ``magnetic_ordering.json`` in ``folder`` (made when missing): one entry
    per input file name in ``inputs``, or the key ``"*"`` (every input of the folder) when ``inputs`` is None. An
    entry for the same name is replaced; entries for other names are kept. ``study`` and ``ordering``: the dicts
    ``find``, ``plan`` (a ``Study``) or ``write`` give. Canonical JSON, written to a temporary name and renamed."""
    if inputs is not None and not list(inputs):
        raise ValueError("point needs at least one input file name, or None for every input of the folder")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    parent = _get(study, "parent") or {}
    space_group = parent.get("space_group", parent.get("number")) if isinstance(parent, Mapping) else None
    entry = {"study": _get(study, "study"), "id": ordering["id"],
             "class": ordering.get("class", ordering.get("cls")), "fingerprint": ordering.get("fingerprint"),
             "multiple": ordering.get("multiple"), "parent_space_group": space_group,
             "study_file": Path(study_file).as_posix() if study_file is not None else None,
             "carried_from": Path(carried_from).as_posix() if carried_from is not None else None}
    if reached is not None:                                 # the reached signs of the parent run (SPEC §5.3)
        entry["reached"] = list(reached)
    path = folder / POINTER_FILE
    data = _read_json(path, POINTER_SCHEMA) if path.is_file() else None
    data = data if data is not None else {"schema": POINTER_SCHEMA, "inputs": {}}
    for name in (inputs if inputs is not None else ["*"]):
        data["inputs"][str(name)] = dict(entry)
    _write_atomic(path, _dump(data))
    return path


def carry(parent_input: Any, child_folder: Any, *, inputs: Optional[Sequence[str]] = None,
          reached: Any = None) -> Optional[Dict[str, Any]]:
    """Carry the parent input's study link to a follow-up written in ``child_folder``: ``find(parent_input)``;
    None writes nothing; else a pointer entry naming the same ordering, with the parent's study file (relative to
    the child's folder, when it exists) and ``carried_from`` (the parent input, relative to it). The caller does
    not call it when the follow-up changes the pattern (Nonmagnetic or Custom). ``inputs=[]`` names no input:
    nothing is written and None is returned."""
    if inputs is not None and not list(inputs):
        return None
    found = find(parent_input)
    if found is None:
        return None
    study, ordering = found
    parent_input = Path(parent_input)
    child_folder = Path(child_folder)
    study_path = None
    up = parent_input.parent.parent / STUDY_FILE
    if _read_json(up, SCHEMA) is not None and any(o.get("id") == ordering["id"] for o in
                                                   _read_json(up, SCHEMA).get("orderings", [])) \
            and _read_json(up, SCHEMA).get("study") == study.get("study"):
        study_path = up
    else:
        pointer = _read_json(parent_input.parent / POINTER_FILE, POINTER_SCHEMA)
        entry = ((pointer or {}).get("inputs") or {})
        entry = entry.get(parent_input.name) or entry.get("*") or {}
        if entry.get("study_file") and (parent_input.parent / entry["study_file"]).is_file():
            study_path = parent_input.parent / entry["study_file"]
    rel_study = _rel(study_path, child_folder) if study_path is not None else None
    path = point(child_folder, study, ordering, inputs=inputs, study_file=rel_study,
                 carried_from=_rel(parent_input, child_folder), reached=reached)
    data = _read_json(path, POINTER_SCHEMA)
    return data["inputs"][(inputs or ["*"])[0]]


def rebase_pointer(stage: Any, dest: Any) -> None:
    """The pointer file a run wrote in the private folder ``stage``, before the folder's files move into ``dest`` as
    they are: each entry's ``study_file`` and ``carried_from`` named from ``dest`` (they were written from
    ``stage``). A path to a file inside ``stage`` keeps its place under ``dest``; every other path keeps naming the
    same file. Nothing when ``stage`` has no pointer; a pointer that cannot be read is left as it is."""
    stage, dest = Path(os.path.abspath(stage)), Path(os.path.abspath(dest))
    path = stage / POINTER_FILE
    from mace.utils.recorded_files import only
    with only(None):                    # MACE's own private folder, which is hidden: no path a file names
        data = _read_json(path, POINTER_SCHEMA) if path.is_file() else None
    if data is None:
        return
    changed = False
    for entry in (data.get("inputs") or {}).values():
        for key in ("study_file", "carried_from"):
            value = entry.get(key) if isinstance(entry, dict) else None
            if not value or Path(value).is_absolute():
                continue
            target = Path(os.path.normpath(stage / value))
            if target == stage or stage in target.parents:
                target = dest / target.relative_to(stage)
            new = _rel(target, dest)
            if new != value:
                entry[key], changed = new, True
    if changed:
        _write_atomic(path, _dump(data))


def say_note(db: Any, calc_id: str, say: Any = print) -> None:
    """Print the stored ``magnetic_order_note`` of a run (a study run that did not keep its order, or ended under
    its spin lock), if it has one; never raises (its record is already stored)."""
    try:
        with db._get_connection() as conn:
            row = conn.execute("SELECT property_value_text FROM properties WHERE calc_id = ? AND property_name = ? "
                               "ORDER BY property_id DESC LIMIT 1", (calc_id, "magnetic_order_note")).fetchone()
    except Exception:  # boundary: a database that cannot be read here: the note is in the GUI and the CLI reports
        return
    if row and row[0]:
        say("      Note: %s" % row[0])
