"""Magnetic order in Calculation Setup: the list of orderings and the folders a study is written into (MAG-SPEC
§4.3, §5.2, §6.3).

``orderings(st, body)`` reads the document's structure as Setup does (the command line's reader, the periodic
directions it detects; an edited document's own atoms) and answers ``mace.magnetic.study.plan`` for the request,
``Study.to_json(preview=True)``: the same JSON as the MCP tool. ``route`` is ``POST /api/setup/magnetic``.

Custom's answer also holds ``custom`` (``custom_of``, MAG-SPEC §4.4): the rows the pane shows (per element, per set
of equivalent atoms with the warning before its atoms are set separately, each atom for the split rows) and the
lines under them (T-3, T-21).

``stamp`` names the document on a form's ``orderings`` field (its ``request``), so the list asks about the same
file the form was made for; in a code's form it also sets Spin polarized by Magnetic order (§4.1) and gives a
follow-up its own Magnetic order rows (§4.7).

``seed`` and ``move`` carry a study through the private folder a write runs in: the
study file already in the output folder goes in first (a later write adds to the study, §5.2), and the tree the
command line writes (``<stage>/<stem>/<id>/...``) moves into the output folder under the rules of every other
write (``server._move_staged``).
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["orderings", "custom_of", "route", "stamp", "seed", "move", "refusal_of", "study_of", "ordered"]

#: a request without a structure the server can read
NO_STRUCTURE = "Open a structure file (a CIF or a magnetic CIF) to list its magnetic orderings"
_KEYS = ("order", "cell", "supercell", "moments", "symprec", "with_fm", "with_nm")


def refusal_of(code: Optional[str]) -> Optional[str]:
    """Why ``code`` has no Magnetic order (its grayed reason: a code without spin), or None when it has one."""
    from mace.magnetic import texts
    try:
        texts.for_code(code)
        return None
    except KeyError:
        pass
    try:
        from mace.codes import schema
        from mace.core.selection import PartialSelection
        for s in schema.specs_for(PartialSelection(code=code)):
            if s.key == "magnetic.order" and s.grayed_reason:
                return s.grayed_reason
    except Exception:  # boundary: a code that does not load gives the shared sentence
        pass
    return texts.GRAYED_LAMMPS


def _structure(st, body: Mapping[str, Any]) -> Tuple[Any, Optional[Path]]:
    """(the structure, its file or None) of the posted document: ``path`` inside the root (read by the command
    line's reader with its detected periodic directions), or ``session`` (an edited document's atoms)."""
    if body.get("session") is not None and st is not None:
        sess = st.sessions.get(str(body["session"]))
        atoms = sess.atoms
        pbc = tuple(bool(x) for x in atoms.pbc) if hasattr(atoms, "pbc") else (True, True, True)
        if all(pbc):
            from mace.codes import cli
            pbc = cli.detected_pbc(atoms)
        return _as_written(atoms, pbc, body.get("code")), None
    rel = body.get("path")
    if not rel or st is None:
        raise ValueError(NO_STRUCTURE)
    p = st.resolve(str(rel), must_exist=False)
    if not p.is_file() or p.suffix.lower() not in (".cif", ".mcif"):
        raise ValueError(NO_STRUCTURE)
    from mace.magnetic import cli as magnetic_cli
    return magnetic_cli.searched_structure(p), p


def _as_written(atoms: Any, pbc: Sequence[bool], code: Optional[str]) -> Any:
    """The structure of an edited document's atoms, whose orderings are numbered as Write Input's run numbers them:
    CRYSTAL's Setup hands the run a slab or chain in the cell ``standardize_for_dim`` turns it to, with its a and b
    in the order of that cell (``server._setup_low_dim``)."""
    from mace import codes
    from mace.core.dimensionality import DIM_LABELS, pbc_for
    from mace.core.structure import Structure
    n = sum(pbc)
    turned = n in (1, 2) and tuple(pbc) != pbc_for(n)
    if turned and codes.get(codes.code_or_default(code)).capabilities.schema == "legacy":
        from .structures import standardize_for_dim
        got = standardize_for_dim(atoms.numbers, atoms.positions, atoms.cell.array, list(atoms.pbc), DIM_LABELS[n])
        atoms = atoms.copy()
        atoms.set_cell(got["cell"])
        atoms.set_positions(got["cart"])
        pbc = pbc_for(n)
    return Structure.from_ase(atoms, pbc=pbc)


def orderings(st, body: Mapping[str, Any]) -> Dict[str, Any]:
    """The orderings answer (MAG-SPEC §6.3) for ``{path or session, code, order, cell, supercell, moments,
    symprec}``, with each ordering's preview (its atoms, cell and arrows). Raises ``ValueError`` (and
    ``mace.magnetic.study.Refused``, a ``ValueError``) with the sentence the list shows."""
    from mace.magnetic import form as magnetic_form, study, texts
    code = body.get("code")
    why = refusal_of(code)
    if why:
        raise ValueError(why)
    values = {k: body.get(k) for k in _KEYS if body.get(k) not in (None, "")}
    order = values.pop("order", None)
    if order is None:
        raise ValueError("order is one of %s" % ", ".join(study.ORDERS))
    if "symprec" in values:
        values["symprec"] = float(values["symprec"])
    for k in ("with_fm", "with_nm"):
        if k in values:
            values[k] = values[k] is True
    if order == "custom" and values.get("cell") in magnetic_form.SEARCHED:
        raise ValueError(texts.CUSTOM_CELL)
    req = study.Request(order=str(order), **values)
    structure, source = _structure(st, body)
    found = study.plan(structure, req, code=code, source=source)
    out = found.to_json(preview=True)
    if req.order == "custom":
        out["custom"] = custom_of(found)
    return out


def _group_text(symbol: Any, number: Any) -> str:
    """"Fm-3m (225)"; the symbol alone without a number; "this structure" without either."""
    if symbol and number:
        return "%s (%s)" % (symbol, number)
    return str(symbol) if symbol else "this structure"


def _frac(structure, k: int) -> List[float]:
    """Atom ``k``'s fractional position (rounded to 1e-4), or its Cartesian one in a cell without three axes."""
    import numpy as np
    cart = np.asarray(structure.positions[k], float)
    rows = list(structure.lattice or ())
    if len(rows) == 3 and all(r is not None for r in rows):
        try:
            cart = np.linalg.solve(np.asarray(rows, float).T, cart)
        except np.linalg.LinAlgError:
            pass
    return [round(float(x), 4) + 0.0 for x in cart]


def _orbits(found) -> List[Tuple[List[int], Optional[str]]]:
    """The structure's atoms (1-based) as sets of symmetry-equivalent atoms with the starting moments as marks (the
    rows' "linked", as the answer's ``sites`` say it) and each set's Wyckoff position in 3D; one set per atom when no
    parent cell is found."""
    n = len(found.structure.numbers)
    try:
        import numpy as np
        from mace.magnetic import cells, describe
        par = cells.parent(found.structure, found.table.marks(), found.request.symprec)
        orbit = describe.orbits(par)
        letters = par.wyckoffs if par.periodicity == 3 else ()
        points = 1
        if par.to_conventional is not None and par.periodicity == 3:
            dp = abs(float(np.linalg.det(np.asarray(par.to_conventional, float))))
            points = int(round(1.0 / dp)) if dp > 0 else 1
        groups: Dict[int, List[int]] = {}
        for a in range(n):
            groups.setdefault(orbit[par.opened[a][0]], []).append(a + 1)
        return [(atoms, "%d%s" % (sum(1 for x in orbit if x == root) * points, letters[root]) if letters else None)
                for root, atoms in groups.items()]
    except Exception:  # boundary: no parent (a refused cell) leaves every atom on its own row
        return [([a + 1], None) for a in range(n)]


def _lowered(found, atoms: List[int], moment: float) -> Tuple[Any, Any]:
    """(symbol, number) of the group that keeps + on the first and - on the second of two equivalent atoms (the
    other atoms as the request sets them): the input Custom writes for that pattern (T-1's {H})."""
    from mace.magnetic import study
    moments = dict(found.request.moments or {})
    moments.update({atoms[0]: abs(moment), atoms[1]: -abs(moment)})
    try:
        o = study.plan(found.structure, study.Request(order="custom", moments=moments,
                                                      symprec=found.request.symprec), code=found.code).orderings
    except ValueError:
        return None, None
    sym = (o[0].get("symmetry") or {}) if o else {}
    return sym.get("symbol"), sym.get("number")


def custom_of(found) -> Dict[str, Any]:
    """Custom's rows and lines (MAG-SPEC §4.4) for the pane: ``elements`` (one row per element: its atoms, its key);
    ``orbits`` (one row per set of equivalent atoms: its atoms, Wyckoff position, the key that sets it alone when
    there is one (its element or its site label), ``name`` "Ni ×4 (4a)", ``linked``, ``equivalent_in`` and, for
    more than one atom, ``split``: T-1 with the group two atoms lower to and the signs its button sets, or T-2);
    ``atoms`` (each atom's name and fractional position, for the split rows); ``symmetry`` (T-3, from the pattern's
    own group); ``flipped`` (T-21 or None); ``texts`` (the rows' actions and T-23)."""
    from mace.magnetic import form as magnetic_form, sites as sites_mod, texts
    st = found.structure
    numbers = [int(z) for z in st.numbers]
    labels = list(st.labels) if st.labels else [None] * len(numbers)
    syms = [sites_mod.symbol(z) for z in numbers]
    par = found.parent or {}
    g_text = _group_text(par.get("symbol"), par.get("number"))
    size = {}
    for row in found.table.rows:
        for a in row.atoms:
            size[a] = abs(float(row.moment))
    elements: List[Dict[str, Any]] = []
    for k, el in enumerate(syms):
        hit = next((e for e in elements if e["element"] == el), None)
        if hit is None:
            hit = {"key": el, "element": el, "atoms": []}
            elements.append(hit)
        hit["atoms"].append(k + 1)
    by_element = {e["element"]: e["atoms"] for e in elements}
    orbits = []
    for atoms, wyckoff in _orbits(found):
        el = syms[atoms[0] - 1]
        own = {labels[a - 1] for a in atoms}
        label = next(iter(own)) if len(own) == 1 else None
        key = el if atoms == by_element[el] else label if label and [a for a, x in enumerate(labels, 1)
                                                                       if x == label] == atoms else None
        n = len(atoms)
        name = "%s ×%d (%s)" % (el, n, wyckoff) if wyckoff else "%s ×%d" % (el, n)
        o = {"element": el, "atoms": atoms, "wyckoff": wyckoff, "key": key, "name": name, "linked": n > 1,
             "equivalent_in": par.get("symbol")}
        if n == 2:
            h = _group_text(*_lowered(found, atoms, size.get(atoms[0]) or 1.0))
            o["split"] = {"text": texts.T1.format(G=g_text, El=el, H=h), "button": texts.BUTTONS["T1"].format(H=h),
                          "signs": [1, -1]}
        elif n > 2:
            o["split"] = {"text": texts.T2.format(G=g_text, n=n, El=el), "button": texts.BUTTONS["T2"]}
        orbits.append(o)
    atoms_out = [{"atom": k + 1, "element": el, "name": "%s%d" % (el, k + 1), "label": labels[k],
                  "frac": _frac(st, k)} for k, el in enumerate(syms)]
    symmetry = None
    if found.orderings:
        sym = found.orderings[0].get("symmetry") or {}
        if sym.get("number") and par.get("number"):
            symmetry = (texts.T3["lowered"].format(H=sym["symbol"], H_number=sym["number"], G=par["symbol"],
                                                    G_number=par["number"]) if sym.get("lower")
                        else texts.T3["unchanged"].format(G=par["symbol"], G_number=par["number"]))
    return {"elements": elements, "orbits": orbits, "atoms": atoms_out, "symmetry": symmetry,
            "flipped": texts.T21 if texts.T21 in found.notes else None,
            "texts": {"per_site": magnetic_form.PER_SITE, "split": magnetic_form.SPLIT, "merge": magnetic_form.MERGE,
                      "T23": texts.T23, "split_undo": magnetic_form.SPLIT_UNDO}}


def route(handler, body: Dict[str, Any]):
    """POST /api/setup/magnetic: the orderings answer, or 400 with the sentence the list shows."""
    try:
        return handler._json(orderings(getattr(handler, "state", None), body))
    except (ValueError, KeyError, OSError) as exc:
        return handler._error(400, str(exc.args[0]) if exc.args else str(exc))


def stamp(form: Dict[str, Any], source: Mapping[str, Any], ans: Any = None) -> Dict[str, Any]:
    """``form`` with its ``orderings`` fields naming the document the list is made for (``request``: the posted
    ``path``, or an edited document's ``session``); the JSON still carries no route (the host maps ``source``).
    With the form's answer ``ans`` (``code_setup.resolve``): Spin polarized following Magnetic order
    (``form.spin_follows``) and, for a finished run's follow-up, its own Magnetic order rows (``form.follow_up``: the
    parent's ordering when its study lists the run's input)."""
    ref = {k: source[k] for k in ("path", "session") if source.get(k) not in (None, "")}
    for f in form.get("fields") or []:
        if f.get("type") == "orderings" and ref:
            f["request"] = dict(ref)
    if ans is None or not any(f.get("key") == "magnetic.order" for f in form.get("fields") or []):
        return form
    from mace.magnetic import form as magnetic_form
    values = source.get("values") if isinstance(source.get("values"), Mapping) else {}
    follow = getattr(ans, "follow", None)
    # a finished run's follow-up; an input opened without its run is a new calculation of its structure (§4.9)
    if follow is not None and not getattr(follow, "refusal", None) and not getattr(follow, "input", None):
        parent = dict(getattr(ans, "parent_values", None) or {})
        spin = parent.get("spin.polarized") is not False
        line = magnetic_form.parent_line(_parent_study(getattr(ans, "cif", None)), spin)
        form["fields"] = magnetic_form.follow_up(form["fields"], line, values, spin)
    magnetic_form.spin_follows(form["fields"], values, "spin.polarized")
    magnetic_form.basic_under_custom(form["fields"], values, form.get("layout"))
    magnetic_form.cell_under_custom(form["fields"], values)
    return form


def _parent_study(run: Optional[Path]) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """(study, ordering) of the run's input when a magnetic study lists it (``study.find``): the run itself or a
    file of the same stem beside it (its input); None otherwise."""
    if run is None:
        return None
    from mace.magnetic import study
    run = Path(run)
    for p in [run] + sorted(x for x in run.parent.iterdir() if x.stem == run.stem and x != run and x.is_file()):
        found = study.find(p)
        if found is not None:
            return found
    return None


def seed(out_dir: Path, stage: Path, stem: str) -> None:
    """The study file already in ``out_dir`` into ``<stage>/<stem>/``, so the command line adds to that study."""
    from mace.magnetic import study
    old = Path(out_dir) / study.STUDY_FILE
    if old.is_file() and not old.is_symlink():
        (Path(stage) / stem).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(old, Path(stage) / stem / study.STUDY_FILE)


def study_of(stage: Path) -> Optional[str]:
    """The folder name under ``stage`` that holds a study the command line wrote (its stem), else None."""
    from mace.magnetic import study
    hit = sorted(p.parent.name for p in Path(stage).glob("*/" + study.STUDY_FILE) if not p.parent.is_symlink())
    return hit[0] if hit else None


def ordered(argv) -> bool:
    """Whether a command sets a magnetic order (``--magnetic-order`` with a value other than ``not-set``)."""
    args = list(argv)
    return "--magnetic-order" in args and args.index("--magnetic-order") + 1 < len(args) \
        and args[args.index("--magnetic-order") + 1] != "not-set"


def move(st, stage: Path, out_dir: Path, stem: Optional[str], mover, study_dir: Optional[Path] = None,
         **kw) -> Tuple[List[str], List[str]]:
    """The tree the command line wrote under ``<stage>/<stem>/`` (the study file, one folder per ordering) into
    ``study_dir`` (default ``out_dir``), folder by folder through ``mover`` (``server._move_staged``: its checks,
    backups and history); then the files written at the stage's top into ``out_dir``. Returns (written,
    backups)."""
    written: List[str] = []
    backups: List[str] = []
    top = Path(stage) / stem if stem else None
    into = Path(study_dir) if study_dir is not None else Path(out_dir)
    if top is not None and top.is_dir() and not top.is_symlink():
        for sub in sorted(x for x in top.iterdir() if x.is_dir() and not x.is_symlink()):
            dest = into / sub.name
            st.check_write(dest / "x")
            if dest.is_symlink():
                raise PermissionError("%s is a symbolic link; nothing written" % st.rel_new(dest))
            dest.mkdir(parents=True, exist_ok=True)
            w, b = mover(st, sub, dest, **kw)
            written += w
            backups += b
        into.mkdir(parents=True, exist_ok=True)
        w, b = mover(st, top, into, **kw)
        written += w
        backups += b
    w, b = mover(st, Path(stage), Path(out_dir), **kw)
    return written + w, backups + b
