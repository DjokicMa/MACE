"""Magnetism of a run: the moments of the cell as run, the state they form, and for a run of a magnetic study the
order that was set, whether it was kept, and its energy against the study's ferromagnetic run (MAG-SPEC §7.1 to
§7.3).

The moments are the stored ones (CRYSTAL's last ALPHA-BETA Mulliken block, ``mulliken_alpha_minus_beta``; Quantum
ESPRESSO's ``qe_site_magnetic_moments`` with its total and absolute magnetization): nothing is parsed anew. An order
is "set" only when ``mace.magnetic.study.find`` finds the run's input (the study file one folder up lists it, or a
pointer file beside it names the ordering): the class and the id come from what ``find`` returns, the signs per atom
from the run's own input (``mace.magnetic.states``). A run that ``find`` does not know gets no "set" key, whatever
its input holds. A run without spin gets rows only as the ``NM`` entry of a study.

The codes are the ones whose backend types a magnetic cell (``magnetic_types``, CODES L5): no code is named here.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mace.properties.registry import Output, Reference, RunRef, Sibling, Skip, db_runs, derived

GROUP = "Magnetism"
#: the runs whose moments and energy are a state of the structure: single points and optimizations (the runs the
#: orderings table compares)
SCF_TYPES = ("SP", "OPT")
#: the tolerance of the symmetry without moments: the writers' (``mace.magnetic.symmetry.SYMPREC``, Å)
SYMPREC = 1e-5


def _codes() -> Tuple[str, ...]:
    """The codes whose backend types the atoms of a magnetic cell (``magnetic_types``): the codes the Magnetic order
    control writes for."""
    from mace import codes
    from mace.magnetic import code_backend
    out = []
    for name in codes.names(include_dev=False):
        try:
            backend = code_backend(name)
        except Exception:  # boundary: a code that cannot be loaded is not one of these codes
            continue
        if callable(getattr(backend, "magnetic_types", None)):
            out.append(name)
    return tuple(out)


CODES = _codes()


def input_beside(output_file: Path) -> Optional[Path]:
    """The input the run was started from: the deck or pw.x input of the output's own stem beside it."""
    for suffix in (".d12", ".pwi"):
        p = Path(output_file).with_suffix(suffix)
        if p.is_file():
            return p
    return None


_INPUT = Sibling("input", required=False, find=input_beside,
                 description="the run's input beside it (.d12 or .pwi): the pattern it starts from, and its study")


def _json(v: Any) -> Any:
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return None
    return v


def _element(s: Any) -> str:
    s = re.sub(r"[^A-Za-z]", "", str(s or ""))
    return s[:1].upper() + s[1:].lower() if s else "?"


def moments(props: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """{moments, elements, total, absolute} of the cell as run from the stored values, None for a run without
    spin. CRYSTAL: the ALPHA-BETA Mulliken block (its total, Σ|m| of its atoms); Quantum ESPRESSO: the site moments
    with the total and absolute magnetization pw.x prints."""
    block = _json(props.get("mulliken_alpha_minus_beta"))
    if isinstance(block, dict) and block.get("atoms"):
        atoms = block["atoms"]
        m = [float(a.get("mulliken_population") or 0.0) for a in atoms]
        total = block.get("total_electrons")
        return {"moments": m, "elements": [_element(a.get("element")) for a in atoms],
                "total": float(total) if total is not None else sum(m), "absolute": sum(abs(x) for x in m)}
    site = _json(props.get("qe_site_magnetic_moments"))
    if isinstance(site, list) and site:
        m = [float(x) for x in site]
        rows = props.get("atomic_positions")
        els = [_element(a.get("element")) for a in rows] if isinstance(rows, list) and len(rows) == len(m) \
            else ["?"] * len(m)
        total, absolute = props.get("qe_total_magnetization_mub"), props.get("qe_absolute_magnetization_mub")
        return {"moments": m, "elements": els, "total": float(total) if total is not None else sum(m),
                "absolute": float(absolute) if absolute is not None else sum(abs(x) for x in m)}
    return None


def study_of(ctx) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """(study, ordering) of the run (``mace.magnetic.study.find`` on its input), or None."""
    inp = ctx.sibling("input")
    if inp is None:
        return None
    from mace.magnetic import study
    return study.find(inp)


def _order_set(o: Dict[str, Any]) -> str:
    request = o.get("request") if isinstance(o.get("request"), dict) else {}
    return "custom" if request.get("order") == "custom" else str(o.get("class"))


def _intended(ctx, n_atoms: int, found) -> Optional[List[int]]:
    """The signs per atom the run's own input starts from (its ATOMSPIN record, or its species' moments; for a run
    of a study, the same moment on every species is the ferromagnetic pattern that was set)."""
    inp = ctx.sibling("input")
    if inp is None:
        return None
    from mace.magnetic import states
    try:
        text = Path(inp).read_text(errors="replace")
    except OSError:
        return None
    got = states.intended_from_crystal_deck(text, n_atoms)
    if got is None:
        got = states.intended_from_pwi(text, set_by_study=found is not None)
    return got if got is not None and len(got) == n_atoms and any(got) else None


def _group_without_moments(ctx, st: Optional[Dict[str, Any]]) -> Optional[int]:
    """The space group of the run's final cell with its moments ignored; a study run whose final cell cannot be
    read takes its study's parent group."""
    from mace import codes
    from mace.magnetic import symmetry
    number = None
    try:
        backend = codes.get(codes.code_or_default(ctx.code))
        with contextlib.redirect_stdout(io.StringIO()):
            structure = backend.final_structure(Path(ctx.output_file))
        if structure is not None:
            number = symmetry.without_moments(structure, SYMPREC).get("number")
    except Exception:  # boundary: no final cell read: the study's parent group, or none
        number = None
    if number is None and st is not None:
        number = (st.get("parent") or {}).get("space_group")
    return int(number) if number is not None else None


@derived("magnetic_order", calc_types=SCF_TYPES, codes=CODES, category="electronic", group=GROUP, version="1",
         siblings=(_INPUT,),
         outputs=(
             Output("magnetic_total_moment_mub", "μB", label="Total magnetic moment", precision=3, extensive=True,
                    description="total magnetic moment of the cell as run (CRYSTAL: the Mulliken alpha-beta total; "
                                "Quantum ESPRESSO: pw.x's total magnetization)"),
             Output("magnetic_absolute_moment_mub", "μB", label="Absolute magnetic moment", precision=3,
                    extensive=True,
                    description="absolute magnetic moment of the cell (CRYSTAL: the sum of the atoms' |Mulliken spin|; "
                                "Quantum ESPRESSO: pw.x's absolute magnetization, the integral of |m(r)|: not the "
                                "same definition)"),
             Output("magnetic_site_moments", "μB", "json", label="Site magnetic moments", blob=True,
                    description="[{atom, element, moment}] for every atom of the cell as run"),
             Output("magnetic_max_site_moment_mub", "μB", label="Largest site moment", precision=3,
                    description="largest |moment| of an atom of the cell"),
             Output("magnetic_state_reached", "category", "text", label="Magnetic state reached",
                    description="nonmagnetic, ferromagnetic, antiferromagnetic or ferrimagnetic: the state the "
                                "moments of the result form (a site is magnetic from 0.1 μB)"),
             Output("magnetic_order_intended", "category", "text", label="Magnetic order set",
                    description="the order set by Magnetic order (nonmagnetic, ferromagnetic, antiferromagnetic, "
                                "ferrimagnetic, custom); only for a run of a magnetic study"),
             Output("magnetic_ordering_id", "code", "text", label="Ordering",
                    description="the ordering's id in its study (AFM-2, NM); only for a run of a magnetic study"),
             Output("magnetic_order_kept", "boolean", "bool", label="Kept the order set",
                    description="whether every intended magnetic site kept its sign (or every one flipped); only "
                                "for a run of a magnetic study"),
             Output("magnetic_order_details", "JSON", "json", label="Magnetic order details", blob=True,
                    description="intended and reached signs per atom, changed sites, weakest moment, weak sites, "
                                "study, fingerprint, multiple and the parent input of a follow-up"),
             Output("magnetic_space_group_without_moments", "number", "int", label="Symmetry without moments",
                    description="space group of the run's cell with its moments ignored"),
             Output("magnetic_spin_lock_to_end", "boolean", "bool", label="Converged under its spin lock",
                    description="a run whose net spin was locked for its first SCF cycles: whether its SCF ended "
                                "while the lock held, so its moment never floated"),
             Output("magnetic_order_note", "category", "text", label="Magnetic order note",
                    description="for a run of a magnetic study that did not keep its order or converged under its "
                                "spin lock: what happened and what to do"),
         ),
         source="mulliken_alpha_minus_beta (CRYSTAL), qe_site_magnetic_moments with the total and absolute "
                "magnetization (Quantum ESPRESSO); the input beside the run; mace.magnetic.study.find")
def _magnetic_order(ctx):
    """The moments of the cell, the state they form, and the order set for a run of a magnetic study."""
    from mace.magnetic import states
    got = moments(ctx.properties)
    found = study_of(ctx)
    st, o = found if found is not None else (None, None)
    vals: Dict[str, Any] = {}
    intended = result = None
    if got is None:
        if found is None:
            raise Skip("the run has no spin and belongs to no magnetic study")
        if o.get("class") == "nonmagnetic":
            # a study's NM run: written without spin, so nonmagnetic as set
            vals.update(magnetic_total_moment_mub=0.0, magnetic_absolute_moment_mub=0.0,
                        magnetic_state_reached="nonmagnetic", magnetic_order_kept=True)
    else:
        intended = _intended(ctx, len(got["moments"]), found) if found is not None else None
        result = states.reached(got["moments"], intended, total=got["total"])
        vals.update(magnetic_total_moment_mub=got["total"], magnetic_absolute_moment_mub=got["absolute"],
                    magnetic_site_moments=[{"atom": i + 1, "element": el, "moment": m} for i, (el, m)
                                           in enumerate(zip(got["elements"], got["moments"]))],
                    magnetic_max_site_moment_mub=max(abs(x) for x in got["moments"]),
                    magnetic_state_reached=result["state"])
        if found is not None and "kept" in result:
            vals["magnetic_order_kept"] = bool(result["kept"])
        elif found is not None and o.get("class") == "nonmagnetic":
            vals["magnetic_order_kept"] = result["state"] == "nonmagnetic"
    if found is not None:
        vals.update(magnetic_order_intended=_order_set(o), magnetic_ordering_id=str(o.get("id")))
        details = {"study": st.get("study"), "fingerprint": o.get("fingerprint"), "multiple": o.get("multiple"),
                   "carried_from": o.get("carried_from"), "intended": intended,
                   "reached": result["signs"] if result is not None else None,
                   "changed_sites": result["changed_sites"] if result is not None else [],
                   "weakest": result["weakest"] if result is not None else None,
                   "weak_sites": result["weak_sites"] if result is not None else []}
        if o.get("reached") is not None:
            details["carried_reached"] = o.get("reached")
        vals["magnetic_order_details"] = details
        vals.update(_lock_and_note(ctx, st, o, vals, result))
    if (result is not None and result["state"] != "nonmagnetic") or found is not None:
        group = _group_without_moments(ctx, st)
        if group is not None:
            vals["magnetic_space_group_without_moments"] = group
    return vals


_LOCKED = re.compile(r"ALPHA-BETA ELECTRONS LOCKED TO\s+(-?\d+)\s+FOR\s+(-?\d+)\s+SCF CYCLES")
_ENDED = re.compile(r"SCF ENDED[^\n]*?CYCLES\s+(\d+)")


def _lock_and_note(ctx, st, o, vals, result) -> Dict[str, Any]:
    """``magnetic_spin_lock_to_end`` of a run whose output says its net spin was locked (its SCF ended within the
    lock's cycles), and ``magnetic_order_note`` when the run did not keep the order set or ended under its lock;
    the advice to give the moments only for an unlocked run of a code that holds the net spin, whose ordering has
    a net moment."""
    out: Dict[str, Any] = {}
    try:
        text = Path(ctx.output_file).read_text(errors="replace") if ctx.output_file else ""
    except OSError:
        text = ""
    lock = _LOCKED.search(text)
    ended = _ENDED.findall(text)
    if lock and ended and int(lock.group(2)) > 0:
        out["magnetic_spin_lock_to_end"] = int(ended[-1]) <= int(lock.group(2))
    from mace import codes
    from mace.magnetic import specs, texts
    if out.get("magnetic_spin_lock_to_end"):
        out["magnetic_order_note"] = texts.LOCK_TO_END.format(id=o.get("id"))
    elif vals.get("magnetic_order_kept") is False and result is not None:
        asked = _order_set(o)
        form = texts.ORDER_NOTE if result["state"] != asked else texts.ORDER_NOTE_PATTERN
        note = form.format(id=o.get("id"), state=result["state"], asked=asked)
        entry = next((e for e in (st or {}).get("orderings", []) if e.get("id") == o.get("id")), {})
        if (lock is None and codes.code_or_default(ctx.code) in (specs.field("magnetic.lock_cycles").codes or ())
                and abs(float(entry.get("net_mub") or 0.0)) > 1e-6):
            note += " " + texts.ORDER_ADVICE.format(asked=asked)
        out["magnetic_order_note"] = note
    return out


# ------------------------------------------------------------------ E - E(FM) of a study run
def _base(calc_type: Optional[str]) -> str:
    return str(calc_type or "").rstrip("0123456789")


def _db_folder(conn) -> Optional[Path]:
    try:
        for _seq, name, path in conn.execute("PRAGMA database_list"):
            if name == "main" and path:
                return Path(path).parent
    except Exception:  # boundary: a database that cannot say its file: paths stay as stored
        return None
    return None


def _same_study_fm(inp: Optional[Path], st: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if inp is None:
        return None
    from mace.magnetic import study
    hit = study.find(inp)
    if hit is None or hit[0].get("study") != st.get("study") or hit[1].get("id") != "FM":
        return None
    return hit[1]


def _fm_from_database(ctx, conn, st, o) -> List[RunRef]:
    from mace.properties import reference
    if conn is None or not ctx.material_id:
        return []
    folder = _db_folder(conn)
    best: List[Tuple[int, RunRef]] = []
    for ref in db_runs(conn, material_id=ctx.material_id, limit=500):
        if ref.calc_id == ctx.calc_id or _base(ref.calc_type) != _base(ctx.calc_type) or ref.output_file is None:
            continue
        out = Path(ref.output_file)
        if not out.is_absolute() and folder is not None:
            out = folder / out
        fm = _same_study_fm(input_beside(out), st) if reference.may_read(out) else None
        if fm is None:
            continue
        ref.output_file = out
        # a follow-up is compared with the FM follow-up, a first run with the FM first run
        best.append(((fm.get("carried_from") is None) != (o.get("carried_from") is None), ref))
    best.sort(key=lambda b: b[0])
    return [best[0][1]] if best else []


def _fm_from_study_tree(ctx, st, o) -> List[RunRef]:
    """The study's FM run in the study's own tree (an input one folder beside the run's that ``find`` names FM of
    the same study), finished, of the same code and calculation type: a folder build that reaches the FM run after
    this one."""
    from mace import codes
    inp = ctx.sibling("input")
    if inp is None or o.get("carried_from") is not None:
        return []
    own = codes.code_or_default(ctx.code)
    for folder in sorted(p for p in Path(inp).parent.parent.iterdir() if p.is_dir()):
        for fm_inp in sorted(folder.iterdir()):
            if fm_inp.suffix not in (".d12", ".pwi") or _same_study_fm(fm_inp, st) is None:
                continue
            backend = codes.for_input(fm_inp)
            if backend is None or backend.name != own:
                continue
            out = Path(backend.output_for(fm_inp))
            if not out.is_file() or backend.classify(out)[0] != "completed":
                continue
            kind = backend.calc_kind_of_input(fm_inp, fm_inp.read_text(errors="replace"))
            if _base(kind) != _base(ctx.calc_type):
                continue
            with contextlib.redirect_stdout(io.StringIO()):
                props = {k: v for k, v in backend.extract(out, "", "").items() if not str(k).startswith("_")}
            return [RunRef(output_file=out, properties=props, calc_type=kind, via="the study's folder")]
    return []


def _find_fm(ctx, conn) -> List[RunRef]:
    found = study_of(ctx)
    if found is None:
        raise Skip("the run belongs to no magnetic study")
    st, o = found
    if o.get("id") == "FM":
        return []
    refs = _fm_from_database(ctx, conn, st, o) or _fm_from_study_tree(ctx, st, o)
    if not refs:
        raise Skip("no finished ferromagnetic run (FM) of this study with the calculation type %s"
                   % (_base(ctx.calc_type) or "of this run"))
    return refs


def _energy(props: Dict[str, Any]) -> Optional[float]:
    from mace.properties import rows
    keys = next(k for family, k, *_ in rows.KEY_RESULTS if family == "energy")
    for k in keys:
        if props.get(k) is not None:
            return float(props[k])
    return None


@derived("magnetic_energy_vs_fm", calc_types=SCF_TYPES, codes=CODES, category="electronic", group=GROUP, version="1",
         siblings=(_INPUT,),
         references=(Reference("ferromagnetic", required=False, find=_find_fm,
                               description="the finished FM run of the same study, code and calculation type"),),
         outputs=(Output("magnetic_energy_vs_fm_mev", "meV", label="E − E(ferromagnetic)", precision=2,
                         category="energy",       # an energy of the system: shown to fixed decimals, as formation_energy
                         description="E/Z − E(FM)/Z(FM) in meV per formula unit: the energy of a run of a magnetic "
                                     "study against the study's ferromagnetic run of the same code and calculation "
                                     "type (the corrected total energy when there is one)"),),
         source="total_energy_corrected_ev (else total_energy_ev) of the run and of its study's FM run, per formula "
                "unit; mace.properties.reference.check")
def _magnetic_energy_vs_fm(ctx):
    """The energy per formula unit against the study's ferromagnetic run."""
    from mace.properties import reference, units
    found = study_of(ctx)
    if found is None:
        raise Skip("the run belongs to no magnetic study")
    own_e = _energy(ctx.properties)
    z = units.counts(ctx.properties).get("formula_units")
    if own_e is None or not z:
        raise Skip("the run has no energy per formula unit")
    if found[1].get("id") == "FM":
        return {"magnetic_energy_vs_fm_mev": 0.0}
    ref = ctx.reference("ferromagnetic")
    if ref is None:
        raise Skip("no finished ferromagnetic run (FM) of this study")
    refuse, _warn = reference.check(reference.Part.of_run(ctx), reference.Part.of_ref(ref, "ferromagnetic", ctx.db))
    if refuse:
        raise Skip("; ".join(refuse))
    fm_e = _energy(ref.properties)
    own, fm = units.counts(ctx.properties), units.counts(ref.properties)
    fm_z = fm.get("formula_units")
    if fm_e is None or not fm_z:
        raise Skip("the ferromagnetic run has no energy per formula unit")
    if own.get("formula") and fm.get("formula") and own["formula"] != fm["formula"]:
        raise Skip("the ferromagnetic run is %s and this run %s" % (fm["formula"], own["formula"]))
    return {"magnetic_energy_vs_fm_mev": (own_e / z - fm_e / fm_z) * 1000.0}
