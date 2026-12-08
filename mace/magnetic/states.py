"""The state a finished run reached, whether it kept the order that was set, and what it counts as among the runs of
one study (MAG-SPEC §7.2, §11.4, §12.4).

``reached`` reads the moments per atom of the cell as run (CRYSTAL's last ALPHA-BETA Mulliken block, Quantum
ESPRESSO's site moments: the stored values, nothing parsed anew) and, when one was set, the intended pattern (signs
per atom of the same cell: +1 up, -1 down, 0 not a magnetic site). ``intended_from_crystal_deck`` and
``intended_from_pwi`` read that pattern from the run's own input. ``counts_as`` is the one answer to "what does this
finished run stand for" that the selection of orderings and the engine's choice both use; ``ALL_ORDERINGS_LOSE`` is
the one switch of what a run that ended ferromagnetic or nonmagnetic counts as.

Standard library at import; the input readers are imported inside the functions that need them.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from mace.phonopy_bridge.parent import MAGNETIC_SPIN_THRESHOLD

__all__ = ["ALL_ORDERINGS_LOSE", "ANTIFERRO_PER_SITE_MUB", "STATES", "reached", "intended_from_crystal_deck",
           "intended_from_pwi", "counts_as"]

#: both signs and a net moment under this many μB per magnetic site of the result: antiferromagnetic (CM-28: a net
#: per site, so the test does not loosen as the cell grows)
ANTIFERRO_PER_SITE_MUB = 0.05
#: the states a run can reach
STATES = ("nonmagnetic", "ferromagnetic", "antiferromagnetic", "ferrimagnetic")
#: what a study run that ended ferromagnetic or nonmagnetic counts as (MAG-SPEC §12.4, ruled (c) in round 242):
#: "stop" (it is a changed run, not compared), "count" (it counts as the FM or the NM state), "nm_first" (as
#: "count", and a workflow's rule "lowest" writes the nonmagnetic calculation by default: mace.magnetic.workflow)
ALL_ORDERINGS_LOSE = "nm_first"
_SWITCH = ("stop", "count", "nm_first")


def _sign(m: float, threshold: float) -> int:
    return 0 if abs(m) < threshold else (1 if m > 0 else -1)


def reached(moments: Sequence[float], intended: Optional[Sequence[int]] = None, *,
            threshold: float = MAGNETIC_SPIN_THRESHOLD, total: Optional[float] = None) -> Dict[str, Any]:
    """The state ``moments`` (μB per atom of the cell as run) reached, compared with ``intended`` (signs per atom of
    the same cell, 0 for an atom that is not a magnetic site; None: no pattern was set).

    A site is magnetic at ``abs(m) >= threshold``. No magnetic site: nonmagnetic; one sign: ferromagnetic; both
    signs and ``abs(total) / n < ANTIFERRO_PER_SITE_MUB`` (``n`` the magnetic sites of the result, ``total`` the
    stored total moment of the cell, else the sum of ``moments``): antiferromagnetic; else ferrimagnetic. A run
    with a pattern (``intended``) is named on its intended sites alone, their moments summed for the net: a ligand's
    induced moment (iodine at -0.19 μB beside ferromagnetic Cr) does not make it ferrimagnetic.

    With ``intended``, on the intended sites only (a ligand's induced moment is never compared): ``kept`` when every
    one is magnetic with its intended sign, or every one with the opposite sign (the global flip is the same
    ordering); ``changed_sites`` the atoms (numbered from 1) that flipped or lost their moment, against whichever of
    the two that leaves fewer; ``signs`` the reached sign of every atom on the intended sites (0 elsewhere);
    ``weakest`` the smallest moment among them; ``weak_sites`` the ones under half of the run's largest site moment.
    Without ``intended`` the key ``kept`` is absent, ``signs`` and ``weakest`` are None and the lists are empty."""
    m = [float(x) for x in moments]
    on = [x for x, s in zip(m, intended) if s] if intended is not None and len(intended) == len(m) and any(intended) \
        else None
    mags = [x for x in (m if on is None else on) if abs(x) >= threshold]
    net = sum(on) if on is not None else (float(total) if total is not None else sum(m))
    if not mags:
        state = "nonmagnetic"
    elif all(x > 0 for x in mags) or all(x < 0 for x in mags):
        state = "ferromagnetic"
    elif abs(net) / len(mags) < ANTIFERRO_PER_SITE_MUB:
        state = "antiferromagnetic"
    else:
        state = "ferrimagnetic"
    out: Dict[str, Any] = {"state": state, "signs": None, "changed_sites": [], "weakest": None, "weak_sites": []}
    if intended is None:
        return out
    want = [int(s) for s in intended]
    if len(want) != len(m):
        raise ValueError("the intended pattern has %d atoms and the run %d" % (len(want), len(m)))
    sites = [i for i, s in enumerate(want) if s]
    signs = [_sign(m[i], threshold) if want[i] else 0 for i in range(len(m))]
    same = [i + 1 for i in sites if signs[i] != want[i]]
    flipped = [i + 1 for i in sites if signs[i] != -want[i]]
    out["kept"] = bool(sites) and (not same or not flipped)
    out["changed_sites"] = [] if out["kept"] else (same if len(same) <= len(flipped) else flipped)
    out["signs"] = signs
    if sites:
        largest = max(abs(x) for x in m)
        out["weakest"] = min(abs(m[i]) for i in sites)
        out["weak_sites"] = [i + 1 for i in sites if abs(m[i]) < largest / 2]
    return out


def intended_from_crystal_deck(text: str, n_atoms: int) -> Optional[List[int]]:
    """The signs per atom of the generated cell that a CRYSTAL deck's ATOMSPIN record sets (its labels are the atom
    numbers of the cell CRYSTAL generates, which the output prints), 0 for an atom the record does not list; None
    without the record (``CRYSTALOptToD12.parent_atomspin``)."""
    from mace.codes.crystal.d12.CRYSTALOptToD12 import parent_atomspin
    record = parent_atomspin(text)
    if record is None:
        return None
    numbers = " ".join(line.split("#", 1)[0] for line in record[1:]).split()
    count = int(numbers[0])
    signs = [0] * int(n_atoms)
    for k in range(count):
        label, spin = int(numbers[1 + 2 * k]), int(numbers[2 + 2 * k])
        if not 1 <= label <= len(signs):
            return None
        signs[label - 1] = (spin > 0) - (spin < 0)
    return signs


def intended_from_pwi(text: str, *, set_by_study: bool = False) -> Optional[List[int]]:
    """The signs per atom of a pw.x input (ATOMIC_POSITIONS order): the sign of each atom's species'
    ``starting_magnetization``, 0 for a species without one. None when the input sets no pattern: ``nspin`` is not
    2, ``tot_magnetization`` is set, no species has a moment, or every species has the same positive value (MACE's
    default writes the same small moment on every species). ``set_by_study``: the input is a run of a magnetic study
    (``mace.magnetic.study.find`` knows it), so the same moment on every species is the ferromagnetic pattern that
    was set, not the default."""
    from mace.codes.qe import read
    lines = text.splitlines()
    namelists, _raw, start = read._parse_namelists(lines)
    cards, _notes = read._parse_cards(lines[start:])
    system = namelists.get("system", {})
    if system.get("nspin") != 2 or system.get("tot_magnetization") is not None:
        return None
    species = [ln.split()[0] for ln in (cards.get("ATOMIC_SPECIES") or {}).get("lines", ()) if ln.split()]
    values = []
    for i in range(1, len(species) + 1):
        v = system.get("starting_magnetization(%d)" % i)
        values.append(float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0)
    if not any(values) or (not set_by_study and all(v > 0 for v in values) and len(set(values)) == 1):
        return None
    sign = {name: (v > 0) - (v < 0) for name, v in zip(species, values)}
    labels = [ln.split()[0] for ln in (cards.get("ATOMIC_POSITIONS") or {}).get("lines", ()) if ln.split()]
    return [sign.get(label, 0) for label in labels]


# --- what a finished run counts as -------------------------------------------------------------------------------

def _itself(run: Mapping[str, Any]) -> bool:
    return run.get("status") == "completed" and run.get("state") is not None and run.get("kept") is True


def _same_cell(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    ia, ib = a.get("intended"), b.get("intended")
    return ia is not None and ib is not None and len(ia) == len(ib) and a.get("multiple") == b.get("multiple")


def counts_as(run: Mapping[str, Any], runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """What the finished run ``run`` stands for among ``runs`` (the runs of its study: the selection of orderings,
    the card and the engine's choice all ask this one function). Each run is a mapping with ``id`` (the ordering's
    id), ``order`` (the class that was set), ``status``, ``kept`` (True, False or None), ``state`` (the state
    reached, or None), ``intended`` (the set signs per atom, or None), ``reached`` (the reached signs per atom on the
    intended sites, or None), ``multiple`` and ``fingerprint``.

    Returns ``{"kind", "as", "label"}``, the first that applies: ``ended`` (not completed; ``label`` the status),
    ``not_stored`` (no state or no kept stored), ``itself`` (it kept its order), ``duplicate`` (it reached the
    pattern another run of the same cell set, or its flip, and that run is itself; ``as`` that run's id; else
    ``end_state`` under that run's id), then, unless ``ALL_ORDERINGS_LOSE`` is ``"stop"``, a run that ended
    ferromagnetic (nonmagnetic) counts as the ``FM`` (``NM``) run: its ``duplicate`` when that run is itself, else
    ``end_state`` as ``"FM"`` (``"NM"``); otherwise ``changed`` (an ordered pattern nobody set)."""
    if ALL_ORDERINGS_LOSE not in _SWITCH:
        raise ValueError("ALL_ORDERINGS_LOSE is one of %s, not %r" % (", ".join(_SWITCH), ALL_ORDERINGS_LOSE))
    rid = str(run.get("id"))
    status = run.get("status")
    if status != "completed":
        return {"kind": "ended", "as": None, "label": str(status)}
    state = run.get("state")
    if run.get("kept") is None or state is None:
        return {"kind": "not_stored", "as": None, "label": "%s, its results are not stored" % rid}
    if run.get("kept") is True:
        return {"kind": "itself", "as": rid, "label": rid}
    got = run.get("reached")
    if got is not None:
        flip = [-int(s) for s in got]
        for other in runs:
            if other is run or str(other.get("id")) == rid or not _same_cell(run, other):
                continue
            want = [int(s) for s in other["intended"]]
            if want == [int(s) for s in got] or want == flip:
                oid = str(other.get("id"))
                if _itself(other):
                    return {"kind": "duplicate", "as": oid, "label": "%s, same state as %s" % (rid, oid)}
                return {"kind": "end_state", "as": oid, "label": "%s, reached %s's pattern" % (rid, oid)}
    if ALL_ORDERINGS_LOSE != "stop":
        for end, oid in (("ferromagnetic", "FM"), ("nonmagnetic", "NM")):
            if state != end:
                continue
            label = "%s, ended %s" % (rid, end)
            if any(str(o.get("id")) == oid and _itself(o) for o in runs):
                return {"kind": "duplicate", "as": oid, "label": label}
            return {"kind": "end_state", "as": oid, "label": label}
    return {"kind": "changed", "as": None, "label": "%s, ended %s in a pattern that was not set" % (rid, state)}
