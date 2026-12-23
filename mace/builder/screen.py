"""The screening funnel's core (BUILDER §9 BK67-BK73, §15.10; storage §7 option R): ``dedupe``,
``dedupe_matcher``, ``mlip``, ``rank`` and ``on_finish``.

Every kind reads its input, an enumeration job folder (``job.json`` and ``index.jsonl``, §8.1) or the index of a
previous screen run, and writes a screen run folder ``<job out>/screen-<hash>/`` (``hash`` =
``short_hash`` of the run's recipe: the kind, its values and the input index's sha256; 8 characters):

* ``screen.json``: ``{"schema", "kind", "input", "params", "counts", "method"?}`` (the method of an MLIP run: model,
  label, tier, training reference, descriptor, fingerprint, device, the preopt provenance of its first result);
* ``index.jsonl``: one line per input candidate, in input order, ``canonical_json`` + newline: the job's index fields
  (``i``, ``token``, ``file`` relative to the job folder, ``formula``, ``n_atoms``, ``periodicity``,
  ``fingerprint``), every field an earlier screen gave it, and this run's verdict (``status``, ``survived``):
  ``kept``/``duplicate`` (with ``duplicate_of``, the job index ``i`` of the candidate it repeats, and
  ``screen_deduped_as``), ``screened``/``failed`` (``mlip_energy_per_atom`` eV/atom, ``mlip_volume_change`` %,
  ``mlip_max_force`` eV/Å, ``mlip_rank``, ``method_fingerprint``, ``steps``, ``converged``, ``relaxed``, or
  ``reason``), ``ranked``/``cut`` (``mlip_rank`` by the chosen key);
* ``relaxed/<token>.<ext>``: an OPT run's MLIP geometry of each screened candidate.

The next kind takes the lines with ``survived`` true. Nothing in an index depends on the clock, so a run repeated on
the same input gives an equal index (BK59, BK61).

Dedupe (BK67): ``screen.dedupe`` compares a candidate with the kept ones in input order; it repeats one when the
reduced formula, spglib's space group number and the multiset of (element, Wyckoff letter) are equal and the
volume per atom (a slab's area, a chain's length per atom) differs by at most ``dedupe.volume_tol`` (a
fraction). A molecule has no space group: two molecules repeat when the formula is equal and their sorted
interatomic distances of each element pair differ by at most ``dedupe.symprec`` Å (rigid motions keep them).
``screen.dedupe_matcher`` asks pymatgen's ``StructureMatcher`` (its own kind, chosen by the user, BK105).

The MLIP pre-screen (BK68-BK71, BK73): one model per run (``screen.model``; empty = the pre-optimization default,
resolved and recorded), each candidate through ``mace.preopt.core.preoptimize(method="mlip:<id>",
fallback=False)`` (a ``NoResult`` is a failed candidate), one worker of the model for the whole run, on
``deps.gpu_device()`` ("none" runs on the CPU). ``screen.step="SP"`` has no ``preoptimize`` mode
(``steps=0`` falls back to the tier's step count): the energy and forces of the input geometry come from the same
calculator. Energies are per atom and named with the model, its tier and its training reference; an MLIP energy is
never compared with a DFT energy. An academic model runs only acknowledged; its runs carry ``("license_tag",
"(academic license)")`` and ``("acknowledged", "<model id> <UTC>")``.

``on_finish`` (BK58, option R, X1b-22) saves each screened survivor through ``store.save`` (its job candidate's
record, the run's license pairs added) and writes, in one ``transaction()``, one ``calculations`` row per survivor
(``code="mlip"``, ``calc_type`` = the step, ``work_dir`` = the run folder, ``output_file`` = its index,
``settings_json`` ``{"screen_run", "rank", "tier", "reference", "screen_token"}``, an academic model's
``license_tag`` and ``acknowledged`` too, ``method_json``, ``method_fingerprint``) and its screening properties; a
survivor that already has this run's row gets no second one, and Save survivors: No (``screen.save``) saves nothing.

Guarded (BK3): standard library, ``mace.core`` and guarded ``mace.builder`` modules at module level; ase,
spglib, pymatgen, numpy, ``mace.preopt``, ``mace.database`` and ``mace.builder.store`` only inside functions.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from mace.core.identity import canonical_json, short_hash
from mace.core.refusal import Refusal, RefusedError

from . import deps
from .base import NOCTX, Built

__all__ = ["SCREEN_KEYS", "MIXED_METHODS", "NOT_A_JOB", "JOB_RUNNING", "NOTHING_TO_RANK", "NO_ENERGIES",
           "UNKNOWN_MODEL", "SCREEN_SCHEMA", "SCREEN_FILE", "RELAXED", "run_folder", "read_input", "dedupe",
           "dedupe_matcher", "mlip", "rank", "on_finish", "method_of"]

#: BK57: the screening keys every survivor stores (their units and labels are the property key registry's)
SCREEN_KEYS = ("mlip_energy_per_atom", "mlip_rank", "mlip_volume_change", "mlip_max_force", "screen_deduped_as")

# The texts: BK68 verbatim; R-scr-1, R-scr-2 and R-scr-4 (§15.10)
MIXED_METHODS = "energies from different methods are never compared: rank one method at a time"
NOT_A_JOB = "{path} is not an enumeration job or a screen index"
JOB_RUNNING = "The job in {path} is still running; wait for it or cancel it first"
NOTHING_TO_RANK = "No candidate survived the screen; nothing to rank"
#: a screen index with no MLIP energies (a dedupe run): rank an MLIP pre-screen (provisional)
NO_ENERGIES = "{path} holds no MLIP pre-screen energies; run the MLIP pre-screen on it first"
#: a model id the registry does not know (provisional)
UNKNOWN_MODEL = "{model} is not a model of this MACE"
#: ``screen.rank`` given an enumeration job (provisional)
RANK_NEEDS_SCREEN = "{path} is an enumeration job; rank takes the index.jsonl of an MLIP pre-screen run on it"
#: ``on_finish`` with Save survivors: No (provisional)
NOT_SAVED = "Not saved (Save survivors: No); the survivors are in {index}"

SCREEN_SCHEMA = "mace.builder.screen/1"
SCREEN_FILE = "screen.json"
INDEX_FILE = "index.jsonl"
RELAXED = "relaxed"
SAVED = "saved"

#: the dedupe kinds' names for ``screen_deduped_as``
DEDUPED_AS = {"screen.dedupe": "spglib", "screen.dedupe_matcher": "pymatgen StructureMatcher"}


def _refused(text: str, *, axis: str = "", category: str = "input") -> RefusedError:
    return RefusedError([Refusal(text, axis=axis, category=category)])


# --- input and output -----------------------------------------------------------------------------------

def _path_of(value: Any) -> Path:
    return Path(value["path"] if isinstance(value, Mapping) else value)


def read_input(value: Any) -> Tuple[Path, List[Dict[str, Any]], Dict[str, Any]]:
    """``(job folder, the surviving candidates' lines, what the input is)`` of a ``.job``/``.screen`` value:
    a job's ``job.json`` (or its folder), or a screen run's ``index.jsonl`` (or its folder). The input dict:
    ``{"path", "sha256", "screen"}`` (``screen``: the run's ``screen.json``, or None for a job). R-scr-1 for
    anything else, R-scr-2 for a job still running."""
    from . import jobs
    path = _path_of(value)
    folder = path if path.is_dir() else path.parent
    name = None if path.is_dir() else path.name
    if (name in (None, jobs.JOB_FILE)) and (folder / jobs.JOB_FILE).is_file():
        try:
            job = json.loads((folder / jobs.JOB_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise _refused(NOT_A_JOB.format(path=path), axis="job") from None
        if not isinstance(job, dict) or job.get("schema") != jobs.JOB_SCHEMA:
            raise _refused(NOT_A_JOB.format(path=path), axis="job")
        if job.get("status") == "running":
            raise _refused(JOB_RUNNING.format(path=folder), axis="job")
        index = folder / jobs.INDEX_FILE
        lines = [dict(x, survived=True) for x in jobs._index_lines(folder)]
        return folder, lines, {"path": str(index), "sha256": _sha(index), "screen": None}
    if name in (None, INDEX_FILE) and (folder / SCREEN_FILE).is_file() and (folder / INDEX_FILE).is_file():
        try:
            run = json.loads((folder / SCREEN_FILE).read_text(encoding="utf-8"))
            lines = [json.loads(x) for x in (folder / INDEX_FILE).read_text(encoding="utf-8").splitlines() if x]
        except (OSError, ValueError):
            raise _refused(NOT_A_JOB.format(path=path), axis="job") from None
        job_out = folder.parent
        if run.get("schema") != SCREEN_SCHEMA or not (job_out / jobs.JOB_FILE).is_file():
            raise _refused(NOT_A_JOB.format(path=path), axis="job")
        index = folder / INDEX_FILE
        return job_out, [x for x in lines if x.get("survived")], {"path": str(index), "sha256": _sha(index),
                                                                  "screen": run}
    raise _refused(NOT_A_JOB.format(path=path), axis="job")


def _sha(path: Path) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return ""


def run_folder(job_out: Path, kind_id: str, params: Mapping[str, Any], input_sha256: str) -> Path:
    """``<job out>/screen-<short_hash(recipe, 8)>/``: the recipe is the kind, its values (without the input file)
    and the input index's sha256."""
    recipe = canonical_json({"kind": kind_id, "params": dict(params), "input": input_sha256})
    return Path(job_out) / f"screen-{short_hash(recipe, 8)}"


def _write_json(path: Path, obj: Mapping[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_run(folder: Path, kind_id: str, inp: Mapping[str, Any], params: Mapping[str, Any],
               lines: Sequence[Mapping[str, Any]], extra: Optional[Mapping[str, Any]] = None) -> Dict[str, int]:
    folder.mkdir(parents=True, exist_ok=True)
    data = "".join(canonical_json(dict(x)) + "\n" for x in lines).encode("utf-8")
    tmp = folder / f".{INDEX_FILE}.tmp"
    tmp.write_bytes(data)
    os.replace(tmp, folder / INDEX_FILE)
    counts: Dict[str, int] = {"input": len(lines), "survived": sum(1 for x in lines if x.get("survived"))}
    for x in lines:
        counts[x["status"]] = counts.get(x["status"], 0) + 1
    rel = os.path.relpath(inp["path"], folder)
    _write_json(folder / SCREEN_FILE, {"schema": SCREEN_SCHEMA, "kind": kind_id, "input": rel,
                                       "input_sha256": inp["sha256"], "params": dict(params), "counts": counts,
                                       **dict(extra or {})})
    return counts


def _params(values: Mapping[str, Any], job_key: str) -> Dict[str, Any]:
    return {k: v for k, v in values.items() if k != job_key}


def _report(kind_id: str, folder: Path, job_out: Path, counts: Mapping[str, int], **more: Any) -> Dict[str, Any]:
    return {"kind": kind_id, "run": str(folder), "index": str(folder / INDEX_FILE), "job": str(job_out),
            "counts": dict(counts), **more}


def _read_atoms(job_out: Path, line: Mapping[str, Any]):
    import ase.io
    atoms = ase.io.read(str(Path(job_out) / str(line["file"])))
    if int(line.get("periodicity", 3)) == 3:
        atoms.pbc = True
    return atoms


def _progress(ctx: Any, k: int, n: int, what: str) -> None:
    ctx.check()
    ctx.progress(k / max(n, 1), f"{k:,} of {n:,} candidates {what}")


def screened_line(counts: Mapping[str, Any]) -> str:
    """The count of a finished MLIP pre-screen (U-063), one sentence for the task's last line, the summary and the
    Screen panel (builder_screen.js says it from the run's counts): "4 candidates screened", ", 1 failed" when any."""
    n, failed = int(counts.get("screened", 0)), int(counts.get("failed", 0))
    return f"{n:,} candidate{'' if n == 1 else 's'} screened" + (f", {failed:,} failed" if failed else "")


# --- dedupe (BK67) -----------------------------------------------------------------------------------------

def _formula(atoms) -> str:
    from mace.gui.structures import reduced_formula
    return reduced_formula([int(z) for z in atoms.numbers])[0]


def _spglib_key(atoms, symprec: float) -> Optional[Tuple[Any, ...]]:
    """(space group number, sorted (Z, Wyckoff letter) pairs), or None when spglib finds no group."""
    import spglib
    from mace.utils.spg import check_cell
    try:
        check_cell(atoms.cell.array, atoms.positions)
        ds = spglib.get_symmetry_dataset((atoms.cell.array, atoms.get_scaled_positions(wrap=True),
                                          [int(z) for z in atoms.numbers]), symprec=symprec)
    except Exception:  # boundary: spglib's C extension; a cell it cannot read has no group, as a None answer
        return None
    if ds is None:
        return None
    get = (lambda k: ds[k]) if isinstance(ds, dict) else (lambda k: getattr(ds, k))
    return int(get("number")), tuple(sorted(zip((int(z) for z in atoms.numbers), (str(w) for w in get("wyckoffs")))))


def _per_atom(atoms) -> Optional[float]:
    from mace.preopt import lowdim
    m = lowdim.measure(atoms)
    return None if m is None or not len(atoms) else m / len(atoms)


def _distances(atoms) -> Dict[Tuple[int, int], List[float]]:
    import numpy as np
    pos, z = np.asarray(atoms.positions, float), [int(x) for x in atoms.numbers]
    out: Dict[Tuple[int, int], List[float]] = {}
    for a in range(len(z)):
        for b in range(a + 1, len(z)):
            key = (min(z[a], z[b]), max(z[a], z[b]))
            out.setdefault(key, []).append(float(np.linalg.norm(pos[a] - pos[b])))
    return {k: sorted(v) for k, v in out.items()}


def _same_molecule(a: Mapping[Tuple[int, int], List[float]], b: Mapping[Tuple[int, int], List[float]],
                   tol: float) -> bool:
    if set(a) != set(b):
        return False
    return all(len(a[k]) == len(b[k]) and all(abs(x - y) <= tol for x, y in zip(a[k], b[k])) for k in a)


def _dedupe_lines(kind_id: str, job_out: Path, lines: List[Dict[str, Any]], same, ctx: Any) -> List[Dict[str, Any]]:
    """Each line's verdict against the kept ones before it (input order): ``same(a, b)`` on the prepared items."""
    kept: List[Tuple[Dict[str, Any], Any]] = []
    out = []
    n = len(lines)
    for k, line in enumerate(lines):
        _progress(ctx, k, n, "compared")
        item = same.prepare(_read_atoms(job_out, line), line)
        dup = next((x for x, other in kept if same(item, other)), None)
        new = dict(line, screen_deduped_as=DEDUPED_AS[kind_id])
        if dup is None:
            kept.append((line, item))
            new.update(status="kept", survived=True, duplicate_of=None)
        else:
            new.update(status="duplicate", survived=False, duplicate_of=dup["i"])
        out.append(new)
    return out


class _Spglib:
    def __init__(self, symprec: float, volume_tol: float):
        self.symprec, self.volume_tol = float(symprec), float(volume_tol)

    def prepare(self, atoms, line):
        formula = _formula(atoms)
        if int(line.get("periodicity", 3)) == 0:
            return ("0D", formula, _distances(atoms))
        return ("P", formula, _spglib_key(atoms, self.symprec), _per_atom(atoms))

    def __call__(self, a, b) -> bool:
        if a[0] != b[0] or a[1] != b[1]:
            return False
        if a[0] == "0D":
            return _same_molecule(a[2], b[2], self.symprec)
        if a[2] is None or b[2] is None or a[2] != b[2]:
            return False
        va, vb = a[3], b[3]
        if va is None or vb is None:
            return va is vb
        return abs(va - vb) <= self.volume_tol * max(abs(va), abs(vb))


class _Matcher:
    def __init__(self, ltol: float, stol: float, angle_tol: float, title: str):
        with deps.require("pymatgen", title):
            from pymatgen.analysis.structure_matcher import StructureMatcher
            from pymatgen.io.ase import AseAtomsAdaptor
        self.matcher = StructureMatcher(ltol=float(ltol), stol=float(stol), angle_tol=float(angle_tol))
        self.adaptor = AseAtomsAdaptor

    def prepare(self, atoms, line):
        a = atoms.copy()
        a.pbc = True                         # a slab, chain or molecule in its file's box: the box is its lattice
        return self.adaptor.get_structure(a)

    def __call__(self, a, b) -> bool:
        return a.composition.reduced_formula == b.composition.reduced_formula and bool(self.matcher.fit(a, b))


def _run_dedupe(kind_id: str, job_key: str, values: Mapping[str, Any], same, ctx: Any) -> Built:
    ctx = NOCTX if ctx is None else ctx
    job_out, lines, inp = read_input(values[job_key])
    params = _params(values, job_key)
    folder = run_folder(job_out, kind_id, params, inp["sha256"])
    out = _dedupe_lines(kind_id, job_out, lines, same, ctx)
    counts = _write_run(folder, kind_id, inp, params, out)
    n_dup = counts.get("duplicate", 0)
    summary = (f"{len(out):,} candidates: {counts.get('kept', 0):,} kept, {n_dup:,} duplicate"
               f"{'' if n_dup == 1 else 's'} ({DEDUPED_AS[kind_id]})")
    return Built(structure=None, summary=summary, report=_report(kind_id, folder, job_out, counts,
                                                                 deduped_as=DEDUPED_AS[kind_id]))


def dedupe(source: Any, values: Mapping[str, Any], *, ctx: Any = None, seed: Any = None) -> Built:
    """``screen.dedupe``: spglib's verdicts (BK67; module doc)."""
    with deps.require("spglib", "Remove duplicates (spglib)"):
        import spglib  # noqa: F401
    return _run_dedupe("screen.dedupe", "dedupe.job", values,
                       _Spglib(values.get("dedupe.symprec", 0.001), values.get("dedupe.volume_tol", 0.01)), ctx)


def dedupe_matcher(source: Any, values: Mapping[str, Any], *, ctx: Any = None, seed: Any = None) -> Built:
    """``screen.dedupe_matcher``: pymatgen's ``StructureMatcher`` with ``matcher.ltol``, ``stol``, ``angle_tol``."""
    same = _Matcher(values.get("matcher.ltol", 0.2), values.get("matcher.stol", 0.3),
                    values.get("matcher.angle_tol", 5.0), "Remove duplicates (pymatgen StructureMatcher)")
    return _run_dedupe("screen.dedupe_matcher", "matcher.job", values, same, ctx)


# --- the MLIP pre-screen (BK68-BK71, BK73) ---------------------------------------------------------------

def method_of(model: Mapping[str, Any]) -> Dict[str, Any]:
    """The method record of a model (BK69): ``{"model", "label", "tier", "reference", "rung", "descriptor",
    "fingerprint"}``. The descriptor is ``mace.methods``' (the registry's training data as its reference); the
    tier is ``core.methods.tier`` capped at the reference's (``mace.methods.tiers``)."""
    from mace.core.methods import MethodDescriptor
    from mace.preopt import registry
    try:
        from mace import methods
        desc = methods.descriptor(model["id"])
    except registry.RegistryError:           # the methods table cannot read the model registry
        desc = None
    if desc is None:
        desc = MethodDescriptor("mlip", model["id"], reference=tuple(model.get("training_data") or ()),
                                source="mlip_registry.json")
    from mace.methods import tiers
    rung = tiers.REFERENCE_RUNG.get(model["id"])
    data = [str(t).split(" (")[0] for t in (model.get("training_data") or ())]
    ref = ", ".join(data)
    label = registry.tag(model) + (f" ({rung}; {ref})" if rung and ref else f" ({rung or ref})" if rung or ref else "")
    return {"model": model["id"], "label": label, "tier": int(tiers.tier_of(desc)), "rung": rung,
            "reference": "; ".join(str(t) for t in (model.get("training_data") or ())),
            "descriptor": desc.to_dict(), "fingerprint": desc.fingerprint()}


def _device() -> Tuple[str, str]:
    """BK73: (the setting, the device preopt takes): ``deps.gpu_device()``; "none" is the CPU."""
    dev = deps.gpu_device()
    return dev, "cpu" if dev == "none" else f"cuda:{dev}"


def _probe_atoms(numbers: Sequence[int]):
    """One 3D cell holding every element of the run: the worker is started for all of them at once."""
    from ase import Atoms
    zs = sorted(set(int(z) for z in numbers))
    return Atoms(numbers=zs, positions=[(3.0 * k, 0.0, 0.0) for k in range(len(zs))],
                 cell=[3.0 * len(zs) + 10.0, 10.0, 10.0], pbc=True)


class _Shared:
    """One calculator of the run's tier for every candidate: ``resolve`` hands ``preoptimize`` the tier with a
    factory that gives this calculator (boxed for a slab, chain or molecule, as the tier's own factory does), and
    ``clean``'s close after each candidate is held back until the run ends."""

    def __init__(self, model: Mapping[str, Any], method: str, device: str, numbers: Sequence[int], canceled,
                 route: str = "cli"):
        from mace.preopt import core
        self.model, self.method, self.device, self.canceled, self.route = model, method, device, canceled, route
        self.tier = core.resolve_tier(method, device=device, canceled=canceled)
        self.calc = None
        self.closer = None
        if self.tier.ready and self.tier.factory is not None:
            self.calc = self.tier.factory(_probe_atoms(numbers))
            self.closer = getattr(self.calc, "close", None)
            if callable(self.closer):
                self.calc.close = lambda: None

    def wrap(self, atoms):
        from mace.preopt import lowdim
        if lowdim.molecule_as_is(self.model, atoms) or not lowdim.is_low_dim(atoms):
            return self.calc
        return lowdim.Boxed(self.calc)

    def resolve(self, m, **_):
        import dataclasses
        if self.calc is None:
            return self.tier
        return dataclasses.replace(self.tier, factory=lambda atoms, **__: self.wrap(atoms))

    def close(self) -> None:
        if callable(self.closer):
            self.closer()
        self.closer = None


def _route(ctx: Any) -> str:
    """The surface that runs the screen, as ``preoptimize``'s ``route`` names it (its size limits and texts): the
    GUI's task ctx, MCP's tool context, else the CLI (its ``CliCtx``, a test's or a rebuild's)."""
    where = type(ctx).__module__
    return "gui" if where.startswith("mace.gui") else "mcp" if where.startswith("mace.mcp_server") else "cli"


def _max_force(forces) -> float:
    import numpy as np
    f = np.asarray(forces, float)
    return float(np.sqrt((f ** 2).sum(axis=1)).max()) if len(f) else 0.0


def _relaxed_file(folder: Path, token: str, atoms, pbc) -> str:
    from mace.core.structure import Structure
    from .store import _structure_bytes
    s = Structure.from_ase(atoms, pbc=tuple(bool(x) for x in pbc))
    data, ext, _ = _structure_bytes(s)
    (folder / RELAXED).mkdir(parents=True, exist_ok=True)
    path = folder / RELAXED / f"{token}{ext}"
    path.write_bytes(data)
    return f"{folder.name}/{RELAXED}/{path.name}"


def _screen_one(shared: _Shared, atoms, line: Mapping[str, Any], values: Mapping[str, Any], folder: Path
                ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """(this run's fields of the line, the preopt provenance of an OPT result)."""
    from mace.preopt import core
    n = len(atoms)
    step = values.get("screen.step", "OPT")
    if step == "SP":
        a = atoms.copy()
        a.calc = shared.wrap(a)
        try:
            e = float(a.get_potential_energy())
            f = a.get_forces()
        except Exception as exc:  # boundary: the model's calculator (any backend); its error is the candidate's reason
            return {"status": "failed", "survived": False, "reason": _first_line(exc)}, None
        return {"status": "screened", "survived": True, "mlip_energy_per_atom": e / n, "mlip_volume_change": None,
                "mlip_max_force": _max_force(f), "steps": 0, "converged": None, "relaxed": None}, None
    try:
        r = core.preoptimize(atoms, method=shared.method, fallback=False, keep_symmetry=True,
                             relax_cell=bool(values.get("screen.relax_cell", False)), fmax=values.get("screen.fmax"),
                             steps=values.get("screen.steps"), device=shared.device, canceled=shared.canceled,
                             resolve=shared.resolve, route=shared.route)
    except core.NoResult as exc:
        return {"status": "failed", "survived": False, "reason": _first_line(exc)}, None
    except core.proc.Canceled:
        raise
    except Exception as exc:  # boundary: the pre-optimization's tools; a candidate it cannot take fails alone
        return {"status": "failed", "survived": False, "reason": _first_line(exc)}, None
    a = r.atoms.copy()
    a.calc = shared.wrap(a)
    f = a.get_forces()
    dv = next((x.get("dV_pct") for x in reversed(r.attempts) if x.get("method") == shared.method), None)
    rel = _relaxed_file(folder, str(line["token"]), r.atoms, atoms.pbc)
    return {"status": "screened", "survived": True,
            "mlip_energy_per_atom": float(r.report["energy_after"]) / n,
            "mlip_volume_change": None if dv is None else float(dv), "mlip_max_force": _max_force(f),
            "steps": r.report.get("steps"), "converged": r.report.get("converged"), "relaxed": rel}, \
        core.provenance(r)


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


def _ranked(lines: List[Dict[str, Any]], key: str) -> Dict[int, int]:
    """``{position in lines: rank from 1}`` of the surviving lines, lowest ``key`` first (the volume change by its
    size), ties in input order."""
    alive = [(k, x) for k, x in enumerate(lines) if x.get("survived") and x.get(key) is not None]
    alive.sort(key=lambda kx: (abs(kx[1][key]) if key == "mlip_volume_change" else kx[1][key], kx[0]))
    return {k: r for r, (k, _) in enumerate(alive, 1)}


def mlip(source: Any, values: Mapping[str, Any], *, ctx: Any = None, seed: Any = None) -> Built:
    """``screen.mlip`` (module doc)."""
    from mace.preopt import detect, registry
    ctx = NOCTX if ctx is None else ctx
    mid = values.get("screen.model") or registry.default_id("preopt")
    model = registry.get(mid)
    if model is None:
        raise _refused(UNKNOWN_MODEL.format(model=mid), axis="screen.model")
    pairs: List[Tuple[str, str]] = []
    if registry.is_academic(model):
        ack = detect.academic_ack(model)
        if ack is None:                       # validation refuses it first (model_choices); never run without it
            st = detect.mlip_status(model)
            raise _refused(st.get("reason") or "acknowledge its license first", axis="screen.model",
                           category="license")
        pairs = [("license_tag", "(academic license)"), ("acknowledged", f"{mid} {ack['acknowledged_utc']}")]
    job_out, lines, inp = read_input(values["screen.job"])
    params = dict(_params(values, "screen.job"), **{"screen.model": mid})
    folder = run_folder(job_out, "screen.mlip", params, inp["sha256"])
    folder.mkdir(parents=True, exist_ok=True)
    method = method_of(model)
    setting, device = _device()
    canceled = lambda: bool(getattr(ctx, "canceled", False))   # noqa: E731
    atoms_of = [_read_atoms(job_out, x) for x in lines]
    numbers = [int(z) for a in atoms_of for z in a.numbers]
    shared = _Shared(model, f"mlip:{mid}", device, numbers or [1], canceled, route=_route(ctx))
    if not shared.tier.ready:
        raise _refused(f"{method['label']}: {shared.tier.reason}", axis="screen.model", category="build")
    out: List[Dict[str, Any]] = []
    first: Optional[Dict[str, Any]] = None
    n = len(lines)
    try:
        for k, (line, atoms) in enumerate(zip(lines, atoms_of)):
            _progress(ctx, k, n, "screened")
            fields, prov = _screen_one(shared, atoms, line, values, folder)
            if first is None and prov is not None:
                first = prov
            new = dict(line)
            for key in ("reason", "duplicate_of", "relaxed", "steps", "converged", "mlip_rank"):
                new.pop(key, None)
            new.update(fields)
            if fields.get("survived"):
                new["method_fingerprint"] = method["fingerprint"]
            out.append(new)
    finally:
        shared.close()
    for k, r in _ranked(out, "mlip_energy_per_atom").items():
        out[k]["mlip_rank"] = r
    info = {k: v for k, v in (shared.tier.info or {}).items() if k in ("versions", "device_text", "weights_sha256")}
    extra = {"method": dict(method, device=device, device_setting=setting, step=values.get("screen.step", "OPT"),
                            info=info, license=dict(pairs)),
             "provenance": first}
    counts = _write_run(folder, "screen.mlip", inp, params, out, extra)
    ctx.progress(1.0, screened_line(counts))       # the task's last line: the summary's count, not "3 of 4"
    best = sorted((x for x in out if x.get("survived")), key=lambda x: x["mlip_rank"])[:20]
    top = [{"rank": x["mlip_rank"], "token": x["token"], "formula": x.get("formula"),
            "mlip_energy_per_atom": x["mlip_energy_per_atom"]} for x in best]
    summary = f"{screened_line(counts)}; {method['label']}, tier {method['tier']}, on {device}"
    return Built(structure=None, summary=summary, resolved={"screen.model": mid},
                 record_fields={"provenance": pairs},
                 report=_report("screen.mlip", folder, job_out, counts, method=extra["method"], top=top,
                                units={"mlip_energy_per_atom": "eV/atom"}))


# --- rank (BK68) --------------------------------------------------------------------------------------

def rank(source: Any, values: Mapping[str, Any], *, ctx: Any = None, seed: Any = None) -> Built:
    """``screen.rank``: the surviving lines of one screen run's index, ranked by ``rank.by`` (lowest first), the
    best ``rank.top_k`` survive. Lines of more than one method (``method_fingerprint``) are refused (BK68)."""
    ctx = NOCTX if ctx is None else ctx
    job_out, lines, inp = read_input(values["rank.screen"])
    if inp["screen"] is None:
        raise _refused(RANK_NEEDS_SCREEN.format(path=_path_of(values["rank.screen"])), axis="rank.screen")
    if not lines:
        raise _refused(NOTHING_TO_RANK, axis="rank.screen")
    methods = {x.get("method_fingerprint") for x in lines}
    if methods == {None}:
        raise _refused(NO_ENERGIES.format(path=_path_of(values["rank.screen"])), axis="rank.screen")
    if len(methods) != 1 or None in methods:
        raise _refused(MIXED_METHODS, axis="rank.screen")
    key = values.get("rank.by", "mlip_energy_per_atom")
    top_k = int(values.get("rank.top_k", 10))
    params = _params(values, "rank.screen")
    folder = run_folder(job_out, "screen.rank", params, inp["sha256"])
    ranks = _ranked(lines, key)
    out = []
    for k, line in enumerate(lines):
        r = ranks.get(k)
        new = dict(line, mlip_rank=r)
        new.update(status="ranked" if r is not None and r <= top_k else "cut", survived=r is not None and r <= top_k)
        out.append(new)
    method = (inp["screen"] or {}).get("method")
    counts = _write_run(folder, "screen.rank", inp, params, out, {"method": method} if method else None)
    best = sorted((x for x in out if x["survived"]), key=lambda x: x["mlip_rank"])
    top = [{"rank": x["mlip_rank"], "token": x["token"], "formula": x.get("formula"), key: x.get(key)} for x in best]
    label = (method or {}).get("label", "")
    summary = f"{len(best):,} of {len(out):,} candidates kept by {key}" + (f" ({label})" if label else "")
    return Built(structure=None, summary=summary,
                 report=_report("screen.rank", folder, job_out, counts, method=method, by=key, top=top))


# --- storage: option R (BK58, X1b-22) ----------------------------------------------------------------------

def _units(name: str) -> Tuple[str, Optional[str]]:
    """(category, unit) of a screening key from the property key registry; a key it does not list yet is stored
    under "computational" with no unit."""
    from mace.utils import property_keys
    k = property_keys.key(name)
    return (k.category, k.unit) if k is not None else ("computational", None)


def _survivor_record(job_out: Path, line: Mapping[str, Any], run_record: Any):
    """The job candidate's record (BK66) with the run's license pairs added (BK34a)."""
    import dataclasses
    from . import jobs, record as R
    rec = jobs.candidate_record_at(job_out, int(line["i"]))
    have = set(rec.provenance)
    add = tuple(p for p in getattr(run_record, "provenance", ()) if p[0] in R.LICENSE_KEYS and p not in have)
    return dataclasses.replace(rec, provenance=rec.provenance + add) if add else rec


def _saves(record: Any) -> bool:
    """The run's Save survivors setting (``screen.save``) as its record holds it (a record without it saves)."""
    return (record.recipe_dict().get("params") or {}).get("screen.save", True) is not False


def on_finish(result: Mapping[str, Any], record: Any, *, db: Optional[str], lock: Any) -> Dict[str, Any]:
    """BK58: save the screened survivors of the run ``result["report"]`` names into ``db`` (module doc). ``lock``
    is the writer token the GUI route already holds (``store.save`` takes no second one); None on the CLI and MCP.
    A survivor that already has this run's row (the same run folder and token) gets no second one. An academic
    model's rows carry its ``license_tag`` and ``acknowledged`` in ``settings_json``, as ``screen.json`` holds them.
    Returns ``{"db", "saved": [{"token", "material_id", "calc_id"}], "already": [...], "refused": [{"token",
    "reason"}]}``."""
    from . import store
    from .cli import read_structure
    report = (result or {}).get("report") or {}
    folder, job_out = Path(report["run"]), Path(report["job"])
    if db is None:
        return {"db": None, "saved": [], "refused": [],
                "note": f"no database: the survivors are in {folder / INDEX_FILE}"}
    if not _saves(record):                   # Save survivors: No, on every route
        return {"db": None, "saved": [], "refused": [], "note": NOT_SAVED.format(index=folder / INDEX_FILE)}
    run = json.loads((folder / SCREEN_FILE).read_text(encoding="utf-8"))
    method = run["method"]
    lines = [json.loads(x) for x in (folder / INDEX_FILE).read_text(encoding="utf-8").splitlines() if x]
    survivors = [x for x in lines if x.get("status") == "screened"]
    saved_dir = folder / SAVED
    saved_dir.mkdir(parents=True, exist_ok=True)
    saved, refused = [], []
    for line in survivors:
        rec = _survivor_record(job_out, line, record)
        structure = read_structure(job_out / str(line["file"]))
        res = store.save(structure, rec, db=db, folder=saved_dir, lock=None)
        mid = res.material_id
        if mid is None:
            dup = next((r.value for r in res.refusals if r.reason == store.DUPLICATE.format(id=r.value)), None)
            if dup is None:
                refused.append({"token": line["token"], "reason": res.refusals[0].reason})
                continue
            mid = dup
        saved.append({"token": line["token"], "material_id": mid, "line": line})
    from mace.database.materials import MaterialDatabase
    mdb = MaterialDatabase(str(db), ase_db_path=str(Path(db).parent / "structures.db"))
    index = str(folder / INDEX_FILE)
    lic = {k: v for k, v in (method.get("license") or {}).items() if k in ("license_tag", "acknowledged")}
    fresh, already = [], []
    for s in saved:                          # a repeated run (the same folder, so the same index) adds no row
        old = next((c["calc_id"] for c in mdb.get_material_calculations(s["material_id"])
                    if c.get("work_dir") == str(folder) and (c.get("settings") or {}).get("screen_run") == folder.name
                    and (c.get("settings") or {}).get("screen_token") == s["token"]), None)
        if old is None:
            fresh.append(s)
        else:
            already.append({"token": s["token"], "material_id": s["material_id"], "calc_id": old})
    with mdb.transaction():
        for s in fresh:
            line = s["line"]
            settings = {"screen_run": folder.name, "rank": line.get("mlip_rank"), "tier": method["tier"],
                        "reference": method["reference"], "screen_token": line["token"], **lic}
            calc_id = mdb.create_calculation(s["material_id"], calc_type=method.get("step", "OPT"),
                                             work_dir=str(folder), settings=settings)
            mdb.store_run_columns(calc_id, code="mlip", method_json=canonical_json(method["descriptor"]),
                                  method_fingerprint=method["fingerprint"])
            mdb.update_calculation_status(calc_id, "completed", output_file=index)
            for name in SCREEN_KEYS:
                value = line.get(name)
                if value is None:
                    continue
                cat, unit = _units(name)
                mdb.store_material_property(s["material_id"], name, value, property_category=cat, calc_id=calc_id,
                                            property_unit=unit, extractor_script="mace.builder.screen")
            s["calc_id"] = calc_id
    return {"db": str(db), "saved": [{k: s[k] for k in ("token", "material_id", "calc_id")} for s in fresh],
            "already": already, "refused": refused}
