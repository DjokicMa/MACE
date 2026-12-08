"""Generated structures (BUILDER §15.6): ``generate.pyxtal`` (random symmetric crystals, layers, rods and clusters
with PyXtal), ``generate.pyxtal_molecular`` (random molecular crystals with PyXtal) and ``generate.mattergen``
(crystals from MatterGen's diffusion model, in its own environment on the GPU).

All three are enumerating, seeded kinds (BK59): candidate j is built from the j-th draw of
``random.Random(seed).randrange(2 ** 31)``, so a run is the same for the same values, seed and versions in any process.
PyXtal draws from a NumPy generator made from that seed (``random_state``; one thread) and gets ``PYXTAL_ATTEMPTS``
tries per candidate: when the first candidate finds no structure the run is refused (R-gen-1); a later candidate
that finds none is skipped, counted, and another seed is drawn, so a run gives ``<p>.count`` structures. MatterGen
runs in batches of ``BATCH`` structures, each batch with its own drawn seed, through the worker
``mace/builder/workers/mattergen_worker.py`` (BK5: one process and one model load per job), on the device of
``deps.gpu_device()``; ``"none"`` is refused before anything starts (R-gen-3) and a worker that dies is R-gen-4 with
its last line.

PyXtal, pymatgen and RDKit are imported inside the functions (they run in the GUI's pool worker or the ``mace build``
process; pymatgen pulls pandas: BUILDER_LICENSES "What the verdicts change" 4). An area module (BK4): the standard
library and guarded ``mace.builder`` modules at module level.
"""
from __future__ import annotations

import builtins
import contextlib
import io
import logging
import random
import warnings
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import Structure

from . import deps, envs
from .base import NOCTX, Estimate

BUILDER_AREA = True          # BK4: an area module (PyXtal in this process, MatterGen through its worker)

__all__ = ["R_GEN_1", "R_GEN_2", "R_GEN_3", "R_GEN_4", "R_GEN_1_OVERLAP", "NOT_WHOLE", "OVER_CAP", "SKIPPED",
           "SKIPPED_OVERLAP", "NO_ELEMENTS", "MAX_GROUP", "PYXTAL_ATTEMPTS", "BATCH", "SECONDS_UNMEASURED", "TOOL",
           "MATTERGEN_ATTRIBUTION", "WORKER_ARGV", "check_group", "check_species", "check_count", "estimate",
           "molecular_estimate", "mattergen_estimate", "pyxtal", "pyxtal_molecular", "mattergen", "variant",
           "job_record_fields", "candidate_seeds"]

log = logging.getLogger(__name__)

# The refusals (BUILDER §15.6, verbatim; R-1). R-gen-4's "{last worker line}" is the placeholder {line}.
R_GEN_1 = "PyXtal found no {dim}D structure in group {g} with these atoms after {n} attempts"
R_GEN_2 = "Group {g} does not exist in {dim}D"
R_GEN_3 = "MatterGen needs a GPU; this machine's GPU setting is none"
R_GEN_4 = "The MatterGen environment stopped: {line}"
# provisional (R-1): the cases §15.6 does not name
NOT_WHOLE = "Composition: {element} has {value:g} atoms; the cell holds whole atoms"
OVER_CAP = "{label} ({n:,}) is more than Maximum candidates ({cap:,})"
SKIPPED = "{n:,} of {m:,} candidates skipped: PyXtal found no structure for them after {k} attempts each"
#: R456-D-5: R-gen-1 when an attempt was drawn again for atoms closer than the overlap limit (F456-58's rule,
#: ``fragments.overlap``; ``pyxtal.overlap``, ``molxtal.overlap``): the closest atoms of those attempts
R_GEN_1_OVERLAP = ("; the closest atoms of its attempts were {d} Å apart, under the overlap limit {limit} × the sum "
                   "of their bond radii ({cut} Å)")
#: SKIPPED's clause when some of them were drawn again for that reason
SKIPPED_OVERLAP = " (in {o:,} of them atoms closer than the overlap limit {limit} × the sum of their bond radii)"
NO_ELEMENTS = "A chemical system needs at least one element"

#: the largest group number per periodicity in PyXtal 1.1.5 (``pyxtal.symmetry``: ``Group(n, dim)`` refuses
#: ``invalid symmetry group`` above these; ``from_random``'s docstring "the group number (1-56, 1-75, 1-80, 1-230)"):
#: 230 space groups, 80 layer groups, 75 rod groups and the 56 point groups PyXtal numbers for clusters
MAX_GROUP: Mapping[int, int] = {3: 230, 2: 80, 1: 75, 0: 56}
#: tries per candidate: PyXtal's own ``from_random(max_count=10)`` default (``pyxtal/__init__.py``)
PYXTAL_ATTEMPTS = 10
#: MatterGen structures per worker request (one batch on the GPU, one progress step)
BATCH = 16
#: seconds for a model load and for one batch when the setup could not time them (it ran without a GPU); about
#: the GPU leg's V100S numbers, used so the estimate never starts the GPU in the request thread
SECONDS_UNMEASURED = 60.0
#: BuildRecord.tool (§4.2) without the version, which comes from the pin file
TOOL = "mattergen"
#: every MatterGen result's attribution pairs (BK34): the model's paper and the weights' source
MATTERGEN_ATTRIBUTION: Tuple[Tuple[str, str], ...] = (
    ("attribution", "MatterGen: C. Zeni et al., Nature (2025), doi:10.1038/s41586-025-08628-5 (MIT License)"),
    ("source_url", "https://huggingface.co/microsoft/mattergen"),
)

#: the MatterGen worker's command line; None = the environment's interpreter and ``workers/mattergen_worker.py``.
#: Tests set a replaying script here (``tests/data/builder_generate/``).
WORKER_ARGV: Optional[Sequence[str]] = None

_ENV = "mattergen"
_TITLES = {"pyxtal": "Random symmetric crystals (PyXtal)", "molxtal": "Random molecular crystals (PyXtal)",
           "mattergen": "Generated crystals (MatterGen)"}
_COUNT_LABEL = "Structures"


def _refusal(text: str, axis: str = "", category: str = "input") -> Refusal:
    return Refusal(text, axis=axis, category=category)


def candidate_seeds(seed: Optional[int]) -> Iterator[int]:
    """BK59: the seeds of candidates 0, 1, ...: ``random.Random(seed).randrange(2 ** 31)``, drawn in order."""
    rng = random.Random(0 if seed is None else int(seed))
    while True:
        yield rng.randrange(2 ** 31)


# --- the form checks (no PyXtal, no worker) ----------------------------------------------------------------

def check_group(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """R-gen-2: the group number must exist for the periodicity (``MAX_GROUP``)."""
    g = values.get("pyxtal.group")
    if g is None:
        return []
    dim = int(values.get("pyxtal.dim", 3))
    if not 1 <= int(g) <= MAX_GROUP[dim]:
        return [_refusal(R_GEN_2.format(g=g, dim=dim), "pyxtal.group")]
    return []


def check_species(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """Atoms per cell are whole numbers (the element map's values are floats)."""
    out = []
    for el, n in (values.get("pyxtal.species") or {}).items():
        if float(n) != int(float(n)):
            out.append(_refusal(NOT_WHOLE.format(element=el, value=float(n)), "pyxtal.species"))
    return out


def check_count(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """``<p>.count`` is at most ``jobs.max_candidates`` (the job would stop there)."""
    from .base import COMMON_SPECS
    cap = int(values.get("jobs.max_candidates", COMMON_SPECS["jobs.max_candidates"].default))
    out = []
    for prefix in ("pyxtal", "molxtal", "mattergen"):
        n = values.get(prefix + ".count")
        if n is not None and int(n) > cap:
            out.append(_refusal(OVER_CAP.format(label=_COUNT_LABEL, n=int(n), cap=cap), prefix + ".count"))
    return out


# --- estimates (BK63: inline, nothing imported) -------------------------------------------------------------

def _plural(n: int, word: str) -> str:
    return word if n == 1 else word + "s"


def _count_of(values: Mapping[str, Any], prefix: str) -> int:
    return int(values.get(prefix + ".count", 10))


def estimate(source: Optional[Structure], values: Mapping[str, Any]) -> Estimate:
    """``generate.pyxtal``: ``pyxtal.count`` structures (exact: a failed candidate is replaced) of the stated atoms;
    seconds and bytes are left to the jobs probe (PyXtal is fast, on the CPU)."""
    n = _count_of(values, "pyxtal")
    atoms = int(sum(float(v) for v in (values.get("pyxtal.species") or {}).values())) or None
    dim = int(values.get("pyxtal.dim", 3))
    return Estimate(n_atoms=atoms, count=n, summary=f"{n:,} {dim}D {_plural(n, 'structure')} in group {values.get('pyxtal.group')}")


def molecular_estimate(source: Optional[Structure], values: Mapping[str, Any]) -> Estimate:
    """``generate.pyxtal_molecular``: ``molxtal.count`` crystals; the atoms come from the embedded molecule, so the
    probe gives them with the seconds and bytes."""
    n = _count_of(values, "molxtal")
    return Estimate(n_atoms=None, count=n,
                    summary=f"{n:,} {_plural(n, 'crystal')} of Z = {values.get('molxtal.z')} in group "
                            f"{values.get('molxtal.group')}")


def _device() -> str:
    """BK73: the configured device; "none" is R-gen-3."""
    dev = deps.gpu_device()
    if dev == "none":
        raise RefusedError([_refusal(R_GEN_3, "gpu_device", "setting")])
    return dev


def _sample_bytes(pins: Mapping[str, Any]) -> Optional[int]:
    """The candidate file size of the setup's self-check structure, as ``jobs`` writes it (BK36), or None."""
    s = pins.get("sample")
    if not isinstance(s, Mapping):
        return None
    try:
        from .store import _structure_bytes
        return len(_structure_bytes(_structure(s))[0])
    except ImportError:                              # no ase: the jobs probe refuses with its own reason
        return None


def mattergen_estimate(source: Optional[Structure], values: Mapping[str, Any]) -> Estimate:
    """``generate.mattergen``: ``mattergen.count`` structures (exact); the time from the setup's measurements on the
    GPU, one model load plus one sampling run per batch of ``BATCH`` (a batch takes about as long for one structure
    as for a few; guidance doubles the model calls), spread over the structures; ``SECONDS_UNMEASURED`` per batch
    and load when the setup ran without a GPU. Bytes: the setup's sample file. So the jobs probe never starts the
    GPU in the request thread (BK63). R-gen-3 when the GPU setting is none."""
    _device()
    pins = envs.pins(_ENV) or {}
    n = _count_of(values, "mattergen")
    load, batch = pins.get("load_seconds"), pins.get("seconds_per_batch")
    measured = all(isinstance(x, (int, float)) and x > 0 for x in (load, batch))
    if not measured:
        load = batch = SECONDS_UNMEASURED
    cond, _, guidance = _condition_of(values)
    batches = -(-n // BATCH)
    total = float(load) + batches * float(batch) * (2.0 if cond != "none" and guidance > 0 else 1.0)
    size = _sample_bytes(pins)
    note = "" if measured else " (time not measured on this machine's GPU)"
    return Estimate(n_atoms=None, count=n, seconds=total / max(n, 1),
                    bytes_per_candidate=size if size is not None else 4096,
                    summary=f"{n:,} MatterGen {_plural(n, 'structure')}{note}")


# --- PyXtal (in this process) ------------------------------------------------------------------------------

@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    """PyXtal and pymatgen print and warn: their output goes to the log, never to MACE's stdout (``--json``)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
    if buf.getvalue().strip():
        log.debug("PyXtal printed: %s", buf.getvalue().strip()[:500])


def _from_ase(atoms: Any, dim: int) -> Structure:
    """PyXtal's ASE atoms as a MACE structure with PyXtal's periodicity (3D abc; 2D ab; 1D c; 0D none)."""
    pbc = {3: (True, True, True), 2: (True, True, False), 1: (False, False, True), 0: (False, False, False)}[dim]
    return Structure.from_ase(atoms, pbc=pbc)


def _attempts(make: Any, rng: Any, dim: int, limit: float) -> Tuple[Optional[Structure], Optional[Tuple]]:
    """Up to ``PYXTAL_ATTEMPTS`` tries of ``make(rng)`` (one PyXtal ``from_random`` each); a valid crystal whose
    atoms come closer than ``limit`` (``fragments.overlap``, R456-D-5; 0 = off) is drawn again. Returns the first
    structure that passes, or None, with the closest overlap of the attempts drawn again (``(i, j, d, cut)``) or
    None."""
    from pyxtal.msg import Comp_CompatibilityError
    from .fragments import overlap
    closest = None
    for _ in range(PYXTAL_ATTEMPTS):
        try:
            crystal = make(rng)
        except (RuntimeError, Comp_CompatibilityError) as exc:   # PyXtal's "no structure" answers
            log.debug("PyXtal attempt failed: %s", exc)
            continue
        if crystal.valid:
            s = _from_ase(crystal.to_ase(), dim)
            hit = overlap(s, limit)
            if hit is None:
                return s, closest
            log.debug("PyXtal attempt drawn again: atoms %d and %d %.3f Å apart", hit[0] + 1, hit[1] + 1, hit[2])
            if closest is None or hit[2] < closest[2]:
                closest = hit
    return None, closest


def _run(make: Any, values: Mapping[str, Any], prefix: str, dim: int, group: int, axis: str,
         variant_of: Any, *, ctx: Any, seed: Optional[int]) -> Iterator[Tuple[Structure, Dict[str, Any]]]:
    """The candidates of a PyXtal kind: ``count`` structures, one seed each; R-gen-1 when the first finds none."""
    import numpy as np
    from mace.builder.kinds.frameworks import OVERLAP_LIMIT
    n = _count_of(values, prefix)
    limit = values.get(prefix + ".overlap")
    limit = float(OVERLAP_LIMIT if limit is None else limit)
    made, skipped, tried, overlapping = 0, 0, 0, 0
    for cseed in candidate_seeds(seed):
        if made >= n or skipped > n:
            break
        ctx.check()
        tried += 1
        with _quiet():
            s, closest = _attempts(make, np.random.default_rng(cseed), dim, limit)
        if s is None:
            if made == 0 and skipped == 0:
                text = R_GEN_1.format(dim=dim, g=group, n=PYXTAL_ATTEMPTS)
                if closest is not None:
                    text += R_GEN_1_OVERLAP.format(d=f"{closest[2]:.2f}", limit=f"{limit:g}", cut=f"{closest[3]:.2f}")
                raise RefusedError([_refusal(text, prefix + ".overlap" if closest is not None else axis)])
            skipped += 1
            overlapping += closest is not None
            continue
        made += 1
        yield s, variant_of(made, s)
    if skipped:
        ctx.progress(1.0, SKIPPED.format(n=skipped, m=tried, k=PYXTAL_ATTEMPTS)
                     + (SKIPPED_OVERLAP.format(o=overlapping, limit=f"{limit:g}") if overlapping else ""), force=True)


def _formula(s: Structure) -> str:
    from mace.gui.structures import reduced_formula
    return reduced_formula(s.numbers)[0]


def _species(values: Mapping[str, Any]) -> Tuple[List[str], List[int]]:
    """The element map in a fixed order (sorted by symbol, never by hash: BK59)."""
    items = sorted((str(el), int(float(n))) for el, n in (values.get("pyxtal.species") or {}).items())
    return [el for el, _ in items], [n for _, n in items]


def pyxtal(source: Optional[Structure], values: Mapping[str, Any], *, ctx: Any = NOCTX,
           seed: Optional[int] = None) -> Iterator[Tuple[Structure, Dict[str, Any]]]:
    """``generate.pyxtal``: random structures of ``pyxtal.species`` in group ``pyxtal.group`` of periodicity
    ``pyxtal.dim``, yielded as ``(Structure, {"index", "label", "dim", "group", "species"})``."""
    dim, group = int(values.get("pyxtal.dim", 3)), int(values["pyxtal.group"])
    refusals = check_group(values, None, None)
    if refusals:
        raise RefusedError(refusals)
    species, counts = _species(values)
    factor = float(values.get("pyxtal.volume_factor", 1.1))
    thickness = values.get("pyxtal.thickness") if dim == 2 else None
    # F456-181: pymatgen first (PyXtal imports it), so a broken pymatgen is named as itself, not as pyxtal
    with deps.require("pymatgen", _TITLES["pyxtal"]):
        import pymatgen.core  # noqa: F401
    with deps.require("pyxtal", _TITLES["pyxtal"]):
        from pyxtal import pyxtal as PyXtal

    def make(rng):
        c = PyXtal()
        c.from_random(dim, group, species, counts, factor=factor, max_count=1, random_state=rng,
                      **({"thickness": float(thickness)} if thickness is not None else {}))
        return c

    def variant_of(i, s):
        return {"index": i, "label": f"{_formula(s)}-{i}", "dim": dim, "group": group,
                "species": dict(zip(species, counts))}

    yield from _run(make, values, "pyxtal", dim, group, "pyxtal.species", variant_of, ctx=ctx, seed=seed)


def _molecules(smiles: str) -> List[Any]:
    """Each dot-separated component embedded by MACE's own RDKit route (``molecule.from_smiles``: hydrogens,
    ETKDG v3 seed 0, MMFF94), as a PyXtal molecule."""
    from pymatgen.core import Molecule
    from ase.data import chemical_symbols
    from pyxtal.molecule import pyxtal_molecule
    from . import molecule
    out = []
    for part in [p for p in smiles.split(".") if p.strip()]:
        s = molecule.from_smiles(None, {"smiles.text": part}, seed=0).structure
        out.append(pyxtal_molecule(Molecule([chemical_symbols[z] for z in s.numbers], [list(p) for p in s.positions])))
    return out


def pyxtal_molecular(source: Optional[Structure], values: Mapping[str, Any], *, ctx: Any = NOCTX,
                     seed: Optional[int] = None) -> Iterator[Tuple[Structure, Dict[str, Any]]]:
    """``generate.pyxtal_molecular``: random molecular crystals of ``molxtal.z`` copies of each component of
    ``molxtal.smiles`` in space group ``molxtal.group``, yielded as ``(Structure, {"index", "label", "group",
    "z", "smiles"})``."""
    smiles, z, group = str(values["molxtal.smiles"]), int(values["molxtal.z"]), int(values["molxtal.group"])
    title = _TITLES["molxtal"]
    # F456-180: one block per package, in import order, so each refusal names the package that failed (nested,
    # the inner block caught a broken pyxtal or pymatgen and named rdkit)
    with deps.require("pymatgen", title):
        import pymatgen.core  # noqa: F401
    with deps.require("pyxtal", title):
        from pyxtal import pyxtal as PyXtal
    with deps.require("rdkit", title):
        import rdkit  # noqa: F401  (the probe's own reason when RDKit is broken)
    with _quiet():
        mols = _molecules(smiles)

    def make(rng):
        c = PyXtal(molecular=True)
        c.from_random(3, group, mols, [z] * len(mols), max_count=1, random_state=rng)
        return c

    def variant_of(i, s):
        return {"index": i, "label": f"{_formula(s)}-{i}", "group": group, "z": z, "smiles": smiles}

    yield from _run(make, values, "molxtal", 3, group, "molxtal.smiles", variant_of, ctx=ctx, seed=seed)


# --- MatterGen (its worker) --------------------------------------------------------------------------------

def _worker() -> envs.Worker:
    try:
        return envs.start(_ENV, WORKER_ARGV)
    except envs.WorkerError as exc:
        raise _stopped(exc) from None


def _stopped(exc: BaseException) -> RefusedError:
    """R-gen-4 with the worker's last line (``envs.WORKER_FAILED``'s ``why``, else the whole message)."""
    text = str(exc)
    head = envs.WORKER_FAILED.format(name=_ENV, why="")
    line = text[len(head):] if text.startswith(head) else text
    return RefusedError([_refusal(R_GEN_4.format(line=line or text), "mattergen", "build")])


def _structure(s: Mapping[str, Any]) -> Structure:
    cell = [list(map(float, row)) for row in s["cell"]]
    return Structure.from_cell([int(z) for z in s["numbers"]], [list(map(float, p)) for p in s["positions"]], cell,
                               pbc=(True, True, True))


def _condition_of(values: Mapping[str, Any]) -> Tuple[str, List[str], float]:
    cond = str(values.get("mattergen.condition", "none"))
    if cond == "none":
        return cond, [], 0.0
    return cond, sorted(str(e) for e in values.get("mattergen.elements") or ()), float(values.get("mattergen.guidance",
                                                                                                    2.0))


def _condition(values: Mapping[str, Any]) -> Tuple[str, List[str], float]:
    """(condition, elements, guidance): the chemical system sorted by symbol (MatterGen's ``Li-O`` form)."""
    cond, elements, guidance = _condition_of(values)
    if cond != "none" and not elements:
        raise RefusedError([_refusal(NO_ELEMENTS, "mattergen.elements")])
    return cond, elements, guidance


def mattergen(source: Optional[Structure], values: Mapping[str, Any], *, ctx: Any = NOCTX,
              seed: Optional[int] = None) -> Iterator[Tuple[Structure, Dict[str, Any]]]:
    """``generate.mattergen``: ``mattergen.count`` crystals from MatterGen's base model (condition ``none``) or its
    chemical-system model, in batches of ``BATCH`` with one drawn seed each, yielded as ``(Structure, {"index",
    "label", "condition", "structure"})``: the variant holds the generated structure itself (at most MatterGen's
    20 atoms), the stored artifact a rebuild returns (``variant``). The worker sees only the configured GPU (``envs``' device rule), as ``cuda:0``."""
    _device()
    cond, elements, guidance = _condition(values)
    tag = cond if cond == "none" else f"{cond}={'-'.join(elements)}"
    n = _count_of(values, "mattergen")
    seeds = candidate_seeds(seed)
    ctx.progress(0.0, "Starting MatterGen")
    made = 0
    with _worker() as w:
        while made < n:
            ctx.check()
            k = min(BATCH, n - made)
            req = {"op": "generate", "n": k, "condition": cond, "elements": elements, "guidance": guidance,
                   "seed": next(seeds), "device": "cuda:0"}
            try:
                ans = w.request(req)
            except envs.WorkerError as exc:
                raise _stopped(exc) from None
            if not ans.get("ok"):
                raise RuntimeError(f"MatterGen failed: {ans.get('message') or ans}")
            for item in ans["structures"][:k]:
                made += 1
                s = _structure(item)
                yield s, {"index": made, "label": f"{_formula(s)}-{made}", "condition": tag,
                          "structure": {k: item[k] for k in ("numbers", "positions", "cell")}}
            ctx.progress(made / n, f"{made:,} of {n:,} {_plural(n, 'structure')}")


def variant(source: Optional[Structure], values: Mapping[str, Any], variant: Mapping[str, Any]) -> Structure:
    """BK39 for a ``stored`` kind: the candidate is the structure its variant holds; nothing runs again (a GPU sample
    is not reproducible, so ``rebuild`` answers ``stored``)."""
    return _structure(variant["structure"])


def job_record_fields(values: Mapping[str, Any]) -> Dict[str, Any]:
    """The fields every candidate's record carries (``jobs.run`` puts them in the job record, BK66): for MatterGen
    the tool and version from the pin file, the environment and the attribution pairs (the GPU device is
    ``make_record``'s, BK73); for PyXtal the tool and its installed version."""
    if any(k.startswith("mattergen.") for k in values):
        tab = envs.pins(_ENV) or {}
        return {"tool": f"{TOOL} {tab.get('mattergen', '1.0.3')}",
                "provenance": MATTERGEN_ATTRIBUTION + (("env", f"{_ENV} python {tab.get('python', '?')}"),)}
    from importlib import metadata
    try:
        version = metadata.version("pyxtal")
    except metadata.PackageNotFoundError:
        version = "unknown"
    return {"tool": f"pyxtal {version}"}
