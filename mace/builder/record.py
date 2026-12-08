"""BuildRecord recipes, the record of a build, sidecars and ``rebuild`` (BUILDER §4, BK30-BK40, BK34a, BK91).

Guarded (BK3): standard library, ``mace.core`` and guarded ``mace.builder`` modules; ``mace.codes.schema``,
numpy, ase and preopt are imported inside functions. A database is passed in (``db``), never imported.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import platform
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from mace.core.identity import approx_equal, canonical_json, structure_fingerprint
from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import BuildRecord, Structure

from . import deps
from .base import NOCTX, BuilderKind, Built, KindError, UnknownKind

__all__ = ["EXACT_TOL", "SIDECAR_SCHEMA", "PROVENANCE_KEYS", "LICENSE_KEYS", "VERDICTS", "RebuildReport",
           "component_version", "components_of", "make_record", "inherited_pairs", "sidecar_path", "source_path",
           "write_sidecar", "read_sidecar", "rebuild", "exit_code", "display_rows"]

#: §4.3: the ``exact`` replay tolerance in Å (Cartesian positions and lattice). A design constant with no
#: independent source (decision 58: adjustable); ``structure_fingerprint`` changes at 1e-9 Å, too tight for
#: numpy/BLAS differences between machines.
EXACT_TOL = 1e-6
SIDECAR_SCHEMA = "mace.builder.record/1"
#: BK34: the closed list of provenance keys (adding one is a reviewed change)
PROVENANCE_KEYS = ("options", "fingerprint", "source_license", "source_id", "source_url", "attribution",
                   "license_tag", "acknowledged", "gpu_device", "env", "job", "index", "stored_artifact", "drift")
#: BK34a: the license pairs every derived record inherits
LICENSE_KEYS = ("license_tag", "acknowledged", "source_license")
VERDICTS = ("same", "within_tolerance", "different", "stored", "refused")
_EXIT = {"same": 0, "within_tolerance": 0, "stored": 0, "different": 1, "refused": 2}
_RECORD_FIELDS = ("material_class", "topology", "building_blocks", "site_block", "tool", "provenance")


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(v) for v in value]
    return value


def _sha(path: Union[str, Path]) -> Optional[str]:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


#: a program whose install names its build in a file (F456-146): component -> (the environment variable that holds the
#: install folder, the file in it). 3DNA reads ``$X3DNA/config/version`` itself (v2.4.10 ``src/app_fncs.c``
#: ``get_3dna_version``: its first line that is not a comment) and writes it into fiber's PDB (``src/fiber.c:969``)
VERSION_FILES: Mapping[str, Tuple[str, str]] = {"3dna": ("X3DNA", "config/version")}


def _file_version(var: str, name: str) -> str:
    """The first line of ``$var/name`` that is neither blank nor a ``#`` comment, up to its first comma ("3DNA
    v2.4.10-2026nov01, created and maintained by ..." -> "3DNA v2.4.10-2026nov01"); "unknown" without one."""
    import os
    folder = os.environ.get(var)
    if not folder:
        return "unknown"
    try:
        text = (Path(folder) / name).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "unknown"
    line = next((x.strip() for x in text.splitlines() if x.strip() and not x.strip().startswith("#")), "")
    return line.split(",", 1)[0].strip() or "unknown"


def _program_version(p: deps.Probe) -> str:
    """A program a pip distribution installs (Packmol's wheel puts ``packmol`` on PATH): the distribution's version
    when the executable on PATH is that distribution's file, else "unknown" (a user's own build names none). A program
    in VERSION_FILES reports its install's own version line (3DNA: which build, and so which license, ran)."""
    if p.name in VERSION_FILES and shutil.which(p.target):
        return _file_version(*VERSION_FILES[p.name])
    exe = shutil.which(p.target)
    if not (exe and p.dist):
        return "unknown"
    try:
        dist = importlib.metadata.distribution(p.dist)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"
    found = Path(exe).resolve()
    for f in dist.files or ():
        if f.name == Path(p.target).name and Path(dist.locate_file(f)).resolve() == found:
            return dist.version
    return "unknown"


def _epinet_version() -> str:
    """EPINET's fetched set (an asset): the archive's date and SHA-256 from its manifest ("2025-11-05 (SHA-256
    <hex>)"), so a record names the archive its net came from (F456-31); "unknown" before the set is fetched."""
    from mace.analysis import epinet
    man = epinet.manifest() or {}
    if not man.get("version") or not man.get("sha256"):
        return "unknown"
    return f"{man['version']} (SHA-256 {man['sha256']})"


def _env_version(name: str) -> str:
    """A tool in its own environment (BK33: the environment's pinned version): what the setup read from the
    environment's installed metadata into the pin file, else the pin itself; "unknown" without a ready environment.
    The tool is never imported into this process."""
    from . import envs
    if not envs.ready(name):
        return "unknown"
    data = envs.pins(name) or {}
    if isinstance(data.get(name), str) and data[name]:
        return data[name]
    pin = next((x for x in data.get("packages") or () if str(x).startswith(name + "==")), None)
    return pin.split("==", 1)[1] if pin else "unknown"


def component_version(name: str) -> str:
    """BK33: the installed version of a component ("unknown" when it cannot report one). A program reports the
    version of the pip distribution that installed the executable on PATH; environments and assets report through
    the pin file (``_env_version``); assets "unknown"."""
    if name == "mace":
        import mace
        return mace.__version__
    if name == "python":
        return platform.python_version()
    if name == "numpy":
        dist = "numpy"
    else:
        p = deps.COMPONENTS.get(name)
        if p is not None and p.kind == "program":
            return _program_version(p)
        if p is not None and p.kind == "env":
            return _env_version(p.target)
        if p is not None and p.name == "epinet":
            return _epinet_version()
        if p is None or p.kind != "python":
            return "unknown"
        dist = p.dist or p.target
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def components_of(kind: BuilderKind) -> Dict[str, str]:
    """Every component the kind declares, plus "mace", "python" and "numpy" (when importable)."""
    out = {name: component_version(name) for name in kind.components}
    out["mace"] = component_version("mace")
    out["python"] = component_version("python")
    if importlib.util.find_spec("numpy") is not None:
        out["numpy"] = component_version("numpy")
    return out


def inherited_pairs(records: Iterable[Optional[BuildRecord]]) -> List[Tuple[str, str]]:
    """BK34a: the license pairs of the input records, de-duplicated (equal key and value once), in order."""
    out: List[Tuple[str, str]] = []
    for rec in records:
        for pair in (rec.provenance if rec is not None else ()):
            if pair[0] in LICENSE_KEYS and tuple(pair) not in out:
                out.append(tuple(pair))
    return out


def sidecar_path(path: Union[str, Path]) -> Path:
    """BK35: ``X.cif`` / ``X.extxyz`` -> ``X.build.json``."""
    p = Path(path)
    return p if p.name.endswith(".build.json") else p.with_name(p.stem + ".build.json")


def write_sidecar(path: Union[str, Path], record: BuildRecord) -> Path:
    side = sidecar_path(path)
    side.write_text(canonical_json({"schema": SIDECAR_SCHEMA, "record": record.to_dict()}), encoding="utf-8")
    return side


def read_sidecar(path: Union[str, Path]) -> BuildRecord:
    """The record beside a built file; an unknown major schema is refused with a reason."""
    side = sidecar_path(path)
    data = json.loads(side.read_text(encoding="utf-8"))
    schema = str(data.get("schema", "")) if isinstance(data, dict) else ""
    name, _, version = schema.rpartition("/")
    if name != SIDECAR_SCHEMA.rpartition("/")[0] or version.split(".")[0] != "1":
        raise RefusedError([Refusal(f"{side.name} is a {schema or 'unknown'} record; this MACE reads "
                                    f"{SIDECAR_SCHEMA}", category="input")])
    return BuildRecord.from_dict(data["record"])


def _sidecar_record(path: Union[str, Path]) -> Optional[BuildRecord]:
    side = sidecar_path(path)
    if not side.is_file():
        return None
    try:
        return read_sidecar(side)
    except (RefusedError, OSError, ValueError, KeyError, TypeError):
        return None


def source_path(db: Any, row: Optional[Mapping[str, Any]]) -> Optional[Path]:
    """The file a materials row's ``source_file`` names, read the way it was written: absolute as stored;
    a Builder row (``source_type == "builder"``) relative to the db's folder (``store.save``); any other
    row as stored (``mace run``, the queue and the workflow store the path as given), else the db-folder
    path when that file does not exist. None for a row without one."""
    source = (row or {}).get("source_file")
    if not source:
        return None
    path = Path(source)
    if path.is_absolute() or getattr(db, "db_path", None) is None:
        return path
    under_db = Path(db.db_path).parent / path
    if row.get("source_type") == "builder":
        return under_db
    return path if path.exists() else under_db


def _material(db: Any, material_id: str) -> Tuple[Dict[str, Any], Optional[BuildRecord]]:
    """``{"material_id", "sha256" of its source_file}`` and its build record (the P8-E reader seam)."""
    if db is None:
        return {"material_id": material_id}, None
    row = db.get_material(material_id) or {}
    out = {"material_id": material_id}
    path = source_path(db, row)
    digest = _sha(path) if path is not None else None
    if digest:
        out["sha256"] = digest
    try:
        rec = db.get_build_record(material_id)
    except (ValueError, AttributeError):
        rec = None
    return out, rec


def _source_record(source: Any, source_ref: Optional[Mapping[str, Any]]) -> Optional[BuildRecord]:
    if source_ref and isinstance(source_ref.get("record"), BuildRecord):
        return source_ref["record"]
    origin = getattr(source, "origin", None)
    return origin if isinstance(origin, BuildRecord) else None


def make_record(kind: BuilderKind, built: Built, resolved: Mapping[str, Any], *,
                source_ref: Optional[Mapping[str, Any]] = None, seed: Optional[int] = None, source: Any = None,
                specs: Optional[Sequence[Any]] = None, db: Any = None,
                variant: Optional[Mapping[str, Any]] = None) -> BuildRecord:
    """The ``BuildRecord`` of one build (§4.2). ``resolved``: ``validate_with_origins``' visible specs."""
    from mace.codes import schema
    specs = tuple(specs) if specs is not None else tuple(kind.params)
    by_key = {s.key: s for s in specs}
    # BK31, BK32: params, with refs and material inputs hashed; their records (sidecar, DB) kept for BK34a
    params: Dict[str, Any] = {}
    input_records: List[Optional[BuildRecord]] = []
    for key, r in resolved.items():
        if key == "seed":
            continue
        value = getattr(r, "value", r)
        if value is None:
            if key in built.resolved:
                params[key] = _thaw(built.resolved[key])
            continue
        value = _thaw(value)
        t = by_key[key].type if key in by_key else None
        if t == "file":
            input_records.append(_sidecar_record(value["path"]))
        elif t == "refs":
            filled = []
            for entry in value:
                entry = dict(entry)
                if "path" in entry:
                    entry["sha256"] = _sha(entry["path"]) or entry.get("sha256")
                    if entry["sha256"] is None:
                        del entry["sha256"]
                    input_records.append(_sidecar_record(entry["path"]))
                elif "material_id" in entry:
                    entry, rec = _material(db, entry["material_id"])
                    input_records.append(rec)
                filled.append(entry)
            value = filled
        elif t == "material":
            value, rec = _material(db, value)
            input_records.append(rec)
        params[key] = value
    # BK31: a value the kind resolved for a spec its When hides (an armchair tube's m = n) is recorded too, so the
    # recipe and the default id name it; ``rebuild`` leaves it to the kind again (``_applicable``)
    for key, value in built.resolved.items():
        if key in by_key and key not in resolved:
            params[key] = _thaw(value)
    # BK32 the source
    inputs: List[Dict[str, Any]] = []
    entry: Dict[str, Any] = {}
    for k in ("path", "material_id", "frame"):
        if source_ref and source_ref.get(k) is not None:
            entry[k] = source_ref[k]
    if entry.get("path"):
        digest = (source_ref or {}).get("sha256") or _sha(entry["path"])
        if digest:
            entry["sha256"] = digest
    if "sha256" not in entry and source is not None:
        entry["fingerprint"] = (source_ref or {}).get("fingerprint") or structure_fingerprint(source)
    if entry:
        inputs.append(entry)
    recipe: Dict[str, Any] = {"kind": kind.id, "params": params, "inputs": inputs, "components": components_of(kind)}
    if kind.seeded:
        recipe["seed"] = seed
    src_rec = _source_record(source, source_ref)
    fields = dict(built.record_fields)
    # BK34, BK34a: inherited license pairs first, then the kind's own
    inherited = inherited_pairs([src_rec] + input_records)
    own: List[Tuple[str, str]] = [("options", canonical_json(schema.provenance_settings(resolved, specs)["options"]))]
    if built.structure is not None:
        own.append(("fingerprint", structure_fingerprint(built.structure)))
    from . import licenses
    own += licenses.result_pairs(kind)
    own += [tuple(p) for p in fields.get("provenance", ())]
    if kind.gpu:
        dev = deps.gpu_device()
        own.append(("gpu_device", "cpu" if dev == "none" else f"cuda:{dev}"))
    provenance = list(inherited) + [p for p in own if not (p[0] in LICENSE_KEYS and p in inherited)]
    for k, v in provenance:
        if k not in PROVENANCE_KEYS:
            raise KindError(f"BK34: {kind.id}: provenance key {k!r} is not in the closed list")
    import mace
    summary = f"{kind.id}: {built.summary}" if built.summary else kind.id
    parent = (source_ref or {}).get("material_id") or (structure_fingerprint(source) if source is not None else None)
    return BuildRecord(
        material_class=fields.get("material_class"), topology=fields.get("topology"),
        building_blocks=tuple(fields.get("building_blocks", ())), site_block=tuple(fields.get("site_block", ())),
        modifications=(src_rec.modifications if src_rec else ()) + (summary,) + tuple(built.modifications),
        tool=fields.get("tool") or f"mace-builder {mace.__version__}", parent=parent,
        recipe=canonical_json(recipe), variant=canonical_json(variant) if variant else None,
        provenance=tuple((str(k), str(v)) for k, v in provenance))


# --- rebuild (§4.4) -------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class RebuildReport:
    structure: Optional[Structure]
    record: BuildRecord
    verdict: str                     # in VERDICTS
    drift: Tuple[str, ...] = ()
    refusals: Tuple[Refusal, ...] = ()
    notes: Tuple[str, ...] = ()


def exit_code(verdict: str) -> int:
    """BK38: 0 for same, within_tolerance and stored, 1 for different, 2 for refused."""
    return _EXIT[verdict]


def _load(record: Union[BuildRecord, str, Path]) -> BuildRecord:
    if isinstance(record, BuildRecord):
        return record
    p = Path(record)
    if p.name.endswith(".json") and not p.name.endswith(".build.json"):
        return BuildRecord.from_dict(json.loads(p.read_text(encoding="utf-8")))
    return read_sidecar(p)


def _reference(compare_with: Any) -> Optional[Structure]:
    if isinstance(compare_with, Structure):
        return compare_with
    if isinstance(compare_with, (str, Path)):
        from ase.io import read
        atoms = read(str(compare_with))
        return Structure.from_ase(atoms, pbc=tuple(bool(x) for x in atoms.pbc))
    return None


def _approx(a: Structure, b: Structure, tol: float) -> bool:
    return (a.numbers == b.numbers and approx_equal(a.positions, b.positions, tol=tol)
            and approx_equal(a.lattice, b.lattice, tol=tol))


def _bonds(s: Structure) -> set:
    from mace.preopt.clean import bonded_pairs
    from .base import GUI_BOX_VACUUM_A
    return {(min(i, j), max(i, j)) for i, j, _ in bonded_pairs(s.to_ase(vacuum=GUI_BOX_VACUUM_A))}


def _rmsd(a: Structure, b: Structure) -> float:
    """RMSD after alignment: the centroids for periodic structures (the lattice fixes the frame), the
    centroids and the Kabsch rotation for 0D."""
    import numpy as np
    pa, pb = np.asarray(a.positions, float), np.asarray(b.positions, float)
    pa, pb = pa - pa.mean(axis=0), pb - pb.mean(axis=0)
    if a.periodicity == 0 and len(pa) > 2:
        u, _, vt = np.linalg.svd(pb.T @ pa)
        d = np.sign(np.linalg.det(u @ vt))
        pb = pb @ (u @ np.diag([1.0, 1.0, d]) @ vt)
    return float(math.sqrt(((pa - pb) ** 2).sum() / max(len(pa), 1)))


def _within(kind: BuilderKind, a: Structure, b: Structure) -> bool:
    if sorted(a.numbers) != sorted(b.numbers) or a.numbers != b.numbers:
        return False
    if _bonds(a) != _bonds(b):          # the atom order is kept, so equal edge sets = isomorphic graphs
        return False
    return _rmsd(a, b) <= kind.replay_tol


def _field_refs_only(when: Any) -> bool:
    if when.op in ("all", "any", "not"):
        return all(_field_refs_only(p) for p in when.parts)
    return str(when.ref).startswith("field:")


def _applicable(specs: Sequence[Any], values: Mapping[str, Any]) -> Dict[str, Any]:
    """BK31: a recipe's values without those of a spec whose When (on the form's own fields) hides it for these
    values: a value the kind resolved and ``make_record`` stored (an armchair tube's m), which the kind resolves
    again, and which the hidden-field rule would refuse."""
    by_key = {s.key: s for s in specs}
    mapping = {"field:" + s.key: values.get(s.key, s.default) for s in specs}
    out: Dict[str, Any] = {}
    for key, value in values.items():
        when = by_key[key].visible_when if key in by_key else None
        if when is not None and _field_refs_only(when) and not when(mapping):
            continue
        out[key] = value
    return out


def rebuild(record: Union[BuildRecord, str, Path], *, compare_with: Any = None, ctx: Any = NOCTX,
            source: Optional[Structure] = None, db: Any = None, registry: Any = None) -> RebuildReport:
    """Rebuild a record through ``run`` and compare (BK37-BK40). ``compare_with``: a reference structure
    (or its file), a report mapping for report kinds, or the stored file of a ``stored`` kind; by default
    the record's own fingerprint is the reference."""
    if registry is None:
        from . import default_registry
        registry = default_registry()
    rec = _load(record)
    recipe = rec.recipe_dict()
    drift = tuple(f"{n} {old} -> {component_version(n)}" for n, old in sorted(recipe.get("components", {}).items())
                  if component_version(n) != old)

    fresh: List[str] = []                        # FIX-P456j: the kind's settings this record predates

    def refused(reasons: Sequence[Union[str, Refusal]]) -> RebuildReport:
        refs = tuple(r if isinstance(r, Refusal) else Refusal(r, category="input") for r in reasons)
        off = [f'Add "{r.axis}": 0 to this record\'s recipe to rebuild it as it was' for r in refs if r.axis in fresh
               and "(0 turns the check off)" in (by_key[r.axis].help or "")]
        return RebuildReport(None, rec, "refused", drift, refs, tuple(_fresh_notes(fresh, by_key) + off))

    try:
        kind = registry.get(recipe.get("kind", ""))
    except UnknownKind as exc:
        return refused([str(exc)])
    by_key = {s.key: s for s in registry.specs(kind)}
    for entry in recipe.get("inputs", ()):                          # BK37: the source unchanged
        path = entry.get("path")
        if entry.get("material_id") and db is not None:
            path = source_path(db, db.get_material(entry["material_id"])) or path
        if "sha256" in entry and path and _sha(path) != entry["sha256"]:
            return refused([f"the input {entry.get('path') or path} changed since the build"])
        if "fingerprint" in entry and source is not None and structure_fingerprint(source) != entry["fingerprint"]:
            return refused([f"the input {entry.get('path') or 'structure'} changed since the build"])
    values: Dict[str, Any] = {}
    for key, value in recipe.get("params", {}).items():
        spec = by_key.get(key)
        if spec is None:
            return refused([f"the recipe sets {key}, which {kind.id} no longer takes"])
        items = value if spec.type == "refs" else [value] if spec.type in ("file", "material") else []
        for item in items:
            if isinstance(item, Mapping) and "sha256" in item:
                path = item.get("path")
                if path is None and db is not None:
                    path = source_path(db, db.get_material(item["material_id"]))
                if path is not None and _sha(path) != item["sha256"]:
                    return refused([f"the input {item.get('path') or item.get('material_id')} changed since the build"])
        if spec.type == "material" and isinstance(value, Mapping):
            value = value["material_id"]
        if spec.type == "refs":
            value = [{"material_id": v["material_id"]} if "material_id" in v else v for v in value]
        values[key] = value
    values = _applicable(registry.specs(kind), values)
    fresh += [s.key for s in kind.params if s.key not in values and s.default is not None
              and s.key in _applicable(kind.params, {**values, s.key: s.default})]
    if kind.seeded and recipe.get("seed") is not None:
        values["seed"] = recipe["seed"]
    source_ref = dict(recipe["inputs"][0]) if recipe.get("inputs") else None
    if source_ref is not None:
        source_ref.pop("fingerprint", None)
    variant = json.loads(rec.variant) if rec.variant else None
    try:
        if variant is not None and kind.enumerates:
            built = _rebuild_variant(registry, kind, source, values, variant, ctx)
        else:
            built = registry.run(kind, source=source, values=values, source_ref=source_ref, ctx=ctx, db=db,
                                 variant=variant)
    except RefusedError as exc:
        return refused(exc.refusals)
    new = built.structure
    new_rec = built.info.get("record") if built.info else None
    new_rec = new_rec or (new.origin if new is not None else rec)
    notes: List[str] = []
    prov = dict(rec.provenance)
    if not kind.produces:                                            # BK40 report kinds
        if kind.replay == "stored":
            verdict = "stored"
            notes.append("not reproducible, stored artifact used")
        elif not isinstance(compare_with, Mapping):
            return refused(["a report kind is rebuilt against its report: pass the report to compare with"])
        else:
            verdict = "same" if canonical_json(built.report) == canonical_json(compare_with) else "different"
    elif kind.replay == "stored":
        verdict = "stored"
        if compare_with is not None and _sha(compare_with) != prov.get("stored_artifact"):
            verdict = "different"
        else:
            notes.append("not reproducible, stored artifact used")
    else:
        ref = _reference(compare_with)
        fp = structure_fingerprint(new)
        if ref is None:
            same = fp == prov.get("fingerprint")
            verdict = ("same" if kind.replay == "exact" else "within_tolerance") if same else "different"
        elif structure_fingerprint(ref) == fp:
            verdict = "same" if kind.replay == "exact" else "within_tolerance"
        elif kind.replay == "exact":
            if _approx(new, ref, EXACT_TOL):
                verdict = "same"
                notes.append(f"same (float noise ≤ {EXACT_TOL:g} Å)")
            else:
                verdict = "different"
        else:
            verdict = "within_tolerance" if _within(kind, new, ref) else "different"
    if verdict == "different" and drift:
        notes.append(f"different (with drift: {', '.join(drift)})")
    return RebuildReport(new, new_rec, verdict, drift, (), tuple(_fresh_notes(fresh, by_key) + notes))


def _fresh_notes(keys: Sequence[str], by_key: Mapping[str, Any]) -> List[str]:
    """A rebuild's note per setting the kind has and the record predates (its recipe lacks the key)."""
    return [f"{by_key[k].label} ({k}) is new since this record; rebuilt at its default {by_key[k].default}"
            for k in keys]


def _rebuild_variant(registry: Any, kind: BuilderKind, source: Any, values: Mapping[str, Any],
                     variant: Mapping[str, Any], ctx: Any) -> Built:
    """BK39: a candidate of an enumerating kind: ``variant_fn`` when the kind has one, else the stream's
    first candidate with the recorded variant key, within ``jobs.max_candidates``."""
    from mace.codes import schema
    from mace.core.selection import OfferContext, PartialSelection
    specs = registry.specs(kind)
    resolved, refusals = schema.validate_with_origins(
        specs, dict(values), PartialSelection(extra={"kind": kind.id}),
        ctx=OfferContext(structure=source) if source is not None else None, source="plan", draw_seed=True)
    if refusals:
        raise RefusedError(refusals)
    vals = {k: r.value for k, r in resolved.items() if r.value is not None}
    seed = vals.pop("seed", None)
    key = canonical_json(variant)
    if kind.variant_fn:
        structure = registry.resolve(kind.variant_fn)(source, vals, variant)
    else:
        limit = int(vals.get("jobs.max_candidates", 10000))
        structure = None
        for i, (s, v) in enumerate(registry.resolve(kind.fn)(source, vals, ctx=ctx, seed=seed)):
            if i >= limit:
                break
            if canonical_json(v) == key:
                structure = s
                break
        if structure is None:
            raise RefusedError([Refusal(f"variant not found within the first {limit} candidates", category="input")])
    built = Built(structure=structure)
    rec = make_record(kind, built, resolved, seed=seed, source=source, specs=specs, variant=variant)
    return Built(structure=dataclasses.replace(structure, origin=rec), info={"record": rec, "seed": seed})


# --- BK91 ---------------------------------------------------------------------------------------

_LABELS = {"options": "Options", "fingerprint": "Fingerprint", "source_license": "Source license",
           "source_id": "Source", "source_url": "Source URL", "attribution": "Attribution",
           "license_tag": "License tag", "acknowledged": "Acknowledged", "gpu_device": "GPU device",
           "env": "Environment", "job": "Job", "index": "Candidate", "stored_artifact": "Stored artifact",
           "drift": "Drift"}


#: an option's origin in words, for the Options row (the origins a literal default or an unset value has are left out;
#: a value you set is said by its value alone, U-061)
_ORIGIN_WORDS = {"user": "", "parent": "from the parent", "parent-mapped": "from the parent"}

#: a parameter row shown only when the parameter it refines was set (the subgroup rows of Build Crystal, U-061)
_SHOWN_WITH = {"crystal.as_pick": "crystal.as_group", "crystal.as_variant": "crystal.as_group",
               "crystal.as_setting": "crystal.as_group"}


def _kind_specs(kind_id: Any) -> Optional[Dict[str, Any]]:
    """The kind's specs by key from the Builder registry, or None for a kind this MACE does not have."""
    try:
        from mace.builder import default_registry
        reg = default_registry()
        return {s.key: s for s in reg.specs(reg.get(str(kind_id)))}
    except Exception:  # boundary: an unknown or unloadable kind prints the stored values, as before
        return None


def _value_text(spec: Any, value: Any) -> str:
    """A stored (canonical, 0-based) value as the dialog shows it (UX-BLD1 §1.5, M17): atoms from 1 (``_surface``'s
    rule), elements as symbols, a choice by its label, numbers through ``labels.fmt_num``."""
    from mace.codes import labels, schema
    if value is None:
        return ""
    t = spec.type
    if t == "atoms":
        return ", ".join(str(i) for i in schema._surface(spec, tuple(value), "gui"))
    if t == "elements":
        return ", ".join(str(x) for x in value)
    if t == "bool" and isinstance(value, bool):
        return "Yes" if value else "No"
    if t == "choice" and value in spec.choices and len(spec.choice_labels) == len(spec.choices):
        text = spec.choice_labels[list(spec.choices).index(value)]
        # "Setting: 1", not "Setting: Setting 1": a choice's label that repeats the row's last word (U-061)
        word = (spec.label or "").split(" ")[-1].lower()
        return text[len(word) + 1:] if word and text.lower().startswith(word + " ") else text
    if t == "matrix3i" and _is_diagonal(value):
        return " × ".join(str(int(value[i][i])) for i in range(3))
    if t == "matrix3i" and isinstance(value, (list, tuple)) and all(isinstance(r, (list, tuple)) for r in value):
        return "; ".join(" ".join(str(x) for x in r) for r in value)
    if t in ("int", "float", "seed") and isinstance(value, (int, float)) and not isinstance(value, bool):
        return labels.fmt_num(value)
    if t in ("triple_i", "vec3f") and isinstance(value, (list, tuple)):
        return " ".join(labels.fmt_num(x) for x in value)
    if t == "file" and isinstance(value, dict) and value.get("path"):
        return str(value["path"])
    if isinstance(value, str):
        return value
    return canonical_json(value)


def _is_diagonal(value: Any) -> bool:
    try:
        return len(value) == 3 and all(len(value[i]) == 3 and all(value[i][j] == 0 for j in range(3) if j != i)
                                       for i in range(3))
    except TypeError:
        return False


def _input_text(entry: Mapping[str, Any]) -> str:
    """An input as a sentence (U-063): "MgO.cif, last frame", the material id of a saved one; the record keeps its
    sha256."""
    what = entry.get("path") or entry.get("material_id") or canonical_json(entry)
    frame = entry.get("frame")
    if frame is None:
        return str(what)
    return f"{what}, last frame" if int(frame) == -1 else f"{what}, frame {int(frame)}"


def _variant_text(text: str) -> str:
    """A candidate's variant as a sentence (U-063): "2 vacancies (X, X), degeneracy 6"; a variant of another shape by
    its label; the stored JSON when it cannot be read."""
    try:
        v = json.loads(text)
    except (TypeError, ValueError):
        return text
    if not isinstance(v, dict):
        return text
    els = v.get("elements")
    if isinstance(els, list) and els:
        n = len(els)
        vacant = all(e == "X" for e in els)
        what = ("vacancy" if n == 1 else "vacancies") if vacant else ("substitution" if n == 1 else "substitutions")
        out = f"{n} {what} ({', '.join(str(e) for e in els)})"
    elif v.get("label"):
        out = str(v["label"])
    else:
        return text
    return out + (f", degeneracy {v['degeneracy']}" if v.get("degeneracy") is not None else "")


def _param_label(spec: Any) -> str:
    from mace.codes import labels
    unit = labels.display_unit_text(spec, None)
    return f"{labels.label(spec)} ({unit})" if unit else labels.label(spec)


def _options_text(text: str, specs: Dict[str, Any]) -> str:
    """The Options pair as the values that are not a literal default, each with its origin in words; the stored
    JSON when it cannot be read."""
    try:
        options = json.loads(text)
    except ValueError:
        return text
    if not isinstance(options, dict):
        return text
    parts = []
    for key, s in specs.items():
        o = options.get(key)
        if not isinstance(o, dict) or o.get("value") is None:
            continue
        origin = o.get("origin")
        words = _ORIGIN_WORDS[origin] if origin in _ORIGIN_WORDS else ((o.get("note") or None) if origin == "policy" else None)
        if words is not None:
            parts.append(f"{_param_label(s)} {_value_text(s, o['value'])}" + (f" ({words})" if words else ""))
    return "; ".join(parts) if parts else "All defaults"


def display_rows(record: BuildRecord) -> List[Tuple[str, str]]:
    """Every field of a record as (label, text) rows: the one source of the Build tab and ``mace build
    show`` (BK91), license pairs included (BK34a). The parameters are one row each, labeled and shown as the kind's
    dialog shows them (atoms from 1, M17); the stored record is unchanged. A kind this MACE does not have prints
    the stored values."""
    recipe = record.recipe_dict()
    rows: List[Tuple[str, str]] = [("Kind", str(recipe.get("kind", ""))), ("Tool", record.tool)]
    specs = _kind_specs(recipe.get("kind"))
    if recipe.get("params") and specs is None:
        rows.append(("Parameters", canonical_json(recipe["params"])))
    elif recipe.get("params"):
        params = recipe["params"]
        for key in [k for k in specs if k in params] + [k for k in params if k not in specs]:
            if key in _SHOWN_WITH and params.get(_SHOWN_WITH[key]) is None:
                continue
            s = specs.get(key)
            rows.append((_param_label(s), _value_text(s, params[key])) if s is not None
                        else (key, canonical_json(params[key])))
    for entry in recipe.get("inputs", ()):
        rows.append(("Input", _input_text(entry) if isinstance(entry, Mapping) else canonical_json(entry)))
    if "seed" in recipe:
        rows.append(("Seed", str(recipe["seed"])))
    if recipe.get("components"):
        rows.append(("Components", ", ".join(f"{k} {v}" for k, v in sorted(recipe["components"].items()))))
    for label, value in (("Parent", record.parent), ("Variant", record.variant and _variant_text(record.variant)),
                         ("Material class", record.material_class), ("Topology", record.topology)):
        if value:
            rows.append((label, value))
    if record.building_blocks:
        rows.append(("Building blocks", ", ".join(record.building_blocks)))
    if record.site_block:
        rows.append(("Site blocks", ", ".join(str(i) for i in record.site_block)))
    if record.modifications:
        rows.append(("Modifications", "; ".join(record.modifications)))
    for key, value in record.provenance:
        if key == "options" and specs is not None:
            value = _options_text(value, specs)
        rows.append((_LABELS.get(key, key), value))
    return rows
