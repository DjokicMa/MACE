"""Enumeration job folders (BUILDER §8): the job id and the one listing reader (BK65), and the job protocol
(BK59-BK64, BK66): ``run``, ``resume``, cancel, the cap, ``estimate`` and the large-run question, and the record
of one candidate.

``listing`` is what ``GET /api/builder/jobs/<id>`` serves and ``mace build jobs <out>`` prints; the GUI
gallery and the funnel read only this format.

``run`` is the one call every surface makes for an enumerating kind (BK7): the GUI's job route, ``classes.apply``,
``mace build run KIND --out`` and ``--resume``, and the generated MCP tools. It validates as ``Registry.run`` does
(the same functions in the same order), refuses before anything is written, shows the estimate through
``ctx.progress(0.0, ..., force=True)``, asks before a large run (``confirm_large``, or the optional ``ctx``
attributes ``confirm_large`` and ``ask_large``), then writes ``<out>/job.json``, one file per candidate under
``<out>/candidates/`` (written to a temporary name and renamed) and one ``index.jsonl`` line per candidate,
appended and flushed after its file (BK61). An enumerating kind's function yields ``(Structure, variant)``
pairs in a deterministic order (BK59); an optional ``"label"`` string in the variant is the readable part of
the candidate's token (BK41), and stays in the variant.

Guarded (BK3): standard library, ``mace.core`` and guarded ``mace.builder`` modules at module level;
``mace.codes.schema``, ``mace.gui.structures``, ``mace.builder.store``'s writer and ase only inside functions.
"""
from __future__ import annotations

import dataclasses
import datetime
import hashlib
import itertools
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple, Union

from mace.core.identity import canonical_json, short_hash, structure_fingerprint
from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import BuildRecord, Structure

from . import deps, naming, record
from .base import COMMON_SPECS, NOCTX, BuilderKind, Built, Estimate, KindError, UnknownKind

__all__ = ["JOB_FILE", "RUN_FILE", "RUN_SCHEMA", "RUN_KEYS", "INDEX_FILE", "MAX_LIMIT", "job_id", "recipe_id",
           "read_job", "listing",
           "JOB_SCHEMA", "CANDIDATES", "CHECKPOINT_EVERY", "PROBE_COUNT", "PROBE_LIMIT_S", "BYTES_OVERHEAD",
           "LARGE_COUNT", "LARGE_BYTES", "LARGE_SECONDS", "LARGE_COUNT_ENV", "LARGE_GB_ENV", "LARGE_MINUTES_ENV",
           "NOT_ENUMERATING", "NOT_A_FOLDER", "OTHER_JOB", "SAME_JOB", "NO_JOB", "RESUME_VALUES", "DRIFT",
           "LAST_FILE", "STREAM_CHANGED", "CAPPED", "NO_TOKEN", "LARGE_RUN", "LARGE_ASK", "ESTIMATE",
           "BAD_THRESHOLD", "run", "resume", "estimate", "describe", "is_large", "thresholds", "disk_bytes",
           "total_seconds", "candidate_record_at", "candidate_record"]

JOB_FILE = "job.json"
#: F456-216 D7 (option (a)): what one run of a job adds, its clock, the probe's measured seconds and the job folder's
#: path hash, is kept beside job.json, so job.json holds only what rerunning the recipe writes again (a report over
#: the job records job.json's sha256)
RUN_FILE = "job.run.json"
RUN_SCHEMA = "mace.builder.job-run/1"
#: the keys of a job (as ``read_job`` gives it) that job.run.json holds; ``seconds`` is the estimate's
RUN_KEYS = ("started_utc", "finished_utc", "folder")
INDEX_FILE = "index.jsonl"
MAX_LIMIT = 500          # BK65: index lines per listing page


def job_id(out: Union[str, Path]) -> str:
    """BK65: a job folder's id (the GUI's job route), ``short_hash(<real path of out>, 12)``; job.run.json keeps it
    as ``folder``."""
    return short_hash(os.path.realpath(str(out)), 12)


def recipe_id(recipe: Mapping[str, Any]) -> str:
    """The id job.json and each candidate's record (``("job", id)``) carry: ``short_hash(<the recipe>, 12)``, so
    the same recipe writes the same job.json in any folder (F456-216 D7)."""
    return short_hash(canonical_json(recipe), 12)


def read_job(out: Union[str, Path]) -> Dict[str, Any]:
    """A job as one document: job.json with job.run.json's clock, folder and the estimate's seconds put back (a
    job written before the run file existed is its job.json as it is)."""
    folder = Path(out)
    job = json.loads((folder / JOB_FILE).read_text(encoding="utf-8"))
    try:
        run = json.loads((folder / RUN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return job
    if isinstance(run, dict) and run.get("schema") == RUN_SCHEMA:
        job.update({k: run.get(k) for k in RUN_KEYS})
        if isinstance(job.get("estimate"), dict):
            job["estimate"] = {**job["estimate"], "seconds": run.get("seconds")}
    return job


def _write_job(out: Path, job: Mapping[str, Any]) -> None:
    """§8.1: ``job`` written as job.json without what one run adds, and job.run.json with it (each a temporary
    file, then ``os.replace``; the run file first, so a job.json never names a run older than its own)."""
    stable = {k: v for k, v in job.items() if k not in RUN_KEYS}
    est = dict(stable["estimate"]) if isinstance(stable.get("estimate"), dict) else None
    seconds = est.pop("seconds", None) if est is not None else None
    if est is not None:
        stable["estimate"] = est
    _write_json(out / RUN_FILE, {"schema": RUN_SCHEMA, **{k: job.get(k) for k in RUN_KEYS}, "seconds": seconds})
    _write_json(out / JOB_FILE, stable)


def listing(out: Union[str, Path], *, offset: int = 0, limit: int = 100) -> Dict[str, Any]:
    """BK65: ``{"job": <job.json>, "lines": [index lines offset..offset+limit-1, parsed], "total": count}``.

    ``total`` counts complete index lines only: a trailing line without its newline is a candidate
    still being written (BK61's order: the file first, then its line) and is ignored."""
    try:
        offset, limit = int(offset), int(limit)
    except (TypeError, ValueError):
        raise ValueError("offset and limit are whole numbers") from None
    if offset < 0:
        raise ValueError("offset must be 0 or more")
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be from 1 to {MAX_LIMIT}")
    folder = Path(out)
    job = read_job(folder)
    lines = []
    total = 0
    index = folder / INDEX_FILE
    if index.is_file():
        with open(index, "rb") as fh:
            for raw in fh:
                if not raw.endswith(b"\n"):
                    break                      # a partial last line (BK61)
                if offset <= total < offset + limit:
                    lines.append(json.loads(raw.decode("utf-8")))
                total += 1
    return {"job": job, "lines": lines, "total": total}


# --- the job protocol (BK59-BK64, BK66) ---------------------------------------------------------------

JOB_SCHEMA = "mace.builder.job/1"
CANDIDATES = "candidates"
#: §8.1: job.json is rewritten at the start, every CHECKPOINT_EVERY candidates and at the end
CHECKPOINT_EVERY = 100
#: BK63: the probe draws up to PROBE_COUNT candidates for at most PROBE_LIMIT_S seconds and writes nothing;
#: disk = count x (bytes per candidate + BYTES_OVERHEAD). Design constants with no independent source.
PROBE_COUNT = 3
PROBE_LIMIT_S = 30.0
BYTES_OVERHEAD = 200
#: BK64 (ruling 17, "17. ok"): a run is large above 1,000 candidates, 1 GB (10**9 bytes) on disk or 10 minutes.
#: Each threshold is adjustable (decision 58) through its environment variable, read when a job starts.
LARGE_COUNT = 1000
LARGE_BYTES = 10 ** 9
LARGE_SECONDS = 600
LARGE_COUNT_ENV = "MACE_BUILDER_LARGE_COUNT"
LARGE_GB_ENV = "MACE_BUILDER_LARGE_GB"
LARGE_MINUTES_ENV = "MACE_BUILDER_LARGE_MINUTES"

# The texts (R-1). BK60 and BK61 give CAPPED, OTHER_JOB, DRIFT and STREAM_CHANGED; the others are provisional.
NOT_ENUMERATING = "{kind} does not enumerate: run it as a single build"
NOT_A_FOLDER = "{out} is a file; choose a folder for the job"
OTHER_JOB = "{out} holds another job; choose a new folder"
SAME_JOB = "{out} already holds this job; resume it or choose a new folder"
NO_JOB = "{out} holds no job to resume"
RESUME_VALUES = "a resumed job takes no new values; its recipe is in {out}/job.json"
DRIFT = "{out} was made with {drift}; start a new folder"
LAST_FILE = "the last candidate file in {out} does not match its index line; start a new folder"
STREAM_CHANGED = "the generator no longer reproduces candidate {i}; start a new folder"
CAPPED = "stopped at the cap of {n} candidates (jobs.max_candidates)"
NO_TOKEN = "candidate {i} has no free name after {n} re-salts"
LARGE_RUN = "this run is large ({estimate}); confirm it to start it"
#: the question a terminal asks (``ctx.ask_large``; the CLI adds its own "Start it? [y/N]")
LARGE_ASK = "This run is large ({why})."
#: the estimate every run shows first (``ctx.progress(0.0, ..., force=True)``)
ESTIMATE = "Estimate: {estimate}"
BAD_THRESHOLD = "{var} must be a positive number, not {value}"


_END = object()


def _refused(text: str, *, axis: str = "out", category: str = "input") -> RefusedError:
    return RefusedError([Refusal(text, axis=axis, category=category)])


def _utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _registry(registry: Any) -> Any:
    if registry is None:
        from . import default_registry
        registry = default_registry()
    return registry


def _reader(db: Any) -> Any:
    """``db`` as a reader for ``make_record``: an open database as it is; a path (the CLI passes ``--db``) through
    ``store._ReadOnlyDb`` when the file exists, else None."""
    if db is None or not isinstance(db, (str, os.PathLike)):
        return db
    if not Path(db).is_file():
        return None
    from .store import _ReadOnlyDb
    return _ReadOnlyDb(Path(db))


def _enumerating(kind: BuilderKind) -> BuilderKind:
    if not kind.enumerates:
        raise _refused(NOT_ENUMERATING.format(kind=kind.title), axis="kind")
    return kind


def _validated(registry: Any, kind: BuilderKind, source: Any, values: Any, surface: str):
    """``Registry.run``'s checks, through the same functions in the same order (BK7): the specs, the spec
    check, the source, ``validate_with_origins`` (``draw_seed=True``) and ``availability``. Returns
    ``(specs, resolved, values, seed)``; raises ``RefusedError`` with every refusal."""
    from mace.codes import schema
    from mace.core.selection import OfferContext, PartialSelection
    specs = registry.specs(kind)
    registry._validate_specs(kind, specs)
    if kind.accepts and source is None:
        raise RefusedError([Refusal(deps.NO_SOURCE.format(kind=kind.title), axis="source", category="structure")])
    offer = OfferContext(structure=source) if source is not None else None
    resolved, refusals = schema.validate_with_origins(specs, dict(values or {}),
                                                      PartialSelection(extra={"kind": kind.id}), ctx=offer,
                                                      source=surface, draw_seed=True)
    refusals = list(registry.availability(kind, offer)) + list(refusals)
    if refusals:
        raise RefusedError(refusals)
    vals = {k: r.value for k, r in resolved.items() if r.value is not None}
    seed = vals.pop("seed", None) if kind.seeded else None
    return specs, resolved, vals, seed


def _cap(vals: Mapping[str, Any]) -> int:
    return int(vals.get("jobs.max_candidates", COMMON_SPECS["jobs.max_candidates"].default))


def _stream(kind: BuilderKind, registry: Any, source: Any, vals: Mapping[str, Any], seed: Any, ctx: Any) -> Iterator:
    out = registry.resolve(kind.fn)(source, dict(vals), ctx=ctx, seed=seed)
    try:
        return iter(out)
    except TypeError:
        raise KindError(f"BK59: {kind.id}: an enumerating kind yields (Structure, variant) pairs") from None


def _pair(kind: BuilderKind, item: Any) -> Tuple[Structure, Mapping[str, Any]]:
    if not (isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], Structure)
            and isinstance(item[1], Mapping)):
        raise KindError(f"BK59: {kind.id}: an enumerating kind yields (Structure, variant) pairs")
    if kind.produces and item[0].periodicity not in kind.produces:
        raise KindError(f"BK19: {kind.id}: the result's periodicity {item[0].periodicity} is not in produces "
                        f"{kind.produces}")
    return item[0], item[1]


def _file_bytes(structure: Structure) -> Tuple[bytes, str]:
    from .store import _structure_bytes        # BK36's one writer (ase)
    data, suffix, _ = _structure_bytes(structure)
    return data, suffix


# --- the estimate (BK63) and the large-run question (BK64) ---------------------------------------------

def _estimate(kind: BuilderKind, registry: Any, source: Any, vals: Mapping[str, Any], seed: Any, ctx: Any, *,
              clock: Callable[[], float], probe_limit_s: float) -> Tuple[Estimate, Optional[Iterator]]:
    """The estimate, and the stream a run continues from when a probe drew from it (the probe's candidates
    first, then the rest of the same generator), else None."""
    base = None
    if kind.estimate:
        try:
            base = registry.resolve(kind.estimate)(source, dict(vals))
        except RefusedError:
            raise
        except ValueError as exc:                  # as the GUI's estimate: a kind's ValueError is a refusal
            raise RefusedError([Refusal(str(exc), category="input")]) from None
        if base is not None and not isinstance(base, Estimate):
            raise KindError(f"BK63: {kind.id}: the estimate returned {type(base).__name__}, not Estimate")
    count = base.count if base is not None else None
    bound = bool(base.count_is_bound) if base is not None else False
    if count is None:                              # unknown: the cap bounds it (BK60)
        count, bound = _cap(vals), True
    seconds = base.seconds if base is not None else None
    size = base.bytes_per_candidate if base is not None else None
    n_atoms = base.n_atoms if base is not None else None
    stream = None
    per = upfront = None
    if seconds is None or size is None:
        if size is None:
            missing = deps.refusal("ase", kind.title)
            if missing is not None:
                raise RefusedError([missing])
        it = _stream(kind, registry, source, vals, seed, ctx)
        drawn: List[Tuple[Structure, Mapping[str, Any]]] = []
        sizes: List[int] = []
        t0 = t = first = clock()
        exhausted = False
        while len(drawn) < PROBE_COUNT:
            try:
                item = next(it)
            except StopIteration:
                exhausted = True
                break
            drawn.append(_pair(kind, item))
            if size is None:
                sizes.append(len(_file_bytes(drawn[-1][0])[0]))
            t = clock()
            if len(drawn) == 1:
                first = t
            # a kind's up-front work (bsym's symmetry) comes with the first candidate: one more tells it apart
            if t - t0 >= probe_limit_s and len(drawn) >= 2:
                break
        per = upfront = None
        if seconds is None and len(drawn) >= 2:          # the first candidate's extra time is charged once (F456-83)
            per = (t - first) / (len(drawn) - 1)
            upfront = max(0.0, (first - t0) - per)
        elif seconds is None:
            seconds = (t - t0) / len(drawn) if drawn else 0.0
        if size is None:
            size = math.ceil(sum(sizes) / len(sizes)) if sizes else 0
        if exhausted:                              # the stream ended inside the probe: the count is known
            count, bound = len(drawn), False
        if n_atoms is None and drawn:
            n_atoms = drawn[0][0].n_sites
        stream = itertools.chain(drawn, it)
    if per is not None:
        seconds = per + upfront / max(min(int(count), _cap(vals)), 1)
    est = Estimate(n_atoms=n_atoms, cell=base.cell if base is not None else None, count=min(int(count), _cap(vals)),
                   count_is_bound=bound, seconds=float(seconds), bytes_per_candidate=int(size),
                   summary=base.summary if base is not None else "")
    return est, stream


def estimate(kind: BuilderKind, source: Any = None, values: Any = (), *, registry: Any = None,
             clock: Callable[[], float] = time.monotonic, probe_limit_s: float = PROBE_LIMIT_S) -> Estimate:
    """BK63: the candidate count (exact or ``count_is_bound``), the seconds and bytes per candidate. The kind's
    ``estimate`` first; what it leaves unset is measured by a probe of up to ``PROBE_COUNT`` candidates (at most
    ``probe_limit_s`` by ``clock``, nothing written), in this process. An unknown count is bounded by
    ``jobs.max_candidates``; a stream that ends inside the probe gives its exact count."""
    registry = _registry(registry)
    _, _, vals, seed = _validated(registry, _enumerating(kind), source, values, "plan")
    return _estimate(kind, registry, source, vals, seed, NOCTX, clock=clock, probe_limit_s=probe_limit_s)[0]


def disk_bytes(est: Estimate) -> int:
    return int(est.count or 0) * (int(est.bytes_per_candidate or 0) + BYTES_OVERHEAD)


def total_seconds(est: Estimate) -> float:
    return float(est.count or 0) * float(est.seconds or 0.0)


def thresholds() -> Tuple[float, float, float]:
    """BK64: ``(candidates, bytes, seconds)``: ``LARGE_*``, each replaced by its environment variable when set
    (``MACE_BUILDER_LARGE_COUNT`` candidates, ``MACE_BUILDER_LARGE_GB`` GB, ``MACE_BUILDER_LARGE_MINUTES``
    minutes). A value that is not a positive number is refused."""
    out = []
    for var, default, scale in ((LARGE_COUNT_ENV, LARGE_COUNT, 1), (LARGE_GB_ENV, LARGE_BYTES, 10 ** 9),
                                (LARGE_MINUTES_ENV, LARGE_SECONDS, 60)):
        text = os.environ.get(var, "").strip()
        if not text:
            out.append(default)
            continue
        try:
            value = float(text)
        except ValueError:
            value = float("nan")
        if not (math.isfinite(value) and value > 0):
            raise _refused(BAD_THRESHOLD.format(var=var, value=text), axis=var, category="setting")
        out.append(value * scale)
    return out[0], out[1], out[2]


def _over(est: Estimate, limits: Tuple[float, float, float]) -> List[str]:
    count, size, seconds = limits
    why = []
    if (est.count or 0) > count:
        why.append(f"more than {_number(count)} candidates")
    if disk_bytes(est) > size:
        why.append(f"more than {_size(size)} on disk")
    if total_seconds(est) > seconds:
        why.append(f"more than {_duration(seconds)}")
    return why


def is_large(est: Estimate, limits: Optional[Tuple[float, float, float]] = None) -> bool:
    """BK64: more candidates, more disk or more time than the thresholds (strictly)."""
    return bool(_over(est, limits if limits is not None else thresholds()))


def _number(n: float) -> str:
    return f"{int(n):,}" if float(n).is_integer() else f"{n:,.1f}"


def _size(n: float) -> str:
    for unit, f in (("TB", 10 ** 12), ("GB", 10 ** 9), ("MB", 10 ** 6), ("kB", 10 ** 3)):
        if n >= f:
            v = n / f
            return f"{v:.1f} {unit}" if v < 10 and not float(v).is_integer() else f"{v:.0f} {unit}"
    return f"{int(n)} B"


def _duration(s: float) -> str:
    if s < 90:
        return f"{s:.0f} s"
    if s < 90 * 60:
        return f"{s / 60:.0f} min"
    h = s / 3600
    return (f"{h:.1f} h" if h < 10 and not float(h).is_integer() else f"{h:.0f} h") if h < 48 else f"{h / 24:.0f} days"


def describe(est: Estimate) -> str:
    """The estimate in words: "{count} candidates (at most / exactly), about {disk} on disk, about {time}"."""
    n = int(est.count or 0)
    what = f"{n:,} candidate" + ("" if n == 1 else "s")
    secs = total_seconds(est)
    when = "under 1 s" if secs < 1 else f"about {_duration(secs)}"
    return f"{'at most ' if est.count_is_bound else ''}{what}, about {_size(disk_bytes(est))} on disk, {when}"


def _confirmed(ctx: Any, confirm_large: bool, est: Estimate, limits: Tuple[float, float, float]) -> bool:
    """BK64: ``confirm_large`` (MCP, the GUI's confirm step), ``ctx.confirm_large`` (the CLI's ``--yes``), or
    ``ctx.ask_large(question)`` answering yes (a terminal)."""
    if confirm_large or bool(getattr(ctx, "confirm_large", False)):
        return True
    ask = getattr(ctx, "ask_large", None)
    return bool(callable(ask) and ask(LARGE_ASK.format(why=", ".join(_over(est, limits)))))


# --- writing a job (BK59-BK62) -------------------------------------------------------------------------

class _JobTokens:
    """BK44 within one job: whether ``matcher_conflicts`` would find a clash between a new token and this job's
    tokens, without scanning every token per candidate. A job token holds only letters, digits and "-" (BK41),
    so the matchers' suffix stripping changes nothing and a clash is an equal token (case-folded) or one token
    inside the other: the shorter job tokens inside the new one are looked up by substring, the new one inside
    the longer ones is searched in joined blocks of tokens."""
    _BLOCK = 256

    def __init__(self) -> None:
        self._folded: set = set()
        self._exact: set = set()
        self._blocks: List[str] = []
        self._open: List[str] = []
        self._shortest = 0

    def add(self, token: str) -> None:
        self._folded.add(token.casefold())
        self._exact.add(token)
        self._shortest = len(token) if not self._shortest else min(self._shortest, len(token))
        self._open.append(token)
        if len(self._open) >= self._BLOCK:
            self._blocks.append("\n".join(self._open))
            self._open = []

    def __call__(self, token: str) -> bool:
        if "_" in token or "\n" in token:          # outside the token alphabet: the matchers' own scan
            return bool(naming.matcher_conflicts(token, sorted(self._exact)))
        if token.casefold() in self._folded:
            return True
        n = len(token)
        for size in range(max(self._shortest, 1), n):
            for start in range(n - size + 1):
                if token[start:start + size] in self._exact:
                    return True
        return any(token in b for b in self._blocks) or any(token in e for e in self._open)


def _write_json(path: Path, obj: Mapping[str, Any]) -> None:
    """§8.1: a temporary file in the same folder, then ``os.replace``."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _append_index(fh: Any, data: bytes) -> None:
    """BK61: an index line is appended and flushed after its candidate's file is in place."""
    fh.write(data)
    fh.flush()


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


def _candidate(folder: Path, kind: BuilderKind, s: Structure, variant: Mapping[str, Any], i: int, base: Optional[str],
               tokens: _JobTokens, formula_of: Callable[[Any], Tuple[str, int]]) -> bytes:
    """Write candidate ``i``'s file (a temporary name, then the rename) and return its index line."""
    try:
        v = json.loads(canonical_json(variant))
    except (TypeError, ValueError) as exc:
        raise KindError(f"BK59: {kind.id}: candidate {i}'s variant is not JSON ({exc})") from None
    label = v.get("label")
    token = naming.resalt_token(base, v, readable=label if isinstance(label, str) else "", conflicts=tokens)
    if token is None:
        raise _refused(NO_TOKEN.format(i=i, n=naming.MAX_SALT))
    tokens.add(token)
    data, suffix = _file_bytes(s)
    name = token + suffix
    part = folder / f".{token}.part"
    with open(part, "wb") as fh:
        fh.write(data)
    os.replace(part, folder / name)
    line = {"i": i, "token": token, "variant": v, "file": f"{CANDIDATES}/{name}",
            "sha256": hashlib.sha256(data).hexdigest(), "n_atoms": s.n_sites, "formula": formula_of(s.numbers)[0],
            "periodicity": s.periodicity, "fingerprint": structure_fingerprint(s)}
    return (canonical_json(line) + "\n").encode("utf-8")


def _result(out: Path, job: Mapping[str, Any]) -> Dict[str, Any]:
    capped = bool(job.get("capped"))
    return {"job": job["id"], "out": str(out), "status": job["status"], "count": job["count"], "capped": capped,
            "reason": CAPPED.format(n=job["max_candidates"]) if capped else None, "estimate": job.get("estimate")}


class _CapWatch:
    """The job's ctx as its kind sees it. A kind that stops its own walk at the cap (``enumerate.groups`` counts
    its skipped candidates against it, BK60) says so with ``CAPPED`` through ``progress``, and its stream then ends
    below the cap: the job records ``capped`` for it too (F456-55). Everything else is the ctx's own."""

    def __init__(self, ctx: Any, cap: int):
        self._ctx, self._said, self.kind_capped = ctx, CAPPED.format(n=cap), False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ctx, name)

    def progress(self, fraction: float, message: str = "", force: bool = False) -> None:
        if message == self._said:
            self.kind_capped = True
        return self._ctx.progress(fraction, message, force=force)


def _execute(out: Path, job: Dict[str, Any], kind: BuilderKind, stream: Iterator, *, ctx: Any, tokens: _JobTokens,
             base: Optional[str], count: int) -> Dict[str, Any]:
    """Write candidates ``count, count + 1, ...`` from ``stream`` until it ends or the cap is reached (BK59-BK62)."""
    from mace.gui.structures import reduced_formula
    cap = int(job["max_candidates"])
    est = job.get("estimate") or {}
    total = max(int(est.get("count") or cap), 1)
    bound = "at most " if est.get("count_is_bound") else ""
    folder = out / CANDIDATES
    folder.mkdir(parents=True, exist_ok=True)
    job.update(status="running", count=count, capped=False, finished_utc=None, error=None)
    _write_job(out, job)
    capped = False
    try:
        with open(out / INDEX_FILE, "ab") as fh:
            while True:
                ctx.check()                            # BK62: between candidates
                if count >= cap:                       # BK60: stopped at the cap, if the stream has more
                    capped = next(stream, _END) is not _END
                    break
                item = next(stream, _END)
                if item is _END:
                    break
                s, variant = _pair(kind, item)
                _append_index(fh, _candidate(folder, kind, s, variant, count, base, tokens, reduced_formula))
                count += 1
                if count % CHECKPOINT_EVERY == 0:
                    job["count"] = count
                    _write_job(out, job)
                ctx.progress(min(count / total, 1.0), f"{count:,} of {bound}{total:,} candidates")
    except BaseException as exc:
        canceled = isinstance(exc, KeyboardInterrupt) or bool(getattr(ctx, "canceled", False))
        job.update(status="canceled" if canceled else "failed", count=count, finished_utc=_utc(),
                   error=None if canceled else _first_line(exc))
        _write_job(out, job)
        raise
    capped = capped or bool(getattr(ctx, "kind_capped", False))      # the kind stopped its own walk at the cap
    job.update(status="done", count=count, capped=capped, finished_utc=_utc(), error=None)
    _write_job(out, job)
    return _result(out, job)


def _check_folder(out: Path, recipe: str) -> None:
    """BK61 for a new job: a folder that holds a job (or its index or candidates) is refused."""
    if out.exists() and not out.is_dir():
        raise _refused(NOT_A_FOLDER.format(out=out))
    job_file = out / JOB_FILE
    if job_file.is_file():
        try:
            same = canonical_json(json.loads(job_file.read_text(encoding="utf-8"))["recipe"]) == recipe
        except (OSError, ValueError, KeyError, TypeError):
            same = False
        raise _refused((SAME_JOB if same else OTHER_JOB).format(out=out))
    if (out / INDEX_FILE).exists() or (out / CANDIDATES).exists():
        raise _refused(OTHER_JOB.format(out=out))


def _estimate_dict(est: Estimate) -> Dict[str, Any]:
    return json.loads(canonical_json(dataclasses.asdict(est)))


def run(kind: Optional[BuilderKind], *, out: Union[str, Path], source: Any = None, values: Any = (),
        source_ref: Optional[Mapping[str, Any]] = None, ctx: Any = NOCTX, db: Any = None,
        material_class: Optional[str] = None, registry: Any = None, surface: str = "plan",
        confirm_large: bool = False, resume: bool = False) -> Dict[str, Any]:
    """BK59-BK64: run an enumerating kind into the job folder ``out`` (or, with ``resume=True`` and no ``kind``,
    continue the job there). ``material_class``: the class tag every candidate's record carries (BK54).
    ``db``: an open database or a ``materials.db`` path, for ``material`` inputs. Returns
    ``{"job", "out", "status", "count", "capped", "reason", "estimate"}``. Raises ``RefusedError`` before
    anything is written; a canceled job (``ctx.check()`` raising while ``ctx.canceled``, or ``KeyboardInterrupt``)
    is left ``canceled`` and resumable, any other error ``failed``; both re-raise."""
    registry = _registry(registry)
    ctx = NOCTX if ctx is None else ctx
    out = Path(out)
    if isinstance(kind, str):
        kind = registry.get(kind)
    if resume:
        return _resume(kind, out, values, ctx, registry)
    if kind is None:
        raise TypeError("jobs.run needs a kind, or resume=True")
    _enumerating(kind)
    specs, resolved, vals, seed = _validated(registry, kind, source, values, surface)
    fields = {"material_class": material_class} if material_class else {}
    try:                                   # the area module's fields for every candidate (tool, attribution pairs)
        fields = {**dict(registry.resolve(kind.fn.partition(":")[0] + ":job_record_fields")(vals)), **fields}
    except ImportError:
        pass
    rec = record.make_record(kind, Built(structure=None, record_fields=fields), resolved, source_ref=source_ref,
                             seed=seed, source=source, specs=specs, db=_reader(db))
    _check_folder(out, rec.recipe)
    limits = thresholds()
    ctx = _CapWatch(ctx, _cap(vals))
    est, stream = _estimate(kind, registry, source, vals, seed, ctx, clock=time.monotonic, probe_limit_s=PROBE_LIMIT_S)
    text = describe(est)
    ctx.progress(0.0, ESTIMATE.format(estimate=text), force=True)
    if is_large(est, limits) and not _confirmed(ctx, confirm_large, est, limits):
        raise _refused(LARGE_RUN.format(estimate=text), axis="confirm_large")
    missing = deps.refusal("ase", kind.title)           # BK36's writers are ase's
    if missing is not None:
        raise RefusedError([missing])
    if stream is None:
        stream = _stream(kind, registry, source, vals, seed, ctx)
    out.mkdir(parents=True, exist_ok=True)
    job = {"schema": JOB_SCHEMA, "id": recipe_id(rec.recipe_dict()), "kind": kind.id, "recipe": rec.recipe_dict(),
           "record": rec.to_dict(), "max_candidates": _cap(vals), "estimate": _estimate_dict(est),
           "status": "running", "count": 0, "capped": False, "started_utc": _utc(), "finished_utc": None,
           "error": None, "source": None if source is None else source.to_dict(), "folder": job_id(out)}
    return _execute(out, job, kind, stream, ctx=ctx, tokens=_JobTokens(), base=rec.parent, count=0)


def resume(out: Union[str, Path], **kw: Any) -> Dict[str, Any]:
    """BK61: ``run(None, out=out, resume=True, **kw)`` (the GUI's "Resume", a later MCP tool)."""
    return run(kw.pop("kind", None), out=out, resume=True, **kw)


def _recipe_values(recipe: Mapping[str, Any], specs: Any, kind: BuilderKind) -> Dict[str, Any]:
    """The recipe's params as values to validate again (``record.rebuild``'s reading of a recipe)."""
    by_key = {s.key: s for s in specs}
    values: Dict[str, Any] = {}
    for key, value in (recipe.get("params") or {}).items():
        spec = by_key.get(key)
        if spec is not None and spec.type == "material" and isinstance(value, Mapping):
            value = value["material_id"]
        elif spec is not None and spec.type == "refs":
            value = [{"material_id": v["material_id"]} if "material_id" in v else v for v in value]
        values[key] = value
    if kind.seeded and recipe.get("seed") is not None:
        values["seed"] = recipe["seed"]
    return values


def _resume(kind: Optional[BuilderKind], out: Path, values: Any, ctx: Any, registry: Any) -> Dict[str, Any]:
    """BK61: the recipe and seed from job.json, no new values, the component versions unchanged; then the index
    repaired (a trailing partial line dropped, files without a line removed, the last file checked) and the first
    ``count`` candidates regenerated and compared with their lines before the job continues. Never asks the
    large-run question again (the job was confirmed when it started)."""
    job_file = out / JOB_FILE
    if not job_file.is_file():
        raise _refused(NO_JOB.format(out=out))
    try:
        job = read_job(out)
        recipe, rec, kind_id = job["recipe"], BuildRecord.from_dict(job["record"]), job["kind"]
        if job.get("schema") != JOB_SCHEMA or not isinstance(recipe, dict):
            raise ValueError(job.get("schema"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise _refused(OTHER_JOB.format(out=out)) from None
    if values:
        raise _refused(RESUME_VALUES.format(out=out), axis="values")
    if kind is not None and kind.id != kind_id:
        raise _refused(OTHER_JOB.format(out=out))
    try:
        kind = _enumerating(registry.get(kind_id))
    except UnknownKind:
        raise _refused(DRIFT.format(out=out, drift=f"{kind_id} (not in this MACE now)")) from None
    installed = record.components_of(kind)
    made = dict(recipe.get("components") or {})
    drift = [f"{n} {made[n]} ({installed.get(n, 'not installed')} now)" for n in sorted(made)
             if installed.get(n) != made[n]]
    drift += [f"no {n} ({installed[n]} now)" for n in sorted(installed) if n not in made]
    if drift:
        raise _refused(DRIFT.format(out=out, drift=", ".join(drift)))
    source = Structure.from_dict(job["source"]) if job.get("source") else None
    specs = registry.specs(kind)
    _, _, vals, seed = _validated(registry, kind, source, _recipe_values(recipe, specs, kind), "plan")
    # the index: a trailing partial line dropped, candidate files without a line removed, the last file checked
    index = out / INDEX_FILE
    raw = index.read_bytes() if index.is_file() else b""
    end = raw.rfind(b"\n") + 1
    try:
        lines = [json.loads(x.decode("utf-8")) for x in raw[:end].splitlines()]
    except ValueError:
        raise _refused(OTHER_JOB.format(out=out)) from None
    if end < len(raw):
        with open(index, "r+b") as fh:
            fh.truncate(end)
    keep = {str(line.get("file")) for line in lines}
    folder = out / CANDIDATES
    if folder.is_dir():
        for p in sorted(folder.iterdir()):
            # a candidate file has no sidecar (RB12): a file with one, or the sidecar, is a saved material
            saved = p.name.endswith(".build.json") or record.sidecar_path(p).is_file()
            if p.is_file() and f"{CANDIDATES}/{p.name}" not in keep and not saved:
                p.unlink()
    if lines:
        last = out / str(lines[-1].get("file"))
        if not last.is_file() or hashlib.sha256(last.read_bytes()).hexdigest() != lines[-1].get("sha256"):
            raise _refused(LAST_FILE.format(out=out))
    # BK59: the same stream again; each of the first ``count`` candidates must be its line's structure
    ctx = _CapWatch(ctx, _cap(vals))
    stream = _stream(kind, registry, source, vals, seed, ctx)
    tokens = _JobTokens()
    for i, line in enumerate(lines):
        ctx.check()
        item = next(stream, _END)
        if item is _END or structure_fingerprint(_pair(kind, item)[0]) != line.get("fingerprint"):
            raise _refused(STREAM_CHANGED.format(i=i))
        tokens.add(str(line["token"]))
    job["max_candidates"] = _cap(vals)
    job["folder"] = job_id(out)
    return _execute(out, job, kind, stream, ctx=ctx, tokens=tokens, base=rec.parent, count=len(lines))


# --- one candidate's record (BK66) ---------------------------------------------------------------------

def _index_lines(out: Path) -> Iterator[Dict[str, Any]]:
    index = Path(out) / INDEX_FILE
    if not index.is_file():
        return
    with open(index, "rb") as fh:
        for raw in fh:
            if not raw.endswith(b"\n"):
                break
            yield json.loads(raw.decode("utf-8"))


def _record_of(job: Mapping[str, Any], line: Mapping[str, Any]) -> BuildRecord:
    rec = BuildRecord.from_dict(job["record"])
    variant = line.get("variant")
    return dataclasses.replace(rec, variant=canonical_json(variant) if variant is not None else None,
                               provenance=rec.provenance + (("job", str(job["id"])), ("index", str(line["i"])),
                                                            ("fingerprint", str(line["fingerprint"])))
                               + ((("stored_artifact", str(line["sha256"])),)          # BK34: the stored file
                                  if any(k.id == job["kind"] and k.replay == "stored"
                                         for k in _registry(None).kinds(include_hidden=True)) else ()))


def candidate_record_at(out: Union[str, Path], i: int) -> BuildRecord:
    """BK66: candidate ``i``'s ``BuildRecord``: the job record with the candidate's ``variant`` and the provenance
    pairs ``("job", id)``, ``("index", i)``, ``("fingerprint", ...)`` appended (the class tag and the inherited
    license pairs are the job record's). Raises ``IndexError`` for a candidate the index does not have."""
    out = Path(out)
    job = json.loads((out / JOB_FILE).read_text(encoding="utf-8"))
    for line in _index_lines(out):
        if line.get("i") == i:
            return _record_of(job, line)
    raise IndexError(f"{out} has no candidate {i}")


def candidate_record(path: Union[str, Path]) -> Optional[BuildRecord]:
    """BK66: the record of the candidate file ``<out>/candidates/<token>.<ext>`` (its index line found by file
    name), or None when the file is not a listed candidate of a job folder."""
    path = Path(path)
    if path.parent.name != CANDIDATES:
        return None
    out = path.parent.parent
    try:
        job = json.loads((out / JOB_FILE).read_text(encoding="utf-8"))
        wanted = f"{CANDIDATES}/{path.name}"
        for line in _index_lines(out):
            if line.get("file") == wanted:
                return _record_of(job, line)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None
