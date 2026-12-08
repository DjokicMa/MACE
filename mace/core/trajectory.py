"""Trajectories and frame selection (CORE contract §3; SPEC §5.2; decisions 45, 56).

A trajectory never crosses codes; only a chosen frame does (T2). ``TrajectoryRef`` points at the
code's own file, ``FrameSummary`` holds the per-frame thermo series (one stored JSON row), and
``select_frames`` picks the frame(s) a child run starts from: by default the representative frame
of the equilibrated part, found with MSER-5 (White 1997; White, Cobb & Spratt 2000).

Pure and deterministic; stdlib only (no numpy).
"""
import dataclasses
import hashlib
import math
import operator
import os
import re
from bisect import bisect_left
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from mace.core.identity import freeze
from mace.core.structure import PBC, Structure
from mace.core.units import series_unit

__all__ = ["TRAJ_FORMATS", "TrajectoryRef", "FrameSummary", "sha256_file", "kept_frames", "out_of_memory", "frame", "FrameRule",
           "FRAME_RULE_KINDS", "parse_frame_rule", "MSER_BATCH", "MSER_MIN_BATCHES", "mser_cut",
           "FRAME_METHODS", "FrameChoice", "select_frames"]

TRAJ_FORMATS = ("extxyz", "lammps-dump", "ase-traj", "xtc", "trr", "trg")
FRAME_RULE_KINDS = ("representative", "last", "index", "sample")
FRAME_METHODS = ("mser5", "user", "fallback_last", "none")
MSER_BATCH = 5
MSER_MIN_BATCHES = 4

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_ENERGY_SERIES = ("potential_energy_ev", "energy_ev")
_VOLUME_SERIES = "volume_a3"
_NO_SERIES = "(no usable energy series)"


def _is_int(x: Any) -> bool:
    return type(x) is int


def _finite_float(x: Any) -> bool:
    return type(x) is float and math.isfinite(x)


def _fallback_note(series: str) -> str:
    return ("no equilibrated part found in %s: the last frame is used; set the cut with "
            "--frame representative:d=<fraction>" % series)


def _no_series_note() -> str:
    return "no usable energy or volume series: the last frame is used"


# --- records ------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class TrajectoryRef:
    """The code's own trajectory file (T1); ``pbc`` is carried, never re-detected (I1)."""
    path: str
    fmt: str
    sha256: str
    n_frames: int
    time_ps: Tuple[float, float]
    stride_fs: float
    pbc: PBC
    variable_cell: bool
    code: str

    def __post_init__(self):
        if type(self.path) is not str or not self.path:
            raise ValueError("T1: path must be a non-empty string")
        if self.fmt not in TRAJ_FORMATS:
            raise ValueError("T1: fmt %r is not one of %s" % (self.fmt, ", ".join(TRAJ_FORMATS)))
        if type(self.sha256) is not str or not _HEX64.match(self.sha256):
            raise ValueError("T1: sha256 must be 64 lowercase hex digits")
        if not _is_int(self.n_frames) or self.n_frames < 1:
            raise ValueError("T1: n_frames must be an int >= 1, got %r" % (self.n_frames,))
        if (type(self.time_ps) is not tuple or len(self.time_ps) != 2
                or not all(_finite_float(t) for t in self.time_ps) or self.time_ps[1] < self.time_ps[0]):
            raise ValueError("T1: time_ps must be (first, last) floats with last >= first, got %r"
                             % (self.time_ps,))
        if not _finite_float(self.stride_fs) or self.stride_fs < 0:
            raise ValueError("T1: stride_fs must be a float >= 0, got %r" % (self.stride_fs,))
        if self.n_frames > 1 and self.stride_fs <= 0:
            raise ValueError("T1: stride_fs must be > 0 when n_frames > 1")
        if type(self.pbc) is not tuple or len(self.pbc) != 3 or not all(type(b) is bool for b in self.pbc):
            raise ValueError("T1: pbc must be a tuple of 3 bools, got %r" % (self.pbc,))
        if type(self.variable_cell) is not bool:
            raise ValueError("T1: variable_cell must be a bool")
        if type(self.code) is not str or not self.code:
            raise ValueError("T1: code must be a non-empty string")

    def to_dict(self) -> Dict[str, Any]:
        return {"path": self.path, "fmt": self.fmt, "sha256": self.sha256, "n_frames": self.n_frames,
                "time_ps": list(self.time_ps), "stride_fs": self.stride_fs, "pbc": list(self.pbc),
                "variable_cell": self.variable_cell, "code": self.code}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TrajectoryRef":
        return cls(path=os.fspath(d["path"]), fmt=str(d["fmt"]), sha256=str(d["sha256"]),
                   n_frames=operator.index(d["n_frames"]), time_ps=tuple(float(t) for t in d["time_ps"]),
                   stride_fs=float(d["stride_fs"]), pbc=tuple(bool(b) for b in d["pbc"]),
                   variable_cell=bool(d["variable_cell"]), code=str(d["code"]))


@dataclasses.dataclass(frozen=True)
class FrameSummary:
    """Per-frame thermo series of one trajectory (T3); unhashable (holds a mapping)."""
    time_ps: Tuple[float, ...]
    series: Mapping[str, Tuple[float, ...]]

    def __post_init__(self):
        if type(self.time_ps) is not tuple or not all(_finite_float(t) for t in self.time_ps):
            raise ValueError("T3: time_ps must be a tuple of finite floats")
        if not isinstance(self.series, Mapping):
            raise ValueError("T3: series must be a mapping")
        object.__setattr__(self, "series", freeze(self.series))
        n = len(self.time_ps)
        for key, values in self.series.items():
            try:
                series_unit(key)
            except ValueError:
                raise ValueError("T3: series key %r has no unit suffix (core.units.SERIES_UNITS)"
                                 % (key,)) from None
            if len(values) != n or not all(_finite_float(v) for v in values):
                raise ValueError("T3: series %r must hold %d finite floats" % (key, n))

    def to_dict(self) -> Dict[str, Any]:
        return {"time_ps": list(self.time_ps),
                "series": {k: list(v) for k, v in self.series.items()}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FrameSummary":
        return cls(time_ps=tuple(float(t) for t in d["time_ps"]),
                   series={str(k): tuple(float(x) for x in v) for k, v in d["series"].items()})


def sha256_file(path, chunk: int = 1 << 20) -> str:
    """sha256 hex of a file, read in chunks (never whole)."""
    h = hashlib.sha256()
    with open(os.fspath(path), "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def kept_frames(n: int, every: int) -> List[int]:
    """The frames a reader keeps of ``n`` when it keeps every ``every``-th from the first: ``range(0, n, every)``
    and the last frame (``n - 1``) when that range does not hold it, so a run's last frame is always shown."""
    every = max(1, int(every))
    kept = list(range(0, n, every))
    if n > 0 and (n - 1) % every:
        kept.append(n - 1)
    return kept


def file_size_text(size: int) -> str:
    """A file's size in decimal units, three figures: "65.9 MB", "659 MB", "1.98 GB"."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if size >= scale:
            return f"{size / scale:.3g} {unit}"
    return f"{size} bytes"


def out_of_memory(path, atoms: Optional[int] = None) -> str:
    """The sentence for a trajectory this machine ran out of memory reading: its frames (``atoms`` None), or one
    frame of ``atoms`` atoms."""
    name = os.path.basename(os.fspath(path))
    if atoms is not None:
        return f"{name}: one frame of {atoms:,} atoms is more than this machine's memory holds"
    try:
        size = file_size_text(os.path.getsize(os.fspath(path)))
    except OSError:
        size = "its size unknown"
    return (f"{name} ({size}) could not be read: this machine ran out of memory while reading it. Read fewer frames "
            "at once: a larger Every, or mace animate --every.")


def _normalize_index(n: int, index: int) -> int:
    if not _is_int(index):
        raise TypeError("frame index must be an int, got %r" % (index,))
    i = index + n if index < 0 else index
    if not 0 <= i < n:
        raise IndexError("frame index %d is out of range for %d frames (valid: %d to %d)"
                         % (index, n, -n, n - 1))
    return i


def frame(ref: TrajectoryRef, index: int,
          reader: Callable[[TrajectoryRef, int], Structure]) -> Structure:
    """One frame as a ``Structure`` (T2): index normalized, the code's reader called, ``pbc`` checked,
    and ``frame``/``trajectory_sha256``/``code`` provenance appended."""
    i = _normalize_index(ref.n_frames, index)
    s = reader(ref, i)
    if s.pbc != ref.pbc:
        raise ValueError("T2: reader changed pbc (%s, trajectory %s)" % (s.pbc, ref.pbc))
    return s.with_provenance(("frame", str(i)), ("trajectory_sha256", ref.sha256), ("code", ref.code))


# --- frame rules --------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class FrameRule:
    """Which frame(s) of a trajectory a child run starts from (decision 45)."""
    kind: str
    index: Optional[int] = None
    count: Optional[int] = None
    discard_fraction: Optional[float] = None

    def __post_init__(self):
        if self.kind not in FRAME_RULE_KINDS:
            raise ValueError("FrameRule: kind %r is not one of %s" % (self.kind, ", ".join(FRAME_RULE_KINDS)))
        if self.kind == "index":
            if not _is_int(self.index):
                raise ValueError("FrameRule: kind 'index' needs an int index")
        elif self.index is not None:
            raise ValueError("FrameRule: index is only for kind 'index'")
        if self.kind == "sample":
            if not (_is_int(self.count) and self.count >= 1):
                raise ValueError("FrameRule: kind 'sample' needs count >= 1")
        elif self.count is not None:
            raise ValueError("FrameRule: count is only for kind 'sample'")
        if self.discard_fraction is not None:
            if self.kind not in ("representative", "sample"):
                raise ValueError("FrameRule: discard_fraction is only for 'representative' and 'sample'")
            if not (_finite_float(self.discard_fraction) and 0.0 <= self.discard_fraction < 1.0):
                raise ValueError("FrameRule: discard_fraction must be a float with 0 <= d < 1, got %r"
                                 % (self.discard_fraction,))

    def text(self) -> str:
        d = "" if self.discard_fraction is None else ":d=%r" % self.discard_fraction
        if self.kind == "representative":
            return "representative" + d
        if self.kind == "last":
            return "last"
        if self.kind == "index":
            return str(self.index)
        return "sample:%d%s" % (self.count, d)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"kind": self.kind}
        for name in ("index", "count", "discard_fraction"):
            if getattr(self, name) is not None:
                out[name] = getattr(self, name)
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FrameRule":
        f = d.get("discard_fraction")
        return cls(kind=str(d["kind"]),
                   index=None if d.get("index") is None else operator.index(d["index"]),
                   count=None if d.get("count") is None else operator.index(d["count"]),
                   discard_fraction=None if f is None else float(f))


_FORMS = ('"representative", "representative:d=F", "last", a frame number N (negative counts from '
          'the end), "sample:K" or "sample:K:d=F" (K >= 1, 0 <= F < 1)')
_RULE_RE = re.compile(r"^(?:(?P<rep>representative)|(?P<last>last)|(?P<idx>[+-]?\d+)"
                      r"|sample:(?P<k>\d+))(?::d=(?P<d>[0-9.eE+-]+))?$")


def parse_frame_rule(text: str) -> FrameRule:
    """The ``FrameRule`` of a ``--frame`` text; inverse of ``FrameRule.text``."""
    m = _RULE_RE.match(text.strip()) if isinstance(text, str) else None
    bad = ValueError("frame rule %r is not valid; use %s" % (text, _FORMS))
    if not m or (m.group("d") is not None and (m.group("last") or m.group("idx"))):
        raise bad
    d = None
    if m.group("d") is not None:
        try:
            d = float(m.group("d"))
        except ValueError:
            raise bad from None
    try:
        if m.group("rep"):
            return FrameRule("representative", discard_fraction=d)
        if m.group("last"):
            return FrameRule("last")
        if m.group("idx") is not None:
            return FrameRule("index", index=int(m.group("idx")))
        return FrameRule("sample", count=int(m.group("k")), discard_fraction=d)
    except ValueError:
        raise bad from None


# --- MSER-5 -------------------------------------------------------------------------------------

def _batch_means(values: Sequence[float], batch: int) -> Tuple[List[float], int]:
    n = len(values)
    nb = n // batch
    rem = n - batch * nb
    means = [math.fsum(values[rem + j * batch: rem + (j + 1) * batch]) / batch for j in range(nb)]
    return means, rem


def _mser_values(values: Sequence[float], batch: int = MSER_BATCH) -> List[float]:
    """``MSER(k)`` for ``k = 0 .. floor(nb / 2)`` over the batch means (CORE §3.2)."""
    y, _ = _batch_means(values, batch)
    nb = len(y)
    out = []
    for k in range(nb // 2 + 1):
        tail = y[k:]
        mean = math.fsum(tail) / len(tail)
        out.append(math.fsum((v - mean) ** 2 for v in tail) / (nb - k) ** 2)
    return out


def mser_cut(values: Sequence[float], *, batch: int = MSER_BATCH,
             min_batches: int = MSER_MIN_BATCHES) -> Optional[int]:
    """Number of leading values to discard as equilibration, or None when none is found.

    None when there are fewer than ``min_batches`` batches (default ``MSER_MIN_BATCHES``), or when the
    minimum of ``MSER(k)`` sits at the search limit ``k = floor(nb / 2)`` (the second half is still drifting).
    """
    if not _is_int(batch) or batch < 1:
        raise ValueError("batch must be an int >= 1")
    if not _is_int(min_batches) or min_batches < 1:
        raise ValueError("min_batches must be an int >= 1")
    nb = len(values) // batch
    if nb < min_batches:
        return None
    mser = _mser_values(values, batch)
    best = 0
    for k in range(1, len(mser)):
        if mser[k] < mser[best]:
            best = k
    if best == nb // 2:
        return None
    return batch * best + (len(values) - batch * nb)


# --- frame choice -------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class FrameChoice:
    """The frames chosen by a rule and why (recorded per child run); unhashable (``stats``)."""
    rule: FrameRule
    indices: Tuple[int, ...]
    discarded: int
    method: str
    stats: Mapping[str, float]
    notes: Tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.rule, FrameRule):
            raise ValueError("FrameChoice: rule must be a FrameRule")
        if (type(self.indices) is not tuple or not self.indices
                or not all(_is_int(i) and i >= 0 for i in self.indices)
                or list(self.indices) != sorted(set(self.indices))):
            raise ValueError("FrameChoice: indices must be a non-empty ascending tuple of ints >= 0")
        if not _is_int(self.discarded) or self.discarded < 0:
            raise ValueError("FrameChoice: discarded must be an int >= 0")
        if self.method not in FRAME_METHODS:
            raise ValueError("FrameChoice: method %r is not one of %s" % (self.method, ", ".join(FRAME_METHODS)))
        if not isinstance(self.stats, Mapping):
            raise ValueError("FrameChoice: stats must be a mapping")
        object.__setattr__(self, "stats", freeze(self.stats))
        if not all(type(k) is str and _finite_float(v) for k, v in self.stats.items()):
            raise ValueError("FrameChoice: stats must map names to finite floats")
        if type(self.notes) is not tuple or not all(type(n) is str for n in self.notes):
            raise ValueError("FrameChoice: notes must be a tuple of strings")

    def as_provenance(self, i: int) -> Tuple[Tuple[str, str], ...]:
        return (("frame", str(i)), ("frame_rule", self.rule.text()), ("frame_method", self.method),
                ("frame_discarded", str(self.discarded)))

    def to_dict(self) -> Dict[str, Any]:
        return {"rule": self.rule.to_dict(), "indices": list(self.indices), "discarded": self.discarded,
                "method": self.method, "stats": dict(self.stats), "notes": list(self.notes)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FrameChoice":
        return cls(rule=FrameRule.from_dict(d["rule"]), indices=tuple(operator.index(i) for i in d["indices"]),
                   discarded=operator.index(d["discarded"]), method=str(d["method"]),
                   stats={str(k): float(v) for k, v in d.get("stats", {}).items()},
                   notes=tuple(str(n) for n in d.get("notes", ())))


def _aligned_series(ref: TrajectoryRef, summary: FrameSummary) -> Dict[str, List[float]]:
    """The used series (energy, then volume for variable-cell runs), one value per frame."""
    names = []
    for name in _ENERGY_SERIES:
        if name in summary.series:
            names.append(name)
            break
    if ref.variable_cell and _VOLUME_SERIES in summary.series:
        names.append(_VOLUME_SERIES)
    if not names:
        return {}
    order = sorted(range(len(summary.time_ps)), key=lambda r: (summary.time_ps[r], r))
    times = [summary.time_ps[r] for r in order]
    tol = ref.stride_fs / 2000.0
    rows = []
    for i in range(ref.n_frames):
        t = ref.time_ps[0] + i * ref.stride_fs / 1000.0
        pos = bisect_left(times, t)
        best = None
        for cand in (pos - 1, pos):
            if 0 <= cand < len(times):
                if best is None or abs(times[cand] - t) < abs(times[best] - t):
                    best = cand
        if best is None or abs(times[best] - t) > tol * (1 + 1e-9) + 1e-12:
            raise ValueError("frame %d has no thermo row" % i)
        rows.append(order[best])
    out = {}
    for name in names:
        values = [summary.series[name][r] for r in rows]
        if any(v != values[0] for v in values):
            out[name] = values
    return out


def _kept_stats(series: Dict[str, List[float]], cut: int) -> Tuple[Dict[str, float], Dict[str, float]]:
    means, stds = {}, {}
    for name, values in series.items():
        kept = values[cut:]
        mean = math.fsum(kept) / len(kept)
        means[name] = mean
        stds[name] = math.sqrt(math.fsum((v - mean) ** 2 for v in kept) / len(kept))
    return means, stds


def _sample(p: Sequence[int], k: int) -> Tuple[int, ...]:
    m = len(p)
    if k >= m:
        return tuple(p)
    return tuple(p[(2 * j + 1) * m // (2 * k)] for j in range(k))


def select_frames(ref: TrajectoryRef, summary: Optional[FrameSummary], rule: FrameRule) -> FrameChoice:
    """The frame(s) ``rule`` picks from ``ref`` (CORE §3.2); pure and deterministic."""
    n = ref.n_frames
    if rule.kind == "last":
        return FrameChoice(rule, (n - 1,), 0, "none", {})
    if rule.kind == "index":
        return FrameChoice(rule, (_normalize_index(n, rule.index),), 0, "none", {})

    user = rule.discard_fraction is not None
    series = _aligned_series(ref, summary) if summary is not None else {}
    cut: Optional[int]
    drifting = []
    if user:
        cut = int(math.floor(rule.discard_fraction * n))
    elif series:
        cuts = {name: mser_cut(values) for name, values in series.items()}
        drifting = [name for name, c in cuts.items() if c is None]
        cut = None if drifting else max(cuts.values())
    else:
        cut = None
    if rule.kind == "representative" and not series:
        cut = None
        drifting = []

    if cut is None:
        if rule.kind == "representative":
            note = _fallback_note(", ".join(drifting)) if drifting else _no_series_note()
            return FrameChoice(rule, (n - 1,), 0, "fallback_last", {}, (note,))
        note = _fallback_note(", ".join(drifting) if drifting else _NO_SERIES)
        start = n // 2
        return FrameChoice(rule, _sample(range(start, n), rule.count), start, "fallback_last", {}, (note,))

    method = "user" if user else "mser5"
    means, stds = _kept_stats(series, cut) if series else ({}, {})
    if rule.kind == "sample":
        return FrameChoice(rule, _sample(range(cut, n), rule.count), cut, method, means)
    best, best_score = None, None
    for i in range(cut, n):
        score = 0.0
        for name, values in series.items():
            if stds[name] > 0:
                score += ((values[i] - means[name]) / stds[name]) ** 2
        if best_score is None or score < best_score:
            best, best_score = i, score
    return FrameChoice(rule, (best,), cut, method, means)
