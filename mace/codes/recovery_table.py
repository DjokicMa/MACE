"""The recovery table of a code that is not CRYSTAL (CODES §4 ``recovery_handlers``; QE.md Q13, LAMMPS.md LK31).

A code's ``recovery_handlers()`` returns ``{error class: CodeHandler}`` for the classes it has an action for;
every other class is a stop with the code's ``STOPS[class]`` text, else "never retried". A handler gets the run
(``RunHandle``), its ``RunFacts``, the attempt number and its options (the table's defaults with the user's
``codes:`` overrides of recovery_config.yaml, decision 58) and returns a ``CodeRecovery``: the new input or a stop
reason, the change it made, and the paths the dispatcher (``mace.recovery.code_recovery``) removes afterwards. A
handler never deletes anything.

The standard library and ``mace.core`` only.
"""
import dataclasses
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple

from mace.core.identity import canonical_json

NEVER_RETRIED = "{cls} is never retried automatically"
_PREV = re.compile(r"\.prev(\d+)$")
_RUN_DIR = re.compile(r"^run-(?:local-)?\d+$")


@dataclasses.dataclass(frozen=True)
class CodeRecovery:
    """What a handler decided: exactly one of ``input`` (the new input, written) and ``stop`` (why not)."""
    input: Optional[Path] = None
    stop: Optional[str] = None
    change: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    remove: Tuple[Path, ...] = ()
    prev: Optional[int] = None

    def __post_init__(self):
        if (self.input is None) == (self.stop is None):
            raise ValueError("CodeRecovery: exactly one of input and stop")


@dataclasses.dataclass(frozen=True)
class CodeHandler:
    """One row of a code's table: the classes it takes, its cap (attempts per lineage), the fix in words, the
    function and its default options."""
    name: str
    classes: Tuple[str, ...]
    cap: int
    fix: str
    fn: Callable[..., CodeRecovery]
    options: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __call__(self, run, facts, attempt: int, *, options: Optional[Mapping[str, Any]] = None) -> CodeRecovery:
        return self.fn(run, facts, attempt, options=dict(self.options, **dict(options or {})))


def stop_text(stops: Mapping[str, str], cls: Optional[str]) -> str:
    return stops.get(cls or "") or NEVER_RETRIED.format(cls=cls or "this end")


def prev_index(folder: Path, stem: str, suffixes: Iterable[str]) -> int:
    """1 + the largest ``N`` of any ``<stem><suffix>.prev<N>`` in ``folder`` (1 when there is none)."""
    top = 0
    for suffix in suffixes:
        for p in Path(folder).glob(_glob_escape(stem + suffix) + ".prev*"):
            m = _PREV.search(p.name)
            if m and p.name[:m.start()] == stem + suffix:
                top = max(top, int(m.group(1)))
    return top + 1


def _glob_escape(text: str) -> str:
    return re.sub(r"([*?\[])", r"[\1]", text)


def rename_prev(folder: Path, stem: str, suffixes: Iterable[str], n: int) -> Dict[str, str]:
    """Each existing ``<stem><suffix>`` renamed ``<stem><suffix>.prev<n>``; ``{old path: new path}``."""
    moved = {}
    for suffix in suffixes:
        src = Path(folder) / (stem + suffix)
        if src.is_file():
            dst = src.with_name(src.name + ".prev%d" % n)
            src.rename(dst)
            moved[str(src)] = str(dst)
    return moved


def scratch_record(work: Path, job: str) -> Path:
    return Path(work) / (".%s.scratch" % job)


def scratch_run_dir(work: Path, job: str, notes=None) -> Optional[Path]:
    """The run directory ``.<job>.scratch`` names, only when it exists, is a directory, ends in
    ``<job>/run-<digits>`` (or ``run-local-<digits>``, the job templates' name) and is neither the run folder
    nor one of its parents; else None (with one note when a record was there)."""
    rec = scratch_record(work, job)
    if not rec.is_file():
        return None
    try:
        text = rec.read_text(errors="replace").strip()
    except OSError:
        text = ""
    path = Path(text) if text else None
    work = Path(work).resolve()
    ok = (path is not None and path.is_absolute() and path.is_dir() and _RUN_DIR.match(path.name)
          and path.parent.name == job)
    if ok:
        real = path.resolve()
        ok = real != work and real not in work.parents
    if not ok:
        if notes is not None:
            notes.append("%s names %s, which is not a run directory of %s: it is left alone"
                         % (rec.name, text or "nothing", job))
        return None
    return path


def record(sidecar: Path, code: str, entry: Mapping[str, Any]) -> bool:
    """``entry`` appended to the sidecar's ``run[<code>]["recovery"]`` list (register_run carries it into the new
    row's settings). False when there is no readable sidecar. The input the recovery just wrote is MACE's: each
    ``run.inputs`` hash whose file's ``.prev<N>`` (``entry["prev"]``) still has it is set to the new file's, so the
    restart is not read as hand-edited; a file edited before, or a ``.prev<N>`` that is gone, keeps the old hash
    (work order D6)."""
    try:
        data = json.loads(Path(sidecar).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    run = data.setdefault("run", {})
    own = run.setdefault(code, {}) if isinstance(run, dict) else None
    if not isinstance(own, dict):
        return False
    own.setdefault("recovery", []).append(dict(entry))
    import hashlib
    prev = entry.get("prev")
    job = Path(sidecar).name[:-len(".mace.json")] if Path(sidecar).name.endswith(".mace.json") else None
    for e in run.get("inputs") or []:
        if isinstance(e, dict) and isinstance(e.get("file"), str) and isinstance(prev, int) and job:
            new = Path(sidecar).with_name(job + Path(e["file"]).suffix)        # the input under the run's name
            try:
                if hashlib.sha256(new.with_name(f"{new.name}.prev{prev}").read_bytes()).hexdigest() == e.get("sha256"):
                    e["sha256"] = hashlib.sha256(new.read_bytes()).hexdigest()
            except OSError:
                pass
    Path(sidecar).write_text(canonical_json(data), encoding="utf-8")
    return True
