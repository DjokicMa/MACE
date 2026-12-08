"""The class of a finished LAMMPS run (PL-C; LAMMPS.md L11 LK30, LC6).

``classify(out) -> (Outcome value, error class)``; the first matching row wins:

1. ``ERROR`` lines, matched as ``^ERROR(?: on proc \\d+)?: `` in ``<name>.log``, ``<name>.screen`` and the job log
   ``<name>-<jobid>.o`` (LC6: a rank other than 0 writes its text only to the screen output):
   ``MEMORY`` (``Failed to allocate``, src/memory.cpp:65; the SLURM ``OUT_OF_MEMORY`` half is the queue
   callback's), ``LOST_ATOMS`` (``Lost atoms: original <n> current <m>``, doc Errors_messages, src/thermo.cpp:488;
   no real output yet), ``BOND_MISSING`` (``(Bond|Angle|Dihedral|Improper) atoms ... missing``), ``INPUT_ERROR``
   (any other ``ERROR`` line). All failed.
2. Minimization (OPT, after ``Total wall time:``), by the last ``Stopping criterion = <text>`` (the strings of
   ``Min::stopstrings``, src/min.cpp:1057-1068) and X13's check ``fmax_atom <= ftol · (1 + 1e-9)`` with ``ftol``
   from the run's own ``minimize`` line (the user's value): ``MIN_CONVERGED`` (``force tolerance``,
   ``forces are zero``, or another criterion with the forces converged), ``MIN_LINESEARCH`` (``linesearch alpha is
   zero``, ``quadratic factors are zero``: completed with ``min_linesearch`` when the forces are converged, else
   failed), ``MIN_MAXITER`` (``max iterations``, ``max force evaluations``), ``MIN_STOPPED`` (any other criterion).
   In a box relaxation "the forces converged" also needs the box within the script's threshold (no
   ``box_relax_unconverged`` flag): the cell's degrees of freedom are not in fmax_atom.
3. ``COMPLETED`` (SP/MD): ``Total wall time:`` (``runtime.NORMAL_END``), the final block, and for MD the run
   block's last step equal to the script's ``run N``.
4. ``CRASHED`` (failed): OpenMPI's ``exited on signal <n>`` in the screen output or the job log, with no ``ERROR``
   line and no ``Total wall time:`` (the crash runs of the HPCC LAMMPS sessions; decided 2026-11-05).
   Other launchers' crash lines are not matched (``unknown``).
5. Otherwise ``("unknown", None)``: a truncated log (a killed run) is ``WALLTIME_HARD`` only through the queue
   callback's evidence (SLURM ``TIMEOUT`` or the job log's time-limit line), else ``UNKNOWN_END``. A missing run
   record, a record the reader cannot use (a missing key; a final dump without the record's atoms) or a log
   without the banner is ``unknown`` too, never an exception.

Flags (not classes, ``facts().raw["flags"]``): ``box_extent_warning`` for SP and OPT (in MD the warning is only
listed), ``lammps_warnings`` (unique, at most 20), ``box_relax_unconverged = {"max_dev_kbar": x}`` when the last
``MACE box relax:`` line is above the script's own threshold (B5 "c"), ``min_linesearch``.

Standard library only (CODES L6).
"""
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from mace.codes.lammps import read
from mace.codes.lammps.runtime import NORMAL_END

FTOL_SLACK = 1e-9                   # LK30: "≤ ftol" means ≤ ftol · (1 + 1e-9)
EXTENT_WARNING = "Bond/angle/dihedral extent > half of periodic box length"

_MEMORY = re.compile(r"Failed to allocate")
_LOST = re.compile(r"Lost atoms")
_BOND = re.compile(r"(Bond|Angle|Dihedral|Improper) atoms .* missing")
_SIGNAL = re.compile(r"(?m)exited on signal (\d+)")

CONVERGED = ("force tolerance", "forces are zero")
LINESEARCH = ("linesearch alpha is zero", "quadratic factors are zero")
MAXITER = ("max iterations", "max force evaluations")


def _error_class(lines) -> Optional[str]:
    for cls, pattern in (("MEMORY", _MEMORY), ("LOST_ATOMS", _LOST), ("BOND_MISSING", _BOND)):
        if any(pattern.search(line) for line in lines):
            return cls
    return "INPUT_ERROR" if lines else None


def _flags(run: "read.Run", kind: Optional[str]) -> Dict[str, Any]:
    parsed = run.parsed
    flags: Dict[str, Any] = {}
    warnings = parsed["warnings"]
    if warnings:
        flags["lammps_warnings"] = list(warnings)
    if kind in ("SP", "OPT") and any(w.startswith(EXTENT_WARNING) for w in warnings):
        flags["box_extent_warning"] = True
    devs, tol = parsed["box_relax_dev_bar"], read.box_relax_tol_bar(run.lmp)
    if devs and tol is not None and devs[-1] > tol:
        flags["box_relax_unconverged"] = {"max_dev_kbar": devs[-1] / 1000.0}
    return flags


def analyze(run: "read.Run") -> Dict[str, Any]:
    """``{"outcome", "error_class", "flags", "fmax_atom", "ftol"}`` of a run (the table above)."""
    def done(outcome, cls, flags=None, **extra):
        return {"outcome": outcome, "error_class": cls, "flags": flags or {}, **extra}

    log = run.log
    if not log or not read._BANNER.search(log[:65536]):
        return done("unknown", None)
    try:
        run.frame                   # the record, and every key the reader needs from it
    except ValueError:
        return done("unknown", None)
    parsed = run.parsed
    kind = run.kind
    flags = _flags(run, kind)
    errors = parsed["errors"] + [m.group(0).strip() for m in read._ERROR.finditer(run.screen)] \
        + [m.group(0).strip() for m in read._ERROR.finditer(run.job_log)]
    cls = _error_class(errors)
    if cls is not None:
        return done("failed", cls, flags)
    ended = NORMAL_END in read._upto_end(log)
    if ended and kind == "OPT" and parsed["stop_criterion"] is not None:
        criterion = parsed["stop_criterion"]
        try:
            fmax, ftol = run.fmax_atom(), read.ftol_of(run.lmp)
        except ValueError:          # the final dump does not hold the record's atoms
            return done("unknown", None, flags)
        converged = fmax is not None and ftol is not None and fmax <= ftol * (1 + FTOL_SLACK)
        # a symmetric crystal has zero atomic forces: a box relaxation above its threshold is not converged
        converged = converged and "box_relax_unconverged" not in flags
        extra = {"fmax_atom": fmax, "ftol": ftol}
        if criterion in CONVERGED:
            return done("completed", "MIN_CONVERGED", flags, **extra)
        if criterion in LINESEARCH:
            if converged:
                flags["min_linesearch"] = True
                return done("completed", "MIN_LINESEARCH", flags, **extra)
            return done("failed", "MIN_LINESEARCH", flags, **extra)
        if converged:
            return done("completed", "MIN_CONVERGED", flags, **extra)
        if criterion in MAXITER:
            return done("failed", "MIN_MAXITER", flags, **extra)
        return done("failed", "MIN_STOPPED", flags, **extra)
    if ended and kind in ("SP", "MD") and run.final_block() is not None:
        if kind == "SP":
            return done("completed", "COMPLETED", flags)
        block, steps = run.run_block(), read.run_steps(run.lmp)
        if block is not None and block["rows"] and steps is not None and read.last_value(block, "step") == steps:
            return done("completed", "COMPLETED", flags)
    if not ended and (_SIGNAL.search(run.screen) or _SIGNAL.search(run.job_log)):
        return done("failed", "CRASHED", flags)
    return done("unknown", None, flags)


def classify(out: Path) -> Tuple[str, Optional[str]]:
    """``(Outcome value, error class)`` of ``<name>.log`` (LK30)."""
    got = analyze(read.Run(out))
    return got["outcome"], got["error_class"]
