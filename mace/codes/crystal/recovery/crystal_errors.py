"""The one classification of a failed CRYSTAL run's output.

completion_checker (its bucket folders), the recovery detector and the queue
manager (whose error type picks the recovery handler) all read the error
lines through this table, so one output gets one class everywhere.

The classes are tried in the order below, each over the whole output, and the
first class with a matching line wins - not the first matching line. An OOM
kill comes first: mpirun prints its BAD TERMINATION banner just before
"KILLED BY SIGNAL: 9", and the banner alone is only a generic runtime error.
CRYSTAL's own errors come next ("ERROR **** ZERO **** FERMI ENERGY NOT IN
INTERVAL" is followed by the MPI_Abort it causes), and the generic MPI, SLURM
and Fortran runtime lines come last. One class is decided from the whole
output, not from a line: the HSE-type screened-hybrid crash on an
odd-electron open-shell system (mace.recovery.screened_hybrid), checked
before the memory lines its crashing ranks print.

Each class names the error type the queue manager records (the key of the
recovery handler in recovery_config.yaml), the completion_checker bucket and,
when no handler exists for it, why the run is not recovered automatically.
Matching is case-insensitive.
"""

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple, Union

try:
    from mace.recovery import screened_hybrid
except ImportError:
    # loaded by path where the mace package cannot be imported (see
    # mace/utils/crystal_errors.py): screened_hybrid.py is standard library
    # only too, so it is loaded by path from mace/recovery
    import importlib.util as _ilu
    from pathlib import Path as _Path
    _spec = _ilu.spec_from_file_location(
        "_mace_screened_hybrid", _Path(__file__).resolve().parents[3] / "recovery" / "screened_hybrid.py")
    screened_hybrid = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(screened_hybrid)


@dataclass(frozen=True)
class ErrorClass:
    key: str
    patterns: Tuple[str, ...]
    error_type: str          # queue manager / recovery-config name
    bucket: str              # completion_checker category
    description: str
    no_recovery: str = ""    # why there is no automatic recovery ("" = there is one)


ERROR_CLASSES: Tuple[ErrorClass, ...] = (
    # Written by the job script's scratch guard before CRYSTAL runs.
    ErrorClass("scratch", ("no writable scratch directory",), "scratch_error", "scratch",
               "No writable scratch directory (CRYSTAL not run)",
               "a person has to make a scratch or submit directory writable"),
    # An HSE-type screened hybrid on an odd-electron open-shell system: the
    # SCF blows up and the ranks die by signal, lines the oom and segfault
    # classes below would take. No line pattern: WHOLE_OUTPUT_CHECKS decides
    # it (gate A7, P7_PARITY.md row 6).
    ErrorClass("screened_hybrid_odd", (), screened_hybrid.ERROR_TYPE, "screened_hybrid_odd",
               "HSE-type hybrid crash on an odd-electron open-shell system (change the functional)",
               "more memory cannot help; the functional is the user's to change"),
    # The same crash on an even-electron, high-spin state (a ferromagnetic
    # CrI3 layer at HSEsol-3c): decided from the whole output too.
    ErrorClass("screened_hybrid_spin", (), screened_hybrid.SPIN_ERROR_TYPE, "screened_hybrid_spin",
               "HSE-type hybrid crash on a high-spin open-shell state (change the functional)",
               "more memory cannot help; the functional is the user's to change"),
    # The OOM killer: SLURM's handler line, or MPI reporting a rank SIGKILLed
    # (job 12091685: SLURM still recorded COMPLETED).
    ErrorClass("oom", ("out-of-memory handler", "KILLED BY SIGNAL: 9", "INSUFFICIENT MEMORY",
                       "OUT OF MEMORY", "MEMORY ALLOCATION"),
               "memory_error", "memory", "Out of memory error"),
    ErrorClass("time_limit", ("DUE TO TIME LIMIT", "TIME LIMIT EXCEEDED"),
               "timeout_error", "time", "Time limit exceeded"),
    ErrorClass("disk", ("error during write", "DISK FULL", "NO SPACE LEFT", "DISK QUOTA EXCEEDED"),
               "disk_space_error", "quota", "Disk quota/write error"),
    # OPTGEOM MAXCYCLE reached; the MPI_Abort after it is no runtime error.
    ErrorClass("opt_unconverged", ("OPT END - FAILED",), "opt_unconverged_error",
               "opt_unconverged", "Geometry optimization not converged (OPT END - FAILED)"),
    # SCF divergence: TOO MANY CYCLES, or a blow-up ending in the Fermi stop
    # (diamond + B3LYP-D3 after 206 cycles).
    ErrorClass("scf", ("TOO MANY CYCLES", "SCF NOT CONVERGED", "CONVERGENCE NOT ACHIEVED",
                       "FERMI ENERGY NOT IN INTERVAL"),
               "convergence_error", "too_many_scf", "SCF convergence failure"),
    # "DISTANCE BETWEEN ATOMS n m TOO SMALL" + "ERROR **** NEIGHB ****"
    ErrorClass("atoms_too_close", ("**** NEIGHB ****", "ATOMS TOO CLOSE",
                                   "SMALL DISTANCE BETWEEN ATOMS"),
               "geometry_error", "geometry_small_dist", "Geometry error (atoms too close)",
               "the geometry has to be fixed (or SMALLDIST set) by a person"),
    ErrorClass("shrink", ("ANISOTROPIC SHRINKING FACTOR", "SHRINK FACTOR TOO SMALL",
                          "TOO SMALL SHRINK FACTOR"),
               "shrink_error", "shrink_error", "SHRINK parameter error"),
    ErrorClass("linear_basis", ("BASIS SET LINEARLY DEPENDENT",), "basis_error", "linear_basis",
               "Linear dependency in basis set",
               "the basis set or geometry has to be changed by a person"),
    ErrorClass("geometry_failed", ("GEOMETRY OPTIMIZATION FAILED",), "geometry_error", "potential",
               "Geometry optimization failed",
               "the geometry has to be checked by a person"),
    # ("Permission denied" alone is not matched: a cp or rm warning in a
    # finished run's output says it too.)
    ErrorClass("io", ("I/O ERROR",), "io_error", "potential",
               "Input/output error",
               "file permissions or paths have to be fixed by a person"),
    # A crash with no cause of its own; the recovery treats it as memory.
    ErrorClass("segfault", ("segmentation fault",), "memory_error", "potential",
               "Segmentation fault/runtime error"),
    # Generic MPI / SLURM / Fortran runtime lines: what stopped the run is
    # not in them (the queue manager reads CRYSTAL's fort.87 for it).
    ErrorClass("runtime", ("=   bad termination of", "abort(1) on node", "srun: error:",
                           "slurmstepd: error: ***", "forrtl: error (78):",
                           "Stack trace terminated abnormally."),
               "system_error", "potential", "Segmentation fault/runtime error",
               "the output names no cause; check CRYSTAL's fort.87 or run the deck serially"),
)

BY_KEY = {c.key: c for c in ERROR_CLASSES}

# The classes decided from the whole output by a function (its reason, or
# None), in their place of the priority order.
WHOLE_OUTPUT_CHECKS = {"screened_hybrid_odd": screened_hybrid.odd_electron_crash,
                       "screened_hybrid_spin": screened_hybrid.high_spin_crash}


@dataclass(frozen=True)
class Match:
    cls: ErrorClass
    pattern: str
    line: str

    def __getattr__(self, name):
        return getattr(self.cls, name)


def classify(text: Union[str, Iterable[str]],
             classes: Iterable[ErrorClass] = ERROR_CLASSES) -> Optional[Match]:
    """The highest-priority class with a line in ``text`` (a string or its
    lines), with the pattern and the first line it matched; None if none."""
    if isinstance(text, str) and text.isascii():
        return _classify_ascii(text, classes)
    lines = text.splitlines() if isinstance(text, str) else list(text)
    lowered = [l.lower() for l in lines]
    for cls in classes:
        found = _whole_output_match(cls, text, lines)
        if found:
            return found
        for pattern in cls.patterns:
            p = pattern.lower()
            for raw, low in zip(lines, lowered):
                if p in low:
                    return Match(cls, pattern, raw.strip())
    return None


def _whole_output_match(cls: ErrorClass, text, lines) -> Optional[Match]:
    """A Match for a class of WHOLE_OUTPUT_CHECKS whose check finds ``text``
    (a string, or the output's ``lines``), its pattern the class key and its
    line the check's reason; None otherwise."""
    check = WHOLE_OUTPUT_CHECKS.get(cls.key)
    if check is None:
        return None
    whole = text if isinstance(text, str) else "\n".join(l.rstrip("\n") for l in lines)
    reason = check(whole)
    return Match(cls, cls.key, reason) if reason else None


# What str.splitlines splits an ASCII text at.
_ASCII_BREAKS = frozenset('\n\r\x0b\x0c\x1c\x1d\x1e')


def _classify_ascii(text: str, classes: Iterable[ErrorClass]) -> Optional[Match]:
    """classify for an ASCII string, without lowering it line by line: ASCII
    lower-casing is per character, so a pattern holding no line break is in
    some lowered line exactly when it is in the lowered text. Only a pattern
    that is there (or holds a break) is looked for line by line, as before."""
    low = text.lower()
    lines = None
    for cls in classes:
        found = _whole_output_match(cls, text, None)
        if found:
            return found
        for pattern in cls.patterns:
            p = pattern.lower()
            if p not in low and _ASCII_BREAKS.isdisjoint(p):
                continue
            if lines is None:
                lines = text.splitlines()
            for raw in lines:
                if p in raw.lower():
                    return Match(cls, pattern, raw.strip())
    return None


def bucket_patterns(order: Iterable[str]) -> dict:
    """{completion_checker bucket: [patterns]} in the bucket order given."""
    out = {b: [] for b in order}
    for cls in ERROR_CLASSES:
        out.setdefault(cls.bucket, []).extend(cls.patterns)
    return out
