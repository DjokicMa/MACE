"""Pre-flight validation: let CRYSTAL itself vet a .d12 before it costs a job.

MACE can write a deck that is structurally perfect and still unrunnable — the
measured case is a hexagonal SLAB carrying the 3D space-group number 191 in the
record CRYSTAL reads as a *layer* group (valid range 1-80). That deck MPI_Aborts
right after the title without writing any fort.87, so MACE's fort.87-based error
classification sees nothing at all. Nothing short of running CRYSTAL catches it.

The cheap way to run CRYSTAL without running the calculation is TESTPDIM
(manual page 129, "The program stops after processing of the full input (all
four input blocks) and performing symmetry analysis. The size of the Fock/KS
and density matrices in direct space is printed. No input data are required.").
It is a block-3 keyword (manual keyword index: "TESTPDIM / stop after symmetry
analysis"), and the manual's own advice for a full neighborhood analysis is
"a complete input deck must be read in (blocks 1-3), and the keyword TESTPDIM
inserted in block 3, to stop execution after the symmetry analysis."

Crucially TESTPDIM stops *after* the basis is loaded, so it also catches a basis
that has no functions for one of the deck's elements. Measured on CRYSTAL23: a
good deck finishes in ~2 s and prints "TESTPDIM TEST - SIZE OF DENSITY MATRIX
EVALUATED"; a deck whose basis lacks the element still reports
"ERROR **** LoadBa **** UNIT CELL NOT NEUTRAL" in ~1 s.

Design rules this module holds to:

* The user's deck is never modified. TESTPDIM is inserted into a copy written
  to a throwaway directory, mirroring how submitcrystal23.sh copies
  ``$DIR/$JOB.d12`` to ``$scratch/$JOB/INPUT``.
* Silence is never success. A run is a PASS only if the TESTPDIM completion
  marker is actually present in out.txt. Anything else is a FAIL or an ERROR.
* "This deck is bad" (FAIL) and "this deck could not be checked" (ERROR) are
  different answers with different exit codes, and are never conflated.
* A structure-only run never reports PASS. It reports SKIPPED, labeled
  "structural check only: CRYSTAL was not run", so it cannot read as
  reassurance about a deck CRYSTAL never saw.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

try:
    from mace.submission.external_geometry import fort34_source, missing_fort34_message
except ImportError:  # run as a script from mace/submission/
    from external_geometry import fort34_source, missing_fort34_message

# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------
PASS = "pass"
FAIL = "fail"
ERROR = "error"
SKIPPED = "skipped"

#: A SKIPPED deck's reason and the title of its group: the words of MCP deck_preflight's verdict for
#: static_only (mace/mcp_server/tools/setup.py STATIC_VERDICT)
STATIC_ONLY = "structural check only: CRYSTAL was not run"

#: Block-3 record that stops CRYSTAL after the symmetry analysis (manual p.129).
TESTPDIM_RECORD = "TESTPDIM"

#: The distinctive part of the line CRYSTAL23 prints when TESTPDIM completes.
#: Measured verbatim this session: "TESTPDIM TEST - SIZE OF DENSITY MATRIX
#: EVALUATED". Only the trailing phrase is matched so that a change in how the
#: "TESTPDIM TEST -" prefix is spaced/dashed cannot turn a good deck into a
#: FAIL. This string appears nowhere in the ~12 GB test/ corpus of ordinary
#: CRYSTAL outputs, so it cannot collide with normal SCF output.
SUCCESS_MARKER = "SIZE OF DENSITY MATRIX EVALUATED"

#: Records that make a deck stop early on their own, so a TESTPDIM inserted
#: before the final END would never be reached (or would be redundant).
#: STOP - "Execution stops immediately" (manual p.129);
#: TESTGEOM - "Execution stops after reading the geometry input block" (p.77);
#: TEST[RUN] - "stop after integrals classification and disk storage estimate";
#: TESTPDIM - already present.
EARLY_STOP_RECORDS = ("STOP", "TESTGEOM", "TESTRUN", "TEST", "TESTPDIM")

#: CRYSTAL_MODULE, the built-in module submitcrystal23.sh and
#: tests/basis_coverage/scan_basis.sh load, is served on first use by
#: mace/codes/crystal/runtime.py (module __getattr__ below).

#: scan_basis.sh:27 allows the serial binary 30 s for a one-atom SCF. A real
#: deck's symmetry analysis is bigger; 120 s is generous and still bounded.
DEFAULT_TIMEOUT = 120

#: out.txt is normally a few hundred KB for a TESTPDIM run, but a deck that
#: loops before stopping could produce far more, and this may run over 1000
#: decks. Read at most this much, head + tail, so one runaway cannot exhaust RAM.
MAX_OUT_BYTES = 4 * 1024 * 1024

_TRUNCATION_NOTE = "... [out.txt truncated by pre-flight] ..."

#: ' ERROR **** <ROUTINE> **** <MESSAGE>' is the shape CRYSTAL uses for a fatal
#: input/setup error. Confirmed in the corpus by
#: test/FAILED_QA/3_dia3_neighb_atoms_too_close.out ("ERROR **** NEIGHB ****
#: USE KEYWORD SMALLDIST TO RUN ANYWAY") and
#: test/FAILED_QA/1_dia_b3lyp_fermi_not_in_interval.out ("ERROR **** ZERO ****
#: FERMI ENERGY NOT IN INTERVAL").
_ERROR_LINE_RE = re.compile(r"ERROR\s+\*{4}")

#: An error that names TESTPDIM itself is our insertion misfiring, not the
#: user's deck being bad. Deliberately anchored to the ERROR shape: CRYSTAL
#: echoes keyword names in ordinary informational lines (e.g. " INFORMATION
#: **** PPAN **** MULLIKEN POPULATION ANALYSIS ..."), so a bare "TESTPDIM
#: appears somewhere in the tail" test would let a genuinely bad deck be
#: excused as a harness problem.
_TESTPDIM_ERROR_RE = re.compile(r"ERROR\s+\*{4}.*TESTPDIM")

_LINE_SPLIT_RE = re.compile(r"(\r\n|\r|\n)")


class DeckStructureError(Exception):
    """The deck cannot be prepared for a TESTPDIM run (not a verdict on it)."""


@dataclass
class RunOutcome:
    """What a :class:`CrystalRunner` reports back."""

    returncode: int
    timed_out: bool = False


@dataclass
class PreflightResult:
    """One deck's verdict."""

    deck: Path
    status: str
    reason: str = ""
    detail: str = ""
    kept: Optional[Path] = None


# --------------------------------------------------------------------------
# Text surgery - exact, never normalizing
# --------------------------------------------------------------------------
def split_lines(text: str) -> List[str]:
    """Split ``text`` into lines that each keep their OWN terminator.

    ``"".join(split_lines(t)) == t`` for every ``t``. Unlike
    ``str.splitlines(keepends=True)`` this splits only on CR, LF and CRLF, so a
    form feed or U+2028 inside a deck is left alone rather than silently
    becoming a line break.
    """
    tokens = _LINE_SPLIT_RE.split(text)
    lines = []
    for i in range(0, len(tokens), 2):
        body = tokens[i]
        sep = tokens[i + 1] if i + 1 < len(tokens) else ""
        lines.append(body + sep)
    return lines


def line_terminators(text: str) -> set:
    """The distinct line terminators present in ``text``."""
    return set(_LINE_SPLIT_RE.findall(text))


def read_deck(path) -> str:
    """Read a deck without altering a single byte.

    ``errors="surrogateescape"`` round-trips bytes that are not valid UTF-8
    instead of deleting them, so a deck carrying a stray byte is validated as
    written rather than as silently repaired. The same codec on the write side
    puts those bytes back verbatim. ``newline=""`` disables universal-newline
    translation so CRLF decks stay CRLF.
    """
    with open(path, "r", encoding="utf-8", errors="surrogateescape", newline="") as fh:
        return fh.read()


def write_deck(path, text: str) -> None:
    """Inverse of :func:`read_deck` - byte-for-byte for anything it produced."""
    with open(path, "w", encoding="utf-8", errors="surrogateescape", newline="") as fh:
        fh.write(text)


def _is_end_record(body: str) -> bool:
    """True for a block terminator.

    Manual, END (block 1): "Processing of geometry input block stops when the
    first three characters of the string are ''END''. Any character can follow:
    ENDGEOM, ENDGINP, etc etc." The same three-character rule terminates the
    later blocks (keyword index: "END / terminate processing of block3 input").
    """
    return body.strip().upper().startswith("END")


def find_final_end(lines: Sequence[str]) -> int:
    """Index of the deck's last non-blank record, which must be an END.

    Raises :class:`DeckStructureError` if the last record is not an END.
    Verified over all 401 .d12 files under ``test/``: in every one the final
    record is END and the record immediately before it is PPAN.
    """
    for idx in range(len(lines) - 1, -1, -1):
        body = _LINE_SPLIT_RE.split(lines[idx])[0]
        if not body.strip():
            continue
        if _is_end_record(body):
            return idx
        raise DeckStructureError(
            "deck does not end with an END record (last record is "
            f"{body.strip()!r}); cannot tell where block 3 ends"
        )
    raise DeckStructureError("deck is empty")


def early_stop_record(text: str) -> Optional[str]:
    """The first standalone early-stop keyword in ``text``, or None.

    The first line of a CRYSTAL deck is a free-text title, so it is exempt: a
    deck titled "STOP" is not a deck that stops.
    """
    for line in split_lines(text)[1:]:
        body = _LINE_SPLIT_RE.split(line)[0].strip().upper()
        if body in EARLY_STOP_RECORDS:
            return body
    return None


# The two-component restarts (manual p. 173) are records of the TWOCOMPON
# block and read fort.20, which submitcrystal23.sh stages from $JOB.f20 (and,
# for GUESSPSO only, from the job's own non-empty $JOB.f9).
_TWO_COMPONENT_GUESSES = ("GUESSPSO", "GUESSPNOSO")


def _two_component_guess(text: str) -> Optional[str]:
    inside = False
    for line in split_lines(text)[1:]:
        body = _LINE_SPLIT_RE.split(line)[0].strip().upper()
        if not inside:
            inside = body == "TWOCOMPON"
        elif body in ("END", "ENDTWO"):
            inside = False
        elif body in _TWO_COMPONENT_GUESSES:
            return body
    return None


def _misplaced_two_component_guess(text: str) -> Optional[str]:
    """GUESSPSO or GUESSPNOSO when the deck has one outside every TWOCOMPON
    block, or None."""
    inside = False
    for line in split_lines(text)[1:]:
        body = _LINE_SPLIT_RE.split(line)[0].strip().upper()
        if not inside:
            if body == "TWOCOMPON":
                inside = True
            elif body in _TWO_COMPONENT_GUESSES:
                return body
        elif body in ("END", "ENDTWO"):
            inside = False
    return None


def misplaced_2c_guess_problem(deck, text: Optional[str] = None) -> Optional[str]:
    """Why a deck with GUESSPSO or GUESSPNOSO outside its TWOCOMPON block
    (or in a deck without one) cannot run, or None. CRYSTAL stops on it at
    input, whatever is staged: "ERROR **** READM2 **** KEYWORD GUESSPSO NOT
    ALLOWED" (and GUESSPNOSO), measured on HPCC. No matrix fixes that, so
    this holds for --nosubmit as well."""
    if text is None:
        try:
            text = read_deck(Path(deck))
        except OSError:
            return None
    record = _misplaced_two_component_guess(text)
    if record is None:
        return None
    return (f"{record} is outside a TWOCOMPON block, and CRYSTAL stops on it there at input "
            f"(\"ERROR **** READM2 **** KEYWORD {record} NOT ALLOWED\", measured on HPCC); "
            f"the two-component restarts belong inside TWOCOMPON ... END (manual p. 173)")


def restart_file_problem(deck, text: Optional[str] = None) -> Optional[str]:
    """Why a deck asking for a two-component restart would stop for want of
    its density matrix, or None. GUESSPSO needs ``<stem>.f20`` or a non-empty
    ``<stem>.f9`` beside the deck, GUESSPNOSO ``<stem>.f20`` (what the job
    script stages as fort.20 for each). A GUESSPSO or GUESSPNOSO outside the
    TWOCOMPON block stops CRYSTAL whatever is staged (misplaced_2c_guess_problem)."""
    deck = Path(deck)
    if text is None:
        try:
            text = read_deck(deck)
        except OSError:
            return None
    misplaced = misplaced_2c_guess_problem(deck, text)
    if misplaced:
        return misplaced
    record = _two_component_guess(text)
    if record is None:
        return None
    from mace.utils.calc_detection import missing_2c_matrix_note
    f20, f9 = deck.with_suffix(".f20"), deck.with_suffix(".f9")
    if f20.is_file() and f20.stat().st_size > 0:
        return None
    if record == "GUESSPSO" and f9.is_file() and f9.stat().st_size > 0:
        return None
    wanted = f"{f20.name} or a non-empty {f9.name}" if record == "GUESSPSO" else f20.name
    return (f"{record} (manual p. 173) restarts from a density matrix read from fort.20, "
            f"and there is no {wanted} next to the deck for the job script to stage; "
            + missing_2c_matrix_note(record)
            + ("" if record == "GUESSPSO" else
               "; the job script stages only a .f20 for GUESSPNOSO"))


# --------------------------------------------------------------------------
# ORBITALS properties decks (.d3): no TESTPDIM for properties, so what is
# known to fail is checked from the deck and its parent run
# --------------------------------------------------------------------------
_ORBITALS_STEM_RE = re.compile(r"_orbitals\d*$", re.IGNORECASE)


def is_orbitals_deck(text: str) -> bool:
    """A properties deck with an ORBITALS record."""
    from mace.utils.calc_detection import deck_records
    return "ORBITALS" in deck_records(text, is_d3=True)


def orbitals_parent_run(deck) -> Optional[Path]:
    """The SCF run an ORBITALS deck was written from, when it is beside it:
    opt2d3 names the deck <base>_orbitals.d3 for <base>.out, <base>_sp.out or
    <base>_opt.out (the .d12 when no .out is there)."""
    deck = Path(deck)
    base = _ORBITALS_STEM_RE.sub("", deck.stem)
    if base == deck.stem:
        return None
    for name in (f"{base}.out", f"{base}_sp.out", f"{base}_opt.out", f"{base}_SP.out", f"{base}_OPT.out",
                 f"{base}.d12", f"{base}_sp.d12", f"{base}_opt.d12"):
        cand = deck.parent / name
        if cand.is_file():
            return cand
    return None


def orbitals_deck_problem(deck, text: Optional[str] = None) -> Optional[str]:
    """Why an ORBITALS deck would fail, or None.

    * ICAR and ILOC on one line: properties stops with FORMAT ERROR IN INPUT
      DECK (and the serial program still exits 0), so no file is written;
    * ILOC 1 (Wannier functions): the files are not usable;
    * a two-component (SOC) parent: CRYSTAL23 crashes in NEWK/ORBITALS
      (mace.orbitals.kchoice.SOC_REFUSAL).
    """
    from mace.orbitals.kchoice import SOC_REFUSAL, WANNIER_ROUTE
    from mace.utils.calc_detection import is_two_component_run
    if text is None:
        text = read_deck(deck)
    lines = [ln.strip() for ln in split_lines(text)]
    for i, line in enumerate(lines):
        if line.upper() != "ORBITALS":
            continue
        icar = lines[i + 2].split() if i + 2 < len(lines) else []
        if len(icar) > 1:
            return (f"ICAR and ILOC are on one line ({lines[i + 2]!r}) after ORBITALS: properties "
                    f"stops with FORMAT ERROR IN INPUT DECK and writes no file. Put each on its own line")
        iloc = lines[i + 3].split() if i + 3 < len(lines) else []
        if iloc and iloc[0] not in ("0",):
            return f"ORBITALS ILOC {iloc[0]}: {WANNIER_ROUTE}"
    parent = orbitals_parent_run(deck)
    if parent is not None and is_two_component_run(parent):
        return f"{parent.name} is a two-component run: {SOC_REFUSAL}"
    return None


def uncheckable_reason(text: str, has_ext: bool = False) -> Optional[str]:
    """Why this deck cannot be pre-flighted in an isolated directory, or None.

    * EXTERNAL / DLVINPUT - manual, "Geometry input from external geometry
      editor. Keywords: EXTERNAL, DLVINPUT ... The complete geometry input data
      are read from file fort.34." (EXTPRT is what writes that fort.34.) The
      throwaway directory has no fort.34, so a failure would say nothing about
      the deck. No deck under ``test/`` uses either keyword. The exception is
      an EXTERNAL deck with its geometry next to it as ``<stem>.ext`` (what
      ``mace opt2d12 --calc-type PHONOPY`` writes and the job script stages as fort.34):
      with ``has_ext`` that file is staged here the same way and the deck is
      checked.
    * GUESSP - manual, "The density matrix from a previous run, P0 (direct
      lattice), is read from disk, and used as SCF guess", "read as file
      fort.20". The manual does not say at which point fort.20 is opened
      relative to the symmetry analysis, so whether TESTPDIM reaches it is
      UNVERIFIED; refusing to check is the conservative answer. Two decks under
      ``test/`` use it (both under test/SP/).
    """
    for line in split_lines(text)[1:]:
        body = _LINE_SPLIT_RE.split(line)[0].strip().upper()
        if body == "EXTERNAL" and has_ext:
            continue
        if body in ("EXTERNAL", "DLVINPUT"):
            return (f"deck reads its geometry from fort.34 ({body}); "
                    "a throwaway pre-flight directory has no fort.34")
        if body == "GUESSP":
            return ("deck restarts from a previous density matrix (GUESSP reads "
                    "fort.20); a throwaway pre-flight directory has no fort.20")
        if body in _TWO_COMPONENT_GUESSES:
            return (f"deck restarts from a previous density matrix ({body} reads "
                    "fort.20); a throwaway pre-flight directory has no fort.20")
    return None


def insert_testpdim(text: str) -> str:
    """Return ``text`` with a TESTPDIM record inserted before its final END.

    Every other byte is preserved exactly, including each line's own terminator
    and a missing terminator on the last line. The inserted record reuses the
    terminator of the END it precedes.

    Raises :class:`DeckStructureError` if the deck already stops early or does
    not end with an END record - in both cases the deck is not necessarily bad,
    it just cannot be pre-flighted this way.
    """
    stopper = early_stop_record(text)
    if stopper is not None:
        raise DeckStructureError(
            f"deck already contains the early-stop record {stopper!r}; "
            "a pre-flight TESTPDIM would be unreachable or redundant"
        )
    lines = split_lines(text)
    idx = find_final_end(lines)
    sep = _LINE_SPLIT_RE.split(lines[idx])
    terminator = sep[1] if len(sep) > 1 else ""
    if not terminator:
        # Final END has no newline of its own; borrow the deck's terminator.
        present = line_terminators(text)
        terminator = present.pop() if len(present) == 1 else "\n"
    lines.insert(idx, TESTPDIM_RECORD + terminator)
    return "".join(lines)


# --------------------------------------------------------------------------
# Verdict
# --------------------------------------------------------------------------
def _collapse(value: str, limit: int = 160) -> str:
    """One-line, whitespace-collapsed, length-capped - for the report only."""
    return " ".join(value.split())[:limit]


def has_success_marker(out_text: str) -> bool:
    """True if any single line of ``out_text`` carries :data:`SUCCESS_MARKER`.

    Deliberately per line and uncapped. Searching a truncated prefix would make
    the marker unfindable (a CRYSTAL output opens with an asterisk banner);
    searching the whole file collapsed into one string would let the marker
    match across a line boundary.
    """
    for line in out_text.splitlines():
        if SUCCESS_MARKER in " ".join(line.split()):
            return True
    return False


def first_error_line(out_text: str) -> Optional[str]:
    """First ' ERROR **** ... ' line of ``out_text``, collapsed, or None."""
    for line in out_text.splitlines():
        if _ERROR_LINE_RE.search(line):
            return _collapse(line)
    return None


def _tail(text: str, lines: int = 20) -> str:
    kept = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(kept[-lines:])


def classify_run(out_text: str, fort87_text: str = "", returncode: int = 0):
    """Classify one TESTPDIM run. Returns ``(status, reason, detail)``.

    Order of questions:

    1. Did TESTPDIM actually complete? Only this can produce a PASS.
    2. Did CRYSTAL print a fatal ERROR line? This mirrors
       tests/basis_coverage/scan_basis.sh:28-29, which greps out.txt for ERROR
       first and only falls back to fort.87 second - the right order here too,
       because the measured layer-group abort writes NO fort.87 at all.
    3. Otherwise, does fort.87 say something?
    4. Otherwise it failed silently. Silence is not success.

    An ERROR line that names TESTPDIM is the harness misfiring, not a verdict
    on the deck, so it is reported as ERROR rather than FAIL.
    """
    if has_success_marker(out_text):
        return PASS, "TESTPDIM completed", ""

    err_line = first_error_line(out_text)
    if err_line:
        if _TESTPDIM_ERROR_RE.search(err_line):
            return (ERROR, "CRYSTAL rejected the inserted TESTPDIM record",
                    err_line)
        return FAIL, err_line, _tail(out_text)

    fort87 = _collapse(_first_nonblank(fort87_text))
    if fort87:
        return FAIL, f"fort.87: {fort87}", _tail(out_text)

    return (FAIL,
            f"no TESTPDIM completion marker and no error text (exit {returncode})",
            _tail(out_text))


def _first_nonblank(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line
    return ""


# --------------------------------------------------------------------------
# Finding and running CRYSTAL
# --------------------------------------------------------------------------
_MODULE_PROBE_CACHE = {}


def reset_module_probe_cache() -> None:
    """Forget the cached ``module load`` probe (used by the tests)."""
    _MODULE_PROBE_CACHE.clear()


def _rt():
    from mace.codes.crystal import runtime
    return runtime


def __getattr__(name):
    if name == "CRYSTAL_MODULE":
        return _rt().builtin_module()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _site_resolution():
    """The CRYSTAL module(s) the job script loads: ``runtime.site_resolution``."""
    return _rt().site_resolution()


def _module_probe() -> Optional[str]:
    """$EBROOTCRYSTAL after the job script's own ``module`` lines, or None.

    The probe is ``CrystalBackend.runtime``'s (``runtime.crystal_root``, the
    one `mace run` uses): the site's module(s) (mace/submission/site.py),
    with ``module purge`` first unless the site sets ``[modules] purge =
    false``, exactly as the job script loads them, so the validator never
    tests a different CRYSTAL build than the job runs. None when the site
    takes CRYSTAL from ``[crystal] bin_dir`` (no module to load), there is no
    ``module`` command, or the load fails. Cached, so a 1000-deck batch
    spawns at most one shell.
    """
    if "root" in _MODULE_PROBE_CACHE:
        return _MODULE_PROBE_CACHE["root"]
    try:
        from mace.codes.crystal.backend import CrystalBackend
        rt = CrystalBackend().runtime(None)
        root = rt.env.get("EBROOTCRYSTAL") if rt.modules else None
    except Exception:
        root = None
    _MODULE_PROBE_CACHE["root"] = root
    return root


def _usable(path: Optional[str]) -> Optional[str]:
    if path and os.path.isfile(path) and os.access(path, os.X_OK):
        return path
    return None


def _site_bin_dir_crystal() -> Optional[str]:
    """<[crystal] bin_dir>/crystal when the site settings name a directory."""
    try:
        runtime = _rt()
    except ImportError:
        return None
    return runtime.site_bin_dir_crystal()


def site_bin_dir_problem() -> Optional[str]:
    """Why the site's ``[crystal] bin_dir`` cannot run a preflight, or None.

    The job scripts take CRYSTAL from that directory, so a preflight with a
    serial ``crystal`` found anywhere else would test another build; when
    the directory has none, MACE says so and looks no further."""
    path = _site_bin_dir_crystal()
    if path is None or _usable(path):
        return None
    return (f"[crystal] bin_dir is {os.path.dirname(path)}, but it has no executable serial "
            f"'crystal' (the one preflight runs); install it there, or pass --crystal-bin PATH "
            f"or set MACE_CRYSTAL_BIN to a serial crystal of the same build")


def find_crystal_binary(explicit: Optional[str] = None) -> Optional[str]:
    """Locate the SERIAL ``crystal`` binary, or None.

    Serial, not Pcrystal: a TESTPDIM run is a single short symmetry analysis and
    must not need mpirun. tests/basis_coverage/scan_basis.sh:27 runs exactly
    this binary (``"$EBROOTCRYSTAL/bin/crystal"``) and its 12 result CSVs show
    it works on the cluster.

    Search order - explicit path, ``$MACE_CRYSTAL_BIN``, the site's
    ``[crystal] bin_dir`` (when set, its ``crystal`` or None: the job scripts
    run that build, see :func:`site_bin_dir_problem`), the CRYSTAL the job
    script's own ``module`` lines load (:func:`_module_probe`, so a CRYSTAL
    already loaded or on PATH does not stand in for the build the job runs),
    then ``$EBROOTCRYSTAL/bin`` (already set inside a job that loaded the
    module) and ``crystal`` on PATH where the probe finds none (no ``module``
    command, or the load fails). Never cached at this level, so the
    answer always reflects the current environment. The search is
    ``runtime.serial_crystal`` (mace/codes/crystal/runtime.py) with the
    cached :func:`_module_probe`.
    """
    return _rt().serial_crystal(explicit, module_root=_module_probe)


class CrystalRunner:
    """Runs ``crystal < INPUT > out.txt 2>&1`` in a directory, with a timeout.

    Mirrors tests/basis_coverage/scan_basis.sh:27. Callable so it can be swapped
    for a fake in tests; :func:`preflight_deck` takes it as a keyword-only
    argument with no default so nothing can accidentally spawn CRYSTAL.
    """

    def __init__(self, binary: str, timeout: int = DEFAULT_TIMEOUT):
        self.binary = binary
        self.timeout = timeout

    def __call__(self, workdir: Path) -> RunOutcome:
        workdir = Path(workdir)
        with open(workdir / "INPUT", "rb") as stdin, \
                open(workdir / "out.txt", "wb") as stdout:
            try:
                proc = subprocess.run([self.binary], stdin=stdin, stdout=stdout,
                                      stderr=subprocess.STDOUT, cwd=str(workdir),
                                      timeout=self.timeout)
            except subprocess.TimeoutExpired:
                return RunOutcome(returncode=-1, timed_out=True)
            except OSError as exc:
                raise DeckStructureError(f"could not run {self.binary}: {exc}")
        return RunOutcome(returncode=proc.returncode)


def _read_capped(path: Path) -> str:
    """Read a file, keeping head AND tail if it is larger than the cap.

    Binary + explicit decode, not text mode: seeking a text stream to anything
    other than a cookie ``tell()`` returned is undefined, and the tail is what
    carries the success marker. Head is kept too because an ERROR line can be
    anywhere.
    """
    try:
        size = path.stat().st_size
    except OSError:
        return ""
    try:
        with open(path, "rb") as fh:
            if size <= MAX_OUT_BYTES:
                raw = fh.read()
                return raw.decode("utf-8", "replace")
            half = MAX_OUT_BYTES // 2
            head = fh.read(half)
            fh.seek(size - half)
            tail = fh.read()
    except OSError:
        return ""
    return (head.decode("utf-8", "replace") + "\n" + _TRUNCATION_NOTE + "\n"
            + tail.decode("utf-8", "replace"))


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def preflight_deck(deck, *, runner, keep_dir=None) -> PreflightResult:
    """Pre-flight one deck. The deck file itself is only ever read.

    ``runner=None`` means "structure only": the deck is parsed and prepared but
    CRYSTAL is never consulted, so the verdict is SKIPPED, never PASS.
    """
    deck = Path(deck)
    try:
        text = read_deck(deck)
    except OSError as exc:
        return PreflightResult(deck, ERROR, "unreadable", str(exc))

    terminators = line_terminators(text)
    if len(terminators) > 1:
        return PreflightResult(
            deck, ERROR, "mixed line terminators",
            "CR, LF and CRLF are mixed in this deck; refusing to normalize it, "
            "because the copy CRYSTAL saw would then differ from the file you submit")

    # An ORBITALS properties deck: checked from its records and its parent
    # run (TESTPDIM is an SCF record; nothing of a .d3 is run).
    if deck.suffix.lower() == ".d3" and is_orbitals_deck(text):
        problem = orbitals_deck_problem(deck, text)
        if problem:
            return PreflightResult(deck, FAIL, problem)
        where = orbitals_parent_run(deck)
        return PreflightResult(deck, SKIPPED,
                               "ORBITALS deck: its records are fine" +
                               (f" and {where.name} is one-component" if where else
                                " (its parent run is not beside it, so a two-component parent was not checked)") +
                               "; CRYSTAL was not run (TESTPDIM checks .d12 decks)")

    # A 2c restart with no matrix to stage: the job would stop (FAIL).
    missing = restart_file_problem(deck, text)
    if missing:
        return PreflightResult(deck, FAIL, missing)

    # These are all "the harness cannot check this deck", never "this deck is
    # bad" - the explanation IS the reason, so it reaches the report table.
    # The file the job script stages as fort.34 for an EXTERNAL deck: <stem>.ext,
    # or what a hand-written <stem>.sh copies there (mace submit reuses it).
    ext = fort34_source(deck) or deck.with_suffix(".ext")
    blocked = uncheckable_reason(text, has_ext=ext.is_file())
    if blocked:
        missing = missing_fort34_message(deck, text)
        if missing:
            blocked = f"{blocked}. {missing}"
        return PreflightResult(deck, ERROR, blocked)

    try:
        prepared = insert_testpdim(text)
    except DeckStructureError as exc:
        return PreflightResult(deck, ERROR, str(exc))

    if runner is None:
        return PreflightResult(deck, SKIPPED, STATIC_ONLY, "")

    workdir = Path(tempfile.mkdtemp(prefix="mace_preflight_"))
    try:
        write_deck(workdir / "INPUT", prepared)
        if ext.is_file():
            # Staged exactly as the job script does: <stem>.ext (or what
            # its own <stem>.sh copies) -> fort.34.
            shutil.copyfile(ext, workdir / "fort.34")
        try:
            outcome = runner(workdir)
        except DeckStructureError as exc:
            return PreflightResult(deck, ERROR, str(exc))
        out_text = _read_capped(workdir / "out.txt")
        if outcome.timed_out:
            return PreflightResult(
                deck, ERROR, "TESTPDIM timed out",
                "a symmetry analysis should finish in seconds; raise --timeout "
                "if this deck is genuinely huge\n" + _tail(out_text))
        fort87 = _read_capped(workdir / "fort.87")
        status, reason, detail = classify_run(out_text, fort87, outcome.returncode)
        kept = None
        if keep_dir is not None:
            kept = _keep(workdir, Path(keep_dir), deck)
        return PreflightResult(deck, status, reason, detail, kept)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _keep(workdir: Path, keep_dir: Path, deck: Path) -> Optional[Path]:
    """Copy a run directory out of tmp so a failure can be inspected."""
    target = keep_dir / deck.stem
    suffix = 1
    while target.exists():
        suffix += 1
        target = keep_dir / f"{deck.stem}_{suffix}"
    try:
        keep_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(workdir, target)
        return target
    except OSError:
        return None


def preflight_decks(decks: Iterable, *, runner, jobs: int = 1,
                    keep_dir=None, show_progress: bool = False) -> List[PreflightResult]:
    """Pre-flight many decks, optionally in parallel. Order is preserved."""
    decks = [Path(d) for d in decks]
    if not decks:
        return []

    if jobs <= 1 or runner is None:
        items = decks
        if show_progress:
            items = _progress(decks, "Pre-flight")
        return [preflight_deck(d, runner=runner, keep_dir=keep_dir) for d in items]

    # Plain threading, NOT concurrent.futures: mace_cli puts mace/ on sys.path,
    # and mace/queue/ shadows the stdlib `queue` module that
    # concurrent.futures.thread imports, so a ThreadPoolExecutor built under the
    # CLI dies with "module 'queue' has no attribute 'SimpleQueue'". Workers
    # take the next index under a lock and are daemons, so Ctrl-C returns
    # immediately instead of draining a queue of pending decks.
    results: List[Optional[PreflightResult]] = [None] * len(decks)
    lock = threading.Lock()
    done = threading.Condition()
    state = {"next": 0, "done": 0}

    def _worker():
        while True:
            with lock:
                idx = state["next"]
                if idx >= len(decks):
                    return
                state["next"] = idx + 1
            try:
                result = preflight_deck(decks[idx], runner=runner, keep_dir=keep_dir)
            except Exception as exc:  # one bad deck must not sink the batch
                result = PreflightResult(decks[idx], ERROR, "pre-flight raised",
                                         repr(exc))
            results[idx] = result
            with done:
                state["done"] += 1
                done.notify_all()

    threads = [threading.Thread(target=_worker, daemon=True)
               for _ in range(min(jobs, len(decks)))]
    for thread in threads:
        thread.start()

    def _completions():
        seen = 0
        while seen < len(decks):
            with done:
                while state["done"] <= seen:
                    done.wait()
            seen += 1
            yield seen

    stream = _completions()
    if show_progress:
        stream = _progress(stream, "Pre-flight", total=len(decks))
    for _ in stream:
        pass
    for thread in threads:
        thread.join()
    return [r for r in results if r is not None]


# --------------------------------------------------------------------------
# Reporting - the only part that needs the MACE ui layer
# --------------------------------------------------------------------------
def _ui():
    """The MACE ui facade if importable, else None (module stays stdlib-only)."""
    try:
        from mace.utils import ui
        return ui
    except ImportError:
        try:
            from utils import ui  # mace_cli puts mace/ on sys.path
            return ui
        except ImportError:
            return None


def _progress(items, description, total=None):
    ui = _ui()
    if ui is None:
        return iter(items)
    return ui.progress(items, total=total, description=description, unit="deck")


def _say(kind: str, text: str) -> None:
    ui = _ui()
    if ui is None:
        stream = sys.stderr if kind in ("warn", "err") else sys.stdout
        print(text, file=stream)
        return
    getattr(ui, kind)(text)


#: How each status is introduced in the report. SKIPPED spells out that CRYSTAL
#: never ran, so it can never be misread as a pass.
_STATUS_LABEL = {
    PASS: "passed - CRYSTAL accepted the deck through symmetry analysis",
    FAIL: "FAILED - CRYSTAL rejected the deck",
    ERROR: "could not be checked",
    SKIPPED: STATIC_ONLY,
}


def summarize(results: Sequence[PreflightResult]) -> None:
    """Print the grouped report."""
    ui = _ui()
    counts = {s: [r for r in results if r.status == s]
              for s in (FAIL, ERROR, SKIPPED, PASS)}

    for status in (FAIL, ERROR, SKIPPED):
        group = counts[status]
        if not group:
            continue
        # a group whose every reason is its title (the structure-only decks) is a list of decks, said once
        plain = all(r.reason == _STATUS_LABEL[status] for r in group)
        title = _STATUS_LABEL[status] if plain else f"{len(group)} {_STATUS_LABEL[status]}"
        if ui is not None:
            ui.rule(title)
            if plain:
                ui.table(["Deck"], [[r.deck.name] for r in group])
            else:
                ui.table(["Deck", "Reason"],
                         [[r.deck.name, _collapse(r.reason, 110)] for r in group])
        else:
            print(f"-- {title}")
            for r in group:
                print(f"   {r.deck.name}" if plain else f"   {r.deck.name}: {_collapse(r.reason, 110)}")
        kept = [r for r in group if r.kept]
        for r in kept:
            _say("info", f"kept {r.deck.name} run directory: {r.kept}")

    # The summary goes to stderr (ui.ok/warn/err); flush the tables first so a
    # piped/logged run does not show the verdict above the table it summarizes.
    sys.stdout.flush()
    total = len(results)
    n_pass, n_fail = len(counts[PASS]), len(counts[FAIL])
    n_err, n_skip = len(counts[ERROR]), len(counts[SKIPPED])
    # the counts that are not 0; "N passed" and "structure-only" are the words the GUI's preflight reads
    parts = [text for n, text in ((n_pass, f"{n_pass} passed"), (n_fail, f"{n_fail} failed"),
                                  (n_err, f"{n_err} not checked"), (n_skip, f"{n_skip} structure-only")) if n]
    line = f"{total} deck{'' if total == 1 else 's'} checked: " + ", ".join(parts)
    if n_fail:
        _say("err", line)
    elif n_err:
        _say("warn", line)
    else:
        _say("ok", line)


def exit_code(results: Sequence[PreflightResult]) -> int:
    """0 = nothing wrong, 1 = a deck is bad, 2 = a deck could not be checked.

    A FAIL outranks an ERROR: a deck CRYSTAL actually rejected is the
    actionable finding, and it must not be masked by an unrelated deck the
    harness could not reach.
    """
    if any(r.status == FAIL for r in results):
        return 1
    if any(r.status == ERROR for r in results):
        return 2
    return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def collect_decks(paths: Sequence[str], recursive: bool = False) -> List[Path]:
    """Resolve paths to .d12 files (and ORBITALS .d3 decks).

    A directory yields its top-level .d12 files, matching how `mace submit`
    resolves a directory (os.listdir, not a walk); ``--recursive`` walks it.
    Its .d3 decks with an ORBITALS record come too: those are checked from
    their records and parent run (orbitals_deck_problem).
    """
    decks: List[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            decks.append(p)
        elif p.is_dir():
            it = sorted(p.rglob("*.d12")) if recursive else sorted(p.glob("*.d12"))
            decks.extend(d for d in it if d.is_file())
            d3s = sorted(p.rglob("*.d3")) if recursive else sorted(p.glob("*.d3"))
            for d in d3s:
                try:
                    if d.is_file() and is_orbitals_deck(read_deck(d)):
                        decks.append(d)
                except OSError:
                    pass
        elif not p.exists():
            print(f"mace preflight: {raw}: no such file", file=sys.stderr)
        else:
            print(f"mace preflight: {raw}: not a file or a folder", file=sys.stderr)
    seen, unique = set(), []
    for d in decks:
        key = str(d.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mace preflight",
        description=("Validate .d12 decks by running CRYSTAL with TESTPDIM, which "
                     "stops after the full input is read and the symmetry analysis "
                     "is done (manual p.129). Catches decks that are structurally "
                     "fine but that CRYSTAL rejects."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exit codes:
  0  every deck CRYSTAL saw was accepted
  1  at least one deck was REJECTED by CRYSTAL
  2  at least one deck could not be checked (or no decks / no CRYSTAL)

Examples:
  mace preflight mat.d12                 # one deck
  mace preflight decks/ -j 8             # a directory, 8 at a time
  mace preflight decks/ -r --keep bad/   # recurse, keep run dirs to inspect
  mace preflight decks/ --static-only    # no CRYSTAL: structure check only
""")
    parser.add_argument("paths", nargs="*", default=["."],
                        help="D12 files and/or directories (default: .)")
    parser.add_argument("-j", "--jobs", type=int, default=1, metavar="N",
                        help="run N decks concurrently (default: 1)")
    parser.add_argument("-t", "--timeout", type=int, default=DEFAULT_TIMEOUT,
                        metavar="SECS",
                        help=f"per-deck timeout (default: {DEFAULT_TIMEOUT}s)")
    parser.add_argument("-k", "--keep", metavar="DIR",
                        help="copy each run directory into DIR for inspection")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="recurse into subdirectories")
    parser.add_argument("--static-only", action="store_true",
                        help="never run CRYSTAL; report structure-only (never 'pass')")
    parser.add_argument("--crystal-bin", metavar="PATH",
                        help="path to the serial crystal binary")
    parser.add_argument("--no-banner", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))

    decks = collect_decks(args.paths or ["."], recursive=args.recursive)
    if not decks:
        # a path that is not there was named on its own line already
        if all(Path(raw).exists() for raw in args.paths or ["."]):
            _say("err", "No D12 files found to pre-flight")
        return 2

    if args.static_only:
        runner = None
    else:
        binary = find_crystal_binary(args.crystal_bin)
        if binary is None and site_bin_dir_problem() and not args.crystal_bin:
            _say("err", f"No CRYSTAL binary found - nothing was checked: {site_bin_dir_problem()}")
            return 2
        if binary is None:
            _say("err", "No CRYSTAL binary found - nothing was checked")
            _say("info", "Set MACE_CRYSTAL_BIN, pass --crystal-bin PATH, load the "
                         f"{_site_resolution().module} module, or use --static-only")
            return 2
        _say("info", f"Using {binary}")
        runner = CrystalRunner(binary, timeout=args.timeout)

    keep_dir = Path(args.keep) if args.keep else None
    results = preflight_decks(decks, runner=runner, jobs=max(1, args.jobs),
                              keep_dir=keep_dir, show_progress=len(decks) > 1)
    summarize(results)
    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main())
