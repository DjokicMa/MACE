"""The class of a pw.x run from its stdout (contracts/QE.md Q12; PQ-C brief §1.2).

``classify(out) -> (Outcome value, error class)``: the rows below are tried in order and the first match
wins. Every pattern is copied from a PQ-H0 fixture (``tests/data/qe/<id>``, named in its comment) or,
for a class with no fixture, from the QE 7.4.1 source as PQ_H0_REPORT.md §13 (F19) quotes it. The XML
``<exit_status>`` only corroborates: ``read.facts`` records a disagreement, the stdout class wins.
Stdlib only at import (CODES L6).
"""
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from mace.constants import BOHR_TO_ANGSTROM, HARTREE_TO_J
from mace.core.units import KBAR_TO_GPA, RY_TO_EV

__all__ = ["classify", "analyze", "BASIS_DRIFT_MEV_PER_ATOM", "EXPECTED_EXIT_STATUS", "exit_status_mismatch",
           "HA_PER_BOHR3_TO_GPA"]

# OPT_BASIS_DRIFT threshold (QE_MULTICODE_SPEC §1.4; contracts/QE.md Q12)
BASIS_DRIFT_MEV_PER_ATOM = 1.0
# Ha/bohr^3 -> GPa from the CODATA values in mace.constants: HARTREE_TO_J / (BOHR_TO_ANGSTROM x 1e-10 m)^3
# / 1e9 = 29421.0157 GPa (hand calculation with those two constants)
HA_PER_BOHR3_TO_GPA = HARTREE_TO_J / (BOHR_TO_ANGSTROM * 1e-10) ** 3 / 1e9

# --- the signals, in row order ----------------------------------------------------------------------
# 1. PSEUDO_CHANGED: the job script's own marker (Q14), F13f_pseudo_changed.pwo:1
PSEUDO_CHANGED_RE = re.compile(r"MACE: pseudopotential checksum mismatch")
# 2. INPUT_ERROR: an errore banner; F04n_relax_no_ions.pwo:23 "Error in routine  read_namelists (1):" (two
#    spaces), F07b setup, F10b/F13g iosys, F13d readpp, F13h set_cutoff, F05c/F18b read_namelists
ERRORE_RE = re.compile(r"Error in routine\s+(\w+)\s*\(")
#    stres_gradcorr: its one errore, "Meta-GGA stress does not work with spin polarization" (stres_gradcorr.f90:54-55
#    @qe-7.4.1, a meta functional with nspin > 1 and the stress on), F29_scan_sp_stress.pwo:328-329
INPUT_ROUTINES = frozenset({"read_namelists", "read_cards", "iosys", "setup", "readpp", "set_cutoff",
                            "stres_gradcorr"})
#    the DFT-D3 library's Fortran stop, no banner: F16_hsesol_libxc_d3.pwo:42, F16_pw91_d3.pwo:33
D3_STOP_RE = re.compile(r"program stopped due to: functional name unknown")
# 3. DIAG_FAILED (no fixture): LAXlib/cdiaghg.f90:521 " problems computing cholesky ", :167 and
#    rdiaghg.f90:146 "S matrix not positive definite", c_bands.f90:329 (PQ_H0 §13 F19)
DIAG_RE = re.compile(r"cholesky|S matrix not positive definite|too many bands are not converged")
# 4. EXX_NOT_CONVERGED: F28_exx_maxstep.pwo:381 "     Calculation (EXX) stopped after iteration #     1", the
#    exx_maxstep stop (electrons.f90:342-344@qe-7.4.1); "JOB DONE." and <exit_status> 0 follow and no "!!" line,
#    so it stays before row 5 and the completed rows (contracts/QE.md Q12). The FORMAT 9120 text Q12 quotes
#    ("EXX convergence NOT achieved after", :359/:374) is taken too, though the loop (:175-356) returns before it.
#    A max_seconds or EXIT-file stop prints the same line after row 6's text (check_stop_now, :342): row 6 then.
#    At exx_maxstep pw.x sets conv_elec (:346) and a relax goes on: a later step whose EXX loop converges
#    ("EXX self-consistency reached", F06a_diamond_hse06_k4.pwo:479, or its "!!" line) after the last stop line
#    is not row 4 (REV-W17 finding 15).
EXX_NOT_CONVERGED_RE = re.compile(r"^\s+(?:Calculation \(EXX\) stopped after iteration #\s*\d+"
                                  r"|EXX convergence NOT achieved after\s+\d+ iterations: stopping)", re.M)
EXX_CONVERGED_RE = re.compile(r"^\s+EXX self-consistency reached", re.M)
# 5. SCF_NOT_CONVERGED: F13a_scf_maxstep.pwo:170 "     convergence NOT achieved after   3 iterations: stopping"
#    (also F16_b3lyp_d3, F18a, F18c, F18d); anchored so the EXX line of row 4 never matches
SCF_NOT_CONVERGED_RE = re.compile(r"^\s+convergence NOT achieved after", re.M)
# 6. WALLTIME_CLEAN: F14_exit_file.pwo:34 "Program stopped by user request", F13c_max_seconds.pwo:433
#    "Maximum CPU time exceeded"; "JOB DONE." follows both, so only one before the stop disqualifies
WALLTIME_RE = re.compile(r"Program stopped by user request|Maximum CPU time exceeded")
# 7. OPT_MAXSTEP: F13b_relax_nstep2.pwo:445, F07, F24_polyacetylene_vc_x.pwo:468
OPT_MAXSTEP_RE = re.compile(r"The maximum number of steps has been reached\.")
# 8. OPT_BFGS_FAILED (no fixture): bfgs_module.f90:1110 "bfgs failed after", :473/:1031 (PQ_H0 §13 F19)
BFGS_FAILED_RE = re.compile(r"bfgs failed after|history already reset at previous step: stopping")
# 9.-10. F04_diamond_relax.pwo:518 "bfgs converged in   4 scf cycles and   3 bfgs steps", :521
BFGS_CONVERGED_RE = re.compile(r"bfgs converged in\s+(\d+) scf cycles and\s+(\d+) bfgs steps")
END_BFGS_RE = re.compile(r"End of BFGS Geometry Optimization")
#    F05_diamond_vcrelax.pwo:623 "     Final enthalpy           =     -24.0758397051 Ry" (vc-relax only)
FINAL_ENTHALPY_RE = re.compile(r"^\s+Final enthalpy\s+=\s+(-?\d+\.\d+)\s+Ry", re.M)
# 11. COMPLETED: F03_diamond_pbe_scf.pwo:274 "convergence has been achieved in   5 iterations", :339
SCF_CONVERGED_RE = re.compile(r"^\s+convergence has been achieved in\s+(\d+) iterations", re.M)
JOB_DONE_RE = re.compile(r"JOB DONE\.")
#    a hybrid: F06a "EXX: now go back to refine exchange calculation", F09 "EXX: q-point mesh"; its final
#    energy is the "!!" line (F06a_diamond_hse06_k4.pwo:473; electrons.f90:308)
HYBRID_RE = re.compile(r"^\s+EXX(?::|-fraction|\s+self-consistency)", re.M)
DOUBLE_BANG_RE = re.compile(r"^!!\s+total energy\s+=\s+(-?\d+\.\d+)\s+Ry", re.M)
BANG_RE = re.compile(r"^!\s+total energy\s+=\s+(-?\d+\.\d+)\s+Ry", re.M)
# F26_ec_mt_vac20.pwo:48 "     number of atoms/cell      =           10"
NAT_RE = re.compile(r"number of atoms/cell\s+=\s+(\d+)")
# F05_diamond_vcrelax.pwo:626 "     new unit-cell volume =     76.91202 a.u.^3 (    11.39719 Ang^3 )"
VOLUME_RE = re.compile(r"new unit-cell volume =\s+(\d+\.\d+) a\.u\.\^3")

# <exit_status> per class (run_pwscf.f90:103-347; PQ_H0 §13 item 6; contracts/QE.md Q12 E5 note)
EXPECTED_EXIT_STATUS = {"OPT_BASIS_DRIFT": 0, "OPT_CONVERGED": 0, "COMPLETED": 0, "SCF_NOT_CONVERGED": 2,
                        "OPT_MAXSTEP": 3, "WALLTIME_CLEAN": 255,
                        "EXX_NOT_CONVERGED": 0}     # F28_exx_maxstep.xml; electrons.f90:346 conv_elec, run_pwscf:347

# 1 Ry/bohr^3 in kbar (the stdout's P= unit), from the constant above
_RY_PER_BOHR3_TO_KBAR = HA_PER_BOHR3_TO_GPA / 2 / KBAR_TO_GPA
_PRESS_RE = re.compile(r"\bpress\s*=\s*([-+]?[0-9.]+(?:[eEdD][-+]?\d+)?)", re.I)


def read_text(path: Path) -> str:
    """The text of ``path`` (undecodable bytes replaced). ``OSError`` propagates."""
    return Path(path).read_text(errors="replace")


def press_kbar_of(out: Path) -> float:
    """``&CELL press`` of the sibling input (INPUT_PW default 0.0 kbar), for the enthalpy's PV term."""
    try:
        text = read_text(Path(out).with_suffix(".pwi"))
    except OSError:
        return 0.0
    for line in text.splitlines():
        line = line.split("!", 1)[0]
        m = _PRESS_RE.search(line)
        if m:
            try:
                return float(m.group(1).replace("d", "e").replace("D", "e"))
            except ValueError:
                return 0.0
    return 0.0


def basis_drift_mev_per_atom(text: str, press_kbar: float = 0.0) -> Optional[float]:
    """|E(final scf) + PV - H(Final enthalpy)| per atom in meV for a vc-relax with a final scf, else None.

    The final scf follows "Final enthalpy" (F05_diamond_vcrelax.pwo:623, :828); its energy is the "!!" line
    for a hybrid, else the last "!" line. PV uses ``press_kbar`` and the last new unit-cell volume (zero at
    the INPUT_PW default ``press = 0``)."""
    m = FINAL_ENTHALPY_RE.search(text)
    if not m:
        return None
    tail = text[m.end():]
    energies = DOUBLE_BANG_RE.findall(tail) or BANG_RE.findall(tail)
    nat = NAT_RE.search(text)
    if not energies or not nat or int(nat.group(1)) < 1:
        return None
    pv = 0.0
    if press_kbar:
        vols = VOLUME_RE.findall(text)
        if not vols:
            return None
        pv = press_kbar / _RY_PER_BOHR3_TO_KBAR * float(vols[-1])
    return abs(float(energies[-1]) + pv - float(m.group(1))) * RY_TO_EV * 1000.0 / int(nat.group(1))


def analyze(text: str, *, press_kbar: float = 0.0) -> Dict[str, Any]:
    """The class of a pw.x stdout and the details ``read.facts`` records: ``outcome``, ``error_class``,
    ``error_routine`` (the first errore banner's routine, or None), ``basis_drift_mev_per_atom``, ``hybrid``."""
    banner = ERRORE_RE.search(text)
    routine = banner.group(1) if banner else None
    hybrid = bool(HYBRID_RE.search(text))
    drift = basis_drift_mev_per_atom(text, press_kbar)
    info = {"error_routine": routine, "basis_drift_mev_per_atom": drift, "hybrid": hybrid}

    def done(outcome, cls):
        info.update(outcome=outcome, error_class=cls)
        return info

    if PSEUDO_CHANGED_RE.search(text):
        return done("failed", "PSEUDO_CHANGED")
    if (routine is not None and (routine in INPUT_ROUTINES or routine.startswith("card_"))) or D3_STOP_RE.search(text):
        return done("failed", "INPUT_ERROR")
    if DIAG_RE.search(text):
        return done("failed", "DIAG_FAILED")
    exx_stops = list(EXX_NOT_CONVERGED_RE.finditer(text))
    if exx_stops and not WALLTIME_RE.search(text):
        after = text[exx_stops[-1].end():]
        if not EXX_CONVERGED_RE.search(after) and not DOUBLE_BANG_RE.search(after):
            return done("failed", "EXX_NOT_CONVERGED")
    if SCF_NOT_CONVERGED_RE.search(text):
        return done("failed", "SCF_NOT_CONVERGED")
    stop = WALLTIME_RE.search(text)
    if stop:
        first_done = JOB_DONE_RE.search(text)
        if first_done is None or first_done.start() > stop.start():
            return done("stopped", "WALLTIME_CLEAN")
    if OPT_MAXSTEP_RE.search(text):
        return done("failed", "OPT_MAXSTEP")
    if BFGS_FAILED_RE.search(text):
        return done("failed", "OPT_BFGS_FAILED")
    job_done = JOB_DONE_RE.search(text) is not None
    if BFGS_CONVERGED_RE.search(text) and END_BFGS_RE.search(text) and job_done:
        if drift is not None and drift > BASIS_DRIFT_MEV_PER_ATOM:
            return done("completed", "OPT_BASIS_DRIFT")
        return done("completed", "OPT_CONVERGED")
    if SCF_CONVERGED_RE.search(text) and job_done and (not hybrid or DOUBLE_BANG_RE.search(text)):
        return done("completed", "COMPLETED")
    # MEMORY and WALLTIME_HARD need the SLURM state (PQ-H2); a hybrid with neither "!!" nor row 4's line stays here
    return done("unknown", None)


def classify(out: Path) -> Tuple[str, Optional[str]]:
    """``(Outcome value, error class)`` of the pw.x stdout ``out`` (contracts/QE.md Q12)."""
    info = analyze(read_text(out), press_kbar=press_kbar_of(out))
    return info["outcome"], info["error_class"]


def exit_status_mismatch(error_class: Optional[str], exit_status: Optional[int]) -> Optional[Dict[str, Any]]:
    """``{"stdout_class", "exit_status"}`` when the XML ``<exit_status>`` disagrees with the class, else None."""
    if exit_status is None or error_class not in EXPECTED_EXIT_STATUS:
        return None
    if EXPECTED_EXIT_STATUS[error_class] == exit_status:
        return None
    return {"stdout_class": error_class, "exit_status": exit_status}
