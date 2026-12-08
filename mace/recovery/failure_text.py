"""One readable sentence per stored failure class.

The class strings stay as each route stores them: CRYSTAL's lower-case ``*_error`` types (the queue manager's
classifier, ``mace.utils.crystal_errors``), another code's upper-case classes (its own classifier), and a local
run's ``local_`` prefix (``mace run``). ``sentence`` gives the words a person reads for any of them: lower case,
no closing period, so that a caller can put it in its own sentence ("failed: out of memory").

Imported by the properties rows, the GUI's database pages and the recover dialog: this module imports only
``typing`` (never the recovery engine, which needs PyYAML).
"""
from typing import Mapping, Optional

SENTENCES: Mapping[str, str] = {
    # memory
    "memory_error": "out of memory",
    "MEMORY": "out of memory",
    # SCF
    "convergence_error": "the SCF did not converge",
    "SCF_NOT_CONVERGED": "the SCF did not converge",
    "scf_convergence": "the SCF did not converge",
    "scf_error": "the SCF did not converge",
    "scf": "the SCF did not converge",
    "EXX_NOT_CONVERGED": "the EXX loop did not converge",
    "DIAG_FAILED": "the diagonalization failed",
    # time
    "timeout_error": "stopped at the time limit",
    "timeout": "stopped at the time limit",
    "time_limit": "stopped at the time limit",
    "WALLTIME_HARD": "stopped at the time limit",
    "WALLTIME_CLEAN": "stopped at the time limit",
    # geometry and optimization
    "geometry_error": "the geometry is not valid",
    "geometry_failed": "the geometry optimization failed",
    "atoms_too_close": "two atoms are too close",
    "opt_trust_radius_error": "the optimizer's step was refused",
    "opt_unconverged_error": "the optimization did not converge",
    "opt_unconverged": "the optimization did not converge",
    "finalrun_loop": "the optimization's final run kept starting again",
    "OPT_MAXSTEP": "the optimization reached its step limit",
    "OPT_BFGS_FAILED": "the BFGS optimization failed",
    "MIN_MAXITER": "the minimization reached its iteration limit",
    "MIN_STOPPED": "the minimization stopped",
    "MIN_LINESEARCH": "the minimization's line search failed",
    "BOND_MISSING": "a bond broke",
    "LOST_ATOMS": "atoms were lost",
    # input, basis, files
    "INPUT_ERROR": "the input was refused",
    "PSEUDO_CHANGED": "a pseudopotential file changed since the input was written",
    "shrink_error": "the SHRINK factors were refused",
    "shrink": "the SHRINK factors were refused",
    "basis_error": "the basis set is linearly dependent",
    "linear_basis": "the basis set is linearly dependent",
    "scratch_error": "no scratch folder could be written",
    "scratch": "no scratch folder could be written",
    "disk_space_error": "the disk is full or over its quota",
    "disk_quota": "the disk is full or over its quota",
    "disk": "the disk is full or over its quota",
    "io_error": "a file could not be read or written",
    "io": "a file could not be read or written",
    "file_error": "a file could not be read or written",
    "cube_empty": "a cube file it wrote is empty",
    "orbitals_no_files": "the orbitals run wrote no Molden files",
    "screened_hybrid_odd_error": "a screened hybrid failed on an odd number of electrons",
    "screened_hybrid_odd": "a screened hybrid failed on an odd number of electrons",
    "screened_hybrid_spin_error": "a screened hybrid failed on a high-spin state",
    "screened_hybrid_spin": "a screened hybrid failed on a high-spin state",
    # the run itself
    "oom": "out of memory",
    "segfault": "the program crashed (segmentation fault)",
    "system_error": "the run stopped and its output names no cause",
    "runtime": "the run stopped and its output names no cause",
    "CRASHED": "the program crashed",
    "crystal_error": "the program stopped with an error",
    "unknown_error": "the cause is not known",
    "early_failure": "stopped soon after it started",
    "UNKNOWN_END": "ended without a result",
    "no_output": "ended without writing an output",
    "interrupted": "interrupted",
    "lost": "its mace run ended without a result",
}

NOT_CLASSIFIED = "not classified yet"


def sentence(error_type: Optional[str]) -> str:
    """The words for a stored failure class: lower case, no period. ``None`` (a failed row the classifier has
    not reached) is "not classified yet"; a class this table does not list is its name with spaces."""
    if not error_type:
        return NOT_CLASSIFIED
    name = str(error_type)
    if name.startswith("local_"):
        name = name[len("local_"):]
    return SENTENCES.get(name, name.replace("_", " "))
