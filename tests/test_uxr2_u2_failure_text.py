"""One readable sentence per stored failure class (mace/recovery/failure_text.py).

The stored class strings do not change (CRYSTAL's lower-case ``*_error`` types, another code's upper-case
classes, a local run's ``local_`` prefix); every surface that shows a failure says it in these words. The
module is imported by the properties rows, the GUI's database pages and the recover dialog, so it must load
without PyYAML and without the recovery engine.
"""
import subprocess
import sys

import pytest

from conftest import REPO_ROOT


def _ft():
    from mace.recovery import failure_text
    return failure_text


@pytest.mark.parametrize("stored, words", [
    ("memory_error", "out of memory"),
    ("convergence_error", "the SCF did not converge"),
    ("SCF_NOT_CONVERGED", "the SCF did not converge"),
    ("timeout_error", "stopped at the time limit"),
    ("timeout", "stopped at the time limit"),
    ("WALLTIME_HARD", "stopped at the time limit"),
    ("WALLTIME_CLEAN", "stopped at the time limit"),
    ("geometry_error", "the geometry is not valid"),
    ("atoms_too_close", "two atoms are too close"),
    ("opt_trust_radius_error", "the optimizer's step was refused"),
    ("INPUT_ERROR", "the input was refused"),
    ("PSEUDO_CHANGED", "a pseudopotential file changed since the input was written"),
    ("UNKNOWN_END", "ended without a result"),
    ("no_output", "ended without writing an output"),
    ("interrupted", "interrupted"),
    ("lost", "its mace run ended without a result"),
    # a local run's prefix is dropped before the lookup
    ("local_timeout", "stopped at the time limit"),
    ("local_convergence_error", "the SCF did not converge"),
    ("local_lost", "its mace run ended without a result"),
    ("local_no_output", "ended without writing an output"),
    ("local_interrupted", "interrupted"),
])
def test_the_sentence_of_each_stored_class(stored, words):
    assert _ft().sentence(stored) == words


def test_no_class_yet_and_an_unlisted_class():
    ft = _ft()
    assert ft.sentence(None) == "not classified yet"
    assert ft.sentence("some_new_class") == "some new class"
    assert ft.sentence("local_some_new_class") == "some new class"


def test_every_class_the_product_stores_has_its_own_sentence():
    """CRYSTAL's classifier table, the classes decided before it, the vague ones, the older managers' names, and
    every stop class of another code's recovery table: none falls back to its own name."""
    ft = _ft()
    from mace.utils import crystal_errors
    from mace.recovery.recovery import ERROR_TYPE_ALIASES
    from mace.codes.qe import recovery as qe_recovery
    from mace.codes.lammps import recovery as lammps_recovery
    stored = {c.error_type for c in crystal_errors.ERROR_CLASSES} | {c.key for c in crystal_errors.ERROR_CLASSES}
    stored |= {"finalrun_loop", "opt_trust_radius_error", "early_failure", "no_output", "unknown_error",
               "crystal_error", "file_error", "cube_empty", "orbitals_no_files"}
    stored |= set(ERROR_TYPE_ALIASES)
    stored |= set(qe_recovery.STOPS) | set(lammps_recovery.STOPS)
    stored |= {"SCF_NOT_CONVERGED", "OPT_MAXSTEP", "OPT_BFGS_FAILED", "WALLTIME_CLEAN", "WALLTIME_HARD",
               "DIAG_FAILED", "EXX_NOT_CONVERGED", "UNKNOWN_END", "lost", "interrupted"}
    missing = sorted(s for s in stored if s not in ft.SENTENCES)
    assert not missing, missing
    for words in ft.SENTENCES.values():
        assert words == words.strip() and not words.endswith(".") and words[:1] == words[:1].lower(), words


def test_it_loads_without_yaml_and_without_the_recovery_engine():
    code = ("import sys; sys.modules['yaml'] = None\n"
            "import mace.recovery.failure_text as f\n"
            "assert 'mace.recovery.recovery' not in sys.modules, sorted(sys.modules)\n"
            "print(f.sentence('memory_error'))\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True,
                       timeout=120, env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"})
    assert r.returncode == 0 and r.stdout == "out of memory\n", r.stdout + r.stderr
