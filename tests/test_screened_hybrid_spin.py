"""The HSE-type screened-hybrid crash of a high-spin, even-electron state is not a memory error.

Measured on HPCC (CRYSTAL/23, 8 ranks, 2026-12-03): the ferromagnetic CrI3 layer of the example suite's
magnetic study (`mace convert --magnetic-with-fm`, HSEsol-3c, 198 electrons, ATOMSPIN Cr 1 1) prints
"DIIS TEST: NaN" at SCF cycle 5 with a summed spin density of 6, then one rank segfaults and mpirun kills
the others with signal 9. The same deck with SPINLOCK 6 50 and SMEAR crashes the same way; it converges at
PBEsol0-3c; the antiferromagnetic start of the same deck (net spin 0) converges at HSEsol-3c; started
from PBEsol0-3c's converged density (GUESSP) HSEsol-3c dies of a heap corruption after cycle 0, with no
NaN line. The "KILLED BY SIGNAL: 9" lines made the run a memory error, resubmitted with more memory.

The fixtures (tests/data/magnetic_runs/) are those four outputs, whole, with two trims: the node's name
replaced by ``node`` and the run folder in the ``scratch:`` line by ``<scratch>/``:
cri3_fm_hsesol3c_crash.out (the FM deck as written), cri3_fm_hsesol3c_spinlock_smear_crash.out (SPINLOCK
6 50 and SMEAR), cri3_fm_hsesol3c_guessp_crash.out (GUESSP from PBEsol0-3c), cri3_afm1_hsesol3c.out
(AFM-1, finished). The edited copies below are made from the first, each edit stated.
"""
import contextlib
import io
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT, find_data
from test_mace_run_cli import _exe, _module_in_login_shell, box  # noqa: F401  (the stub tree of `mace run`)

MACE_CLI = REPO_ROOT / "mace_cli"
DATA = Path(__file__).resolve().parent / "data" / "magnetic_runs"
ODD = Path(__file__).resolve().parent / "data" / "charged_runs"
FM = DATA / "cri3_fm_hsesol3c_crash.out"
FM_LOCKED = DATA / "cri3_fm_hsesol3c_spinlock_smear_crash.out"
GUESSP = DATA / "cri3_fm_hsesol3c_guessp_crash.out"
AFM = DATA / "cri3_afm1_hsesol3c.out"
CAUGHT = [FM, FM_LOCKED]
NOT_CAUGHT = [GUESSP, AFM]
ODD_FILES = sorted(ODD.glob("odd_*_crash.out"))


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _edited(tmp_path, name, *edits):
    """A copy of the FM crash with each (old, new) replaced; every old text must be there."""
    text = FM.read_text()
    for old, new in edits:
        assert old in text, old
        text = text.replace(old, new)
    p = tmp_path / name
    p.write_text(text)
    return p


# run 10 without its NaN line: an HSE high-spin rank kill without a blow-up (the shape of a true OOM crash)
NO_NAN = [(" DIIS TEST:         NaN AT SCF   CYCLE   5 - MIX   30 %\n", "")]
# run 10 with its functional lines set to PBEsol0's (lines 332-335 of the PBEsol0-3c run): a global hybrid
PBESOL0 = [(" WARNING **** RDDFTP **** HSEsol-HJS ACTIVE\n", ""), ("FUNCTIONAL:(HSEsol GGA)", "FUNCTIONAL:(PBEsol GGA)")]
# run 10 with 199 electrons: the odd-electron class
ODD_COUNT = [("N. OF ELECTRONS PER CELL   198", "N. OF ELECTRONS PER CELL   199")]
# run 10 with every summed spin density 0.000: no high-spin state
NO_SPIN = [(f"SUMMED SPIN DENSITY           {v}", "SUMMED SPIN DENSITY           0.00000000")
           for v in ("8.00000000", "4.00000000", "2.00000000", "6.00000000")]


def test_the_fixtures_are_the_measured_runs():
    for p in CAUGHT + [GUESSP]:
        text = p.read_text()
        assert "HSEsol-HJS ACTIVE" in text and "N. OF ELECTRONS PER CELL   198" in text
        assert "UNRESTRICTED OPEN SHELL" in text and "TOTAL CPU TIME" not in text
        assert "KILLED BY SIGNAL: 9" in text
    assert "DIIS TEST:         NaN AT SCF   CYCLE   5" in FM.read_text()
    assert "SPINLOCK" in FM_LOCKED.read_text() and "SPINLOCK" not in FM.read_text()
    assert "NaN" not in GUESSP.read_text() and "malloc(): invalid size" in GUESSP.read_text()
    assert "TOTAL CPU TIME" in AFM.read_text()


@pytest.mark.parametrize("path", CAUGHT, ids=lambda p: p.name)
def test_the_high_spin_crash_is_found(path):
    from mace.recovery import screened_hybrid
    why = screened_hybrid.high_spin_crash(path.read_text())
    assert why and why.startswith("HSEsol (HSE-type screened hybrid) on an open-shell state with 6 more alpha "
                                  "than beta electrons (198 electrons)"), why
    assert "PBEsol0-3c" in why and "keeps the functional" in why
    assert screened_hybrid.odd_electron_crash(path.read_text()) is None


@pytest.mark.parametrize("path", NOT_CAUGHT + ODD_FILES, ids=lambda p: p.name)
def test_other_runs_are_not_it(path):
    from mace.recovery import screened_hybrid
    assert screened_hybrid.high_spin_crash(path.read_text()) is None


@pytest.mark.parametrize("path, key", [(FM, "screened_hybrid_spin"), (FM_LOCKED, "screened_hybrid_spin"),
                                       (GUESSP, "oom")] + [(p, "screened_hybrid_odd") for p in ODD_FILES],
                         ids=lambda v: getattr(v, "name", v))
def test_the_shared_table(path, key):
    from mace.codes.crystal.recovery import crystal_errors
    match = crystal_errors.classify(path.read_text())
    assert match is not None and match.key == key, match and match.key
    if key == "screened_hybrid_spin":
        assert match.error_type == "screened_hybrid_spin_error" and match.no_recovery
        assert match.line == crystal_errors.WHOLE_OUTPUT_CHECKS[key](path.read_text())


@pytest.mark.parametrize("edits, key", [(NO_NAN, "oom"), (PBESOL0, "oom"), (ODD_COUNT, "screened_hybrid_odd"),
                                        (NO_SPIN, "oom")], ids=["no-nan", "pbesol0", "199-electrons", "spin-0"])
def test_the_boundary_copies(tmp_path, edits, key):
    from mace.codes.crystal import classify as C
    from mace.codes.crystal.recovery import crystal_errors
    from mace.recovery import screened_hybrid
    p = _edited(tmp_path, "edited.out", *edits)
    assert screened_hybrid.high_spin_crash(p.read_text()) is None
    assert crystal_errors.classify(p.read_text()).key == key
    assert _quiet(C.categorize_output_file, p)[0] == crystal_errors.BY_KEY[key].bucket


@pytest.mark.parametrize("rel", ["FAILED_QA/3_dia3_opt_killed_signal9_oom.out",
                                 "FAILED_QA/T7_sp_killed_signal9_scf_converged.out"])
def test_the_corpus_oom_kills_keep_their_class(rel):
    from mace.codes.crystal import classify as C
    from mace.codes.crystal.recovery import crystal_errors
    from mace.recovery import screened_hybrid
    out = find_data(rel)
    before = crystal_errors.classify(out.read_text(errors="ignore"))
    assert screened_hybrid.high_spin_crash(out.read_text(errors="ignore")) is None
    assert before is not None and before.key not in ("screened_hybrid_spin", "screened_hybrid_odd")
    assert _quiet(C.categorize_output_file, out)[0] not in ("screened_hybrid_spin", "screened_hybrid_odd")


def test_mace_completion_sorts_it_into_its_own_folder(tmp_path):
    work = tmp_path / "runs"
    work.mkdir()
    for p in CAUGHT + NOT_CAUGHT:
        (work / p.name).write_bytes(p.read_bytes())
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "completion", "--organize"], cwd=str(work),
                       capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    report = r.stdout + r.stderr
    assert r.returncode == 0, report
    assert "HSE-type hybrid crash on a high-spin open-shell state (change the functional): 2" in report, report
    sorted_dir = work / "sorted"
    assert sorted(p.name for p in (sorted_dir / "screened_hybrid_spin").glob("*.out")) == sorted(
        p.name for p in CAUGHT)
    assert [p.name for p in (sorted_dir / "memory").glob("*.out")] == [GUESSP.name]


def test_the_job_monitor_reports_it_and_does_not_recover_it():
    from mace.queue.manager import EnhancedCrystalQueueManager
    mgr = EnhancedCrystalQueueManager.__new__(EnhancedCrystalQueueManager)
    for p in CAUGHT:
        got_type, message = _quiet(mgr.analyze_calculation_error, {"output_file": str(p)})
        assert got_type == "screened_hybrid_spin_error", (got_type, message)
        assert message.startswith("HSEsol (HSE-type screened hybrid)") and "PBEsol0-3c" in message
        assert got_type not in mgr.RECOVERABLE_ERRORS
    assert _quiet(mgr.analyze_calculation_error, {"output_file": str(GUESSP)})[0] == "memory_error"


def test_it_is_not_auto_recovered(tmp_path):
    from mace.queue.manager import EnhancedCrystalQueueManager
    from mace.recovery import resubmit
    mgr = EnhancedCrystalQueueManager(d12_dir=str(tmp_path), db_path=str(tmp_path / "materials.db"),
                                      enable_tracking=True, organize_outputs=False)
    assert mgr.attempt_error_recovery({"calc_id": "x"}, "screened_hybrid_spin_error", "m") is False
    assert resubmit._no_recovery_reason("screened_hybrid_spin_error", "") == (
        "more memory cannot help; the functional is the user's to change")


@pytest.mark.parametrize("path", CAUGHT, ids=lambda p: p.name)
def test_the_error_report_does_not_suggest_more_memory(tmp_path, path):
    from mace.recovery.detector import CrystalErrorDetector
    det = CrystalErrorDetector(str(tmp_path), str(tmp_path / "d.db"), enable_tracking=False)
    res = det.analyze_output_file(path)
    assert res["error_type"] == "screened_hybrid_spin_error", res["error_type"]
    assert res["recoverable"] is False
    assert not any(a["action"] == "increase_memory" for a in det.suggest_recovery_actions(res))


def test_the_failure_sentence():
    from mace.recovery import failure_text
    for name in ("screened_hybrid_spin_error", "local_screened_hybrid_spin_error", "screened_hybrid_spin"):
        assert failure_text.sentence(name) == "a screened hybrid failed on a high-spin state"


def test_the_gui_failed_list_names_the_functional(tmp_path):
    from mace.gui import batch
    folder = tmp_path / "runs"
    folder.mkdir()
    (folder / FM.name).write_bytes(FM.read_bytes())
    assert "screened_hybrid_spin" in batch.ERROR_BUCKETS
    rows = batch.scan(tmp_path, folder, "failed", None, False)["rows"]
    assert [r["bucket"] for r in rows] == ["screened_hybrid_spin"], rows
    assert rows[0]["why_not"] == ("HSE-type hybrid crashed on a high-spin open-shell state: more memory won't help; "
                                  "change the functional (PBEsol0-3c converged where HSEsol-3c crashed)")


@pytest.mark.skipif(_module_in_login_shell(),
                    reason="a login shell here has `module`: the job script would load the real CRYSTAL")
def test_a_tracked_mace_run_says_so_and_stores_it(box):  # noqa: F811
    """`mace run --track` on a stub CRYSTAL that prints the FM crash and exits 1."""
    stub = f"#!/bin/bash\ncat {FM}\nexit 1\n"
    for name in ("Pcrystal", "crystal"):
        _exe(box.root / "ebroot" / "bin" / name, stub)
    box.deck("cri3.d12")
    r = box.run("--track", "-n", "1", "cri3.d12")
    assert r.returncode == 1, r.text
    assert "CRYSTAL did not finish (screened_hybrid_spin)" in r.stdout, r.stdout
    con = sqlite3.connect(str(box.work / "materials.db"))
    (error_type,), = con.execute("SELECT error_type FROM calculations").fetchall()
    con.close()
    assert error_type == "local_screened_hybrid_spin_error"
