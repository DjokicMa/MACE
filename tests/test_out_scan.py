"""OUT-SCAN (round 70, Q8a): `mace completion` lists the runs of every MACE code in a folder.

CRYSTAL's .out files are scanned and reported exactly as before (``mace.codes.crystal.classify``); the
runs of every other code (QE ``.pwo``, LAMMPS ``.log``) are found through ``mace.codes.outputs.scan`` and
classified by that code's own classifier, one block per code after CRYSTAL's summary.

Fixtures are the committed real runs: QE's PQ-H0 fixtures staged with ``tests/test_codes_qe_read.py``'s
``stage``, LAMMPS's PL-HP1 runs assembled with ``tests/test_codes_lammps_read.py``'s ``assemble``, and
the CRYSTAL23 outputs of ``examples/gui/outputs``. Every command runs ``mace_cli`` as a subprocess.
"""
import io
import os
import re
import shutil
import subprocess
import sys
import tokenize
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from fake_code import dev_fakes  # noqa: F401  (a fixture)
from test_codes_lammps_read import assemble
from test_codes_qe_read import stage

from mace import codes

MACE_CLI = REPO_ROOT / "mace_cli"
EXAMPLES = REPO_ROOT / "examples" / "gui" / "outputs"
RULE = "=" * 70
DASH = "-" * 70

# `mace --no-banner completion -d <copy of examples/gui/outputs/*.out>` at the base 29249609
# (captured 2026-11-11 for OUT-SCAN step 0); `-r` printed the same bytes as the default.
BASE_DEFAULT = (
    "\n" + RULE + "\nCALCULATION STATUS SUMMARY\n" + RULE + "\nTotal files scanned: 3\n\n"
    "✓ COMPLETED: 1 calculation(s)\n  └─ Single point energy (SP): 1\n\n"
    "✗ ERRORS: 1 calculation(s)\n  └─ SCF convergence failure: 1\n\n"
    "⧗ ONGOING/INCOMPLETE: 1 calculation(s)\n")
BASE_DETAILED = BASE_DEFAULT + (
    "\n" + RULE + "\nDETAILED FILE LISTINGS\n" + RULE + "\n"
    "\nTOO MANY SCF (SCF convergence failure) (1 files):\n" + DASH + "\n  • graphene_slab_sp\n"
    "\nCOMPLETESP (1 files):\n" + DASH + "\n  • Si_sp\n"
    "\nONGOING (1 files):\n" + DASH + "\n  • Ag2Br3_opt_unfinished\n")
NO_OUT = "\nNo .out files found in current directory.\n"      # classify.print_summary at the base

# What each fixture is, from its own lines (V2):
# - F04_diamond_relax.pwo:521 "End of BFGS Geometry Optimization" and :583 "JOB DONE." -> completed,
#   OPT_CONVERGED (tests/test_codes_qe_read.py: MANIFEST classes[0]); its kind from
#   F04_diamond_relax.pwi:2 "calculation = 'relax'" -> OPT.
# - F13a_scf_maxstep.pwo:170 "convergence NOT achieved after   3 iterations: stopping" -> failed,
#   SCF_NOT_CONVERGED (tests/test_codes_qe_read.py:222-225); it has no input beside it.
# - h3-EC-opt: MANIFEST observed_class MIN_CONVERGED -> ("completed", "MIN_CONVERGED")
#   (tests/test_codes_lammps_classify.py EXPECTED, :42); kind OPT from golden EC-opt/job.lmp:46
#   "minimize        0 0.02 500 5000".
# - h9-SOD-md-200k-kill20: job.log ends mid-row with no Total wall time and no ERROR -> ("unknown", None)
#   (tests/test_codes_lammps_classify.py:71-73); kind MD from its job.lmp:29 "run             200000".
# - examples/gui/outputs/Si_sp.out: a finished CRYSTAL SP (BASE_DEFAULT's "Single point energy (SP)").
QE_FIXTURES = ("F04_diamond_relax", "F13a_scf_maxstep")
LAMMPS_RUNS = (("h3-EC-opt", "ec_opt"), ("h9-SOD-md-200k-kill20", "sod_md_kill"))


def _env(tmp_path):
    env = dict(os.environ)
    env["MACE_NO_BANNER"] = "1"
    env["MACE_SITE_CONFIG"] = str(tmp_path / "site.yaml")
    for var in ("MACE_WORKFLOW_ID", "MACE_CONTEXT_DIR", "MACE_ISOLATION_MODE", "MACE_DEV_FAKE_CODES"):
        env.pop(var, None)
    return env


def _mace(tmp_path, *args):
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "completion", *args], cwd=str(tmp_path),
                       env=_env(tmp_path), capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def _crystal_only(dest):
    dest.mkdir(parents=True)
    for out in sorted(EXAMPLES.glob("*.out")):
        shutil.copy(out, dest / out.name)
    return dest


def _put_run(dest, tmp_path):
    """The QE fixtures, both LAMMPS runs (their ``job.*`` files renamed to one stem each, so the two
    runs share a folder: the classifier reads its siblings by stem), Si_sp.out and a ``.log`` that is
    not a LAMMPS log, all in ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    for fid in QE_FIXTURES:
        src = stage(fid, tmp_path / "staged-qe").parent
        for f in src.iterdir():
            shutil.copy(f, dest / f.name)
    for rid, stem in LAMMPS_RUNS:
        src = assemble(rid, tmp_path / "staged-lammps" / rid).parent
        for f in src.iterdir():
            shutil.copy(f, dest / (stem + f.name[len("job"):] if f.name.startswith("job") else f.name))
    shutil.copy(EXAMPLES / "Si_sp.out", dest / "Si_sp.out")
    (dest / "notes.log").write_text("submitted on Tuesday\n")
    return dest


QE_BLOCK = ("\n" + RULE + "\nQuantum ESPRESSO (.pwo)\n" + RULE + "\nTotal files scanned: 2\n"
            "\n✓ COMPLETED: 1 calculation(s)\n  └─ Geometry optimization (OPT): 1\n"
            "\n✗ ERRORS: 1 calculation(s)\n  └─ SCF_NOT_CONVERGED: 1\n")
# a run with no end line and no error line (h9's job.log ends mid-row): still running, or stopped (REV-P1-A 24)
LAMMPS_BLOCK = ("\n" + RULE + "\nLAMMPS (.log)\n" + RULE + "\nTotal files scanned: 2\n"
                "\n✓ COMPLETED: 1 calculation(s)\n  └─ Geometry optimization (OPT): 1\n"
                "\n? NO END LINE: 1 calculation(s) (still running, or stopped without an error line)\n")
# beside other codes' runs CRYSTAL's block has its code's title, and "Total files scanned" counts its own
# outputs, as every code's block does (UXR2-ad row 3): Si_sp.out = 1
CRYSTAL_ONE_SP = ("\n" + RULE + "\nCRYSTAL calculations\n" + RULE + "\nTotal files scanned: 1\n\n"
                  "✓ COMPLETED: 1 calculation(s)\n  └─ Single point energy (SP): 1\n")


# --- 1. a CRYSTAL-only folder prints the base's bytes ---------------------------------------------------------

def test_crystal_only_folder_is_unchanged(tmp_path):
    folder = _crystal_only(tmp_path / "cry")
    (folder / "notes.log").write_text("not a LAMMPS log\n")       # never claimed: the output stays the base's
    assert _mace(tmp_path, "-d", str(folder)) == BASE_DEFAULT
    assert _mace(tmp_path, "-d", str(folder), "--detailed") == BASE_DETAILED
    assert _mace(tmp_path, "-d", str(folder), "-r") == BASE_DEFAULT


# --- 2. QE and LAMMPS runs are listed, each by its own classifier ----------------------------------------------

def test_qe_and_lammps_runs_are_listed(tmp_path):
    folder = _put_run(tmp_path / "mixed", tmp_path)
    out = _mace(tmp_path, "-d", str(folder))
    assert out == CRYSTAL_ONE_SP + QE_BLOCK + LAMMPS_BLOCK
    assert "notes" not in out

    detailed = _mace(tmp_path, "-d", str(folder), "--detailed")
    assert detailed.startswith(CRYSTAL_ONE_SP + "\n" + RULE + "\nDETAILED FILE LISTINGS\n")
    qe = detailed[detailed.index("Quantum ESPRESSO (.pwo)"):detailed.index("LAMMPS (.log)")]
    assert "\nCOMPLETED: Geometry optimization (OPT) (1 files):\n" + DASH + "\n  • F04_diamond_relax.pwo\n" in qe
    assert "\nSCF_NOT_CONVERGED (1 files):\n" + DASH + "\n  • F13a_scf_maxstep.pwo\n" in qe
    lammps = detailed[detailed.index("LAMMPS (.log)"):]
    assert "\nCOMPLETED: Geometry optimization (OPT) (1 files):\n" + DASH + "\n  • ec_opt.log\n" in lammps
    assert "\nNO END LINE (1 files):\n" + DASH + "\n  • sod_md_kill.log\n" in lammps
    assert "notes.log" not in detailed


def test_recursive_scan_finds_runs_in_workflow_step_folders(tmp_path):
    root = tmp_path / "wf"
    _put_run(root / "workflow_outputs" / "step_001_OPT" / "mat", tmp_path)
    flat = _mace(tmp_path, "-d", str(root))
    assert flat == NO_OUT                                   # nothing at the top: the base's message
    deep = _mace(tmp_path, "-d", str(root), "-r")
    assert deep == CRYSTAL_ONE_SP + QE_BLOCK + LAMMPS_BLOCK
    detailed = _mace(tmp_path, "-d", str(root), "-r", "--detailed")
    assert "  • workflow_outputs/step_001_OPT/mat/F13a_scf_maxstep.pwo\n" in detailed
    assert "  • workflow_outputs/step_001_OPT/mat/sod_md_kill.log\n" in detailed


# --- 3. only other codes; an empty folder -----------------------------------------------------------------------

def test_only_other_codes(tmp_path):
    folder = _put_run(tmp_path / "others", tmp_path)
    (folder / "Si_sp.out").unlink()
    out = _mace(tmp_path, "-d", str(folder))
    assert "No .out files found" not in out                 # it would contradict the blocks (brief §1.2)
    assert "CALCULATION STATUS SUMMARY" not in out
    assert out == QE_BLOCK + LAMMPS_BLOCK


def test_empty_folder_message_unchanged(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _mace(tmp_path, "-d", str(empty)) == NO_OUT
    (empty / "notes.log").write_text("submitted on Tuesday\n")
    assert _mace(tmp_path, "-d", str(empty)) == NO_OUT


# --- 4. organizing stays CRYSTAL's ------------------------------------------------------------------------------

def test_organize_leaves_other_codes(tmp_path):
    folder = _put_run(tmp_path / "mixed", tmp_path)
    before = sorted(p.name for p in folder.iterdir() if p.name != "Si_sp.out")
    out = _mace(tmp_path, "-d", str(folder), "--organize")
    # one sentence (wrapped at 79 columns), after a blank line
    assert ("\n\nQuantum ESPRESSO and LAMMPS runs are listed, not moved: --organize works on\nCRYSTAL outputs\n"
            in out)
    assert (folder / "sorted" / "completesp" / "Si_sp.out").is_file()
    assert sorted(p.name for p in folder.iterdir() if p.name != "sorted") == before
    zombie = _mace(tmp_path, "-d", str(folder), "--remove-zombie-jobs")
    assert ("\n\nQuantum ESPRESSO and LAMMPS runs are listed, not checked: --remove-zombie-jobs\nworks on "
            "CRYSTAL outputs\n" in zombie)


# --- 5. the shared scan is code-neutral -------------------------------------------------------------------------

@pytest.mark.parametrize("dev_fakes", [{"with_py": False}], indirect=True)
def test_scan_is_code_neutral(tmp_path, dev_fakes):
    from mace.codes import outputs
    # the dev fake FAKE's output document (mace/codes/devfakes/fake.py: OUTPUT_MARK, classify, _calc_kind)
    (tmp_path / "run1.out.json").write_text(
        '{"mace_fake_output": "fake", "status": "failed", "error": "FAKE_SCF", "calc": {"calc_type": "OPT"}}')
    (tmp_path / "other.json").write_text('{"mace_fake_output": "fake"}')     # not a FAKE output file name
    rows = outputs.scan(tmp_path)
    assert [(r.path.name, r.code, r.label, r.outcome, r.error_class, r.calc_kind) for r in rows] == [
        ("run1.out.json", "fake", codes.entry("fake").display_name, "failed", "FAKE_SCF", "OPT")]
    assert outputs.scan(tmp_path / "missing") == []

    source = (REPO_ROOT / "mace" / "codes" / "outputs.py").read_text(encoding="utf-8")
    words = set()
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type in (tokenize.NAME, tokenize.STRING, tokenize.COMMENT):
            words.update(w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", tok.string))
    registered = {n.lower() for n in codes.names(include_hidden=True)}
    assert registered and not (words & registered)


def test_scan_rows_of_the_real_fixtures(tmp_path):
    from mace.codes import outputs
    folder = _put_run(tmp_path / "root" / "mixed", tmp_path)
    rows = outputs.scan(folder)
    assert [(r.path.name, r.code, r.outcome, r.error_class, r.calc_kind) for r in rows] == [
        ("F04_diamond_relax.pwo", "qe", "completed", "OPT_CONVERGED", "OPT"),
        ("F13a_scf_maxstep.pwo", "qe", "failed", "SCF_NOT_CONVERGED", None),
        ("ec_opt.log", "lammps", "completed", "MIN_CONVERGED", "OPT"),
        ("sod_md_kill.log", "lammps", "unknown", None, "MD")]
    assert {r.label for r in rows} == {codes.entry("qe").display_name, codes.entry("lammps").display_name}
    assert outputs.scan(folder.parent) == []
    assert len(outputs.scan(folder.parent, recursive=True)) == 4


# --- 6. an output that cannot be read; the help's status rows ---------------------------------------------------

@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a file of mode 000")
def test_an_unreadable_output_is_listed_not_dropped(tmp_path):
    from mace.codes import outputs
    folder = tmp_path / "locked"
    folder.mkdir()
    src = stage("F04_diamond_relax", tmp_path / "staged-qe")
    shutil.copy(src, folder / "locked_relax.pwo")
    (folder / "locked_relax.pwo").chmod(0)
    try:
        rows = outputs.scan(folder)
        # base (REV-P1-A nit 32): the head read gave b"" on OSError, no code claimed the file, and it was dropped
        assert [(r.path.name, r.code, r.outcome, r.error_class) for r in rows] == [
            ("locked_relax.pwo", "qe", "unknown", "unreadable")]
        out = _mace(tmp_path, "-d", str(folder))
        assert "\n? NOT READABLE: 1 file(s) (MACE could not open them)\n" in out
        assert "NO END LINE" not in out
        detailed = _mace(tmp_path, "-d", str(folder), "--detailed")
        assert "\nNOT READABLE (1 files):\n" + DASH + "\n  • locked_relax.pwo\n" in detailed
    finally:
        (folder / "locked_relax.pwo").chmod(0o644)


def test_status_rows_of_the_help_keep_one_label_column():
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "completion", "--help"], cwd=str(REPO_ROOT),
                       env=dict(os.environ, MACE_NO_BANNER="1", COLUMNS="100"), capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr
    rows = r.stdout[r.stdout.index("Status categories:"):].splitlines()[1:]
    rows = [l for l in rows if l.strip()]
    # every row: two spaces, a label of at most 10 characters padded to 11, then the text (a continuation line
    # starts at the text column)
    assert rows and all(l[:2] == "  " and l[13] != " " and (l[2] != " " or not l[2:13].strip()) for l in rows), rows
    assert "  Other      " in r.stdout and "no end line (running or stopped)" in r.stdout
    assert "unknown\n" not in r.stdout.split("Status categories:")[1]
