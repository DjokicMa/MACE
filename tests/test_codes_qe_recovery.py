"""Quantum ESPRESSO's recovery table (contracts/QE.md Q13; QL-J, W20).

Handler level, in this process, on folders assembled in ``tmp_path`` from PQ-H0's committed pw.x outputs
(``tests/data/qe/<id>/``, ``.gz`` gunzipped here, never by product code) and, where a fixture has no ``.pwi``, PQ-B's
golden input and sidecar of the same kind (``golden_inputs/diamond_sp`` for an SCF, ``diamond_relax`` for a relax).
The classes come from ``tests/data/qe/MANIFEST.json`` (V2), never from a list typed here.
"""
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

from mace import codes
from mace.core.run import Outcome, RunFacts, RunHandle

QE_DATA = REPO_ROOT / "tests" / "data" / "qe"
MANIFEST = json.loads((QE_DATA / "MANIFEST.json").read_text())["fixtures"]
GOLDEN = QE_DATA / "golden_inputs"
ACTION = ("SCF_NOT_CONVERGED", "OPT_MAXSTEP", "WALLTIME_CLEAN")
NEVER = ("INPUT_ERROR", "PSEUDO_CHANGED", "EXX_NOT_CONVERGED")
WALLTIME_STOP = "raise the walltime (mace submit --walltime) and resubmit"        # Q13 :411


def fixtures_of(classes):
    return sorted(f for f, row in MANIFEST.items() if row["classes"][0] in classes)


def assemble(fx, dest):
    """``dest/job.{pwi,pwo,xml}`` from fixture ``fx``; PQ-B's golden input and sidecar when it has no ``.pwi``."""
    dest.mkdir(parents=True, exist_ok=True)
    for p in sorted((QE_DATA / fx).iterdir()):
        name, data = p.name, p.read_bytes()
        if name.endswith(".gz"):
            name, data = name[:-3], gzip.decompress(data)
        (dest / ("job" + Path(name).suffix)).write_bytes(data)
    if not (dest / "job.pwi").is_file():
        kind = "diamond_relax" if MANIFEST[fx]["classes"][0].startswith("OPT") else "diamond_sp"
        for suffix in (".pwi", ".mace.json", ".pseudo.sha256"):
            shutil.copyfile(GOLDEN / kind / ("job" + suffix), dest / ("job" + suffix))
    return dest


def snapshot(folder):
    return {p.name: p.read_bytes() for p in sorted(Path(folder).iterdir())}


def run(folder, cls, attempt=1, options=None):
    h = codes.get("qe").recovery_handlers()[cls]
    facts = RunFacts(outcome=Outcome.STOPPED, error_class=cls)
    return h(RunHandle(material_id="m", code="qe", work_dir=str(folder), job_name="job"), facts, attempt,
             options=options or {})


def last_positions(text):
    """The rows after the last ATOMIC_POSITIONS header (label + three numbers)."""
    lines = text.splitlines()
    at = max(i for i, l in enumerate(lines) if l.strip().startswith("ATOMIC_POSITIONS"))
    rows = []
    for l in lines[at + 1:]:
        w = l.split()
        if len(w) < 4:
            break
        try:
            rows.append([float(x) for x in w[1:4]])
        except ValueError:
            break
    return lines[at], rows


def namelist_value(text, key):
    m = re.search(r"(?m)^\s*%s\s*=\s*(\S+)" % re.escape(key), text)
    return m.group(1) if m else None


# --- (1) every Q13 class with an action reaches it -----------------------------------------------------------

@pytest.mark.parametrize("fx", fixtures_of(ACTION))
def test_every_class_reaches_its_action(tmp_path, fx):
    cls = MANIFEST[fx]["classes"][0]
    work = assemble(fx, tmp_path / "w")
    before = snapshot(work)
    old = (work / "job.pwi").read_text()
    got = run(work, cls)
    if cls == "SCF_NOT_CONVERGED":
        assert got.stop is None, got.stop
        new = (work / "job.pwi").read_text()
        # Q13 :407: mixing_beta = min(the input's, 0.3); INPUT_PW's default 0.7 when the input has none
        assert namelist_value(new, "mixing_beta") == "0.3"
        # X9: electron_maxstep is never touched (F18d_label_7char.pwi:25 "1"; golden diamond_sp "1600")
        assert namelist_value(new, "electron_maxstep") == namelist_value(old, "electron_maxstep")
        assert (work / "job.pwi.prev1").read_bytes() == before["job.pwi"]
        assert (work / "job.pwo.prev1").read_bytes() == before["job.pwo"]
    elif cls == "OPT_MAXSTEP":
        assert got.stop is None, got.stop
        new = (work / "job.pwi").read_text()
        header, rows = last_positions(new)
        assert header == "ATOMIC_POSITIONS crystal"
        out_header, out_rows = last_positions(before["job.pwo"].decode(errors="replace"))
        if "crystal" in out_header:
            # the last stdout block (F13b .pwo:449-451, F24vc .pwo:479-...): the same fractional coordinates
            assert len(rows) == len(out_rows)
            for a, b in zip(rows, out_rows):
                assert a == pytest.approx(b, abs=1e-8)
        for key in ("cell_dofree", "nstep", "calculation"):
            assert namelist_value(new, key) == namelist_value(old, key)
        if namelist_value(old, "calculation") == "'vc-relax'":
            assert "CELL_PARAMETERS angstrom" in new
        else:
            assert new.count("CELL_PARAMETERS") == old.count("CELL_PARAMETERS")
    else:                                                         # WALLTIME_CLEAN of an SP: F13c, F14
        assert got.stop == WALLTIME_STOP and got.input is None
        assert snapshot(work) == before


# --- (2) never retried --------------------------------------------------------------------------------------

@pytest.mark.parametrize("fx", fixtures_of(NEVER))
def test_never_retried_classes_change_nothing(tmp_path, fx):
    from mace.recovery import code_recovery
    cls = MANIFEST[fx]["classes"][0]
    assert cls not in codes.get("qe").recovery_handlers()
    work = assemble(fx, tmp_path / "w")
    before = snapshot(work)
    engine = type("E", (), {"code_overrides": {}})()
    h, cap, options, n, stop = code_recovery.decide(engine, {"code": "qe", "error_type": cls, "calc_id": "c"})
    assert h is None and stop
    assert snapshot(work) == before


@pytest.mark.parametrize("cls", ("MEMORY", "UNKNOWN_END", "no_output"))
def test_other_stops_have_no_handler(cls):
    assert cls not in codes.get("qe").recovery_handlers()


# --- (3) the input's own lines --------------------------------------------------------------------------------

def test_if_pos_columns_are_kept(tmp_path):
    work = assemble("F13b_relax_nstep2", tmp_path / "w")
    pwi = work / "job.pwi"
    lines = pwi.read_text().splitlines()
    at = next(i for i, l in enumerate(lines) if l.startswith("ATOMIC_POSITIONS"))
    lines[at + 1] += " 0 0 0"                                     # a documented copy: atom 1 fixed
    pwi.write_text("\n".join(lines) + "\n")
    assert run(work, "OPT_MAXSTEP").stop is None
    new = pwi.read_text().splitlines()
    at = next(i for i, l in enumerate(new) if l.startswith("ATOMIC_POSITIONS"))
    assert new[at + 1].split()[-3:] == ["0", "0", "0"] and len(new[at + 2].split()) == 4


def test_ibrav_dofree_vc_relax_stops(tmp_path):
    work = assemble("F24_polyacetylene_vc_x", tmp_path / "w")
    pwi = work / "job.pwi"
    text = pwi.read_text()
    assert "cell_dofree = 'x'" in text
    pwi.write_text(text.replace("cell_dofree = 'x'", "cell_dofree = 'ibrav'"))
    before = snapshot(work)
    got = run(work, "OPT_MAXSTEP")
    assert got.stop == "a restart of an ibrav-constrained vc-relax is not automatic"
    assert snapshot(work) == before


# --- (4) .prev<N> per attempt ------------------------------------------------------------------------------------

def test_two_attempts_give_prev1_then_prev2(tmp_path):
    work = assemble("F13b_relax_nstep2", tmp_path / "w")
    pwo = (work / "job.pwo").read_bytes()
    assert run(work, "OPT_MAXSTEP", 1).prev == 1
    (work / "job.pwo").write_bytes(pwo)
    assert run(work, "OPT_MAXSTEP", 2).prev == 2
    # hand count: two attempts, one .prev<N> of .pwi and .pwo each
    assert sorted(p.name for p in work.glob("job.*.prev*")) == ["job.pwi.prev1", "job.pwi.prev2",
                                                               "job.pwo.prev1", "job.pwo.prev2"]
    record = json.loads((work / "job.mace.json").read_text())["run"]["qe"]["recovery"]
    assert [e["prev"] for e in record] == [1, 2] and [e["attempt"] for e in record] == [1, 2]


# --- (5) restart_artifacts and stage_restart -----------------------------------------------------------------------

def test_restart_artifacts_and_stage_restart(tmp_path):
    from mace.codes.handoff import RESTART_NEEDS_SAME_CODE
    from mace.core.refusal import RefusedError
    qe = codes.get("qe")
    work = assemble("F03_diamond_pbe_scf", tmp_path / "w")
    arts = qe.restart_artifacts(RunHandle(material_id="m", code="qe", work_dir=str(work), job_name="job"))
    assert [(a.kind, Path(a.path).name, a.code) for a in arts] == [("structure", "job.xml", "qe"),
                                                                   ("log", "job.pwo", "qe")]
    assert all(a.sha256 for a in arts)
    assert qe.stage_restart({"calc_type": "SP"}, {"code": "qe"}, work, "job") is None
    with pytest.raises(RefusedError) as e:
        qe.stage_restart({"calc_type": "BAND"}, {"code": "lammps"}, work, "job")
    want = RESTART_NEEDS_SAME_CODE.format(kind="BAND", child=codes.entry("qe").label,
                                          parent=codes.entry("lammps").label)
    assert e.value.refusals[0].reason == want and e.value.refusals[0].category == "handoff"


# --- (6) the user's values (decision 58) ---------------------------------------------------------------------------

def test_options_and_overrides(tmp_path, capsys):
    from mace.recovery import code_recovery
    from mace.recovery.recovery import ErrorRecoveryEngine
    work = assemble("F18d_label_7char", tmp_path / "w")
    assert run(work, "SCF_NOT_CONVERGED", options={"mixing_beta": 0.2}).stop is None
    assert namelist_value((work / "job.pwi").read_text(), "mixing_beta") == "0.2"
    shipped = REPO_ROOT / "mace" / "config" / "recovery_config.yaml"
    cfg = tmp_path / "recovery_config.yaml"
    # the shipped file with a codes: block appended: CRYSTAL's merged config equals the shipped file's own
    cfg.write_text(shipped.read_text() + "\ncodes:\n  qe:\n    SCF_NOT_CONVERGED: {max_retries: 0}\n    NOPE: {max_retries: 1}\n"
                   "    DIAG_FAILED: {shade: 1}\n  nocode: {}\n")
    base = ErrorRecoveryEngine(str(tmp_path / "a.db"), str(shipped))
    eng = ErrorRecoveryEngine(str(tmp_path / "b.db"), str(cfg))
    text = capsys.readouterr().out
    assert eng.config == base.config                                # codes: never reaches CRYSTAL's config
    assert eng.code_overrides == {"qe": {"SCF_NOT_CONVERGED": {"max_retries": 0}, "DIAG_FAILED": {}}}
    for name in ("NOPE", "shade", "nocode"):
        assert name in text
    stop = code_recovery.decide(eng, {"code": "qe", "error_type": "SCF_NOT_CONVERGED", "calc_id": "x"})[4]
    assert stop == "SCF_NOT_CONVERGED recovery is off (max_retries 0 in recovery_config.yaml)"
    out = tmp_path / "saved.yaml"
    eng.explicit_config_path = out
    eng.save_default_config()
    assert "codes" not in out.read_text()


# --- (1b) documented one-line copies: the classes with no real output, 2D and 0D (not on a real output: PQ-HPCC) ---

def edited(fx, dest, edit):
    """``assemble(fx)`` with one documented line of its ``.pwo`` changed by ``edit(lines) -> lines``; the class
    classify gives the copy."""
    work = assemble(fx, dest)
    out = work / "job.pwo"
    out.write_text("".join(edit(out.read_text().splitlines(keepends=True))))
    return work, codes.get("qe").classify(out)[1]


def _at(lines, text):
    return next(i for i, l in enumerate(lines) if text in l)


def _replace(marker, line):
    return lambda ls: ls[:_at(ls, marker)] + [line] + ls[_at(ls, marker) + 1:]


def _insert_after(marker, line):
    return lambda ls: ls[:_at(ls, marker) + 1] + [line] + ls[_at(ls, marker) + 1:]


def _insert_before(marker, line):
    return lambda ls: ls[:_at(ls, marker)] + [line] + ls[_at(ls, marker):]


# F24_polyacetylene_vc_x.pwo:468 "     The maximum number of steps has been reached." (the line each copy replaces)
F24_MAXSTEP = "The maximum number of steps has been reached."
# LAXlib/cdiaghg.f90:521 errore text "problems computing cholesky" (classify.py DIAG_RE), inserted after F03's
# first SCF iteration line (F03_diamond_pbe_scf.pwo:196 "     iteration #  1     ecut=    82.00 Ry     beta= 0.70")
CHOLESKY = "     problems computing cholesky\n"
# the "bfgs failed after" stop of bfgs_module.f90:1110 (PQ_H0_REPORT.md :343; classify.py BFGS_FAILED_RE), in the
# five-space indent of pw.x's other BFGS lines (F24_polyacetylene_vc_x.pwo:468); not on a real output (PQ-HPCC)
BFGS_FAILED = "     bfgs failed after   2 scf cycles and   2 bfgs steps, convergence not achieved\n"
# F13c_max_seconds.pwo:433 "     Maximum CPU time exceeded"
CPU_TIME = "     Maximum CPU time exceeded\n"
# F13a_scf_maxstep.pwo:170 "     convergence NOT achieved after   3 iterations: stopping"
SCF_STOP = "     convergence NOT achieved after   3 iterations: stopping\n"


def test_diag_failed_switches_to_cg_once(tmp_path):
    work, cls = edited("F03_diamond_pbe_scf", tmp_path / "w", _insert_after("iteration #  1", CHOLESKY))
    assert cls == "DIAG_FAILED"
    assert namelist_value((work / "job.pwi").read_text(), "diagonalization") is None   # F03 .pwi: none given
    got = run(work, cls)
    assert got.stop is None and namelist_value((work / "job.pwi").read_text(), "diagonalization") == "'cg'"
    before = snapshot(work)
    assert run(work, cls).stop                                          # already cg: a stop, nothing written
    assert snapshot(work) == before


@pytest.mark.parametrize("line,want", [(BFGS_FAILED, "OPT_BFGS_FAILED"), (CPU_TIME, "WALLTIME_CLEAN")])
def test_a_vc_relax_restarts_from_its_last_geometry(tmp_path, line, want):
    work, cls = edited("F24_polyacetylene_vc_x", tmp_path / "w", _replace(F24_MAXSTEP, line))
    assert cls == want
    old = (work / "job.pwi").read_text()
    got = run(work, cls)
    assert got.stop is None, got.stop
    new = (work / "job.pwi").read_text()
    # the last stdout cards (F24_polyacetylene_vc_x.pwo:474 CELL_PARAMETERS (angstrom), :479 ATOMIC_POSITIONS)
    assert "CELL_PARAMETERS angstrom" in new and last_positions(new)[0] == "ATOMIC_POSITIONS crystal"
    for key in ("cell_dofree", "nstep", "calculation"):
        assert namelist_value(new, key) == namelist_value(old, key)


def test_a_2d_vc_relax_keeps_its_vacuum_row(tmp_path):
    # F08b_hbn_vcrelax_2dxy.pwo: F24vc's :468 line inserted before its "End of BFGS Geometry Optimization" (:724)
    work, cls = edited("F08b_hbn_vcrelax_2dxy", tmp_path / "w",
                       _insert_before("End of BFGS", "     %s\n" % F24_MAXSTEP))
    assert cls == "OPT_MAXSTEP"
    assert run(work, cls).stop is None
    text = (work / "job.pwi").read_text()
    new = text.splitlines()
    at = new.index("CELL_PARAMETERS angstrom")
    # the vacuum row, F08b_hbn_vcrelax_2dxy.pwi:46 "  0 0 20": 2Dxy never moves it
    assert [float(x) for x in new[at + 3].split()] == pytest.approx([0, 0, 20])
    assert namelist_value(text, "cell_dofree") == "'2Dxy'"
    assert namelist_value(text, "assume_isolated") == "'2D'"            # F08b_hbn_vcrelax_2dxy.pwi:28


def test_a_0d_scf_keeps_assume_isolated(tmp_path):
    # F26_ec_mt_vac20.pwo:351 "convergence has been achieved in  11 iterations" -> F13a's :170 stop line
    work, cls = edited("F26_ec_mt_vac20", tmp_path / "w", _replace("convergence has been achieved", SCF_STOP))
    assert cls == "SCF_NOT_CONVERGED"
    assert run(work, cls).stop is None
    new = (work / "job.pwi").read_text()
    assert namelist_value(new, "mixing_beta") == "0.3"
    assert namelist_value(new, "assume_isolated") == "'mt'"            # F26_ec_mt_vac20.pwi:23


def test_a_single_point_out_of_time_asks_for_more_walltime(tmp_path):
    # WALLTIME_HARD (the callback's SLURM verdict) on an SCF: Q13 :411, nothing written
    work = assemble("F13c_max_seconds", tmp_path / "w")
    before = snapshot(work)
    assert run(work, "WALLTIME_HARD").stop == WALLTIME_STOP
    assert snapshot(work) == before


def test_the_collected_cases_match_the_manifest():
    # §5.7: the parametrized cases come from the MANIFEST rows (QE at 43ccc33f: 5 SCF_NOT_CONVERGED, 3 OPT_MAXSTEP,
    # 2 WALLTIME_CLEAN; 11 INPUT_ERROR, 1 PSEUDO_CHANGED, 1 EXX_NOT_CONVERGED)
    count = lambda c: len(fixtures_of((c,)))
    assert [count(c) for c in ACTION] == [5, 3, 2]
    assert [count(c) for c in NEVER] == [11, 1, 1]


# --- (6) through the job callback: fake SLURM, the real manager.py child (tests/test_queue_callback_codes.py) -----

def end_ago(**delta):
    """A sacct End relative to the test's clock (never a fixed date: STALE_END_DAYS = 3.0, manager.py)."""
    from datetime import datetime, timedelta
    return (datetime.now() - timedelta(**(delta or {"minutes": 5}))).replace(microsecond=0).isoformat()


def child_env(root, fake):
    """The callback's and `mace_cli`'s environment: tests/test_queue_callback_codes.py's, an isolated site file."""
    from test_queue_callback_codes import _env
    from test_submitqe_template import FIXTURE_SITE
    env = _env(root, fake)
    site = root / "site.toml"
    if not site.is_file():
        site.write_text(FIXTURE_SITE)
    env.update(MACE_SITE_CONFIG=str(site), MACE_HOSTNAME="dev-amd20.hpcc.msu.edu")
    env.pop("MACE_RECOVER_MAX_AGE_DAYS", None)
    return env


def render_job_sh(root, files, name, *args):
    """``<name>``'s job script as `mace submit --nosubmit <args> <name>` writes it (``files`` copied into a fresh
    folder, ``.gz`` gunzipped; isolated site file; fake SLURM, nothing submitted); (its text, the folder)."""
    from fake_slurm import FakeSlurm
    work = root / "render"
    work.mkdir(parents=True)
    for p in files:
        if p.suffix == ".gz":
            (work / p.name[:-3]).write_bytes(gzip.decompress(p.read_bytes()))
        else:
            shutil.copyfile(p, work / p.name)
    fake = FakeSlurm(root / "render-fs")
    env = child_env(root, fake)
    env["MACE_QE_PSEUDO_ROOT"] = os.environ.get("MACE_QE_PSEUDO_ROOT", "")
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "submit", "--nosubmit", *args,
                           name], cwd=str(work), env=env, input="y\n", capture_output=True, text=True, timeout=600)
    sh = work / (Path(name).stem + ".sh")
    assert proc.returncode == 0 and sh.is_file(), proc.stdout[-3000:] + proc.stderr[-3000:]
    assert fake.calls("sbatch") == []
    return sh.read_text(), work


@pytest.fixture(scope="module")
def job_sh(tmp_path_factory):
    """The rendered job scripts of PQ-B's golden diamond_sp and diamond_relax inputs (one render per module)."""
    root = tmp_path_factory.mktemp("render")
    return {kind: render_job_sh(root / kind, sorted((GOLDEN / kind).iterdir()), "job.pwi")[0]
            for kind in ("diamond_sp", "diamond_relax")}


def tracked(tmp_path, kind, out_text, job_sh, settings=None):
    """A QE row registered as `mace submit --track` registers it (job 5001), its output written after it."""
    from test_queue_callback_codes import fresh, manager
    work = tmp_path / "qe"
    work.mkdir()
    for suffix in (".pwi", ".mace.json", ".pseudo.sha256"):
        shutil.copyfile(GOLDEN / kind / ("job" + suffix), work / ("job" + suffix))
    if job_sh is not None:
        (work / "job.sh").write_text(job_sh)
    db = tmp_path / "materials.db"
    m = manager(db, work)
    calc_id = m.register_run(work / "job.pwi", work_dir=work, slurm_job_id="5001", status="submitted",
                             settings=settings)
    fresh(work / "job.pwo", text=out_text)
    return work, db, calc_id


def callback_run(tmp_path, db, work, state, end=None, fake_state=None, args=(), tag="fs"):
    """``manager.py --callback-mode completion`` as the job script's last line runs it; sacct gives job 5001's
    ``state`` and End."""
    from array_helpers import MANAGER
    from fake_slurm import FakeSlurm
    fake = FakeSlurm(tmp_path / tag, dict(fake_state or {}))
    fake.update(sacct={"5001": [["5001", state, end or end_ago()]]})
    env = child_env(tmp_path, fake)
    env.update(PYTHONPATH=str(REPO_ROOT), MACE_HOME=str(REPO_ROOT), MACE_DB_PATH=str(db))
    proc = subprocess.run([sys.executable, str(MANAGER), "--callback-mode", "completion", "--db-path", str(db),
                           *args], cwd=str(work), env=env, capture_output=True, text=True, timeout=300)
    text = proc.stdout + proc.stderr
    assert proc.returncode == 0 and "Traceback" not in text, text[-6000:]
    return fake, text


def db_rows(db):
    from array_helpers import rows
    return rows(db)


def cut(text, marker):
    """``text`` cut before the first line holding ``marker`` (a run killed before it printed that line)."""
    lines = text.splitlines(keepends=True)
    return "".join(lines[:_at(lines, marker)])


F13A_PWO = (QE_DATA / "F13a_scf_maxstep" / "F13a_scf_maxstep.pwo").read_text()
F13B_PWO = (QE_DATA / "F13b_relax_nstep2" / "F13b_relax_nstep2.pwo").read_text()
F03_PWO = (QE_DATA / "F03_diamond_pbe_scf" / "F03_diamond_pbe_scf.pwo").read_text()
F13D_PWO = (QE_DATA / "F13d_missing_upf" / "F13d_missing_upf.pwo").read_text()
TIME_LIMIT_LOG = ("[2026-11-04T12:53:46.235] error: *** JOB 5001 ON amr-026 CANCELLED AT 2026-11-04T12:53:46 DUE TO "
                  "TIME LIMIT ***\n")                     # the -o log line manager._walltime_kill_evidence reads


def assert_recovered(fake, text, db, work, calc_id, cls, code="qe", out="job.pwo"):
    """Exactly one sbatch of job.sh in the run folder, the new row submitted with the lineage and the code's
    recovery record, the parent superseded with its output on ``.prev1``; the new row."""
    rows = db_rows(db)
    parent = rows[calc_id]
    assert parent["status"] == "resubmitted" and parent["error_type"] == cls, (text or "")[-4000:]
    (sb,) = fake.calls("sbatch")
    assert sb["argv"][-1] == "job.sh" and Path(sb["cwd"]).resolve() == work.resolve()
    (new,) = [r for r in rows.values() if r["calc_id"] != calc_id]
    settings = json.loads(new["settings_json"])
    assert new["status"] == "submitted" and new["code"] == code and new["slurm_job_id"] == "5000"
    assert Path(new["job_script"]) == work / "job.sh"                    # the script submitted, on the row
    assert settings["parent_calc_id"] == calc_id and settings[code]["recovery"][-1]["class"] == cls
    if out:
        assert parent["output_file"].endswith(out + ".prev1") and (work / (out + ".prev1")).is_file()
    if text is not None:
        assert "resubmitted as job 5000 (%s)" % new["calc_id"] in text
    return new


def test_an_opt_at_its_step_limit_is_resubmitted_from_its_last_geometry(tmp_path, job_sh):
    # F13b_relax_nstep2.pwo:445 the step limit (OPT_MAXSTEP), its last ATOMIC_POSITIONS (crystal) at :449-451
    work, db, calc_id = tracked(tmp_path, "diamond_relax", F13B_PWO, job_sh["diamond_relax"])
    fake, text = callback_run(tmp_path, db, work, "COMPLETED")
    assert_recovered(fake, text, db, work, calc_id, "OPT_MAXSTEP")
    _, got = last_positions((work / "job.pwi").read_text())
    _, want = last_positions(F13B_PWO)
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert a == pytest.approx(b, abs=1e-8)


def test_an_opt_killed_at_the_time_limit_restarts_and_its_run_directory_goes(tmp_path, job_sh):
    # a hard kill as submitqe.sh leaves it: the run directory $scratch/$JOB/run-<id>, .job.scratch naming it, the
    # .pwo in the run folder cut before F13b's step-limit line (:445); SLURM TIMEOUT
    work, db, calc_id = tracked(tmp_path, "diamond_relax", cut(F13B_PWO, "The maximum number of steps"),
                                job_sh["diamond_relax"])
    run_dir = tmp_path / "scratch" / "qe" / "job" / "run-5001"
    (run_dir / "job.save").mkdir(parents=True)
    (work / ".job.scratch").write_text(str(run_dir) + "\n")
    (tmp_path / "scratch" / "qe" / "other").mkdir()
    (work / "job-5001.o").write_text(TIME_LIMIT_LOG)
    fake, text = callback_run(tmp_path, db, work, "TIMEOUT")
    assert_recovered(fake, text, db, work, calc_id, "WALLTIME_HARD")
    assert not run_dir.exists() and not run_dir.parent.exists() and (tmp_path / "scratch" / "qe" / "other").is_dir()
    assert (work / ".job.scratch.prev1").is_file() and not (work / ".job.scratch").exists()


@pytest.mark.parametrize("out,state,cls,why", [
    # F13d_missing_upf.pwo: the readpp errore (INPUT_ERROR, MANIFEST); Q13 :412 never retried
    (F13D_PWO, "FAILED", "INPUT_ERROR", None),
    # an SCF killed at the time limit (F03 cut before "convergence has been achieved", :274): Q13 :411
    (cut(F03_PWO, "convergence has been achieved"), "TIMEOUT", "WALLTIME_HARD", WALLTIME_STOP),
    # SLURM OUT_OF_MEMORY (Q12 MEMORY): Q13 :412 never retried
    (cut(F03_PWO, "convergence has been achieved"), "OUT_OF_MEMORY", "MEMORY", None),
], ids=["INPUT_ERROR", "WALLTIME_HARD-SP", "MEMORY"])
def test_a_stop_class_is_recorded_and_never_submitted(tmp_path, job_sh, out, state, cls, why):
    from mace.codes.qe.recovery import STOPS
    why = why or STOPS[cls]                                             # the table's own text, at run time
    work, db, calc_id = tracked(tmp_path, "diamond_sp", out, job_sh["diamond_sp"])
    if state == "TIMEOUT":
        (work / "job-5001.o").write_text(TIME_LIMIT_LOG)
    keep = lambda snap: {k: v for k, v in snap.items() if not k.startswith("materials.db")}
    before = keep(snapshot(work))
    fake, text = callback_run(tmp_path, db, work, state)
    row = db_rows(db)[calc_id]
    assert (row["status"], row["error_type"]) == ("failed", cls), text[-4000:]
    assert fake.calls("sbatch") == [] and len(db_rows(db)) == 1
    assert "no automatic recovery: " in text and why in text.split("no automatic recovery: ", 1)[1]
    assert keep(snapshot(work)) == before


def _scf_row(tmp_path, job_sh, settings=None):
    # F13a_scf_maxstep.pwo:170 "convergence NOT achieved" (SCF_NOT_CONVERGED, MANIFEST) on golden diamond_sp
    return tracked(tmp_path, "diamond_sp", F13A_PWO, job_sh["diamond_sp"], settings=settings)


def test_the_lineage_cap_stops_a_fourth_recovery(tmp_path, job_sh):
    # Q13 :403: never more than --max-recovery-attempts (3, manager.py) in all: three superseded links before it
    from test_queue_callback_codes import manager
    work, db, calc_id = _scf_row(tmp_path, job_sh)
    m = manager(db, work)
    for i in range(3):
        old = work / ("old%d.pwi" % i)
        shutil.copyfile(work / "job.pwi", old)
        shutil.copyfile(work / "job.mace.json", work / ("old%d.mace.json" % i))
        cid = m.register_run(old, work_dir=work, slurm_job_id=str(4000 + i), status="submitted")
        m.db.update_calculation_status(cid, "resubmitted")
    fake, text = callback_run(tmp_path, db, work, "COMPLETED")
    assert fake.calls("sbatch") == [] and db_rows(db)[calc_id]["status"] == "failed", text[-4000:]
    assert "the lineage reached --max-recovery-attempts (3)" in text
    assert not (work / "job.pwi.prev1").exists()


@pytest.mark.parametrize("name", ["held", "stale", "off"])
def test_a_held_workflow_a_stale_end_and_disabled_recovery_submit_nothing(tmp_path, job_sh, name):
    from mace.workflow.control import write_control
    settings, ago, args, line = {
        "held": ({"workflow_id": "wf_ql_j"}, None, (), "workflow wf_ql_j is paused: not recovered now"),
        # sacct End 4 days ago, over STALE_END_DAYS = 3.0 (manager.py)
        "stale": (None, {"days": 4}, (), "not resubmitted automatically - run `mace recover --db"),
        "off": (None, None, ("--disable-error-recovery",), "automatic recovery is off"),
    }[name]
    work, db, calc_id = _scf_row(tmp_path, job_sh, settings=settings)
    if settings:
        write_control(work, "wf_ql_j", "paused")
    fake, text = callback_run(tmp_path, db, work, "COMPLETED", end=end_ago(**ago) if ago else None, args=args)
    assert line in text, text[-4000:]
    assert fake.calls("sbatch") == [] and db_rows(db)[calc_id]["status"] == "failed"
    assert not (work / "job.pwi.prev1").exists()


def test_no_job_script_is_a_stop_and_submits_nothing(tmp_path):
    work, db, calc_id = tracked(tmp_path, "diamond_sp", F13A_PWO, None)
    fake, text = callback_run(tmp_path, db, work, "COMPLETED")
    assert "no automatic recovery: no job script job.sh to resubmit" in text, text[-4000:]
    assert fake.calls("sbatch") == []
    (new,) = [r for r in db_rows(db).values() if r["calc_id"] != calc_id]
    assert new["status"] == "pending" and db_rows(db)[calc_id]["status"] == "failed"


def test_a_failed_submission_leaves_one_pending_row_that_mace_recover_submits(tmp_path, job_sh):
    work, db, calc_id = _scf_row(tmp_path, job_sh)
    fake, text = callback_run(tmp_path, db, work, "COMPLETED",
                              fake_state={"fail_sbatch_call": 1, "fail_sbatch_text": "Invalid account"})
    assert "not submitted: " in text and "Invalid account" in text, text[-4000:]
    rows = db_rows(db)
    (new,) = [r for r in rows.values() if r["calc_id"] != calc_id]
    assert new["status"] == "pending" and rows[calc_id]["status"] == "failed"
    pwi = (work / "job.pwi").read_bytes()
    # `mace recover --yes` submits the prepared input without running the handler again (no .prev2)
    from fake_slurm import FakeSlurm
    fake2 = FakeSlurm(tmp_path / "fs2")
    out = recover_cli(tmp_path, work, fake2, "--yes", db=db)
    assert len(fake2.calls("sbatch")) == 1 and not list(work.glob("*.prev2")), out[-4000:]
    assert (work / "job.pwi").read_bytes() == pwi
    rows = db_rows(db)
    assert rows[new["calc_id"]]["status"] == "submitted" and rows[calc_id]["status"] == "resubmitted"
    assert len(rows) == 2


def test_a_held_submission_keeps_the_row_pending_and_the_parent_failed(tmp_path, job_sh):
    # the fake's submit-limit refusal (QOSMaxSubmitJobPerUserLimit): budget.sbatch holds it
    work, db, calc_id = _scf_row(tmp_path, job_sh)
    fake, text = callback_run(tmp_path, db, work, "COMPLETED", fake_state={"fail_sbatch_call": 1})
    assert "not submitted now: the queue budget has no slot for it" in text, text[-4000:]
    rows = db_rows(db)
    (new,) = [r for r in rows.values() if r["calc_id"] != calc_id]
    assert new["status"] == "pending" and rows[calc_id]["status"] == "failed"


# --- (7), (8) mace recover: the plan, the dry run, --yes and --prepare-only -----------------------------------------

def recover_cli(tmp_path, work, fake, *args, db=None):
    """`mace_cli recover <args> --db <db>` in the run folder (the database is beside it, in tmp_path)."""
    db = db or tmp_path / "materials.db"
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "recover", *args,
                           "--db", str(db)],
                          cwd=str(work), env=child_env(tmp_path, fake), capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-2000:]
    return proc.stdout


def _failed_scf(tmp_path, job_sh):
    """The F13a SCF row as the callback recorded it, with recovery off (the job's End now)."""
    work, db, calc_id = _scf_row(tmp_path, job_sh)
    callback_run(tmp_path, db, work, "COMPLETED", args=("--disable-error-recovery",), tag="fs0")
    assert db_rows(db)[calc_id]["status"] == "failed"
    return work, db, calc_id


def test_mace_recover_dry_run_shows_the_diff_and_yes_submits_once(tmp_path, job_sh):
    from fake_slurm import FakeSlurm
    work, db, calc_id = _failed_scf(tmp_path, job_sh)
    fake = FakeSlurm(tmp_path / "fs1")
    keep = lambda snap: {k: v for k, v in snap.items() if not k.startswith("materials.db")}
    before = keep(snapshot(work))
    doc = json.loads(recover_cli(tmp_path, work, fake, "--dry-run", "--json"))
    (entry,) = doc["entries"]
    assert entry["handler"] == "qe_mixing" and entry["state"] == "ready" and entry["code"] == "qe"
    diffs = "".join(c["diff"] for c in entry["preview"]["changes"])
    assert "+  mixing_beta = 0.3" in diffs                       # Q13 :407; the writer's "  key = value" form
    assert keep(snapshot(work)) == before and fake.calls("sbatch") == []
    recover_cli(tmp_path, work, fake, "--yes")
    assert_recovered(fake, None, db, work, calc_id, "SCF_NOT_CONVERGED")


def test_prepare_only_writes_one_pending_row_and_reuses_it(tmp_path, job_sh):
    from fake_slurm import FakeSlurm
    work, db, calc_id = _failed_scf(tmp_path, job_sh)
    fake = FakeSlurm(tmp_path / "fs1")
    out = recover_cli(tmp_path, work, fake, "--action", "recover", "--prepare-only")
    assert "mace submit job.pwi" in out, out[-3000:]
    rows = db_rows(db)
    (new,) = [r for r in rows.values() if r["calc_id"] != calc_id]
    assert new["status"] == "pending" and json.loads(new["settings_json"])["is_recovery_attempt"] is True
    assert fake.calls("sbatch") == []
    assert rows[calc_id]["output_file"].endswith("job.pwo.prev1")
    assert any(n.endswith("job.pwo.prev1") for n in file_paths(db, calc_id))
    again = recover_cli(tmp_path, work, fake, "--action", "recover", "--prepare-only")
    assert "already prepared" in again and len(db_rows(db)) == 2 and not list(work.glob("*.prev2"))
    # the prepared row submitted (as `mace submit` takes it over: the fake's sbatch, the row submitted), then a
    # second --prepare-only with the cap of 1 (Q13 :407) prints the cap stop and renames nothing
    from test_queue_callback_codes import manager
    m = manager(db, work)
    m.db.update_calculation_status(new["calc_id"], "submitted", slurm_job_id="5002")
    third = recover_cli(tmp_path, work, fake, "--action", "recover", "--prepare-only")
    assert "SCF_NOT_CONVERGED was already recovered 1 time(s) in this job's lineage (limit 1)" in third, third[-3000:]
    assert not list(work.glob("*.prev2"))


def file_paths(db, calc_id):
    import sqlite3
    with sqlite3.connect(str(db)) as conn:
        return [r[0] for r in conn.execute("SELECT file_path FROM files WHERE calc_id = ?", (calc_id,))]


def test_yes_on_a_prepared_recovery_names_its_job_and_row(tmp_path, job_sh):
    # QL-J carry (FIX-W20 cQ): `mace recover --yes` after --prepare-only submits the prepared row, which is not a new
    # row; the line names its real job id and row, never "job None (None)"
    from fake_slurm import FakeSlurm
    work, db, calc_id = _failed_scf(tmp_path, job_sh)
    fake = FakeSlurm(tmp_path / "fs1")
    recover_cli(tmp_path, work, fake, "--action", "recover", "--prepare-only")
    (prepared,) = [r for r in db_rows(db).values() if r["calc_id"] != calc_id]
    out = recover_cli(tmp_path, work, fake, "--yes")
    assert "job None" not in out and "(None)" not in out, out[-3000:]
    new = assert_recovered(fake, None, db, work, calc_id, "SCF_NOT_CONVERGED")
    assert new["calc_id"] == prepared["calc_id"]
    assert "Resubmitted: job 5000 (%s)" % prepared["calc_id"] in out, out[-3000:]
