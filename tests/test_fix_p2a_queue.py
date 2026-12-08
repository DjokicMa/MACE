"""The queue fixes after P2's review and HPCC lanes (REV-P2-A findings 5, 8, 12; the LAMMPS lane's D2, D3, D4; the
QE lane's D-2, D-3, D-8):

1. the GUI's workflow watcher and the Jobs panel's held list see an entry an earlier MACE registered (no install)
   whose held job scripts record this install, as ``mace queue drain`` does (``budget.drain_paths``);
2. a QE or LAMMPS run whose results cannot be stored is recorded failed (``STORE_FAILED``), and ``mace run``
   counts it failed, never "1 completed" with nothing stored;
3. a failed LAMMPS box relaxation keeps its ``box_relax_unconverged`` flag;
4. with automatic recovery off, the "``mace recover`` retries it" note is printed only for a class ``mace recover``
   retries; any other is "needs a person" with the class's own text;
5. ``mace recover --dry-run`` names the job script ``mace run`` wrote (``.mace_local/<name>.sh``), and none when
   there is none;
6. a QE checksum failure leaves no empty ``$scratch/<job>`` folder, and the job log has no bare ``Terminated``;
7. ``[lammps] gpu_type`` asks SLURM for a GPU type (``--gpus=<type>:<n>``, sbatch(1)'s ``--gpus=[type:]number``);
   unset, the header is ``--gpus=<n>`` as before;
8. ``mace database --action merge-materials`` moves the property history and the material's versions too;
9. the ``mace queue`` help says which databases a drain releases.

Every number is literal with its source; the texts MACE prints from a table (QE's recovery stops) are read from the
code at run time, never copied.
"""
import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from test_local_run_qe import LOGGER, _exe, _module_in_login_shell, box  # noqa: F401 (box: a fixture)

MACE_CLI = REPO_ROOT / "mace_cli"
needs_no_module = pytest.mark.skipif(
    _module_in_login_shell(), reason="a login shell here has `module`: the job script would load the real QE")
QE_DATA = REPO_ROOT / "tests" / "data" / "qe"
QE_GOLDEN = QE_DATA / "golden_inputs" / "diamond_sp"           # a MACE-written input and sidecar (PQ-B)
F03 = QE_DATA / "F03_diamond_pbe_scf" / "F03_diamond_pbe_scf.pwo"             # JOB DONE. (PQ-H0)
F13A = QE_DATA / "F13a_scf_maxstep" / "F13a_scf_maxstep.pwo"                  # SCF_NOT_CONVERGED (PQ-H0 F13a)
F13F = QE_DATA / "F13f_pseudo_changed" / "F13f_pseudo_changed.pwo"           # PSEUDO_CHANGED (PQ-H0 F13f)
PL_HPCC = REPO_ROOT / "tests" / "data" / "lammps" / "hpcc" / "opt-SOD-boxrelax-maxiter10"


def _words(text):
    return " ".join(text.split())


def _cli(cwd, *args, env=None, timeout=300):
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(MACE_SITE_CONFIG="none", MPLBACKEND="Agg")
    e.update(env or {})
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(cwd), env=e,
                          capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)


# --- 1. the GUI drains and lists what this install's drain takes ------------------------------------------------

def test_the_gui_sees_an_old_entry_whose_scripts_record_this_install(tmp_path, monkeypatch):
    """A registry holding only an entry an earlier MACE wrote (no install), whose held job script records this
    install (the INSTALL PIN line ``MACE_SUBMIT_HOME='<install>'``): ``budget.drain_paths`` takes it, and so do the
    GUI's workflow watcher (it drains) and the Jobs panel's held list (scope "all"). Reading claims nothing: the
    entry keeps no install until a drain stamps it."""
    from queue_budget_helpers import make_db, make_held, old
    from test_bug1_drain_install import pin_scripts, write_old_entry
    from mace.gui import jobs
    from mace.gui import workflow as gw
    from mace.queue import budget
    state = tmp_path / "state"
    monkeypatch.setenv("MACE_QUEUE_STATE_DIR", str(state))
    db = make_db(tmp_path / "old" / "materials.db")
    make_held(db, tmp_path / "old", "H0", since=old(5))
    pin_scripts(db, budget.install_id())
    write_old_entry({"MACE_QUEUE_STATE_DIR": str(state)}, db)
    assert budget.registered_dbs() == []
    assert budget.drain_paths()[0] == [str(db.resolve())]
    calls = []
    monkeypatch.setattr(budget, "drain", lambda **k: calls.append(k) or {"released": []})
    w = gw.WorkflowWatcher(lambda: tmp_path, lambda *a: None, lambda: [])
    w.maybe_drain(now=1000.0)
    assert len(calls) == 1 and calls[0]["timeout"] == 2
    view = jobs.queue_budget_view(tmp_path, [], "all")
    assert [h["calc_id"] for h in view["held"]] == ["H0_OPT"], view
    assert view["held_counts"] == {"budget": 1}
    reg = json.loads((state / "active_workflows.json").read_text())["dbs"]
    assert "install" not in reg[str(db.resolve())]


# --- 2. a run whose results cannot be stored is failed ----------------------------------------------------------

# The LAMMPS lane's row 17 (PL_HPCC D2): with the scratch file quota full, the store path raised
# "sqlite3.OperationalError: unable to open database file". The child's QE store writer raises the same.
BREAK_STORE = r'''

class _BreakStore(importlib.abc.MetaPathFinder):
    """QE's store writer fails as a full file quota made it fail on HPCC (test only; no mace import here)."""

    def find_spec(self, name, path=None, target=None):
        if name != "mace.codes.qe.extract":
            return None
        sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None:
            return None
        inner = spec.loader

        class _Loader(importlib.abc.Loader):
            def create_module(self, spec):
                return inner.create_module(spec)

            def exec_module(self, module):
                inner.exec_module(module)

                def store(*args, **kwargs):
                    import sqlite3
                    raise sqlite3.OperationalError("unable to open database file")
                module.store = store

        spec.loader = _Loader()
        return spec


sys.meta_path.insert(0, _BreakStore())
'''


def _qe_tracked(box, stub_pwo, **env):
    """PQ-B's golden diamond_sp input with its pseudopotential and checksum, run by ``mace run --track``."""
    from test_local_run_qe import UPF
    for name in ("job.pwi", "job.mace.json"):
        shutil.copyfile(QE_GOLDEN / name, box.work / name)
    (box.work / "pseudo").mkdir(exist_ok=True)
    (box.work / "pseudo" / "C_std.upf").write_text(UPF)
    (box.work / "job.pseudo.sha256").write_text(f"{hashlib.sha256(UPF.encode()).hexdigest()}  C_std.upf\n")
    r = box.run("--track", "job.pwi", "--timeout", "10m", "-n", "2", STUB_PWO=str(stub_pwo), **env)
    from array_helpers import rows
    (row,) = rows(box.work / "materials.db").values()
    return r, row


@needs_no_module
def test_a_run_whose_results_cannot_be_stored_is_failed(box, tmp_path):
    """``mace run --track`` of a QE input that completes (F03's JOB DONE.) while its store raises
    sqlite3.OperationalError: the row is failed with STORE_FAILED and the message, and mace run counts it failed."""
    from test_local_run_qe import SITECUSTOMIZE
    from mace.submission import local_run
    custom = tmp_path / "breakstore"
    custom.mkdir()
    (custom / "sitecustomize.py").write_text(SITECUSTOMIZE + BREAK_STORE)
    r, row = _qe_tracked(box, F03, PYTHONPATH=str(custom))
    assert (row["status"], row["error_type"]) == ("failed", "STORE_FAILED"), r.text
    assert "unable to open database file" in row["error_message"], row["error_message"]
    assert r.returncode == local_run.EXIT_FAILED, r.text
    assert "mace run: 1 failed" in r.text and "1 completed" not in r.text, r.text
    assert "Traceback" not in r.text


# --- 3. a failed box relaxation keeps its flag ------------------------------------------------------------------

def _pl_row14(work):
    """PL_HPCC row 14 (opt-SOD-boxrelax-maxiter10): its recorded files, unpacked into ``work``."""
    work.mkdir(parents=True)
    for p in sorted(PL_HPCC.iterdir()):
        if p.name.endswith(".gz"):
            (work / p.name[:-3]).write_bytes(gzip.decompress(p.read_bytes()))
        elif p.name not in ("README.md", "stored.json"):
            shutil.copyfile(p, work / p.name)
    return work / "SOD_ff_lmp_opt_UFF4MOF_boxrelax.lmp"


@pytest.mark.parametrize("run", [
    # h7-diamond-boxrelax-maxiter10/job.log:190 "MACE box relax: max deviation 211195.830512948 bar", with
    # h3-diamond-opt's final dump (tests/test_codes_lammps_classify.py, REV-W19 finding 5): MIN_MAXITER
    "h7",
    # PL_HPCC row 14, SOD_ff_lmp_opt_UFF4MOF_boxrelax.log:192 "MACE box relax: max deviation 42568.3097793717 bar":
    # "box_relax_unconverged {"max_dev_kbar": 42.5683097793717}" (PL_HPCC D4)
    pytest.param("pl14", marks=pytest.mark.skipif(not PL_HPCC.is_dir(),
                                                   reason="the LAMMPS lane's recorded runs are merged at integration")),
])
def test_a_failed_box_relaxation_keeps_its_flag(tmp_path, run):
    from test_codes_lammps_classify import _lammps_row
    from test_codes_lammps_read import GOLDEN, assemble
    from test_queue_callback_codes import fresh, manager, row_of
    if run == "h7":
        # h7 kept no job.data; its MANIFEST input_data_not_kept sha256 fb07413c... is golden diamond-opt's job.data
        work, db, calc_id = _lammps_row(tmp_path, "h7-diamond-boxrelax-maxiter10", data_from=GOLDEN / "diamond-opt")
        h3 = assemble("h3-diamond-opt", tmp_path / "z").parent
        fresh(work / "job_final.lammpstrj", src=h3 / "job_final.lammpstrj")
        want = 211195.830512948 / 1000.0
    else:
        import time
        inp = _pl_row14(tmp_path / "pl14")
        work, db = inp.parent, tmp_path / "materials.db"
        calc_id = manager(db, work).register_run(inp, work_dir=work, slurm_job_id="5001", status="submitted")
        later = time.time() + 2                     # the run's files written after its submission
        inputs = {inp.name, inp.with_suffix(".data").name, inp.with_suffix(".mace.json").name}
        for p in work.iterdir():
            if p.name not in inputs:
                os.utime(p, (later, later))
        want = 42.5683097793717
    m = manager(db, work)
    with contextlib.redirect_stdout(io.StringIO()):
        m.finish_run(calc_id)
    row = row_of(db, calc_id)
    assert (row["status"], row["error_type"]) == ("failed", "MIN_MAXITER"), row
    flag = json.loads(row["flags_json"] or "{}").get("box_relax_unconverged")
    assert flag is not None and flag["max_dev_kbar"] == pytest.approx(want, rel=1e-12), row["flags_json"]


# --- 4. the recovery-off note names only what mace recover retries ----------------------------------------------

@pytest.mark.parametrize("pwo,cls,retried", [(F13F, "PSEUDO_CHANGED", False), (F13A, "SCF_NOT_CONVERGED", True)])
def test_the_recovery_off_note_names_only_what_mace_recover_retries(tmp_path, pwo, cls, retried):
    """QE's table (contracts/QE.md Q13) never retries PSEUDO_CHANGED; SCF_NOT_CONVERGED it retries once."""
    from mace.codes.qe.recovery import STOPS
    from test_queue_callback_codes import fresh, manager, row_of, submitted_qe
    work, inp, db, calc_id = submitted_qe(tmp_path)
    fresh(work / "job.pwo", pwo)
    m = manager(db, work)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        m.finish_run(calc_id)
    text = out.getvalue()
    assert (row_of(db, calc_id)["status"], row_of(db, calc_id)["error_type"]) == ("failed", cls), text
    assert ("retries it" in text) is retried, text
    if not retried:
        assert f"needs a person: {cls}: {STOPS[cls]}" in text, text


# --- 5. mace recover --dry-run names the script mace run wrote --------------------------------------------------

@needs_no_module
def test_recover_dry_run_names_the_script_mace_run_wrote(box):
    r, row = _qe_tracked(box, F13A)
    assert (row["status"], row["error_type"]) == ("failed", "SCF_NOT_CONVERGED"), r.text
    assert (box.work / ".mace_local" / "job.sh").is_file() and not (box.work / "job.sh").exists()
    # SLURM by the settings, as the fake sbatch expects: left to auto, a machine with no SLURM (a workstation,
    # CI's runner) gets MACE's local queue
    site = box.root / "slurm_site.toml"
    site.write_text('[scheduler]\nbackend = "slurm"\n')
    _exe(box.root / "stubs" / "scontrol", LOGGER)
    env = {**box.env, "STUB_PWO": str(F13A), "MACE_SITE_CONFIG": str(site)}
    p = subprocess.run([sys.executable, str(MACE_CLI), "recover", "--dry-run", "--db", "materials.db"],
                       cwd=str(box.work), env=env, capture_output=True, text=True, timeout=300,
                       stdin=subprocess.DEVNULL)
    text = p.stdout + p.stderr
    assert "sbatch .mace_local/job.sh" in text, text
    assert re.search(r"sbatch job\.sh\b", text) is None, text
    (box.work / ".mace_local" / "job.sh").unlink()
    p = subprocess.run([sys.executable, str(MACE_CLI), "recover", "--dry-run", "--db", "materials.db"],
                       cwd=str(box.work), env=env, capture_output=True, text=True, timeout=300,
                       stdin=subprocess.DEVNULL)
    text = p.stdout + p.stderr
    assert "no job script beside the input; write it again with mace submit --nosubmit" in text, text
    assert "would run: " not in text, text


# --- 6. the QE job script's end -------------------------------------------------------------------------------

@needs_no_module
def test_a_checksum_failure_leaves_no_scratch_folder(box):
    """submitqe.sh's checksum branch (QE.md Q14): the run directory and then its empty $scratch/<job> parent go
    (the QE lane, run 9: /mnt/scratch/.../qe/diamond_dft_qe_sp_PBE/ stayed)."""
    from mace.submission import local_run
    box.handwritten()
    (box.work / "job.pseudo.sha256").write_text("0" * 64 + "  C_std.upf\n")
    (box.work / "job.mace.json").write_text(json.dumps({"run": {"qe": {"foreign_input": True}}}))
    r = box.run("job.pwi", "--timeout", "10m", "-n", "2")
    assert r.returncode == local_run.EXIT_FAILED, r.text
    # the marker line submitqe.sh's own echo writes
    assert "MACE: pseudopotential checksum mismatch in " in (box.work / "job.pwo").read_text()
    assert (box.scratch / "qe").is_dir() and not (box.scratch / "qe" / "job").exists()


@needs_no_module
def test_the_job_log_has_no_bare_terminated_line(box):
    """The watchdog (MACE_STOP_AFTER = 60 under --timeout 10m) is stopped after pw.x ends; the shell does not
    report it in the job log (the QE lane: "every QE job log carries a bare Terminated line")."""
    box.handwritten()
    r = box.run("job.pwi", "--timeout", "10m", "-n", "2")
    assert r.returncode == 0, r.text
    logs = [r.text] + [p.read_text(errors="replace") for p in sorted(box.work.glob("*.o"))]
    assert len(logs) > 1, sorted(p.name for p in box.work.iterdir())
    assert not [l for t in logs for l in t.splitlines() if "Terminated" in l], logs


# --- 7. [lammps] gpu_type -------------------------------------------------------------------------------------

GPU1 = "[resources.lammps.MD]\ngpus = 1\n"


def test_gpu_type_asks_slurm_for_a_gpu_type(tmp_path):
    """sbatch(1): ``--gpus=[type:]number``. The LAMMPS GPU lane asked a100 (PL-HP1); unset, the header and the rest
    of the job script are what they were."""
    from test_submitlammps_template import render
    _, typed = render(tmp_path, GPU1 + '[lammps]\ngpu_type = "a100"\n', calc_type="MD")
    _, plain = render(tmp_path, GPU1, calc_type="MD")
    assert [l for l in typed.split("\n") if "--gpus" in l] == ["#SBATCH --gpus=a100:1"]
    assert [l for l in plain.split("\n") if "--gpus" in l] == ["#SBATCH --gpus=1"]
    assert 'MACE_LMP_FLAGS="-k on g 1 -sf kk"' in typed.split("\n")        # the GPU count elsewhere is the number
    # the rest is the same, but for the closing marker's checksum of the lines above it
    body = [l for l in typed.split("\n") if not l.startswith("# MACE-generated; cksum")]
    assert [l.replace("#SBATCH --gpus=a100:1", "#SBATCH --gpus=1") for l in body] == \
        [l for l in plain.split("\n") if not l.startswith("# MACE-generated; cksum")]
    assert "a100" not in plain


def test_gpu_type_is_checked_and_listed(tmp_path):
    from mace.codes.lammps import runtime
    from mace.submission import site
    for bad in ('"a100 x"', '"a100;rm"', "3"):
        conf = tmp_path / f"bad{abs(hash(bad))}.toml"
        conf.write_text(f"[lammps]\ngpu_type = {bad}\n")
        with pytest.raises(ValueError):
            runtime.site_values(site.load({"MACE_HOME": str(REPO_ROOT), "HOME": str(tmp_path), "PATH": "/usr/bin:/bin",
                                           "MACE_SITE_CONFIG": str(conf)}))
    conf = tmp_path / "site.toml"
    conf.write_text('[lammps]\ngpu_type = "a100"\n')
    p = _cli(tmp_path, "site", "--json", env={"MACE_SITE_CONFIG": str(conf), "HOME": str(tmp_path)})
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    keys = {k["key"]: k["value"] for c in json.loads(p.stdout)["codes"] if c["code"] == "lammps" for k in c["keys"]}
    assert keys.get("[lammps] gpu_type") == "a100", keys


# --- 8. merge-materials moves the history and the versions ----------------------------------------------------

def test_merge_materials_moves_history_and_versions(tmp_path):
    """diamond_eos (an earlier rule's id of diamond's EOS run) merges into diamond: its property history and its
    two versions move; its version 1 clashes with diamond's version 1 and is renumbered after diamond's last."""
    from mace.database.materials import MaterialDatabase
    from mace.database.utils.history import PropertyHistory
    db_path = tmp_path / "materials.db"
    db = MaterialDatabase(str(db_path))
    for mid, out in (("diamond", "diamond_sp.out"), ("diamond_eos", "diamond_eos.out")):
        db.create_material(mid, "C2")
        calc = db.create_calculation(material_id=mid, calc_type="SP" if mid == "diamond" else "EOS",
                                     input_file=str(tmp_path / out.replace(".out", ".d12")))
        db.update_calculation_status(calc, "completed", output_file=str(tmp_path / out))
    hist = PropertyHistory(str(db_path))
    hist.record_property_change("diamond", "band_gap", 5.4, "eV", change_reason="sp")
    hist.record_property_change("diamond_eos", "bulk_modulus", 442.0, "GPa", change_reason="eos")
    assert hist.create_material_snapshot("diamond", version_notes="d1") == 1
    assert hist.create_material_snapshot("diamond_eos", version_notes="e1") == 1
    assert hist.create_material_snapshot("diamond_eos", version_notes="e2") == 2
    plan = db.merge_materials(apply=False)
    (m,) = plan["merges"]
    assert (m["from"], m["to"]) == ("diamond_eos", "diamond")
    assert m["renumbered"] == [{"from_version": 1, "to_version": 2}, {"from_version": 2, "to_version": 3}]
    assert db.merge_materials(apply=True)["applied"] is True
    versions = {v["version_number"]: v["version_notes"] for v in hist.get_material_versions("diamond")}
    assert versions == {1: "d1", 2: "e1", 3: "e2"}
    assert {r["property_name"] for r in hist.get_material_history("diamond")} == {"band_gap", "bulk_modulus"}
    p = _cli(tmp_path, "database", "--action", "history", "--material-id", "diamond", "--db-path", db_path)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert "band_gap: 5.4 eV" in p.stdout and "bulk_modulus: 442.0 GPa" in p.stdout, p.stdout


# --- 9. the queue help -------------------------------------------------------------------------------------------

def test_the_queue_help_says_which_databases_a_drain_releases(tmp_path, capsys):
    """REV-P2-A finding 8: the texts of docs/cli.md's mace queue table (the drain, --db and status rows) in mace help
    queue and mace queue drain --help, and the drain parser's own help."""
    for args in (("help", "queue"), ("queue", "drain", "--help")):
        p = _cli(tmp_path, *args)
        assert p.returncode == 0, p.stderr
        text = _words(p.stdout)
        assert ("Submit held jobs of the active workflows this MACE install registered (and of the databases named "
                "with --db) while the budget has room") in text, (args, text)
        assert "Also drain this database (repeatable), whichever install registered it" in text, (args, text)
        assert "how many registered databases it leaves to other MACE installs" in text, (args, text)
        assert "of every workflow" not in text, (args, text)
    from mace.queue import budget
    with pytest.raises(SystemExit):
        budget.main(["drain", "--help"])
    text = _words(capsys.readouterr().out)
    assert ("Submit held jobs of the workflows this MACE install registered (and of databases named with --db) "
            "while the budget has room.") in text, text
    assert "also drain this database, whichever install registered it (repeatable)" in text, text


# --- 10. the lineage total counts an attempt prepared with --prepare-only and run with mace run --track -------------

@needs_no_module
def test_the_lineage_total_counts_a_prepared_attempt_that_ran(box):
    """The QE lane's observation (b): after ``mace recover --prepare-only`` and ``mace run --track`` of the prepared
    input (failing again: F13a's SCF_NOT_CONVERGED), ``mace recover --dry-run`` showed "1/1, total 0/3": the class's
    count saw the attempt, the lineage total did not. Both now count it once."""
    def recover(*args):
        p = subprocess.run([sys.executable, str(MACE_CLI), "recover", "--db", "materials.db", *args],
                           cwd=str(box.work), env=dict(box.env), capture_output=True, text=True, timeout=300,
                           stdin=subprocess.DEVNULL)
        return p.stdout + p.stderr
    r, first = _qe_tracked(box, F13A)
    assert (first["status"], first["error_type"]) == ("failed", "SCF_NOT_CONVERGED"), r.text
    recover("--prepare-only", "--yes")
    r = box.run("--track", "job.pwi", "--timeout", "10m", "-n", "2", STUB_PWO=str(F13A))
    from array_helpers import rows
    assert len(rows(box.work / "materials.db")) == 2, r.text
    text = recover("--dry-run", "--json")
    plan = json.JSONDecoder().raw_decode(text, text.index("{"))[0]       # a note may follow the report
    entries = {e["calc_id"]: e for e in plan["entries"]}
    assert entries[first["calc_id"]]["retries"]["error"][0] == 1, text
    assert entries[first["calc_id"]]["retries"]["total"][0] == 1, text
