"""GUI Submit for another code's inputs, in process (FIX-P1; the ``mace.gui.submit`` functions the routes call): a
finished Quantum ESPRESSO or LAMMPS result is a conflict the overwrite tick guards and File History keeps, as a
CRYSTAL ``.out`` is (one rule, ``finished_results``: each input's ``output_for`` and its code's
``restart_artifacts``, the rule MCP's ``job_submit`` uses); the preview stages the input, its run record and its data
and stubs the outputs and trajectories; ``capabilities`` names the queue ``mace submit`` uses.

Sources of the expected values (V2): the runs are committed fixtures, a finished pw.x SCF
(``tests/data/qe/F03_diamond_pbe_scf``: its ``.pwo`` ends ``JOB DONE.``, its ``.xml`` is the run's data file) and an
HPCC LAMMPS minimization (``tests/data/lammps/h4-diamond-rattled-maxiter3``: ``job.log`` and its final frame
``job_final.lammpstrj``); which files each code writes is the code's own job script: ``submitqe.sh`` writes
``$JOB.pwo`` (``> "$DIR/$JOB.pwo"``), ``submitlammps.sh`` writes ``-log "$JOB.log"`` and copies back
``$JOB.lammpstrj`` and ``$JOB_final.*``; the 3 GiB trajectory is a sparse file made here; the local queue's
words are MACE's own (``mace.submission.scheduler.none``'s label and the dialog's choice, FIX-P1 provisional text).
"""
import gzip
import os
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
QE = REPO / "tests" / "data" / "qe" / "F03_diamond_pbe_scf"
sys.path.insert(0, str(REPO / "tests"))


@pytest.fixture
def runs(tmp_path):
    """``root/qe`` (a finished pw.x SCF: .pwi, .pwo, .xml) and ``root/lmp`` (a finished LAMMPS run)."""
    from test_codes_lammps_read import assemble
    root = tmp_path / "proj"
    q = root / "qe"
    q.mkdir(parents=True)
    for f in QE.iterdir():
        if f.suffix == ".gz":
            (q / f.name[:-3]).write_bytes(gzip.decompress(f.read_bytes()))
        else:
            shutil.copyfile(f, q / f.name)
    assemble("h4-diamond-rattled-maxiter3", root / "lmp")
    return root


def _sel(root, rel):
    from mace.gui import submit as S
    return S.selection(root, [root / rel])


def test_a_finished_result_of_another_code_is_a_conflict(runs):
    from mace.gui import submit as S
    root = runs
    cases = [("qe/F03_diamond_pbe_scf.pwi", ["qe/F03_diamond_pbe_scf.pwo", "qe/F03_diamond_pbe_scf.xml"]),
             ("lmp/job.lmp", ["lmp/job.log", "lmp/job_final.lammpstrj"])]
    for rel, want in cases:
        sel = _sel(root, rel)
        assert sel.code in ("qe", "lammps")
        assert sorted(str(p.relative_to(root)) for p in S.finished_results(sel)) == sorted(want), rel
        c = S.conflicts(root, sel, sel.decks, None)
        assert sorted(f["out_rel"] for f in c["finished"]) == sorted(want), (rel, c)
        assert all(f["deck"] == Path(rel).name and f["bytes"] > 0 and f["bucket"] for f in c["finished"]), c
        assert c["wavefunction"] == [] and c["queued"] == []
    # the code's own output name first: QE's .pwo, LAMMPS's .log (output_for)
    assert S.conflicts(root, _sel(root, cases[0][0]), _sel(root, cases[0][0]).decks, None)["finished"][0][
        "out_rel"] == "qe/F03_diamond_pbe_scf.pwo"


def test_a_crystal_deck_keeps_its_out_and_f9_rule(tmp_path):
    """The CRYSTAL guard is unchanged: the deck's .out is finished, its .f9 a wavefunction (D23)."""
    from mace.gui import submit as S
    d = tmp_path / "decks"
    d.mkdir()
    (d / "m.d12").write_text("x\n")
    (d / "m.out").write_text("x\n")
    (d / "m.f9").write_bytes(b"\0" * 8)
    sel = S.selection(tmp_path, [d / "m.d12"])
    c = S.conflicts(tmp_path, sel, sel.decks, None)
    assert [f["out_rel"] for f in c["finished"]] == ["decks/m.out"] and [w["rel"] for w in c["wavefunction"]] == [
        "decks/m.f9"]
    assert S.finished_results(sel) == [d / "m.out"]


def test_the_preview_stages_the_input_and_stubs_the_outputs(runs, tmp_path):
    """FC4 #4: a 3 GiB trajectory beside a LAMMPS input is a one-byte stand-in in the preview's copy (the CRYSTAL
    .f9's rule), as are the log and the final frame; the input, its run record (job.mace.json) and its data file
    are copied whole, so the preview's size is the input's."""
    from mace.gui import submit as S
    root = runs
    big = root / "lmp" / "job.lammpstrj"
    with open(big, "wb") as fh:
        fh.truncate(3 << 30)                        # sparse: no 3 GiB is written to disk
    sel = _sel(root, "lmp/job.lmp")
    items, size = S.stage_plan(sel, root)
    how = {p.name: h for p, h in items if p.parent == root / "lmp"}
    assert how["job.lammpstrj"] == "stub" and how["job.log"] == "stub", how
    assert how["job.lmp"] == "file" and how["job.mace.json"] == "file", how
    if (root / "lmp" / "job.data").is_file():
        assert how["job.data"] == "file", how
    whole = sum((root / "lmp" / n).stat().st_size for n, h in how.items() if h == "file")
    assert size == whole < 10 << 20, (size, whole)
    mirror = tmp_path / "work" / "mirror"
    mirror.mkdir(parents=True)
    S.stage(sel, root, mirror)
    assert (mirror / "lmp" / "job.lammpstrj").stat().st_size == 1
    assert (mirror / "lmp" / "job.lmp").read_bytes() == (root / "lmp" / "job.lmp").read_bytes()
    qsel = _sel(root, "qe/F03_diamond_pbe_scf.pwi")
    qhow = {p.name: h for p, h in S.stage_plan(qsel, root)[0] if p.parent == root / "qe"}
    assert qhow == {"F03_diamond_pbe_scf.pwi": "file", "F03_diamond_pbe_scf.pwo": "stub",
                    "F03_diamond_pbe_scf.xml": "stub"}, qhow


def test_capabilities_name_the_queue_mace_submit_uses(tmp_path, monkeypatch):
    """F1-22: with no SLURM on PATH and a local queue folder MACE can write, ``mace submit`` queues to MACE's local
    queue (the scheduler's ``auto``), and the dialog's queue choice says so; with SLURM's tools it is SLURM."""
    from mace.gui import submit as S
    site = tmp_path / "site.toml"
    site.write_text("")
    for k in [k for k in os.environ if k.startswith(("SLURM_", "MACE_SLURM_"))]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site))
    monkeypatch.setenv("MACE_LOCAL_QUEUE_DIR", str(tmp_path / "queue"))
    monkeypatch.setenv("MACE_HOSTNAME", "ws1.example.org")
    monkeypatch.setenv("MACE_SLURM_CONF_PATHS", "")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    if any(shutil.which(t, path="/usr/bin:/bin") for t in ("sbatch", "qsub", "bsub", "sinfo")):
        pytest.skip("this machine has a job scheduler's tools in /usr/bin")
    caps = S.capabilities(False)
    q = caps["scheduler"]
    assert q["name"] == "none" and q["can_submit"] is True and q["reason"] == "", q
    assert q["choice"] == "This machine's queue (MACE's local queue)", q
    from fake_slurm import FakeSlurm
    fake = FakeSlurm(tmp_path / "fs")
    monkeypatch.setenv("PATH", fake.env["PATH"])
    q = S.capabilities(False)["scheduler"]
    assert q["name"] == "slurm" and q["can_submit"] is True and q["choice"] == "SLURM (sbatch)", q


def test_a_file_two_inputs_share_is_listed_once(runs):
    """A LAMMPS folder whose log is also taken for an input (by its content) names job.log and the final frame for
    both: the conflicts (and so File History's copies) and the jobs' writes hold each file once."""
    from mace.gui import submit as S
    root = runs
    sel = _sel(root, "lmp")
    c = S.conflicts(root, sel, sel.decks, None)
    rels = [f["out_rel"] for f in c["finished"]]
    assert len(rels) == len(set(rels)) and "lmp/job.log" in rels, rels
    writes = list(dict.fromkeys(w for d in sel.decks for w in S.job_writes_of(root, sel, d)))
    assert len(writes) == len(set(writes))
