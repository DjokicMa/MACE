"""A tracked run is settled from its own output only, and lists its own files (N-26, N-27; S-62; C2N-218, C2N-219).

A run whose job left the queue without writing ``<stem>.out`` is a run that wrote no output, also when another
``.out`` lies in its folder (a neighbor's, an older one): it is never completed from that file. In a folder with
several decks each run's file records hold its own files (``<stem>.*``); a run alone in its folder keeps every
file of the folder's patterns (``fort.9`` and the like), as before.

Each case submits through ``manager.py --submit-file`` (in place) on the logging fake SLURM (tests/fake_slurm.py)
and ends the job through its own completion step (``manager.py --callback-mode completion`` with the job's
``SLURM_JOB_ID``), as the job script runs it; the deck and the output are the example suite's diamond OPT run.
"""
import lzma
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

from fake_slurm import FakeSlurm

REPO = Path(__file__).resolve().parent.parent
MANAGER = REPO / "mace" / "queue" / "manager.py"
OPT = REPO / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT"


def put(src, dst):
    """A real file at ``dst`` (its ``.xz`` unpacked); the parent folders made."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        shutil.copyfile(src, dst)
    else:
        dst.write_bytes(lzma.decompress(Path(str(src) + ".xz").read_bytes()))
    return dst


class Queue:
    """The fake SLURM, one working folder and its ``materials.db``; ``manager.py`` run as a job script runs it."""

    def __init__(self, tmp):
        self.fake = FakeSlurm(tmp / "fs")
        env = dict(self.fake.env)
        home = tmp / "home"
        home.mkdir()
        env.update(HOME=str(home), USER="tester", MACE_SITE_CONFIG="none",
                   MACE_QUEUE_STATE_DIR=str(tmp / "queue_state"), XDG_CACHE_HOME=str(tmp / "cache"))
        for var in ("MACE_HOME", "PYTHONPATH"):
            env.pop(var, None)
        self.env = env
        self.work = tmp / "work"
        self.work.mkdir()
        self.db = self.work / "materials.db"

    def manager(self, *args, job=None):
        env = dict(self.env, PYTHONPATH=str(REPO), MACE_HOME=str(REPO))
        if job:
            env["SLURM_JOB_ID"] = job
        return subprocess.run([sys.executable, str(MANAGER), "--db-path", str(self.db), *args], cwd=str(self.work),
                              env=env, capture_output=True, text=True, timeout=600)

    def rows(self, deck=None):
        """The calculation rows (of ``deck``'s input), oldest first."""
        with sqlite3.connect(str(self.db)) as conn:
            conn.row_factory = sqlite3.Row
            got = [dict(r) for r in conn.execute("SELECT * FROM calculations ORDER BY created_at, calc_id")]
        if deck is None:
            return got
        return [r for r in got if r["input_file"] and Path(r["input_file"]).resolve() == Path(deck).resolve()]

    def submit(self, deck):
        p = self.manager("--submit-file", str(deck))
        assert p.returncode == 0, p.stdout + p.stderr
        return self.rows(deck)[0]

    def end(self, row):
        """The job of ``row`` ends: it leaves the queue and its completion step runs."""
        job = row["slurm_job_id"]
        self.fake.set_record(job, state="COMPLETED")
        p = self.manager("--callback-mode", "completion", job=job)
        self.fake.remove_record(job)
        return p

    def files(self, row):
        with sqlite3.connect(str(self.db)) as conn:
            return sorted({r[0] for r in conn.execute("SELECT file_name FROM files WHERE calc_id = ?",
                                                      (row["calc_id"],))})


def test_a_run_without_its_own_output_is_not_completed_from_another(tmp_path):
    q = Queue(tmp_path)
    deck = put(OPT / "diamond_opt.d12", q.work / "NiO.d12")
    row = q.submit(deck)
    put(OPT / "diamond_opt.out", q.work / "old.out")          # a finished output with no deck of its own
    p = q.end(row)
    text = p.stdout + p.stderr
    first = q.rows(deck)[0]
    assert first["status"] == "failed" and first["error_type"] == "no_output", (first, text)
    assert "without writing NiO.out" in text, text
    assert all(r["status"] != "completed" and not str(r["output_file"] or "").endswith("old.out")
               for r in q.rows()), (q.rows(), text)


def test_two_finished_decks_in_one_folder_each_list_their_own_files(tmp_path):
    q = Queue(tmp_path)
    a = put(OPT / "diamond_opt.d12", q.work / "Ca.d12")
    b = put(OPT / "diamond_opt.d12", q.work / "Cb.d12")
    ra, rb = q.submit(a), q.submit(b)
    for stem in ("Ca", "Cb"):
        put(OPT / "diamond_opt.out", q.work / f"{stem}.out")
        (q.work / f"{stem}.f9").write_bytes(b"f9 of " + stem.encode())
    for row in (ra, rb):
        p = q.end(row)
        assert p.returncode == 0, p.stdout + p.stderr
    assert [r["status"] for r in (q.rows(a)[0], q.rows(b)[0])] == ["completed", "completed"]
    assert q.files(ra) == ["Ca.d12", "Ca.f9", "Ca.out"]
    assert q.files(rb) == ["Cb.d12", "Cb.f9", "Cb.out"]


def test_a_run_alone_in_its_folder_keeps_every_file_of_the_folder(tmp_path):
    """The list of a run alone in its folder is the list it had before (a pin): every file of the patterns, its
    own or not, and its deck."""
    q = Queue(tmp_path)
    deck = put(OPT / "diamond_opt.d12", q.work / "C.d12")
    row = q.submit(deck)
    put(OPT / "diamond_opt.out", q.work / "C.out")
    others = ["C.f9", "fort.9", "SIGMA.dat", "other.out", "run.log", "bands.png"]
    for name in others:
        (q.work / name).write_bytes(b"x")
    p = q.end(row)
    assert q.rows(deck)[0]["status"] == "completed", p.stdout + p.stderr
    assert q.files(row) == sorted(others + ["C.d12", "C.out"])
