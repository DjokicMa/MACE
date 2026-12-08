"""The Jobs panel reads the job arrays' manifests where the arrays are, never by a walk of the served folder: an
array is submitted from its own folder <base>/.mace_arrays/<tag> (job_array.submit_prepared), which the scheduler
reports as the task's working folder. The arrays are made by MACE's own writer (job_array.prepare_arrays,
submit_prepared) on the fake SLURM under a served folder of 2,000 folders 8 levels deep; the folder reads while the
manifests are read are counted."""
import os
from pathlib import Path

import pytest

import submit_util as SU

from mace.gui import jobs


def _member(d, job):
    from mace.submission.job_array import ArrayMember
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{job}.sh"
    p.write_text("#!/bin/bash --login\n" + "".join(f"#SBATCH {x}\n" for x in (
        f"-J {job}", f"-o {job}-%J.o", "--ntasks=1", "-N 1", "-t 1:00:00", "--mem-per-cpu=1G")) + "echo run\n")
    (d / f"{job}.d12").write_text(SU.SP_D12)
    return ArrayMember(dir=d, job=job, script=p)


@pytest.fixture
def deep(tmp_path, monkeypatch):
    """2,000 folders, 8 levels deep; two deck folders at level 7, each submitted as one array of two tasks."""
    from fake_slurm import FakeSlurm
    from mace.submission.job_array import plan_groups, prepare_arrays, submit_prepared
    root = tmp_path / "root"
    n = 0
    for i in range(250):
        p = root / f"g{i:03d}"
        for k in range(8):
            p = p / f"l{k}"
            p.mkdir(parents=True, exist_ok=True)
            n += 1
    assert n == 2000
    fake = FakeSlurm(tmp_path / "fs")
    for k in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG"):
        monkeypatch.setenv(k, fake.env[k])
    monkeypatch.setenv("USER", SU.USER)
    prepared = []
    for g in ("g010", "g200"):
        base = root / g / "l0" / "l1" / "l2" / "l3" / "l4" / "l5" / "l6"
        arrays, _ = plan_groups([_member(base / "decks", f"{g}m0"), _member(base / "decks", f"{g}m1")])
        prepared += submit_prepared(prepare_arrays(arrays, base, "sp", max_tasks=10))
    rows = [jobs._from_shared({**r, "state": "RUNNING"}) for r in fake.records()]   # the poll's row form
    jobs.forget_manifests()
    return root, rows, prepared


def test_every_task_finds_its_manifest_row_without_a_walk(deep, monkeypatch):
    root, rows, prepared = deep
    assert {r["workdir"] for r in rows} == {str(p.array_dir) for p in prepared}
    reads = []
    real_scandir, real_iterdir, real_glob = os.scandir, Path.iterdir, Path.glob
    monkeypatch.setattr(os, "scandir", lambda *a, **k: (reads.append(("scandir", a)), real_scandir(*a, **k))[1])
    monkeypatch.setattr(Path, "iterdir", lambda self: (reads.append(("iterdir", self)), real_iterdir(self))[1])
    monkeypatch.setattr(Path, "glob", lambda self, *a, **k: (reads.append(("glob", self)), real_glob(self, *a, **k))[1])
    j = jobs.Jobs(root, lambda *a: None)          # the server's jobs state, as the protected-deck check reads it
    j.own.rows = rows
    decks = j.queued_decks()
    monkeypatch.undo()
    # no folder is read but the served folder (its workflow contexts), the arrays' own folders and their logs; a glob
    # reads its folder with scandir, so each read is counted twice
    allowed = {str(root)} | {x for r in rows for x in (r["workdir"], os.path.join(r["workdir"], "logs"))}
    seen = {(str(a[0]) if a else ".") if kind == "scandir" else str(a) for kind, a in reads}
    assert seen <= allowed, (len(reads), sorted(seen - allowed)[:10])
    assert len(reads) <= 2 * (len(allowed) + len(rows)), (len(reads), reads[:10])
    for p in prepared:
        for t, m in enumerate(p.members):
            assert decks.get(os.path.realpath(str(m.dir / f"{m.job}.d12"))) == p.task_id(t), (p.task_id(t), decks)


def test_a_plain_working_folder_reads_the_arrays_beside_it(tmp_path):
    import json
    d = tmp_path / "decks"
    (d / ".mace_arrays" / "arr1").mkdir(parents=True)
    (d / ".mace_arrays" / "arr1" / "submitted.json").write_text(json.dumps(
        {"array_job_id": "950", "members": [{"task": 0, "job": "mat1", "dir": str(d)}]}))
    jobs.forget_manifests()
    assert set(jobs.manifests_in(tmp_path, [str(d)], max_age=0)) == {"950"}
    assert jobs.manifests_in(tmp_path, ["/somewhere/else"], max_age=0) == {}
