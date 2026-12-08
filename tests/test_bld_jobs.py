"""The enumeration job protocol (BUILDER §8, BK59-BK66; ``mace/builder/jobs.py``).

Sources of the expected values (VERIFY_RULES V2):
- the cap 10,000: decision 47 ("enumeration cap default 10,000, configurable"), read from
  ``COMMON_SPECS["jobs.max_candidates"].default`` and compared with the literal;
- the large-run thresholds 1,000 candidates, 1 GB and 10 minutes: ruling 17 ("17. ok"), compared with the literals
  1000, 10**9 bytes (1 GB read as SI bytes) and 600 s;
- the 200-byte overhead, the 3-candidate and 30 s probe limits and the checkpoint every 100 candidates: design
  constants of BK63 and §8.1 with no independent source, read from ``jobs.py``;
- the texts of BK60 ("stopped at the cap of {N} candidates (jobs.max_candidates)") and BK61 ("{out} holds another
  job; choose a new folder", "{out} was made with {drift}; start a new folder", "the generator no longer reproduces
  candidate {i}; start a new folder"): the contract's own words, typed here; every other text is read from the
  module and checked for R-1 with ``mace.codes.base.lint_reason``;
- the job folder's id: ``hashlib.sha256(<real path>)``'s first 12 hex digits, recomputed here (BK65), kept in
  job.run.json as ``folder``; job.json's id: ``hashlib.sha256(<the canonical recipe>)``'s first 12 hex digits,
  recomputed here (F456-216 D7: job.json holds only what rerunning the recipe writes again);
- a candidate file's ``sha256``: ``hashlib`` on the file's bytes; ``fingerprint``: the live
  ``mace.core.identity.structure_fingerprint`` of the structure the fake kind makes; a canonical line: stdlib
  ``json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)``;
- atom counts and formulas: known by construction (``tests/bld_jobs_kinds.py``: H chains, formula ``H``, and Li-H
  chains, formula ``LiH``);
- tokens: the live ``mace.builder.naming`` functions (BK41-BK44), the oracle the job's names must equal.

Every case that writes a candidate file needs ase (BK36's writers are ase's) and skips without it.
"""
import dataclasses
import hashlib
import json
import math
import os
import random
import signal
import subprocess
import sys
from pathlib import Path

import pytest

import bld_jobs_kinds as K
from helpers import REPO_ROOT, mace_env

from mace.builder import Registry, jobs, naming
from mace.builder.base import COMMON_SPECS, BuilderKind, Estimate, KindError, Placement
from mace.core.identity import structure_fingerprint
from mace.core.refusal import RefusedError
from mace.core.structure import BuildRecord

TESTS = REPO_ROOT / "tests"
JOB_KEYS = {"schema", "id", "kind", "recipe", "record", "max_candidates", "estimate", "status", "count", "capped",
            "started_utc", "finished_utc", "error"}                     # §8.1
RUN_KEYS = {"schema", "started_utc", "finished_utc", "folder", "seconds"}   # job.run.json (F456-216 D7)
LINE_KEYS = {"i", "token", "variant", "file", "sha256", "n_atoms", "formula", "periodicity", "fingerprint"}
BK60 = "stopped at the cap of {N} candidates (jobs.max_candidates)"
BK61_OTHER = "{out} holds another job; choose a new folder"
BK61_DRIFT = "{out} was made with {drift}; start a new folder"
BK61_STREAM = "the generator no longer reproduces candidate {i}; start a new folder"


@pytest.fixture
def reg():
    return Registry(K.KINDS)


def kind_with(reg, kind_id, **changes):
    return dataclasses.replace(reg.get(kind_id), **changes)


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def lines_of(out):
    return [json.loads(x) for x in (Path(out) / "index.jsonl").read_text(encoding="utf-8").splitlines()]


def job_of(out):
    return json.loads((Path(out) / "job.json").read_text(encoding="utf-8"))


def run_of(out):
    return json.loads((Path(out) / "job.run.json").read_text(encoding="utf-8"))


def folder_id(out):
    return hashlib.sha256(os.path.realpath(str(out)).encode("utf-8")).hexdigest()[:12]


def recipe_hash(recipe):
    return hashlib.sha256(canon(recipe).encode("utf-8")).hexdigest()[:12]


def reasons(exc_info):
    return [r.reason for r in exc_info.value.refusals]


def lint(text):
    from mace.codes.base import lint_reason
    return lint_reason(text)


class Recorder:
    """A ctx that records its progress calls and cancels at its ``stop``-th check."""

    def __init__(self, stop=None, **attrs):
        self.calls, self.checks, self.stop, self.canceled = [], 0, stop, False
        self.__dict__.update(attrs)

    def progress(self, fraction, message="", force=False):
        self.calls.append((fraction, message, force))

    def check(self):
        if self.stop is not None and self.checks == self.stop:
            self.canceled = True
            raise RuntimeError("canceled")
        self.checks += 1


class Clock:
    def __init__(self, step):
        self.t, self.step, self.calls = 0.0, step, 0

    def __call__(self):
        self.calls += 1
        self.t += self.step
        return self.t


def run_child(tmp_path, code, *args, hashseed="0"):
    """A child Python with only ``tests/`` on PYTHONPATH (the repository root is put on sys.path by the code)."""
    env = mace_env(tmp_path, PYTHONPATH=str(TESTS), PYTHONHASHSEED=str(hashseed))
    script = f"import sys\nsys.path.insert(0, {str(REPO_ROOT)!r})\n" + code
    return subprocess.run([sys.executable, "-c", script, *map(str, args)], cwd=str(tmp_path), env=env,
                          capture_output=True, text=True, timeout=600)


# --- (1) order and files, one fake per periodicity -------------------------------------------------------

@pytest.mark.parametrize("periodicity", K.PERIODS, ids=lambda p: f"{p}D")
def test_order_and_files(tmp_path, reg, periodicity):
    pytest.importorskip("ase")
    n = 7
    out = tmp_path / "job"
    res = jobs.run(reg.get(f"fakejob.chain{periodicity}d"), out=out, values={"chain.count": n}, registry=reg)
    job = job_of(out)
    jid = recipe_hash(job["recipe"])
    assert res["job"] == jid and res["status"] == "done" and res["count"] == n and res["capped"] is False
    # job.json: what rerunning the recipe writes again; job.run.json: the run's clock, seconds and folder hash
    assert set(job) == JOB_KEYS - {"started_utc", "finished_utc"} | {"source"} and job["id"] == jid
    assert job["source"] is None and "seconds" not in job["estimate"]
    run = run_of(out)
    assert set(run) == RUN_KEYS and run["schema"] == "mace.builder.job-run/1" and run["folder"] == folder_id(out)
    assert run["started_utc"] and run["finished_utc"]
    assert job["schema"] == "mace.builder.job/1" and job["status"] == "done" and job["count"] == n
    assert job["recipe"] == json.loads(job["record"]["recipe"]) and job["kind"] == f"fakejob.chain{periodicity}d"
    raw = (out / "index.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    assert len(raw) == n
    suffix = ".cif" if periodicity == 3 else ".extxyz"                   # BK36
    for i, text in enumerate(raw):
        line = json.loads(text)
        assert text == canon(line) + "\n" and set(line) == LINE_KEYS and line["i"] == i
        structure = K.chain_structure(i, periodicity)
        numbers, formula = K.chain_atoms(i)
        assert line["n_atoms"] == len(numbers) and line["formula"] == formula
        assert line["periodicity"] == periodicity and line["fingerprint"] == structure_fingerprint(structure)
        assert line["variant"] == K._variant(i)
        assert line["token"] == naming.variant_token(line["variant"], base=None,
                                                     readable=line["variant"].get("label", ""))
        assert line["file"] == f"candidates/{line['token']}{suffix}"
        assert line["sha256"] == hashlib.sha256((out / line["file"]).read_bytes()).hexdigest()
    assert {f.name for f in (out / "candidates").iterdir()} == {json.loads(t)["file"][11:] for t in raw}
    assert {json.loads(t)["formula"] for t in raw} == {"H", "LiH"}
    listed = jobs.listing(out)
    assert listed == {"job": jobs.read_job(out), "lines": [json.loads(t) for t in raw], "total": n}
    assert listed["job"]["folder"] == folder_id(out) and listed["job"]["estimate"]["seconds"] == run["seconds"]


# --- (2) BK59: the same index in two processes with different string hashing ---------------------------

DETERMINISM = """
from pathlib import Path
import bld_jobs_kinds as K
from mace.builder import Registry, jobs
reg = Registry(K.KINDS)
jobs.run(reg.get("fakejob.setorder"), out=Path(sys.argv[1]), values={"seed": 7}, registry=reg)
"""


def test_two_processes_with_different_hash_seeds_write_the_same_index(tmp_path):
    pytest.importorskip("ase")
    for name, seed in (("a", 1), ("b", 2)):
        r = run_child(tmp_path, DETERMINISM, tmp_path / name, hashseed=seed)
        assert r.returncode == 0, r.stderr[-3000:]
    a, b = (tmp_path / "a"), (tmp_path / "b")
    assert (a / "index.jsonl").read_bytes() == (b / "index.jsonl").read_bytes()
    assert len(lines_of(a)) == 8
    # job.json holds no clock and no measured time (job.run.json does), and its id is the recipe's: the same in
    # both folders
    ja, jb = job_of(a), job_of(b)
    assert ja["id"] == recipe_hash(ja["recipe"]) and "seconds" not in ja["estimate"]
    assert ja == jb and ja["recipe"]["seed"] == 7
    assert [run_of(f)["folder"] for f in (a, b)] == [folder_id(a), folder_id(b)]


# --- (3) BK60: the cap --------------------------------------------------------------------------------------

def test_the_cap(tmp_path, reg):
    assert COMMON_SPECS["jobs.max_candidates"].default == 10000          # decision 47
    pytest.importorskip("ase")
    kind = reg.get("fakejob.chain0d")
    res = jobs.run(kind, out=tmp_path / "a", values={"chain.count": 20, "jobs.max_candidates": 5}, registry=reg)
    assert res["count"] == 5 and res["capped"] is True and res["reason"] == BK60.format(N=5)
    assert len(lines_of(tmp_path / "a")) == 5 and job_of(tmp_path / "a")["capped"] is True
    assert jobs.resume(tmp_path / "a", registry=reg)["count"] == 5      # a capped job stays at its cap
    exact = jobs.run(kind, out=tmp_path / "b", values={"chain.count": 5, "jobs.max_candidates": 5}, registry=reg)
    assert exact["count"] == 5 and exact["capped"] is False and exact["reason"] is None   # nothing was left out


# --- (4) BK61: killed between a file and its line, then resumed -----------------------------------------

KILL = """
import os, signal
from pathlib import Path
import bld_jobs_kinds as K
from mace.builder import Registry, jobs
mode = sys.argv[2]
real = jobs._append_index
seen = []
def append(fh, data):
    if len(seen) == 12:
        if mode == "half":
            fh.write(data[: len(data) // 2])
            fh.flush()
        os.kill(os.getpid(), signal.SIGKILL)
    seen.append(1)
    real(fh, data)
jobs._append_index = append
reg = Registry(K.KINDS)
jobs.run(reg.get("fakejob.chain0d"), out=Path(sys.argv[1]), values={"chain.count": 30}, registry=reg)
"""


@pytest.mark.parametrize("mode", ["after-the-rename", "half"])
def test_killed_then_resumed_gives_the_uninterrupted_index(tmp_path, reg, mode):
    pytest.importorskip("ase")
    ref = tmp_path / "ref"
    jobs.run(reg.get("fakejob.chain0d"), out=ref, values={"chain.count": 30}, registry=reg)
    out = tmp_path / "killed"
    r = run_child(tmp_path, KILL, out, mode)
    assert r.returncode == -signal.SIGKILL, (r.returncode, r.stderr[-2000:])
    raw = (out / "index.jsonl").read_bytes()
    assert raw.count(b"\n") == 12 and raw.endswith(b"\n") == (mode != "half")
    assert len(list((out / "candidates").iterdir())) == 13                # candidate 12's file has no line
    assert job_of(out)["status"] == "running"
    res = jobs.resume(out, registry=reg)
    assert res["status"] == "done" and res["count"] == 30
    assert (out / "index.jsonl").read_bytes() == (ref / "index.jsonl").read_bytes()
    names = [sorted(p.name for p in (folder / "candidates").iterdir()) for folder in (out, ref)]
    assert names[0] == names[1]


# --- (5) BK61: the resume refusals --------------------------------------------------------------------------

def _canceled_job(reg, out, n=6, stop=3, kind_id="fakejob.chain0d"):
    with pytest.raises(RuntimeError):
        jobs.run(reg.get(kind_id), out=out, values={"chain.count": n}, registry=reg, ctx=Recorder(stop=stop))
    assert job_of(out)["status"] == "canceled" and len(lines_of(out)) == stop


def test_resume_refusals(tmp_path, reg, monkeypatch):
    out = tmp_path / "none"
    with pytest.raises(RefusedError) as e:
        jobs.resume(out, registry=reg)
    assert reasons(e) == [jobs.NO_JOB.format(out=out)]
    texts = [reasons(e)[0]]
    pytest.importorskip("ase")
    out = tmp_path / "job"
    _canceled_job(reg, out)
    # values on resume (no new draw, X1a-11)
    with pytest.raises(RefusedError) as e:
        jobs.run(None, out=out, resume=True, values={"chain.count": 9}, registry=reg)
    assert reasons(e) == [jobs.RESUME_VALUES.format(out=out)]
    texts.append(reasons(e)[0])
    # another kind named for the folder, and a new job in the folder without resume
    with pytest.raises(RefusedError) as e:
        jobs.run(reg.get("fakejob.chain1d"), out=out, resume=True, registry=reg)
    assert reasons(e) == [BK61_OTHER.format(out=out)]
    with pytest.raises(RefusedError) as e:
        jobs.run(reg.get("fakejob.chain0d"), out=out, values={"chain.count": 7}, registry=reg)
    assert reasons(e) == [BK61_OTHER.format(out=out)]
    texts.append(reasons(e)[0])
    with pytest.raises(RefusedError) as e:
        jobs.run(reg.get("fakejob.chain0d"), out=out, values={"chain.count": 6}, registry=reg)
    assert reasons(e) == [jobs.SAME_JOB.format(out=out)]
    texts.append(reasons(e)[0])
    # the installed versions changed
    from mace.builder import record
    made = job_of(out)["recipe"]["components"]
    real = record.component_version
    monkeypatch.setattr(record, "component_version", lambda name: "0.0.0-test" if name == "python" else real(name))
    with pytest.raises(RefusedError) as e:
        jobs.resume(out, registry=reg)
    assert reasons(e) == [BK61_DRIFT.format(out=out, drift=f"python {made['python']} (0.0.0-test now)")]
    texts.append(reasons(e)[0])
    monkeypatch.setattr(record, "component_version", real)
    # the generator changed (same id, another function): candidate 2 differs
    changed = Registry([kind_with(reg, "fakejob.chain0d", fn="bld_jobs_kinds:chain0d_changed")])
    with pytest.raises(RefusedError) as e:
        jobs.resume(out, registry=changed)
    assert reasons(e) == [BK61_STREAM.format(i=2)]
    texts.append(reasons(e)[0])
    # the last candidate file no longer matches its line
    last = out / lines_of(out)[-1]["file"]
    last.write_bytes(last.read_bytes() + b"\n")
    with pytest.raises(RefusedError) as e:
        jobs.resume(out, registry=reg)
    assert reasons(e) == [jobs.LAST_FILE.format(out=out)]
    texts.append(reasons(e)[0])
    # a folder that holds candidates but no job.json, and a file where the folder should be
    stray = tmp_path / "stray"
    (stray / "candidates").mkdir(parents=True)
    with pytest.raises(RefusedError) as e:
        jobs.run(reg.get("fakejob.chain0d"), out=stray, registry=reg)
    assert reasons(e) == [BK61_OTHER.format(out=stray)]
    (tmp_path / "file").write_text("x")
    with pytest.raises(RefusedError) as e:
        jobs.run(reg.get("fakejob.chain0d"), out=tmp_path / "file", registry=reg)
    assert reasons(e) == [jobs.NOT_A_FOLDER.format(out=tmp_path / "file")]
    texts.append(reasons(e)[0])
    assert len(texts) == 8
    for text in texts:
        assert lint(text) == [], text


# --- (6) BK62: cancel and failure ----------------------------------------------------------------------------

def test_cancel_then_resume_and_a_failure(tmp_path, reg):
    pytest.importorskip("ase")
    ref = tmp_path / "ref"
    jobs.run(reg.get("fakejob.chain0d"), out=ref, values={"chain.count": 6}, registry=reg)
    out = tmp_path / "job"
    _canceled_job(reg, out, n=6, stop=3)
    job = jobs.read_job(out)          # the run's clock is job.run.json's (F456-216 D7): the job as jobs reads it
    assert job["count"] == 3 and job["error"] is None and job["finished_utc"]
    # a material saved into candidates/ (its file and its sidecar) is not a candidate without a line; a
    # temporary .part file is
    for name in ("saved-x.extxyz", "saved-x.build.json", ".v000000.part"):
        (out / "candidates" / name).write_text("x")
    res = jobs.resume(out, registry=reg)
    assert res["status"] == "done" and res["count"] == 6
    assert (out / "index.jsonl").read_bytes() == (ref / "index.jsonl").read_bytes()
    assert (out / "candidates" / "saved-x.extxyz").is_file() and (out / "candidates" / "saved-x.build.json").is_file()
    assert not (out / "candidates" / ".v000000.part").exists()
    # KeyboardInterrupt is a cancel too
    kb = Recorder()
    kb.check = lambda: (_ for _ in ()).throw(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        jobs.run(reg.get("fakejob.chain0d"), out=tmp_path / "kb", registry=reg, ctx=kb)
    assert job_of(tmp_path / "kb")["status"] == "canceled"
    # any other error: failed, with the first line of its message (never a traceback)
    boom = BuilderKind(id="fakejob.boom", title="Fake failing tool", group="enumerate", fn="bld_jobs_kinds:boom",
                       estimate="bld_jobs_kinds:sized_no_count", produces=(0,), enumerates=True,
                       placement=Placement("Build"))
    with pytest.raises(RuntimeError):
        jobs.run(boom, out=tmp_path / "boom", registry=Registry([boom]), values={"jobs.max_candidates": 50})
    job = job_of(tmp_path / "boom")
    assert job["status"] == "failed" and job["error"] == "the fake tool stopped" and job["count"] == 2
    assert len(lines_of(tmp_path / "boom")) == 2


# --- (7) BK63: the estimate -------------------------------------------------------------------------------

def test_the_estimate_with_a_fake_clock(tmp_path, reg, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sized = kind_with(reg, "fakejob.chain0d", estimate="bld_jobs_kinds:chain_estimate_bytes")
    r = Registry([sized])
    est = jobs.estimate(sized, None, {"chain.count": 6}, registry=r, clock=Clock(1.0))
    assert est.count == 6 and est.count_is_bound is False and est.bytes_per_candidate == 1000
    assert est.seconds == 1.0                                            # one clock step per probed candidate
    assert jobs.disk_bytes(est) == 6 * (1000 + jobs.BYTES_OVERHEAD) and jobs.total_seconds(est) == 6.0
    # the probe stops once probe_limit_s has passed: two candidates at 20 s each, then the clock reads 40
    clock = Clock(20.0)
    est = jobs.estimate(sized, None, {"chain.count": 6}, registry=r, clock=clock, probe_limit_s=jobs.PROBE_LIMIT_S)
    assert jobs.PROBE_LIMIT_S == 30 and clock.calls == 3 and est.seconds == 20.0
    # and at most PROBE_COUNT candidates
    clock = Clock(1.0)
    jobs.estimate(sized, None, {"chain.count": 6}, registry=r, clock=clock)
    assert jobs.PROBE_COUNT == 3 and clock.calls == 1 + jobs.PROBE_COUNT
    # no count: bounded by the cap; a stream that ends inside the probe gives its count
    unsized = kind_with(reg, "fakejob.chain0d", estimate="bld_jobs_kinds:sized_no_count")
    est = jobs.estimate(unsized, None, {}, registry=Registry([unsized]), clock=Clock(1.0))
    assert est.count == COMMON_SPECS["jobs.max_candidates"].default and est.count_is_bound is True
    est = jobs.estimate(unsized, None, {"jobs.max_candidates": 50}, registry=Registry([unsized]), clock=Clock(1.0))
    assert est.count == 50 and est.count_is_bound is True and est.seconds == 0.5
    short = kind_with(reg, "fakejob.chain0d", estimate="bld_jobs_kinds:bytes_only")
    est = jobs.estimate(short, None, {"chain.count": 2}, registry=Registry([short]), clock=Clock(1.0))
    assert est.count == 2 and est.count_is_bound is False
    est = jobs.estimate(short, None, {"chain.count": 8}, registry=Registry([short]), clock=Clock(1.0))
    assert est.count == COMMON_SPECS["jobs.max_candidates"].default and est.count_is_bound is True
    assert list(tmp_path.iterdir()) == []                                # nothing written
    assert jobs.describe(Estimate(n_atoms=2, count=1, bytes_per_candidate=800, seconds=0.5)) == \
        "1 candidate, about 1 kB on disk, under 1 s"
    assert lint(jobs.describe(est)) == []


def test_the_probe_measures_the_file_size(tmp_path, reg):
    pytest.importorskip("ase")
    kind = reg.get("fakejob.chain0d")                                   # leaves size and time to the probe
    est = jobs.estimate(kind, None, {"chain.count": 6}, registry=reg, clock=Clock(1.0))
    jobs.run(kind, out=tmp_path / "j", values={"chain.count": 6}, registry=reg)
    sizes = [(tmp_path / "j" / line["file"]).stat().st_size for line in lines_of(tmp_path / "j")[:jobs.PROBE_COUNT]]
    assert est.bytes_per_candidate == math.ceil(sum(sizes) / len(sizes)) and est.count == 6


# --- (8) BK64: large runs -------------------------------------------------------------------------------------

def test_the_large_run_thresholds(monkeypatch):
    assert (jobs.LARGE_COUNT, jobs.LARGE_BYTES, jobs.LARGE_SECONDS) == (1000, 10 ** 9, 600)   # ruling 17
    for var in (jobs.LARGE_COUNT_ENV, jobs.LARGE_GB_ENV, jobs.LARGE_MINUTES_ENV):
        monkeypatch.delenv(var, raising=False)
    assert jobs.thresholds() == (1000, 10 ** 9, 600)

    def est(count=1, size=0, seconds=0.0):
        return Estimate(n_atoms=1, count=count, bytes_per_candidate=size, seconds=seconds)
    assert not jobs.is_large(est(count=1000)) and jobs.is_large(est(count=1001))
    edge = 10 ** 9 - jobs.BYTES_OVERHEAD                                 # one candidate of exactly 1 GB on disk
    assert not jobs.is_large(est(size=edge)) and jobs.is_large(est(size=edge + 1))
    assert not jobs.is_large(est(seconds=600.0)) and jobs.is_large(est(seconds=600.5))
    monkeypatch.setenv(jobs.LARGE_GB_ENV, "2")
    monkeypatch.setenv(jobs.LARGE_COUNT_ENV, "3")
    monkeypatch.setenv(jobs.LARGE_MINUTES_ENV, "0.5")
    assert jobs.thresholds() == (3, 2 * 10 ** 9, 30)
    for bad in ("abc", "0", "-1", "nan", "inf"):
        monkeypatch.setenv(jobs.LARGE_COUNT_ENV, bad)
        with pytest.raises(RefusedError) as e:
            jobs.thresholds()
        assert reasons(e) == [jobs.BAD_THRESHOLD.format(var=jobs.LARGE_COUNT_ENV, value=bad)]
        assert e.value.refusals[0].category == "setting" and lint(reasons(e)[0]) == []


def test_a_large_run_asks_first(tmp_path, reg, monkeypatch):
    for var in (jobs.LARGE_COUNT_ENV, jobs.LARGE_GB_ENV, jobs.LARGE_MINUTES_ENV):
        monkeypatch.delenv(var, raising=False)
    big = reg.get("fakejob.large")                                      # 5 x 300 MB = 1.5 GB by its estimate
    est = jobs.estimate(big, registry=reg)
    assert jobs.disk_bytes(est) > 10 ** 9 and jobs.is_large(est)
    text = jobs.describe(est)
    rec = Recorder()
    with pytest.raises(RefusedError) as e:
        jobs.run(big, out=tmp_path / "no", registry=reg, ctx=rec)
    assert reasons(e) == [jobs.LARGE_RUN.format(estimate=text)] and reasons(e)[0].startswith("this run is large (")
    assert lint(reasons(e)[0]) == [] and not (tmp_path / "no").exists()
    assert rec.calls[0] == (0.0, jobs.ESTIMATE.format(estimate=text), True)    # shown before the question
    asked = []
    no = Recorder(ask_large=lambda q: asked.append(q) or False)
    with pytest.raises(RefusedError):
        jobs.run(big, out=tmp_path / "no", registry=reg, ctx=no)
    assert asked == [jobs.LARGE_ASK.format(why="more than 1 GB on disk")] and not (tmp_path / "no").exists()
    monkeypatch.setenv(jobs.LARGE_COUNT_ENV, "abc")
    with pytest.raises(RefusedError) as e:
        jobs.run(big, out=tmp_path / "no", registry=reg)
    assert reasons(e) == [jobs.BAD_THRESHOLD.format(var=jobs.LARGE_COUNT_ENV, value="abc")]
    monkeypatch.delenv(jobs.LARGE_COUNT_ENV)
    pytest.importorskip("ase")
    for i, (kw, ctx) in enumerate(((dict(confirm_large=True), Recorder()), ({}, Recorder(confirm_large=True)),
                                   ({}, Recorder(ask_large=lambda q: True)))):
        res = jobs.run(big, out=tmp_path / f"yes{i}", registry=reg, ctx=ctx, **kw)
        assert res["count"] == 5 and ctx.calls[0] == (0.0, jobs.ESTIMATE.format(estimate=text), True)
    monkeypatch.setenv(jobs.LARGE_GB_ENV, "2")                          # 1.5 GB is not large under 2 GB
    assert jobs.run(big, out=tmp_path / "gb2", registry=reg)["count"] == 5
    monkeypatch.delenv(jobs.LARGE_GB_ENV)
    monkeypatch.setenv(jobs.LARGE_COUNT_ENV, "3")                       # 6 chains are large over 3
    with pytest.raises(RefusedError) as e:
        jobs.run(reg.get("fakejob.chain0d"), out=tmp_path / "c3", registry=reg)
    assert jobs.LARGE_RUN.split("(")[0] in reasons(e)[0]
    # a resumed job is not asked again
    _canceled = Recorder(stop=2, confirm_large=True)
    with pytest.raises(RuntimeError):
        jobs.run(reg.get("fakejob.chain0d"), out=tmp_path / "res", registry=reg, ctx=_canceled)

    def never(q):
        raise AssertionError("asked on resume")
    assert jobs.resume(tmp_path / "res", registry=reg, ctx=Recorder(ask_large=never))["count"] == 6


# --- (9) BK66, BK54: one candidate's record --------------------------------------------------------------

def test_candidate_records_save_and_class_apply(tmp_path, reg):
    pytest.importorskip("ase")
    from mace.builder import classes, cli, record, store
    from mace.database.materials import MaterialDatabase
    tag = ("license_tag", "(test license)")
    src = K.chain_structure(0, 1)
    src = dataclasses.replace(src, origin=BuildRecord(tool="test", provenance=(tag, ("source_id", "x-1"))))
    out = tmp_path / "job"
    jobs.run(reg.get("fakejob.shift"), out=out, source=src, values={"shift.count": 3}, registry=reg,
             material_class="chains@1")
    job = job_of(out)
    job_rec = BuildRecord.from_dict(job["record"])
    assert job_rec.material_class == "chains@1" and tag in job_rec.provenance           # BK34a
    for line in lines_of(out):
        want = dataclasses.replace(job_rec, variant=canon(line["variant"]), provenance=job_rec.provenance + (
            ("job", job["id"]), ("index", str(line["i"])), ("fingerprint", line["fingerprint"])))
        assert jobs.candidate_record_at(out, line["i"]) == want
        assert jobs.candidate_record(out / line["file"]) == want
    assert jobs.candidate_record(tmp_path / "elsewhere.extxyz") is None
    with pytest.raises(IndexError):
        jobs.candidate_record_at(out, 99)
    # store.save keeps a candidate's token as its id (labeled and unlabeled), BK47
    chains = tmp_path / "chains"
    jobs.run(reg.get("fakejob.chain0d"), out=chains, registry=reg)
    db = tmp_path / "m.db"
    saved = tmp_path / "saved"
    saved.mkdir()
    for line in lines_of(chains)[:2]:                                   # 0 has a label, 1 has none
        s = K.chain_structure(line["i"], 0)
        res = store.save(s, jobs.candidate_record_at(chains, line["i"]), name=line["token"], db=db, folder=saved)
        assert res.refusals == () and res.material_id == line["token"]
        assert MaterialDatabase(str(db), ase_db_path=str(tmp_path / "structures.db")).get_build_record(
            line["token"]).to_dict() == jobs.candidate_record_at(chains, line["i"]).to_dict()
    line = lines_of(chains)[3]                                          # labeled, saved without a name: v{h}
    res = store.save(K.chain_structure(3, 0), jobs.candidate_record_at(chains, 3), name=None, db=db, folder=saved)
    assert res.material_id == naming.variant_token(line["variant"], base=None) != line["token"]
    # the CLI's save of a candidate file finds its record through jobs.candidate_record (PB-A6's seam)
    res = cli.save_file(chains / lines_of(chains)[4]["file"], name=None, db=db, folder=saved, reg=reg)
    assert res.material_id == lines_of(chains)[4]["token"]
    # classes.apply through the real jobs.run: every candidate carries the class tag (BK54)
    base = tmp_path / "base.extxyz"
    base.write_bytes(store._structure_bytes(src)[0])
    doc = {"schema": "mace.builder.class/1", "name": "chains", "version": 1,
           "base": {"path": "base.extxyz", "sha256": hashlib.sha256(base.read_bytes()).hexdigest()},
           "sites": [], "allowed_modifications": [], "notes": "",
           "enumerate": {"kind": "fakejob.shift", "params": {"shift.count": 2}}}
    cls = classes.MaterialClass.from_dict(doc)
    res = classes.apply(cls, project=tmp_path, out=tmp_path / "cls", registry=reg)
    assert res["count"] == 2 and res["status"] == "done"
    for i in range(2):
        assert jobs.candidate_record_at(tmp_path / "cls", i).material_class == cls.tag == "chains@1"
    assert record.display_rows(jobs.candidate_record_at(tmp_path / "cls", 0))


# --- tokens within a job (BK44) and the kind contract (BK59, BK19) -----------------------------------------

def test_tokens_within_a_job(tmp_path, reg):
    tokens = jobs._JobTokens()
    rng = random.Random(5)
    names = []
    for k in range(300):
        names.append(naming.variant_token({"k": k}, base=None, readable=rng.choice(["", "row", "chain-a", "Row"])))
        if k % 50 == 0:
            names.append(names[-1][2:])                                   # a substring of an earlier token
    probes = names[:40] + [n + "x" for n in names[:40]] + ["x" + n for n in names[:40]]
    probes += [n.upper() for n in names[:20]]
    probes += [naming.variant_token({"p": k}, base=None) for k in range(200)]
    for n in names:
        tokens.add(n)
    for p in probes:                                                       # the matchers' own answer
        assert tokens(p) == bool(naming.matcher_conflicts(p, names)), p
    pytest.importorskip("ase")
    kind = BuilderKind(id="fakejob.clash", title="Fake clash", group="enumerate", fn="bld_jobs_kinds:clash",
                       estimate="bld_jobs_kinds:sized_no_count", produces=(0,), enumerates=True,
                       placement=Placement("Build"))
    jobs.run(kind, out=tmp_path / "j", registry=Registry([kind]), values={"jobs.max_candidates": 50})
    first, second = lines_of(tmp_path / "j")
    wanted = naming.variant_token(second["variant"], base=None, readable=second["variant"]["label"])
    assert naming.matcher_conflicts(wanted, [first["token"]])             # its first token is confused ...
    assert second["token"] == naming.variant_token(second["variant"], base=None)   # ... so BK44 drops r


def test_the_kind_contract(tmp_path, reg):
    with pytest.raises(RefusedError) as e:
        jobs.run(BuilderKind(id="fakejob.single", title="Fake single", group="molecule", fn="bld_jobs_kinds:large",
                             produces=(0,), placement=Placement("Build")), out=tmp_path / "s", registry=reg)
    assert reasons(e) == [jobs.NOT_ENUMERATING.format(kind="Fake single")] and lint(reasons(e)[0]) == []
    for fn, rule in (("bad_pairs", "BK59"), ("not_a_generator", "BK59"), ("wrong_period", "BK19")):
        kind = kind_with(reg, "fakejob.chain0d", fn=f"bld_jobs_kinds:{fn}", estimate="bld_jobs_kinds:bytes_only")
        with pytest.raises(KindError) as e:                               # found by the probe, before any write
            jobs.run(kind, out=tmp_path / fn, registry=Registry([kind]), values={"jobs.max_candidates": 5})
        assert str(e.value).startswith(rule), e.value
        assert not (tmp_path / fn).exists()
    shift = reg.get("fakejob.shift")
    with pytest.raises(RefusedError) as e:
        jobs.run(shift, out=tmp_path / "nosrc", registry=reg)
    from mace.builder import deps
    assert reasons(e) == [deps.NO_SOURCE.format(kind=shift.title)] and not (tmp_path / "nosrc").exists()


# --- (10) the GUI's job route as built ---------------------------------------------------------------------

def test_the_gui_job_call_as_built(tmp_path, reg, monkeypatch):
    from mace.gui import builder_routes
    monkeypatch.setattr(builder_routes, "registry", lambda: reg)
    rec = Recorder()
    with pytest.raises(RefusedError) as e:
        builder_routes._enumerate_job(rec, "fakejob.large", values={}, out=str(tmp_path / "big"), confirm=False)
    assert reasons(e)[0].startswith(jobs.LARGE_RUN.split("(")[0]) and not (tmp_path / "big").exists()
    pytest.importorskip("ase")
    res = builder_routes._enumerate_job(rec, "fakejob.chain0d", values={}, out=str(tmp_path / "j"), confirm=False)
    assert isinstance(res, dict) and res["count"] == 6 and res["capped"] is False and res["status"] == "done"
    res = builder_routes._enumerate_job(rec, "fakejob.large", values={}, out=str(tmp_path / "big"), confirm=True)
    assert res["count"] == 5


# --- (11) the MCP trampoline's call as built (no ctx) ------------------------------------------------------

def test_the_mcp_call_as_built(tmp_path, reg, monkeypatch):
    from mace.builder import cli, mcp
    from mace.mcp_server.context import ServerConfig, ToolContext
    monkeypatch.setattr(cli, "registry", lambda: reg)
    seen = []
    real = jobs.run

    def spy(kind, **kw):
        seen.append(kw)
        return real(kind, **kw)
    monkeypatch.setattr(jobs, "run", spy)
    ctx = ToolContext(ServerConfig(root=tmp_path))
    with pytest.raises(RefusedError) as e:
        mcp._run_tool(ctx, "fakejob.large", {"out": "big"})
    assert reasons(e)[0].startswith(jobs.LARGE_RUN.split("(")[0]) and not (tmp_path / "big").exists()
    assert "ctx" not in seen[0] and seen[0]["surface"] == "mcp" and seen[0]["confirm_large"] is False
    pytest.importorskip("ase")
    res = mcp._run_tool(ctx, "fakejob.large", {"out": "big", "confirm_large": True})
    assert res["count"] == 5 and (tmp_path / "big" / "job.json").is_file()
