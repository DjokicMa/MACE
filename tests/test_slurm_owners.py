"""One owner per SLURM concern (P5-C; REFACTOR_SPEC U1, DUPLICATES D9).

- one squeue line splitter (``slurm_ids.split_pipe_fields``) behind both
  ``parse_squeue`` (cluster/reader's 16 fields, name last; gui/jobs' 9
  fields, name second), every row as at a5c55bbe;
- one own-jobs query: the Jobs panel asks through ``reader.squeue_own``;
- one ``sbatch --test-only`` rule (``slurm_ids.test_only``) behind
  ``slurm_limits.parse_test_only``, ``sbatch_test_only`` and ``mace site check``;
- one job-id pattern (``slurm_ids.JOB_ID_RE``), aliased where it lived;
- a ratchet on the sites that still keep their own copy (P5-E moves them).

The ``_base_*`` functions are a5c55bbe's bodies, copied unchanged: the
reference every answer here is compared with.
"""
import ast
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT

from mace.cluster import query, reader
from mace.gui import jobs
from mace.queue import slurm_ids
from mace.recovery import slurm_limits
from mace.submission import site_check


# ------------------------------------------------------------------ a5c55bbe's bodies
def _base_reader_parse_squeue(text):
    names = [n for n, _ in reader.SQUEUE_FIELDS]
    rows = []
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        f = line.rstrip("\n").split("|", len(names) - 1)
        if len(f) < len(names):
            continue
        r = dict(zip(names, (x.strip() for x in f)))
        rows.append(r)
    return rows


def _base_jobs_parse_squeue(text):
    rows = []
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        parts = line.split("|")
        if len(parts) < len(jobs.FIELDS):
            continue
        if len(parts) > len(jobs.FIELDS):
            parts = [parts[0], "|".join(parts[1:len(parts) - 7])] + parts[len(parts) - 7:]
        rows.append({k: v.strip() for k, v in zip(jobs.FIELDS, parts)})
    return rows


_B_START_RE = re.compile(r'\bJob\s+\d+\s+to start at\s+(\S+)')
_B_NODES_RE = re.compile(r'\bon nodes\s+(\S+)')
_B_PROCS_RE = re.compile(r'\busing\s+(\d+)\s+processors')


def _base_parse_test_only(text, returncode):
    text = text or ''
    m_start = _B_START_RE.search(text)
    m_nodes = _B_NODES_RE.search(text)
    m_part = re.search(r'\bin partition (\S+)', text)
    m_procs = _B_PROCS_RE.search(text)
    reason = None
    if returncode != 0 or not m_start:
        for line in text.splitlines():
            low = line.lower()
            if 'replacing' in low or 'for more information' in low or 'http' in low:
                continue
            if 'allocation failure' in low or 'error' in low or 'invalid' in low:
                reason = line.split('allocation failure:', 1)[-1].split('error:', 1)[-1].strip()
                if reason:
                    break
    accepted = bool(m_start) and returncode == 0
    if not accepted and reason is None and returncode == 0:
        reason = 'SLURM gave no start time'
    return {'accepted': accepted if (accepted or reason) else None,
            'start': m_start.group(1) if m_start else None,
            'nodes': m_nodes.group(1) if m_nodes else None,
            'partition': m_part.group(1) if m_part else None,
            'processors': int(m_procs.group(1)) if m_procs else None,
            'reason': None if accepted else reason, 'message': text.strip()}


def _base_sbatch_test_only_answer(text, returncode):
    m = re.search(r'\bin partition (\S+)', text)
    partition = m.group(1) if m else None
    if returncode == 0:
        return True, partition, text.strip()
    if 'sbatch: error: Batch job submission failed' in text or 'invalid' in text.lower() \
            or 'allocation failure' in text.lower():
        return False, partition, text.strip()
    return None, partition, text.strip()


def _base_site_check_accepts(text, returncode):
    return returncode == 0 and bool(re.compile(r"Job \d+ to start at \S+").search(text))


# ------------------------------------------------------------------ squeue inputs
USER = "u1"
RECORDS = [
    {"id": "5001", "state": "RUNNING", "name": "plain_opt", "user": USER, "workdir": "/w/plain",
     "nodelist": "n001", "elapsed": "1:02", "time_limit": "7-00:00:00", "cpus": 32},
    {"id": "5002", "state": "PENDING", "reason": "Priority", "name": "has|pipe", "user": USER,
     "workdir": "/w/p"},
    {"id": "5003", "state": "PENDING", "reason": "", "name": "comma,name", "user": USER,
     "workdir": "/w/c  "},
    {"id": "5004", "state": "RUNNING", "name": "two|pipes|here", "user": USER, "workdir": "/w/a b",
     "nodelist": "n00[2-3]", "nodes": 2},
    {"id": "4242_1", "array": "4242", "task": 1, "state": "RUNNING", "name": "arr", "user": USER,
     "workdir": "/w/arr", "raw": "4243"},
    {"id": "4242_2", "array": "4242", "task": 2, "state": "PENDING", "reason": "JobArrayTaskLimit",
     "name": "arr", "user": USER, "workdir": "/w/arr"},
    {"id": "4242_4", "array": "4242", "task": 4, "state": "PENDING", "reason": "JobArrayTaskLimit",
     "name": "arr", "user": USER, "workdir": "/w/arr"},
    {"id": "4242_5", "array": "4242", "task": 5, "state": "PENDING", "reason": "JobArrayTaskLimit",
     "name": "arr", "user": USER, "workdir": "/w/arr"},
    {"id": "6000", "state": "RUNNING", "name": "not_mine", "user": "someone", "workdir": "/w/x"},
]
STATE = {"records": RECORDS, "throttle": {"4242": 2}, "cluster_name": "c1"}

# lines no fake prints: a blank line, a short line, trailing spaces, an empty field
EXTRA_16 = ["", "   ", "short|line", "1|RUNNING",
            "77|RUNNING|None|N/A|1:00|1:00:00|0:01|1|1|p|a|n1|/w/t   |77|N/A|trail   ",
            "78|PENDING||N/A|1:00|1:00:00|0:00|1|1|p|a||/w|78|N/A|",
            "79|PENDING|Dependency|N/A|1:00|1:00:00|0:00|1|1|p|a||/w|79|N/A|x|y|z,w"]
EXTRA_9 = ["", "   ", "short|line", "1|n|RUNNING|0:01|1:00|1|1",
           "123|my|job|RUNNING|1:00|7-00:00:00|1|32|n001|/w/a b",
           "4242_3|m0|PENDING|0:00|1:00:00|1|32|Priority|/w",
           "88|trail   |RUNNING|0:01|1:00|1|1|n1|/w/t   ",
           "89||PENDING|0:00|1:00|1|1||",
           "90|a|b|c|d|PENDING|0:00|1:00|1|1|Priority|/w"]
# tests/gui/test_submit_unit.py:150-155
SUBMIT_UNIT_TEXT = ("123|my|job|RUNNING|1:00|7-00:00:00|1|32|n001|/w/a b\n"
                    "4242_3|m0|PENDING|0:00|1:00:00|1|32|Priority|/w\nbad line\n")


def _fake(root):
    from fake_slurm import FakeSlurm
    fs = FakeSlurm(Path(root) / "slurm", json.loads(json.dumps(STATE)))
    fs.env["USER"] = fs.env["LOGNAME"] = USER
    fs.env["XDG_CACHE_HOME"] = str(Path(root) / "cache")
    return fs


def _fake_squeue(fs, fmt, raw):
    argv = [str(fs.bindir / "squeue"), "-h"] + (["-r"] if raw else []) + ["-u", USER, "-o", fmt]
    return subprocess.run(argv, env=fs.env, capture_output=True, text=True, timeout=60, check=True).stdout


def squeue_inputs(root):
    """{label: text} for both formats: the fake's own output (with and without
    -r: plain jobs, an array's tasks, the folded A_[2,4-5%2] token, names
    with '|' and ',', an empty %r, trailing spaces) and constructed lines."""
    fs = _fake(root)
    out = {}
    for label, fmt, extra in (("reader", reader.SQUEUE_FORMAT, EXTRA_16), ("jobs", jobs.SQUEUE_FORMAT, EXTRA_9)):
        for raw in (True, False):
            out[f"{label}-fake-{'r' if raw else 'folded'}"] = _fake_squeue(fs, fmt, raw)
        out[f"{label}-extra"] = "\n".join(extra) + "\n"
        out[f"{label}-all"] = "\n".join([out[f"{label}-fake-r"], out[f"{label}-fake-folded"]] + extra)
    out["jobs-submit-unit"] = SUBMIT_UNIT_TEXT
    rnd = random.Random(117)
    for label, n in (("reader", len(reader.SQUEUE_FIELDS)), ("jobs", len(jobs.FIELDS))):
        lines = []
        for _ in range(400):
            k = rnd.randint(0, n + 4)
            lines.append("|".join(rnd.choice(["", " ", "a", "b c", "x,y", "1_[2,4-5%2]", " t "])
                                  for _ in range(k)))
        out[f"{label}-random"] = "\n".join(lines)
    return out


def test_one_splitter_same_rows(tmp_path):
    """Part 1 (D9): both parse_squeue give a5c55bbe's rows on every input."""
    inputs = squeue_inputs(tmp_path)
    assert "4242_[2,4-5%2]" in inputs["reader-fake-folded"]
    assert "has|pipe" in inputs["jobs-fake-r"] and "comma,name" in inputs["reader-fake-r"]
    n = 0
    for label, text in inputs.items():
        for chunk in [text] + text.splitlines():
            n += 1
            assert reader.parse_squeue(chunk) == _base_reader_parse_squeue(chunk), (label, chunk)
            assert jobs.parse_squeue(chunk) == _base_jobs_parse_squeue(chunk), (label, chunk)
    rows = reader.parse_squeue(inputs["reader-fake-r"])
    assert {r["name"] for r in rows} >= {"has|pipe", "two|pipes|here", "comma,name"}
    rows = jobs.parse_squeue(inputs["jobs-fake-r"])
    assert {r["name"] for r in rows} >= {"has|pipe", "two|pipes|here", "comma,name"}
    assert n > 800


def test_both_parsers_use_the_splitter():
    for path in ("mace/cluster/reader.py", "mace/gui/jobs.py"):
        tree = ast.parse((REPO_ROOT / path).read_text())
        fn = next(f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == "parse_squeue")
        src = ast.get_source_segment((REPO_ROOT / path).read_text(), fn)
        assert "split_pipe_fields(" in src and ".split(" not in src, path
    assert reader.SQUEUE_FORMAT == "%i|%T|%r|%S|%L|%l|%M|%D|%C|%P|%a|%N|%Z|%F|%K|%j"
    assert jobs.SQUEUE_FORMAT == "%i|%j|%T|%M|%l|%D|%C|%R|%Z"
    assert jobs.FIELDS == ("id", "name", "state", "elapsed", "limit", "nodes", "cpus", "reason", "workdir")


def test_split_pipe_fields():
    names = ("id", "name", "state")
    assert slurm_ids.split_pipe_fields("1|a|b|R", names) == {"id": "1", "name": "a|b", "state": "R"}
    assert slurm_ids.split_pipe_fields(" 1 | a |R ", names) == {"id": "1", "name": "a", "state": "R"}
    assert slurm_ids.split_pipe_fields("1|a", names) is None
    assert slurm_ids.split_pipe_fields("1|R|a|b", ("id", "state", "name")) == \
        {"id": "1", "state": "R", "name": "a|b"}


# ------------------------------------------------------------------ one own-jobs query
def _own_list_literals(path):
    """List literals in ``path`` that read the user's own queue: constants
    -h, -r, -u and -o, and no -j."""
    hits = []
    for node in ast.walk(ast.parse((REPO_ROOT / path).read_text())):
        if isinstance(node, ast.List):
            consts = {e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
            if {"-h", "-r", "-u", "-o"} <= consts and "-j" not in consts:
                hits.append(node.lineno)
    return hits


def test_jobs_panel_asks_through_the_shared_reader(tmp_path, monkeypatch):
    """Part 2: one squeue call, with the shared reader's argv."""
    from mace.gui import childenv
    fs = _fake(tmp_path)
    for k in list(os.environ):
        if k.startswith("SLURM_"):
            monkeypatch.delenv(k, raising=False)
    for k in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG", "USER", "LOGNAME",
              "XDG_CACHE_HOME"):
        monkeypatch.setenv(k, fs.env[k])
    monkeypatch.setattr(childenv, "LOGIN_ENV", None, raising=False)
    query._which_cache.clear()
    query._name_cache.clear()
    own = jobs.OwnJobs()
    rows, at = own.get(fresh="force")
    calls = fs.calls("squeue")
    assert [c["argv"] for c in calls] == [["squeue", "-h", "-r", "-u", USER, "-o", reader.SQUEUE_FORMAT]]
    assert own.calls == 1 and own.ok and at > 0
    by = {r["id"]: r for r in rows}
    assert set(by) == {r["id"] for r in RECORDS if r["user"] == USER}
    assert by["5002"]["name"] == "has|pipe" and by["5002"]["reason"] == "Priority"
    assert by["5001"]["reason"] == "n001" and by["5001"]["limit"] == "7-00:00:00"
    assert _own_list_literals("mace/gui/jobs.py") == []


# ------------------------------------------------------------------ one --test-only rule
# Real texts: MSU HPCC, SLURM 26.05.3, 2026-10-31 (sbatch --test-only --wrap true from a dev node).
REAL_NOISE = ("sbatch: Replacing '#!/bin/sh' with '#!/bin/bash --login' in job script\n"
              "sbatch: For more information, please visit:\n"
              "sbatch:   https://docs.icer.msu.edu/Frequently_Asked_Questions_FAQ_/"
              "#why-did-i-get-an-illegal-instruction-error\n")
REAL_ERR_NOISE = "".join("sbatch: error: " + ln[len("sbatch: "):] + "\n" for ln in REAL_NOISE.splitlines())
REAL_ACCEPT = REAL_NOISE + ("sbatch: Job 20199369 to start at 2026-10-31T16:13:31 a using 1 processors on nodes "
                            "vim-000 in partition lab_q\n")
REAL_REFUSE_TIME = REAL_ERR_NOISE + "allocation failure: Requested time limit is invalid (missing or exceeds some limit)\n"
REAL_REFUSE_ACCOUNT = REAL_ERR_NOISE + ("sbatch: error: Invalid account 'p5c_no_such_account', please submit using "
                                        "a different account.\nallocation failure: Unspecified error\n")
# tests/cluster/cluster_fixtures.py:107 (the filter line form)
NOISE_LINE = "sbatch: Replacing '#!/bin/bash' with '#!/bin/bash --login' in job script"

# (id, text, rc, sbatch_test_only before, after); the pin P5-test-only carries the same table
CASES = [
    ("accept-real", REAL_ACCEPT, 0, True, True),
    ("accept-brief", "sbatch: Job 17781763 to start at 2026-10-10T23:17:35 a using 32 processors on nodes "
                     "vim-001 in partition lab_q", 0, True, True),
    ("noise-only", NOISE_LINE, 0, True, None),
    ("noise-only-real", REAL_NOISE, 0, True, None),
    ("empty", "", 0, True, None),
    ("zero-exit-refusal-text", "sbatch: error: invalid partition specified: p", 0, True, None),
    ("refuse-time-real", REAL_REFUSE_TIME, 1, False, False),
    ("refuse-time", "allocation failure: Requested time limit is invalid (missing or exceeds some limit)", 1,
     False, False),
    ("refuse-account-real", REAL_REFUSE_ACCOUNT, 1, False, False),
    ("refuse-account", "sbatch: error: Batch job submission failed: Invalid account or account/partition "
                       "combination specified", 1, False, False),
    ("controller-down", "sbatch: error: Batch job submission failed: Unable to contact slurm controller "
                        "(connect failure)", 1, False, False),
    ("other-error", "sbatch: error: Slurm temporarily unable to accept job, sleeping and retrying", 1, None, None),
    ("start-line-nonzero-exit", "sbatch: Job 5 to start at 2030-01-01T00:00:00 using 1 processors on nodes n1 "
                                "in partition p", 1, None, None),
]


def _fit_cases():
    sys.path.insert(0, str(REPO_ROOT / "tests" / "cluster"))
    try:
        from cluster_fixtures import (TEST_ONLY_ACCEPT, TEST_ONLY_NOISE, TEST_ONLY_REFUSE_FEATURE,
                                      TEST_ONLY_REFUSE_TIME)
    finally:
        sys.path.remove(str(REPO_ROOT / "tests" / "cluster"))
    # tests/cluster/test_cluster_nodes_fit.py:101-112
    return [("\n".join(TEST_ONLY_NOISE + [TEST_ONLY_ACCEPT]), 0),
            ("sbatch: Job 12 to start at 2030-01-02T03:04:05 using 4 processors on nodes cpu-007 in partition p", 0),
            ("\n".join([n.replace("sbatch:", "sbatch: error:") for n in TEST_ONLY_NOISE] + [TEST_ONLY_REFUSE_TIME]),
             1),
            (TEST_ONLY_REFUSE_FEATURE, 1),
            ("sbatch: error: Batch job submission failed: Invalid account or account/partition combination "
             "specified", 1)]


def _all_texts():
    return [(t, rc) for _, t, rc, _, _ in CASES] + _fit_cases()


def _stub(text, rc, seen=None):
    def runner(argv, cwd=None):
        if seen is not None:
            seen.append((list(argv), cwd))
        return subprocess.CompletedProcess(argv, rc, "", text)
    return runner


def test_test_only_is_the_base_rule():
    """Part 3: slurm_ids.test_only (minus 'refused') and parse_test_only give
    a5c55bbe's parse_test_only answer on every text."""
    for text, rc in _all_texts():
        base = _base_parse_test_only(text, rc)
        got = slurm_ids.test_only(text, rc)
        assert {k: v for k, v in got.items() if k != "refused"} == base, text
        assert got["refused"] is ('sbatch: error: Batch job submission failed' in text
                                  or 'invalid' in text.lower() or 'allocation failure' in text.lower())
        assert slurm_limits.parse_test_only(text, rc) == base, text
    assert slurm_limits._START_RE is slurm_ids.START_RE


def test_sbatch_test_only_answers(tmp_path):
    """Part 3: sbatch_test_only's answers (the 'after' column: the stricter
    rule, pin P5-test-only), its argv, working directory, partition and
    message unchanged."""
    script = tmp_path / "job" / "x.sh"
    for cid, text, rc, before, after in CASES:
        seen = []
        got = slurm_limits.sbatch_test_only(script, "1-00:00:00", _stub(text, rc, seen))
        assert seen == [(["sbatch", "--test-only", "-t", "1-00:00:00", str(script)], str(script.parent))]
        assert got[0] is after, cid
        assert got[1:] == _base_sbatch_test_only_answer(text, rc)[1:], cid
        # the only answers that change: a zero exit without the start line
        if before is not after:
            assert rc == 0 and before is True and after is None and not slurm_ids.START_RE.search(text), cid
    assert slurm_limits.sbatch_test_only(script, "1:00:00", lambda argv, cwd=None: None) == \
        (None, None, "sbatch not available")


def test_zero_exit_without_start_line_keeps_the_configured_maximum(tmp_path):
    """Part 3 (the listed change): such an answer no longer lets the walltime
    recovery resubmit with the full target; it caps at the configured maximum,
    as when SLURM cannot be asked. A real acceptance still gets the target."""
    script = tmp_path / "x.sh"
    day = 86400
    new, why = slurm_limits.capped_walltime(script, "", 2 * day, 8 * day, 7 * day, _stub(NOISE_LINE, 0))
    assert new == 7 * day and "configured maximum" in why
    new, why = slurm_limits.capped_walltime(script, "", 2 * day, 8 * day, 7 * day, _stub("", 0))
    assert new == 7 * day
    new, why = slurm_limits.capped_walltime(script, "", 2 * day, 8 * day, 7 * day, _stub(REAL_ACCEPT, 0))
    assert new == 8 * day and why == "SLURM accepts 8-00:00:00 in partition lab_q"


def test_unknown_verdict_log_says_slurm_answered(tmp_path):
    """FIX-W11b: a zero exit without the start line is logged as an answer
    without a predicted start time, not as "SLURM not reachable"; a runner
    that cannot reach SLURM keeps the old text. The walltimes are unchanged."""
    script = tmp_path / "x.sh"
    day = 86400
    for text in (NOISE_LINE, REAL_NOISE, ""):
        new, why = slurm_limits.capped_walltime(script, "", 2 * day, 8 * day, 7 * day, _stub(text, 0))
        assert (new, why) == (7 * day, "SLURM answered without a predicted start time; "
                                       "capped at the configured maximum 7-00:00:00"), text
        new, why = slurm_limits.capped_walltime(script, "", 2 * day, 8 * day, None, _stub(text, 0))
        assert (new, why) == (8 * day, "SLURM answered without a predicted start time and no "
                                       "configured maximum"), text
        limit, how = slurm_limits.queue_walltime_limit(script, "", "2-00:00:00", _stub(text, 0))
        assert limit is None and how.startswith("SLURM answered without a predicted start time ("), text
        assert "not reachable" not in how
    down = lambda argv, cwd=None: None
    new, why = slurm_limits.capped_walltime(script, "", 2 * day, 8 * day, 7 * day, down)
    assert (new, why) == (7 * day, "SLURM not reachable; capped at the configured maximum 7-00:00:00")
    assert slurm_limits.capped_walltime(script, "", 2 * day, 8 * day, None, down) ==         (8 * day, "SLURM not reachable and no configured maximum")
    assert slurm_limits.queue_walltime_limit(script, "", "2-00:00:00", down) ==         (None, "SLURM not reachable (sbatch not available)")
    other = _stub("sbatch: error: Slurm temporarily unable to accept job, sleeping and retrying", 1)
    assert slurm_limits.capped_walltime(script, "", 2 * day, 8 * day, 7 * day, other)[1].startswith(
        "SLURM not reachable; ")


def test_site_check_uses_the_rule():
    """Part 3: mace site check's accept test agrees with test_only on every text."""
    assert site_check.TEST_ONLY_RE is slurm_ids.START_RE
    src = (REPO_ROOT / "mace/submission/site_check.py").read_text()
    assert "slurm_ids.test_only(out, s.returncode)" in src
    for text, rc in _all_texts():
        assert _base_site_check_accepts(text, rc) is (slurm_ids.test_only(text, rc)["accepted"] is True), text


# ------------------------------------------------------------------ one job-id pattern
def test_job_id_aliases():
    """Part 4: the job-id pattern lives in slurm_ids; the old names are aliases."""
    assert reader.JOB_ID_RE is slurm_ids.JOB_ID_RE
    assert jobs.ID_RE is slurm_ids.JOB_ID_RE
    assert reader.valid_job_id is slurm_ids.valid_job_id
    assert slurm_ids.JOB_ID_RE.pattern == r"^\d+(_\d+)?$"
    for good in ("1", "123_4", 77):
        assert slurm_ids.valid_job_id(good)
    for bad in ("", None, "1_[2-3]", "a1", "1_", "1 ", "1;rm"):
        assert not slurm_ids.valid_job_id(bad)


def test_gui_jobs_import_stays_light():
    """Part 4: importing mace.gui.jobs does not import mace.cluster.reader."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", "import sys, mace.gui.jobs; print('mace.cluster.reader' in sys.modules)"],
                       cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False"


# ------------------------------------------------------------------ ratchet
# Sites that keep their own copy until P5-E (W19) routes them here. (P5-I: manager.py and the workflow's
# executor.py and engine.py submit through the scheduler interface, and keep their SLURM lines for slurm.)
SUBMIT_ID_SITES = {"mace/gui/submit.py", "mace/mcp_server/tools/jobs.py", "mace/queue/budget.py",
                   "mace/queue/manager.py", "mace/submission/crystal.py", "mace/submission/job_array.py",
                   "mace/submission/properties.py", "mace/workflow/engine.py", "mace/workflow/executor.py"}
PARSE_SQUEUE_SITES = {"mace/cluster/reader.py", "mace/gui/jobs.py"}
# (P5-E: the own-jobs list moved from mace/cluster/reader.py into the slurm backend; one site moved)
OWN_SQUEUE_SITES = {"mace/codes/crystal/classify.py", "mace/mcp_server/tools/jobs.py",
                    "mace/queue/budget.py", "mace/queue/manager.py", "mace/queue/monitor.py",
                    "mace/recovery/resubmit.py", "mace/submission/local_run.py",
                    "mace/submission/scheduler/slurm.py", "mace/update.py"}
TEST_ONLY_SITES = {"mace/queue/slurm_ids.py"}

_SUBMIT_ID = re.compile(r"Submitted batch job \(\\d\+\)|['\"]Submitted batch job['\"]\s+in\b")


def _product_files():
    files = sorted((REPO_ROOT / "mace").rglob("*.py")) + [REPO_ROOT / "mace_cli"]
    return [(f.relative_to(REPO_ROOT).as_posix(), f.read_text(errors="replace")) for f in files]


def _docstrings(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                out.add(id(first.value))
    return out


def _sites():
    found = {"submit": set(), "parse_squeue": set(), "own_squeue": set(), "test_only": set()}
    for rel, text in _product_files():
        if _SUBMIT_ID.search(text):
            found["submit"].add(rel)
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        docs = _docstrings(tree)
        lines = text.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "parse_squeue":
                found["parse_squeue"].add(rel)
            elif isinstance(node, (ast.List, ast.Tuple)):
                consts = {e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
                if "-u" not in consts or "-j" in consts:
                    continue
                seg = " ".join(lines[node.lineno - 1:node.end_lineno])
                if ("squeue" in seg or ({"-h", "-r", "-o"} <= consts and not consts & {"-P", "-X"})):
                    found["own_squeue"].add(rel)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs \
                    and "to start at" in node.value:
                found["test_only"].add(rel)
    return found


def test_ratchet_no_new_copies():
    """Part 5: no new file compiles 'Submitted batch job (\\d+)', defines a
    parse_squeue, builds an own-jobs 'squeue -u' argv or reads the
    --test-only start line."""
    found = _sites()
    frozen = {"submit": SUBMIT_ID_SITES, "parse_squeue": PARSE_SQUEUE_SITES, "own_squeue": OWN_SQUEUE_SITES,
              "test_only": TEST_ONLY_SITES}
    msg = "use mace.queue.slurm_ids / mace.cluster.reader / mace.submission.scheduler"
    for key, allowed in frozen.items():
        new = sorted(found[key] - allowed)
        assert not new, f"{key}: {new}: {msg}"
    # the frozen lists are today's, not wider (a site P5-E moves leaves its list)
    assert found["parse_squeue"] == PARSE_SQUEUE_SITES and found["test_only"] == TEST_ONLY_SITES
    assert found["submit"] == SUBMIT_ID_SITES
