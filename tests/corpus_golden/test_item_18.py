"""Golden item 18 (the queue callback's sweep and job ingestion paths on a fresh
materials.db) and the pure tests of its case list, stubs and driver."""
import os
import re
import subprocess
from pathlib import Path

import pytest

from corpus_golden import item_18 as I
from corpus_golden.run import CASE_ID_RE, REPO_ROOT, Context, golden_params


@pytest.mark.parametrize("case_id", golden_params(18))
def test_item_18(case_id, golden):
    golden.check(18, case_id)


# ---------------------------------------------------------------- cases

def _cases(corpus=None):
    return I.cases(Context(REPO_ROOT, corpus))


def test_case_ids_unique_and_valid():
    ids = [c.id for c in _cases()]
    assert len(ids) == len(set(ids))
    assert all(CASE_ID_RE.fullmatch(i) and i != "ALL" for i in ids)


def test_repo_case_counts():
    cs = _cases()
    assert len(cs) == 22
    assert all(c.source == "repo" for c in cs)
    assert sum(c.params["kind"] == "sweep" for c in cs) == 11
    assert sum(c.params["kind"] == "job" for c in cs) == 11
    sweeps = {c.params["suite"] for c in cs if c.params["kind"] == "sweep"}
    jobs = {c.params["suite"] for c in cs if c.params["kind"] == "job"}
    assert sweeps == jobs and len(sweeps) == 11


def test_corpus_cases_are_sweeps_per_folder(tmp_path):
    for name in ("SP", "BAND", "EMPTY"):
        (tmp_path / name).mkdir()
    (tmp_path / "SP" / "a.out").write_text("")
    (tmp_path / "BAND" / "b.out").write_text("")
    cs = _cases(tmp_path)
    extra = [c for c in cs if c.source == "corpus"]
    assert [c.params for c in extra] == [{"kind": "sweep", "folder": "BAND"}, {"kind": "sweep", "folder": "SP"}]
    assert len(cs) == 22 + 2
    assert "numpy+mkl" in extra[0].requires and "ase" in extra[1].requires


# ---------------------------------------------------------------- stubs

def test_stub_folder_records_a_call(tmp_path):
    log = tmp_path / "calls.log"
    stubs = I.make_stubs(tmp_path / "stubs", log)
    for name in I.SCHEDULER_STUBS:
        assert os.access(str(stubs / name), os.X_OK)
    env = dict(os.environ, PATH=str(stubs) + os.pathsep + os.environ.get("PATH", ""))
    proc = subprocess.run(["squeue", "-u", "me"], env=env, capture_output=True, text=True)
    assert proc.returncode == 1
    assert log.read_text().splitlines() == ["squeue -u me"]


# ---------------------------------------------------------------- driver

@pytest.mark.parametrize("kind", ["sweep", "job"])
def test_driver_sets_path_before_any_mace_import(kind):
    text = I.build_driver(kind, Path("/fake/repo"), Path("/w/materials.db"), Path("/w/mace_path.txt"))
    lines = text.splitlines()
    assert lines[0] == "import sys; sys.path.insert(0, '/fake/repo')"
    first_import = next(i for i, ln in enumerate(lines) if re.match(r"\s*(import mace|from mace)", ln))
    assert first_import > 0
    assert "'/w/materials.db'" in text
    assert "EnhancedCrystalQueueManager(d12_dir=\".\"" in text
    if kind == "job":
        assert "auto_submit_followups = False" in text and "check_completed_or_failed_job" in text
    else:
        assert "_populate_completed_jobs_from_outputs()" in text
