"""BK65: the job listing reader and the job id (mace/builder/jobs.py, PB-A4).

Sources (V2): the folder is made by hand in BK65's format (BUILDER §8.1: `job.json`, `index.jsonl` with
one canonical JSON line per candidate) with a trailing partial line, as BK61's write order can leave it;
the job id is recomputed here with hashlib from the real path (BK65: `short_hash(<real path of out>, 12)`,
the first 12 hex digits of sha256); the page limit 500 is BK65's design constant, read from `jobs.py`.
"""
import hashlib
import json
import os

import pytest

from mace.builder import jobs


def _line(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n"


@pytest.fixture
def job_folder(tmp_path):
    out = tmp_path / "job"
    out.mkdir()
    job = {"schema": "mace.builder.job/1", "id": "j", "kind": "test.fakeenum", "status": "done", "count": 5,
           "capped": False}
    (out / "job.json").write_text(json.dumps(job))
    rows = [{"i": i, "token": f"c{i:03d}", "n_atoms": 2 + i} for i in range(5)]
    (out / "index.jsonl").write_text("".join(_line(r) for r in rows) + '{"i":5,"token":"c0')
    return out, job, rows


def test_listing_pages_and_ignores_the_partial_line(job_folder):
    out, job, rows = job_folder
    assert jobs.listing(out) == {"job": job, "lines": rows, "total": 5}
    assert jobs.listing(out, offset=1, limit=2) == {"job": job, "lines": rows[1:3], "total": 5}
    assert jobs.listing(out, offset=4, limit=10)["lines"] == rows[4:]
    assert jobs.listing(out, offset=5)["lines"] == []
    assert jobs.listing(out, offset=99)["total"] == 5


def test_listing_without_an_index_yet(tmp_path):
    (tmp_path / "job.json").write_text(json.dumps({"status": "running"}))
    assert jobs.listing(tmp_path) == {"job": {"status": "running"}, "lines": [], "total": 0}


def test_listing_limits(job_folder):
    out = job_folder[0]
    assert jobs.listing(out, limit=jobs.MAX_LIMIT)["total"] == 5
    for bad in (jobs.MAX_LIMIT + 1, 0, -1):
        with pytest.raises(ValueError, match="limit"):
            jobs.listing(out, limit=bad)
    with pytest.raises(ValueError, match="offset"):
        jobs.listing(out, offset=-1)
    with pytest.raises(ValueError):
        jobs.listing(out, limit="x")
    assert jobs.MAX_LIMIT == 500                     # BK65 (contracts/BUILDER.md:383): "limit ≤ 500"


def test_listing_of_a_folder_without_a_job(tmp_path):
    with pytest.raises(FileNotFoundError):
        jobs.listing(tmp_path)


def test_job_id_is_the_short_hash_of_the_real_path(tmp_path):
    out = tmp_path / "job"
    out.mkdir()
    link = tmp_path / "link"
    os.symlink(out, link)
    want = hashlib.sha256(os.path.realpath(str(out)).encode("utf-8")).hexdigest()[:12]
    assert jobs.job_id(out) == want
    assert jobs.job_id(link) == want                 # the real path: a link names the same job
    assert jobs.job_id(str(tmp_path / "job" / ".." / "job")) == want
