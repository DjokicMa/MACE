"""A job script that the user's MACE wrote before it kept a list of its scripts: unchanged, it is written again without a
question; the mark in it can be forged, so what the file holds never goes out because of it. Fake SLURM."""
import shutil
from pathlib import Path

import pytest

from array_helpers import job_submit
from queue_budget_helpers import _mace, make_db, sbatch_calls, setup
from test_queue_trust import DECK


def older(tmp_path, env, database, change=None):
    """A folder whose script and database no list knows, as an update leaves it."""
    root = tmp_path / "proj"
    root.mkdir()
    shutil.copy(DECK, root / "dia.d12")
    assert _mace(root, env, "submit", "--nosubmit", "dia.d12").returncode == 0
    if change:
        change(root / "dia.sh")
    for name in ("job_scripts.txt", "trusted_databases.json"):
        (Path(env["MACE_QUEUE_STATE_DIR"]) / name).unlink(missing_ok=True)
    if database:
        make_db(root / "materials.db")
    return root


def forged(text):
    """The mark that MACE writes, over other content."""
    def change(path):
        from mace.submission.job_script_age import MARKER_PREFIX, posix_cksum
        body = path.read_text().split(MARKER_PREFIX)[0].replace("\n", f"\n{text}\n", 1)
        path.write_text(body + f"{MARKER_PREFIX}{posix_cksum(body.encode())} {len(body.encode())}\n")
    return change


@pytest.mark.parametrize("database", [False, True])
@pytest.mark.parametrize("route", ["plain", "folder", "track", "MCP"])
@pytest.mark.parametrize("change", ["none", "forged"])
def test_an_unchanged_script_of_before_is_written_again(tmp_path, route, database, change):
    fake, env = setup(tmp_path)
    root = older(tmp_path, env, database, forged("true # theirs") if change == "forged" else None)
    if route == "MCP":
        said = job_submit(root, env, paths=[str(root / "dia.d12")], confirm=True)
    else:
        p = _mace(root, env, "submit", *{"plain": ["dia.d12"], "folder": ["."], "track": ["--track", "dia.d12"]}[route])
        said = p.stdout + p.stderr
        assert p.returncode == 0, said
    assert len(sbatch_calls(fake)) == 1 and "did not write" not in said, said
    assert "# theirs" not in (root / "dia.sh").read_text()


@pytest.mark.parametrize("change", ["edited", "other resources"])
def test_one_that_would_lose_something_is_still_asked_about(tmp_path, change):
    fake, env = setup(tmp_path)
    root = older(tmp_path, env, True, forged("#SBATCH --comment=mine") if change == "other resources" else
                 lambda f: f.write_text(f.read_text().replace("\n", "\n# mine\n", 1)))
    before = (root / "dia.sh").read_bytes()
    p = _mace(root, env, "submit", "dia.d12")
    assert p.returncode == 1 and f"mace queue trust {root}" in p.stdout and not sbatch_calls(fake), p.stdout + p.stderr
    assert (root / "dia.sh").read_bytes() == before
