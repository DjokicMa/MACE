"""`mace manager --dry-run` is refused and submits nothing (UXR2-b row 2, U-009).

The audit's run against the fake scheduler (UXR-CLIb, CLIb-05): in a folder
with two decks, `mace manager --dry-run` printed "--dry-run is not supported by
the queue manager; ignoring." and submitted both decks (two sbatch calls). The
manager has no dry run, so the flag is refused before anything is read or made.
"""
from array_helpers import SP_D12
from fake_slurm import FakeSlurm
from test_array_default_path_golden import _env, _mace

SENTENCE = "mace manager: there is no dry run; --status shows the queue without submitting."


def _folder(tmp_path):
    fake = FakeSlurm(tmp_path)
    env = _env(tmp_path, fake)
    work = tmp_path / "work"
    work.mkdir()
    for name in ("a", "b"):
        (work / f"{name}.d12").write_text(SP_D12)
    return fake, env, work


def _nothing_written(fake, work):
    assert not fake.calls("sbatch"), fake.calls("sbatch")
    assert not (work / "materials.db").exists()
    assert not (work / ".queue_locks").exists()


def test_dry_run_is_refused_and_submits_nothing(tmp_path):
    fake, env, work = _folder(tmp_path)
    for args in (["manager", "--dry-run"], ["manager", "--d12-dir", ".", "--dry-run"],
                 ["manager", "--status", "--dry-run"]):
        p = _mace(tmp_path, env, *args, cwd=work)
        assert p.returncode == 2, (args, p.returncode, p.stdout[-2000:], p.stderr[-2000:])
        assert SENTENCE in p.stderr, (args, p.stderr)
        assert "Submitted" not in p.stdout + p.stderr, p.stdout
        _nothing_written(fake, work)


def test_manager_help_does_not_offer_dry_run(tmp_path):
    fake, env, work = _folder(tmp_path)
    p = _mace(tmp_path, env, "manager", "--help", cwd=work)
    assert p.returncode == 0, p.stderr
    assert "--status" in p.stdout
    assert "dry-run" not in p.stdout + p.stderr


def test_manager_status_still_answers(tmp_path):
    from mace.database.materials import MaterialDatabase
    fake, env, work = _folder(tmp_path)
    MaterialDatabase(str(work / "materials.db"))     # S-21 (UXR2-s row 13): --status reads an existing database only
    p = _mace(tmp_path, env, "manager", "--status", cwd=work)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert "Queue Status" in p.stdout + p.stderr
    assert "Available Slots" in p.stdout + p.stderr
    assert not fake.calls("sbatch")
