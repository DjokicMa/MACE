"""The job script beside an input (``<input>.sh``) that the user's MACE did not write (mace/queue/trust.py,
``unwritten_scripts``): it never runs on this machine; it goes out as it is, named once, where nothing marks the folder;
where the folder's database or workflow files came from someone else, the folder's own question covers it, and a no is
obeyed. A refused command leaves nothing behind. Fake SLURM; the scripts are harmless dummies that write a file."""
import os
import shutil
from pathlib import Path

import pytest

from array_helpers import job_submit
from conftest import REPO_ROOT
from queue_budget_helpers import _mace, everything, make_db, rows, sbatch_calls, setup
from test_queue_trust import DECK, dummy, scripts, terminal
from test_queue_trust_beside_other_files import also_runs
from test_queue_trust_start_routes import Account

NAMED = "Your MACE did not write "
REFUSED = "MACE does not submit "
PWI = REPO_ROOT / "tests" / "data" / "qe"
ROUTES = {"plain": [], "track": ["--track"], "no-track": ["--no-track"], "array": ["--array"],
          "exclude": ["--exclude-nodes", "node1"]}


def folder(tmp, marked=None, names=("dia",)):
    root = tmp / "came"
    root.mkdir()
    for name in names:
        shutil.copy(DECK, root / f"{name}.d12")
        dummy(root / f"{name}.sh", tmp / "ran")
    if marked == "database":
        make_db(root / "materials.db")
    elif marked:
        dummy(root / "workflow_scripts" / "submitcrystal23_opt_1.sh", tmp / "ran")
    return root


def run(root, env, answer, *args):
    if answer is None:
        p = _mace(root, env, *args)
        return p.returncode, p.stdout + p.stderr
    return terminal(root, env, answer, *args)


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("kind", ["not a batch file", "looks like a generator"])
def test_a_job_script_beside_the_input_never_runs_here(tmp_path, kind, own):
    """--track makes the folder's database just before: that is no reason to run what lies there. Neither is a workflow
    that the user started in the folder."""
    fake, env = setup(tmp_path)
    root, ran = folder(tmp_path), tmp_path / "ran"
    if own:
        shutil.copy(DECK, root / "first.d12")
        assert _mace(root, env, "submit", "--progress", "opt_sp", "first.d12").returncode == 0
        n = len(sbatch_calls(fake))
    text = f"#!/bin/bash\ntouch '{ran}'\necho Submitted batch job 77\n" if kind == "not a batch file" else \
        also_runs((REPO_ROOT / "mace/submission/submitcrystal23.sh").read_text(), ran)
    (root / "dia.sh").write_text(text)
    _mace(root, env, "submit", "--track", "dia.d12")
    assert not ran.exists() and (own or scripts(fake) in ([], ["dia.sh"]))
    assert not own or len(sbatch_calls(fake)) <= n + 1


def test_a_database_alone_lets_no_script_run_here(tmp_path, monkeypatch):
    from mace.queue import trust
    fake, env = setup(tmp_path)
    root = folder(tmp_path)
    assert _mace(root, env, "submit", "--track", "dia.d12").returncode == 0
    monkeypatch.setenv("MACE_QUEUE_STATE_DIR", env["MACE_QUEUE_STATE_DIR"])
    assert trust.trusted(root / "materials.db") and not trust.may_run(root / "dia.sh", root / "materials.db")


@pytest.mark.parametrize("route", ["plain", "track", "no-track"])
@pytest.mark.parametrize("target", ["dia.d12", "."])
def test_where_nothing_marks_the_folder_the_script_goes_out_and_is_named_once(tmp_path, route, target):
    fake, env = setup(tmp_path)
    root = folder(tmp_path)
    p = _mace(root, env, "submit", *ROUTES[route], target)
    out = p.stdout + p.stderr
    assert p.returncode == 0 and scripts(fake) == ["dia.sh"] and out.count(NAMED + "dia.sh: submitted as it is") == 1, out
    assert out.index(NAMED) < out.index("Submitted successfully" if route != "track" else "Submitted 1/1")
    for r in fake.records():
        fake.remove_record(r["id"])
    again = _mace(root, env, "submit", "--no-track", target)
    assert again.returncode == 0 and NAMED not in again.stdout + again.stderr
    if route == "no-track":         # (the other routes made the user's own database)
        dummy(root / "dia.sh", tmp_path / "ran2")
        assert NAMED in _mace(root, env, "submit", "--no-track", target).stdout
    assert not (tmp_path / "ran").exists()


@pytest.mark.parametrize("marked", ["database", "workflow files"])
@pytest.mark.parametrize("route", ["plain", "track", "no-track"])
@pytest.mark.parametrize("answer", [None, "n", "y"])
def test_the_folders_question_covers_its_job_scripts(tmp_path, marked, route, answer):
    fake, env = setup(tmp_path)
    root = folder(tmp_path, marked)
    before = everything(root)
    rc, out = run(root, env, answer, "submit", *ROUTES[route], "dia.d12")
    assert out.count("Allow it?") == (answer is not None), out
    if answer == "y":
        assert rc == 0 and scripts(fake) == ["dia.sh"], out
        assert NAMED not in out.split("[y/N]")[1], out
        return
    assert rc == 1 and not sbatch_calls(fake) and everything(root) == before, out
    assert REFUSED + "dia.sh" in out and "--overwrite-sh" in out and f"mace queue trust {root}" in out, out
    # a no is kept: nothing is asked again, in this folder or one below it
    if answer:
        below = root / "sub"
        below.mkdir()
        for f in ("dia.d12", "dia.sh"):
            shutil.copy(root / f, below / f)
        for where in (root, below):
            rc, out = run(where, env, "y", "submit", *ROUTES[route], "dia.d12")
            assert rc == 1 and REFUSED in out and "Allow it?" not in out and not sbatch_calls(fake), out
        shutil.rmtree(below)
    # the two ways the sentence names
    if route == "plain":
        assert _mace(root, env, "submit", "--overwrite-sh", "dia.d12").returncode == 0
        assert str(tmp_path / "ran") not in (root / "dia.sh").read_text()
    else:
        assert _mace(root, env, "queue", "trust", str(root)).returncode == 0
        p = _mace(root, env, "submit", *ROUTES[route], "dia.d12")
        assert p.returncode == 0 and NAMED not in p.stdout, p.stdout + p.stderr
    assert scripts(fake) == ["dia.sh"] and not (tmp_path / "ran").exists()


@pytest.mark.parametrize("route", ["array", "exclude"])
def test_the_other_options_do_not_go_round_it(tmp_path, route):
    fake, env = setup(tmp_path)
    root = folder(tmp_path, "database", names=("a", "b"))
    before = everything(root)
    p = _mace(root, env, "submit", *ROUTES[route], ".")
    assert p.returncode == 1 and not sbatch_calls(fake) and everything(root) == before, p.stdout + p.stderr


def test_a_deck_below_the_folder_of_the_command(tmp_path):
    """The project that the folder lies in decides, from wherever the command is given."""
    fake, env = setup(tmp_path)
    top = tmp_path / "top"
    top.mkdir()
    root = shutil.move(folder(tmp_path), top / "came")
    make_db(top / "materials.db")
    for where, what in ((top, "came"), (root, ".")):
        p = _mace(where, env, "submit", "--no-track", what)
        assert p.returncode == 1 and f"mace queue trust {top}" in p.stdout + p.stderr and not sbatch_calls(fake)


@pytest.mark.parametrize("marked", [None, "database"])
@pytest.mark.parametrize("track", [False, True])
def test_the_inputs_of_another_code(tmp_path, marked, track):
    from test_db_build_failed_runs import UPF
    fake, env = setup(tmp_path)
    root = folder(tmp_path, marked)
    (root / "dia.d12").unlink()
    pwi = next(p for p in sorted(PWI.rglob("*.pwi")) if "scf" in p.read_text())
    shutil.copy(pwi, root / "dia.pwi")
    before = everything(root)
    p = _mace(root, env, "submit", *(["--track"] if track else []), "dia.pwi")
    out = p.stdout + p.stderr
    if marked:
        assert p.returncode == 2 and REFUSED in out and everything(root) == before and not sbatch_calls(fake), out
        return
    assert p.returncode == 2 and NAMED in out and "C_std.upf" in out and not sbatch_calls(fake), out
    (root / "pseudo").mkdir()
    (root / "pseudo" / "C_std.upf").write_text(UPF)
    for named in (True, False):         # (the command that stopped above did not use the line up)
        p = _mace(root, env, "submit", "--no-track", "dia.pwi")
        assert p.returncode == 0 and (NAMED in p.stdout + p.stderr) == named, p.stdout + p.stderr
        for r in fake.records():
            fake.remove_record(r["id"])
    assert scripts(fake) == ["dia.sh"] * 2


# ------------------------------------------------------------------ the user's own folders
def test_the_users_own_job_scripts_are_never_named(tmp_path):
    """Written by the user's MACE, in a folder with no database, renamed and copied since: known by their content."""
    user = Account(tmp_path)
    root = user.folder()
    user.mace(root, "submit", "--no-track", "dia.d12")
    user.mace(root, "submit", "--no-track", "dia.d12")
    root = root.rename(tmp_path / "renamed")
    user.mace(root, "submit", "--no-track", "dia.d12")
    copy = Path(shutil.copytree(root, tmp_path / "copy"))
    user.mace(copy, "submit", "--no-track", "--walltime", "2:00:00", "dia.d12")
    user.mace(copy, "submit", "--no-track", "dia.d12")
    # --track puts the database's path in it: still the user's
    user.mace(copy, "submit", "--track", "dia.d12")
    (tmp_path / "other").mkdir()
    for f in ("dia.d12", "dia.sh"):
        shutil.copy(copy / f, tmp_path / "other" / f)
    assert "MACE_DB_PATH=" in (copy / "dia.sh").read_text()
    user.mace(tmp_path / "other", "submit", "--no-track", "dia.d12")
    assert len(sbatch_calls(user.fake)) == 7 and NAMED not in user.said and REFUSED not in user.said, user.said


@pytest.mark.parametrize("moved", ["renamed", "copied", "another machine"])
def test_an_own_folder_that_moved_asks_at_most_once(tmp_path, moved):
    fake, env = setup(tmp_path)
    root = tmp_path / "proj"
    root.mkdir()
    for name in ("a", "b"):
        shutil.copy(DECK, root / f"{name}.d12")
        assert _mace(root, env, "submit", "--track", f"{name}.d12").returncode == 0
    for r in fake.records():
        fake.remove_record(r["id"])
    (root / "a.sh").write_text((root / "a.sh").read_text().replace("#SBATCH -N 1", "#SBATCH -N 2"))      # the user's edit
    there = root.rename(tmp_path / "new") if moved == "renamed" else Path(shutil.copytree(root, tmp_path / "new"))
    if moved == "another machine":
        env = dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "cluster"))
    asked = 0
    for name in ("a", "b", "a"):
        rc, out = terminal(there, env, "y", "submit", "--no-track", f"{name}.d12")
        assert rc == 0, out
        asked += out.count("[y/N]")
        for r in fake.records():
            fake.remove_record(r["id"])
    assert asked == 1 and len(sbatch_calls(fake)) == 5


def test_a_no_is_kept_for_every_new_workflow_of_the_folder(tmp_path):
    fake, env = setup(tmp_path)
    root = folder(tmp_path, "workflow files")
    asked = 0
    for name in ("p", "q"):
        shutil.copy(DECK, root / f"{name}.d12")
        rc, out = terminal(root, env, "n", "submit", "--progress", "opt_sp", f"{name}.d12")
        assert rc == 0, out
        asked += out.count("Allow it?")
    assert asked == 1 and len(sbatch_calls(fake)) == 2 and not (tmp_path / "ran").exists()


def test_a_list_of_scripts_that_others_can_write_counts_for_nothing(tmp_path, monkeypatch):
    from mace.queue import trust
    monkeypatch.setenv("MACE_QUEUE_STATE_DIR", str(tmp_path / "state"))
    root = folder(tmp_path)
    trust.wrote_script(root / "dia.sh")
    assert not trust.unwritten_scripts([root / "dia.sh"])["named"]
    os.chmod(tmp_path / "state" / trust.SCRIPTS, 0o666)
    assert trust.unwritten_scripts([root / "dia.sh"])["named"] == [root / "dia.sh"]


# ------------------------------------------------------------------ MCP
@pytest.mark.parametrize("marked", [None, "database"])
def test_mcps_submit_follows_the_same_split(tmp_path, marked):
    user = Account(tmp_path)
    root = folder(tmp_path, marked)
    before = everything(root)

    def ask(**more):
        return job_submit(root, user.env, paths=[str(root / "dia.d12")], **more)
    said = ask()
    assert (REFUSED if marked else NAMED) + "dia.sh" in said and "overwrite_sh" in said, said
    assert everything(root) == before
    said = ask(confirm=True)
    if not marked:
        assert scripts(user.fake) == ["dia.sh"], said
        return
    assert REFUSED in said and f"mace queue trust {root}" in said and everything(root) == before, said
    assert not sbatch_calls(user.fake)
    ask(confirm=True, overwrite_sh=True)
    assert scripts(user.fake) == ["dia.sh"] and str(tmp_path / "ran") not in (root / "dia.sh").read_text()
    assert rows(root / "materials.db")
