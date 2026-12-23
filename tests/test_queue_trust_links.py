"""Symbolic links in a folder from someone else: a link to one of the user's own databases does not make the folder the
user's, and MACE writes through none (mace/utils/links.py). Harmless marker files only; fake SLURM."""
import os
import shutil

import pytest

from queue_budget_helpers import _mace, everything, rows, sbatch_calls, setup
from test_queue_trust import DECK, dummy, terminal
from test_queue_trust_beside_other_files import plan_of

LINKED = "is a symbolic link; not overwritten"


def mine_and_theirs(tmp, env):
    """The user's own folder with a database on the list, and a folder that came."""
    mine, came = tmp / "mine", tmp / "came"
    for d in (mine, came):
        d.mkdir()
        shutil.copy(DECK, d / "dia.d12")
    assert _mace(mine, env, "submit", "--track", "dia.d12").returncode == 0
    return mine, came


@pytest.mark.parametrize("route", ["", "--track"])
def test_a_link_to_an_own_database_does_not_make_the_folder_ones_own(tmp_path, route):
    fake, env = setup(tmp_path)
    mine, came = mine_and_theirs(tmp_path, env)
    (came / "materials.db").symlink_to(mine / "materials.db")
    dummy(came / "dia.sh", tmp_path / "ran")
    n, before = len(sbatch_calls(fake)), rows(mine / "materials.db")
    p = _mace(came, env, "submit", *route.split(), "dia.d12")
    assert p.returncode == 1 and f"mace queue trust {came}" in p.stdout + p.stderr, p.stdout + p.stderr
    (came / "dia.sh").unlink()
    p = _mace(came, env, "submit", *route.split(), "dia.d12")
    assert LINKED in p.stdout + p.stderr and rows(mine / "materials.db") == before      # nothing recorded through it
    assert p.returncode == (1 if route else 0) and len(sbatch_calls(fake)) == n + (not route)
    # allowed: the user's own way to keep one database for several folders
    assert _mace(came, env, "queue", "trust").returncode == 0
    p = _mace(came, env, "submit", *route.split(), "dia.d12")
    assert p.returncode == 0 and LINKED not in p.stdout + p.stderr and len(rows(mine / "materials.db")) == len(before) + 1


def test_a_plan_beside_a_link_to_an_own_database(tmp_path):
    fake, env = setup(tmp_path)
    mine, came = mine_and_theirs(tmp_path, env)
    file, launch = plan_of(came, dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "theirs")))
    (came / "materials.db").symlink_to(mine / "materials.db")
    n, before = len(sbatch_calls(fake)), everything(came)
    for args in (["workflow", "--execute", str(file)], launch):
        p = _mace(came, env, *args)
        assert p.returncode == 1 and f"mace queue trust {came}" in p.stdout + p.stderr, p.stdout + p.stderr
    assert len(sbatch_calls(fake)) == n and everything(came) == before


@pytest.mark.parametrize("there", [True, False])
@pytest.mark.parametrize("route", ["", "--track", "--array"])
def test_no_job_script_is_written_through_a_link(tmp_path, route, there):
    fake, env = setup(tmp_path)
    root, other = tmp_path / "came", tmp_path / "other"
    root.mkdir()
    shutil.copy(DECK, root / "dia.d12")
    if there:
        other.write_text("mine\n")
    (root / "dia.sh").symlink_to(other)
    p = _mace(root, env, "submit", *route.split(), "--overwrite-sh", "." if route == "--array" else "dia.d12")
    assert p.returncode == 1 and f"dia.sh {LINKED}" in p.stdout + p.stderr and not sbatch_calls(fake), p.stdout + p.stderr
    assert (other.read_text() == "mine\n") if there else not other.exists()


def test_no_template_is_written_through_a_link(tmp_path):
    fake, env = setup(tmp_path)
    root, other = tmp_path / "came", tmp_path / "other"
    (root / "workflow_scripts").mkdir(parents=True)
    shutil.copy(DECK, root / "dia.d12")
    other.write_text("mine\n")
    (root / "workflow_scripts" / "submitcrystal23_opt_1.sh").symlink_to(other)
    p = _mace(root, env, "submit", "--progress", "opt_sp", "dia.d12")
    assert p.returncode == 1 and LINKED in p.stdout + p.stderr and "Traceback" not in p.stderr, p.stdout + p.stderr
    assert other.read_text() == "mine\n" and not sbatch_calls(fake)


def test_a_launch_writes_no_template_through_a_link(tmp_path):
    fake, env = setup(tmp_path)
    root, other = tmp_path / "came", tmp_path / "other"
    root.mkdir()
    file, _ = plan_of(root, env)
    other.write_text("mine\n")
    made = list((root / "workflow_scripts").glob("*.sh"))
    for template in made:
        template.unlink()
        template.symlink_to(other)
    p = _mace(root, env, "workflow", "--execute", str(file))
    assert made and p.returncode == 1 and LINKED in p.stderr and "Traceback" not in p.stderr, p.stdout + p.stderr
    assert other.read_text() == "mine\n" and not sbatch_calls(fake)


@pytest.mark.parametrize("name", ["workflow_scripts", "workflow_configs", "workflow_outputs"])
@pytest.mark.parametrize("database", [False, True])
def test_a_linked_workflow_folder_is_used_after_a_yes(tmp_path, name, database):
    """A user's own workflow_outputs on another disk asks once; one that came with a folder is not written to."""
    fake, env = setup(tmp_path)
    root, other = tmp_path / "came", tmp_path / "other"
    root.mkdir()
    other.mkdir()
    shutil.copy(DECK, root / "dia.d12")
    (root / name).symlink_to(other)
    if database:            # one MACE makes there does not answer for the link
        assert _mace(root, env, "submit", "--track", "dia.d12").returncode == 0
    n = len(sbatch_calls(fake))
    p = _mace(root, env, "submit", "--progress", "opt_sp", "dia.d12")
    assert p.returncode == 1 and f"{name} {LINKED}" in p.stdout + p.stderr and "Traceback" not in p.stderr, p.stdout + p.stderr
    assert not list(other.iterdir()) and len(sbatch_calls(fake)) == n
    rc, out = terminal(root, env, "y", "submit", "--progress", "opt_sp", "dia.d12")
    assert rc == 0 and out.count("[y/N]") == 1 and len(sbatch_calls(fake)) == n + 1, out


@pytest.mark.parametrize("name", ["dia.out", "dia.f9", "dia.PHONDOS.DAT", ".dia.scratch"])
def test_a_job_is_not_sent_to_write_through_a_link(tmp_path, name):
    fake, env = setup(tmp_path)
    root, other = tmp_path / "came", tmp_path / "other"
    root.mkdir()
    shutil.copy(DECK, root / "dia.d12")
    other.write_text("mine\n")
    (root / name).symlink_to(other)
    for route in ([], ["--track"]):
        before = everything(root)
        p = _mace(root, env, "submit", *route, "dia.d12")
        assert p.returncode == 1 and f"{name} {LINKED}" in p.stdout + p.stderr and everything(root) == before
    assert not sbatch_calls(fake)


@pytest.mark.parametrize("name", ["dia.out", ".mace_local"])
def test_mace_run_writes_through_no_link(tmp_path, name):
    fake, env = setup(tmp_path)
    root, other = tmp_path / "came", tmp_path / "other"
    root.mkdir()
    shutil.copy(DECK, root / "dia.d12")
    other.mkdir() if name == ".mace_local" else other.write_text("mine\n")
    (root / name).symlink_to(other)
    crystal = tmp_path / "crystal" / "bin" / "Pcrystal"
    crystal.parent.mkdir(parents=True)
    crystal.write_text("#!/bin/sh\n")
    crystal.chmod(0o755)
    shutil.copy(crystal, crystal.with_name("mpirun"))
    before = everything(root, tmp_path / "other")
    env.update(EBROOTCRYSTAL=str(tmp_path / "crystal"), PATH=f"{crystal.parent}{os.pathsep}{env['PATH']}")
    p = _mace(root, env, "run", "dia.d12")
    assert p.returncode != 0 and f"{name} {LINKED}" in p.stdout + p.stderr, p.stdout + p.stderr
    assert everything(root, tmp_path / "other") == before


def test_a_later_step_writes_its_job_script_and_templates_through_no_link(tmp_path):
    from mace.submission.generator_run import run_script_generator
    from mace.utils.links import LinkInTheWay
    from mace.workflow.context import keep_workflow_scripts
    other, gen = tmp_path / "other", tmp_path / "gen.sh"
    other.write_text("mine\n")
    gen.write_text("echo new > $1.sh\n")
    (tmp_path / "dia.sh").symlink_to(other)
    with pytest.raises(LinkInTheWay):
        run_script_generator(gen, "dia", tmp_path)
    for d in (tmp_path / "workflow_scripts", tmp_path / ".mace_context_w1" / "workflow_scripts"):
        d.mkdir(parents=True)
    (tmp_path / "workflow_scripts" / "a.sh").write_text("new\n")
    (tmp_path / ".mace_context_w1" / "workflow_scripts" / "a.sh").symlink_to(other)
    with pytest.raises(LinkInTheWay):
        keep_workflow_scripts(tmp_path, "w1", ["a.sh"])
    assert other.read_text() == "mine\n"


def test_a_properties_deck_keeps_its_linked_wavefunction(tmp_path):
    from mace.queue import trust
    (tmp_path / "x.d3").write_text("END\n")
    (tmp_path / "sp.f9").write_text("w")
    (tmp_path / "x.f9").symlink_to(tmp_path / "sp.f9")
    assert trust.linked_outputs([tmp_path / "x.d3"]) is None


def test_the_gui_shows_file_names_quoted_in_a_command():
    from pathlib import Path

    from mace.gui import decks
    line = decks.command_line("opt2d12", "o.json", Path("a b;c.out"))
    assert "--out-file 'a b;c.out'" in line
