"""A folder inside a project: someone else's project decides about the job scripts that came in its subfolders too, from
wherever the command is given; one of the user's own does not vouch for them. Fake SLURM; the scripts are harmless
dummies that write a file."""
import shutil

import pytest

from array_helpers import job_submit
from conftest import REPO_ROOT
from queue_budget_helpers import _mace, make_db, make_held, sbatch_calls, setup
from test_queue_trust import DECK
from test_queue_trust_beside_other_files import also_runs

GENERATOR = (REPO_ROOT / "mace/submission/submitcrystal23.sh").read_text()
KINDS = ["nothing", "own", "foreign database", "foreign workflow files"]


def project(root, kind, env, ran):
    """The input's folder, two below the project's: a job script that came lies beside the input."""
    sub = root / "calc" / "dia"
    sub.mkdir(parents=True)
    if kind == "own":
        shutil.copy(DECK, root / "first.d12")
        assert _mace(root, env, "submit", "--track", "first.d12").returncode == 0
    elif kind == "foreign database":
        make_held(make_db(root / "materials.db"), root, "held")
    elif kind == "foreign workflow files":
        (root / "workflow_configs").mkdir()
        (root / "workflow_configs" / "plan.json").write_text("{}")
    shutil.copy(DECK, sub / "dia.d12")
    (sub / "dia.sh").write_text(also_runs(GENERATOR, ran))
    return sub


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("route", [["submit", "dia.d12"], ["submit", "."], ["submit", "--track", "dia.d12"],
                                   ["submit", "--array", "."], "from the project", "MCP"], ids=" ".join)
def test_the_project_above_decides(tmp_path, route, kind):
    fake, env = setup(tmp_path)
    root, ran = tmp_path / "proj", tmp_path / "ran"
    sub = project(root, kind, env, ran)
    n, foreign = len(sbatch_calls(fake)), kind.startswith("foreign")
    if route == "MCP":
        out = job_submit(sub, env, paths=[str(sub / "dia.d12")], confirm=True)
    else:
        p = _mace(root, env, "submit", "calc/dia") if route == "from the project" else _mace(sub, env, *route)
        out = p.stdout + p.stderr
        assert (p.returncode != 0) == foreign, out
    assert not ran.exists() and len(sbatch_calls(fake)) == n + (not foreign), out
    if foreign:
        assert f"mace queue trust {root}" in out and sorted(p.name for p in sub.iterdir()) == ["dia.d12", "dia.sh"], out
        assert _mace(root, env, "queue", "trust").returncode == 0
        p = _mace(sub, env, "submit", "dia.d12")
        assert p.returncode == 0 and len(sbatch_calls(fake)) == n + 1, p.stdout + p.stderr
    else:
        assert ("Your MACE did not write dia.sh" in out) != (kind == "own" and route == "from the project"), out


@pytest.mark.parametrize("kind", KINDS)
def test_nor_from_the_gui(tmp_path, monkeypatch, kind):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests" / "gui"))
    import submit_util as SU
    s = SU.Served(tmp_path / "gui")
    try:
        env = dict(s.env, XDG_CONFIG_HOME=str(tmp_path / "gui" / "xdg"))
        ran, foreign = tmp_path / "ran", kind.startswith("foreign")
        project(s.root / "proj", kind, env, ran)
        n = len(s.calls("sbatch"))
        st, prev = s.preview(["proj/calc/dia/dia.d12"], options={"managed": True})
        assert st == 200 and (prev["scripts_came"], prev["scripts_refused"]) == ((0, 1) if foreign else (1, 0)), prev
        st, answer = s.run(prev["preview_id"])
        assert (st == 409) == foreign and len(s.calls("sbatch")) == n + (not foreign) and not ran.exists(), answer
    finally:
        s.stop()


@pytest.mark.parametrize("answer", ["y", "n"])
def test_asked_once_for_the_whole_project(tmp_path, monkeypatch, answer):
    from mace.queue import trust
    _, env = setup(tmp_path)
    monkeypatch.setattr(trust, "ask_first", lambda: True)
    sub = project(tmp_path / "proj", "foreign database", env, tmp_path / "ran")
    asked = []
    for script in (sub / "dia.sh", shutil.copy(sub / "dia.sh", tmp_path / "proj" / "calc" / "other.sh")):
        why = trust.scripts_problem([script], sub, out=lambda *_: None, ask=lambda q: asked.append(q) or answer, env=env)
        assert (why is None) == (answer == "y"), why
    assert len(asked) == 1


@pytest.mark.parametrize("where", ["home", "everyone can write"])
def test_a_database_that_marks_no_project(tmp_path, monkeypatch, where):
    """The home folder, or a scratch root where anyone can put a database, is no project of the folders below it."""
    from mace.queue import trust
    _, env = setup(tmp_path)
    root = tmp_path / "proj"
    sub = project(root, "foreign database", env, tmp_path / "ran")
    assert trust.standing(sub, env=env) == ("unknown", root.resolve())
    if where == "home":
        monkeypatch.setenv("HOME", str(root))
    else:
        root.chmod(0o1777)
    assert trust.standing(sub, env=env) == ("unmarked", sub.resolve())


@pytest.mark.parametrize("no", [False, True])
def test_ones_own_folder_in_the_project_of_someone_else_is_allowed_alone(tmp_path, no):
    from mace.queue import trust
    fake, env = setup(tmp_path)
    root = tmp_path / "proj"
    sub = project(root, "foreign database", env, tmp_path / "ran")
    if no:
        trust._refuse(root / "materials.db", env)
    p = _mace(sub, env, "queue", "trust", ".")
    assert p.returncode == 0, p.stdout + p.stderr
    p = _mace(sub, env, "submit", "dia.d12")
    assert p.returncode == 0 and len(sbatch_calls(fake)) == 1, p.stdout + p.stderr
    p = _mace(root, env, "queue", "drain")          # the project's own jobs stay where they are
    assert len(sbatch_calls(fake)) == 1 and not (tmp_path / "ran").exists(), p.stdout + p.stderr


def test_the_nearest_project_decides(tmp_path):
    """A project of the user's own inside someone else's."""
    fake, env = setup(tmp_path)
    root = tmp_path / "proj"
    make_held(make_db(root / "materials.db"), root, "held")
    sub = project(root / "mine", "own", env, tmp_path / "ran")
    n = len(sbatch_calls(fake))
    p = _mace(sub, env, "submit", "dia.d12")
    assert p.returncode == 0 and "Your MACE did not write dia.sh" in p.stdout, p.stdout + p.stderr
    assert len(sbatch_calls(fake)) == n + 1
