"""PX-ACCT stage 2: no preview or dry run writes the site record (brief section 8.2: "Who never writes: ... every
preview").

``site_detected.json`` (the code versions and the ``accounts`` entry ``"<ClusterName>/<login>"``) is written by
``mace site check`` and by a submit route. A preview's children and a dry run read it and never write it:
``versions.READ_ONLY_ENV`` set in their environment (the GUI's ``preview_env``, which the Submit dialog's preview
and the workflow builder's share; ``mace submit --nosubmit``) makes the record's two writers store nothing. Each
route below starts from the same stale entry (``open_q`` only, detected 2026-01-01) on a fake SLURM login node
where the user has three accounts, and the record's bytes after it are compared with the bytes before. A real
submit (the CLI's, the GUI's Submit run after its preview, MCP's ``job_submit`` with ``confirm``) still refreshes
the entry (the guard)."""
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "gui"))

from test_array_default_path_golden import SP_D12  # noqa: E402
from test_px_acct_ask import _cluster, _decks  # noqa: E402
from test_site_generic_cluster import OTHER_HOST  # noqa: E402
from test_site_jobscript import _mace  # noqa: E402

from mace.codes import versions  # noqa: E402
from mace.submission import site  # noqa: E402

pytestmark = pytest.mark.account_detect

STALE = {"accounts": ["open_q"], "default": "open_q", "readable": True, "detected_at": "2026-01-01T00:00:00+00:00",
         "command": "sacctmgr", "slurm": None}
KEY = "testcluster/tester"
SHAPE = json.loads((Path(__file__).resolve().parent / "data" / "slurm" / "assoc_open_one_buyin.json").read_text())


@pytest.fixture(autouse=True)
def _fresh():
    for memo in (site._MEMO, site._SLURM_MEMO, site._SAID):
        memo.clear()
    yield
    for memo in (site._MEMO, site._SLURM_MEMO, site._SAID):
        memo.clear()


def _seed(xdg):
    p = Path(xdg) / "mace" / versions.RECORD
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"schema": "mace.site_detected/1", "accounts": {KEY: STALE}}, indent=1) + "\n")
    return p


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _entry(p):
    return json.loads(p.read_text())["accounts"][KEY]


# ---------------------------------------------------------------- the CLI's dry routes
def _cli(tmp, *args, stdin=""):
    env, _ = _cluster(tmp)
    rec = _seed(tmp / "xdg")
    d = _decks(tmp)
    before = _sha(rec)
    p = _mace(d, env, *args, stdin=stdin)
    return before, rec, p


SPEC = {"version": 1, "inputs": {"type": "d12", "files": ["m.d12"]}, "sequence": ["SP"]}


def _route_nosubmit(tmp):
    return _cli(tmp, "submit", "--nosubmit", "m.d12")


def _route_nosubmit_i(tmp):
    return _cli(tmp, "submit", "-i", "--nosubmit", "m.d12", stdin="n\n")


def _route_spec_json(tmp):
    (tmp / "decks").mkdir(parents=True, exist_ok=True)
    (tmp / "decks" / "spec.json").write_text(json.dumps(SPEC))
    return _cli(tmp, "workflow", "--spec", "spec.json", "--json")


def _route_preflight(tmp):
    return _cli(tmp, "preflight", "--static-only", "m.d12")


def _route_site(tmp):
    return _cli(tmp, "site")


def _route_planner_review(tmp):
    """The planner's resource screen (setup_slurm_script: the defaults, the Account words), declined."""
    env, _ = _cluster(tmp)
    rec = _seed(tmp / "xdg")
    before = _sha(rec)
    code = ("import builtins, os, sys\n"
            "builtins.input = lambda p='': 'n'\n"
            "from mace.workflow import planner_resources as pr\n"
            "ed = object.__new__(pr.PlannerResourcesMixin)\n"
            "ed.node_manager = None\n"
            "res = ed.setup_slurm_script('submitcrystal23.sh', 'SP', 1)\n"
            "print('RES', res.get('account'))\n")
    import subprocess
    from conftest import REPO_ROOT
    env["PYTHONPATH"] = str(REPO_ROOT)
    p = subprocess.run([sys.executable, "-c", code], cwd=tmp, env=env, capture_output=True, text=True, timeout=300)
    return before, rec, p


CLI_ROUTES = {"submit --nosubmit": _route_nosubmit, "submit -i --nosubmit": _route_nosubmit_i,
              "workflow --spec --json": _route_spec_json, "preflight": _route_preflight, "site": _route_site,
              "planner review": _route_planner_review}


@pytest.mark.parametrize("route", sorted(CLI_ROUTES))
def test_a_dry_cli_route_leaves_the_record_as_it_is(tmp_path, route):
    before, rec, p = CLI_ROUTES[route](tmp_path)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert _sha(rec) == before, (route, _entry(rec))


# ---------------------------------------------------------------- the GUI's previews and MCP's (the guard that held)
def _served(tmp):
    import submit_util as SU
    state = {"assoc": SHAPE["assoc"], "default_account": SHAPE["default_account"], "cluster_name": "testcluster",
             "sacct": {}}
    srv = SU.Served(tmp, state, MACE_HOSTNAME=OTHER_HOST, MACE_VERSION_PROBE="0", MACE_SITE_GROUP_CONFIG="none",
                    USER="tester", LOGNAME="tester")
    return srv


def test_the_gui_submit_preview_leaves_the_record_and_its_run_refreshes_it(tmp_path):
    rec = _seed(tmp_path / "xdg")
    srv = _served(tmp_path)
    try:
        srv.decks("d", ["mat"])
        before = _sha(rec)
        st, prev = srv.preview(["d/mat.d12"])
        assert st == 200 and prev.get("code") == 0, prev
        assert _sha(rec) == before, _entry(rec)
        # the guard: the Submit run after it is a submit route and refreshes the stale entry
        st, res = srv.run(prev["preview_id"])
        assert st == 200 and res.get("code") == 0, res
        assert _entry(rec)["accounts"] == ["lab_q", "open_q", "site_q"]
        assert _entry(rec)["detected_at"] > STALE["detected_at"]
    finally:
        srv.stop()


@pytest.mark.parametrize("kind", ["cif", "d12"])
def test_the_workflow_builders_preview_leaves_the_record(tmp_path, kind):
    """Both launches of the builder's preview: a CIF plan's own run command, and ``mace submit --progress-plan``
    for decks."""
    pytest.importorskip("ase", reason="the workflow builder reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the workflow builder reads CIF files with spglib")
    from test_fix_p2b_submit import DIAMOND_CIF, _wf_draft
    rec = _seed(tmp_path / "xdg")
    srv = _served(tmp_path)
    try:
        (srv.root / "wf").mkdir()
        draft = _wf_draft()
        if kind == "cif":
            (srv.root / "wf" / "diamond.cif").write_bytes(Path(DIAMOND_CIF).read_bytes())
        else:
            (srv.root / "wf" / "mat.d12").write_text(SP_D12)
            draft["inputs"] = {"type": "d12", "files": ["wf/mat.d12"]}
            draft["sequence"] = ["SP"]
        gen = srv.req("api/info")[2]["root_gen"]
        before = _sha(rec)
        st, prev = srv.task_result(srv.req("api/workflow/preview", {"root_gen": gen, "draft": draft,
                                                                    "wait": 60}), timeout=600)
        assert st == 200 and prev.get("code") == 0, prev.get("cli_log") or prev
        assert _sha(rec) == before, _entry(rec)
    finally:
        srv.stop()


def test_mcp_previews_leave_the_record_and_its_confirmed_submit_refreshes_it(tmp_path):
    from test_px_acct_plans import _mcp
    env, fake = _cluster(tmp_path, MACE_GUI_TEST_HOOKS="1")
    rec = _seed(tmp_path / "xdg")
    before = _sha(rec)
    c = _mcp(tmp_path, env)
    try:
        r = c.call("job_submit", {"paths": ["mat.d12"]})
        assert r["structuredContent"].get("confirmation_required") is True, r
        assert _sha(rec) == before and not fake.calls("sbatch")
        c.call("job_submit", {"paths": ["mat.d12"], "confirm": True})
    finally:
        assert c.close() == 0
    assert _entry(rec)["accounts"] == ["lab_q", "open_q", "site_q"] and fake.calls("sbatch")


def test_a_real_cli_submit_refreshes_the_record(tmp_path):
    """The guard of the CLI: mace submit (the fake sbatch queues the job) is a submit route."""
    env, fake = _cluster(tmp_path)
    rec = _seed(tmp_path / "xdg")
    d = _decks(tmp_path)
    p = _mace(d, env, "submit", "m.d12")
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert fake.calls("sbatch")
    assert _entry(rec)["accounts"] == ["lab_q", "open_q", "site_q"]


def test_the_flag_makes_both_writers_store_nothing(tmp_path):
    env = {"MACE_SITE_CONFIG": str(tmp_path / "site.toml"), versions.READ_ONLY_ENV: "1"}
    assert versions.store_section("accounts", KEY, {"accounts": ["lab_q"]}, env)[0] is None
    assert versions.store({}, env)[0] is None
    assert not (tmp_path / versions.RECORD).exists()


def test_the_flag_set_by_hand_submits_and_leaves_the_record(tmp_path):
    """A user who sets the variable gets the read-only record and nothing else changes: the job is submitted, the
    stale entry stays, no error."""
    env, fake = _cluster(tmp_path, MACE_SITE_RECORD_READ_ONLY="1")
    rec = _seed(tmp_path / "xdg")
    before = _sha(rec)
    d = _decks(tmp_path)
    p = _mace(d, env, "submit", "m.d12")
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert fake.calls("sbatch") and "Traceback" not in p.stdout + p.stderr
    assert _sha(rec) == before


def test_mace_cli_names_the_same_variable():
    from conftest import REPO_ROOT
    assert f'_RECORD_READ_ONLY = "{versions.READ_ONLY_ENV}"' in (REPO_ROOT / "mace_cli").read_text()


def test_an_in_process_nosubmit_restores_the_variable(tmp_path, monkeypatch):
    """mace_cli's main() scopes the dry run's flag to its call: after an in-process ``mace submit --nosubmit`` the
    variable is as it was (unset here), and the record is unchanged."""
    import importlib.machinery
    import importlib.util
    from conftest import REPO_ROOT
    env, _ = _cluster(tmp_path)
    rec = _seed(tmp_path / "xdg")
    before = _sha(rec)
    d = _decks(tmp_path)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv(versions.READ_ONLY_ENV, raising=False)
    monkeypatch.setenv("MACE_HOME", str(REPO_ROOT))           # mace_cli sets it on import: restored after
    monkeypatch.chdir(d)
    monkeypatch.setattr(sys, "argv", ["mace", "--no-banner", "submit", "--nosubmit", "m.d12"])
    loader = importlib.machinery.SourceFileLoader("mace_cli_readonly_mod", str(REPO_ROOT / "mace_cli"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    try:
        mod.main()
    except SystemExit as exc:
        assert not exc.code, exc.code
    assert versions.READ_ONLY_ENV not in os.environ
    assert (d / "m.sh").is_file() and _sha(rec) == before
