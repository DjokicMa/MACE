"""PX-ACCT stage 2: the plan's account states, the templates' marker, the partition's place and MCP's submit as a
record writer (brief sections 8.4, 8.5, 8.6): an MCP preview is read-only, MCP's job_submit is a submit route.

A 1.2.0 plan stores ``account`` and ``account_source`` ("set": a name the user set or chose; "none": no line). A
plan without ``account_source`` (1.1.4-1.1.6) is legacy: no ``account`` key resolves at run time, None is no line,
a name is written on SLURM when it is one of the user's accounts or that cannot be told, dropped with a note when
it is not, never on PBS (names MACE resolves or is given by a setting; never a line already in a job script). The
four templates carry one comment line where the account line goes; a copy MACE 1.1.4-1.1.6 made keeps its old line:
the executor's replay of a plan replaces it (``site.set_account_line``), while a copy the workflow's callback uses as
it is, like a hand-written job script, keeps it as written, as 1.1.6 did (tests/test_px_acct_own_line.py). Names are
the placeholders of tests/data/slurm/.
"""
import json
import tarfile
from pathlib import Path

import pytest

from _private_tokens import ACCOUNT_ONLY, contains_private
from fake_slurm import FakeSlurm
from test_array_default_path_golden import SP_D12
from test_site_generic_cluster import OTHER_HOST
from test_site_jobscript import _deck, _env, _mace

from mace.submission import site

REPO = Path(__file__).resolve().parent.parent
TEMPLATES = [REPO / "mace" / "submission" / n for n in
             ("submitcrystal23.sh", "submit_prop.sh", "submitqe.sh", "submitlammps.sh")]
W116 = REPO / "tests" / "data" / "workflow_116" / "fixtures.tar.xz"


@pytest.fixture(autouse=True)
def _fresh():
    for memo in (site._MEMO, site._SLURM_MEMO, site._SAID):
        memo.clear()
    yield
    for memo in (site._MEMO, site._SLURM_MEMO, site._SAID):
        memo.clear()


def _cluster(tmp, assoc=("lab_q", "open_q"), default="lab_q", toml=None, host=OTHER_HOST, **extra):
    state = {"assoc": list(assoc), "cluster_name": "testcluster"}
    if default:
        state["default_account"] = default
    fake = FakeSlurm(tmp / "fs", state)
    env = _env(tmp, PATH=fake.env["PATH"], FAKE_SLURM_STATE=fake.env["FAKE_SLURM_STATE"],
               FAKE_SLURM_LOG=fake.env["FAKE_SLURM_LOG"], MACE_HOSTNAME=host, **extra)
    env.pop("MACE_ACCOUNT_DETECT", None)
    if toml is not None:
        d = tmp / "xdg" / "mace"
        d.mkdir(parents=True, exist_ok=True)
        (d / "site.toml").write_text(toml)
    return env, fake


# ---------------------------------------------------------------- 8.4 the plan's states
@pytest.mark.parametrize("res,want", [({"account": "lab_q", "account_source": "set"}, "lab_q"),
                                      ({"account": None, "account_source": "none"}, None),
                                      ({"account": None}, None)])
def test_plan_states_that_need_no_lookup(tmp_path, res, want):
    env, fake = _cluster(tmp_path)
    assert site.plan_account(res, env) == want
    assert not fake.calls("sacctmgr")


@pytest.mark.account_detect
@pytest.mark.parametrize("assoc,want,noted", [(("lab_q", "open_q"), "lab_q", False),      # a member
                                              (("open_q", "site_q"), None, True),         # not a member
                                              ((), "lab_q", False)])                      # cannot be told
def test_a_legacy_plans_name_on_slurm(tmp_path, assoc, want, noted):
    env, _ = _cluster(tmp_path, assoc=assoc, default=assoc[0] if assoc else None)
    said = []
    assert site.plan_account({"account": "lab_q"}, env, out=said.append) == want
    assert bool([t for t in said if "lab_q, which is not one of your accounts" in t]) == noted, said


def test_a_legacy_plans_name_is_never_written_on_pbs(tmp_path):
    from fake_pbs import FakePbs
    from test_scheduler_pbs import _env as pbs_env
    fake = FakePbs(tmp_path / "pbs")
    env = pbs_env(tmp_path, fake, '[scheduler]\nbackend = "pbs"\n')
    said = []
    assert site.plan_account({"account": "lab_q"}, env, out=said.append) is None
    assert said and "PBS job scripts carry no account line" in said[0]


@pytest.mark.parametrize("extra,want", [({}, None), ({"MACE_SLURM_ACCOUNT": "lab_q_long"}, "lab_q_long")])
def test_a_legacy_plan_without_an_account_resolves_now(tmp_path, extra, want):
    env, _ = _cluster(tmp_path, **extra)
    assert site.plan_account({"ntasks": 4}, env) == want


@pytest.mark.parametrize("toml,want", [('[slurm]\naccount = "lab_q"\n', ("lab_q", "set")),
                                       ('[slurm]\naccount = ""\n', (None, "none")), ("", (None, "none"))])
def test_plan_resources_stores_the_source(tmp_path, toml, want):
    env, _ = _cluster(tmp_path, toml=toml)
    got = site.plan_resources(env)
    assert (got["account"], got["account_source"]) == want


def test_a_116_plan_and_its_copy(tmp_path):
    """tests/data/workflow_116 (recorded by 1.1.6): its plans store account None and no account_source; the copied
    generator has no account line. The plan stays "no line"; a copy's old account line is replaced or dropped."""
    with tarfile.open(W116) as tf:
        tf.extractall(tmp_path / "w116", filter="data")
    plan = next((tmp_path / "w116" / "basic_opt-cif-launched" / "workflow_configs").glob("workflow_plan_*.json"))
    res = json.loads(plan.read_text())["step_configurations"]["OPT_1"]["slurm_config"]["resources"]
    assert res["account"] is None and "account_source" not in res
    env, _ = _cluster(tmp_path)
    assert site.plan_account(res, env) is None
    old = ["echo '#SBATCH --ntasks=32' >> $1.sh", "echo '#SBATCH -A lab_q # or general' >> $1.sh ",
           "echo '#SBATCH -N 1' >> $1.sh"]
    lines = list(old)
    assert site.set_account_line(lines, "lab_q_long") == "account lab_q_long"
    assert lines[1] == "echo '#SBATCH -A lab_q_long' >> $1.sh "
    assert site.set_account_line(lines, "lab_q_long") is None                  # idempotent
    assert site.set_account_line(lines, None) == "no account (the SLURM default account)"
    assert lines == [old[0], old[2]]


# ---------------------------------------------------------------- 8.5 the marker
@pytest.mark.parametrize("template", TEMPLATES, ids=lambda p: p.name)
def test_the_templates_carry_the_marker_and_no_account(template):
    text = template.read_text()
    assert text.count(site.ACCOUNT_MARKER + "\n") == 1
    assert "#SBATCH -A" not in text.replace(site.ACCOUNT_MARKER, "")
    assert not contains_private(text, ACCOUNT_ONLY)


def test_the_marker_takes_the_set_account_and_stays_idempotent(tmp_path):
    env, _ = _cluster(tmp_path, toml='[slurm]\naccount = "lab_q"\n')
    s = site.load(env)
    site.resolve(s, env, out=lambda t: None)
    text = site.TEMPLATES["scf"].read_text()
    once = site.customize_generator_text(text, "scf", s, None)[0]
    lines = once.split("\n")
    at = lines.index(site.ACCOUNT_MARKER)
    assert lines[at + 1] == "echo '#SBATCH -A lab_q' >> $1.sh"
    assert site.customize_generator_text(once, "scf", s, None)[0] == once


# ---------------------------------------------------------------- PARTITION-ANCHOR
DIRECTIVES = '[slurm]\npartition = "short"\nqos = "normal"\nconstraint = "epyc"\nextra = ["--exclusive"]\n'
WANT = ["#SBATCH -p short", "#SBATCH --qos=normal", "#SBATCH --constraint=epyc", "#SBATCH --exclusive"]


def _sbatch(text):
    return [l.split("'")[1] for l in text.splitlines() if l.startswith("echo '#SBATCH")]


@pytest.mark.parametrize("copy", ["marker", "neither"])
def test_a_workflow_copy_without_an_account_line_keeps_its_partition(copy):
    """A plan with no account: the copy has the marker (1.2.0) or neither the marker nor an -A line (what 1.1.6
    wrote for a plan with account None: tests/data/workflow_116). The plan's partition, qos, constraint and extra
    reach the script, after the marker or after --ntasks."""
    text = site.TEMPLATES["scf"].read_text()
    if copy == "neither":
        text = "\n".join(l for l in text.split("\n") if l != site.ACCOUNT_MARKER)
    res = {"partition": "short", "slurm_qos": "normal", "slurm_constraint": "epyc", "slurm_extra": ["--exclusive"]}
    got = _sbatch(site.customize_workflow_text(text, res))
    for w in WANT:
        assert w in got, (w, got)
    assert not [l for l in got if l.startswith("#SBATCH -A")]


def test_no_account_line_set_with_a_partition_keeps_the_partition(tmp_path):
    """Stage 1's account = "" (no line) with a partition and the other directives, through mace submit."""
    env, _ = _cluster(tmp_path, toml='[slurm]\naccount = ""\n' + DIRECTIVES.split("\n", 1)[1])
    d = tmp_path / "decks"
    _deck(d, "m.d12", SP_D12)
    p = _mace(d, env, "submit", "--nosubmit", "m.d12")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    got = [l for l in (d / "m.sh").read_text().splitlines() if l.startswith("#SBATCH")]
    for w in WANT:
        assert w in got, (w, got)
    assert not [l for l in got if l.startswith("#SBATCH -A")]


# ---------------------------------------------------------------- S22-MCP-REC
def _mcp(tmp_path, env):
    from test_mcp_server import Client
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    (root / "mat.d12").write_text(SP_D12)
    c = Client(root, "--transport", "builtin", env=env)
    c.initialize()
    return c


def _stale_record(tmp_path):
    p = tmp_path / "xdg" / "mace" / "site_detected.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"schema": "mace.site_detected/1", "accounts": {"testcluster/tester": {
        "accounts": ["open_q"], "default": "open_q", "readable": True, "detected_at": "2026-01-01T00:00:00+00:00",
        "command": "sacctmgr", "slurm": None}}}, indent=1) + "\n")
    return p


@pytest.mark.account_detect
def test_an_mcp_preview_leaves_the_record_as_it_is(tmp_path):
    env, _ = _cluster(tmp_path, MACE_GUI_TEST_HOOKS="1")
    rec = _stale_record(tmp_path)
    before = rec.read_bytes()
    c = _mcp(tmp_path, env)
    try:
        r = c.call("job_submit", {"paths": ["mat.d12"]})               # no confirm: the preview
        assert r["structuredContent"].get("confirmation_required") is True, r
    finally:
        assert c.close() == 0
    assert rec.read_bytes() == before


@pytest.mark.account_detect
def test_mcp_job_submit_refreshes_a_stale_entry(tmp_path):
    """A fake login node (SLURM tools, no job environment): MCP's submit is a submit route (S22-MCP-REC)."""
    env, fake = _cluster(tmp_path, MACE_GUI_TEST_HOOKS="1")
    _stale_record(tmp_path)
    c = _mcp(tmp_path, env)
    try:
        c.call("job_submit", {"paths": ["mat.d12"], "confirm": True})
    finally:
        assert c.close() == 0
    entry = json.loads((tmp_path / "xdg" / "mace" / "site_detected.json").read_text())["accounts"]["testcluster/tester"]
    assert entry["accounts"] == ["lab_q", "open_q"] and entry["detected_at"] > "2026-01-01T00:00:00+00:00"
    assert fake.calls("sbatch")
