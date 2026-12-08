"""The scheduler interface (P5-E; decision 51; contracts/CODES.md §14 K1): ``mace.submission.scheduler``.

The ``slurm`` backend holds the SLURM code that was in ``site.customize_generator_text`` (the #SBATCH
account/partition/qos block and the CRYSTAL job-size loop), ``crystal._budget_sbatch``,
``cluster/reader.py`` and ``gui/jobs.py``, so every SLURM script, argv and stdout is unchanged (K1; the
byte check against the base is golden item 4, ``tests/test_site_g_goldens.py`` and
``tests/test_array_default_path_golden.py``). ``none`` is registered only (P5-I fills it).

V2: every expected argv, line and exit code below names its source: the code line it equals (cited at
P5-E's base ``7ca5cc0d``), a ``FakeSlurm.calls`` record, or P5-E's step-0 capture of the base
(``mace_cli`` through the fake SLURM, in P5-E's evidence folder, ``base_sub/sub.json``).
Every SLURM call goes to ``tests/fake_slurm.py``; every subprocess passes ``cwd=`` and its own site file.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fake_slurm import FakeSlurm
from helpers import REPO_ROOT
from test_array_default_path_golden import MACE_CLI, _env, _mace

from mace.submission import site

GRAPHENE = REPO_ROOT / "examples" / "suite" / "3-slab-2d" / "graphene" / "SP" / "graphene_sp.d12"
QE_GOLDEN = REPO_ROOT / "tests" / "data" / "qe" / "golden_inputs" / "diamond_sp"
# P5-I: none's reason when its queue folder cannot be written (the suite default's folder, below os.devnull)
NONE_REASON = "MACE's local queue cannot write its folder on this machine (/dev/null/mace-local-queue): use mace run to run here"
# an explicit env dict misses the suite default: it names the default's folder, a workstation host and no slurm.conf
NONE_ENV = {"MACE_LOCAL_QUEUE_DIR": os.path.join(os.devnull, "mace-local-queue"), "MACE_HOSTNAME": "ws1.example.org",
            "MACE_SLURM_CONF_PATHS": ""}
# P5-I: the local queue opted in, and the login-node refusal (Q-I1 (c), REFRESH-P1B Q-P5I-1 (a))
LOGIN_REASON = ("This is a login node (the host is gateway-01.example.org): MACE's local queue does not run jobs "
                "here; submit from a node with SLURM, or use your own machine")
# fake_slurm.py "reject_with": every real sbatch fails with this stderr text (SLURM's invalid-account error)
REJECT = "sbatch: error: Batch job submission failed: Invalid account or account/partition combination specified"
PROTOCOL = ("name", "label", "directive", "available", "rewrite_directives", "rewrite_job_size", "submit",
            "submit_array", "own_jobs_argv", "accounting_argv", "state_argv", "cancel_argv", "release_argv",
            "parse_job_id", "parse_own_jobs", "parse_accounting")
ACTIONS = PROTOCOL[4:]


def _sched():
    from mace.submission import scheduler
    return scheduler


def _site_env(tmp_path, fake, text=""):
    env = _env(tmp_path, fake)
    p = tmp_path / "site.toml"
    p.write_text(text, encoding="utf-8")
    env.update(MACE_SITE_CONFIG=str(p), MACE_SITE_GROUP_CONFIG="none", MACE_MODULES_NO_PROFILE="1",
               MACE_VERSION_PROBE="0", XDG_CONFIG_HOME=str(tmp_path / "xdg"), XDG_CACHE_HOME=str(tmp_path / "cache"))
    return env


# ------------------------------------------------------------------ (1) registry
def test_registry_names_and_members():
    sch = _sched()
    assert sch.names() == ("slurm", "pbs", "none")
    slurm = sch.get("slurm")
    for m in PROTOCOL:
        assert hasattr(slurm, m), m
    assert slurm.name == "slurm" and slurm.directive == "#SBATCH"
    with pytest.raises(KeyError) as exc:
        sch.get("lsf")
    assert "slurm" in str(exc.value) and "none" in str(exc.value)


def test_none_is_registered_and_unavailable_by_default():
    sch = _sched()
    none = sch.get("none")
    ok, why = none.available({"PATH": os.defpath, **NONE_ENV})
    assert ok is False and why == NONE_REASON
    from mace.codes.base import lint_reason
    assert lint_reason(why) == [] and lint_reason(LOGIN_REASON) == []
    for m in ACTIONS:
        assert type(none).__dict__.get(m) is not None, m          # P5-I: every member is none's own


def test_for_site_picks_slurm_with_and_without_slurm_tools(tmp_path):
    sch = _sched()
    fake = FakeSlurm(tmp_path)
    assert sch.for_site(site.Site(), env={"PATH": str(fake.bindir), **NONE_ENV}).name == "slurm"
    # no SLURM tools: slurm, since the local queue's folder cannot be written (and on a login node, Q-I1 (c))
    assert sch.for_site(site.Site(), env={"PATH": str(tmp_path / "empty"), **NONE_ENV}).name == "slurm"
    assert site.Site().scheduler == "auto"
    s = site.Site()
    s.scheduler = "slurm"
    assert sch.for_site(s, env={"PATH": str(fake.bindir), **NONE_ENV}).name == "slurm"
    s.scheduler = "none"
    with pytest.raises(sch.SchedulerUnavailable) as exc:
        sch.for_site(s, env={"PATH": str(fake.bindir), **NONE_ENV})
    assert str(exc.value) == NONE_REASON


def test_auto_takes_the_local_queue_only_off_login_nodes(tmp_path):
    """Q-I1 (c), round 73: (i) SLURM's tools on PATH -> slurm; (ii) none on a workstation -> the local queue;
    (iii) none on a login or gateway node -> slurm, today's messages (each case opts in to the local queue)."""
    sch = _sched()
    fake = FakeSlurm(tmp_path)
    opt_in = dict(NONE_ENV, MACE_LOCAL_QUEUE_DIR=str(tmp_path / "q"))
    assert sch.for_site(site.Site(), env={"PATH": str(fake.bindir), **opt_in}).name == "slurm"
    assert sch.for_site(site.Site(), env={"PATH": str(tmp_path / "empty"), **opt_in}).name == "none"
    gw = dict(opt_in, MACE_HOSTNAME="gateway-01.example.org")
    assert sch.for_site(site.Site(), env={"PATH": str(tmp_path / "empty"), **gw}).name == "slurm"
    assert sch.get("none").available({"PATH": str(tmp_path / "empty"), **gw}) == (False, LOGIN_REASON)
    assert not (tmp_path / "q").exists()                # available() creates nothing


def _deck_run(tmp_path, tag, site_text, *args, state=None, extra=None):
    t = tmp_path / tag
    t.mkdir()
    fake = FakeSlurm(t, state)
    d = t / "w"
    d.mkdir()
    (d / GRAPHENE.name).write_bytes(GRAPHENE.read_bytes())
    p = _mace(t, dict(_site_env(t, fake, site_text), **(extra or {})), "submit", *args, GRAPHENE.name, cwd=d)
    return p, fake, d


def _login_node(t):
    """The local queue opted in on a gateway host: an explicit none is refused (P5-I, Q-P5I-1 (a))."""
    return dict(NONE_ENV, MACE_LOCAL_QUEUE_DIR=str(t / "q"), MACE_HOSTNAME="gateway-01.example.org")


def test_none_writes_the_same_script_as_auto(tmp_path):
    """Directives always come from the SLURM form in W19 (brief §1.2): --nosubmit under none = under auto."""
    p1, f1, d1 = _deck_run(tmp_path, "auto", "", "--nosubmit")
    p2, f2, d2 = _deck_run(tmp_path, "none", '[scheduler]\nbackend = "none"\n', "--nosubmit")
    assert p1.returncode == 0 and p2.returncode == 0, p2.stdout[-2000:] + p2.stderr[-2000:]
    assert (d1 / "graphene_sp.sh").read_bytes() == (d2 / "graphene_sp.sh").read_bytes()
    assert f1.calls("sbatch") == [] and f2.calls("sbatch") == []


def test_none_takes_the_failed_submit_path_of_a_deck(tmp_path):
    """crystal.py _submit_main's failed path ("  Warning: Failed to submit <name>.sh", then the message
    indented four spaces); exit 1 = the base's exit code of a failed sbatch (step-0 capture
    submit_graphene_failed: rc 1, a fake sbatch with reject_with); nothing reaches sbatch. P5-I: the refusal of
    an explicit none on a login node."""
    p, fake, _ = _deck_run(tmp_path, "none", '[scheduler]\nbackend = "none"\n', extra=_login_node(tmp_path))
    lines = p.stdout.splitlines()
    i = lines.index("  Warning: Failed to submit graphene_sp.sh")
    assert lines[i + 1] == "    " + LOGIN_REASON
    assert p.returncode == 1, p.stdout[-2000:] + p.stderr[-2000:]
    assert fake.calls("sbatch") == []
    # the same exit code as a refused sbatch on the default backend
    p0, fake0, _ = _deck_run(tmp_path, "auto", "", state={"reject_with": REJECT})
    assert p0.returncode == p.returncode and "  Warning: Failed to submit graphene_sp.sh" in p0.stdout
    assert len(fake0.calls("sbatch")) == 1


def _pwi_run(tmp_path, tag, site_text, state=None, extra=None):
    t = tmp_path / tag
    t.mkdir()
    fake = FakeSlurm(t, state)
    d = t / "w"
    d.mkdir()
    for f in QE_GOLDEN.iterdir():
        (d / f.name).write_bytes(f.read_bytes())
    env = dict(_site_env(t, fake, site_text), **(extra or {}))
    env["MACE_QE_PSEUDO_ROOT"] = os.environ["MACE_QE_PSEUDO_ROOT"]
    return _mace(t, env, "submit", "job.pwi", cwd=d), fake


def test_none_takes_the_failed_submit_path_of_a_code_input(tmp_path):
    """crystal.submit_code_inputs' own failed path (QL-H1b): the same lines, then "Submission failed: none of
    the 1 job(s) was submitted (see above)."; exit 1 (step-0 capture submit_pwi_failed: rc 1)."""
    p, fake = _pwi_run(tmp_path, "none", '[scheduler]\nbackend = "none"\n', extra=_login_node(tmp_path))
    lines = p.stdout.splitlines()
    i = lines.index("  Warning: Failed to submit job.sh")
    assert lines[i + 1] == "    " + LOGIN_REASON
    assert "Submission failed: none of the 1 job(s) was submitted (see above)." in lines
    assert p.returncode == 1, p.stdout[-2000:] + p.stderr[-2000:]
    assert fake.calls("sbatch") == []
    p0, fake0 = _pwi_run(tmp_path, "auto", "", state={"reject_with": REJECT})
    assert p0.returncode == p.returncode and len(fake0.calls("sbatch")) == 1


# ------------------------------------------------------------------ (2) K1: the directive members
SITES = {
    "builtin": "",
    "account_partition": '[slurm]\naccount = "grp_x"\npartition = "general"\n',
    "qos_constraint_extra": ('[slurm]\naccount = "grp_y"\npartition = "general"\nqos = "normal"\n'
                             'constraint = "amd22"\nextra = ["--requeue"]\n'),
    "node_features": '[slurm]\naccount = "grp_z"\n[crystal]\nnode_features = "amd22|amd24"\n',
    "resources": ('[resources]\nntasks = 32\nnodes = 2\ncpus_per_task = 2\nmem = "100G"\n'
                  '[resources.OPT]\nntasks = 64\nmem_per_cpu = "3G"\n[resources.properties]\nntasks = 8\n'),
}
CRYSTAL_JOBS = (("scf", None), ("scf", "OPT"), ("prop", "BAND"))


def _conf(tmp_path, text, no_account=False):
    p = tmp_path / f"site-{abs(hash(text)) % 10 ** 8}.toml"
    p.write_text(text)
    conf = site.load({"MACE_SITE_CONFIG": str(p), "MACE_SITE_GROUP_CONFIG": "none", "HOME": str(tmp_path),
                      "PATH": os.defpath})
    if no_account:
        conf.account = None          # what resolve() sets when SLURM charges the default account
    return conf


def _template(kind, code="crystal"):
    tpl = {"scf": site.TEMPLATES["scf"], "prop": site.TEMPLATES["prop"]}[kind] if code == "crystal" else \
        site.SUBMISSION_DIR / ("submitqe.sh" if code == "qe" else "submitlammps.sh")
    return site.expand_prelude(tpl.read_text(), generator=tpl)


def _sbatch(lines):
    return [ln for ln in lines if ln.startswith("echo '#SBATCH ")]


@pytest.mark.parametrize("name", list(SITES) + ["no_account"])
@pytest.mark.parametrize("kind,calc_type", CRYSTAL_JOBS)
def test_the_two_members_write_the_crystal_directives(tmp_path, name, kind, calc_type):
    """rewrite_directives then rewrite_job_size alone give exactly the #SBATCH lines and the first changes
    customize_generator_text writes (each moved range has one caller and one behavior)."""
    conf = _conf(tmp_path, SITES.get(name, '[slurm]\npartition = "short"\nqos = "fast"\n'), name == "no_account")
    text = _template(kind)
    full, changes, notes = site.customize_generator_text(text, kind, conf, None, calc_type=calc_type)
    slurm = _sched().get("slurm")
    lines, ch, no = text.split("\n"), [], []
    slurm.rewrite_directives(lines, kind=kind, site=conf, node_features_on=True, changes=ch, notes=no)
    rset = conf.resources_set(kind, calc_type, None)
    slurm.rewrite_job_size(lines, rset=rset, lit=site.RESOURCE_LINES.get(kind, {}), owned=(), changes=ch)
    assert _sbatch(lines) == _sbatch(full.split("\n"))
    assert changes[:len(ch)] == ch and no == notes[:len(no)]


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_another_codes_changes_keep_their_order(tmp_path, code):
    """Directive entries first, then code_job_lines' (site.py: the code_job_lines call sits between the two
    members), then none from rewrite_job_size (its lit is empty for another code)."""
    conf = _conf(tmp_path, SITES["qos_constraint_extra"] + '[resources]\nntasks = 12\nnodes = 2\n')
    text = _template("scf", code)
    full, changes, _ = site.customize_generator_text(text, "scf", conf, None, calc_type="OPT", code=code)
    slurm = _sched().get("slurm")
    lines, ch, no = text.split("\n"), [], []
    slurm.rewrite_directives(lines, kind="scf", site=conf, node_features_on=False, changes=ch, notes=no)
    # the block's own texts (site.py customize_generator_text at the base: "account …", "partition …",
    # "directives " + the flags in order)
    assert ch == ["account grp_y", "partition general", "directives --qos=normal --constraint=amd22 --requeue"]
    assert changes[:3] == ch and len(changes) > 3
    before = list(ch)
    slurm.rewrite_job_size(lines, rset=conf.resources_set("scf", "OPT", None), lit={}, owned=(), changes=ch)
    assert ch == before


def test_node_features_only_for_crystal(tmp_path):
    """[crystal] node_features is CRYSTAL's --constraint (site.py: "if site.node_features and backend is
    None", the one renamed token: node_features_on)."""
    conf = _conf(tmp_path, SITES["node_features"])
    slurm = _sched().get("slurm")
    for on, want in ((True, ["account grp_z", "directives --constraint=amd22|amd24"]), (False, ["account grp_z"])):
        lines, ch, no = _template("scf").split("\n"), [], []
        slurm.rewrite_directives(lines, kind="scf", site=conf, node_features_on=on, changes=ch, notes=no)
        assert ch == want and no == []


def test_the_notes_are_the_blocks_own(tmp_path):
    """site.py (base): "the #SBATCH -A line was not found; left as written" for an edited template without
    the default -A line."""
    conf = _conf(tmp_path, SITES["account_partition"])
    lines = [ln for ln in _template("scf").split("\n") if ln.rstrip() != site.ACCOUNT_LINES["scf"]]
    ch, no = [], []
    _sched().get("slurm").rewrite_directives(lines, kind="scf", site=conf, node_features_on=True, changes=ch,
                                             notes=no)
    assert no[0] == "the #SBATCH -A line was not found; left as written"


# ------------------------------------------------------------------ (3) submit
def test_budget_sbatch_submits_through_the_budget(monkeypatch, tmp_path):
    """crystal._budget_sbatch = budget.sbatch(argv, os.getcwd(), quiet=True), and note_unsubmitted for a held
    job (crystal.py _budget_sbatch at the base); the three outcomes of tests/test_max_jobs_throttle.py:
    submitted, held by the budget, held at the SLURM limit."""
    from mace.queue import budget
    from mace.submission import crystal
    # a SLURM machine: SLURM's tools on PATH (tests/fake_slurm.py), so `auto` is SLURM's backend, whose submit is
    # budget.sbatch (common §5.3 b: without them `auto` takes MACE's local queue where its folder can be made)
    monkeypatch.setenv("PATH", f"{FakeSlurm(tmp_path).bindir}{os.pathsep}{os.environ['PATH']}")
    calls, notes = [], []
    for out in (budget.Outcome("submitted", job_id="5000"), budget.Outcome(budget.HELD, reason="budget"),
                budget.Outcome(budget.HELD, reason="slurm_limit")):
        monkeypatch.setattr(budget, "sbatch", lambda argv, cwd, **kw: calls.append((argv, cwd, kw)) or out)
        monkeypatch.setattr(budget, "note_unsubmitted", lambda *a: notes.append(a))
        assert crystal._budget_sbatch(["sbatch", "x.sh"]) is out
    assert calls == [(["sbatch", "x.sh"], os.getcwd(), {"quiet": True})] * 3
    assert notes == [("x.sh", os.getcwd(), ["sbatch", "x.sh"])] * 2


def test_parse_job_id_is_budgets_pattern():
    from mace.queue import budget
    slurm = _sched().get("slurm")
    assert slurm.parse_job_id("Submitted batch job 5001\n") == "5001"     # SLURM's sbatch line (budget.py)
    assert slurm.parse_job_id("sbatch: error: no\n") is None and slurm.parse_job_id("") is None
    assert budget.SUBMITTED_RE.pattern == r"Submitted batch job (\d+)"


def test_a_deck_submits_through_the_fake(tmp_path):
    """One sbatch with today's argv (FakeSlurm.calls; step-0 capture submit_graphene_ok) and its job id."""
    p, fake, d = _deck_run(tmp_path, "ok", "")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert [c["argv"] for c in fake.calls("sbatch")] == [["sbatch", "graphene_sp.sh"]]
    assert "  ✓ Submitted successfully (job 5000)" in p.stdout.splitlines()       # fake_slurm next_id 5000


def test_the_bare_script_route_still_runs(tmp_path, monkeypatch):
    """Without the mace queue package (crystal._budget() is _NoBudget, crystal.py's bare-script branch),
    _budget_sbatch runs sbatch itself, as before, and asks no scheduler backend."""
    from mace.submission import crystal, scheduler
    fake = FakeSlurm(tmp_path)
    monkeypatch.setattr(crystal, "_budget", lambda: crystal._NoBudget)
    monkeypatch.setattr(scheduler, "for_site", lambda *a, **k: pytest.fail("the bare route asks no backend"))
    for k in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG"):
        monkeypatch.setenv(k, fake.env[k])
    (tmp_path / "x.sh").write_text("#!/bin/bash\n#SBATCH -J x\necho x\n")
    monkeypatch.chdir(tmp_path)
    r = crystal._budget_sbatch(["sbatch", "x.sh"])
    assert (r.submitted, r.job_id, r.held) == (True, "5000", False)     # fake_slurm next_id 5000
    assert [c["argv"] for c in fake.calls("sbatch")] == [["sbatch", "x.sh"]]


# ------------------------------------------------------------------ (4) queue reads and the GUI's actions
def test_reader_argv_come_from_the_backend(monkeypatch, tmp_path):
    """reader.py (base): squeue_own ["squeue", "-h", "-r", "-u", user(), "-o", SQUEUE_FORMAT], sacct_batch
    ["sacct", "-u", user(), "-j", ids, "-P", "-n", "-o", SACCT_FIELDS]."""
    from mace.cluster import query, reader
    monkeypatch.setenv("MACE_SITE_CONFIG", str(tmp_path / "absent.toml"))
    # a SLURM machine: SLURM's tools on PATH (tests/fake_slurm.py), so `auto` is SLURM's backend (common §5.3 b:
    # without them `auto` takes MACE's local queue where its folder can be made); query.run below runs none of them
    monkeypatch.setenv("PATH", f"{FakeSlurm(tmp_path).bindir}{os.pathsep}{os.environ['PATH']}")
    seen = []
    monkeypatch.setattr(query, "run", lambda key, argv, **kw: seen.append((key, argv)) or query.Result(value=[]))
    monkeypatch.setattr(query, "read_cache", lambda key: {})
    reader.squeue_own()
    reader.sacct_batch(["12", "7"])
    u = reader.user()
    assert seen == [("ownjobs", ["squeue", "-h", "-r", "-u", u, "-o", reader.SQUEUE_FORMAT]),
                    ("sacct:watched", ["sacct", "-u", u, "-j", "12,7", "-P", "-n", "-o",
                                       ",".join(reader.SACCT_FIELDS)])]
    slurm = _sched().get("slurm")
    assert slurm.own_jobs_argv(u, reader.SQUEUE_FORMAT) == seen[0][1]
    assert slurm.accounting_argv(u, ["12", "7"], reader.SACCT_FIELDS) == seen[1][1]
    rows = slurm.parse_own_jobs("1|RUNNING|None|||||1|4|p|a|n1|/w|||na|me\n")
    assert rows == reader.parse_squeue("1|RUNNING|None|||||1|4|p|a|n1|/w|||na|me\n") and rows[0]["name"] == "na|me"


def test_reader_under_none_asks_nothing(monkeypatch, tmp_path):
    from mace.cluster import query, reader
    p = tmp_path / "site.toml"
    p.write_text('[scheduler]\nbackend = "none"\n')
    monkeypatch.setenv("MACE_SITE_CONFIG", str(p))
    # NONE_REASON is the reason of a queue folder that cannot be written: the case sets that folder (NONE_ENV's)
    # itself (common §5.3 b), not the runner's default
    monkeypatch.setenv("MACE_LOCAL_QUEUE_DIR", NONE_ENV["MACE_LOCAL_QUEUE_DIR"])
    monkeypatch.setattr(query, "run", lambda *a, **k: pytest.fail("no queue read under none"))
    res = reader.squeue_own()
    assert res.value is None and res.error == NONE_REASON and res.source == "none"
    res = reader.sacct_batch(["12"])
    assert res.value is None and res.error == NONE_REASON


def _gui_fake(tmp_path, monkeypatch, site_text=""):
    from mace.gui import childenv
    fake = FakeSlurm(tmp_path, {"sacct": {"7300": [["7300", "COMPLETED"]]}})
    root = tmp_path / "root"
    root.mkdir()
    fake.add_record(id="7100", name="other", state="PENDING", user="someone_else", workdir=str(root))
    fake.add_record(id="7200_0", array="7200", task=0, name="t", state="PENDING", user="tester", workdir=str(root))
    fake.add_record(id="7200_1", array="7200", task=1, name="t", state="PENDING", user="tester", workdir=str(root))
    fake.add_record(id="7300", name="plain", state="PENDING", user="tester", workdir=str(root))
    fake.add_record(id="7400", name="held", state="PENDING", reason="JobHeldUser", user="tester", workdir=str(root))
    for k in list(os.environ):
        if k.startswith("SLURM_"):
            monkeypatch.delenv(k, raising=False)
    sp = tmp_path / "site.toml"
    sp.write_text(site_text)
    for k in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG"):
        monkeypatch.setenv(k, fake.env[k])
    for k, v in (("USER", "tester"), ("LOGNAME", "tester"), ("MACE_GUI_TEST_HOOKS", "1"),
                 ("MACE_SITE_CONFIG", str(sp)), ("MACE_SITE_GROUP_CONFIG", "none"),
                 ("XDG_CACHE_HOME", str(tmp_path / "cache"))):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(childenv, "LOGIN_ENV", None, raising=False)
    return fake, root


def test_gui_actions_send_todays_argv(tmp_path, monkeypatch):
    """Step-0 capture gui_actions (the base's jobs.cancel / release / sacct_state through this fake): the same
    results and the same FakeSlurm.calls, in order."""
    from mace.gui import jobs
    fake, root = _gui_fake(tmp_path, monkeypatch)
    out = {"cancel": jobs.cancel(root, ["7100", "7200", "x; rm", "7300", "7200_1"]),
           "release": jobs.release(root, ["7100", "7400", "7300"]),
           "sacct_state": jobs.sacct_state("7300")}
    assert out["cancel"] == {
        "canceled": ["7300", "7200_1"],
        "refused": [{"id": "7100", "reason": "7100 is not one of your queued jobs"},
                    {"id": "7200", "reason": "7200 is a job array; cancel its tasks one by one (MACE never cancels a "
                                             "whole array)"},
                    {"id": "x; rm", "reason": "x; rm is not a job id (digits, or <array>_<task>)"}],
        "argv": ["scancel", "7300", "7200_1"]}
    assert out["release"] == {"released": ["7400"],
                              "refused": [{"id": "7100", "reason": "7100 is not one of your queued jobs"},
                                          {"id": "7300", "reason": "7300 is not one of your queued jobs"}],
                              "argv": ["scontrol", "release", "7400"]}
    assert out["sacct_state"] == "COMPLETED"
    q = lambda j, o: ["squeue", "-h", "-r", "-u", "tester", "-j", j, "-o", o]
    assert [c["argv"] for c in fake.calls()] == [
        q("7100", "%i|%Z"), q("7200", "%i|%Z"), ["squeue", "-h", "-r", "-j", "7200", "-o", "%i"],
        q("7300", "%i|%Z"), ["squeue", "-h", "-r", "-j", "7300", "-o", "%i"], q("7200_1", "%i|%Z"),
        ["scancel", "7300", "7200_1"],
        q("7100", "%i|%T|%r"), q("7400", "%i|%T|%r"), q("7300", "%i|%T|%r"), ["scontrol", "release", "7400"],
        ["sacct", "-n", "-P", "-X", "-j", "7300", "-o", "State"]]
    slurm = _sched().get("slurm")
    assert slurm.cancel_argv(["7300", "7200_1"]) == ["scancel", "7300", "7200_1"]
    assert slurm.release_argv(["7400"]) == ["scontrol", "release", "7400"]
    assert slurm.state_argv("7300") == ["sacct", "-n", "-P", "-X", "-j", "7300", "-o", "State"]


def test_gui_actions_under_none_send_nothing(tmp_path, monkeypatch):
    from mace.gui import jobs
    fake, root = _gui_fake(tmp_path, monkeypatch, '[scheduler]\nbackend = "none"\n')
    # NONE_REASON is the reason of a queue folder that cannot be written: the case sets that folder (NONE_ENV's)
    # itself (common §5.3 b), not the runner's default
    monkeypatch.setenv("MACE_LOCAL_QUEUE_DIR", NONE_ENV["MACE_LOCAL_QUEUE_DIR"])
    c = jobs.cancel(root, ["7300"])
    r = jobs.release(root, ["7400"])
    assert c == {"canceled": [], "refused": [{"id": "7300", "reason": NONE_REASON}]}
    assert r == {"released": [], "refused": [{"id": "7400", "reason": NONE_REASON}]}
    assert jobs.sacct_state("7300") is None
    assert fake.calls() == []


# ------------------------------------------------------------------ (5) the site key
@pytest.mark.parametrize("value", ["auto", "slurm", "none"])
def test_the_key_loads(tmp_path, value):
    assert _conf(tmp_path, f'[scheduler]\nbackend = "{value}"\n').scheduler == value


@pytest.mark.parametrize("value", ['"lsf"', "3", '""'])
def test_the_key_is_validated(tmp_path, value):
    with pytest.raises(site.SiteConfigError) as exc:
        _conf(tmp_path, f"[scheduler]\nbackend = {value}\n")
    assert "[scheduler] backend" in str(exc.value) and "auto, slurm, pbs, none" in str(exc.value)


def test_mace_site_set_and_unset(tmp_path):
    fake = FakeSlurm(tmp_path)
    env = _site_env(tmp_path, fake, '[slurm]\naccount = "lab"\n')
    p = tmp_path / "site.toml"
    before = p.read_text()
    r = _mace(tmp_path, env, "site", "set", "scheduler.backend", "slurm")
    assert r.returncode == 0, r.stdout + r.stderr
    import tomllib
    assert tomllib.loads(p.read_text())["scheduler"] == {"backend": "slurm"}
    r = _mace(tmp_path, env, "site", "set", "scheduler.backend", "lsf")
    assert r.returncode != 0 and tomllib.loads(p.read_text())["scheduler"] == {"backend": "slurm"}
    r = _mace(tmp_path, env, "site", "unset", "scheduler.backend")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "scheduler" not in tomllib.loads(p.read_text()) or tomllib.loads(p.read_text())["scheduler"] == {}
    assert p.read_text().replace("[scheduler]\n", "") == before


def test_the_key_is_known_and_documented():
    keys = list(site.KNOWN)
    assert site.KNOWN["scheduler"] == {"backend", "none", "pbs_variant", "pbs_account_directive",
                                       "pbs_account_default"} and keys.index("scheduler") == keys.index(
        "workflow") + 1
    assert "[scheduler]" in site.INIT_TEXT and '# backend = "auto"' in site.INIT_TEXT
    sec = (REPO_ROOT / "docs" / "cli.md").read_text().split("## Site settings", 1)[1].split("\n## ", 1)[0]
    assert "[scheduler]" in sec and 'backend = "auto"' in sec


# ------------------------------------------------------------------ (6) detection
def _check(tmp_path, tools, site_text="", extra=None):
    fake = FakeSlurm(tmp_path)
    env = dict(_site_env(tmp_path, fake, site_text), **(extra or {}))
    if tools is not None:
        stubs = tmp_path / "stubs"
        stubs.mkdir()
        for tool in tools:
            (stubs / tool).write_text("#!/bin/sh\nexit 0\n")
            (stubs / tool).chmod(0o755)
        # the stubs and this interpreter only, as test_detection_with_backend_none: a cluster node's /usr/bin holds
        # SLURM's qsub and qstat wrappers (MSU HPCC), which would answer for a scheduler the case leaves out
        # (common §5.3 b: every tool the detection looks for is set by the case), and no slurm.conf of the node
        env["PATH"] = f"{stubs}:{os.path.dirname(sys.executable)}"
        env.setdefault("MACE_SLURM_CONF_PATHS", "")
    (tmp_path / "checktmp").mkdir()
    env["TMPDIR"] = str(tmp_path / "checktmp")
    r = _mace(tmp_path, env, "site", "check", "--json", "--no-sbatch")
    return {i["item"]: i for i in json.loads(r.stdout)["items"]}["SLURM"]


def test_detection_with_slurm(tmp_path):
    # step-0 capture check_slurm: today's item
    assert _check(tmp_path, None) == {"item": "SLURM", "status": "ok", "detail": "sbatch, squeue and scontrol found",
                                      "fix": ""}


@pytest.mark.parametrize("tools,has", [(("qsub",), "PBS or Torque"), (("bsub",), "LSF"),
                                       ((), "no scheduler: mace run runs on this node")])
def test_detection_names_the_scheduler_found(tmp_path, tools, has):
    from mace.submission import site_check
    # only these tools and no local queue (its folder, NONE_ENV's, cannot be written): the case sets every scheduler
    # the detection looks for, MACE's local queue too (common §5.3 b)
    item = _check(tmp_path, tools, extra={"MACE_LOCAL_QUEUE_DIR": NONE_ENV["MACE_LOCAL_QUEUE_DIR"]})
    if tools == ("qsub",):
        # qsub without qstat and qdel: PBS cannot be used, and the item says which tools are missing
        assert item["status"] == "fail" and item["fix"] == "check the PBS client install, or use mace run"
        assert item["detail"] == site_check.PBS_PARTIAL.format(missing="qstat and qdel", verb="are")
        return
    # step-0 captures check_qsub / check_bsub / check_none: today's status, detail and fix, then the scheduler
    assert item["status"] == "fail" and site_check.NO_SLURM in item["detail"]
    assert item["detail"].endswith(f" This system has {has}.")
    assert item["fix"] == "run MACE on a SLURM cluster's login node, or use mace run"


def test_detection_with_backend_none(tmp_path):
    # P5-I: the local queue opted in on a workstation: the explicit none is used (warn -> ok); PATH is the fake and
    # this interpreter only (a cluster node's /usr/bin may hold SLURM's qsub wrapper, a cluster sign for none)
    item = _check(tmp_path, None, '[scheduler]\nbackend = "none"\n',
                  extra=dict(NONE_ENV, MACE_LOCAL_QUEUE_DIR=str(tmp_path / "q"),
                             PATH=f"{tmp_path / 'fakebin'}:{os.path.dirname(sys.executable)}"))
    assert item == {"item": "SLURM", "status": "ok", "fix": "",
                    "detail": 'sbatch, squeue and scontrol found; [scheduler] backend = "none" is used'}
    # under the suite default (its folder cannot be written) and on a login node: warn with the reason, as before
    t = tmp_path / "default"
    t.mkdir()
    item = _check(t, None, '[scheduler]\nbackend = "none"\n', extra=NONE_ENV)
    assert item["status"] == "warn" and item["detail"].startswith("sbatch, squeue and scontrol found")
    assert NONE_REASON in item["detail"] and "mace site unset scheduler.backend" in item["fix"]
    t = tmp_path / "login"
    t.mkdir()
    item = _check(t, None, '[scheduler]\nbackend = "none"\n', extra=_login_node(t))
    assert item["status"] == "warn" and LOGIN_REASON in item["detail"]


# ------------------------------------------------------------------ (7) imports
def test_imports_stay_light(tmp_path):
    code = ("import sys, mace.submission.site, mace.gui.jobs, mace.cluster.reader\n"
            "print(sorted(m for m in sys.modules if m.startswith('mace.submission.scheduler')))\n"
            "import mace.submission\nbefore = set(sys.modules)\n"
            "import mace.submission.scheduler\n"
            "print(sorted(m for m in set(sys.modules) - before if m.startswith('mace')))\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    first, second = r.stdout.splitlines()
    assert first == "[]"
    assert second == str(["mace.submission.scheduler", "mace.submission.scheduler.base",
                          "mace.submission.scheduler.none", "mace.submission.scheduler.pbs",
                          "mace.submission.scheduler.slurm"])


def test_mace_help_imports_no_scheduler(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-X", "importtime", str(MACE_CLI), "--help"], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "mace.submission.scheduler" not in r.stderr


# ------------------------------------------------------------------ (8) the P5-C ratchet
def test_the_ratchet_moved_one_site():
    from test_slurm_owners import OWN_SQUEUE_SITES, SUBMIT_ID_SITES, _sites
    found = _sites()
    assert "mace/submission/scheduler/slurm.py" in found["own_squeue"] and \
        "mace/cluster/reader.py" not in found["own_squeue"]
    assert found["own_squeue"] <= OWN_SQUEUE_SITES and len(OWN_SQUEUE_SITES) == 9
    assert found["submit"] == SUBMIT_ID_SITES and "mace/submission/crystal.py" in SUBMIT_ID_SITES
    pkg = {f"mace/submission/scheduler/{n}.py" for n in ("__init__", "base", "none")}
    assert not pkg & set().union(*found.values())
