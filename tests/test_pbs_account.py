"""The account line of PBS and Torque job scripts: written only when someone set an account, by the directive the
site chooses ([scheduler] pbs_account_directive), or taken from an environment variable ([scheduler]
pbs_account_default = "env:NAME").

V2 sources (the lines below are the schedulers' documented forms, not the renderer's output):
* OpenPBS qsub(1B) (https://raw.githubusercontent.com/openpbs/openpbs/master/doc/man1/qsub.1B, read 2026-11-19):
  ``-A``: "Sets job's Account_Name attribute to account string"; ``-P``: "Sets job's project attribute to
  project"; ``-W``: "Format: -W <attribute name>=<value>[,<attribute name>=<value>...]", with
  ``group_list=<group list>``: "Sets job's group_List attribute to group list".
* Torque 6.1.2 qsub (https://docs.adaptivecomputing.com/torque/6-1-2/adminGuide/Content/topics/torque/commands/
  qsub.htm, read 2026-11-19): ``-A``: "Defines the account string associated with the job"; the synopsis gives
  ``[ -P user[:group]]`` (a proxy user, not a project); ``-W``: "-W attr_name=attr_value" with "group_list=g_list
  - Defines the group name under which the job is to run on the execution system".
* The refusal of a site that requires the line: ALCF's user guide
  (https://raw.githubusercontent.com/argonne-lcf/user-guides/main/docs/running-jobs/index.md), "If you don't
  include it you will get `qsub: Account_Name is required to be set.`" (the only refusal text with a source).
* NCI Gadi's ``-P``: "If missing in the submission, it is set to the default project in the shell environment"
  (https://opus.nci.org.au/display/Help/PBS+Directives+Explained): the ``env:PROJECT`` case.

Torque was never run live: its cases run on tests/fake_pbs.py and the recorded text only.
"""
import os

import pytest

from _private_tokens import ACCOUNT_ONLY, contains_private

from fake_pbs import FakePbs
from test_scheduler_pbs import (SUB, TEMPLATES, VARIANTS, _check, _deck, _env, _inproc, _mace, _pbs_site, _render,
                                _site)

from mace.submission import site
from mace.submission.scheduler import pbs

ACCOUNT = '[slurm]\naccount = "grp_example"\n'
# the line each directive writes (qsub(1B) -A, -P, -W group_list=; Torque qsub -A, -W group_list=)
LINES = {"account": "echo '#PBS -A grp_example' >> $1.sh", "project": "echo '#PBS -P grp_example' >> $1.sh",
         "group_list": "echo '#PBS -W group_list=grp_example' >> $1.sh"}
ACCOUNT_STARTS = ("echo '#PBS -A", "echo '#PBS -P", "echo '#PBS -W group_list")
NO_LINE = "no account line (PBS: the site's default)"
NOTE_A = ("MACE: no account line in PBS job scripts (the site's default applies; a site that requires one refuses "
          "the job at qsub). To name one: mace site set slurm.account <name>, or MACE_SLURM_ACCOUNT; "
          "scheduler.pbs_account_directive chooses the line.")
TORQUE_P = ('the setting [scheduler] pbs_account_directive = "project" writes #PBS -P, which on Torque names a proxy '
            'user, not a project; set account or group_list (mace site set scheduler.pbs_account_directive account)')
ALCF = "qsub: Account_Name is required to be set."
HINT = ("This PBS site refused the job over its account line. Name yours: mace site set slurm.account <name> (the "
        "line: scheduler.pbs_account_directive = account, project or group_list); mace site shows what MACE writes.")


def _account_lines(text):
    return [l for l in text.split("\n") if l.startswith(ACCOUNT_STARTS)]


def _directive(d):
    return f'[scheduler]\npbs_account_directive = "{d}"\n'


# ------------------------------------------------------------------ rule A: nothing built in reaches PBS
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_builtin_account_is_not_written(template, variant):
    text, changes, notes = _render(template, variant, "")
    assert _account_lines(text) == []
    assert not contains_private(text, ACCOUNT_ONLY)
    assert changes[-2:] == [f"scheduler pbs ({variant})", NO_LINE]


def test_resolve_account_on_pbs():
    s = _site('[scheduler]\nbackend = "pbs"\n')
    assert site.pbs_site(s)
    assert site.resolve_account(s) == (None, "not written", NOTE_A)
    s = _site('[scheduler]\nbackend = "pbs"\n' + ACCOUNT.replace("[slurm]", "\n[slurm]"))
    assert site.resolve_account(s) == ("grp_example", "set", "")
    s = _site('[slurm]\naccount = ""\n[scheduler]\nbackend = "pbs"\n')
    assert site.resolve_account(s) == (None, "set", "")
    assert not site.pbs_site(_site('[scheduler]\nbackend = "slurm"\n'))


def test_membership_is_not_told_on_pbs(tmp_path):
    """PBS keeps no account record a user can read: is_member never answers there, nor on a workstation."""
    env = _env(tmp_path, site_text='[scheduler]\nbackend = "pbs"\n')
    assert site.is_member("grp_example", env) is None
    env = _env(tmp_path, site_text="")
    assert site.is_member("grp_example", env) is None


def test_workflow_route_without_a_plan_account_writes_none(tmp_path, monkeypatch):
    """customize_workflow_text builds a blank Site() (no resolve_account): the guard in the renderer holds rule A
    for a plan without "account" and for "account": None (the caller writes the line; here the template keeps the
    built-in one)."""
    _inproc(tmp_path, monkeypatch)
    text = (SUB / "submitcrystal23.sh").read_text()
    for resources in ({}, {"account": None}):
        out = site.customize_workflow_text(text, resources)
        assert "#PBS -N" in out and not any(l.startswith("echo '#SBATCH") for l in out.split("\n"))
        assert _account_lines(out) == [] and not contains_private(out, ACCOUNT_ONLY)
    # a plan's own account (written by the caller in place of the template's line) and its directive
    mine = text.replace(site.ACCOUNT_MARKER, "echo '#SBATCH -A grp_example' >> $1.sh")
    out = site.customize_workflow_text(mine, {"account": "grp_example", "pbs_account_directive": "group_list"})
    assert _account_lines(out) == [LINES["group_list"]]


def test_gui_preview_hands_no_account_to_a_pbs_site(tmp_path):
    from mace.gui import submit as gsub
    # no SLURM tool on PATH (the case the preview hands its account over in: a workstation), the fake PBS first
    env = _env(tmp_path, FakePbs(tmp_path / "fp"))
    out = gsub.preview_env(env, tmp_path)
    assert "MACE_SLURM_ACCOUNT" not in out


# ------------------------------------------------------------------ rule B: the directive
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("directive", sorted(LINES))
@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_directive_matrix(template, directive, variant):
    toml = ACCOUNT + _directive(directive)
    if variant == "torque" and directive == "project":
        with pytest.raises(site.SiteConfigError) as exc:
            _render(template, variant, toml)
        assert TORQUE_P in str(exc.value) and "nothing was generated" in str(exc.value)
        return
    text, changes, _ = _render(template, variant, toml)
    assert _account_lines(text) == [LINES[directive]]
    assert NO_LINE not in changes
    # idempotent: a rendered script renders to itself
    again, _, _ = site.customize_generator_text(text, TEMPLATES[template][1], _site(
        toml, scheduler="pbs", scheduler_pbs_variant=variant), None,
        **({} if TEMPLATES[template][2] == "crystal" else {"code": TEMPLATES[template][2]}))
    assert again == text


@pytest.mark.parametrize("variant", VARIANTS)
def test_account_set_to_none_writes_no_line(variant):
    text, changes, _ = _render("crystal", variant, '[slurm]\naccount = ""\n')
    assert _account_lines(text) == [] and NO_LINE in changes


@pytest.mark.parametrize("variant", VARIANTS)
def test_account_from_an_environment_variable(variant, monkeypatch):
    toml = '[scheduler]\npbs_account_default = "env:PROJECT"\npbs_account_directive = "group_list"\n'
    monkeypatch.setenv("PROJECT", "grp_example")
    text, changes, _ = _render("crystal", variant, toml)
    assert _account_lines(text) == [LINES["group_list"]]
    monkeypatch.delenv("PROJECT")
    text, changes, notes = _render("crystal", variant, toml)
    assert _account_lines(text) == [] and NO_LINE in changes
    assert NOTE_A.replace("(the site's", "($PROJECT is not set here; the site's") in notes
    monkeypatch.setenv("PROJECT", "a b")
    with pytest.raises(site.SiteConfigError) as exc:
        _render("crystal", variant, toml)
    assert "[scheduler] pbs_account_default" in str(exc.value) and "$PROJECT" in str(exc.value)
    assert "nothing was generated" in str(exc.value)
    # a name the user set wins over the variable
    monkeypatch.setenv("PROJECT", "other_p")
    text, _, _ = _render("crystal", variant, ACCOUNT + toml.replace("[scheduler]", "\n[scheduler]"))
    assert _account_lines(text) == [LINES["group_list"]]


def test_resolve_account_reads_the_variable(monkeypatch):
    s = _site('[scheduler]\nbackend = "pbs"\npbs_account_default = "env:PROJECT"\n')
    assert site.resolve_account(s, {"PROJECT": "grp_example"}) == ("grp_example", "pbs_account_default", "")
    acct, status, note = site.resolve_account(s, {})
    assert (acct, status) == (None, "not written") and "($PROJECT is not set here; the site's default" in note


def test_plan_stores_and_replays_the_directive():
    s = _site(_directive("project"))
    keys = site.plan_site_keys(s)
    assert keys["pbs_account_directive"] == "project"
    t = site.Site()
    site._replay_site_keys(t, keys)
    assert t.scheduler_pbs_account_directive == "project"


def test_account_label_names_the_pbs_line():
    s = _site('[scheduler]\nbackend = "pbs"\npbs_account_directive = "project"\n')
    assert site.account_label(None, s) == "(none: the PBS site's default)"
    assert site.account_label("grp_example", s) == "grp_example (#PBS -P)"
    s.scheduler_pbs_account_directive = "account"
    assert site.account_label("grp_example", s) == "grp_example"
    # without a site, and on SLURM: today's words
    assert site.account_label(None) == "(your SLURM default account)"
    assert site.account_label(None, _site('[scheduler]\nbackend = "slurm"\n')) == "(your SLURM default account)"


def test_the_texts_are_the_modules_constants():
    assert site.PBS_NO_ACCOUNT_NOTE.format(why="") == NOTE_A
    assert pbs.TORQUE_PROJECT_REFUSAL == TORQUE_P
    assert pbs.ACCOUNT_REQUIRED == ALCF and pbs.ACCOUNT_HINT == HINT


# ------------------------------------------------------------------ the CLI on the fake PBS (both variants)
@pytest.mark.parametrize("variant", VARIANTS)
def test_mace_submit_nothing_set(tmp_path, variant):
    fake, env, _ = _pbs_site(tmp_path, variant)
    d = tmp_path / "d"
    _deck(d)
    _deck(d, "n")
    r = _mace(d, env, "submit", "m.d12")
    assert r.returncode == 0, r.stdout + r.stderr
    r2 = _mace(d, env, "submit", "--nosubmit", "n.d12")
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert (r.stdout + r.stderr).count(NOTE_A) == 1, r.stdout + r.stderr
    script = fake.calls("qsub")[0]["script"]
    assert "#PBS -N m" in script
    assert not [l for l in script.splitlines() if l.startswith(("#PBS -A", "#PBS -P", "#PBS -W"))]
    assert not contains_private(script + (d / "n.sh").read_text(), ACCOUNT_ONLY)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("directive", sorted(LINES))
def test_mace_submit_with_an_account(tmp_path, variant, directive):
    fake, env, _ = _pbs_site(tmp_path, variant, extra=ACCOUNT + _directive(directive))
    d = tmp_path / "d"
    _deck(d)
    r = _mace(d, env, "submit", "m.d12")
    out = r.stdout + r.stderr
    if variant == "torque" and directive == "project":
        assert r.returncode != 0 and TORQUE_P in out and "Traceback" not in out, out
        assert fake.calls("qsub") == []
        return
    assert r.returncode == 0, out
    want = LINES[directive][len("echo '"):-len("' >> $1.sh")]
    script = fake.calls("qsub")[0]["script"]
    assert [l for l in script.splitlines() if l.startswith(("#PBS -A", "#PBS -P", "#PBS -W"))] == [want]
    assert (d / "m.sh").read_text() == script
    assert NOTE_A not in out


def test_mace_submit_hint_after_the_sites_refusal(tmp_path):
    fake, env, _ = _pbs_site(tmp_path)
    fake.update(require_account=True)
    d = tmp_path / "d"
    _deck(d)
    r = _mace(d, env, "submit", "m.d12")
    out = r.stdout + r.stderr
    assert r.returncode != 0 and "Traceback" not in out, out
    assert ALCF in out and HINT in out
    # with the line the fake takes the job
    fake2, env2, _ = _pbs_site(tmp_path / "b", extra=ACCOUNT)
    fake2.update(require_account=True)
    _deck(tmp_path / "b" / "d")
    r = _mace(tmp_path / "b" / "d", env2, "submit", "m.d12")
    assert r.returncode == 0 and HINT not in r.stdout + r.stderr, r.stdout + r.stderr


@pytest.mark.parametrize("variant", VARIANTS)
def test_mace_site_account_line(tmp_path, variant):
    fake, env, _ = _pbs_site(tmp_path, variant)
    r = _mace(tmp_path, env, "site")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "  Account:     (none: the PBS site's default)  (no account set)\n" in r.stdout, r.stdout
    assert not contains_private(r.stdout, ACCOUNT_ONLY)
    fake, env, _ = _pbs_site(tmp_path / "b", variant, extra=ACCOUNT + _directive("group_list"))
    r = _mace(tmp_path, env, "site")
    assert f"  Account:     grp_example (#PBS -W group_list=)  (site.toml: {tmp_path / 'b' / 'site.toml'})\n" \
        in r.stdout, r.stdout


def test_mace_submit_interactive_names_the_pbs_default(tmp_path):
    """The TUI route (mace submit -i, Enter for every answer): the summary's Account line in the PBS words, and
    the script without an account line."""
    fake, env, _ = _pbs_site(tmp_path)
    d = tmp_path / "d"
    _deck(d)
    r = _mace(d, env, "submit", "-i", "--nosubmit", "m.d12", stdin="\n" * 30)
    out = r.stdout + r.stderr
    assert r.returncode == 0 and "Traceback" not in out, out
    assert "  • Account: (none: the PBS site's default)" in out, out
    assert "SLURM default account" not in out
    assert not [l for l in (d / "m.sh").read_text().splitlines() if l.startswith(("#PBS -A", "#PBS -P", "#PBS -W"))]


def test_mace_site_set_no_account_line_on_pbs(tmp_path):
    fake, env, _ = _pbs_site(tmp_path)
    r = _mace(tmp_path, env, "site", "set", "slurm.account", "")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Now: no account line (the PBS site's default)" in r.stdout, r.stdout


def test_describe_names_the_line(tmp_path):
    fake, env, _ = _pbs_site(tmp_path, extra=ACCOUNT + _directive("project"))
    d = site.describe(env)["account"]
    assert (d["value"], d["directive"], d["line"]) == ("grp_example", "project", "#PBS -P grp_example")
    fake, env, _ = _pbs_site(tmp_path / "b")
    d = site.describe(env)["account"]
    assert (d["value"], d["directive"], d["line"], d["source"]) == (None, "account", None, "no account set")
    env = _env(tmp_path / "c", site_text='[scheduler]\nbackend = "slurm"\n' + "\n" + ACCOUNT)
    d = site.describe(env)["account"]
    assert (d["value"], d["directive"], d["line"]) == ("grp_example", None, "#SBATCH -A grp_example")


@pytest.mark.parametrize("variant", VARIANTS)
def test_mace_site_check_account_item(tmp_path, variant):
    fake = FakePbs(tmp_path / "fp", variant)
    items, r = _check(tmp_path, _env(tmp_path, fake))
    assert (items["Account"]["status"], items["Account"]["detail"]) == (
        "ok", "no account line: the site's default applies"), items["Account"]   # ok, as skip was: no exit change
    items, r = _check(tmp_path, _env(tmp_path, fake, site_text=ACCOUNT + _directive("group_list")))
    assert (items["Account"]["status"], items["Account"]["detail"]) == (
        "ok", "#PBS -W group_list=grp_example (site.toml)"), items["Account"]
    items, r = _check(tmp_path, _env(tmp_path, fake, site_text=_directive("project")))
    if variant == "torque":
        # warned even when no name is set
        assert items["Account"]["status"] == "warn" and TORQUE_P in items["Account"]["detail"], items["Account"]
        assert items["Account"]["fix"] == "mace site set scheduler.pbs_account_directive account"
    else:
        assert (items["Account"]["status"], items["Account"]["detail"]) == (
            "ok", "no account line: the site's default applies"), items["Account"]


def test_mace_site_check_with_unreadable_settings_names_no_builtin_account(tmp_path):
    fake = FakePbs(tmp_path / "fp")
    items, r = _check(tmp_path, _env(tmp_path, fake, site_text='[slurm]\naccount = "a b"\n'))
    assert items["Settings"]["status"] == "fail", items["Settings"]
    assert (items["Account"]["status"], items["Account"]["detail"]) == (
        "ok", "no account line: the site's default applies"), items["Account"]
    assert not contains_private(r.stdout, ACCOUNT_ONLY)


# ------------------------------------------------------------------ MCP: job_submit's preview (the GUI submit path)
# the preview's keys at the base (mace/mcp_server/tools/jobs.py job_submit, acd034958): SLURM and the local queue
# keep exactly these
BASE_PREVIEW_KEYS = {"folder", "decks", "code", "commands", "existing_outputs_overwritten", "existing_job_scripts",
                     "scheduler", "scheduler_available", "slurm_available"}
MCP_DECK = "mat\nCRYSTAL\n0 0 0\n225\n5.64\n2\n11 0 0 0\n17 .5 .5 .5\nEND\n"


def _mcp_preview(root, env):
    from test_mcp_server import Client
    c = Client(root, "--transport", "builtin", env=env)
    c.initialize()
    try:
        (root / "mat.d12").write_text(MCP_DECK)
        sc = c.call("job_submit", {"paths": ["mat.d12"]})["structuredContent"]
        tools = {t["name"]: t for t in c.request("tools/list")["result"]["tools"]}
    finally:
        assert c.close() == 0
    assert sc["confirmation_required"] is True, sc
    return sc["preview"], tools["job_submit"]["description"]


def test_mcp_preview_names_the_pbs_line(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    fake = FakePbs(tmp_path / "fp")
    preview, desc = _mcp_preview(root, _env(tmp_path, fake))
    assert preview["scheduler"] == "pbs"
    assert preview["account"] == {"value": None, "line": None, "directive": "account", "note": NOTE_A}
    assert "and the account line it would use" in desc
    assert fake.calls("qsub") == []
    root2 = tmp_path / "root2"
    root2.mkdir()
    preview, _ = _mcp_preview(root2, _env(tmp_path / "b", fake, site_text=ACCOUNT + _directive("project")))
    assert preview["account"] == {"value": "grp_example", "line": "#PBS -P grp_example", "directive": "project",
                                  "note": None}


def test_mcp_preview_on_slurm_and_the_local_queue_is_the_bases(tmp_path):
    from fake_slurm import FakeSlurm
    from test_mcp_codes import _queue_env
    # SLURM (the fake's tools first): the base's keys, and no scheduler call the base did not make (the preview
    # calls none: the fake's log stays empty)
    root = tmp_path / "root"
    root.mkdir()
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path)
    env.update({k: fake.env[k] for k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG")})
    env["PATH"] = f"{fake.bindir}:{env['PATH']}"
    env["MACE_GUI_TEST_HOOKS"] = "1"
    preview, _ = _mcp_preview(root, env)
    assert preview["scheduler"] == "slurm" and set(preview) == BASE_PREVIEW_KEYS, preview
    assert fake.calls() == []
    # MACE's local queue
    q = tmp_path / "lq"
    q.mkdir()
    root = q / "root"
    root.mkdir()
    preview, _ = _mcp_preview(root, _queue_env(q))
    assert preview["scheduler"] == "none" and set(preview) == BASE_PREVIEW_KEYS, preview
