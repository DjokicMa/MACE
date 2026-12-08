"""PX-ACCT stage 2, session 2.3: ask once and remember (brief section 9, section 13 Q1).

With more than one SLURM account here and none chosen, MACE asks once, in a terminal, which account job scripts
name: the SLURM default first and preselected (or, where the site lists its open accounts in
``[slurm] general_accounts`` and exactly one of the user's accounts is not open, that one: ``site.proposal``),
the open ones marked "(open)", and a last choice "no account line". The answer is the user's own
``[slurm] account`` in site.toml (``""`` for no line), written by the editor ``mace site set`` uses, so every
route reads it the same way. Nothing is asked without a terminal (pipes, ``--yes``, CI, MCP, a workflow callback,
inside a job), with ``MACE_SITE_CONFIG=none`` (nothing to remember: NOTE_SEVERAL instead), with
``detect_account = false``, with one account, or where accounting cannot be read.

The association shapes are tests/data/slurm/assoc_*.json (placeholder names; see tests/test_px_acct_detect.py).
Terminal cases run ``mace_cli`` on a pseudo-terminal; every answer is written to it before the run, as a user
typing ahead would.
"""
import json
import os
import re
import select
import subprocess
import sys
import time
from pathlib import Path

import pytest

from fake_slurm import FakeSlurm
from test_array_default_path_golden import SP_D12
from test_site_generic_cluster import OTHER_HOST
from test_site_jobscript import MACE_CLI, _deck, _env, _mace

from mace.submission import site

DATA = Path(__file__).resolve().parent / "data" / "slurm"
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")
SEVERAL = "you have several SLURM accounts here"
HEAD = "MACE: you have more than one SLURM account here. Which should your job scripts name?"

pytestmark = pytest.mark.account_detect


@pytest.fixture(autouse=True)
def _fresh():
    for memo in (site._MEMO, site._SLURM_MEMO, site._SAID):
        memo.clear()
    yield
    for memo in (site._MEMO, site._SLURM_MEMO, site._SAID):
        memo.clear()


def _cluster(tmp, shape="open_one_buyin", toml=None, **extra):
    """(env, fake): a SLURM login node of the cluster testcluster where the user tester has the recorded shape
    (default: open_q the default, site_q and lab_q: three accounts, the default first)."""
    sh = json.loads((DATA / f"assoc_{shape}.json").read_text())
    state = {"assoc": sh["assoc"], "cluster_name": "testcluster"}
    if sh["default_account"]:
        state["default_account"] = sh["default_account"]
    fake = FakeSlurm(tmp / "fs", state)
    env = _env(tmp, PATH=fake.env["PATH"], FAKE_SLURM_STATE=fake.env["FAKE_SLURM_STATE"],
               FAKE_SLURM_LOG=fake.env["FAKE_SLURM_LOG"], MACE_HOSTNAME=OTHER_HOST, **extra)
    for k in ("MACE_ACCOUNT_DETECT", "CI"):
        if k not in extra:
            env.pop(k, None)
    if toml is not None:
        _site_toml(tmp).parent.mkdir(parents=True, exist_ok=True)
        _site_toml(tmp).write_text(toml)
    return env, fake


def _site_toml(tmp):
    return tmp / "xdg" / "mace" / "site.toml"


def _account_lines(tmp):
    """The site.toml's account lines as ``account = "<value>"`` (the editor keeps the commented file's alignment
    and comment, mace site --init's form)."""
    p = _site_toml(tmp)
    lines = p.read_text().splitlines() if p.is_file() else []
    return [f"account = {m.group(1)}" for m in (re.match(r'account\s*=\s*("[^"]*")', l) for l in lines) if m]


def _pty(cwd, env, args, answers="", timeout=240):
    """(rc, output) of mace_cli on a pseudo-terminal (stdin, stdout and stderr), ``answers`` typed ahead."""
    import pty
    master, slave = pty.openpty()
    p = subprocess.Popen([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=cwd, env=env,
                         stdin=slave, stdout=slave, stderr=slave, close_fds=True)
    os.close(slave)
    if answers:
        os.write(master, answers.encode())
    chunks, end = [], time.time() + timeout
    try:
        while time.time() < end:
            ready, _, _ = select.select([master], [], [], 0.5)
            if ready:
                try:
                    data = os.read(master, 65536)
                except OSError:                 # EIO: the child closed the terminal
                    break
                if not data:
                    break
                chunks.append(data)
            elif p.poll() is not None:
                break
        else:
            p.kill()
            pytest.fail("mace_cli did not finish on the terminal:\n" + b"".join(chunks).decode(errors="replace"))
        rc = p.wait(timeout=60)
    finally:
        os.close(master)
    return rc, ANSI.sub("", b"".join(chunks).decode(errors="replace").replace("\r\n", "\n"))


def _decks(tmp):
    d = tmp / "decks"
    _deck(d, "m.d12", SP_D12)
    return d


def _a_lines(text):
    return [l for l in text.splitlines() if "#SBATCH -A" in l or "--account" in l]


# ---------------------------------------------------------------- the proposal (section 13 Q1 (b))
@pytest.mark.parametrize("accounts,default,general,want", [
    (["lab_q", "open_q"], "lab_q", [], "lab_q"),                                   # nothing listed: the default
    (["open_q", "site_q", "lab_q"], "open_q", [], "open_q"),
    (["open_q", "site_q", "lab_q"], "open_q", ["open_q", "site_q"], "lab_q"),       # one account beyond the open
    (["open_q", "site_q", "lab_q", "lab_q_long"], "open_q", ["open_q", "site_q"], "open_q"),     # two beyond
    (["lab_q", "open_q", "site_q"], "lab_q", ["open_q", "site_q"], "lab_q"),        # the default is not open
    (["open_q", "site_q"], "open_q", ["open_q", "site_q"], "open_q"),              # none beyond
    (["site_q", "lab_q"], None, [], "site_q"),                                     # no default read: the first
])
def test_the_proposal(accounts, default, general, want):
    assert site.proposal(accounts, default, general) == want


# ---------------------------------------------------------------- when MACE asks (in process)
def _choice(env):
    return site.account_choice(site.load(env), env)


def test_the_choice_lists_the_default_first_and_the_open_ones(tmp_path):
    env, _ = _cluster(tmp_path)
    c = _choice(env)
    assert c["ask"] is True and c["proposal"] == "open_q"
    assert [(a["name"], a["default"], a["open"]) for a in c["accounts"]] == [
        ("open_q", True, False), ("lab_q", False, False), ("site_q", False, False)]
    env, _ = _cluster(tmp_path / "g", toml='[slurm]\ngeneral_accounts = ["open_q", "site_q"]\n')
    c = _choice(env)
    assert c["ask"] is True and c["proposal"] == "lab_q"
    assert [(a["name"], a["default"], a["open"]) for a in c["accounts"]] == [
        ("lab_q", False, False), ("open_q", True, True), ("site_q", False, True)]


@pytest.mark.parametrize("case", ["one account", "unreadable", "detect off", "site file none", "in a job",
                                  "set", "set none", "variable", "pbs"])
def test_no_question_where_section_9_says_none(tmp_path, case):
    shape, toml, extra = "open_one_buyin", None, {}
    if case == "one account":
        shape = "open_site"
        env, fake = _cluster(tmp_path, shape)
        fake.update(assoc=["open_q"])
    else:
        if case == "unreadable":
            shape = "unreadable"
        toml = {"detect off": "[slurm]\ndetect_account = false\n", "set": '[slurm]\naccount = "lab_q"\n',
                "set none": '[slurm]\naccount = ""\n', "pbs": '[scheduler]\nbackend = "pbs"\n'}.get(case)
        extra = {"site file none": {"MACE_SITE_CONFIG": "none"}, "in a job": {"SLURM_JOB_ID": "77"},
                 "variable": {"MACE_SLURM_ACCOUNT": "lab_q"}}.get(case, {})
        env, _ = _cluster(tmp_path, shape, toml=toml, **extra)
    c = _choice(env)
    assert c is None or c["ask"] is False, c


def test_no_question_where_the_site_file_cannot_be_written(tmp_path):
    ro = tmp_path / "ro"
    ro.mkdir()
    env, _ = _cluster(tmp_path, MACE_SITE_CONFIG=str(ro / "sub" / "site.toml"))
    ro.chmod(0o500)
    try:
        if os.access(ro, os.W_OK):                         # root ignores the mode
            pytest.skip("this user can write a read-only folder")
        c = _choice(env)
        assert c is not None and c["ask"] is False
    finally:
        ro.chmod(0o700)


# ---------------------------------------------------------------- CLI mace submit (not -i)
def test_cli_asks_once_and_enter_saves_the_default(tmp_path):
    env, fake = _cluster(tmp_path)
    d = _decks(tmp_path)
    rc, out = _pty(d, env, ["submit", "--nosubmit", "m.d12"], "\n")
    assert rc == 0, out[-3000:]
    assert out.count(HEAD) == 1
    assert "1) open_q" in out and "(your SLURM default)" in out and "4) no account line" in out
    assert "Account [1]:" in out
    assert 'Saved in ' in out and '([slurm] account = "open_q"). Change it with: mace site set slurm.account' in out
    assert SEVERAL not in out
    assert _account_lines(tmp_path) == ['account = "open_q"']
    assert _a_lines((d / "m.sh").read_text()) == ["#SBATCH -A open_q"]
    # the second submit asks nothing and keeps the site setting, with sacctmgr gone from the cluster
    (fake.bindir / "sacctmgr").unlink()
    (d / "m.sh").unlink()
    rc, out = _pty(d, env, ["submit", "--nosubmit", "m.d12"])
    assert rc == 0, out[-3000:]
    assert HEAD not in out and SEVERAL not in out
    assert "#SBATCH -A open_q" in (d / "m.sh").read_text()


@pytest.mark.parametrize("answers,stored,line", [("2\n", 'account = "lab_q"', "#SBATCH -A lab_q"),
                                                 ("site_q\n", 'account = "site_q"', "#SBATCH -A site_q"),
                                                 ("9\nnobody\n3\n", 'account = "site_q"', "#SBATCH -A site_q"),
                                                 ("4\n", 'account = ""', None)])
def test_cli_answers(tmp_path, answers, stored, line):
    env, _ = _cluster(tmp_path)
    d = _decks(tmp_path)
    rc, out = _pty(d, env, ["submit", "--nosubmit", "m.d12"], answers)
    assert rc == 0, out[-3000:]
    assert _account_lines(tmp_path) == [stored]
    text = (d / "m.sh").read_text()
    assert (line in text) if line else not _a_lines(text)
    assert SEVERAL not in out


def test_cli_proposes_the_one_account_beyond_the_open_ones(tmp_path):
    env, _ = _cluster(tmp_path, toml='[slurm]\ngeneral_accounts = ["open_q", "site_q"]\n')
    d = _decks(tmp_path)
    rc, out = _pty(d, env, ["submit", "--nosubmit", "m.d12"], "\n")
    assert rc == 0, out[-3000:]
    assert "1) lab_q\n" in out and "2) open_q       (your SLURM default, open)" in out
    assert "3) site_q       (open)" in out
    assert _account_lines(tmp_path) == ['account = "lab_q"']
    assert "#SBATCH -A lab_q" in (d / "m.sh").read_text()


def test_cli_end_of_input_saves_nothing(tmp_path):
    env, _ = _cluster(tmp_path)
    d = _decks(tmp_path)
    rc, out = _pty(d, env, ["submit", "--nosubmit", "m.d12"], "\x04")
    assert rc == 0, out[-3000:]
    assert out.count(HEAD) == 1 and _account_lines(tmp_path) == []
    assert not _a_lines((d / "m.sh").read_text())
    assert out.count(SEVERAL) == 1


# ---------------------------------------------------------------- never asked: the non-interactive matrix
@pytest.mark.parametrize("case", ["pipe", "yes", "ci", "in a job", "site file none", "detect off", "one account",
                                  "unreadable"])
def test_never_asked(tmp_path, case):
    shape = {"one account": "open_site", "unreadable": "unreadable"}.get(case, "open_one_buyin")
    toml = "[slurm]\ndetect_account = false\n" if case == "detect off" else None
    extra = {"ci": {"CI": "true"}, "in a job": {"SLURM_JOB_ID": "77"},
             "site file none": {"MACE_SITE_CONFIG": "none"}}.get(case, {})
    env, fake = _cluster(tmp_path, shape, toml=toml, **extra)
    if case == "one account":
        fake.update(assoc=["open_q"])
    d = _decks(tmp_path)
    args = ["submit", "--nosubmit"] + (["--yes"] if case == "yes" else []) + ["m.d12"]
    if case == "pipe":
        p = _mace(d, env, *args, stdin="\n\n\n")
        rc, out = p.returncode, p.stdout + p.stderr
    else:
        rc, out = _pty(d, env, args, "\n")
    assert rc == 0, out[-3000:]
    assert HEAD not in out and "Saved in" not in out
    assert not _a_lines((d / "m.sh").read_text())
    if case != "site file none":
        assert _account_lines(tmp_path) == [] and (case == "detect off" or not _site_toml(tmp_path).exists())
    several = case in ("pipe", "yes", "ci", "in a job", "site file none")
    assert out.count(SEVERAL) == (1 if several else 0), out[-3000:]


def test_mcp_submit_never_asks_and_says_the_note(tmp_path):
    from test_px_acct_plans import _mcp
    env, fake = _cluster(tmp_path, MACE_GUI_TEST_HOOKS="1")
    c = _mcp(tmp_path, env)
    try:
        r = c.call("job_submit", {"paths": ["mat.d12"], "confirm": True})
    finally:
        assert c.close() == 0
    text = json.dumps(r)
    assert SEVERAL in text and HEAD not in text
    assert not _site_toml(tmp_path).exists()
    scripts = [c["script_text"] for c in fake.calls("sbatch") if c.get("script_text")]
    assert scripts and not any(_a_lines(s) for s in scripts)


# ---------------------------------------------------------------- TUI: mace submit -i
TUI_ANSWERS = "y\n\n\n\n{account}\n{remember}\n\n"      # customize, cores, memory, walltime, Account, Remember, nodes


@pytest.mark.parametrize("account,remember,want,stored", [("", "", "open_q", ['account = "open_q"']),
                                                          ("3", "y", "site_q", ['account = "site_q"']),
                                                          ("lab_q", "n", "lab_q", []),
                                                          ("none", "", None, ['account = ""'])])
def test_tui_lists_the_accounts_in_the_account_answer(tmp_path, account, remember, want, stored):
    env, _ = _cluster(tmp_path)
    d = _decks(tmp_path)
    rc, out = _pty(d, env, ["submit", "-i", "--nosubmit", "m.d12"],
                   TUI_ANSWERS.format(account=account, remember=remember))
    assert rc == 0, out[-3000:]
    assert HEAD not in out
    assert "1) open_q" in out and "2) lab_q" in out and "3) site_q" in out
    assert "Account [open_q] (a number, a name, or none: no account line):" in out
    assert "Remember this for every job here? [Y/n]:" in out
    assert _account_lines(tmp_path) == stored
    text = (d / "m.sh").read_text()
    assert (f"#SBATCH -A {want}" in text) if want else not _a_lines(text)


def test_a_piped_116_answer_file_keeps_its_place_on_the_tui(tmp_path):
    """A 1.1.6 answer file (customize, cores, memory, walltime, account, node exclusion) piped into
    ``mace submit -i`` gives the same answers to the same questions: no list, no Remember question."""
    env, _ = _cluster(tmp_path)
    d = _decks(tmp_path)
    p = _mace(d, env, "submit", "-i", "--nosubmit", "m.d12", stdin="y\n8\n3G\n2:00:00\nlab_q\nn\n")
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-3000:]
    assert "Remember this" not in out and "1) open_q" not in out
    assert "Account [(your SLURM default account, open_q)] (none: no account line):" in out
    text = (d / "m.sh").read_text()
    for line in ("#SBATCH -A lab_q", "#SBATCH --ntasks=8", "#SBATCH --mem-per-cpu=3G", "#SBATCH -t 2:00:00"):
        assert line in text.splitlines(), line
    assert _account_lines(tmp_path) == []


# ---------------------------------------------------------------- TUI: the planner's resource editor
def _editor(monkeypatch, env, answers, terminal):
    from mace.workflow import planner_resources
    for k in list(os.environ):
        if k.startswith(("SLURM_", "MACE_SLURM_")) or k in ("CI", "MACE_SITE_CONFIG"):
            monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(site, "_terminal", lambda: terminal)
    prompts, it = [], iter(answers)
    monkeypatch.setattr("builtins.input", lambda p="": prompts.append(p) or next(it))
    ed = object.__new__(planner_resources.PlannerResourcesMixin)
    ed.get_safe_integer_input = lambda prompt, default, **_: default
    ed.get_safe_memory_input = lambda prompt, default, **_: default
    ed.get_safe_walltime_input = lambda prompt, default, **_: default
    res = ed.get_custom_resources({"ntasks": 32, "memory_per_cpu": "5G", "walltime": "1:00:00"}, "SP")
    return res, prompts


def test_planner_lists_the_accounts_and_remembers(tmp_path, monkeypatch, capsys):
    env, _ = _cluster(tmp_path)
    res, prompts = _editor(monkeypatch, env, ["", ""], True)
    assert res["account"] == "open_q" and res["account_source"] == "set"
    assert prompts == ["          Account [open_q] (a number, a name, or none: no account line): ",
                       "          Remember this for every job here? [Y/n]: "]
    out = capsys.readouterr().out
    assert "1) open_q" in out and "3) site_q" in out
    assert _account_lines(tmp_path) == ['account = "open_q"']


def test_planner_piped_keeps_the_116_question(tmp_path, monkeypatch):
    env, _ = _cluster(tmp_path)
    res, prompts = _editor(monkeypatch, env, ["lab_q"], False)
    assert res["account"] == "lab_q" and res["account_source"] == "set"
    assert prompts == ["          Account [(your SLURM default account, open_q)] (none: no account line): "]
    assert _account_lines(tmp_path) == []


# ---------------------------------------------------------------- parity: one answer, every route
def test_after_an_answer_every_route_shows_the_same_account(tmp_path):
    env, _ = _cluster(tmp_path)
    d = _decks(tmp_path)
    rc, out = _pty(d, env, ["submit", "--nosubmit", "m.d12"], "2\n")
    assert rc == 0, out[-3000:]
    shown = _mace(d, env, "site")
    line = [l for l in shown.stdout.splitlines() if l.strip().startswith("Account")]
    assert line and "lab_q" in line[0], shown.stdout
    desc = json.loads(_mace(d, env, "site", "--json").stdout)
    assert desc["account"]["value"] == "lab_q" and desc["account"]["choice"]["ask"] is False
    tui = _mace(d, env, "submit", "-i", "--nosubmit", "m.d12", stdin="n\n")
    assert "• Account: lab_q" in tui.stdout, tui.stdout[-2000:]
    # the GUI's Settings page shows mace site's own text (site_routes.settings: site_cli.render of describe)
    from mace.gui import site_routes
    from mace.gui import submit as gui_submit
    old = gui_submit.submit_env
    gui_submit.submit_env = lambda: dict(env)
    try:
        gui = site_routes.settings(type("St", (), {"root_gen": 1, "network": False})())
    finally:
        gui_submit.submit_env = old
    assert line[0].strip() in gui["text"]


def test_the_gui_routes_command_stores_the_same_line(tmp_path):
    """The Settings chooser and the Submit dialog store through site/edit, which runs the CLI
    ``mace site set -- slurm.account <name>`` (site_routes.post): the same line as the terminal's answer."""
    env, _ = _cluster(tmp_path)
    p = _mace(tmp_path, env, "site", "set", "--", "slurm.account", "open_q")
    assert p.returncode == 0, p.stdout + p.stderr
    assert _account_lines(tmp_path) == ['account = "open_q"']


def test_describe_carries_the_choice_for_the_gui(tmp_path):
    env, _ = _cluster(tmp_path)
    acct = site.describe(env)["account"]
    assert acct["choice"]["ask"] is True and acct["choice"]["proposal"] == "open_q"
    assert [a["name"] for a in acct["choice"]["accounts"]] == ["open_q", "lab_q", "site_q"]
    assert acct["choice"]["none"] == "no account line (SLURM charges your default account)"
