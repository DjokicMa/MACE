"""A setup's plan shows the quota before anything is installed, whether or not the install comes near a limit.

- ``mlip_install.quota_lines`` gives one line with the space and the file use against the quota of the file system
  the setup writes to, and what the setup adds (its file count when it is known); where no quota can be read it says
  so in words; near a limit the warnings follow as added lines.
- The Builder's environment setups (``mace build setup pormake|mattergen``) and its asset setups (EPINET, Ketcher)
  print those lines in their plan: the CLI's plan and the GUI's plan are the same lines (the GUI asks the hook).
- Driven to the plan and declined: nothing is installed, downloaded or recorded.

The quota reader is stubbed with a ``quota -w`` table for the file system of the test's own folder (the parser's own
format, ``mlip_install.parse_quota``); the subprocess case reads whatever this computer answers.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from mace.preopt import mlip_install as mi

REPO = Path(__file__).resolve().parents[1]
LINE = re.compile(r"^Your quota on \S+: [\d.]+ (?:of [\d.]+ GB|GB \(no limit\)) and [\d,]+ (?:of [\d,]+ files|files \(no limit\)) "
                  r"used; this setup adds about [\d,.]+ MB(?: and [\d,]+ files)?\.$")
NONE = re.compile(r"^No quota could be read for \S.*: this setup adds about [\d,.]+ MB(?: and [\d,]+ files)?\.$")


def _table(path, used_kb, quota_kb, files, files_quota):
    src = mi._mount_source(Path(path))
    assert src, "no mount source for the test folder"
    return ("Disk quotas for user someone (uid 1000):\n"
            "     Filesystem  blocks   quota   limit   grace   files   quota   limit   grace\n"
            f"{src} {used_kb} {quota_kb} {quota_kb} {files} {files_quota} {files_quota}\n")


def test_the_quota_is_shown_at_low_use(tmp_path):
    lines = mi.quota_lines(tmp_path / "envs" / "pormake", 1100, 32000,
                           runner=lambda: _table(tmp_path, 12_300_000, 50_000_000, 812_345, 1_048_576))
    assert len(lines) == 1, lines
    assert LINE.match(lines[0]), lines[0]
    assert "12.3 of 50.0 GB and 812,345 of 1,048,576 files used" in lines[0]
    assert lines[0].endswith("this setup adds about 1,100 MB and 32,000 files.")


def test_near_the_limit_the_warnings_follow_the_line(tmp_path):
    lines = mi.quota_lines(tmp_path / "envs" / "pormake", 1100, 32000,
                           runner=lambda: _table(tmp_path, 44_000_000, 50_000_000, 1_000_000, 1_048_576))
    assert LINE.match(lines[0]), lines
    assert [x.split(" on ")[0] for x in lines[1:]] == ["Warning: the space quota", "Warning: the file quota"], lines


def test_no_quota_is_said_in_words(tmp_path):
    lines = mi.quota_lines(tmp_path / "ketcher", 32, None, runner=lambda: None)
    assert lines == [f"No quota could be read for {tmp_path}: this setup adds about 32 MB."], lines


def _hook_plan(monkeypatch, tmp_path, table):
    """The quota reader answers ``table`` for every hook (``quota_check``'s reader, which the plan's lines use)."""
    real = mi.quota_check
    monkeypatch.setattr(mi, "quota_check", lambda path, mb, files, runner=None: real(path, mb, files, runner=lambda: table))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


def test_the_asset_setups_show_the_quota_in_their_plan(monkeypatch, tmp_path):
    from mace.builder import frameworks, ketcher, licenses
    (tmp_path / "data").mkdir()
    _hook_plan(monkeypatch, tmp_path, _table(tmp_path / "data", 12_300_000, 50_000_000, 812_345, 1_048_576))
    for name, hook, kw in (("ketcher", ketcher.setup, {}), ("epinet", frameworks.setup_epinet, {"accept_academic": False})):
        out = []
        rc = hook(yes=False, tty=False, ask=None, out=out.append, **kw)
        text = "".join(out)
        assert rc == 2, (name, text)
        got = [x for x in text.splitlines() if x.startswith("Your quota on ")]
        assert len(got) == 1 and LINE.match(got[0]), (name, text)
        assert " files." not in got[0].split("adds about")[1], got                 # no file count is known in code
    assert licenses.acknowledgment("epinet") is None
    assert not [p for p in (tmp_path / "data").rglob("*") if p.is_file()], "a plan wrote a file"


def test_an_environment_setup_shows_the_quota_in_its_plan(monkeypatch, tmp_path):
    from mace.builder import envs
    (tmp_path / "data").mkdir()
    _hook_plan(monkeypatch, tmp_path, _table(tmp_path / "data", 44_000_000, 50_000_000, 1_000_000, 1_048_576))
    out = []
    rc = envs.setup("mattergen", yes=False, tty=False, ask=None, out=out.append)
    text = "".join(out)
    if "no Python" in text:
        pytest.skip("no Python new enough for the environment here")
    assert rc == 2, text
    lines = text.splitlines()
    i = next(k for k, x in enumerate(lines) if x.startswith("About 7,400 MB and 70,000 files once installed."))
    assert LINE.match(lines[i + 1]), lines[i:i + 4]
    assert lines[i + 2].startswith("Warning: the space quota") and lines[i + 3].startswith("Warning: the file quota"), lines
    assert not envs.env_dir("mattergen").exists()


def test_mace_build_setup_prints_the_quota_line_and_installs_nothing(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
    env.update(XDG_DATA_HOME=str(tmp_path / "data"), XDG_CONFIG_HOME=str(tmp_path / "config"), PYTHONPATH=str(REPO))
    r = subprocess.run([sys.executable, str(REPO / "mace_cli"), "build", "setup", "mattergen"], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    text = r.stdout + r.stderr
    if "no Python" in text:
        pytest.skip("no Python new enough for the environment here")
    assert r.returncode == 2, text
    assert "run it again with --yes to go ahead" in text, text
    assert [x for x in text.splitlines() if LINE.match(x) or NONE.match(x)], text
    assert not (tmp_path / "data" / "mace-tool" / "builder" / "envs" / "mattergen").exists()
