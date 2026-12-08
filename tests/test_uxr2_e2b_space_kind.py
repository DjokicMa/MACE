"""The home quota row of `quota -s -w` on an NFS home (``server:/home``) is the home space, in the GUI's Storage tab
and in `mace cluster quota` alike: one field (``space``) set by ``research.annotate``, read by both.

Before, the label was matched only as a whole (``home...``), so the row of a site whose quota tool names the NFS
export was filed under "Other" (the Storage tab's heading for no space) and had no Type in `mace cluster quota`."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mace.cluster import cli, quotas, research

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "cluster"))
from cluster_fixtures import MACE_CLI, QUOTA_SW, REPO_ROOT  # noqa: E402

PLAIN = HERE / "fixtures" / "hpcc" / "quota_plain.txt"     # a plain `quota` whose long label wraps its numbers


class Cfg:
    def __init__(self, root):
        self.v = {"research_roots": [str(root)], "research_paths": []}

    def get(self, table, key):
        assert table == "quota"
        return self.v[key]


@pytest.fixture(autouse=True)
def own_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")


@pytest.mark.parametrize("text", [QUOTA_SW, PLAIN.read_text()], ids=["quota-s-w", "plain-wrapped"])
def test_the_nfs_home_row_is_home(tmp_path, text):
    rows = quotas.quota_parser(text)
    assert len(rows) == 1 and rows[0]["label"].endswith(":/home") and rows[0]["kind"] == "quota"
    research.annotate(rows, Cfg(tmp_path / "no-research"), scratch=[], groups=[])
    assert rows[0]["space"] == "home", rows[0]
    assert rows[0]["path"] == os.path.expanduser("~")


@pytest.mark.parametrize("label, kind", [
    ("nfs-server.example:/home", "home"), ("nfs-server.example:/export/home/", "home"),
    ("nfs-server.example:/scratch", "scratch"), ("home (VAST)", "home"), ("scratch", "scratch"),
    ("nfs-server.example:/projects", ""), ("nfs-server.example:/home/group/data", ""),
    ("nfs-server.example:", ""), ("project_space", ""), ("", "")])
def test_space_kind(label, kind):
    assert research.space_kind(label) == kind


def test_the_cli_names_the_same_type(tmp_path):
    """`mace cluster quota` (the real CLI, a `quota` tool on PATH that prints the NFS form) types the row Home, as
    the Storage tab heads it."""
    tool = tmp_path / "bin"
    tool.mkdir()
    q = tool / "quota"
    q.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write({QUOTA_SW!r})\n")
    q.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM", "NO_COLOR")}
    env.update(PATH=f"{tool}:/usr/bin:/bin", XDG_CACHE_HOME=str(tmp_path / "c"), MACE_SITE_CONFIG="none",
               HOME=str(home), COLUMNS="200")
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "cluster", "quota"], env=env, cwd=str(REPO_ROOT),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    line = next(ln for ln in r.stdout.splitlines() if ln.startswith("nfs-server.example:/home"))
    assert line.split()[1] == "Home", r.stdout
    assert str(home) in line, r.stdout
    v = {"rows": [{**quotas.quota_parser(QUOTA_SW)[0], "space": "home", "path": str(home), "level": "ok"}],
         "warn_percent": 80, "critical_percent": 90, "warnings": [], "notes": [], "research": [], "sources": ["quota"]}
    assert cli.quota_text(v).splitlines()[1].split()[1] == "Home"
