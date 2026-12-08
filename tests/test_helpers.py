"""Tests of tests/helpers.py and the isolated_dir fixture."""
import os
import re
import sys
from pathlib import Path

import pytest

import conftest
import helpers
import mace
from helpers import (MARKER_SOURCES, corpus_file, crystal_out, mace_env, minimal_env, new_isolated_dir,
                     require_corpus, run_mace)


@pytest.mark.parametrize("which", ["minimal", "mace"])
def test_version_runs(isolated_dir, which):
    env = minimal_env() if which == "minimal" else mace_env(isolated_dir)
    r = run_mace("--version", cwd=isolated_dir, env=env)
    assert r.returncode == 0, r.stderr
    assert f"MACE v{mace.__version__}" in r.stdout


def test_run_mace_requires_env(isolated_dir):
    with pytest.raises(TypeError):
        run_mace("--version", cwd=isolated_dir)


def test_envs_scrubbed(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/nonexistent")
    monkeypatch.setenv("MACE_HOME", "/x")
    assert "PYTHONPATH" not in minimal_env()
    env = mace_env(tmp_path)
    assert "PYTHONPATH" not in env and "MACE_HOME" not in env
    assert env["HOME"] == str(tmp_path / "home") and (tmp_path / "home").is_dir()
    assert env["MACE_SITE_GROUP_CONFIG"] == "none"
    assert env["COLORTERM"]
    assert env["MACE_QUEUE_STATE_DIR"] == os.environ["MACE_QUEUE_STATE_DIR"]
    assert mace_env(tmp_path, USER="tester")["USER"] == "tester"


def test_corpus_skips_without_it(tmp_path, monkeypatch):
    monkeypatch.setattr(helpers, "CORPUS", tmp_path / "missing")
    monkeypatch.setattr(conftest, "TEST_DATA", tmp_path / "missing")
    with pytest.raises(pytest.skip.Exception):
        require_corpus()
    with pytest.raises(pytest.skip.Exception):
        corpus_file("*.out")


def test_isolated_dir(isolated_dir, tmp_path):
    assert isolated_dir.parent == tmp_path
    assert os.listdir(tmp_path) == ["work"]
    assert os.listdir(isolated_dir) == []
    with pytest.raises(FileExistsError):
        new_isolated_dir(tmp_path)


def test_helpers_not_shadowed():
    assert Path(helpers.__file__).resolve() == Path(__file__).resolve().parent / "helpers.py"


def test_crystal_out_matches_marker_regexes():
    lines = crystal_out(opt_energy_au=-76.2).splitlines()
    for name, (_, rx) in MARKER_SOURCES.items():
        assert any(re.match(rx, ln) for ln in lines), name


def test_marker_regexes_match_real_lines():
    root = require_corpus()
    for name, (rel, rx) in MARKER_SOURCES.items():
        path = root / rel
        if not path.is_file():
            pytest.skip(f"{rel} not in the corpus")
        text = path.read_text(errors="ignore").splitlines()
        assert any(re.match(rx, ln) for ln in text), name
