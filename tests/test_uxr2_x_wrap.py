"""x's listings at 80 columns, and ``mace site set`` on a key that is not a setting.

``mace site set bogus.key 1`` printed one line of about 2,080 characters naming every key; it now names the three
nearest keys (``ui.nearest``) and the command that writes every key, exit status 2 as before. ``mace site``,
``mace site check``, ``mace codes`` and ``mace next --list`` printed lines of up to 367 characters on an 80-column
terminal; they now wrap to the terminal (``ui.wrap``), each continuation under its text. A pipe gets the lines
whole (``tests/test_uxr2_w1_ui.py`` pins that).
"""
import pytest

from test_cli_code_qe import child_env, mace
from test_cli_next import _qe_parent
from test_uxr2_w1_ui import _lines, _mace, _pty_run


def test_an_unknown_key_names_the_nearest(tmp_path):
    from mace.submission import site_edit
    from mace.utils import ui
    near = ui.nearest("slurm.acount", site_edit.valid_keys())
    assert near and near[0] == "slurm.account"
    r = mace(child_env(tmp_path), "site", "set", "slurm.acount", "x", cwd=tmp_path)
    assert r.returncode == 2
    assert r.stderr.splitlines() == ["mace site: 'slurm.acount' is not a site setting. Nearest: %s. mace site --init "
                                     "writes every key." % ", ".join(near)]
    r = mace(child_env(tmp_path), "site", "set", "bogus.key", "1", cwd=tmp_path)
    assert r.returncode == 2 and len(r.stderr) < 200, r.stderr
    assert r.stderr.startswith("mace site: 'bogus.key' is not a site setting.") and \
        r.stderr.rstrip().endswith(" mace site --init writes every key."), r.stderr


def _env80(tmp_path):
    env = child_env(tmp_path, MACE_VERSION_PROBE="0", MACE_MODULES_NO_PROFILE="1")
    for k in ("COLUMNS", "COLORTERM", "TERM", "NO_COLOR"):
        env.pop(k, None)
    return env


@pytest.mark.parametrize("args", [("codes",), ("site",), ("site", "check", "--no-sbatch")])
def test_listings_fit_80_columns(tmp_path, args):
    text, _, _ = _pty_run(_mace(*args), 80, _env80(tmp_path), str(tmp_path))
    lines = _lines(text)
    assert len(lines) > 5, text
    # a path longer than the room left stands alone on its line, unbroken
    assert all(len(ln) <= 80 or " " not in ln.strip() for ln in lines), [ln for ln in lines if len(ln) > 80]


def test_a_detail_whose_first_word_does_not_fit_starts_on_the_next_line(monkeypatch):
    """The check's lines at 80 columns whatever the interpreter's path: a detail whose first word (a path) does not
    fit after the item's text starts on the next line at the indent, alone there when it is longer than the room."""
    from mace.submission import site_check
    from mace.utils import ui
    monkeypatch.setattr(ui, "_terminal_columns", lambda stream: 80)
    path = "/" + "/".join(["a-rather-long-folder-name"] * 3) + "/bin/python"
    report = {"items": [{"item": "Completion Python", "status": "ok", "detail": path, "fix": ""},
                        {"item": "sbatch", "status": "ok", "detail": "found in PATH", "fix": ""}],
              "summary": {"ok": 2, "warn": 0, "fail": 0, "skip": 0}}
    lines = site_check.render(report)
    assert all(len(ln) <= 80 or " " not in ln.strip() for ln in lines), lines
    i = lines.index("  [ ok ] Completion Python")
    assert lines[i + 1] == " " * len("  [ ok ] Completion Python  ") + path, lines
    assert "  [ ok ] sbatch             found in PATH" in lines, lines


def test_next_list_fits_80_columns(tmp_path):
    out = _qe_parent(tmp_path)
    text, _, _ = _pty_run(_mace("next", "--list", str(out)), 80, _env80(tmp_path), str(tmp_path))
    lines = _lines(text)
    assert any("After an SP in CRYSTAL:" in ln for ln in lines), text
    assert max(len(ln) for ln in lines) <= 80, [ln for ln in lines if len(ln) > 80]
    i = next(i for i, ln in enumerate(lines) if "After an SP in CRYSTAL:" in ln)
    assert lines[i + 1].startswith(" " * len("    After an SP in CRYSTAL: ")), lines[i:i + 2]
