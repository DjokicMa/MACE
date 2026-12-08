"""The terminal helpers: ui.wrap, ui.nearest and the color rule.

MACE's own lines broke in the middle of words and paths on an 80-column
terminal and continued at column 0 inside an indented block; a terminal with
no TERM got colored marks, and NO_COLOR kept the banner's bold. The helpers now
wrap a plain string for the terminal they write to (a pipe or a file is never
wrapped), and color and bold need stdout a terminal, NO_COLOR unset, TERM not
"dumb" and, on POSIX, TERM set.
"""
import io
import os
import re
import subprocess
import sys
import textwrap

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
ESC = "\x1b["
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the pty cases need a POSIX terminal")

PATH70 = "/scratch/a/very/long/project/folder/that/holds/the/runs/SOD_opt_ab.d12"
SENTENCE = ("The deck was written and the job script beside it names the module, "
            "the scratch folder and the number of ranks; the input file is "
            + PATH70 + " and the next step reads its output when the job ends.")
WORDS = ("The deck was written and the job script beside it names the module, the "
         "scratch folder and the number of ranks; the next step reads its output when "
         "the job ends, and the queue manager submits it.")


def _env(**extra):
    env = {k: v for k, v in os.environ.items()
           if k not in ("COLORTERM", "TERM", "NO_COLOR", "FORCE_COLOR", "MACE_HOME", "COLUMNS")}
    env.update(extra)
    return env


def _pty_run(argv, cols, env, cwd, stderr_file=None, stdout_pipe=False):
    """Run ``argv`` with a pty of ``cols`` columns as its stdout and stderr
    (stderr to ``stderr_file`` or stdout to a pipe when asked). Returns the
    terminal's text (\\r\\n made \\n), the piped stdout and the exit status."""
    import fcntl
    import pty
    import struct
    import termios
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 50, cols, 0, 0))
    err = open(stderr_file, "wb") if stderr_file else slave
    p = subprocess.Popen(argv, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE if stdout_pipe else slave, stderr=err,
                         cwd=cwd, env=env, start_new_session=True)
    os.close(slave)
    if stderr_file:
        err.close()
    chunks = []
    while True:
        try:
            chunk = os.read(master, 65536)
        except OSError:
            break
        if not chunk:
            break
        chunks.append(chunk)
    piped = p.stdout.read() if stdout_pipe else b""
    p.wait(timeout=120)
    os.close(master)
    text = b"".join(chunks).decode("utf-8", "replace").replace("\r\n", "\n")
    return text, piped.decode("utf-8", "replace"), p.returncode


def _mace(*args):
    return [sys.executable, str(MACE_CLI), "--no-banner", *args]


def _lines(text):
    return [ANSI.sub("", ln) for ln in text.splitlines() if ln.strip()]


# --- ui.wrap ---------------------------------------------------------------

def test_wrap_returns_text_unchanged_when_the_stream_is_not_a_terminal():
    from mace.utils import ui
    assert ui.wrap(SENTENCE, 4, stream=io.StringIO()) == SENTENCE
    code = ("import sys; from mace.utils import ui; s = 'word ' * 60; "
            "print(ui.wrap(s, 2) == s)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=REPO_ROOT, env=_env(), timeout=60)
    assert r.stdout.strip() == "True", r.stdout + r.stderr


def test_wrap_under_a_60_column_terminal_keeps_paths_whole():
    code = textwrap.dedent(f"""
        from mace.utils import ui
        print(ui.wrap({SENTENCE!r}, 4))
        """)
    text, _, status = _pty_run([sys.executable, "-c", code], 60, _env(), REPO_ROOT)
    lines = text.rstrip("\n").split("\n")
    assert status == 0 and len(lines) > 3, text
    assert max(len(ln) for ln in lines if PATH70 not in ln) <= 60, lines
    assert len(lines[0]) <= 56, lines            # the first line leaves room for a mark
    assert all(ln.startswith("    ") for ln in lines[1:]), lines
    assert "    " + PATH70 in lines, lines        # the path whole, on a line of its own
    assert " ".join(ln.strip() for ln in lines) == SENTENCE


def test_wrap_keeps_newlines_and_the_line_indent():
    from mace.utils import ui
    text = "Header line\n    k-point mesh: " + "word " * 20 + "end"
    out = ui.wrap(text, 0, 40).split("\n")
    assert out[0] == "Header line"
    assert all(len(ln) <= 40 for ln in out)
    assert all(ln.startswith("    ") for ln in out[1:]), out


def test_a_marked_first_line_fits_the_terminal_with_its_mark():
    code = textwrap.dedent(f"""
        from mace.utils import ui
        ui.configure(force_color=False)
        ui.warn({WORDS!r})
        ui.info({WORDS!r})
        """)
    text, _, status = _pty_run([sys.executable, "-c", code], 60, _env(TERM="xterm-256color"),
                               REPO_ROOT)
    lines = _lines(text)
    assert status == 0, text
    assert max(len(ln) for ln in lines) <= 60, lines
    first = [i for i, ln in enumerate(lines) if ln.startswith(("[WARN] ", "[i] "))]
    assert len(first) == 2, lines
    assert lines[first[0] + 1].startswith(" " * 7) and lines[first[1] + 1].startswith(" " * 4), lines


def test_stderr_to_a_file_is_not_wrapped(tmp_path):
    log = tmp_path / "err.log"
    _, _, status = _pty_run(_mace("manager", "--dry-run"), 60,
                            _env(TERM="xterm-256color", HOME=str(tmp_path)), tmp_path,
                            stderr_file=str(log))
    lines = [ln for ln in _lines(log.read_text(encoding="utf-8")) if "submitting." in ln
             or "mace manager:" in ln]
    assert status == 2
    assert len(lines) == 1 and "mace manager: there is no dry run;" in lines[0], lines
    assert len(lines[0]) > 60


def test_a_pipe_keeps_its_lines_and_the_terminal_lines_wrap(tmp_path):
    argv = _mace("manager", "--reserve", "5", "--status")
    env = _env(TERM="xterm-256color", HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path / "cfg"))
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    text, piped, _ = _pty_run(argv, 60, env, tmp_path / "a", stdout_pipe=True)
    plain = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=tmp_path / "b",
                           timeout=120)
    # stdout to a pipe: the same lines as a run with no terminal at all
    assert piped.replace("/a/", "/b/") == plain.stdout
    # stderr on the terminal: wrapped, the continuation lines under the text
    lines = _lines(text)
    warn = [i for i, ln in enumerate(lines) if "--reserve is ignored" in ln]
    assert warn, lines
    rest = lines[warn[0] + 1:warn[0] + 4]
    assert max(len(ln) for ln in lines[warn[0]:warn[0] + 4]) <= 60, lines
    assert all(ln.startswith(" " * 7) for ln in rest), lines     # under "[WARN] "
    assert "--max-jobs N too." in rest[-1], lines
    assert any("--max-jobs N too." in ln for ln in plain.stderr.splitlines()
               if "--reserve is ignored" in ln), plain.stderr


@pytest.mark.parametrize("cmd", [("codes",), ("site",)])
def test_piped_output_does_not_depend_on_the_terminal_width(tmp_path, cmd):
    runs = []
    for cols in ("40", "200"):
        r = subprocess.run(_mace(*cmd), capture_output=True, text=True, timeout=120, cwd=tmp_path,
                           env=_env(COLUMNS=cols, HOME=str(tmp_path),
                                    XDG_CONFIG_HOME=str(tmp_path / "cfg")))
        assert r.returncode == 0, r.stderr
        runs.append((r.stdout, r.stderr))
    assert runs[0] == runs[1]
    assert max(len(ln) for ln in runs[0][0].splitlines()) > 40


# --- the color rule ----------------------------------------------------------

def _color_ok_under_pty(env):
    code = "from mace.utils import ui; print('COLOR', ui._CAPS.color_ok)"
    text, _, _ = _pty_run([sys.executable, "-c", code], 80, env, REPO_ROOT)
    return text


def test_no_term_on_a_posix_terminal_means_no_color():
    pytest.importorskip("rich")
    assert "COLOR False" in _color_ok_under_pty(_env())
    assert "COLOR True" in _color_ok_under_pty(_env(TERM="xterm-256color"))


def test_a_marked_error_has_no_color_without_term(tmp_path):
    text, _, status = _pty_run(_mace("manager", "--dry-run"), 80, _env(HOME=str(tmp_path)),
                               tmp_path)
    assert status == 2 and "there is no dry run" in text, text
    assert ESC not in text, repr(text)


def test_windows_has_no_term_and_still_gets_color(monkeypatch):
    pytest.importorskip("rich")
    from mace.utils import ui
    caps = ui._Caps()
    caps.force_tty = True
    monkeypatch.delenv("TERM", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert caps.color_ok is False
    monkeypatch.setattr(os, "name", "nt")
    assert caps.color_ok is True


def test_no_color_wins_over_force_color(monkeypatch):
    from mace.utils import ui
    caps = ui._Caps()
    caps.force_color = True
    monkeypatch.setenv("NO_COLOR", "1")
    assert caps.color_ok is False


@pytest.mark.parametrize("extra", [{"NO_COLOR": "1", "TERM": "xterm-256color"}, {}])
def test_the_static_banner_has_no_bold_without_color(tmp_path, extra):
    pytest.importorskip("rich")
    argv = [sys.executable, str(MACE_CLI)]
    text, _, _ = _pty_run(argv, 100, _env(HOME=str(tmp_path), **extra), tmp_path)
    assert "Mendoza Automated CRYSTAL Engine" in text, text
    assert ESC not in text, repr(text[:400])


# --- ui.nearest -------------------------------------------------------------

def test_nearest_names_the_close_choices():
    from mace.utils import ui
    assert ui.nearest("convrt", ["convert", "codes", "calc"]) == ["convert"]
    assert ui.nearest("zzzz", ["convert", "codes", "calc"]) == []
    assert ui.nearest("cod", ["codes", "code", "cd", "calc"], n=2) == ["code", "cd"]
