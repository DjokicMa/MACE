"""U-414 and U-249: the listings of ``mace mlip list``, ``mace calc list`` and ``mace tau estimate`` (UXR2-ad rows
4 and 10).

- A status is printed in words ("needs setup", "import failed", "probe timed out", "wrong file hash", "Python too
  old"); ``--json`` keeps the ids.
- A "next:" hint is printed one step per line ("then ..." under it).
- On a terminal the lines are wrapped to its width (a word is never broken); piped output is not wrapped.

Every case runs ``mace_cli`` as a subprocess (the terminal: a pseudo-terminal of 60 columns) with no ML
environment set up.
"""
import json
import os
import select
import subprocess
import sys

import pytest

from helpers import MACE_CLI, mace_env

SETUP_STEPS = ["      next: set up an ML environment: mace mlip install",
               "            or record one you made: mace mlip setup --python DIR/bin/python",
               "            then mace mlip fetch acesuit-mace-mpa-0-medium"]


def _env(tmp_path):
    env = mace_env(tmp_path, MACE_SITE_CONFIG="none", USER="tester")
    for k in ("COLUMNS", "MACE_MLIP_PYTHON", "MACE_MLIP_PYTHON_FAIRCHEM"):
        env.pop(k, None)
    return env


def _mace(tmp_path, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(tmp_path),
                          env=_env(tmp_path), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)


def _on_a_terminal(tmp_path, cols, *args):
    import fcntl
    import pty
    import struct
    import termios
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, cols, 0, 0))
    env = dict(_env(tmp_path), TERM="dumb")
    p = subprocess.Popen([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(tmp_path), env=env,
                         stdin=slave, stdout=slave, stderr=slave, close_fds=True)
    os.close(slave)
    buf = b""
    while True:
        ready, _, _ = select.select([master], [], [], 600)
        if not ready:
            break
        try:
            chunk = os.read(master, 65536)
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
    assert p.wait(timeout=600) == 0
    os.close(master)
    return buf.decode("utf-8", "replace").replace("\r\n", "\n")


def _too_wide(text, cols):
    # a line may pass the width only when it is one word after its indentation (a word is never broken)
    return [ln for ln in text.split("\n") if len(ln) > cols and " " in ln.strip()]


def test_mlip_list_says_the_status_in_words_and_one_step_per_line(tmp_path):
    p = _mace(tmp_path, "mlip", "list")
    assert p.returncode == 0, p.stderr
    lines = p.stdout.split("\n")
    assert "      status: needs setup - no ML environment is set up" in lines, p.stdout
    assert "needs_setup" not in p.stdout
    i = lines.index(SETUP_STEPS[0])
    assert lines[i:i + 3] == SETUP_STEPS, p.stdout
    q = _mace(tmp_path, "mlip", "list", "--json")
    assert {m["status"] for m in json.loads(q.stdout)["models"]} == {"needs_setup"}


def test_calc_list_prints_one_step_per_line(tmp_path):
    p = _mace(tmp_path, "calc", "list")
    assert p.returncode == 0, p.stderr
    lines = p.stdout.split("\n")
    steps = [s.replace("      ", "        ", 1) for s in SETUP_STEPS]
    steps[1:] = ["  " + s for s in SETUP_STEPS[1:]]
    i = lines.index(steps[0])
    assert lines[i:i + 3] == steps, p.stdout


def test_status_words():
    from mace.preopt import detect
    assert [detect.status_words(s) for s in ("needs_setup", "import_failed", "probe_timeout", "bad_hash",
                                             "unsupported_python", "ready")] == [
        "needs setup", "import failed", "probe timed out", "wrong file hash", "Python too old", "ready"]


@pytest.mark.parametrize("argv", [("mlip", "list"), ("calc", "list"),
                                  ("tau", "estimate", "--dim", "3", "--m-star", "0.26", "--e1", "9.5", "--c", "165")])
def test_listings_fit_a_terminal_and_are_not_wrapped_in_a_pipe(tmp_path, argv):
    shown = _on_a_terminal(tmp_path, 60, *argv)
    assert not _too_wide(shown, 60), shown
    piped = _mace(tmp_path, *argv).stdout
    assert any(len(ln) > 60 for ln in piped.split("\n")), piped     # the same text, not wrapped
