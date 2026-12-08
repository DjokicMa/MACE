"""U-249 (mace cluster's listing): ``mace cluster``'s overview lines wrap at the terminal's width (through
``mace.utils.ui.wrap``; a pipe gets them unchanged). Run under a pseudo-terminal 50 columns wide, on the cluster
tests' fake SLURM: the base printed "Usable partitions: general-long, general-long-gpu, general-short, group-a"
(72 columns) on one line."""
import fcntl
import os
import pty
import struct
import subprocess
import sys
import termios
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "cluster"))
from cluster_fixtures import MACE_CLI, REPO_ROOT, fake, own_cache  # noqa: E402,F401  (own_cache: autouse)


def _on_a_terminal(env, args, columns):
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, columns, 0, 0))
    p = subprocess.Popen([sys.executable, str(MACE_CLI), *args], stdout=slave, stderr=subprocess.PIPE,
                         stdin=subprocess.DEVNULL, env=env, cwd=str(REPO_ROOT))
    os.close(slave)
    chunks = []
    while True:
        try:
            data = os.read(master, 65536)
        except OSError:                      # EIO: the child closed the terminal
            break
        if not data:
            break
        chunks.append(data)
    os.close(master)
    err = p.stderr.read().decode()
    assert p.wait(timeout=120) == 0, err
    return b"".join(chunks).decode().replace("\r\n", "\n")


def test_overview_lines_wrap_at_50_columns(tmp_path):
    fs = fake(tmp_path)
    env = {k: v for k, v in fs.env.items() if k != "COLUMNS"}
    out = _on_a_terminal(env, ["cluster"], 50)
    assert "Usable partitions: general-long," in out, out
    assert "group-a" in out, out
    assert max(len(line) for line in out.splitlines()) <= 50, out
