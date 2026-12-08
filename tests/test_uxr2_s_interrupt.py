"""U-240, U-241: Ctrl-C, the end of the input and a closed pipe end ``mace`` with one line, never a traceback.

- Ctrl-C at a question: "mace <command>: canceled." on stderr, exit status 130 (as the signal's own status).
- The end of the input at a question (``< /dev/null``): "mace <command>: the input ended before every question
  was answered." on stderr, exit status 2 (S-20f). A flow that already answers the end of the input in one
  sentence keeps its own (``mace opt2d12``: "the input ended at ..."). ``mace submit`` on a folder of
  ``.d12`` and ``.d3`` decks with no answer says so in one line (no leading empty line) and ends with 2.
- Another ``EOFError`` (a cut ``.xz`` file) is not taken for the end of the input.
- A closed pipe (``mace ... | head -1``): no traceback, exit status 0 (S-20f).

Every case runs ``mace_cli`` as a subprocess: a pseudo-terminal for Ctrl-C, ``/dev/null`` for the end of the
input, a shell pipe for the closed pipe.
"""
import lzma
import os
import pty
import select
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

SUITE = REPO_ROOT / "examples" / "suite"
SOD = SUITE / "1-porous" / "SOD"


def _folder(tmp_path, name, *files):
    d = tmp_path / name
    d.mkdir()
    for f in files:
        if f.suffix == ".xz":
            (d / f.stem).write_bytes(lzma.decompress(f.read_bytes()))
        else:
            shutil.copy(f, d / f.name)
    return d


def _env(tmp_path):
    return mace_env(tmp_path, MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", USER="tester", COLUMNS="80")


def _at_question(buf):
    """True when the terminal's last line is a question waiting for its answer."""
    last = buf.decode(errors="replace").replace("\r", "").split("\n")[-1]
    return last.rstrip() != last and last.rstrip().endswith((":", "]", "?"))


def _interrupt_at_question(tmp_path, cwd, *args, limit=300):
    """Run mace under a pseudo-terminal, send SIGINT at its first question; (status, terminal text, stderr)."""
    master, slave = pty.openpty()
    p = subprocess.Popen([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=_env(tmp_path),
                         stdin=slave, stdout=slave, stderr=subprocess.PIPE)
    os.close(slave)
    buf = b""
    t0 = last = time.time()
    try:
        while time.time() - t0 < limit and p.poll() is None:
            ready, _, _ = select.select([master], [], [], 0.5)
            if ready:
                try:
                    chunk = os.read(master, 65536)
                except OSError:
                    break
                buf += chunk
                last = time.time()
            elif _at_question(buf) or (buf and time.time() - last > 8):   # a question, or waiting for one
                break
        assert p.poll() is None and buf, buf.decode(errors="replace")[-2000:]
        os.kill(p.pid, signal.SIGINT)
        err = p.stderr.read().decode(errors="replace")
        status = p.wait(120)
    finally:
        if p.poll() is None:
            p.kill()
        try:
            while select.select([master], [], [], 0.2)[0]:
                chunk = os.read(master, 65536)
                if not chunk:
                    break
                buf += chunk
        except OSError:
            pass
        os.close(master)
    return status, buf.decode(errors="replace"), err


def _run(tmp_path, cwd, *args):
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=_env(tmp_path),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    return p


@pytest.mark.parametrize("command, files", [
    (["convert"], [SOD / "structure" / "SOD.cif"]),
    (["opt2d12"], [SOD / "OPT" / "SOD_opt.out.xz"]),
    (["convert", "--code", "qe", "SOD.cif"], [SOD / "structure" / "SOD.cif"]),
], ids=["convert", "opt2d12", "convert-qe"])
def test_ctrl_c_at_a_question_ends_with_one_line_and_130(tmp_path, command, files):
    if command[0] == "convert":
        pytest.importorskip("ase")          # a CIF is read through ASE (an interpreter without it has no convert)
    work = _folder(tmp_path, "work", *files)
    status, terminal, err = _interrupt_at_question(tmp_path, work, *command)
    assert status == 130, (status, err[-3000:])
    assert "Traceback" not in err + terminal, err[-3000:]
    # the question itself may be on stderr (Python writes a prompt there when stdin and stdout are a terminal):
    # the sentence is a line of its own after it
    assert err.splitlines()[-1] == f"mace {command[0]}: canceled.", err[-3000:]
    assert all(line.rstrip().endswith((":", "]", "?")) for line in err.splitlines()[:-1] if line.strip()), err


@pytest.mark.parametrize("command, files", [
    (["plotting"], [SOD / "DOSS" / "SOD_doss.DOSS.DAT.xz"]),
    (["workflow", "--interactive"], []),
], ids=["plotting", "workflow-interactive"])
def test_the_end_of_the_input_at_a_question_ends_with_one_line_and_2(tmp_path, command, files):
    work = _folder(tmp_path, "work", *files)
    p = _run(tmp_path, work, *command)
    assert "Traceback" not in p.stderr, p.stderr[-3000:]
    assert p.stderr.strip().splitlines()[-1:] == [
        f"mace {command[0]}: the input ended before every question was answered."], p.stderr[-3000:]
    assert p.returncode == 2, (p.returncode, p.stderr[-3000:])


def test_a_flow_that_names_its_question_keeps_its_own_sentence(tmp_path):
    work = _folder(tmp_path, "work", SOD / "OPT" / "SOD_opt.out.xz")
    p = _run(tmp_path, work, "opt2d12")
    assert p.returncode == 2, p.stderr[-3000:]
    assert "Traceback" not in p.stderr
    assert p.stderr.strip().splitlines()[-1].startswith('mace opt2d12: the input ended at "'), p.stderr[-3000:]


def test_opt2d3_without_input_ends_without_a_traceback(tmp_path):
    work = _folder(tmp_path, "work", SOD / "OPT" / "SOD_opt.out.xz")
    p = _run(tmp_path, work, "opt2d3", "-t", "COOP")
    assert "Traceback" not in p.stderr, p.stderr[-3000:]
    assert p.returncode in (1, 2), p.stderr[-3000:]


def test_a_mixed_folder_with_no_answer_says_so_in_one_line_and_ends_with_2(tmp_path):
    work = _folder(tmp_path, "work", SOD / "OPT" / "SOD_opt.d12", SOD / "DOSS" / "SOD_doss.d3")
    p = _run(tmp_path, work, "submit", "--nosubmit", ".")
    lines = p.stderr.splitlines()
    assert lines and lines[0].strip(), p.stderr        # no empty first line
    assert len([x for x in lines if x.strip()]) == 1, p.stderr
    assert "No answer given (stdin is empty), so nothing was submitted." in p.stderr
    assert p.returncode == 2, (p.returncode, p.stderr)
    assert not list(work.glob("*.sh")), sorted(x.name for x in work.iterdir())


def test_a_cut_compressed_output_is_not_taken_for_the_end_of_the_input(tmp_path):
    work = _folder(tmp_path, "work")
    data = (SOD / "OPT" / "SOD_opt.out.xz").read_bytes()
    (work / "SOD_cut.out.xz").write_bytes(data[: len(data) // 2])
    p = _run(tmp_path, work, "analyze", "--convergence", "SOD_cut.out.xz")
    assert "before every question was answered" not in p.stderr, p.stderr
    assert "canceled" not in p.stderr, p.stderr


def _piped(tmp_path, cwd, command):
    p = subprocess.run(f'"{sys.executable}" "{MACE_CLI}" --no-banner {command} | head -1; '
                       'echo "status=${PIPESTATUS[0]}"', shell=True, executable="/bin/bash", cwd=str(cwd),
                       env=_env(tmp_path), capture_output=True, text=True, timeout=600)
    return p


@pytest.mark.parametrize("command", ["completion -d many --detailed", "help"])
def test_a_closed_pipe_ends_quietly_with_0(tmp_path, command):
    work = _folder(tmp_path, "work")
    many = work / "many"
    many.mkdir()
    for k in range(2000):          # 2,000 small outputs: the listing passes the pipe's buffer
        (many / f"m{k:04d}_opt.out").write_text(" CRYSTAL23\n OPTGEOM\n")
    p = _piped(tmp_path, work, command)
    assert "Traceback" not in p.stderr and "BrokenPipeError" not in p.stderr, p.stderr[-3000:]
    assert p.stderr.strip() == "", p.stderr[-3000:]
    assert p.stdout.strip().splitlines()[-1] == "status=0", p.stdout[-2000:]
