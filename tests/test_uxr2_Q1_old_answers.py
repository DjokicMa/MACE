"""A MACE 1.1.6 `mace opt2d12` script never writes a deck with settings nobody asked for (Marcus, round 259).

Since the type question moved before "Use these exact settings for the new calculation?" (S-42), a 1.1.6 script that
answered n first (n, 2 OPT, 1 FULLOPTG, Enter, y, 0.25, 2, 3, 1, y, then Enter) on the suite's diamond optimization
wrote a deck of the same name with CELLONLY and TOLDEG 0.00003, TOLDEX 0.00012, TOLDEE 9 where 1.1.6 wrote FULLOPTG
with 0.0003, 0.0012, 7, exit status 0 and nothing said: the n was refused at the type question, the next line taken
for it, and every later answer landed on another question.

Now, with no terminal, a y or n at the type question is read as 1.1.6 read its first question (y: the parent's
settings and type; n: change the settings, the type next), with one line saying so, and a run in which any answer
is refused writes nothing and ends with exit status 2. The n-first script then reaches the target pressure that
1.1.6 did not ask (F456-92), which takes its "2" (meant for the method), and stops with exit status 2 and no deck.
At a terminal nothing changes: a wrong answer is asked again.

Every run is `mace_cli` as a subprocess on the suite's diamond optimization (tests/data/crystal17).
"""
import hashlib
import lzma
import os
import pty
import shutil
import subprocess
import sys

from helpers import REPO_ROOT

PARENT = REPO_ROOT / "tests" / "data" / "crystal17" / "2-dense-3d" / "diamond" / "OPT"
DECK = "diamond_opt_opt_B3LYP-D3_optimized.d12"
#: the deck MACE 1.1.6 wrote for the n-first and the y-first scripts (b2eb67b9e, the verifier's p92 run)
DECK_116_SHA256 = "4481a9c276406b6ca08bd49b7475dd804ecd94a7e5c7754a803a64fc143b773d"
#: the 1.1.6 answers, n first and y first, padded with Enter as the verifier's scripts were
N_FIRST = "n\n2\n1\n\ny\n0.25\n2\n3\n1\ny\n" + "\n" * 64
Y_FIRST = "y\n2\n" + "\n" * 64
#: the same request with the type answered first (F456-92's remedy)
TYPE_FIRST = "2\nn\n1\n\ny\n0.25\n0\nn\n2\n4\n1\ny\n" + "\n" * 64
NOTE_N = ('Note: "n" is read as MACE 1.1.6 read its first question ("Use these exact settings?"): '
          'the settings are changed; the calculation type is asked next.')
NOTE_Y = ('Note: "y" is read as MACE 1.1.6 read its first question ("Use these exact settings?"): '
          "the parent's settings and calculation type (OPT).")


def _env():
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_NO_BANNER="1", MACE_FOLDER_SETTINGS="none", COLUMNS="120")
    return env


def _parent(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    (work / "diamond_opt.out").write_bytes(lzma.open(PARENT / "diamond_opt.out.xz").read())
    shutil.copy(PARENT / "diamond_opt.d12", work / "diamond_opt.d12")
    (work / "diamond_opt.f9").write_text("x")
    return work


ARGS = ["opt2d12", "--out-file", "diamond_opt.out", "--d12-file", "diamond_opt.d12"]


def _opt2d12(work, answers):
    return subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), *ARGS], cwd=str(work), input=answers,
                          capture_output=True, text=True, env=_env(), timeout=300)


def _new_decks(work):
    return sorted(p.name for p in work.glob("*.d12") if p.name != "diamond_opt.d12")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_n_first_1_1_6_script_writes_no_deck_with_other_settings(tmp_path):
    work = _parent(tmp_path)
    proc = _opt2d12(work, N_FIRST)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 2, out[-3000:]
    assert _new_decks(work) == [], out[-3000:]
    assert NOTE_N in proc.stdout
    # read in step up to the question 1.1.6 did not ask: the target pressure takes the "2" meant for the method
    assert "Target pressure (GPa, 0 = none) [0]: " in proc.stdout
    assert proc.stderr.rstrip().endswith("nothing was written."), proc.stderr
    assert "Traceback" not in out


def test_the_y_first_1_1_6_script_gives_the_1_1_6_deck(tmp_path):
    work = _parent(tmp_path)
    proc = _opt2d12(work, Y_FIRST)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-3000:]
    assert _new_decks(work) == [DECK]
    assert _sha(work / DECK) == DECK_116_SHA256
    assert NOTE_Y in proc.stdout
    # 1.1.6 wrote the deck after the y: no question is asked after it
    assert "Select calculation type (default: 2): " in proc.stdout
    assert proc.stdout.count("(default: 2): ") == 1


def test_n_first_and_enter_for_the_rest_gives_the_deck_asked_for(tmp_path):
    work = _parent(tmp_path)
    proc = _opt2d12(work, "n\n2\n1\n" + "\n" * 64)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-3000:]
    assert NOTE_N in proc.stdout
    assert _new_decks(work) == [DECK]
    assert _sha(work / DECK) == DECK_116_SHA256


def test_the_type_first_answers_give_the_1_1_6_deck(tmp_path):
    work = _parent(tmp_path)
    proc = _opt2d12(work, TYPE_FIRST)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-3000:]
    assert _sha(work / DECK) == DECK_116_SHA256
    assert "1.1.6" not in proc.stdout


def test_on_an_80_column_terminal_the_note_is_wrapped(tmp_path):
    """The answers piped in, the output on an 80-column terminal (a pty): the note keeps to 80 columns."""
    import fcntl
    import struct
    import termios
    work = _parent(tmp_path)
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 80, 0, 0))
    proc = subprocess.Popen([sys.executable, str(REPO_ROOT / "mace_cli"), *ARGS], cwd=str(work),
                            stdin=subprocess.PIPE, stdout=slave, stderr=slave, env=dict(_env(), COLUMNS="80"))
    os.close(slave)
    proc.stdin.write(Y_FIRST.encode())
    proc.stdin.close()
    chunks = []
    while True:
        try:
            data = os.read(master, 65536)
        except OSError:
            break
        if not data:
            break
        chunks.append(data)
    assert proc.wait(timeout=300) == 0
    os.close(master)
    screen = b"".join(chunks).decode("utf-8", "replace").replace("\r", "")
    start = screen.index('Note: "y"')
    note = screen[start:screen.index("(OPT).", start) + len("(OPT).")]
    assert " ".join(note.split()) == NOTE_Y
    assert all(len(line) <= 80 for line in note.splitlines()), note


def _at_a_terminal(work, answers):
    """mace opt2d12 with a terminal on stdin (a pty) and stdout, stderr piped: the answers are typed ahead."""
    master, slave = pty.openpty()
    try:
        proc = subprocess.Popen([sys.executable, str(REPO_ROOT / "mace_cli"), *ARGS], cwd=str(work), stdin=slave,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=_env())
        os.close(slave)
        slave = None
        os.write(master, answers.encode())
        out, err = proc.communicate(timeout=300)
        return proc.returncode, out, err
    finally:
        if slave is not None:
            os.close(slave)
        os.close(master)


def test_a_terminal_asks_a_wrong_answer_again_and_writes_the_deck(tmp_path):
    work = _parent(tmp_path)
    # n at the type question is a wrong answer at a terminal (no 1.1.6 reading there), then the type-first answers
    rc, out, err = _at_a_terminal(work, "n\n2\nn\n1\n" + "\n" * 40)
    assert rc == 0, (out + err)[-3000:]
    assert "Invalid input. Please choose from: 1, 2, 3, 4, 5, 6, 7, 8" in out
    assert "1.1.6" not in out and "was refused" not in err
    assert _new_decks(work) == [DECK]
    assert "FULLOPTG" in (work / DECK).read_text().splitlines()
