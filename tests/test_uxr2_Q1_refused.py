"""A piped run in which any answer was refused writes nothing and ends with exit status 2 (Marcus, round 259).

Before: a refused answer was asked again and the next piped line taken for it; unless three answers in a row were
refused (the stop of S-20f), every later answer could land on another question and the run wrote a deck, and its
saved answers, with exit status 0. Now `mace convert`, `mace opt2d12` and `mace opt2d3` keep every answer refused
with no terminal and, before the first file the run would write, print one line per refused answer (its place in
the input, the answer, the question) and one line saying nothing was written, and end with exit status 2. An
accepted blank (Enter for the default) is not a refusal. The three-in-a-row stop and the end-of-input stop are as
they were.

Every run is `mace_cli` as a subprocess on the suite's diamond files.
"""
import lzma
import os
import shutil
import subprocess
import sys

import pytest

from helpers import REPO_ROOT

DIAMOND = REPO_ROOT / "tests" / "data" / "crystal17" / "2-dense-3d" / "diamond"
CIF = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
ENTER = "\n" * 30


def _env():
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_NO_BANNER="1", MACE_FOLDER_SETTINGS="none", COLUMNS="120")
    return env


def _mace(work, args, answers):
    return subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), *args], cwd=str(work), input=answers,
                          capture_output=True, text=True, env=_env(), timeout=300)


def _folder(tmp_path, kind):
    work = tmp_path / kind
    work.mkdir()
    if kind == "cif":
        pytest.importorskip("ase", reason="mace convert reads the CIF with ase")
        shutil.copy(CIF, work / CIF.name)
    else:
        stem = "diamond_opt" if kind == "opt" else "diamond_sp"
        src = DIAMOND / ("OPT" if kind == "opt" else "SP")
        (work / f"{stem}.out").write_bytes(lzma.open(src / f"{stem}.out.xz").read())
        shutil.copy(src / f"{stem}.d12", work / f"{stem}.d12")
        (work / f"{stem}.f9").write_text("x")
    return work


OPT2D12 = ["opt2d12", "--out-file", "diamond_opt.out", "--d12-file", "diamond_opt.d12"]
OPT2D3 = ["opt2d3", "--input", "diamond_sp.out"]


def _stopped(proc, command, refused):
    """exit status 2, no traceback, and on stderr one line per refused answer, then the closing line"""
    out = proc.stdout + proc.stderr
    assert proc.returncode == 2, out[-3000:]
    assert "Traceback" not in out
    lines = [ln for ln in proc.stderr.splitlines() if ln.startswith(f"{command}: ")]
    many = len(refused) > 1
    assert lines == [f'{command}: answer {n} "{a}" was refused at "{q}"' for n, a, q in refused] + [
        f"{command}: {len(refused)} piped answer{'s were' if many else ' was'} refused, so the answers after "
        f"{'them' if many else 'it'} are out of step with the questions; nothing was written."], proc.stderr


def test_convert_with_a_refused_answer_writes_no_deck_and_no_options_file(tmp_path):
    work = _folder(tmp_path, "cif")
    proc = _mace(work, ["convert"], "maybe\ny\n" + ENTER)
    _stopped(proc, "mace convert", [(1, "maybe", "Do you want to use these default settings? [Y/n]")])
    assert sorted(p.name for p in work.iterdir()) == [CIF.name]


def test_convert_with_enter_for_every_default_still_writes(tmp_path):
    work = _folder(tmp_path, "cif")
    proc = _mace(work, ["convert"], ENTER)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-3000:]
    assert "was refused" not in proc.stderr
    assert sorted(p.name for p in work.glob("*.d12")) == ["diamond_opt_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"]
    assert (work / "cif2d12_options.json").is_file()


def test_opt2d12_with_a_refused_answer_writes_no_deck(tmp_path):
    work = _folder(tmp_path, "opt")
    proc = _mace(work, OPT2D12 + ["--calc-type", "SP"], "x\ny\n" + ENTER)
    _stopped(proc, "mace opt2d12", [(1, "x", "Use these exact settings for the new calculation? [y/N]")])
    assert list(work.glob("*_sp_*.d12")) == []


def test_opt2d12_names_each_refused_answer_by_its_place(tmp_path):
    work = _folder(tmp_path, "opt")
    # type, keep? (n), the optimization type refuses 9 and 7, then 1; the rest Enter
    proc = _mace(work, OPT2D12, "2\nn\n9\n7\n1\n" + "\n" * 40)
    _stopped(proc, "mace opt2d12", [(3, "9", "Select optimization type: Enter your choice:"),
                                    (4, "7", "Select optimization type: Enter your choice:")])
    assert sorted(p.name for p in work.glob("*.d12")) == ["diamond_opt.d12"]


def test_opt2d12_save_options_writes_no_answers_file_after_a_refusal(tmp_path):
    work = _folder(tmp_path, "opt")
    proc = _mace(work, OPT2D12 + ["--calc-type", "SP", "--save-options", "--options-file", "saved.json"],
                 "x\ny\n" + ENTER)
    assert proc.returncode == 2
    assert not (work / "saved.json").exists()


def test_opt2d3_with_a_refused_type_writes_no_deck(tmp_path):
    work = _folder(tmp_path, "sp")
    proc = _mace(work, OPT2D3, "x\n2\n" + ENTER)
    _stopped(proc, "mace opt2d3", [(1, "x", "Select type (1-10):")])
    assert list(work.glob("*.d3")) == []


def test_opt2d3_with_a_refused_menu_answer_writes_no_deck(tmp_path):
    work = _folder(tmp_path, "sp")
    # DOSS: the energy resolution menu (1-5) refuses 9, then takes 3
    proc = _mace(work, OPT2D3 + ["--calc-type", "DOSS"], "1\n1\n9\n3\n1\n10\ny\n" + ENTER)
    _stopped(proc, "mace opt2d3", [(3, "9", "Select energy resolution (1-5) [2]:")])
    assert list(work.glob("*.d3")) == []


def test_on_a_terminal_screen_the_lines_start_below_the_last_question(tmp_path):
    """Answers piped in, the output on a terminal (a pty): the question asked last ends its line, and the refused
    answers' lines and the closing line follow it, each on a line of its own, with no empty line between them."""
    import pty
    work = _folder(tmp_path, "cif")
    master, slave = pty.openpty()
    proc = subprocess.Popen([sys.executable, str(REPO_ROOT / "mace_cli"), "convert"], cwd=str(work),
                            stdin=subprocess.PIPE, stdout=slave, stderr=slave, env=_env())
    os.close(slave)
    proc.stdin.write(("maybe\ny\n" + ENTER).encode())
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
    assert proc.wait(timeout=300) == 2
    os.close(master)
    screen = b"".join(chunks).decode("utf-8", "replace").replace("\r", "")
    tail = screen[screen.index("Save these options to"):].splitlines()
    assert tail[1:3] == ['mace convert: answer 1 "maybe" was refused at "Do you want to use these default settings? '
                         '[Y/n]"', "mace convert: 1 piped answer was refused, so the answers after it are out of "
                         "step with the questions; nothing was written."], tail


def test_opt2d3_band_template_out_of_range_is_refused_not_a_traceback(tmp_path):
    work = _folder(tmp_path, "sp")
    # BAND, method 2 (a template), cubic, then template 500 of 3 (was an IndexError traceback), then 2 (FCC)
    proc = _mace(work, OPT2D3 + ["--calc-type", "BAND"], "2\n1\n500\n2\n" + ENTER)
    _stopped(proc, "mace opt2d3", [(3, "500", "Select template (1-3) [1]:")])
    assert list(work.glob("*.d3")) == []


def test_opt2d12_refused_convergence_level_writes_no_deck(tmp_path):
    work = _folder(tmp_path, "opt")
    # OPT, change the settings, FULLOPTG, then 9 at the convergence level (0-4), then Enter
    proc = _mace(work, OPT2D12, "2\nn\n1\n9\n" + "\n" * 40)
    _stopped(proc, "mace opt2d12", [(4, "9", "Select convergence level [0-4, default=1 (current)]:")])
    assert sorted(p.name for p in work.glob("*.d12")) == ["diamond_opt.d12"]


def test_three_refused_answers_in_a_row_keep_their_one_line(tmp_path):
    work = _folder(tmp_path, "cif")
    proc = _mace(work, ["convert"], "maybe\nperhaps\nwhy\n" + ENTER)
    assert proc.returncode == 2
    assert [ln for ln in proc.stderr.splitlines() if ln.strip()] == [
        'mace convert: 3 answers in a row to "Do you want to use these default settings? [Y/n]" were not yes or '
        "no: the piped answers are out of step with the questions; nothing was written."]
