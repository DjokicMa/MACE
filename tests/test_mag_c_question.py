"""MAG-c row 4: the Magnetic order question of CRYSTAL's ``mace convert`` (MAG-SPEC §6.2; S-47), ``mace_cli`` as a
subprocess with piped answers.

For NiO.cif the question follows "Do you want to use these default settings?" answered yes (the Enter path), or
the spin question answered yes (the custom path); Enter ("Not set") writes the deck and options file a run without
the question writes, none holding "magnetic". Diamond is not asked; ``--batch`` and ``--magnetic-order not-set``
ask nothing (and ``--batch`` on diamond imports nothing of ``mace.magnetic`` beyond the flags' declaration);
``--magnetic-order ask`` asks for diamond too. A folder is asked once, in the folder's form. A refused piped answer
at the question writes nothing and ends with status 2 (Rule B, S-71)."""
import os
import re
import select
import subprocess
import sys

import pytest

from helpers import REPO_ROOT, mace_env
from mace.magnetic import texts
from test_cli_code_qe import child_env, mace
from test_mag_b_study import NIO_CIF
from test_mag_c_convert_cli import _diamond_cif, tree

UX = REPO_ROOT / "tests" / "data" / "ux"
PROMPT = "Select Magnetic order (1-6) [1]: "
DEFAULTS = "Do you want to use these default settings? [Y/n] "
REFUSED = "piped answer was refused, so the answers after it are out of step with the questions; nothing was written."
LIGHT = {"mace.magnetic", "mace.magnetic.cli", "mace.magnetic.specs", "mace.magnetic.texts", "mace.magnetic.crystal"}


pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")


def _work(tmp_path, name="w", files=("NiO",)):
    w = tmp_path / name
    w.mkdir()
    if "NiO" in files:
        (w / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    if "diamond" in files:
        _diamond_cif(w / "diamond.cif")
    return w


def _run(tmp_path, stdin, *extra, name="w", files=("NiO",)):
    w = _work(tmp_path, name, files)
    return w, mace(child_env(tmp_path, COLUMNS="80"), "convert", *extra, cwd=w, stdin=stdin)


def _written(work):
    return {x: (work / x).read_bytes() for x in tree(work) if x.endswith((".d12", ".json"))}


def test_the_enter_path_transcript_and_files(tmp_path):
    work, p = _run(tmp_path, "\n" * 80)
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    assert p.stdout.splitlines() == (UX / "crystal_nio_magnetic_enter.txt").read_text(encoding="utf-8").splitlines()
    block = ["NiO.cif holds Ni, which can carry a magnetic moment.", "  1: Not set (spin-polarized, no starting "
             "pattern)", "  2: Nonmagnetic (no spin)", "  3: Ferromagnetic", "  4: Antiferromagnetic",
             "  5: Ferrimagnetic", "  6: Custom"] + list(texts.T27["cli"])
    lines = p.stdout.splitlines()
    gate = next(i for i, ln in enumerate(lines) if DEFAULTS in ln)
    assert lines[gate].endswith(DEFAULTS + block[0]) and lines[gate + 1:gate + len(block)] == block[1:]
    assert lines[gate + len(block)].startswith(PROMPT)
    plain, q = _run(tmp_path, "\n" * 80, "--magnetic-order", "not-set", name="plain")
    assert q.returncode == 0 and PROMPT not in q.stdout
    assert _written(work) == _written(plain) and len(_written(work)) == 2
    assert all(b"magnetic" not in v for v in _written(work).values())


def test_four_two_all_writes_afm1_and_afm2(tmp_path):
    work, p = _run(tmp_path, "\n4\n2\nall\nn\nn\n" + "\n" * 60)
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    assert [x.split("/")[1] for x in tree(work) if x.endswith(".d12")] == ["AFM-1", "AFM-2"]
    assert p.stdout.count("Magnetic orderings of NiO.cif") == 1          # the question's table, not printed twice


def _driven(tmp_path, work, answers, *args):
    """``mace convert`` answered by prompt: ``answers`` maps a regex to the answer (Enter otherwise); every prompt
    read, in order."""
    proc = subprocess.Popen([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "convert", *args],
                            cwd=str(work), env=mace_env(tmp_path), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    prompts, buf = [], b""
    while True:
        tail = buf.decode("utf-8", "replace").rsplit("\n", 1)[-1]
        ready, _, _ = select.select([proc.stdout], [], [], 0 if re.search(r"[\]:?] $", tail) else 30)
        if not ready:                               # nothing more until an answer: the last line is a prompt
            prompts.append(tail)
            buf = b""
            proc.stdin.write((next((a for rx, a in answers if re.search(rx, tail)), "") + "\n").encode())
            proc.stdin.flush()
            if len(prompts) > 200:
                proc.kill()
                break
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            break
        buf += chunk
    proc.wait(timeout=60)
    return proc.returncode, prompts


@pytest.mark.parametrize("spin", ["y", "n"])
def test_the_custom_path_asks_after_the_spin_question_only_when_yes(tmp_path, spin):
    work = _work(tmp_path)
    rc, prompts = _driven(tmp_path, work, [(r"use these default settings\?", "n"),
                                           (r"[Uu]se these .*advanced", "n"),
                                           (r"Use spin-polarized calculation\?", spin)])
    assert rc == 0, prompts[-5:]
    at = next(i for i, q in enumerate(prompts) if "Use spin-polarized calculation?" in q)
    if spin == "y":
        assert PROMPT in prompts and prompts.index(PROMPT) - at in (1, 2), prompts[at:at + 4]
    else:
        assert PROMPT not in prompts


def test_diamond_is_not_asked(tmp_path):
    work, p = _run(tmp_path, "\n" * 80, files=("diamond",))
    assert p.returncode == 0, p.stderr[-2000:]
    assert PROMPT not in p.stdout and "magnetic" not in p.stdout.lower()


@pytest.mark.parametrize("extra", [("--batch",), ("--magnetic-order", "not-set")], ids=["batch", "not-set"])
def test_no_question_when_driven(tmp_path, extra):
    work = _work(tmp_path)
    if extra == ("--batch",):
        _, first = _run(tmp_path, "\n" * 80, "--magnetic-order", "not-set", name="opts")
        (work / "cif2d12_options.json").write_bytes((tmp_path / "opts" / "cif2d12_options.json").read_bytes())
    p = mace(child_env(tmp_path, COLUMNS="80"), "convert", *extra, cwd=work, stdin="\n" * 80)
    assert p.returncode == 0, p.stderr[-2000:]
    assert PROMPT not in p.stdout and "holds Ni" not in p.stdout


def test_batch_on_diamond_reads_only_the_flags_declaration(tmp_path):
    work, first = _run(tmp_path, "\n" * 80, "--magnetic-order", "not-set", files=("diamond",))
    probe = ("import atexit, os, runpy, sys\n"
             "atexit.register(lambda: print('MAGNETIC_MODULES', sorted(m for m in sys.modules if m.startswith("
             "'mace.magnetic')), file=sys.stderr))\n"
             "sys.argv = sys.argv[1:]\n"
             "sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))\n"
         "runpy.run_path(sys.argv[0], run_name='__main__')\n")
    p = subprocess.run([sys.executable, "-c", probe, str(REPO_ROOT / "mace_cli"), "--no-banner", "convert", "--batch"],
                       cwd=str(work), env=mace_env(tmp_path), capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    line = next(ln for ln in p.stderr.splitlines() if ln.startswith("MAGNETIC_MODULES"))
    assert set(eval(line.split(" ", 1)[1])) <= LIGHT, line


def test_ask_on_diamond_asks(tmp_path):
    work, p = _run(tmp_path, "\n" * 80, "--magnetic-order", "ask", files=("diamond",))
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.count(PROMPT) == 1


def test_a_folder_is_asked_once_in_the_folders_form(tmp_path):
    work, p = _run(tmp_path, "\n4\n2\nall\nn\nn\n" + "\n" * 60, files=("NiO", "diamond"))
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    assert p.stdout.count(PROMPT) == 1
    assert "1 of 2 files holds elements that can carry a magnetic moment (Ni)." in p.stdout
    assert "Orderings to write for each structure (all, or first N): " in p.stdout
    assert texts.CUSTOM_FOLDER in p.stdout.splitlines()
    decks = [x for x in tree(work) if x.endswith(".d12")]
    assert sorted(x.split("/")[1] for x in decks if x.startswith("NiO/")) == ["AFM-1", "AFM-2"]
    assert len([x for x in decks if x.startswith("diamond_")]) == 1


def test_a_refused_answer_at_the_question_writes_nothing(tmp_path):
    work, p = _run(tmp_path, "\n9\n" + "\n" * 80)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert '"9" was refused at' in p.stderr and REFUSED in p.stderr, p.stderr
    assert tree(work) == ["NiO.cif"]
