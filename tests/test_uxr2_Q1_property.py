"""Piped answers one line off never write a deck after a refused answer (Marcus, round 259: acceptance 4).

For a valid answer script of each converter (`mace opt2d12` and `mace convert` with their own settings, `mace opt2d3`
BAND and DOSS), every script made by dropping, doubling or swapping (with the next) one of its lines is run. Each
must end in one of three ways: the valid script's files, byte for byte; exit status 2 and no file at all; or, from a
run in which no question refused an answer, what a terminal session with the same answers gives (a script that is
itself a valid script for other settings: a swap of two answers each of which the other question takes, a doubled
line the next question takes): other files with exit status 0, or the converter's own refusal of the settings
asked (a diamond as a slab: exit status 1, no file). Never a file written after a refused answer, never a
traceback, never another exit status. With MACE_TEST_OUTCOME_LOG set, each case's outcome is appended to that file.

"No question refused an answer" is read from what the run printed, with the questions' own refusal texts (the ones
1.1.6 printed too), not from the stop this package adds, so the case also says what happened before it.

Every run is `mace_cli` as a subprocess on the suite's diamond files.
"""
import hashlib
import lzma
import os
import shutil
import subprocess
import sys

import pytest

from helpers import REPO_ROOT

DIAMOND = REPO_ROOT / "tests" / "data" / "crystal17" / "2-dense-3d" / "diamond"
CIF = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"

#: valid scripts, exactly as many lines as the run asks (so a dropped line ends the input before the last question)
SCRIPTS = {
    "opt2d12": (["opt2d12", "--out-file", "diamond_opt.out", "--d12-file", "diamond_opt.d12"], "opt",
                ["2", "n", "3", "2", "y", "0.3", "n", "2", "4", "4", "y", "", "", "2", "", "", "", "", "", "", "",
                 "y", "", "", "", "", "", "", ""]),
    "convert": (["convert"], "cif",
                ["n", "", "", "2", "3", "2", "y", "0.3", "n", "2", "4", "4", "y", "", "", "", "2", "", "", "n"]),
    "band": (["opt2d3", "--input", "diamond_sp.out", "--calc-type", "BAND"], "sp",
             ["1", "2", "500", "2", "8", "8", "y"]),
    "doss": (["opt2d3", "--input", "diamond_sp.out", "--calc-type", "DOSS"], "sp",
             ["1", "1", "3", "1", "10", "y"]),
}

#: what a question prints when it refuses an answer (1.1.6's words and this release's)
REFUSALS = ("Invalid input", "Invalid choice", "Please respond with", "Please enter", "Please choose",
            "is not a valid choice", "not a CRYSTAL23 functional", "is not offered", "Invalid format",
            "Error: Path", "At least one projection", "Enter a number", "Enter y or n", "using default value",
            "Invalid atom label", "was refused")


def _mutations(lines):
    """Each distinct script one line off (a run of blank lines gives the same script many times: kept once)."""
    out, seen = [], {tuple(lines)}
    for i in range(len(lines)):
        for label, mutated in ((f"drop{i + 1}", lines[:i] + lines[i + 1:]),
                               (f"double{i + 1}", lines[:i + 1] + lines[i:]),
                               (f"swap{i + 1}", lines[:i] + lines[i + 1:i + 2] + lines[i:i + 1] + lines[i + 2:])):
            if tuple(mutated) not in seen:
                seen.add(tuple(mutated))
                out.append((label, mutated))
    return out


CASES = [(name, label, mutated) for name, (_, _, lines) in SCRIPTS.items() for label, mutated in _mutations(lines)]


def _env():
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_NO_BANNER="1", MACE_FOLDER_SETTINGS="none", COLUMNS="120")
    return env


def _run(tmp_path, name, lines):
    args, kind, _ = SCRIPTS[name]
    work = tmp_path / "w"
    work.mkdir(parents=True)
    if kind == "cif":
        pytest.importorskip("ase", reason="mace convert reads the CIF with ase")
        shutil.copy(CIF, work / CIF.name)
    else:
        stem, folder = ("diamond_opt", "OPT") if kind == "opt" else ("diamond_sp", "SP")
        (work / f"{stem}.out").write_bytes(lzma.open(DIAMOND / folder / f"{stem}.out.xz").read())
        shutil.copy(DIAMOND / folder / f"{stem}.d12", work / f"{stem}.d12")
        (work / f"{stem}.f9").write_text("x")
    before = {p.name for p in work.iterdir()}
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), *args], cwd=str(work),
                          input="".join(f"{x}\n" for x in lines), capture_output=True, text=True, env=_env(),
                          timeout=300)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(work.iterdir())
             if p.name not in before and p.is_file()}
    shutil.rmtree(work)
    return proc, files


_VALID = {}


def _valid(tmp_path, name):
    if name not in _VALID:
        proc, files = _run(tmp_path, name, SCRIPTS[name][2])
        assert proc.returncode == 0 and files, (proc.stdout + proc.stderr)[-3000:]
        assert not any(r in proc.stdout + proc.stderr for r in REFUSALS), proc.stdout[-3000:]
        _VALID[name] = files
    return _VALID[name]


def _outcome(proc, files, valid):
    """same | stopped | other (a valid script for other settings: its files, or the converter's own refusal of
    them, exit status 1 and no file, as at a terminal) | wrong (anything else)"""
    printed = proc.stdout + proc.stderr
    refused = [r for r in REFUSALS if r in printed]
    if "Traceback" in printed:
        return "wrong"
    if proc.returncode == 2:
        return "stopped" if files == {} else "wrong"
    if proc.returncode == 0 and files == valid:
        return "same"
    if refused or proc.returncode not in (0, 1) or (proc.returncode == 1 and files):
        return "wrong"
    return "other"


@pytest.mark.parametrize("name,label,lines", CASES, ids=[f"{n}-{lb}" for n, lb, _ in CASES])
def test_one_line_off_never_writes_after_a_refused_answer(tmp_path, name, label, lines):
    valid = _valid(tmp_path / "valid", name)
    proc, files = _run(tmp_path, name, lines)
    outcome = _outcome(proc, files, valid)
    if os.environ.get("MACE_TEST_OUTCOME_LOG"):           # the counts for a report: one line per case
        with open(os.environ["MACE_TEST_OUTCOME_LOG"], "a") as fh:
            fh.write(f"{name}\t{label}\t{outcome}\t{proc.returncode}\t{len(files)}\n")
    assert outcome != "wrong", (proc.returncode, sorted(files), (proc.stdout + proc.stderr)[-3000:])
