"""opt2d12 shared mode switched to a 3c method on parents with an EXTERNAL basis.

The diamond suite parent's deck carries its own (EXTERNAL) basis records. In
shared mode a 3c method chosen on the first file reached every file with the
basis still EXTERNAL and no directory: no deck was written ("the EXTERNAL
basis set directory (none given) does not exist"). A single-file run with the
same answers writes the method's own basis (BASISSET). The shared-mode decks
must equal the single-file ones, for the 3c method and for non-3c methods
(the parent's B3LYP-D3 kept, and a switch to HSE06-D3).

Differential: each shared-mode deck is compared with a single-file run's deck
for the same parent; no deck text is typed here. Runs mace_cli as a subprocess.
"""
import lzma
import os
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
SUITE = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT"
PARENTS = ("diamond_opt", "dia2_opt")

# Shared mode: use shared settings [Y], extracted settings as baseline [Y],
# calculation type [OPT], change optimization settings [N]; then "y" to
# change the method and the method's name (or nothing: the parent's method);
# the rest default.
SHARED_HEAD = "\n" * 4
# One file: use these exact settings [N: modify], calculation type [OPT],
# optimization type, convergence level, MAXTRADIUS [Y] and its value, the target
# pressure and fixed atoms (CRY-KW1); then the method's name (or nothing: the
# parent's); the rest default.
SINGLE_HEAD = "\n" * 8
TAIL = "\n" * 200

METHODS = {
    "HSESOL3C": "HSESOL3C",
    "HSE06-D3": "HSE06",  # the D3 question then defaults to the parent's D3 (yes)
}


def _env():
    env = dict(os.environ)
    for k in ("COLORTERM", "TERM", "NO_COLOR", "PYTHONPATH"):
        env.pop(k, None)
    return env


@pytest.fixture(scope="module")
def parents(tmp_path_factory):
    src = tmp_path_factory.mktemp("parents")
    with lzma.open(SUITE / "diamond_opt.out.xz", "rt") as f:
        out_text = f.read()
    for name in PARENTS:
        (src / f"{name}.out").write_text(out_text)
        shutil.copyfile(SUITE / "diamond_opt.d12", src / f"{name}.d12")
    return src


def _opt2d12(cwd, answers, *args):
    return subprocess.run(
        [sys.executable, str(MACE_CLI), "opt2d12", *args],
        cwd=cwd, input=answers, capture_output=True, text=True, timeout=120, env=_env())


def _decks(folder):
    return {p.name: p.read_text() for p in sorted(folder.glob("*.d12"))}


def _shared(parents, tmp_path, method_answer):
    out = tmp_path / "shared"
    answers = SHARED_HEAD + (f"y\n{method_answer}\n" if method_answer else "") + TAIL
    run = _opt2d12(tmp_path, answers, "--directory", str(parents), "--shared-settings",
                   "--output-dir", str(out))
    return run, out


def _single(parents, tmp_path, name, method_answer):
    out = tmp_path / f"single_{name}"
    answers = SINGLE_HEAD + (f"{method_answer}\n" if method_answer else "") + TAIL
    run = _opt2d12(tmp_path, answers, "--out-file", str(parents / f"{name}.out"),
                   "--output-dir", str(out))
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    decks = _decks(out)
    assert len(decks) == 1, (name, sorted(decks))
    return decks


def _check_equal_to_single(parents, tmp_path, method_answer):
    run, out = _shared(parents, tmp_path, method_answer)
    text = run.stdout + run.stderr
    assert "does not exist" not in text, text[-3000:]
    assert run.returncode == 0, text[-3000:]
    shared = _decks(out)
    assert len(shared) == len(PARENTS), (sorted(shared), text[-3000:])
    single = {}
    for name in PARENTS:
        single.update(_single(parents, tmp_path, name, method_answer))
    assert sorted(shared) == sorted(single)
    for deck_name, deck in shared.items():
        assert deck == single[deck_name], deck_name
    return shared


def test_shared_3c_switch_writes_every_deck_as_a_single_run(parents, tmp_path):
    decks = _check_equal_to_single(parents, tmp_path, METHODS["HSESOL3C"])
    for deck in decks.values():
        lines = deck.splitlines()
        # the 3c method's own basis, not the parent's records
        assert "BASISSET" in lines
        assert "HSESOL3C" in lines
        assert "SPIN" in lines  # spin-polarized, as the parent


@pytest.mark.parametrize("method", ["parent", "HSE06-D3"])
def test_shared_non_3c_decks_equal_a_single_run(parents, tmp_path, method):
    decks = _check_equal_to_single(parents, tmp_path,
                                   None if method == "parent" else METHODS[method])
    for deck in decks.values():
        lines = deck.splitlines()
        # the parent's own EXTERNAL basis records, no BASISSET
        assert "BASISSET" not in lines
        assert "99 0" in lines
