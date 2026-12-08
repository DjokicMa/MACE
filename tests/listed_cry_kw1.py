"""Adapter for tests/data/listed_changes/CRY-KW1-followups-keep.json (CRY-KW1 §1.8; the repository law
"follow-up decks default to the parent's values").

`followup_optgeom(text)` writes ``text`` (an OPTGEOM ... ENDOPT block) as the OPTGEOM block of the committed parent
deck tests/data/existing_calcs/dia_opt.d12 (B3LYP-D3 diamond, FULLOPTG), runs the real route
``mace_cli opt2d12 --out-file dia_opt.out --d12-file dia_opt.d12 --calc-type OPT --non-interactive`` (it asks
nothing: the parent's settings as they are) in a throwaway folder, and returns the new deck's OPTGEOM ... ENDOPT
lines.
tests/test_cry_kw1_a.py::test_extpress_round_trip_keeps_a_parents_record checks the parser and writer lines
in-process.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PARENT = REPO_ROOT / "tests" / "data" / "existing_calcs"


def _block(lines):
    return lines[lines.index("OPTGEOM"):lines.index("ENDOPT") + 1]


def followup_optgeom(text):
    parent = (PARENT / "dia_opt.d12").read_text().splitlines()
    i, j = parent.index("OPTGEOM"), parent.index("ENDOPT")
    deck = parent[:i] + text.strip().splitlines() + parent[j + 1:]
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        shutil.copy(PARENT / "dia_opt.out", d)
        (d / "dia_opt.d12").write_text("\n".join(deck) + "\n")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
        env.update(MACE_SITE_CONFIG=str(d / "site.toml"), MACE_FOLDER_SETTINGS="none", NO_COLOR="1")
        run = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "opt2d12", "--out-file", "dia_opt.out",
                              "--d12-file", "dia_opt.d12", "--calc-type", "OPT", "--non-interactive"], cwd=d, env=env,
                             capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        new = [p for p in d.glob("*.d12") if p.name != "dia_opt.d12"]
        if run.returncode != 0 or len(new) != 1:
            raise RuntimeError((run.stdout + run.stderr)[-3000:])
        return _block(new[0].read_text().splitlines())


def _followup_deck(deck):
    """The new deck's lines: ``mace_cli opt2d12 --calc-type OPT --non-interactive`` on the parent ``deck`` (lines)
    beside the committed dia_opt.out, in a throwaway folder."""
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        shutil.copy(PARENT / "dia_opt.out", d)
        (d / "dia_opt.d12").write_text("\n".join(deck) + "\n")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
        env.update(MACE_SITE_CONFIG=str(d / "site.toml"), MACE_FOLDER_SETTINGS="none", NO_COLOR="1")
        run = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "opt2d12", "--out-file", "dia_opt.out",
                              "--d12-file", "dia_opt.d12", "--calc-type", "OPT", "--non-interactive"], cwd=d, env=env,
                             capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        new = [p for p in d.glob("*.d12") if p.name != "dia_opt.d12"]
        if run.returncode != 0 or len(new) != 1:
            raise RuntimeError((run.stdout + run.stderr)[-3000:])
        return new[0].read_text().splitlines()


def followup_after_dft(text):
    """CRY-KW1 part b (decision M6): ``text`` (records of the third input block, e.g. GCPAUTO) written right after
    the parent's ENDDFT; returns the new deck's ENDDFT and the two lines after it."""
    parent = (PARENT / "dia_opt.d12").read_text().splitlines()
    k = parent.index("ENDDFT") + 1
    lines = _followup_deck(parent[:k] + text.strip().splitlines() + parent[k:])
    i = lines.index("ENDDFT")
    return lines[i:i + 3]


def method_dispersion(text):
    """The stored method's dispersion for a deck (``mace.codes.crystal.read.CrystalRead.intent_from_input``)."""
    from mace.codes.crystal.read import CrystalRead
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "x.d12"
        path.write_text(text)
        method = CrystalRead().intent_from_input(path).method
        return None if method is None else [method.name, method.dispersion]
