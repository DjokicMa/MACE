"""`mace workflow --spec` on two decks of one material (an OPT and an SP deck): when MACE cannot read their
structures because ase is not installed, the refusal says so and gives the install line, in the form of MACE's
other notes on an optional package; with ase installed, the refusal of two decks of different structures keeps its
words.

Through `mace_cli` as a subprocess, piped. Sources of the expected values (V2): the refusal's first sentence as
`mace workflow --spec` printed it at the base in an environment without ase (Error: inputs.files: ...); the
install line as `mace convert` gives it (mace/codes/cli.py NO_ASE); the decks are
tests/data/existing_calcs/fresh_opt.d12 and its SP form."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))
from fake_slurm import FakeSlurm  # noqa: E402

NOT_SHOWN = ("Error: inputs.files: NiO_opt.d12 (OPT) and NiO_sp.d12 (SP) are two steps of the material NiO, but "
             "MACE cannot show they hold one structure: neither is started. List one of them (in the workflow file, "
             "or to mace submit --progress).")
NEEDS_ASE = "Comparing their structures needs ase: pip install ase (or conda install -c conda-forge ase)."
HAS_ASE = importlib.util.find_spec("ase") is not None


def _spec(tmp, lattice=None):
    deck = (REPO / "tests" / "data" / "existing_calcs" / "fresh_opt.d12").read_text()
    sp = deck[:deck.index("OPTGEOM\n")] + deck[deck.index("ENDOPT\n") + 7:]
    sp = sp.replace("B3LYP-D3", "PBE0-D3").replace("SHRINK\n12 24\n", "SHRINK\n8 16\n")
    if lattice:
        assert "\n3.55677029\n" in sp
        sp = sp.replace("\n3.55677029\n", f"\n{lattice}\n")
    root = tmp / "decks"
    root.mkdir(parents=True)
    (root / "NiO_opt.d12").write_text(deck)
    (root / "NiO_sp.d12").write_text(sp)
    (root / "spec.json").write_text(json.dumps({"version": 1, "sequence": ["OPT", "SP", "BAND"],
                                                "inputs": {"type": "d12", "files": ["NiO_opt.d12", "NiO_sp.d12"]}}))
    fake = FakeSlurm(tmp / "fs")
    env = dict(fake.env, HOME=str(tmp / "home"), MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none",
               USER="tester", XDG_CONFIG_HOME=str(tmp / "xdg"), XDG_CACHE_HOME=str(tmp / "cache"),
               XDG_DATA_HOME=str(tmp / "data"))
    for k in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "NO_COLOR", "TERM"):
        env.pop(k, None)
    (tmp / "home").mkdir()
    p = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "workflow", "--spec", "spec.json"],
                       cwd=str(root), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
    return p.returncode, (p.stdout + p.stderr).splitlines()


@pytest.mark.skipif(HAS_ASE, reason="the case needs an environment without ase")
def test_without_ase_the_refusal_says_why_and_how_to_install_it(tmp_path):
    rc, lines = _spec(tmp_path)
    assert rc == 2, lines
    assert f"{NOT_SHOWN} {NEEDS_ASE}" in lines, lines


@pytest.mark.skipif(not HAS_ASE, reason="the structures are compared with ase")
def test_with_ase_two_structures_keep_the_refusal_words(tmp_path):
    rc, lines = _spec(tmp_path, lattice="4.12")
    assert rc == 2, lines
    assert NOT_SHOWN in lines, lines
    assert not any("needs ase" in ln for ln in lines), lines
