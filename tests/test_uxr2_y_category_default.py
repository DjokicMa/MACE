"""Enter after a functional category takes the name most users mean (U-320, the CRYSTAL half; S-41).

LDA SVWN (already first), GGA PBE (1.1.6: BLYP, the first of the list), meta-GGA r2SCAN (SCAN), hybrid HSE06,
3c composites HSEsol-3c (the keyword HSESOL3C; PBEh-3c). The lists keep their order and keywords, a typed number
still selects by position, the default is marked "(default)" in the list and is the number in the prompt, and a
follow-up whose parent's functional is in the category keeps it (`mace opt2d12` on a PBE0 parent).

Every run is `mace_cli` as a subprocess.
"""
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

pytest.importorskip("ase", reason="CIF parsing needs ase (absent in CI)")

MACE_CLI = REPO_ROOT / "mace_cli"
DATA = Path(__file__).parent / "data"
CIF = DATA / "1_dia_opt_BULK_OPTGEOM_symm.cif"
# 'n' to the defaults, then Enter up to the category menu (as tests/test_cif2d12_custom_functional_menu.py)
BEFORE_CATEGORY = ["n"] + [""] * 9


def _run(tmp_path, args, answers, files=()):
    work = tmp_path / "work"
    work.mkdir()
    for f in files:
        (work / f.name).write_bytes(f.read_bytes())
    stdin = "\n".join(answers + [""] * 120) + "\n"
    result = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=work, input=stdin,
                            capture_output=True, text=True, timeout=300)
    log = result.stdout + result.stderr
    assert result.returncode == 0, log[-3000:]
    return work, log


def _convert(tmp_path, answers):
    work, log = _run(tmp_path, ["convert", "--output-dir", "out"], BEFORE_CATEGORY + answers, files=[CIF])
    decks = sorted((work / "out").glob("*.d12"))
    assert len(decks) == 1, log[-3000:]
    return decks[0], log


@pytest.mark.parametrize("category, name, marked", [
    ("1", "_SVWN", "1: SVWN - "),
    ("2", "_PBE-D3_", "2: PBE - "),
    ("3", "_r2SCAN", "2: r2SCAN - "),
    ("4", "_HSE06-D3_", "7: HSE06 - "),
    ("5", "_HSESOL3C_", "5: HSESOL3C - "),
])
def test_enter_after_a_category_takes_its_default(tmp_path, category, name, marked):
    deck, log = _convert(tmp_path, [category])
    assert name in deck.name, (deck.name, log[-3000:])
    row = next(ln for ln in log.splitlines() if ln.startswith(marked))
    assert row.endswith(" (default)"), row
    assert sum(ln.endswith(" (default)") for ln in log.splitlines() if ln[:1].isdigit() and ": " in ln) >= 1


def test_a_typed_number_still_selects_by_position(tmp_path):
    deck, _ = _convert(tmp_path, ["2", "1"])
    assert "_BLYP-D3_" in deck.name, deck.name


def test_a_follow_up_keeps_its_parents_functional_in_the_category(tmp_path):
    parent = DATA / "hpcc_116" / "mechanics" / "bn_elapiezo"
    # n to "Use these exact settings", Enter at the method type, the hybrid category, Enter
    work, log = _run(tmp_path, ["opt2d12", "--out-file", "bn_elapiezo.out", "--calc-type", "SP"], ["n", "", "4"],
                     files=[parent.with_suffix(".out"), parent.with_suffix(".d12")])
    assert "4: PBE0 - PBE hybrid (25% HF) [D3✓] (default)" in log
    assert "Select Hybrid functional (default: 4): " in log
    (deck,) = [p for p in work.glob("*.d12") if p.name != "bn_elapiezo.d12"]
    assert "PBE0" in deck.read_text().splitlines()
