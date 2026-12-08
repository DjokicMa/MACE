"""Adapter for tests/data/listed_changes/ROD-FREQ.json (FIX-P456k).

`freq_follow_up(text, calc_type, *flags)`: [the rod group, the number of atoms listed] of the deck ``mace opt2d12
--out-file <run>.out --non-interactive --calc-type calc_type`` writes for PB-SYM-c2's polyacetylene run in rod group
14 (``tests/data/lowdim_groups/parents/c2_polyacetylene14_opt``: ``text`` is its deck, put beside its output).
"""
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "tests" / "data" / "lowdim_groups" / "parents" / "c2_polyacetylene14_opt.out.txt"


def freq_follow_up(text, calc_type, *flags):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "pa14.d12").write_text(text, encoding="utf-8")
        (folder / "pa14.out").write_bytes(OUT.read_bytes())
        run = subprocess.run([sys.executable, str(REPO / "mace_cli"), "opt2d12", "--out-file", "pa14.out",
                              "--non-interactive", "--calc-type", calc_type, *flags], cwd=folder,
                             stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
        decks = [p for p in folder.glob("*.d12") if p.name != "pa14.d12"]
        if run.returncode != 0 or len(decks) != 1:
            return ["no deck"]
        lines = decks[0].read_text(encoding="utf-8").splitlines()
    i = lines.index("POLYMER")
    return [lines[i + 1], lines[i + 3]]
