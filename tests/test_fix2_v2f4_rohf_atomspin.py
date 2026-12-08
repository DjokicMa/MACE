"""F456-V2F-4: a restricted open-shell (ROHF) follow-up is open shell, so it keeps its parent's starting spins (a
follow-up defaults to its parent's values) and takes the starting spins asked for with ``--atomspin``. Before, the
child of an ROHF parent with ``ATOMSPIN 2 / 1 1 2 1`` lost the record with "the deck is closed shell (spin off)",
untrue for ROHF. The parents are FIX2-P456b's CRYSTAL23 v1.0.1 runs of an O2 triplet (``tests/data/fix2_p456b``),
whose output printed "RESTRICTED OPEN SHELL" with the parent deck's ATOMSPIN record."""
import lzma
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("ase", reason="mace opt2d12 reads the parent's structure with ase")

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "tests" / "data" / "fix2_p456b"


def _child(stem, *extra):
    """(process, the written child deck's stripped lines or None) of ``mace opt2d12 --non-interactive --calc-type
    SP`` on the parent ``stem`` (its output and its deck)."""
    with tempfile.TemporaryDirectory(prefix="v2f4-") as tmp:
        d = Path(tmp)
        (d / "o2.out").write_bytes(lzma.decompress((DATA / (stem + ".out.xz")).read_bytes()))
        (d / "o2.d12").write_bytes((DATA / (stem + ".d12")).read_bytes())
        (d / "site.toml").write_text("")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.update(HOME=str(d), MACE_SITE_CONFIG=str(d / "site.toml"), XDG_CONFIG_HOME=str(d / "config"),
                   XDG_DATA_HOME=str(d / "data"), XDG_CACHE_HOME=str(d / "cache"))
        p = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "opt2d12", "--non-interactive",
                            "--calc-type", "SP", "--out-file", "o2.out", "--d12-file", "o2.d12", *extra],
                           cwd=str(d), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
        decks = [x for x in sorted(d.glob("*.d12")) if x.name != "o2.d12"]
        lines = [x.strip() for x in decks[0].read_text().splitlines()] if len(decks) == 1 else None
        return p, lines


def _atomspin(lines):
    """The ATOMSPIN record (keyword, count, pairs) and whether it stands before the deck's last END."""
    i = lines.index("ATOMSPIN")
    last_end = max(k for k, line in enumerate(lines) if line == "END")
    return lines[i:i + 3], i < last_end


def test_an_rohf_child_keeps_the_parent_s_atomspin():
    p, lines = _child("rohf_o2_atomspin")
    said = p.stdout + p.stderr
    assert p.returncode == 0 and lines is not None, said[-3000:]
    assert "ROHF" in lines and lines.count("ATOMSPIN") == 1, lines
    assert _atomspin(lines) == (["ATOMSPIN", "2", "1 1 2 1"], True), lines
    assert "closed shell" not in said, said[-3000:]


def test_an_rohf_child_takes_the_starting_spins_asked_for():
    p, lines = _child("rohf_o2", "--atomspin", "1=1", "--atomspin", "2=1")
    said = p.stdout + p.stderr
    assert p.returncode == 0 and lines is not None, said[-3000:]
    assert "ROHF" in lines and lines.count("ATOMSPIN") == 1, lines
    assert _atomspin(lines) == (["ATOMSPIN", "2", "1 1 2 1"], True), lines
    assert "closed shell" not in said, said[-3000:]
