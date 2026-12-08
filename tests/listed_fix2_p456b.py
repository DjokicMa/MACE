"""Calls of the FIX2-P456b listed-change pin F456-201-rohf-child (PENDING Marcus: FIX2-BRF-P456 notes Q3; the record
is the integrator's, written only with his verbatim answer): the follow-up deck ``mace opt2d12 --non-interactive
--calc-type SP`` writes from a restricted open-shell (ROHF) O2 run. CRYSTAL23 v1.0.1 ran both parents
(``tests/data/fix2_p456b/rohf_o2*.out.xz``: "TYPE OF CALCULATION :  RESTRICTED OPEN SHELL", "ALPHA-BETA ELECTRONS
LOCKED TO   2 UNTIL THE END OF THE SCF"). ``text``: "deck" (the output and its parent deck), "output" (the output
alone) or "atomspin" (the parent with ATOMSPIN, and its deck)."""
import lzma
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "tests" / "data" / "fix2_p456b"
PARENTS = {"deck": ("rohf_o2", True), "output": ("rohf_o2", False), "atomspin": ("rohf_o2_atomspin", True)}


def run(text):
    """(process, the written deck's name, its lines) for the parent ``text`` names."""
    stem, with_deck = PARENTS[text]
    with tempfile.TemporaryDirectory(prefix="f456-201-") as tmp:
        d = Path(tmp)
        (d / "o2.out").write_bytes(lzma.decompress((DATA / (stem + ".out.xz")).read_bytes()))
        args = ["--out-file", "o2.out"]
        if with_deck:
            (d / "o2.d12").write_bytes((DATA / (stem + ".d12")).read_bytes())
            args += ["--d12-file", "o2.d12"]
        (d / "site.toml").write_text("")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.update(HOME=str(d), MACE_SITE_CONFIG=str(d / "site.toml"), XDG_CONFIG_HOME=str(d / "config"),
                   XDG_DATA_HOME=str(d / "data"), XDG_CACHE_HOME=str(d / "cache"))
        p = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "opt2d12", "--non-interactive",
                            "--calc-type", "SP", *args], cwd=str(d), env=env, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=300)
        decks = [x for x in sorted(d.glob("*.d12")) if x.name != "o2.d12"]
        if len(decks) != 1:
            return p, None, None
        return p, decks[0].name, [x.strip() for x in decks[0].read_text().splitlines()]


def rohf_child(text):
    """[exit code, the Hamiltonian after the basis set ("RHF" when the deck names none: CRYSTAL's default, manual
    p. 123), its record (nalpha - nbeta) or None, the method in the deck's file name]."""
    p, name, lines = run(text)
    if lines is None:
        return [p.returncode, None, None, None]
    k = lines.index("BASISSET") + 2 if "BASISSET" in lines else None
    after = lines[k] if k is not None and k < len(lines) else ""
    if after in ("UHF", "ROHF"):
        ham, record = after, (lines[k + 1] if after == "ROHF" else None)
    else:
        ham, record = ("DFT" if "DFT" in lines else "RHF"), None
    tag = next((m for m in ("ROHF", "UHF", "RHF") if "_%s_" % m in name), None)
    return [p.returncode, ham, record, tag]
