"""mace plotting --coop says a file it cannot read once, like every other kind.

A COOP/COHP file that does not read printed its reason as an indented line
and again as the "mace plotting: <file>: <why>" line.
"""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MACE_CLI = REPO / "mace_cli"


def test_a_coop_file_that_does_not_read_is_said_once(tmp_path):
    (tmp_path / "NiO_coop.f25").write_text("not a fort.25 file\n")
    env = dict(os.environ)
    for k in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME"):
        env.pop(k, None)
    env["MPLBACKEND"] = "Agg"
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", "--coop", "NiO_coop.f25",
                        "--backend", "matplotlib"],
                       cwd=tmp_path, capture_output=True, text=True, timeout=300, env=env)
    text = r.stdout + r.stderr
    said = [line for line in text.splitlines() if line.startswith("mace plotting: NiO_coop.f25: ")]
    assert len(said) == 1, text
    why = said[0][len("mace plotting: NiO_coop.f25: "):]
    assert sum(why in line for line in text.splitlines()) == 1, text
    assert r.returncode != 0
