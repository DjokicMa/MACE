"""The help pages of `mace opt2d3` and `mace opt2cif` (U-238, these two pages).

`mace opt2d3 --help` had three examples for ten calculation types and spelled the ten types out in the usage
line ({BAND,DOSS,...}); it now has one example per type and `--calc-type TYPE`, the types named in the option's
help. `mace opt2cif --help` ended with a line of spaces.

Every run is `mace_cli` as a subprocess under COLUMNS=80.
"""
import re

from helpers import REPO_ROOT, minimal_env, run_mace

TYPES = ("BAND", "DOSS", "TRANSPORT", "CHARGE", "POTENTIAL", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP")


def _help(command):
    proc = run_mace(command, "--help", cwd=REPO_ROOT, env=minimal_env(COLUMNS="80"))
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_opt2d3_help_has_one_example_per_type_and_a_type_placeholder():
    text = _help("opt2d3")
    examples = text.split("Examples:", 1)[1]
    for kind in TYPES:
        assert re.search(rf"^  mace opt2d3 .*(-t|--calc-type) {re.escape(kind)}(\s|$)", examples, re.M), kind
    assert "--calc-type TYPE" in text and "{BAND,DOSS" not in text
    assert "COOP, XFAC or SPOLBP" in " ".join(text.split())
    assert max(len(line) for line in examples.splitlines()) <= 79


def test_opt2cif_help_ends_without_a_blank_line():
    text = _help("opt2cif")
    assert text.endswith("\n") and text.splitlines()[-1].strip(), repr(text[-200:])
