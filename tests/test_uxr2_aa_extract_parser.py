"""A wrong argument to the extractor names the command the user typed (U-275, the extractor's parser).

``mace analyze --extract-properties DIR --bogus`` printed "usage: property_extractor.py ..." and
"property_extractor.py: error: unrecognized arguments: --bogus": the name of an internal script. Its parser is now
MACE's (helpfmt.parser), named "mace analyze --extract-properties". Through mace_cli.
"""
from test_uxr2_aa_util import run


def test_a_wrong_argument_names_the_command(tmp_path):
    p = run(tmp_path, "analyze", "--extract-properties", ".", "--bogus", check=False)
    assert p.returncode == 2, p.stdout[-2000:] + p.stderr[-2000:]
    assert "property_extractor" not in p.stdout + p.stderr
    # MACE's help form (a lane without ASE prints its warning line first)
    assert any(ln.startswith("Usage: mace analyze --extract-properties ") for ln in p.stderr.splitlines()), p.stderr
    assert "mace analyze --extract-properties: error: unrecognized arguments: --bogus" in p.stderr
