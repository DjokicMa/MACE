"""INSTALLATION.md's list of MACE's environment variables names the rejoin setting's two (F456-77; INT-FIX-P3's
third-pass note: FIX-P3r-b left them out; ``docs/cli.md`` names them under ``--rejoin``)."""
from mace.core import whole

from helpers import REPO_ROOT


def test_the_environment_list_names_the_rejoin_variables():
    text = (REPO_ROOT / "INSTALLATION.md").read_text(encoding="utf-8")
    start = text.index("New environment variables, all optional:")
    block = text[start:text.index("\n## ", start)]
    for name in (whole.ENV_REJOIN, whole.ENV_MARGIN):
        assert "`%s`" % name in block, name
