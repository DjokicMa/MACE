"""The suite's isolation from the real site settings and from live SLURM accounting (tests/conftest.py; PX-ACCT,
CRT B5): an unmarked test runs with MACE_ACCOUNT_DETECT=0 and a site config folder of its own below the basetemp."""
import os
from pathlib import Path

from mace.codes import versions
from mace.submission import site


def test_an_unmarked_test_has_detection_off():
    assert os.environ.get("MACE_ACCOUNT_DETECT") == "0"
    assert site.load().detect_account is False


def test_the_site_config_is_a_folder_of_this_test():
    if os.environ.get("MACE_SITE_CONFIG"):       # the run named a site file: the fixture leaves it
        return
    xdg = Path(os.environ["XDG_CONFIG_HOME"])
    p = versions.record_path()
    assert p == xdg / "mace" / versions.RECORD and xdg.name.startswith("site_config") and not any(xdg.iterdir())
    real = Path(os.path.expanduser("~")).resolve() / ".config" / "mace"
    assert real not in p.resolve().parents
