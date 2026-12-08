"""F456-106: the suite's site checks leave no mace-site-check-* folder in the system temp (/tmp is RAM on the
workstation). `mace site check` keeps that folder by design when sbatch is not asked (site_check.py, `keep`), so a
test that runs one gives it a temporary folder of its own; this case is the in-process one, the listed-change pin
P5-I's helper (tests/listed_p5_i.py, site_check.run(sbatch=False)). The subprocess ones: tests/test_scheduler_pbs.py."""
import tempfile
from pathlib import Path

import listed_p5_i


def test_the_p5_i_pin_helpers_site_check_leaves_nothing_in_the_system_temp():
    before = set(Path(tempfile.gettempdir()).glob("mace-site-check-*"))
    listed_p5_i.site_check_slurm("ws1.example.org")
    assert set(Path(tempfile.gettempdir()).glob("mace-site-check-*")) - before == set()
