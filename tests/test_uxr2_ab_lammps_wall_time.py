"""A LAMMPS run shorter than a second stores its "Loop time" as its wall time (U-388, EXT-22).

LAMMPS prints "Total wall time: 0:00:00" for a run under one second, and that 0 was the stored wall time. The run
blocks print their own "Loop time of <seconds> on <n> procs ..." (the suite's SOD NVT: 0.319073 and 2.9075e-06 s);
their sum is the wall time when the total reads 0:00:00. A total of a second or more is kept. Independent source:
the log's own lines, read here.
"""
import lzma
import re
import shutil
import sqlite3

import pytest

from test_value_parity_routes import REPO_ROOT, cli

SUITE = REPO_ROOT / "examples" / "suite" / "lammps"
MD = SUITE / "1-porous" / "SOD" / "MD"


def _copy(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.name.endswith(".xz"):
            (dst / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        elif p.is_file():
            shutil.copyfile(p, dst / p.name)
    return dst


def _loop_times(text):
    return sum(float(x) for x in re.findall(r"^Loop time of (\S+) on", text, re.M))


def test_the_loop_time_is_read_when_the_total_is_zero():
    from mace.codes.lammps import read
    log = next(MD.glob("*.log"))
    text = log.read_text()
    assert "Total wall time: 0:00:00" in text
    assert read.facts(log).raw["wall_time_s"] == pytest.approx(_loop_times(text), rel=1e-12)
    assert _loop_times(text) == pytest.approx(0.319073 + 2.9075e-06, rel=1e-12)


def test_the_stored_wall_time(tmp_path):
    _copy(MD, tmp_path / "s" / "MD")
    cli(tmp_path, "analyze", "--extract-properties", tmp_path / "s", "--db-path", tmp_path / "m.db")
    with sqlite3.connect(str(tmp_path / "m.db")) as conn:
        (v,) = conn.execute("SELECT property_value FROM properties WHERE property_name = 'wall_time_s'").fetchone()
    assert v == pytest.approx(0.319073 + 2.9075e-06, rel=1e-12)


def test_a_total_of_a_second_or_more_is_kept(tmp_path):
    from mace.codes.lammps import read
    dst = next(_copy(MD, tmp_path / "MD").glob("*.log"))
    dst.write_text(dst.read_text().replace("Total wall time: 0:00:00", "Total wall time: 0:01:05"))
    assert read.facts(dst).raw["wall_time_s"] == 65
