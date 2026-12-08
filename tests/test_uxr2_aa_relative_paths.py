"""A database built with --relative-paths records the band and DOS files its analysis read relative to its folder
(U-374, EXT-23), as it records the calculations' outputs. ``band_file_analyzed`` and ``doss_file_analyzed`` held the
builder's absolute path, so a copied suite showed "Band file read /home/.../hBN_band.BAND.DAT". Without the flag the
paths stay absolute, as before. Through mace_cli on the example suite's hBN BAND and DOSS runs.
"""
from pathlib import Path

from test_uxr2_aa_util import SUITE, age, build, rows, unpack

KEYS = ("band_file_analyzed", "doss_file_analyzed")


def _folder(tmp_path):
    d = tmp_path / "runs"
    unpack(SUITE / "3-slab-2d" / "hBN" / "BAND", d / "hBN" / "BAND")
    unpack(SUITE / "3-slab-2d" / "hBN" / "DOSS", d / "hBN" / "DOSS")
    age(tmp_path)
    return d


def test_relative_with_the_flag(tmp_path):
    d = _folder(tmp_path)
    build(tmp_path, d, d / "materials.db", "--register", "--relative-paths")
    band, doss = rows(d / "materials.db", "/hBN_band.out"), rows(d / "materials.db", "/hBN_doss.out")
    assert (band["band_file_analyzed"], band["doss_file_analyzed"], doss["doss_file_analyzed"]) == (
        "hBN/BAND/hBN_band.BAND.DAT", "hBN/DOSS/hBN_doss.DOSS.DAT", "hBN/DOSS/hBN_doss.DOSS.DAT")
    for value in (band["band_file_analyzed"], doss["doss_file_analyzed"]):
        assert (d / value).is_file(), value


def test_absolute_without_it(tmp_path):
    d = _folder(tmp_path)
    build(tmp_path, d, tmp_path / "abs.db", "--register")
    band = rows(tmp_path / "abs.db", "/hBN_band.out")
    for key, rel in zip(KEYS, ("hBN/BAND/hBN_band.BAND.DAT", "hBN/DOSS/hBN_doss.DOSS.DAT")):
        assert Path(band[key]).is_absolute() and Path(band[key]).resolve() == (d / rel).resolve(), band[key]
