"""A phonon dispersion run's summary keys describe the whole path (U-370, EXT-10).

A PHONON_BAND or PHONON_DOS output prints one mode table per k point ("DISPERSION K POINT NUMBER n COORD: R( a b c
)"). The extractor read the first table with a header (diamond's k point 2 of 400) and dropped its three lowest modes
as rigid-body motions: "Lowest frequency 1120.84", "Highest 1258.71 cm⁻¹" for one arbitrary k point, while the
path's highest mode is 1387.8592 (path 1, next to Γ; Γ's own optical mode is 1379.9076; the stored band array,
from the run's fort.25, tops out at the same 0.1721 eV). Now the lowest and highest are taken over every k point (the
rigid-body modes are left out at Γ only), the mode list is the Γ table's, and a mode below -20 cm⁻¹ at any k
point is imaginary (the largest number at one k point). hBN's six negative modes at Γ (-3.48, -3.48, -0.17 twice)
are its rigid-body modes, not imaginary ones. Through mace_cli on the example suite's six dispersion runs; every
number is read here from the output's own tables.
"""
import re

import pytest

from test_uxr2_aa_util import suite_rows, suite_text

HEAD = re.compile(r"DISPERSION K POINT NUMBER\s+\d+\s+COORD:\s*[A-Z]\(\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*\)")
ROW = re.compile(r"^\s*(\d+)-\s*(\d+)\s+(-?\d\.\d+E[-+]\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)")


def _blocks(text):
    """[(is Γ, [one frequency per mode])] of every k point's table."""
    heads = list(HEAD.finditer(text))
    out = []
    for i, h in enumerate(heads):
        seg = text[h.end():heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        freqs, started = [], False
        for line in seg.splitlines():
            m = ROW.match(line)
            if m:
                started = True
                freqs += [float(m.group(4))] * (int(m.group(2)) - int(m.group(1)) + 1)
            elif started and line.strip():
                break
        out.append((all(int(x) == 0 for x in h.groups()), freqs))
    return out


RUNS = [("2-dense-3d", "diamond", "PHONON_BAND"), ("2-dense-3d", "diamond", "PHONON_DOS"),
        ("3-slab-2d", "hBN", "PHONON_BAND"), ("3-slab-2d", "hBN", "PHONON_DOS"),
        ("4-polymer-1d", "polyacetylene", "PHONON_BAND"), ("4-polymer-1d", "polyacetylene", "PHONON_DOS")]


@pytest.mark.parametrize("parts", RUNS)
def test_the_whole_path(tmp_path, parts):
    blocks = _blocks(suite_text(*parts))
    assert len(blocks) > 1
    gamma = next(f for g, f in blocks if g)
    got, _ = suite_rows(tmp_path, *parts)
    assert got["highest_frequency_cm"] == max(f for _, fs in blocks for f in fs)
    # the mode list: the Γ table, one row per printed row
    listed = [m["frequency_cm"] for m in got["vibrational_frequencies"]
              for _ in range(m["mode_end"] - m["mode_start"] + 1)]
    assert listed == gamma and got["num_vibrational_modes_total"] == len(gamma)
    if parts[1] != "polyacetylene":           # a crystal or slab: 3 rigid-body modes at Γ (a chain's: U-375)
        lows = [min(sorted(fs, key=abs)[3:]) if g else min(fs) for g, fs in blocks if fs]
        assert got["lowest_frequency_cm"] == min(lows)


def test_diamond_and_hbn():
    diamond = _blocks(suite_text("2-dense-3d", "diamond", "PHONON_BAND"))
    assert max(f for _, fs in diamond for f in fs) == 1387.8592
    assert next(fs for g, fs in diamond if g)[3:] == [1379.9076] * 3
    hbn = _blocks(suite_text("3-slab-2d", "hBN", "PHONON_BAND"))
    assert sorted(f for g, fs in hbn if g for f in fs if f < 0) == [-3.479, -3.479, -3.479, -3.479, -0.1657, -0.1657]


@pytest.mark.parametrize("parts, n", [(RUNS[0], 0), (RUNS[2], 0), (RUNS[4], 1)])
def test_imaginary_anywhere_on_the_path(tmp_path, parts, n):
    blocks = _blocks(suite_text(*parts))
    worst = max(sum(1 for f in (sorted(fs, key=abs)[3:] if g else fs) if f <= -20.0) for g, fs in blocks)
    got, _ = suite_rows(tmp_path, *parts)
    assert got["num_imaginary_frequencies"] == worst == n
