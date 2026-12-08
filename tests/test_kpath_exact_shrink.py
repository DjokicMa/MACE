"""Special k-points must be written exactly: the shrink is raised to fit them.

BAND (properties, manual p.311) and the phonon BANDS block write each segment
end as integers in units of 1/ISS. Hexagonal K = (1/3, 1/3, 0) and
H = (1/3, 1/3, 1/2) are only whole numbers of 1/ISS steps when ISS is a
multiple of 3; with the usual ISS = 16 they were rounded to 5/16 = 0.3125.
The shrink is already raised when it is too small for a path; it is now also
raised to the next common multiple of the points' denominators.
"""
import contextlib
import io
from fractions import Fraction

import pytest

from mace.codes.crystal.d3.d3_kpoints import (get_band_path_from_symmetry,
                        get_kpoint_coordinates_from_labels,
                        scale_kpoint_segments)
from mace.codes.crystal.d12.d12_calc_freq import write_frequency_section

def _assert_exact(frac_segments, int_segments, shrink):
    for frac, ints in zip(frac_segments, int_segments):
        for f, i in zip(frac, ints):
            assert Fraction(i, shrink) == Fraction(f).limit_denominator(1000), (frac, ints, shrink)


@pytest.mark.parametrize("shrink_in,shrink_out", [(16, 18), (4, 6), (8, 12), (18, 18), (12, 12)])
def test_hexagonal_path_scales_to_exact_thirds(shrink_in, shrink_out):
    labels = get_band_path_from_symmetry(194, "P")
    frac = get_kpoint_coordinates_from_labels(labels, 194, "P")
    ints, shrink = scale_kpoint_segments(frac, shrink_in)
    assert shrink == shrink_out
    _assert_exact(frac, ints, shrink)


def test_quarter_points_are_not_rounded_at_shrink_6():
    """W = (1/2, 1/4, 3/4): 6/4 = 1.5 was rounded to 2 (1/3 instead of 1/4)."""
    frac = [[0.5, 0.25, 0.75, 0.0, 0.0, 0.0]]
    ints, shrink = scale_kpoint_segments(frac, 6)
    assert shrink == 8
    assert ints == [[4, 2, 6, 0, 0, 0]]


def test_seekpath_library_conversion_keeps_thirds_exact():
    """convert_to_mace_format (seekpath library route) had the same rounding."""
    seekpath_interface = pytest.importorskip("mace.codes.crystal.d3.seekpath_interface")
    result = {
        "point_coords": {"GAMMA": [0.0, 0.0, 0.0], "M": [0.5, 0.0, 0.0],
                         "K": [1 / 3, 1 / 3, 0.0]},
        "path": [("GAMMA", "M"), ("M", "K"), ("K", "GAMMA")],
        "has_inversion_symmetry": True,
    }
    segments, _, info = seekpath_interface.convert_to_mace_format(result, shrink_factor=16)
    # The library route no longer starts from shrink_factor (16, raised to
    # 18): ISS is the lowest common denominator of the fixed points, 6 here
    # (test_kpath_library_iss.py). The thirds are still exact.
    assert info["shrink_factor"] == 6
    assert segments[1] == [3, 0, 0, 2, 2, 0]


def test_phonon_bands_header_matches_exact_hexagonal_points():
    """The phonon BANDS block writes the raised ISS with the exact points."""
    settings = {"dispersion": True,
                "bands": {"path_method": "coordinates", "path": "auto",
                          "format": "vectors", "shrink": 16, "npoints": 100}}
    buf = io.StringIO()
    write_frequency_section(buf, settings, "hexagonal", 194)
    lines = buf.getvalue().splitlines()
    i = lines.index("BANDS")
    assert lines[i + 1] == "18 100"
    records = [[int(v) for v in ln.split()] for ln in lines[i + 3:i + 3 + int(lines[i + 2])]]
    assert [6, 6, 0] in [r[:3] for r in records] + [r[3:] for r in records]



def test_an_edited_point_stays_exact_when_the_iss_is_raised_for_thirds():
    """An added point at 0.123 raised the ISS to 1000, then the thirds and
    quarters raised it to 1008, where 0.123 is written as 124/1008 = 0.12302.
    The ISS is now a common multiple of both, so every point is exact."""
    frac = [[0.0, 0.0, 0.0, 1 / 3, 1 / 3, 0.0], [1 / 3, 1 / 3, 0.0, 0.25, 0.0, 0.0],
            [0.25, 0.0, 0.0, 0.123, 0.0, 0.0]]
    with contextlib.redirect_stdout(io.StringIO()):
        ints, shrink = scale_kpoint_segments(frac, 16)
    assert shrink == 3000
    _assert_exact(frac, ints, shrink)


def test_the_corpus_band_deck_with_an_edited_point_is_exact():
    """The reviewer's recipe: write_band_deck on the corpus diamond BAND deck
    with added points at (0.123, 0, 0) and (1/3, 1/3, 0)."""
    from conftest import find_data
    from mace.codes.crystal.d3 import d3_band_path as bp

    computed = find_data("BAND/1_dia*_band.d3").read_text()
    deck = bp.parse_band_deck(computed)
    segs = [dict(s) for s in deck["segments"]]
    path = segs + [{"from": segs[-1]["to"], "to": "P1", "k_to": [0.123, 0.0, 0.0]},
                   {"from": "P1", "to": "P2", "k_from": [0.123, 0.0, 0.0], "k_to": [1 / 3, 1 / 3, 0.0]}]
    with contextlib.redirect_stdout(io.StringIO()):
        text = bp.write_band_deck(computed, path, scale_kpoint_segments)
    lines = text.splitlines()
    iss = int(lines[2].split()[1])
    last = [int(v) for v in lines[-2].split()]
    assert Fraction(last[0], iss) == Fraction(123, 1000), (iss, last)
    assert Fraction(last[3], iss) == Fraction(1, 3), (iss, last)
