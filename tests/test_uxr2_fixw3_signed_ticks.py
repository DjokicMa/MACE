"""A COOP or −COHP panel beside the bands labels both sides of zero, also when it is narrow (FIX-W3 row 3).

The suite's diamond COOP run computes COOP and COHP. In the window E_F + 0.25 ± 6 eV its −COHP runs from −0.959 to
+0.621 (130 of its 702 points antibonding, the largest excursion among them): the signed axis spans ±1.036, its nice
step is 0.5, and the seam rule (U-128, U-129: no tick within 4 % of the left edge) leaves −0.5, 0, 0.5 and 1. Under
NARROW_PANEL px the panel keeps at most three ticks; "every other one, zero kept" then left 0 and 1, so the
antibonding side of the axis had no label. With ticks on both sides of zero kept, the three are zero and its two
neighbors, one on each side. Both builders (``bandfig.js`` ``seamTicks``, ``plotly_bands.seam_ticks``) give the same
ticks (``test_plotly_bands._compare``); the values are read from the run's own payload here.
"""
import shutil

import pytest

from test_plotly_bands import _case, _compare, _python, _suite_dir
from mace.gui import results

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node not installed")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("signed")
    band = results.band_data(_suite_dir(tmp, "2-dense-3d/diamond/BAND") / "diamond_band.BAND.DAT")
    f25 = _suite_dir(tmp, "2-dense-3d/diamond/COOP") / "diamond_coop.f25"
    return band, {q: results.dos_data(f25, coop=q) for q in ("COOP", "COHP")}


@pytest.mark.parametrize("shift", [0.0, 0.25])
@pytest.mark.parametrize("quantity", ["COOP", "COHP"])
def test_a_narrow_signed_panel_labels_both_sides_of_zero(runs, tmp_path, quantity, shift):
    band, pays = runs
    pay = pays[quantity]
    # the run's own values in the window drawn: both signs (bonding and antibonding)
    shown = [v for p in pay["projections"] for v, e in zip(p["up"], pay["energy"]) if -6 <= e - shift <= 6]
    assert min(shown) < 0 < max(shown)
    cases = [_case(band, pay, o={"shift": shift}, width=560), _case(band, pay, o={"shift": shift})]
    _compare(cases, tmp_path)
    narrow, wide = (_python(c)["layout"]["xaxis2"] for c in cases)
    lo, hi = narrow["range"]
    assert lo < 0 < hi and narrow["range"] == wide["range"]
    assert len(narrow["tickvals"]) <= 3, narrow["tickvals"]
    for ax in (narrow, wide):
        assert 0 in ax["tickvals"], ax["tickvals"]
        assert any(v < 0 for v in ax["tickvals"]) and any(v > 0 for v in ax["tickvals"]), ax["tickvals"]
        assert all(v - lo > 0.04 * (hi - lo) or v == 0 for v in ax["tickvals"]), ax["tickvals"]      # the seam rule
        assert [float(t.replace("−", "-")) for t in ax["ticktext"]] == pytest.approx(ax["tickvals"])
