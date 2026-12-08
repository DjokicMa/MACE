"""FIX-W12-DOS: the DOS analysis's carrier keys at 298.15 K beside the 300 K ones (round 20: "compute at
298.15 K under new _298k names, keep the _300k keys holding true 300 K values, GUI shows 298.15 K").

* a hand calculation on parabolic bands: n_i(298.15 K) / n_i(300 K) and the intrinsic level;
* the _300k keys keep true 300 K values (the values at the W12 base, the refactor oracle);
* the carrier property declares each _298k output before its _300k twin, with its own label and unit;
* the W12-dos-298k pin's adapter on the suite (tests/listed_fix_w12_dos.py).
No corpus; the suite runs are staged from examples/suite."""
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import listed_fix_w12_dos as A
from mace.properties import registry as R
from mace.properties.defs import dos_analysis as DA

K_B = 8.617333262e-5                       # eV/K, CODATA 2018
DIAMOND = "examples/suite/2-dense-3d/diamond/DOSS/diamond_doss.out.xz"
HBN = "examples/suite/3-slab-2d/hBN/DOSS/hBN_doss.out.xz"
POLYACETYLENE = "examples/suite/4-polymer-1d/polyacetylene/DOSS/polyacetylene_doss.out.xz"


# ------------------------------------------------------------------ 1. hand calculation, parabolic bands
def _parabolic(a_v=1.0, a_c=1.0, ev=0.0, ec=1.0, h=2e-4):
    """A DOS of two parabolic bands, g_v = a_v sqrt(E_v - E) and g_c = a_c sqrt(E - E_c) (states/eV/cell),
    on a uniform grid from 3 eV below E_v to 3 eV above E_c (both edges on the grid)."""
    E = ev - 3.0 + h * np.arange(int(round((ec - ev + 6.0) / h)) + 1)
    g = np.where(E <= ev, a_v * np.sqrt(np.clip(ev - E, 0, None)), 0.0) \
        + np.where(E >= ec, a_c * np.sqrt(np.clip(E - ec, 0, None)), 0.0)
    return E, g


def _stored(monkeypatch, E, g, vbm, cbm, dim=3, size=1e-23):
    """The carrier property's stored values for a DOS (E, g) whose edges are (vbm, cbm)."""
    d = {"energy": E, "channels": ("total",), "spin_polarized": False,
         "projections": [{"label": "Total", "element": None, "orbital": None, "dos": {"total": g}}]}
    monkeypatch.setattr(DA, "_dos_file", lambda ctx: d)
    monkeypatch.setattr(DA, "_cell", lambda ctx, dm: (size, {3: "cm⁻³", 2: "cm⁻²", 1: "cm⁻¹"}[dm]))
    vals = {"dos_is_metallic": False, "dos_structure": {"vbm_ev": vbm, "cbm_ev": cbm}}
    ctx = SimpleNamespace(dimensionality=dim, value=vals.get)
    return DA._carrier_concentration(ctx)


def test_298k_over_300k_by_hand(monkeypatch):
    # Non-degenerate parabolic bands: n = A (kT)^{3/2} (sqrt(pi)/2) exp(-(E_c - mu)/kT), p likewise, so
    # n_i = sqrt(n p) is proportional to T^{3/2} exp(-E_g / 2kT) and, with E_g = 1.0 eV,
    #   n_i(298.15) / n_i(300) = (298.15/300)^{3/2} exp(-E_g/(2k) (1/298.15 - 1/300))
    #   1/298.15 - 1/300 = 2.0683e-5 K^-1; E_g/2k = 5802.3 K; exp(-0.12001) = 0.88691;
    #   (0.993833)^{1.5} = 0.99076; product 0.87872 (k = 8.617333262e-5 eV/K, CODATA 2018).
    hand = (298.15 / 300.0) ** 1.5 * math.exp(-1.0 / (2 * K_B) * (1 / 298.15 - 1 / 300.0))
    assert hand == pytest.approx(0.87872, abs=1e-5)
    E, g = _parabolic()
    v = _stored(monkeypatch, E, g, 0.0, 1.0)
    ratio = v["intrinsic_carrier_concentration_298k_cm3"] / v["intrinsic_carrier_concentration_300k_cm3"]
    assert ratio == pytest.approx(0.87872, rel=1e-3)
    # equal masses (a_v = a_c): E_i = (E_v + E_c)/2 + (3/4) kT ln(m_v/m_c) = 0.5 eV at both temperatures
    assert v["intrinsic_fermi_level_298k_ev"] == pytest.approx(0.5, abs=1e-3)
    assert v["intrinsic_fermi_level_300k_ev"] == pytest.approx(0.5, abs=1e-3)


def test_unequal_masses_shift_the_intrinsic_level_by_hand(monkeypatch):
    # a_v / a_c = 8 = (m_v/m_c)^{3/2}, so m_v/m_c = 4 and E_i = 0.5 + (3/4) kT ln 4 eV:
    #   298.15 K: kT = 0.0256926 eV, (3/4)(0.0256926)(1.386294) = 0.026713 -> 0.526713 eV
    #   300 K:    kT = 0.0258520 eV, (3/4)(0.0258520)(1.386294) = 0.026879 -> 0.526879 eV
    E, g = _parabolic(a_v=8.0)
    v = _stored(monkeypatch, E, g, 0.0, 1.0)
    assert v["intrinsic_fermi_level_298k_ev"] == pytest.approx(0.526713, abs=1e-3)
    assert v["intrinsic_fermi_level_300k_ev"] == pytest.approx(0.526879, abs=1e-3)
    assert v["intrinsic_fermi_level_300k_ev"] > v["intrinsic_fermi_level_298k_ev"]


# ------------------------------------------------------------------ 2. the _300k keys hold true 300 K
def test_each_curve_names_its_temperature(monkeypatch):
    E, g = _parabolic()
    v = _stored(monkeypatch, E, g, 0.0, 1.0)
    # the temperatures of round 20: 298.15 K for the _298k keys, 300 K for the _300k keys
    assert v["carrier_concentration_298k"]["temperature_k"] == 298.15
    assert v["carrier_concentration_300k"]["temperature_k"] == 300.0
    assert DA.TEMPERATURE_K == 300.0 and DA.TEMPERATURE_298K == 298.15
    # the same Fermi-level grid, the curve's own temperature
    assert v["carrier_concentration_298k"]["mu_ev"] == v["carrier_concentration_300k"]["mu_ev"]
    kT = K_B * 298.15
    n, p = DA.carriers(E, g, 0.0, 1.0, 298.15, [0.5])
    assert v["carrier_concentration_298k"]["intrinsic"]["n"] == pytest.approx(
        DA.carriers(E, g, 0.0, 1.0, 298.15, [v["intrinsic_fermi_level_298k_ev"]])[0][0] / 1e-23)
    # n(0.5 eV) at 298.15 K by hand: A (kT)^{3/2} (sqrt(pi)/2) exp(-0.5/kT), A = 1
    assert n[0] == pytest.approx(kT ** 1.5 * math.sqrt(math.pi) / 2 * math.exp(-0.5 / kT), rel=1e-3)


# the _300k values of three suite DOSS runs at the W12 base (refactor oracle: the value at the W12
# base, recorded on dev-intel18 and the same under the three interpreters), before D18
BASE_300K = {
    DIAMOND: {"intrinsic_fermi_level_300k_ev": 2.970598244191048,
              "intrinsic_carrier_concentration_300k_cm3": 1.4876884321069556e-31,
              "intrinsic": (2.970598244191048, 1.4876887417647843e-31, 1.4876881224491912e-31),
              "points": 301},
    HBN: {"intrinsic_fermi_level_300k_ev": 3.0702258193410596,
          "intrinsic_carrier_concentration_300k_cm2": 1.810793355587246e-38,
          "intrinsic": (3.0702258193410596, 1.8107951449356468e-38, 1.8107915662406134e-38),
          "points": 301},
    POLYACETYLENE: {"intrinsic_fermi_level_300k_ev": 0.4397399259294257,
                    "intrinsic_carrier_concentration_300k_cm1": 0.017372896252592127,
                    "intrinsic": (0.4397399259294257, 0.01737288645648325, 0.01737290604870653),
                    "points": 150},
}


@pytest.fixture(scope="module")
def suite_runs():
    out = {}
    for rel in BASE_300K:
        with tempfile.TemporaryDirectory(prefix="fixw12dos-") as d:
            out[rel] = A.extract(rel, Path(d))
    return out


#: the runs whose DOS gap's first grid point, dos_structure's VBM, lies above E_F (vbm_ev at the W12 base: hBN
#: +0.1011, polyacetylene +0.00133 eV; diamond -0.00033 eV): with D18 that point is counted in the valence band
#: (it equals the VBM there; dos_analysis.edge_tolerances keeps it so), which raises p(mu), the intrinsic level and n_i
EDGE_TIE = {HBN, POLYACETYLENE}


@pytest.mark.parametrize("rel", list(BASE_300K), ids=["diamond", "hBN", "polyacetylene"])
def test_the_300k_keys_keep_true_300k_values(suite_runs, rel):
    p, base = suite_runs[rel], BASE_300K[rel]
    c = p["carrier_concentration_300k"]
    assert c["temperature_k"] == 300.0 and len(c["mu_ev"]) == base["points"]
    for k, v in base.items():
        if not k.endswith(("_ev", "_cm1", "_cm2", "_cm3")):
            continue
        if rel in EDGE_TIE:
            assert p[k] > v, k                                 # the edge point joins the valence band
        else:
            # D18 moves the energies by 5.05e-7 relative, n_i through exp(-E/kT) by about (E/kT) 5e-7
            assert p[k] == pytest.approx(v, rel=1e-4), k


@pytest.mark.parametrize("rel", list(BASE_300K), ids=["diamond", "hBN", "polyacetylene"])
def test_the_298k_keys_are_stored_beside_them(suite_runs, rel):
    p = suite_runs[rel]
    dim = {DIAMOND: 3, HBN: 2, POLYACETYLENE: 1}[rel]
    c, c3 = p["carrier_concentration_298k"], p["carrier_concentration_300k"]
    assert c["temperature_k"] == 298.15 and c["mu_ev"] == c3["mu_ev"]
    assert {k for k in p if "_298k" in k} == {"carrier_concentration_298k", "intrinsic_fermi_level_298k_ev",
                                             f"intrinsic_carrier_concentration_298k_cm{dim}"}
    # the gap is wide (E_g / 2kT > 30): n_i falls with T as exp(-E_g/2kT), the level stays inside the gap
    ni = f"intrinsic_carrier_concentration_{{}}_cm{dim}"
    assert p[ni.format("298k")] < p[ni.format("300k")]
    assert c["vbm_ev"] < p["intrinsic_fermi_level_298k_ev"] < c["cbm_ev"]


#: the hartree the DOSS.DAT energies are read with here: the plotters' (Plotting/ipDOS_V2.py, which the DOS
#: analysis reads the grid through), CODATA 2018 since D18
PLOT_HA = 27.211386245988


def _doss_by_hand(dat):
    """(E in eV, the total DOS of both spins in states/eV/cell) of a DOSS.DAT, read here by a parser of its
    own: the header's NEPTS/NPROJ/NSPIN, the last projection column (the total) of each spin block, alpha
    minus beta (the beta block is written negative), CRYSTAL's two window-edge pile-up bins left out."""
    lines = dat.read_text().splitlines()
    head = next(ln for ln in lines if "NEPTS" in ln).split()
    ne, npr, nspin = (int(head[head.index(w) + 1]) for w in ("NEPTS", "NPROJ", "NSPIN"))
    vals = [float(v) for ln in lines if ln.strip() and ln.lstrip()[0] not in "#@&" for v in ln.split()]
    rows = np.array(vals).reshape(-1, 1 + npr)
    E = rows[:ne, 0] * PLOT_HA
    tot = [rows[s * ne:(s + 1) * ne, -1] for s in range(nspin)]
    g = np.clip((tot[0] - tot[1] if nspin == 2 else tot[0]) / PLOT_HA, 0, None)
    g[1] = g[-2] = 0.0
    return E, g


@pytest.mark.parametrize("rel", list(BASE_300K), ids=["diamond", "hBN", "polyacetylene"])
def test_the_298k_values_by_hand(suite_runs, rel, tmp_path):
    # the pin's expected values (W12-dos-298k.json) are these: n = int_CB g f and p = int_VB g (1 - f) at the
    # stored intrinsic level, by the trapezoid rule on the DOSS.DAT grid with the gap emptied, per cell size
    p = suite_runs[rel]
    c = p["carrier_concentration_298k"]
    vbm, cbm, size, dim = c["vbm_ev"], c["cbm_ev"], c["cell_size"], c["dimensionality"]
    E, g = _doss_by_hand(A.stage(A.REPO_ROOT / rel.replace(".out.xz", ".DOSS.DAT.xz"), tmp_path))
    g[(E > vbm) & (E < cbm)] = 0.0
    kT = K_B * 298.15
    mu = p["intrinsic_fermi_level_298k_ev"]
    cb, vb = E >= cbm, E <= vbm
    trapz = getattr(np, "trapezoid", None) or np.trapz
    with np.errstate(over="ignore"):              # exp overflows to inf far from mu: f = 0 there
        n = trapz(g[cb] / (1 + np.exp((E[cb] - mu) / kT)), E[cb]) / size
        pp = trapz(g[vb] / (1 + np.exp((mu - E[vb]) / kT)), E[vb]) / size
    assert n == pytest.approx(pp, rel=1e-4)                # intrinsic: n = p
    assert p[f"intrinsic_carrier_concentration_298k_cm{dim}"] == pytest.approx(math.sqrt(n * pp), rel=1e-3)
    assert c["intrinsic"]["n"] == pytest.approx(n, rel=1e-3) and c["intrinsic"]["p"] == pytest.approx(pp, rel=1e-3)


# ------------------------------------------------------------------ 3. order, labels, units
def test_every_298k_output_comes_before_its_300k_twin():
    R.load()
    outs = [o for o in R.properties() if o.name == "carrier_concentration"][0].outputs
    names = [o.name for o in outs]
    twins = [n for n in names if "_300k" in n]
    assert len(twins) == 5
    for n300 in twins:
        n298 = n300.replace("_300k", "_298k")
        assert names.index(n298) < names.index(n300), n298
        o298, o300 = outs[names.index(n298)], outs[names.index(n300)]
        assert "298.15 K" in o298.label and "300 K" not in o298.label
        assert "300 K" in o300.label and "298.15" not in o300.label
        assert (o298.unit, o298.type, o298.blob) == (o300.unit, o300.type, o300.blob)
    # every _298k output first: the Properties tab sorts a group's rows by name, and "298k" sorts first too
    assert all("_298k" in n for n in names[:5]) and all("_300k" in n for n in names[5:])
    by_name = sorted(names)                                  # js/lazy/properties_tab.js shownRows: by name
    assert all(by_name.index(n.replace("_300k", "_298k")) < by_name.index(n) for n in twins)


def test_the_display_units_of_the_298k_keys():
    from mace.properties import units as U
    for t in ("298k", "300k"):
        i = U.info(f"intrinsic_carrier_concentration_{t}_cm1")
        assert i["dim"] == "carrier_concentration_1d" and not i["convertible"]


# ------------------------------------------------------------------ 4. the pin's adapter
def test_the_pin_adapter_reads_the_new_keys():
    assert A.carrier_key(DIAMOND, "carrier_concentration_298k")["temperature_k"] == 298.15
    assert A.carrier_key(DIAMOND, "carrier_concentration_300k")["temperature_k"] == 300.0
    assert A.carrier_key(DIAMOND, "intrinsic_carrier_concentration_298k_cm2") is None     # a 3D run


# ------------------------------------------------------------------ 5. the edge rule (an invariance oracle)
HA = 27.211386245988                       # eV per hartree, CODATA 2018 (mace.constants.HARTREE_TO_EV)


def _hartree_dos(scale):
    """A DOS on a hartree grid read with ``HA * scale`` while the edges stay at ``HA``: the extractor reads
    the edges with the exact constant and the plot reader the grid with its own. The gap's first grid point
    (lo = +0.0005 Ha, the VBM of dos_structure) lies just above E_F and carries DOS (its s share differs from
    the band's); the CBM is the grid point 37 steps up."""
    x = 0.0005 + 0.001 * np.arange(-200, 400)          # Ha
    lo, hi = 200, 237                                    # the VBM and CBM grid points
    g = np.zeros_like(x)
    g[:lo] = np.sqrt(0.0005 - x[:lo])
    g[lo] = 0.5 * g[lo - 1]
    g[hi:] = np.sqrt(x[hi:] - x[hi] + 0.001)
    s = 0.2 * g
    s[lo] = g[lo]                                        # the edge point is all s
    E = x * HA * scale
    d = {"energy": E, "channels": ("total",), "spin_polarized": False,
         "projections": [{"label": "C (s)", "element": "C", "orbital": "s", "dos": {"total": s}},
                         {"label": "C (p)", "element": "C", "orbital": "p", "dos": {"total": g - s}},
                         {"label": "Total", "element": None, "orbital": None, "dos": {"total": g}}]}
    return d, float(x[lo]) * HA, float(x[hi]) * HA


def _run(monkeypatch, scale):
    d, vbm, cbm = _hartree_dos(scale)
    monkeypatch.setattr(DA, "_dos_file", lambda ctx: d)
    monkeypatch.setattr(DA, "_cell", lambda ctx, dm: (1e-23, "cm⁻³"))
    vals = {"dos_is_metallic": False, "dos_structure": {"vbm_ev": vbm, "cbm_ev": cbm}}
    ctx = SimpleNamespace(dimensionality=3, value=vals.get)
    masks = DA.bands(d["energy"], vbm, cbm) if hasattr(DA, "bands") else (None, None)
    return (d, *masks, DA._carrier_concentration(ctx), DA._band_edge_character(ctx))


def test_the_edge_point_belongs_to_its_band_whatever_the_constant(monkeypatch):
    # the grid read with HA (1 - 1e-6), HA and HA (1 + 1e-6): the band of every grid point is the same, so
    # the stored values move only by the energies themselves (about (E/kT) 1e-6), not by an edge point
    # that falls on the other side of the VBM
    runs = {s: _run(monkeypatch, s) for s in (1 - 1e-6, 1.0, 1 + 1e-6)}
    d0, vb0, cb0, c0, b0 = runs[1.0]
    for s, (d, vb, cb, c, b) in runs.items():
        for k in ("intrinsic_fermi_level_298k_ev", "intrinsic_fermi_level_300k_ev",
                  "intrinsic_carrier_concentration_298k_cm3", "intrinsic_carrier_concentration_300k_cm3"):
            assert c[k] == pytest.approx(c0[k], rel=1e-4), (s, k)
        for k in ("vbm_character_fraction", "cbm_character_fraction"):
            assert b[k] == pytest.approx(b0[k], rel=1e-5), (s, k)
        assert b["vbm_character"] == b0["vbm_character"]
    assert vb0[200] and not cb0[200] and not vb0[201] and cb0[237] and not cb0[236]
    for s, (d, vb, cb, c, b) in runs.items():
        assert (vb == vb0).all() and (cb == cb0).all(), s


def test_no_point_is_in_both_bands_in_a_gap_below_one_step():
    E = 0.01 * np.arange(-50, 50)
    vbm, cbm = E[50] - 0.003, E[50] + 0.002              # a gap of half a grid step around E[50]
    vb, cb = DA.bands(E, vbm, cbm)
    assert not (vb & cb).any()
    assert not vb[50] and not cb[50] and vb[49] and cb[51]   # the plain comparison there
    # a gap of exactly one step keeps both edge points in their bands
    vb, cb = DA.bands(E, E[50], E[51])
    assert vb[50] and cb[51] and not (vb & cb).any()
