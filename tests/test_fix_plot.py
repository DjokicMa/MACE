"""FIX-PLOT: the spin label of a band or DOS plot, a molecule's HOMO in mace plotting's matplotlib
figures, and the POTC run's Fermi energy on the vacuum scale.

* B16: a spin-polarized run (two spin blocks, "UNRESTRICTED OPEN SHELL") whose spin-up and
  spin-down bands are bit-equal is "identical (non-magnetic)": one set drawn, keyed "α = β
  (non-magnetic)" in the GUI (bandfig.js), the plotly figures, the matplotlib figures and the
  gallery; only a run with one spin block (no beta block read) is "closed shell". The example
  suite's five BAND runs are such runs (MACE's spin-polarized default on non-magnetic materials).
* REV-W11b finding 3: the matplotlib plotters (Plotting/ipBANDS_V2.py, ipDOS_V2.py) take the run's
  fermi_label from mace plotting (bandos_cli hands it over, as the plotly path's payload carries it):
  a molecule's axis, Fermi line and composition note say HOMO.
* REV-W11b finding 4 (A8): the POTC run's E_F (the vacuum scale's maxV) is read by the shared
  reader, fermi_level.output_fermi, so the dotted line and the readout agree.

The inputs are the example suite's files and tests/fixtures/gui_parity/mgo_doss.* (a real
"RESTRICTED CLOSED SHELL" DOSS run, NSPIN 1), staged into tmp_path; no corpus.
"""
import re
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import REPO_ROOT
from helpers import mace_env, run_mace
from listed_fix_plot import _dos_label, nspin1, stage

sys.path.insert(0, str(REPO_ROOT / "Plotting"))

SUITE = REPO_ROOT / "examples" / "suite"
BAND_RUNS = ["1-porous/SOD/BAND/SOD_band", "2-dense-3d/diamond/BAND/diamond_band", "3-slab-2d/graphene/BAND/graphene_band",
             "3-slab-2d/hBN/BAND/hBN_band", "4-polymer-1d/polyacetylene/BAND/polyacetylene_band"]
DIAMOND_BAND = SUITE / "2-dense-3d/diamond/BAND/diamond_band.BAND.DAT.xz"
DIAMOND_DOSS = SUITE / "2-dense-3d/diamond/DOSS/diamond_doss.DOSS.DAT.xz"
MGO_DOSS = REPO_ROOT / "tests/fixtures/gui_parity/mgo_doss.DOSS.DAT.gz"
NON_MAGNETIC, CLOSED = "α = β (non-magnetic)", "α = β (closed shell)"


def _ipb():
    from mace.gui import results
    return results._plotters()[0]


def _staged(tmp_path, src, name):
    d = tmp_path / name
    d.mkdir()
    return stage(src, d)


def _spin_keys(fig):
    return [t["name"] for t in fig["data"] if t.get("meta") == "key-spin"]


def _figure(band, dos):
    from mace.plotting import plotly_bands as PB
    return PB.figure(band, dos, {}, PB.opts_for())


# ---------------------------------------------------------------- (a)+(c) one spin rule
def test_spin_state_bit_equal_blocks_are_identical():
    ipb = _ipb()
    a = np.array([[-1.0, 2.0], [-1.1, 2.1]])
    assert ipb.spin_state(a, a.copy()) == ("identical", 0.0)
    assert ipb.spin_state(a, np.zeros_like(a)) == ("closed", 0.0)
    state, diff = ipb.spin_state(a, a + 0.0027)
    assert state == "identical" and diff == pytest.approx(0.0027)
    assert ipb.spin_state(a, a + 0.03)[0] == "polarized"
    assert ipb.spin_line("identical", 0.0) == "Spin up and down are identical (non-magnetic): one set drawn"
    assert ipb.spin_line("identical", 0.0027) == "Spin up and down agree within 2.7 meV (non-magnetic): one set drawn"
    assert ipb.spin_line("closed", 0.0) is None and ipb.spin_line("polarized", 0.03) is None


@pytest.mark.parametrize("run", BAND_RUNS, ids=[r.split("/")[1] for r in BAND_RUNS])
def test_suite_bands_are_a_spin_polarized_run_with_identical_spins(tmp_path, run):
    from mace.gui import results
    path = stage(SUITE / f"{run}.BAND.DAT.xz", tmp_path)
    assert "UNRESTRICTED OPEN SHELL" in path.with_name(path.name.replace(".BAND.DAT", ".out")).read_text()
    _E, B, _Eb, Bb, *_ = _ipb().read_band_data(str(path))
    assert np.array_equal(B, Bb) and np.any(Bb != 0)          # two blocks, bit-equal
    b = results.band_data(path)
    assert b["spin_polarized"] is False and b["spin_identical"] is True
    assert b["spin_max_diff"] == 0.0 and b["down"] is None


def test_one_spin_block_is_closed_shell(tmp_path):
    from mace.gui import results
    b = results.band_data(nspin1(tmp_path))
    assert b["spin_polarized"] is False and b["spin_identical"] is False and b["down"] is None


def test_mace_plotting_matplotlib_says_identical(tmp_path):
    path = _staged(tmp_path, DIAMOND_BAND, "run")
    r = run_mace("plotting", "--band", path, "--backend", "matplotlib", "--format", "png", "-o", tmp_path / "fig",
                 cwd=tmp_path, env=mace_env(tmp_path), timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Spin up and down are identical (non-magnetic): one set drawn" in r.stdout, r.stdout
    assert "closed shell" not in r.stdout


def test_mace_plotting_plotly_says_identical(tmp_path):
    from mace.plotting import plotly_bands as PB
    ok, why = PB.available()
    if not ok:
        pytest.skip(f"plotly/kaleido cannot export here: {why}")
    path = _staged(tmp_path, DIAMOND_BAND, "run")
    r = run_mace("plotting", "--band", path, "--backend", "plotly", "--format", "svg", "-o", tmp_path / "fig",
                 cwd=tmp_path, env=mace_env(tmp_path), timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "spin-polarized, α = β, identical (non-magnetic): one set drawn" in r.stdout, r.stdout


def test_say_spin_lines(capsys):
    from mace.plotting import bandos_cli
    bandos_cli._say_spin(band={"up": [[0]], "spin_polarized": False, "spin_identical": True, "spin_max_diff": 0.0})
    bandos_cli._say_spin(band={"up": [[0]], "spin_polarized": False, "spin_identical": True, "spin_max_diff": 0.003})
    bandos_cli._say_spin(band={"up": [[0]], "spin_polarized": False, "spin_identical": False, "spin_max_diff": 0.0})
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["  1 band, spin-polarized, α = β, identical (non-magnetic): one set drawn",
                     "  1 band, spin-polarized, α = β (non-magnetic): one set drawn",
                     "  1 band, closed shell"]


# ---------------------------------------------------------------- the legend keys, GUI and CLI alike
@pytest.fixture
def diamond(tmp_path):
    from mace.gui import results
    band = results.band_data(_staged(tmp_path, DIAMOND_BAND, "band"))
    dos = results.dos_data(_staged(tmp_path, DIAMOND_DOSS, "dos"))
    assert dos["spin_summed"] and not dos["spin_polarized"]
    return band, dos


@pytest.fixture
def closed(tmp_path):
    from mace.gui import results
    (tmp_path / "nspin1").mkdir()
    band = results.band_data(nspin1(tmp_path / "nspin1"))
    dos = results.dos_data(_staged(tmp_path, MGO_DOSS, "mgo"))
    assert dos["projections"][0]["down"] is None and not dos["spin_summed"]
    return band, dos


def test_plotly_keys(diamond, closed):
    band, dos = diamond
    for b, d in ((band, dos), (band, None), (None, dos)):
        assert _spin_keys(_figure(b, d)) == [NON_MAGNETIC], (bool(b), bool(d))
    band, dos = closed
    for b, d in ((band, dos), (band, None), (None, dos)):
        assert _spin_keys(_figure(b, d)) == [CLOSED], (bool(b), bool(d))


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_gui_keys_through_node(diamond, closed, tmp_path):
    from test_plotly_bands import _case, _node
    pairs = [(diamond[0], diamond[1]), (diamond[0], None), (None, diamond[1]),
             (closed[0], closed[1]), (closed[0], None), (None, closed[1])]
    got = _node([_case(b, d) for b, d in pairs], tmp_path)
    names = [[t["name"] for t in g["traces"] if t.get("meta") == "key-spin"] for g in got]
    assert names == [[NON_MAGNETIC]] * 3 + [[CLOSED]] * 3


def test_matplotlib_dos_keys(tmp_path):
    assert _dos_label(_staged(tmp_path, DIAMOND_DOSS, "dia"))["mpl_key"] == [NON_MAGNETIC]
    assert _dos_label(_staged(tmp_path, MGO_DOSS, "mgo"))["mpl_key"] == [CLOSED]


def test_gallery_keys(monkeypatch, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.text import Text
    from mace.plotting import gallery
    saved = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *a, **k: saved.append(self))

    def texts(path, kind):
        gallery.render_figure([gallery.pane(path, kind)], tmp_path / "g.png", legend=True)
        return {t.get_text() for t in saved[-1].findobj(Text)}
    assert NON_MAGNETIC in texts(_staged(tmp_path, DIAMOND_DOSS, "dia"), "dos")
    assert NON_MAGNETIC in texts(_staged(tmp_path, DIAMOND_BAND, "diab"), "band")
    assert CLOSED in texts(_staged(tmp_path, MGO_DOSS, "mgo"), "dos")


# ---------------------------------------------------------------- REV finding 3: HOMO in matplotlib
def _band_axes(monkeypatch, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    ipb = _ipb()
    saved = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *a, **k: saved.append(self))
    monkeypatch.setattr(ipb.plt, "close", lambda *a, **k: None)
    args = SimpleNamespace(list_segments=False, segments=None, path=None, no_gaps=False, gap_width=0.02,
                           E_lower=-10, E_upper=10, fixed_width=None, fixed_height=None, alpha=1.0,
                           spin_up_color=None, spin_down_color=None, auto_width=False, formats="png")
    ipb.ipBANDS(str(path), "m", {"d3": str(path.with_name(path.name.replace(".BAND.DAT", ".d3")))}, args,
                str(path.parent))
    ax = saved[-1].axes[0]
    return ax.get_ylabel(), [t.get_text() for t in ax.get_legend().get_texts()]


def _dos_axes(monkeypatch, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from mace.gui import results
    ipd = results._plotters()[1]
    saved = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *a, **k: saved.append(self))
    monkeypatch.setattr(ipd.plt, "close", lambda *a, **k: None)
    monkeypatch.setattr(ipd, "extract_band_gap", lambda material: {"gap": 0.0})   # conducting: the E_F note
    monkeypatch.chdir(path.parent)
    ipd.ipDOS(path.name.replace("_doss.DOSS.DAT", ""), -10, 10, "orbital", formats="png", output_dir=str(path.parent))
    ax = saved[-1].axes[0]
    legend = ax.get_legend()          # the composition notes head it (its title), one per line
    return ax.get_ylabel(), [t.get_text() for t in legend.get_texts()] + legend.get_title().get_text().splitlines()


def test_matplotlib_names_a_molecules_zero_homo(monkeypatch, tmp_path):
    """mace plotting hands the run's fermi_label to the matplotlib plotters (bandos_cli.choose_backend);
    a 0D run (constructed: the diamond files with a molecule's label) says HOMO on the axis, the dotted
    line's legend entry and the composition note; the 3D diamond says E_F."""
    from mace.gui import results
    from mace.plotting import bandos_cli
    band = _staged(tmp_path, DIAMOND_BAND, "band")
    dos = _staged(tmp_path, DIAMOND_DOSS, "dos")
    assert bandos_cli.choose_backend("matplotlib") == "matplotlib"
    ipb, ipd = results._plotters()
    assert ipb.FERMI_LABEL_OF is bandos_cli.fermi_label_of and ipd.FERMI_LABEL_OF is bandos_cli.fermi_label_of
    ef = "E$_{\\mathregular{F}}$"
    ylabel, legend = _band_axes(monkeypatch, band)
    assert ef in ylabel and ef in legend and "HOMO" not in ylabel
    ylabel, legend = _dos_axes(monkeypatch, dos)
    assert ef in ylabel and ef in legend and any(t.startswith(f"{ef}: ") for t in legend), legend
    monkeypatch.setattr(results, "_fermi_label", lambda path, kind: "HOMO")
    ylabel, legend = _band_axes(monkeypatch, band)
    assert "HOMO" in ylabel and "HOMO" in legend and ef not in ylabel + "".join(legend)
    ylabel, legend = _dos_axes(monkeypatch, dos)
    assert "HOMO" in ylabel and "HOMO" in legend and any(t.startswith("HOMO: ") for t in legend), legend
    assert ef not in ylabel + "".join(legend)


def test_plotly_and_gui_name_a_molecules_zero_homo(diamond, tmp_path):
    band, dos = ({**d, "fermi_label": "HOMO"} for d in diamond)
    fig = _figure(band, dos)
    assert "HOMO" in fig["layout"]["yaxis"]["title"]["text"]
    if shutil.which("node"):
        from test_plotly_bands import _case, _node
        g = _node([_case(band, dos, fermi_key=True), _case(*diamond, fermi_key=True)], tmp_path)
        fermi = [[t["name"] for t in x["traces"] if t.get("meta") == "key-fermi"] for x in g]
        assert fermi == [["HOMO"], ["E<sub>F</sub>"]]
        assert "HOMO" in g[0]["layout"]["yaxis"]["title"]["text"]
        assert "HOMO" not in g[1]["layout"]["yaxis"]["title"]["text"]


def test_pair_check_names_the_band_runs_homo(monkeypatch, tmp_path):
    """results.pair_check's Fermi warning names the zero the bands are drawn on."""
    from mace.gui import results
    facts = {"file": "x", "out": None, "formula": "C2", "lengths": None, "domain": "electronic", "supercell": None}
    monkeypatch.setattr(results, "_run_facts", lambda path, kind, inside=None: {**facts, "fermi_ev": 1.0 if kind == "band" else 1.5})
    monkeypatch.setattr(results, "_fermi_label", lambda path, kind: "HOMO")
    assert any(w.endswith("the DOS is drawn on the band run's HOMO") for w in results.pair_check("b", "d")["warnings"])
    monkeypatch.setattr(results, "_fermi_label", lambda path, kind: None)
    assert any(w.endswith("the DOS is drawn on the band run's E_F") for w in results.pair_check("b", "d")["warnings"])


def test_plot_js_texts_follow_fermi_label():
    """The texts beside a molecule's plot (the Fermi-shift chip, the bands-not-loaded note, the truncation
    and DOS-reach notes) take the payload's fermi_label, as the dotted-line note does."""
    js = (REPO_ROOT / "mace/gui/static/js/docs/plot.js").read_text(encoding="utf-8")
    for anchor in ('title="Fermi shift', "not loaded (mace plotting draws them)", "bands nearest", "DOS ends at"):
        line = next(ln for ln in js.splitlines() if anchor in ln)
        assert "HOMO" in line, line
    assert "identical (non-magnetic)" in js and "α and β are identical, so one set of bands is drawn" in js


# ---------------------------------------------------------------- REV finding 4: the POTC E_F
POTC_OUT = (" POSSIBLY CONDUCTING STATE - EFERMI(AU)  -1.4951593E-01\n"
            " N. OF SCF CYCLES  0  LAST DEE    0.000E+00 FERMI ENERGY             -0.150E+00\n")


def test_potc_fermi_is_the_shared_readers(tmp_path):
    from listed_fix_plot import potc_fermi
    got = potc_fermi(POTC_OUT)
    assert got == {"fermi_ev": -4.0685, "same_in_bands": True, "source": "output_fermi"}


def test_no_plotter_reads_fermi_energy_outside_the_fallback():
    for name in ("ipBANDS_V2.py", "ipDOS_V2.py"):
        text = (REPO_ROOT / "Plotting" / name).read_text(encoding="utf-8")
        hits = [m.start() for m in re.finditer(r'"FERMI ENERGY" in line', text)]
        assert len(hits) == 1, name
        fallback = text.rfind("output_fermi(", 0, hits[0])
        assert fallback != -1 and "else:" in text[fallback:hits[0]], name


# ---------------------------------------------------------------- D18: CODATA 2018 in Plotting/
def test_no_truncated_hartree_in_the_plotters():
    for name in ("ipBANDS_V2.py", "ipDOS_V2.py"):
        text = (REPO_ROOT / "Plotting" / name).read_text(encoding="utf-8")
        assert re.search(r"27\.2114(?!\d)", text) is None, name


def _numbers(path, upto):
    """The data rows' numbers of a DAT, up to the line ``upto`` (None: every row), as float(str)."""
    rows = []
    for line in path.read_text().splitlines():
        if upto and line.startswith(upto):
            break
        if line and not line.startswith(("#", "@", "&")):
            rows.append([float(v) for v in line.split()])
    return rows


def test_readers_convert_with_codata_2018_bit_for_bit(tmp_path):
    from mace.constants import HARTREE_TO_EV as H
    from mace.gui import results
    ipb, ipd = results._plotters()
    band = _staged(tmp_path, DIAMOND_BAND, "band")
    _E, B, _Eb, _Bb, _t, maxV, *_ = ipb.read_band_data(str(band))
    shift = ipb._fermi_level().band_fermi(band).shift_au * H
    raw = np.array([r[1:] for r in _numbers(band, "# EFERMI")])
    assert maxV == 0 and np.array_equal(B, ((raw * H) + shift) + maxV)
    dos = _staged(tmp_path, DIAMOND_DOSS, "dos")
    rows = _numbers(dos, None)
    cols = ipd.read_doss_columns(str(dos), len(rows[0]), 0)
    assert cols[0] == [r[0] * H + 0 for r in rows]
    assert all(cols[j] == [r[j] / H for r in rows] for j in range(1, len(rows[0])))


def test_plotter_runs_as_a_script_from_plotting(tmp_path):
    import os
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "ipBANDS_V2.py", "--help"], cwd=REPO_ROOT / "Plotting", env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run([sys.executable, "-c", "import ipBANDS_V2, ipDOS_V2; "
                        "print(ipBANDS_V2._constants().HARTREE_TO_EV, ipDOS_V2._constants().HARTREE_TO_EV)"],
                       cwd=REPO_ROOT / "Plotting", env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.split() == ["27.211386245988"] * 2, r.stdout + r.stderr[-2000:]


def test_phonon_fort25_round_trips(tmp_path):
    """A phonon fort.25's cm⁻¹ come back from the band data (eV) with the hartree MACE converts with:
    to the 8 significant digits of the DAT form the plotters read (5 parts in 10⁷ off before)."""
    from mace.constants import HARTREE_TO_CM1, HARTREE_TO_EV
    from mace.gui import results
    from mace.plotting import f25
    path = _staged(tmp_path, SUITE / "2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band.f25", "ph")
    b = results.band_data(path)
    assert b["domain"] == "phonon"
    vals = np.array([v for col in b["up"] for v in col if v is not None]) * (HARTREE_TO_CM1 / HARTREE_TO_EV)
    raw = np.array([v for blk in f25.read_blocks(path, ("BAND",)) for v in blk.values])
    for got, want in ((vals.max(), raw.max()), (vals.min(), raw.min())):
        assert abs(got - want) <= 1e-7 * max(abs(want), 1.0), (got, want)
