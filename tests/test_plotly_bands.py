"""mace plotting's plotly band/DOS figure is the GUI's (1.1.6).

* parity: node runs the GUI's figure builder (mace/gui/static/js/docs/bandfig.js, styled by
  plotpresets.js styleFigure) and mace/plotting/plotly_bands.py builds its figure from the same
  data, options and style: the two figure JSONs are equal (traces, colors, dashes, widths, fills,
  axis ranges and titles, k labels, shapes, legends), for every preset, spin color scheme, DOS
  color mode and spin layout, a Fermi shift, a unit, Log Y, an edited k-path;
* the option names: a style chosen in the GUI (a plot's own options over Settings) and the same
  style passed to mace plotting as flags (the GUI's Copy CLI command: plotpresets.js styleFlags,
  presets.py style_flags) give the same figure;
* plotly_bands.TOKENS are tokens.css's light plot tokens.
"""
import copy
import json
import math
import re
import shutil
import subprocess

import pytest

from conftest import REPO_ROOT
from mace.gui import results
from mace.plotting import plotly_bands as PB
from mace.plotting import presets as P

JS = REPO_ROOT / "mace" / "gui" / "static" / "js"
FE = REPO_ROOT / "tests" / "data" / "spin_fe"
CORPUS = REPO_ROOT / "test"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node not installed")

NODE = """
import * as BF from %(bf)s;
import * as PP from %(pp)s;
import { readFileSync } from "node:fs";
const cases = JSON.parse(readFileSync(%(data)s, "utf8"));
const out = cases.map((c) => {
  const css = (n) => (c.tokens[n] ?? "");
  const look = BF.lookOf(c.o, c.base, PP);
  const env = { css, look, tone: "light", paper: c.paper, presets: PP, elementColors: c.ec, width: c.width, marginR: 14, fermiKey: c.fermiKey };
  const band = c.edit ? BF.editedBand(c.band, c.edit) : c.band;
  const fig = BF.bandFigure(band, c.dos, c.o, env);
  PP.styleFigure(fig.traces, fig.layout, "band", PP.resolveId(look.style, "band"), css);
  return { traces: fig.traces, layout: fig.layout, flags: PP.styleFlags(look) };
});
console.log(JSON.stringify(out));
"""


def _norm(x):
    return json.loads(json.dumps(x, allow_nan=False))


def _close(a, b, path="$"):
    """a == b, numbers within 1e-9 (relative)."""
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a) == set(b), f"{path}: keys {sorted(set(a) ^ set(b))}"
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        assert abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b)), f"{path}: {a} != {b}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


@pytest.fixture(scope="module")
def fe():
    return results.band_data(FE / "fe_band.BAND.DAT"), results.dos_data(FE / "fe_doss.DOSS.DAT")


def _case(band, dos, o=None, look=None, base=None, edit=None, width=960, fermi_key=False):
    opts = PB.opts_for()
    opts.update(o or {})
    opts.update(look or {})          # a plot's own style is part of its options (plot.js DEFAULTS.bands)
    pid = P.resolve_id(PB.look_of(opts, base).get("style"), "band")
    return {"band": band, "dos": dos, "o": opts, "base": base or {}, "edit": edit, "width": width, "fermiKey": fermi_key,
            "tokens": PB.tokens(pid), "paper": {"paper_bgcolor": "#ffffff", "plot_bgcolor": "#ffffff"},
            "ec": P.element_colors("vesta")}


def _python(c):
    tk = c["tokens"]
    css = lambda n: tk.get(n, "")  # noqa: E731
    look = PB.look_of(c["o"], c["base"])
    env = {"css": css, "look": look, "tone": "light", "paper": c["paper"], "element_colors": c["ec"],
           "width": c["width"], "marginR": 14, "fermiKey": c["fermiKey"]}
    band = PB.edited_band(copy.deepcopy(c["band"]), c["edit"]) if c["edit"] else c["band"]
    fig = PB.band_figure(band, c["dos"], c["o"], env)
    traces, layout = PB.style_figure(fig["traces"], fig["layout"], "band", P.resolve_id(look["style"], "band"), css)
    return {"traces": traces, "layout": layout, "flags": P.style_flags(look)}


def _node(cases, tmp_path):
    data = tmp_path / "cases.json"
    data.write_text(json.dumps(cases))
    script = tmp_path / "run.mjs"
    script.write_text(NODE % {"bf": json.dumps((JS / "docs" / "bandfig.js").as_uri()),
                              "pp": json.dumps((JS / "plotpresets.js").as_uri()), "data": json.dumps(str(data))})
    r = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout)


def _compare(cases, tmp_path):
    got = _node(cases, tmp_path)
    for k, (c, g) in enumerate(zip(cases, got)):
        _close(_norm(_python(copy.deepcopy(c))), g, f"case{k}")


STYLES = [{}] + [{"style": pid} for pid in ("publication", "presentation", "grayscale", "colorblind", "vesta")]
SPIN = [{"spin_colors": s} for s in ("mace", "blue-red", "black-vermilion")] + [
    {"spin_colors": "custom", "spin_up_color": "#112233", "spin_down_color": "#AABBCC"},
    {"spin_up_color": "#123456"}, {"spin_down_style": "solid"}, {"spin_down_style": "dot"}]
DOS = [{"dos_colors": m} for m in P.DOS_MODES] + [{"dos_spin": "overlaid"}, {"dos_spin": "mirrored"}, {"dos_total": False},
                                                  {"dos_smooth": 0.05}, {"dos_smooth": 0.1, "dos_spin": "overlaid"}]


def test_figures_match_the_gui_fe(fe, tmp_path):
    band, dos = fe
    cases = []
    for look in STYLES + SPIN + DOS:
        cases.append(_case(band, dos, look=look))
    cases += [_case(band, None), _case(None, dos, width=520), _case(band, dos, fermi_key=True),
              _case(band, dos, o={"shift": 0.5}, fermi_key=True), _case(band, None, o={"unit": "meV"}),
              # the vacuum scale with a Fermi shift (F4-2): E - (E_vac - 0.25 eV), the line E_F - 0.25 eV
              _case({**band, "reference": "vacuum"}, {**dos, "reference": "vacuum"}, o={"shift": -0.25}, fermi_key=True),
              _case(band, dos, o={"shift": 0.125, "unit": "meV"}, fermi_key=True),
              _case(band, dos, o={"ylog": True}), _case(band, None, o={"ylog": True}),
              _case(band, dos, o={"spin": "up"}), _case(band, dos, o={"spin": "down"}),
              _case(band, dos, o={"emin": -3, "emax": 2, "hidden": ["Fe (d)"]}), _case(band, dos, width=400),
              # Settings (the user's defaults) under a plot's own choice
              _case(band, dos, base={"style": "publication", "dos_spin": "overlaid"}, look={"style": "colorblind"}),
              _case(band, None, edit=[{"from": "P", "to": "N"}, {"from": "H", "to": "P"}, {"from": "GAMMA", "to": "H"},
                                      {"from": "N", "to": "GAMMA", "hidden": True}])]
    _compare(cases, tmp_path)


def test_figures_match_the_gui_homo(fe, tmp_path):
    """A molecule's data (the payload's fermi_label "HOMO", P4-J): the axis reads E − HOMO and the dotted
    line's legend HOMO, in the GUI's figure and mace plotting's alike."""
    band, dos = ({**d, "fermi_label": "HOMO"} for d in fe)
    cases = [_case(band, None, fermi_key=True), _case(band, dos, fermi_key=True),
             _case(None, dos, o={"shift": 0.5}, fermi_key=True, width=520)]
    _compare(cases, tmp_path)
    for c, title, key in zip(cases, ("E − HOMO (eV)", "E − HOMO (eV)", "E − (HOMO + 0.50 eV) (eV)"),
                             ("HOMO", "HOMO", "HOMO + 0.50 eV")):
        fig = _norm(_python(copy.deepcopy(c)))
        assert fig["layout"]["yaxis"]["title"]["text"] == title
        assert key in [t.get("name") for t in fig["traces"] if t.get("meta") == "key-fermi"]


@pytest.mark.skipif(not (CORPUS / "DOSS").is_dir(), reason="test/ data corpus not present")
def test_figures_match_the_gui_corpus(tmp_path):
    cases = []
    ag = next((CORPUS / "DOSS").glob("Ag4Br2S*_doss.DOSS.DAT"))
    dos = results.dos_data(ag)
    for look in [{}, {"style": "grayscale"}] + [{"dos_colors": m} for m in P.DOS_MODES] + [{"dos_spin": "mirrored"}]:
        cases.append(_case(None, dos, look=look, width=520))
    dia = sorted(CORPUS.rglob("*diamond*BAND.DAT")) + sorted(CORPUS.rglob("C_*BAND.DAT"))
    for b in dia[:1]:
        band = results.band_data(b)
        cases += [_case(band, None), _case(band, None, look={"style": "publication"}),
                  _case(band, None, look={"band_color": "#2E7D32"}), _case(band, None, look={"style": "grayscale"})]
    _compare(cases, tmp_path)


LOOKS = STYLES + SPIN + DOS + [{"style": "publication", "spin_colors": "blue-red", "spin_down_style": "solid",
                                "dos_colors": "element-orbital", "dos_spin": "overlaid", "dos_total": False},
                               {"band_color": "#2e7d32"}]


@pytest.mark.parametrize("k", range(len(LOOKS)))
def test_gui_choice_and_cli_flags_give_one_figure(fe, tmp_path, k):
    """A style chosen in the GUI, and mace plotting with the flags the GUI's Copy CLI command writes
    for it (its styleFlags), draw the same figure."""
    from mace.plotting.main import create_parser
    from mace.plotting.handlers.legacy import _band_config_from_args
    from mace.plotting.bandos_cli import look_of_config
    band, dos = fe
    look = LOOKS[k]
    gui = _case(band, dos, look=look)
    js = _node([gui], tmp_path)[0]
    assert js["flags"] == P.style_flags(PB.look_of(gui["o"], {}))
    args = create_parser().parse_args(["--band-dos", "x.BAND.DAT", *js["flags"]])
    cli_look = look_of_config(_band_config_from_args(args))
    cli = _case(band, dos)
    cli["o"] = {**PB.opts_for(), **cli_look}
    cli["tokens"] = PB.tokens(cli_look["style"])
    py = _norm(_python(cli))
    js.pop("flags")
    py.pop("flags")
    _close(py, js)


def test_tokens_are_tokens_css():
    css = (REPO_ROOT / "mace" / "gui" / "static" / "css" / "tokens.css").read_text()
    root = css[css.index(":root {"):css.index("}", css.index(":root {"))]
    val = lambda name, block: re.search(re.escape(name) + r":\s*([^;]+);", block).group(1).strip()  # noqa: E731
    for name in ("--text", "--text-2", "--text-3", "--border-strong", "--accent", "--plot-bg", "--surface", "--font-sans"):
        assert PB.TOKENS[name] == val(name, root), name
    assert PB.TOKENS["--line"] == val("--border", root)
    for k in range(1, 11):
        assert PB.tokens("default")[f"--plot-{k}"] == val(f"--plot-{k}", root)
    for pid in ("publication", "colorblind", "grayscale"):
        sel = f':root[data-plot-tone="light"] :is(.plot-probe, .fm-spec)[data-plot-preset="{pid}"] {{'
        block = css[css.index(sel):css.index("}", css.index(sel))]
        tk = PB.tokens(pid)
        for k in range(1, 11):
            assert tk[f"--plot-{k}"] == val(f"--plot-{k}", block), (pid, k)
        if "--plot-ink" in block:
            assert tk["--plot-ink"] == val("--plot-ink", block)


def test_style_flags_round_trip():
    from mace.plotting.main import create_parser
    from mace.plotting.handlers.legacy import _band_config_from_args
    from mace.plotting.bandos_cli import look_of_config
    for look in LOOKS:
        full = PB.look_of(look, {})
        args = create_parser().parse_args(["--band", "x", *P.style_flags(full)])
        want = {k: v.lower() if k.endswith("_color") else v for k, v in full.items()}     # flags write #rrggbb in lowercase
        assert look_of_config(_band_config_from_args(args)) == want


def test_fermi_shift_names_the_axis_and_the_line(fe):
    """F4-2: the data move by -s, so the axis is E - (E_F + s) (E - (E_vac + s) on the vacuum scale) and
    the dashed line, which stays put, is E_F + s: the matplotlib figures' energy_axis_label."""
    band, dos = fe
    for ref, zero in (("fermi", "E<sub>F</sub>"), ("vacuum", "E<sub>vac</sub>")):
        c = _case({**band, "reference": ref}, {**dos, "reference": ref}, o={"shift": 0.5}, fermi_key=True)
        fig = _python(c)
        assert fig["layout"]["yaxis"]["title"]["text"] == f"E − ({zero} + 0.50 eV) (eV)"
        key = next(t for t in fig["traces"] if t.get("meta") == "key-fermi")
        assert key["name"] == "E<sub>F</sub> + 0.50 eV"
        c = _case({**band, "reference": ref}, None, fermi_key=True)
        fig = _python(c)
        assert fig["layout"]["yaxis"]["title"]["text"] == f"E − {zero} (eV)"
        assert next(t for t in fig["traces"] if t.get("meta") == "key-fermi")["name"] == "E<sub>F</sub>"


def test_band_and_dos_lines_keep_every_point(fe):
    """M3: plotly's line.simplify (on by default) drops nearly collinear points at the 1x layout size, so
    the 300 dpi PNG showed straight facets along curved bands; every band and DOS line turns it off
    (bandfig.js too: the parity tests compare the traces)."""
    band, dos = fe
    fig = _python(_case(band, dos, look={"dos_spin": "mirrored"}))
    drawn = [t for t in fig["traces"] if t.get("meta") in ("up", "down", "dos")]
    assert drawn and all(t["line"]["simplify"] is False for t in drawn)


@pytest.mark.skipif(not (CORPUS / "DOSS").is_dir(), reason="test/ data corpus not present")
def test_closed_shell_run_is_drawn_in_the_pairs_first_color(tmp_path):
    """Marcus 2026-10-18 (Band style): a run that is not spin-polarized with a gap (diamond: alpha = beta)
    draws its bands and its one-sided DOS total Single, in the color pair's first color, with no spin
    legend; --band-color overrides it; --band-style ink is the 1.1.6 preview's ink; a spin-polarized run
    (Fe) keeps the spin pair. The GUI's bandfig.js draws the same (the cases go through node too)."""
    dia = "1_dia_opt_rev1_sp_B3LYP-D3-D3_optimized"
    band = results.band_data(next((CORPUS / "BAND").glob(f"{dia}_band.BAND.DAT")))
    dos = results.dos_data(CORPUS / "DOSS" / f"{dia}_doss.DOSS.DAT")
    assert not band["spin_polarized"] and not dos["spin_polarized"] and not P.is_metallic(band)
    cases = [_case(band, dos), _case(band, dos, look={"band_color": "#2E7D32"}), _case(band, dos, look={"style": "publication"}),
             _case(band, dos, look={"band_style": "ink"}), _case(band, dos, look={"band_style": "overlay"})]
    _compare(cases + [_case(band, dos, look={"band_style": "ink", "dos_spin": "mirrored"}),
                      _case(band, dos, look={"band_color": "#2e7d32", "dos_spin": "mirrored"})], tmp_path)
    ink = PB.tokens("default")["--plot-ink"] or PB.tokens("default")["--text"]
    wants = [P.spin_colors("default")["up"], "#2e7d32", P.spin_colors("publication")["up"], ink, P.spin_colors("default")["up"]]
    for c, want in zip(cases, wants):
        fig = _python(c)
        bands = [t for t in fig["traces"] if t.get("meta") == "up"]
        total = next(t for t in fig["traces"] if t.get("meta") == "dos" and t["name"] == "Total")
        assert bands and all(t["line"]["color"] == want and t["showlegend"] is False for t in bands)
        assert total["line"]["color"] == want
        # 1.1.6 legend: the Spin group holds one key in the band color, no spin pair (diamond's two
        # identical spin blocks: "α = β (non-magnetic)", B16)
        spin_keys = [t for t in fig["traces"] if t.get("meta") == "key-spin"]
        assert [(t["name"], t["line"]["color"]) for t in spin_keys] == [("α = β (non-magnetic)", want)]
        assert not any("spin up" in str(t.get("name")) for t in fig["traces"] if t.get("showlegend", True))
        over = [t for t in fig["traces"] if t.get("meta") == "overlay"]
        if c["o"].get("band_style") == "overlay":
            assert len(over) == 1 and over[0]["line"]["color"] == P.spin_colors("default")["down"] and over[0]["line"]["dash"] == "dash"
        else:
            assert not over
    # Band style Ink beside a DOS mirrored in the pair: the bands get a Bands group of their own
    tr = _python(_case(band, dos, look={"band_style": "ink", "dos_spin": "mirrored"}))["traces"]
    assert [(t["name"], t["line"]["color"]) for t in tr if t.get("meta") == "key-spin"] == [
        ("spin up (α)", P.spin_colors("default")["up"]), ("spin down (β)", P.spin_colors("default")["down"])]
    bk = [t for t in tr if t.get("meta") == "key-band"]
    assert [(t["name"], t["line"]["color"]) for t in bk] == [("α = β (non-magnetic)", ink)] and bk[0]["legendgrouptitle"]["text"] == "Bands"
    fe = results.band_data(FE / "fe_band.BAND.DAT")
    for look in ({"band_color": "#2e7d32"}, {"band_style": "single"}, {"band_style": "ink"}):
        fig = _python(_case(fe, None, look=look))
        up = next(t for t in fig["traces"] if t.get("meta") == "up")
        assert up["line"]["color"] == P.spin_colors("default")["up"] and up["showlegend"] is False
        assert [t["name"] for t in fig["traces"] if t.get("meta") == "key-spin"] == ["spin up (α)", "spin down (β)"]
        assert not any(t.get("meta") == "overlay" for t in fig["traces"])


def test_band_style_auto_is_overlay_for_a_metal(fe, tmp_path):
    """Band style Auto: a closed-shell metal (Fe's alpha bands cross E_F) draws Overlay, the pair's second
    color dashed over the first; Single and Ink on request; bandfig.js the same."""
    band, dos = fe
    cb, cd = _closed(band, dos)
    assert P.is_metallic(cb) and P.band_style("auto", cb) == "overlay" and P.band_style("ink", cb) == "ink"
    assert P.band_style("auto", None) == "single"
    cases = [_case(cb, cd), _case(cb, None, look={"band_style": "single"}), _case(cb, cd, look={"band_style": "ink"})]
    _compare(cases, tmp_path)
    pair = P.spin_colors("default")
    tr = _python(cases[0])["traces"]
    up = next(t for t in tr if t.get("meta") == "up")
    over = next(t for t in tr if t.get("meta") == "overlay")
    assert up["line"]["color"] == pair["up"] and over["line"]["color"] == pair["down"] and over["line"]["dash"] == "dash"
    assert over["x"] == up["x"] and over["y"] == up["y"]
    assert not any(t.get("meta") == "overlay" for t in _python(cases[1])["traces"])
    assert not any(t.get("meta") == "overlay" for t in _python(cases[2])["traces"])


# ---------------------------------------------------------------- the 1.1.6 DOS / legend design
def _closed(band, dos):
    """Fe as a closed-shell run (one set of bands, one DOS block): the N1 layout without the corpus."""
    b = {**band, "spin_polarized": False, "spin_identical": False, "down": None}
    d = {**dos, "spin_polarized": False, "spin_summed": False,
         "projections": [{**p, "down": None} for p in dos["projections"]]}
    return b, d


def test_dos_layout_matches_the_gui_spin_and_closed_shell(fe, tmp_path):
    """S1 (mirrored spin DOS), N1 (closed shell), the smoothing and the legend placement: bandfig.js and
    plotly_bands.py draw the same figure for every preset, DOS alone, band alone and band + DOS."""
    band, dos = fe
    cb, cd = _closed(band, dos)
    cases = []
    for look in STYLES + [{"dos_smooth": 0.05}, {"spin_colors": "mace"}, {"spin_colors": "black-vermilion"}]:
        cases += [_case(None, dos, look=look, width=520), _case(cb, cd, look=look), _case(None, cd, look=look, width=520),
                  _case(cb, None, look=look)]
    cases += [_case(None, dos, o={"hidden": []}, width=520), _case(None, cd, o={"hidden": []}, look={"dos_smooth": 0.05}, width=520),
              _case(band, dos, o={"hidden": [], "spin": "up"}, look={"dos_smooth": 0.05}),
              _case(None, dos, o={"emin": -12, "emax": 25}, width=520), _case(band, dos, o={"emin": -12, "emax": 25}),
              _case(None, dos, o={"ylog": True}, width=520), _case(cb, cd, fermi_key=True, look={"dos_smooth": 0.05})]
    _compare(cases, tmp_path)


def test_spin_dos_is_mirrored_with_neutral_spin_keys(fe):
    band, dos = fe
    fig = _python(_case(band, dos))
    lay, tr = fig["layout"], fig["traces"]
    spin = P.spin_colors("default")
    # S1: magnitudes both sides of a symmetric range, the words over each half
    ax = lay["xaxis2"]
    assert ax["range"][0] == -ax["range"][1] and all(not t.startswith("-") for t in ax["ticktext"])
    assert ax["zerolinecolor"] == PB.tokens("default")["--text"]
    words = {a["text"]: a["font"]["color"] for a in lay["annotations"]}
    assert words["<b>↑ up</b>"] == spin["up"] and words["<b>down ↓</b>"] == spin["down"]
    # the totals filled in their spin's color; projections keep their color, dashed on the down side
    up_t = next(t for t in tr if t.get("meta") == "dos" and t["name"] == "Total ↑")
    dn_t = next(t for t in tr if t.get("meta") == "dos" and t["name"] == "Total ↓")
    assert up_t["fillcolor"] == P.spin_fills(spin)["up"] and dn_t["fillcolor"] == P.spin_fills(spin)["down"]
    assert "fillpattern" not in dn_t
    d_up = next(t for t in tr if t.get("meta") == "dos" and t["name"] == "Fe d ↑")
    d_dn = next(t for t in tr if t.get("meta") == "dos" and t["name"] == "Fe d ↓")
    assert d_up["line"]["color"] == d_dn["line"]["color"] and d_dn["line"]["dash"] == "dash" and d_up["line"]["dash"] == "solid"
    # projection colors keep clear of the spin pair (blue/red: no blue)
    assert d_up["line"]["color"] not in (spin["up"], spin["down"], "#2f5fd0")
    # the 2-4 projections that carry the DOS: Fe d and Fe s (the design notes)
    assert [t["name"] for t in tr if t.get("meta") == "key-proj"] == ["Total", "Fe d", "Fe s"]
    # two titled legend groups, spin keys in the colors and line styles drawn, one legend right of the plot
    keys = [t for t in tr if t.get("meta") == "key-spin"]
    assert [(t["name"], t["line"]["dash"], t["line"]["color"]) for t in keys] == [
        ("spin up (α)", "solid", spin["up"]), ("spin down (β)", "dash", spin["down"])]
    assert not any(t.get("meta") == "key-band" for t in tr)     # bands and DOS in the same pair: one group
    # β solid: the keys still differ, in the pair's two colors
    solid = [t for t in _python(_case(band, dos, look={"spin_down_style": "solid"}))["traces"] if t.get("meta") == "key-spin"]
    assert [(t["line"]["dash"], t["line"]["color"]) for t in solid] == [("solid", spin["up"]), ("solid", spin["down"])]
    assert keys[0]["legendgrouptitle"]["text"] == "Spin"
    assert next(t for t in tr if t.get("meta") == "key-proj")["legendgrouptitle"]["text"] == "Projections"
    assert lay["legend"]["x"] >= 1 and "legend2" not in lay
    # E_F dotted (dashed is spin down)
    assert all(s["line"]["dash"] == "dot" for s in lay["shapes"] if s.get("name") in ("fermi", "fermi2"))


def test_band_alone_legend_is_one_line_above_the_frame(fe):
    band, _dos = fe
    lay = _python(_case(band, None))["layout"]
    assert lay["legend"]["orientation"] == "h" and lay["legend"]["y"] >= 1 and lay["legend"]["title"]["text"] == "Spin"


def test_dos_alone_legend_places_itself(fe):
    """Inside the plot when the box covers no curve, else outside on the right."""
    _band, dos = fe
    lay = _python(_case(None, dos, width=520))["layout"]
    leg = lay["legend"]
    inside = leg["x"] < 1
    if inside:
        assert leg["xanchor"] == "right" and leg["borderwidth"] == 1
    spot = P.legend_spot([([0, 10], [-0.9, -0.9])], [0, 10], [-1, 1], 0.3, 0.5)
    assert spot == "top"
    assert P.legend_spot([([0, 10], [0.9, 0.9])], [0, 10], [-1, 1], 0.3, 0.5) == "bottom"
    assert P.legend_spot([([0, 10, 10], [0, 0.9, -0.9])], [0, 10], [-1, 1], 0.3, 0.5) == "outside"


def test_closed_shell_dos_and_smoothing(fe):
    band, dos = fe
    cb, cd = _closed(band, dos)
    fig = _python(_case(None, cd, look={"dos_smooth": 0.05}, width=520))
    tr, lay = fig["traces"], fig["layout"]
    first = P.spin_colors("default")["up"]          # Band style Single: the pair's first color
    total = next(t for t in tr if t.get("meta") == "dos" and t["name"] == "Total")
    assert total["line"]["color"] == first and total["fillcolor"] == P.neutral_fill(first)
    assert lay["xaxis"]["range"][0] == 0 and "tickvals" not in lay["xaxis"]
    assert [t["name"] for t in tr if t.get("meta") == "key-spin"] == ["α = β (closed shell)"]
    assert any(a["text"] == "Gaussian smoothing σ = 0.05 eV (display only)" for a in lay["annotations"])
    raw = next(p for p in cd["projections"] if p["label"] == "Total")["up"]
    assert total["x"] == P.gauss_smooth(raw, cd["energy"], 0.05) and total["x"] != raw
    # smoothing off by default; the area under the curve is kept
    plain = next(t for t in _python(_case(None, cd, width=520))["traces"] if t.get("meta") == "dos" and t["name"] == "Total")
    assert plain["x"] == raw
    sm = P.gauss_smooth(raw, cd["energy"], 0.05)
    assert abs(sum(sm) - sum(raw)) < 1e-6 * max(1.0, sum(raw)) + 0.02 * max(raw)


def test_outside_the_dos_window_is_shaded(fe):
    """The energies the DOSS run did not compute are no data, not zero states."""
    _band, dos = fe
    lay = _python(_case(None, dos, o={"emin": -14, "emax": 6}, width=520))["layout"]
    gaps = [s for s in lay["shapes"] if s.get("name") == "no-data"]
    assert gaps and gaps[0]["y1"] == pytest.approx(dos["window"][0])
    assert any(a["text"] == "outside the DOS window (no data)" for a in lay["annotations"])
    assert not [s for s in _python(_case(None, dos, width=520))["layout"]["shapes"] if s.get("name") == "no-data"]


def test_band_and_dos_seam_has_no_dos_tick_label(fe, tmp_path):
    """A band + DOS figure leaves out the DOS axis's tick at its left edge, where its label crowds the band panel's
    last k label; the other ticks are the DOS axis's steps (presets.nice_step), one-sided and mirrored; both builders."""
    band, dos = fe
    for look in ({}, {"dos_spin": "mirrored"}, {"dos_spin": "one"}):
        ax = _python(_case(band, dos, look=look))["layout"]["xaxis2"]
        lo, hi = ax["range"]
        # U-454: the 0 tick stays where its label clears the band panel's last k label
        assert ax["tickvals"] and all(v - lo > 0.04 * (hi - lo) or v == 0 for v in ax["tickvals"]), (look, ax)
        assert len(ax["tickvals"]) == len(ax["ticktext"]) >= 2, (look, ax)
    # a DOS alone has no seam: its axis keeps every tick (a mirrored DOS's own, else plotly's)
    for look in ({}, {"dos_spin": "overlaid"}):
        ax = _python(_case(None, dos, look=look, width=520))["layout"]["xaxis"]
        assert "tickvals" not in ax or ax["tickvals"] == P.mirrored_ticks(*ax["range"])["vals"], (look, ax)
    _compare([_case(band, dos), _case(band, dos, look={"dos_spin": "mirrored"}), _case(band, dos, look={"dos_spin": "one"}),
              _case(band, dos, o={"emin": -14, "emax": 6}, fermi_key=True)], tmp_path)


def test_outside_the_dos_window_beside_a_band_panel_is_named_in_the_legend(fe, tmp_path):
    """Beside a band panel the shaded energies the DOSS run did not compute get a legend entry in the region's fill
    (the DOS alone keeps its words in the plot); both builders."""
    band, dos = fe
    fig = _python(_case(band, dos, o={"emin": -14, "emax": 6}))
    assert [s for s in fig["layout"]["shapes"] if s.get("name") == "no-data"]
    keys = [t for t in fig["traces"] if t.get("meta") == "key-no-data"]
    assert [k["name"] for k in keys] == ["Outside the DOS window<br>(no data)"]
    assert not [a for a in fig["layout"].get("annotations", []) if a.get("name") == "no-data"]
    # inside the window: no region, no entry
    assert not [t for t in _python(_case(band, dos))["traces"] if t.get("meta") == "key-no-data"]
    _compare([_case(band, dos, o={"emin": -14, "emax": 6}), _case(band, dos, o={"emin": -14, "emax": 6}, look={"style": "publication"})],
             tmp_path)


def test_dos_smooth_names_everywhere():
    """One name for the option: presets STYLE_OPTIONS, the flag, the folder key and the GUI setting."""
    from mace.plotting.main import create_parser
    from mace.plotting.handlers.legacy import _band_config_from_args
    from mace.plotting.bandos_cli import look_of_config
    from mace.utils import folder_settings as FS
    opt = next(o for o in P.STYLE_OPTIONS if o["name"] == "dos_smooth")
    assert (opt["cli"], opt["gui"], opt["default"]) == ("--dos-smooth", "plots.dosSmooth", 0)
    assert FS.KEYS["plots.dos_smooth"]["gui"] == "plots.dosSmooth"
    p = create_parser()
    assert look_of_config(_band_config_from_args(p.parse_args(["--dos", "x", "--dos-smooth", "0.05"])))["dos_smooth"] == 0.05
    assert look_of_config(_band_config_from_args(p.parse_args(["--dos", "x", "--dos-smooth", "0.1"])))["dos_smooth"] == 0.1
    assert look_of_config(_band_config_from_args(p.parse_args(["--dos", "x"])))["dos_smooth"] == 0
    with pytest.raises(SystemExit):
        p.parse_args(["--dos", "x", "--dos-smooth", "-1"])


def test_dos_layout_helpers_are_one_rule(fe, tmp_path):
    """The exported DOS layout helpers (presets.py / plotpresets.js) give the same answers: the gallery
    and the matplotlib figures reuse them."""
    _band, dos = fe
    tot = next(p for p in dos["projections"] if p["label"] == "Total")
    lines = [{"label": p["label"], "show": True, "total": p["label"] == "Total"} for p in dos["projections"]]
    weights = P.dos_weights(dos["energy"], dos["projections"], -6, 6)
    args = {"y": tot["up"], "e": dos["energy"], "lines": lines, "w": weights, "win": dos["window"]}
    data = tmp_path / "h.json"
    data.write_text(json.dumps(args))
    script = tmp_path / "h.mjs"
    script.write_text(f"""import * as PP from {json.dumps((JS / 'plotpresets.js').as_uri())};
import {{ readFileSync }} from "node:fs";
const a = JSON.parse(readFileSync({json.dumps(str(data))}, "utf8"));
console.log(JSON.stringify({{ smooth: PP.gaussSmooth(a.y, a.e, 0.05), pick: PP.pickProjections(a.lines, a.w),
  pal: [PP.projectionPalette("default", ["#1f4e9c", "#c0392b"]), PP.projectionPalette("colorblind", ["#0072b2", "#d55e00"], "#111111"),
        PP.projectionPalette("grayscale", null)],
  fills: [PP.spinFills({{up: "#1f4e9c", down: "#c0392b"}}, "grayscale"), PP.neutralFill("#15181e")],
  gaps: PP.dosWindowGaps(a.win, -12, 25), ticks: [PP.mirroredTicks(-7.3, 7.3), PP.mirroredTicks(-0.43, 0.43)],
  spot: PP.legendSpot([[[0, 10], [-0.9, -0.9]]], [0, 10], [-1, 1], 0.3, 0.5) }}));""")
    r = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]
    py = {"smooth": P.gauss_smooth(tot["up"], dos["energy"], 0.05), "pick": P.pick_projections(lines, weights),
          "pal": [P.projection_palette("default", ["#1f4e9c", "#c0392b"]), P.projection_palette("colorblind", ["#0072b2", "#d55e00"], "#111111"),
                  P.projection_palette("grayscale", None)],
          "fills": [P.spin_fills({"up": "#1f4e9c", "down": "#c0392b"}, "grayscale"), P.neutral_fill("#15181e")],
          "gaps": P.dos_window_gaps(dos["window"], -12, 25), "ticks": [P.mirrored_ticks(-7.3, 7.3), P.mirrored_ticks(-0.43, 0.43)],
          "spot": P.legend_spot([([0, 10], [-0.9, -0.9])], [0, 10], [-1, 1], 0.3, 0.5)}
    _close(_norm(py), json.loads(r.stdout))


@pytest.mark.parametrize("unit", ["cm-1", "THz"])
def test_a_frequency_unit_on_an_electronic_plot_is_drawn_in_ev(fe, unit, tmp_path):
    """--units cm-1/THz is for a phonon fort.25: on an electronic band/DOS the values were eV labeled as cm⁻¹ or
    THz (the factor fell back to 1, the label did not). Both the factor and the label are eV, in the GUI too."""
    band, dos = fe
    ev = _python(_case(band, dos, fermi_key=True))
    got = _python(_case(band, dos, o={"unit": unit}, fermi_key=True))
    assert got["layout"]["yaxis"]["title"]["text"] == ev["layout"]["yaxis"]["title"]["text"] == "E − E<sub>F</sub> (eV)"
    assert [t.get("y") for t in got["traces"]] == [t.get("y") for t in ev["traces"]]
    if shutil.which("node"):
        _compare([_case(band, dos, o={"unit": unit}, fermi_key=True), _case(band, None, o={"unit": unit})], tmp_path)


def test_log_dos_is_not_filled_across_the_gap(tmp_path):
    """Review 1.1.6 E3: on a log DOS axis a zero is no point, and plotly joins a "tozerox" fill's segments
    across the gap: the filled total drew a wedge over diamond's band gap. Log DOS draws the total unfilled,
    in mace plotting and in the GUI (bandfig.js), for each spin layout; the linear DOS keeps its fill."""
    path = CORPUS / "DOSS" / "1_dia_opt_rev1_sp_B3LYP-D3-D3_optimized_doss.DOSS.DAT"
    if not path.is_file():
        pytest.skip("test/ corpus not present")
    dos = results.dos_data(path)
    cases = [_case(None, dos, o={"ylog": True}, look=look, width=520)
             for look in ({}, {"dos_spin": "mirrored"}, {"dos_spin": "overlaid"})]
    for c in cases:
        totals = [t for t in _python(copy.deepcopy(c))["traces"] if t.get("meta") == "dos" and t["name"].startswith("Total")]
        assert totals
        for t in totals:
            assert t.get("fill") == "none" and "fillcolor" not in t, t["name"]
            xs = t["x"]
            # the gap: no points between drawn ones
            first = next(k for k, v in enumerate(xs) if v is not None)
            last = max(k for k, v in enumerate(xs) if v is not None)
            assert any(v is None for v in xs[first:last])
    linear = _python(_case(None, dos, width=520))["traces"]
    assert next(t for t in linear if t.get("meta") == "dos" and t["name"] == "Total")["fill"] == "tozerox"
    _compare(cases, tmp_path)


SUITE = REPO_ROOT / "examples" / "suite"


def _suite_dir(tmp_path, rel):
    """A folder of the example suite (its .xz files decompressed) in tmp_path."""
    import lzma
    dst = tmp_path / rel.replace("/", "_")
    dst.mkdir(parents=True, exist_ok=True)
    for f in (SUITE / rel).iterdir():
        if f.suffix == ".xz":
            (dst / f.stem).write_bytes(lzma.decompress(f.read_bytes()))
        elif f.is_file():
            shutil.copy(f, dst / f.name)
    return dst


@pytest.fixture(scope="module")
def diamond(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("diamond")
    band = results.band_data(_suite_dir(tmp, "2-dense-3d/diamond/BAND") / "diamond_band.BAND.DAT")
    dos = results.dos_data(_suite_dir(tmp, "2-dense-3d/diamond/DOSS") / "diamond_doss.DOSS.DAT")
    return band, dos


FIGURE_NODE = """
import * as BF from %(bf)s;
import * as PP from %(pp)s;
import { readFileSync } from "node:fs";
const cases = JSON.parse(readFileSync(%(data)s, "utf8"));
const out = cases.map((c) => {
  const css = (n) => (c.tokens[n] ?? "");
  const look = BF.lookOf(c.o, c.base, PP);
  const page = { css, presets: PP, tone: "light", paper: c.paper, elementColors: c.ec };
  const size = { width: c.width, height: 420, marginR: 14 };
  // the plot document's path (plot.js envOf: the env assembled in the page) and the callable builder
  const env = { css, look, tone: "light", paper: c.paper, presets: PP, elementColors: c.ec, width: c.width, height: 420, marginR: 14, fermiKey: false };
  const now = BF.bandFigure(c.band, c.dos, { ...BF.FIGURE_DEFAULTS, ...c.o }, env);
  const made = BF.figure({ band: c.band, dos: c.dos }, look, size, page, c.o);
  const fe = BF.figureEnv(page, look, size, true);
  return { now, made, env: { ...fe, css: fe.css === css, presets: fe.presets === PP, look: fe.look === look } };
});
console.log(JSON.stringify({ out, defaults: BF.FIGURE_DEFAULTS }));
"""


def test_the_figure_builder_is_callable_from_any_page(diamond, tmp_path):
    """bandfig.js figure(payload, look, size, page, o) and figureEnv(page, look, size, fermiKey) draw the plot
    document's figure (the env plot.js assembles) from the suite's diamond band + DOS payload, value for value; the
    option defaults (FIGURE_DEFAULTS) live in bandfig.js, plot.js reads them, and bandfig.js imports nothing from
    plot.js (it runs alone under node)."""
    band, dos = diamond
    cases = [_case(band, dos), _case(band, dos, look={"style": "publication"}, o={"emin": -3, "emax": 2}),
             _case(band, None), _case(None, dos, width=520)]
    for c in cases:
        c["o"] = {k: v for k, v in c["o"].items() if k in ("emin", "emax", "style")}
    data = tmp_path / "fig.json"
    data.write_text(json.dumps(cases))
    script = tmp_path / "fig.mjs"
    script.write_text(FIGURE_NODE % {"bf": json.dumps((JS / "docs" / "bandfig.js").as_uri()),
                                     "pp": json.dumps((JS / "plotpresets.js").as_uri()), "data": json.dumps(str(data))})
    r = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout)
    for k, g in enumerate(got["out"]):
        assert g["now"]["traces"] and g["now"]["layout"]
        _close(g["made"], g["now"], f"case{k}")
        assert g["env"] == {"css": True, "presets": True, "look": True, "tone": "light", "paper": cases[k]["paper"],
                            "elementColors": cases[k]["ec"], "width": cases[k]["width"], "height": 420, "marginR": 14,
                            "fermiKey": True}
    assert got["defaults"] == {
        "emin": -6, "emax": 6, "shift": 0, "spin": "both", "width": 1.5, "hidden": None, "kpath": None, "style": None,
        "spin_colors": None, "spin_up_color": None, "spin_down_color": None, "band_color": None, "band_style": None,
        "spin_down_style": None, "dos_colors": None, "dos_spin": None, "dos_total": None, "dos_smooth": None,
        "reference": None, "fermi_line": True, "k_labels": True, "spin_labels": True, "f25_domain": None, "f25_run": None,
        "coop": None, "fmin": None, "fmax": None, "auto_pair": True}
    assert re.search(r"^\s*bands: BF\.FIGURE_DEFAULTS,", (JS / "docs" / "plot.js").read_text(), re.M)
    assert not re.search(r"""^import .*["'][./]*plot\.js["']""", (JS / "docs" / "bandfig.js").read_text(), re.M)
    r = subprocess.run(["node", "--input-type=module", "-e",
                        f"import * as BF from {json.dumps((JS / 'docs' / 'bandfig.js').as_uri())}; "
                        "console.log(typeof BF.figure, typeof BF.figureEnv)"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.split() == ["function", "function"], r.stderr[-2000:]


@pytest.fixture(scope="module")
def slabs(tmp_path_factory):
    """The suite's hBN (5.76 eV gap; its valence top at K 75 meV above CRYSTAL's E_F) and graphene (its bands
    touch at K) BAND runs, and hBN's BAND.DAT alone (no .out beside it: no electron count)."""
    tmp = tmp_path_factory.mktemp("slabs")
    hbn = _suite_dir(tmp, "3-slab-2d/hBN/BAND") / "hBN_band.BAND.DAT"
    gr = _suite_dir(tmp, "3-slab-2d/graphene/BAND") / "graphene_band.BAND.DAT"
    (tmp / "lone").mkdir()
    lone = tmp / "lone" / "hBN_band.BAND.DAT"
    shutil.copy(hbn, lone)
    return hbn, gr, lone


def test_an_insulator_is_not_drawn_as_a_metal(slabs, tmp_path):
    """U-134: the band payload carries n_occupied (per spin channel, the occupied bands among the bands it
    carries: the run's electron count less the occupied bands left out below the window), and a run is a metal only
    when an occupied and an empty band meet within 1 meV. hBN is drawn once per band, its legend "α = β
    (non-magnetic)"; graphene keeps the Overlay, its dashed line named in the legend; a BAND.DAT with no count (no
    .out beside it) is drawn by the old rule. Both builders."""
    hbn, gr, lone = slabs
    b_hbn, b_gr, b_lone = results.band_data(hbn), results.band_data(gr), results.band_data(lone)
    assert b_hbn["n_occupied"] == [4] and b_hbn["n_bands"] == 30 and len(b_hbn["up"]) == 10     # 6 occupied, 2 below
    assert "n_occupied" not in b_lone and b_gr["n_occupied"]
    # mace plotting's window (bandos_cli): the same count of the bands it sends
    cli = results.band_data(hbn, window=(-6, 6))
    assert cli["n_occupied"] == [4] and len(cli["up"]) == 10
    assert not P.is_metallic(b_hbn) and not P.is_metallic(cli) and P.is_metallic(b_gr) and P.is_metallic(b_lone)
    cases = [_case(b_hbn, None), _case(b_gr, None), _case(b_lone, None), _case(b_hbn, None, look={"style": "publication"})]
    _compare(cases, tmp_path)
    tr = _python(cases[0])["traces"]
    assert not [t for t in tr if t.get("meta") == "overlay"]
    assert [t["name"] for t in tr if t.get("meta", "").startswith("key-") and t.get("meta") != "key-fermi"] == ["α = β (non-magnetic)"]
    for c in cases[1:3]:
        tr = _python(c)["traces"]
        over = [t for t in tr if t.get("meta") == "overlay"]
        assert len(over) == 1
        keys = [(t["name"], t["line"]["dash"], t["line"]["color"]) for t in tr if t.get("meta") == "key-spin"]
        assert keys == [("α = β (non-magnetic)", "solid", P.spin_colors("default")["up"]),
                        ("same bands: no gap at E<sub>F</sub>", over[0]["line"]["dash"], over[0]["line"]["color"])]
    pytest.importorskip("plotly", reason="mace plotting --format html needs plotly (requirements.txt); without it the CLI draws a PNG with its note")
    # mace plotting --band through mace_cli: hBN once per band, graphene with the overlay and its key
    import sys
    for path, overlay in ((hbn, False), (gr, True)):
        out = tmp_path / path.stem
        r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "plotting", "--band", str(path), "--no-band-dos",
                            "--format", "html", "-o", str(out)], capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        html = next(out.glob("*.html")).read_text()
        assert ('"meta":"overlay"' in html) is overlay, path.name
        assert ("same bands: no gap at E" in html) is overlay, path.name


@pytest.fixture(scope="module")
def coop(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("coop")
    return results.dos_data(_suite_dir(tmp, "2-dense-3d/diamond/COOP") / "diamond_coop.f25", coop="coop")


def test_dos_ticks_beside_the_bands(diamond, coop, fe, tmp_path):
    """U-128, U-129: the DOS or COOP panel beside the bands (seamTicks / seam_ticks) labels its ticks with a true
    minus (U+2212), keeps them horizontal and, under 140 px, at most 3; one spin channel shown alone is drawn on a
    positive axis. Both builders give the same ticktext."""
    band, dos = diamond
    fb, fd = fe
    cases = [_case(band, dos), _case(band, coop), _case(band, coop, width=560), _case(fb, fd, o={"spin": "down"}),
             _case(fb, fd, o={"spin": "up"}), _case(fb, fd)]
    _compare(cases, tmp_path)
    figs = [_python(c) for c in cases]
    for k, fig in enumerate(figs):
        ax = fig["layout"]["xaxis2"]
        assert ax["tickangle"] == 0, k
        assert ax["ticktext"] and not any("-" in t for t in ax["ticktext"]), (k, ax["ticktext"])
    assert any(t.startswith("−") for t in figs[1]["layout"]["xaxis2"]["ticktext"])
    # the narrow pane: the COOP panel is (560 - 58 - 14) x 0.27 = 132 px wide
    assert len(figs[2]["layout"]["xaxis2"]["tickvals"]) <= 3
    for fig in figs[3:5]:
        ax = fig["layout"]["xaxis2"]
        assert ax["range"][0] == 0 < ax["range"][1] and all(v >= 0 for v in ax["tickvals"])
        drawn = [v for t in fig["traces"] if t.get("meta") == "dos" for v in t["x"] if v is not None]
        assert drawn and min(drawn) >= -0.02 * max(drawn)      # the curves' own small negative values aside


def test_coop_legend_names_interactions_and_spins_by_line_style(diamond, coop, tmp_path, monkeypatch):
    """U-130: a COOP/COHP legend heads its curves "Interactions"; the spin key is drawn only when α ≠ β, as line
    style in the curve's own ink (the plot's ink for several curves); for α = β one line "α = β (non-magnetic)" and no
    β curve drawn or named; the legend outside the frame. Both builders, and mace plotting's matplotlib figure."""
    band, _dos = diamond
    assert coop["spin_polarized"] and all(p["down"] == p["up"] for p in coop["projections"])     # diamond: α = β
    split = {**coop, "projections": [{**p, "down": [0.5 * v for v in p["up"]]} for p in coop["projections"]]}
    two = {**split, "projections": split["projections"] + [{**split["projections"][0], "label": "C1-C1"}]}
    cases = [_case(None, coop, width=520), _case(None, split, width=520), _case(None, two, width=520), _case(band, coop),
             _case(band, split), _case(None, coop, width=520, look={"style": "publication"})]
    _compare(cases, tmp_path)
    figs = [_python(c) for c in cases]
    ink = PB.tokens("default")["--plot-ink"] or PB.tokens("default")["--text"]
    for k, fig in enumerate(figs):
        tr = fig["traces"]
        proj = [t for t in tr if t.get("meta") == "key-proj"]
        assert proj[0]["legendgrouptitle"]["text"] == "Interactions", k
        assert fig["layout"]["legend"]["x"] >= 1, k
        spin = [(t["name"], t["line"]["dash"], t["line"]["color"]) for t in tr if t.get("meta") == "key-spin"]
        color = proj[0]["marker"]["color"] if len(proj) == 1 else ink
        if k in (0, 3, 5):
            assert spin == [("α = β (non-magnetic)", "solid", color)], k
            assert not [t for t in tr if t.get("meta") == "dos" and "↓" in t["name"]], k
            assert len([t for t in tr if t.get("meta") == "dos"]) == 1, k
        else:
            assert spin == [("spin up (α)", "solid", color), ("spin down (β)", "dash", color)], k
    # mace plotting --coop --backend matplotlib: the same words
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mace.plotting import f25
    from mace.plotting.handlers import coop as C
    made = []
    monkeypatch.setattr(plt, "close", lambda fig=None: made.append(fig))
    path = _suite_dir(tmp_path, "2-dense-3d/diamond/COOP") / "diamond_coop.f25"
    C.render(f25.read_coop(path), "COOP", str(tmp_path / "mpl"), {**C.configure_coop(False), "formats": ["png"], "dpi": 50})
    texts = [t.get_text() for t in made[0].findobj(matplotlib.text.Text)]
    assert any("non-magnetic" in t for t in texts) and not any("(β)" in t or "(α)" in t for t in texts), texts


def test_no_si_prefixes_on_the_axes(fe, coop, tmp_path):
    """U-131: no axis of the band, DOS or COOP figure prints an SI prefix ("10k" meV, "100μ" states/eV): linear axes
    print plain numbers ("−5000" with --units meV), a log DOS axis powers of ten at the decades, its labels horizontal.
    Both builders."""
    band, dos = fe
    cases = [_case(band, dos, o={"unit": "meV"}), _case(band, dos, o={"ylog": True}), _case(None, dos, o={"ylog": True}, width=520),
             _case(None, dos, o={"unit": "meV"}, width=520), _case(band, None, o={"unit": "meV"}), _case(None, coop, width=520),
             _case(band, dos, o={"ylog": True}, look={"style": "presentation"})]
    _compare(cases, tmp_path)
    for k, c in enumerate(cases):
        lay = _python(c)["layout"]
        axes = {n: a for n, a in lay.items() if re.fullmatch(r"[xy]axis\d*", n)}
        for n, a in axes.items():
            if a.get("type") == "log":
                assert (a["exponentformat"], a["dtick"], a["tickangle"]) == ("power", 1, 0), (k, n, a)
            elif not a.get("ticktext"):
                assert a["exponentformat"] == "none", (k, n, a)
    assert _python(cases[0])["layout"]["yaxis"]["range"][0] == -6000


def test_dos_axis_follows_the_energy_unit(fe, coop, tmp_path):
    """U-122: with Units at Ha (meV, kJ/mol, kcal/mol) the DOS axis reads "DOS (states/Ha)" and its values are
    states per that unit (the eV values over the unit's factor); a COOP keeps its own axis. Both builders."""
    band, dos = fe
    ev = _python(_case(band, dos))
    cases = []
    for unit in ("Ha", "meV", "kJ/mol", "kcal/mol"):
        cases += [_case(band, dos, o={"unit": unit}), _case(None, dos, o={"unit": unit}, width=520)]
    cases += [_case(band, dos, o={"unit": "Ha", "ylog": True}), _case(None, coop, o={"unit": "Ha"}, width=520)]
    _compare(cases, tmp_path)
    for c in cases[:8]:
        unit, fig = c["o"]["unit"], _python(c)
        ax = fig["layout"]["xaxis2" if c["band"] else "xaxis"]
        assert ax["title"]["text"] == f"DOS (states/{PB.UNIT_LABEL[unit]})", unit
        if c["band"]:
            f = PB.ENERGY_UNITS[unit]
            got = next(t for t in fig["traces"] if t.get("meta") == "dos" and t["name"] == "Total ↑")["x"]
            want = next(t for t in ev["traces"] if t.get("meta") == "dos" and t["name"] == "Total ↑")["x"]
            assert got == pytest.approx([v / f for v in want], rel=1e-9)
    assert _python(cases[8])["layout"]["xaxis2"]["title"]["text"] == "|DOS| (states/Ha, log)"
    cp = _python(cases[9])
    assert cp["layout"]["xaxis"]["title"]["text"] == coop["axis_title"]
    assert next(t for t in cp["traces"] if t.get("meta") == "dos")["x"] == coop["projections"][0]["up"]


@pytest.fixture(scope="module")
def phonon(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("phonon")
    band = results.band_data(_suite_dir(tmp, "2-dense-3d/diamond/PHONON_BAND") / "diamond_phonon_band.f25")
    dos = results.dos_data(_suite_dir(tmp, "2-dense-3d/diamond/PHONON_DOS") / "diamond_phonon_dos.f25")
    return band, dos


def test_phonon_band_dos_notes_no_data_under_the_dos_panel(phonon, tmp_path):
    """U-454: a phonon band + DOS figure says "outside the DOS window (no data)" in a note under the DOS panel, not as a
    legend entry that takes the band panel's width; its DOS axis shows its 0 tick where the label clears the band
    panel's last k label (a narrow pane leaves it out). Both builders."""
    band, dos = phonon
    assert band["domain"] == dos["domain"] == "phonon" and dos["window"][0] == 0
    cases = [_case(band, dos), _case(band, dos, o={"unit": "THz"}), _case(band, dos, look={"style": "publication"}),
             _case(band, dos, width=420)]
    _compare(cases, tmp_path)
    for k, c in enumerate(cases):
        lay = _python(c)["layout"]
        assert not [t for t in _python(c)["traces"] if t.get("meta") == "key-no-data"], k
        notes = [a for a in lay["annotations"] if a.get("name") == "no-data-note"]
        assert len(notes) == 1 and notes[0]["text"] == P.DOS_LAYOUT["no_data"], k
        assert (notes[0]["xref"], notes[0]["yref"], notes[0]["y"]) == ("x2 domain", "paper", 0) and notes[0]["yshift"] < -30, k
        assert lay["margin"]["b"] >= -notes[0]["yshift"] + 12, k
        ax = lay["xaxis2"]
        assert (0 in ax["tickvals"]) is (k < 3), (k, ax["tickvals"])
        if k < 3:
            assert ax["ticktext"][ax["tickvals"].index(0)] == "0"


TONE_NODE = """
import * as BF from %(bf)s;
import * as PP from %(pp)s;
import { readFileSync } from "node:fs";
const cases = JSON.parse(readFileSync(%(data)s, "utf8"));
console.log(JSON.stringify(cases.map((c) => {
  const css = (n) => (c.tokens[n] ?? "");
  const look = BF.lookOf(c.o, c.base, PP);
  const env = { css, look, tone: c.tone, paper: c.paper, presets: PP, elementColors: c.ec, width: c.width, marginR: 14, fermiKey: false };
  return BF.bandFigure(c.band, c.dos, c.o, env).traces;
})));
"""


def _dark_tokens():
    """tokens.css's dark theme over the light plot tokens (the dark theme keeps the --plot-N series)."""
    css = (REPO_ROOT / "mace" / "gui" / "static" / "css" / "tokens.css").read_text()
    start = css.index(':root[data-theme="dark"] {')
    block = css[start:css.index("}", start)]
    tk = dict(PB.tokens("default"))
    for name, value in re.findall(r"(--[a-z0-9-]+):\s*([^;]+);", block):
        if name in tk:
            tk[name] = value.strip()
    tk["--line"] = re.search(r"--border:\s*([^;]+);", block).group(1).strip()
    return tk


def test_projection_colors_follow_the_series_in_both_themes(fe, tmp_path):
    """U-133: one projection palette order, the light theme's: Fe d and Fe s keep their hue family (within 25°) in a
    light and a dark figure; the dark theme lightens a color for contrast, never gives a series another's hue. Both
    builders, in both tones."""
    import colorsys
    band, dos = fe
    cases = []
    for tone, tokens in (("light", PB.tokens("default")), ("dark", _dark_tokens())):
        for c in (_case(band, dos), _case(None, dos, width=520), _case(band, dos, look={"style": "colorblind"})):
            c.update({"tone": tone, "tokens": tokens if not c["o"].get("style") else {**PB.tokens(c["o"]["style"]), **{
                k: v for k, v in tokens.items() if k in ("--plot-bg", "--text", "--text-2", "--text-3", "--line", "--border-strong")}}})
            cases.append(c)
    data = tmp_path / "tone.json"
    data.write_text(json.dumps(cases))
    script = tmp_path / "tone.mjs"
    script.write_text(TONE_NODE % {"bf": json.dumps((JS / "docs" / "bandfig.js").as_uri()),
                                   "pp": json.dumps((JS / "plotpresets.js").as_uri()), "data": json.dumps(str(data))})
    r = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    js = json.loads(r.stdout)

    def py(c):
        tk = c["tokens"]
        env = {"css": lambda n: tk.get(n, ""), "look": PB.look_of(c["o"], c["base"]), "tone": c["tone"], "paper": c["paper"],
               "element_colors": c["ec"], "width": c["width"], "marginR": 14, "fermiKey": False}
        return _norm(PB.band_figure(c["band"], c["dos"], c["o"], env)["traces"])

    def hue(hexc):
        r_, g, b = (int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5))
        return colorsys.rgb_to_hls(r_, g, b)[0] * 360

    colors = []
    for k, (c, t) in enumerate(zip(cases, js)):
        _close(py(copy.deepcopy(c)), t, f"case{k}")
        colors.append({k2["name"]: k2["marker"]["color"] for k2 in t if k2.get("meta") == "key-proj" and k2["name"] in ("Fe d", "Fe s")})
    for k in range(3):
        light, dark = colors[k], colors[k + 3]
        assert set(light) == set(dark) == {"Fe d", "Fe s"}, (k, light, dark)
        for name in light:
            d = abs(hue(light[name]) - hue(dark[name]))
            assert min(d, 360 - d) <= 25, (k, name, light[name], dark[name])


def test_styled_figures_get_the_margins_their_text_needs(fe, tmp_path):
    """U-132: in Publication and Presentation the left margin is the widest energy tick label + 1.6 x the axis title's
    size + 8 px (and the outside ticks), the bottom one the k labels' rows + 1.6 x the title's size + 8 px, as drawn
    after the style's own push; the default style keeps its margins; the smoothing note sits under the DOS panel's axis
    title, never inside the frame. Both builders, at a pane 460 and 250 px wide (the browser measures the boxes:
    tests/gui/test_uxr2_k_figure_e2e.py)."""
    band, dos = fe
    cases = [_case(band, dos, look={"style": s, "dos_smooth": 0.05}, width=w)
             for s in ("default", "publication", "presentation") for w in (460, 250)]
    cases += [_case(None, dos, look={"style": "presentation", "dos_smooth": 0.05}, width=460), _case(band, None, look={"style": "publication"}, o={"unit": "meV"})]
    _compare(cases, tmp_path)
    for c in cases:
        style = c["o"]["style"]
        fig = _python(c)
        m = fig["layout"]["margin"]
        if style == "default":
            assert m["l"] == 58, m
            continue
        pr = P.get(style, "band")
        fd = pr["font_delta"]
        tick, title, ln = 13 + fd, 14 + fd, round(4 * pr["frame"]) if pr["ticks"] == "outside" else 0
        yr = fig["layout"]["yaxis"]["range"]
        want_l = math.ceil(PB.label_width(PB.tick_guess(*yr)) * tick / 12 + 1.6 * title + 8 + ln)
        assert m["l"] == max(58 + (3 * fd if fd > 2 else 0), want_l), (style, m, want_l)
        notes = [a for a in fig["layout"].get("annotations", []) if a.get("name") == "dos-smooth"]
        if c["dos"]:
            assert len(notes) == 1 and notes[0]["yref"] == "paper" and notes[0]["y"] == 0 and notes[0]["yanchor"] == "top"
            rows = 2 if any("<br>" in str(t) for t in (fig["layout"]["xaxis"].get("ticktext") or []) if c["band"]) else 1
            assert -notes[0]["yshift"] >= math.ceil(rows * 1.25 * tick + 1.6 * title + 8 + ln) - 6, (style, notes[0])   # under the title
            assert m["b"] >= -notes[0]["yshift"] + 13 + fd, (style, m)
    assert PB.tick_guess(-6000, 6000) == "−6000" and PB.tick_guess(-0.22, 0.22) == "−0.2"
