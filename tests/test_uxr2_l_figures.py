"""`mace plotting`'s figures (UXR2-l, sitting 2: rows 3, 4, 5, 9, 10, 11, 12, 14).

- Row 3 (U-135): the thermo view's title is "<material>: <code's label> MD, <ensemble> <T> K", read from the
  stored run and the code registry; the footer names the file; its digits are the ones mace database prints.
- Row 4 (U-138): the Brillouin zone's point labels sit outward from their points with a white halo; the zone's
  back edges are dashed.
- Row 5 (U-139, U-140): the gallery's title stands above the pane titles; a pane is titled with the material's
  name; k labels never overlap; one pane per structure; integer optimization steps; no empty caption table.
- Row 9 (U-144): no title by default on the plotly band figure, the cube, Raman, structure and map figures;
  ``--title TEXT`` sets one; Raman's intensity axis is "Intensity (arb. units)" and its range fits the peaks.
- Row 10 (U-145): ``--structure`` honors ``--format`` (PNG beside the SVG views by default), a legend
  "Coordination number" with ``--color-by-coord``, no bond to an atom outside the drawn cells, "Å" in the help.
- Row 11 (U-146): ``--view slice-all`` draws 12 flat panes (``--slices N``), its bar "log₁₀ ρ (e bohr⁻³)";
  a slice says its position in Å.
- Rows 12 and 14 (U-147, U-113, U-127): coinciding transport components share one legend entry; all
  temperatures are one hue with a "T (K)" color bar; a log map's bar reads round values.

Figures are drawn in this process through ``mace.plotting.main.main`` (pyplot.close is kept from closing them, so
the drawn figure is read back) or through ``mace_cli`` as a subprocess, on the example suite's files.
"""
import json
import lzma
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

SUITE = REPO_ROOT / "examples" / "suite"
DIA = SUITE / "2-dense-3d" / "diamond"
HBN = SUITE / "3-slab-2d" / "hBN"
GR = SUITE / "3-slab-2d" / "graphene"
DENS = "diamond_charge+potential_DENS.CUBE"


def _stage(folder: Path, *srcs: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for src in srcs:
        if not src.exists():
            src = Path(str(src) + ".xz")
        if src.suffix == ".xz":
            (folder / src.name[:-3]).write_bytes(lzma.decompress(src.read_bytes()))
        else:
            shutil.copy(src, folder / src.name)
    return folder


def _plotting(tmp_path, cwd, *argv):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", *argv], cwd=str(cwd),
                          env=mace_env(tmp_path, MACE_FOLDER_SETTINGS="none", MACE_SITE_CONFIG="none", COLUMNS="80"),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)


@pytest.fixture
def drawn(monkeypatch):
    """Run mace.plotting.main.main in this process and keep every figure pyplot was asked to close."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kept = []
    close = plt.close
    monkeypatch.setenv("MACE_FOLDER_SETTINGS", "none")
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")

    def keep(fig=None, *a, **k):
        if isinstance(fig, str):               # "all": every open figure
            kept.extend(plt.figure(n) for n in plt.get_fignums())
        else:
            kept.append(plt.gcf() if fig is None else fig)
    monkeypatch.setattr(plt, "close", keep)

    def run(cwd, *argv):
        from mace.gui import results
        from mace.plotting.main import main
        monkeypatch.chdir(cwd)
        monkeypatch.setattr(results, "ARRAY_DB", results.ARRAY_DB)     # main() sets it from --db: put back after
        kept.clear()
        rc = main(list(argv))
        return rc, [f for f in kept if f is not None and hasattr(f, "axes")]
    yield run
    close("all")


# ------------------------------------------------------------------------------------------------ row 3
@pytest.fixture(scope="module")
def md_run(tmp_path_factory):
    from test_plotting_thermo import _store
    out, db, cid = _store(tmp_path_factory.mktemp("md"), "h5-diamond-md")
    mid = json.loads(out.with_suffix(".mace.json").read_text(encoding="utf-8"))["material_id"]
    return out, db, cid, mid


def test_the_thermo_title_is_the_material_the_code_the_ensemble_and_the_temperature(md_run):
    from mace import codes
    from mace.plotting.handlers import thermo as H
    out, db, cid, mid = md_run
    assert H.figure_title(db, cid) == f"{mid}: {codes.entry('lammps').label} MD, NVT 298.15 K"


def test_the_thermo_footer_names_the_file_and_prints_the_digits_mace_database_prints(md_run, tmp_path):
    from mace.plotting import thermo as T
    out, db, cid, mid = md_run
    model = T.view_model(db, cid)
    lines = T.footer_lines(model, source=f"{out.name}, {db.name}")
    assert lines[0] == f"File: {out.name}, {db.name}"
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "database", "--action", "properties",
                        "--material-id", mid], cwd=str(db.parent), env=mace_env(tmp_path, COLUMNS="200"),
                       capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    assert p.returncode == 0, p.stderr[-2000:]
    footer = " " + " ".join("\n".join(lines).replace("·", " ").split()) + " "
    for s in model["scalars"]:
        if isinstance(s["value"], (int, float)) and not isinstance(s["value"], bool):
            assert f" {s['display']} " in footer, s["key"]
            assert re.search(rf"\.\s{re.escape(s['display'])}(\s|$)", p.stdout), (s["key"], p.stdout[-2000:])


def test_the_thermo_figure_says_its_title_once_and_draws_it_inside_the_figure(md_run, drawn, tmp_path):
    out, db, cid, mid = md_run
    rc, figs = drawn(tmp_path, "--thermo", str(out), "--db", str(db), "--format", "png", "-o", str(tmp_path / "O"))
    assert rc == 0 and len(figs) == 1
    fig = figs[0]
    fig.canvas.draw()
    sup = fig._suptitle
    assert sup.get_text().startswith(f"{mid}: ") and "MD thermo series" not in sup.get_text()
    box = sup.get_window_extent()
    width = fig.get_figwidth() * fig.dpi
    assert box.x0 >= 0 and box.x1 <= width


# ------------------------------------------------------------------------------------------------ row 4
def test_the_zone_labels_have_a_halo_sit_outward_and_back_edges_are_dashed(drawn, tmp_path):
    pytest.importorskip("scipy")             # the zone is scipy's Voronoi cell
    d = _stage(tmp_path / "bz", DIA / "BAND" / "diamond_band.BAND.DAT", DIA / "BAND" / "diamond_band.d3",
               DIA / "BAND" / "diamond_band.out")
    rc, figs = drawn(d, "--bz", "diamond_band.BAND.DAT", "--format", "png", "-o", "O")
    assert rc == 0 and len(figs) == 1
    ax = figs[0].axes[0]
    labels = [t for t in ax.texts if t.get_text().strip().strip("$") in ("\\Gamma", "X", "U", "K", "W", "L")]
    assert labels, [t.get_text() for t in ax.texts]
    for t in labels:
        effects = t.get_path_effects()
        assert any(getattr(e, "_gc", {}).get("foreground") in ("white", "w", "#ffffff") for e in effects), t.get_text()
    styles = {ln.get_linestyle() for ln in ax.lines if ln.get_color() in ("0.35", (0.35, 0.35, 0.35, 1.0))}
    assert "--" in styles and "-" in styles


# ------------------------------------------------------------------------------------------------ row 5
def test_a_structure_folder_is_one_pane_per_structure(tmp_path):
    from mace.plotting import gallery as G
    d = _stage(tmp_path / "dia", DIA / "OPT" / "diamond_opt.cif", DIA / "OPT" / "diamond_opt.d12",
               DIA / "OPT" / "diamond_opt.out")
    got = G.collect([str(d)], "structure")
    assert [p.name for p in got["items"]] == ["diamond_opt.cif"]


def test_pane_titles_are_the_material_for_every_kind(tmp_path):
    from mace.plotting import gallery as G
    paths = [Path("a/diamond_band.BAND.DAT"), Path("b/hBN_band.BAND.DAT"), Path("c/graphene_doss.DOSS.DAT"),
             Path("d/SOD_opt.out"), Path("e/EC_freq_RAMSPEC.DAT")]
    assert G.titles(paths) == ["diamond", "hBN", "graphene", "SOD", "EC"]
    assert G.titles([Path("a/diamond_band.BAND.DAT"), Path("b/diamond_band.BAND.DAT")]) == ["diamond (a)", "diamond (b)"]


def _gallery_folders(tmp_path):
    for sub, src, stem in (("dia", DIA, "diamond"), ("hbn", HBN, "hBN"), ("gr", GR, "graphene")):
        _stage(tmp_path / sub, *(src / "BAND" / f"{stem}_band{x}" for x in (".BAND.DAT", ".d3", ".out")))


def test_the_gallery_title_stands_above_the_panes_and_k_labels_never_overlap(drawn, tmp_path):
    _gallery_folders(tmp_path)
    rc, figs = drawn(tmp_path, "--gallery", "band", "dia", "hbn", "gr", "--cols", "4", "-o", "O/g.png")
    assert rc == 0 and len(figs) == 1
    fig = figs[0]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    sup = fig._suptitle.get_window_extent(r)
    heads = [ax.title for ax in fig.axes] + [ax._left_title for ax in fig.axes]
    heads = [h for h in heads if h.get_text()]
    assert [h.get_text() for h in heads] == ["1. diamond", "2. hBN", "3. graphene"]
    assert all(sup.y0 >= h.get_window_extent(r).y1 for h in heads)
    for ax in fig.axes:
        boxes = sorted((t.get_window_extent(r) for t in ax.get_xticklabels() if t.get_text()), key=lambda b: b.x0)
        assert all(a.x1 <= b.x0 for a, b in zip(boxes, boxes[1:])), [t.get_text() for t in ax.get_xticklabels()]
        if ax.get_xticks().size:              # each band pane spans its own path
            assert ax.get_xlim()[1] == pytest.approx(max(ax.get_xticks()), rel=1e-4)


def test_optimization_steps_tick_at_integers(drawn, tmp_path):
    _stage(tmp_path / "dia", DIA / "OPT" / "diamond_opt.out")
    rc, figs = drawn(tmp_path, "--gallery", "opt", "dia", "-o", "O/o.png")
    assert rc == 0
    fig = figs[0]
    fig.canvas.draw()
    ticks = [v for v in fig.axes[0].get_xticks() if fig.axes[0].get_xlim()[0] <= v <= fig.axes[0].get_xlim()[1]]
    assert ticks and all(float(v).is_integer() for v in ticks), ticks


def test_no_caption_table_without_a_database(tmp_path):
    _gallery_folders(tmp_path)
    p = _plotting(tmp_path, tmp_path, "--gallery", "band", "dia", "hbn", "-o", "O/g.png")
    assert p.returncode == 0, p.stderr[-2000:]
    assert "No captions: no materials.db beside the files (--db PATH)." in p.stdout
    assert "Material" not in p.stdout and "—" not in p.stdout


# ------------------------------------------------------------------------------------------------ row 9
def test_raman_has_no_title_an_arbitrary_unit_axis_and_its_peaks_range(drawn, tmp_path):
    d = _stage(tmp_path / "r", DIA / "FREQ" / "diamond_freq_RAMSPEC.DAT")
    rc, figs = drawn(d, "--raman", "diamond_freq_RAMSPEC.DAT", "--format", "png", "-o", "O")
    assert rc == 0 and figs
    for ax in figs[0].axes:
        if not ax.get_lines():
            continue
        assert ax.get_title() == ""
        assert ax.get_ylabel() == "Intensity (arb. units)"
        lo, hi = ax.get_xlim()
        assert 1000 < lo < 1380 < hi < 1800, (lo, hi)


def test_a_raman_title_is_drawn_when_given(drawn, tmp_path):
    d = _stage(tmp_path / "r", DIA / "FREQ" / "diamond_freq_RAMSPEC.DAT")
    rc, figs = drawn(d, "--raman", "diamond_freq_RAMSPEC.DAT", "--title", "Diamond Raman", "--format", "png", "-o", "O")
    assert rc == 0 and figs[0]._suptitle is not None and figs[0]._suptitle.get_text() == "Diamond Raman"


def test_the_map_has_no_title_and_its_log_bar_reads_round_values(drawn, tmp_path):
    cp = DIA / "CHARGE+POTENTIAL"
    d = _stage(tmp_path / "m", cp / "diamond_potential.f25", cp / "diamond_potential.d3", cp / "diamond_potential.out")
    rc, figs = drawn(d, "--map", "diamond_potential.f25", "--format", "png", "-o", "O")
    assert rc == 0 and figs
    fig = figs[0]
    ax, bar = fig.axes[0], fig.axes[1]
    assert ax.get_title() == "" and fig._suptitle is None
    labels = [t.get_text() for t in bar.get_yticklabels()]
    assert labels == ["0.03", "0.1", "0.3", "1", "3", "10"], labels
    assert "log" not in bar.get_ylabel()
    rc, figs = drawn(d, "--map", "diamond_potential.f25", "--title", "Potential", "--format", "png", "-o", "O")
    assert figs[0].axes[0].get_title() == "Potential"


def test_the_plotly_band_figure_takes_a_title_only_when_given(tmp_path):
    pytest.importorskip("plotly")
    d = _stage(tmp_path / "b", DIA / "BAND" / "diamond_band.BAND.DAT", DIA / "BAND" / "diamond_band.d3",
               DIA / "BAND" / "diamond_band.out")
    p = _plotting(tmp_path, d, "--band", "diamond_band.BAND.DAT", "--no-band-dos", "--format", "html", "-o", "O")
    assert p.returncode == 0, p.stderr[-2000:]
    assert '"title":{"text":"Diamond bands"' not in (d / "O" / "diamond.BANDS.html").read_text(encoding="utf-8")
    p = _plotting(tmp_path, d, "--band", "diamond_band.BAND.DAT", "--no-band-dos", "--title", "Diamond bands",
                  "--format", "html", "-o", "O")
    assert p.returncode == 0, p.stderr[-2000:]
    html = (d / "O" / "diamond.BANDS.html").read_text(encoding="utf-8")
    assert re.search(r'"title":\{[^{}]*"text":"Diamond bands"', html)


def _cube():
    from mace.plotting.engines import crystal_cubeviz_plotly as E
    return E


def test_the_cube_figures_have_no_title_by_default(tmp_path):
    pytest.importorskip("plotly")
    d = _stage(tmp_path / "c", DIA / "CHARGE+POTENTIAL" / DENS)
    p = _plotting(tmp_path, d, "--cube", DENS, "--view", "slice", "-o", "O")
    assert p.returncode == 0, p.stderr[-2000:]
    html = (d / "O" / "diamond_charge+potential_DENS.slice.html").read_text(encoding="utf-8")
    assert "slice at index" not in html and "Density - " not in html
    p = _plotting(tmp_path, d, "--cube", DENS, "--view", "slice", "--title", "Diamond density", "-o", "O")
    assert p.returncode == 0, p.stderr[-2000:]
    assert "Diamond density" in (d / "O" / "diamond_charge+potential_DENS.slice.html").read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------------------ row 10
def test_structure_writes_png_beside_the_svg_views_and_honors_format(tmp_path):
    pytest.importorskip("ase")
    d = _stage(tmp_path / "s", DIA / "OPT" / "diamond_opt.cif")
    p = _plotting(tmp_path, d, "--structure", "diamond_opt.cif", "-o", "O")
    assert p.returncode == 0, p.stderr[-2000:]
    names = sorted(x.name for x in (d / "O" / "structure_svgs").iterdir())
    assert [n for n in names if n.endswith(".svg")] and [n for n in names if n.endswith(".png")], names
    shutil.rmtree(d / "O")
    p = _plotting(tmp_path, d, "--structure", "diamond_opt.cif", "--format", "png", "-o", "O")
    names = sorted(x.name for x in (d / "O" / "structure_svgs").iterdir())
    assert names and all(n.endswith(".png") for n in names), names


def test_color_by_coordination_draws_its_legend_and_no_bond_leaves_the_cells(tmp_path):
    pytest.importorskip("ase")
    d = _stage(tmp_path / "s", DIA / "OPT" / "diamond_opt.cif")
    p = _plotting(tmp_path, d, "--structure", "diamond_opt.cif", "--color-by-coord", "--format", "svg", "-o", "O")
    assert p.returncode == 0, p.stderr[-2000:]
    svg = (d / "O" / "structure_svgs" / "diamond_opt_view0.svg").read_text(encoding="utf-8")
    assert "Coordination number" in svg
    sys.path.insert(0, str(REPO_ROOT / "Plotting"))
    import numpy as np
    import plottingCIFs as P
    sc = P.load_structure(str(d / "diamond_opt.cif")) * (2, 2, 2)
    pos = sc.positions
    for a, b in P.get_bonds(sc):
        for end in (a, b):
            assert np.min(np.linalg.norm(pos - end, axis=1)) < 1e-6


def test_the_bond_cutoff_help_says_angstrom(tmp_path):
    from mace.plotting.main import create_parser
    action = next(a for a in create_parser()._actions if "--bond-cutoff" in a.option_strings)
    assert "Å" in action.help and "Angstrom" not in action.help
    page = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", "--help"],
                          env=mace_env(tmp_path, COLUMNS="80"), capture_output=True, text=True, timeout=120)
    line = next(ln for ln in page.stdout.splitlines() if "--bond-cutoff" in ln)
    assert "Å" in line


# ------------------------------------------------------------------------------------------------ row 11
@pytest.fixture(scope="module")
def dens_cube(tmp_path_factory):
    pytest.importorskip("plotly")
    pytest.importorskip("scipy")             # the planes are resampled with scipy.ndimage
    E = _cube()
    d = _stage(tmp_path_factory.mktemp("cube"), DIA / "CHARGE+POTENTIAL" / DENS)
    return E.CubeFile(str(d / DENS))


def test_slice_all_draws_twelve_flat_panes_with_the_density_bar(dens_cube):
    E = _cube()
    fig = E.plot_all_slices_plotly(dens_cube, axis="z")
    maps = [t for t in fig.data if t.type == "heatmap"]
    assert len(maps) == 12 and not [t for t in fig.data if t.type in ("surface", "scatter3d")]
    bars = [t.colorbar.title.text for t in maps if t.showscale is not False and t.colorbar.title.text]
    assert bars == ["log<sub>10</sub> ρ (e bohr<sup>−3</sup>)"]
    heads = [a.text for a in fig.layout.annotations]
    assert all(re.fullmatch(r"z = −?\d+\.\d\d Å", h) for h in heads), heads
    assert len(E.plot_all_slices_plotly(dens_cube, axis="z", n_panes=6).data) >= 6


def test_a_slice_says_its_position_in_angstrom(dens_cube):
    E = _cube()
    fig = E.plot_slice_plotly(dens_cube, axis="z", position=10)
    words = " ".join(a.text for a in fig.layout.annotations)
    assert re.search(r"z = −?\d+\.\d\d Å", words) and "index" not in words
    assert not (fig.layout.title and fig.layout.title.text)


# ------------------------------------------------------------------------------------------------ rows 12, 14
def _transport(tmp_path):
    tr = DIA / "TRANSPORT"
    return _stage(tmp_path / "t", *(tr / f"diamond_transport{x}" for x in
                                     (".SEEBECK.DAT", ".SIGMA.DAT", ".SIGMAS.DAT", ".KAPPA.DAT", ".TDF.DAT", ".out", ".d3")))


def test_coinciding_components_share_one_legend_entry(drawn, tmp_path):
    d = _transport(tmp_path)
    rc, figs = drawn(d, "--transport", "diamond_transport.SEEBECK.DAT", "--component", "all", "--format", "png", "-o", "O")
    assert rc == 0 and figs
    ax = figs[0].axes[0]
    legend = ax.get_legend() or figs[0].legends[0]
    assert [t.get_text() for t in legend.get_texts()] == ["xx = yy = zz"]


def test_all_temperatures_are_one_hue_with_a_temperature_bar(drawn, tmp_path):
    import matplotlib.colors as mc
    d = _transport(tmp_path)
    rc, figs = drawn(d, "--transport", "diamond_transport.SEEBECK.DAT", "--temperature", "all", "--format", "png",
                     "-o", "O")
    assert rc == 0 and figs
    fig = figs[0]
    ax = fig.axes[0]
    assert ax.get_legend() is None and not fig.legends
    assert any(a.get_ylabel() == "T (K)" for a in fig.axes[1:])
    lines = [ln for ln in ax.get_lines() if len(ln.get_xdata()) > 2]
    hsv = [mc.rgb_to_hsv(mc.to_rgb(ln.get_color())) for ln in lines]
    assert len(lines) == 15
    assert max(h[0] for h in hsv) - min(h[0] for h in hsv) < 0.03          # one hue
    lum = [sum(mc.to_rgb(ln.get_color())) for ln in lines]
    assert all(a > b for a, b in zip(lum, lum[1:]))                      # light to dark as T rises


# ------------------------------------------------------------------------------------------------ for p3's row
def test_a_lone_band_file_without_its_fermi_level_is_not_labeled_e_minus_e_f(drawn, tmp_path):
    """A BAND.DAT whose E_F CRYSTAL did not write (-1.0, SPINLOCK) and whose .out is not beside it: the
    matplotlib figure does not call its zero E_F (the axis title and the dotted line's legend entry)."""
    d = _stage(tmp_path / "b", DIA / "BAND" / "diamond_band.BAND.DAT")
    rc, figs = drawn(d, "--band", "diamond_band.BAND.DAT", "--backend", "matplotlib", "--format", "png", "-o", "O")
    assert rc == 0 and figs
    ax = figs[0].axes[0]
    label = ax.get_ylabel()
    assert label.startswith("Energy (eV), E") and label.endswith(" not known") and " − " not in label, label
    assert "E_F" not in label and "mathregular{F}" in label      # E_F with a real subscript
    assert not [ln for ln in ax.get_lines() if "E" in str(ln.get_label()) and "F" in str(ln.get_label())]
