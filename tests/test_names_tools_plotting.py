"""mace plotting -o and inputs whose figures would share a file name (S-64).

Two band (or DOS) files of one name drawn into one -o folder get their
folder added (NiO_A.BANDS.svg, NiO_B.BANDS.svg) on both backends, the table
of names is printed first, and the folder keeps .mace_names.json. Inputs
whose figure names differ are drawn as before. The other figure kinds
(COOP/COHP, 2D maps, cube views, Brillouin zones, FREQ folders, IR and
Raman spectra, band and DOS figures of a fort.25) are named the same way.
--name FILE=NAME sets a name; --dry-run shows each figure and draws none.
"""
import json
import lzma
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MACE_CLI = REPO / "mace_cli"
DIA = REPO / "examples" / "suite" / "2-dense-3d" / "diamond"


def _put(dst, src):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with lzma.open(src) as fh:
        dst.write_bytes(fh.read())


def _band(dst):
    _put(dst, DIA / "BAND" / "diamond_band.BAND.DAT.xz")


def _dos(dst):
    _put(dst, DIA / "DOSS" / "diamond_doss.DOSS.DAT.xz")
    # the matplotlib DOS plotter (plotly absent) reads the run's deck beside it
    (dst.parent / "NiO_doss.d3").write_text((DIA / "DOSS" / "diamond_doss.d3").read_text())


def _plotting(cwd, *args):
    env = dict(os.environ)
    for k in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME"):
        env.pop(k, None)
    env["MPLBACKEND"] = "Agg"
    env["MACE_FOLDER_SETTINGS"] = "none"
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", *args, "--format", "svg"],
                          cwd=cwd, capture_output=True, text=True, timeout=600, env=env)


def _figures(folder):
    return sorted(p.name for p in folder.iterdir() if p.suffix == ".svg")


@pytest.mark.parametrize("backend", ["plotly", "matplotlib"])
def test_two_band_files_of_one_name_give_two_figures(tmp_path, backend):
    _band(tmp_path / "A" / "NiO_band.BAND.DAT")
    _band(tmp_path / "B" / "NiO_band.BAND.DAT")
    r = _plotting(tmp_path, "--band", "A/NiO_band.BAND.DAT", "B/NiO_band.BAND.DAT", "-o", "figs",
                  "--backend", backend)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert _figures(tmp_path / "figs") == ["NiO_A.BANDS.svg", "NiO_B.BANDS.svg"]
    assert "Inputs: 2 files." in r.stdout
    record = json.loads((tmp_path / "figs" / ".mace_names.json").read_text())
    assert sorted(record["names"]) == ["NiO_A.BANDS.svg", "NiO_B.BANDS.svg"]
    assert not [p for p in (tmp_path / "figs").iterdir() if p.name.startswith(".mace-plot-")]


def test_two_dos_files_of_one_name_give_two_figures(tmp_path):
    _dos(tmp_path / "A" / "NiO_doss.DOSS.DAT")
    _dos(tmp_path / "B" / "NiO_doss.DOSS.DAT")
    r = _plotting(tmp_path, "--dos", "A/NiO_doss.DOSS.DAT", "B/NiO_doss.DOSS.DAT", "-o", "figs")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert _figures(tmp_path / "figs") == ["NiO_A.DOSS.svg", "NiO_B.DOSS.svg"]


def test_one_input_keeps_the_name_of_the_base(tmp_path):
    _dos(tmp_path / "A" / "NiO_doss.DOSS.DAT")
    r = _plotting(tmp_path, "--dos", "A/NiO_doss.DOSS.DAT", "-o", "figs")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert _figures(tmp_path / "figs") == ["NiO.DOSS.svg"]
    assert "Inputs:" not in r.stdout


def test_figure_names_that_differ_are_not_renamed(tmp_path):
    _band(tmp_path / "NiO_opt_band.BAND.DAT")
    _band(tmp_path / "NiO_sp_band.BAND.DAT")
    r = _plotting(tmp_path, "--band", "NiO_opt_band.BAND.DAT", "NiO_sp_band.BAND.DAT", "-o", "figs")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert _figures(tmp_path / "figs") == ["NiO_opt.BANDS.svg", "NiO_sp.BANDS.svg"]
    assert "Inputs:" not in r.stdout


# --- the other figure kinds (S-64): each names its figures through bandos_cli.figure_names -------------------

LG = REPO / "examples" / "suite" / "3-slab-2d" / "4LG_AA"


def _copy(dst, src):
    if src.suffix == ".xz":
        _put(dst, src)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())


def _run(cwd, *args):
    env = dict(os.environ)
    for k in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME"):
        env.pop(k, None)
    env["MPLBACKEND"] = "Agg"
    env["MACE_FOLDER_SETTINGS"] = "none"
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", *args],
                          cwd=cwd, capture_output=True, text=True, timeout=600, env=env)


def _written(folder):
    """Every file under ``folder`` but the record, as paths relative to it."""
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                  if p.is_file() and not p.name.startswith(".mace_names.json"))


_BAND = [("NiO_band.d3", DIA / "BAND" / "diamond_band.d3"), ("NiO_band.out", DIA / "BAND" / "diamond_band.out.xz")]
# kind: (the files of each input folder, the arguments, the figures of one input, of A/ and B/)
KINDS = {
    "coop-plotly": ([("NiO_coop.f25", DIA / "COOP" / "diamond_coop.f25.xz"),
                     ("NiO_coop.out", DIA / "COOP" / "diamond_coop.out.xz")],
                    ["--coop", "--backend", "plotly", "--format", "svg"], ["NiO_coop.COHP.svg", "NiO_coop.COOP.svg"],
                    ["NiO_coop_A.COHP.svg", "NiO_coop_A.COOP.svg", "NiO_coop_B.COHP.svg", "NiO_coop_B.COOP.svg"]),
    "coop-matplotlib": ([("NiO_coop.f25", DIA / "COOP" / "diamond_coop.f25.xz"),
                         ("NiO_coop.out", DIA / "COOP" / "diamond_coop.out.xz")],
                        ["--coop", "--backend", "matplotlib", "--format", "svg"],
                        ["NiO_coop.COHP.svg", "NiO_coop.COOP.svg"],
                        ["NiO_coop_A.COHP.svg", "NiO_coop_A.COOP.svg", "NiO_coop_B.COHP.svg", "NiO_coop_B.COOP.svg"]),
    "map": ([("NiO_potential.f25", DIA / "CHARGE+POTENTIAL" / "diamond_potential.f25")], ["--map", "--format", "png"],
            ["NiO_potential.MAP.png"], ["NiO_potential_A.MAP.png", "NiO_potential_B.MAP.png"]),
    "cube-slice": ([("NiO_DENS.CUBE", DIA / "CHARGE+POTENTIAL" / "diamond_charge+potential_DENS.CUBE.xz")],
                   ["--cube", "--view", "slice", "--format", "html"], ["NiO_DENS.slice.html"],
                   ["NiO_DENS_A.slice.html", "NiO_DENS_B.slice.html"]),
    "cube-iso": ([("NiO_DENS.CUBE", DIA / "CHARGE+POTENTIAL" / "diamond_charge+potential_DENS.CUBE.xz")],
                 ["--cube", "--view", "iso", "--format", "html"], ["NiO_DENS.iso.html"],
                 ["NiO_DENS_A.iso.html", "NiO_DENS_B.iso.html"]),
    "bz": ([("NiO_band.BAND.DAT", DIA / "BAND" / "diamond_band.BAND.DAT.xz")] + _BAND, ["--bz", "--format", "svg"],
           ["NiO.BZ.svg"], ["NiO_A.BZ.svg", "NiO_B.BZ.svg"]),
    "freq": ([("NiO_freq.out", DIA / "FREQ" / "diamond_freq.out.xz")], ["--freq"], ["NiO_freq/mode_4_1380cm-1.html"],
             ["NiO_freq_A/mode_4_1380cm-1.html", "NiO_freq_B/mode_4_1380cm-1.html"]),
    "ir": ([("NiO_freq_IRSPEC.DAT", DIA / "FREQ" / "diamond_freq_IRSPEC.DAT.xz")], ["--ir", "--format", "svg"],
           ["NiO_freq_IRSPEC_absorbance.svg"],
           ["NiO_freq_IRSPEC_A_absorbance.svg", "NiO_freq_IRSPEC_B_absorbance.svg"]),
    "raman": ([("NiO_freq_RAMSPEC.DAT", DIA / "FREQ" / "diamond_freq_RAMSPEC.DAT.xz")], ["--raman", "--format", "svg"],
              ["NiO_freq_RAMSPEC_all.svg"], ["NiO_freq_RAMSPEC_A_all.svg", "NiO_freq_RAMSPEC_B_all.svg"]),
    "f25-band-matplotlib": ([("NiO_band.f25", DIA / "BAND" / "diamond_band.f25.xz")] + _BAND,
                            ["--band", "--backend", "matplotlib", "--format", "svg"], ["NiO.BANDS.svg"],
                            ["NiO_A.BANDS.svg", "NiO_B.BANDS.svg"]),
    "f25-band-plotly": ([("NiO_band.f25", DIA / "BAND" / "diamond_band.f25.xz")] + _BAND,
                        ["--band", "--backend", "plotly", "--format", "svg"], ["NiO.BANDS.svg"],
                        ["NiO_A.BANDS.svg", "NiO_B.BANDS.svg"]),
    "f25-dos-matplotlib": ([("NiO_doss.f25", LG / "DOSS" / "4LG_AA_doss.f25.xz"),
                            ("NiO_doss.d3", LG / "DOSS" / "4LG_AA_doss.d3"),
                            ("NiO_doss.out", LG / "DOSS" / "4LG_AA_doss.out.xz")],
                           ["--dos", "--backend", "matplotlib", "--format", "svg"], ["NiO.DOSS.svg"],
                           ["NiO_A.DOSS.svg", "NiO_B.DOSS.svg"]),
}


def _needs(kind):
    if kind.startswith("cube") or kind == "freq":       # the cube views and the FREQ pages are plotly's
        pytest.importorskip("plotly")
    if kind == "bz":                                    # the zone is scipy's Voronoi cell
        pytest.importorskip("scipy")
    if kind == "cube-iso":
        pytest.importorskip("skimage")


def _stage_kind(root, kind, folders="AB"):
    for s in folders:
        for name, src in KINDS[kind][0]:
            _copy(root / s / name, src)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_two_inputs_of_one_name_of_each_kind_give_two_figures(tmp_path, kind):
    files, args, _one, two = KINDS[kind]
    _needs(kind)
    _stage_kind(tmp_path, kind)
    inputs = [f"{s}/{files[0][0]}" for s in "AB"]
    r = _run(tmp_path, *args[:1], *inputs, *args[1:], "-o", "figs")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert _written(tmp_path / "figs") == two
    assert "Inputs: 2 files." in r.stdout
    record = json.loads((tmp_path / "figs" / ".mace_names.json").read_text())
    assert sorted(record["names"]) == sorted({w.split("/")[0] for w in two})


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_one_input_of_each_kind_keeps_the_name_of_the_base(tmp_path, kind):
    files, args, one, _two = KINDS[kind]
    _needs(kind)
    _stage_kind(tmp_path, kind, "A")
    r = _run(tmp_path, *args[:1], f"A/{files[0][0]}", *args[1:], "-o", "figs")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert _written(tmp_path / "figs") == one
    assert "Inputs:" not in r.stdout


def test_a_fort25_drawn_by_matplotlib_without_o_keeps_no_record(tmp_path):
    _stage_kind(tmp_path, "f25-band-matplotlib", "A")
    r = _run(tmp_path, "--band", "A/NiO_band.f25", "--backend", "matplotlib", "--format", "svg")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert (tmp_path / "A" / "NiO.BANDS.svg").is_file()
    assert not [p.name for p in (tmp_path / "A").iterdir() if p.name.startswith(".mace_names.json")]


# --- --name FILE=NAME and --dry-run ----------------------------------------------------------------------------

def test_name_sets_the_name_of_each_figure(tmp_path):
    _band(tmp_path / "A" / "NiO_band.BAND.DAT")
    _band(tmp_path / "B" / "NiO_band.BAND.DAT")
    r = _plotting(tmp_path, "--band", "A/NiO_band.BAND.DAT", "B/NiO_band.BAND.DAT", "-o", "figs",
                  "--name", "A/NiO_band.BAND.DAT=NiO_first", "--name", "B/NiO_band.BAND.DAT=NiO_second")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert _figures(tmp_path / "figs") == ["NiO_first.BANDS.svg", "NiO_second.BANDS.svg"]
    record = json.loads((tmp_path / "figs" / ".mace_names.json").read_text())
    assert sorted(record["names"]) == ["NiO_first.BANDS.svg", "NiO_second.BANDS.svg"]


def test_name_without_o_names_the_figure_beside_its_input(tmp_path):
    _stage_kind(tmp_path, "ir", "A")
    r = _run(tmp_path, "--ir", "A/NiO_freq_IRSPEC.DAT", "--format", "svg", "--name", "A/NiO_freq_IRSPEC.DAT=NiO_ir")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert _written(tmp_path) == ["A/NiO_freq_IRSPEC.DAT", "NiO_ir_absorbance.svg"]
    assert not list(tmp_path.rglob(".mace_names.json"))


@pytest.mark.parametrize("value, said", [
    ("A/NiO_band.BAND.DAT", '"A/NiO_band.BAND.DAT" is not FILE=NAME'),
    ("C/NiO_band.BAND.DAT=X", "C/NiO_band.BAND.DAT is not one of the inputs"),
    ("A/NiO_band.BAND.DAT=x/y", 'the name "x/y" can hold only letters, digits, "-" and "_"; choose another'),
])
def test_a_name_that_cannot_be_used_ends_the_command(tmp_path, value, said):
    _band(tmp_path / "A" / "NiO_band.BAND.DAT")
    r = _plotting(tmp_path, "--band", "A/NiO_band.BAND.DAT", "-o", "figs", "--name", value)
    assert r.returncode == 2, r.stdout[-3000:] + r.stderr[-3000:]
    assert [l for l in r.stderr.splitlines() if l.startswith("mace plotting:")] == [f"mace plotting: {said}"]
    assert not (tmp_path / "figs").exists() or not _written(tmp_path / "figs")


def test_dry_run_shows_each_figure_and_draws_none(tmp_path):
    _band(tmp_path / "A" / "NiO_band.BAND.DAT")
    _band(tmp_path / "B" / "NiO_band.BAND.DAT")
    r = _plotting(tmp_path, "--band", "A/NiO_band.BAND.DAT", "B/NiO_band.BAND.DAT", "-o", "figs", "--dry-run")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "Inputs: 2 files." in r.stdout
    assert [l for l in r.stdout.splitlines() if l.startswith("Would write:")] == [
        "Would write: figs/NiO_A.BANDS.svg", "Would write: figs/NiO_B.BANDS.svg"]
    assert not (tmp_path / "figs").exists() or not list((tmp_path / "figs").iterdir())


@pytest.mark.parametrize("kind, would", [
    ("coop-matplotlib", ["Would write: figs/NiO_coop_A.COOP.svg", "Would write: figs/NiO_coop_B.COOP.svg"]),
    ("freq", ["Would write: figs/NiO_freq_A/", "Would write: figs/NiO_freq_B/"]),
    ("raman", ["Would write: figs/NiO_freq_RAMSPEC_A_all.svg", "Would write: figs/NiO_freq_RAMSPEC_B_all.svg"]),
])
def test_dry_run_of_other_kinds(tmp_path, kind, would):
    files, args, _one, _two = KINDS[kind]
    _needs(kind)
    _stage_kind(tmp_path, kind)
    r = _run(tmp_path, *args[:1], *[f"{s}/{files[0][0]}" for s in "AB"], *args[1:], "-o", "figs", "--dry-run")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert [l for l in r.stdout.splitlines() if l.startswith("Would write:")] == would
    assert not (tmp_path / "figs").exists() or not list((tmp_path / "figs").iterdir())


def test_dry_run_is_not_for_a_kind_that_does_not_name_its_figures(tmp_path):
    r = _run(tmp_path, "--structure", "x.cif", "--dry-run")
    assert r.returncode == 2, r.stdout[-3000:] + r.stderr[-3000:]
    assert r.stderr.splitlines()[0].startswith("mace plotting: --name and --dry-run are for the figures of --band")


@pytest.mark.parametrize("mode", ["--phonon-band-dos", "--band-dos", "--spectra", "--bz", "--all"])
def test_dry_run_is_for_every_mode_that_names_its_figures(tmp_path, mode):
    r = _run(tmp_path, mode, "--dry-run")
    assert "are for the figures of" not in r.stderr, r.stderr
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_the_help_page_names_both_flags(tmp_path):
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", "--help"], cwd=tmp_path,
                       capture_output=True, text=True, timeout=120, env={**os.environ, "COLUMNS": "80"})
    assert r.returncode == 0, r.stderr
    assert "  --name FILE=NAME      Name the figures of the input FILE NAME.<kind>.<format>" in r.stdout
    assert "  --dry-run             Show the figure each input would write, and draw" in r.stdout
