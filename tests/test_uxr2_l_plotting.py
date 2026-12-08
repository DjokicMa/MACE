"""`mace plotting`'s messages, statuses and help lines (UXR2-l, sitting 1: rows 1, 2, 6, 7, 8, 13, 15).

- Row 1 (U-136): an isosurface picture is drawn with scikit-image; without it the view is refused in one
  line (2 when nothing else was drawn, 1 beside drawn figures) and ``--view slice`` still draws. The engine
  says nothing about scikit-image when it is imported; requirements-optional.txt lists scikit-image.
- Row 2 (U-137): ``--freq --format png`` writes the HTML viewer and says so once (status 0).
- Row 6 (U-141): one line per figure; no lattice, crystal system or cube blocks; ``--no-dos-total`` does not
  say the total was drawn.
- Row 7 (U-142): ``--cube FILE`` draws only that file; the difference against the PATO cube is ``--diff``.
- Row 8 (U-143): a missing file is one line on stderr, as typed, said once; an unknown option names the
  nearest one; 2 when nothing could be drawn, 1 when some figures were drawn and a named file was missing.
- Row 13 (U-459): "N of M bands in the window −6 to 6 eV".
- Row 15: the energy window's help line, the ``--freq`` format and ``--diff`` lines, and ``main.py``'s
  argparse help saying what the plotting page says (S-31).

Every case runs ``mace_cli`` as a subprocess on the example suite's diamond files.
"""
import lzma
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

DIA = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"
DENS = "diamond_charge+potential_DENS.CUBE"
PATO = "diamond_charge_pato_DENS.CUBE"
REFUSAL = ("mace plotting: an isosurface picture needs scikit-image (pip install scikit-image); "
           "--view slice works without it")
BLOCK = ("import os, runpy, sys; sys.modules['skimage'] = None; sys.argv = sys.argv[1:]; "
         "sys.path.insert(0, os.path.dirname(sys.argv[0])); runpy.run_path(sys.argv[0], run_name='__main__')")


def _stage(folder: Path, *rel: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for r in rel:
        src = DIA / r
        if not src.exists():
            src = Path(str(src) + ".xz")
        if src.suffix == ".xz":
            (folder / src.name[:-3]).write_bytes(lzma.decompress(src.read_bytes()))
        else:
            shutil.copy(src, folder / src.name)
    return folder


def _plotting(tmp_path, cwd, *argv, block=False, **env):
    head = [sys.executable, "-c", BLOCK] if block else [sys.executable]
    return subprocess.run([*head, str(MACE_CLI), "--no-banner", "plotting", *argv], cwd=str(cwd),
                          env=mace_env(tmp_path, MACE_FOLDER_SETTINGS="none", MACE_SITE_CONFIG="none", COLUMNS="80",
                                       **env),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)


def _figures(folder: Path):
    return sorted(p.name for p in folder.rglob("*") if p.is_file()) if folder.exists() else []


def _flat(text):
    return " ".join(text.split())


def _needs_export():
    pytest.importorskip("plotly")
    pytest.importorskip("kaleido")


# ------------------------------------------------------------------------------------------------ row 1
def test_an_isosurface_picture_has_its_surface(tmp_path):
    """With scikit-image the static isosurface view draws the surface (it drew an empty box without it)."""
    _needs_export()
    skimage = pytest.importorskip("skimage")
    Image = pytest.importorskip("PIL.Image")
    d = _stage(tmp_path / "d", f"CHARGE+POTENTIAL/{DENS}")
    # the child finds scikit-image where this interpreter found it (mace_env leaves PYTHONPATH out)
    p = _plotting(tmp_path, d, "--cube", DENS, "--iso", "0.5", "--format", "png", "-o", "O",
                  PYTHONPATH=str(Path(skimage.__file__).resolve().parents[1]))
    assert p.returncode == 0, p.stdout + p.stderr
    img = Image.open(d / "O" / "diamond_charge+potential_DENS.iso.png").convert("RGB")
    raw = img.tobytes()
    px = list(zip(raw[0::3], raw[1::3], raw[2::3]))
    # the surface's blue: blue well above red and green (the scene's light background and the gray atoms are not).
    # Diamond's two-atom cell at 0.5 e/bohr³ covers about 0.9 % of the 2400 x 1800 picture; the empty box of the
    # volume fallback had 0.17 % (its color bar's blue end)
    surface = sum(1 for r, g, b in px if b > r + 60 and b > g + 40)
    assert surface > 0.005 * len(px), surface / len(px)
    assert f"{DENS}: density, isovalue 0.5 → diamond_charge+potential_DENS.iso.png" in p.stdout.splitlines()[-1], p.stdout


def test_an_isosurface_view_without_scikit_image_is_refused_in_one_line(tmp_path):
    _needs_export()
    d = _stage(tmp_path / "d", f"CHARGE+POTENTIAL/{DENS}", "DOSS/diamond_doss.DOSS.DAT")
    p = _plotting(tmp_path, d, "--cube", DENS, "--iso", "0.5", "--format", "png", "-o", "O", block=True)
    assert p.returncode == 2, p.stdout + p.stderr
    assert p.stderr.splitlines() == [REFUSAL], p.stderr
    assert "scikit-image" not in p.stdout and not _figures(d / "O"), p.stdout
    # beside a figure that was drawn: 1
    p = _plotting(tmp_path, d, DENS, "diamond_doss.DOSS.DAT", "--format", "png", "-o", "O1", block=True)
    assert p.returncode == 1, p.stdout + p.stderr
    assert p.stderr.splitlines() == [REFUSAL], p.stderr
    assert _figures(d / "O1") == [".mace_names.json", ".mace_names.json.lock", "diamond.DOSS.png"]
    # the slice view needs no scikit-image
    p = _plotting(tmp_path, d, "--cube", DENS, "--view", "slice", "--format", "png", "-o", "O2", block=True)
    assert p.returncode == 0 and not p.stderr, p.stdout + p.stderr
    assert _figures(d / "O2") == [".mace_names.json", ".mace_names.json.lock", "diamond_charge+potential_DENS.slice.png"]


def test_the_cube_engine_says_nothing_about_scikit_image_when_imported(tmp_path):
    pytest.importorskip("numpy")
    p = subprocess.run([sys.executable, "-c", "import sys; sys.modules['skimage'] = None; "
                        "import mace.plotting.engines.crystal_cubeviz_plotly as e; print(e.HAS_SKIMAGE)"],
                       cwd=str(REPO_ROOT), env=mace_env(tmp_path), capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    assert p.stdout == "False\n", p.stdout


def test_requirements_optional_lists_scikit_image_before_the_builder_block():
    lines = (REPO_ROOT / "requirements-optional.txt").read_text(encoding="utf-8").splitlines()
    at = [i for i, line in enumerate(lines) if line.startswith("scikit-image")]
    builder = [i for i, line in enumerate(lines) if line.startswith("# The Builder (")]
    assert at and builder and at[0] < builder[0], lines
    assert re.match(r"^scikit-image<\d+$", lines[at[0]]), lines[at[0]]
    assert "BSD" in lines[at[0] - 1] and "tested" in lines[at[0] - 1], lines[at[0] - 1]


# ------------------------------------------------------------------------------------------------ row 2
def test_freq_with_a_still_format_writes_html_and_says_so_once(tmp_path):
    pytest.importorskip("plotly")
    d = _stage(tmp_path / "d", "FREQ/diamond_freq.out")
    p = _plotting(tmp_path, d, "--freq", "diamond_freq.out", "--mode", "4", "--format", "png", "-o", "O")
    assert p.returncode == 0, p.stdout + p.stderr
    note = "Note: --freq writes html (or --gif); --format png is for the other kinds."
    assert (p.stdout + p.stderr).count(note) == 1, p.stdout + p.stderr
    assert [f for f in _figures(d / "O") if f.endswith(".html")], _figures(d / "O")


# ------------------------------------------------------------------------------------------------ row 6
def test_a_cube_figure_is_one_line(tmp_path):
    _needs_export()
    d = _stage(tmp_path / "d", f"CHARGE+POTENTIAL/{DENS}")
    p = _plotting(tmp_path, d, "--cube", DENS, "--view", "slice", "--format", "png", "-o", "O")
    assert p.returncode == 0, p.stdout + p.stderr
    for noise in ("Reading:", "Lattice vectors", "Crystal system", "Structure type", "Cube File:", "Data range",
                  "Recommended isovalues", "Saved PNG", "Non-orthogonal", "scikit-image"):
        assert noise not in p.stdout, (noise, p.stdout)
    lines = [ln.strip() for ln in p.stdout.splitlines() if "→" in ln]
    assert lines == [f"{DENS}: density, z slice → diamond_charge+potential_DENS.slice.png"], p.stdout


def test_a_freq_figure_is_one_line(tmp_path):
    pytest.importorskip("plotly")
    d = _stage(tmp_path / "d", "FREQ/diamond_freq.out")
    p = _plotting(tmp_path, d, "--freq", "diamond_freq.out", "--mode", "4", "-o", "O")
    assert p.returncode == 0, p.stdout + p.stderr
    for noise in ("Parsing", "Found 2 atoms", "Detected", "Displacement arrows", "Saved:"):
        assert noise not in p.stdout, (noise, p.stdout)
    assert [ln.strip() for ln in p.stdout.splitlines() if "→" in ln] == \
        ["diamond_freq.out: mode 4 → mode_4_1380cm-1.html"], p.stdout


def test_no_dos_total_does_not_say_the_total_is_drawn(tmp_path):
    _needs_export()
    d = _stage(tmp_path / "d", "DOSS/diamond_doss.DOSS.DAT")
    p = _plotting(tmp_path, d, "--dos", "diamond_doss.DOSS.DAT", "--no-dos-total", "--format", "png", "-o", "O")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "total α + β drawn" not in p.stdout and "α = β (non-magnetic)" in p.stdout, p.stdout


# ------------------------------------------------------------------------------------------------ row 7
def test_cube_draws_only_the_file_given_and_diff_draws_the_difference(tmp_path):
    _needs_export()
    d = _stage(tmp_path / "d", f"CHARGE+POTENTIAL/{DENS}", f"CHARGE+POTENTIAL/{PATO}")
    p = _plotting(tmp_path, d, "--cube", DENS, "--view", "slice", "--format", "png", "-o", "O")
    assert p.returncode == 0, p.stdout + p.stderr
    assert _figures(d / "O") == [".mace_names.json", ".mace_names.json.lock", "diamond_charge+potential_DENS.slice.png"], p.stdout
    p = _plotting(tmp_path, d, "--diff", DENS, PATO, "--view", "slice", "--format", "png", "-o", "O2")
    assert p.returncode == 0, p.stdout + p.stderr
    assert _figures(d / "O2") == ["diamond_charge+potential_DENS_minus_diamond_charge_pato_DENS.diff.png"]


# ------------------------------------------------------------------------------------------------ row 8
@pytest.mark.parametrize("argv", [["--dos", "nosuch.DAT"], ["nosuch.DAT"], ["--band", "nosuch.DAT"]])
def test_a_missing_file_is_one_line_and_nothing_drawn_is_2(tmp_path, argv):
    p = _plotting(tmp_path, tmp_path, *argv, "-o", "O")
    assert p.returncode == 2, p.stdout + p.stderr
    assert p.stderr.splitlines() == ["mace plotting: nosuch.DAT: no such file"], p.stderr
    assert "Errno" not in p.stdout + p.stderr and "nosuch.DAT: no such file" not in p.stdout, p.stdout


def test_a_missing_file_is_named_as_typed(tmp_path):
    p = _plotting(tmp_path, tmp_path, "--dos", "sub/nosuch.DAT", "-o", "O")
    assert p.returncode == 2, p.stdout + p.stderr
    assert p.stderr.splitlines() == ["mace plotting: sub/nosuch.DAT: no such file"], p.stderr


@pytest.mark.parametrize("forced", [[], ["--dos"]])
def test_a_missing_file_beside_a_drawn_figure_is_1(tmp_path, forced):
    _needs_export()
    d = _stage(tmp_path / "d", "DOSS/diamond_doss.DOSS.DAT")
    p = _plotting(tmp_path, d, *forced, "diamond_doss.DOSS.DAT", "nosuch.DAT", "--format", "png", "-o", "O")
    assert p.returncode == 1, p.stdout + p.stderr
    assert p.stderr.splitlines() == ["mace plotting: nosuch.DAT: no such file"], p.stderr
    assert _figures(d / "O") == [".mace_names.json", ".mace_names.json.lock", "diamond.DOSS.png"]


def test_an_unknown_option_names_the_nearest_one(tmp_path):
    p = _plotting(tmp_path, tmp_path, "--bnad", "x.DAT")
    assert p.returncode == 2, p.stderr
    assert p.stderr.splitlines() == ["mace plotting: unknown option --bnad. Did you mean --band? "
                                     "mace plotting --help lists the options."], p.stderr
    assert not p.stdout


# ----------------------------------------------------------------------------------------------- row 13
def test_say_spin_counts_the_bands_in_the_window(capsys):
    from mace.plotting import bandos_cli
    bandos_cli._say_spin(band={"up": [[0], [1]], "n_bands": 12, "spin_polarized": False, "spin_identical": False},
                         window=(-6, 6))
    bandos_cli._say_spin(band={"up": [[0]], "spin_polarized": False, "spin_identical": False}, window=(-2.5, 4))
    assert capsys.readouterr().out.splitlines() == ["  2 of 12 bands in the window −6 to 6 eV, closed shell",
                                                    "  1 band in the window −2.5 to 4 eV, closed shell"]


def test_the_band_line_names_the_bands_of_the_file(tmp_path):
    _needs_export()
    d = _stage(tmp_path / "d", "BAND/diamond_band.BAND.DAT", "BAND/diamond_band.d3", "BAND/diamond_band.out")
    p = _plotting(tmp_path, d, "--band", "diamond_band.BAND.DAT", "--no-band-dos", "--format", "png", "-o", "O")
    assert p.returncode == 0, p.stdout + p.stderr
    m = re.search(r"^  (\d+) of (\d+) bands in the window −6 to 6 eV, ", p.stdout, re.M)
    assert m and int(m.group(1)) < int(m.group(2)), p.stdout


# ----------------------------------------------------------------------------------------------- row 15
def _pages(tmp_path):
    page = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", "--help"], cwd=str(tmp_path),
                          env=mace_env(tmp_path, COLUMNS="80"), capture_output=True, text=True, timeout=300).stdout
    argp = subprocess.run([sys.executable, "-c", "from mace.plotting.main import create_parser; "
                           "create_parser().print_help()"], cwd=str(REPO_ROOT),
                          env=mace_env(tmp_path, COLUMNS="200"), capture_output=True, text=True, timeout=300).stdout
    return _flat(page), _flat(argp)


def test_the_help_lines_in_both_places(tmp_path):
    page, argp = _pages(tmp_path)
    for text in (page, argp):
        assert "the energy window in eV from the reference, whatever --units is" in text, text
        assert "--freq: html or --gif" in text and "cube/FREQ" not in text, text
        assert "the PATO cube" in text and "--diff" in text, text
    # S-31: the argparse help says what the page says
    assert "figures of MACE 1.1.5" not in argp, argp
    assert "mace plotting --band --no-band-dos # the bands alone, as MACE 1.1.5 drew them" in argp, argp
    assert "plotly (default: the GUI's figure, when plotly and kaleido can export) or matplotlib" in argp, argp
