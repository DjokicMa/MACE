"""UX-PAIR: a band structure and its DOS (and phonon bands and phonon DOS) pair by themselves across sibling
step folders of the same material (results.partner / results.partners, one finder for the GUI, the figure
export, mace plotting and the gallery), every pair goes through results.pair_check, and mace plotting --band
draws a band file with its matched DOS by default (round 63; --no-band-dos draws the bands alone).

Fixtures: the bundled example suite's diamond folders copied into tmp_path in their layout (BAND/, DOSS/,
PHONON_BAND/, PHONON_DOS/), the .xz files unpacked; the subprocess cases run mace_cli as a user does."""
import lzma
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MACE_CLI = REPO / "mace_cli"
SUITE = REPO / "examples" / "suite"
DIAMOND = SUITE / "2-dense-3d" / "diamond"
SOD = SUITE / "1-porous" / "SOD"
HARTREE_EV = 27.211386245988      # CODATA 2018 (mace.constants.HARTREE_TO_EV)


def put(src_dir: Path, dst_dir: Path, rename=None):
    """Every file of a suite folder into ``dst_dir`` (.xz unpacked); ``rename`` maps a name to another."""
    if not src_dir.is_dir():
        pytest.skip("the bundled example suite is not here")
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(src_dir.iterdir()):
        if not p.is_file():
            continue
        name = p.name[:-3] if p.name.endswith(".xz") else p.name
        data = lzma.decompress(p.read_bytes()) if p.name.endswith(".xz") else p.read_bytes()
        (dst_dir / (rename or {}).get(name, name)).write_bytes(data)
    return dst_dir


def suite_layout(root: Path, folders=("BAND", "DOSS", "PHONON_BAND", "PHONON_DOS")) -> Path:
    for f in folders:
        put(DIAMOND / f, root / "diamond" / f)
    return root / "diamond"


def mismatched_dos(mat: Path):
    """SOD's DOSS run in diamond's DOSS/ folder under diamond's names (the DOSS.DAT and its run's .out), so
    partner finds it by name and pair_check reads SOD's output (another formula)."""
    shutil.rmtree(mat / "DOSS")
    put(SOD / "DOSS", mat / "DOSS", {"SOD_doss.DOSS.DAT": "diamond_doss.DOSS.DAT", "SOD_doss.out": "diamond_doss.out",
                                     "SOD_doss.d3": "diamond_doss.d3"})


def set_fermi(out: Path, value: str):
    """A run output whose SCF prints ``value`` (Ha, CRYSTAL's E-format) as its Fermi energy instead of the
    -1.0 placeholder of a SPINLOCK run (the suite's diamond runs print -0.100E+01)."""
    text = out.read_text(errors="replace")
    assert "FERMI ENERGY              -0.100E+01" in text
    text = text.replace("FERMI ENERGY              -0.100E+01", "FERMI ENERGY              " + value)
    out.write_text(text.replace("EFERMI  -1.00000", "EFERMI  " + "%.5f" % float(value)))


def env_for(d: Path):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_PLOT_BACKEND")}
    (d / "home").mkdir(parents=True, exist_ok=True)
    (d / "site.toml").write_text("")
    env.update(HOME=str(d / "home"), XDG_CONFIG_HOME=str(d / "xdg"), MACE_SITE_CONFIG=str(d / "site.toml"),
               MPLBACKEND="Agg")
    return env


def figures(root: Path):
    return sorted(p.name for p in root.rglob("*") if p.is_file() and p.suffix in (".png", ".svg", ".pdf", ".html"))


def plotting(args, cwd: Path, home: Path):
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", *args], cwd=str(cwd),
                       env=env_for(home), capture_output=True, text=True, timeout=600)
    return p


# ------------------------------------------------------------------ the listed change's cases (round 63)

def plot_case(text, layout, cwd="BAND"):
    """The pin's call: ``text`` is mace plotting's arguments; ``layout`` "suite" (diamond's four folders),
    "mismatch" (SOD's DOSS run under diamond's names in DOSS/); ``cwd`` the folder of diamond's it runs in.
    Returns [exit status, the figures written, for each Warning: line whether it is pair_check's refusal]."""
    import tempfile
    root = Path(tempfile.mkdtemp(prefix="uxpair-"))
    try:
        mat = suite_layout(root / "s")
        if layout == "mismatch":
            mismatched_dos(mat)
        before = set(figures(root / "s"))
        p = plotting(shlex.split(text), mat / cwd, root)
        made = sorted(set(figures(root / "s")) - before)
        warns = [ln.strip() for ln in p.stdout.splitlines() if ln.strip().startswith("Warning:")]
        return [p.returncode, made, [w.endswith("not the same system") for w in warns]]
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------ the finder (results.partner)

def test_suite_band_and_doss_folders_pair(tmp_path):
    from mace.gui import results
    mat = suite_layout(tmp_path, ("BAND", "DOSS"))
    band, dos = mat / "BAND" / "diamond_band.BAND.DAT", mat / "DOSS" / "diamond_doss.DOSS.DAT"
    assert results.partner(band, "band") == dos
    assert results.partner(dos, "dos") == band
    r = results.pair_check(band, dos)
    # both suite runs are diamond (C), the same cell: no refusal, no cell warning
    assert r["error"] is None and not [w for w in r["warnings"] if w.startswith("The cells differ")], r


def test_phonon_folders_pair_and_never_with_an_electronic_half(tmp_path):
    from mace.gui import results
    mat = suite_layout(tmp_path)
    band, dos = mat / "PHONON_BAND" / "diamond_phonon_band.f25", mat / "PHONON_DOS" / "diamond_phonon_dos.f25"
    assert results.partner(band, "band") == dos
    assert results.partner(dos, "dos") == band
    for p, kind in ((band, "band"), (dos, "dos")):
        assert all(results.half_domain(c) == "phonon" for c in results.partners(p, kind))
    for p, kind in ((mat / "BAND" / "diamond_band.BAND.DAT", "band"), (mat / "DOSS" / "diamond_doss.DOSS.DAT", "dos")):
        assert all(results.half_domain(c) == "electronic" for c in results.partners(p, kind))
    # an electronic DOSS under a phonon DOS's name in PHONON_DOS/ is never the phonon band's partner
    (mat / "PHONON_DOS" / "diamond_phonon_dos.f25").unlink()
    shutil.copy(mat / "DOSS" / "diamond_doss.DOSS.DAT", mat / "PHONON_DOS" / "diamond_phonon_doss.DOSS.DAT")
    assert results.partner(band, "band") is None


def test_the_phonon_pair_passes_its_check(tmp_path):
    pytest.importorskip("ase")          # pair_check reads a phonon run's output formula through ase
    from mace.gui import results
    mat = suite_layout(tmp_path, ("PHONON_BAND", "PHONON_DOS"))
    # the supercells of the two .d12 files' SCELPHONO are the same: no refusal
    assert results.pair_check(mat / "PHONON_BAND" / "diamond_phonon_band.f25",
                              mat / "PHONON_DOS" / "diamond_phonon_dos.f25")["error"] is None


def test_a_same_folder_pair_wins_over_a_sibling_one(tmp_path):
    from mace.gui import results
    mat = suite_layout(tmp_path, ("BAND", "DOSS"))
    shutil.copy(mat / "DOSS" / "diamond_doss.DOSS.DAT", mat / "BAND" / "diamond_doss.DOSS.DAT")
    band = mat / "BAND" / "diamond_band.BAND.DAT"
    assert results.partner(band, "band") == mat / "BAND" / "diamond_doss.DOSS.DAT"
    assert results.partners(band, "band") == [mat / "BAND" / "diamond_doss.DOSS.DAT", mat / "DOSS" / "diamond_doss.DOSS.DAT"]


def _engine(tmp_path, dos_steps, band_step=4):
    wf = tmp_path / "workflow_outputs" / "wf_1"
    put(DIAMOND / "BAND", wf / f"step_{band_step:03d}_BAND" / "diamond")
    for n in dos_steps:
        put(DIAMOND / "DOSS", wf / f"step_{n:03d}_DOSS" / "diamond")
    if 5 in dos_steps:
        put(DIAMOND / "DOSS", wf / "step_005_DOSS" / "other")       # another material id's folder: never taken
    return wf


def test_engine_step_folders_pair(tmp_path):
    from mace.gui import results
    wf = _engine(tmp_path, [5])
    band = wf / "step_004_BAND" / "diamond" / "diamond_band.BAND.DAT"
    dos = wf / "step_005_DOSS" / "diamond" / "diamond_doss.DOSS.DAT"
    assert results.partner(band, "band") == dos
    assert results.partner(dos, "dos") == band
    assert results.pair_check(band, dos)["error"] is None


def test_engine_steps_take_the_nearest_later_then_the_nearest_earlier(tmp_path):
    from mace.gui import results
    wf = _engine(tmp_path, [3, 5, 7])
    band = wf / "step_004_BAND" / "diamond" / "diamond_band.BAND.DAT"
    got = [c.parent.parent.name for c in results.partners(band, "band")]
    assert got == ["step_005_DOSS", "step_007_DOSS", "step_003_DOSS"], got
    only = tmp_path / "only"
    wf2 = _engine(only, [3])
    assert results.partner(wf2 / "step_004_BAND" / "diamond" / "diamond_band.BAND.DAT", "band") == \
        wf2 / "step_003_DOSS" / "diamond" / "diamond_doss.DOSS.DAT"


def test_numbered_step_folders_pair_the_same_number_else_the_plain_one(tmp_path):
    from mace.gui import results
    run = tmp_path / "run"
    put(DIAMOND / "BAND", run / "1_diamond_band2")
    put(DIAMOND / "DOSS", run / "1_diamond_doss2")
    put(DIAMOND / "DOSS", run / "1_diamond_doss")
    band = run / "1_diamond_band2" / "diamond_band.BAND.DAT"
    assert results.partner(band, "band") == run / "1_diamond_doss2" / "diamond_doss.DOSS.DAT"
    shutil.rmtree(run / "1_diamond_doss2")
    assert results.partner(band, "band") == run / "1_diamond_doss" / "diamond_doss.DOSS.DAT"
    shutil.rmtree(run / "1_diamond_doss")
    put(DIAMOND / "DOSS", run / "1_diamond_doss3")          # another <n>: never
    assert results.partner(band, "band") is None


def test_a_mismatched_sibling_is_found_and_refused_by_its_formula(tmp_path):
    from mace.gui import results
    mat = suite_layout(tmp_path, ("BAND", "DOSS"))
    mismatched_dos(mat)
    band, dos = mat / "BAND" / "diamond_band.BAND.DAT", mat / "DOSS" / "diamond_doss.DOSS.DAT"
    assert results.partner(band, "band") == dos            # found (by name), so the refusal below is the check's
    r = results.pair_check(band, dos)
    # pair_check's formula refusal (its dimensionality one reads "... is 3D and ... 2D: not the same system")
    assert r["error"] and r["error"].endswith("not the same system") and "D and " not in r["error"], r["error"]


def _same_folder_shifted(tmp_path):
    """diamond's BAND and DOSS runs in one folder, the DOSS run's E_F 0.1 eV above the band run's: the band
    output prints -0.780E-01 Ha and the DOSS output -0.743E-01 Ha."""
    d = tmp_path / "x"
    put(DIAMOND / "BAND", d)
    put(DIAMOND / "DOSS", d)
    set_fermi(d / "diamond_band.out", "-0.780E-01")
    set_fermi(d / "diamond_doss.out", "-0.743E-01")
    return d


def test_a_same_folder_pair_whose_fermi_levels_differ_is_shifted_and_warned(tmp_path):
    from mace.gui import results
    d = _same_folder_shifted(tmp_path)
    band = d / "diamond_band.BAND.DAT"
    dos = results.partner(band, "band")
    assert dos == d / "diamond_doss.DOSS.DAT"
    r = results.pair_check(band, dos)
    # hand calculation: (-0.0743 - (-0.0780)) Ha x 27.211386 eV/Ha = 0.0037 x 27.211386 = +0.10068 eV, above
    # PAIR_FERMI_TOL_EV (0.05 eV, results.pair_check)
    assert r["error"] is None and r["dos_shift"] == pytest.approx(0.0037 * HARTREE_EV, abs=1e-6), r
    assert any(w.startswith("The Fermi levels differ by +0.101 eV") for w in r["warnings"]), r["warnings"]


# ------------------------------------------------------------------ mace plotting (subprocess, as a user runs it)

def test_band_dos_draws_a_found_sibling_partner(tmp_path):
    mat = suite_layout(tmp_path / "s", ("BAND", "DOSS"))
    p = plotting(["--band-dos", "diamond_band.BAND.DAT", "--format", "svg"], mat / "BAND", tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "diamond.BAND_DOS.svg" in figures(tmp_path / "s")


def test_band_dos_refuses_a_mismatched_sibling(tmp_path):
    mat = suite_layout(tmp_path / "s", ("BAND", "DOSS"))
    mismatched_dos(mat)
    p = plotting(["--band-dos", "diamond_band.BAND.DAT", "--format", "svg"], mat / "BAND", tmp_path)
    # exit 1 with the refusal, as --partner (mace/plotting/main.py main(): a figure not drawn)
    assert p.returncode == 2, p.stdout + p.stderr
    assert "not the same system" in p.stdout and "not the same system as diamond_doss.DOSS.DAT" in p.stderr
    assert not figures(tmp_path / "s")


def test_band_draws_the_combined_figure_by_default(tmp_path):
    mat = suite_layout(tmp_path / "s", ("BAND", "DOSS"))
    p = plotting(["--band", "BAND/diamond_band.BAND.DAT", "--format", "svg"], mat, tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert figures(tmp_path / "s") == ["diamond.BAND_DOS.svg"], figures(tmp_path / "s")
    assert (mat / "BAND" / "diamond.BAND_DOS.svg").is_file()           # where the bands figure would go


def test_no_band_dos_draws_the_bands_alone(tmp_path):
    mat = suite_layout(tmp_path / "s", ("BAND", "DOSS"))
    p = plotting(["--band", "BAND/diamond_band.BAND.DAT", "--no-band-dos", "--format", "svg"], mat, tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert figures(tmp_path / "s") == ["diamond.BANDS.svg"]


def test_band_with_a_mismatched_sibling_draws_the_bands_and_warns(tmp_path):
    mat = suite_layout(tmp_path / "s", ("BAND", "DOSS"))
    mismatched_dos(mat)
    p = plotting(["--band", "BAND/diamond_band.BAND.DAT", "--format", "svg"], mat, tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    warns = [ln.strip() for ln in p.stdout.splitlines() if ln.strip().startswith("Warning:")]
    assert len(warns) == 1 and warns[0].endswith("not the same system"), p.stdout
    assert figures(tmp_path / "s") == ["diamond.BANDS.svg"]


def test_band_in_a_folder_and_a_band_file_given_alone(tmp_path):
    mat = suite_layout(tmp_path / "s", ("BAND", "DOSS"))
    p = plotting(["--band", "--format", "svg"], mat / "BAND", tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert figures(tmp_path / "s") == ["diamond.BAND_DOS.svg"]
    (mat / "BAND" / "diamond.BAND_DOS.svg").unlink()
    p = plotting(["diamond_band.BAND.DAT", "--format", "svg"], mat / "BAND", tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert figures(tmp_path / "s") == ["diamond.BAND_DOS.svg"]


def test_band_shifts_a_same_folder_dos_onto_the_band_runs_fermi_level(tmp_path):
    d = _same_folder_shifted(tmp_path)
    p = plotting(["--band", "diamond_band.BAND.DAT", "--format", "svg"], d, tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "Warning: The Fermi levels differ by +0.101 eV" in p.stdout, p.stdout
    assert (d / "diamond.BAND_DOS.svg").is_file()


@pytest.mark.parametrize("other", [["--dos"], ["--band-dos"], ["--all"], []])
def test_no_band_dos_is_for_band(tmp_path, other):
    p = plotting([*other, "--no-band-dos"], tmp_path, tmp_path)
    assert p.returncode == 2 and "--no-band-dos is for --band" in p.stderr, p.stderr


def test_all_draws_each_figure_once(tmp_path):
    """--all keeps its entries: BAND draws the bands and BANDDOS the band + DOS figure, neither doubled. At the
    base, --all in the suite's BAND/ wrote diamond.BANDS.png/.svg only (the DOS was in DOSS/); with the sibling
    pair it also writes diamond.BAND_DOS (orchestrator decision on UX-PAIR's step-0 stop, option (a))."""
    mat = suite_layout(tmp_path / "s", ("BAND", "DOSS"))
    p = plotting(["--all"], mat / "BAND", tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert figures(tmp_path / "s") == ["diamond.BANDS.png", "diamond.BANDS.svg", "diamond.BAND_DOS.png",
                                       "diamond.BAND_DOS.svg"]
    same = tmp_path / "same"
    put(DIAMOND / "BAND", same)
    put(DIAMOND / "DOSS", same)
    p = plotting(["--all"], same, tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    # the base's output set for a same-folder pair (step 0 at c6fbd8d4)
    assert figures(same) == ["diamond.BANDS.png", "diamond.BANDS.svg", "diamond.BAND_DOS.png", "diamond.BAND_DOS.svg",
                             "diamond.DOSS.png", "diamond.DOSS.svg"]


def test_the_gallery_checks_a_found_pair(tmp_path):
    from mace.plotting import gallery
    mat = suite_layout(tmp_path, ("BAND", "DOSS"))
    band = mat / "BAND" / "diamond_band.BAND.DAT"
    pane = gallery.pane(band, "bandos")
    assert pane["error"] is None and pane["partner"] == str(mat / "DOSS" / "diamond_doss.DOSS.DAT")
    assert len(pane["panels"]) == 2
    mismatched_dos(mat)
    pane = gallery.pane(band, "bandos")
    assert len(pane["panels"]) == 1 and "partner" not in pane and pane["note"].endswith("not the same system"), pane


def test_the_export_of_a_bands_alone_figure_says_no_band_dos():
    from mace.gui import plots
    assert plots.command(Path("x_band.BAND.DAT"), "band", "svg") == "mace plotting --band x_band.BAND.DAT --no-band-dos --format svg"
    assert "--no-band-dos" not in plots.command(Path("x_band.BAND.DAT"), "bandos", "svg")
