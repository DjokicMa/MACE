"""Adapters for FIX-PLOT's listed-change pins (tests/data/listed_changes/B16-spin-label.json,
PLOT-potc-fermi.json). A case's text is a repo path (a suite or fixture file, compressed or not:
it is staged with its run's files into a temporary folder) or "constructed:<name>"."""
import contextlib
import gzip
import io
import lzma
import os
import re
import tempfile
from pathlib import Path

from conftest import REPO_ROOT

DIAMOND_BAND = "examples/suite/2-dense-3d/diamond/BAND/diamond_band.BAND.DAT.xz"


def _plain(name):
    return re.sub(r"\.(xz|gz)$", "", name)


def stage(src, dest):
    """Copy ``src`` and the files of its run beside it (same stem: .d3, .out, ...) into ``dest``,
    decompressed; returns the staged copy of ``src``."""
    src, dest = Path(src), Path(dest)
    stem = _plain(src.name).split(".")[0]
    for f in src.parent.iterdir():
        if f.is_file() and f.name.split(".")[0] == stem:
            data = f.read_bytes()
            if f.name.endswith(".xz"):
                data = lzma.decompress(data)
            elif f.name.endswith(".gz"):
                data = gzip.decompress(data)
            (dest / _plain(f.name)).write_bytes(data)
    return dest / _plain(src.name)


def nspin1(dest):
    """The suite diamond's BAND.DAT reduced to its first spin block (header NSPIN 1): a run computed
    without spin, as CRYSTAL writes it (one block)."""
    path = stage(REPO_ROOT / DIAMOND_BAND, dest)
    lines = path.read_text().splitlines()
    end = next(i for i, ln in enumerate(lines) if ln.startswith("# EFERMI (HARTREE)"))
    lines[0] = lines[0].replace("NSPIN     2", "NSPIN     1")
    path.write_text("\n".join(lines[:end + 1]) + "\n")
    return path


def _spin_names(fig):
    return [t["name"] for t in fig["data"] if t.get("meta") == "key-spin"]


def _band_label(path):
    from mace.gui import results
    from mace.plotting import plotly_bands as PB
    ipb = results._plotters()[0]
    _E, B, _Eb, Bb, *_ = ipb.read_band_data(str(path))
    state, diff = ipb.spin_state(B, Bb)
    band = results.band_data(path)
    return {"state": state, "spin_identical": band["spin_identical"],
            "legend_key": _spin_names(PB.figure(band, None, {}, PB.opts_for())),
            # the matplotlib band figure keys no spin for one set of bands
            "mpl_key": None, "cli_line": ipb.spin_line(state, diff)}


def _dos_label(path):
    """The plotly DOS figure's Spin keys and the matplotlib DOS figure's (mace plotting --dos
    --backend matplotlib) with the line it prints."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from mace.gui import results
    from mace.plotting import plotly_bands as PB
    _ipb, ipd = results._plotters()
    dos = results.dos_data(path)
    state = "polarized" if dos["spin_polarized"] else "identical" if dos["spin_summed"] else "closed"
    saved, here, keep = [], os.getcwd(), (Figure.savefig, ipd.plt.close)
    Figure.savefig = lambda self, *a, **k: saved.append(self)
    ipd.plt.close = lambda *a, **k: None
    out = io.StringIO()
    try:
        os.chdir(path.parent)
        material = path.name.replace("_doss.DOSS.DAT", "")
        with contextlib.redirect_stdout(out):
            ipd.ipDOS(material, -10, 10, "total", formats="png", output_dir=str(path.parent))
    finally:
        os.chdir(here)
        Figure.savefig, ipd.plt.close = keep
    names = [t.get_text() for t in saved[-1].axes[0].get_legend().get_texts()]
    spin = names[names.index("Spin") + 1:names.index("Spin") + 3]
    matplotlib.pyplot.close("all")
    line = next((ln.strip() for ln in out.getvalue().splitlines() if ln.strip().startswith("Spin:")), None)
    return {"state": state, "spin_identical": dos["spin_summed"],
            "legend_key": _spin_names(PB.figure(None, dos, {}, PB.opts_for())),
            "mpl_key": [n for n in spin if n.startswith(("α", "spin"))], "cli_line": line}


def spin_label(text):
    """{"state", "spin_identical", "legend_key", "mpl_key", "cli_line"} of a band or DOS file: the spin
    state (ipBANDS_V2.spin_state; a DOS: polarized, identical when alpha + beta is drawn one-sided,
    closed for one block), the payload's flag, the plotly figure's Spin keys (the GUI's: bandfig.js
    builds the same), the matplotlib figure's Spin keys and the line the CLI prints."""
    with tempfile.TemporaryDirectory(prefix="fixplot-") as d:
        path = nspin1(Path(d)) if text == "constructed:nspin1" else stage(REPO_ROOT / text, Path(d))
        return _band_label(path) if path.name.endswith(".BAND.DAT") else _dos_label(path)


def _first_energy(text, kind):
    from mace.gui import results
    with tempfile.TemporaryDirectory(prefix="fixplot-") as d:
        path = stage(REPO_ROOT / text, Path(d))
        if kind == "band":
            return float(next(v for v in results.band_data(path)["up"][0] if v is not None)).hex()
        return float(results.dos_data(path)["energy"][0]).hex()


def band_energy(text):
    """The first energy (eV, float.hex) of a band file's GUI and mace plotting data (results.band_data,
    through ipBANDS_V2.read_band_data; a fort.25 through its DAT form, a phonon run's too)."""
    return _first_energy(text, "band")


def dos_energy(text):
    """The first energy (eV, float.hex) of a DOS file's data (results.dos_data, ipDOS_V2.read_doss_columns)."""
    return _first_energy(text, "dos")


def potc_fermi(text, potc_dat="# z V\n@ s0\n  0.00000   0.00000\n  1.00000   0.10000\n"):
    """Where both plotters put E_F on the vacuum scale for a POTC run whose output is ``text`` (its
    planar potential starts at 0, so maxV is E_F in eV): {"fermi_ev" (4 decimals), "same_in_bands"
    (ipBANDS_V2 and ipDOS_V2 agree), "source" ("output_fermi": the shared reader's value, else "the last
    FERMI ENERGY line")}."""
    from mace.constants import HARTREE_TO_EV
    from mace.gui import results
    from mace.codes.crystal.properties import fermi_level
    from test_gui_results import write_band
    ipb, ipd = results._plotters()
    with tempfile.TemporaryDirectory(prefix="fixplot-") as d:
        d = Path(d)
        path, _a, _b = write_band(d, stem="x_band")
        (d / "x_POTC.out").write_text(text)
        (d / "x_POTC.POTC.DAT").write_text(potc_dat)
        dat, out = str(d / "x_POTC.POTC.DAT"), str(d / "x_POTC.out")
        band_v = ipb.read_band_data(str(path), dat, out)[5]
        dos_v = ipd.vacuum_shift(dat, out)
        fo = fermi_level.output_fermi(out)
    shared = fo.known and abs(dos_v - fo.value_au * HARTREE_TO_EV) < 1e-4
    return {"fermi_ev": round(float(dos_v), 4), "same_in_bands": abs(band_v - dos_v) < 1e-12,
            "source": "output_fermi" if shared else "the last FERMI ENERGY line"}
