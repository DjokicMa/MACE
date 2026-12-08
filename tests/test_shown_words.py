"""What the Database view, the calculation pages and the plots show for a few stored values, and the CLI's figures
in the same words (no browser):

* an effective mass's unit is shown as mₑ, its stored unit key ``m_e`` unchanged;
* the classification gap's source in words, and a Fermi level note's ``E_F`` as "Fermi energy" (stored text unchanged);
* the y axis of a transport plot whose quantity's label is longer than a plot at 1280x800 holds: a short title with
  its unit (the label stays the plot's subtitle), the same in ``mace plotting --transport``;
* an IR spectrum whose drawn curve is zero everywhere (diamond: no IR-active mode) says so, in the GUI's spectrum
  answer and under the CLI's figure.

Real files: the example suite's diamond (TRANSPORT, FREQ)."""
import lzma
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

SUITE = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"
ZERO_IR = "Every IR intensity in this spectrum is zero"


def _unpacked(tmp_path, folder):
    """The suite folder's files, the .xz ones unpacked, in tmp_path."""
    if not (SUITE / folder).is_dir():
        pytest.skip("examples/suite not present")
    for f in (SUITE / folder).iterdir():
        name = f.name[:-3] if f.name.endswith(".xz") else f.name
        (tmp_path / name).write_bytes(lzma.decompress(f.read_bytes()) if f.name.endswith(".xz") else f.read_bytes())
    return tmp_path


def _row(name, value=None, text=None):
    from mace.properties import rows
    return rows.row(name, value, text, None, None, None, None, {}, False, None)


# ---------------------------------------------------------------- an effective mass's unit
def test_an_effective_mass_shows_the_electron_mass_symbol_and_stores_m_e():
    from mace.properties import display
    r = _row("effective_mass_hole_mc", 1.603)
    assert (r["unit"], r["unit_text"], r["display"]) == ("m_e", "mₑ", "1.603")
    assert display.unit_text("m_e") == "mₑ"


# ---------------------------------------------------------------- stored words on a calculation page
def test_the_gap_source_and_a_fermi_note_read_in_words_with_their_stored_text_unchanged():
    r = _row("classification_gap_source", text="band_structure")
    assert (r["value"], r["display"]) == ("band_structure", "Band structure")
    assert _row("classification_gap_source", text="scf")["display"] == "SCF"
    note = "E_F derived: CRYSTAL wrote none (-1.0: the SCF ended with its spins locked, SPINLOCK); the top"
    r = _row("fermi_energy_note", text=note)
    assert r["value"] == note
    assert r["display"] == "Fermi energy derived: CRYSTAL wrote none (-1.0: the SCF ended with its spins locked, SPINLOCK); the top"
    r = _row("fermi_energy_note", text="CRYSTAL wrote no Fermi level (-1.0, SPINLOCK) and x: E_F is not known")
    assert r["display"] == "CRYSTAL wrote no Fermi level (-1.0, SPINLOCK) and x: the Fermi energy is not known"


# ---------------------------------------------------------------- the transport plots' y axis
SHORT = {"KAPPA": "Thermal coefficient κ<sub>0</sub> (W m<sup>−1</sup> K<sup>−1</sup>)",
         "kappa_e": "Thermal conductivity κ<sub>e</sub> (W m<sup>−1</sup> K<sup>−1</sup>)",
         "SIGMAS": "σS (SIGMAS.dat) (A m<sup>−1</sup> K<sup>−1</sup>)",
         "TDF": "TDF (ħ<sup>−2</sup> eV fs Å<sup>−1</sup>)"}


def test_a_long_transport_label_gives_the_y_axis_a_short_title_with_its_unit(tmp_path):
    from mace.utils import transport_plot as T
    path = _unpacked(tmp_path, "TRANSPORT") / "diamond_transport.KAPPA.DAT"
    for q, want in SHORT.items():
        d = T.quantity_data(path, q)
        assert T.y_title(d) == want, q
        assert d["label"] == T.QUANTITIES[q]["label"], q                  # the subtitle keeps the whole label
    d = T.quantity_data(path, "SEEBECK")
    assert T.y_title(d) == "Seebeck coefficient S (µV K<sup>−1</sup>)" and d["axis"] == d["label"]


def test_the_cli_transport_figure_has_the_same_y_title(tmp_path):
    (tmp_path / "in").mkdir()
    path = _unpacked(tmp_path / "in", "TRANSPORT")
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "plotting", "--transport",
                        str(path / "diamond_transport.KAPPA.DAT"), "--quantity", "kappa", "--format", "svg",
                        "-o", str(tmp_path / "out")], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    svg = next((tmp_path / "out").glob("*.svg")).read_text()
    # matplotlib keeps each text as a comment beside its glyphs: the y label is the GUI's title in mathtext
    assert "Thermal coefficient κ$_{\\mathregular{0}}$" in svg, [x for x in svg.split("<!--") if "κ" in x][:5]
    assert "KAPPA.dat, the manual" not in svg


# ---------------------------------------------------------------- an IR spectrum that is zero everywhere
def test_an_ir_spectrum_whose_absorbance_is_zero_says_so_in_the_gui_and_the_cli(tmp_path):
    from mace.gui import spectra
    from mace.plotting.handlers import spectra_api as api
    (tmp_path / "in").mkdir()
    path = _unpacked(tmp_path / "in", "FREQ")
    ir = path / "diamond_freq_IRSPEC.DAT"
    got = spectra.read(ir)
    # the absorbances are zero, the reflectances are not (CRYSTAL's IRSPEC.DAT columns 3-9)
    assert got["zero_note"] == ZERO_IR and got["zero_columns"][:4] == ["absorbance", "absorbance_classical",
                                                                       "absorbance_rayleigh_1", "absorbance_rayleigh_2"]
    assert not [c for c in got["zero_columns"] if c.startswith("reflectance")], got["zero_columns"]
    data = api.read_spectrum(str(ir))
    assert api.zero_note(data, "ir", [2]) == ZERO_IR and api.zero_note(data, "ir", [6]) is None
    # Raman: diamond's mode is Raman active, so no note
    ram = spectra.read(path / "diamond_freq_RAMSPEC.DAT")
    assert "total" not in ram["zero_columns"]
    assert api.zero_note(api.read_spectrum(str(path / "diamond_freq_RAMSPEC.DAT")), "raman", [1]) is None
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "plotting", "--ir", str(ir),
                        "--format", "svg", "-o", str(tmp_path / "out")], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert f"Note: {ZERO_IR}" in p.stdout, p.stdout
    svg = next((tmp_path / "out").glob("*.svg")).read_text()
    assert ZERO_IR in svg
