"""Adapters for the P4-J listed-change pin (tests/data/listed_changes/P4-fermi.json): each writes the case
text (an excerpt of a suite output, its lines cited in the case's note) to a temporary ``.out`` and returns
the value the pin compares, in eV rounded to 6 decimals (None when there is none)."""
import contextlib
import io
import tempfile
from pathlib import Path

from mace.constants import HARTREE_TO_EV


def _on_output(text, read):
    with tempfile.TemporaryDirectory(prefix="p4fermi-") as d:
        p = Path(d) / "run.out"
        p.write_text(text)
        return read(p)


def _round(ev):
    return None if ev is None else round(float(ev), 6)


def stored_ev(text):
    """The stored fermi_energy_au of an extraction of the output (no database), in eV."""
    def read(p):
        from mace.utils.property_extractor import CrystalPropertyExtractor
        x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
        with contextlib.redirect_stdout(io.StringIO()):
            au = x.extract_all_properties(p).get("fermi_energy_au")
        return _round(None if au is None else au * HARTREE_TO_EV)
    return _on_output(text, read)


def gui_ev(text):
    """The GUI's E_F of the run (mace.gui.results._fermi_ev, the band + DOS pair check), in eV."""
    def read(p):
        from mace.gui.results import _fermi_ev
        return _round(_fermi_ev(p, p))
    return _on_output(text, read)


def label(text):
    """The Properties tab's plain label of the run's fermi_energy_au, the material's dimensionality as the
    output gives it ("E_F", or "HOMO" for a molecule)."""
    from mace.codes.crystal import dimensionality
    from mace.properties import display
    dim = dimensionality.from_text(text)[0]
    return display.describe("fermi_energy_au", dimensionality=dim)["label_plain"]
