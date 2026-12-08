"""Adapters for the P4-C3 listed-change pins (tests/data/listed_changes/P4-*.json, VER-*.json).

The pin loader calls ``call(text, *args, **kwargs)``; these functions turn that call into the extractor
method, the GUI Setup function or the run-card field the pin is about. Test-only; nothing in the
product imports this module.
"""
import os
import tempfile
from pathlib import Path


def _extractor():
    from mace.utils.property_extractor import CrystalPropertyExtractor
    x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
    x.run_derived = False
    return x


def energy_of(text, key):
    """``_extract_energy_properties(text)[key]`` (None when the key is absent)."""
    return _extractor()._extract_energy_properties(text).get(key)


def cycles_of(text, key):
    """The optimization and SCF cycle keys of ``text`` (None when the key is absent)."""
    x = _extractor()
    props = {**x._extract_geometry_optimization(text), **x._extract_computational_properties(text)}
    return props.get(key)


def label_of(text, key):
    """The Properties tab's label of ``key`` (``text`` is unused: the label is per key)."""
    from mace.properties import display
    return display.describe(key)["label"]


def kpath_dimensionality_of(text):
    """``mace.gui.setup._kpath_dimensionality`` of ``text`` saved as an output file."""
    from mace.gui import setup
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run.out"
        out.write_text(text)
        return setup._kpath_dimensionality(str(out))


def functional_of(text, deck):
    """``run_info.functional`` of an output ``text`` whose deck ``deck`` is beside it."""
    from mace.properties.defs import run_info
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run.out"
        out.write_text(text)
        out.with_suffix(".d12").write_text(deck)
        return run_info.functional(text, out)


def doss_beside_of(text, siblings, matches):
    """``_parent_dos_file`` of a BAND output (``text``) in ``BAND/`` with ``siblings`` folders beside it,
    ``matches`` of which hold ``run_doss.DOSS.DAT``: the matching folder's name, or None."""
    from mace.utils.property_extractor import CrystalPropertyExtractor
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        band = root / "BAND"
        band.mkdir()
        out = band / "run_band.out"
        out.write_text(text)
        for i in range(siblings):
            d = root / f"d{i:05d}"
            d.mkdir()
            if i >= siblings - matches:
                (d / "run_doss.DOSS.DAT").write_text("# DOSS\n")
        hit = CrystalPropertyExtractor._parent_dos_file(out)
        return None if hit is None else os.path.relpath(hit, root)
