"""Adapter for tests/data/listed_changes/PV-1.json to PV-4.json (CRYSTAL17 reading fixes).

`charge_potential(text)`: what the property extractor's CHARGE+POTENTIAL reader takes from an output whose
text is ``text`` (ECH3/POT3 recognized, the grid, the computed properties); {} when it is not read as one.

`initial_cell(text)`: the crystallographic cell parameters the extractor's initial-geometry reader takes
from the head of an output whose text is ``text``.

`dielectric_sum(text)` (PV-3), `gruneisen(text)` (PV-4): the FREQ and QHA readers' tables, below.
"""
import contextlib
import io
from pathlib import Path

CHARGE_KEYS = ("chargepot_has_ech3", "chargepot_has_pot3", "chargepot_grid_dims", "chargepot_computed_properties")


def _extractor():
    from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor
    return CrystalPropertyExtractor(enable_tracking=False)


def charge_potential(text):
    with contextlib.redirect_stdout(io.StringIO()):
        got = _extractor()._extract_charge_potential_properties(text, Path("no-such-folder") / "run.out")
    return {k: got[k] for k in CHARGE_KEYS if k in got}


def initial_cell(text):
    with contextlib.redirect_stdout(io.StringIO()):
        got = _extractor()._extract_initial_geometry(text)
    return {k: v for k, v in sorted(got.items()) if k.startswith("crystallographic_")}


def dielectric_sum(text):
    """The vibrational contributions' sum tensor the Born-charge reader takes from ``text`` (3 rows), or None."""
    from mace.elastic import born
    return born.vibrational_sum(text)


def gruneisen(text):
    """What the QHA reader takes from ``text`` as CRYSTAL's Grueneisen-model table: its columns, row count and
    first and last rows (in column order), or None."""
    from mace.elastic import qha
    g = qha.gruneisen_table(text)
    if g is None:
        return None
    keys = list(g)
    return {"columns": keys, "rows": len(g[keys[0]]), "first": [g[k][0] for k in keys], "last": [g[k][-1] for k in keys]}
