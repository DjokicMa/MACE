"""Adapters for the P4-C5 listed-change pins (tests/data/listed_changes/P4-energy-display.json,
P4-facts-cycles.json, P4-text-runinfo.json): each takes an output's text, writes it to a scratch
folder as an .out and returns what the product reports for it, so a pin case is `call(text)`.
"""
import tempfile
from pathlib import Path


def _with_out(text, fn):
    with tempfile.TemporaryDirectory(prefix="p4c5-") as d:
        out = Path(d) / "run.out"
        out.write_text(text, encoding="utf-8")
        return fn(out)


def _r(value, digits):
    return None if value is None else round(value, digits)


def _card(out):
    from mace.gui import runinfo
    return runinfo.meta_job(path=str(out))


def runcard_energy(text):
    """The run card's energy fields (Hartree to 8 decimals, the source key and the label)."""
    m = _with_out(text, _card)
    return {"energy_au": _r(m.get("energy_au"), 8), "energy_plain_au": _r(m.get("energy_plain_au"), 8),
            "energy_source": m.get("energy_source"), "energy_label": m.get("energy_label")}


def runcard_dimensionality(text):
    """The run card's dimensionality word."""
    return _with_out(text, _card).get("dimensionality")


def _facts(out):
    from mace import codes
    return codes.get("crystal").facts(out)


def facts_energy(text):
    """``facts().energy_ev`` to 6 decimals."""
    return _r(_with_out(text, _facts).energy_ev, 6)


def facts_cycles(text):
    """``facts().scf_cycles``."""
    return _with_out(text, _facts).scf_cycles
