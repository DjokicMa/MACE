"""Adapters for the P4-C1a listed-change pins (tests/data/listed_changes/P4-text-gui.json,
P4-clean-steps.json): each takes the case text and returns the value the pin compares."""
import json


def out_dim(text):
    """The GUI's output dimensionality (``gui.structures._out_dimensionality``) of an output's text."""
    from mace.gui.structures import _out_dimensionality
    return _out_dimensionality(text.splitlines())


def clean_problem(spec):
    """The constructed spring problem of a case: a molecule (no periodic axes) of ``symbols`` at
    ``positions`` in Angstrom."""
    from ase import Atoms
    return Atoms(spec["symbols"], positions=spec["positions"], pbc=False)


def clean_steps(text):
    """The steps ``mace.preopt.clean.clean`` reports for the problem the JSON ``text`` describes
    (``symbols``, ``positions``, and ``kwargs`` passed to ``clean``). Clean needs ase, which CI's base
    test set does not install: without it the pin's cases are skipped, as every Clean test is."""
    import pytest
    pytest.importorskip("ase")
    from mace.preopt.clean import clean
    spec = json.loads(text)
    return clean(clean_problem(spec), **spec.get("kwargs", {}))["steps"]
