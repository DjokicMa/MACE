"""A later OPT step's D3 form and gCP choice reach the deck the engine writes.

A plan step may carry ``dispersion_form`` (D3BJ, D3ZERO, ...) and ``gcp`` (GCPAUTO, NONE), the keys opt2d12's own
dispersion-form and gCP questions record. ``WorkflowEngine._build_numbered_calc_config`` copies them into the
config it hands CRYSTALOptToD12 (``--config-file``), which copies every config key into its options; before, the
config held only the type and the optimization settings, so the deck kept the parent's DFTD3 form and wrote no
GCPAUTO.

Cases: the config of an OPT2 step with each key (the script not run), and the real CRYSTALOptToD12 on the committed
diamond B3LYP-D3 run (``tests/data/existing_calcs/dia_opt.{d12,out}``): D3ZERO writes CRYSTAL's zero-damping block
``DFTD3`` / ``VERSION`` / ``3`` / ``END`` (CRYSTAL23 manual p. 152: VERSION "(3) D3 with zero-damping";
``d12_constants.DISPERSION_FORMS``), and GCPAUTO after a ``BASISSET POB-TZVP`` deck writes the ``GCPAUTO`` line
(manual pp. 155-157: POB-TZVP is one of the hybrid functionals' gCP basis sets). A plan step without either key
hands the same config as before.
"""
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from test_numbered_calc_keeps_parent_method import DECK, _engine, _numbered, _only_deck

DIA = REPO_ROOT / "tests" / "data" / "existing_calcs" / "dia_opt"
OPT2 = {"calculation_type": "OPT", "optimization_type": "FULLOPTG", "inherit_settings": True}


@pytest.mark.parametrize("extra", [{"dispersion_form": "D3ZERO"}, {"gcp": "GCPAUTO"},
                                   {"dispersion_form": "D2", "gcp": "NONE"}])
def test_the_step_keys_reach_the_config(tmp_path, extra):
    eng = _engine(tmp_path, DECK.format(ham="DFT\nSPIN\nB3LYP-D3\nENDDFT"), "dummy\n",
                  {"OPT2_2": dict(OPT2, **extra)})
    cfg = _numbered(eng, "OPT2")["config"]
    assert {k: cfg[k] for k in extra} == extra
    assert cfg["calculation_type"] == "OPT"


def test_a_step_without_them_hands_the_same_config(tmp_path):
    eng = _engine(tmp_path, DECK.format(ham="DFT\nSPIN\nB3LYP-D3\nENDDFT"), "dummy\n", {"OPT2_2": dict(OPT2)})
    cfg = _numbered(eng, "OPT2")["config"] or {}
    assert "dispersion_form" not in cfg and "gcp" not in cfg       # opt2d12 keeps the parent's


def _internal_basis(d12):
    """The diamond deck with its explicit basis block (``6 8`` ... ``99 0``/``END``) replaced by ``BASISSET``
    ``POB-TZVP`` (the geometry, DFT block and SCF settings unchanged)."""
    lines = d12.splitlines()
    i = lines.index("6 8")
    j = lines.index("99 0")
    return "\n".join(lines[:i] + ["BASISSET", "POB-TZVP"] + lines[j + 2:]) + "\n"


def _deck(tmp_path, d12, extra):
    eng = _engine(tmp_path, d12, DIA.with_suffix(".out").read_text(), {"OPT2_2": dict(OPT2, **extra)})
    return _only_deck(_numbered(eng, "OPT2", True))[1].splitlines()


def test_d3zero_writes_the_zero_damping_block(tmp_path):
    body = _deck(tmp_path, DIA.with_suffix(".d12").read_text(), {"dispersion_form": "D3ZERO"})
    i = body.index("DFTD3")
    assert body[i:i + 4] == ["DFTD3", "VERSION", "3", "END"], body


def test_gcpauto_writes_its_line(tmp_path):
    body = _deck(tmp_path, _internal_basis(DIA.with_suffix(".d12").read_text()), {"gcp": "GCPAUTO"})
    assert "GCPAUTO" in body, body
    assert body.index("GCPAUTO") > body.index("ENDDFT")      # after the DFT block (manual pp. 156-157)
