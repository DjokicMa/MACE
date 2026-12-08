"""FIX-W11e (1.1.7): the Fermi energy a workflow step takes when the workflow has more than one SCF of the
material, and the functionals the GUI's workflow builder offers a spin-orbit step.

- A step that needs E_F (TRANSPORT's chemical potentials, a DOSS window) takes it first from the SCF whose
  wavefunction it runs from and the BAND/DOSS rows run from that SCF (their prerequisite_calc_id), then
  from the rest of the workflow in the B17 order (Marcus, twentieth round, "TRANSPORT b"; REV-W11c
  finding 6). The cases are the W11e-fermi-scope pin's; these tests also check that opt2d3 reads the
  value the engine records.
- The builder's SOC step offers a Functional row choice, with D3 on or off, exactly when the SOC deck
  opt2d12 writes for it is taken (REV-W11c finding 5: bare PBE was offered, which the deck check
  refuses; mPW1PW91, PBESOL and the EXCHANGE/CORRELAT pairs were not, which it takes).
"""
from types import SimpleNamespace

import pytest

from listed_fix_w11e import fermi_scope

HBN_SP = "SP 3-slab-2d/hBN/SP/hBN_sp.out.xz"
HBN_BAND = ("BAND 3-slab-2d/hBN/BAND/hBN_band.out.xz from SP\n"
            "dat 3-slab-2d/hBN/BAND/hBN_band.BAND.DAT.xz")
# examples/suite/3-slab-2d/hBN/BAND/hBN_band.out line 149: "ENERGY RANGE (A.U.) ... EFERMI  -0.23963"
HBN_BAND_EF = -0.23963


def test_a_step_takes_its_own_scfs_doss_over_another_scfs_newer_band():
    r = fermi_scope("\n".join([HBN_SP, "SP2 3-slab-2d/graphene/SP/graphene_sp.out.xz wf",
                               "DOSS 3-slab-2d/graphene/DOSS/graphene_doss.out.xz from SP2",
                               "dat 3-slab-2d/graphene/DOSS/graphene_doss.DOSS.DAT.xz", HBN_BAND]))
    # examples/suite/3-slab-2d/graphene/DOSS/graphene_doss.out line 132:
    # "POSSIBLY CONDUCTING STATE - EFERMI(AU) -1.4951593E-01"
    assert r["engine"] == {"value_au": -0.14951593, "source": "graphene_doss.out", "tier": 0}
    assert r["opt2d3"]["value_au"] == r["engine"]["value_au"] != HBN_BAND_EF


def test_a_step_takes_its_own_scfs_value_over_another_scfs_band():
    r = fermi_scope("\n".join([HBN_SP, HBN_BAND, "SP2 3-slab-2d/graphene/SP/graphene_sp.out.xz wf"]))
    # examples/suite/3-slab-2d/graphene/SP/graphene_sp.out line 540 (the last SCF cycle):
    # "POSSIBLY CONDUCTING STATE - EFERMI(AU) -1.4951632E-01"
    assert r["engine"] == {"value_au": -0.14951632, "source": "graphene_sp.out", "tier": 1}
    assert r["opt2d3"] == {"value_au": -0.14951632, "note": ""}


def test_a_step_whose_own_scf_has_no_trusted_fermi_energy_falls_back_to_the_workflow():
    # diamond_sp.out is spin-locked: it prints no EFERMI (P6-W-fermi-source case diamond-locked-sp-doss)
    r = fermi_scope("\n".join([HBN_SP, HBN_BAND, "SP2 2-dense-3d/diamond/SP/diamond_sp.out.xz wf"]))
    assert r["engine"] == {"value_au": HBN_BAND_EF, "source": "hBN_band.out", "tier": 0}
    assert r["opt2d3"] == {"value_au": HBN_BAND_EF, "note": "from hBN_band.out (BAND/DOSS)"}


# ------------------------------------------------------------------ the SOC step's functionals
def _heads():
    from mace.codes.crystal.d12.d12_constants import FUNCTIONAL_CATEGORIES
    return [f for k, c in FUNCTIONAL_CATEGORIES.items() if k != "HF" for f in c["functionals"]]


@pytest.mark.parametrize("d3", [False, True], ids=["no-d3", "d3"])
def test_the_soc_menu_offers_exactly_what_the_soc_deck_takes(tmp_path, d3, capsys):
    """Every Functional row choice through `mace convert`'s SOC deck route (the writer and the 2c deck
    check opt2d12 uses too): a deck is written for each one the menu offers and for no other."""
    pytest.importorskip("ase", reason="CIF parsing needs ase")
    from mace.codes.crystal.d12 import NewCifToD12
    from mace.codes.crystal.d12.d12_constants import DEFAULT_TOLERANCES
    from test_soc_one_refusal import AGBR
    from mace.gui import workflow_build as WB
    heads = _heads()
    menu = set(WB.soc_functionals(heads, d3))
    src = tmp_path / "cifs"
    src.mkdir()
    (src / "AgBr.cif").write_text(AGBR)
    wrong = []
    for n, name in enumerate(heads):
        out = tmp_path / f"out{n}"
        opts = dict(dimensionality="CRYSTAL", calculation_type="SP", method="DFT", dft_functional=name,
                    use_dispersion=d3, is_spin_polarized=True, tolerances=DEFAULT_TOLERANCES, scf_method="DIIS",
                    symmetry_handling="CIF", basis_set_type="EXTERNAL", basis_set="full.basis.triplezeta",
                    soc=True)
        written, _ = NewCifToD12.process_cifs(str(src), opts, str(out), interactive=False)
        capsys.readouterr()
        if bool(written) != (name in menu):
            wrong.append(f"{name}: menu {'offers' if name in menu else 'leaves out'}, deck "
                         f"{'written' if written else 'refused'}")
    assert not wrong, wrong
    assert ("PBE" in menu) is d3 and "mPW1PW91" in menu and "PBESOL" in menu and "HSE06" not in menu


@pytest.mark.parametrize("functional,dispersion,error", [
    ("PBE", "No", True), ("PBE", "Yes", False), ("mPW1PW91", "No", False), ("mPW1PW91", "Yes", False),
    ("PBESOL", "No", False), ("PWGGA", "No", False), ("B97", "Yes", True)])
def test_the_soc_step_form_refuses_what_the_menu_leaves_out(functional, dispersion, error):
    from mace.gui import workflow_build as WB
    res = {"form": [{"id": "functional", "value": functional}, {"id": "dispersion", "value": dispersion}],
           "problems": []}
    WB.soc_problems(res, SimpleNamespace(soc_basis_problem=lambda i: None), 1)
    errs = [p["message"] for p in res["problems"] if p["severity"] == "error"]
    assert bool(errs) is error, errs
    assert (functional in WB.soc_functionals([functional], dispersion == "Yes")) is not error
