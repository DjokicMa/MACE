"""FIX-W11d (1.1.7): a stand-in output carries the E_F its previews place E_F-relative ranges around.

The GUI builder's stand-in parents, the workflow projection's and the CLI planner's sample output end in
append_stand_in_fermi's block. Since the one Fermi reader (fermi_level.output_fermi) takes a valence-band
maximum only from a final edge block with a gap line, the block is an insulator's as CRYSTAL23 prints it,
whose TOP line is the one the stand-in always carried.
"""
import os
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

DECK = (REPO_ROOT / "tests" / "fixtures" / "phonopy_crystal" / "Si" / "parent.d12").read_text()


def _env():
    return {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM", "NO_COLOR")}


def test_a_stand_in_has_the_stand_in_fermi_energy(tmp_path):
    from mace.codes.crystal.d3.d3_interactive import trusted_fermi_au
    from mace.codes.crystal.properties.fermi_level import output_fermi
    from mace.gui.workflow_build import stand_in
    from mace.workflow.common.constants import STAND_IN_FERMI_AU
    out = stand_in(tmp_path / "parent", "Si", DECK)
    assert trusted_fermi_au(str(out))[0] == STAND_IN_FERMI_AU
    assert output_fermi(out).note == "E_F from the valence-band maximum of the final SCF"


def test_the_stand_in_block_is_crystal23s_insulator_block(tmp_path):
    from mace.workflow.dummy_file_creator import append_stand_in_fermi
    out = tmp_path / "x.out"
    out.write_text(" == SCF ENDED - CONVERGENCE ON ENERGY      E(AU) -1.0E+02 CYCLES   1\n")
    append_stand_in_fermi(out)
    assert out.read_text().splitlines()[-4:] == [
        " INSULATING STATE",
        " TOP OF VALENCE BANDS -    BAND      1; K    1; EIG -2.0000000E-01 AU",
        " BOTTOM OF VIRTUAL BANDS - BAND      2; K    1; EIG  1.0000000E-01 AU",
        " DIRECT ENERGY BAND GAP:   8.1634 eV"]


def test_the_other_readers_of_a_stand_in_read_what_they_read(tmp_path):
    """The band count (opt2d3's BAND bands around E_F), the parent's metal check (a spin-orbit deck) and
    the k choice (ORBITALS) read the stand-in as they read its bare TOP line."""
    from mace.codes.crystal.d3.d3_interactive import get_band_info_from_output
    from mace.codes.crystal.d12.soc_ecp import parent_metal_evidence
    from mace.gui.workflow_build import stand_in
    from mace.orbitals import kchoice
    out = stand_in(tmp_path / "parent", "Si", DECK)
    info = get_band_info_from_output(str(out))
    assert info["valence_bands"] == 1 and info["fermi_energy"] == -0.2
    assert parent_metal_evidence(out.read_text()) is None
    edges = kchoice.parse_band_edges(out.read_text())
    assert {e.edge for e in edges} <= {"VBM", "CBM"} and all(e.k_index == 1 for e in edges)


@pytest.mark.parametrize("route", ["projection", "planner"])
def test_the_projection_and_the_planner_sample_outputs_have_it(tmp_path, route):
    """The workflow projection's stand-in and the CLI planner's sample output for a TRANSPORT customization
    (planner._stand_in_fermi): opt2d3 places μ around E_F, with no absolute μ question."""
    from mace.codes.crystal.d3.d3_interactive import trusted_fermi_au
    from mace.workflow.common.constants import STAND_IN_FERMI_AU
    deck = tmp_path / "sample.d12"
    deck.write_text(DECK)
    if route == "projection":
        from mace.workflow.projection import _stand_in
        out = _stand_in(deck)
    else:
        from mace.workflow.dummy_file_creator import DummyFileCreator
        from mace.workflow.planner import _stand_in_fermi
        out = tmp_path / "sample.out"
        creator = DummyFileCreator()
        creator.create_dummy_out(out, creator.extract_d12_settings(deck))
        _stand_in_fermi(out)
        creator.create_dummy_f9(tmp_path / "sample.f9")
    assert trusted_fermi_au(str(out))[0] == STAND_IN_FERMI_AU
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "opt2d3", "--input", str(out),
                        "--calc-type", "TRANSPORT"], cwd=str(tmp_path), input="\n" * 40, capture_output=True,
                       text=True, env=dict(_env(), MACE_NO_BANNER="1"), timeout=180)
    both = r.stdout + r.stderr
    assert r.returncode == 0, both[-3000:]
    assert "(eV, absolute)" not in both and "No trustworthy Fermi energy" not in both, both[-3000:]
    (d3,) = tmp_path.glob("*_transport.d3")
    assert "MURANGE" in d3.read_text().splitlines()
