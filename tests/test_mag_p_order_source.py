"""MAG-p: a magnetic order on a source that is not a CIF (``mace convert --code qe --magnetic-order``), ``mace_cli`` as a
subprocess.

The study and its orderings take the source's material, not its file name: a finished run's material is its record's
(``material_id``), a hand-written input's the one ``material_id_from_file`` gives it, as a follow-up of either is
named (MAG-SPEC §5.2: the material token stays the structure's). At the base the file's stem (a run name) was taken as
the material and refused: "the material name ... cannot be written into a QE run name".
"""
import json
import shutil

import pytest

from helpers import REPO_ROOT
from test_cli_code_qe import child_env, mace

SUITE = REPO_ROOT / "examples" / "suite" / "qe" / "2-dense-3d" / "NiO" / "SP"
INPUTS = REPO_ROOT / "tests" / "data" / "mag_golden" / "inputs"


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="mace convert reads magnetic CIFs with ASE")


def _ferromagnetic(folder, material):
    """The one input written: in ``<material>/FM/``, named with the material, one Ni species with a positive start."""
    written = sorted(folder.rglob("*.pwi"))
    assert len(written) == 1, written
    pwi = written[0]
    assert pwi.parent.name == "FM" and pwi.parent.parent.name == material, pwi
    assert pwi.name.startswith(material + "_") and pwi.stem.endswith("_FM"), pwi.name
    text = pwi.read_text(encoding="utf-8")
    block = text.split("ATOMIC_SPECIES\n")[1].splitlines()
    species = [ln.split()[0] for ln in block[:next(i for i, ln in enumerate(block) if not ln.startswith("  "))]]
    assert sorted(species) == ["Ni", "O"], species
    at = "starting_magnetization(%d)" % (species.index("Ni") + 1)
    mag = [float(ln.split("=")[1]) for ln in text.splitlines() if ln.strip().startswith(at)]
    assert mag and mag[0] > 0
    assert json.loads(pwi.with_suffix(".mace.json").read_text(encoding="utf-8"))["material_id"] == material
    assert (folder / material / "magnetic_orderings.json").is_file()


def test_an_order_on_a_finished_run_takes_the_runs_material(tmp_path):
    env = child_env(tmp_path)
    run = tmp_path / "run"
    shutil.copytree(SUITE, run)
    stem = "NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04"
    material = json.loads((run / (stem + ".mace.json")).read_text(encoding="utf-8"))["material_id"]
    p = mace(env, "convert", "--code", "qe", "--batch", stem + ".pwo", "--output-dir", "fm", "--magnetic-order",
             "ferromagnetic", cwd=run)
    assert p.returncode == 0, p.stderr
    _ferromagnetic(run / "fm", material)


def test_an_order_on_a_hand_written_input_takes_its_material(tmp_path):
    from mace.core.identity import material_id_from_file
    env = child_env(tmp_path)
    w = tmp_path / "w"
    w.mkdir()
    shutil.copy(INPUTS / "NiO_scf_hand.pwi", w / "NiO_scf_hand.pwi")
    p = mace(env, "convert", "--code", "qe", "--batch", "NiO_scf_hand.pwi", "--output-dir", "fm", "--magnetic-order",
             "ferromagnetic", cwd=w)
    assert p.returncode == 0, p.stderr
    _ferromagnetic(w / "fm", material_id_from_file(str(w / "NiO_scf_hand.pwi")))
