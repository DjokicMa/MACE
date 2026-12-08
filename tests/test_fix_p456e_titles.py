"""FIX-P456e (e2), F456-54 and F456-182: under a broken RDKit, Attach group, Replace fragment and Adsorbate on a surface
refuse under their own titles.

Both kinds embed their new fragment with ``molecule.from_smiles``, whose own ``deps.require("rdkit", ...)`` named
"Molecule from SMILES" in the refusal (FIX-P3f's routed row). Run through ``mace_cli`` with FIX-P3f's broken-package
finder (``tests/data/import_break``: an import of a name in ``MACE_TEST_BREAK`` raises ``ImportError`` while
``find_spec`` still finds it), as ``tests/test_fix_p3f_builder.py`` runs ``enumerate.groups``.

Sources (V2): BK81's sentence and the titles from the manifest (``test_fix_p3f_builder``'s ``MISSING`` and
``title``); benzene as there (atoms 7-12 are the H).
"""
import pytest

from test_fix_p3f_builder import assert_refused, benzene_xyz, mace


@pytest.mark.parametrize("kind_id, args", [
    ("fragment.attach", ["--attach-atom", "7", "--attach-with", "smiles", "--attach-smiles", "[*]C"]),
    ("fragment.swap", ["--swap-atoms", "7", "--swap-with", "smiles", "--swap-smiles", "[*]F"]),
])
def test_a_broken_rdkit_refuses_the_fragment_kinds_under_their_own_titles(tmp_path, kind_id, args):
    pytest.importorskip("ase")                         # the CLI reads the structure with ase
    pytest.importorskip("rdkit")                       # broken, not missing: a missing one is refused before
    (tmp_path / "bz.xyz").write_text(benzene_xyz())
    r = mace(tmp_path, "build", "run", kind_id, "--input", "bz.xyz", *args, "--no-input", "--out", "o.extxyz",
             broken="rdkit")
    assert_refused(r, kind_id, "rdkit")
    lines = [x for x in r.stderr.splitlines() if x.startswith("mace build run: ")]
    assert not any("Molecule from SMILES" in x for x in lines), lines      # the log line may name the helper
    assert not (tmp_path / "o.extxyz").exists()


def test_a_broken_rdkit_refuses_the_adsorbate_under_its_own_title(tmp_path):
    """F456-182 (PB-T3b's T3B-3): ``surface.adsorbate`` embeds its molecule with ``molecule.from_smiles`` too (a
    molecule, CO: one atom such as O is placed without RDKit since R456-D-10)."""
    pytest.importorskip("ase")
    pytest.importorskip("rdkit")
    pytest.importorskip("pymatgen.analysis.adsorption")       # the site finder runs before the molecule
    from ase.build import mx2
    from ase.io import write
    layer = mx2("MoS2")
    layer.center(vacuum=0, axis=2)
    layer.pbc = (True, True, False)
    write(str(tmp_path / "l.extxyz"), layer, format="extxyz")
    r = mace(tmp_path, "build", "run", "surface.adsorbate", "--input", "l.extxyz", "--adsorbate-molecule", "CO",
             "--no-input", "--out", "a.extxyz", broken="rdkit")
    assert_refused(r, "surface.adsorbate", "rdkit")
    assert not (tmp_path / "a.extxyz").exists()
