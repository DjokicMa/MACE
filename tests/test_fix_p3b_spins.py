"""CRYSTAL decks with starting spins, the folder route and the config route (F3-70's spin half, F3-71, F3-73, F3-76,
F3-04's writer half).

Every CLI case runs ``mace_cli`` as a subprocess (``convert --batch --cif-dir`` with the hand-off's SP options, or
``opt2d12 --config-file``). V2: the distances asserted are computed here from the CIF's own lines or the
structure's own positions; the refusal text is the table's (``DISPERSION_FORM_REFUSED``).

1. ``O2_far2.cif`` (O₂, 1.21 Å, at z = 30.9 Å of a 60 Å cell) with ``--atomspin O=1`` as a MOLECULE deck: the two
   O are 1.21 Å apart (the hand-off box no longer cuts it); ``water_neg.cif`` (across the cell boundary) the same.
2. PB-D2's water (H at x = -0.757 Å) through ``handoff_in.spin_cell``: the CIF it writes holds the molecule whole.
3. ``opt2d12 --config-file '{"calculation_type": "SP", "dispersion_form": "D2"}'`` on an HSE06-D3 parent: no deck,
   the table's reason (D2 is grayed for HSE06 in the form; the config route now refuses it too).
4. A folder: one refused file (a non-collinear ``.mcif``) is that file's error and the others are written; a switch
   that names a site one CIF lacks is refused before the first deck, naming the file.
5. The spin route prints its one group line and not the "Space group mismatch" block about the CIF MACE wrote; the
   plain route keeps that block as it was.
"""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from test_fix_p3b_whole import DATA, MACE_CLI, TIMEOUT, _env, cif_bonds, crystal_deck

MCIF = REPO_ROOT / "tests" / "data" / "mcif"
NIO = MCIF / "NiO_afm.cif"
AFM = REPO_ROOT / "tests" / "data" / "crystal_mag" / "m117qm_cry_nio_afm_CRYSTAL_SP_symm_HSE06-D3_POB-TZVP-REV2.d12"
DIAMOND = REPO_ROOT / "examples" / "gui" / "structures" / "diamond.cif"
SPINS_GROUP = ("the deck uses R-3m (166), the group that keeps the starting spins; without them the CIF is Fm-3m "
               "(225)")
# the lines verify_and_reduce_to_asymmetric_unit prints for NiO_afm.cif (CIF 166, spglib 225) at M_P3, in order
MISMATCH_BLOCK = [
    "[WARN] ⚠️  WARNING: Space group mismatch!",
    "     CIF file specifies space group 166",
    "     spglib detects space group 225",
    "     Current tolerance: 1e-05",
    "     This could indicate:",
    "       - Tolerance issues (try different tolerance)",
    "       - Incorrect CIF space group assignment",
    "       - Non-standard atomic positions in CIF",
    "Options:",
    "  1: Try different tolerance values",
    "  2: Proceed with spglib space group 225",
    "  3: Use original CIF space group 166 (the CIF's own atom records)",
    "[WARN] Space group mismatch (CIF 166 vs spglib 225) - keeping the CIF space group and writing the CIF's own "
    "atom records.",
]


def molecule_atoms(deck):
    """(Z, (x, y, z) Å) of a MOLECULE deck's atoms."""
    lines = deck.splitlines()
    i = lines.index("MOLECULE")
    n = int(lines[i + 2].split()[0])
    return [(int(p[0]) % 100, tuple(float(v) for v in p[1:4])) for p in (l.split() for l in lines[i + 3:i + 3 + n])]


def o_bonds(atoms):
    return sorted(math.dist(p, q) for k, (z, p) in enumerate(atoms) for (y, q) in atoms[k + 1:] if 8 in (z, y))


# --- 1, 2: whole with starting spins ---------------------------------------------------------------------------------

def test_starting_spins_keep_a_far_molecule_whole(tmp_path):
    want = cif_bonds(DATA / "O2_far2.cif")
    assert want == pytest.approx([1.21], abs=1e-6)               # (0.5351667 - 0.515) × 60 Å
    p, deck = crystal_deck(tmp_path, DATA / "O2_far2.cif", "MOLECULE", "--atomspin", "O=1")
    assert p.returncode == 0 and deck is not None, p.stdout + p.stderr
    assert "ATOMSPIN" in deck.splitlines()
    assert o_bonds(molecule_atoms(deck)) == pytest.approx(want, abs=1e-5), deck


def test_starting_spins_keep_a_molecule_across_the_cell_boundary_whole(tmp_path):
    want = cif_bonds(DATA / "water_neg.cif")[:2]
    p, deck = crystal_deck(tmp_path, DATA / "water_neg.cif", "MOLECULE", "--atomspin", "O=1")
    assert p.returncode == 0 and deck is not None, p.stdout + p.stderr
    assert o_bonds(molecule_atoms(deck))[:2] == pytest.approx(want, abs=1e-5), deck


def test_the_handoff_box_keeps_a_molecule_at_negative_coordinates_whole(tmp_path):
    """PB-D2's case: water with an H at x = -0.757 Å handed to CRYSTAL (``handoff_in.spin_cell``, a molecule in
    P1): the fractions of the CIF it writes, times its box, give the molecule's own O-H bonds."""
    pytest.importorskip("ase", reason="spin_cell writes its CIF with ASE")
    pytest.importorskip("spglib", reason="spin_cell types the atoms with spglib")
    import numpy as np
    from mace.codes.crystal import handoff_in
    from mace.core.structure import Structure
    from mace.utils.cif_symbols import read_cif
    positions = [(0.0, 0.0, 0.1173), (0.7572, 0.0, -0.4692), (-0.7572, 0.0, -0.4692)]
    want = [math.dist(positions[0], positions[k]) for k in (1, 2)]       # 0.9578 Å by hand
    s = Structure.from_cell([8, 1, 1], positions, None, pbc=(False, False, False))
    cell = handoff_in.spin_cell(s, tmp_path, tol=1e-5, spins=False, child="SP", header=["# test"])
    atoms = read_cif(cell.cif_path)
    xyz = atoms.get_scaled_positions(wrap=False) @ np.asarray(atoms.cell[:])
    got = sorted(math.dist(xyz[0], xyz[k]) for k in (1, 2))
    assert got == pytest.approx(sorted(want), abs=1e-4), xyz


# --- 3: the config route refuses a grayed D3 form ----------------------------------------------------------------------

def test_a_d2_form_on_hse06_is_refused_on_the_config_route(tmp_path):
    from mace.codes.crystal.d12.d12_constants import DISPERSION_FORM_REFUSED
    work = tmp_path / "w"
    work.mkdir()
    shutil.copyfile(AFM, work / "parent.d12")
    (work / "cfg.json").write_text(json.dumps({"calculation_type": "SP", "dispersion_form": "D2"}))
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "opt2d12", "--d12-file", "parent.d12",
                        "--config-file", "cfg.json"], cwd=str(work), env=_env(tmp_path), capture_output=True,
                       text=True, timeout=TIMEOUT)
    assert p.returncode == 1, p.stdout + p.stderr
    assert DISPERSION_FORM_REFUSED[("D2", "HSE06")] in p.stdout + p.stderr, p.stdout + p.stderr
    assert sorted(x.name for x in work.glob("*.d12")) == ["parent.d12"]


# --- 4: the folder route ---------------------------------------------------------------------------------------------

def folder(tmp_path, files, *flags, name="run"):
    """``mace convert --batch --cif-dir <folder>`` on copies of ``files`` (3D SP options): (process, deck names)."""
    from test_fix_p3b_whole import _crystal_options
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the starting spins' symmetry comes from spglib")
    work = tmp_path / name
    work.mkdir()
    for f in files:
        shutil.copyfile(f, work / Path(f).name)
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--batch", "--cif-dir", str(work),
                        "--options-file", str(_crystal_options(tmp_path, "CRYSTAL")), *flags], cwd=str(work),
                       env=_env(tmp_path), capture_output=True, text=True, timeout=TIMEOUT)
    return p, sorted(d.name for d in work.glob("*.d12"))


def test_one_refused_file_does_not_end_a_folder(tmp_path):
    p, decks = folder(tmp_path, [NIO, MCIF / "NiO_afm_R-3m.mcif", MCIF / "noncollinear.mcif"])
    assert p.returncode == 0, p.stdout + p.stderr
    assert decks == ["NiO_afm_CRYSTAL_SP_symm_HSE06-D3_POB-TZVP-REV2.d12",
                     "NiO_afm_R-3m_CRYSTAL_SP_symm_HSE06-D3_POB-TZVP-REV2.d12"], p.stdout + p.stderr
    assert "noncollinear.mcif: its moments are not collinear" in p.stderr, p.stderr


def test_a_folder_of_refused_files_writes_nothing_and_says_so(tmp_path):
    p, decks = folder(tmp_path, [MCIF / "noncollinear.mcif"])
    assert p.returncode == 2 and not decks, p.stdout + p.stderr
    assert "noncollinear.mcif: its moments are not collinear" in p.stderr
    assert "No D12 file was written for the 1 CIF file(s) in" in p.stderr, p.stderr


def test_a_site_switch_is_checked_against_every_cif_before_the_first_deck(tmp_path):
    p, decks = folder(tmp_path, [NIO, DIAMOND], "--atomspin", "Ni1=1", "--atomspin", "Ni2=-1")
    assert p.returncode == 2 and not decks, p.stdout + p.stderr
    assert "diamond.cif: 'atomspin': the structure has no site Ni1 (its sites: C1)" in p.stderr, p.stderr


# --- 5: the console text ----------------------------------------------------------------------------------------------

def _block(text):
    lines = text.splitlines()
    return [x for x in lines if x in MISMATCH_BLOCK]


def test_the_spin_route_prints_no_mismatch_block_about_its_own_cif(tmp_path):
    p, decks = folder(tmp_path, [NIO], "--atomspin", "Ni1=1", "--atomspin", "Ni2=-1")
    assert p.returncode == 0 and len(decks) == 1, p.stdout + p.stderr
    out = p.stdout + p.stderr
    assert out.count(SPINS_GROUP) == 1, out
    assert "Space group mismatch" not in out and "Incorrect CIF space group assignment" not in out, out
    assert _block(p.stdout) == [] and "Use original CIF space group" not in out, out


def test_guard_the_plain_route_keeps_its_mismatch_block(tmp_path):
    """Green at M_P3: the plain route (no switch) on the same CIF prints the block as it did."""
    p, decks = folder(tmp_path, [NIO])
    assert p.returncode == 0 and len(decks) == 1, p.stdout + p.stderr
    assert _block(p.stderr)[:1] + _block(p.stdout) + _block(p.stderr)[1:] == MISMATCH_BLOCK, p.stdout + p.stderr
