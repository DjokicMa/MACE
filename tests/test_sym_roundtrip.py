"""code x setting: the input each code gets for a CIF, read back, is the CIF's structure.

Each case writes the input through ``mace convert`` as a subprocess, reads it back with that code's own
reader (the GUI's deck reader for CRYSTAL; ase's ``espresso-in`` for Quantum ESPRESSO; the atom count of
the LAMMPS data file over the supercell its header names) and compares it with the CIF's atoms by the
CIF's own operators (S6 of ``tests/test_cif_setting_reader.py``; a file without operators against its
twin that lists them). The comparison is of structures, not of frames: per atom its element and its
neighbor distances (``fingerprint``), so a deck in the standard setting equals a CIF in another one.

The 2D, 1D and 0D rows (``test_crystal_low_dimension``) write decks without symmetry (group 1) from CIFs that
have symmetry: the GUI's deck reader expands SLAB, POLYMER and MOLECULE decks in group 1 only.
"""
import re
import shutil

import pytest

pytest.importorskip("ase", reason="CIF reading needs ase")
pytest.importorskip("spglib", reason="the setting of a space group is read with spglib")

from helpers import mace_env, run_mace  # noqa: E402
from test_cif_setting_reader import DATA, EXPECTED, fingerprint, truth  # noqa: E402
from test_cif_settings import CONFIG, options  # noqa: E402

#: (CIF, the file whose own operators give its atoms)
CASES = [("pnma_std_ops", "pnma_std_ops"), ("pbnm_ops", "pbnm_ops"), ("pbnm_noops", "pbnm_ops"),
         ("p21n_noops", "p21n_ops"), ("p1121b_c_noops", "p1121b_c_ops"), ("i2a_noops", "i2a_ops"),
         ("calcite_R_noops", "calcite_R_ops"), ("calcite_rev", "calcite_rev"),
         ("spinel_o1_noops", "spinel_o1_ops"), ("spinel_o2_noops", "spinel_o2_ops"),
         ("n3_supercell", "n3_supercell"), ("n2_c4mmm", "n2_c4mmm"), ("pm1_quarter", "pm1_quarter")]


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    """One environment for the module: the pseudopotential set is unpacked once, inside it."""
    tmp = tmp_path_factory.mktemp("roundtrip")
    env = mace_env(tmp, XDG_DATA_HOME=str(tmp / "data"), MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"),
                   MACE_CONFIG_DIR=str(tmp / "config"))
    return tmp, env


def folder_for(box, code, name):
    tmp, env = box
    folder = tmp / f"{code}-{name}"
    folder.mkdir()
    shutil.copy(DATA / f"{name}.cif", folder)
    return folder, env


def per_cell(atoms):
    """The fingerprint as a set and the atoms per volume: equal for a structure and its supercells."""
    return set(fingerprint(*atoms))


@pytest.mark.parametrize("name, source", CASES)
def test_crystal(box, name, source):
    from mace.gui import structures
    folder, env = folder_for(box, "crystal", name)
    proc = run_mace("convert", "--batch", "--options-file", options(folder), cwd=folder, env=env, stdin=None)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = structures.read_d12(next(folder.glob("*.d12")))
    import numpy as np
    from ase.geometry import cell_to_cellpar
    got = (list(cell_to_cellpar(np.array(payload["cell"]))),
           [(s, tuple(p)) for s, p in zip(payload["symbols"], payload["frac"])])
    want = truth(source)
    assert len(got[1]) == len(want[1]) == EXPECTED[source]["atoms"], EXPECTED[source]["count_source"]
    assert fingerprint(*got) == fingerprint(*want)


@pytest.mark.parametrize("name, source", CASES)
def test_quantum_espresso(box, name, source):
    import ase.io
    folder, env = folder_for(box, "qe", name)
    proc = run_mace("convert", "--code", "qe", "--batch", f"{name}.cif", cwd=folder, env=env, stdin=None)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    atoms = ase.io.read(next(folder.glob("*.pwi")), format="espresso-in")
    got = (list(atoms.cell.cellpar()), [(s, tuple(p)) for s, p in zip(atoms.get_chemical_symbols(),
                                                                       atoms.get_scaled_positions())])
    want = truth(source)
    # the input holds a primitive or a conventional cell of the same crystal: the same atoms per volume
    assert abs(len(got[1]) / atoms.get_volume() - len(want[1]) / _volume(want[0])) < 1e-6
    assert per_cell(got) == per_cell(want)


@pytest.mark.parametrize("name, source", CASES)
def test_lammps(box, name, source):
    folder, env = folder_for(box, "lammps", name)
    proc = run_mace("convert", "--code", "lammps", "--batch", f"{name}.cif", cwd=folder, env=env, stdin=None)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    head = next(folder.glob("*.data")).read_text()[:600]
    atoms = int(re.search(r"(\d+) atoms", head).group(1))
    cells = re.search(r"supercell (\d+) (\d+) (\d+)", head)
    copies = 1
    for n in (cells.groups() if cells else ()):
        copies *= int(n)
    assert atoms == EXPECTED[source]["atoms"] * copies, EXPECTED[source]["count_source"]


@pytest.mark.parametrize("code, extra", [("qe", ()), ("lammps", ())])
def test_a_refused_file_is_refused_for_every_code(box, code, extra):
    """The P b n m records with no symbol: no input is written and the reader's sentence is shown."""
    folder, env = folder_for(box, f"{code}-refused", "pbnm_nosymbol")
    proc = run_mace("convert", "--code", code, "--batch", "pbnm_nosymbol.cif", cwd=folder, env=env, stdin=None)
    out = proc.stdout + proc.stderr
    assert proc.returncode != 0 and not list(folder.glob("*.pwi")) and not list(folder.glob("*.data"))
    assert "these coordinates fit P b n m and P n a m, not P n m a" in out
    assert "Traceback" not in out, "the refusal must be shown as a refusal, not as a traceback"


LOW = [("mol_cno", dict(dimensionality="MOLECULE", low_dim_symmetry="NONE"), 24, (False, False, False)),
       ("mol_oh2", dict(dimensionality="MOLECULE", low_dim_symmetry="NONE"), 3, (False, False, False)),
       # the default: the deck in the molecule's point group (D_2h: 3 records of 24; C_2v: 2 of 3), read back whole
       ("mol_cno", dict(dimensionality="MOLECULE"), 24, None),
       ("mol_oh2", dict(dimensionality="MOLECULE"), 3, None),
       ("l11_ok", dict(dimensionality="SLAB", layer_group=1), 6, (True, True, False)),
       ("rod3", dict(dimensionality="POLYMER", rod_group=1), 6, (True, False, False))]


@pytest.mark.parametrize("name, changes, count, periodic", LOW)
def test_crystal_low_dimension(box, name, changes, count, periodic):
    """A deck without symmetry of a CIF that has it, read back by the GUI's deck reader, is the CIF's
    structure: every atom (the counts by hand: 3 sites x 8 images, 1 + 2, 3 x 2, 3 x 2), each where the
    CIF's own operators put it, up to one common shift along the directions that are not periodic."""
    import test_low_dim_symmetry as low
    from mace.gui import structures
    tmp, env = box
    folder = tmp / (f"crystal-low-{name}" + ("-group" if periodic is None else ""))
    folder.mkdir()
    shutil.copy(low.DATA / f"{name}.cif", folder)
    proc = run_mace("convert", "--batch", "--options-file", options(folder, **changes), cwd=folder, env=env,
                    stdin=None)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    deck = next(folder.glob("*.d12"))
    atoms, _group = structures.d12_atoms(deck)
    if periodic is None:
        # a deck in a point group above 1 lists fewer records than atoms and is on CRYSTAL's axes: the
        # molecule read back is the CIF's up to a rigid move (the same distances between the same elements)
        lines = deck.read_text().splitlines()
        assert lines[1] == "MOLECULE" and int(lines[2]) > 1 and int(lines[3]) < count
        want = {"mol_cno": low.MOL_CNO, "mol_oh2": low.MOL_OH2}[name]
        assert len(atoms) == len(want) == count

        def spread(rows):
            return sorted((min(a[0], b[0]), max(a[0], b[0]),
                           round(sum((a[k] - b[k]) ** 2 for k in (1, 2, 3)) ** 0.5, 5))
                          for i, a in enumerate(rows) for b in rows[i + 1:])
        assert spread([(int(z),) + tuple(p) for z, p in zip(atoms.numbers, atoms.positions.tolist())]) == spread(want)
        return
    frac, cart = atoms.get_scaled_positions(wrap=False), atoms.positions
    got = [(int(z),) + tuple(float(frac[i][k]) if periodic[k] else float(cart[i][k]) for k in range(3))
           for i, z in enumerate(atoms.numbers)]
    want = {"mol_cno": low.MOL_CNO, "mol_oh2": low.MOL_OH2, "l11_ok": low.SLAB11, "rod3": low.CHAIN}[name]
    assert len(got) == len(want) == count
    assert low.same_up_to_a_shift(got, want, periodic)


def _volume(cellpar):
    from test_cif_setting_reader import cell_rows
    r = cell_rows(cellpar)
    return abs(r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
               - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
               + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]))


assert CONFIG.is_file()
