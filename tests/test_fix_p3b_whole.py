"""A molecule or layer that crosses the CIF cell boundary is written whole (F3-70, the half new in 1.1.7).

Every case on a code runs ``mace_cli convert --code qe|lammps --batch`` as a subprocess. The CIFs are
``tests/data/whole/`` (its README says where each comes from). V2: every distance asserted is computed here, by
hand, from the CIF's own lines (cell lengths and fractions, minimum image), never by the code under test.

1. ``water_neg.cif`` (water on the cell origin: O at fractional z 0.008, both H at 0.969) on QE and LAMMPS: the
   two O-H bonds are the CIF's own 0.958 Å, not 14.4 Å.
2. ``bilayer_wrapped.cif`` (an hBN bilayer at z = ±1.665 Å, wrapped into c = 20 Å) on QE and LAMMPS: the layers
   are the CIF's 3.33 Å apart, not 16.7 Å.
3. A CIF given whole (``water_mid.cif``; ``water_shifted.cif`` with fractions outside [0, 1)) writes the bytes it
   wrote before (``base/``, recorded at M_P3 6624b379).
4. ``--dimensionality 0`` on the bilayer (detected 2D): the run's own flags are the ones used (the in-plane axes,
   which have no gap, are named in the one line; the layers stay whole).
5. ``mace.core.whole`` and the CRYSTAL deck writer's ``slab_cartesian_z`` give the bilayer the same layer
   (decision 2: one rule); the helper returns its input itself when the structure is whole (fractions outside
   [0, 1) included) and moves atoms by whole lattice vectors on non-periodic axes only.
6. Guards (green at M_P3): the bilayer's CRYSTAL SLAB deck is whole and unchanged; the CIF readers the viewer and
   the site-label row use keep the file's atoms where the file puts them.
"""
import itertools
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT, mace_env

MACE_CLI = REPO_ROOT / "mace_cli"
DATA = REPO_ROOT / "tests" / "data" / "whole"
BASE = DATA / "base"
TIMEOUT = 300


def _ase():
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")


def _env(tmp_path):
    import os
    env = mace_env(tmp_path, USER="tester")
    env.pop("PYTHONPATH", None)
    site = tmp_path / "site.toml"
    site.write_text("")
    env["MACE_SITE_CONFIG"] = str(site)
    env["MACE_QE_PSEUDO_ROOT"] = os.environ["MACE_QE_PSEUDO_ROOT"]
    return env


def convert(tmp_path, cif, code, *flags, name=None):
    """``mace convert --code <code> --batch <cif> --calc-type SP <flags>`` in a folder of its own: (process,
    folder)."""
    _ase()
    work = tmp_path / (name or "%s_%s" % (code, Path(cif).stem))
    work.mkdir()
    shutil.copyfile(cif, work / Path(cif).name)
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--code", code, "--batch",
                        Path(cif).name, "--calc-type", "SP", *flags], cwd=str(work), env=_env(tmp_path),
                       capture_output=True, text=True, timeout=TIMEOUT)
    assert p.returncode == 0, p.stdout + p.stderr
    return p, work


# --- the CIF's own geometry (by hand) --------------------------------------------------------------------------------

def cif_atoms(path):
    """(a, b, c, gamma in degrees, [(symbol, (x, y, z) fractions)]) of an ASE-written P1 CIF."""
    text = Path(path).read_text()
    num = {k: float(re.search(r"_cell_%s\s+(\S+)" % k, text).group(1))
           for k in ("length_a", "length_b", "length_c", "angle_gamma")}
    atoms = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 7 and re.fullmatch(r"[A-Z][a-z]?", parts[0]):
            atoms.append((parts[0], tuple(float(v) for v in parts[3:6])))
    return num["length_a"], num["length_b"], num["length_c"], num["angle_gamma"], atoms


def minimum_image(df):
    return df - round(df)


def cif_bonds(path):
    """The O-H (or O-O) minimum-image distances of an orthogonal CIF cell, Å."""
    a, b, c, gamma, atoms = cif_atoms(path)
    assert gamma == 90.0
    out = []
    for (s1, f1), (s2, f2) in itertools.combinations(atoms, 2):
        if "O" in (s1, s2):
            d = [minimum_image(x - y) * L for x, y, L in zip(f1, f2, (a, b, c))]
            out.append(math.sqrt(sum(v * v for v in d)))
    return sorted(out)


def cif_layer_gap(path):
    """The distance between the two layers along c (minimum image), Å."""
    _, _, c, _, atoms = cif_atoms(path)
    z = sorted({f[2] for _, f in atoms})
    assert len(z) == 2
    return abs(minimum_image(z[1] - z[0])) * c


# --- the written inputs -----------------------------------------------------------------------------------------------

def pwi_atoms(work):
    (pwi,) = work.glob("*.pwi")
    lines = pwi.read_text().splitlines()
    i = lines.index("CELL_PARAMETERS angstrom")
    cell = [[float(v) for v in lines[i + k].split()] for k in (1, 2, 3)]
    j = lines.index("ATOMIC_POSITIONS crystal")
    out = []
    for line in lines[j + 1:]:
        parts = line.split()
        if len(parts) != 4:
            break
        f = [float(v) for v in parts[1:]]
        out.append((parts[0], [sum(f[k] * cell[k][m] for k in range(3)) for m in range(3)]))
    return out


def data_atoms(work):
    """(element by type, Cartesian Å) of a LAMMPS ``Atoms # full`` section (types named by its Masses comments)."""
    (data,) = work.glob("*.data")
    lines = data.read_text().splitlines()
    types = {}
    i = lines.index("Masses")
    for line in lines[i + 2:]:
        if not line.strip():
            break
        t, _, _, label = line.split()
        types[t] = label.split("_")[0]
    j = next(k for k, line in enumerate(lines) if line.startswith("Atoms"))
    out = []
    for line in lines[j + 2:]:
        parts = line.split()
        if not parts:
            break
        out.append((types[parts[2]], [float(v) for v in parts[4:7]]))
    return out


def bonds(atoms):
    return sorted(math.dist(p, q) for (s, p), (t, q) in itertools.combinations(atoms, 2) if "O" in (s, t))


def layer_gaps(atoms):
    z = sorted({round(p[2], 4) for _, p in atoms})
    return [b - a for a, b in zip(z, z[1:])]


# --- 1, 2: whole on QE and LAMMPS --------------------------------------------------------------------------------------

@pytest.mark.parametrize("code, read", [("qe", pwi_atoms), ("lammps", data_atoms)])
def test_a_molecule_across_the_cell_boundary_is_written_whole(tmp_path, code, read):
    want = cif_bonds(DATA / "water_neg.cif")[:2]
    assert want == pytest.approx([0.9578, 0.9578], abs=1e-3)       # the CIF's own O-H bonds
    _, work = convert(tmp_path, DATA / "water_neg.cif", code)
    got = bonds(read(work))
    assert got[:2] == pytest.approx(want, abs=1e-4), got


@pytest.mark.parametrize("code, read", [("qe", pwi_atoms), ("lammps", data_atoms)])
def test_a_wrapped_bilayer_is_written_whole(tmp_path, code, read):
    want = cif_layer_gap(DATA / "bilayer_wrapped.cif")
    assert want == pytest.approx(3.33, abs=1e-6)                    # 2 × 1.665 Å
    _, work = convert(tmp_path, DATA / "bilayer_wrapped.cif", code)
    got = layer_gaps(read(work))
    assert got == pytest.approx([want], abs=1e-4), got


# --- 3: a whole structure is written as before -----------------------------------------------------------------------

def _version_free(text):
    """A LAMMPS data file's first line names the MACE version; the rest is compared byte for byte."""
    first, _, rest = text.partition("\n")
    return re.sub(r"^# MACE \S+ ", "# MACE <version> ", first) + "\n" + rest


@pytest.mark.parametrize("cif", ["water_mid", "water_shifted"])
def test_a_whole_cif_writes_the_inputs_it_wrote_before(tmp_path, cif):
    _, qe = convert(tmp_path, DATA / (cif + ".cif"), "qe")
    (pwi,) = qe.glob("*.pwi")
    assert pwi.read_bytes() == (BASE / (cif + ".pwi")).read_bytes()
    _, lmp = convert(tmp_path, DATA / (cif + ".cif"), "lammps")
    (data,) = lmp.glob("*.data")
    assert _version_free(data.read_text()) == _version_free((BASE / (cif + ".data")).read_text())


# --- 4: the run's own flags ------------------------------------------------------------------------------------------

def test_the_dimensionality_given_is_the_one_made_whole(tmp_path):
    p, work = convert(tmp_path, DATA / "bilayer_wrapped.cif", "qe", "--dimensionality", "0")
    assert ("Note: bilayer_wrapped.cif: the atoms leave no gap wider than a bond along a and b (not periodic in this "
            "run): they are used as the file places them") in p.stderr, p.stderr
    assert layer_gaps(pwi_atoms(work)) == pytest.approx([cif_layer_gap(DATA / "bilayer_wrapped.cif")], abs=1e-4)
    p2, _ = convert(tmp_path, DATA / "bilayer_wrapped.cif", "qe", name="detected")
    assert "no gap wider than a bond" not in p2.stderr, p2.stderr


# --- 5: the helper ---------------------------------------------------------------------------------------------------

def _read(name):
    _ase()
    from ase.io import read
    return read(str(DATA / name))


def _radii(atoms):
    from ase.data import covalent_radii
    return [float(covalent_radii[z]) for z in atoms.numbers]


def test_the_helper_and_the_slab_writer_give_the_same_layer():
    """Decision 2: one rule. ``slab_cartesian_z`` (the CRYSTAL SLAB writer, validated, not changed) on the bilayer's
    fractional z, and ``core.whole`` on its Cartesian positions with c not periodic, give the same z distances."""
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer imports spglib")
    from mace.codes.crystal.d12.NewCifToD12 import slab_cartesian_z
    from mace.core.whole import whole
    atoms = _read("bilayer_wrapped.cif")
    c = float(atoms.cell.lengths()[2])
    slab = slab_cartesian_z(atoms.get_scaled_positions(wrap=False)[:, 2], c, z_reversing=False)
    got = whole(atoms.cell[:], atoms.positions, (True, True, False), _radii(atoms))
    z = [p[2] for p in got.positions]
    pairs = list(itertools.combinations(range(len(z)), 2))
    assert [round(z[j] - z[i], 6) for i, j in pairs] == [round(slab[j] - slab[i], 6) for i, j in pairs]
    assert got.moved == 2 and got.note is None


def test_the_helper_returns_a_whole_structure_itself():
    from mace.core.whole import whole
    atoms = _read("water_mid.cif")
    pos = atoms.positions
    got = whole(atoms.cell[:], pos, (False, False, False), _radii(atoms))
    assert got.positions is pos and got.moved == 0 and got.note is None
    # fractions outside [0, 1): the same molecule two cells up and one cell back along a
    shifted = [list(p + 2 * atoms.cell[2] - atoms.cell[0]) for p in pos]
    got = whole(atoms.cell[:], shifted, (False, False, False), _radii(atoms))
    assert got.positions is shifted and got.moved == 0
    # every axis periodic: nothing to do, whatever the atoms
    wneg = _read("water_neg.cif")
    assert whole(wneg.cell[:], wneg.positions, (True, True, True), _radii(wneg)).positions is wneg.positions


def test_the_helper_moves_by_lattice_vectors_on_non_periodic_axes_only():
    import numpy as np
    from mace.core.whole import whole
    atoms = _read("water_neg.cif")
    got = whole(atoms.cell[:], atoms.positions, (False, False, False), _radii(atoms))
    shift = (np.asarray(got.positions) - atoms.positions) @ np.linalg.inv(atoms.cell[:])
    assert np.allclose(shift, np.rint(shift), atol=1e-9) and got.moved == 2      # O along c, one H along b
    assert bonds([(s, p) for s, p in zip(atoms.get_chemical_symbols(), got.positions)])[:2] == \
        pytest.approx(cif_bonds(DATA / "water_neg.cif")[:2], abs=1e-6)
    # c periodic (a 2D run): only b may move; the O stays where the file puts it
    got2 = whole(atoms.cell[:], atoms.positions, (True, False, True), _radii(atoms))
    shift2 = (np.asarray(got2.positions) - atoms.positions) @ np.linalg.inv(atoms.cell[:])
    assert np.allclose(shift2[:, [0, 2]], 0.0) and got2.moved == 1


# --- 6: guards (green at M_P3) ---------------------------------------------------------------------------------------

def _crystal_options(tmp_path, dimensionality):
    from mace.codes.crystal import handoff_in
    from mace.codes.crystal.d12.basis_library import portable_options
    from mace.core.calculation import CalculationSpec
    from mace.methods import dft
    calc = CalculationSpec(method=dft.descriptor("HSE06-D3"), calc_type="SP", code="crystal", settings={})
    path = tmp_path / ("opts-%s.json" % dimensionality)
    # a molecule: the every-atom deck (its default is its point group; tests/test_molecule_point_groups.py)
    path.write_text(json.dumps(portable_options(dict(handoff_in.options_for(calc, dimensionality), **({"low_dim_symmetry": "NONE"} if dimensionality in ("MOLECULE", "POLYMER") else {}))), indent=2))
    return path


def crystal_deck(tmp_path, cif, dimensionality, *flags, name="run"):
    """``mace convert --batch --cif-dir <folder> --options-file <the hand-off's SP options>``: (process, deck
    text)."""
    _ase()
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    work = tmp_path / name
    work.mkdir()
    shutil.copyfile(cif, work / Path(cif).name)
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--batch", "--cif-dir", str(work),
                        "--options-file", str(_crystal_options(tmp_path, dimensionality)), *flags], cwd=str(work),
                       env=_env(tmp_path), capture_output=True, text=True, timeout=TIMEOUT)
    decks = sorted(work.glob("*.d12"))
    return p, (decks[0].read_text() if len(decks) == 1 else None)


def test_guard_the_crystal_slab_deck_of_the_wrapped_bilayer_is_unchanged(tmp_path):
    p, deck = crystal_deck(tmp_path, DATA / "bilayer_wrapped.cif", "SLAB")
    assert p.returncode == 0 and deck is not None, p.stdout + p.stderr
    assert deck == (BASE / "bilayer_wrapped_SLAB.d12").read_text()
    z = sorted({float(line.split()[3]) for line in deck.splitlines()[5:9]})
    assert [round(b - a, 6) for a, b in zip(z, z[1:])] == [round(cif_layer_gap(DATA / "bilayer_wrapped.cif"), 6)]


def test_guard_the_cif_readers_keep_the_files_atoms():
    """The readers of the viewer and of the Starting spins row (``codes.cli._read_cif``, ``gui.structures``) know no
    dimensionality and are not made whole: they give the file's own positions."""
    _ase()
    import numpy as np
    from mace.codes import cli
    from mace.gui import structures
    from mace.gui.setup import site_labels_of
    path = DATA / "water_neg.cif"
    a, b, c, _, atoms = cif_atoms(path)
    want = [[f[0] * a, f[1] * b, f[2] * c] for _, f in atoms]
    assert np.allclose(cli._read_cif(path).positions, want, atol=1e-6)
    assert np.allclose(np.asarray(structures.read_cif(path)["cart"], float), want, atol=1e-6)
    assert [row["label"] for row in site_labels_of(path)] == ["O1", "H1", "H2"]


# --- 7: only what touches across a cell face is joined (FIX-P3r-b, B2) ------------------------------------------------
#
# Marcus, round 140: "1 A is the preferred thing assuming slab or far distances were intentional". Atoms are moved
# across a cell face only when the two sides are bonded or in contact across it (the stretch across the face is at
# most the two atoms' covalent radii plus 2.5 Å); what the file places apart stays apart. One line whenever atoms
# are moved and one whenever a far side is left alone (a note of the input: "Note: …" on stderr, which Calculation
# Setup shows under its preview). ``mace convert --rejoin`` (touching, nearest, off) and
# ``--rejoin-margin`` (Å) switch it, else MACE_REJOIN and MACE_REJOIN_MARGIN. V2: every number below is worked
# out from the CIF's own lines (fractions × cell length) or from the covalent radii written here by hand (Cordero
# et al., Dalton Trans. 2008, 2832, the table ase.data.covalent_radii holds: H 0.31, He 0.28, B 0.84, C 0.76,
# N 0.71, O 0.66, I 1.39, Cs 2.44 Å).
#
#  a. pair_far.cif (the reviewer's probe: two N2 at z 0.1 and 0.7667 of c = 30 Å, 20 Å apart inside the cell and
#     10 Å across the face): 20.0 Å in the QE and LAMMPS inputs, byte-equal to M_P3's, with the line. Red at 7010cdb44:
#     10.0 Å and no line.
#  b. bilayer_gap6.cif (hBN layers at z 0.85 and 0.15 of c = 20 Å: 6 Å across the face, 14 Å inside): left as the
#     file has it on QE and LAMMPS, with the line; the CRYSTAL SLAB deck keeps its own 1.1.6 rule (6 Å; guard).
#     This difference between the codes is the cost option A names, accepted by Marcus's words of round 140
#     ("assuming slab or far distances were intentional").
#  c. water_pair_hbond.cif (a hydrogen bond across the face, H···O 1.9005 Å) and hbn_n2_adsorbed.cif (N2 3.0 Å
#     above an hBN layer across the face): joined, with the line (green at 7010cdb44 but for the line).
#  d. the line for water_neg.cif; the setting: nearest gives 7010cdb44's bytes, off gives M_P3's, the margin moves
#     the limit, a mode that does not exist is refused.
#  e. the helper: the limit follows the elements (I···I 5.0 Å joined, 5.6 Å not; H···H, C···C, Cs···I, He···He),
#     does not depend on the order of the atoms, and the larger part keeps its place.

QE_LAMMPS = [("qe", pwi_atoms), ("lammps", data_atoms)]
FAR_PAIR = ("Note: the atoms on the two sides of the cell boundary along c are 10.00 Å apart across it and 20.00 Å "
            "apart inside the cell, too far to touch (not periodic in this run): they are used as the file places "
            "them (--rejoin nearest or MACE_REJOIN=nearest joins them)")
FAR_LAYERS = ("Note: the atoms on the two sides of the cell boundary along c are 6.00 Å apart across it and 14.00 Å "
              "apart inside the cell, too far to touch (not periodic in this run): they are used as the file places "
              "them (--rejoin nearest or MACE_REJOIN=nearest joins them)")
JOIN = ("Note: %s moved by one cell along %s to join atoms %s Å apart across the cell boundary (not periodic in "
        "this run; --rejoin off or MACE_REJOIN=off keeps the file's positions)")
NEARER_PAIR = ("Note: 2 atoms moved by one cell along c to the nearer side: the atoms on the two sides of the cell "
               "boundary are 10.00 Å apart across it and 20.00 Å apart inside the cell (not periodic in this run; "
               "rejoin is nearest)")
RADII = {"H": 0.31, "He": 0.28, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "I": 1.39, "Cs": 2.44}


def convert_set(tmp_path, cif, code, name=None, flags=(), **setting):
    """``convert`` with ``flags`` added and MACE_REJOIN / MACE_REJOIN_MARGIN set as given (and not set otherwise):
    (process, folder); the process is not checked."""
    _ase()
    work = tmp_path / (name or "%s_%s" % (code, Path(cif).stem))
    work.mkdir()
    shutil.copyfile(cif, work / Path(cif).name)
    env = _env(tmp_path)
    for key in ("MACE_REJOIN", "MACE_REJOIN_MARGIN"):
        env.pop(key, None)
    env.update(setting)
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--code", code, "--batch",
                        Path(cif).name, "--calc-type", "SP", *flags], cwd=str(work), env=env, capture_output=True,
                       text=True, timeout=TIMEOUT)
    return p, work


def _mace_lines(p):
    return [line for line in p.stderr.splitlines() if "cell boundary" in line]


def _same_input(work, base, code):
    if code == "qe":
        (pwi,) = work.glob("*.pwi")
        return pwi.read_bytes() == (BASE / (base + ".pwi")).read_bytes()
    (data,) = work.glob("*.data")
    return _version_free(data.read_text()) == _version_free((BASE / (base + ".data")).read_text())


def test_the_radii_written_here_are_the_table_every_caller_passes():
    _ase()
    from ase.data import atomic_numbers, covalent_radii
    assert {s: float(covalent_radii[atomic_numbers[s]]) for s in RADII} == RADII


@pytest.mark.parametrize("code, read", QE_LAMMPS)
def test_atoms_placed_far_apart_stay_where_the_file_puts_them(tmp_path, code, read):
    _, _, c, _, atoms = cif_atoms(DATA / "pair_far.cif")
    z = sorted({f[2] for _, f in atoms})
    inside = (z[1] - z[0]) * c                                      # the two N2 lie along a, at z 3 and 23 Å
    assert len(z) == 2 and inside == pytest.approx(20.0, abs=1e-9) and c - inside == pytest.approx(10.0, abs=1e-9)
    p, work = convert_set(tmp_path, DATA / "pair_far.cif", code)
    assert p.returncode == 0, p.stdout + p.stderr
    got = read(work)
    assert layer_gaps(got) == pytest.approx([20.0], abs=1e-4), got
    assert _same_input(work, "pair_far", code)                       # what M_P3 6624b379 wrote
    assert _mace_lines(p) == [FAR_PAIR], p.stderr


@pytest.mark.parametrize("code, read", QE_LAMMPS)
def test_layers_farther_apart_than_a_contact_stay_as_the_file_has_them(tmp_path, code, read):
    _, _, c, _, atoms = cif_atoms(DATA / "bilayer_gap6.cif")
    z = sorted({f[2] for _, f in atoms})
    assert z == [0.15, 0.85] and c == 20.0                          # 14 Å inside the cell, 6 Å across the face
    p, work = convert_set(tmp_path, DATA / "bilayer_gap6.cif", code)
    assert p.returncode == 0, p.stdout + p.stderr
    assert layer_gaps(read(work)) == pytest.approx([14.0], abs=1e-4)
    assert _mace_lines(p) == [FAR_LAYERS], p.stderr


def test_guard_the_crystal_slab_deck_keeps_its_own_rule_for_such_layers(tmp_path):
    """Not changed (the SLAB writer's 1.1.6 rule, the cost Marcus's answer accepts): the same file's SLAB deck has
    the layers 6 Å apart."""
    p, deck = crystal_deck(tmp_path, DATA / "bilayer_gap6.cif", "SLAB")
    assert p.returncode == 0 and deck is not None, p.stdout + p.stderr
    z = sorted({float(line.split()[3]) for line in deck.splitlines()[5:9]})
    assert [round(b - a, 6) for a, b in zip(z, z[1:])] == [6.0]


@pytest.mark.parametrize("code, read", QE_LAMMPS)
def test_a_hydrogen_bonded_pair_across_the_boundary_is_written_together(tmp_path, code, read):
    _, _, c, _, atoms = cif_atoms(DATA / "water_pair_hbond.cif")
    (donor, acceptor) = [f for s, f in atoms if s == "O"]
    (h,) = [f for s, f in atoms if s == "H" and f[1] == 0.5]
    assert (donor[2], h[2], acceptor[2], c) == (0.9, 0.964, 0.0907, 15.0)
    oo, ho = (acceptor[2] + 1 - donor[2]) * c, (acceptor[2] + 1 - h[2]) * c
    assert (oo, ho) == pytest.approx((2.8605, 1.9005), abs=1e-9)
    p, work = convert_set(tmp_path, DATA / "water_pair_hbond.cif", code)
    assert p.returncode == 0, p.stdout + p.stderr
    oxygens = [q for s, q in read(work) if s == "O"]
    assert math.dist(*oxygens) == pytest.approx(oo, abs=1e-4)
    assert _mace_lines(p) == [JOIN % ("3 atoms", "c", "1.90")], p.stderr


@pytest.mark.parametrize("code, read", QE_LAMMPS)
def test_a_molecule_adsorbed_across_the_boundary_is_written_on_its_layer(tmp_path, code, read):
    _, _, c, _, atoms = cif_atoms(DATA / "hbn_n2_adsorbed.cif")
    z = sorted({f[2] for _, f in atoms})
    assert z == pytest.approx([0.13, 0.185, 0.98], abs=1e-12) and c == 20.0
    want = [(z[0] + 1 - z[2]) * c, (z[1] - z[0]) * c]              # layer to N: 3.0 Å; N-N: 1.1 Å
    assert want == pytest.approx([3.0, 1.1], abs=1e-9)
    p, work = convert_set(tmp_path, DATA / "hbn_n2_adsorbed.cif", code)
    assert p.returncode == 0, p.stdout + p.stderr
    assert layer_gaps(read(work)) == pytest.approx(want, abs=1e-4)
    assert _mace_lines(p) == [JOIN % ("2 atoms", "c", "3.00")], p.stderr


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_a_move_has_its_line(tmp_path, code):
    """water_neg.cif: the H at y 0.94952 is 0.05048 × 15 = 0.7572 Å from the O across the b face, the O at z 0.00782
    is (0.00782 + 1 − 0.96872) × 15 = 0.5865 Å from the two H across the c face."""
    p, _ = convert_set(tmp_path, DATA / "water_neg.cif", code)
    assert p.returncode == 0, p.stdout + p.stderr
    assert _mace_lines(p) == [JOIN % ("1 atom", "b", "0.76"), JOIN % ("1 atom", "c", "0.59")], p.stderr
    quiet, _ = convert_set(tmp_path, DATA / "water_mid.cif", code)
    assert _mace_lines(quiet) == [], quiet.stderr


@pytest.mark.parametrize("code, read", QE_LAMMPS)
def test_the_setting_nearest_writes_what_the_tip_wrote(tmp_path, code, read):
    """MACE_REJOIN=nearest: the largest empty stretch always goes outside the atoms (7010cdb44's rule, its bytes
    in ``base/pair_far_nearest.*``): the pair is 30 − 20 = 10 Å apart, with the line."""
    p, work = convert_set(tmp_path, DATA / "pair_far.cif", code, MACE_REJOIN="nearest")
    assert p.returncode == 0, p.stdout + p.stderr
    got = read(work)
    assert layer_gaps(got) == pytest.approx([10.0], abs=1e-4), got
    assert _same_input(work, "pair_far_nearest", code)
    assert _mace_lines(p) == [NEARER_PAIR], p.stderr


@pytest.mark.parametrize("code, read", QE_LAMMPS)
def test_the_setting_off_writes_the_files_positions(tmp_path, code, read):
    """MACE_REJOIN=off: no atom moves and nothing is said. water_neg.cif as the file has it: the O at z 0.1173 Å, an
    H at y 0.7572 and one at y 14.2428, both at z 14.5308 Å (M_P3's bytes, ``base/water_neg.*``)."""
    a, b, c, _, atoms = cif_atoms(DATA / "water_neg.cif")
    (o, h1, h2) = [(f[0] * a, f[1] * b, f[2] * c) for _, f in atoms]
    want = sorted([math.dist(o, h1), math.dist(o, h2)])
    assert want == pytest.approx([14.4334, 20.2633], abs=1e-3)
    p, work = convert_set(tmp_path, DATA / "water_neg.cif", code, MACE_REJOIN="off")
    assert p.returncode == 0, p.stdout + p.stderr
    assert bonds(read(work)) == pytest.approx(want, abs=1e-4)
    assert _same_input(work, "water_neg", code)
    assert _mace_lines(p) == [], p.stderr


def test_the_margin_is_a_setting(tmp_path):
    """N···N across the face of pair_far.cif is 10 Å: joined once 2 × 0.71 + margin reaches it (8.7: 10.12 Å; not
    at 8.5: 9.92 Å). The wrapped bilayer's 3.33 Å is inside 2 × 0.84 + 2.5 = 4.18 Å and outside 2 × 0.84 + 0 =
    1.68 Å."""
    p, work = convert_set(tmp_path, DATA / "pair_far.cif", "qe", MACE_REJOIN_MARGIN="8.7")
    assert layer_gaps(pwi_atoms(work)) == pytest.approx([10.0], abs=1e-4), p.stderr
    p, work = convert_set(tmp_path, DATA / "pair_far.cif", "qe", name="narrow", MACE_REJOIN_MARGIN="8.5")
    assert layer_gaps(pwi_atoms(work)) == pytest.approx([20.0], abs=1e-4), p.stderr
    p, work = convert_set(tmp_path, DATA / "bilayer_wrapped.cif", "qe", MACE_REJOIN_MARGIN="0")
    assert p.returncode == 0, p.stdout + p.stderr
    assert layer_gaps(pwi_atoms(work)) == pytest.approx([20.0 - 3.33], abs=1e-4), p.stderr


def test_a_setting_that_does_not_exist_is_refused(tmp_path):
    p, work = convert_set(tmp_path, DATA / "pair_far.cif", "qe", MACE_REJOIN="sometimes")
    assert p.returncode == 2 and not list(work.glob("*.pwi")), p.stdout + p.stderr
    assert "MACE_REJOIN must be touching, nearest or off, got 'sometimes'" in p.stderr, p.stderr
    p, work = convert_set(tmp_path, DATA / "pair_far.cif", "qe", name="margin", MACE_REJOIN_MARGIN="-1")
    assert p.returncode == 2 and not list(work.glob("*.pwi")), p.stdout + p.stderr
    assert "MACE_REJOIN_MARGIN must be a number of Å of at least 0, got '-1'" in p.stderr, p.stderr


@pytest.mark.parametrize("code, read", QE_LAMMPS)
def test_the_flags_set_it_and_win_over_the_environment(tmp_path, code, read):
    """--rejoin nearest: 7010cdb44's bytes (10 Å), also with MACE_REJOIN=off set; --rejoin off: M_P3's bytes of
    water_neg.cif, also with MACE_REJOIN=nearest set; --rejoin-margin 8.7: N···N 10 Å is inside 2 × 0.71 + 8.7 =
    10.12 Å, also with MACE_REJOIN_MARGIN=1 set."""
    p, work = convert_set(tmp_path, DATA / "pair_far.cif", code, flags=("--rejoin", "nearest"), MACE_REJOIN="off")
    assert p.returncode == 0, p.stdout + p.stderr
    assert layer_gaps(read(work)) == pytest.approx([10.0], abs=1e-4) and _same_input(work, "pair_far_nearest", code)
    assert _mace_lines(p) == [NEARER_PAIR], p.stderr
    p, work = convert_set(tmp_path, DATA / "water_neg.cif", code, flags=("--rejoin", "off"), MACE_REJOIN="nearest")
    assert p.returncode == 0, p.stdout + p.stderr
    assert _same_input(work, "water_neg", code) and _mace_lines(p) == [], p.stderr
    p, work = convert_set(tmp_path, DATA / "pair_far.cif", code, name="margin", flags=("--rejoin-margin", "8.7"),
                          MACE_REJOIN_MARGIN="1")
    assert p.returncode == 0, p.stdout + p.stderr
    assert layer_gaps(read(work)) == pytest.approx([10.0], abs=1e-4), p.stderr


@pytest.mark.parametrize("code, ext", [("qe", "*.pwi"), ("lammps", "*.data")])
def test_a_flag_value_that_does_not_exist_is_refused_with_the_allowed_ones(tmp_path, code, ext):
    p, work = convert_set(tmp_path, DATA / "pair_far.cif", code, flags=("--rejoin", "sometimes"))
    assert p.returncode == 2 and not list(work.glob(ext)), p.stdout + p.stderr
    assert "argument --rejoin: invalid choice: 'sometimes'" in p.stderr, p.stderr
    assert all(name in p.stderr.split("invalid choice")[1] for name in ("touching", "nearest", "off")), p.stderr
    p, work = convert_set(tmp_path, DATA / "pair_far.cif", code, name="margin", flags=("--rejoin-margin=-1",))
    assert p.returncode == 2 and not list(work.glob(ext)), p.stdout + p.stderr
    assert "--rejoin-margin must be a number of Å of at least 0, got -1.0" in p.stderr, p.stderr


# the helper: two groups of atoms on the c axis of a 30 Å cube, ``across`` Å apart across the face

CUBE = [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]]


def _two_sides(across, before=("C",), after=("C",)):
    """(positions, radii): the atoms ``before`` the c face at z = 30 − across / 2, the atoms ``after`` it at
    z = across / 2, all at x = y = 15 Å."""
    pos = [[15.0, 15.0, 30.0 - across / 2.0] for _ in before] + [[15.0, 15.0, across / 2.0] for _ in after]
    return pos, [RADII[s] for s in before + after]


@pytest.mark.parametrize("pair, across, joined", [
    (("I", "I"), 5.0, True), (("I", "I"), 5.6, False),             # 2 × 1.39 + 2.5 = 5.28 Å
    (("H", "H"), 3.1, True), (("H", "H"), 3.2, False),             # 2 × 0.31 + 2.5 = 3.12 Å
    (("C", "C"), 4.0, True), (("C", "C"), 4.1, False),             # 2 × 0.76 + 2.5 = 4.02 Å
    (("Cs", "I"), 5.2, True),                                      # 2.44 + 1.39 + 2.5 = 6.33 Å
    (("He", "He"), 3.2, False),                                    # 2 × 0.28 + 2.5 = 3.06 Å
    (("C", "C"), 8.0, False),                                      # two molecules around the origin, a scan point
])
def test_the_contact_limit_follows_the_two_elements(pair, across, joined):
    from mace.core.whole import whole
    pos, radii = _two_sides(across, pair[:1], pair[1:])
    got = whole(CUBE, pos, (False, False, False), radii)
    if joined:
        assert got.moved == 1 and got.note is None
        assert abs(got.positions[1][2] - got.positions[0][2]) == pytest.approx(across, abs=1e-9)
        assert got.joined == (JOIN % ("1 atom", "c", "%.2f" % across))[len("Note: "):]
    else:
        assert got.positions is pos and got.moved == 0 and got.joined is None and got.note is None
        assert got.far == ("the atoms on the two sides of the cell boundary along c are %.2f Å apart across it and "
                            "%.2f Å apart inside the cell, too far to touch (not periodic in this run): they are "
                            "used as the file places them (--rejoin nearest or MACE_REJOIN=nearest joins them)"
                            % (across, 30.0 - across))
    near = whole(CUBE, pos, (False, False, False), radii, rejoin="nearest")
    assert abs(near.positions[1][2] - near.positions[0][2]) == pytest.approx(across, abs=1e-9) and near.moved == 1
    off = whole(CUBE, pos, (False, False, False), radii, rejoin="off")
    assert off.positions is pos and off.moved == 0 and (off.note, off.joined, off.far) == (None, None, None)


def test_far_apart_inside_a_cell_is_left_alone_by_the_helper():
    """16 Å apart inside a 28 Å cell (12 Å across the face), and the reviewer's 20 Å inside 30 Å."""
    from mace.core.whole import whole
    for length, z in ((28.0, (6.0, 22.0)), (30.0, (3.0, 23.0))):
        cell = [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, length]]
        pos = [[15.0, 15.0, z[0]], [15.0, 15.0, z[1]]]
        got = whole(cell, pos, (False, False, False), [RADII["C"]] * 2)
        assert got.positions is pos and got.moved == 0 and got.joined is None
        near = whole(cell, pos, (False, False, False), [RADII["C"]] * 2, rejoin="nearest")
        assert abs(near.positions[1][2] - near.positions[0][2]) == pytest.approx(length - (z[1] - z[0]), abs=1e-9)


def test_the_contact_does_not_depend_on_the_order_of_the_atoms():
    """A flat B, N layer on each side, 4.1 Å apart across the face: N···N 3.92 and B···N 4.05 Å are too short,
    B···B 2 × 0.84 + 2.5 = 4.18 Å reaches. An I 0.6 Å behind an H on each side, the H 4.0 Å apart (limit 3.12),
    the I 5.2 Å apart (limit 5.28): in contact."""
    from mace.core.whole import whole
    for before, after in itertools.product((("B", "N"), ("N", "B")), repeat=2):
        pos, radii = _two_sides(4.1, before, after)
        got = whole(CUBE, pos, (False, False, False), radii)
        assert got.moved == 2 and got.note is None, (before, after)
    pos = [[15.0, 15.0, 28.0], [15.0, 15.0, 27.4], [15.0, 15.0, 2.0], [15.0, 15.0, 2.6]]
    got = whole(CUBE, pos, (False, False, False), [RADII[s] for s in ("H", "I", "H", "I")])
    assert got.moved == 2 and got.note is None
    assert sorted(round(p[2], 6) for p in got.positions) == [27.4, 28.0, 32.0, 32.6]


def test_the_larger_part_keeps_its_place_and_a_third_group_is_not_pulled_in():
    """C at z 29 and C at z 1 touch across the face (2 Å); two more C at z 12 and 13.2 are 11 Å from them. The
    atom at 29 joins the three others (it moves to z −1); nothing else moves."""
    from mace.core.whole import whole
    pos = [[15.0, 15.0, 29.0], [15.0, 15.0, 1.0], [15.0, 15.0, 12.0], [15.0, 15.0, 13.2]]
    got = whole(CUBE, pos, (False, False, False), [RADII["C"]] * 4)
    assert got.moved == 1 and [round(p[2], 6) for p in got.positions] == [-1.0, 1.0, 12.0, 13.2]
    assert got.joined == (JOIN % ("1 atom", "c", "2.00"))[len("Note: "):]


def test_the_helper_and_the_slab_writer_differ_only_for_layers_out_of_contact():
    """bilayer_gap6.cif: ``slab_cartesian_z`` (not changed) writes the layers 6 Å apart; the helper leaves them
    14 Å apart as the file has them, and gives the slab writer's layers with rejoin="nearest"."""
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer imports spglib")
    from mace.codes.crystal.d12.NewCifToD12 import slab_cartesian_z
    from mace.core.whole import whole
    atoms = _read("bilayer_gap6.cif")
    slab = slab_cartesian_z(atoms.get_scaled_positions(wrap=False)[:, 2], 20.0, z_reversing=False)
    assert sorted({round(v, 6) for v in slab}) == [-3.0, 3.0]
    got = whole(atoms.cell[:], atoms.positions, (True, True, False), _radii(atoms))
    assert got.positions is atoms.positions and got.far == FAR_LAYERS[len("Note: "):]
    near = whole(atoms.cell[:], atoms.positions, (True, True, False), _radii(atoms), rejoin="nearest")
    z = [p[2] for p in near.positions]
    pairs = list(itertools.combinations(range(4), 2))
    assert [round(z[j] - z[i], 6) for i, j in pairs] == [round(slab[j] - slab[i], 6) for i, j in pairs]


def test_the_setting_is_read_from_the_values_given_then_the_environment():
    from mace.core.whole import CONTACT_PAD, REJOIN, rejoin_setting
    assert REJOIN == ("touching", "nearest", "off") and CONTACT_PAD == 2.5
    assert rejoin_setting(env={}) == ("touching", 2.5)
    assert rejoin_setting(env={"MACE_REJOIN": "nearest", "MACE_REJOIN_MARGIN": "3"}) == ("nearest", 3.0)
    assert rejoin_setting("off", 1.5, env={"MACE_REJOIN": "nearest", "MACE_REJOIN_MARGIN": "3"}) == ("off", 1.5)
    for bad in ({"MACE_REJOIN": "always"}, {"MACE_REJOIN_MARGIN": "wide"}, {"MACE_REJOIN_MARGIN": "-0.1"},
                {"MACE_REJOIN_MARGIN": "inf"}):
        with pytest.raises(ValueError, match="MACE_REJOIN"):
            rejoin_setting(env=bad)
    with pytest.raises(ValueError, match="rejoin must be touching, nearest or off"):
        rejoin_setting("always", env={})
    with pytest.raises(ValueError, match="rejoin_margin must be a number"):
        rejoin_setting(None, True, env={})


def test_the_helper_refuses_a_mode_or_margin_it_does_not_know():
    from mace.core.whole import whole
    pos, radii = _two_sides(5.0)
    with pytest.raises(ValueError, match="rejoin must be touching, nearest or off"):
        whole(CUBE, pos, (False, False, False), radii, rejoin="always")
    with pytest.raises(ValueError, match="contact_pad"):
        whole(CUBE, pos, (False, False, False), radii, contact_pad=-1.0)
