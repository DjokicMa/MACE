"""CRYSTAL MOLECULE and POLYMER decks of a structure that crosses the CIF cell boundary are written whole (listed
change FP3-whole-structure; 1.1.6 wrote the atoms as given, ``fraction × a, b, c``; SLAB decks were already whole).

Every case runs ``mace_cli convert --batch --cif-dir`` with the hand-off's SP options as a subprocess. V2: the
bond lengths asserted are computed here from the CIF's own lines (minimum image), never by the code under test.

1. ``water_neg.cif`` as a MOLECULE deck: both O-H bonds are the CIF's 0.958 Å (1.1.6 and M_P3: 14.4 and 20.3 Å).
2. ``chain_wrapped.cif`` as a POLYMER deck: the C-C and C-H bonds are the CIF's (1.1.6 and M_P3: the chain cut in two
   across z = 0).
3. Already whole (``water_mid.cif``, ``O2_far2.cif`` as MOLECULE, ``chain_mid.cif`` as POLYMER): the decks M_P3 wrote,
   byte for byte (``base/``).
4. Symmetric CIFs: a chain in Pm is refused on the automatic POLYMER route as before (its rod group must be named);
   a molecule's deck is point group 1, so its atoms are the deck's whole structure: measured as written.
"""
import itertools
import math

import pytest

from test_fix_p3b_whole import BASE, DATA, cif_atoms, crystal_deck, minimum_image


def deck_atoms(deck):
    """(Z, (x, y, z) Å) of a MOLECULE or POLYMER deck's atoms, and the POLYMER period a (None for a molecule)."""
    lines = deck.splitlines()
    if "MOLECULE" in lines:
        i, period = lines.index("MOLECULE") + 2, None
    else:
        i = lines.index("POLYMER") + 2
        period = float(lines[i].split()[0])
        i += 1
    n = int(lines[i].split()[0])
    out = []
    for parts in (line.split() for line in lines[i + 1:i + 1 + n]):
        x, y, z = (float(v) for v in parts[1:4])
        out.append((int(parts[0]) % 100, (x * period if period else x, y, z)))
    return out, period


def deck_bonds(atoms, period):
    """Every interatomic distance of the deck (along a periodic x: the minimum image), sorted."""
    out = []
    for (_, p), (_, q) in itertools.combinations(atoms, 2):
        dx = q[0] - p[0]
        if period:
            dx -= round(dx / period) * period
        out.append(math.sqrt(dx * dx + (q[1] - p[1]) ** 2 + (q[2] - p[2]) ** 2))
    return sorted(out)


def cif_all_bonds(path, periodic_x=False):
    """The CIF's own interatomic distances: minimum image on every axis (the structure as the file means it)."""
    a, b, c, gamma, atoms = cif_atoms(path)
    assert gamma == 90.0
    out = []
    for (_, f1), (_, f2) in itertools.combinations(atoms, 2):
        d = [minimum_image(x - y) * L for x, y, L in zip(f1, f2, (a, b, c))]
        out.append(math.sqrt(sum(v * v for v in d)))
    return sorted(out)


def _short(bonds, cut=1.6):
    return [round(v, 4) for v in bonds if v < cut]


def test_a_molecule_across_the_cell_boundary_is_a_whole_molecule_deck(tmp_path):
    want = _short(cif_all_bonds(DATA / "water_neg.cif"))
    assert want == [0.9578, 0.9578, 1.5144]                          # O-H, O-H, H-H by hand from the CIF
    p, deck = crystal_deck(tmp_path, DATA / "water_neg.cif", "MOLECULE")
    assert p.returncode == 0 and deck is not None, p.stdout + p.stderr
    atoms, _ = deck_atoms(deck)
    assert _short(deck_bonds(atoms, None)) == want, deck


def test_a_chain_across_the_cell_boundary_is_a_whole_polymer_deck(tmp_path):
    want = _short(cif_all_bonds(DATA / "chain_wrapped.cif"))
    assert want == [1.09, 1.09, 1.4152]               # C-H ×2, C-C (sqrt(1.23² + 0.7²); x periodic, minimum image)
    p, deck = crystal_deck(tmp_path, DATA / "chain_wrapped.cif", "POLYMER")
    assert p.returncode == 0 and deck is not None, p.stdout + p.stderr
    atoms, period = deck_atoms(deck)
    assert period == pytest.approx(2.46)
    assert _short(deck_bonds(atoms, period)) == want, deck


@pytest.mark.parametrize("cif, dimensionality", [("water_mid", "MOLECULE"), ("O2_far2", "MOLECULE"),
                                                 ("chain_mid", "POLYMER")])
def test_a_whole_structure_writes_the_deck_it_wrote_before(tmp_path, cif, dimensionality):
    p, deck = crystal_deck(tmp_path, DATA / (cif + ".cif"), dimensionality)
    assert p.returncode == 0 and deck is not None, p.stdout + p.stderr
    assert deck == (BASE / ("%s_%s.d12" % (cif, dimensionality))).read_text()


def test_a_symmetric_chain_is_still_refused_on_the_automatic_route(tmp_path):
    p, deck = crystal_deck(tmp_path, DATA / "chain_sym.cif", "POLYMER")
    assert p.returncode == 1 and deck is None, p.stdout + p.stderr
    assert ("Aborting D12 file creation: space group 6 has no unambiguous POLYMER group in manual Appendix A.3"
            in p.stderr), p.stderr


def test_a_symmetric_molecules_deck_is_whole_as_written(tmp_path):
    """The MOLECULE deck is point group 1 (``MOLECULE`` / ``1``): CRYSTAL expands nothing, so the atoms written are
    the deck's structure; every H written is bonded to the O (the CIF's 0.958 Å), none a cell length away. The
    deck of this Pmm2 file holds the asymmetric unit only (the O and one H): an open defect of the symmetric
    MOLECULE route with its own ledger row for the P4-P6 fix round; these assertions hold once it is fixed."""
    p, deck = crystal_deck(tmp_path, DATA / "water_sym.cif", "MOLECULE")
    assert p.returncode == 0 and deck is not None, p.stdout + p.stderr
    lines = deck.splitlines()
    assert lines[lines.index("MOLECULE") + 1] == "1"
    atoms, _ = deck_atoms(deck)
    (o,) = [q for z, q in atoms if z == 8]
    oh = [math.dist(o, q) for z, q in atoms if z == 1]
    assert oh and all(abs(d - 0.9578) < 1e-3 for d in oh), deck


# --- only what touches across a cell face is joined (FIX-P3r-b, B2; Marcus, round 140) ------------------------------
#
# 5. ``pair_far.cif`` (two N2 at z 0.1 and 0.7667 of c = 30 Å: 3.0 and 23.0 Å) as a MOLECULE deck: the deck M_P3 wrote,
#    byte for byte, with the line. Red at 7010cdb44: z 33.0 and 23.0, no line.
# 6. ``water_pair_hbond.cif`` as a MOLECULE deck: the two molecules together (O···O 2.8605 Å by hand), with the line.
# 7. The setting, through the flags (``--rejoin``, ``--rejoin-margin``), the options file (``"rejoin"``,
#    ``"rejoin_margin"``) and the environment (MACE_REJOIN), each winning over the next: nearest writes 7010cdb44's
#    deck, off writes M_P3's deck of ``water_neg.cif``, a mode that does not exist writes no deck.

import json
import shutil
import subprocess
import sys

from test_fix_p3b_whole import MACE_CLI, TIMEOUT, _crystal_options, _env

FAR_PAIR = ("the atoms on the two sides of the cell boundary along c are 10.00 Å apart across it and 20.00 Å apart "
            "inside the cell, too far to touch (not periodic in this run): they are used as the file places them "
            "(--rejoin nearest or MACE_REJOIN=nearest joins them)")
JOIN = ("%s moved by one cell along %s to join atoms %s Å apart across the cell boundary (not periodic in this "
        "run; --rejoin off or MACE_REJOIN=off keeps the file's positions)")


def deck_set(tmp_path, cif, dimensionality, options=None, name="run", flags=(), **setting):
    """``crystal_deck`` with ``options`` added to the options file, ``flags`` to the command, and MACE_REJOIN /
    MACE_REJOIN_MARGIN set as given (not set otherwise): (process, deck text or None)."""
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    work = tmp_path / name
    work.mkdir()
    shutil.copyfile(cif, work / cif.name)
    path = _crystal_options(tmp_path, dimensionality)
    if options:
        path.write_text(json.dumps(dict(json.loads(path.read_text()), **options), indent=2))
    env = _env(tmp_path)
    for key in ("MACE_REJOIN", "MACE_REJOIN_MARGIN"):
        env.pop(key, None)
    env.update(setting)
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--batch", "--cif-dir", str(work),
                        "--options-file", str(path), *flags], cwd=str(work), env=env, capture_output=True,
                       text=True, timeout=TIMEOUT)
    decks = sorted(work.glob("*.d12"))
    return p, (decks[0].read_text() if len(decks) == 1 else None)


def _said(p):
    return [line.strip() for line in (p.stdout + p.stderr).splitlines() if "cell boundary" in line]


def test_atoms_placed_far_apart_are_the_deck_m_p3_wrote(tmp_path):
    _, _, c, _, atoms = cif_atoms(DATA / "pair_far.cif")
    want = [f[2] * c for _, f in atoms]
    assert want == pytest.approx([3.0, 3.0, 23.0, 23.0], abs=1e-9)  # 20 Å apart as the file places them
    p, deck = deck_set(tmp_path, DATA / "pair_far.cif", "MOLECULE")
    assert p.returncode == 0 and deck is not None, p.stdout + p.stderr
    got, _ = deck_atoms(deck)
    assert [q[2] for _, q in got] == pytest.approx(want, abs=1e-6), deck
    assert deck == (BASE / "pair_far_MOLECULE.d12").read_text()
    assert _said(p) == [FAR_PAIR], p.stdout + p.stderr


def test_a_hydrogen_bonded_pair_is_one_molecule_deck(tmp_path):
    _, _, c, _, atoms = cif_atoms(DATA / "water_pair_hbond.cif")
    (donor, acceptor) = [f[2] for s, f in atoms if s == "O"]
    want = (acceptor + 1 - donor) * c
    assert want == pytest.approx(2.8605, abs=1e-9)                  # (0.0907 + 1 − 0.9) × 15 Å
    p, deck = deck_set(tmp_path, DATA / "water_pair_hbond.cif", "MOLECULE")
    assert p.returncode == 0 and deck is not None, p.stdout + p.stderr
    got, _ = deck_atoms(deck)
    assert math.dist(*[q for z, q in got if z == 8]) == pytest.approx(want, abs=1e-5), deck
    assert _said(p) == [JOIN % ("3 atoms", "c", "1.90")], p.stdout + p.stderr


def test_a_move_in_a_deck_has_its_line(tmp_path):
    p, deck = deck_set(tmp_path, DATA / "water_neg.cif", "MOLECULE")
    assert p.returncode == 0 and deck is not None, p.stdout + p.stderr
    assert _said(p) == [JOIN % ("1 atom", "b", "0.76"), JOIN % ("1 atom", "c", "0.59")], p.stdout + p.stderr
    quiet, _ = deck_set(tmp_path, DATA / "water_mid.cif", "MOLECULE", name="mid")
    assert _said(quiet) == [], quiet.stdout + quiet.stderr


@pytest.mark.parametrize("how", ["options", "environment"])
def test_the_setting_nearest_writes_the_deck_the_tip_wrote(tmp_path, how):
    """z 33.0 and 23.0 Å (30 − 20 = 10 Å apart): ``base/pair_far_nearest_MOLECULE.d12``, recorded at 7010cdb44."""
    given = ({"options": {"rejoin": "nearest"}} if how == "options" else {"MACE_REJOIN": "nearest"})
    p, deck = deck_set(tmp_path, DATA / "pair_far.cif", "MOLECULE", **given)
    assert p.returncode == 0 and deck is not None, p.stdout + p.stderr
    got, _ = deck_atoms(deck)
    assert abs(got[0][1][2] - got[2][1][2]) == pytest.approx(10.0, abs=1e-6), deck
    assert deck == (BASE / "pair_far_nearest_MOLECULE.d12").read_text()
    assert len(_said(p)) == 1 and "to the nearer side" in _said(p)[0] and "rejoin is nearest" in _said(p)[0]


@pytest.mark.parametrize("how", ["options", "environment"])
def test_the_setting_off_writes_the_deck_1_1_6_wrote(tmp_path, how):
    """The file's positions (the listed change's ``before``: O z 0.1173, H y 0.7572 and 14.2428, z 14.5308):
    ``base/water_neg_MOLECULE.d12``, recorded at M_P3."""
    given = ({"options": {"rejoin": "off"}} if how == "options" else {"MACE_REJOIN": "off"})
    p, deck = deck_set(tmp_path, DATA / "water_neg.cif", "MOLECULE", **given)
    assert p.returncode == 0 and deck is not None, p.stdout + p.stderr
    got, _ = deck_atoms(deck)
    assert [(z, tuple(round(v, 4) for v in q)) for z, q in got] == [
        (8, (0.0, 0.0, 0.1173)), (1, (0.0, 0.7572, 14.5308)), (1, (0.0, 14.2428, 14.5308))]
    assert deck == (BASE / "water_neg_MOLECULE.d12").read_text()
    assert _said(p) == [], p.stdout + p.stderr


def test_the_options_file_wins_over_the_environment_and_sets_the_margin(tmp_path):
    """N···N 10 Å across the face: in contact once 2 × 0.71 + margin reaches 10 (8.7: 10.12 Å)."""
    p, deck = deck_set(tmp_path, DATA / "pair_far.cif", "MOLECULE", options={"rejoin": "touching"},
                       MACE_REJOIN="nearest")
    assert deck == (BASE / "pair_far_MOLECULE.d12").read_text(), p.stdout + p.stderr
    p, deck = deck_set(tmp_path, DATA / "pair_far.cif", "MOLECULE", options={"rejoin_margin": 8.7}, name="wide")
    got, _ = deck_atoms(deck)
    assert abs(got[0][1][2] - got[2][1][2]) == pytest.approx(10.0, abs=1e-6), deck


def test_a_setting_that_does_not_exist_writes_no_deck(tmp_path):
    p, deck = deck_set(tmp_path, DATA / "pair_far.cif", "MOLECULE", options={"rejoin": "sometimes"})
    assert deck is None, p.stdout + p.stderr
    assert "Aborting D12 file creation: rejoin must be touching, nearest or off, got 'sometimes'" in p.stderr


def test_the_flags_win_over_the_options_file_and_the_environment(tmp_path):
    p, deck = deck_set(tmp_path, DATA / "pair_far.cif", "MOLECULE", options={"rejoin": "off"},
                       flags=("--rejoin", "nearest"), MACE_REJOIN="touching")
    assert p.returncode == 0 and deck == (BASE / "pair_far_nearest_MOLECULE.d12").read_text(), p.stdout + p.stderr
    p, deck = deck_set(tmp_path, DATA / "water_neg.cif", "MOLECULE", options={"rejoin": "nearest"}, name="off",
                       flags=("--rejoin", "off"), MACE_REJOIN="nearest")
    assert p.returncode == 0 and deck == (BASE / "water_neg_MOLECULE.d12").read_text(), p.stdout + p.stderr
    p, deck = deck_set(tmp_path, DATA / "pair_far.cif", "MOLECULE", options={"rejoin_margin": 1.0}, name="margin",
                       flags=("--rejoin-margin", "8.7"), MACE_REJOIN_MARGIN="0")
    got, _ = deck_atoms(deck)
    assert abs(got[0][1][2] - got[2][1][2]) == pytest.approx(10.0, abs=1e-6), deck   # 2 × 0.71 + 8.7 = 10.12 Å


def test_a_flag_value_that_does_not_exist_writes_no_deck(tmp_path):
    p, deck = deck_set(tmp_path, DATA / "pair_far.cif", "MOLECULE", flags=("--rejoin", "sometimes"))
    assert p.returncode == 2 and deck is None, p.stdout + p.stderr
    assert "argument --rejoin: invalid choice: 'sometimes'" in p.stderr, p.stderr
    assert all(name in p.stderr.split("invalid choice")[1] for name in ("touching", "nearest", "off")), p.stderr
    p, deck = deck_set(tmp_path, DATA / "pair_far.cif", "MOLECULE", name="margin", flags=("--rejoin-margin=-1",))
    assert deck is None, p.stdout + p.stderr
    assert "Aborting D12 file creation: rejoin_margin must be a number of Å of at least 0, got -1.0" in p.stderr
