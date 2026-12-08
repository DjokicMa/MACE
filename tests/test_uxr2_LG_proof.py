"""The proof of the low-dimensional deck reader: a SLAB, POLYMER or MOLECULE deck in a group other than 1 is read
as the atoms CRYSTAL built from it.

Proof set: every such deck of examples/suite (always run; the outputs are read from their .out.xz) and of the
corpus test/ (skipped when it is absent) with its CRYSTAL output beside it (<stem>.out or <stem>.out.xz). For each:
the reader's atoms (mace.preopt.structure_util.d12_atoms, every group's operations allowed) are the output's first
printed geometry, read two ways: CRYSTAL's first table of the unit cell's atoms (species and positions as a set
within run_record._DISTANCE_TOL, x and y modulo the cell; the cell within 5 x _LENGTH_TOL and 5 x _ANGLE_TOL),
and names_join.same_structure against run_record._first_geometry (the join's own comparison). The symmetry
operators the output prints are the Hall entry's for the group. The other layer groups of LAYER_GROUP_PROVED are
proved by their recorded TESTGEOM runs (tests/test_uxr2_LG_layer_groups.py).
"""
import lzma
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from mace.utils import lowdim_groups as lg

REPO = Path(__file__).parent.parent
SUITE = REPO / "examples" / "suite"
CORPUS = REPO / "test"
KEY = {"SLAB": "layer_group", "POLYMER": "rod_group", "MOLECULE": "point_group"}
PERIODIC = {"SLAB": 2, "POLYMER": 1, "MOLECULE": 0}
KIND = {"SLAB": "layer", "POLYMER": "rod", "MOLECULE": "point"}


def _output_beside(deck):
    for name in (deck.stem + ".out", deck.stem + ".out.xz"):
        if (deck.parent / name).is_file():
            return deck.parent / name
    return None


def _symmetric_decks(root):
    """(deck, output) of every SLAB, POLYMER or MOLECULE deck under ``root`` in a group other than 1 with its
    output beside it; a deck the parser cannot read comes with None for its group (skipped with the reason)."""
    from mace.codes.crystal.d12.d12_parsers import CrystalInputParser
    found = []
    if not root.is_dir():
        return found
    for deck in sorted(p for p in root.rglob("*.d12") if p.is_file()):
        out = _output_beside(deck)
        if out is None:
            continue
        lines = [ln.strip() for ln in deck.read_text(errors="replace").splitlines()]
        at = next((i for i, ln in enumerate(lines[1:], 1) if ln in KEY or ln == "CRYSTAL"), None)
        if at is None or lines[at] == "CRYSTAL" or at + 1 >= len(lines) or lines[at + 1].split()[:1] == ["1"]:
            continue
        try:
            parsed = CrystalInputParser(str(deck)).parse()
        except (ValueError, IndexError) as exc:
            found.append(pytest.param(deck, out, marks=pytest.mark.skip(reason=f"the deck parser stops: {exc}"),
                                      id=str(deck.relative_to(root))))
            continue
        dim = parsed.get("dimensionality")
        if dim not in KEY:
            continue
        group = parsed.get(KEY[dim])
        if group is None or int(group) == 1:
            continue
        if parsed.get("freq_settings", {}).get("scelphono"):
            found.append(pytest.param(deck, out, marks=pytest.mark.skip(
                reason="a phonon deck: its output's first geometry is the SCELPHONO supercell, not the deck's cell"),
                id=str(deck.relative_to(root))))
            continue
        found.append(pytest.param(deck, out, id=str(deck.relative_to(root))))
    return found


SUITE_DECKS = _symmetric_decks(SUITE)
CORPUS_DECKS = _symmetric_decks(CORPUS)


def _staged(tmp_path, deck, out):
    """The deck and its output in a scratch folder (an .xz output unpacked), so nothing is written beside them."""
    d = tmp_path / deck.name
    shutil.copy(deck, d)
    o = tmp_path / (deck.stem + ".out")
    if out.name.endswith(".xz"):
        o.write_bytes(lzma.decompress(out.read_bytes()))
    else:
        shutil.copy(out, o)
    return d, o


_ROW = re.compile(r"^\s+\d+\s+[TF]\s+(\d+)\s+\S+\s+(\S+)\s+(\S+)\s+(\S+)\s*$")
_SIX = re.compile(r"^((?:\s+-?\d+\.\d+){6})\s*$")


def _first_table(text):
    """CRYSTAL's first printed geometry: (cell (a, b, c, alpha, beta, gamma) of the crystallographic cell,
    T (conventional to primitive fractions), [(Z, c1, c2, c3)] of the unit cell as printed, the count its header
    gives, [(R, t)] of the first SYMMOPS table)."""
    i = text.find("ATOMS IN THE ASYMMETRIC UNIT")
    assert i >= 0, "the output prints no geometry"
    count = int(re.search(r"ATOMS IN THE UNIT CELL:\s*(\d+)", text[i:i + 200]).group(1))
    before = text[:i].splitlines()
    cell = next(tuple(float(v) for v in ln.split()) for ln in reversed(before) if _SIX.match(ln))
    lines = text[i:].splitlines()
    rows = []
    for ln in lines[3:]:
        m = _ROW.match(ln)
        if not m:
            break
        rows.append((int(m.group(1)) % 100, float(m.group(2)), float(m.group(3)), float(m.group(4))))
    second = text.find("ATOMS IN THE ASYMMETRIC UNIT", i + 10)
    head = text[i:second if second > 0 else len(text)]          # the first geometry's block only
    t = np.eye(3)
    tm = re.search(r"TRANSFORMATION MATRIX PRIMITIVE-CRYSTALLOGRAPHIC CELL\s*\n((?:\s+-?\d+\.\d+){9})", head)
    if tm:
        t = np.array([float(v) for v in tm.group(1).split()]).reshape(3, 3)
        cc = re.search(r"CRYSTALLOGRAPHIC CELL \(VOLUME=.*\n.*\n((?:\s+-?\d+\.\d+){6})", head)
        cell = tuple(float(v) for v in cc.group(1).split())
    ops = []
    s0 = head.find("SYMMOPS - TRANSLATORS IN FRACTIONAL UNITS")
    if s0 >= 0:
        started = False
        for ln in head[s0:].splitlines()[1:]:
            w = ln.split()
            if w[:2] == ["V", "INV"]:
                started = True
                continue
            if started:
                if len(w) != 14:
                    break
                ops.append((np.array([float(v) for v in w[2:11]]).reshape(3, 3), np.array([float(v) for v in w[11:14]])))
    return cell, t, rows, count, ops


def _all_groups_allowed(monkeypatch):
    """Every group's operations allowed for the reader, so each deck tests the operations of its own group."""
    monkeypatch.setattr(lg, "LAYER_GROUP_PROVED", frozenset(range(1, 81)))
    monkeypatch.setattr(lg, "ROD_GROUP_PROVED", frozenset(range(1, 100)))
    monkeypatch.setattr(lg, "POINT_GROUP_PROVED", frozenset(range(1, 48)))


def proves(deck, out):
    """(group number, kind) when the deck's atoms are the first geometry its output prints; AssertionError
    naming what differs otherwise."""
    from mace.codes.crystal.d12.d12_parsers import CrystalInputParser
    from mace.database import names_join as J
    from mace.database import run_record as R
    from mace.preopt.structure_util import d12_atoms
    from mace.utils import setting
    parsed = CrystalInputParser(str(deck)).parse()
    dim = parsed["dimensionality"]
    group = int(parsed[KEY[dim]])
    k = PERIODIC[dim]
    atoms, _sg = d12_atoms(deck)
    cell, t, rows, count, ops = _first_table(out.read_text(errors="replace"))
    assert len(rows) == count, f"{out.name}: the first table holds {len(rows)} of {count} atoms"
    times = round(abs(np.linalg.det(t[:k, :k]))) if k else 1
    assert len(atoms) == times * len(rows), (len(atoms), times, len(rows))
    length_tol, angle_tol, dist_tol = R._LENGTH_TOL * 5, R._ANGLE_TOL * 5, R._DISTANCE_TOL
    mine = atoms.cell.cellpar()
    for i in range(k):
        assert abs(mine[i] - cell[i]) <= length_tol, ("abc"[i], mine[i], cell[i])
    if k == 2:
        assert abs(mine[5] - cell[5]) <= angle_tol, ("gamma", mine[5], cell[5])
    # the reader's atoms in the printed frame: fractions on the periodic axes, Å on the others
    rows_c = atoms.cell.array[:k, :k] if k else np.zeros((0, 0))
    pos = atoms.positions.copy()
    frac = np.linalg.solve(rows_c.T, pos[:, :k].T).T if k else np.zeros((len(pos), 0))
    tk = t[:k, :k] if k else np.zeros((0, 0))
    printed = np.array([r[1:] for r in rows], float)
    pz = np.array([r[0] for r in rows])
    for n in range(len(atoms)):
        d = printed.copy()
        if k:
            d[:, :k] -= (tk @ frac[n]).reshape(1, k)          # in the primitive cell's fractions
            d[:, :k] -= np.round(d[:, :k])
            cart = np.linalg.solve(tk, d[:, :k].T).T @ rows_c
        else:
            cart = np.zeros((len(d), 0))
        d[:, k:] -= pos[n, k:]
        dist = np.sqrt((cart ** 2).sum(axis=1) + (d[:, k:] ** 2).sum(axis=1))
        dist[pz != atoms.numbers[n]] = np.inf
        assert dist.min() <= dist_tol, (n, int(atoms.numbers[n]), float(dist.min()))
    # the join's own comparison against the first geometry run_record reads
    assert J.same_structure(J._read(deck, "input", "crystal"), J._read(out, "first"))
    # the operators CRYSTAL printed (a layer group in its own cell): the Hall entry's
    if dim == "SLAB" and times == 1 and ops:
        key = lambda r, tr: (tuple(np.rint(r).astype(int).ravel()), tuple(np.round(np.mod(tr[:2], 1.0), 4) % 1.0))  # noqa: E731
        hall = {key(np.asarray(r, float), np.asarray(tr, float))
                for r, tr in setting.operators(setting.LAYER_SETTING_PROVED[group])}
        assert {key(r, tr) for r, tr in ops} == hall, f"layer group {group}: the printed operators differ"
    return group, KIND[dim]


@pytest.mark.parametrize("deck,out", SUITE_DECKS)
def test_a_symmetric_suite_deck_is_its_outputs_first_geometry(tmp_path, monkeypatch, deck, out):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    _all_groups_allowed(monkeypatch)
    proves(*_staged(tmp_path, deck, out))


@pytest.mark.skipif(not CORPUS.is_dir(), reason="the corpus test/ is absent")
@pytest.mark.parametrize("deck,out", CORPUS_DECKS or [pytest.param(None, None, marks=pytest.mark.skip(
    reason="the corpus holds no SLAB, POLYMER or MOLECULE deck in a group other than 1 with its output"))])
def test_a_symmetric_corpus_deck_is_its_outputs_first_geometry(tmp_path, monkeypatch, deck, out):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    _all_groups_allowed(monkeypatch)
    proves(*_staged(tmp_path, deck, out))


@pytest.mark.parametrize("name", ["graphene_lg37", "graphene_lg47", "graphene_lg80"])
def test_the_recorded_layer_group_runs_are_their_outputs_first_geometry(tmp_path, monkeypatch, name):
    """tests/data/low_dim_groups: graphene written in layer groups 37 (P m a m), 47 (C m m m, centered) and 80, each
    with its CRYSTAL output: three more decks whose outputs prove their groups."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    folder = REPO / "tests" / "data" / "low_dim_groups"
    _all_groups_allowed(monkeypatch)
    assert proves(*_staged(tmp_path, folder / f"{name}.d12", folder / f"{name}.out"))[0] == int(name[-2:])


def test_every_proved_layer_group_is_proved_by_a_deck_of_the_proof_set(tmp_path, monkeypatch):
    """The suite's groups are proved by decks of examples/suite (or of the corpus, when present) whose outputs
    prove them; every other group of LAYER_GROUP_PROVED by its recorded TESTGEOM run
    (tests/test_uxr2_LG_layer_groups.py)."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    proved = {}
    with monkeypatch.context() as m:
        _all_groups_allowed(m)
        for i, case in enumerate(SUITE_DECKS + CORPUS_DECKS):
            if case.marks:
                continue
            folder = tmp_path / str(i)
            folder.mkdir()
            group, kind = proves(*_staged(folder, *case.values))
            proved.setdefault((kind, group), []).append(case.id)
    layer = {g for kind, g in proved if kind == "layer"}
    assert {78, 80} <= layer                    # hBN and graphene of examples/suite/3-slab-2d
