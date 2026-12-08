"""The DOS at E_F is 0 for a run with a gap at E_F (U-377, EXT2-03).

CRYSTAL puts an insulator's E_F at its valence-band top; the DOS grid point nearest it can still hold the band
edge's states: SOD's DOSS.DAT has 213.47 states/Hartree at E - E_F = +6.678E-05 and 0 from the next point
(+8.0196E-04) on, an 8.6 eV gap, so "DOS at E_F 15.69 states/eV" was stored beside "metallic: no"; hBN's smeared
valence edge reaches +2.98E-03 Hartree (0.08 eV) before its gap: 0.168. When the DOS analysis finds a gap at E_F
(the rule of dos_is_metallic: an empty window at least 0.1 eV wide within 0.01 Hartree of E_F), the DOS at E_F is 0;
otherwise the value is the one before (the grid point at or above E_F): no metal's value moves. Through mace_cli on
the example suite's DOSS runs; each grid is read here from the run's own DOSS.DAT.
"""
import lzma

import pytest

from test_uxr2_aa_util import SUITE, suite_rows

HARTREE_EV = 27.211386245988


def _blocks(parts):
    """[(energies in Hartree, total DOS)] per spin block of the run's DOSS.DAT (the total is the last column)."""
    (p,) = SUITE.joinpath(*parts).glob("*.DOSS.DAT*")
    raw = p.read_bytes()
    text = (lzma.decompress(raw) if p.name.endswith(".xz") else raw).decode()
    blocks, cur = [], None
    for line in text.splitlines():
        if line.startswith("# NEPTS"):
            continue
        if line.startswith("@") or line.startswith("#"):
            if cur:
                blocks.append(cur)
                cur = None
            continue
        cols = line.split()
        if len(cols) > 1:
            cur = cur or ([], [])
            cur[0].append(float(cols[0]))
            cur[1].append(abs(float(cols[-1])))
    if cur:
        blocks.append(cur)
    return blocks


def _gap_at_fermi(es, ds):
    """An empty window of at least 0.1 eV that starts or ends within 0.01 Hartree of E_F."""
    i = 0
    while i < len(ds):
        if ds[i] == 0.0:
            j = i
            while j + 1 < len(ds) and ds[j + 1] == 0.0:
                j += 1
            near = es[i] <= 0 <= es[j] or min(abs(es[i]), abs(es[j])) <= 0.01
            if near and (es[j] - es[i]) * HARTREE_EV >= 0.1:
                return True
            i = j + 1
        else:
            i += 1
    return False


@pytest.mark.parametrize("parts", [("1-porous", "SOD", "DOSS"), ("3-slab-2d", "hBN", "DOSS")])
def test_an_insulator(tmp_path, parts):
    blocks = _blocks(parts)
    assert len(blocks) == 2 and all(_gap_at_fermi(es, ds) for es, ds in blocks)
    got, _ = suite_rows(tmp_path, *parts)
    assert (got["dos_at_fermi_total"], got["dos_at_fermi_alpha"], got["dos_at_fermi_beta"]) == (0.0, 0.0, 0.0)


def test_sod_grid():
    (es, ds), _ = _blocks(("1-porous", "SOD", "DOSS"))
    i0 = next(i for i, e in enumerate(es) if e >= 0)
    assert (es[i0], ds[i0], es[i0 + 1], ds[i0 + 1]) == (6.6782e-05, 213.47, 8.0196e-04, 0.0)


@pytest.mark.parametrize("parts", [("3-slab-2d", "graphene", "DOSS"), ("3-slab-2d", "4LG_AA", "DOSS")])
def test_a_metal_keeps_its_value(tmp_path, parts):
    blocks = _blocks(parts)
    assert not any(_gap_at_fermi(es, ds) for es, ds in blocks)
    want = [ds[next(i for i, e in enumerate(es) if e >= 0)] / HARTREE_EV for es, ds in blocks]
    got, _ = suite_rows(tmp_path, *parts)
    assert got["dos_at_fermi_total"] == pytest.approx(sum(want), rel=1e-9, abs=1e-12)
