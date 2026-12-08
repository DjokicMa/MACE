"""A BAND run's occupied bands are counted from its electrons (U-383, EXT-05).

CRYSTAL puts E_F at the valence-band top of the SCF k mesh. The suite's hBN slab runs its SCF on a 16x16 mesh that does
not hold K, and its band path M-Gamma-K reaches K, where band 6 tops 75.1 meV above E_F (``hBN_band.BAND.DAT``, 12
electrons, two spin blocks of 30 bands). The old rule took a band as occupied only when its maximum was at most
``mass.OCCUPIED_TOL`` (1 mHa) above E_F, so band 6 was empty: "metal", a Fermi crossing, v_F 224,624 m/s and the masses
m_c 0.00749 and 0.3717. By the count (6 per spin) it is a direct 5.98544 eV gap at K between bands 6 and 7.

The three readers that decide occupation (``band_edges._analyze``, ``mass.band_masses`` through ``mass._edge``,
``AdvancedElectronicAnalyzer.read_band_data``) take ``mass.occupied_counts`` and fall back on the tolerance rule when it
returns None (no .out, counts that are not whole, a count outside the file's bands, a metal by count). Independent
source of the gap and the masses: the band file's own text read here (column 7 minus column 6; a parabola through the
edge point over the 40 meV window).
"""
import lzma
import re
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from test_value_parity_routes import REPO_ROOT, cli

HARTREE_EV = 27.211386245988
SUITE = REPO_ROOT / "examples" / "suite"
CORPUS_BAND = REPO_ROOT / "test" / "BAND"


def _unpack(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.name.endswith(".xz"):
            (dst / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        elif p.is_file():
            (dst / p.name).write_bytes(p.read_bytes())
    return dst


@pytest.fixture()
def hbn(tmp_path):
    """A copy of the suite's hBN BAND folder: (folder, BAND.DAT, .out)."""
    d = _unpack(SUITE / "3-slab-2d" / "hBN" / "BAND", tmp_path / "hBN" / "BAND")
    return d, d / "hBN_band.BAND.DAT", d / "hBN_band.out"


def _text_blocks(dat: Path):
    """(k, bands) per spin block of a BAND.DAT, read from its text here (not through MACE)."""
    text = dat.read_text()
    nk, nb, ns = map(int, re.search(r"NKPT\s+(\d+)\s+NBND\s+(\d+)\s+NSPIN\s+(\d+)", text).groups())
    rows = [[float(x) for x in ln.split()] for ln in text.splitlines()
            if ln.strip() and not ln.startswith(("#", "@", "&"))]
    arr = np.array(rows)
    return arr[:, 0][:nk], [arr[s * nk:(s + 1) * nk, 1:] for s in range(ns)]


def _tolerance_masks(blocks):
    from mace.transport import mass
    return [b.max(axis=0) <= mass.OCCUPIED_TOL for b in blocks]


def _props(db: Path, out_name: str):
    with sqlite3.connect(str(db)) as conn:
        rows = conn.execute("SELECT p.property_name, p.property_value, p.property_value_text FROM properties p "
                            "JOIN calculations c ON c.calc_id = p.calc_id WHERE c.output_file LIKE ?",
                            ("%" + out_name,)).fetchall()
    return {n: (v if v is not None else t) for n, v, t in rows}


def test_hbn_band_is_a_direct_gap_at_k_through_the_cli(hbn, tmp_path):
    folder, _dat, _out = hbn
    cli(tmp_path, "analyze", "--extract-properties", folder.parent, "--db-path", tmp_path / "materials.db")
    p = _props(tmp_path / "materials.db", "hBN_band.out")
    assert p["band_path_gap_type"] == "direct"
    assert (p["band_path_vbm_k"], p["band_path_cbm_k"], p["band_path_direct_gap_k"]) == ("K", "K", "K")
    assert p["band_path_gap_alpha_ev"] == pytest.approx(5.985443730053766, abs=1e-9)
    assert p["band_path_gap_beta_ev"] == pytest.approx(5.985443730053766, abs=1e-9)
    assert p["effective_mass_electron_mc"] == pytest.approx(0.6863443469204827, rel=1e-9)
    assert p["effective_mass_hole_mc"] == pytest.approx(0.5711534662449321, rel=1e-9)
    for gone in ("fermi_level_crossings", "fermi_velocity_mean_m_s", "fermi_velocity_min_m_s",
                 "fermi_velocity_max_m_s", "band_path_fermi_dos_per_atom"):
        assert gone not in p, gone


def test_hbn_gap_and_masses_from_the_band_files_text(hbn):
    """V2: the gap is band 7 - band 6 at K; the masses are a parabola through the edge point at K over 40 meV."""
    _folder, dat, _out = hbn
    k, blocks = _text_blocks(dat)
    a = blocks[0]
    assert np.allclose(blocks[0], blocks[1])
    assert (a[:, 6] - a[:, 5]).min() * HARTREE_EV == pytest.approx(5.985443730053766, abs=2e-5)
    assert a[:, 5].max() * HARTREE_EV == pytest.approx(0.0751, abs=1e-4)          # 75.1 meV above E_F
    assert a[:, 5].max() * HARTREE_EV > 1e-3 * HARTREE_EV                         # beyond the old tolerance
    from mace.transport import mass
    for band, carrier in ((6, "electron"), (5, "hole")):
        col = a[:, band]
        j = len(col) - 1                                                          # K, the path's last point
        win = mass.WINDOW_MEV / 1000 / HARTREE_EV
        pts = [i for i in range(j, -1, -1) if abs(col[i] - col[j]) <= win]
        pts = pts[:next((n for n in range(1, len(pts)) if pts[n] != pts[n - 1] - 1), len(pts))]
        x, y = k[pts] - k[j], col[pts] - col[j]
        m_text = abs(1 / (2 * float((x * x) @ y / ((x * x) @ (x * x)))))
        m = mass.band_masses(dat, carrier, dim=2)
        assert m["bands"] == [band + 1]
        assert m["m_c"] == pytest.approx(m_text, rel=0.02), (carrier, m["m_c"], m_text)


def test_occupied_counts_and_the_three_readers(hbn):
    _folder, dat, _out = hbn
    from mace.properties.defs import band_edges
    from mace.transport import mass
    from mace.utils.advanced_electronic_analyzer import AdvancedElectronicAnalyzer
    assert mass.occupied_counts(dat) == (6, 6)
    r = band_edges.analyze(dat)
    assert (r["character"], r["vbm"]["band"], r["cbm"]["band"], r["vbm"]["label"]) == ("direct", 6, 7, "K")
    assert not r.get("fermi_crossings")
    assert mass.band_masses(dat, "electron", dim=2)["bands"] == [7]
    assert mass.band_masses(dat, "hole", dim=2)["bands"] == [6]
    ev, ec, k, _e = AdvancedElectronicAnalyzer().read_band_data(dat)
    assert ev * HARTREE_EV == pytest.approx(0.0750762, abs=1e-6)
    assert ec * HARTREE_EV == pytest.approx(6.0605199, abs=1e-6)


def _edit_out(out: Path, old: str, new: str):
    text = out.read_text()
    assert old in text
    out.write_text(text.replace(old, new))


@pytest.mark.parametrize("old,new,why", [
    ("SUMMED SPIN DENSITY    0.00000000", "SUMMED SPIN DENSITY    0.50000000", "a count that is not whole"),
    ("N. OF ELECTRONS PER CELL    12", "N. OF ELECTRONS PER CELL    80", "a count above the file's 30 bands"),
    ("FROM BAND   1 TO BAND  30", "FROM BAND  10 TO BAND  30", "a count below 1 (the file starts above it)"),
])
def test_no_count_falls_back_on_the_tolerance_rule(hbn, old, new, why):
    _folder, dat, out = hbn
    from mace.properties.defs import band_edges
    from mace.transport import mass
    _edit_out(out, old, new)
    assert mass.occupied_counts(dat) is None, why
    blocks = mass.read_band(dat).blocks
    assert all((a == b).all() for a, b in zip(mass.occupied_masks(blocks, None), _tolerance_masks(blocks)))
    assert band_edges.analyze(dat)["character"] == "metal or semimetal (no DOS to tell)"


def test_no_out_beside_the_band_file_is_the_tolerance_rule(hbn):
    _folder, dat, out = hbn
    from mace.transport import mass
    out.unlink()
    assert mass.occupied_counts(dat) is None


def test_a_band_file_from_band_3_keeps_the_rows(hbn, tmp_path):
    """The suite's hBN cut to bands 3-30 (its two 1s core bands dropped; the .out's range says so)."""
    folder, dat, out = hbn
    from mace.properties.defs import band_edges
    from mace.transport import mass
    full = band_edges.analyze(dat)
    full_e = mass.band_masses(dat, "electron", dim=2)["m_c"]
    cut = _unpack(folder, tmp_path / "cut" / "BAND")
    cdat = cut / "hBN_band.BAND.DAT"
    lines = []
    for ln in cdat.read_text().splitlines():
        if ln.startswith("# NKPT"):
            ln = ln.replace("NBND    30", "NBND    28")
        elif ln.strip() and not ln.startswith(("#", "@", "&")):
            v = ln.split()
            ln = "  ".join([v[0]] + v[3:])
        lines.append(ln)
    cdat.write_text("\n".join(lines) + "\n")
    _edit_out(cut / "hBN_band.out", "FROM BAND   1 TO BAND  30", "FROM BAND   3 TO BAND  30")
    assert mass.occupied_counts(cdat) == (4, 4)
    r = band_edges.analyze(cdat, 3)
    assert (r["character"], r["vbm"]["band"], r["cbm"]["band"]) == ("direct", 6, 7)
    assert r["gap_ev"] == pytest.approx(full["gap_ev"], abs=1e-12)
    assert mass.band_masses(cdat, "electron", dim=2)["m_c"] == pytest.approx(full_e, rel=1e-12)


@pytest.mark.parametrize("rel", ["1-porous/SOD/BAND/SOD_band", "2-dense-3d/diamond/BAND/diamond_band",
                                 "3-slab-2d/graphene/BAND/graphene_band",
                                 "4-polymer-1d/polyacetylene/BAND/polyacetylene_band"])
def test_the_other_suite_band_runs_keep_their_occupation(rel, tmp_path):
    """SOD (VBM 8.7 meV above E_F), diamond, graphene (gapless: the Dirac point touches E_F), polyacetylene: the
    count and the tolerance mark the same bands, so none of their stored rows moves."""
    from mace.transport import mass
    src = SUITE / rel
    d = _unpack(src.parent, tmp_path / "b")
    dat = d / (src.name + ".BAND.DAT")
    counts = mass.occupied_counts(dat)
    assert counts is not None and len(counts) == 2
    blocks = mass.read_band(dat).blocks
    assert all((a == b).all() for a, b in zip(mass.occupied_masks(blocks, counts), _tolerance_masks(blocks)))


@pytest.mark.skipif(not CORPUS_BAND.is_dir(), reason="needs the real CRYSTAL output corpus at test/")
def test_every_corpus_band_file_keeps_its_occupation():
    """The 76 band files of the corpus (every one spin-polarized): the count marks the bands the tolerance marked,
    or there is no count (the gapless runs whose bands overlap by count, e.g. the 4LG stacks); nothing moves."""
    from mace.transport import mass
    files = sorted(CORPUS_BAND.glob("*.BAND.DAT"))
    assert len(files) == 76
    none = []
    for dat in files:
        counts = mass.occupied_counts(dat)
        try:
            blocks = mass.read_band(dat).blocks
        except mass.MassError:              # no trustworthy E_F (a spin-locked SCF without a count): no band rows
            continue
        if counts is None:
            none.append(dat.name)
        same = all((a == b).all() for a, b in zip(mass.occupied_masks(blocks, counts), _tolerance_masks(blocks)))
        assert same, dat.name
    assert "4LG_2x2_AA_opt_HSESOL3C_optimized_band.BAND.DAT" in none          # a metal by count
