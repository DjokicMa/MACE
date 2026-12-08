"""The surface kinds (BUILDER §15.7, PB-N1a): surface.interface (pymatgen's ZSL lattice match of two 2D layers, the film
strained onto the open structure) and surface.adsorbate (a molecule on a site pymatgen's AdsorbateSiteFinder lists).

Sources of the expected values (VERIFY_RULES V2):
- the lattice constants and atoms of graphene and h-BN: the example suite's decks and outputs, read as text by
  ``tests/test_bld_moire.py``'s helpers (imported): ``graphene_sp.d12`` line 4 "2.46120000", ``hBN_sp.d12`` line 4
  "2.49485643", the outputs' "ATOMS IN THE UNIT CELL" tables (2 atoms per cell each);
- MoS2: ``ase.build.mx2("MoS2")`` with its default a = 3.18 Å (``mx2(formula='MoS2', kind='2H', a=3.18,
  thickness=3.19, ...)``, the signature read on ASE 3.25.0 in the test environment), 3 atoms per cell;
- a 1 × 1 match: the film's engineering strain ε = (a_substrate − a_film) / a_film on both vectors, from those two
  numbers ((2.4612 − 2.49485643) / 2.49485643 = −1.349 % for h-BN on graphene); pymatgen's own strain of the match is
  its Green-Lagrange strain, ε + ε²/2 (1e-4 away at 1.35 %);
- larger matches: hand arithmetic on hexagonal lattices (``_smallest``). A lattice vector of a hexagonal lattice has
  length a·√N with N = i² + ij + j² (a Löschian number); a supercell vector of the film matches one of the substrate
  within the strain limit t when |a_s·√N_s / (a_f·√N_f) − 1| ≤ t. Each supercell's two vectors are such vectors at
  60°-120° (ZSL reduces them), so a supercell holds at least as many cells as the smallest N that has a partner, and
  the √N × √N supercells (60°, no angle strain) reach it: h-BN on graphene at t = 0.01 gives N_f = 27, N_s = 28;
  MoS2 on graphene at t = 0.03 gives N_f = 4, N_s = 7. ZSL's area-ratio rule (|A_f/A_s − N_s/N_f| < 0.09, its
  ``generate_sl_transformation_sets``) holds for both; atom counts = cells × atoms per cell;
- the ZSL and site-finder defaults: ``inspect.signature`` of the installed pymatgen's ``ZSLGenerator.__init__``
  (max_area_ratio_tol=0.09, max_area=400, max_length_tol=0.03, max_angle_tol=0.01; read on 2025.4.24 and 2026.10.24)
  and ``AdsorbateSiteFinder.find_adsorption_sites`` (distance=2.0);
- the adsorbate's height: the ``adsorbate.height`` value given (the site finder's ``distance`` above the surface
  atoms); the atom counts: the layer's atoms × the supercell's determinant + the molecule's atoms as written;
- the refusal texts: read from ``mace.builder.surfaces`` (BK104; R-surf-1 to R-surf-3 are the contract's §15.7 words)
  and ``mace.builder.deps``, never copied.
pymatgen cases skip without pymatgen and RDKit cases without RDKit (each case says why); none imports
``mace.database`` (pymatgen pulls pandas: the pyarrow import-order class).
"""
import inspect
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mace.core.refusal import RefusedError
from test_bld_moire import _deck_a, _extxyz, _hex_layer, _out_file

REPO = Path(__file__).resolve().parents[1]
INTERFACE, ADSORBATE = "surface.interface", "surface.adsorbate"
MGO = REPO / "examples" / "gui" / "structures" / "MgO.cif"
A_MOS2 = 3.18                                    # ase.build.mx2's default a (module docstring)


def _pmg():
    pytest.importorskip("pymatgen", reason="the surface kinds need pymatgen (the optional set)")
    pytest.importorskip("ase", reason="reading the suite's outputs needs ASE")


def _rdkit():
    pytest.importorskip("rdkit", reason="the adsorbate's molecule needs RDKit (the optional set)")


def _s():
    from mace.builder import surfaces
    return surfaces


def _b():
    from mace import builder
    return builder


def _run(kind, source, **values):
    b = _b()
    return b.run(b.get(kind), source=source, values=values)


def _hex_area(a):
    return a * a * math.sqrt(3.0) / 2.0


def _loschian(n):
    return any(i * i + i * j + j * j == n for i in range(n + 1) for j in range(n + 1))


def _smallest(a_film, a_sub, tol, ratio_tol=0.09, limit=200):
    """(N_f, N_s): the fewest substrate cells whose supercell vectors have a film partner within ``tol`` (module
    docstring), with ZSL's area-ratio rule; the film's count is that partner's (it is unique for these layers)."""
    numbers = [n for n in range(1, limit) if _loschian(n)]
    r = _hex_area(a_film) / _hex_area(a_sub)
    for ns in numbers:
        partners = [nf for nf in numbers if abs(a_sub * math.sqrt(ns) / (a_film * math.sqrt(nf)) - 1.0) <= tol
                    and abs(r - ns / nf) < ratio_tol]
        if partners:
            assert len(partners) == 1, (ns, partners)
            return partners[0], ns
    raise AssertionError("no partner")


def _mos2(tmp_path):
    """ase.build.mx2's MoS2 layer as a 2D structure file (extended XYZ, pbc "T T F")."""
    from ase.build import mx2
    from mace.core.structure import Structure
    atoms = mx2("MoS2")
    assert atoms.cell[0][0] == pytest.approx(A_MOS2)
    s = Structure.from_cell(list(atoms.numbers), atoms.positions.tolist(), [atoms.cell[0], atoms.cell[1], None],
                            pbc=(True, True, False))
    return s, _extxyz(tmp_path / "MoS2.extxyz", s)


def _z(s):
    return [p[2] for p in s.positions]


# --- 1-5: the interface -------------------------------------------------------------------------------------------

def test_hbn_on_graphene_one_by_one(tmp_path):
    """(1) graphene (the open structure) under h-BN: the 1 × 1 match, h-BN compressed onto graphene."""
    _pmg()
    s_mod = _s()
    g = _hex_layer("graphene")
    a_g, a_b = _deck_a("graphene"), _deck_a("hBN")
    film = _out_file(tmp_path, "hBN")
    built = _run(INTERFACE, g, **{"interface.film": {"path": str(film)}})
    s, info = built.structure, built.info
    assert (info["match"], info["film_cells"], info["substrate_cells"]) == (1, 1, 1)
    assert info["area"] == pytest.approx(_hex_area(a_g), abs=1e-9)
    eps = (a_g - a_b) / a_b
    assert eps < 0 and round(100 * eps, 3) == -1.349
    assert info["strain"] == pytest.approx([eps, eps], abs=1e-6)
    assert info["angle_strain"] == pytest.approx(0.0, abs=1e-9)
    assert info["pymatgen_strain"] == pytest.approx([eps, eps], abs=1e-3)
    assert info["pymatgen_strain"] == pytest.approx([eps + eps * eps / 2] * 2, abs=1e-9)    # Green-Lagrange
    # the substrate keeps its lattice: g's b, -1.2306, is the SLAB deck's a (2.4612, four decimals) halved; the match
    # ZSL lists first may be a 1 x 1 supercell turned by 60 degrees (which one depends on the last bits of the cell),
    # whose vectors come back into MACE's frame (a along +x) by a rotation that leaves its rounding (-1.2305999999999993
    # on dev-amd24): compared to 1e-12 A, far below the deck's 1e-4 A (F2-SURF-FLOAT, common part 5.3 a)
    assert s.lattice[0] == pytest.approx(g.lattice[0], abs=1e-12) and s.lattice[2] is None
    assert s.lattice[1] == pytest.approx(g.lattice[1], abs=1e-12)
    assert s.pbc == (True, True, False)
    assert list(s.numbers) == [6, 6, 5, 7]
    z = _z(s)
    assert max(z[2:]) - min(z[:2]) == pytest.approx(0.0 + 3.0 + 0.0, abs=0.01)    # flat layers, the 3 Å gap
    assert min(z[2:]) > max(z[:2])                                                   # the film above, +z
    assert built.report == {k: v for k, v in info.items() if k not in ("record", "seed")}
    assert f"match 1 of {info['matches']:,}" in built.summary and "film strain -1.35 % and -1.35 %" in built.summary
    # swapped: h-BN is the open structure and graphene the film: the sign and the denominator swap
    h = _hex_layer("hBN")
    other = _run(INTERFACE, h, **{"interface.film": {"path": str(_out_file(tmp_path, "graphene"))}}).info
    assert other["strain"] == pytest.approx([(a_b - a_g) / a_g] * 2, abs=1e-6) and other["strain"][0] > 0
    assert other["area"] == pytest.approx(_hex_area(a_b), abs=1e-9)
    assert s_mod.R_SURF_1.startswith("No lattice match within {area} Å² and {strain} strain")


def test_a_one_percent_strain_limit_needs_the_27_28_supercell(tmp_path):
    """(2) interface.max_strain=0.01: the V2 arithmetic predicts 27 h-BN cells on 28 graphene cells (inside 400 Å²),
    so a larger supercell, not R-surf-1."""
    _pmg()
    a_g, a_b = _deck_a("graphene"), _deck_a("hBN")
    nf, ns = _smallest(a_b, a_g, 0.01)
    assert (nf, ns) == (27, 28)
    assert ns * _hex_area(a_g) < 400.0
    built = _run(INTERFACE, _hex_layer("graphene"),
                 **{"interface.film": {"path": str(_out_file(tmp_path, "hBN"))}, "interface.max_strain": 0.01})
    info = built.info
    assert (info["film_cells"], info["substrate_cells"]) == (nf, ns)
    assert info["area"] == pytest.approx(ns * _hex_area(a_g), abs=1e-6)
    assert built.structure.n_sites == 2 * ns + 2 * nf == 110
    assert max(abs(x) for x in info["strain"]) <= 0.01
    want = a_g * math.sqrt(ns) / (a_b * math.sqrt(nf)) - 1.0                           # +0.46 %
    assert info["strain"] == pytest.approx([want, want], abs=1e-9)
    # a limit below every pair up to the area limit: R-surf-1 with the two limits
    with pytest.raises(RefusedError) as exc:
        _run(INTERFACE, _hex_layer("graphene"), **{"interface.film": {"path": str(_out_file(tmp_path, "hBN"))},
                                                   "interface.max_strain": 0.01, "interface.max_area": 100.0})
    assert [r.reason for r in exc.value.refusals] == [_s().R_SURF_1.format(area="100", strain="1 %")]


def test_a_match_beyond_the_count_is_refused_with_both_numbers(tmp_path):
    """(3) R-surf-2."""
    _pmg()
    g = _hex_layer("graphene")
    values = {"interface.film": {"path": str(_out_file(tmp_path, "hBN"))}, "interface.max_strain": 0.01}
    n = _run(INTERFACE, g, **values).info["matches"]
    assert n > 1
    last = _run(INTERFACE, g, **values, **{"interface.match": n}).info
    assert last["match"] == n and last["area"] <= 400.0 + 1e-9
    with pytest.raises(RefusedError) as exc:
        _run(INTERFACE, g, **values, **{"interface.match": n + 1})
    assert [r.reason for r in exc.value.refusals] == [_s().R_SURF_2.format(k=n + 1, n=n)]


def test_mos2_on_graphene(tmp_path):
    """(4) MoS2 (ASE's layer) on graphene within the area limit: 4 MoS2 cells on 7 graphene cells, 26 atoms."""
    _pmg()
    a_g = _deck_a("graphene")
    nf, ns = _smallest(A_MOS2, a_g, 0.03)
    assert (nf, ns) == (4, 7)
    mos2, path = _mos2(tmp_path)
    built = _run(INTERFACE, _hex_layer("graphene"), **{"interface.film": {"path": str(path)}})
    s, info = built.structure, built.info
    assert (info["film_cells"], info["substrate_cells"]) == (nf, ns)
    assert s.n_sites == 2 * ns + 3 * nf == 26
    assert sorted(set(s.numbers)) == [6, 16, 42] and s.numbers.count(42) == nf
    want = a_g * math.sqrt(ns) / (A_MOS2 * math.sqrt(nf)) - 1.0                        # +2.39 %
    assert info["strain"] == pytest.approx([want, want], abs=1e-6)
    assert info["pymatgen_strain"] == pytest.approx(info["strain"], abs=1e-3)
    assert info["area"] == pytest.approx(ns * _hex_area(a_g), abs=1e-6)
    z = _z(s)
    film_z = [z[i] for i, q in enumerate(s.numbers) if q != 6]
    thick = max(_z(mos2)) - min(_z(mos2))
    assert max(z) - min(z) == pytest.approx(0.0 + 3.0 + thick, abs=0.01)             # no vacuum
    assert min(film_z) == pytest.approx(max(z[i] for i, q in enumerate(s.numbers) if q == 6) + 3.0, abs=1e-9)
    assert s.pbc == (True, True, False) and s.lattice[2] is None


def test_film_refusals_and_the_parameter_keys(tmp_path):
    """(5) No film: the registry's required-parameter refusal; a 3D film: refused as not 2D; no film_material."""
    _pmg()
    b = _b()
    k = b.get(INTERFACE)
    assert [s.key for s in k.params] == ["interface.film", "interface.gap", "interface.max_area",
                                         "interface.max_strain", "interface.max_angle_strain",
                                         "interface.max_area_ratio", "interface.match"]
    g = _hex_layer("graphene")
    with pytest.raises(RefusedError) as exc:
        b.run(k, source=g, values={})
    film = [r for r in exc.value.refusals if r.axis == "interface.film"]
    assert film and film[0].reason.endswith("needs a value"), exc.value.refusals
    with pytest.raises(RefusedError) as exc:
        b.run(k, source=g, values={"interface.film": {"path": str(MGO)}})
    assert _s().R_SURF_FILM.format(name="MgO.cif", dim="3D") in [r.reason for r in exc.value.refusals]


# --- 6-7: the adsorbate -------------------------------------------------------------------------------------------

def _graphene_out(tmp_path):
    from mace.builder import cli
    return cli.read_structure(_out_file(tmp_path, "graphene"))


@pytest.mark.parametrize("site", ["ontop", "bridge"])
def test_oxygen_on_graphene_sites(site):
    """(6) One O atom on graphene's ontop and bridge sites: adsorbate.height above the plane, one atom more."""
    _pmg()
    _rdkit()
    g = _hex_layer("graphene")
    for height in (2.0, 3.5):
        built = _run(ADSORBATE, g, **{"adsorbate.molecule": "O", "adsorbate.site": site,
                                      "adsorbate.height": height, "seed": 1})
        s = built.structure
        assert s.n_sites == g.n_sites + 1 and s.numbers[-1] == 8
        assert _z(s)[-1] - max(_z(g)) == pytest.approx(height, abs=1e-9)
        assert s.lattice[:2] == g.lattice[:2] and s.pbc == (True, True, False)
        assert built.info["site"] == site and built.info["index"] == 1


def test_graphenes_hollow_is_its_hexagon_center_and_mos2_keeps_its_hollows(monkeypatch, tmp_path):
    """(6) pymatgen's site finder lists no hollow site on graphene's honeycomb (its triangulation of the hexagon gives
    obtuse triangles, which ``no_obtuse_hollow`` drops; the hexagon center comes out as a bridge): MACE offers that
    center as the hollow site (F456-80: six C at a/√3 = 1.421 Å in plane, a = the deck's 2.4612 Å), and MoS2's two
    hollows are found; with the finder patched to return no hollow, MoS2 is refused (R-surf-3: its bridge is no
    ring center)."""
    import numpy as np
    _pmg()
    _rdkit()
    s_mod = _s()
    g = _hex_layer("graphene")
    built = _run(ADSORBATE, g, **{"adsorbate.molecule": "O", "adsorbate.site": "hollow", "seed": 1})
    o = np.asarray(built.structure.positions[-1], float)
    cell = np.asarray(g.lattice[:2], float)[:, :2]
    c = [np.asarray(p, float)[:2] + i * cell[0] + j * cell[1] for p in g.positions for i in range(-2, 3)
         for j in range(-2, 3)]
    d = np.sort([np.linalg.norm(x - o[:2]) for x in c])
    r = _deck_a("graphene") / math.sqrt(3.0)
    assert np.all(np.abs(d[:6] - r) < 0.01) and d[6] > r + 0.1, d[:7]
    mos2, _ = _mos2(tmp_path)
    built = _run(ADSORBATE, mos2, **{"adsorbate.molecule": "O", "adsorbate.site": "hollow", "seed": 1})
    assert built.info["sites"] >= 1
    assert _z(built.structure)[-1] - max(_z(mos2)) == pytest.approx(2.0, abs=1e-9)   # above the top S plane
    from pymatgen.analysis.adsorption import AdsorbateSiteFinder
    real = AdsorbateSiteFinder.find_adsorption_sites

    def no_hollow(self, *a, **kw):
        out = real(self, *a, **kw)
        out["hollow"] = []
        return out
    monkeypatch.setattr(AdsorbateSiteFinder, "find_adsorption_sites", no_hollow)
    with pytest.raises(RefusedError) as exc:
        _run(ADSORBATE, mos2, **{"adsorbate.molecule": "O", "adsorbate.site": "hollow"})
    assert [r.reason for r in exc.value.refusals] == [s_mod.R_SURF_3.format(site="hollow")]


def test_hydrogen_on_hbn_and_a_two_by_two_supercell():
    """(6) [H] on h-BN; adsorbate.supercell 2 × 2 multiplies the layer (4 × 2 atoms + 1) and its cell."""
    _pmg()
    _rdkit()
    h = _hex_layer("hBN")
    built = _run(ADSORBATE, h, **{"adsorbate.molecule": "[H]", "seed": 3})
    assert built.structure.n_sites == 3 and built.structure.numbers[-1] == 1
    assert _z(built.structure)[-1] - max(_z(h)) == pytest.approx(2.0, abs=1e-9)
    g = _hex_layer("graphene")
    two = ((2, 0, 0), (0, 2, 0), (0, 0, 1))
    s = _run(ADSORBATE, g, **{"adsorbate.molecule": "O", "adsorbate.supercell": two, "seed": 1}).structure
    assert s.n_sites == 4 * g.n_sites + 1
    assert s.lattice[0] == pytest.approx(tuple(2 * x for x in g.lattice[0]), abs=1e-12)
    assert s.lattice[1] == pytest.approx(tuple(2 * x for x in g.lattice[1]), abs=1e-12)
    est = _b().get(ADSORBATE)
    from mace.builder import resolve
    e = resolve(est.estimate)(g, {"adsorbate.molecule": "O", "adsorbate.supercell": two})
    assert e.n_atoms == 4 * g.n_sites + 1
    with pytest.raises(RefusedError) as exc:
        _run(ADSORBATE, g, **{"adsorbate.molecule": "O", "adsorbate.supercell": ((1, 0, 0), (0, 1, 0), (0, 0, 2))})
    assert [r.axis for r in exc.value.refusals] == ["adsorbate.supercell"]


def _dilate(s, rmsd):
    """Every position scaled about the centroid by 1 + e with e = rmsd / Rg (``test_bld_enumerate_groups``' helper:
    the RMSD of a pure dilation after centering is e * Rg)."""
    from mace.core.structure import Structure
    n = s.n_sites
    c = [sum(p[k] for p in s.positions) / n for k in range(3)]
    rg = math.sqrt(sum((p[k] - c[k]) ** 2 for p in s.positions for k in range(3)) / n)
    e = rmsd / rg
    pos = tuple(tuple(c[k] + (1 + e) * (p[k] - c[k]) for k in range(3)) for p in s.positions)
    return Structure(numbers=s.numbers, positions=pos, lattice=s.lattice)


def test_carbon_monoxide_is_seeded_and_replays_within_embed_tol():
    """(7) CO, carbon down and upright: two builds with one seed equal within EMBED_TOL; a copy moved by half the
    tolerance replays within it and one moved by twice does not (BK107)."""
    _pmg()
    _rdkit()
    from mace.builder import record
    from mace.builder.kinds.molecule import EMBED_TOL
    from mace.builder.kinds.surfaces import KINDS
    assert next(k for k in KINDS if k.id == ADSORBATE).replay_tol == EMBED_TOL == 0.1
    g = _hex_layer("graphene")
    values = {"adsorbate.molecule": "[C-]#[O+]", "seed": 11}
    one, two = _run(ADSORBATE, g, **values).structure, _run(ADSORBATE, g, **values).structure
    assert record._rmsd(one, two) <= EMBED_TOL
    c, o = one.positions[-2], one.positions[-1]
    assert one.numbers[-2:] == (6, 8) and o[2] > c[2]
    assert (o[0], o[1]) == pytest.approx((c[0], c[1]), abs=1e-6)
    assert c[2] - max(_z(g)) == pytest.approx(2.0, abs=1e-9)
    rec = one.origin
    assert record.rebuild(rec, source=g).verdict in ("same", "within_tolerance")
    assert record.rebuild(rec, source=g, compare_with=_dilate(one, EMBED_TOL / 2)).verdict == "within_tolerance"
    assert record.rebuild(rec, source=g, compare_with=_dilate(one, 2 * EMBED_TOL)).verdict == "different"


def test_the_estimate_counts_the_written_atoms():
    """The adsorbate's estimate without pymatgen or RDKit: layer atoms × cells + the SMILES' written atoms."""
    from mace.builder import surfaces
    g = _hex_layer("graphene")
    assert surfaces.adsorbate_estimate(g, {"adsorbate.molecule": "[C-]#[O+]"}).n_atoms == 4
    assert surfaces.adsorbate_estimate(g, {"adsorbate.molecule": "O[H]"}).n_atoms == 4
    assert surfaces.adsorbate_estimate(g, {"adsorbate.molecule": "ClCBr"}).n_atoms == 5
    assert surfaces.adsorbate_estimate(g, {"adsorbate.molecule": "O", "adsorbate.hydrogens": True}).n_atoms is None
    assert surfaces.adsorbate_estimate(g, {}).n_atoms is None


# --- 8-11: imports, the registry and the routes ---------------------------------------------------------------------

def test_no_heavy_import_at_module_level(tmp_path):
    """(8) Neither module imports pymatgen, pandas or RDKit when it is imported (the kinds run in the pool)."""
    code = ("import mace.builder.surfaces, mace.builder.kinds.surfaces, sys; "
            "from mace import builder; builder.get('surface.interface'); builder.get('surface.adsorbate'); "
            "assert not {'pymatgen', 'pandas', 'rdkit'} & set(sys.modules), sorted(sys.modules); print('ok')")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO)
    env["MACE_SITE_CONFIG"] = str(tmp_path / "site.toml")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
                          cwd=str(REPO))
    assert proc.returncode == 0 and proc.stdout.strip() == "ok", proc.stderr[-2000:]


def _offer(structure):
    from mace.core.selection import OfferContext
    return OfferContext(structure=structure)


def test_wrong_sources_and_missing_pymatgen(monkeypatch):
    """(9) 3D, 1D and 0D sources are refused with WRONG_INPUT; without pymatgen both kinds stay listed, grayed with
    MISSING_PACKAGE."""
    from mace import builder as b
    from mace.builder import deps
    from mace.core.structure import Structure
    sources = {3: Structure.from_cell([6], [[0.0, 0.0, 0.0]], [[3.0, 0, 0], [0, 3.0, 0], [0, 0, 3.0]],
                                      pbc=(True, True, True)),
               1: Structure.from_cell([6], [[0.0, 0.0, 0.0]], [[3.0, 0, 0], None, None], pbc=(True, False, False)),
               0: Structure.from_cell([6], [[0.0, 0.0, 0.0]], None, pbc=(False, False, False))}
    for kid in (INTERFACE, ADSORBATE):
        k = b.get(kid)
        for dim, s in sources.items():
            want = deps.WRONG_INPUT.format(kind=k.title, accepted="2D", actual=f"{dim}D")
            assert want in [r.reason for r in b.availability(k, _offer(s))], (kid, dim)
        assert not [r for r in b.availability(k, _offer(_hex_layer("graphene"))) if r.axis == "source"]
    real = deps.status

    def status(name):
        if name == "pymatgen":
            return False, deps.MISSING_PACKAGE.format(kind="{kind}", package="pymatgen", hint="pip install pymatgen")
        return real(name)
    monkeypatch.setattr(deps, "status", status)
    entries = {e["id"]: e for e in b.manifest()["kinds"]}
    for kid in (INTERFACE, ADSORBATE):
        e = entries[kid]
        want = deps.MISSING_PACKAGE.format(kind=e["title"], package="pymatgen", hint="pip install pymatgen")
        assert not e["available"] and want in [r["reason"] for r in e["refusals"]], e["refusals"]


def test_registry_declarations_and_defaults():
    """(10) Ids, titles, orders 10 and 20 before the twisted bilayer's 30, components, pool, replay; the ZSL and
    site-finder defaults are pymatgen's own (read from its signatures)."""
    from mace import builder as b
    from mace.builder.kinds.molecule import EMBED_TOL
    i, a, m = b.get(INTERFACE), b.get(ADSORBATE), b.get("surface.moire")
    assert (i.title, i.group, i.accepts, i.produces, i.components, i.pool, i.seeded, i.replay, i.replay_tol) == (
        "Interface (lattice matched)", "surfaces", (2,), (2,), ("pymatgen",), True, False, "exact", None)
    assert (a.title, a.group, a.accepts, a.produces, a.components, a.pool, a.seeded, a.replay, a.replay_tol) == (
        "Adsorbate on a surface", "surfaces", (2,), (2,), ("pymatgen",), True, True, "tolerance", EMBED_TOL)
    mod = "mace.builder.surfaces:"
    assert (i.fn, a.fn, i.estimate, a.estimate) == (mod + "interface", mod + "adsorbate", None,
                                                    mod + "adsorbate_estimate")
    for k, order, title in ((i, 10, "Interface (Lattice Matched)…"), (a, 20, "Adsorbate on a Surface…")):
        assert (k.placement.category, k.placement.order, k.placement.when, k.placement.menu_title) == (
            "Build: Surfaces", order, "structure", title)
    assert m.placement.order == 30
    surf = sorted((k.placement.order, k.id) for k in b.kinds() if k.placement and
                  k.placement.category == "Build: Surfaces")
    assert [kid for _, kid in surf][:3] == [INTERFACE, ADSORBATE, "surface.moire"]
    assert [s.key for s in a.params] == ["adsorbate.molecule", "adsorbate.hydrogens", "adsorbate.forcefield",
                                         "adsorbate.site", "adsorbate.index", "adsorbate.height",
                                         "adsorbate.supercell"]
    spec = {s.key: s for k in (i, a) for s in k.params}
    assert spec["interface.film"].required and spec["interface.film"].type == "file"
    assert (spec["interface.gap"].default, spec["interface.gap"].units, spec["interface.gap"].constraints.min,
            spec["interface.gap"].constraints.max) == (3.0, "Å", 1.0, 10.0)
    assert spec["interface.max_area"].units == "Å²" and spec["interface.match"].default == 1
    assert (spec["interface.max_area_ratio"].constraints.min, spec["interface.max_area_ratio"].constraints.max) == (
        0.01, 0.5)
    assert spec["interface.max_angle_strain"].advanced and spec["interface.max_area_ratio"].advanced
    assert spec["adsorbate.site"].choices == ("ontop", "bridge", "hollow") and spec["adsorbate.site"].default == "ontop"
    assert (spec["adsorbate.height"].constraints.min, spec["adsorbate.height"].constraints.max) == (0.5, 6.0)
    assert spec["adsorbate.supercell"].default == ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    pytest.importorskip("pymatgen", reason="the defaults are read from pymatgen's signatures")
    from pymatgen.analysis.adsorption import AdsorbateSiteFinder
    from pymatgen.analysis.interfaces.zsl import ZSLGenerator
    zsl = inspect.signature(ZSLGenerator.__init__).parameters
    assert (spec["interface.max_area"].default, spec["interface.max_strain"].default,
            spec["interface.max_angle_strain"].default, spec["interface.max_area_ratio"].default) == (
        zsl["max_area"].default, zsl["max_length_tol"].default, zsl["max_angle_tol"].default,
        zsl["max_area_ratio_tol"].default)
    sites = inspect.signature(AdsorbateSiteFinder.find_adsorption_sites).parameters
    assert spec["adsorbate.height"].default == sites["distance"].default


def _env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_CONFIG_DIR=str(tmp_path / "cfg"),
               XDG_CONFIG_HOME=str(tmp_path / "xdgc"), XDG_DATA_HOME=str(tmp_path / "xdgd"),
               XDG_CACHE_HOME=str(tmp_path / "xdgk"))
    return env


def _cli(tmp_path, *args):
    return subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "build", "run", *map(str, args)],
                          capture_output=True, text=True, timeout=600, env=_env(tmp_path), cwd=str(tmp_path),
                          stdin=subprocess.DEVNULL)


def _mcp(root, kind, args):
    """One in-process MCP call served from ``root``. File History's served folder is one value per process (the MCP
    context sets it only when it is unset, tests/conftest.py's ``_history_root_per_module``), so it is cleared for
    this call and given back after it: the two cases below serve two folders."""
    from mace.builder import mcp
    from mace.gui import history
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.server import Dispatcher
    before = history.root()
    history.configure(None)
    try:
        top = mcp.SHARED + ("confirm",)
        return Dispatcher(ServerConfig(root=root)).call_tool("builder_run", {
            "kind": _b().get(kind).id, "settings": {k: v for k, v in args.items() if k not in top},
            **{k: v for k, v in args.items() if k in top}})
    finally:
        history.configure(before)


def test_cli_and_mcp_build_the_interface(tmp_path):
    """(11) The real invocation path: ``mace_cli build run surface.interface`` on the suite's graphene output with
    the h-BN output as the film; MCP in process gives the same structure."""
    _pmg()
    src, film = _out_file(tmp_path, "graphene"), _out_file(tmp_path, "hBN")
    proc = _cli(tmp_path, INTERFACE, "--input", src, "--interface-film", film, "--no-input", "--out",
                tmp_path / "gbn.extxyz")
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "4 atoms; film hBN_sp.out strained onto this layer: match 1 of" in proc.stdout, proc.stdout
    assert "(4 atoms, 2D)" in proc.stdout and (tmp_path / "gbn.build.json").is_file()
    from mace.builder import cli
    out = _mcp(tmp_path, INTERFACE, {"path": src.name, "interface_film": {"path": film.name}, "output": "mcp.extxyz"})
    assert not out.get("isError"), out
    a, b = cli.read_structure(tmp_path / "gbn.extxyz"), cli.read_structure(tmp_path / "mcp.extxyz")
    assert a.numbers == b.numbers
    assert [*a.lattice[0], *a.lattice[1]] == pytest.approx([*b.lattice[0], *b.lattice[1]], abs=1e-9)
    assert [p for q in a.positions for p in q] == pytest.approx([p for q in b.positions for p in q], abs=1e-9)
    bad = _cli(tmp_path, INTERFACE, "--input", src, "--interface-film", MGO, "--no-input")
    assert bad.returncode == 2 and _s().R_SURF_FILM.format(name="MgO.cif", dim="3D") in bad.stderr, bad.stderr


def test_cli_and_mcp_build_the_adsorbate(tmp_path):
    """(11) ``mace_cli build run surface.adsorbate --adsorbate-molecule O`` on the graphene output; MCP in process
    with the same seed gives the same structure."""
    _pmg()
    _rdkit()
    src = _out_file(tmp_path, "graphene")
    proc = _cli(tmp_path, ADSORBATE, "--input", src, "--adsorbate-molecule", "O", "--seed", 5, "--no-input",
                "--out", tmp_path / "go.extxyz")
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "3 atoms; O on ontop site 1 of" in proc.stdout and "(3 atoms, 2D)" in proc.stdout, proc.stdout
    from mace.builder import cli
    out = _mcp(tmp_path, ADSORBATE, {"path": src.name, "adsorbate_molecule": "O", "seed": 5, "output": "mcp.extxyz"})
    assert not out.get("isError"), out
    a, b = cli.read_structure(tmp_path / "go.extxyz"), cli.read_structure(tmp_path / "mcp.extxyz")
    assert a.numbers == b.numbers
    assert [p for q in a.positions for p in q] == pytest.approx([p for q in b.positions for p in q], abs=1e-9)
    assert "; O on ontop site 1 of" in json.loads(out["content"][0]["text"])["summary"]
