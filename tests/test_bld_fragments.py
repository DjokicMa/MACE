"""The fragment kinds (BUILDER §15.4, PB-F1): fragment.swap, fragment.attach, fragment.remove.

Sources of the expected values (VERIFY_RULES V2):
- HKUST-1 (COD 4002052, tests/data/analysis/HKUST1_COD4002052.cif, public domain per its lines 9-11): the
  CIF's own lines give _chemical_formula_sum 'C18 H6 Cu3 O12' (39 atoms per formula unit) and
  _cell_formula_units_Z 16, so the conventional cell holds 39 x 16 = 624 atoms (C288H96Cu48O192); the
  space group F m -3 m is F-centered (4 lattice points per conventional cell), so the primitive cell holds
  624 / 4 = 156 atoms (C72H24Cu12O48);
- new bond lengths: the covalent-radius sum of ``ase.data.covalent_radii`` (Cordero et al. 2008), read live;
- "bonded": the shared bond rule (``mace.preopt.clean.bonded_pairs`` of the result) is the oracle, never a
  typed distance; "overlap": that rule at half its sum, with the bond radii read from
  ``mace.gui.structures._bond_radii``;
- molecular graphs: PubChem PUG REST (read 2026-11-05), CIDs and SMILES quoted in PUBCHEM below, compared as
  RDKit canonical SMILES without stereo (PB-S1's rule); the library's groups through their methyl-capped
  parent compounds (each [*] replaced by C);
- atom counts of a removal by hand (DEC's ethyl C2H5 is 2 + 5 = 7 atoms);
- EMBED_TOL and CLEAN_TOL from the kinds module (BK107, design constants: replay perturbs by half and twice);
  MAX_MATCH, TORSION_STEPS, OPEN_MIN and COLLINEAR_TOL read from ``mace.builder.fragments`` and tried at half
  and twice the same way (BUILDER.md BK107, round 17); the open-direction sizes by hand: three unit bond
  vectors at a mutual angle θ sum to sqrt(3 + 6 cos θ), so a pyramid whose vectors sum to s has each at
  z = -s / 3;
- charges by construction from the SMILES' formal charges ([O-], [NH3+]); a radical's count from RDKit
  (``molecule.from_smiles``'s n_unpaired);
- refusal texts from ``mace.builder.fragments`` (BK104) and R-1 from ``mace.codes.base.lint_reason``.
The step-0 atoms are picked by rules written in the tests (the first H by index, the carboxylate carbons as
the C atoms bonded to O, the ester O as the O with two C neighbors). The RDKit cases skip without RDKit,
the build cases without ASE; the declaration cases need neither.
"""
import itertools
import json
import math
import os
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pytest

from mace.core.refusal import RefusedError
from mace.core.structure import Structure

REPO = Path(__file__).resolve().parents[1]
CORPUS = REPO / "test" / "CIFs"
HKUST = REPO / "tests" / "data" / "analysis" / "HKUST1_COD4002052.cif"
SUITE = REPO / "examples" / "suite"
KIND_IDS = ("fragment.swap", "fragment.attach", "fragment.remove")
CIF_TAIL = "_MOLECULE_OPT_symm_HSESOL3C_SOLDEF2MSVP_opt_HSESOL3C_optimized.cif"

#: PubChem (PUG REST, CID -> Title, SMILES; read 2026-11-05): the library's methyl-capped parents, by group
PUBCHEM_GROUPS = {
    "NH2": (6329, "CN", "Methylamine"), "OH": (887, "CO", "Methanol"), "CH3": (6324, "CC", "Ethane"),
    "C2H5": (6334, "CCC", "Propane"), "CF3": (9868, "CC(F)(F)F", "1,1,1-Trifluoroethane"),
    "F": (11638, "CF", "Fluoromethane"), "Cl": (6327, "CCl", "Methyl Chloride"),
    "Br": (6323, "CBr", "Methyl Bromide"), "I": (6328, "CI", "Methyl iodide"),
    "NO2": (6375, "C[N+](=O)[O-]", "Nitromethane"), "COOH": (176, "CC(=O)O", "Acetic Acid"),
    "CHO": (177, "CC=O", "Acetaldehyde"), "CN": (6342, "CC#N", "Acetonitrile"),
    "OCH3": (8254, "COC", "Dimethyl Ether"), "SH": (878, "CS", "Methanethiol"),
    "C6H5": (1140, "CC1=CC=CC=C1", "Toluene"),
}
#: PubChem molecules of the build cases (read 2026-11-05; FEC as read for PB-S1)
PUBCHEM = {
    "EC": (7303, "C1COC(=O)O1"), "FEC": (2769656, "C1C(OC(=O)O1)F"), "neopentane": (10041, "CC(C)(C)C"),
    "phenol": (996, "C1=CC=C(C=C1)O"), "p-terphenyl": (7115, "C1=CC=C(C=C1)C2=CC=C(C=C2)C3=CC=CC=C3"),
}
#: BUILDER_LICENSES.md:60: the groups the library lists by example
LISTED_GROUPS = ("NH2", "OH", "CH3", "F", "Cl", "Br", "NO2", "COOH", "CN")
TRIAZINE = "[*]c1nc([*])nc([*])n1"          # a 1,3,5-triazine core with three attachment points


def _rdkit():
    return pytest.importorskip("rdkit.Chem")


def _ase():
    return pytest.importorskip("ase")


def _builder():
    from mace import builder
    return builder


def run(kind_id, source=None, **values):
    b = _builder()
    return b.run(b.get(kind_id), source=source, values={k.replace("__", "."): v for k, v in values.items()})


def refusal(kind_id, source=None, **values):
    with pytest.raises(RefusedError) as exc:
        run(kind_id, source=source, **values)
    return exc.value.refusals[0].reason


def lint(text):
    from mace.codes.base import lint_reason
    return lint_reason(text)


def canonical(smiles):
    Chem = _rdkit()
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False)


def counts(structure):
    out = {}
    for z in structure.numbers:
        out[z] = out.get(z, 0) + 1
    return out


def rcov(*zs):
    from ase.data import covalent_radii
    return sum(float(covalent_radii[z]) for z in zs)


def pairs(structure, rule=None):
    """The shared bond rule's pairs of a structure, (min, max) index tuples with the image."""
    from mace.builder.base import GUI_BOX_VACUUM_A
    from mace.preopt.clean import bonded_pairs
    return [(min(i, j), max(i, j), img) for i, j, img in bonded_pairs(structure.to_ase(vacuum=GUI_BOX_VACUUM_A),
                                                                         rule)]


def bonded(structure):
    return {(i, j) for i, j, _ in pairs(structure)}


def neighbors(structure):
    out = {i: set() for i in range(structure.n_sites)}
    for i, j in bonded(structure):
        out[i].add(j)
        out[j].add(i)
    return out


def walk(nb, start, allowed):
    """The atoms reachable from ``start`` through ``allowed`` atoms (the test's own BFS)."""
    seen, todo = {start}, [start]
    while todo:
        i = todo.pop()
        for j in nb[i]:
            if j not in seen and j in allowed:
                seen.add(j)
                todo.append(j)
    return sorted(seen)


def min_image_distance(structure, a, b):
    """|b - a| over the images -2..2 along each periodic axis (brute force, independent of the module)."""
    pa, pb = structure.positions[a], structure.positions[b]
    rows = [v for v in structure.lattice if v is not None]
    best = math.inf
    for n in itertools.product(range(-2, 3), repeat=len(rows)):
        d = [pb[k] - pa[k] + sum(n[m] * rows[m][k] for m in range(len(rows))) for k in range(3)]
        best = min(best, math.sqrt(sum(x * x for x in d)))
    return best


def read_cif(path, pbc):
    """Every CIF of this file: the shared origin-resolving reader (cif_symbols.read_cif -> cif_deck_origin)."""
    _ase()
    from mace.gui.structures import cif_deck_origin
    from mace.utils.cif_symbols import read_cif as read
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms = cif_deck_origin(path, read(path))
    return atoms, Structure.from_ase(atoms, pbc=pbc)


@pytest.fixture(scope="module")
def hkust_conventional():
    return read_cif(HKUST, (True, True, True))[1]


@pytest.fixture(scope="module")
def hkust():
    """HKUST-1's primitive cell: spglib.standardize_cell(to_primitive=True) of the CIF's conventional cell."""
    atoms, _ = read_cif(HKUST, (True, True, True))
    spglib = pytest.importorskip("spglib")
    from ase import Atoms
    cell, frac, numbers = spglib.standardize_cell((atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers),
                                                  to_primitive=True)
    return Structure.from_ase(Atoms(numbers=numbers, cell=cell, scaled_positions=frac, pbc=True),
                              pbc=(True, True, True))


def shifted(structure, frac_a):
    """The same crystal with every atom moved by -frac_a along a and wrapped: a face at ``frac_a``."""
    import numpy as np
    cell = np.asarray(structure.lattice, float)
    frac = np.asarray(structure.positions, float) @ np.linalg.inv(cell)
    frac[:, 0] = (frac[:, 0] - frac_a) % 1.0
    return Structure.from_cell(structure.numbers, (frac @ cell).tolist(), structure.lattice, pbc=(True, True, True))


def frac_a(structure, atoms):
    import numpy as np
    cell = np.asarray(structure.lattice, float)
    return float((np.asarray([structure.positions[i] for i in atoms], float) @ np.linalg.inv(cell))[:, 0].mean())


def first_h(structure):
    return min(i for i, z in enumerate(structure.numbers) if z == 1)


def ring_of(structure):
    """One BTC ring with its three H (C6H3): from the first H, the C/H atoms reachable without passing a
    carboxylate carbon (a C bonded to O)."""
    nb = neighbors(structure)
    carbox = {i for i, z in enumerate(structure.numbers) if z == 6 and any(structure.numbers[j] == 8 for j in nb[i])}
    allowed = {i for i, z in enumerate(structure.numbers) if z in (1, 6) and i not in carbox}
    return walk(nb, first_h(structure), allowed), carbox


@pytest.fixture(scope="module")
def suite_ec(tmp_path_factory):
    _ase()
    from mace.codes.crystal.read import CrystalRead
    from mace.examples_suite import copy_suite
    root = copy_suite(tmp_path_factory.mktemp("bldfrag") / "s", hydrated=True)
    s = CrystalRead().final_structure(root / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.out")
    assert s is not None and s.periodicity == 0
    return s


def polyacetylene():
    # the suite manifest's "dimensionality": 1 for polyacetylene
    return read_cif(SUITE / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif",
                    (True, False, False))[1]


def corpus_cif(stem):
    path = CORPUS / f"{stem}{CIF_TAIL}"
    if not path.is_file():
        pytest.skip("needs the corpus test/CIFs")
    return read_cif(path, (False, False, False))[1]


def smiles_mol(text, seed=1):
    _rdkit()
    return run("molecule.from_smiles", smiles__text=text, seed=seed).structure


def graph_smiles(structure):
    """The perceived graph (PB-S1's structure_graph) as canonical SMILES without stereo."""
    Chem = _rdkit()
    from mace.builder import molecule
    mol, _, _ = molecule.structure_graph(structure)
    return Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False)


def sub(structure, atoms):
    return Structure(numbers=tuple(structure.numbers[i] for i in atoms),
                     positions=tuple(structure.positions[i] for i in atoms), lattice=(None, None, None))


# --- 1. declarations (no RDKit, no ASE) -------------------------------------------------------------

def _kinds():
    return {k.id: k for k in _builder().kinds()}


def test_three_kinds_declared():
    from mace.builder.kinds.fragments import CLEAN_TOL, EMBED_TOL
    kinds = _kinds()
    want = {   # BUILDER.md §15.4 (:731-737) and §15.11 (fragment.remove inline)
        "fragment.swap": ("Replace fragment", ("rdkit", "ase"), True, True, EMBED_TOL, None, 10),
        "fragment.attach": ("Attach group", ("rdkit", "ase"), True, True, EMBED_TOL, None, 20),
        "fragment.remove": ("Remove and cap", ("ase",), False, False, CLEAN_TOL,
                            "mace.builder.fragments:remove_estimate", 30),
    }
    for kid, (title, comps, pool, seeded, tol, est, order) in want.items():
        k = kinds[kid]
        assert (k.title, k.group, k.components, k.pool, k.seeded, k.replay, k.replay_tol, k.estimate) == (
            title, "fragments", comps, pool, seeded, "tolerance", tol, est), kid
        assert (k.accepts, k.produces, k.calling, k.panel) == ((0, 1, 2, 3), (0, 1, 2, 3), "structure", None)
        assert (k.placement.category, k.placement.order, k.placement.when) == ("Build: Fragments", order,
                                                                               "selection")
        assert k.fn == "mace.builder.fragments:" + kid.split(".")[1]
    assert [k.id for k in _builder().kinds() if k.group == "fragments"] == list(KIND_IDS)


def test_tolerances_defined_once():
    import ast
    from mace.builder.kinds import fragments as kf
    assert (kf.EMBED_TOL, kf.CLEAN_TOL) == (0.1, 0.1)          # BK107 / X1b-19 design constants
    src = Path(kf.__file__).read_text(encoding="utf-8")
    assert len(re.findall(r"^EMBED_TOL = ", src, re.M)) == 1 and len(re.findall(r"^CLEAN_TOL = ", src, re.M)) == 1
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.keyword) and node.arg == "replay_tol":
            assert isinstance(node.value, ast.Name), "replay_tol is never a bare literal"


def _params(kid):
    return {s.key: s for s in _kinds()[kid].params}


def test_params_as_the_contract():
    for p in ("swap", "attach"):
        ps = _params(f"fragment.{p}")
        atom_key = "swap.atoms" if p == "swap" else "attach.atom"
        assert list(ps) == [atom_key, f"{p}.with", f"{p}.group", f"{p}.smiles", f"{p}.clean"]
        a = ps[atom_key]
        assert (a.type, a.default, a.required) == ("atoms", None, True)
        assert (a.constraints.min_items, a.constraints.max_items) == ((1, None) if p == "swap" else (None, 1))
        w, g, s, c = ps[f"{p}.with"], ps[f"{p}.group"], ps[f"{p}.smiles"], ps[f"{p}.clean"]
        assert (w.type, w.default, w.choices) == ("choice", "library", ("library", "smiles"))
        assert (g.type, g.default, g.choices_fn) == ("dynamic_choice", None, "mace.builder.fragments:library_choices")
        assert g.visible_when.to_json() == {"ref": f"field:{p}.with", "op": "eq", "value": "library"}
        assert (s.type, s.default, s.constraints.syntax) == ("text", None, "smiles")
        assert s.visible_when.to_json() == {"ref": f"field:{p}.with", "op": "eq", "value": "smiles"}
        assert (c.type, c.default) == ("bool", True)
    ps = _params("fragment.remove")
    assert list(ps) == ["remove.atoms", "remove.cap", "remove.clean"]
    assert (ps["remove.atoms"].type, ps["remove.atoms"].required, ps["remove.atoms"].constraints.min_items) == (
        "atoms", True, 1)
    assert (ps["remove.cap"].type, ps["remove.cap"].default, ps["remove.cap"].choices) == ("choice", "H",
                                                                                           ("H", "none"))
    assert (ps["remove.clean"].type, ps["remove.clean"].default) == ("bool", True)


def test_refusal_texts_r1():
    from mace.builder import fragments as F
    filled = [F.R_FRAG_1.format(n=3, m=1), F.R_FRAG_2, F.R_FRAG_3, F.R_FRAG_4, F.R_FRAG_5.format(n=12),
              F.R_FRAG_6, F.R_FRAG_7.format(n=7, max=F.MAX_MATCH), F.R_FRAG_8.format(n=2), F.R_FRAG_9.format(n=2)]
    for text in filled:
        assert lint(text) == [], (text, lint(text))
    # BUILDER.md §15.4 word for word for R-frag-1 to R-frag-5
    assert F.R_FRAG_1 == "The selection cuts {n} bonds but the new fragment has {m} attachment points"
    assert F.R_FRAG_5 == ("The new fragment overlaps atom {n} after alignment; choose another site or turn on "
                          "Clean")


def _child(code):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
                          cwd=str(REPO))
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stdout.strip().splitlines()[-1]


def test_kinds_module_imports_alone():
    code = ("import sys, mace.builder.kinds.fragments; "
            "print(sorted(m for m in ('rdkit', 'ase', 'numpy', 'mace.builder.fragments') if m in sys.modules))")
    assert _child(code) == "[]"


def test_library_file_and_choices_without_rdkit():
    from mace.builder import fragments as F
    text = F.LIBRARY_PATH.read_text(encoding="utf-8")
    doc = json.loads(text)
    assert text == json.dumps(doc, indent=1) + "\n"               # the suite manifest's convention
    assert doc["schema"] == "mace.builder.fragments/1"
    assert set(LISTED_GROUPS) <= set(doc["groups"])
    assert set(doc["groups"]) == set(PUBCHEM_GROUPS)               # every group has its PubChem check
    for name, entry in doc["groups"].items():
        assert entry["smiles"].count("*") == 1 and entry["smiles"].count("[*]") == 1, name
        assert entry["label"], name
    code = ("import sys, json; sys.modules['rdkit'] = None; from mace.builder import fragments as F; "
            "c = F.library_choices({}, None); "
            "print(json.dumps([[x.value, x.label, x.offered] for x in c] + [sorted(m for m in sys.modules "
            "if m.split('.')[0] in ('rdkit', 'ase') and sys.modules[m] is not None)]))")
    got = json.loads(_child(code))
    assert got.pop() == []
    assert got == [[k, v["label"], True] for k, v in doc["groups"].items()]


def test_grayed_without_rdkit():
    code = """
import json, sys
sys.modules['rdkit'] = None
from mace import builder
from mace.builder import deps
man = {k['id']: k for k in builder.manifest()['kinds']}
out = {}
for kid in %r:
    k = builder.get(kid)
    e = man[kid]
    want = deps.MISSING_PACKAGE.format(kind=k.title, package='rdkit', hint=deps.COMPONENTS['rdkit'].hint)
    out[kid] = [e['available'], [r['reason'] for r in e['refusals']][:1] == [want]]
try:
    import ase
    out['ase'] = True
except ImportError:
    out['ase'] = False
print(json.dumps(out))
""" % (KIND_IDS,)
    got = json.loads(_child(code))
    assert got["fragment.swap"] == [False, True] and got["fragment.attach"] == [False, True]
    if got["ase"]:
        assert got["fragment.remove"][0] is True               # remove needs ASE only


# --- 2. library chemistry (RDKit) ----------------------------------------------------------------------

#: the groups MMFF has no parameters for while their placeholder is an H (H-X); RDKit's own
#: MMFFHasAllMoleculeParams is the oracle, and the kinds embed them with UFF (PB-F1 §1.3, §1.10 (h))
UFF_GROUPS = ("Br", "Cl", "F", "I")


@pytest.mark.parametrize("name", sorted(PUBCHEM_GROUPS))
def test_library_group_is_pubchem_and_embeds(name):
    Chem = _rdkit()
    from rdkit.Chem import rdForceFieldHelpers
    from mace.builder.base import NOCTX
    from mace.builder import fragments as F
    from mace.builder import molecule
    smiles = F.library()[name]["smiles"]
    cid, parent, _ = PUBCHEM_GROUPS[name]
    assert canonical(smiles.replace("[*]", "C")) == canonical(parent), (name, cid)
    placeheld = Chem.AddHs(Chem.MolFromSmiles(smiles.replace("[*]", "[H]")))
    assert rdForceFieldHelpers.MMFFHasAllMoleculeParams(placeheld) == (name not in UFF_GROUPS), name
    new, notes = F._embed(smiles, ctx=NOCTX, seed=1)     # the kinds' rule: MMFF, else UFF
    assert len(molecule.placeholders_of(new.structure)) == len(new.points) == 1
    assert bool(notes) == (name in UFF_GROUPS)


# --- 3. attach on HKUST-1 ---------------------------------------------------------------------------------

def test_hkust_counts(hkust_conventional, hkust):
    assert hkust_conventional.n_sites == 624 and counts(hkust_conventional) == {6: 288, 1: 96, 29: 48, 8: 192}
    assert hkust.n_sites == 156 and counts(hkust) == {6: 72, 1: 24, 29: 12, 8: 48}


def _attach_nh2(source, h):
    _rdkit()
    nb = neighbors(source)
    (c,) = nb[h]
    b = run("fragment.attach", source, attach__atom=[h], attach__group="NH2", attach__clean=False, seed=1)
    r = b.structure
    kept = [i for i in range(source.n_sites) if i != h]
    assert r.n_sites == source.n_sites - 1 + 3                       # H out; N and two H in
    want = counts(source)
    want[7] = want.get(7, 0) + 1
    want[1] += 1
    assert counts(r) == want
    assert list(r.positions[:len(kept)]) == [source.positions[i] for i in kept]    # bit for bit
    n_new = [len(kept) + k for k in range(3)]
    (n_idx,) = [i for i in n_new if r.numbers[i] == 7]
    c_new = kept.index(c)
    assert abs(min_image_distance(r, c_new, n_idx) - rcov(6, 7)) < 1e-9
    got = bonded(r)
    assert (c_new, n_idx) in got
    assert all((min(n_idx, i), max(n_idx, i)) in got for i in n_new if r.numbers[i] == 1)
    assert not [p for p in pairs(r, {"tolerance": 0.5, "bond_min": 0.0, "metal_metal": True})
                if (p[0] >= len(kept)) != (p[1] >= len(kept))]
    return b


def test_attach_nh2_on_hkust(hkust):
    _attach_nh2(hkust, first_h(hkust))


def test_attach_nh2_across_a_cell_face(hkust):
    h = first_h(hkust)
    (c,) = neighbors(hkust)[h]
    s = shifted(hkust, frac_a(hkust, [h, c]))              # the face between the H and its C
    (img,) = [img for i, j, img in pairs(s) if {i, j} == {h, c}]
    assert img != (0, 0, 0)                                  # the bond now crosses a cell face
    _attach_nh2(s, h)


# --- 4. swap on HKUST-1 ---------------------------------------------------------------------------------------

def _planarity(points):
    import numpy as np
    q = np.asarray(points, float)
    q = q - q.mean(axis=0)
    return float(np.linalg.svd(q, compute_uv=False)[-1] / math.sqrt(len(q)))


def _unwrapped(structure, atoms):
    """The atoms' positions made whole by the test's own walk (images -2..2)."""
    import numpy as np
    rows = np.asarray([v for v in structure.lattice], float)
    pos = {atoms[0]: np.asarray(structure.positions[atoms[0]], float)}
    todo = [atoms[0]]
    nb = neighbors(structure)
    while todo:
        i = todo.pop()
        for j in nb[i]:
            if j in atoms and j not in pos:
                best = min((np.asarray(structure.positions[j]) + np.asarray(n) @ rows
                            for n in itertools.product(range(-2, 3), repeat=3)),
                           key=lambda p: float(np.linalg.norm(p - pos[i])))
                pos[j] = best
                todo.append(j)
    return [pos[a] for a in atoms]


def _swap_triazine(source):
    _rdkit()
    ring, carbox = ring_of(source)
    assert len(ring) == 9 and sorted(source.numbers[i] for i in ring) == [1, 1, 1] + [6] * 6
    nb = neighbors(source)
    linked = sorted({j for i in ring for j in nb[i] if j in carbox})
    assert len(linked) == 3
    b = run("fragment.swap", source, swap__atoms=ring, swap__with="smiles", swap__smiles=TRIAZINE,
            swap__clean=False, seed=1)
    r = b.structure
    kept = [i for i in range(source.n_sites) if i not in ring]
    assert r.n_sites == 153                                  # 156 - 9 + 6
    want = counts(source)
    want[6] -= 3
    want[1] -= 3
    want[7] = 3
    assert counts(r) == want
    assert list(r.positions[:len(kept)]) == [source.positions[i] for i in kept]
    new = list(range(len(kept), r.n_sites))
    got = bonded(r)
    for c in linked:
        i = kept.index(c)
        assert any((min(i, k), max(i, k)) in got for k in new if r.numbers[k] == 6), c
    src_ring = [i for i in ring if source.numbers[i] == 6]
    assert _planarity([r.positions[k] for k in new]) <= _planarity(_unwrapped(source, src_ring))
    assert re.search(r"largest bond-length residual \d+\.\d+ Å", b.summary)
    return b, ring


def test_swap_linker_core_on_hkust(hkust):
    from mace.builder import fragments as F
    _, ring = _swap_triazine(hkust)
    assert refusal("fragment.swap", hkust, swap__atoms=ring, swap__group="NH2") == F.R_FRAG_1.format(n=3, m=1)


def test_swap_ring_split_by_a_cell_face(hkust):
    ring, _ = ring_of(hkust)
    c_atoms = [i for i in ring if hkust.numbers[i] == 6]
    s = shifted(hkust, frac_a(hkust, c_atoms))              # the face through the ring's center
    assert any(img != (0, 0, 0) for i, j, img in pairs(s) if i in ring and j in ring)
    _swap_triazine(s)


# --- 5. molecules (real data) -----------------------------------------------------------------------------

def test_attach_f_on_suite_ec_gives_fec(suite_ec):
    _rdkit()
    from mace.builder import fragments as F
    assert graph_smiles(suite_ec) == canonical(PUBCHEM["EC"][1])
    b = run("fragment.attach", suite_ec, attach__atom=[first_h(suite_ec)], attach__group="F", seed=1)
    assert graph_smiles(b.structure) == canonical(PUBCHEM["FEC"][1])
    assert "MACE Clean" in b.summary
    assert F.R_FRAG_5 not in b.summary


def test_attach_f_on_the_corpus_lifsi_ec():
    _rdkit()
    s = corpus_cif("1LiFSI-1EC-conf1")
    salt = [i for i, z in enumerate(s.numbers) if z in (3, 7, 16, 9) or
            (z == 8 and any(s.numbers[j] == 16 for j in neighbors(s)[i]))]
    h = first_h(s)
    r = run("fragment.attach", s, attach__atom=[h], attach__group="F", attach__clean=False, seed=1).structure
    kept = [i for i in range(s.n_sites) if i != h]
    assert [r.positions[kept.index(i)] for i in salt] == [s.positions[i] for i in salt]
    assert sorted(s.numbers[i] for i in salt) == sorted([3, 7, 16, 16, 9, 9, 8, 8, 8, 8])      # LiN(SO2F)2
    f_new = r.n_sites - 1
    nb = neighbors(r)
    ec = walk(nb, f_new, {i for i in range(r.n_sites) if r.numbers[i] != 3} - {kept.index(i) for i in salt})
    assert graph_smiles(sub(r, ec)) == canonical(PUBCHEM["FEC"][1])


def _ethyl(s):
    """DEC's first ethyl: the ester O (an O with two C neighbors) of lowest index, its C that is not the
    carbonyl C (the one with three O neighbors), and the atoms behind that C."""
    nb = neighbors(s)
    o = min(i for i, z in enumerate(s.numbers) if z == 8 and sum(s.numbers[j] == 6 for j in nb[i]) == 2)
    (c,) = [j for j in nb[o] if s.numbers[j] == 6 and sum(s.numbers[k] == 8 for k in nb[j]) < 3]
    return o, c, walk(nb, c, set(range(s.n_sites)) - {o} - {i for i, z in enumerate(s.numbers) if z == 3})


def test_remove_dec_ethyl_with_a_cap():
    _ase()
    from mace.builder import fragments as F
    s = corpus_cif("1LiFSI-1DEC-conf1")
    o, c, ethyl = _ethyl(s)
    assert sorted(s.numbers[i] for i in ethyl) == [1] * 5 + [6] * 2      # C2H5: 7 atoms
    est = F.remove_estimate(s, {"remove.atoms": tuple(ethyl), "remove.cap": "H"})
    b = run("fragment.remove", s, remove__atoms=ethyl, remove__clean=False)
    r = b.structure
    assert r.n_sites == s.n_sites - 7 + 1 == est.n_atoms               # by hand: 28 - 7 + 1 = 22
    kept = [i for i in range(s.n_sites) if i not in ethyl]
    assert list(r.positions[:len(kept)]) == [s.positions[i] for i in kept]
    cap = r.n_sites - 1
    assert r.numbers[cap] == 1
    assert abs(min_image_distance(r, kept.index(o), cap) - rcov(8, 1)) < 1e-9     # the cap on the ester O


# --- 6. refusals ----------------------------------------------------------------------------------------

def test_r_frag_2_two_linkers(hkust):
    _rdkit()
    from mace.builder import fragments as F
    ring, _ = ring_of(hkust)
    other = min(i for i, z in enumerate(hkust.numbers) if z == 1 and i not in ring)
    assert refusal("fragment.swap", hkust, swap__atoms=[first_h(hkust), other], swap__group="F") == F.R_FRAG_2


def test_r_frag_3_two_points():
    _rdkit()
    from mace.builder import fragments as F
    s = smiles_mol("C")
    assert refusal("fragment.attach", s, attach__atom=[first_h(s)], attach__with="smiles",
                   attach__smiles="[*]C[*]") == F.R_FRAG_3


def test_r_frag_4_remove_everything(suite_ec):
    from mace.builder import fragments as F
    assert refusal("fragment.remove", suite_ec, remove__atoms=list(range(suite_ec.n_sites))) == F.R_FRAG_4
    with pytest.raises(RefusedError) as exc:
        F.remove(suite_ec, {"remove.atoms": tuple(range(suite_ec.n_sites)), "remove.cap": "H"})
    assert exc.value.refusals[0].reason == F.R_FRAG_4


def test_r_frag_5_planted_atom():
    _rdkit()
    from mace.builder import fragments as F
    from mace.gui.structures import _bond_radii
    s = smiles_mol("C")
    h = first_h(s)
    (c,) = neighbors(s)[h]
    u = [s.positions[h][k] - s.positions[c][k] for k in range(3)]
    norm = math.sqrt(sum(x * x for x in u))
    u = [x / norm for x in u]
    anchor = [s.positions[c][k] + rcov(6, 6) * u[k] for k in range(3)]       # §1.4: the group's C lands here
    gap = 0.4 * float(_bond_radii([6])[0] + _bond_radii([2])[0])             # 0.4 x the bond-rule sum
    he = tuple(anchor[k] + gap * u[k] for k in range(3))                     # on the bond axis: every torsion
    planted = Structure(numbers=s.numbers + (2,), positions=s.positions + (he,), lattice=s.lattice,
                        bonds=s.bonds)
    assert refusal("fragment.attach", planted, attach__atom=[h], attach__group="CH3",
                   attach__clean=False) == F.R_FRAG_5.format(n=planted.n_sites)


def test_r_frag_6_polyacetylene_chain():
    _rdkit()
    from mace.builder import fragments as F
    s = polyacetylene()
    assert s.n_sites == 4 and s.periodicity == 1
    assert refusal("fragment.swap", s, swap__atoms=[0, 1, 2, 3], swap__group="F") == F.R_FRAG_6
    with pytest.raises(RefusedError) as exc:
        F.identify(s, [0, 1, 2, 3])
    assert exc.value.refusals[0].reason == F.R_FRAG_6


def test_r_frag_7_seven_cut_bonds():
    _rdkit()
    from mace.builder import fragments as F
    s = smiles_mol(PUBCHEM["neopentane"][1])
    nb = neighbors(s)
    (center,) = [i for i in range(s.n_sites) if sum(s.numbers[j] == 6 for j in nb[i]) == 4]
    m1, m2 = sorted(nb[center])[:2]
    h1 = min(j for j in nb[m1] if s.numbers[j] == 1)
    sel = [center, m1, m2, h1]       # cuts: 2 C-C at the center, 2 C-H on m1, 3 C-H on m2 = 7 (by hand)
    assert refusal("fragment.swap", s, swap__atoms=sel, swap__with="smiles", swap__smiles="[*]C") == \
        F.R_FRAG_7.format(n=7, max=F.MAX_MATCH)


def test_r_frag_8_neopentane_center():
    _rdkit()
    from mace.builder import fragments as F
    s = smiles_mol(PUBCHEM["neopentane"][1])
    assert canonical(graph_smiles(s)) == canonical(PUBCHEM["neopentane"][1])
    nb = neighbors(s)
    (center,) = [i for i in range(s.n_sites) if sum(s.numbers[j] == 6 for j in nb[i]) == 4]
    assert refusal("fragment.attach", s, attach__atom=[center], attach__group="OH") == \
        F.R_FRAG_8.format(n=center + 1)


# --- the other sites of §1.4-§1.6 -------------------------------------------------------------------------------

def test_attach_to_a_heavy_atom_along_its_open_direction():
    _rdkit()
    s = smiles_mol(PUBCHEM["EC"][1])
    nb = neighbors(s)
    (o,) = [i for i in range(s.n_sites) if s.numbers[i] == 8 and len(nb[i]) == 1]     # the carbonyl O
    (c,) = nb[o]
    r = run("fragment.attach", s, attach__atom=[o], attach__group="CH3", attach__clean=False, seed=1).structure
    new_c = s.n_sites                                                 # nothing removed: the group's C first
    assert r.numbers[new_c] == 6
    u = [s.positions[o][k] - s.positions[c][k] for k in range(3)]
    n = math.sqrt(sum(x * x for x in u))
    want = [s.positions[o][k] + rcov(8, 6) * u[k] / n for k in range(3)]
    assert max(abs(r.positions[new_c][k] - want[k]) for k in range(3)) < 1e-9


def test_attach_on_a_placeholder_from_smiles():
    _rdkit()
    s = smiles_mol("[*]c1ccccc1")
    from mace.builder import molecule
    (site,) = molecule.placeholders_of(s)
    r = run("fragment.attach", s, attach__atom=[site], attach__group="OH", seed=1).structure
    assert graph_smiles(r) == canonical(PUBCHEM["phenol"][1])
    assert not molecule.placeholders_of(r)


def test_swap_collinear_cuts_p_terphenyl(monkeypatch):
    # the middle ring's two cut bonds and their atoms lie on one line: the torsion scan fixes the turn about it
    _rdkit()
    from mace.builder import fragments as F
    turns = []
    real = F._torsion
    monkeypatch.setattr(F, "_torsion", lambda *a: turns.append(1) or real(*a))
    s = smiles_mol(PUBCHEM["p-terphenyl"][1])
    nb = neighbors(s)
    hubs = {i for i in range(s.n_sites) if s.numbers[i] == 6 and sum(s.numbers[j] == 6 for j in nb[i]) == 3}
    rings = {i: nb[i] - (hubs if i in hubs else set()) for i in nb}         # the ring-ring bonds cut
    (ring,) = {tuple(r) for r in (walk(rings, h, set(nb)) for h in hubs) if len(hubs & set(r)) == 2}
    ring = list(ring)                                                        # the middle ring: two hubs
    assert sorted(s.numbers[i] for i in ring) == [1] * 4 + [6] * 6 and len(F.identify(s, ring).cuts) == 2
    b = run("fragment.swap", s, swap__atoms=ring, swap__with="smiles", swap__smiles="[*]c1ccc([*])cc1",
            swap__clean=False, seed=1)
    assert graph_smiles(b.structure) == canonical(PUBCHEM["p-terphenyl"][1])
    assert counts(b.structure) == counts(s)
    assert turns == [1]


def test_swap_without_cut_bonds_takes_the_center():
    _rdkit()
    m = smiles_mol("C")
    far = tuple((p[0] + 10.0, p[1], p[2]) for p in m.positions)
    s = Structure(numbers=m.numbers * 2, positions=m.positions + far, lattice=m.lattice)
    second = list(range(m.n_sites, 2 * m.n_sites))
    r = run("fragment.swap", s, swap__atoms=second, swap__with="smiles", swap__smiles="O", swap__clean=False,
            seed=1).structure
    assert counts(r) == {6: 1, 1: 6, 8: 1}
    new = range(m.n_sites, r.n_sites)
    for k in range(3):
        want = sum(far[i][k] for i in range(m.n_sites)) / m.n_sites
        assert abs(sum(r.positions[i][k] for i in new) / len(new) - want) < 1e-9


# --- the design constants on both sides (REV-W19 finding 16: round 17's half and double) ----------------------

def _bonded(numbers, positions, bonds):
    """A molecule with its own bonds (the graph needs neither ASE nor RDKit)."""
    return Structure(numbers=tuple(numbers), positions=tuple(tuple(float(x) for x in p) for p in positions),
                     lattice=(None, None, None), bonds=tuple((i, j, 1.0) for i, j in bonds))


def _pyramid(size):
    """N with three H at 1 Å whose unit bond vectors sum to ``size``: z = -size / 3 each (by construction)."""
    c = size / 3.0
    s = math.sqrt(1.0 - c * c)
    hs = [(s * math.cos(2 * math.pi * k / 3), s * math.sin(2 * math.pi * k / 3), -c) for k in range(3)]
    return _bonded([7, 1, 1, 1], [(0.0, 0.0, 0.0)] + hs, [(0, 1), (0, 2), (0, 3)])


def test_open_min_on_both_sides():
    from mace.builder import fragments as F
    with pytest.raises(RefusedError) as exc:
        F.open_site(_pyramid(F.OPEN_MIN / 2), 0)
    assert exc.value.refusals[0].reason == F.R_FRAG_8.format(n=1)
    site = F.open_site(_pyramid(2 * F.OPEN_MIN), 0)
    (cut,) = site.cuts
    assert cut.outside == 0 and abs(cut.inside_xyz[2] - 1.0) < 1e-12        # the open direction is +z
    # the comment's numbers: three bonds at 119° sum to sqrt(3 + 6 cos 119°) = 0.30 (by hand)
    assert abs(math.sqrt(3 + 6 * math.cos(math.radians(119))) - F.OPEN_MIN) < 0.005


def test_open_min_attaches_at_double():
    _rdkit()
    from mace.builder import fragments as F
    assert refusal("fragment.attach", _pyramid(F.OPEN_MIN / 2), attach__atom=[0], attach__group="CH3",
                   attach__clean=False) == F.R_FRAG_8.format(n=1)
    r = run("fragment.attach", _pyramid(2 * F.OPEN_MIN), attach__atom=[0], attach__group="CH3",
            attach__clean=False, seed=1).structure
    assert counts(r) == {7: 1, 1: 6, 6: 1} and r.positions[4][2] > 0.0       # the group's C on +z


def _chain(offset):
    """C-C-C-C along x with the last C moved ``offset`` Å off the line; atoms 1-2 are the fragment."""
    return _bonded([6] * 4, [(-1.54, 0.0, 0.0), (0.0, 0.0, 0.0), (1.54, 0.0, 0.0), (3.08, offset, 0.0)],
                   [(0, 1), (1, 2), (2, 3)])


def _chain_at(off):
    """The chain whose four cut-bond points lie ``off`` Å at most from their best line (_axis)."""
    import numpy as np
    from mace.builder import fragments as F
    k = F._axis(np.asarray(_chain(1e-4).positions, float))[2] / 1e-4          # the offset is linear here
    s = _chain(off / k)
    got = F._axis(np.asarray(s.positions, float))[2]
    assert abs(got - off) < 0.02 * off, (got, off)
    return s


@pytest.mark.parametrize("factor,turned", [(0.5, True), (2.0, False)])
def test_collinear_tol_on_both_sides(monkeypatch, factor, turned):
    _rdkit()
    from mace.builder import fragments as F
    turns = []
    real = F._torsion
    monkeypatch.setattr(F, "_torsion", lambda *a: turns.append(1) or real(*a))
    s = _chain_at(factor * F.COLLINEAR_TOL)
    assert len(F.identify(s, [1, 2]).cuts) == 2
    b = run("fragment.swap", s, swap__atoms=[1, 2], swap__with="smiles", swap__smiles="[*]CC[*]",
            swap__clean=False, seed=1)
    assert counts(b.structure) == {6: 4, 1: 4}
    assert turns == ([1] if turned else [])


def _star(n):
    """A C bonded to ``n`` F atoms (its own bonds): selecting the C cuts ``n`` bonds."""
    pos = [(0.0, 0.0, 0.0)] + [(1.4 * math.cos(2 * math.pi * k / n), 1.4 * math.sin(2 * math.pi * k / n),
                                0.1 * k) for k in range(n)]
    return _bonded([6] + [9] * n, pos, [(0, k + 1) for k in range(n)])


def test_max_match_on_both_sides():
    from mace.builder import fragments as F
    m = F.MAX_MATCH
    smiles = "C" + "([*])" * m
    assert F.check_swap({"swap.atoms": [0], "swap.with": "smiles", "swap.smiles": smiles}, _star(m), None) == []
    out = F.check_swap({"swap.atoms": [0], "swap.with": "smiles", "swap.smiles": smiles + "[*]"}, _star(m + 1),
                       None)
    assert [r.reason for r in out] == [F.R_FRAG_7.format(n=m + 1, max=m)]


def test_torsion_steps_turn_the_whole_circle(monkeypatch):
    import numpy as np
    from mace.builder import fragments as F
    angles = []
    real = F._rotation
    monkeypatch.setattr(F, "_rotation", lambda axis, angle: angles.append(angle) or real(axis, angle))
    host = F._Host(_star(3), [1, 2, 3])
    F._torsion(np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), [1], np.zeros(3), np.asarray([0.0, 0.0, 1.0]), host)
    assert angles == [2 * math.pi * k / F.TORSION_STEPS for k in range(F.TORSION_STEPS)]


# --- the summary's charge and unpaired electrons (PB-F1 §1.7, §1.10 (e); REV-W19 finding 13) ---------------

ACETATE = "CC(=O)[O-]"         # charge -1 by construction: one [O-]


def test_remove_from_acetate_states_its_charge():
    _rdkit()
    s = smiles_mol(ACETATE)
    assert s.charge == -1
    o = min(i for i, z in enumerate(s.numbers) if z == 8)
    b = run("fragment.remove", s, remove__atoms=[o], remove__clean=False)
    assert b.structure.charge == -1
    assert "total charge -1 (the removed atoms' share is not known)" in b.summary.split("; ")


def test_attach_to_acetate_states_its_charge():
    _rdkit()
    s = smiles_mol(ACETATE)
    b = run("fragment.attach", s, attach__atom=[first_h(s)], attach__group="CH3", attach__clean=False, seed=1)
    assert b.structure.charge == -1
    assert "total charge -1 (the removed atoms' share is not known)" in b.summary.split("; ")
    # a charged group: the source's charge plus the group's (here -1 + 1 = 0), still stated
    b = run("fragment.attach", s, attach__atom=[first_h(s)], attach__with="smiles", attach__smiles="[*][NH3+]",
            attach__clean=False, seed=1)
    assert b.structure.charge == 0
    assert ("total charge +0 (the new fragment's +1 added, the removed atoms' share is not known)"
            in b.summary.split("; "))


def test_unpaired_electrons_are_stated():
    _rdkit()
    s = smiles_mol("C")
    b = run("fragment.attach", s, attach__atom=[first_h(s)], attach__with="smiles", attach__smiles="[*][CH2]",
            attach__clean=False, seed=1)
    assert b.structure.n_unpaired == 1                     # [CH2] with its bond: one radical (RDKit's count)
    assert "1 unpaired electron" in b.summary.split("; ")
    plain = run("fragment.attach", s, attach__atom=[first_h(s)], attach__group="CH3", attach__clean=False, seed=1)
    assert "charge" not in plain.summary and "unpaired" not in plain.summary


# --- isolated atoms and library groups in the checks (REV-W19 nits 26 and 27) ---------------------------------

@pytest.mark.parametrize("z", [8, 1])
def test_an_isolated_atom_has_its_own_text(z):
    from mace.builder import fragments as F
    s = _bonded([z, 6], [(0.0, 0.0, 0.0), (8.0, 0.0, 0.0)], [])           # nothing bonded (and far apart)
    _ase()                                                                 # no bonds of its own: the bond rule
    out = F.check_attach({"attach.atom": [0]}, s, None)
    assert [r.reason for r in out] == [F.R_FRAG_9.format(n=1)]


def test_check_swap_counts_a_library_groups_points(monkeypatch):
    from mace.builder import fragments as F
    s = _chain(0.0)
    vals = {"swap.atoms": [1, 2], "swap.with": "library", "swap.group": "CH3"}
    assert [r.reason for r in F.check_swap(vals, s, None)] == [F.R_FRAG_1.format(n=2, m=1)]
    monkeypatch.setattr(F, "_library", lambda: (("bridge", "[*]CC[*]", "a two-point test group"),))
    assert F.check_swap(dict(vals, **{"swap.group": "bridge"}), s, None) == []


# --- 7. bonds and fields ------------------------------------------------------------------------------------

def test_bonds_kept_reindexed_plus_the_fragment_and_its_anchor():
    _rdkit()
    from mace.builder import fragments as F
    s = smiles_mol(PUBCHEM["EC"][1])
    h = first_h(s)
    (c,) = [j if i == h else i for i, j, _ in s.bonds if h in (i, j)]
    b = F.attach(s, {"attach.atom": (h,), "attach.with": "library", "attach.group": "CH3", "attach.clean": False},
                 seed=2)
    r = b.structure
    kept = [i for i in range(s.n_sites) if i != h]
    idx = {old: k for k, old in enumerate(kept)}
    base = len(kept)
    want = {(idx[i], idx[j], o) for i, j, o in s.bonds if h not in (i, j)}
    want |= {(base, base + k, 1.0) for k in (1, 2, 3)}                     # the CH3's own C-H bonds
    want.add((idx[c], base, 1.0))                                            # the one anchor bond
    assert set(r.bonds) == want and list(r.bonds) == sorted(r.bonds)
    assert all(i < j for i, j, _ in r.bonds)
    assert r.origin is None
    from mace.core.structure import SymmetryHint
    assert r.symmetry == SymmetryHint()


def test_no_bonds_in_no_bonds_out(suite_ec):
    _rdkit()
    assert suite_ec.bonds == ()
    r = run("fragment.attach", suite_ec, attach__atom=[first_h(suite_ec)], attach__group="F",
            attach__clean=False, seed=1).structure
    assert r.bonds == ()


def test_labels_magmoms_groups():
    _rdkit()
    from mace.builder import fragments as F
    m = smiles_mol(PUBCHEM["EC"][1])
    n = m.n_sites
    s = Structure(numbers=m.numbers, positions=m.positions, lattice=m.lattice, bonds=m.bonds,
                  labels=tuple(f"X{i}" for i in range(n)), magmoms=(0.5,) * n, groups=("EC",) * n)
    h = first_h(s)
    r = F.attach(s, {"attach.atom": (h,), "attach.group": "OH", "attach.clean": False}, seed=1).structure
    kept = [i for i in range(n) if i != h]
    assert r.labels == tuple(f"X{i}" for i in kept) + ("O", "H")
    assert r.magmoms == (0.5,) * len(kept) + (0.0, 0.0)
    assert r.groups == ("EC",) * len(kept) + ("", "")


# --- 8. determinism and replay ------------------------------------------------------------------------------

def _dilate(s, rmsd):
    """Every position scaled about the centroid by 1 + e with e = rmsd / Rg: after centering, the best rotation
    of a pure dilation is the identity, so the RMSD is e * Rg = ``rmsd`` (hand calculation, PB-S1's helper)."""
    n = s.n_sites
    c = [sum(p[k] for p in s.positions) / n for k in range(3)]
    rg = math.sqrt(sum((p[k] - c[k]) ** 2 for p in s.positions for k in range(3)) / n)
    e = rmsd / rg
    pos = tuple(tuple(c[k] + (1 + e) * (p[k] - c[k]) for k in range(3)) for p in s.positions)
    return Structure(numbers=s.numbers, positions=pos, lattice=s.lattice)


def test_same_seed_same_positions():
    _rdkit()
    s = smiles_mol(PUBCHEM["EC"][1])
    a = run("fragment.attach", s, attach__atom=[first_h(s)], attach__group="C2H5", seed=3).structure
    b = run("fragment.attach", s, attach__atom=[first_h(s)], attach__group="C2H5", seed=3).structure
    assert a.positions == b.positions


def test_rebuild_attach_and_swap_within_embed_tol(hkust):
    _rdkit()
    from mace.builder import record
    from mace.builder.kinds.fragments import EMBED_TOL
    s = smiles_mol(PUBCHEM["EC"][1])
    a = run("fragment.attach", s, attach__atom=[first_h(s)], attach__group="CH3", seed=5).structure
    w, _ = _swap_triazine(hkust)
    for built, src in ((a, s), (w.structure, hkust)):
        assert record.rebuild(built.origin, source=src).verdict == "within_tolerance"
        assert record.rebuild(built.origin, source=src,
                              compare_with=_dilate(built, EMBED_TOL / 2)).verdict == "within_tolerance"
        assert record.rebuild(built.origin, source=src,
                              compare_with=_dilate(built, 2 * EMBED_TOL)).verdict == "different"


def test_rebuild_remove(suite_ec):
    from mace.builder import record
    from mace.builder.kinds.fragments import CLEAN_TOL
    h = first_h(suite_ec)
    cleaned = run("fragment.remove", suite_ec, remove__atoms=[h]).structure
    assert record.rebuild(cleaned.origin, source=suite_ec).verdict == "within_tolerance"
    assert record.rebuild(cleaned.origin, source=suite_ec,
                          compare_with=_dilate(cleaned, CLEAN_TOL / 2)).verdict == "within_tolerance"
    assert record.rebuild(cleaned.origin, source=suite_ec,
                          compare_with=_dilate(cleaned, 2 * CLEAN_TOL)).verdict == "different"
    plain = run("fragment.remove", suite_ec, remove__atoms=[h], remove__clean=False).structure
    again = record.rebuild(plain.origin, source=suite_ec)
    assert again.verdict == "within_tolerance" and again.structure.positions == plain.positions


# --- 9. Clean and time ------------------------------------------------------------------------------------------

def test_clean_runs_once_without_symmetry(monkeypatch):
    _rdkit()
    from mace.preopt import clean as clean_mod
    real, calls = clean_mod.clean, []

    def spy(atoms, *a, **k):
        calls.append(k)
        return real(atoms, *a, **k)
    monkeypatch.setattr(clean_mod, "clean", spy)
    s = smiles_mol(PUBCHEM["EC"][1])
    calls.clear()
    run("fragment.attach", s, attach__atom=[first_h(s)], attach__group="OH", seed=1)
    assert len(calls) == 1 and calls[0].get("keep_symmetry") is False
    calls.clear()
    run("fragment.attach", s, attach__atom=[first_h(s)], attach__group="OH", attach__clean=False, seed=1)
    assert calls == []


def test_remove_estimate_inline_on_hkust_conventional(hkust_conventional):
    from mace.builder import fragments as F
    s = hkust_conventional
    h = first_h(s)
    t = time.perf_counter()
    est = F.remove_estimate(s, {"remove.atoms": (h,), "remove.cap": "H"})
    took = time.perf_counter() - t
    print(f"remove_estimate on {s.n_sites} atoms: {took:.3f} s")
    assert est.n_atoms == 624 - 1 + 1 and took < 0.5                 # BK15, PB-N2's count-only bound
    assert est.cell == tuple(tuple(v) for v in s.lattice)
    assert F.remove_estimate(s, {"remove.atoms": (h,), "remove.cap": "none"}).n_atoms == 623


# --- 10. decision 58: every param's non-default value reaches the record ------------------------------------

def _params_of(built):
    return built.structure.origin.recipe_dict()["params"]


def test_non_default_values_are_recorded(suite_ec):
    _rdkit()
    h = first_h(suite_ec)
    got = _params_of(run("fragment.attach", suite_ec, attach__atom=[h], attach__with="smiles",
                         attach__smiles="[*]Cl", attach__clean=False, seed=1))
    assert (got["attach.atom"], got["attach.with"], got["attach.smiles"], got["attach.clean"]) == (
        [h], "smiles", "[*]Cl", False)
    assert _params_of(run("fragment.attach", suite_ec, attach__atom=[h], attach__group="Br",
                          seed=1))["attach.group"] == "Br"
    got = _params_of(run("fragment.swap", suite_ec, swap__atoms=[h], swap__with="smiles", swap__smiles="[*]I",
                         swap__clean=False, seed=1))
    assert (got["swap.atoms"], got["swap.with"], got["swap.smiles"], got["swap.clean"]) == (
        [h], "smiles", "[*]I", False)
    assert _params_of(run("fragment.swap", suite_ec, swap__atoms=[h], swap__group="CN", seed=1))["swap.group"] == "CN"
    got = _params_of(run("fragment.remove", suite_ec, remove__atoms=[h], remove__cap="none", remove__clean=False))
    assert (got["remove.atoms"], got["remove.cap"], got["remove.clean"]) == ([h], "none", False)
