"""The polymer kinds (BUILDER §15.8): polymer.chain (1D, the repeat closed across the cell along x),
polymer.oligomer (0D, capped) and polymer.copolymer (0D or 1D) from monomer SMILES with the attachment
points [*:1] (head) and [*:2] (tail), with tacticity.

Sources of the expected values (VERIFY_RULES V2); none is a value ``mace.builder.polymers`` prints:
- polyethylene: r(C-C) = 1.533 Å and C-C-C = 111.9°, the chain of orthorhombic n-C36H74 (P. W. Teare, Acta
  Crystallogr. 12, 294 (1959)), as tabulated for (CH2)x in S. Hirata et al., "Helical Organic and Inorganic
  Polymers", arXiv:2212.07964, Table 1. A planar zigzag repeats every two atoms by 2 r sin(θ/2) = 2.540 Å
  (hand calculation: 2 × 1.533 × sin 55.95°);
- PTFE: the 13/6 helix (13 CF2 in six turns: C. W. Bunn and E. R. Howells, Nature 174, 549 (1954)) with
  r(C-C) = 1.53 Å, C-C-C = 116° and the helical angle Θ = 6 × 360°/13 = 166.2° per CF2 (the same review's
  Table 7; the structure of J. J. Weeks, E. S. Clark and R. K. Eby, Polymer 22, 1480 (1981)). A uniform chain
  with bond r, bond angle θ and rotation Θ per atom rises by d = r sqrt(sin²(θ/2) - cos²(Θ/2)) / sin(Θ/2) per
  atom (for Θ = 180° this is the zigzag's r sin(θ/2)): d = 1.53 × sqrt(0.71919 - 0.01443) / 0.99276 = 1.294 Å
  per CF2, 16.82 Å per 13 CF2 (hand calculation);
- nylon-6, α form: V. Malta, G. Cojazzi, A. Fichera, D. Ajò and R. Zannetti, "Re-examination of the crystal
  structure and molecular packing of α-nylon 6", Eur. Polym. J. 15, 765 (1979), abstract: monoclinic,
  a = 9.71 Å, b = 8.19 Å, c = 17.40 Å (fiber axis), γ = 115°, eight monomers per cell. The cell's cross-section
  a b sin γ = 72.1 Å² holds four chains (18.0 Å² each), so each chain has two monomers along c: 8.70 Å per
  monomer (hand calculation);
- trans-polyacetylene: the example suite's optimized 1D cell, read from
  examples/suite/4-polymer-1d/polyacetylene/SP/polyacetylene_sp.d12 by ``mace.gui.structures.read_d12``;
- atom counts and valences: counted by RDKit in this file from the monomer SMILES (heavy atoms, hydrogens,
  the backbone atoms on the shortest path between the two attachment points), never by ``polymers.py``;
- which cell closes: a planar zigzag repeats by a translation only over an even number of backbone atoms, so
  the cell holds twice the repeats when repeats × (backbone atoms per monomer) is odd, and twice when a
  syndiotactic pattern has an odd number of monomers (the brief's decision 3; derived here from the SMILES);
- distances that must not be undercut: ASE's covalent radii (``ase.data.covalent_radii``, Cordero et al.);
- the contract's texts: BUILDER.md §15.8 (R-poly-1 to R-poly-3), quoted below; R-1: ``lint_reason``.
Tolerances are design values: ±5 % on a repeat length (an embedded, force-field cleaned all-trans chain is
not a crystal structure), 5° between a backbone angle at the cell boundary and the same angle inside, and
EMBED_TOL (BK107) for a replay. The RDKit cases skip without RDKit; the declaration cases need neither RDKit
nor ASE.
"""
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from mace.core.refusal import RefusedError

REPO = Path(__file__).resolve().parents[1]
KIND_IDS = ("polymer.chain", "polymer.oligomer", "polymer.copolymer")

PE = "[*:1]CC[*:2]"
TFE = "[*:1]C(F)(F)C(F)(F)[*:2]"
CF2 = "[*:1]C(F)(F)[*:2]"
NYLON6 = "[*:1]NCCCCCC(=O)[*:2]"
PP = "[*:1]CC(C)[*:2]"
PA = "[*:1]/C=C/[*:2]"

#: Å per monomer along the chain (the sources above)
PE_REPEAT = 2 * 1.533 * math.sin(math.radians(111.9 / 2))                                     # 2.540
CF2_RISE = 1.53 * math.sqrt(math.sin(math.radians(58.0)) ** 2 - math.cos(math.radians(83.1)) ** 2) \
    / math.sin(math.radians(83.1))                                                             # 1.294
NYLON6_REPEAT = 17.40 / 2
REPEAT_TOL = 0.05
ANGLE_TOL = 5.0

#: BUILDER.md §15.8, word for word
CONTRACT_REFUSALS = {
    "R_POLY_1": "A monomer needs exactly two attachment points, [*:1] and [*:2]; this one has {n}",
    "R_POLY_2": "The chain does not close across the cell: the head and tail atoms are {d} Å apart after embedding",
    "R_POLY_3": "Tacticity needs a stereocenter in the monomer; this monomer has none",
}


def _rdkit():
    return pytest.importorskip("rdkit.Chem")


def _np():
    import numpy
    return numpy


def _b():
    from mace import builder
    return builder


def _polymers():
    from mace.builder import polymers
    return polymers


def run(kind_id, seed=7, **values):
    b = _b()
    vals = {k.replace("__", "."): v for k, v in values.items()}
    if seed is not None:
        vals["seed"] = seed
    return b.run(b.get(kind_id), values=vals)


def refusal(kind_id, **values):
    with pytest.raises(RefusedError) as exc:
        run(kind_id, **values)
    return exc.value.refusals[0]


def lint(text):
    from mace.codes.base import lint_reason
    return lint_reason(text)


def _kinds():
    return {k.id: k for k in _b().kinds()}


# --- what the SMILES says (RDKit in this file, never polymers.py) -------------------------------------------

def monomer_facts(smiles):
    """(heavy atoms, hydrogens, backbone atoms, Counter of (Z, bonded neighbors)) of one repeat unit."""
    Chem = _rdkit()
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ends = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    assert len(ends) == 2
    path = Chem.GetShortestPath(mol, ends[0], ends[1])
    real = [a for a in mol.GetAtoms() if a.GetAtomicNum() != 0]
    heavy = sum(1 for a in real if a.GetAtomicNum() > 1)
    return heavy, len(real) - heavy, len(path) - 2, Counter((a.GetAtomicNum(), a.GetDegree()) for a in real)


def cell_monomers(smiles, repeats, tacticity="isotactic"):
    """Decision 3: the cell is doubled when its backbone atoms are odd or a syndiotactic pattern is."""
    backbone = monomer_facts(smiles)[2]
    odd = (repeats * backbone) % 2 == 1 or (tacticity == "syndiotactic" and repeats % 2 == 1)
    return repeats * (2 if odd else 1)


# --- the periodic result, measured here ---------------------------------------------------------------------

def chain_arrays(structure):
    np = _np()
    assert structure.pbc == (True, False, False) and structure.periodicity == 1
    a = structure.lattice[0]
    assert structure.lattice[1] is None and structure.lattice[2] is None
    assert a[0] > 0 and abs(a[1]) < 1e-9 and abs(a[2]) < 1e-9, a          # BK19: 1D along +x
    return np.array(structure.numbers), np.array(structure.positions, float), float(a[0])


def periodic_bonds(structure):
    """The viewer's bonds of the 1D result as (i, j, n): atom j shifted by n cells along x (each pair once)."""
    from mace.gui.structures import bond_pairs
    numbers, pos, length = chain_arrays(structure)
    cell = [[length, 0.0, 0.0], [0.0, 60.0, 0.0], [0.0, 0.0, 60.0]]
    return [(int(i), int(j), int(t[0])) for i, j, t in bond_pairs(cell, pos, numbers, structure.pbc)]


def neighbors(structure):
    """atom -> [(neighbor, cells along x)]."""
    out = {i: [] for i in range(structure.n_sites)}
    for i, j, n in periodic_bonds(structure):
        out[i].append((j, n))
        out[j].append((i, -n))
    return out


def angle(p, q, r):
    np = _np()
    u, v = p - q, r - q
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v))))))


def backbone_angles(structure, backbone_z=(6, 7)):
    """For each backbone atom with two backbone neighbors: (environment, angle at it, touches the boundary).
    The backbone of the polymers used here is their C and N atoms that are no side group (a carbon bonded to
    one heavy atom only, a methyl, is a side group)."""
    np = _np()
    numbers, pos, length = chain_arrays(structure)
    nb = neighbors(structure)
    shift = np.array([length, 0.0, 0.0])
    heavy = {i: [(j, n) for j, n in nb[i] if numbers[j] > 1] for i in nb}
    chain = {i for i in nb if numbers[i] in backbone_z and len(heavy[i]) >= 2}
    out = []
    for i in sorted(chain):
        along = [(j, n) for j, n in heavy[i] if j in chain]
        if len(along) != 2:
            continue
        (j, n), (k, m) = along
        env = (int(numbers[i]), tuple(sorted(int(numbers[x]) for x, _ in nb[i])))
        out.append((env, angle(pos[j] + n * shift, pos[i], pos[k] + m * shift), n != 0 or m != 0))
    return out


def check_boundary(structure):
    """The backbone angles at the atoms of the boundary bond equal the same angles inside within ANGLE_TOL,
    and no backbone angle is straight (a wrongly closed odd chain has 180° at the boundary)."""
    rows = backbone_angles(structure)
    assert any(edge for _, _, edge in rows)
    by_env = {}
    for env, value, edge in rows:
        assert 100.0 < value < 135.0, (env, value)
        by_env.setdefault(env, []).append(value)
    for env, values in by_env.items():
        assert max(values) - min(values) <= ANGLE_TOL, (env, values)


def check_bonding(structure, smiles, monomers):
    """Every atom has the neighbors its SMILES gives it (the viewer's bond rule on the periodic result), the
    boundary is crossed by a bond, and no two atoms are closer than 0.8 × the sum of their covalent radii."""
    np = _np()
    from ase.data import covalent_radii
    numbers, pos, length = chain_arrays(structure)
    nb = neighbors(structure)
    got = Counter((int(numbers[i]), len(nb[i])) for i in nb)
    want = Counter({key: n * monomers for key, n in monomer_facts(smiles)[3].items()})
    assert got == want
    assert any(n != 0 for _, _, n in periodic_bonds(structure))
    for n in (-1, 0, 1):
        d = np.linalg.norm(pos[:, None, :] - (pos[None, :, :] + n * np.array([length, 0.0, 0.0])), axis=2)
        floor = 0.8 * (covalent_radii[numbers][:, None] + covalent_radii[numbers][None, :])
        if n == 0:
            np.fill_diagonal(d, 99.0)
        assert (d >= floor).all(), (n, float((d - floor).min()))


# --- declarations (no RDKit, no ASE) ------------------------------------------------------------------------

def test_three_kinds_declared():
    from mace.builder.kinds import molecule as molecule_kinds
    from mace.builder.kinds import polymers as kinds
    assert tuple(k.id for k in kinds.KINDS) == KIND_IDS
    assert kinds.EMBED_TOL == 0.1 == molecule_kinds.EMBED_TOL                     # BK107
    want = {"polymer.chain": ("Periodic polymer chain", (1,), "chain", 10, "Periodic Polymer Chain…"),
            "polymer.oligomer": ("Oligomer", (0,), "oligomer", 20, "Oligomer…"),
            "polymer.copolymer": ("Copolymer", (0, 1), "copolymer", 30, "Copolymer…")}
    for kid, (title, produces, fn, order, menu) in want.items():
        k = _kinds()[kid]
        assert (k.title, k.produces, k.fn) == (title, produces, "mace.builder.polymers:" + fn)
        assert (k.group, k.accepts, k.components, k.pool, k.seeded) == ("polymers", (), ("rdkit", "ase"), True, True)
        assert (k.replay, k.replay_tol, k.estimate, k.enumerates, k.gpu) == ("tolerance", 0.1, None, False, False)
        p = k.placement
        assert (p.category, p.order, p.when, p.menu_title) == ("Build: Polymers", order, "always", menu)


def test_params_as_the_contract():
    def rows(kid):
        return {s.key: s for s in _kinds()[kid].params}
    chain, oligomer, copolymer = (rows(k) for k in KIND_IDS)
    # FIX-P456j: the overlap and contact limits (R456-D-1) on every kind, last
    assert list(chain) == ["polymer.monomer", "polymer.repeats", "polymer.tacticity", "polymer.overlap",
                           "polymer.contact"]
    assert list(oligomer) == ["polymer.monomer", "polymer.length", "polymer.tacticity", "polymer.cap",
                              "polymer.overlap", "polymer.contact"]
    assert set(copolymer) == {"polymer.monomer_a", "polymer.monomer_b", "polymer.length", "polymer.sequence",
                              "polymer.fraction_a", "polymer.tacticity", "polymer.periodic", "polymer.cap",
                              "polymer.overlap", "polymer.contact"}
    for s in (chain["polymer.monomer"], oligomer["polymer.monomer"], copolymer["polymer.monomer_a"],
              copolymer["polymer.monomer_b"]):
        assert (s.type, s.default, s.required, s.constraints.syntax) == ("text", None, True, "smiles")
        assert s.section == "monomer"
    s = chain["polymer.repeats"]
    assert (s.type, s.default, s.constraints.min, s.constraints.max) == ("int", 1, 1, 50)
    assert s.units == "monomers per cell" and "doubled" in s.help
    for table in (chain, oligomer, copolymer):
        s = table["polymer.tacticity"]
        assert (s.type, s.default, s.choices) == ("choice", "isotactic", ("isotactic", "syndiotactic", "atactic"))
    for table in (oligomer, copolymer):
        s = table["polymer.length"]
        assert (s.type, s.default, s.units, s.constraints.min, s.constraints.max) == ("int", 10, "monomers", 2, 500)
        s = table["polymer.cap"]
        assert (s.type, s.default, s.choices) == ("choice", "H", ("H", "CH3"))
    assert oligomer["polymer.cap"].visible_when is None and copolymer["polymer.cap"].visible_when is not None
    s = copolymer["polymer.sequence"]
    assert (s.type, s.default, s.choices) == ("choice", "alternating", ("alternating", "random", "block"))
    s = copolymer["polymer.fraction_a"]
    assert (s.type, s.default, s.constraints.min, s.constraints.max) == ("float", 0.5, 0.0, 1.0)
    assert s.visible_when is not None
    s = copolymer["polymer.periodic"]
    assert (s.type, s.default) == ("bool", False)
    for kid in KIND_IDS:
        for spec in _kinds()[kid].params:
            assert spec.scope == "builder" and spec.record and spec.help and spec.label
            assert spec.section in ("monomer", "chain") and not spec.advanced
            assert spec.key not in spec.label and spec.key not in spec.help


def test_refusal_texts_r1():
    # BK104: module-level constants; R-poly-1 to -3 are the contract's, R-poly-4 is new with the cell rule
    polymers = _polymers()
    assert {name: getattr(polymers, name) for name in CONTRACT_REFUSALS} == CONTRACT_REFUSALS
    assert polymers.R_POLY_4 == ("The chain closes across the cell only with a bent backbone ({a}° at the boundary, "
                                 "{b}° inside); raise the repeats")
    fills = dict(n=3, d="12.34", a="180", b="112")
    for name in ("R_POLY_1", "R_POLY_2", "R_POLY_3", "R_POLY_4"):
        assert lint(getattr(polymers, name).format(**fills)) == [], name


def _subprocess(code):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=env,
                          cwd=str(REPO))
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stdout


def test_no_rdkit_or_ase_at_module_level():
    # BK3 for the kinds module; BK4 for the area module (numpy and mace.* only; RDKit and ASE inside functions)
    out = _subprocess("import sys, mace.builder.kinds.polymers; "
                      "print(sorted(m for m in ('rdkit', 'ase', 'numpy', 'mace.builder.polymers') "
                      "if m in sys.modules))")
    assert out.strip() == "[]"
    out = _subprocess("import sys, mace.builder.polymers as p; assert p.BUILDER_AREA is True; "
                      "print(sorted(m for m in ('rdkit', 'ase', 'mace.gui', 'mace.builder.molecule') "
                      "if m in sys.modules))")
    assert out.strip() == "[]"


def test_grayed_without_rdkit():
    # rdkit hidden with a None entry in sys.modules, so this case also runs where RDKit is installed
    code = """
import json, sys
sys.modules['rdkit'] = None
from mace import builder
from mace.builder import deps
from mace.core.refusal import RefusedError
man = {k['id']: k for k in builder.manifest()['kinds']}
out = {}
for kid in %r:
    k = builder.get(kid)
    want = deps.MISSING_PACKAGE.format(kind=k.title, package='rdkit', hint=deps.COMPONENTS['rdkit'].hint)
    vals = {'polymer.monomer_a': '[*:1]CC[*:2]', 'polymer.monomer_b': '[*:1]CC[*:2]'} if kid.endswith('copolymer') \\
        else {'polymer.monomer': '[*:1]CC[*:2]'}
    try:
        builder.run(k, values=vals)
        ran = 'ran'
    except RefusedError as exc:
        ran = exc.refusals[0].reason == want
    e = man[kid]
    out[kid] = [e['available'], e['refusals'][0]['reason'] == want, ran, e['placement']['category']]
print(json.dumps(out))
""" % (KIND_IDS,)
    got = json.loads(_subprocess(code).strip().splitlines()[-1])
    assert got == {kid: [False, True, True, "Build: Polymers"] for kid in KIND_IDS}


def test_mcp_tools_and_listing():
    # builder_describe's form of each kind (BK97) and builder_list's manifest name the three kinds (no RDKit needed
    # to list)
    from mace.builder import mcp
    for kid in KIND_IDS:
        described = mcp.builder_describe(_kinds()[kid].id)
        assert described["run_with"] == "builder_run"
        props = described["settings_schema"]["properties"]
        assert "output" in described["takes"] and "seed" in props
        assert ("polymer_monomer_a" if kid.endswith("copolymer") else "polymer_monomer") in props
    listed = [k["id"] for k in mcp.builder_list()["kinds"] if k["group"] == "polymers"]
    assert listed == list(KIND_IDS)


# --- (1), (2) periodic chains: repeat lengths, counts, which cell closes, the boundary ----------------------

CHAINS = [("PE", PE, 1, PE_REPEAT), ("PE", PE, 2, PE_REPEAT),
          ("PTFE", TFE, 1, 2 * CF2_RISE), ("PTFE", TFE, 2, 2 * CF2_RISE),
          ("nylon-6", NYLON6, 1, NYLON6_REPEAT), ("nylon-6", NYLON6, 2, NYLON6_REPEAT),
          ("PTFE as CF2", CF2, 13, CF2_RISE)]
#: by hand from the SMILES: the backbone atoms per monomer and the monomers the cell must hold
CHAIN_CELLS = {("PE", 1): (2, 1), ("PE", 2): (2, 2), ("PTFE", 1): (2, 1), ("PTFE", 2): (2, 2),
               ("nylon-6", 1): (7, 2), ("nylon-6", 2): (7, 2), ("PTFE as CF2", 13): (1, 26)}


@pytest.fixture(scope="module")
def chains():
    _rdkit()
    return {(name, repeats): run("polymer.chain", polymer__monomer=smiles, polymer__repeats=repeats)
            for name, smiles, repeats, _ in CHAINS}


@pytest.mark.parametrize("name,smiles,repeats,per_monomer", CHAINS, ids=[f"{c[0]}-{c[2]}" for c in CHAINS])
def test_chain_repeat_length_and_cell(chains, name, smiles, repeats, per_monomer):
    built = chains[(name, repeats)]
    numbers, pos, length = chain_arrays(built.structure)
    heavy, hydrogens, backbone, _ = monomer_facts(smiles)
    m = cell_monomers(smiles, repeats)
    assert (backbone, m) == CHAIN_CELLS[(name, repeats)]
    assert built.info["cell_monomers"] == m
    assert built.structure.n_sites == (heavy + hydrogens) * m
    assert Counter(int(z) for z in numbers) == Counter(
        {z: n * m for z, n in Counter(k[0] for k in monomer_facts(smiles)[3].elements()).items()})
    assert length / m == pytest.approx(per_monomer, rel=REPEAT_TOL), (name, length / m, per_monomer)
    assert (pos[:, 0] >= -1e-9).all() and (pos[:, 0] < length + 1e-9).all()        # wrapped into the cell
    words = "%d monomer%s per cell" % (m, "" if m == 1 else "s")
    assert words in built.summary and ("%.3f Å" % length) in built.summary
    assert ("(doubled so the chain closes)" in built.summary) == (m != repeats)
    assert built.structure.charge == 0 and not built.structure.bonds


@pytest.mark.parametrize("name,smiles,repeats,per_monomer", CHAINS, ids=[f"{c[0]}-{c[2]}" for c in CHAINS])
def test_chain_bonds_across_the_boundary(chains, name, smiles, repeats, per_monomer):
    built = chains[(name, repeats)]
    check_boundary(built.structure)
    check_bonding(built.structure, smiles, cell_monomers(smiles, repeats))


def test_polyacetylene_against_the_suite_cell():
    _rdkit()
    from mace.gui.structures import read_d12
    deck = REPO / "examples" / "suite" / "4-polymer-1d" / "polyacetylene" / "SP" / "polyacetylene_sp.d12"
    ref = read_d12(deck)
    assert ref["pbc"] == [True, False, False] and sorted(ref["numbers"]) == [1, 1, 6, 6]
    a_ref = ref["cell"][0][0]
    assert a_ref == pytest.approx(2.45932205, abs=1e-8)                           # the deck's third line
    built = run("polymer.chain", polymer__monomer=PA, polymer__repeats=1)
    numbers, pos, length = chain_arrays(built.structure)
    assert sorted(int(z) for z in numbers) == [1, 1, 6, 6] and built.info["cell_monomers"] == 1
    assert length == pytest.approx(a_ref, rel=REPEAT_TOL)
    check_bonding(built.structure, PA, 1)
    # trans: the two hydrogens lie on opposite sides of the chain axis
    carbons = pos[numbers == 6]
    hydrogens = pos[numbers == 1]
    side = [float(h[1] - carbons[:, 1].mean()) for h in hydrogens]
    assert side[0] * side[1] < 0


# --- (4) refusals ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("smiles,n", [("CC[*:1]", 1), ("[*:1]CC([*:2])[*:3]", 3), ("CCC", 0)])
def test_r_poly_1_attachment_points(smiles, n):
    _rdkit()
    polymers = _polymers()
    for kid, key in (("polymer.chain", "polymer.monomer"), ("polymer.oligomer", "polymer.monomer")):
        r = refusal(kid, **{key.replace(".", "__"): smiles})
        assert r.reason == polymers.R_POLY_1.format(n=n) and r.axis == key
    r = refusal("polymer.copolymer", polymer__monomer_a=PE, polymer__monomer_b=smiles)
    assert r.reason == polymers.R_POLY_1.format(n=n) and r.axis == "polymer.monomer_b"


def test_r_poly_2_a_chain_that_does_not_close(monkeypatch):
    # contrived: the force-field step is replaced by one that stretches every distance by 1.6, so the bond
    # that closes the cell (C-C, 1.53 Å in the sources above) is 2.4 Å or more, outside the viewer's bond rule
    _rdkit()
    np = _np()
    polymers = _polymers()

    def stretched(mol, *args, **kwargs):
        conf = mol.GetConformer()
        for i, p in enumerate(np.array(conf.GetPositions()) * 1.6):
            conf.SetAtomPosition(i, [float(x) for x in p])
        return "stretched"

    monkeypatch.setattr(polymers, "_relax", stretched)
    r = refusal("polymer.chain", polymer__monomer=PE, polymer__repeats=2)
    m = re.fullmatch(re.escape(polymers.R_POLY_2).replace(r"\{d\}", r"(\d+\.\d\d)"), r.reason)
    assert m and float(m.group(1)) > 2.0, r.reason


def test_r_poly_4_a_bent_closure(monkeypatch):
    # contrived: after the straightening one backbone angle in the middle of the chain is set to 150°, so the
    # two ends of the cell no longer point the same way
    _rdkit()
    polymers = _polymers()
    real = polymers._straighten

    def bent(mol, backbone, *args, **kwargs):
        from rdkit.Chem import rdMolTransforms
        out = real(mol, backbone, *args, **kwargs)
        k = len(backbone) // 2
        rdMolTransforms.SetAngleDeg(mol.GetConformer(), backbone[k - 1], backbone[k], backbone[k + 1], 150.0)
        return out

    monkeypatch.setattr(polymers, "_straighten", bent)
    r = refusal("polymer.chain", polymer__monomer=PE, polymer__repeats=4)
    m = re.fullmatch(re.escape(polymers.R_POLY_4).replace(r"\{a\}", r"(\d+)").replace(r"\{b\}", r"(\d+)"), r.reason)
    assert m and abs(int(m.group(1)) - int(m.group(2))) > ANGLE_TOL, r.reason
    assert r.axis == "polymer.repeats"


def test_r_poly_3_tacticity_needs_a_stereocenter():
    _rdkit()
    polymers = _polymers()
    for tacticity in ("syndiotactic", "atactic"):
        r = refusal("polymer.chain", polymer__monomer=PE, polymer__tacticity=tacticity)
        assert r.reason == polymers.R_POLY_3 and r.axis == "polymer.tacticity"
        r = refusal("polymer.oligomer", polymer__monomer=PE, polymer__tacticity=tacticity)
        assert r.reason == polymers.R_POLY_3
    assert run("polymer.chain", polymer__monomer=PE, polymer__tacticity="isotactic").structure.n_sites == 6


# --- (5) oligomers -------------------------------------------------------------------------------------------

def molecule_degrees(structure):
    return Counter((int(z), sum(1 for b in structure.bonds if i in b[:2])) for i, z in enumerate(structure.numbers))


@pytest.mark.parametrize("cap,carbons,hydrogens", [("H", 20, 42), ("CH3", 22, 46)])
def test_oligomer_caps_and_counts(cap, carbons, hydrogens):
    # by hand: ten C2H4 units are C20H40; two H caps give C20H42, two CH3 caps C22H46 (the alkanes CnH2n+2)
    _rdkit()
    built = run("polymer.oligomer", polymer__monomer=PE, polymer__length=10, polymer__cap=cap)
    s = built.structure
    assert s.periodicity == 0 and s.pbc == (False, False, False)
    assert Counter(s.numbers) == Counter({6: carbons, 1: hydrogens})
    # one molecule, every carbon with four bonds, every hydrogen with one
    assert molecule_degrees(s) == Counter({(6, 4): carbons, (1, 1): hydrogens})
    assert len(s.bonds) == carbons + hydrogens - 1
    assert "C%dH%d" % (carbons, hydrogens) in built.summary


def end_to_end(structure, z=6):
    np = _np()
    pos = np.array(structure.positions, float)[np.array(structure.numbers) == z]
    return float(max(np.linalg.norm(pos - p, axis=1).max() for p in pos))


def test_a_long_oligomer_is_a_straight_chain():
    # 60 propylene units: far more atoms than one embedding takes, and a backbone whose two bond angles differ
    # (CH2 and CH), so an all-trans chain that is not straightened curls into an arc. The 120 backbone carbons
    # of a straight zigzag span 119 bonds: 59.5 zigzag repeats (PE_REPEAT, the same C-C backbone) less the
    # tolerance at least, and at most the 119 bonds laid end to end (r = 1.533 Å, the source above) plus the
    # two end bonds to a methyl carbon
    _rdkit()
    # isotactic PP all-trans crowds its methyl groups (R456-D-1, refused at the default contact limit,
    # tests/test_fix_p456j_overlap.py): the straightening is checked with the contact check off
    built = run("polymer.oligomer", polymer__monomer=PP, polymer__length=60, polymer__contact=0)
    s = built.structure
    assert Counter(s.numbers) == Counter({6: 180, 1: 362})                         # C180H362, by hand
    assert molecule_degrees(s) == Counter({(6, 4): 180, (1, 1): 362})
    assert 59.5 * PE_REPEAT * (1 - REPEAT_TOL) <= end_to_end(s) <= 121 * 1.533


def dihedral(p0, p1, p2, p3):
    np = _np()
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - (b0 @ b1) * b1, b2 - (b2 @ b1) * b1
    return math.degrees(math.atan2(float(np.cross(b1, v) @ w), float(v @ w)))


@pytest.mark.parametrize("smiles,cis", [("[*:1]C/C=C\\C[*:2]", True), ("[*:1]C/C=C/C[*:2]", False),
                                        ("[*:1]CC=CC[*:2]", False)], ids=["cis", "trans", "unwritten"])
def test_a_backbone_double_bond_keeps_cis_or_trans(smiles, cis):
    # 1,4-polybutadiene: cis means the two CH2 groups on one side of C=C (a torsion near 0°), trans on opposite
    # sides (near 180°), by definition; a double bond the SMILES leaves unwritten is built trans
    _rdkit()
    np = _np()
    s = run("polymer.oligomer", polymer__monomer=smiles, polymer__length=4).structure
    pos = np.array(s.positions, float)
    doubles = [(i, j) for i, j, order in s.bonds if order == 2.0]
    assert len(doubles) == 4 and Counter(s.numbers) == Counter({6: 16, 1: 26})   # (C4H6) × 4 + two H caps
    for i, j in doubles:
        before = [k for b in s.bonds for k in b[:2] if i in b[:2] and k not in (i, j) and s.numbers[k] == 6]
        after = [k for b in s.bonds for k in b[:2] if j in b[:2] and k not in (i, j) and s.numbers[k] == 6]
        assert len(before) == 1 and len(after) == 1
        angle_ = abs(dihedral(pos[before[0]], pos[i], pos[j], pos[after[0]]))
        assert (angle_ < 20.0) if cis else (angle_ > 160.0), (smiles, angle_)


# --- (6) copolymers ----------------------------------------------------------------------------------------

def sequence_of(built):
    """The sequence as the build record's summary line states it."""
    line = built.structure.origin.modifications[-1]
    assert line.startswith("polymer.copolymer: ")
    m = re.search(r"sequence ([AB]+)\b", line)
    assert m, line
    return m.group(1)


def copolymer(seed=7, **values):
    values.setdefault("polymer__monomer_b", TFE)
    return run("polymer.copolymer", seed=seed, polymer__monomer_a=PE, **values)


def test_copolymer_sequences():
    # A is C2H4, B is C2F4: the fluorine count is 4 per B, the hydrogen count 4 per A plus the two H caps
    _rdkit()
    np = _np()
    built = copolymer(polymer__length=10)
    assert sequence_of(built) == "ABABABABAB" == built.info["sequence"]
    assert Counter(built.structure.numbers) == Counter({6: 20, 9: 20, 1: 22}) and built.structure.periodicity == 0
    built = copolymer(polymer__length=10, polymer__sequence="block", polymer__fraction_a=0.3)
    assert sequence_of(built) == "AAABBBBBBB"                                      # round(0.3 × 10) = 3 A, then B
    assert Counter(built.structure.numbers) == Counter({6: 20, 9: 28, 1: 14})
    # the block order in space: along the chain every CH2 carbon comes before every CF2 carbon (or after)
    s = built.structure
    pos, numbers = np.array(s.positions, float), np.array(s.numbers)
    carbons = [i for i in range(s.n_sites) if numbers[i] == 6]
    fluorinated = {i for i in carbons if any(numbers[j] == 9 for b in s.bonds if i in b[:2] for j in b[:2])}
    axis = np.linalg.svd(pos[carbons] - pos[carbons].mean(axis=0))[2][0]
    x_f = [float(pos[i] @ axis) for i in fluorinated]
    x_h = [float(pos[i] @ axis) for i in carbons if i not in fluorinated]
    assert max(x_h) < min(x_f) or max(x_f) < min(x_h)
    built = copolymer(polymer__length=9, polymer__sequence="block", polymer__cap="CH3")
    assert sequence_of(built) == "AAAAABBBB"                                       # 4.5 rounds half up: 5 A
    assert Counter(built.structure.numbers) == Counter({6: 20, 9: 16, 1: 26})      # 18 C + two CH3 caps; 20 + 6 H


def test_random_copolymer_is_reproducible_by_seed():
    _rdkit()
    first = copolymer(seed=5, polymer__length=12, polymer__sequence="random", polymer__fraction_a=0.25)
    again = copolymer(seed=5, polymer__length=12, polymer__sequence="random", polymer__fraction_a=0.25)
    seq = sequence_of(first)
    assert seq == sequence_of(again) and first.structure.positions == again.structure.positions
    assert Counter(seq) == Counter({"A": 3, "B": 9})                               # round(0.25 × 12) = 3 A
    others = {sequence_of(copolymer(seed=s, polymer__length=12, polymer__sequence="random",
                                    polymer__fraction_a=0.25)) for s in (6, 7, 8)}
    assert others != {seq}                                                         # the seed draws the order
    assert first.structure.origin.recipe_dict()["seed"] == 5


def test_periodic_copolymer_is_1d():
    _rdkit()
    built = copolymer(polymer__length=4, polymer__periodic=True)
    s = built.structure
    numbers, pos, length = chain_arrays(s)
    assert sequence_of(built) == "ABAB" and built.info["cell_monomers"] == 4       # 8 backbone atoms: not doubled
    assert Counter(int(z) for z in numbers) == Counter({6: 8, 9: 8, 1: 8})         # no caps
    # ETFE's alternating chain: two zigzag repeats of the C-C backbone per A-B pair
    assert length / 4 == pytest.approx(PE_REPEAT, rel=REPEAT_TOL)
    check_boundary(s)
    odd = copolymer(polymer__length=3, polymer__periodic=True, polymer__monomer_b=CF2)
    assert sequence_of(odd) == "ABAABA" and odd.info["cell_monomers"] == 6         # A B A: 5 backbone atoms, doubled
    assert "(doubled so the chain closes)" in odd.summary
    check_boundary(odd.structure)


# --- (7) tacticity by dyads ------------------------------------------------------------------------------

def dyad_signs(positions, numbers, nb, shift, order_axis=None):
    """For each backbone stereocenter of polypropylene (a carbon with three carbon neighbors of which exactly
    one is a methyl): the sign of the signed volume (C_prev, C_next, methyl) about it, the centers and each
    center's two backbone neighbors ordered along the chain."""
    np = _np()

    def carbons(i):
        return [(j, n) for j, n in nb[i] if numbers[j] == 6]

    def methyl(j):
        return sum(1 for k, _ in nb[j] if numbers[k] == 1) == 3

    axis = np.array([1.0, 0.0, 0.0]) if order_axis is None else order_axis
    rows = []
    for i in range(len(numbers)):
        if numbers[i] != 6 or len(carbons(i)) != 3:
            continue
        side = [(j, n) for j, n in carbons(i) if methyl(j)]
        if len(side) != 1:
            continue
        along = sorted(((positions[j] + n * shift) for j, n in carbons(i) if (j, n) != side[0]),
                       key=lambda p: float(p @ axis))
        c = positions[i]
        m = positions[side[0][0]] + side[0][1] * shift
        volume = float(np.dot(np.cross(along[0] - c, along[1] - c), m - c))
        assert abs(volume) > 0.5, volume                                           # a real tetrahedral center
        rows.append((float(c @ axis), 1 if volume > 0 else -1))
    return [sign for _, sign in sorted(rows)]


def chain_dyads(built):
    np = _np()
    numbers, pos, length = chain_arrays(built.structure)
    return dyad_signs(pos, numbers, neighbors(built.structure), np.array([length, 0.0, 0.0]))


def test_tacticity_of_periodic_polypropylene():
    _rdkit()
    # the isotactic chain with the contact check off (R456-D-1: refused at the default, test_fix_p456j_overlap.py)
    iso = run("polymer.chain", polymer__monomer=PP, polymer__repeats=4, polymer__contact=0)
    assert iso.info["cell_monomers"] == 4 and iso.structure.n_sites == 36          # C3H6 × 4
    signs = chain_dyads(iso)
    assert len(signs) == 4 and len(set(signs)) == 1                                # all alike, the boundary included
    check_boundary(iso.structure)
    check_bonding(iso.structure, PP, 4)
    syn = run("polymer.chain", polymer__monomer=PP, polymer__repeats=4, polymer__tacticity="syndiotactic")
    signs = chain_dyads(syn)
    assert len(signs) == 4 and all(signs[i] == -signs[(i + 1) % 4] for i in range(4))     # alternating, cyclic
    check_boundary(syn.structure)
    # an odd number of syndiotactic monomers cannot repeat: the cell is doubled
    one = run("polymer.chain", polymer__monomer=PP, polymer__repeats=1, polymer__tacticity="syndiotactic")
    assert one.info["cell_monomers"] == 2 == cell_monomers(PP, 1, "syndiotactic")
    assert "2 monomers per cell (doubled so the chain closes)" in one.summary
    signs = chain_dyads(one)
    assert sorted(signs) == [-1, 1]
    check_boundary(one.structure)
    # the straightened chains keep the zigzag's repeat (the same C-C backbone as polyethylene)
    for built in (iso, syn, one):
        m = built.info["cell_monomers"]
        assert chain_arrays(built.structure)[2] / m == pytest.approx(PE_REPEAT, rel=REPEAT_TOL)


def test_atactic_periodic_chain():
    _rdkit()
    # with the contact check off: an atactic draw puts isotactic dyads side by side (R456-D-1)
    kw = dict(polymer__monomer=PP, polymer__repeats=8, polymer__tacticity="atactic", polymer__contact=0)
    first, again = run("polymer.chain", seed=3, **kw), run("polymer.chain", seed=3, **kw)
    assert first.structure.positions == again.structure.positions
    assert "atactic within the cell (8 monomers)" in first.summary
    signs = chain_dyads(first)
    assert len(signs) == 8
    drawn = {tuple(chain_dyads(run("polymer.chain", seed=s, **kw))) for s in (3, 4, 5, 6)}
    assert len(drawn) > 1                                                          # the seed draws the pattern
    check_boundary(first.structure)


def test_tacticity_of_an_oligomer():
    _rdkit()
    np = _np()
    for tacticity in ("isotactic", "syndiotactic"):
        # the contact check off for the isotactic chain (R456-D-1)
        s = run("polymer.oligomer", polymer__monomer=PP, polymer__length=10, polymer__tacticity=tacticity,
                polymer__contact=0).structure
        numbers, pos = np.array(s.numbers), np.array(s.positions, float)
        nb = {i: [] for i in range(s.n_sites)}
        for i, j, _ in s.bonds:
            nb[i].append((j, 0))
            nb[j].append((i, 0))
        carbons = pos[numbers == 6]
        axis = np.linalg.svd(carbons - carbons.mean(axis=0))[2][0]
        signs = dyad_signs(pos, numbers, nb, np.zeros(3), axis)
        # the first unit's CH carries two methyls and the last unit's is a CH2 (H caps): eight centers remain
        assert len(signs) == 8
        if tacticity == "isotactic":
            assert len(set(signs)) == 1
        else:
            assert all(signs[i] == -signs[i + 1] for i in range(7))


# --- (8) replay ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind_id,values", [
    ("polymer.chain", {"polymer__monomer": NYLON6}),
    ("polymer.oligomer", {"polymer__monomer": PP, "polymer__length": 6, "polymer__tacticity": "atactic",
                          "polymer__contact": 0}),          # the setting is recorded and replayed (R456-D-1)
    ("polymer.copolymer", {"polymer__monomer_a": PE, "polymer__monomer_b": TFE, "polymer__sequence": "random",
                           "polymer__periodic": True}),
], ids=["chain", "oligomer", "copolymer"])
def test_replay_with_the_recorded_seed(kind_id, values):
    _rdkit()
    np = _np()
    from mace.builder import record
    from mace.builder.kinds.polymers import EMBED_TOL
    first, again = run(kind_id, seed=21, **values), run(kind_id, seed=21, **values)
    delta = np.abs(np.array(first.structure.positions) - np.array(again.structure.positions)).max()
    assert delta <= EMBED_TOL
    assert first.structure.origin.recipe_dict()["seed"] == 21
    assert record.rebuild(first.structure.origin).verdict in ("same", "within_tolerance")


# --- (10) the real invocation path ---------------------------------------------------------------------------

def _cli(*args, cwd):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", *args], capture_output=True,
                          text=True, timeout=600, env=env, cwd=str(cwd))


def test_build_list_names_the_three_kinds(tmp_path):
    _rdkit()                                    # without RDKit the three are listed only by --all, as unavailable
    proc = _cli("build", "list", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "\nPolymers\n" in proc.stdout
    for kid in KIND_IDS:
        assert re.search(r"^\s+%s\s+%s" % (re.escape(kid), re.escape(_kinds()[kid].title)), proc.stdout, re.M), kid


def test_mace_cli_builds_a_polyethylene_chain(tmp_path):
    _rdkit()
    import ase.io
    proc = _cli("build", "run", "polymer.chain", "--help", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr[-2000:]
    for flag in ("--polymer-monomer", "--polymer-repeats", "--polymer-tacticity", "--seed"):
        assert flag in proc.stdout, flag
    out = tmp_path / "pe.extxyz"
    proc = _cli("build", "run", "polymer.chain", "--polymer-monomer", PE, "--polymer-repeats", "2", "--seed", "7",
                "--no-input", "--out", str(out), cwd=tmp_path)
    assert proc.returncode == 0, (proc.stdout[-2000:], proc.stderr[-2000:])
    atoms = ase.io.read(str(out))
    assert len(atoms) == 12 and list(atoms.pbc) == [True, False, False]            # (C2H4) × 2
    assert Counter(atoms.get_atomic_numbers().tolist()) == Counter({6: 4, 1: 8})
    assert atoms.cell[0][0] / 2 == pytest.approx(PE_REPEAT, rel=REPEAT_TOL)
    # the file equals the in-process build with the same seed (BK107)
    same = run("polymer.chain", polymer__monomer=PE, polymer__repeats=2, seed=7)
    assert atoms.cell[0][0] == pytest.approx(chain_arrays(same.structure)[2], abs=0.1)
