"""The molecule kinds (BUILDER §15.2, PB-S1): molecule.from_smiles, from_file, embed, perceive, depict.

Sources of the expected values (VERIFY_RULES V2):
- molecular graphs and formulas: PubChem PUG REST (read 2026-11-04), quoted with their CIDs in PUBCHEM below;
  a result is compared with PubChem's string as RDKit canonical SMILES of both (canonicalization is the
  comparison, the graph is PubChem's), without stereo (``isomericSmiles=False``: PubChem's FEC entry has none,
  while a 3D output is one enantiomer; MACE itself keeps the stereo);
- atom counts: by hand from the formula (EC C3H4O3 = 10 atoms, DEC C5H10O3 = 18, C2H6Se = 9);
- the refusal texts and EMBED_TOL: read from the modules (BK104, BK107; EMBED_TOL is a design constant,
  round 17, so the replay case perturbs by half and twice it);
- the MMFF-untyped molecule: RDKit's own ``MMFFHasAllMoleculeParams`` is the oracle, called in the test;
- the raw embedding: RDKit's ETKDG v3 with the same seed, called in the test;
- R-1: ``mace.codes.base.lint_reason`` (read, not copied).
No RDKit-printed value is an expectation. The RDKit cases skip without RDKit; the declaration cases need
neither RDKit nor ASE.
"""
import dataclasses
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from mace.core.refusal import RefusedError
from mace.core.structure import Structure

REPO = Path(__file__).resolve().parents[1]
CORPUS = REPO / "test" / "OPT"
KIND_IDS = ("molecule.from_smiles", "molecule.from_file", "molecule.embed", "molecule.perceive",
            "molecule.depict")

#: PubChem (PUG REST, CID -> SMILES, MolecularFormula; read 2026-11-04)
PUBCHEM = {
    "EC": (7303, "C1COC(=O)O1", "C3H4O3"),                                  # ethylene carbonate
    "DEC": (7766, "CCOC(=O)OCC", "C5H10O3"),                                # diethyl carbonate
    "EMS": (79059, "CCS(=O)(=O)C", "C3H8O2S"),                              # ethyl methyl sulfone
    "FEC": (2769656, "C1C(OC(=O)O1)F", "C3H3FO3"),                          # fluoroethylene carbonate
    "Suflolane": (31347, "C1CCS(=O)(=O)C1", "C4H8O2S"),                     # sulfolane (the corpus's spelling)
    "LiFSI": (86277430, "[Li+].[N-](S(=O)(=O)F)S(=O)(=O)F", "F2LiNO4S2"),   # lithium bis(fluorosulfonyl)imide
}
SYMBOL = {1: "H", 3: "Li", 6: "C", 7: "N", 8: "O", 9: "F", 16: "S", 34: "Se"}


def _rdkit():
    return pytest.importorskip("rdkit.Chem")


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


def formula_counts(text):
    return {el: int(n or 1) for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", text)}


def counts(structure):
    out = {}
    for z in structure.numbers:
        out[SYMBOL[z]] = out.get(SYMBOL[z], 0) + 1
    return out


def fragments(structure):
    """Connected components of Structure.bonds (union-find; independent of RDKit)."""
    parent = list(range(structure.n_sites))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j, _ in structure.bonds:
        parent[find(i)] = find(j)
    return len({find(i) for i in range(structure.n_sites)})


def canonical(smiles):
    Chem = _rdkit()
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False)


def skeleton(smiles):
    """The heavy-atom skeleton with bond orders and charges dropped, canonical (the form-independent graph)."""
    Chem = _rdkit()
    m = Chem.RWMol(Chem.RemoveHs(Chem.MolFromSmiles(smiles)))
    Chem.Kekulize(m, clearAromaticFlags=True)
    for b in m.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
    for a in m.GetAtoms():
        a.SetFormalCharge(0)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
    m.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(m, isomericSmiles=False)


def fragment_charges(smiles):
    Chem = _rdkit()
    mol = Chem.MolFromSmiles(smiles)
    return sorted(sum(a.GetFormalCharge() for a in f.GetAtoms()) for f in Chem.GetMolFrags(mol, asMols=True))


def lint(text):
    from mace.codes.base import lint_reason
    return lint_reason(text)


# --- 1. declarations (no RDKit, no ASE) -------------------------------------------------------------

def _kinds():
    b = _builder()
    return {k.id: k for k in b.kinds()}


def test_five_kinds_declared():
    from mace.builder.kinds import molecule as km
    found = _kinds()
    assert [k.id for k in km.KINDS] == list(KIND_IDS)
    assert km.EMBED_TOL == 0.1        # BK107 / X1b-19: the design constant (round 17: no independent source)
    for kid in KIND_IDS:
        k = found[kid]
        assert (k.group, k.components, k.pool, k.calling, k.estimate) == ("molecule", ("rdkit", "ase"), True,
                                                                          "structure", None)
        assert k.fn == "mace.builder.molecule:" + kid.split(".")[1]
        assert k.placement.category == "Build: Molecule" and k.panel is None
    for kid in ("molecule.from_smiles", "molecule.from_file"):
        k = found[kid]
        assert (k.accepts, k.produces, k.seeded, k.replay, k.replay_tol) == ((), (0,), True, "tolerance",
                                                                             km.EMBED_TOL)
        assert k.placement.when == "always"
    k = found["molecule.embed"]
    assert (k.accepts, k.produces, k.seeded, k.replay, k.replay_tol) == ((0,), (0,), True, "tolerance",
                                                                         km.EMBED_TOL)
    k = found["molecule.perceive"]
    assert (k.accepts, k.produces, k.seeded, k.replay) == ((0,), (0,), False, "exact")
    k = found["molecule.depict"]
    assert (k.accepts, k.produces, k.seeded, k.replay) == ((0,), (), False, "exact")
    for kid in KIND_IDS[2:]:
        assert found[kid].placement.when == "structure"
    orders = [found[kid].placement.order for kid in KIND_IDS]
    assert orders == [10, 20, 30, 40, 50]                 # BK108: steps of 10 in the table's order
    titles = [found[kid].title for kid in KIND_IDS]
    assert titles == ["Molecule from SMILES", "Molecule from a molfile or SDF", "Re-embed molecule",
                      "Perceive bonds", "2D depiction and SMILES"]


def _params(kid):
    return {s.key: s for s in _kinds()[kid].params}


def test_params_as_the_contract():
    p = _params("molecule.from_smiles")
    assert list(p) == ["smiles.text", "smiles.hydrogens", "smiles.forcefield", "smiles.clean"]
    t = p["smiles.text"]
    assert (t.type, t.default, t.required, t.constraints.syntax, t.constraints.max_length) == (
        "text", None, True, "smiles", 2000)
    for prefix in ("smiles", "file", "embed"):
        q = {s.key: s for s in _kinds()["molecule." + {"smiles": "from_smiles", "file": "from_file",
                                                          "embed": "embed"}[prefix]].params}
        h, ff, cl = q[prefix + ".hydrogens"], q[prefix + ".forcefield"], q[prefix + ".clean"]
        assert (h.type, h.default) == ("bool", True)
        assert (ff.type, ff.default, ff.choices) == ("choice", "mmff", ("mmff", "uff", "none"))
        assert (cl.type, cl.default) == ("bool", False)
    p = _params("molecule.from_file")
    assert list(p)[:3] == ["file.input", "file.record", "file.coordinates"]
    assert (p["file.input"].type, p["file.input"].default, p["file.input"].required,
            p["file.input"].constraints.suffixes) == ("file", None, True, (".mol", ".sdf"))
    assert (p["file.record"].type, p["file.record"].default, p["file.record"].constraints.min) == ("int", 1, 1)
    assert (p["file.coordinates"].default, p["file.coordinates"].choices) == ("auto", ("auto", "keep", "embed"))
    p = _params("molecule.embed")
    assert (p["embed.keep_stereo"].type, p["embed.keep_stereo"].default) == ("bool", True)
    p = _params("molecule.perceive")
    assert list(p) == ["perceive.orders", "perceive.charge"]           # UX-BLD1 §1.2: the Advanced row last
    assert (p["perceive.charge"].type, p["perceive.charge"].default) == ("int", None)
    assert (p["perceive.orders"].type, p["perceive.orders"].default) == ("bool", True)
    p = _params("molecule.depict")
    assert list(p) == ["depict.format", "depict.size"]
    assert (p["depict.format"].default, p["depict.format"].choices) == ("svg", ("svg", "smiles", "molfile"))
    s = p["depict.size"]
    assert (s.type, s.default, s.units, s.constraints.min, s.constraints.max) == ("int", 300, "px", 100, 2000)
    assert s.visible_when is not None
    for kid in KIND_IDS:
        for spec in _kinds()[kid].params:
            assert spec.scope == "builder" and spec.record and spec.help


def test_refusal_texts_r1():
    # BK104: module-level constants with the contract's texts (BUILDER.md §15.2), R-1 once filled
    from mace.builder import molecule
    contract = {
        "R_MOL_1": "RDKit could not read this {syntax}: {message}",
        "R_MOL_2": "RDKit could not embed this molecule in 3D (seed {seed}); try another seed",
        "R_MOL_3": "MMFF has no parameters for this molecule; choose UFF or none",
        "R_MOL_4": "{path} has {n} records; record {k} does not exist",
        "R_MOL_5": "No bonds were found between these atoms; check the structure or the bond rule",
    }
    assert {name: getattr(molecule, name) for name in contract} == contract
    fills = dict(syntax="SMILES", message="SMILES Parse Error: unclosed ring for input: 'C1CC'", seed=2147483647,
                 path="solvents.sdf", n=2, k=3)
    for text in contract.values():
        assert lint(text.format(**fills)) == [], text


def test_kinds_module_imports_alone():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO)
    code = ("import sys, mace.builder.kinds.molecule; "
            "print(sorted(m for m in ('rdkit', 'ase', 'numpy', 'mace.builder.molecule') if m in sys.modules))")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
                          cwd=str(REPO))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip() == "[]"


def test_grayed_without_rdkit():
    # rdkit hidden with a None entry in sys.modules (find_spec then reports it missing), so this case also
    # runs where RDKit is installed; the manifest still lists every molecule kind
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO)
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
    e = man[kid]
    try:
        builder.run(k, values={'smiles.text': 'C'} if kid.endswith('smiles') else {})
        ran = 'ran'
    except RefusedError as exc:
        ran = exc.refusals[0].reason == want
    out[kid] = [e['available'], e['refusals'][0]['reason'] == want, ran]
out['listed'] = [[man[kid]['available'], man[kid]['refusals'][0]['reason'] == deps.MISSING_PACKAGE.format(
    kind=builder.get(kid).title, package='rdkit', hint=deps.COMPONENTS['rdkit'].hint)] for kid in %r]
print(json.dumps(out))
""" % (KIND_IDS[:2], KIND_IDS)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
                          cwd=str(REPO))
    assert proc.returncode == 0, proc.stderr[-2000:]
    import json
    got = json.loads(proc.stdout.strip().splitlines()[-1])
    assert got.pop("listed") == [[False, True]] * len(KIND_IDS)
    assert got == {kid: [False, True, True] for kid in KIND_IDS[:2]}


def test_source_kinds_refuse_without_and_with_wrong_source():
    from mace.builder import deps
    b = _builder()
    k = b.get("molecule.perceive")
    with pytest.raises(RefusedError) as exc:
        b.run(k, values={})
    assert exc.value.refusals[0].reason == deps.NO_SOURCE.format(kind=k.title)
    bulk = Structure(numbers=(6,), positions=((0.0, 0.0, 0.0),),
                     lattice=((3.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 3.0)))
    with pytest.raises(RefusedError) as exc:
        b.run(k, source=bulk, values={})
    assert deps.WRONG_INPUT.format(kind=k.title, accepted="0D", actual="3D") in [
        r.reason for r in exc.value.refusals]


# --- 2. from SMILES ----------------------------------------------------------------------------------

def test_from_smiles_ec_defaults():
    _rdkit()
    s = run("molecule.from_smiles", smiles__text=PUBCHEM["EC"][1]).structure
    assert s.periodicity == 0 and s.n_sites == 10          # C3H4O3: 3 + 4 + 3
    assert counts(s) == formula_counts(PUBCHEM["EC"][2])
    assert [o for _, _, o in s.bonds].count(2.0) == 1      # the one C=O
    assert len(s.bonds) == 10                              # 5 ring bonds, C=O, 4 C-H
    assert s.charge == 0 and s.n_unpaired == 0
    assert canonical(run("molecule.depict", source=s, depict__format="smiles").report["text"]) == \
        canonical(PUBCHEM["EC"][1])


def test_attachment_point_kept_as_placeholder():
    _rdkit()
    built = run("molecule.from_smiles", smiles__text="C[*:1]")
    s = built.structure
    assert s.n_sites == 5 and s.numbers.count(1) == 4      # CH3 + the placeholder H
    (i,) = [n for n, lab in enumerate(s.labels) if lab == "*1"]
    assert s.numbers[i] == 1
    assert "*1" in built.summary and "placeholder" in built.summary
    two = run("molecule.from_smiles", smiles__text="*CC*", smiles__forcefield="uff").structure
    assert sorted(lab for lab in two.labels if lab.startswith("*")) == ["*1", "*2"]


def test_charge_and_radical():
    _rdkit()
    assert run("molecule.from_smiles", smiles__text="[NH4+]").structure.charge == 1
    s = run("molecule.from_smiles", smiles__text="[CH3]", smiles__forcefield="none").structure
    assert s.n_unpaired == 1 and s.charge == 0


@pytest.mark.parametrize("bad", ["C1CC", "C(C)(C)(C)(C)C"])
def test_r_mol_1_unreadable_smiles(bad):
    _rdkit()
    from mace.builder import molecule
    reason = refusal("molecule.from_smiles", smiles__text=bad)
    assert reason.startswith(molecule.R_MOL_1.split("{message}")[0].format(syntax="SMILES"))
    assert len(reason) > len("RDKit could not read this SMILES: ")
    assert lint(reason) == []


def test_r_mol_1_long_message_is_cut():
    _rdkit()
    reason = refusal("molecule.from_smiles", smiles__text="C1" + "C" * 1990)
    assert lint(reason) == [] and len(reason) <= 200


def test_r_mol_3_untyped_and_uff_builds():
    Chem = _rdkit()
    from rdkit.Chem import rdForceFieldHelpers
    from mace.builder import molecule
    smi = "C[Se]C"                                         # dimethyl selenide (picked at step 0)
    assert not rdForceFieldHelpers.MMFFHasAllMoleculeParams(Chem.AddHs(Chem.MolFromSmiles(smi)))   # the oracle
    assert refusal("molecule.from_smiles", smiles__text=smi) == molecule.R_MOL_3
    s = run("molecule.from_smiles", smiles__text=smi, smiles__forcefield="uff").structure
    assert s.n_sites == 9 and counts(s) == {"C": 2, "H": 6, "Se": 1}


# --- 3. perception on real outputs ------------------------------------------------------------------

def _perceive_report(structure):
    p = run("molecule.perceive", source=structure)
    d = run("molecule.depict", source=p.structure, depict__format="smiles")
    return p, d.report["text"]


@pytest.fixture(scope="module")
def suite_ec(tmp_path_factory):
    from mace.examples_suite import copy_suite
    root = copy_suite(tmp_path_factory.mktemp("bldmol") / "s", hydrated=True)
    return root / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.out"


def _final(out):
    from mace.codes.crystal.read import CrystalRead
    s = CrystalRead().final_structure(out)
    assert s is not None and s.periodicity == 0
    return s


def test_perceive_suite_ec(suite_ec):
    _rdkit()
    s = _final(suite_ec)
    p, smi = _perceive_report(s)
    assert canonical(smi) == canonical(PUBCHEM["EC"][1])
    assert counts(p.structure) == formula_counts(PUBCHEM["EC"][2])
    assert p.structure.positions == s.positions           # perception moves no atom
    assert p.resolved["perceive.charge"] == 0


@pytest.mark.parametrize("stem", ["EC", "DEC", "EMS", "FEC", "Suflolane", "LiFSI"])
def test_perceive_corpus(stem):
    _rdkit()
    out = CORPUS / f"{stem}_MOLECULE_OPT_symm_HSESOL3C_SOLDEF2MSVP_opt_HSESOL3C_optimized.out"
    if not out.is_file():
        pytest.skip("needs the corpus test/OPT")
    p, smi = _perceive_report(_final(out))
    _, ref, formula = PUBCHEM[stem]
    assert counts(p.structure) == formula_counts(formula)
    if stem != "LiFSI":
        assert canonical(smi) == canonical(ref)
        if stem == "FEC":
            assert "@" in smi                              # the output's one enantiomer is kept by MACE
        return
    # LiFSI (orchestrator decision 2026-11-05, option (a)): the bond rule bonds Li to S, N and O, so §1.3's
    # ionic rule leaves Li unbonded (formal +1); RDKit draws FSI- as O=S(=O)(F)N=S(=O)([O-])F, a resonance
    # form of PubChem's [N-] one, so the form-independent graph is compared: skeleton, fragment charges, formula
    assert skeleton(smi) == skeleton(ref)
    assert "@" not in smi                                  # FSI- has no stereocenter (PubChem's entry has none)
    assert fragment_charges(smi) == fragment_charges(ref) == [-1, 1]
    assert p.structure.charge == 0 and fragments(p.structure) == 2
    li = p.structure.numbers.index(3)
    assert all(li not in (i, j) for i, j, _ in p.structure.bonds)
    assert "ionic" in p.summary


@pytest.mark.parametrize("smiles", ["[N-](S(=O)(=O)F)S(=O)(=O)F", PUBCHEM["LiFSI"][1], "CS(=O)(=O)[N-]S(C)(=O)=O"])
def test_resonance_form_carries_no_stereocenter(smiles):
    # The bond orders give these imides as N=S(=O)([O-]): one S then has four different-looking neighbors in
    # the kept form, while its two O are equivalent in the form-independent graph, so no S is a stereocenter
    # (PubChem's FSI- and LiFSI entries carry none)
    _rdkit()
    s = run("molecule.from_smiles", smiles__text=smiles).structure
    for src in (s, run("molecule.perceive", source=dataclasses.replace(s, bonds=())).structure):
        smi = run("molecule.depict", source=src, depict__format="smiles").report["text"]
        assert "@" not in smi and skeleton(smi) == skeleton(smiles)


@pytest.mark.parametrize("smiles", ["C[S@](=O)CC", "C[S@@](=O)c1ccccc1", "O=C1OC[C@H](F)O1"])
def test_real_stereocenters_keep_their_labels(smiles):
    # a sulfoxide with two different carbon groups, and FEC's ring carbon, are stereocenters (one each)
    _rdkit()
    s = run("molecule.from_smiles", smiles__text=smiles).structure
    smi = run("molecule.depict", source=s, depict__format="smiles").report["text"]
    assert len(re.findall("@+", smi)) == 1 and skeleton(smi) == skeleton(smiles)
    again = run("molecule.from_smiles", smiles__text=smi).structure
    assert run("molecule.depict", source=again, depict__format="smiles").report["text"] == smi


def test_r_mol_5_no_bonds():
    _rdkit()
    from mace.builder import molecule
    far = Structure(numbers=(6, 6), positions=((0.0, 0.0, 0.0), (10.0, 0.0, 0.0)), lattice=(None, None, None))
    assert refusal("molecule.perceive", source=far) == molecule.R_MOL_5
    assert refusal("molecule.embed", source=far) == molecule.R_MOL_5


# --- 4. embedding and replay -------------------------------------------------------------------------

def test_same_seed_same_structure_two_seeds_two_conformers():
    _rdkit()
    a = run("molecule.from_smiles", smiles__text=PUBCHEM["DEC"][1], seed=7).structure
    b = run("molecule.from_smiles", smiles__text=PUBCHEM["DEC"][1], seed=7).structure
    c = run("molecule.from_smiles", smiles__text=PUBCHEM["DEC"][1], seed=8).structure
    assert a.positions == b.positions and a.n_sites == 18  # C5H10O3: 5 + 10 + 3
    assert a.positions != c.positions
    assert {(i, j) for i, j, _ in a.bonds} == {(i, j) for i, j, _ in c.bonds}


def _dilate(s, rmsd):
    """Every position scaled about the centroid by 1 + e with e = rmsd / Rg: after centering, the best rotation
    of a pure dilation is the identity, so the RMSD is e * Rg = ``rmsd`` (hand calculation)."""
    n = s.n_sites
    c = [sum(p[k] for p in s.positions) / n for k in range(3)]
    rg = math.sqrt(sum((p[k] - c[k]) ** 2 for p in s.positions for k in range(3)) / n)
    e = rmsd / rg
    pos = tuple(tuple(c[k] + (1 + e) * (p[k] - c[k]) for k in range(3)) for p in s.positions)
    return Structure(numbers=s.numbers, positions=pos, lattice=s.lattice)


def test_rebuild_within_embed_tol():
    _rdkit()
    from mace.builder import record
    from mace.builder.kinds.molecule import EMBED_TOL
    s = run("molecule.from_smiles", smiles__text=PUBCHEM["EC"][1], seed=11).structure
    assert record.rebuild(s.origin).verdict == "within_tolerance"
    assert record.rebuild(s.origin, compare_with=_dilate(s, EMBED_TOL / 2)).verdict == "within_tolerance"
    assert record.rebuild(s.origin, compare_with=_dilate(s, 2 * EMBED_TOL)).verdict == "different"


def test_r_mol_2_embedding_failure_names_the_seed(monkeypatch):
    _rdkit()
    from rdkit.Chem import rdDistGeom
    from mace.builder import molecule
    monkeypatch.setattr(rdDistGeom, "EmbedMolecule", lambda *a, **k: -1)
    assert refusal("molecule.from_smiles", smiles__text="CCO", seed=4242) == molecule.R_MOL_2.format(seed=4242)


def test_embed_keeps_the_graph():
    _rdkit()
    s = run("molecule.from_smiles", smiles__text=PUBCHEM["FEC"][1], seed=3).structure
    e = run("molecule.embed", source=s, seed=5).structure
    assert e.numbers == s.numbers and e.positions != s.positions
    assert {(i, j) for i, j, _ in e.bonds} == {(i, j) for i, j, _ in s.bonds}
    smi_s = run("molecule.depict", source=s, depict__format="smiles").report["text"]
    smi_e = run("molecule.depict", source=e, depict__format="smiles").report["text"]
    assert smi_s == smi_e                                  # embed.keep_stereo: the same enantiomer


# --- 5. from file --------------------------------------------------------------------------------------

def _ec_3d_molblock(seed=1):
    Chem = _rdkit()
    from rdkit.Chem import rdDistGeom
    m = Chem.AddHs(Chem.MolFromSmiles(PUBCHEM["EC"][1]))
    p = rdDistGeom.ETKDGv3()
    p.randomSeed = seed
    assert rdDistGeom.EmbedMolecule(m, p) == 0
    return Chem.MolToMolBlock(m)


def _molfile_xyz(text):
    """The atom block's coordinates, read by column (V2000: x, y, z in the first 30 characters)."""
    lines = text.splitlines()
    n = int(lines[3][:3])
    return [tuple(float(line[i:i + 10]) for i in (0, 10, 20)) for line in lines[4:4 + n]]


def test_from_file_keep_3d(tmp_path):
    path = tmp_path / "ec.mol"
    path.write_text(_ec_3d_molblock())
    s = run("molecule.from_file", file__input=str(path), file__coordinates="keep", file__forcefield="none").structure
    want = _molfile_xyz(path.read_text())
    assert s.n_sites == 10
    # the V2000 atom block prints four decimals, so the file's own values are the reference to 1e-4 Å
    assert max(abs(a - b) for p, q in zip(s.positions, want) for a, b in zip(p, q)) <= 1e-4


def test_from_file_auto_embeds_a_flat_molfile(tmp_path):
    Chem = _rdkit()
    from rdkit.Chem import rdDepictor
    m = Chem.MolFromSmiles(PUBCHEM["EC"][1])
    rdDepictor.Compute2DCoords(m)
    path = tmp_path / "ec2d.mol"
    path.write_text(Chem.MolToMolBlock(m))
    assert all(abs(z) <= 1e-4 for _, _, z in _molfile_xyz(path.read_text()))
    s = run("molecule.from_file", file__input=str(path)).structure
    assert s.n_sites == 10                                 # hydrogens added
    assert max(p[2] for p in s.positions) - min(p[2] for p in s.positions) > 0.1   # not flat


def test_from_file_sdf_records(tmp_path):
    Chem = _rdkit()
    from mace.builder import molecule
    path = tmp_path / "two.sdf"
    w = Chem.SDWriter(str(path))
    for key in ("EC", "DEC"):
        w.write(Chem.MolFromSmiles(PUBCHEM[key][1]))
    w.close()
    s = run("molecule.from_file", file__input=str(path), file__record=2).structure
    assert s.n_sites == 18 and counts(s) == formula_counts(PUBCHEM["DEC"][2])
    assert refusal("molecule.from_file", file__input=str(path), file__record=3) == \
        molecule.R_MOL_4.format(path="two.sdf", n=2, k=3)


# --- 6. clean-up tiers --------------------------------------------------------------------------------

def test_clean_runs_once_after_the_force_field(monkeypatch):
    _rdkit()
    from rdkit.Chem import rdForceFieldHelpers
    import mace.preopt.clean as clean_mod
    calls = []
    real_ff, real_clean = rdForceFieldHelpers.MMFFOptimizeMolecule, clean_mod.clean

    def ff(*a, **k):
        calls.append("mmff")
        return real_ff(*a, **k)

    def cl(*a, **k):
        calls.append("clean")
        return real_clean(*a, **k)
    monkeypatch.setattr(rdForceFieldHelpers, "MMFFOptimizeMolecule", ff)
    monkeypatch.setattr(clean_mod, "clean", cl)
    built = run("molecule.from_smiles", smiles__text=PUBCHEM["EC"][1], smiles__clean=True)
    assert calls == ["mmff", "clean"]
    assert "Clean" in built.summary


def test_no_force_field_no_clean_is_the_raw_embedding():
    Chem = _rdkit()
    from rdkit.Chem import rdDistGeom
    s = run("molecule.from_smiles", smiles__text=PUBCHEM["EC"][1], smiles__forcefield="none", seed=21).structure
    m = Chem.AddHs(Chem.MolFromSmiles(PUBCHEM["EC"][1]))
    p = rdDistGeom.ETKDGv3()
    p.randomSeed, p.numThreads, p.useRandomCoords = 21, 1, False
    assert rdDistGeom.EmbedMolecule(m, p) == 0
    want = m.GetConformer().GetPositions().tolist()
    assert max(abs(a - b) for p_, q in zip(s.positions, want) for a, b in zip(p_, q)) <= 1e-9


# --- 7. depiction ------------------------------------------------------------------------------------------

def test_depict_svg_size():
    _rdkit()
    s = run("molecule.from_smiles", smiles__text=PUBCHEM["EC"][1]).structure
    d = run("molecule.depict", source=s)
    assert d.structure is None and d.report["format"] == "svg"
    assert "<svg" in d.report["text"] and "width='300px'" in d.report["text"]
    big = run("molecule.depict", source=s, depict__size=500).report["text"]
    assert "width='500px'" in big and "height='500px'" in big


def test_depict_smiles_round_trip_and_molfile():
    Chem = _rdkit()
    s = run("molecule.from_smiles", smiles__text=PUBCHEM["DEC"][1]).structure
    smi = run("molecule.depict", source=s, depict__format="smiles").report["text"]
    assert canonical(smi) == canonical(PUBCHEM["DEC"][1])
    again = run("molecule.perceive", source=run("molecule.from_smiles", smiles__text=smi).structure).structure
    assert run("molecule.depict", source=again, depict__format="smiles").report["text"] == smi
    block = run("molecule.depict", source=s, depict__format="molfile").report["text"]
    assert Chem.MolToSmiles(Chem.MolFromMolBlock(block)) == Chem.MolToSmiles(Chem.MolFromSmiles(PUBCHEM["DEC"][1]))


def test_depict_writes_attachment_points_back():
    Chem = _rdkit()
    s = run("molecule.from_smiles", smiles__text="OC[*:1]").structure
    smi = run("molecule.depict", source=s, depict__format="smiles").report["text"]
    assert Chem.MolToSmiles(Chem.MolFromSmiles(smi)) == Chem.MolToSmiles(Chem.MolFromSmiles("OC[*:1]"))
    block = run("molecule.depict", source=s, depict__format="molfile").report["text"]
    back = Chem.MolFromMolBlock(block)
    assert [a.GetAtomMapNum() for a in back.GetAtoms() if a.GetAtomicNum() == 0] == [1]


# --- 8. decision 58: a non-default value of each param reaches the record --------------------------------

def _params_of(built):
    return (built.structure.origin if built.structure is not None else built.info["record"]).recipe_dict()["params"]


def test_non_default_values_are_recorded(tmp_path):
    _rdkit()
    got = _params_of(run("molecule.from_smiles", smiles__text="CCO", smiles__hydrogens=False,
                         smiles__forcefield="uff", smiles__clean=True))
    assert (got["smiles.text"], got["smiles.hydrogens"], got["smiles.forcefield"], got["smiles.clean"]) == (
        "CCO", False, "uff", True)
    path = tmp_path / "ec.mol"
    path.write_text(_ec_3d_molblock())
    got = _params_of(run("molecule.from_file", file__input=str(path), file__coordinates="embed",
                         file__hydrogens=False, file__forcefield="none", file__clean=True))
    assert (got["file.coordinates"], got["file.hydrogens"], got["file.forcefield"], got["file.clean"]) == (
        "embed", False, "none", True)
    assert got["file.input"]["path"] == str(path) and len(got["file.input"]["sha256"]) == 64
    s = run("molecule.from_smiles", smiles__text="CCO").structure
    got = _params_of(run("molecule.embed", source=s, embed__keep_stereo=False, embed__hydrogens=False,
                         embed__forcefield="uff", embed__clean=True))
    assert (got["embed.keep_stereo"], got["embed.hydrogens"], got["embed.forcefield"], got["embed.clean"]) == (
        False, False, "uff", True)
    got = _params_of(run("molecule.perceive", source=s, perceive__charge=0, perceive__orders=False))
    assert (got["perceive.charge"], got["perceive.orders"]) == (0, False)
    assert _params_of(run("molecule.perceive", source=s))["perceive.charge"] == 0   # the resolved None (BK31)
    got = _params_of(run("molecule.depict", source=s, depict__format="svg", depict__size=640))
    assert (got["depict.format"], got["depict.size"]) == ("svg", 640)
    assert _params_of(run("molecule.depict", source=s, depict__format="molfile"))["depict.format"] == "molfile"
