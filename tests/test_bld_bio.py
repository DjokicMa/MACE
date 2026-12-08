"""The biomolecule kinds (BUILDER §15.9, PB-G1): bio.repair (PDBFixer), bio.protonate (PDB2PQR with PROPKA), bio.trim,
the residue reader ``bio.read_residues`` (BK110), and the residue names reaching the run route on the three surfaces.

Sources of the expected values (VERIFY_RULES V2):
- the fixtures' own ``_atom_site`` rows, read here with a regular expression (never with the code under test): PDB
  entry 1P9I (tests/data/builder_fetch/rcsb/1P9I.cif, wwPDB, CC0 1.0) and the AlphaFold DB model of crambin
  AF-P01542-F1 v6 (tests/data/builder_fetch/afdb/, CC-BY-4.0, attribution in that folder's README); the PDB file
  tests/data/builder_bio/1P9I.pdb is written from the mmCIF by that folder's write_pdb.py (standard library only);
- hydrogen counts: the PDB Chemical Component Dictionary, ``_chem_comp.formula`` of each residue
  (https://files.rcsb.org/ligands/view/<ID>.cif, read 2026-11-14; CCD_H below) less the two hydrogens the CCD marks
  as leaving atoms of a linked residue (``pdbx_leaving_atom_flag Y``: H2 on N and HXT on OXT); a free N-terminal
  amine keeps H2 and gains H3 (charged); the protonation states at a pH from the side-chain pKa of glutamate, 4.25
  (Lehninger, Principles of Biochemistry, table 3-1: charged at pH 7, neutral at pH 4), lysine 10.5 (charged at
  both), the alpha-amino group 9.7 and the alpha-carboxyl 2.2 (both charged at pH 4 and 7);
- PROPKA's pKa values are not asserted as numbers: the property is that a lower pH adds the glutamates' hydrogens
  and makes the charge more positive. Neither fixture has a histidine (the regex finds none), so the
  solvent-exposed His case of the brief is not available; the call is checked to run at pH 4 and 7;
- trim counts by construction: the atoms (or whole residues) within the radius by this file's own distance loop,
  plus one cap per bond the shared bond rule (``mace.preopt.clean.bonded_pairs``, the viewer's and Clean's) cuts;
  cap lengths from ``ase.data.covalent_radii`` (Cordero et al. 2008), read live;
- refusal texts R-bio-1 to R-bio-4: contracts/BUILDER.md §15.9, typed here; WRONG_INPUT and MISSING_PACKAGE from
  ``mace.builder.deps`` (BK81); the replay tolerance HPLACE_TOL from the kinds module (BK107, design constant: the
  rebuild is checked at half and twice it).
The PDBFixer cases skip without pdbfixer and openmm, the PDB2PQR cases without pdb2pqr and propka (the bio venv runs
them); the declaration and reader cases need neither.
"""
import json
import math
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

DATA = REPO_ROOT / "tests" / "data"
CIF_1P9I = DATA / "builder_fetch" / "rcsb" / "1P9I.cif"
CIF_AF = DATA / "builder_fetch" / "afdb" / "AF-P01542-F1-model_v6.cif"
PDB_1P9I = DATA / "builder_bio" / "1P9I.pdb"
WRITER = DATA / "builder_bio" / "write_pdb.py"
KIND_IDS = ("bio.repair", "bio.protonate", "bio.trim")

#: contracts/BUILDER.md §15.9, verbatim
R_BIO = {
    1: "{kind} needs residue and atom names; fetch the structure from the PDB or AlphaFold DB, or give a PDB/mmCIF "
       "file as the input",
    2: "PDBFixer stopped: {first line}",
    3: "PDB2PQR could not assign residue {group}: {first line}",
    4: "Residue {group} is not in this structure",
}
#: hydrogens in each standard residue's CCD formula (files.rcsb.org/ligands/view/<ID>.cif, read 2026-11-14)
CCD_H = {"ALA": 7, "ARG": 15, "ASN": 8, "ASP": 7, "CYS": 7, "GLN": 10, "GLU": 9, "GLY": 5, "HIS": 10, "ILE": 13,
         "LEU": 13, "LYS": 15, "MET": 11, "PHE": 11, "PRO": 9, "SER": 7, "THR": 9, "TRP": 12, "TYR": 11, "VAL": 11}
#: the CCD's leaving hydrogens of a linked residue (H2, HXT)
LEAVING_H = 2
#: contracts/BUILDER.md §15.9's tables
KINDS_TABLE = {
    "bio.repair": ("Repair protein (PDBFixer)", ("pdbfixer", "openmm"), True, "tolerance", "mace.builder.bio:repair"),
    "bio.protonate": ("Protonate (PDB2PQR and PROPKA)", ("pdb2pqr", "propka"), True, "tolerance",
                      "mace.builder.bio:protonate"),
    "bio.trim": ("Trim to a cluster model", ("ase",), False, "exact", "mace.builder.bio:trim"),
}
KEYS = {
    "bio.repair": {"repair.missing_atoms": ("bool", True), "repair.missing_residues": ("bool", False),
                   "repair.nonstandard": ("bool", True), "repair.heterogens": ("choice", "keep"),
                   "repair.hydrogens": ("bool", True), "repair.ph": ("float", 7.0)},
    "bio.protonate": {"protonate.ph": ("float", 7.0), "protonate.forcefield": ("choice", "PARSE")},
    "bio.trim": {"trim.center": ("choice", "residue"), "trim.residue": ("dynamic_choice", None),
                 "trim.atoms": ("atoms", None), "trim.radius": ("float", 6.0), "trim.whole_residues": ("bool", True),
                 "trim.cap": ("choice", "H")},
}
MENU = {"bio.repair": "Repair Protein (PDBFixer)…", "bio.protonate": "Protonate (PDB2PQR and PROPKA)…",
        "bio.trim": "Trim to a Cluster Model…"}


# --- the fixtures' own rows ---------------------------------------------------------------------------------------

def site_rows(path):
    """The ``_atom_site`` loop of an mmCIF file as dicts (the fixtures' rows hold no quoted values)."""
    text = Path(path).read_text()
    m = re.search(r"loop_\s*\n((?:_atom_site\.\S+\s*\n)+)((?:(?:ATOM|HETATM)[^\n]*\n)+)", text)
    tags = [t.split(".", 1)[1] for t in m.group(1).split()]
    return [dict(zip(tags, line.split())) for line in m.group(2).splitlines()]


def expected_atoms(path, waters=False):
    """(group, name, xyz, element) of model 1: the first alternate location of each atom, waters only if asked."""
    out, seen = [], set()
    for r in site_rows(path):
        if r["pdbx_PDB_model_num"] != "1" or (r["label_comp_id"] == "HOH" and not waters):
            continue
        ins = "" if r["pdbx_PDB_ins_code"] in ("?", ".") else r["pdbx_PDB_ins_code"]
        group = f"{r['auth_asym_id']}:{r['label_comp_id']}:{r['auth_seq_id']}{ins}"
        if (group, r["label_atom_id"]) in seen:
            continue
        seen.add((group, r["label_atom_id"]))
        out.append((group, r["label_atom_id"], tuple(float(r[f"Cartn_{c}"]) for c in "xyz"), r["type_symbol"]))
    return out


def residues(path):
    return list(dict.fromkeys(g for g, *_ in expected_atoms(path)))


@pytest.fixture(scope="module")
def p1(tmp_path_factory):
    from mace.builder import bio
    return bio.read_residues(PDB_1P9I)


@pytest.fixture(scope="module")
def crambin():
    from mace.builder import bio
    return bio.read_residues(CIF_AF)


def reg():
    import mace.builder as B
    return B.default_registry()


def run(kind_id, source, **values):
    return reg().run(reg().get(kind_id), source=source, values={k.replace("__", "."): v for k, v in values.items()})


def refusals(exc_info):
    return [r.reason for r in exc_info.value.refusals]


def _needs(*mods):
    for m in mods:
        pytest.importorskip(m, reason=f"{m} is not installed (the bio venv runs this case)")


def _env(tmp_path):
    return mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_CONFIG_DIR=str(tmp_path / "cfg"),
                    XDG_DATA_HOME=str(tmp_path / "xdgd"))


def mace(tmp_path, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *[str(a) for a in args]], cwd=str(tmp_path),
                          env=_env(tmp_path), text=True, capture_output=True, timeout=600, stdin=subprocess.DEVNULL)


# --- 1. declarations (no packages) ----------------------------------------------------------------------------------

def test_the_kinds_are_declared_as_the_contract_says():
    from mace.builder.kinds import bio as K
    by_id = {k.id: k for k in K.KINDS}
    assert tuple(by_id) == KIND_IDS
    for kid, (title, comps, pool, replay, fn) in KINDS_TABLE.items():
        k = by_id[kid]
        assert (k.title, k.components, k.pool, k.replay, k.fn, k.group) == (title, comps, pool, replay, fn, "bio")
        # produces 0D; accepts 0D, and 3D only so a PDB file whose CRYST1 makes it 3D in the GUI is offered (the kind
        # reads it as 0D and refuses any other 3D structure: test_a_crystal_is_refused_with_the_wrong_input_text)
        assert (k.produces, k.accepts) == ((0,), (0, 3))
        assert k.replay_tol == (K.HPLACE_TOL if replay == "tolerance" else None)
        assert k.placement.category == "Build: Biomolecules" and k.placement.when == "structure"
        assert k.placement.menu_title == MENU[kid]
        assert {s.key: (s.type, s.default) for s in k.params} == KEYS[kid]
    assert [by_id[k].placement.order for k in KIND_IDS] == [10, 20, 30]
    assert by_id["bio.trim"].estimate == "mace.builder.bio:trim_estimate"
    assert by_id["bio.repair"].estimate is None and by_id["bio.protonate"].estimate is None
    assert K.HPLACE_TOL == 0.1
    # PDB2PQR's and PROPKA's citation requests (pdb2pqr.main.CITATIONS; PROPKA's package description), shown with
    # every protonation
    assert [c[:25] for c in by_id["bio.protonate"].citations] == [
        "Jurrus E, et al.  Improve", "Dolinsky TJ, et al.  PDB2", "Sondergaard, Chresten R.,",
        "Olsson, Mats HM, Chresten"]
    assert by_id["bio.repair"].citations == by_id["bio.trim"].citations == ()
    specs = {s.key: s for k in K.KINDS for s in k.params}
    assert specs["repair.heterogens"].choices == ("keep", "keep_water", "remove")
    assert specs["trim.cap"].choices == ("H", "none")
    assert specs["trim.center"].choices == ("residue", "atoms")
    # PDB2PQR 3.8.0's --ff choices, its default PARSE first (pdb2pqr --help, read in the bio venv 2026-11-14)
    assert specs["protonate.forcefield"].choices == ("PARSE", "AMBER", "CHARMM", "TYL06", "PEOEPB", "SWANSON")
    for key in ("repair.ph", "protonate.ph"):
        assert (specs[key].constraints.min, specs[key].constraints.max) == (0.0, 14.0)
    assert (specs["trim.radius"].constraints.min, specs["trim.radius"].constraints.max, specs["trim.radius"].units) \
        == (1.0, 30.0, "Å")


def test_the_refusal_texts_are_the_contracts():
    from mace.builder import bio
    assert (bio.R_BIO_1, bio.R_BIO_2, bio.R_BIO_3, bio.R_BIO_4) == (R_BIO[1], R_BIO[2], R_BIO[3], R_BIO[4])


def test_the_kinds_module_imports_alone():
    code = ("import importlib, sys; k = importlib.import_module('mace.builder.kinds.bio'); heavy = [m for m in "
            "('pdbfixer', 'openmm', 'pdb2pqr', 'propka', 'ase', 'mace.builder.bio') if m in sys.modules]; "
            "print(len(k.KINDS), heavy)")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["3", "[]"]


def test_without_pdbfixer_repair_is_grayed_with_the_missing_package_text(monkeypatch):
    from mace.builder import deps
    real = deps._probe
    monkeypatch.setattr(deps, "_probe", lambda p: False if p.name in ("pdbfixer", "pdb2pqr") else real(p))
    deps.reset()
    try:
        entries = {k["id"]: k for k in reg().manifest()["kinds"]}
        for kid, comp in (("bio.repair", "pdbfixer"), ("bio.protonate", "pdb2pqr")):
            title = KINDS_TABLE[kid][0]
            assert entries[kid]["available"] is False
            assert entries[kid]["refusals"][0]["reason"] == deps.MISSING_PACKAGE.format(
                kind=title, package=comp, hint=f"pip install {comp}")
    finally:
        deps.reset()


def test_mace_build_list_exits_0_and_lists_the_three(tmp_path):
    r = mace(tmp_path, "build", "list", "--all")
    assert r.returncode == 0, r.stderr
    for kid in KIND_IDS:
        assert kid in r.stdout


# --- 2. read_residues ----------------------------------------------------------------------------------------------

def test_the_pdb_fixture_is_the_writers_output(tmp_path):
    out = tmp_path / "1P9I.pdb"
    r = subprocess.run([sys.executable, str(WRITER), str(out)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert out.read_bytes() == PDB_1P9I.read_bytes()


def test_read_residues_reads_the_mmcif_and_the_pdb_alike():
    from mace.builder import bio, fetch
    want = expected_atoms(CIF_1P9I)
    assert len(want) == 214 and len(residues(CIF_1P9I)) == 29        # 225 protein rows, 11 B locations, no HOH
    cif, pdb = bio.read_residues(CIF_1P9I), bio.read_residues(PDB_1P9I)
    for s in (cif, pdb):
        assert s.periodicity == 0
        assert list(s.groups) == [g for g, *_ in want]
        assert list(s.labels) == [n for _, n, *_ in want]
        assert max(abs(a - b) for p, (_, _, q, _) in zip(s.positions, want) for a, b in zip(p, q)) <= 1e-3
    assert cif.groups == fetch.read_atom_site(CIF_1P9I.read_text()).groups == pdb.groups
    assert bio.read_residues(PDB_1P9I, waters=True).n_sites == len(expected_atoms(CIF_1P9I, waters=True)) == 214 + 32
    af = bio.read_residues(CIF_AF)
    assert af.n_sites == len(expected_atoms(CIF_AF)) and len(set(af.groups)) == 46


def test_a_pdb_file_with_cryst1_is_3d_to_ase_and_0d_as_a_bio_source():
    pytest.importorskip("ase", reason="ASE reads the PDB file the GUI opens")
    from mace.builder import bio
    from mace.gui import structures
    assert PDB_1P9I.read_text().splitlines()[1].startswith("CRYST1   18.098  117.287   22.209")
    assert list(structures.read_structure(PDB_1P9I, -1)["pbc"]) == [True, True, True]
    k = reg().get("bio.trim")
    assert bio.source_for(k, PDB_1P9I).periodicity == 0
    assert bio.source_for(reg().get("nano.wire"), PDB_1P9I) is None          # not a bio kind
    assert bio.source_for(k, REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif") is None   # no _atom_site


def test_the_groups_choices_list_waters_last_and_the_kind_refuses_an_unknown_residue():
    from mace.builder import bio
    from mace.core.refusal import RefusedError
    from mace.core.selection import OfferContext
    s = bio.read_residues(PDB_1P9I, waters=True)
    ch = bio.residue_choices({}, OfferContext(structure=s))
    values = [c.value for c in ch]
    assert values[:29] == residues(CIF_1P9I) and all(":HOH:" in v for v in values[29:]) and len(values) == 29 + 32
    with pytest.raises(RefusedError) as e:
        bio.trim(s, {"trim.residue": "B:ALA:99"})
    assert refusals(e) == [R_BIO[4].format(group="B:ALA:99")]


# --- 3. bio.repair -------------------------------------------------------------------------------------------------

def _h(s):
    return sum(1 for z in s.numbers if z == 1)


def _expected_h(path, ph):
    names = [g.split(":")[1] for g in residues(path)]
    n = sum(CCD_H[r] - LEAVING_H for r in names) + 2           # the N-terminal amine keeps H2 and gains H3
    if ph >= 7:
        n -= names.count("GLU")                                # glutamate charged at pH 7, neutral at pH 4
    return n


def test_repair_keeps_the_heavy_atoms_and_adds_the_ccd_hydrogens(p1):
    _needs("pdbfixer", "openmm")
    for ph in (7.0, 4.0):
        out = run("bio.repair", p1, repair__ph=ph).structure
        heavy = [(g, n, p) for g, n, p, z in zip(out.groups, out.labels, out.positions, out.numbers) if z != 1]
        src = list(zip(p1.groups, p1.labels, p1.positions))
        kept = [h for h in heavy if (h[0], h[1]) in {(g, n) for g, n, _ in src}]
        assert kept == src                                     # same atoms, same order, same coordinates
        added = [(g, n) for g, n, _ in heavy if (g, n) not in {(a, b) for a, b, _ in src}]
        # the deposited file lacks LYS 16's CE, NZ and GLN 17's CG, CD, OE1, NE2 (the regex: no such rows) and OXT
        assert added == [("A:LYS:16", "CE"), ("A:LYS:16", "NZ"), ("A:GLN:17", "CG"), ("A:GLN:17", "CD"),
                         ("A:GLN:17", "OE1"), ("A:GLN:17", "NE2"), ("A:GLU:31", "OXT")]
        missing = {("16", "CE"), ("16", "NZ"), ("17", "CG"), ("17", "CD"), ("17", "OE1"), ("17", "NE2")}
        assert not [r for r in site_rows(CIF_1P9I) if (r["auth_seq_id"], r["label_atom_id"]) in missing]
        assert _h(out) == _expected_h(CIF_1P9I, ph), ph
        assert set(out.groups) == set(p1.groups)
    # the charge at pH 7: four lysines +4, five glutamates -5, the termini +1 and -1
    assert run("bio.repair", p1).structure.charge == -1


def test_repair_heterogens_keep_water_and_remove():
    _needs("pdbfixer", "openmm")
    from mace.builder import bio
    wet = bio.read_residues(PDB_1P9I, waters=True)
    het = {r["auth_seq_id"] for r in site_rows(CIF_1P9I) if r["group_PDB"] == "HETATM"}
    assert len(het) == 32                                       # every HETATM group of 1P9I is a water
    keep = run("bio.repair", wet, repair__hydrogens=False).structure
    water = run("bio.repair", wet, repair__heterogens="keep_water", repair__hydrogens=False).structure
    gone = run("bio.repair", wet, repair__heterogens="remove", repair__hydrogens=False).structure
    hoh = lambda s: {g for g in s.groups if ":HOH:" in g}        # noqa: E731
    assert len(hoh(keep)) == len(hoh(water)) == 32 and not hoh(gone)


def test_repair_records_pdbfixer_and_openmm():
    _needs("pdbfixer", "openmm")
    import importlib.metadata as md
    from mace.builder import bio
    rec = run("bio.repair", bio.read_residues(CIF_AF)).structure.origin.recipe_dict()
    assert rec["components"]["pdbfixer"] == md.version("pdbfixer")
    assert rec["components"]["openmm"] == md.version("openmm")


# --- 4. bio.protonate ----------------------------------------------------------------------------------------------

def test_protonate_at_ph_7_and_4_keeps_every_heavy_atoms_names(p1):
    _needs("pdb2pqr", "propka")
    import importlib.metadata as md
    seen = {}
    for ph in (7.0, 4.0, 2.0):
        built = run("bio.protonate", p1, protonate__ph=ph)
        out = built.structure
        names = set(zip(out.groups, out.labels))
        assert all((g, n) in names for g, n, z in zip(p1.groups, p1.labels, p1.numbers) if z != 1), ph
        assert set(out.groups) == set(p1.groups)
        rec = out.origin.recipe_dict()
        assert rec["components"]["pdb2pqr"] == md.version("pdb2pqr")
        assert rec["components"]["propka"] == md.version("propka")
        seen[ph] = (_h(out), out.charge)
    assert not [g for g in residues(CIF_1P9I) if ":HIS:" in g] and not [g for g in residues(CIF_AF) if ":HIS:" in g]
    # a lower pH protonates the glutamates (PROPKA's pKa values are near 4.5): more hydrogens, a more positive charge
    assert seen[2.0][0] > seen[7.0][0] and seen[2.0][1] > seen[7.0][1]
    assert seen[7.0][1] == -1                                    # Lys +4, Glu -5, termini +1 and -1


def test_protonate_each_force_field_runs_and_prints_nothing(capfd):
    _needs("pdb2pqr", "propka")
    from mace.builder import bio
    from mace.builder.kinds.bio import FORCEFIELDS
    s = bio.read_residues(CIF_AF)
    capfd.readouterr()
    for ff in FORCEFIELDS:
        out = run("bio.protonate", s, protonate__forcefield=ff).structure
        assert out.n_sites > s.n_sites and out.charge == 0, ff    # crambin: Arg 10, 17 +2, Glu 23, Asp 43 -2, termini
    printed = capfd.readouterr()
    assert printed.out == printed.err == ""                       # PDB2PQR's and PROPKA's log lines are held


def test_protonate_refuses_a_residue_pdb2pqr_leaves_out(p1):
    _needs("pdb2pqr", "propka")
    import dataclasses
    from mace.core.refusal import RefusedError
    groups = tuple(g.replace("A:GLN:3", "A:XYZ:3") for g in p1.groups)
    with pytest.raises(RefusedError) as e:
        run("bio.protonate", dataclasses.replace(p1, groups=groups))
    assert refusals(e)[0].startswith("PDB2PQR could not assign residue A:XYZ:3: ")


def test_both_tools_keep_long_chain_names_and_waters():
    """The PDB format the tools read holds one chain character: an mmCIF chain "AB" comes back as "AB"; the waters a
    source keeps come back as waters."""
    _needs("pdbfixer", "openmm", "pdb2pqr", "propka")
    import dataclasses
    from mace.builder import bio
    wet = bio.read_residues(PDB_1P9I, waters=True)
    long = dataclasses.replace(wet, groups=tuple("AB" + g[1:] for g in wet.groups))
    for kid in ("bio.repair", "bio.protonate"):
        out = run(kid, long).structure
        assert set(out.groups) == set(long.groups), kid
        assert len({g for g in out.groups if ":HOH:" in g}) == 32, kid


# --- 5. bio.trim ---------------------------------------------------------------------------------------------------

def _trim_expect(path, center, radius, whole):
    rows = expected_atoms(path)
    c = [p for g, _, p, _ in rows if g == center]
    near = [i for i, (_, _, p, _) in enumerate(rows) if min(math.dist(p, q) for q in c) <= radius]
    if whole:
        keep_groups = {rows[i][0] for i in near}
        return [i for i, r in enumerate(rows) if r[0] in keep_groups]
    return near


def test_trim_around_a_residue_of_crambin(crambin):
    pytest.importorskip("ase", reason="the bond rule needs ASE")
    from ase.data import covalent_radii
    from mace.builder import bio
    from mace.builder.base import GUI_BOX_VACUUM_A
    from mace.preopt.clean import bonded_pairs
    bonds = [(i, j) for i, j, _ in bonded_pairs(crambin.to_ase(vacuum=GUI_BOX_VACUUM_A))]
    for whole in (True, False):
        keep = _trim_expect(CIF_AF, "A:TYR:29", 6.0, whole)
        kept = set(keep)
        cut = sorted((i, j) if i in kept else (j, i) for i, j in bonds if (i in kept) != (j in kept))
        built = run("bio.trim", crambin, trim__residue="A:TYR:29", trim__whole_residues=whole)
        s = built.structure
        assert s.n_sites == len(keep) + len(cut) and 1 < len(cut)
        assert built.summary.endswith(f"; {len(cut)} hydrogen caps")
        assert list(s.groups[:len(keep)]) == [crambin.groups[i] for i in keep]
        caps = list(range(len(keep), s.n_sites))
        assert all(s.numbers[k] == 1 and s.labels[k] == bio.CAP_LABEL for k in caps)
        for k, (a, b) in zip(caps, cut):                         # every cut bond capped, along the bond
            pa, pb, h = crambin.positions[a], crambin.positions[b], s.positions[k]
            assert math.dist(pa, h) == pytest.approx(covalent_radii[crambin.numbers[a]] + covalent_radii[1], abs=1e-9)
            u = [(y - x) / math.dist(pa, pb) for x, y in zip(pa, pb)]
            v = [(y - x) / math.dist(pa, h) for x, y in zip(pa, h)]
            assert sum(x * y for x, y in zip(u, v)) > 0.999999
            assert s.groups[k] == crambin.groups[a]
        est = bio.trim_estimate(crambin, {"trim.residue": "A:TYR:29", "trim.whole_residues": whole})
        assert est.n_atoms == s.n_sites
    no_cap = run("bio.trim", crambin, trim__residue="A:TYR:29", trim__cap="none").structure
    assert no_cap.n_sites == len(_trim_expect(CIF_AF, "A:TYR:29", 6.0, True))


def test_trim_around_atoms(crambin):
    pytest.importorskip("ase", reason="the bond rule needs ASE")
    i = crambin.labels.index("SG")                               # the first cysteine sulfur
    rows = expected_atoms(CIF_AF)
    near = [k for k, (_, _, p, _) in enumerate(rows) if math.dist(p, rows[i][2]) <= 4.0]
    s = run("bio.trim", crambin, trim__center="atoms", trim__atoms=[i], trim__radius=4.0, trim__whole_residues=False,
            trim__cap="none").structure
    assert s.n_sites == len(near)


# --- 6. refusals and the run route on the three surfaces --------------------------------------------------------

def _no_names():
    from mace.core.structure import Structure
    return Structure.from_cell([8, 1, 1], [(0, 0, 0), (0.96, 0, 0), (-0.24, 0.93, 0)], None, pbc=(False,) * 3)


def test_a_structure_without_names_is_refused_r_bio_1():
    from mace.core.refusal import RefusedError
    for kid in KIND_IDS:
        with pytest.raises(RefusedError) as e:
            run(kid, _no_names())
        assert R_BIO[1].format(kind=KINDS_TABLE[kid][0]) in refusals(e), kid


def test_a_crystal_is_refused_with_the_wrong_input_text():
    from mace.builder import deps
    from mace.core.refusal import RefusedError
    from mace.core.structure import Structure
    crystal = Structure.from_cell([6], [(0, 0, 0)], [(3, 0, 0), (0, 3, 0), (0, 0, 3)], pbc=(True,) * 3,
                                  labels=("CA",), groups=("A:ALA:1",))
    for kid in KIND_IDS:
        with pytest.raises(RefusedError) as e:
            run(kid, crystal)
        assert deps.WRONG_INPUT.format(kind=KINDS_TABLE[kid][0], accepted="0D", actual="3D") in refusals(e), kid


def test_cli_builds_trim_from_the_pdb_file_and_refuses_an_xyz(tmp_path):
    pytest.importorskip("ase", reason="the bond rule needs ASE")
    from mace.builder import bio
    (tmp_path / "w.xyz").write_text("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    r = mace(tmp_path, "build", "run", "bio.trim", "--input", PDB_1P9I, "--trim-residue", "A:LEU:8", "--out",
             "t.extxyz", "--no-input")
    assert r.returncode == 0, (r.stdout, r.stderr)
    want = run("bio.trim", bio.read_residues(PDB_1P9I), trim__residue="A:LEU:8").structure
    assert f"Wrote t.extxyz ({want.n_sites} atoms, 0D)" in r.stdout
    from mace.builder import record
    assert record.read_sidecar(tmp_path / "t.build.json").recipe_dict()["inputs"][0]["path"] == str(PDB_1P9I)
    r = mace(tmp_path, "build", "run", "bio.trim", "--input", "w.xyz", "--no-input")
    assert r.returncode == 2 and R_BIO[1].format(kind="Trim to a cluster model") in r.stderr, (r.stdout, r.stderr)


def test_mcp_runs_the_generated_trim_tool_on_the_pdb_file(tmp_path):
    pytest.importorskip("ase", reason="the bond rule needs ASE")
    import shutil
    from mace.builder import bio
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.server import Dispatcher
    shutil.copyfile(PDB_1P9I, tmp_path / "1P9I.pdb")
    (tmp_path / "w.xyz").write_text("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    d = Dispatcher(ServerConfig(root=tmp_path))
    out = d.call_tool("builder_run", {"kind": "bio.trim", "path": "1P9I.pdb", "settings": {"trim_residue": "A:LEU:8"},
                                      "output": "t.extxyz"})
    assert not out.get("isError"), out
    want = run("bio.trim", bio.read_residues(PDB_1P9I), trim__residue="A:LEU:8").structure
    assert json.loads(out["content"][0]["text"])["summary"] == run("bio.trim", bio.read_residues(PDB_1P9I),
                                                                   trim__residue="A:LEU:8").summary
    assert want.n_sites == len((tmp_path / "t.extxyz").read_text().splitlines()) - 2
    bad = d.call_tool("builder_run", {"kind": "bio.trim", "path": "w.xyz", "settings": {"trim_residue": "A:LEU:8"}})
    assert bad["isError"] and R_BIO[1].format(kind="Trim to a cluster model") in bad["content"][0]["text"], bad


class _St:
    """What builder_routes' run route reads of the server's state for a served file (an in-process stub)."""
    test_hooks = False

    def __init__(self, root):
        from mace.gui import cache as gui_cache
        self.root = Path(root).resolve()
        self.parse_cache = gui_cache.ParseCache()
        self.ledger = types.SimpleNamespace(enforce=lambda: None)

    def resolve(self, rel, must_exist=True):
        p = (self.root / str(rel)).resolve()
        if must_exist and not p.exists():
            raise FileNotFoundError(rel)
        return p

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()


class _Handler:
    headers = {}

    def __init__(self, root, route):
        self.state, self.path, self.answers = _St(root), f"/s/stub/api/{route}", []

    def _json(self, obj, status=200, timing=None):
        self.answers.append((status, obj))
        return obj


def test_the_gui_run_route_reads_a_served_pdb_with_its_names(tmp_path):
    pytest.importorskip("ase", reason="the GUI reads the served file with ASE")
    import shutil
    from mace.builder import bio
    from mace.gui import builder_routes
    shutil.copyfile(PDB_1P9I, tmp_path / "1P9I.pdb")
    (tmp_path / "w.xyz").write_text("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    want = run("bio.trim", bio.read_residues(PDB_1P9I), trim__residue="A:LEU:8").structure
    h = _Handler(tmp_path, "builder/run/bio.trim")
    body = {"source": {"path": "1P9I.pdb"}, "params": {"trim.residue": "A:LEU:8"}, "preview": True}
    out = builder_routes.handle(h, "POST", "builder/run/bio.trim", body)
    assert h.answers[-1][0] == 200, out
    assert out["n"] == want.n_sites and out["summary"] == run("bio.trim", bio.read_residues(PDB_1P9I),
                                                              trim__residue="A:LEU:8").summary
    form = builder_routes.handle(_Handler(tmp_path, "builder/form/bio.trim"), "POST", "builder/form/bio.trim",
                                 {"source": {"path": "1P9I.pdb"}, "values": {}})
    field = next(f for f in form["fields"] if f["key"] == "trim.residue")
    assert [c["value"] for c in field["choices"]] == residues(CIF_1P9I)
    h = _Handler(tmp_path, "builder/run/bio.trim")
    builder_routes.handle(h, "POST", "builder/run/bio.trim", {"source": {"path": "w.xyz"}, "params": {},
                                                              "preview": True})
    status, body = h.answers[-1]
    assert status == 400 and R_BIO[1].format(kind="Trim to a cluster model") in [r["reason"] for r in body["refusals"]]


def test_the_build_menu_offers_the_bio_kinds_on_an_opened_pdb_file():
    """The menu grays a kind by the open document's periodicity (lazy/builder_manifest.js acceptsRule); ASE opens 1P9I
    as 3D (its CRYST1), so the manifest's accepts must hold 3 for the item to be enabled there."""
    pytest.importorskip("ase", reason="the GUI reads the PDB file with ASE")
    from mace.gui import structures
    pbc = structures.read_structure(PDB_1P9I, -1)["pbc"]
    entries = {k["id"]: k for k in reg().manifest()["kinds"]}
    for kid in KIND_IDS:
        assert sum(bool(x) for x in pbc) in entries[kid]["accepts"], kid


# --- 7. replay -----------------------------------------------------------------------------------------------------

def _dilate(s, rmsd):
    """Every position scaled about the centroid by 1 + e with e = rmsd / Rg: after centering, the best rotation of a
    pure dilation is the identity, so the RMSD is e * Rg = ``rmsd`` (hand calculation; test_bld_fragments' helper)."""
    import dataclasses
    n = s.n_sites
    c = [sum(p[k] for p in s.positions) / n for k in range(3)]
    rg = math.sqrt(sum((p[k] - c[k]) ** 2 for p in s.positions for k in range(3)) / n)
    e = rmsd / rg
    return dataclasses.replace(s, origin=None,
                               positions=tuple(tuple(c[k] + (1 + e) * (p[k] - c[k]) for k in range(3))
                                               for p in s.positions))


def test_rebuild_repair_and_protonate_within_tolerance_and_trim_exactly(p1, crambin):
    from mace.builder import record
    from mace.builder.kinds.bio import HPLACE_TOL
    cases = []
    if all(_has(m) for m in ("pdbfixer", "openmm")):
        cases.append(("bio.repair", p1))
    if all(_has(m) for m in ("pdb2pqr", "propka")):
        cases.append(("bio.protonate", p1))
    for kid, src in cases:
        built = run(kid, src).structure
        assert record.rebuild(built.origin, source=src).verdict == "within_tolerance", kid
        assert record.rebuild(built.origin, source=src,
                              compare_with=_dilate(built, HPLACE_TOL / 2)).verdict == "within_tolerance", kid
        assert record.rebuild(built.origin, source=src,
                              compare_with=_dilate(built, 2 * HPLACE_TOL)).verdict == "different", kid
    if _has("ase"):
        t = run("bio.trim", crambin, trim__residue="A:TYR:29").structure
        again = record.rebuild(t.origin, source=crambin)
        assert again.verdict == "same" and again.structure.positions == t.positions
    if not cases:
        pytest.skip("pdbfixer and pdb2pqr are not installed (the bio venv runs the tolerance cases)")


def _has(mod):
    import importlib.util
    return importlib.util.find_spec(mod) is not None
