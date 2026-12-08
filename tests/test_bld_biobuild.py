"""The biomolecule kinds that build from a sequence (BUILDER §15.9, PB-G2): bio.peptide (PeptideBuilder), bio.nucleic
(MACE's A-DNA, B-DNA and A-RNA fiber models in mace/builder/data/fiber/) and bio.nucleic_3dna (the 3DNA fiber
program), their declarations, refusals, geometry, replay and the chain into the other bio kinds.

Sources of the expected values (VERIFY_RULES V2):
- heavy-atom counts: the PDB Chemical Component Dictionary, ``_chem_comp_atom`` rows of each residue that are not
  hydrogen (https://files.rcsb.org/ligands/view/<ID>.cif, read 2026-11-16; CCD_HEAVY below), less the leaving atom
  (``pdbx_leaving_atom_flag Y``: OXT of an amino acid, OP3 of a nucleotide) of every residue but the peptide's last
  (its C-terminal OXT stays);
- backbone torsions: this file's own dihedral of four positions (``dihedral`` below, the IUPAC sign convention:
  positive clockwise looking from the second atom to the third), never PeptideBuilder's or Biopython's; the requested
  (phi, psi) are typed here (CONFORMATIONS below) and must equal the kind's table: extended (-120, 140), PeptideBuilder's
  default (Tien et al., PeerJ 1, e80 (2013), "Basic construction of peptides"); the right-handed alpha helix (-57, -47)
  and the antiparallel-chain pleated sheet (-139, +135), Table II of the IUPAC-IUB CBN conformation rules
  (iupac.qmul.ac.uk/misc/ppep3.html, section 3.2.1, read 2026-11-16); "custom" the test's own numbers;
- refusal texts R-bio-5 to R-bio-7: contracts/BUILDER.md §15.9, typed here; MISSING_PACKAGE and MISSING_PROGRAM from
  ``mace.builder.deps`` (BK81).
The PeptideBuilder cases skip without PeptideBuilder and Biopython (the bio venv runs them).
"""
import math
import os
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

#: contracts/BUILDER.md §15.9, verbatim
R_BIO = {
    1: "{kind} needs residue and atom names; fetch the structure from the PDB or AlphaFold DB, or give a PDB/mmCIF "
       "file as the input",
    5: "{letter} at position {i} is not a standard residue code",
    6: "{form} needs {alphabet}; the sequence has {letter} at position {i}",
    7: "3DNA fiber stopped: {last output line}",
}
#: contracts/BUILDER.md §15.9's tables (title, components, pool, replay, fn)
KINDS_TABLE = {
    "bio.peptide": ("Peptide from sequence", ("peptidebuilder", "biopython"), True, "exact",
                    "mace.builder.nucleic:peptide"),
    "bio.nucleic": ("DNA or RNA helix", (), False, "exact", "mace.builder.nucleic:helix"),
    "bio.nucleic_3dna": ("DNA or RNA helix (3DNA fiber)", ("3dna",), True, "exact", "mace.builder.nucleic:fiber_3dna"),
}
KEYS = {
    "bio.peptide": {"peptide.sequence": ("str", None), "peptide.conformation": ("choice", "extended"),
                    "peptide.phi": ("float", -120.0), "peptide.psi": ("float", 140.0)},
    "bio.nucleic": {"nucleic.sequence": ("str", None), "nucleic.form": ("choice", "B-DNA"),
                    "nucleic.double": ("bool", True)},
    "bio.nucleic_3dna": {"fiber.sequence": ("str", None), "fiber.model": ("int", 4), "fiber.single": ("bool", False)},
}
#: BUILDER_UX_AUDIT B10 (Title Case, ending in "…"), the brief's §1.1
MENU = {"bio.peptide": "Peptide from a Sequence…", "bio.nucleic": "DNA or RNA Helix…",
        "bio.nucleic_3dna": "DNA or RNA Helix (3DNA fiber)…"}
ORDER = {"bio.peptide": 40, "bio.nucleic": 50, "bio.nucleic_3dna": 60}
#: the heavy atoms of each residue in the CCD (files.rcsb.org/ligands/view/<ID>.cif, read 2026-11-16), OXT or OP3
#: included; every residue has exactly one heavy leaving atom (OXT, OP3)
CCD_HEAVY = {"ALA": 6, "ARG": 12, "ASN": 9, "ASP": 9, "CYS": 7, "GLN": 10, "GLU": 10, "GLY": 5, "HIS": 11, "ILE": 9,
             "LEU": 9, "LYS": 10, "MET": 9, "PHE": 12, "PRO": 8, "SER": 7, "THR": 8, "TRP": 15, "TYR": 13, "VAL": 8,
             "DA": 22, "DC": 20, "DG": 23, "DT": 21, "A": 23, "C": 21, "G": 24, "U": 21}
CONFORMATIONS = {"extended": (-120.0, 140.0), "alpha_helix": (-57.0, -47.0), "beta_sheet": (-139.0, 135.0)}
ONE = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS",
       "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
       "Y": "TYR", "V": "VAL"}


def reg():
    import mace.builder as B
    return B.default_registry()


def run(kind_id, source=None, **values):
    return reg().run(reg().get(kind_id), source=source, values={k.replace("__", "."): v for k, v in values.items()})


def refusals(exc_info):
    return [r.reason for r in exc_info.value.refusals]


def _needs_peptidebuilder():
    for m in ("PeptideBuilder", "Bio"):
        pytest.importorskip(m, reason=f"{m} is not installed (the bio venv runs this case)")


def _env(tmp_path, **extra):
    return mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_CONFIG_DIR=str(tmp_path / "cfg"),
                    XDG_DATA_HOME=str(tmp_path / "xdgd"), **extra)


def mace(tmp_path, *args, **env):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *[str(a) for a in args]], cwd=str(tmp_path),
                          env=_env(tmp_path, **env), text=True, capture_output=True, timeout=600,
                          stdin=subprocess.DEVNULL)


def dihedral(a, b, c, d):
    """The torsion a-b-c-d in degrees (IUPAC: looking along b->c, positive when a turns clockwise onto d)."""
    def sub(u, v):
        return [u[k] - v[k] for k in range(3)]

    def cross(u, v):
        return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]

    def dot(u, v):
        return sum(u[k] * v[k] for k in range(3))
    b0, b1, b2 = sub(a, b), sub(c, b), sub(d, c)
    n = math.sqrt(dot(b1, b1))
    b1u = [x / n for x in b1]
    v = sub(b0, [dot(b0, b1u) * x for x in b1u])
    w = sub(b2, [dot(b2, b1u) * x for x in b1u])
    return math.degrees(math.atan2(dot(cross(b1u, v), w), dot(v, w)))


def _angle_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _atom(s, group, label):
    return next(p for p, g, lab in zip(s.positions, s.groups, s.labels) if g == group and lab == label)


# --- 1. declarations ------------------------------------------------------------------------------------------------

def test_the_kinds_are_declared_as_the_contract_says():
    for kid, (title, comps, pool, replay, fn) in KINDS_TABLE.items():
        k = reg().get(kid)
        assert (k.title, k.components, k.pool, k.replay, k.fn) == (title, comps, pool, replay, fn), kid
        assert k.group == "bio" and k.accepts == () and k.produces == (0,), kid
        assert k.placement.category == "Build: Biomolecules" and k.placement.when == "always", kid
        assert k.placement.menu_title == MENU[kid] and k.placement.order == ORDER[kid], kid
        specs = {s.key: s for s in k.params}
        assert {key: (s.type, s.default) for key, s in specs.items()} == KEYS[kid], kid
    assert reg().get("bio.nucleic").estimate == "mace.builder.nucleic:helix_estimate"
    k = reg().get("bio.peptide")
    specs = {s.key: s for s in k.params}
    assert specs["peptide.sequence"].required and specs["peptide.sequence"].constraints.max_length == 500
    assert specs["peptide.conformation"].choices == ("extended", "alpha_helix", "beta_sheet", "custom")
    for key in ("peptide.phi", "peptide.psi"):
        c = specs[key].constraints
        assert (c.min, c.max, specs[key].units) == (-180.0, 180.0, "°"), key
    specs = {s.key: s for s in reg().get("bio.nucleic").params}
    assert specs["nucleic.form"].choices == ("B-DNA", "A-DNA", "A-RNA")
    assert specs["nucleic.sequence"].required and specs["nucleic.sequence"].constraints.max_length == 200


def test_the_refusal_texts_are_the_contracts():
    from mace.builder import nucleic
    assert (nucleic.R_BIO_5, nucleic.R_BIO_6, nucleic.R_BIO_7) == (R_BIO[5], R_BIO[6], R_BIO[7])


def test_the_kinds_module_imports_alone():
    code = ("import importlib, sys; m = importlib.import_module('mace.builder.kinds.biobuild'); "
            "bad = [n for n in ('PeptideBuilder', 'Bio', 'ase', 'mace.builder.nucleic') if n in sys.modules]; "
            "print(len(m.KINDS), bad)")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.split() == ["3", "[]"], (r.stdout, r.stderr)


def test_without_peptidebuilder_the_peptide_is_grayed_with_the_missing_package_text(monkeypatch):
    import importlib.util
    from mace.builder import deps
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "PeptideBuilder" else
                        real(name, *a))
    deps.reset()
    try:
        entry = next(k for k in reg().manifest()["kinds"] if k["id"] == "bio.peptide")
        hint = deps.COMPONENTS["peptidebuilder"].hint
        assert not entry["available"]
        assert entry["refusals"][0]["reason"] == deps.MISSING_PACKAGE.format(kind="Peptide from sequence",
                                                                              package="PeptideBuilder", hint=hint)
    finally:
        monkeypatch.undo()
        deps.reset()


def test_without_fiber_the_3dna_kind_is_grayed_with_the_missing_program_text(tmp_path, monkeypatch):
    from mace.builder import deps
    monkeypatch.setenv("PATH", str(tmp_path))                    # an empty folder: no fiber on PATH
    deps.reset()
    try:
        refs = reg().availability(reg().get("bio.nucleic_3dna"))
        hint = deps.COMPONENTS["3dna"].hint
        assert [r.reason for r in refs] == [deps.MISSING_PROGRAM.format(kind="DNA or RNA helix (3DNA fiber)",
                                                                        program="fiber", hint=hint)]
    finally:
        monkeypatch.undo()
        deps.reset()


def test_mace_build_list_exits_0_and_no_kind_names_dssr(tmp_path):
    r = mace(tmp_path, "build", "list", "--all")
    assert r.returncode == 0, r.stderr
    for kid in KINDS_TABLE:
        assert kid in r.stdout, kid
    assert not any("dssr" in k.id or "dssr" in k.components for k in reg().kinds(include_hidden=True))


# --- 2. bio.peptide -------------------------------------------------------------------------------------------------

def _torsions(s, n):
    """(phi of residues 2..n, psi of residues 1..n-1) by this file's dihedral on N, CA, C."""
    g = list(dict.fromkeys(s.groups))
    assert len(g) == n
    phi = [dihedral(_atom(s, g[i - 1], "C"), _atom(s, g[i], "N"), _atom(s, g[i], "CA"), _atom(s, g[i], "C"))
           for i in range(1, n)]
    psi = [dihedral(_atom(s, g[i], "N"), _atom(s, g[i], "CA"), _atom(s, g[i], "C"), _atom(s, g[i + 1], "N"))
           for i in range(n - 1)]
    return phi, psi


@pytest.mark.parametrize("conf,phi,psi", [("extended", None, None), ("alpha_helix", None, None),
                                          ("beta_sheet", None, None), ("custom", -57.0, -47.0)])
def test_peptide_torsions_counts_and_names(conf, phi, psi):
    _needs_peptidebuilder()
    from mace.builder import nucleic
    assert nucleic.CONFORMATIONS == CONFORMATIONS
    values = {"peptide__sequence": "AAA", "peptide__conformation": conf}
    if conf == "custom":
        values.update(peptide__phi=phi, peptide__psi=psi)
    else:
        phi, psi = CONFORMATIONS[conf]
    s = run("bio.peptide", **values).structure
    assert s.periodicity == 0
    assert s.n_sites == 3 * (CCD_HEAVY["ALA"] - 1) + 1              # three linked ALA and the C-terminal OXT
    assert list(dict.fromkeys(s.groups)) == ["A:ALA:1", "A:ALA:2", "A:ALA:3"]
    assert all(z != 1 for z in s.numbers)                           # heavy atoms only
    got_phi, got_psi = _torsions(s, 3)
    assert all(_angle_diff(x, phi) <= 0.5 for x in got_phi), (got_phi, phi)
    assert all(_angle_diff(x, psi) <= 0.5 for x in got_psi), (got_psi, psi)


def test_peptide_of_the_twenty_residues_has_the_ccd_heavy_atoms():
    _needs_peptidebuilder()
    seq = "ACDEFGHIKLMNPQRSTVWY"
    s = run("bio.peptide", peptide__sequence=seq).structure
    assert s.n_sites == sum(CCD_HEAVY[ONE[x]] - 1 for x in seq) + 1
    assert list(dict.fromkeys(s.groups)) == [f"A:{ONE[x]}:{i}" for i, x in enumerate(seq, 1)]
    built = run("bio.peptide", peptide__sequence=seq).summary
    assert "no hydrogens" in built and "Repair Protein" in built


def test_peptide_refuses_a_letter_that_is_not_a_standard_residue():
    from mace.core.refusal import RefusedError
    with pytest.raises(RefusedError) as e:
        run("bio.peptide", peptide__sequence="ACXD")
    assert R_BIO[5].format(letter="X", i=3) in refusals(e)


# --- 5. replay; 6. the chain into the other bio kinds ------------------------------------------------------------------

_REBUILD = ("import json, sys; import mace.builder as B; from mace.builder import record; "
            "b = B.run(B.get('bio.peptide'), values={'peptide.sequence': 'GAVLK', 'peptide.conformation': 'beta_sheet'}); "
            "print(json.dumps([b.structure.positions, list(b.structure.groups), list(b.structure.labels), "
            "record.rebuild(b.structure.origin).verdict]))")


def test_the_peptide_rebuilds_the_same_under_two_hash_seeds(tmp_path):
    """BK59: the same atoms in the same order, whatever the process's hash seed."""
    _needs_peptidebuilder()
    out = []
    for seed in ("1", "2"):
        r = subprocess.run([sys.executable, "-c", _REBUILD], cwd=str(REPO_ROOT), capture_output=True, text=True,
                           timeout=300, env={**_env(tmp_path), "PYTHONHASHSEED": seed, "PYTHONPATH": str(REPO_ROOT)})
        assert r.returncode == 0, r.stderr[-2000:]
        out.append(r.stdout.strip().splitlines()[-1])
    assert out[0] == out[1]
    assert out[0].endswith('"same"]')


def test_a_peptide_trims_in_process_and_through_files(tmp_path):
    _needs_peptidebuilder()
    pytest.importorskip("ase", reason="trim's bond rule needs ASE")
    from mace.builder import bio
    p = run("bio.peptide", peptide__sequence="GAVLKE", peptide__conformation="alpha_helix").structure
    t = run("bio.trim", p, trim__residue="A:LEU:4", trim__radius=5.0).structure
    assert "A:LEU:4" in t.groups and set(t.groups) <= set(p.groups)
    r = mace(tmp_path, "build", "run", "bio.peptide", "--peptide-sequence", "GAVLKE", "--peptide-conformation",
             "alpha_helix", "--no-input", "--out", "p.extxyz")
    assert r.returncode == 0, (r.stdout, r.stderr)
    r = mace(tmp_path, "build", "run", "bio.trim", "--input", "p.extxyz", "--trim-residue", "A:LEU:4", "--trim-radius",
             "5", "--no-input", "--out", "t.extxyz")
    assert r.returncode == 0 and "Wrote t.extxyz" in r.stdout, (r.stdout, r.stderr)
    assert bio.read_named(tmp_path / "t.extxyz").groups == t.groups
    r = mace(tmp_path, "build", "rebuild", "t.extxyz")
    assert r.stdout.startswith("Rebuild: same"), (r.stdout, r.stderr)


def test_a_saved_peptide_trims_from_the_database(tmp_path):
    _needs_peptidebuilder()
    pytest.importorskip("ase", reason="trim's bond rule needs ASE")
    r = mace(tmp_path, "build", "run", "bio.peptide", "--peptide-sequence", "GAVLKE", "--no-input", "--save", "--db",
             "materials.db", "--name", "pep")
    assert r.returncode == 0, (r.stdout, r.stderr)
    r = mace(tmp_path, "build", "run", "bio.trim", "--material", "pep", "--db", "materials.db", "--trim-residue",
             "A:VAL:3", "--no-input", "--out", "t.extxyz")
    assert r.returncode == 0 and "Wrote t.extxyz" in r.stdout, (r.stdout, r.stderr)


# --- 3. bio.nucleic --------------------------------------------------------------------------------------------------

#: rise (Å) and twist (degrees) per base pair of the fiber models MACE ships: the values fd_helix.c builds them with
#: (AmberClassic src/nabc/fd_helix.c, read 2026-11-16: `hxht = 3.38; hxrep = 36.0` for abdna, `hxht = 2.56; hxrep =
#: 32.7` for adna, `hxht = 2.81; hxrep = 32.7` for arna)
SOURCE_SCREW = {"B-DNA": (3.38, 36.0), "A-DNA": (2.56, 32.7), "A-RNA": (2.81, 32.7)}
#: the same models as Chandrasekaran and Arnott tabulate them (Landolt-Börnstein VII/1b, Table 2.4.4.2; the captions of
#: its diskette files s04_bdna, s01_adna, s20_polapolu as distributed in 3DNA v2.4, read 2026-11-16: "adding multiples
#: of 36.0 degrees to phi and the same multiple of 0.3375 nm to z", 32.7 and 0.2548, 32.7 and 0.2812): an independent
#: check, the older tables' rise rounded to 0.01 Å
LB_SCREW = {"B-DNA": (3.375, 36.0), "A-DNA": (2.548, 32.7), "A-RNA": (2.812, 32.7)}
#: P-O5' and P-O3' bond lengths, Å: Parkinson, Vojtechovsky, Clowney, Brunger and Berman, Acta Cryst D52, 57-64 (1996),
#: as Kowiel, Brzezinski and Jaskolski, Nucleic Acids Res 44, 8479-8489 (2016), Table 3, row "Parkinson", print them
#: (P-O5' 1.593(10), P-O3' 1.607(12); PMC5041494, read 2026-11-16)
REFERENCE_BONDS = {"P-O5'": 1.593, "O3'-P": 1.607}
#: the 1972 A-DNA model's O3'-P is 1.576 Å (hand calculation from fd_helix.c's adna table: O3' at r 9.58, phi 41.43°,
#: z -5.43 of nucleotide k and P at r 8.92, phi 69.20°, z -4.06 of nucleotide k + 1, both strands) : 0.031 Å from
#: Parkinson's value, so its bond is held to that table's own length; every other bond to Parkinson within 0.02 Å
MODEL_BONDS = {("A-DNA", "O3'-P"): 1.576}
#: the sugar atoms every nucleotide has (the 5' end has no phosphate): the base-pair frame of the screw test
SUGAR = ("O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'")
COMPLEMENT = {"A": "T", "T": "A", "G": "C", "C": "G", "U": "A"}


def _kabsch(p, q):
    """The rotation R and translation t that best map the points p onto q (least squares; Kabsch 1976)."""
    import numpy as np
    p, q = np.asarray(p, float), np.asarray(q, float)
    cp, cq = p.mean(axis=0), q.mean(axis=0)
    u, _, vt = np.linalg.svd((p - cp).T @ (q - cq))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, cq - r @ cp


def _screw(r, t):
    """The rotation angle (degrees) of R and the translation along its axis: a rigid motion's screw decomposition."""
    import numpy as np
    angle = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0))))
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    axis = axis / np.linalg.norm(axis)
    return angle, float(abs(axis @ t))


def _pair_atoms(s, i, n, names):
    """The named atoms of base pair i (from 0): strand A's nucleotide i + 1 and its partner, strand B's n - i."""
    ga = next(g for g in dict.fromkeys(s.groups) if g.startswith("A:") and g.endswith(f":{i + 1}"))
    gb = next(g for g in dict.fromkeys(s.groups) if g.startswith("B:") and g.endswith(f":{n - i}"))
    return [_atom(s, g, x) for g in (ga, gb) for x in names]


@pytest.mark.parametrize("form,seq", [("B-DNA", "ACGT"), ("A-DNA", "ACGT"), ("A-RNA", "ACGU")])
def test_the_helix_is_the_fiber_models_screw(form, seq):
    from mace.builder import nucleic
    model = nucleic.fiber_model(form)
    assert (model["rise"], model["twist"]) == SOURCE_SCREW[form]
    assert abs(model["rise"] - LB_SCREW[form][0]) <= 0.015 and model["twist"] == LB_SCREW[form][1]
    s = run("bio.nucleic", nucleic__sequence=seq, nucleic__form=form).structure
    n = len(seq)
    for i in range(n - 1):              # pair i onto pair i + 1 by least squares on both strands' sugars
        r, t = _kabsch(_pair_atoms(s, i, n, SUGAR), _pair_atoms(s, i + 1, n, SUGAR))
        twist, rise = _screw(r, t)
        assert abs(twist - model["twist"]) <= 0.1 and abs(rise - model["rise"]) <= 0.01, (form, i, twist, rise)


@pytest.mark.parametrize("form,seq", [("B-DNA", "ACGT"), ("A-DNA", "ACGT"), ("A-RNA", "ACGU")])
def test_the_helix_backbone_bonds_and_the_partner_strand(form, seq):
    s = run("bio.nucleic", nucleic__sequence=seq, nucleic__form=form).structure
    n = len(seq)
    for chain in ("A", "B"):
        groups = [g for g in dict.fromkeys(s.groups) if g.startswith(chain + ":")]
        assert len(groups) == n
        assert not any(lab in ("P", "OP1", "OP2") for g, lab in zip(s.groups, s.labels) if g == groups[0])
        for g in groups[1:]:
            d = math.dist(_atom(s, g, "P"), _atom(s, g, "O5'"))
            assert abs(d - MODEL_BONDS.get((form, "P-O5'"), REFERENCE_BONDS["P-O5'"])) <= 0.02, (form, g, d)
        for g, h in zip(groups, groups[1:]):
            d = math.dist(_atom(s, g, "O3'"), _atom(s, h, "P"))
            assert abs(d - MODEL_BONDS.get((form, "O3'-P"), REFERENCE_BONDS["O3'-P"])) <= 0.02, (form, g, h, d)
    names_a = [g.split(":")[1] for g in dict.fromkeys(s.groups) if g.startswith("A:")]
    names_b = [g.split(":")[1] for g in dict.fromkeys(s.groups) if g.startswith("B:")]
    rna = form.endswith("RNA")
    want_a = [("" if rna else "D") + x for x in seq]
    want_b = [("" if rna else "D") + (("U" if rna else "T") if x == "A" else COMPLEMENT[x]) for x in reversed(seq)]
    assert names_a == want_a and names_b == want_b


@pytest.mark.parametrize("form,seq", [("B-DNA", "ACGTTGCA"), ("A-DNA", "GGCC"), ("A-RNA", "ACGUUGCA")])
def test_the_helix_counts_are_the_ccd_heavy_atoms_and_the_estimate(form, seq):
    rna = form.endswith("RNA")
    res = [("" if rna else "D") + x for x in seq]
    partner = [("" if rna else "D") + (("U" if rna else "T") if x == "A" else COMPLEMENT[x]) for x in seq]
    for double, strands in ((True, res + partner), (False, res)):
        built = run("bio.nucleic", nucleic__sequence=seq, nucleic__form=form, nucleic__double=double)
        # every nucleotide without OP3, each strand's 5' end without its phosphate (P, OP1, OP2)
        want = sum(CCD_HEAVY[r] - 1 for r in strands) - 3 * (2 if double else 1)
        assert built.structure.n_sites == want, (form, double)
        est = reg().get("bio.nucleic").estimate
        from mace.builder import resolve
        assert resolve(est)(None, {"nucleic.sequence": seq, "nucleic.form": form,
                                   "nucleic.double": double}).n_atoms == want


def test_the_helix_refuses_the_other_polymers_base():
    from mace.core.refusal import RefusedError
    with pytest.raises(RefusedError) as e:
        run("bio.nucleic", nucleic__sequence="ACGU", nucleic__form="B-DNA")
    assert R_BIO[6].format(form="B-DNA", alphabet="A, C, G and T", letter="U", i=4) in refusals(e)
    with pytest.raises(RefusedError) as e:
        run("bio.nucleic", nucleic__sequence="AGTC", nucleic__form="A-RNA")
    assert R_BIO[6].format(form="A-RNA", alphabet="A, C, G and U", letter="T", i=3) in refusals(e)


def test_the_helix_rebuilds_the_same():
    from mace.builder import record
    s = run("bio.nucleic", nucleic__sequence="ACGTAC").structure
    again = record.rebuild(s.origin)
    assert again.verdict == "same" and again.structure.positions == s.positions


# --- 4. bio.nucleic_3dna --------------------------------------------------------------------------------------------

FIBER_PDB = REPO_ROOT / "tests" / "data" / "builder_bio" / "fiber_B-DNA_ACGT.pdb"


def _fake_fiber(folder, body):
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / "fiber"
    f.write_text("#!/bin/sh\n" + body)
    f.chmod(0o755)
    return folder


def _x3dna(root):
    """``$X3DNA`` of a BSD-3-Clause 3DNA: its config/version line as the v2.4.10 tag's file gives it
    (tests/test_fix_p456e_3dna.py). A fiber whose version cannot be read is academic-only (F2-3DNA-UNREAD, Marcus's
    round 209 item 9), so the fake fiber's install names its version as a real install does."""
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / "config" / "version").write_text("3DNA v2.4.10-2026nov01, created and maintained by the 3DNA authors\n")
    return root


def test_the_recorded_fiber_output_is_read_with_its_names():
    """The parser case: tests/data/builder_bio/fiber_B-DNA_ACGT.pdb is a PDB file written by MACE (that folder's
    README says how), standing in for a fiber output: 3DNA is in no test environment and its output is not copied."""
    from mace.builder import bio
    s = bio.read_residues(FIBER_PDB)
    groups = list(dict.fromkeys(s.groups))
    assert groups == ["A:DA:1", "A:DC:2", "A:DG:3", "A:DT:4", "B:DA:1", "B:DC:2", "B:DG:3", "B:DT:4"]
    assert s.n_sites == sum(CCD_HEAVY[g.split(":")[1]] - 1 for g in groups) - 3 * 2   # two 5'-OH ends


def test_a_fake_fiber_runs_and_its_pdb_is_read(tmp_path, monkeypatch):
    """The command line of 3DNA v2.x's fiber -h (x3dna.org, "3DNA fiber models", read 2026-11-16): "-num a structure
    identification number", "-rna RNA duplex with arbitrary base sequence", "-seq=string", "-single", the PDB file."""
    from mace.builder import deps
    log = tmp_path / "args.txt"
    body = f'for a in "$@"; do last="$a"; done\necho "$@" >> "{log}"\ncp "{FIBER_PDB}" "$last"\n'
    monkeypatch.setenv("PATH", str(_fake_fiber(tmp_path / "bin", body)) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("X3DNA", str(_x3dna(tmp_path / "x3dna")))
    deps.reset()
    try:
        built = run("bio.nucleic_3dna", fiber__sequence="ACGT")
        assert list(dict.fromkeys(built.structure.groups))[:2] == ["A:DA:1", "A:DC:2"]
        assert "3DNA fiber model 4" in built.summary
        run("bio.nucleic_3dna", fiber__sequence="acgu", fiber__single=True)
        run("bio.nucleic_3dna", fiber__sequence="ACGT", fiber__model=1)
        assert log.read_text().splitlines() == ["-4 -seq=ACGT fiber.pdb", "-rna -seq=ACGU -single fiber.pdb",
                                                "-1 -seq=ACGT fiber.pdb"]
    finally:
        monkeypatch.undo()
        deps.reset()


def test_the_3dna_kind_refuses_a_t_in_an_rna_sequence():
    from mace.core.refusal import RefusedError
    with pytest.raises(RefusedError) as e:
        run("bio.nucleic_3dna", fiber__sequence="ACGUT")
    assert R_BIO[6].format(form="3DNA fiber RNA (-rna)", alphabet="A, C, G and U", letter="T", i=5) in refusals(e)


def test_the_kinds_cite_their_sources():
    from mace.builder import licenses
    manifest = {k["id"]: k for k in reg().manifest()["kinds"]}
    row = licenses.COMPONENTS["fiber-models"]
    assert (row.license, row.verdict, row.commercial, row.source) == ("BSD-2-Clause", "default", True, "bundled")
    assert manifest["bio.nucleic"]["license"]["citations"][:3] == list(row.citation)
    assert any("Nucleic Acids Res 31(17), 5108-5121 (2003)" in c
               for c in manifest["bio.nucleic_3dna"]["license"]["citations"])


def test_a_failing_fiber_is_r_bio_7_with_its_last_line(tmp_path, monkeypatch):
    from mace.builder import deps
    from mace.core.refusal import RefusedError
    body = 'echo "reading the model"\necho "no such model: 99" >&2\nexit 1\n'
    monkeypatch.setenv("PATH", str(_fake_fiber(tmp_path / "bin", body)) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("X3DNA", str(_x3dna(tmp_path / "x3dna")))
    deps.reset()
    try:
        with pytest.raises(RefusedError) as e:
            run("bio.nucleic_3dna", fiber__sequence="ACGT")
        assert refusals(e) == [R_BIO[7].format(**{"last output line": "no such model: 99"})]
    finally:
        monkeypatch.undo()
        deps.reset()


def test_without_fiber_the_run_is_refused_before_anything_runs(tmp_path, monkeypatch):
    from mace.builder import deps
    from mace.core.refusal import RefusedError
    monkeypatch.setenv("PATH", str(tmp_path))
    deps.reset()
    try:
        with pytest.raises(RefusedError) as e:
            run("bio.nucleic_3dna", fiber__sequence="ACGT")
        hint = deps.COMPONENTS["3dna"].hint
        assert refusals(e) == [deps.MISSING_PROGRAM.format(kind="DNA or RNA helix (3DNA fiber)", program="fiber",
                                                           hint=hint)]
    finally:
        monkeypatch.undo()
        deps.reset()


def test_the_live_fiber(tmp_path):
    import shutil
    if shutil.which("fiber") is None:
        pytest.skip("3DNA's fiber is not on PATH (3DNA v2.x is a registration download from x3dna.org, in no test "
                    "environment)")
    s = run("bio.nucleic_3dna", fiber__sequence="ACGT").structure
    assert len(dict.fromkeys(s.groups)) == 8
