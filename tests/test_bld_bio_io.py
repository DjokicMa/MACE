"""The biomolecule file boundary (BUILDER §15.9, BK36, BK110; PB-G2): a structure with chain, residue and atom names
keeps them when it is written (``store._structure_bytes``: ``store.save``, ``mace build run --out``, each job
candidate), read back (``bio.read_named``, ``bio.source_for``, ``cli.read_structure`` for every kind, ``--material``)
and rebuilt (``mace build rebuild``, the GUI's Rebuild), so the bio kinds run on it again.

Sources of the expected values (VERIFY_RULES V2):
- the names: PDB entry 1P9I (tests/data/builder_bio/1P9I.pdb, wwPDB, CC0 1.0), read by ``bio.read_residues`` (PB-G1's
  reader, checked against the mmCIF rows in test_bld_bio); the expected names here are that structure's own;
- the unchanged bytes of every structure without names: this file's copy of the three ASE calls of
  ``store._structure_bytes`` at the INT-P3 tip 55af219db (``Structure.to_ase`` in the GUI box for 0D-2D, a fresh
  ``Atoms(numbers, positions, cell, pbc)``, ``ase.io.write`` as CIF for 3D and extended XYZ for 0D-2D), run on the
  same interpreter; the sha256 printed is information only;
- position tolerances: ASE's extended XYZ writer prints positions with eight decimals (the ``%16.8f`` columns of
  the written files, e.g. ``0.00000000``), so a read-back position is within 0.5e-8 Å of the written one; the 0D
  file's box is one translation (``Structure.to_ase(vacuum=...)`` centers the atoms), estimated from atom 0, so two
  roundings give at most 1e-8 Å per coordinate (hand calculation);
- the on-disk form of an empty name (``"."``) and the array names ``labels``/``groups``: the P4-B README §2.3
  (CRT-P4-B B1: ASE 3.25.0 writes an empty string as nothing and cannot read the file back);
- refusal texts: R-bio-1 (contracts/BUILDER.md §15.9, typed here), WRONG_SUFFIX (``mace.builder.cli``'s text).
"""
import dataclasses
import hashlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

pytest.importorskip("ase", reason="the Builder's writers and readers are ASE's")

DATA = REPO_ROOT / "tests" / "data"
PDB_1P9I = DATA / "builder_bio" / "1P9I.pdb"
GUI_DIR = REPO_ROOT / "tests" / "gui"
#: contracts/BUILDER.md §15.9, verbatim
R_BIO_1 = ("{kind} needs residue and atom names; fetch the structure from the PDB or AlphaFold DB, or give a PDB/mmCIF "
           "file as the input")
TRIM = "Trim to a cluster model"
#: a residue of 1P9I (its LEU 8 of chain A; tests/data/builder_bio/1P9I.pdb)
LEU8 = "A:LEU:8"
#: a hand-made cubic box for a named crystal, Å (any cell that holds the molecule)
BOX = 60.0
WATER = "3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n"


def reg():
    import mace.builder as B
    return B.default_registry()


def run(kind_id, source, **values):
    return reg().run(reg().get(kind_id), source=source, values={k.replace("__", "."): v for k, v in values.items()})


def _env(tmp_path):
    return mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_CONFIG_DIR=str(tmp_path / "cfg"),
                    XDG_DATA_HOME=str(tmp_path / "xdgd"))


def mace(tmp_path, *args, ok=True):
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *[str(a) for a in args]], cwd=str(tmp_path),
                       env=_env(tmp_path), text=True, capture_output=True, timeout=600, stdin=subprocess.DEVNULL)
    if ok:
        assert r.returncode == 0, (args, r.stdout[-3000:], r.stderr[-3000:])
    return r


@pytest.fixture(scope="module")
def p1():
    from mace.builder import bio
    return bio.read_residues(PDB_1P9I)


def _crystal(s):
    """1P9I's molecule as a named crystal in a cubic BOX (a fetched protein crystal's form: 3D with names)."""
    from mace.core.structure import Structure
    return Structure.from_cell(list(s.numbers), list(s.positions), [[BOX, 0, 0], [0, BOX, 0], [0, 0, BOX]],
                               pbc=(True,) * 3, labels=s.labels, groups=s.groups)


def _base_bytes(structure):
    """``store._structure_bytes`` at 55af219db, call for call (the byte pin of every structure without names)."""
    import warnings
    import ase.io
    from ase import Atoms
    from mace.builder.base import GUI_BOX_VACUUM_A
    three_d = structure.periodicity == 3
    boxed = structure.to_ase(vacuum=None if three_d else GUI_BOX_VACUUM_A)
    atoms = Atoms(numbers=list(boxed.numbers), positions=boxed.positions, cell=boxed.cell[:],
                  pbc=list(structure.pbc))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if three_d:
            buf = io.BytesIO()
            ase.io.write(buf, atoms, format="cif")
            return buf.getvalue(), ".cif"
        text = io.StringIO()
        ase.io.write(text, atoms, format="extxyz")
        return text.getvalue().encode(), ".extxyz"


def _header(data):
    return data.decode().splitlines()[1]


def _shifted_equal(a, b, tol=1e-8):
    """``a``'s positions are ``b``'s moved by one translation (the 0D box), each coordinate within ``tol``."""
    shift = [a.positions[0][k] - b.positions[0][k] for k in range(3)]
    return all(abs(p[k] - q[k] - shift[k]) <= tol for p, q in zip(a.positions, b.positions) for k in range(3))


# --- (B) 1. every structure without names: the bytes of 55af219db ----------------------------------------------------

def _unnamed():
    from mace.core.structure import Structure
    tube = run("nano.tube", None, tube__n=4).structure
    slab = Structure.from_cell([12, 8, 12, 8], [(0, 0, 0), (2.1, 0, 0), (2.1, 2.1, 2.1), (0, 2.1, 2.1)],
                               [[4.2, 0, 0], [0, 4.2, 0], None], pbc=(True, True, False))
    molecule = Structure.from_cell([6, 1, 1, 1, 1], [(0, 0, 0), (0.629, 0.629, 0.629), (-0.629, -0.629, 0.629),
                                                      (-0.629, 0.629, -0.629), (0.629, -0.629, -0.629)], None,
                                   pbc=(False,) * 3)
    cell = Structure.from_cell([12, 8], [(0, 0, 0), (2.1, 2.1, 2.1)], [[4.2, 0, 0], [0, 4.2, 0], [0, 0, 4.2]],
                               pbc=(True,) * 3)
    # a fragment kind's result: labels (an attachment label "*1" among them) and no groups
    fragment = dataclasses.replace(molecule, labels=("*1", "H", "H", "H", "H"))
    return {"nanotube": tube, "slab": slab, "molecule": molecule, "cell": cell, "fragment": fragment}


@pytest.mark.parametrize("name", ["nanotube", "slab", "molecule", "cell", "fragment"])
def test_a_structure_without_names_is_written_byte_for_byte_as_before(name):
    from mace.builder import store
    s = _unnamed()[name]
    data, ext, _ = store._structure_bytes(s)
    want, want_ext = _base_bytes(s)
    print(name, ext, hashlib.sha256(data).hexdigest())
    assert (data, ext) == (want, want_ext)
    assert b"groups" not in data


# --- (B) 2. a named 0D and 3D structure on disk and back ---------------------------------------------------------------

def test_a_named_molecule_is_extxyz_with_both_arrays_and_reads_back_with_its_names(tmp_path, p1):
    from mace.builder import bio, store
    data, ext, _ = store._structure_bytes(p1)
    assert ext == ".extxyz"
    assert "labels:S:1:groups:S:1" in _header(data) and 'pbc="F F F"' in _header(data)
    path = tmp_path / "p.extxyz"
    path.write_bytes(data)
    named = bio.read_named(path)
    src = bio.source_for(reg().get("bio.trim"), path)
    for s in (named, src):
        assert s.periodicity == 0
        assert s.labels == p1.labels and s.groups == p1.groups
        assert list(s.numbers) == list(p1.numbers)
        assert _shifted_equal(s, p1)
    assert all(abs(a - b) <= 1e-8 for p, q in zip(named.positions, src.positions) for a, b in zip(p, q))
    assert bio.read_named(PDB_1P9I) is None                      # another suffix: not a named XYZ file


def test_a_named_crystal_keeps_its_cell_and_is_a_molecule_to_the_bio_kinds(tmp_path, p1):
    from mace.builder import bio, cli, store
    crystal = _crystal(p1)
    data, ext, _ = store._structure_bytes(crystal)
    assert ext == ".extxyz" and 'pbc="T T T"' in _header(data)
    assert f'Lattice="{BOX:.1f} 0.0 0.0 0.0 {BOX:.1f} 0.0 0.0 0.0 {BOX:.1f}"' in _header(data)
    path = tmp_path / "n3.extxyz"
    path.write_bytes(data)
    back = bio.read_named(path)
    assert back.periodicity == 3 and back.labels == p1.labels and back.groups == p1.groups
    assert all(abs(a - b) <= 1e-8 for u, v in zip(back.lattice, crystal.lattice) for a, b in zip(u, v))
    assert all(abs(a - b) <= 0.5e-8 for p, q in zip(back.positions, crystal.positions) for a, b in zip(p, q))
    mol = bio.source_for(reg().get("bio.trim"), path)
    assert mol.periodicity == 0 and mol.groups == p1.groups
    other = cli.read_structure(path)                             # any other kind: the crystal, with its names
    assert other.periodicity == 3 and other.groups == p1.groups and other.labels == p1.labels


def test_a_file_without_both_arrays_reads_as_before(tmp_path):
    from mace.builder import bio, cli
    (tmp_path / "w.xyz").write_text(WATER)
    assert bio.read_named(tmp_path / "w.xyz") is None
    assert bio.source_for(reg().get("bio.trim"), tmp_path / "w.xyz") is None
    s = cli.read_structure(tmp_path / "w.xyz")
    assert s.labels == () and s.groups == ()


def test_empty_names_are_a_dot_on_disk_and_empty_in_memory(tmp_path, p1):
    """CRT-P4-B B1: an atom added without a name (a fragment kind's cap, an editor's atom) is "" in memory."""
    import ase.io
    from mace.builder import bio, store
    labels, groups = list(p1.labels), list(p1.groups)
    labels[0], groups[1] = "", ""
    s = dataclasses.replace(p1, labels=tuple(labels), groups=tuple(groups))
    data, _, _ = store._structure_bytes(s)
    path = tmp_path / "e.extxyz"
    path.write_bytes(data)
    raw = ase.io.read(str(path), format="extxyz")               # ASE alone reads the file
    assert raw.arrays["labels"][0] == "." and raw.arrays["groups"][1] == "."
    back = bio.read_named(path)
    assert back.labels == tuple(labels) and back.groups == tuple(groups)
    atoms = bio.unpack_names(bio.pack_names(s.to_ase()))
    assert list(atoms.arrays["labels"]) == labels and list(atoms.arrays["groups"]) == groups


def test_a_capped_fragment_result_saved_and_read_back_gives_its_added_atoms_no_group(tmp_path, p1):
    """§2 (B) 6 with Remove and Cap (ASE only; Attach Group needs RDKit, below): the caps' groups are "" again."""
    from mace.builder import bio, store
    ca = next(i for i, (lab, g) in enumerate(zip(p1.labels, p1.groups)) if g == LEU8 and lab == "CB")
    out = run("fragment.remove", p1, remove__atoms=[ca], remove__cap="H").structure
    added = [i for i, g in enumerate(out.groups) if g == ""]
    assert added and len(out.groups) == len(out.labels) == out.n_sites
    res = store.save(out, out.origin, name="cap-test", db=tmp_path / "materials.db", folder=tmp_path)
    assert not res.refusals, res.refusals
    assert Path(res.path).suffix == ".extxyz"
    back = bio.read_named(res.path)
    assert back.groups == out.groups and back.labels == out.labels
    assert [i for i, g in enumerate(back.groups) if g == ""] == added


def test_an_attached_group_saved_and_read_back_has_no_group(tmp_path, p1):
    pytest.importorskip("rdkit", reason="Attach Group needs RDKit")
    from mace.builder import bio, store
    h = next(i for i, (lab, g) in enumerate(zip(p1.labels, p1.groups)) if g == LEU8 and lab == "CD1")
    out = run("fragment.attach", p1, attach__atom=[h], attach__with="smiles", attach__smiles="[*]C").structure
    res = store.save(out, out.origin, name="attach-test", db=tmp_path / "materials.db", folder=tmp_path)
    assert not res.refusals, res.refusals
    back = bio.read_named(res.path)
    assert back.groups == out.groups and "" in back.groups


# --- (B) 5. a job candidate's file --------------------------------------------------------------------------------------

def named_job(source, values, *, ctx=None, seed=None):
    """A fake enumerating kind: two named molecules (1P9I and its first 20 atoms)."""
    from mace.builder import bio
    s = bio.read_residues(PDB_1P9I)
    yield s, {"i": 0}
    yield dataclasses.replace(s, numbers=s.numbers[:20], positions=s.positions[:20], labels=s.labels[:20],
                              groups=s.groups[:20]), {"i": 1}


def named_job_estimate(source, values):
    from mace.builder.base import Estimate
    return Estimate(n_atoms=214, bytes_per_candidate=20000, seconds=0.5)


def test_a_job_candidate_file_keeps_the_names(tmp_path, p1):
    from mace.builder import Registry, bio, jobs
    from mace.builder.base import BuilderKind, Placement
    kind = BuilderKind(id="fakejob.named", title="Fake named", group="enumerate", fn=f"{__name__}:named_job",
                       estimate=f"{__name__}:named_job_estimate", produces=(0,), enumerates=True,
                       placement=Placement("Build"))
    jobs.run(kind, out=tmp_path / "j", registry=Registry([kind]), values={"jobs.max_candidates": 5})
    files = sorted((tmp_path / "j").rglob("*.extxyz"))
    assert len(files) == 2, sorted(p.name for p in (tmp_path / "j").rglob("*"))
    counts = sorted(bio.read_named(f).n_sites for f in files)
    assert counts == [20, p1.n_sites]
    for f in files:
        s = bio.read_named(f)
        assert s.groups == p1.groups[:s.n_sites] and s.labels == p1.labels[:s.n_sites]


# --- (B) 3, 4. saved, reopened, rebuilt (subprocess mace_cli; MCP in process) ------------------------------------------

def test_a_saved_trim_result_runs_again_from_the_database_and_rebuilds(tmp_path):
    shutil.copyfile(PDB_1P9I, tmp_path / "1P9I.pdb")
    mace(tmp_path, "build", "run", "bio.trim", "--input", "1P9I.pdb", "--trim-residue", LEU8, "--no-input", "--save",
         "--db", "materials.db", "--name", "leu-cluster")
    assert (tmp_path / "leu-cluster.extxyz").is_file()
    r = mace(tmp_path, "build", "run", "bio.trim", "--material", "leu-cluster", "--db", "materials.db",
             "--trim-residue", LEU8, "--trim-radius", "4", "--no-input", "--out", "t2.extxyz")
    assert "Wrote t2.extxyz" in r.stdout
    r = mace(tmp_path, "build", "rebuild", "leu-cluster", "--db", "materials.db")
    assert r.stdout.startswith("Rebuild: same"), (r.stdout, r.stderr)
    r = mace(tmp_path, "build", "rebuild", "t2.extxyz", "--db", "materials.db")
    assert r.stdout.startswith("Rebuild: same"), (r.stdout, r.stderr)


def test_a_repaired_protein_saved_runs_trim_from_the_database(tmp_path):
    for m in ("pdbfixer", "openmm"):
        pytest.importorskip(m, reason=f"{m} is not installed (the bio venv runs this case)")
    shutil.copyfile(PDB_1P9I, tmp_path / "1P9I.pdb")
    mace(tmp_path, "build", "run", "bio.repair", "--input", "1P9I.pdb", "--no-input", "--save", "--db", "materials.db",
         "--name", "fixed")
    r = mace(tmp_path, "build", "run", "bio.trim", "--material", "fixed", "--db", "materials.db", "--trim-residue",
             LEU8, "--no-input", "--out", "t.extxyz")
    assert "Wrote t.extxyz" in r.stdout


def test_the_cli_chain_through_out_files(tmp_path):
    """``--out`` of a bio result, then ``--input`` of that file: names kept, no R-bio-1; its rebuild is ``same``."""
    shutil.copyfile(PDB_1P9I, tmp_path / "1P9I.pdb")
    mace(tmp_path, "build", "run", "bio.trim", "--input", "1P9I.pdb", "--trim-residue", LEU8, "--no-input", "--out",
         "a.extxyz")
    mace(tmp_path, "build", "run", "bio.trim", "--input", "a.extxyz", "--trim-residue", LEU8, "--trim-radius", "4",
         "--no-input", "--out", "b.extxyz")
    r = mace(tmp_path, "build", "rebuild", "b.extxyz")
    assert r.stdout.startswith("Rebuild: same"), (r.stdout, r.stderr)


def test_mcp_runs_trim_on_a_saved_file_and_builder_save_keeps_the_names(tmp_path):
    from mace.builder import bio, mcp
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.server import Dispatcher
    shutil.copyfile(PDB_1P9I, tmp_path / "1P9I.pdb")
    mace(tmp_path, "build", "run", "bio.trim", "--input", "1P9I.pdb", "--trim-residue", LEU8, "--no-input", "--out",
         "a.extxyz")
    d = Dispatcher(ServerConfig(root=tmp_path))
    out = d.call_tool("builder_run", {"kind": "bio.trim", "path": "a.extxyz",
                                      "settings": {"trim_residue": LEU8, "trim_radius": 4}, "output": "b.extxyz"})
    assert not out.get("isError"), out
    saved = d.call_tool("builder_save", {"path": "a.extxyz", "name": "mcp-saved", "db": "materials.db"})
    assert not saved.get("isError"), saved
    want = bio.read_named(tmp_path / "a.extxyz")
    back = bio.read_named(tmp_path / "mcp-saved.extxyz")
    assert back.groups == want.groups and back.labels == want.labels


def test_mace_build_save_keeps_the_names(tmp_path):
    from mace.builder import bio
    shutil.copyfile(PDB_1P9I, tmp_path / "1P9I.pdb")
    mace(tmp_path, "build", "run", "bio.trim", "--input", "1P9I.pdb", "--trim-residue", LEU8, "--no-input", "--out",
         "a.extxyz")
    mace(tmp_path, "build", "save", "a.extxyz", "--db", "materials.db", "--name", "cli-saved")
    want = bio.read_named(tmp_path / "a.extxyz")
    back = bio.read_named(tmp_path / "cli-saved.extxyz")
    assert back.groups == want.groups and back.labels == want.labels


def test_an_unnamed_source_on_the_cli_says_r_bio_1_alone(tmp_path):
    """PB-G1 open item 4: one cause, one line (the list text and "Residue needs a value" followed from it)."""
    (tmp_path / "w.xyz").write_text(WATER)
    for extra in ((), ("--trim-residue", LEU8)):
        r = mace(tmp_path, "build", "run", "bio.trim", "--input", "w.xyz", *extra, "--no-input", ok=False)
        assert r.returncode == 2
        assert r.stderr.strip().splitlines() == [f"mace build run: {R_BIO_1.format(kind=TRIM)}"], r.stderr


# --- (A) 7, (B) 7. any kind reads the names; the --out suffix of a named result --------------------------------------

def _write_named_crystal(tmp_path, p1):
    from mace.builder import store
    data, _, _ = store._structure_bytes(_crystal(p1))
    (tmp_path / "named3d.extxyz").write_bytes(data)


def test_a_structure_kind_on_a_named_crystal_predicts_extxyz(tmp_path, p1):
    from mace.builder import bio
    _write_named_crystal(tmp_path, p1)
    cb = next(i for i, (lab, g) in enumerate(zip(p1.labels, p1.groups)) if g == LEU8 and lab == "CB")
    args = ("build", "run", "fragment.remove", "--input", "named3d.extxyz", "--remove-atoms", str(cb + 1),
            "--no-input")
    r = mace(tmp_path, *args, "--out", "s.cif", ok=False)
    assert r.returncode == 2
    assert "a 3D result is written as .extxyz: give --out a name ending in .extxyz" in r.stderr, r.stderr
    assert not (tmp_path / "s.cif").exists()
    mace(tmp_path, *args, "--out", "s.extxyz")
    s = bio.read_named(tmp_path / "s.extxyz")
    assert s.periodicity == 3 and LEU8 in s.groups and "" in s.groups


def test_supercell_keeps_the_names_of_a_named_crystal(tmp_path, p1):
    """The arrays adapter carries the names of a result that is the source's atoms repeated: a 1 x 1 2 supercell is
    two images of every atom, image by image (cell.supercell's order), each with its atom's names."""
    from mace.builder import bio
    _write_named_crystal(tmp_path, p1)
    args = ("build", "run", "cell.supercell", "--input", "named3d.extxyz", "--supercell-matrix", "1,0,0,0,1,0,0,0,2",
            "--no-input")
    r = mace(tmp_path, *args, "--out", "s.cif", ok=False)
    assert r.returncode == 2 and "give --out a name ending in .extxyz" in r.stderr, r.stderr
    assert not (tmp_path / "s.cif").exists()
    mace(tmp_path, *args, "--out", "s.extxyz")
    s = bio.read_named(tmp_path / "s.extxyz")
    assert s.periodicity == 3 and s.groups == p1.groups * 2 and s.labels == p1.labels * 2
    built = run("cell.supercell", _crystal(p1), supercell__matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]]).structure
    assert built.groups == p1.groups * 2 and built.labels == p1.labels * 2


def test_an_arrays_kind_leaves_a_structure_without_names_as_before(p1):
    """Through the arrays adapter a structure without names gets none, and its bytes are the 55af219db writer's."""
    from mace.builder import store
    cell = _unnamed()["cell"]
    for matrix in ([[2, 0, 0], [0, 1, 0], [0, 0, 1]], [[1, 1, 0], [-1, 1, 0], [0, 0, 1]]):
        s = run("cell.supercell", cell, supercell__matrix=matrix).structure
        assert s.labels == () and s.groups == ()
        assert store._structure_bytes(s)[:2] == _base_bytes(s)


def test_an_arrays_result_that_is_not_the_sources_atoms_repeated_has_no_names(p1):
    """A Niggli reduction or a defect moves or removes atoms: no names are guessed for them."""
    import dataclasses as dc
    crystal = _crystal(p1)
    short = dc.replace(crystal, numbers=crystal.numbers[:7], positions=crystal.positions[:7],
                       labels=crystal.labels[:7], groups=crystal.groups[:7])
    s = run("cell.defect", short, defect__kind="vacancy", defect__site=[0]).structure
    assert s.n_sites == 6 and s.labels == () and s.groups == ()


# --- (B) 4. the GUI's Rebuild of a bio record whose input is a served PDB file -----------------------------------------

@pytest.mark.gui
def test_the_gui_rebuild_of_a_trim_from_a_served_pdb_is_same(tmp_path):
    if str(GUI_DIR) not in sys.path:
        sys.path.insert(0, str(GUI_DIR))
    import guiharness as H
    import p4util as U
    root = tmp_path / "served"
    root.mkdir()
    shutil.copyfile(PDB_1P9I, root / "1P9I.pdb")
    mace(root, "build", "run", "bio.trim", "--input", "1P9I.pdb", "--trim-residue", LEU8, "--no-input", "--out",
         "t.extxyz")
    extra = dict(MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="1", XDG_DATA_HOME=str(tmp_path / "xdgdata"),
                 MACE_CONFIG_DIR=str(tmp_path / "cfg"), MACE_SITE_CONFIG=str(tmp_path / "site.toml"))
    proc, base, _ = H.start_server(root, tmp_path / "xdg", **extra)
    try:
        st, _, r = U.post(base, "api/builder/rebuild", {"source": {"path": "t.extxyz"}, "wait": 0})
        if st == 202:
            tid = r["task"]["id"]

            def look():
                st2, _, r2 = U.req(base, f"api/tasks/{tid}/result")
                return None if st2 == 409 else r2
            r = H._poll(look, 120)
        else:
            assert st == 200, (st, r)
        assert r.get("verdict") == "same", r
        assert not any(R_BIO_1.format(kind=TRIM) in json.dumps(x) for x in r.get("refusals") or ())
    finally:
        proc.terminate()
        proc.wait(timeout=15)
