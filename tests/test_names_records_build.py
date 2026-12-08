"""A folder build names outputs of one name by one rule, whatever order it finds them in (N-23).

`mace analyze --extract-properties <folder> --register` over real outputs of the example suite copied under
one name (``NiO_opt.out``): different structures become ``NiO_A``, ``NiO_B``, ``NiO_C`` by their folders, the
same structure in two folders and an OPT with its SP are one material, a magnetic study and a workflow's
magnetic-order branches are filed as they were written, an older build's ``<name>_<folder>`` is joined, a moved
tree adds no material, a run that did not complete is kept apart when it is another structure, and a second
build adds a new structure under its folder and renames nothing. The stored rows are read back with sqlite."""
import lzma
import os
import shutil
import sqlite3
import time
from pathlib import Path

import pytest

from test_value_parity_routes import cli

REPO = Path(__file__).resolve().parent.parent
SUITE = REPO / "examples" / "suite"
DIA_OPT = "2-dense-3d/diamond/OPT/diamond_opt"
DIA_SP = "2-dense-3d/diamond/SP/diamond_sp"
GRA_OPT = "3-slab-2d/graphene/OPT/graphene_opt"
HBN_OPT = "3-slab-2d/hBN/OPT/hBN_opt"
PA_OPT = "4-polymer-1d/polyacetylene/OPT/polyacetylene_opt"
SPOLBP = SUITE / "3-slab-2d" / "hBN" / "SPOLBP"


@pytest.fixture(autouse=True)
def _readers():
    pytest.importorskip("ase", reason="the build reads a deck's structure with ase")
    pytest.importorskip("spglib", reason="the build compares two structures with spglib")


def put(folder, src, stem="NiO_opt", deck=True):
    """The suite's output ``src`` (and its deck) as ``folder/<stem>.out``."""
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{stem}.out"
    out.write_bytes(lzma.decompress((SUITE / f"{src}.out.xz").read_bytes()))
    if deck:
        shutil.copyfile(SUITE / f"{src}.d12", folder / f"{stem}.d12")
    return out


def build(root, tree, db=None):
    return cli(root, "analyze", "--extract-properties", tree, "--register", "--db-path", db or root / "materials.db")


def q(db, sql, *args):
    with sqlite3.connect(str(db)) as conn:
        return conn.execute(sql, args).fetchall()


def by_run(db, tree):
    """{output relative to the tree: material id}"""
    return {Path(os.path.relpath(o, tree)).as_posix(): m
            for m, o in q(db, "SELECT material_id, output_file FROM calculations") if o}


def formulas(db):
    return dict(q(db, "SELECT material_id, formula FROM materials"))


@pytest.mark.parametrize("made", ["ABC", "CBA"])
def test_three_structures_of_one_name_are_named_by_their_folders(tmp_path, made):
    tree = tmp_path / "proj"
    src = {"A": DIA_OPT, "B": GRA_OPT, "C": HBN_OPT}
    for f in made:                                   # the files made in this order (the build reads paths)
        put(tree / f, src[f])
        time.sleep(0.01)
    p = build(tmp_path, tree)
    db = tmp_path / "materials.db"
    assert by_run(db, tree) == {"A/NiO_opt.out": "NiO_A", "B/NiO_opt.out": "NiO_B", "C/NiO_opt.out": "NiO_C"}
    got = formulas(db)
    assert sorted(got) == ["NiO_A", "NiO_B", "NiO_C"] and got["NiO_C"] == "BN"
    # a fresh group prints the table, never "the material NiO", which does not exist (T-N1, C2N-214)
    assert "Inputs: 3 files." in p.stdout
    assert "3 files are named NiO: each gets its folder" in p.stdout
    assert "the material NiO " not in p.stdout and "from material NiO;" not in p.stdout
    build(tmp_path, tree)                            # a second build changes nothing
    assert by_run(db, tree)["B/NiO_opt.out"] == "NiO_B" and len(q(db, "SELECT * FROM calculations")) == 3
    assert sorted(formulas(db)) == ["NiO_A", "NiO_B", "NiO_C"]


def test_the_other_assignment_gives_the_same_ids_by_folder(tmp_path):
    tree = tmp_path / "proj"
    for f, s in {"A": HBN_OPT, "B": GRA_OPT, "C": DIA_OPT}.items():
        put(tree / f, s)
    build(tmp_path, tree)
    db = tmp_path / "materials.db"
    assert by_run(db, tree) == {"A/NiO_opt.out": "NiO_A", "B/NiO_opt.out": "NiO_B", "C/NiO_opt.out": "NiO_C"}
    assert formulas(db)["NiO_A"] == "BN"


def test_the_same_opt_output_in_two_folders_is_one_material(tmp_path):
    tree = tmp_path / "proj"
    put(tree / "A", DIA_OPT)
    put(tree / "B", DIA_OPT)
    build(tmp_path, tree)
    db = tmp_path / "materials.db"
    assert set(by_run(db, tree).values()) == {"NiO"} and len(by_run(db, tree)) == 2
    assert list(formulas(db)) == ["NiO"]


def test_an_opt_in_one_folder_and_its_sp_in_another_are_one_material(tmp_path):
    tree = tmp_path / "proj"
    put(tree / "A", DIA_OPT)
    put(tree / "B", DIA_SP, stem="NiO_sp")
    build(tmp_path, tree)
    db = tmp_path / "materials.db"
    assert by_run(db, tree) == {"A/NiO_opt.out": "NiO", "B/NiO_sp.out": "NiO"}


def test_an_opt_and_its_sp_in_one_folder_are_one_material(tmp_path):
    tree = tmp_path / "proj"
    put(tree / "run", DIA_OPT)
    put(tree / "run", DIA_SP, stem="NiO_sp")
    build(tmp_path, tree)
    db = tmp_path / "materials.db"
    assert by_run(db, tree) == {"run/NiO_opt.out": "NiO", "run/NiO_sp.out": "NiO"}


def test_a_magnetic_study_is_one_material_of_three_calculations(tmp_path):
    from test_mag_g_extract import crystal_tree
    crystal_tree(tmp_path)
    build(tmp_path, tmp_path / "setup")
    db = tmp_path / "materials.db"
    rows = q(db, "SELECT material_id FROM calculations")
    assert len(rows) == 3 and {r[0] for r in rows} == {"NiO"}
    assert list(formulas(db)) == ["NiO"]


def _branches(tmp_path):
    """A workflow's first step in MAG-m's branch layout (MAG-SPEC 12.3), built by hand: the study folder
    ``step_001_SP/NiO/`` (the study file, the magnetic CIFs, no job) and one folder per ordering
    ``step_001_SP/NiO_sp_f<i>/`` with its deck, its output, its ``.workflow_metadata.json`` and the pointer."""
    from mace.magnetic import study
    from test_mag_b_study import nio_file, read
    from test_mag_g_extract import CRY_D12, CRY_OUT
    step = tmp_path / "wf" / "step_001_SP"
    src = nio_file(tmp_path)
    st = study.plan(read(src), study.Request(order="antiferromagnetic", cell="2x", pick="AFM-1,AFM-2",
                                             with_fm=True), code="crystal", source=src)
    outs = []
    for i, (entry, _mcif, _folder) in enumerate(study.write(st, study.pick(st), step, name="NiO"), start=1):
        b = step / f"NiO_sp_f{i}"
        b.mkdir()
        shutil.copyfile(CRY_D12, b / f"NiO_sp_f{i}.d12")
        shutil.copyfile(CRY_OUT, b / f"NiO_sp_f{i}.out")
        (b / ".workflow_metadata.json").write_text(
            '{"workflow_id": "wf_1", "step_num": 1, "calc_type": "SP", "material_id": "NiO", '
            '"calc_id": "NiO_SP_f%d"}\n' % i)
        study.point(b, st, entry, study_file="../NiO/magnetic_orderings.json")
        outs.append(b / f"NiO_sp_f{i}.out")
    return step, outs


def test_a_workflow_s_branch_folders_add_no_row_and_are_never_renamed(tmp_path):
    from mace.database.materials import MaterialDatabase
    step, outs = _branches(tmp_path)
    db = tmp_path / "materials.db"
    m = MaterialDatabase(str(db))
    m.create_material(material_id="NiO", formula="NiO", source_file=str(outs[0].with_suffix(".d12")))
    for out in outs:                       # the rows the engine recorded for its branches
        cid = m.create_calculation(material_id="NiO", calc_type="SP", input_file=str(out.with_suffix(".d12")),
                                   work_dir=str(out.parent))
        m.update_calculation_status(cid, "completed", output_file=str(out))
    before = sorted(q(db, "SELECT calc_id, material_id, output_file FROM calculations"))
    names = sorted(p.name for p in step.iterdir())
    build(tmp_path, tmp_path / "wf")
    assert sorted(q(db, "SELECT calc_id, material_id, output_file FROM calculations")) == before
    assert list(formulas(db)) == ["NiO"]
    assert sorted(p.name for p in step.iterdir()) == names == ["NiO", "NiO_sp_f1", "NiO_sp_f2", "NiO_sp_f3"]


def test_unrecorded_branch_folders_are_filed_as_their_workflow_named_them(tmp_path):
    step, outs = _branches(tmp_path)
    build(tmp_path, tmp_path / "wf")
    db = tmp_path / "materials.db"
    assert by_run(db, step) == {f"NiO_sp_f{i}/NiO_sp_f{i}.out": "NiO" for i in (1, 2, 3)}
    assert list(formulas(db)) == ["NiO"]


def test_an_older_build_s_folder_id_is_joined(tmp_path):
    """A database built before 1.2.0 holds ``NiO_run_1`` (the folder with ``_`` kept); a new output of the same
    run in ``run_1/`` joins it (C2N-212), with no material ``NiO`` in the database."""
    tree = tmp_path / "proj"
    put(tree / "run_1", DIA_OPT)
    db = tmp_path / "materials.db"
    build(tmp_path, tree)
    with sqlite3.connect(str(db)) as conn:          # what the build named it before 1.2.0
        for table in ("materials", "calculations", "properties"):
            conn.execute(f"UPDATE {table} SET material_id = 'NiO_run_1' WHERE material_id = 'NiO'")
    put(tree / "run_1", DIA_SP, stem="NiO_sp")
    build(tmp_path, tree)
    assert by_run(db, tree) == {"run_1/NiO_opt.out": "NiO_run_1", "run_1/NiO_sp.out": "NiO_run_1"}
    assert list(formulas(db)) == ["NiO_run_1"]


def test_a_moved_tree_adds_no_material(tmp_path):
    tree = tmp_path / "proj"
    for f, s in {"A": DIA_OPT, "B": GRA_OPT, "C": HBN_OPT}.items():
        put(tree / f, s)
    db = tmp_path / "materials.db"
    build(tmp_path, tree)
    before = sorted(formulas(db).items())
    moved = tmp_path / "elsewhere" / "proj"
    moved.parent.mkdir()
    shutil.move(str(tree), str(moved))
    build(tmp_path, moved)
    assert sorted(formulas(db).items()) == before
    assert {k: v for k, v in by_run(db, moved).items() if not k.startswith("..")} == {
        "A/NiO_opt.out": "NiO_A", "B/NiO_opt.out": "NiO_B", "C/NiO_opt.out": "NiO_C"}


def test_a_run_of_another_structure_that_did_not_complete_is_its_own_material(tmp_path):
    tree = tmp_path / "proj"
    put(tree / "A", DIA_OPT)
    out = put(tree / "B", HBN_OPT)
    text = out.read_text().splitlines(keepends=True)
    cut = next(i for i, line in enumerate(text) if "CYC   1" in line or "CYC   2" in line)
    out.write_text("".join(text[:cut]))              # stopped in its first cycles, without a word
    old = time.time() - 7200
    os.utime(out, (old, old))                       # not written to in the last hour: not running
    build(tmp_path, tree)
    db = tmp_path / "materials.db"
    got = dict(q(db, "SELECT material_id, status FROM calculations"))
    runs = by_run(db, tree)
    assert runs["A/NiO_opt.out"] != runs["B/NiO_opt.out"]
    assert got[runs["B/NiO_opt.out"]] == "failed" and got[runs["A/NiO_opt.out"]] == "completed"
    assert sorted(runs.values()) == ["NiO_A", "NiO_B"]


def test_a_second_build_adds_a_new_structure_under_its_folder_and_renames_nothing(tmp_path):
    tree = tmp_path / "proj"
    for f, s in {"A": DIA_OPT, "B": GRA_OPT, "C": HBN_OPT}.items():
        put(tree / f, s)
    db = tmp_path / "materials.db"
    build(tmp_path, tree)
    first = by_run(db, tree)
    put(tree / "D", PA_OPT)
    p = build(tmp_path, tree)
    runs = by_run(db, tree)
    assert {k: runs[k] for k in first} == first
    assert runs["D/NiO_opt.out"] == "NiO_D"
    assert "recorded as NiO_D" in p.stdout


def test_a_recorded_spolbp_reference_run_keeps_its_material(tmp_path):
    """U6-EH-9 on the folder build: a tracked ``_spolbp_ref`` run filed under ``<X>_disp-SPOLBP`` (a tracked
    route before its ``_pol.d3``) keeps that row: the build never renames a recorded row; the reference rule
    (``spolbp_reference_material``, ahead of the pass) names only runs no row records."""
    from mace.database.materials import MaterialDatabase
    tree = tmp_path / "SPOLBP"
    shutil.copytree(SPOLBP, tree)
    for xz in tree.glob("*.out.xz"):
        xz.with_suffix("").write_bytes(lzma.decompress(xz.read_bytes()))
        xz.unlink()
    db = tmp_path / "materials.db"
    m = MaterialDatabase(str(db))
    ref = tree / "hBN_disp_spolbp_ref.out"
    m.create_material(material_id="hBN_disp-SPOLBP", formula="BN", source_file=str(ref.with_suffix(".d3")))
    cid = m.create_calculation(material_id="hBN_disp-SPOLBP", calc_type="SPOLBP",
                               input_file=str(ref.with_suffix(".d3")), work_dir=str(tree))
    m.update_calculation_status(cid, "completed", output_file=str(ref))
    build(tmp_path, tree)
    runs = by_run(db, tree)
    assert runs["hBN_disp_spolbp_ref.out"] == "hBN_disp-SPOLBP"
    assert len([1 for o in q(db, "SELECT output_file FROM calculations") if o[0] == str(ref)]) == 1


def test_a_new_output_beside_a_completed_row_whose_output_is_gone_is_a_calculation_of_its_own(tmp_path):
    """The folder-and-type join completes a row that waits for its run; a completed row whose output was
    deleted waits for nothing, so another structure's new output in its folder gets its own row."""
    tree = tmp_path / "proj"
    gone = put(tree / "A", DIA_SP, stem="NiO_sp", deck=False)
    db = tmp_path / "materials.db"
    build(tmp_path, tree)
    first = by_run(db, tree)
    gone.unlink()
    put(tree / "A", "3-slab-2d/hBN/SP/hBN_sp", stem="NiO_sp2", deck=False)
    build(tmp_path, tree)
    runs = by_run(db, tree)
    assert runs["A/NiO_sp.out"] == first["A/NiO_sp.out"]
    assert runs["A/NiO_sp2.out"] != runs["A/NiO_sp.out"]
    assert formulas(db)[runs["A/NiO_sp2.out"]] == "BN"
