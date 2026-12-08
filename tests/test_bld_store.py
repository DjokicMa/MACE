"""Saving a built structure: file, sidecar and one materials row (BUILDER §6.1, BK45-BK52; X1b-06, X1b-23).

Sources of the expected values (VERIFY_RULES V2):
- schema equality is relative: the ``sqlite_master`` set and ``PRAGMA user_version`` read before and after
  a save (no typed number), whatever PQ-G's migration set;
- the ``WriterBusy`` text: read from ``mace.gui.dbwriters`` (``str(WriterBusy("Database build"))``);
- ``formula``/``space_group``: computed here with ``mace.gui.structures.reduced_formula``/``symmetry`` (the
  BK47 functions); for the 3D case also cross-checked against CRYSTAL's own output for the same structure:
  ``test/CIFs/1_dia_opt_rev1.cif`` and ``test/OPT/1_dia_opt_rev1.out`` line 101,
  `` SPACE GROUP (CENTROSYMMETRIC)        :  F D 3 M`` (skipped without the corpus);
- id round trips: the live ``create_material_id_from_file``, ``WorkflowEngine.extract_core_material_name``,
  ``find_material_by_similarity`` and ``core.naming.parse_name``/``format_name`` are the oracles
  (differential);
- 48 characters: read from ``core.naming.VARIANT_RE``; the salt bound 16: BK44 ("up to k = 16");
- re-salted hashes: recomputed here with ``hashlib`` (BK41/BK44: sha256 of the canonical JSON of
  ``{"base", "variant"[, "salt"]}``, six hex digits);
- the refusal texts: BK45 ("the name {token} would be confused with the material {e} by MACE's name
  matching; choose another name", "this variant is already saved as {id}") and PB-A3 brief §1.3 (the
  grammar text); R-1 is checked with ``mace.codes.base.lint_reason`` (CODES R-1).
"""
import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path

import pytest

from mace.core.identity import canonical_json
from mace.core.structure import BuildRecord, Structure

REPO = Path(__file__).resolve().parents[1]
DIAMOND = REPO / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
HBN = REPO / "examples" / "suite" / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"
CORPUS_CIF = REPO / "test" / "CIFs" / "1_dia_opt_rev1.cif"
CORPUS_OUT = REPO / "test" / "OPT" / "1_dia_opt_rev1.out"

CONFUSED = "the name {token} would be confused with the material {e} by MACE's name matching; choose another name"
DUPLICATE = "this variant is already saved as {id}"
GRAMMAR = "a material name uses letters, digits and '-' only and has at most 48 characters"
MAX_SALT = 16                                       # BK44


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """HOME, the config and data dirs under tmp_path: the user class library and the asset folder never
    touch the real ones."""
    for var, sub in (("HOME", "home"), ("XDG_CONFIG_HOME", "xdg-config"), ("MACE_CONFIG_DIR", "mace-config"),
                     ("XDG_DATA_HOME", "xdg-data")):
        (tmp_path / sub).mkdir()
        monkeypatch.setenv(var, str(tmp_path / sub))
    cwd_db = Path.cwd() / "structures.db"
    before = cwd_db.exists()
    yield
    assert cwd_db.exists() == before, "a structures.db appeared in the working directory"


@pytest.fixture
def needs_ase():
    pytest.importorskip("ase", reason="writing a CIF/extxyz and the space group need ase (BK36, BK47)")


@pytest.fixture
def place(tmp_path):
    d = tmp_path / "proj"
    (d / "built").mkdir(parents=True)
    return d / "materials.db", d / "built"


def store():
    from mace.builder import store as s
    return s


def mdb(path):
    from mace.database.materials import MaterialDatabase
    return MaterialDatabase(str(path))              # as MACE opens it (the default ase_db_path, never used)


def rec(kind="cell.supercell", params=None, *, parent=None, variant=None, provenance=()):
    recipe = canonical_json({"kind": kind, "params": params or {}, "inputs": [], "components": {}})
    return BuildRecord(recipe=recipe, parent=parent, variant=canonical_json(variant) if variant else None,
                       provenance=tuple(provenance), tool="test", modifications=(kind,))


TINY = Structure(numbers=(6,), positions=((0.0, 0.0, 0.0),), lattice=(None, None, None))


def state(db):
    with sqlite3.connect(str(db)) as c:
        tables = sorted(c.execute("SELECT type, name FROM sqlite_master").fetchall())
        return tables, c.execute("PRAGMA user_version").fetchone()[0]


def rows(db):
    if not Path(db).exists():
        return []
    with sqlite3.connect(str(db)) as c:
        return [r[0] for r in c.execute("SELECT material_id FROM materials ORDER BY material_id")]


def files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in Path(folder).rglob("*"))


def reasons(refusals):
    return [r.reason for r in refusals]


def read(path, pbc):
    """MACE's own reader (the GUI's: an origin-choice-2 CIF expands as cif2d12 does, so the suite diamond
    has its 8 atoms, not ase's 16), with the periodicity the case gives."""
    from mace.gui.structures import read_structure
    p = read_structure(Path(path))
    return Structure.from_cell(p["numbers"], p["cart"], [row if f else None for row, f in zip(p["cell"], pbc)],
                               pbc=pbc)


def built(kind_id, source, values=None):
    from mace import builder
    b = builder.run(builder.get(kind_id), source=source, values=values or {})
    return b.structure, b.info["record"]


def clean_variant(base, readable="amine"):
    """A variant whose first tokens hold no 'd3' (BK43 would re-salt them): the expected tokens below are
    then the plain hashes, recomputed with hashlib."""
    for i in range(1000):
        v = {"site": i, "group": "NH2"}
        hs = ["v" + sha6({"base": base, "variant": v})] + ["v" + sha6({"base": base, "variant": v, "salt": k})
                                                          for k in (1, 2)]
        if not any("d3" in h for h in hs + [f"{readable}-{hs[0][1:]}"]):
            return v, hs
    raise AssertionError("no clean variant")


def sha6(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()[:6]


# --- BK52: what a save writes -----------------------------------------------------------------------

def test_bk52_one_row_each_no_schema_change_no_structures_db(needs_ase, place, tmp_path):
    from mace.core.dimensionality import DIM_LABELS
    from mace.gui.structures import reduced_formula, symmetry
    db, folder = place
    mdb(db)                                          # a fresh database, created as MACE creates it
    before = state(db)
    for path, pbc, ext in ((DIAMOND, (True, True, True), ".cif"), (HBN, (True, True, False), ".extxyz")):
        s, r = built("test.identity", read(path, pbc))
        n = len(rows(db))
        res = store().save(s, r, name=None if ext == ".cif" else "hBN-layer", db=db, folder=folder)
        assert res.refusals == ()
        assert len(rows(db)) == n + 1
        assert res.path == folder / f"{res.material_id}{ext}" and res.path.is_file()
        assert res.sidecar == folder / f"{res.material_id}.build.json" and res.sidecar.is_file()
        m = mdb(db)
        row = m.get_material(res.material_id)
        assert row["source_type"] == "builder"
        assert row["source_file"] == f"built/{res.material_id}{ext}"       # relative to the db's folder
        assert m.get_build_record(res.material_id).to_dict() == r.to_dict()  # through the P8-E seam
        assert row["formula"] == reduced_formula(s.numbers)[0]
        assert row["dimensionality"] == DIM_LABELS[s.periodicity]
        atoms = s.to_ase()
        if ext == ".cif":
            assert row["space_group"] == symmetry(atoms.cell[:], atoms.get_scaled_positions(wrap=False),
                                                  atoms.numbers, s.pbc)["number"]
        else:
            import ase.io
            assert row["space_group"] is None
            back = ase.io.read(str(res.path))
            assert tuple(bool(x) for x in back.pbc) == pbc                 # BK36: the file keeps pbc
        from mace.builder import record
        assert record.read_sidecar(res.path) == r
    assert state(db) == before
    assert list(tmp_path.rglob("structures.db")) == []


def test_space_group_cross_checked_against_crystal(needs_ase, place):
    if not (CORPUS_CIF.is_file() and CORPUS_OUT.is_file()):
        pytest.skip("the test/ corpus is not present")
    from mace.gui.structures import symmetry
    db, folder = place
    s, r = built("test.identity", read(CORPUS_CIF, (True, True, True)))
    res = store().save(s, r, name="dia-check", db=db, folder=folder)
    atoms = s.to_ase()
    sym = symmetry(atoms.cell[:], atoms.get_scaled_positions(wrap=False), atoms.numbers, s.pbc)
    assert mdb(db).get_material(res.material_id)["space_group"] == sym["number"]
    line = next(x for x in CORPUS_OUT.read_text(errors="replace").splitlines() if "SPACE GROUP" in x)
    norm = lambda t: re.sub(r"[\s-]", "", t).upper()                           # noqa: E731
    assert norm(line.split(":", 1)[1]) == norm(sym["international"])        # "F D 3 M" == "Fd-3m"


# --- BK48: a race at the INSERT -----------------------------------------------------------------------

def test_bk48_forced_race_removes_the_files(needs_ase, place, monkeypatch):
    db, folder = place
    mdb(db).create_material("taken-one", "C")
    s, r = built("test.identity", read(DIAMOND, (True, True, True)))
    expected = reasons(store().check_name("taken-one", db=db, folder=folder))
    assert expected
    monkeypatch.setattr(store(), "check_name", lambda token, *, db, folder: [])
    res = store().save(s, r, name="taken-one", db=db, folder=folder)
    assert (res.material_id, res.path, res.sidecar) == (None, None, None)
    assert reasons(res.refusals) == expected
    assert files(folder) == [] and rows(db) == ["taken-one"]


def test_a_sidecar_made_after_check_name_is_kept(needs_ase, place, monkeypatch):
    """REV-W17 nit 25: a ``<id>.build.json`` another process made after ``check_name`` is neither replaced
    nor deleted; the save is refused with TAKEN_FILE and leaves no file or row of its own."""
    db, folder = place
    mdb(db)
    s, r = built("test.identity", read(DIAMOND, (True, True, True)))
    theirs = folder / "side-race.build.json"
    real = store().check_name

    def racing(token, *, db, folder):
        out = real(token, db=db, folder=folder)
        theirs.write_text("theirs\n")
        return out
    monkeypatch.setattr(store(), "check_name", racing)
    res = store().save(s, r, name="side-race", db=db, folder=folder)
    assert (res.material_id, res.path, res.sidecar) == (None, None, None)
    assert reasons(res.refusals) == [store().TAKEN_FILE.format(token="side-race", file=theirs.name)]
    assert files(folder) == [theirs.name] and theirs.read_text() == "theirs\n" and rows(db) == []


# --- BK49: the writer lock --------------------------------------------------------------------------

def test_bk49_writer_busy_propagates_before_anything(place):
    from mace.gui import dbwriters
    db, folder = place
    with dbwriters.holding(db, "Database build"):
        with pytest.raises(dbwriters.WriterBusy) as exc:
            store().save(TINY, rec(), name="locked", db=db, folder=folder,
                         lock=dbwriters.holding(db, "Builder save"))
    assert str(exc.value) == str(dbwriters.WriterBusy("Database build"))
    assert "Database build" in str(exc.value)
    assert files(folder) == [] and not db.exists()
    assert dbwriters.owner(db) is None


# --- BK45: check_name ----------------------------------------------------------------------------------

def test_bk45_check_name_each_conflict(place):
    db, folder = place
    m = mdb(db)
    for mid in ("MOF5", "Cu2O_symm"):
        m.create_material(mid, "X")
    m.add_material_alias("MOF5-old", "MOF5")                 # materials.py's alias writer (X1b-06)
    (folder / "old").mkdir()
    (folder / "old" / "Graphite.extxyz").write_text("x")
    elsewhere = folder.parent / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "Hidden.cif").write_text("x")
    (folder / "link").symlink_to(elsewhere, target_is_directory=True)
    st = store()
    check = lambda t: reasons(st.check_name(t, db=db, folder=folder))       # noqa: E731
    assert check("mof5") == [st.TAKEN_ID.format(token="mof5", e="MOF5")]
    assert check("mof5-OLD") == [st.TAKEN_ALIAS.format(token="mof5-OLD", alias="MOF5-old", e="MOF5")]
    assert check("graphite") == [st.TAKEN_FILE.format(token="graphite", file="old/Graphite.extxyz")]
    assert check("Cu2O-1") == [CONFUSED.format(token="Cu2O-1", e="Cu2O_symm")]             # prefix
    assert check("OF5") == [CONFUSED.format(token="OF5", e="MOF5"), CONFUSED.format(token="OF5", e="MOF5-old")]
    assert check("hidden") == []                                    # a symlinked folder is not followed
    assert check("ZnO") == []
    assert st.TAKEN_ID.format(token="a", e="b") != CONFUSED.format(token="a", e="b")
    from mace.codes.base import lint_reason
    for t in ("mof5", "mof5-OLD", "graphite", "Cu2O-1", "OF5"):
        for text in check(t):
            assert lint_reason(text) == [], text


def test_check_name_skips_hidden_folders(place):
    """REV-W17 nit 26: files in hidden (dot) folders are not names (a ``.git/HEAD`` never refuses HEAD)."""
    db, folder = place
    (folder / ".git" / "refs").mkdir(parents=True)
    (folder / ".git" / "HEAD").write_text("x")
    (folder / ".git" / "refs" / "Config.cif").write_text("x")
    (folder / "shown").mkdir()
    (folder / "shown" / "Seen.cif").write_text("x")
    st = store()
    assert st.check_name("HEAD", db=db, folder=folder) == []
    assert st.check_name("config", db=db, folder=folder) == []
    assert reasons(st.check_name("seen", db=db, folder=folder)) == [
        st.TAKEN_FILE.format(token="seen", file="shown/Seen.cif")]


def test_check_name_on_a_missing_db_creates_nothing(place):
    db, folder = place
    before = files(db.parent)
    assert store().check_name("anything", db=db, folder=folder) == []
    assert not db.exists() and files(db.parent) == before


# --- BK48 / X1b-23: the id of a save -----------------------------------------------------------------------

def test_default_ids():
    # the expected ids are the contract's examples: BK48/X1b-23 ("cod-1000041", "tube-6-6") and PB-A3 brief
    # §1.3 (c) ("supercell-2-2-2", "at most six numbers")
    st = store()
    assert st.default_id(rec("fetch.cod", provenance=(("source_id", "cod:1000041"),))) == "cod-1000041"
    diag = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    assert st.default_id(rec("cell.supercell", {"supercell.matrix": diag})) == "supercell-2-2-2"
    assert st.default_id(rec("nano.tube", {"tube.n": 6, "tube.m": 6, "tube.cells": 1.5})) == "tube-6-6"
    seven = {f"x.n{i}": i + 1 for i in range(7)}
    assert st.default_id(rec("x.tube", seven)) == "tube-1-2-3-4-5-6"        # at most six numbers
    from mace.builder import naming
    # "slab" and "opt" are BK43 stop words (TECH_SEGMENTS): the readable default fails, v{h} is used
    for r in (rec("cell.slab", {"slab.hkl": [0, 0, 1], "slab.layers": 5, "slab.symmetric": False},
                  parent="MgO"), rec("x.opt", {}, parent="MgO")):
        assert st.default_id(r) == naming.variant_token(r.recipe_dict(), base="MgO")
        assert re.fullmatch(r"v[0-9a-f]{6}", st.default_id(r))


def test_default_id_save_then_the_same_build_again(needs_ase, place):
    db, folder = place
    s, r = built("cell.supercell", read(DIAMOND, (True, True, True)),
                 {"supercell.matrix": ((2, 0, 0), (0, 2, 0), (0, 0, 2))})
    first = store().save(s, r, db=db, folder=folder)
    assert first.material_id == "supercell-2-2-2" and first.refusals == ()
    again = store().save(s, r, db=db, folder=folder)
    assert again.material_id is None
    assert reasons(again.refusals) == [store().TAKEN_ID.format(token="supercell-2-2-2", e="supercell-2-2-2"),
                                       store().TAKEN_FILE.format(token="supercell-2-2-2",
                                                                 file="supercell-2-2-2.build.json")]
    assert rows(db) == ["supercell-2-2-2"] and files(folder) == ["supercell-2-2-2.build.json", "supercell-2-2-2.cif"]


def test_candidate_tokens_and_the_ladder(place, monkeypatch):
    from mace.builder import naming
    db, folder = place
    base = "MgO"
    v, (h0, h1, h2) = clean_variant(base)
    r = rec("enum.groups", {"enum.n": 2}, parent=base, variant=v)
    st = store()
    job_token = naming.variant_token(v, base=base, readable="amine")
    assert job_token == f"amine-{h0[1:]}"
    assert st._choose_id(r, None, db=db, folder=folder) == (h0, [])          # no readable: v{h}
    assert st._choose_id(r, job_token, db=db, folder=folder) == (job_token, [])   # the job's BK41 token
    (folder / f"{job_token}.cif").write_text("x")
    assert st._choose_id(r, job_token, db=db, folder=folder) == (h0, [])     # drop r first
    (folder / f"{h0}.cif").write_text("x")
    assert st._choose_id(r, job_token, db=db, folder=folder) == (h1, [])     # then re-salt k = 1
    (folder / f"{h1}.extxyz").write_text("x")
    assert st._choose_id(r, None, db=db, folder=folder) == (h2, [])
    tried = []
    real = st._conflicts
    monkeypatch.setattr(st, "_conflicts", lambda tok, ex: tried.append(tok) or real(tok, ex) or ["forced"])
    token, refusals = st._choose_id(r, job_token, db=db, folder=folder)
    assert token is None and reasons(refusals) == [st.LADDER.format(token=job_token, n=MAX_SALT)]
    # the token, then v{h} and k = 1 ... 16, skipping a hash BK43 re-salts (a 'd3' in it)
    ladder = ["v" + sha6({"base": base, "variant": v, **({"salt": k} if k else {})}) for k in range(MAX_SALT + 1)]
    assert tried == [job_token] + [h for h in ladder if "d3" not in h]
    # a user name on a candidate is a user name: refused, never re-salted
    (folder / "my-pick.cif").write_text("x")
    monkeypatch.setattr(st, "_conflicts", real)
    res = st.save(TINY, r, name="my-pick", db=db, folder=folder)
    assert res.material_id is None and reasons(res.refusals) == [st.TAKEN_FILE.format(token="my-pick",
                                                                                     file="my-pick.cif")]


def test_duplicate_variant_refused(place):
    db, folder = place
    base = "MgO"
    v, (h0, h1, _) = clean_variant(base)
    r = rec("enum.groups", {"enum.n": 2}, parent=base, variant=v)
    m = mdb(db)
    m.create_material(h0, "C", metadata={"build": rec("enum.groups", parent="ZnO", variant=v).to_dict(),
                                         "build_schema": 1})
    assert store()._choose_id(r, None, db=db, folder=folder) == (h1, [])   # another base: only a name clash
    m.create_material(h1, "C", metadata={"build": r.to_dict(), "build_schema": 1})
    token, refusals = store()._choose_id(r, None, db=db, folder=folder)
    assert token is None and reasons(refusals) == [DUPLICATE.format(id=h1)]
    # saved before under its job's readable token: still the same variant
    from mace.builder import naming
    v2 = {**v, "group": "OH"}
    r2 = rec("enum.groups", {"enum.n": 2}, parent=base, variant=v2)
    job_token = naming.variant_token(v2, base=base, readable="hydroxy")
    m.create_material(job_token, "C", metadata={"build": r2.to_dict(), "build_schema": 1})
    token, refusals = store()._choose_id(r2, None, db=db, folder=folder)
    assert token is None and reasons(refusals) == [DUPLICATE.format(id=job_token)]


def test_duplicate_save_twice(needs_ase, place):
    db, folder = place
    s, _ = built("test.identity", read(DIAMOND, (True, True, True)))
    v, (h0, _, _) = clean_variant("MgO")
    r = rec("enum.groups", {"enum.n": 2}, parent="MgO", variant=v)
    assert store().save(s, r, db=db, folder=folder).material_id == h0
    again = store().save(s, r, db=db, folder=folder)
    assert again.material_id is None and reasons(again.refusals) == [DUPLICATE.format(id=h0)]


# --- BK46: every saved id reads back through MACE's matchers ------------------------------------------------

def test_saved_ids_round_trip(needs_ase, place):
    from mace.builder import naming
    from mace.core.naming import NameParts, format_name, parse_name
    from mace.database.materials import create_material_id_from_file, find_material_by_similarity
    from mace.workflow.engine import WorkflowEngine
    db, folder = place
    s, _ = built("test.identity", read(DIAMOND, (True, True, True)))
    v, _ = clean_variant("MgO")
    records = [(rec("fetch.cod", provenance=(("source_id", "cod:1000041"),)), None),
               (rec("cell.supercell", {"supercell.matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]}), None),
               (rec("enum.groups", {"enum.n": 2}, parent="MgO", variant=v), None),
               (rec("enum.groups", {"enum.n": 3}, parent="MgO", variant={"site": "x", "group": "OH"}),
                naming.variant_token({"site": "x", "group": "OH"}, base="MgO", readable="sod-Zn")),
               (rec("cell.supercell", {"supercell.matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 3]]}), "my-ZnO-cut")]
    ids = []
    for r, name in records:
        res = store().save(s, r, name=name, db=db, folder=folder)
        assert res.refusals == (), reasons(res.refusals)
        ids.append(res.material_id)
    assert ids[:2] == ["cod-1000041", "supercell-2-2-2"] and ids[-1] == "my-ZnO-cut"
    m = mdb(db)
    for mid in ids:
        legacy = f"{mid}_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_PBE-D3_POB-TZVP-REV2"
        assert create_material_id_from_file(legacy + ".d12") == mid
        assert WorkflowEngine.extract_core_material_name(None, legacy) == mid
        name = format_name(NameParts(material=mid, cls="dft", code="crys", calc="opt", method="PBE-D3")).name
        assert parse_name(name).material == mid
        assert find_material_by_similarity(m, mid) == mid


def test_without_ase_a_refusal_and_nothing_written(place, monkeypatch):
    from mace.builder import deps
    db, folder = place
    missing = deps.MISSING_PACKAGE.format(kind="{kind}", package="ase", hint="pip install ase")
    monkeypatch.setattr(deps, "status", lambda name: (False, missing) if name == "ase" else (True, ""))
    res = store().save(TINY, rec(), name="no-ase", db=db, folder=folder)
    assert res.material_id is None
    assert reasons(res.refusals) == [deps.refusal("ase", "Saving a built structure").reason]
    assert res.refusals[0].category == "build" and files(folder) == [] and not db.exists()


def test_user_name_grammar_and_folder(place):
    from mace.core.naming import VARIANT_RE
    from mace.codes.base import lint_reason
    db, folder = place
    limit = int(re.search(r"\{1,(\d+)\}", VARIANT_RE.pattern).group(1))
    assert store().GRAMMAR == GRAMMAR and str(limit) in GRAMMAR
    for bad in ("two words", "a_b", "x" * (limit + 1), "", "Zn.O"):
        res = store().save(TINY, rec(), name=bad, db=db, folder=folder)
        assert (res.material_id, res.path) == (None, None)
        assert reasons(res.refusals) == [GRAMMAR]
    assert lint_reason(GRAMMAR) == []
    missing = folder / "nope"
    res = store().save(TINY, rec(), name="fine", db=db, folder=missing)
    assert res.material_id is None and len(res.refusals) == 1 and str(missing) in res.refusals[0].reason
    assert files(folder) == [] and not db.exists()
    for text in (store().LADDER.format(token="amine-1a2b3c", n=MAX_SALT), DUPLICATE.format(id="v1a2b3c"),
                 CONFUSED.format(token="a", e="b"), res.refusals[0].reason):
        assert lint_reason(text) == [], text


def test_nanotube_ids_name_their_chirality(needs_ase, place):
    """REVIEW-P1-A M4 (FIX-P1): the default id holds the tube's chiral indices (n, m) and its length in cells, in
    the kind's spec order: an armchair (6, 6) is ``tube-6-6-1``, a zigzag (7, 0) ``tube-7-0-1`` (the tube.kind help:
    "Armchair uses m = n, zigzag m = 0"; BK48's form, ``<prefix>-<integers>``), and a chiral (7, 1) saves after the
    (7, 0) without being taken for it."""
    db, folder = place
    expect = [({"tube.n": 6, "tube.kind": "armchair"}, "tube-6-6-1"),
              ({"tube.n": 7, "tube.kind": "zigzag"}, "tube-7-0-1"),
              ({"tube.n": 7, "tube.kind": "chiral", "tube.m": 1}, "tube-7-1-1")]
    for values, want in expect:
        s, r = built("nano.tube", None, values)
        assert store().default_id(r) == want, (values, store().default_id(r))
    for values, want in expect[1:]:
        s, r = built("nano.tube", None, values)
        res = store().save(s, r, db=db, folder=folder)
        assert res.refusals == () and res.material_id == want, reasons(res.refusals)
    assert rows(db) == ["tube-7-0-1", "tube-7-1-1"]


def test_nanotube_recipe_records_its_m(needs_ase):
    """F2-12 (BK31; REVIEW-FIX-P1-BC): the m the tube's type resolves (the tube.kind help: "Armchair uses m = n,
    zigzag m = 0") is in recipe["params"], where the default id reads it; the record rebuilds to the same tube (the
    stored m of an armchair tube is the kind's to resolve again, not a value the hidden-field rule refuses); a
    record saved before keeps its id."""
    from mace.builder import record
    for values, m, want in (({"tube.n": 6, "tube.kind": "armchair"}, 6, "tube-6-6-1"),
                            ({"tube.n": 7, "tube.kind": "zigzag"}, 0, "tube-7-0-1"),
                            ({"tube.n": 7, "tube.kind": "chiral", "tube.m": 1}, 1, "tube-7-1-1")):
        s, r = built("nano.tube", None, values)
        params = r.recipe_dict()["params"]
        assert (params["tube.n"], params["tube.m"]) == (values["tube.n"], m), params
        assert store().default_id(r) == want
        report = record.rebuild(r)
        assert report.verdict == "same", (values, report)
    old = rec("nano.tube", {"tube.n": 6, "tube.kind": "armchair", "tube.length": 1})
    assert store().default_id(old) == "tube-6-6-1"
