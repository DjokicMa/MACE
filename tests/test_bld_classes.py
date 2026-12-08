"""Material classes: the JSON document, the project and user libraries, classes found in materials.db and
``apply`` (BUILDER §6.2, BK53-BK56; X1b-21).

Sources of the expected values (VERIFY_RULES V2):
- canonical JSON: stdlib ``json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)``;
- the user library: the live ``mace.utils.license_ack.config_dir()`` under this test's ``MACE_CONFIG_DIR``
  (BUILDER §6.2: ``<config dir>/builder/classes/<name>@<version>.json``);
- the refusal texts: BK53 ("two classes named {name}@{version} differ; rename one"), PB-A3 brief §1.6 ("the
  input {path} changed since the class was saved") and §1.8 (the jobs text); the license refusal: the live
  ``licenses.gate`` (the oracle the rebuild path must reach, X1b-21); R-1 with ``mace.codes.base.lint_reason``;
- sha256 values: recomputed here with ``hashlib``;
- ``jobs.run``: PB-A7's module does not exist before W22 (``phases/PB.md:94``); an in-process stand-in records
  its arguments and returns two candidate records built the way BK66/BK34a say (the job record with
  ``material_class``, the source's license pairs inherited). PB-A7 reruns this file against the real module.
"""
import hashlib
import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from mace.core.identity import canonical_json
from mace.core.options import Constraints, OptionSpec
from mace.core.refusal import RefusedError
from mace.core.structure import BuildRecord, Structure

REPO = Path(__file__).resolve().parents[1]
DIAMOND = REPO / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"

CONFLICT = "two classes named {name}@{version} differ; rename one"
CHANGED = "the input {path} changed since the class was saved"
NOT_YET = "applying a class needs MACE's enumeration jobs, which this version does not have yet"
TAG = "MOF5-linkers@1"

FAKE = '''
from mace.builder.base import Built
from mace.core.structure import Structure
def cubic(source, values, *, ctx, seed):
    a = values.get("cls.a", 3.0)
    return Built(structure=Structure(numbers=(6, 8), positions=((0.0, 0.0, 0.0), (a / 2, a / 2, a / 2)),
                                     lattice=((a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a))), summary="cubic")
def tagged(source, values, *, ctx, seed):
    return Built(structure=cubic(source, values, ctx=ctx, seed=seed).structure,
                 record_fields={"provenance": (("source_license", "CC-BY-NC-4.0"),)})
def enum(source, values, *, ctx, seed):
    for i in range(values.get("enum.n", 2)):
        yield source, {"i": i}
'''


@pytest.fixture(scope="module", autouse=True)
def fake_module(tmp_path_factory):
    d = tmp_path_factory.mktemp("bldcls")
    (d / "bldfake_cls.py").write_text(FAKE)
    sys.path.insert(0, str(d))
    yield
    sys.path.remove(str(d))
    sys.modules.pop("bldfake_cls", None)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for var, sub in (("HOME", "home"), ("XDG_CONFIG_HOME", "xdg-config"), ("MACE_CONFIG_DIR", "mace-config"),
                     ("XDG_DATA_HOME", "xdg-data")):
        (tmp_path / sub).mkdir()
        monkeypatch.setenv(var, str(tmp_path / sub))
    (tmp_path / "proj").mkdir()


@pytest.fixture
def project(tmp_path):
    return tmp_path / "proj"


def classes():
    from mace.builder import classes as c
    return c


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def doc(**kw):
    d = {"schema": "mace.builder.class/1", "name": "MOF5-linkers", "version": 1, "base": {"material_id": "MOF5"},
         "sites": [{"id": "linker", "select": {"kind": "fragment", "smarts": "c1ccc(cc1)C(=O)O"},
                    "allowed": ["NH2", "OH", "F"]}],
         "allowed_modifications": [{"kind": "fragment.attach", "site": "linker", "params": {"bond": 1}}],
         "enumerate": {"kind": "enum.fake", "params": {"enum.n": 2}, "seed": 7}, "notes": "linker swaps, né MOF-5"}
    d.update(kw)
    return d


def reasons(exc_info):
    return [r.reason for r in exc_info.value.refusals]


# --- the fake kinds and the jobs stand-in ------------------------------------------------------------

def kinds():
    from mace.builder.base import BuilderKind, Placement
    cubic = BuilderKind(id="cls.cubic", title="Cubic", group="cell", fn="bldfake_cls:cubic", produces=(3,),
                        params=(OptionSpec(key="cls.a", type="float", default=3.0, scope="builder", units="Å"),),
                        placement=Placement("Build"))
    epi = BuilderKind(id="topology.fakeepi", title="Fake EPINET", group="frameworks", fn="bldfake_cls:tagged",
                      produces=(3,), components=("epinet",), pool=True, placement=Placement("Build"))
    enum = BuilderKind(id="enum.fake", title="Fake groups", group="enumerate", fn="bldfake_cls:enum",
                       accepts=(3,), produces=(3,), enumerates=True, seeded=True, placement=Placement("Build"),
                       params=(OptionSpec(key="enum.n", type="int", default=2, scope="builder",
                                          constraints=Constraints(min=1, max=5), label="Count"),))
    return cubic, epi, enum


@pytest.fixture
def reg():
    from mace import builder
    return builder.Registry(kinds=kinds(), setup={})


def standin(calls, *, with_run=True):
    from mace.builder import record
    m = types.ModuleType("mace.builder.jobs")

    def run(kind, **kw):
        calls.append((kind, kw))
        src = kw["source"].origin
        return [BuildRecord(material_class=kw["material_class"], parent=src.parent if src else None,
                            recipe=canonical_json({"kind": kind.id, "params": kw["values"]}),
                            variant=canonical_json({"i": i}),
                            provenance=tuple(record.inherited_pairs([src])) + (("job", "j1"), ("index", str(i))))
                for i in range(2)]

    if with_run:
        m.run = run
    m.listing = lambda *a, **k: {}
    return m


def install(monkeypatch, module):
    import mace.builder
    monkeypatch.setitem(sys.modules, "mace.builder.jobs", module)
    monkeypatch.delattr(mace.builder, "jobs", raising=False)        # neither lookup path reaches a real module


@pytest.fixture
def jobs(monkeypatch):
    calls = []
    install(monkeypatch, standin(calls))
    return calls


def recipe_of(reg, kind_id, values=None):
    k = reg.get(kind_id)
    return reg.run(k, values=values or {}).info["record"].recipe


# --- (1) the document ---------------------------------------------------------------------------------

def test_round_trip_and_canonical_json():
    c = classes()
    cls = c.MaterialClass.from_dict(doc())
    text = cls.to_json()
    assert text == canon(doc())
    assert c.MaterialClass.from_json(text) == cls
    assert cls.tag == TAG and cls.to_dict() == doc()


@pytest.mark.parametrize("bad", [
    {"schema": "mace.builder.class/2"}, {"schema": "something/1"}, {"name": "two words"}, {"name": "x" * 49},
    {"version": 0}, {"version": "1"}, {"version": True}, {"base": {}},
    {"base": {"material_id": "MOF5", "recipe": "{}"}}, {"base": {"path": "a.cif"}}, {"extra": 1},
    {"enumerate": {"params": {}}}, {"notes": 3}])
def test_bad_documents_refused(bad):
    from mace.codes.base import lint_reason
    with pytest.raises(RefusedError) as exc:
        classes().MaterialClass.from_dict(doc(**bad))
    for text in reasons(exc):
        assert lint_reason(text) == [], text


def test_unknown_major_schema_names_it():
    with pytest.raises(RefusedError) as exc:
        classes().MaterialClass.from_json(canon(doc(schema="mace.builder.class/2")))
    assert "mace.builder.class/2" in reasons(exc)[0] and "mace.builder.class/1" in reasons(exc)[0]
    assert classes().MaterialClass.from_dict(doc(schema="mace.builder.class/1.3")).version == 1   # a minor


# --- (2) libraries, immutability, listing order ----------------------------------------------------------

def test_libraries_immutable_and_listing_order(project):
    from mace.utils import license_ack
    c = classes()
    assert c.project_library(project) == project / ".mace" / "builder" / "classes"
    assert c.user_library() == license_ack.config_dir() / "builder" / "classes"
    assert str(c.user_library()).startswith(str(Path(license_ack.config_dir())))
    v1 = c.MaterialClass.from_dict(doc())
    p = c.save_class(v1, c.project_library(project))
    assert p == project / ".mace" / "builder" / "classes" / "MOF5-linkers@1.json"
    data = p.read_bytes()
    assert json.loads(data) == doc()
    assert c.save_class(v1, c.project_library(project)) == p and p.read_bytes() == data      # a no-op
    other = c.MaterialClass.from_dict(doc(notes="changed"))
    with pytest.raises(RefusedError) as exc:
        c.save_class(other, c.project_library(project))
    assert reasons(exc) == [CONFLICT.format(name="MOF5-linkers", version=1)]
    assert p.read_bytes() == data
    c.save_class(other, c.user_library())                          # the same name@version, other content
    v2 = c.MaterialClass.from_dict(doc(version=2))
    c.save_class(v2, c.user_library())
    c.save_class(c.MaterialClass.from_dict(doc(name="A-first")), c.user_library())
    listing = c.list_classes(project)
    assert [(e.cls.tag, e.source) for e in listing.entries] == [
        ("MOF5-linkers@1", "project"), ("A-first@1", "user"), ("MOF5-linkers@2", "user")]
    assert listing.entries[0].cls == v1                             # the project library wins
    assert [r.reason for r in listing.problems] == [CONFLICT.format(name="MOF5-linkers", version=1)]
    assert listing.entries[0].location == (str(p),)


def test_a_file_whose_name_disagrees_is_reported(project):
    c = classes()
    lib = c.project_library(project)
    lib.mkdir(parents=True)
    (lib / "Other@3.json").write_text(canon(doc()), encoding="utf-8")
    (lib / "broken@1.json").write_text("{", encoding="utf-8")
    listing = c.list_classes(project)
    assert listing.entries == () and len(listing.problems) == 2


# --- (3) BK55: classes found in materials.db ---------------------------------------------------------------

def test_class_found_in_materials_db(project, tmp_path):
    from mace.database.materials import MaterialDatabase
    c = classes()
    cls = c.MaterialClass.from_dict(doc(name="DB-only"))
    dbp = tmp_path / "materials.db"
    db = MaterialDatabase(str(dbp))
    rec = BuildRecord(recipe=canonical_json({"kind": "enum.fake", "params": {}}), material_class=cls.tag)
    for mid in ("M2", "M1"):
        db.create_material(mid, "C", metadata={"build": rec.to_dict(), "build_schema": 1,
                                               "material_class": cls.to_dict()})
    listing = c.list_classes(project, db=dbp)
    assert [(e.cls, e.source, e.location) for e in listing.entries] == [(cls, "db", ("M1", "M2"))]
    assert c.list_classes(project, db=tmp_path / "missing.db").entries == ()
    assert not (tmp_path / "missing.db").exists()


def test_listing_a_db_never_creates_or_migrates_it(project, tmp_path):
    """REV-W17 nit 28: ``list_classes(db=<path>)`` reads through a read-only connection; a database with an
    older schema (only ``materials``) is listed and left byte-for-byte as it was."""
    import sqlite3
    c = classes()
    cls = c.MaterialClass.from_dict(doc(name="Old-db"))
    dbp = tmp_path / "old.db"
    with sqlite3.connect(str(dbp)) as conn:
        conn.execute("CREATE TABLE materials (material_id TEXT PRIMARY KEY, metadata_json TEXT)")
        conn.execute("INSERT INTO materials VALUES (?, ?)", ("OLD1", json.dumps({"material_class": cls.to_dict()})))
        conn.execute("INSERT INTO materials VALUES (?, ?)", ("OLD2", None))
    conn.close()
    before = (dbp.read_bytes(), sorted(p.name for p in tmp_path.iterdir()))
    listing = c.list_classes(project, db=dbp)
    assert [(e.cls, e.source, e.location) for e in listing.entries] == [(cls, "db", ("OLD1",))]
    assert (dbp.read_bytes(), sorted(p.name for p in tmp_path.iterdir())) == before
    empty = tmp_path / "empty.db"
    empty.write_bytes(b"")
    assert c.list_classes(project, db=empty).entries == () and empty.read_bytes() == b""


def test_save_with_a_class_stores_its_json(project, tmp_path):
    pytest.importorskip("ase", reason="writing a CIF needs ase (BK36)")
    from mace import builder
    from mace.builder import store
    from mace.database.materials import MaterialDatabase
    from mace.gui.structures import read_structure
    c = classes()
    cls = c.MaterialClass.from_dict(doc())
    p = read_structure(DIAMOND)          # MACE's reader: the origin-choice-2 CIF has its 8 atoms (ase reads 16)
    s = Structure.from_cell(p["numbers"], p["cart"], p["cell"], pbc=(True, True, True))
    assert len(s.numbers) == 8
    b = builder.run(builder.get("test.identity"), source=s, values={})
    (project / "built").mkdir()
    res = store.save(b.structure, b.info["record"], name="mof5-copy", db=project / "materials.db",
                     folder=project / "built", material_class=cls)
    assert res.refusals == ()
    db = MaterialDatabase(str(project / "materials.db"))
    assert db.get_material_class("mof5-copy") == cls.to_dict()
    assert db.materials_with_class() == [("mof5-copy", cls.to_dict())]
    assert [(e.cls.tag, e.source) for e in c.list_classes(project, db=project / "materials.db").entries] == [
        (TAG, "db")]


# --- (4) apply ------------------------------------------------------------------------------------------

def test_apply_recipe_base_through_rebuild(project, reg, jobs, monkeypatch):
    from mace.builder import record
    c = classes()
    seen = []
    real = record.rebuild

    def spy(rec, **kw):
        out = real(rec, **kw)
        seen.append((rec, out))
        return out

    monkeypatch.setattr(record, "rebuild", spy)
    recipe = recipe_of(reg, "cls.cubic", {"cls.a": 3.5})
    cls = c.MaterialClass.from_dict(doc(base={"recipe": recipe}))
    job = c.apply(cls, project=project, out=project / "job", registry=reg)
    assert len(seen) == 1 and seen[0][0].recipe == recipe
    assert len(jobs) == 1
    kind, kw = jobs[0]
    assert kind.id == "enum.fake" and kw["material_class"] == TAG and kw["out"] == project / "job"
    assert kw["values"] == {"enum.n": 2, "seed": 7}
    assert kw["source"].origin == seen[0][1].record
    assert len(job) == 2 and all(r.material_class == TAG for r in job)


@pytest.mark.parametrize("params, word", [({"enum.n": 99}, "enum.n"), ({"enum.bogus": 1}, "enum.bogus")])
def test_apply_bad_enumerate_refused_before_jobs(project, reg, jobs, params, word):
    c = classes()
    cls = c.MaterialClass.from_dict(doc(base={"recipe": recipe_of(reg, "cls.cubic")},
                                        enumerate={"kind": "enum.fake", "params": params}))
    with pytest.raises(RefusedError) as exc:
        c.apply(cls, project=project, out=project / "job", registry=reg)
    assert any(word in t for t in reasons(exc)) and jobs == []


def test_apply_enumerate_kind_problems(project, reg, jobs):
    c = classes()
    base = {"recipe": recipe_of(reg, "cls.cubic")}
    for block in ({"kind": "cls.cubic", "params": {}}, {"kind": "nope.nothing", "params": {}}):
        with pytest.raises(RefusedError):
            c.apply(c.MaterialClass.from_dict(doc(base=base, enumerate=block)), project=project,
                    out=project / "job", registry=reg)
    with pytest.raises(RefusedError):
        c.apply(c.MaterialClass.from_dict(doc(base=base, enumerate=None)), project=project,
                out=project / "job", registry=reg)
    assert jobs == []


def test_apply_opt_in_recipe_base_needs_the_acknowledgment(project, reg, jobs, monkeypatch):
    from mace.builder import licenses, record
    monkeypatch.setattr("mace.builder.deps.status", lambda name: (True, ""))
    c = classes()
    epi = reg.get("topology.fakeepi")
    recipe = canonical_json({"kind": "topology.fakeepi", "params": {}, "inputs": [], "components": {}})
    cls = c.MaterialClass.from_dict(doc(base={"recipe": recipe}))
    gate = [r.reason for r in licenses.gate(epi)]
    assert gate                                                          # not acknowledged yet
    with pytest.raises(RefusedError) as exc:
        c.apply(cls, project=project, out=project / "job", registry=reg)
    assert reasons(exc) == gate and jobs == []
    monkeypatch.setattr("mace.utils.license_ack.now_utc", lambda: "2026-11-03T00:00:00Z")
    licenses.acknowledge("epinet", "flag")
    job = c.apply(cls, project=project, out=project / "job", registry=reg)
    base_pairs = [p for p in jobs[0][1]["source"].origin.provenance if p[0] in record.LICENSE_KEYS]
    assert ("acknowledged", "epinet 2026-11-03") in base_pairs and ("source_license", "CC-BY-NC-4.0") in base_pairs
    for cand in job:
        assert [p for p in cand.provenance if p[0] in record.LICENSE_KEYS] == base_pairs
        assert cand.material_class == TAG


def test_apply_path_base_changed_refused(project, reg, jobs):
    c = classes()
    (project / "base.cif").write_text("data_base\n")
    cls = c.MaterialClass.from_dict(doc(base={"path": "base.cif",
                                              "sha256": hashlib.sha256(b"data_other\n").hexdigest()}))
    with pytest.raises(RefusedError) as exc:
        c.apply(cls, project=project, out=project / "job", registry=reg)
    assert reasons(exc) == [CHANGED.format(path="base.cif")] and jobs == []


def test_apply_path_base(project, reg, jobs):
    pytest.importorskip("ase", reason="reading the base structure needs ase")
    c = classes()
    data = DIAMOND.read_bytes()
    (project / "base.cif").write_bytes(data)
    cls = c.MaterialClass.from_dict(doc(base={"path": "base.cif", "sha256": hashlib.sha256(data).hexdigest()}))
    c.apply(cls, project=project, out=project / "job", registry=reg)
    kw = jobs[0][1]
    assert kw["source"].periodicity == 3 and kw["source_ref"]["sha256"] == hashlib.sha256(data).hexdigest()


def test_apply_material_base(project, reg, jobs, tmp_path):
    from mace.database.materials import MaterialDatabase
    c = classes()
    cls = c.MaterialClass.from_dict(doc())                              # base: the material MOF5
    with pytest.raises(RefusedError):
        c.apply(cls, project=project, out=project / "job", registry=reg)             # no database given
    dbp = project / "materials.db"
    db = MaterialDatabase(str(dbp))
    with pytest.raises(RefusedError):
        c.apply(cls, project=project, out=project / "job", db=dbp, registry=reg)     # not in it
    assert jobs == []
    pytest.importorskip("ase", reason="reading the base structure needs ase")
    (project / "built").mkdir()
    (project / "built" / "MOF5.cif").write_bytes(DIAMOND.read_bytes())
    db.create_material("MOF5", "C", source_type="builder", source_file="built/MOF5.cif")
    c.apply(cls, project=project, out=project / "job", db=dbp, registry=reg)
    kw = jobs[0][1]
    assert kw["source"].periodicity == 3 and kw["source_ref"]["material_id"] == "MOF5"


def test_apply_material_base_rows_read_as_written(project, reg, jobs, tmp_path, monkeypatch):
    """REV-W17 finding 8: a Builder row resolves against the db's folder from any working directory; a row
    ``mace run`` stored cwd-relative resolves as stored (the db folder holds no such file)."""
    pytest.importorskip("ase", reason="reading the base structure needs ase")
    from mace.database.materials import MaterialDatabase
    c = classes()
    dbp = project / "materials.db"
    db = MaterialDatabase(str(dbp))
    (project / "built").mkdir()
    (project / "built" / "MOF5.cif").write_bytes(DIAMOND.read_bytes())
    db.create_material("MOF5", "C", source_type="builder", source_file="built/MOF5.cif")
    ran = tmp_path / "ran"
    ran.mkdir()
    (ran / "RAN1.cif").write_bytes(DIAMOND.read_bytes())
    db.create_material("RAN1", "C", source_type="cif", source_file="RAN1.cif")
    monkeypatch.chdir(ran)
    for mid in ("MOF5", "RAN1"):
        cls = c.MaterialClass.from_dict(doc(base={"material_id": mid}))
        c.apply(cls, project=project, out=project / "job", db=dbp, registry=reg)
        assert jobs[-1][1]["source"].periodicity == 3 and jobs[-1][1]["source_ref"]["material_id"] == mid


# --- (5) before PB-A7: jobs missing or without run -----------------------------------------------------------

@pytest.mark.parametrize("state", ["missing", "no run"])
def test_apply_without_jobs_run_refused(project, reg, monkeypatch, state):
    from mace.codes.base import lint_reason
    install(monkeypatch, None if state == "missing" else standin([], with_run=False))
    c = classes()
    cls = c.MaterialClass.from_dict(doc(base={"recipe": recipe_of(reg, "cls.cubic")}))
    with pytest.raises(RefusedError) as exc:
        c.apply(cls, project=project, out=project / "job", registry=reg)
    assert reasons(exc) == [NOT_YET] and exc.value.refusals[0].category == "not_yet"
    assert lint_reason(NOT_YET) == []


def test_real_jobs_module_first_then_the_standin(project, reg, monkeypatch):
    import mace.builder
    if importlib.util.find_spec("mace.builder.jobs") is not None:       # the merged tree (PB-A4's jobs.py)
        importlib.import_module("mace.builder.jobs")
        assert getattr(mace.builder, "jobs", None) is not None
    calls = []
    install(monkeypatch, standin(calls))
    c = classes()
    cls = c.MaterialClass.from_dict(doc(base={"recipe": recipe_of(reg, "cls.cubic")}))
    c.apply(cls, project=project, out=project / "job", registry=reg)
    assert len(calls) == 1
