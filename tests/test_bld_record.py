"""The BuildRecord, replay and variant naming (BUILDER §4, §5; BK30-BK46, BK34a).

Sources of the expected values (VERIFY_RULES V2):
- canonical JSON: stdlib ``json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)``;
- the recipe keys: ``mace.core.structure.RECIPE_KEYS`` (CORE B1); the closed provenance list:
  BUILDER.md BK34 (contract text, listed below);
- versions: ``platform.python_version()``, ``numpy.__version__``, ``mace.__version__``;
- sha256 values: recomputed here with ``hashlib``;
- the 1e-6 Å replay tolerance has NO independent source (a design constant, decision 58,
  contract §4.3): the test reads ``record.EXACT_TOL`` and perturbs by half (same) and twice (different);
- the matcher sweep: the live ``create_material_id_from_file``,
  ``WorkflowEngine.extract_core_material_name``, ``_folder_is_material`` and
  ``find_material_by_similarity`` are the oracles (differential; no number typed in);
- the 50 ``d3`` hashes: found by scanning ``hashlib.sha256`` directly (not ``short_hash``);
- 48 and the grammar: ``core.naming.is_variant_token`` and ``VARIANT_RE`` read from the module;
  41 = 48 - 1 - 6 (BK41/BK43: "-" and six hex digits); k <= 16: BK44;
- the element list: ``mace.codes.schema._SYMBOLS`` (an independent table, differential);
- replay verdicts and license pairs: fake kinds whose answer is known by construction.
"""
import hashlib
import json
import platform
import random
import sys
from pathlib import Path

import pytest

from mace.core.options import OptionSpec
from mace.core.refusal import RefusedError
from mace.core.structure import RECIPE_KEYS, BuildRecord, Structure

FAKE = '''
import random
from mace.builder.base import Built
from mace.core.structure import Structure
def cubic(source, values, *, ctx, seed):
    a = values.get("rec.a", 3.0)
    return Built(structure=Structure(numbers=(6, 8), positions=((0.0, 0.0, 0.0), (a / 2, a / 2, a / 2)),
                                     lattice=((a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a))), summary="cubic")
def seeded(source, values, *, ctx, seed):
    r = random.Random(seed)
    return Built(structure=Structure(numbers=(6,), positions=((r.random(), r.random(), r.random()),),
                                     lattice=((3.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 3.0))))
def resolving(source, values, *, ctx, seed):
    b = cubic(source, values, ctx=ctx, seed=seed)
    ver = values.get("rec.ver") or "v3"
    return Built(structure=b.structure, resolved={} if values.get("rec.ver") else {"rec.ver": ver})
def report(source, values, *, ctx, seed):
    return Built(structure=None, report={"rank": [values.get("rec.a", 3.0)]})
def copy(source, values, *, ctx, seed):
    return Built(structure=source, summary="copy")
def tagged(source, values, *, ctx, seed):
    return Built(structure=cubic(source, values, ctx=ctx, seed=seed).structure,
                 record_fields={"provenance": (("source_license", "CC-BY-NC-4.0"),)})
'''


@pytest.fixture(scope="module", autouse=True)
def fake_module(tmp_path_factory):
    d = tmp_path_factory.mktemp("bldrec")
    (d / "bldfake_rec.py").write_text(FAKE)
    sys.path.insert(0, str(d))
    yield
    sys.path.remove(str(d))
    sys.modules.pop("bldfake_rec", None)


A = OptionSpec(key="rec.a", type="float", default=3.0, scope="builder", units="Å")


def kind(**kw):
    from mace.builder.base import BuilderKind, Placement
    d = dict(id="rec.cubic", title="Cubic", group="cell", fn="bldfake_rec:cubic", produces=(3,), params=(A,),
             placement=Placement("Build"))
    d.update(kw)
    return BuilderKind(**d)


def registry(*kinds):
    from mace import builder
    return builder.Registry(kinds=kinds, setup={})


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# --- BK30-BK34 ----------------------------------------------------------------------------------

BK34 = {"options", "fingerprint", "source_license", "source_id", "source_url", "attribution", "license_tag",
        "acknowledged", "gpu_device", "env", "job", "index", "stored_artifact", "drift"}


def test_recipe_canonical_keys_and_versions():
    import mace
    from mace.builder import record
    k = kind(alias=None)
    built = registry(k).run(k, source=None, values={"rec.a": 4.0})
    rec = built.structure.origin
    assert isinstance(rec, BuildRecord)
    obj = json.loads(rec.recipe)
    assert rec.recipe == canon(obj) and set(obj) <= set(RECIPE_KEYS)
    assert obj["kind"] == "rec.cubic" and obj["params"] == {"rec.a": 4.0} and "seed" not in obj
    assert obj["components"]["python"] == platform.python_version()
    assert obj["components"]["mace"] == mace.__version__
    np = pytest.importorskip("numpy")
    assert obj["components"]["numpy"] == np.__version__
    assert rec.tool == "mace-builder " + mace.__version__ and rec.parent is None and rec.variant is None
    assert rec.modifications == ("rec.cubic: cubic",)
    assert set(record.PROVENANCE_KEYS) == BK34
    assert {k for k, _ in rec.provenance} <= BK34
    from mace.core.identity import structure_fingerprint
    assert dict(rec.provenance)["fingerprint"] == structure_fingerprint(built.structure)


def test_kind_id_recorded_not_alias():
    k = kind(id="rec.arr", alias="recarr", calling="arrays", fn="mace.gui.builders:identity", params=(),
             accepts=(), produces=(3,))
    assert k.alias == "recarr"
    from mace import builder
    assert builder.Registry(kinds=(k,)).get("recarr") is k


def test_unknown_provenance_key_is_a_bug():
    from mace.builder import record
    from mace.builder.base import Built, KindError
    k = kind()
    s = registry(k).run(k, source=None, values={}).structure
    with pytest.raises(KindError, match="BK34"):
        record.make_record(k, Built(structure=s, record_fields={"provenance": (("secret", "x"),)}), {},
                           specs=(A,))


# --- BK32: inputs and hashes -------------------------------------------------------------------

FILE = OptionSpec(key="rec.linker", type="file", scope="builder")
REFS = OptionSpec(key="rec.blocks", type="refs", scope="builder")


def test_bk32_file_hash_from_validation_and_refs_filled(tmp_path):
    from mace.builder import record
    from mace.core.options import ResolvedDefault
    blk = tmp_path / "block.xyz"
    blk.write_text("1\n\nC 0 0 0\n")
    fake_sha = "ab" * 32                       # validation's value is kept, never recomputed
    resolved = {"rec.linker": ResolvedDefault({"path": str(tmp_path / "l.cif"), "sha256": fake_sha}, "user"),
                "rec.blocks": ResolvedDefault(({"path": str(blk)}, {"material_id": "MgO"}), "user")}
    k = kind(params=(FILE, REFS))
    s = Structure(numbers=(6,), positions=((0.0, 0.0, 0.0),), lattice=(None, None, None))
    from mace.builder.base import Built
    rec = record.make_record(k, Built(structure=s), resolved, specs=(FILE, REFS))
    params = rec.recipe_dict()["params"]
    assert params["rec.linker"]["sha256"] == fake_sha
    assert params["rec.blocks"][0]["sha256"] == hashlib.sha256(blk.read_bytes()).hexdigest()
    assert params["rec.blocks"][1] == {"material_id": "MgO"}


def test_bk32_changed_input_refused_on_rebuild(tmp_path):
    from mace.builder import record
    linker = tmp_path / "linker.xyz"
    linker.write_text("1\n\nC 0 0 0\n")
    k = kind(params=(A, REFS))
    r = registry(k)
    built = r.run(k, source=None, values={"rec.blocks": [{"path": str(linker)}]})
    rec = built.structure.origin
    assert record.rebuild(rec, registry=r).verdict == "same"
    linker.write_text("1\n\nN 0 0 0\n")
    rep = record.rebuild(rec, registry=r)
    assert rep.verdict == "refused" and rep.refusals[0].reason == f"the input {linker} changed since the build"
    assert record.exit_code(rep.verdict) == 2


def test_source_input_and_parent(tmp_path):
    from mace.core.identity import structure_fingerprint
    k = kind(id="rec.copy", fn="bldfake_rec:copy", accepts=(3,), params=())
    src = registry(kind()).run(kind(), source=None, values={}).structure
    unsaved = registry(k).run(k, source=src, values={}).structure.origin
    assert unsaved.parent == structure_fingerprint(src)
    assert unsaved.recipe_dict()["inputs"] == [{"fingerprint": structure_fingerprint(src)}]
    p = tmp_path / "MgO.cif"
    p.write_text("data_x\n")
    ref = {"path": str(p), "material_id": "MgO", "frame": -1}
    saved = registry(k).run(k, source=src, values={}, source_ref=ref).structure.origin
    assert saved.parent == "MgO"
    assert saved.recipe_dict()["inputs"] == [{"frame": -1, "material_id": "MgO", "path": str(p),
                                              "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}]
    # the source record's modifications come first
    assert saved.modifications == src.origin.modifications + ("rec.copy: copy",)


# --- BK34a: inherited license pairs -------------------------------------------------------------

def _acknowledged_source(monkeypatch, tmp_path):
    from mace.builder import licenses
    monkeypatch.setenv("MACE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr("mace.utils.license_ack.now_utc", lambda: "2026-11-03T00:00:00Z")
    licenses.acknowledge("epinet", "flag")
    opt = kind(id="topology.fakeepi", group="frameworks", fn="bldfake_rec:tagged", components=("epinet",),
               pool=True, params=())
    monkeypatch.setattr("mace.builder.deps.status", lambda name: (True, ""))
    return registry(opt).run(opt, source=None, values={}).structure


PAIRS = [("license_tag", "(non-commercial)"), ("acknowledged", "epinet 2026-11-03"),
         ("source_license", "CC-BY-NC-4.0")]


def _license_pairs(rec):
    return [p for p in rec.provenance if p[0] in ("license_tag", "acknowledged", "source_license")]


def test_bk34a_a_through_a_default_kind(monkeypatch, tmp_path):
    src = _acknowledged_source(monkeypatch, tmp_path)
    assert sorted(_license_pairs(src.origin)) == sorted(PAIRS)
    k = kind(id="rec.copy", fn="bldfake_rec:copy", accepts=(3,), params=())
    out = registry(k).run(k, source=src, values={}).structure.origin
    assert sorted(_license_pairs(out)) == sorted(PAIRS)
    keys = [p[0] for p in out.provenance]
    assert max(keys.index(x) for x in ("license_tag", "acknowledged", "source_license")) < keys.index("options")
    from mace.builder import record
    rows = record.display_rows(out)
    for key, value in PAIRS:
        assert any(value in r[1] for r in rows)


def test_bk34a_b_sidecar_keeps_pairs(monkeypatch, tmp_path):
    from mace.builder import record
    src = _acknowledged_source(monkeypatch, tmp_path)
    side = record.write_sidecar(tmp_path / "X.cif", src.origin)
    assert side == tmp_path / "X.build.json"
    assert json.loads(side.read_text(encoding="utf-8"))["schema"] == "mace.builder.record/1"
    back = record.read_sidecar(tmp_path / "X.cif")
    assert back == src.origin and sorted(_license_pairs(back)) == sorted(PAIRS)
    # a file input with a sidecar passes its pairs on
    k = kind(params=(A, REFS))
    (tmp_path / "X.cif").write_text("data_x\n")
    out = registry(k).run(k, source=None, values={"rec.blocks": [{"path": str(tmp_path / "X.cif")}]}).structure.origin
    assert sorted(_license_pairs(out)) == sorted(PAIRS)


def test_bk34a_c_material_input_from_db(monkeypatch, tmp_path):
    from mace.database.materials import MaterialDatabase
    src = _acknowledged_source(monkeypatch, tmp_path)
    cif = tmp_path / "base.cif"
    cif.write_text("data_base\n")
    db = MaterialDatabase(str(tmp_path / "materials.db"), ase_db_path=str(tmp_path / "structures.db"))
    db.create_material("EPI1", "C", source_file=str(cif), metadata={"build": src.origin.to_dict(), "build_schema": 1})
    M = OptionSpec(key="rec.base", type="material", scope="builder")
    k = kind(params=(A, M))
    out = registry(k).run(k, source=None, values={"rec.base": "EPI1"}, db=db).structure.origin
    assert sorted(_license_pairs(out)) == sorted(PAIRS)
    assert out.recipe_dict()["params"]["rec.base"] == {"material_id": "EPI1",
                                                       "sha256": hashlib.sha256(cif.read_bytes()).hexdigest()}


def test_bk34a_d_dedup_and_order():
    from mace.builder import record
    r1 = BuildRecord(provenance=(("license_tag", "(non-commercial)"), ("source_license", "A"), ("options", "{}")))
    r2 = BuildRecord(provenance=(("source_license", "B"), ("license_tag", "(non-commercial)")))
    assert record.inherited_pairs([r1, r2, r1]) == [("license_tag", "(non-commercial)"), ("source_license", "A"),
                                                    ("source_license", "B")]


# --- REV-W17 finding 8: one reading of source_file (store.save writes a Builder row db-folder-relative) ---

def test_source_path_reads_rows_as_they_were_written(monkeypatch, tmp_path):
    """Rows as each writer stores them, then the working directory elsewhere: a Builder row resolves
    against the db's folder, a cwd-relative row of ``mace run``/the queue as stored, an absolute one as is;
    the material input's sha256 (``_material``) and ``rebuild``'s check of it find the file from anywhere."""
    from mace.builder import record
    from mace.database.materials import MaterialDatabase
    proj, elsewhere = tmp_path / "proj", tmp_path / "elsewhere"
    (proj / "built").mkdir(parents=True)
    elsewhere.mkdir()
    cif = proj / "built" / "EPI1.cif"
    cif.write_text("data_EPI1\n")
    sha = hashlib.sha256(cif.read_bytes()).hexdigest()
    db = MaterialDatabase(str(proj / "materials.db"), ase_db_path=str(proj / "structures.db"))
    db.create_material("EPI1", "C", source_type="builder", source_file="built/EPI1.cif")   # as store.save
    (elsewhere / "ran.cif").write_text("data_ran\n")
    db.create_material("RAN1", "C", source_type="cif", source_file="ran.cif")               # as mace run
    db.create_material("ABS1", "C", source_type="cif", source_file=str(cif))
    db.create_material("NONE1", "C")
    M = OptionSpec(key="rec.base", type="material", scope="builder")
    k = kind(params=(A, M))
    reg = registry(k)
    monkeypatch.chdir(proj)
    rec = reg.run(k, source=None, values={"rec.base": "EPI1"}, db=db).structure.origin
    assert rec.recipe_dict()["params"]["rec.base"] == {"material_id": "EPI1", "sha256": sha}
    monkeypatch.chdir(elsewhere)
    assert record._material(db, "EPI1")[0] == {"material_id": "EPI1", "sha256": sha}
    assert record.rebuild(rec, registry=reg, db=db).verdict == "same"
    assert record.source_path(db, db.get_material("EPI1")) == cif
    assert record.source_path(db, db.get_material("RAN1")) == Path("ran.cif")
    assert record.source_path(db, db.get_material("ABS1")) == cif
    assert record.source_path(db, db.get_material("NONE1")) is None
    monkeypatch.chdir(tmp_path)                       # the cwd-relative file is not here: the db folder's path
    assert record.source_path(db, db.get_material("RAN1")) == proj / "ran.cif"
    cif.write_text("data_changed\n")
    rep = record.rebuild(rec, registry=reg, db=db)
    assert rep.verdict == "refused" and rep.refusals[0].reason == "the input EPI1 changed since the build"


# --- BK31, X1b-16: Built.resolved ---------------------------------------------------------------

def test_built_resolved_recorded_and_replayed():
    from mace.builder import record
    ver = OptionSpec(key="rec.ver", type="str", default=None, scope="builder")
    k = kind(fn="bldfake_rec:resolving", params=(A, ver))
    r = registry(k)
    rec = r.run(k, source=None, values={}).structure.origin
    assert rec.recipe_dict()["params"] == {"rec.a": 3.0, "rec.ver": "v3"}
    rep = record.rebuild(rec, registry=r)
    assert rep.verdict == "same" and rep.record.recipe_dict()["params"]["rec.ver"] == "v3"


# --- §2.3 seeded rebuild ------------------------------------------------------------------------

def test_seeded_rebuild_same():
    from mace.builder import record
    k = kind(fn="bldfake_rec:seeded", seeded=True, params=())
    r = registry(k)
    built = r.run(k, source=None, values={})
    rec = built.structure.origin
    seed = rec.recipe_dict()["seed"]
    assert built.info["seed"] == seed and "seed" not in rec.recipe_dict()["params"]
    again = r.run(k, source=None, values={"seed": seed})
    assert again.structure.positions == built.structure.positions
    assert record.rebuild(rec, registry=r).verdict == "same"


# --- BK35 sidecar schema -------------------------------------------------------------------------

def test_sidecar_unknown_major_refused(tmp_path):
    from mace.builder import record
    (tmp_path / "Y.build.json").write_text(json.dumps({"schema": "mace.builder.record/2", "record": {}}))
    with pytest.raises(RefusedError, match="mace.builder.record/2"):
        record.read_sidecar(tmp_path / "Y.extxyz")


# --- §4.3, BK37-BK40: replay -----------------------------------------------------------------------

def _shift(s, d):
    """The structure with its first atom moved by ``d`` Å along x (not a rigid motion)."""
    pos = ((s.positions[0][0] + d, s.positions[0][1], s.positions[0][2]),) + s.positions[1:]
    return Structure(numbers=s.numbers, positions=pos, lattice=s.lattice)


def test_exact_tolerance_constant():
    from mace.builder import record
    k = kind()
    r = registry(k)
    built = r.run(k, source=None, values={})
    rec, s = built.structure.origin, built.structure
    tol = record.EXACT_TOL
    rep = record.rebuild(rec, registry=r, compare_with=_shift(s, tol / 2))
    assert rep.verdict == "same" and any("float noise" in n for n in rep.notes)
    rep = record.rebuild(rec, registry=r, compare_with=_shift(s, 2 * tol))
    assert rep.verdict == "different" and record.exit_code("different") == 1


def test_tolerance_class():
    pytest.importorskip("ase")
    from mace.builder import record
    k = kind(replay="tolerance", replay_tol=0.1)
    r = registry(k)
    built = r.run(k, source=None, values={})
    rec, s = built.structure.origin, built.structure
    assert record.rebuild(rec, registry=r, compare_with=_shift(s, 0.05)).verdict == "within_tolerance"
    # after centering, moving one of two atoms by d gives an RMSD of d / 2
    assert record.rebuild(rec, registry=r, compare_with=_shift(s, 0.3)).verdict == "different"
    other = Structure(numbers=(6, 6), positions=s.positions, lattice=s.lattice)
    assert record.rebuild(rec, registry=r, compare_with=other).verdict == "different"


def test_stored_class(tmp_path):
    from mace.builder import record
    k = kind(replay="stored")
    r = registry(k)
    rec = r.run(k, source=None, values={}).structure.origin
    out = tmp_path / "gen.cif"
    out.write_text("data_gen\n")
    rec = BuildRecord(**{**{f: getattr(rec, f) for f in ("tool", "parent", "recipe", "variant", "modifications")},
                         "provenance": rec.provenance + (("stored_artifact",
                                                          hashlib.sha256(out.read_bytes()).hexdigest()),)})
    rep = record.rebuild(rec, registry=r, compare_with=out)
    assert rep.verdict == "stored" and "not reproducible, stored artifact used" in rep.notes
    assert record.exit_code("stored") == 0
    out.write_text("data_changed\n")
    assert record.rebuild(rec, registry=r, compare_with=out).verdict == "different"


def test_report_kind():
    from mace.builder import record
    k = kind(id="screen.fake", group="screen", fn="bldfake_rec:report", produces=())
    r = registry(k)
    built = r.run(k, source=None, values={"rec.a": 2.0})
    rec = built.info["record"]
    assert record.rebuild(rec, registry=r, compare_with={"rank": [2.0]}).verdict == "same"
    assert record.rebuild(rec, registry=r, compare_with={"rank": [3.0]}).verdict == "different"


def test_drift_reported_not_failed(monkeypatch):
    from mace.builder import record
    k = kind(components=("rcsr",), pool=True)   # a bundled component: available without ase (CI main job)
    r = registry(k)
    built = r.run(k, source=None, values={})
    rec = built.structure.origin
    old = rec.recipe_dict()["components"]["rcsr"]
    orig = record.component_version
    monkeypatch.setattr(record, "component_version", lambda name: "9.9.9" if name == "rcsr" else orig(name))
    rep = record.rebuild(rec, registry=r)
    assert rep.drift == (f"rcsr {old} -> 9.9.9",) and rep.verdict == "same"
    rep = record.rebuild(rec, registry=r, compare_with=_shift(built.structure, 1.0))
    assert rep.verdict == "different" and any(n.startswith("different (with drift: rcsr") for n in rep.notes)


def test_unknown_param_refused():
    from mace.builder import record
    k = kind()
    rec = registry(k).run(k, source=None, values={}).structure.origin
    obj = rec.recipe_dict()
    obj["params"]["rec.gone"] = 1
    bad = BuildRecord(tool=rec.tool, recipe=canon(obj), provenance=rec.provenance)
    assert record.rebuild(bad, registry=registry(k)).verdict == "refused"


def test_exit_codes():
    from mace.builder import record
    # BK38: 0 for same, within_tolerance and stored, 1 for different, 2 for refused
    assert [record.exit_code(v) for v in ("same", "within_tolerance", "stored", "different", "refused")] == \
        [0, 0, 0, 1, 2]


# --- BK41-BK46: variant tokens ------------------------------------------------------------------

def test_token_form_and_base_free():
    from mace.builder import naming
    from mace.core import naming as core_naming
    from mace.core.identity import canonical_json
    v = {"site": 3, "group": "NH2"}
    h = hashlib.sha256(canon({"base": "MOF5", "variant": v}).encode()).hexdigest()[:6]
    assert canonical_json({"base": "MOF5", "variant": v}) == canon({"base": "MOF5", "variant": v})
    assert naming.variant_token(v, base="MOF5", readable="NH2x2") == f"NH2x2-{h}"
    assert naming.variant_token(v, base="MOF5") == f"v{h}"
    assert naming.variant_token(v, base="MOF5", readable="MOF5-NH2").startswith("v")    # base in r: dropped
    t = naming.variant_token(v, base="MOF5", readable="x" * 80)
    assert len(t) <= 48 and core_naming.is_variant_token(t) and core_naming.VARIANT_RE.fullmatch(t)
    assert t == "x" * (48 - 1 - 6) + "-" + h


@pytest.mark.parametrize("readable,kept", [
    ("Co25", False), ("Fe", False), ("NaCl", False), ("H2O2", False), ("ab", False), ("my opt", False),
    ("Opt2-x", False), ("thing-pbe0", False), ("pobx", False), ("xbulky", False), ("sod-Zn", True),
    ("NH2x2", True), ("amine", True), ("NaClK", True)])
def test_readable_part_rule(readable, kept):
    from mace.builder import naming
    t = naming.variant_token({"i": 1}, base="B", readable=readable)
    assert (not t.startswith("v") or readable.startswith("v")) == kept, t


def test_element_list_matches_an_independent_table():
    from mace.builder import naming
    from mace.codes import schema
    assert tuple(naming.ELEMENTS) == tuple(schema._SYMBOLS)


def _first_clean_salt(base, variant, prefix):
    k = 0
    while True:
        obj = {"base": base, "variant": variant} if k == 0 else {"base": base, "variant": variant, "salt": k}
        h = hashlib.sha256(canon(obj).encode()).hexdigest()[:6]
        if "d3" not in (prefix + h).casefold():
            return h
        k += 1


def test_whole_token_stop_words_d3():
    from mace.builder import naming
    from mace.database.materials import create_material_id_from_file
    from mace.workflow.engine import WorkflowEngine
    found = []
    i = 0
    while len(found) < 50:                                     # scan sha256 directly for "d3" hashes
        v = {"i": i}
        if "d3" in hashlib.sha256(canon({"base": "MgO", "variant": v}).encode()).hexdigest()[:6]:
            found.append(v)
        i += 1
    for v in found:
        t = naming.variant_token(v, base="MgO")
        assert t == "v" + _first_clean_salt("MgO", v, "v") and "d3" not in t
        long = f"{t}_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_PBE-D3_POB-TZVP-REV2"
        assert WorkflowEngine.extract_core_material_name(None, long) == t
        assert create_material_id_from_file(long + ".d12") == t
        r = naming.variant_token(v, base="MgO", readable="amine")
        assert r == "amine-" + _first_clean_salt("MgO", v, "amine-")


def test_matcher_sweep_20000():
    from mace.builder import naming
    from mace.core.naming import NameParts, format_name, parse_name
    from mace.database.materials import create_material_id_from_file as cm
    from mace.workflow.engine import WorkflowEngine
    ex = lambda s: WorkflowEngine.extract_core_material_name(None, s)
    eng = WorkflowEngine.__new__(WorkflowEngine)
    readables = ("", "NH2x2", "sod-Zn", "amine", "Co25", "Br-swap")
    tokens, prev, used, laddered = [], None, set(), 0
    for i in range(20000):
        # one job's tokens: BK44's ladder keeps them unique case-folded (six hex digits do collide)
        v, base, readable = {"i": i, "g": i % 7}, ("MOF5", "MgO", "ZIF-8")[i % 3], readables[i % len(readables)]
        t = naming.resalt_token(base, v, readable=readable, taken=used)
        laddered += t != naming.variant_token(v, base=base, readable=readable)
        used.add(t.casefold())
        tokens.append(t)
        for form in (f"{t}_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_PBE-D3_POB-TZVP-REV2", f"{t}_opt", f"{t}_sp2",
                     f"{t}_band"):
            assert ex(form) == cm(form + ".d12") == t, form
        # the P8-A2 grammar forms: read through parse_name (create_material_id_from_file's pre-check)
        for parts in (NameParts(material=t, cls="dft", code="crys", calc="opt", method="PBE-D3"),
                      NameParts(material=t, cls="dft", code="qe", calc="sp", method="PBE"),
                      NameParts(material=t, cls="ff", code="lmp", calc="opt", method="UFF")):
            name = format_name(parts).name
            assert cm(name + ".d12") == parse_name(name).material == t       # BK46 round trip
        if i % 97 == 0:
            assert eng._folder_is_material(Path(f"{t}_opt"), t)
            if prev is not None:
                assert not eng._folder_is_material(Path(f"{prev}_opt"), t)
        prev = t
    assert len({t.casefold() for t in tokens}) == len(tokens)
    print(f"[sweep] 20000 tokens, {laddered} resolved by the ladder")


def test_tokens_vs_find_material_by_similarity(tmp_path):
    from mace.builder import naming
    from mace.database.materials import MaterialDatabase, find_material_by_similarity
    bases = ("MgO", "MOF5", "ZIF-8")
    db = MaterialDatabase(str(tmp_path / "materials.db"), ase_db_path=str(tmp_path / "structures.db"))
    for b in bases:
        db.create_material(b, "X")
    tokens = [naming.variant_token({"i": i}, base=bases[i % 3], readable=("", "amine", "sod-Zn")[i % 3])
              for i in range(300)]
    for t in tokens:
        assert find_material_by_similarity(db, t) is None, t           # a base never matches its variants
    for t in tokens[:30]:
        db.create_material(t, "X")
    for b in bases:
        assert find_material_by_similarity(db, b) == b


def test_ladder_resalt_and_refuse():
    from mace.builder import naming
    v, base = {"i": 5}, "MgO"
    t0 = naming.variant_token(v, base=base, readable="amine")
    assert naming.resalt_token(base, v, readable="amine") == t0
    t1 = naming.resalt_token(base, v, readable="amine", taken={t0.casefold()})
    assert t1 == naming.variant_token(v, base=base)                       # drop r first
    t2 = naming.resalt_token(base, v, readable="amine", taken={t0.casefold(), t1.casefold()})
    assert t2 == "v" + hashlib.sha256(canon({"base": base, "variant": v, "salt": 1}).encode()).hexdigest()[:6]
    for existing in ([t0], [t0[:5]], [t0[1:6]], [t1], [t1[:4]]):
        t = naming.resalt_token(base, v, readable="amine", conflicts=existing)
        assert t is not None and naming.matcher_conflicts(t, existing) == []
    every = lambda tok: True
    assert naming.resalt_token(base, v, readable="amine", conflicts=every) is None   # refuse after k = 16
    calls = []
    naming.resalt_token(base, v, conflicts=lambda tok: calls.append(tok) or True)
    assert len(calls) == 1 + 16                                           # the v{h} form, then k = 1 ... 16


def test_none_base_sources_never_share():
    from mace.builder import naming
    from mace.core.identity import structure_fingerprint
    s1 = Structure(numbers=(6,), positions=((0.0, 0.0, 0.0),), lattice=(None, None, None))
    s2 = Structure(numbers=(7,), positions=((0.0, 0.0, 0.0),), lattice=(None, None, None))
    v = {"i": 1}
    assert naming.variant_token(v, base=structure_fingerprint(s1)) != naming.variant_token(
        v, base=structure_fingerprint(s2))


def test_matcher_conflicts_and_aliases():
    from mace.builder import naming
    t = "amine-1a2b3c"
    assert naming.matcher_conflicts(t, ["AMINE-1A2B3C", "amine", "1a2b", "amine-1a2b3c-x", "other"]) == [
        "AMINE-1A2B3C", "amine", "1a2b", "amine-1a2b3c-x"]
    assert naming.matcher_conflicts(t, ["amine_symm_opt"]) == ["amine_symm_opt"]   # _symm/_opt stripped
    alias = "amine-1a2b3"                                   # a material_aliases.alias value (X1b-06)
    assert naming.matcher_conflicts(t, [alias]) == [alias]
    assert naming.matcher_conflicts("v0f9e8a", ["MgO", "MOF5"]) == []


@pytest.mark.parametrize("s", [
    Structure(numbers=(14, 14), positions=((0.0, 0.0, 0.0), (1.3575, 1.3575, 1.3575)),
              lattice=((0.0, 2.715, 2.715), (2.715, 0.0, 2.715), (2.715, 2.715, 0.0))),
    Structure(numbers=(6, 6), positions=((0.0, 0.0, 0.0), (1.42, 0.0, 0.0)),
              lattice=((2.46, 0.0, 0.0), (-1.23, 2.13, 0.0), None)),
    Structure(numbers=(8, 1, 1), positions=((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)),
              lattice=(None, None, None))], ids=("3D", "2D", "0D"))
def test_arrays_adapter_keeps_the_source_frame(s):
    # BK20/CORE I3: the GUI box (GUI_BOX_VACUUM_A) is only for the tool; test.identity returns its source,
    # so the result equals the source within the exact replay tolerance and rebuilds "same"
    pytest.importorskip("ase")
    from mace import builder
    from mace.builder import record
    out = builder.run(builder.get("identity"), source=s, values={})
    assert out.structure.periodicity == s.periodicity
    assert record._approx(out.structure, s, record.EXACT_TOL)
    assert record.rebuild(out.structure.origin, source=s).verdict == "same"
