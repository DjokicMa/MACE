"""The Builder registry (BUILDER §1-§3, §11, BK1-BK29, BK73, BK80-BK83, BK102, BK103, BK109).

Sources of the expected values (VERIFY_RULES V2):
- the allowed-import set: measured by ``python -X importtime`` in a fresh interpreter with the
  harness of tests/test_startup_imports.py (``parse_importtime``/``classify``, imported, no copy);
- R-1 (one sentence, no trailing period, <= 200 characters): ``mace.codes.base.lint_reason``,
  the code's own CODES R-1 lint (read, not copied);
- ``jobs.max_candidates`` default 10,000 and min 1: decision 47 (SPEC_1_1_7.md, "default
  10,000, configurable");
- the Builder tool arguments: ``mace.codes.schema._BUILDER_RESERVED`` (CODES S1, differential);
- GPU default "0" and MACE_GUI_GPU: BK73 / decision 48, the GUI path equal to the live
  ``mace.gui.resources.gpu_device`` (differential);
- everything else is structural (rule ids) with fake kinds whose answer is known by construction.
No ase is imported by this file (main CI job).
"""
import argparse
import ast
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from mace.core.options import Constraints, OptionSpec
from mace.core.refusal import NEEDS_ACK, RefusedError
from mace.core.selection import OfferContext, PartialSelection
from mace.core.structure import Structure

REPO = Path(__file__).resolve().parents[1]
BUILDER = REPO / "mace" / "builder"

_spec = importlib.util.spec_from_file_location("_bld_startup_harness", REPO / "tests" / "test_startup_imports.py")
_harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_harness)
parse_importtime, classify, bare_names = _harness.parse_importtime, _harness.classify, _harness.bare_names

FAKE_FNS = '''
from mace.builder.base import Built
from mace.core.structure import Structure
SEEN = {}
def arrays_echo(ctx=None, cell=None, frac=None, numbers=None, pbc=(True, True, True), **kw):
    SEEN.clear(); SEEN.update(kw)
    return {"cell": [[3.0, 0, 0], [0, 3.0, 0], [0, 0, 3.0]], "frac": [[0.0, 0.0, 0.0]], "numbers": [6],
            "pbc": [True, True, True], "summary": "one atom"}
def arrays_strict(ctx=None, cell=None, frac=None, numbers=None, pbc=None, hkl=None):
    SEEN.clear(); SEEN["hkl"] = hkl
    return {"cell": [[3.0, 0, 0], [0, 3.0, 0], [0, 0, 3.0]], "frac": [[0.0, 0.0, 0.0]], "numbers": [6],
            "pbc": [True, True, True]}
def arrays_refuse(ctx=None, **kw):
    raise ValueError("layers: 1 to 200")
def one(source, values, *, ctx, seed):
    return Built(structure=Structure(numbers=(6,), positions=((0.0, 0.0, 0.0),),
                                     lattice=((3.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 3.0))), summary="C")
def molecule(source, values, *, ctx, seed):
    return Built(structure=Structure(numbers=(6,), positions=((0.0, 0.0, 0.0),), lattice=(None, None, None)))
def finish(result, record, *, db, lock):
    return {"ok": True}
'''


@pytest.fixture(scope="module")
def fns(tmp_path_factory):
    d = tmp_path_factory.mktemp("bldfns")
    (d / "bldfake_fns.py").write_text(FAKE_FNS)
    sys.path.insert(0, str(d))
    import bldfake_fns
    yield bldfake_fns
    sys.path.remove(str(d))
    sys.modules.pop("bldfake_fns", None)


def mk(**kw):
    from mace.builder.base import BuilderKind, Placement
    d = dict(id="fake.one", title="Fake one", group="cell", fn="bldfake_fns:one", produces=(3,),
             placement=Placement("Build"))
    d.update(kw)
    return BuilderKind(**d)


def reg(*kinds, setup=None):
    from mace import builder
    return builder.Registry(kinds=kinds, setup=setup or {})


# --- BK2-BK5: imports ----------------------------------------------------------------------------

def _builder_modules():
    out = []
    for p in sorted(BUILDER.rglob("*.py")):
        parts = list(p.relative_to(REPO).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        out.append((".".join(parts), p))
    return out


def _is_area(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return any(isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "BUILDER_AREA" for t in n.targets)
               and getattr(n.value, "value", None) is True for n in tree.body)


GUARDED = [m for m, p in _builder_modules() if not _is_area(p)]


def _allowed_name(name):
    # BK2: mace.core.* with mace.constants (the zero-import literal module mace.core.units reads, CORE §6 U1,
    # which tests/test_startup_imports.py allows every guarded module the same way)
    return (name == "mace.utils" or name == "mace.utils.license_ack" or name.startswith("mace.core")
            or name == "mace.constants"
            or name == "mace.builder" or name.startswith("mace.builder."))


@pytest.fixture(scope="module")
def mace_import_set():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO)
    base = subprocess.run([sys.executable, "-X", "importtime", "-c", "import mace"], capture_output=True,
                          text=True, timeout=120, env=env, cwd=str(REPO))
    return env, {n for n, _ in parse_importtime(base.stderr)} | bare_names()


@pytest.mark.parametrize("module", GUARDED)
def test_guarded_module_imports_alone(module, mace_import_set):
    env, allowed = mace_import_set
    proc = subprocess.run([sys.executable, "-X", "importtime", "-c",
                           "import %s, sys; print('\\n'.join(sys.modules))" % module],
                          capture_output=True, text=True, timeout=120, env=env, cwd=str(REPO))
    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = set(proc.stdout.split())
    bad = [n for n, _ in parse_importtime(proc.stderr) if n in loaded and classify(n) != "stdlib"
           and n not in allowed and not _allowed_name(n)]
    assert not bad, "%s imports beyond BK3: %s" % (module, bad[:20])


def test_registry_discovery_imports_nothing_else(mace_import_set):
    env, allowed = mace_import_set
    code = "import mace.builder as b, sys; b.kinds(include_hidden=True); print('\\n'.join(sys.modules))"
    proc = subprocess.run([sys.executable, "-X", "importtime", "-c", code], capture_output=True, text=True,
                          timeout=120, env=env, cwd=str(REPO))
    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = set(proc.stdout.split())
    bad = [n for n, _ in parse_importtime(proc.stderr) if n in loaded and classify(n) != "stdlib"
           and n not in allowed and not _allowed_name(n)]
    assert not bad


OPTIONAL = ("rdkit", "pymatgen", "pormake", "pyxtal", "icet", "bsym", "mattergen", "pdbfixer", "openmm",
            "pdb2pqr", "propka", "PeptideBuilder", "Bio", "pandas", "pyarrow", "scipy", "torch", "jax",
            "networkx", "ase", "spglib")


def _module_level_imports(tree):
    names = []
    for node in tree.body:
        for n in ast.walk(node) if isinstance(node, (ast.If, ast.Try)) else [node]:
            if isinstance(n, ast.Import):
                names += [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.level == 0:
                names.append(n.module or "")
            elif isinstance(n, ast.ImportFrom):
                names.append("mace.builder." + (n.module or ""))
    return names


@pytest.mark.parametrize("module,path", _builder_modules())
def test_ast_import_rule(module, path):
    area = _is_area(path)
    for name in _module_level_imports(ast.parse(path.read_text(encoding="utf-8"))):
        top = name.split(".")[0]
        assert top not in OPTIONAL or (area and top == "numpy"), (module, name)
        if area:
            assert top in sys.stdlib_module_names or top in ("numpy", "__future__") or _allowed_name(name), name
        else:
            assert top in sys.stdlib_module_names or top == "__future__" or _allowed_name(name), (module, name)


def test_kind_targets_are_guarded_or_area():
    from mace import builder
    area = {m for m, p in _builder_modules() if _is_area(p)}
    for k in builder.kinds(include_hidden=True):
        for target in (k.fn, k.estimate, k.variant_fn, k.on_finish):
            if target and target.startswith("mace.builder."):
                mod = target.split(":")[0]
                assert mod in GUARDED or mod in area, (k.id, target)


# --- BK23-BK24: discovery --------------------------------------------------------------------------

def _package(tmp_path, name, files):
    d = tmp_path / name
    d.mkdir()
    (d / "__init__.py").write_text("")
    for fn, body in files.items():
        (d / fn).write_text(textwrap.dedent(body))
    return d


HEAD = "from mace.builder.base import BuilderKind, Placement\nP = Placement('Build')\n"


def test_discovery_order_and_setup(tmp_path, monkeypatch):
    K = importlib.import_module("mace.builder.kinds")
    d = _package(tmp_path, "bldpkg_order", {
        "b_second.py": HEAD + "KINDS = (BuilderKind(id='bb.z', title='Z', group='cell', fn='m:f', produces=(3,), placement=P),"
                              " BuilderKind(id='bb.a', title='A', group='cell', fn='m:f', produces=(3,), placement=P))\n",
        "a_first.py": HEAD + "KINDS = (BuilderKind(id='aa.q', title='Q', group='cell', fn='m:f', produces=(3,), placement=P),)\n"
                             "SETUP = {'tool': 'm:setup'}\n"})
    monkeypatch.syspath_prepend(str(tmp_path))
    kinds, setup, modules = K.discover(path=[str(d)], package="bldpkg_order")
    assert [k.id for k in kinds] == ["aa.q", "bb.z", "bb.a"]           # module order, then declaration order
    assert setup == {"tool": "m:setup"} and modules["bb.a"] == "bldpkg_order.b_second"


@pytest.mark.parametrize("second", [
    "KINDS = (BuilderKind(id='aa.q', title='Q2', group='cell', fn='m:f', produces=(3,), placement=P),)\n",
    "KINDS = (BuilderKind(id='bb.q', title='Q2', group='cell', fn='m:f', produces=(3,), placement=P, alias='same',"
    " calling='arrays'),)\n",
    "KINDS = ()\nSETUP = {'tool': 'm:other'}\n",
])
def test_discovery_duplicates_name_both_modules(tmp_path, monkeypatch, second):
    K = importlib.import_module("mace.builder.kinds")
    from mace.builder.base import KindError
    name = "bldpkg_dup%d" % (abs(hash(second)) % 10 ** 8)
    d = _package(tmp_path, name, {
        "a_one.py": HEAD + "KINDS = (BuilderKind(id='aa.q', title='Q', group='cell', fn='m:f', produces=(3,),"
                           " placement=P, alias='same', calling='arrays'),)\nSETUP = {'tool': 'm:setup'}\n",
        "b_two.py": HEAD + second})
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(KindError, match="BK24") as e:
        K.discover(path=[str(d)], package=name)
    assert name + ".a_one" in str(e.value) and name + ".b_two" in str(e.value)


def _mcp_kind(kid, tool):
    return (f"BuilderKind(id={kid!r}, title='T', group='cell', fn='m:f', produces=(3,), placement=P,"
            f" mcp_tool={tool!r})")


# BK24 (BUILDER.md, FIX-PB-A2(a)): one existing MCP tool may be named by more than one kind only where the BK12
# row (§15.1) lists that tool for each of them: structure_standardize for cell.standardize and cell.symmetrize.
def test_discovery_allows_the_listed_shared_mcp_tool(tmp_path, monkeypatch):
    K = importlib.import_module("mace.builder.kinds")
    d = _package(tmp_path, "bldpkg_mcpshared", {
        "a_one.py": HEAD + "KINDS = (%s,)\n" % _mcp_kind("cell.standardize", "structure_standardize"),
        "b_two.py": HEAD + "KINDS = (%s,)\n" % _mcp_kind("cell.symmetrize", "structure_standardize")})
    monkeypatch.syspath_prepend(str(tmp_path))
    kinds, _, _ = K.discover(path=[str(d)], package="bldpkg_mcpshared")
    assert [(k.id, k.mcp_tool) for k in kinds] == [("cell.standardize", "structure_standardize"),
                                                  ("cell.symmetrize", "structure_standardize")]
    assert K.SHARED_MCP_TOOLS == {"structure_standardize": frozenset({"cell.standardize", "cell.symmetrize"})}


@pytest.mark.parametrize("first,second", [
    (("cell.standardize", "structure_standardize"), ("aa.other", "structure_standardize")),   # a third kind
    (("aa.other", "structure_standardize"), ("cell.symmetrize", "structure_standardize")),    # unlisted first
    (("cell.standardize", "structure_slab"), ("cell.symmetrize", "structure_slab")),          # another tool
    (("aa.one", "some_tool"), ("bb.two", "some_tool")),
])
def test_discovery_other_duplicate_mcp_tools_still_raise(tmp_path, monkeypatch, first, second):
    K = importlib.import_module("mace.builder.kinds")
    from mace.builder.base import KindError
    name = "bldpkg_mcpdup_%s_%s" % (first[0].replace(".", "_"), second[1])
    d = _package(tmp_path, name, {"a_one.py": HEAD + "KINDS = (%s,)\n" % _mcp_kind(*first),
                                  "b_two.py": HEAD + "KINDS = (%s,)\n" % _mcp_kind(*second)})
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(KindError, match="BK24: MCP tool %r" % first[1]) as e:
        K.discover(path=[str(d)], package=name)
    assert name + ".a_one" in str(e.value) and name + ".b_two" in str(e.value)


def test_discovery_needs_kinds_tuple(tmp_path, monkeypatch):
    K = importlib.import_module("mace.builder.kinds")
    from mace.builder.base import KindError
    d = _package(tmp_path, "bldpkg_nokinds", {"a.py": "X = 1\n"})
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(KindError, match="BK23"):
        K.discover(path=[str(d)], package="bldpkg_nokinds")


# --- BK9-BK18, BK29, BK102: bad declarations -----------------------------------------------------

def _spec(key="fake.n", **kw):
    d = dict(key=key, type="int", default=1, scope="builder")
    d.update(kw)
    return OptionSpec(**d)


BAD = [
    ("BK9", dict(id="Bad.id")), ("BK9", dict(id="nodot")), ("BK9", dict(id="jobs.x")),
    ("BK9", dict(id="resume.x")), ("BK9", dict(id="list.x")), ("BK9", dict(id="save.x")),
    ("BK9", dict(alias="Bad1", calling="arrays")),
    ("BK10", dict(replay="fuzzy")), ("BK10", dict(replay="tolerance")), ("BK10", dict(replay_tol=0.1)),
    ("BK10", dict(replay="tolerance", replay_tol=-1.0)), ("BK10", dict(enumerates=True, produces=())),
    ("BK10", dict(produces=(), replay="tolerance", replay_tol=0.1)),
    ("BK11", dict(accepts=(4,))), ("BK11", dict(produces=(5,))), ("BK11", dict(calling="arrays")),
    ("BK11", dict(calling="weird")), ("BK11", dict(panel="Builder_x")), ("BK11", dict(placement=None)),
    ("BK14", dict(components=("rdkit",))),
    ("BK16", dict(params=(_spec(scope="generic", default=None),))), ("BK16", dict(params=(_spec(record=False),))),
    ("BK29", dict(group="nope")),
    ("BK102", dict(params=(_spec(key="layers"),))),
]


@pytest.mark.parametrize("rule,kw", BAD, ids=[f"{r}-{i}" for i, (r, _) in enumerate(BAD)])
def test_bad_declarations(rule, kw):
    from mace.builder.base import KindError
    with pytest.raises(KindError) as e:
        mk(**kw)
    assert str(e.value).startswith(rule + ":"), str(e.value)


def test_good_declarations():
    mk(hidden=True, placement=None)
    mk(action_ids=("build.x",), placement=None, alias="xx", calling="arrays")
    mk(components=("rdkit",), pool=True)
    mk(components=("ase", "spglib"))                                     # inline-safe (BK14)
    mk(replay="tolerance", replay_tol=0.1, params=(_spec(),))


def _surface_keys():
    from mace.builder import base
    return sorted(base.SURFACE_KEYS)


@pytest.mark.parametrize("key", _surface_keys())
def test_bk16_surface_keys(key):
    from mace.builder.base import KindError
    with pytest.raises(KindError, match="^BK16:"):
        mk(params=(_spec(key=key),))


def test_bk16_surface_key_set():
    from mace.builder import base
    # BK16 (with PB-X1b fix X1b-02's "academic") plus CODES S1's tool arguments, differential
    assert "academic" in base.SURFACE_KEYS and "seed" in base.SURFACE_KEYS
    from mace.codes import schema
    assert tuple(base.TOOL_ARGS) == tuple(schema._BUILDER_RESERVED)


@pytest.mark.parametrize("key", ("path", "frame", "output", "cell", "frac", "numbers", "pbc"))
def test_bk16_tool_args(key):
    from mace.builder.base import KindError
    with pytest.raises(KindError, match="^BK16:"):
        mk(params=(_spec(key=key),))


def test_bk17_excluded_and_unknown_components():
    from mace.builder.base import KindError
    with pytest.raises(KindError, match="^BK17:.*excluded"):
        reg(mk(components=("openbabel",), pool=True))
    with pytest.raises(KindError, match="^BK17:"):
        reg(mk(components=("no-such-component",), pool=True))


def test_bk17_default_kind_never_offers_an_opt_in_choice():
    from mace.builder.base import KindError
    spec = OptionSpec(key="topo.source", type="choice", default="rcsr", choices=("rcsr", "epinet"), scope="builder")
    with pytest.raises(KindError, match="^BK17:"):
        reg(mk(params=(spec,)))


def test_bk17_opt_in_grayed_and_key_only(monkeypatch, tmp_path, fns):
    from mace.builder import deps, licenses
    monkeypatch.setenv("MACE_CONFIG_DIR", str(tmp_path))
    epi = mk(id="topology.fakeepi", title="Fake EPINET", group="frameworks", components=("epinet",), pool=True)
    mp = mk(id="fetch.fakemp", title="Fake MP", group="fetch", components=("materials-project",), pool=True)
    r = reg(epi, mp)
    first = r.availability(epi)[0]
    assert first.reason == NEEDS_ACK.format(what=epi.title, how=licenses.ACK_HOW.format(tool="epinet"))
    monkeypatch.delenv("MP_API_KEY", raising=False)
    assert r.availability(mp)[0].reason == deps.NEEDS_KEY.format(kind=mp.title)
    man = {k["id"]: k for k in r.manifest()["kinds"]}
    assert man["topology.fakeepi"]["available"] is False
    assert man["topology.fakeepi"]["license"]["verdict"] == "opt-in"
    assert man["topology.fakeepi"]["license"]["ack_required"] is True
    monkeypatch.setenv("MP_API_KEY", "x")
    assert r.availability(mp) == ()


def test_bk18_resolves_on_finish_and_targets(fns):
    k = mk(on_finish="bldfake_fns:finish", estimate="bldfake_fns:one")
    r = reg(k)
    assert r.resolve(k.on_finish) is fns.finish and r.resolve(k.fn) is fns.one
    with pytest.raises(ImportError):
        r.resolve("bldfake_fns:nothing")


def test_bk18_every_real_target_resolves():
    from mace import builder
    for k in builder.kinds(include_hidden=True):
        for t in (k.fn, k.estimate, k.variant_fn, k.on_finish) + tuple(
                x for s in k.params for x in (s.choices_fn, s.check_fn)):
            if t:
                assert callable(builder.resolve(t)), t


def test_pool_rule_over_real_kinds():
    from mace import builder
    from mace.builder.base import INLINE_SAFE
    for k in builder.kinds(include_hidden=True):
        assert k.pool or not (set(k.components) - INLINE_SAFE), k.id


# --- §2.3 common specs, BK21, BK16 validate_specs -------------------------------------------------

def test_specs_add_seed_and_max_candidates():
    from mace import builder
    plain = builder.specs(mk(params=(_spec(),)))
    assert [s.key for s in plain] == ["fake.n"]
    seeded = builder.specs(mk(seeded=True))
    assert [s.key for s in seeded] == ["seed"] and seeded[0].type == "seed" and seeded[0].default is None
    enum = builder.specs(mk(enumerates=True))
    mc = {s.key: s for s in enum}["jobs.max_candidates"]
    assert (mc.type, mc.default, mc.constraints.min) == ("int", 10000, 1)   # decision 47


def test_validate_specs_for_every_kind():
    from mace import builder
    from mace.codes import schema
    for k in builder.kinds(include_hidden=True):
        schema.validate_specs(builder.specs(k), host="builder", label="Builder")


FOUR = (OptionSpec(key="fake.n", type="int", default=2, scope="builder", constraints=Constraints(min=1, max=10),
                   help="How many"),
        OptionSpec(key="fake.mode", type="choice", default="a", choices=("a", "b"), scope="builder"))


def test_every_param_overridable_fake_kind(fns):
    from mace.codes import schema
    k = mk(params=FOUR)
    specs = reg(k).specs(k)
    sel = PartialSelection(extra={"kind": k.id})
    parser = argparse.ArgumentParser()
    schema.add_arguments(parser, specs)                                   # CLI
    assert schema.values_from_namespace(parser.parse_args(["--fake-n", "4", "--fake-mode", "b"]), specs) == {
        "fake.n": 4, "fake.mode": "b"}
    answers = iter(["4", "b"])                                            # TUI
    assert schema.ask(specs, sel, label="Builder", read=lambda p: next(answers), write=lambda s: None) == {
        "fake.n": 4, "fake.mode": "b"}
    form = json.dumps(schema.to_form_json(specs, sel, host="builder"))   # GUI form
    assert '"fake.n"' in form and '"fake.mode"' in form
    resolved, refusals = schema.validate_with_origins(specs, {"fake.n": 4}, sel, source="plan")   # recipe
    assert not refusals and resolved["fake.n"].value == 4 and resolved["fake.n"].origin == "user"
    built = reg(k).run(k, source=None, values={"fake.n": 4, "fake.mode": "b"})
    rec = built.structure.origin
    assert rec.recipe_dict()["params"] == {"fake.mode": "b", "fake.n": 4}
    options = json.loads(dict(rec.provenance)["options"])
    assert options["fake.n"]["origin"] == "user" and options["fake.n"]["value"] == 4


def test_every_real_param_reaches_four_surfaces():
    from mace import builder
    from mace.codes import schema
    for k in builder.kinds(include_hidden=True):
        specs = builder.specs(k)
        parser = argparse.ArgumentParser()
        schema.add_arguments(parser, specs)
        form = json.dumps(schema.to_form_json(specs, PartialSelection(extra={"kind": k.id}), host="builder"))
        assert all('"%s"' % s.key in form for s in specs)
        assert len(schema.tui_known_questions(specs, label="Builder")) >= len(specs)


# --- BK103: the arrays adapter ------------------------------------------------------------------

def test_arrays_kwargs_steps(fns):
    from mace import builder
    specs = (OptionSpec(key="def.site", type="atoms", scope="builder", constraints=Constraints(max_items=1)),
             OptionSpec(key="def.element", type="elements", scope="builder", constraints=Constraints(max_items=1)),
             OptionSpec(key="sc.matrix", type="matrix3i", scope="builder"),
             OptionSpec(key="slab.hkl", type="triple_i", default=(0, 0, 1), scope="builder"),
             OptionSpec(key="def.position", type="vec3f", scope="builder"),
             OptionSpec(key="def.others", type="atoms", scope="builder"))
    values = {"def.site": (2,), "def.element": ("Fe",), "sc.matrix": ((2, 0, 0), (0, 2, 0), (0, 0, 1)),
              "slab.hkl": (1, 1, 0), "def.position": (0.5, 0.5, 0.5), "def.others": (1, 3)}
    kw = builder.arrays_kwargs(specs, values, fns.arrays_echo)
    assert kw == {"site": 2, "element": "Fe", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]], "hkl": [1, 1, 0],
                  "position": [0.5, 0.5, 0.5], "others": (1, 3)}
    assert builder.arrays_kwargs(specs, values, fns.arrays_strict) == {"hkl": [1, 1, 0]}   # untaken keys dropped


def test_arrays_run_and_refusal(fns):
    from mace.builder.base import GUI_BOX_VACUUM_A
    assert GUI_BOX_VACUUM_A == 15.0          # BK20: builders.py:332's slab default vacuum, defined once
    params = (OptionSpec(key="arr.hkl", type="triple_i", default=(0, 0, 1), scope="builder"),
              OptionSpec(key="arr.layers", type="int", default=5, scope="builder"))
    k = mk(id="arr.echo", fn="bldfake_fns:arrays_echo", calling="arrays", alias="arrecho", params=params)
    built = reg(k).run(k, source=None, values={"arr.layers": 7})
    assert fns.SEEN == {"hkl": [0, 0, 1], "layers": 7}
    assert built.structure.periodicity == 3 and built.structure.numbers == (6,)
    assert built.summary == "one atom"
    bad = mk(id="arr.bad", fn="bldfake_fns:arrays_refuse", calling="arrays", alias="arrbad")
    with pytest.raises(RefusedError) as e:
        reg(bad).run(bad, source=None, values={})
    (r,) = e.value.refusals
    assert (r.reason, r.category) == ("layers: 1 to 200", "input")


def test_bk19_periodicity_checked(fns):
    from mace.builder.base import KindError
    k = mk(fn="bldfake_fns:molecule", produces=(3,))
    with pytest.raises(KindError, match="^BK19:"):
        reg(k).run(k, source=None, values={})


def test_no_source_and_wrong_input(fns):
    k = mk(accepts=(3,), produces=(3,))
    with pytest.raises(RefusedError) as e:
        reg(k).run(k, source=None, values={})
    from mace.builder import deps
    assert e.value.refusals[0].reason == deps.NO_SOURCE.format(kind=k.title)
    mol = Structure(numbers=(1,), positions=((0.0, 0.0, 0.0),), lattice=(None, None, None))
    (r,) = reg(k).availability(k, OfferContext(structure=mol))
    assert r.reason == deps.WRONG_INPUT.format(kind=k.title, accepted="3D", actual="0D")


# --- BK109: default panels -----------------------------------------------------------------------

def test_default_panels(tmp_path, monkeypatch):
    from mace import builder
    from mace.builder import base
    assert base.DEFAULT_PANELS == (("enumerates", "builder_enumerate"), ("group:screen", "builder_screen"),
                                   ("when:selection", "builder_swap"))
    lazy = tmp_path / "lazy"
    lazy.mkdir()
    (lazy / "builder_enumerate.js").write_text("")
    monkeypatch.setattr(builder, "LAZY_ROOT", lazy)
    builder._lazy_modules.cache_clear()
    enum = mk(id="enum.x", enumerates=True, group="screen")
    scr = mk(id="screen.x", group="screen")
    sel = mk(id="frag.x", group="fragments", placement=base.Placement("Build", when="selection"))
    own = mk(id="own.x", panel="builder_own")
    assert builder.panel_for(enum) == "builder_enumerate"        # first matching row wins
    assert builder.panel_for(scr) is None and builder.panel_for(sel) is None
    (lazy / "builder_screen.js").write_text("")
    assert builder.panel_for(scr) is None                        # checked once per process
    builder._lazy_modules.cache_clear()
    assert builder.panel_for(scr) == "builder_screen" and builder.panel_for(own) == "builder_own"
    r = reg(enum, own)
    assert {k["id"]: k["panel"] for k in r.manifest()["kinds"]} == {"enum.x": "builder_enumerate", "own.x": "builder_own"}
    assert r.check_panels() == ["own.x: panel builder_own has no js/lazy/builder_own.js"]
    builder._lazy_modules.cache_clear()


def test_real_declared_panels_exist():
    from mace import builder
    builder._lazy_modules.cache_clear()
    assert builder.default_registry().check_panels() == []


# --- BK26-BK29: the manifest ---------------------------------------------------------------------

KIND_KEYS = {"id", "title", "group", "alias", "accepts", "produces", "enumerates", "seeded", "gpu", "pool", "replay",
             "panel", "placement", "action_ids", "available", "refusals", "components", "license", "setup", "form"}


def test_manifest_shape(fns):
    from mace import builder
    from mace.builder import base
    m = reg(mk(params=FOUR), mk(id="fake.hidden", hidden=True, placement=None)).manifest()
    assert m["schema"] == "mace.builder.manifest/1"
    assert [g["id"] for g in m["groups"]] == [g for g, _ in base.GROUPS]
    assert [k["id"] for k in m["kinds"]] == ["fake.one"]          # BK28: hidden only on request
    (k,) = m["kinds"]
    assert set(k) == KIND_KEYS
    assert set(k["license"]) == {"verdict", "tag", "ack_required", "acknowledged", "citations"}
    assert k["placement"]["menu_title"] == "Fake one…"
    json.dumps(m)
    full = builder.manifest(include_hidden=True)
    assert "test.identity" in [x["id"] for x in full["kinds"]]
    assert "test.identity" not in [x["id"] for x in builder.manifest()["kinds"]]


def test_identity_declared_once_and_hidden():
    from mace import builder
    (k,) = [k for k in builder.kinds(include_hidden=True) if k.id == "test.identity"]
    assert k.hidden and k.calling == "arrays" and k.alias == "identity" and k.group == "cell"
    assert k.fn == "mace.builder.cell:identity" and builder.get("identity") is k
    assert "test.identity" not in [x.id for x in builder.kinds()]
    hits = [p for p in (BUILDER / "kinds").glob("*.py") if "'test.identity'" in p.read_text()
            or '"test.identity"' in p.read_text()]
    assert [p.name for p in hits] == ["identity.py"]
    with pytest.raises(KeyError, match="unknown kind 'nope'"):
        builder.get("nope")


def test_choices_axis(fns, monkeypatch):
    k1, k2 = mk(), mk(id="fake.rd", title="Needs rdkit", components=("rdkit",), pool=True)
    from mace.builder import deps
    hint = deps.COMPONENTS["rdkit"].hint
    monkeypatch.setattr(deps, "status", lambda name: (name != "rdkit", deps.MISSING_PACKAGE.format(
        kind="{kind}", package="rdkit", hint=hint)))
    got = reg(k1, k2).choices(PartialSelection())
    assert [(c.value, c.offered) for c in got] == [("fake.one", True), ("fake.rd", False)]
    assert got[1].reason == deps.MISSING_PACKAGE.format(kind="Needs rdkit", package="rdkit",
                                                        hint=deps.COMPONENTS["rdkit"].hint)


# --- BK81-BK83: probes and templates ---------------------------------------------------------------

def test_reason_templates_r1():
    from mace.builder import deps
    from mace.codes.base import lint_reason
    sample = dict(kind="Nanotube", package="rdkit", hint="pip install rdkit", program="packmol", tool="pormake",
                  accepted="3D, 2D or 1D", actual="0D")
    assert set(deps.TEMPLATES) == {"MISSING_PACKAGE", "MISSING_PROGRAM", "MISSING_ENV", "MISSING_ASSET",
                                   "WRONG_INPUT", "NO_SOURCE", "NEEDS_KEY"}
    for name, tpl in deps.TEMPLATES.items():
        assert getattr(deps, name) == tpl
        assert lint_reason(tpl.format(**sample)) == [], name


class _Blocker:
    """A meta-path finder that finds the package but fails to import it (a broken wheel)."""

    def __init__(self, name):
        self.name = name

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.name:
            return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec):
        raise ImportError("broken wheel for " + self.name)

    def exec_module(self, module):
        pass


def test_find_spec_and_import_error_parity(monkeypatch):
    from mace.builder import deps
    name = "bldfake_pkg_zz"
    monkeypatch.setattr(deps, "COMPONENTS", {"fakepkg": deps.Probe("fakepkg", "python", name, dist="fakepkg",
                                                                   hint="pip install fakepkg")})
    deps.reset()
    ok, reason = deps.status("fakepkg")
    missing = deps.MISSING_PACKAGE.format(kind="{kind}", package="fakepkg", hint="pip install fakepkg")
    assert not ok and reason == missing                                   # find_spec: not found
    blocker = _Blocker(name)
    monkeypatch.setattr(sys, "meta_path", [blocker] + sys.meta_path)
    deps.reset()
    assert deps.status("fakepkg")[0] is True                              # found, never imported (BK80)
    with pytest.raises(RefusedError) as e:
        with deps.require("fakepkg", "Fake kind"):
            __import__(name)
    assert e.value.refusals[0].reason == missing.format(kind="Fake kind")  # the same text (BK82)
    assert deps.status("fakepkg") == (False, missing)                      # cached negative
    deps.reset()


def test_missing_component_never_breaks_listing(monkeypatch):
    from mace import builder
    from mace.builder import deps
    monkeypatch.setattr(deps, "status", lambda name: (False, "{kind} needs x"))
    assert isinstance(builder.manifest(include_hidden=True), dict)


# --- BK73: one GPU rule -----------------------------------------------------------------------------

@pytest.fixture
def gui_cfg(tmp_path, monkeypatch):
    for k in ("MACE_GUI_GPU", "SLURM_JOB_ID", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    return tmp_path


def test_gpu_default_is_zero(gui_cfg):
    from mace.builder import deps
    assert deps.gpu_device() == "0"


def test_gpu_reads_the_stored_gui_setting(gui_cfg, monkeypatch):
    from mace.builder import deps
    from mace.gui import resources, settings
    d = gui_cfg / "mace"
    d.mkdir()
    (d / "gui.json").write_text(json.dumps({"version": 2, "settings": {"gpu_device": "1"}}))
    before = sorted(p.name for p in d.iterdir())
    assert deps.gpu_device() == "1"                                       # fails on the review-fixed bug
    assert deps.gpu_device() == resources.gpu_device(stored=settings.load().get("gpu_device"))
    assert sorted(p.name for p in d.iterdir()) == before                 # settings.load() wrote nothing
    monkeypatch.setenv("MACE_GUI_GPU", "2")
    assert deps.gpu_device() == "2"
