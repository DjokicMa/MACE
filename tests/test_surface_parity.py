"""Surface parity (P8-D; CODES §10.5 R30, §16): every surface that projects a code's options shows the same
offered set and the same refusal text, for every registered code. One source: ``options()``/``evaluate()`` for
the axes and ``specs_for()`` for the fields.

``SURFACES`` is the table each later work package adds one row to; ``OWNERS`` names, for each surface with no
axis listing yet, the package that adds it (no generator lists the axes of a non-CRYSTAL code before them).
``SCOPE`` limits a row's axis listing to the axes and codes its surface lists: the GUI row is ``setup/form``'s
menus (``subject.axes``), called in this process with a capturing handler (no server, no socket).
``ROUTES`` (PS-ROUTE, round 68) compares the follow-up and workflow-plan routes with the single setup, through the
drivers, probes and ``DEFECTS`` of ``tests/route_parity.py``."""
import argparse
import json
import re

import pytest

import mace.codes as codes
import route_parity
from fake_code import dev_fakes  # noqa: F401 (a fixture)
from mace.codes import base, schema
from mace.codes.devfakes.fake import FakeCode
from mace.core.options import OptionSpec, When
from mace.core.refusal import Choice
from mace.core.selection import AXES, OfferContext, PartialSelection
from mace.mcp_server import registry

ALL = ("crystal", "qe", "lammps", "xtb", "mlip", "ase", "fake", "fake_md", "fake_mc", "fake_py")
CTX = OfferContext(include_hidden=True)
MAX_METHODS = 40
MAX_SELECTIONS = 5000


def _parser_for(specs):
    parser = argparse.ArgumentParser(add_help=False)
    schema.add_arguments(parser, specs)
    return parser


# -- field views: {key: None | frozenset of offered values as str}, from each surface ----------------------

def cli_fields(specs, sel):
    out = {}
    for action in _parser_for(specs)._actions:
        if action.dest.startswith("no_") or action.dest == "help":
            continue
        meta = action.metavar if isinstance(action.metavar, str) else None
        listed = (action.help or "").partition("\nChoices: ")[2].rstrip(".")     # a set too wide for its metavar
        out[action.dest] = (frozenset(meta[1:-1].split(",")) if meta and re.fullmatch(r"\{.*\}", meta)
                            else frozenset(listed.split(", ")) if listed else None)
    return out


def gui_fields(specs, sel):
    form = schema.to_form_json(specs, sel, ctx=CTX)
    limited = schema._code_table(sel.code, "CHOICE_LIMITS")     # grayed for the values, refused alike by the CLI
    return {f["key"]: None if f["choices"] is None else frozenset(str(c["value"]) for c in f["choices"]
                                                                  if c["offered"] or f["key"] in limited)
            for f in form["fields"]}


def mcp_fields(specs, sel):
    props = schema.to_mcp_schema(specs, sel)["properties"]
    by_name = {s.key.replace(".", "_"): s.key for s in specs}
    return {by_name[n]: None if "enum" not in p else frozenset(str(v) for v in p["enum"])
            for n, p in props.items()}


# -- axis views: {value: (offered, reason)} of one axis, from each surface ----------------------------------

class _Capture:
    """What ``_setup_form_route`` reads of the request handler: the answer."""

    out = None

    def _json(self, obj, status=200, timing=""):
        self.out = (status, json.loads(json.dumps(obj)))

    def _error(self, status, message):
        self.out = (status, {"error": message})


def setup_form(selection):
    """POST /api/setup/form with ``selection`` (the axes that are set) and no values: (status, answer)."""
    from mace.gui.server import _setup_form_route
    handler = _Capture()
    post = {k: v for k, v in selection.as_mapping().items() if v is not None}
    _setup_form_route(handler, {"selection": post, "values": {}})
    return handler.out


def gui_axes(sel, axis):
    """The Setup form's menu of ``axis``, posted with ``sel.without(axis)`` (as the definition asks it)."""
    status, form = setup_form(sel.without(axis))
    assert status == 200, (sel, axis, form)
    return {c["value"]: (c["offered"], c["reason"]) for c in form["subject"]["axes"][axis]}


def cli_axes(sel, axis):
    """What ``mace convert --code <code>`` does with each value ``options()`` lists on ``axis``: a value its parser
    offers for the selection's calc type (``mace.codes.cli._parser`` over ``cli.subparser``: ``--calc-type`` and
    the model flag ``--method-<class>``, or the ``method.*`` spec's flag, whose metavar names its choices) is
    ``(True, "")``; any other is refused with the text the CLI prints, ``cli.axis_refusal`` (REV-W18 finding 3)."""
    from mace.codes import cli
    backend = codes.get(sel.code)
    method_class = cli._method_class(backend)
    parser, found, model_dest = cli._parser(sel.code, backend, sel.calc_type, method_class)
    dest = {"calc_type": "calc_type", "method": cli.method_dest(found, model_dest)}[axis]
    action = next(a for a in parser._actions if a.dest == dest)
    meta = action.metavar if isinstance(action.metavar, str) else ""
    listed = (action.help or "").partition("\nChoices: ")[2].rstrip(".")
    offered = set(action.choices or (meta[1:-1].split(",") if re.fullmatch(r"\{.*\}", meta) else
                                     listed.split(", ") if listed else ()))
    out = {}
    for choice in base.options(sel.without(axis), ctx=CTX)[axis]:
        reason = cli.axis_refusal(sel.code, sel.calc_type, axis, choice.value, method=sel.method,
                                  dimensionality=sel.dimensionality, ctx=CTX)
        out[choice.value] = (True, "") if choice.value in offered and reason is None else (False, reason)
    return out


def mcp_axes(sel, axis):
    """The menu of ``axis`` the MCP tool ``setup_code_options`` answers for ``sel.without(axis)`` (its handler, in
    this process), as ``gui_axes`` reads Setup's."""
    from pathlib import Path
    from mace.mcp_server.context import ServerConfig, ToolContext
    from mace.mcp_server.tools import codes as mcp_codes
    posted = {k.split(":", 1)[-1]: v for k, v in sel.without(axis).as_mapping().items() if v is not None}
    args = {k: v for k, v in posted.items() if k in mcp_codes.AXIS_ARGS}
    answer = mcp_codes.setup_code_options(ToolContext(ServerConfig(root=Path.cwd())), args)
    return {c["value"]: (c["offered"], c["reason"]) for c in answer["axes"][axis]}


def _cli_codes(name):
    """The codes ``mace convert --code`` writes inputs for: registered, not hidden, not CRYSTAL's legacy schema
    (``--code crystal`` is CRYSTAL's own convert); among ``ALL`` the dev fakes."""
    return not codes.entry(name).hidden and codes.get(name).capabilities.schema != "legacy"


# name, axis listing (None until its owner adds it), field view
SURFACES = (
    ("cli", cli_axes, cli_fields),
    ("gui", gui_axes, gui_fields),
    ("mcp", mcp_axes, mcp_fields),
)
OWNERS = {}
# codes setup/form never answers a form for, by name: a legacy schema is a 400 (LegacySchemaError)
GUI_LEGACY = {"crystal": "CRYSTAL keeps its own Setup path: setup/form answers 400 (LegacySchemaError)"}


def _gui_codes(name):
    """setup/form reads ``options()`` under the default context: a hidden code has no menu there."""
    return name not in GUI_LEGACY and not codes.entry(name).hidden


# surface: (the axes its listing has, the codes it lists them for)
# the MCP setup tools list the menus Setup lists, for the codes Setup lists (CRYSTAL: setup_d12_* / setup_d3_*)
SCOPE = {"gui": (("calc_type", "method", "ensemble", "dimensionality"), _gui_codes), "cli": (("calc_type", "method"), _cli_codes),
         "mcp": (("calc_type", "method", "ensemble", "dimensionality"), _gui_codes)}


def _scoped(sname, name, axis=None):
    axes, for_code = SCOPE.get(sname, (None, None))
    return (axis is None or axes is None or axis in axes) and (for_code is None or for_code(name))


# codes whose option-spec list is empty in 1.1.7, with the reason; the field loop asserts ``specs == ()`` for them
NO_SPECS = {
    "xtb": "in-process code: option_specs() is () and manual_default resolves no generic setting",
    "mlip": "in-process code: option_specs() is () and manual_default resolves no generic setting",
    "ase": "in-process code: option_specs() is () and manual_default resolves no generic setting",
    "fake_py": "the python-driven test fake (tests/fake_code.py) declares no option specs",
}


def _selections(name, backend):
    out = []
    for kind in sorted(backend.capabilities.calc_kinds):
        opts = base.options(PartialSelection(code=name, calc_type=kind), ctx=CTX)
        methods = [c.value for c in opts["method"]][:MAX_METHODS]
        for method in methods:
            for dim in range(4):
                out.append(PartialSelection(code=name, calc_type=kind, method=method, dimensionality=dim))
    step = -(-len(out) // MAX_SELECTIONS)
    return out[::step] if step > 1 else out


def test_surface_table_documents_owners():
    names = [n for n, _, _ in SURFACES]
    assert len(set(names)) == len(names) and set(OWNERS) <= set(names)
    for name, axis_fn, field_fn in SURFACES:
        assert callable(field_fn), name
        if axis_fn is None:
            assert re.search(route_parity.OWNER_TOKEN, OWNERS.get(name, "")), "no owner for %s" % name


@pytest.mark.parametrize("name", route_parity.with_defects(ALL, "test_surface_parity_fields"))
def test_surface_parity_fields(name, dev_fakes):
    b = codes.get(name)
    if b.capabilities.schema == "legacy":
        pytest.skip("legacy schema: see test_crystal_is_legacy_on_every_field_surface")
    sels = _selections(name, b)
    assert sels, name
    fields = texts_compared = 0
    for sel in sels:
        specs = schema.specs_for(sel, ctx=CTX)
        if name in NO_SPECS:
            assert specs == (), (sel, NO_SPECS[name])
            continue
        shared = tuple(s for s in specs if not s.grayed_reason)   # a grayed field: the GUI's alone (MAG-d)
        views = {n: fn(shared, sel) for n, _, fn in SURFACES if fn is not None}
        reference = next(iter(views.values()))
        for n, view in views.items():
            assert view == reference, (n, sel)
        fields += len(reference)
        # the refusal text of a value outside the offered set is the codec's on every source (R30)
        for spec in specs:
            if spec.type == "choice":
                texts = {src: [r.reason for r in schema.validate(specs, {spec.key: "~no-such~"}, sel, ctx=CTX,
                                                                  source=src)[1]]
                         for src in ("cli", "gui", "mcp")}
                assert texts["cli"] and texts["cli"] == texts["gui"] == texts["mcp"], (spec.key, texts)
                texts_compared += 1
    print("%s: %d selections, %d fields and %d choice refusal texts compared" % (name, len(sels), fields,
                                                                                texts_compared))
    if name not in NO_SPECS:
        assert fields and texts_compared, name


@pytest.mark.parametrize("name", route_parity.with_defects(ALL, "test_surface_parity_axes"))
def test_surface_parity_axes(name, dev_fakes):
    """The offered set and reason of every axis are those of the local-graying definition (CODES §7), read
    from ``evaluate``; each surface with an axis listing must return the same."""
    b = codes.get(name)
    checked = 0
    per_surface = {sname: 0 for sname, axis_fn, _ in SURFACES if axis_fn is not None}
    for sel in _selections(name, b)[::7]:
        for axis in AXES:
            if axis == "code":
                continue
            listed = {c.value: c for c in base.options(sel.without(axis), ctx=CTX)[axis]}
            views = {sname: axis_fn(sel, axis) for sname, axis_fn, _ in SURFACES
                     if axis_fn is not None and _scoped(sname, name, axis)}
            for sname, view in views.items():
                assert set(view) == set(listed), (sname, sel, axis, sorted(view), sorted(listed))
            for value, choice in listed.items():
                refusals = [r for ch, r in base.evaluate(sel.with_(axis, value), CTX, stop_at_first=False)[0]
                            if axis in ch.axes]
                assert choice.offered == (not refusals), (sel, axis, value)
                if refusals:
                    assert choice.reason == refusals[0].reason, (sel, axis, value)
                for sname, view in views.items():
                    assert view[value] == (choice.offered, choice.reason), (sname, sel, axis, value)
                    per_surface[sname] += 1
                checked += 1
    print("%s: %d axis values compared; per surface %s" % (name, checked, per_surface))
    assert checked, name
    for sname, n in per_surface.items():
        assert n or not _scoped(sname, name), (sname, name)


def test_gui_scope_is_the_routes(dev_fakes):
    """The codes ``SCOPE`` leaves out of the GUI row are those setup/form lists no menu for: a legacy
    schema answers 400, a hidden code has empty menus (its default context drops it; a set axis value
    would still be listed as itself, so the code alone is posted)."""
    for name in GUI_LEGACY:
        kind = sorted(codes.get(name).capabilities.calc_kinds)[0]
        status, answer = setup_form(PartialSelection(code=name, calc_type=kind))
        assert status == 400 and "own Setup path" in answer["error"], (name, status, answer)
    hidden = [n for n in ALL if codes.entry(n).hidden]
    assert hidden
    for name in hidden:
        status, form = setup_form(PartialSelection(code=name))
        # the code's own menus (the code and dimensionality menus list options()'s values for any code)
        assert status == 200 and not any(form["subject"]["axes"].get(a) for a in ("calc_type", "method", "ensemble")), \
            (name, form["subject"]["axes"])


def test_mcp_check_exception(dev_fakes):
    """R30 exception (CODES §10.5): an enum miss at the MCP boundary carries ``registry.check``'s own text."""
    sel = PartialSelection(code="fake", calc_type="SP", method="PBE", dimensionality=3)
    specs = schema.specs_for(sel, ctx=CTX)
    spec = next(s for s in specs if s.type == "choice")
    props = schema.to_mcp_schema(specs, sel)
    prop = props["properties"][spec.key.replace(".", "_")]
    with pytest.raises(registry.ArgumentError) as info:
        registry.check(prop, "~no-such~", "arguments.%s" % spec.key.replace(".", "_"))
    assert "one of" in str(info.value)
    codec = schema.validate(specs, {spec.key: "~no-such~"}, sel, ctx=CTX, source="mcp")[1][0].reason
    assert codec != str(info.value) and "must be one of" in codec


def test_crystal_is_legacy_on_every_field_surface():
    b = codes.get("crystal")
    sel = PartialSelection(code="crystal", calc_type="OPT", method="PBE", dimensionality=3)
    assert b.capabilities.schema == "legacy" and b.option_specs(sel) == ()
    for generator in (lambda: schema.specs_for(sel), lambda: schema.to_form_json((), sel),
                      lambda: schema.to_mcp_schema((), sel)):
        with pytest.raises(schema.LegacySchemaError):
            generator()
    # the axis half still answers for CRYSTAL (CODES A2)
    assert base.options(sel)["method"] and isinstance(base.evaluate(sel)[0], list)


# -- a test-local optionspec code: a refused dynamic choice and a hidden static choice (CRT-B D-1 (1)) ------

FLAVORS = ("fast", "exact", "tight")
REFUSED = "the fast flavor is not offered with HSE06 in FAKEOPT"


def flavors(values, ctx):
    return [Choice(value=v, label=v, offered=True) for v in FLAVORS]


def flavors_hse06(values, ctx):
    return [Choice(value=v, label=v, offered=v != "fast", reason=REFUSED if v == "fast" else "") for v in FLAVORS]


class OptSpecCode(FakeCode):
    """FAKE with two option specs of its own: ``opt.flavor``, a dynamic choice whose ``choices_fn`` refuses
    ``fast`` for HSE06, and ``opt.smearing``, a static choice shown for PBE only."""
    name = "fake_opt"
    label = "FAKEOPT"

    def option_specs(self, selection):
        fn = "flavors_hse06" if selection.method == "HSE06" else "flavors"
        return (OptionSpec(key="opt.flavor", type="dynamic_choice", scope="code", label="integration flavor",
                           choices_fn="%s:%s" % (__name__, fn), help="how the fake integrates"),
                OptionSpec(key="opt.smearing", type="choice", choices=("none", "gaussian"), scope="code",
                           label="occupation smearing", visible_when=When("eq", "axis:method", "PBE")))


@pytest.fixture
def optspec_code(monkeypatch):
    """``fake_opt`` registered for one test as ``dev_fakes`` registers the fakes (a dev entry, not
    submittable, the switch read as off); unregistered on teardown."""
    monkeypatch.delenv("MACE_DEV_FAKE_CODES", raising=False)
    codes._reset_dev_switch()
    codes.register(codes.CodeEntry("fake_opt", "%s:OptSpecCode" % __name__, "FAKEOPT", dev=True,
                                   submittable=False))
    try:
        yield codes.get("fake_opt")
    finally:
        codes._unregister("fake_opt")


def _reasons(refusals, key):
    return [r.reason for r in refusals if r.axis == key]


def _gui_reasons(specs, sel, key, value):
    return _reasons(schema.validate(specs, {key: value}, sel, ctx=CTX, source="gui")[1], key)


def _cli_reasons(specs, sel, key, value):
    """``add_arguments`` -> parse -> ``values_from_namespace`` -> ``validate(source="cli")``."""
    parser = _parser_for(specs)
    flag = next(a for a in parser._actions if a.dest == key).option_strings[0]
    typed = schema.values_from_namespace(parser.parse_args([flag, str(value)]), specs)
    return _reasons(schema.validate(specs, typed, sel, ctx=CTX, source="cli")[1], key)


def _mcp_reasons(specs, sel, key, value):
    """``registry.check`` against ``to_mcp_schema`` passes, then ``validate(source="mcp")``."""
    by_name = {s.key.replace(".", "_"): s.key for s in specs}
    name = next(n for n, k in by_name.items() if k == key)
    args = registry.check(schema.to_mcp_schema(specs, sel), {name: value})
    return _reasons(schema.validate(specs, {by_name[n]: v for n, v in args.items()}, sel, ctx=CTX,
                                    source="mcp")[1], key)


def test_dynamic_choice_refusal_is_the_same_on_every_surface(optspec_code):
    """A refused dynamic choice carries one reason on the form (``choices[*].reason``) and from the GUI,
    CLI and MCP validation paths (CODES §8: a ``dynamic_choice`` is a free token on the CLI, so texts are
    compared, not offered sets); a static choice behind ``visible_when`` is listed alike where it is shown
    and refused alike where it is not."""
    methods = [c.value for c in base.options(PartialSelection(code="fake_opt", calc_type="SP"), ctx=CTX)["method"]
               if c.offered]
    refused = offered = hidden = shown = 0
    for method in methods:
        sel = PartialSelection(code="fake_opt", calc_type="SP", method=method, dimensionality=3)
        specs = schema.specs_for(sel, ctx=CTX)
        form = {f["key"]: f for f in schema.to_form_json(specs, sel, ctx=CTX)["fields"]}
        for choice in form["opt.flavor"]["choices"]:
            value = choice["value"]
            texts = {"form": [] if choice["offered"] else [choice["reason"]],
                     "gui": _gui_reasons(specs, sel, "opt.flavor", value),
                     "cli": _cli_reasons(specs, sel, "opt.flavor", value),
                     "mcp": _mcp_reasons(specs, sel, "opt.flavor", value)}
            assert texts["form"] == texts["gui"] == texts["cli"] == texts["mcp"], (method, value, texts)
            if choice["offered"]:
                offered += 1
            else:
                assert texts["form"][0].strip(), (method, value)
                refused += 1
        smearing = form["opt.smearing"]
        assert smearing["visible_when"] is not None
        visible = None
        for value in ("none", "gaussian"):
            texts = {src: fn(specs, sel, "opt.smearing", value)
                     for src, fn in (("gui", _gui_reasons), ("cli", _cli_reasons), ("mcp", _mcp_reasons))}
            assert texts["gui"] == texts["cli"] == texts["mcp"], (method, value, texts)
            visible = not texts["gui"] if visible is None else visible
            assert visible == (not texts["gui"]), (method, value, texts)
        if visible:
            views = {n: fn(specs, sel)["opt.smearing"] for n, _, fn in SURFACES}
            assert len(set(views.values())) == 1 and views["gui"] == {"none", "gaussian"}, (method, views)
            shown += 1
        else:
            hidden += 1
    print("fake_opt: %d methods; opt.flavor: %d refused and %d offered values compared; opt.smearing: shown for "
          "%d, refused as hidden for %d" % (len(methods), refused, offered, shown, hidden))
    assert refused >= 1 and offered >= 1 and shown >= 1 and hidden >= 1


# -- CRYSTAL's calc-type surfaces (CRT-B D-1 (2)) ------------------------------------------------------------

# Setup groups that are not calc kinds: mace/codes/crystal/capabilities.py:8-9 ("Setup's PHONOPY, CHARGE and
# POTENTIAL (in SETUP_CALC_GROUPS, not kinds: options() never lists them)"); checked below, not waived
SETUP_ONLY = {"PHONOPY", "CHARGE", "POTENTIAL"}


class _Built(Exception):
    pass


def _built_parser(module_name, monkeypatch):
    """The argparse parser the generator's ``main()`` builds, caught at ``parse_args``."""
    import importlib
    mod = importlib.import_module(module_name)

    def capture(self, *args, **kwargs):
        raise _Built(self)
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    with pytest.raises(_Built) as info:
        mod.main()
    monkeypatch.undo()
    return info.value.args[0]


def _cli_calc_types(module_name, monkeypatch):
    parser = _built_parser(module_name, monkeypatch)
    return frozenset(next(a for a in parser._actions if a.dest == "calc_type").choices)


def _mcp_d3_enums():
    from mace.mcp_server.registry import Registry
    from mace.mcp_server.tools import setup as mcp_setup
    reg = Registry()
    mcp_setup.register(reg)
    return {n: frozenset(reg.get(n).schema["properties"]["calc_type"]["enum"])
            for n in ("setup_d3_preview", "setup_d3_write")}


def _setup_groups():
    from mace.workflow.common.constants import SETUP_CALC_GROUPS
    return {g[0]: frozenset(t[0] for t in g[3]) for g in SETUP_CALC_GROUPS}


def _kinds_offered(stages):
    from mace.core.calc_types import get_kind
    out = set()
    for c in base.options(PartialSelection(code="crystal"), ctx=CTX)["calc_type"]:
        try:
            stage = get_kind(c.value).stage
        except KeyError:
            stage = None
        if c.offered and stage in stages:
            out.add(c.value)
    return frozenset(out)


def test_crystal_setup_only_groups_are_not_kinds():
    groups = _setup_groups()
    listed = {c.value for ctx in (None, CTX) for c in base.options(PartialSelection(code="crystal"),
                                                                    ctx=ctx)["calc_type"]}
    for name in sorted(SETUP_ONLY):
        assert any(name in types for types in groups.values()), name
        assert name not in listed, name
    print("SETUP_ONLY %s: in SETUP_CALC_GROUPS, absent from %d listed kinds" % (sorted(SETUP_ONLY), len(listed)))


@pytest.mark.parametrize("mode", ("opt2d3", "opt2d12", "cif2d12"))
def test_crystal_calc_type_surfaces_agree(mode, monkeypatch):
    """Each surface read through its public path: the generator's built parser, the MCP tool schema,
    ``gui_setup.CALC_TYPES`` / ``SETUP_CALC_GROUPS`` and ``options()``; exact equality."""
    from mace.gui import setup as gui_setup
    gui = frozenset(gui_setup.CALC_TYPES[mode])
    if mode == "opt2d3":
        views = {"cli opt2d3 --calc-type": _cli_calc_types("CRYSTALOptToD3", monkeypatch),
                 "gui CALC_TYPES": gui, **{"mcp " + n: v for n, v in _mcp_d3_enums().items()}}
        deck_types = views["cli opt2d3 --calc-type"]
        assert len(set(views.values())) == 1, {n: sorted(v) for n, v in views.items()}
        assert _kinds_offered({"properties"}) == deck_types - SETUP_ONLY, sorted(deck_types)
    elif mode == "opt2d12":
        cli = _cli_calc_types("CRYSTALOptToD12", monkeypatch)
        deck_types = cli
        assert cli == _setup_groups()["regular"], (sorted(cli), sorted(_setup_groups()["regular"]))
        assert _kinds_offered({"scf", "module"}) == cli - SETUP_ONLY, sorted(cli)
        assert gui == _kinds_offered({"scf"}), sorted(gui)
    else:
        # mace convert (Crystal_d12/NewCifToD12.py main(), its parser at :2704) takes no --calc-type: the
        # calculation type comes from the options file or the menu, so there is no CLI set to compare
        parser = _built_parser("NewCifToD12", monkeypatch)
        assert not any(a.dest == "calc_type" for a in parser._actions)
        deck_types = gui
        assert gui == _kinds_offered({"scf"}), sorted(gui)
    print("%s: %d deck types %s compared" % (mode, len(deck_types), sorted(deck_types)))
    assert deck_types


# -- route parity (PS-ROUTE; Marcus round 68 "a", MARCUS_RULINGS.md:909-913) ---------------------------------------
# The follow-up route and the workflow-plan route offer the options, resolve the defaults (except the values a follow-up
# keeps from its parent on purpose) and write the input of the single setup. A row: code, route, checks, the calculation
# kinds and dimensionalities it runs, and the gate of a route or option that is not built yet: (its probe in
# ROUTE_GATES, its owner); the probe runs in the test, and once the owner builds it the row runs as a plain row and must
# pass at the owner's INT (WF-METHOD's, CRY-KW1's and LMP-SET1's rows are plain since INT-P1's tip 146173c6a).
# Checks (tests/route_parity.py): O options, D defaults, S shown defaults, W written input;
# CRYSTAL's H Hartree-Fock with spin (C-D2), T properties step types (C-D3), G GUESSP's plan flag and K:<row>
# CRY-KW1's rows (C-K). A difference found is a route_parity.DEFECTS entry, never a relaxed row. QE runs 3D to 0D
# ("we should support whatever QE actually supports", Marcus Djokic, 2026-11-14); FAKE runs 3D and 2D cells only;
# CRYSTAL's rows run MgO and Si_sp.out (3D).
_PLAN = "PX-C (P2-A): a plan step's code other than CRYSTAL is refused (workflow/spec.py:429-432)"
_PX_C_ASKS = "PX-C (P2-A): the planner does not ask {field} (BRF-P1Ba §5 Q-O3 a)"
_KW1 = tuple("K:" + f for f in route_parity.CRY_KW1_ROWS)
ROUTES = (
    ("fake", "cli:follow", "ODSW", ("SP", "OPT"), (3, 2), None),
    ("qe", "cli:follow", "ODSW", ("SP", "OPT"), (3, 2, 1, 0), None),
    ("lammps", "cli:follow", "ODSW", ("SP", "OPT", "MD"), (3, 2, 1, 0), None),
    ("qe", "gui:follow", "S", ("OPT",), (3,), None),
    ("lammps", "gui:follow", "S", ("OPT",), (3,), None),
    ("qe", "cli:next", "W", ("SP",), (3, 2, 1, 0), None),
    ("lammps", "cli:next", "W", ("SP",), (3, 2, 1, 0), None),
    ("qe", "cli:plan", "D", ("SP",), (3,), ("plan", _PLAN)),
    ("lammps", "cli:plan", "D", ("OPT",), (3,), ("plan", _PLAN)),
    ("qe", "gui:plan", "D", ("SP",), (3,), None),
    ("lammps", "gui:plan", "D", ("OPT",), (3,), None),
    # CRYSTAL (§1.8): the GUI builder's step forms against GUI Setup (C-O1, C-D1, C-W2), the planner against mace
    # convert (C-O1, C-D1, C-D2, C-W1, C-D3, GUESSP), CRY-KW1's rows on the single setup and the follow-up (C-K)
    ("crystal", "gui:plan", "O", ("OPT", "SP"), (3,), None),
    ("crystal", "gui:plan", "D", ("OPT",), (3,), None),
    ("crystal", "gui:plan", "W", ("SP",), (3,), None),
    ("crystal", "planner", "D", ("OPT", "SP"), (3,), None),
    ("crystal", "planner", "HW", ("OPT",), (3,), None),
    ("crystal", "planner", "T", ("D3",), (3,), None),
    ("crystal", "planner", "G", ("OPT",), (3,), None),
    ("crystal", "planner", "O", ("OPT",), (3,), None),
    ("crystal", "cli:follow", _KW1, ("OPT",), (3,), None),
    ("crystal", "planner", _KW1[:-1], ("OPT",), (3,), ("planner-kw1", _PX_C_ASKS)),
)
#: gate -> (its probe (code, kind, check, scratch folder) -> bool, the refusal type a route not built raises)
ROUTE_GATES = {
    "plan": (lambda code, kind, check, tmp: route_parity.probe_cli_plan(code, kind, route_parity._plan_cif(tmp)),
             lambda: __import__("mace.workflow.spec", fromlist=["SpecError"]).SpecError),
    "planner-kw1": (lambda code, kind, check, tmp: route_parity.planner_asks(check[2:], tmp), lambda: LookupError),
}


def _ase_reason(code, route, check, built):
    """The reason a row's product path needs ASE (§1.6), else None; a route not built raises before it would."""
    if not built:
        return None
    if code == "qe" and check in ("S", "W"):
        return "QE's writer writes the parent's record and the input with ASE's masses (qe/write.py _masses)"
    if code == "lammps" and check == "W":
        return "the LAMMPS writer types the force field with ASE (cli.py NO_ASE_WRITER)"
    if code == "crystal" and (route == "gui:plan" or check in ("D", "W") or check.startswith("K:")):
        return "mace convert reads CIF files with ASE (NewCifToD12, as GUI Setup runs it)"
    return None


MERGED = (("qe", ("SP", "OPT"), (3, 2, 1)), ("lammps", ("OPT",), (3, 2, 1, 0)))


def _route_rows():
    return [(code, route, check, kind, dim, owner) for code, route, checks, kinds, dims, owner in ROUTES
            for check in checks for kind in kinds for dim in dims]


def _rid(row):
    return "%s-%s-%s-%s-%d" % row[:5]


def _owner(row):
    """The owner text of a gated row (its field named for the planner's CRY-KW1 rows)."""
    code, route, check, kind, dim, gate = row
    if gate is None:
        return None
    return gate[1].format(field=check[2:])


def _status(test_id, owner, probed):
    entry = route_parity.DEFECTS.get(test_id)
    if owner and not probed:
        return "xfail(%s)" % owner.split(" ")[0]
    return "defect(%s)" % entry["defect"].split(":")[0] if entry else "green"


def test_routes_table_documents_owners():
    """§1.5: each gated row names its owner and a probe; each ``DEFECTS`` entry names FIX-P1's D-n or the work package
    that fixes it, records a difference, and belongs to a row that exists (an entry outliving its row is stale)."""
    rows = _route_rows()
    ids = {"test_route[%s]" % _rid(r) for r in rows}
    ids |= {"test_route_merged_questions[%s-%s-%d]" % (c, k, d) for c, kinds, dims in MERGED
            for k in kinds for d in dims}
    ids |= {"test_route_follow_up_keeps_only_recorded_parent_values[%s]" % c for c in KEPT}
    ids |= {"%s[%s]" % (t, n) for t in ("test_surface_parity_fields", "test_surface_parity_axes") for n in ALL}
    assert len(set(map(_rid, rows))) == len(rows)
    for row in rows:
        code, route, check, kind, dim, gate = row
        assert route in route_parity.ROUTES_KNOWN, row
        assert check in tuple("ODSWHTG") or check[2:] in route_parity.CRY_KW1_ROWS, row
        assert gate is None or gate[0] in ROUTE_GATES, row
        assert (gate is not None or route in ("cli:follow", "gui:follow", "gui:plan", "cli:next")
                or code == "crystal"), row
        if gate is not None:
            token = re.match(route_parity.OWNER_TOKEN, _owner(row))
            assert token and token.group(0) in route_parity.OWNERS_KNOWN, _owner(row)
    for test_id, entry in route_parity.DEFECTS.items():
        assert test_id in ids, "stale DEFECTS entry %s" % test_id
        assert re.match(r"(FIX-P1 D-\d+|(%s) \(P\d-[AB]\)): " % "|".join(route_parity.OWNERS_KNOWN),
                        entry["defect"]), entry["defect"]
        assert entry["diff"] or test_id.startswith("test_surface_parity_"), test_id
    print("ROUTES: %d rows; DEFECTS: %d entries (%s)" % (len(rows), len(route_parity.DEFECTS), ", ".join(
        sorted({e["defect"].split(":")[0] for e in route_parity.DEFECTS.values()}))))


@pytest.mark.parametrize("check", ("O", "D", "S", "W", "DEFECTS"))
def test_route_comparator_is_not_vacuous(check, tmp_path, dev_fakes, monkeypatch):
    """§1.7: on FAKE, a follow-up planted to add one choice (O), drop one default (D), show one other default (S) or
    write one other byte (W) is reported as exactly that key; ``check`` xfails only on the recorded difference."""
    from mace.codes import cli
    if check == "DEFECTS":
        monkeypatch.setitem(route_parity.DEFECTS, "x", {"defect": "FIX-P1 D-0: synthetic", "diff": {"k": [1, 2]}})
        with pytest.raises(pytest.xfail.Exception):
            route_parity.check("x", {"k": [1, 2]})
        for found, text in (({}, "x fixed: delete its DEFECTS entry"), ({"k": [1, 3]}, "the difference is not")):
            with pytest.raises(pytest.fail.Exception) as info:
                route_parity.check("x", found)
            assert text in str(info.value)
        with pytest.raises(AssertionError):
            route_parity.check("y", {"k": [1, 2]})
        return
    before = route_parity.follow_diff("fake", check, "OPT", 3, tmp_path / "before")
    if check == "O":
        asked = cli._Run.asked_specs

        def planted(self):
            import dataclasses
            return tuple(dataclasses.replace(s, choices=s.choices + ("Extra",),
                                             choice_labels=tuple(s.choice_labels or s.choices) + ("Extra",))
                         if s.key == "scf.tier" and self.parent_options else s for s in asked(self))
        monkeypatch.setattr(cli._Run, "asked_specs", planted)
        key = "scf.tier"
    elif check == "D":
        resolve = cli._resolve_run

        def planted(*args, **kw):
            out = resolve(*args, **kw)
            if args[7]:                                  # parent_options: the follow-up's call
                out[3].pop("scf.max_cycles")
            return out
        monkeypatch.setattr(cli, "_resolve_run", planted)
        key = "scf.max_cycles"
    elif check == "S":
        ask = cli._Run.ask

        def planted(self, typed, *args):
            return ask(self, {**typed, "scf.max_cycles": 7} if self.parent_options else typed, *args)
        monkeypatch.setattr(cli._Run, "ask", planted)
        key = "scf.max_cycles"
    else:
        write = cli._Run.write

        def planted(self, *args, **kw):
            status = write(self, *args, **kw)
            if self.parent_options:
                from pathlib import Path
                (deck,) = Path.cwd().glob("*.json")
                deck.write_text(deck.read_text(encoding="utf-8").replace('"OPT"', '"OPU"', 1), encoding="utf-8")
            return status
        monkeypatch.setattr(cli._Run, "write", planted)
        key = "F04_diamond_relax.json"
    after = route_parity.follow_diff("fake", check, "OPT", 3, tmp_path / "after")
    assert set(after) - set(before) == {key} and {k: after[k] for k in before} == before, (before, after)
    print("%s: the planted difference is reported as %s: %r" % (check, key, after[key]))


@pytest.mark.parametrize("row", _route_rows(), ids=_rid)
def test_route(row, tmp_path, dev_fakes, request):
    """One ``ROUTES`` row (§1.3, §1.4): the comparator's difference is empty, or the row's ``DEFECTS`` entry."""
    code, route, check, kind, dim, gate = row
    test_id = "test_route[%s]" % _rid(row)
    probed = True
    if gate is not None:
        probe, refusal = ROUTE_GATES[gate[0]]
        probed = probe(code, kind, check, tmp_path / "probe")
        if not probed:
            request.node.add_marker(pytest.mark.xfail(strict=True, raises=refusal(), reason=_owner(row)))
    reason = _ase_reason(code, route, check, probed)
    if reason:
        pytest.importorskip("ase", reason=reason)
    print("%s: %s" % (test_id, _status(test_id, _owner(row), probed)))
    folder = tmp_path / "row"
    if code == "crystal":
        found = route_parity.crystal_diff(route, check, kind, folder)
    elif route == "cli:follow":
        found = route_parity.follow_diff(code, check, kind, dim, folder)
    elif route == "gui:follow":
        found = route_parity.gui_follow_diff(code, kind, dim, folder)
    elif route == "cli:next":
        found = route_parity.cli_next_diff(code, kind, dim, folder)
    elif route == "cli:plan":
        found = route_parity.plan_diff(code, kind, folder)
    else:
        found = route_parity.gui_plan_diff(code, kind, folder)
    route_parity.check(test_id, found)


#: test 4's codes (CRYSTAL: the parent deck through d12_input_parser against opt2d12's follow-up options)
KEPT = ("fake", "qe", "lammps", "crystal")


@pytest.mark.parametrize("code", KEPT)
def test_route_follow_up_keeps_only_recorded_parent_values(code, tmp_path, dev_fakes):
    """§1.2 (CRT-P1-2 B5): the values a follow-up keeps from its parent (origin ``parent``, and the method axis) are
    exactly the keys the parent ran with (its record's ``run.options`` and ``run.method_json``, read without the child's
    route) that the single setup shows for the child; the B6 "a" keys only when the user set them."""
    test_id = "test_route_follow_up_keeps_only_recorded_parent_values[%s]" % code
    print("%s: %s" % (test_id, _status(test_id, None, True)))
    found = route_parity.crystal_kept_diff(tmp_path) if code == "crystal" else route_parity.kept_diff(code, tmp_path)
    route_parity.check(test_id, found)


@pytest.mark.parametrize("code,kind,dim", [(c, k, d) for c, kinds, dims in MERGED for k in kinds for d in dims],
                         ids=lambda v: str(v))
def test_route_merged_questions(code, kind, dim, tmp_path):
    """§1.3's M rows (CRT-P1-2 M8): the merged questions (QE's tiers, cutoff and k mesh; LAMMPS's What to optimize and
    Convergence) list the same choices on the single setup and the follow-up, and the follow-up shows the choice of the
    parent's values (the tier whose values equal them, else ``Custom…``)."""
    test_id = "test_route_merged_questions[%s-%s-%d]" % (code, kind, dim)
    require = ()
    if code == "lammps":
        require = ("min.convergence",)                  # LMP-SET1's Convergence list (LMP-SET1 §1.5)
    else:
        pytest.importorskip("ase", reason=_ase_reason("qe", "cli:follow", "S", True))
    print("%s: %s" % (test_id, _status(test_id, None, True)))
    route_parity.check(test_id, route_parity.follow_diff(code, "M", kind, dim, tmp_path, require))
