"""Route parity (PS-ROUTE; Marcus round 68 "a", MARCUS_RULINGS.md:909-913): the route drivers, the route probes, the
comparator and ``DEFECTS`` behind the ``ROUTES`` rows of ``tests/test_surface_parity.py``. No test functions here.

Every side of a row is read from the product in this process, never typed:

- **single setup** (``mace convert --code X``): ``mace.codes.cli``'s own parser, ``_typed`` and ``_Run`` on the
  parent's final structure (W compares the inputs written for one structure; the CIF reader is the single setup's
  only extra step and is covered by ``tests/test_cli_code_qe.py`` and ``tests/test_cli_code_lammps.py``);
- **cli:follow** (``mace convert --code X --batch <finished run>``): ``cli._convert`` itself on the argv, stopped at
  ``_Run.write`` (the run, the typed values and the namespace are kept; W then calls the real ``write``);
- **gui:follow, cli:next, cli:plan, gui:plan**: a probe (``probe_*``) says whether the route exists; a route that
  does not exist raises its own refusal, so the row's strict xfail names that refusal's type (``RouteRefused`` for
  a route that answers instead of raising).

The checks (one view each; ``diff`` compares two views key by key):

- **O** options: the offered keys and each choice key's offered set (``schema._offered_choices`` for the values the
  walk resolves its defaults from);
- **D** defaults: each resolved value and origin as the route writes it (``cli._resolve_run`` with the route's own
  parent values, the call ``_Run.write`` makes), plus the method axis (``method:name``, ``method:dispersion``);
- **S** shown defaults: the values the interactive walk shows as its defaults (the arguments ``_Run.ask`` passes to
  ``schema.ask``, resolved as ``schema._ask_layout`` resolves them; ``mace/codes/cli.py:775``, LMP-SET1's grant);
- **W** written input: the input files ``_Run.write`` writes, byte for byte (the ``.mace.json`` run record is D's;
  a drawn default, the MD seed, is the parent's on both sides);
- **M** merged questions: the choice list of each merged question and the choice shown for the walk's values.

CRYSTAL keeps its own Setup path (a legacy schema), so its rows (``crystal_diff``) read GUI Setup's run of the CLI
(``setup.run_setup``: mace convert and mace opt2d12 under ``answer_driver``), the GUI workflow builder's step forms
(``workflow_build.step_form``), the planner (``WorkflowPlanner``) and mace convert itself (``NewCifToD12.main``): O the
form rows' options, D the options and form values, W the decks, and H (Hartree-Fock with spin), T (the plan's
properties steps), G (GUESSP's plan flag) and ``K:<row>`` (CRY-KW1's rows) of PS-ROUTE §1.8.

What "same" means (PS-ROUTE §1.2, round 68's exception): with no parent, equal to the single setup's for every key;
with a parent, the exception set is what the parent **ran with**, read from the parent's record (``run.options`` and
``run.method_json``), never from the child's route: each such key has the parent's value (origin ``parent``), and every
other key equals the single setup's. The single setup (``reference``) is given the parent's method and the exception
set's values as the user's (a value it refuses as a flag stays the parent's), so the specs those values show or hide
are the same on both sides; a drawn default the parent did not record (an MD seed under an OPT parent) is compared by
its origin only. The one documented exception inside the exception set is
LAMMPS's B6 "a" (Marcus rounds 52-53, ``mace/codes/lammps/write.py`` ``DERIVED_KEYS``): a derived value the parent's
policy computed is the child's own rule, so it is compared with the single setup's.

``DEFECTS`` (§1.4, CRT-P1-2 M6): a row red at the base keeps its assertion; its entry records the exact difference.
The row xfails only when the comparator's difference equals the recorded one, fails with "<id> fixed: delete its
DEFECTS entry" when it is empty, and fails with the actual difference otherwise. FIX-P1 deletes an entry with its
fix; an entry owned by a sibling (``owner``) is deleted by INT-P1 at that sibling's merge.

Module level imports ``mace.codes`` only (§1.6: ci311 has no ASE); everything else is imported inside the function
that uses it, and a product path that needs ASE calls ``pytest.importorskip`` in that row only.
"""
import mace.codes as codes

#: a key one side lists and the other does not
ABSENT = "<absent>"
#: the routes a row may name (§1.1)
ROUTES_KNOWN = ("cli:follow", "gui:follow", "cli:next", "cli:plan", "planner", "gui:plan")
#: a work package's name in an owner text (§1.5: CODE-FOLLOW, MCP-CODES, PX-C, PX-F1, QL-NEXT, P2-B)
OWNER_TOKEN = r"\b[A-Z][A-Z0-9]{0,4}-[A-Z0-9]+[a-z]?\b"
#: the owners a strict xfail or another work package's DEFECTS entry may name (§1.5; the P1-B siblings' gates and
#: entries left with their merges into INT-P1's tip 146173c6a)
OWNERS_KNOWN = ("CODE-FOLLOW", "PX-C", "MCP-CODES")

# The defects (each entry names its owner): each text says where the routes part, as
# {"defect": text, "diff": {key: [expected, actual]}}, the single setup's (or the parent's value) first, then the
# other route's (the follow-up's, the planner's, the builder's). None is open.

#: row id -> {"defect": text, "diff": {key: [expected, actual]}}; see the module docstring
DEFECTS = {}


# --- the comparator -------------------------------------------------------------------------------------------------

def plain(value):
    """A value in JSON form (tuples -> lists, mappings -> dicts), so both sides compare alike."""
    import json
    from mace.codes import schema
    return json.loads(json.dumps(schema._thaw(value), sort_keys=True, default=str))


def diff(expected, actual):
    """``{key: [expected, actual]}`` for every key whose entries differ (``ABSENT`` for a missing key)."""
    out = {}
    for key in sorted(set(expected) | set(actual), key=str):
        a, b = expected.get(key, ABSENT), actual.get(key, ABSENT)
        if plain(a) != plain(b):
            out[key] = [plain(a), plain(b)]
    return out


def check(row_id, found):
    """§1.4: ``found`` (a ``diff``) is empty, or equals the row's ``DEFECTS`` entry (then the row xfails)."""
    import pytest
    entry = DEFECTS.get(row_id)
    if entry is None:
        assert not found, "%s: the routes differ: %r" % (row_id, found)
        return
    if not found:
        pytest.fail("%s fixed: delete its DEFECTS entry (%s)" % (row_id, entry["defect"]))
    if plain(found) != plain(entry["diff"]):
        pytest.fail("%s: the difference is not %s's: %r" % (row_id, entry["defect"].split(":")[0], found))
    pytest.xfail(entry["defect"])


def with_defects(names, test):
    """``names`` as the parameters of ``test``: a name with a ``DEFECTS`` entry ``"<test>[<name>]"`` is marked as its
    strict xfail (the existing surface tests assert, so their entries need no recorded ``diff``)."""
    import pytest
    out = []
    for name in names:
        entry = DEFECTS.get("%s[%s]" % (test, name))
        out.append(name if entry is None else
                   pytest.param(name, marks=pytest.mark.xfail(strict=True, reason=entry["defect"])))
    return out


# --- fixtures: the finished parents ---------------------------------------------------------------------------------

#: code -> (role, kind) -> dimensionality -> the committed finished run whose final structure the child reads.
#: Roles: ``default`` (its record holds the single setup's defaults: O, W), ``method`` (a method other than the single
#: setup's default: D) and ``set`` (values the user set: S, M). QE: the PQ-HPCC fixtures (tests/data/qe/MANIFEST.json;
#: F04 ran PBE, ``F04_diamond_relax.pwo:59`` "Exchange-correlation= PBE"), the record written by the single setup with
#: ``ARGV``; LAMMPS: PL-HP1's runs with their own records (tests/data/lammps/MANIFEST.json: h2 SP, h3 OPT, h5 MD; the
#: method parent h7-diamond-opt-boxrelax-uff ran UFF with the cell relaxed, and is the 3D set parent too (its user
#: value lammps.box_relax); the other set parents' user values: h7-hBN-opt-boxrelax (lammps.box_relax) and
#: h4-EC-ftol1e-12 (min.force_tol 1e-12, min.max_steps 5000); every parent completed, as a follow-up needs (the
#: MIN_MAXITER runs h4-EC-ftol0 and h4-diamond-rattled-maxiter3 are refused, tests/test_fix_p1a_follow.py); the dev
#: fake: QE's structures in a FAKE output document. QE 0D: PQ-H0's EC run in a Martyna-Tuckerman box (F26).
_QE = {3: "F04_diamond_relax", 2: "F08a_hbn_relax_2d", 1: "F24_polyacetylene_v20", 0: "F26_ec_mt_vac20"}
#: h2-hBN-sp kept no log (MANIFEST.json: its final dump only), so the 2D SP child reads the 2D OPT run
_LMP = {"SP": {3: "h2-diamond-sp", 2: "h3-hBN-opt", 1: "h2-polyacetylene-sp", 0: "h2-EC-sp"},
        "OPT": {3: "h3-diamond-opt", 2: "h3-hBN-opt", 1: "h3-polyacetylene-opt", 0: "h3-EC-opt"},
        "MD": {3: "h5-diamond-md", 2: "h5-hBN-md", 1: "h5-polyacetylene-md", 0: "h5-EC-md"}}
_LMP_SET = {3: "h7-diamond-opt-boxrelax-uff", 2: "h7-hBN-opt-boxrelax", 1: "h3-polyacetylene-opt", 0: "h4-EC-ftol1e-12"}
PARENTS = {
    "qe": {**{("default", k): _QE for k in ("SP", "OPT")}, ("method", "OPT"): _QE, ("set", "OPT"): _QE},
    "lammps": {**{("default", k): _LMP[k] for k in _LMP},
               ("method", "OPT"): {3: "h7-diamond-opt-boxrelax-uff", 2: "h7-hBN-opt-boxrelax",
                                   1: "h3-polyacetylene-opt", 0: "h4-EC-ftol1e-12"},
               ("set", "OPT"): _LMP_SET},
    "fake": {**{("default", k): {3: _QE[3], 2: _QE[2]} for k in ("SP", "OPT")},
             ("method", "OPT"): {3: _QE[3], 2: _QE[2]}, ("set", "OPT"): {3: _QE[3], 2: _QE[2]}},
}
#: the single setup's flags that make a parent's record (QE and FAKE; LAMMPS's records are the runs' own): F04's
#: method for QE (PBE without dispersion), HSE06 for FAKE (its default is PBE, ``models["dft"]``), Tight tiers
ARGV = {
    ("qe", "method"): ("--method-functional", "PBE", "--method-dispersion", "none"),
    ("qe", "set"): ("--scf-tier", "Tight", "--opt-tier", "Tight"),
    ("fake", "method"): ("--method-dft", "HSE06"),
    ("fake", "set"): ("--scf-tier", "Tight"),
}


class Parent:
    """A finished run in its own folder: the output the child reads, its final structure and its record."""

    def __init__(self, code, out, structure, record, dim):
        self.code, self.out, self.structure, self.record, self.dim = code, out, structure, record, dim

    @property
    def options(self):
        return dict((self.record.get("run") or {}).get("options") or {})

    @property
    def method(self):
        """The method the parent ran, from ``run.method_json`` (the QE method specs are ``record=False``,
        ``qe/schema.py`` ``method.functional``/``method.dispersion``, so ``run.options`` holds no ``method.*`` key)."""
        import json
        raw = (self.record.get("run") or {}).get("method_json")
        return json.loads(raw) if raw else {}


def _qe_output(case, folder):
    import shutil
    from helpers import REPO_ROOT
    src = REPO_ROOT / "tests" / "data" / "qe" / case
    folder.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if f.suffix != ".pwi":                    # the child reads the output (and its XML), never the input
            shutil.copyfile(f, folder / f.name)
    return folder / (case + ".pwo")


def _fake_output(case, kind, folder):
    import json
    from mace.codes.devfakes import fake
    structure = codes.get("qe").final_structure(_qe_output(case, folder / "qe-source"))
    out = folder / (case + ".out.json")
    out.write_text(json.dumps({fake.OUTPUT_MARK: "fake", "status": "completed", "calc": {"calc_type": kind},
                               "final_structure": structure.to_dict()}, sort_keys=True), encoding="utf-8")
    return out


def parent_run(code, role, kind, dim, folder):
    """The finished ``code`` run of ``PARENTS[code][(role, kind)][dim]`` in ``folder``, with its record where
    ``cli._source`` reads it. LAMMPS: the run's own record (written by ``write_input`` when PL-HP1 ran it). QE and FAKE:
    the single setup (``single_run``) with ``ARGV`` on the run's final structure, then ``write_input``'s own
    ``.mace.json`` when ASE is importable (QE's writer needs it), else the same record's ``run.options`` from
    ``schema.provenance_settings`` (the writer's map without the values it computes from the structure) and its
    ``run.method_json``; FAKE's writer writes no record, so FAKE's is always the latter."""
    import json
    from pathlib import Path
    backend = codes.get(code)
    case = PARENTS[code][(role, kind)][dim]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if code == "lammps":
        from test_codes_lammps_read import assemble
        out = assemble(case, folder)
        record = json.loads(out.with_suffix(".mace.json").read_text(encoding="utf-8"))
        return Parent(code, out, backend.final_structure(out), record, dim)
    out = _qe_output(case, folder) if code == "qe" else _fake_output(case, kind, folder)
    structure = backend.final_structure(out)
    run, typed, ns = single_run(code, kind, structure, case, out, ARGV.get((code, role), ()), dim)
    if code != "fake" and has_ase():
        names = written(run, typed, ns, folder / "parent-writer")
        (name,) = [n for n in names if n.endswith(".mace.json")]
        record = json.loads(names[name])
    else:
        record = _record(run, typed)
    out.with_suffix(".mace.json").write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
    return Parent(code, out, structure, record, dim)


def has_ase():
    try:
        import ase  # noqa: F401
    except ImportError:
        return False
    return True


def _record(run, typed):
    """A run record's ``material_id``, ``periodicity``, ``run.options`` and ``run.method_json`` as the writers fill
    them (``cli._calc``'s options map, ``RunRecord``'s ``canonical_json(method.to_dict())``)."""
    from mace.codes import cli
    from mace.core.identity import canonical_json
    sel, specs_, vals, resolved, refusals, method = cli._resolve_run(
        run.backend, run.code, run.calc_type, run.method_class, run.n, typed, run.model, None, None)
    assert not refusals, refusals
    calc = cli._calc(run.backend, run.code, run.calc_type, method, specs_, resolved, run.material)
    return {"material_id": run.material, "periodicity": run.n, "schema": 1,
            "run": {"code": run.code, "options": plain(calc.settings["options"]),
                    "method_json": canonical_json(method.to_dict())}}


# --- the routes -----------------------------------------------------------------------------------------------------

def at_dimensionality(structure, dim):
    """``structure`` as the single setup reads it at ``dim`` periodic dimensions: a CIF's atoms become a
    ``Structure`` with ``pbc_for(dim)`` (``cli._structure``, ``Structure.from_ase``); here the same through
    ``Structure.from_cell`` (no ASE), the vacuum axes being the last ones as ``pbc_for`` orders them."""
    if dim is None or structure.periodicity == dim:
        return structure
    from mace.core.dimensionality import pbc_for
    from mace.core.structure import Structure
    return Structure.from_cell(list(structure.numbers), [list(p) for p in structure.positions],
                               [list(v) for v in structure.lattice], pbc=pbc_for(dim))


def single_run(code, kind, structure, material, path, argv=(), dim=None):
    """The single setup (``mace convert --code <code> --batch --calc-type <kind> --dimensionality <dim> <argv>``) on
    ``structure``: the convert parser's namespace, ``cli._typed`` and a ``cli._Run`` with no parent, its axes set as
    ``--batch`` sets them. (run, typed, ns)."""
    from mace.codes import cli
    backend = codes.get(code)
    method_class = cli._method_class(backend)
    parser, found, model_dest = cli._parser(code, backend, kind, method_class)
    dims = () if dim is None else ("--dimensionality", str(dim))
    ns = parser.parse_args(["--batch", "--calc-type", kind, *dims, *argv, str(path)])
    typed = cli._typed(ns, found, None)
    typed.pop("calc_type", None)
    model = getattr(ns, model_dest) if model_dest else None
    run = cli._Run(backend, code, kind, method_class, path, at_dimensionality(structure, dim), None, material, None)
    run.set_axes(ns.dimensionality, kind, model)
    return run, typed, ns


class _Stop(Exception):
    pass


def follow_run(code, kind, out, argv=()):
    """``mace convert --code <code> --batch --calc-type <kind> <argv> <out>`` through ``cli._convert``, stopped at
    ``_Run.write``: (run, typed, ns) as ``_convert`` hands them to ``write``."""
    from mace.codes import cli
    got = {}

    def stop(self, typed, ns, **kw):
        got.update(run=self, typed=typed, ns=ns)
        raise _Stop()
    original = cli._Run.write
    cli._Run.write = stop
    try:
        cli._convert(["--code", code, "--batch", "--calc-type", kind, *argv, str(out)])
    except _Stop:
        pass
    finally:
        cli._Run.write = original
    assert got, "mace convert --code %s returned before writing" % code
    return got["run"], got["typed"], got["ns"]


# --- the views ------------------------------------------------------------------------------------------------------

def _kept_values(run, ns):
    """The parent values the route resolves with (``_Run.write``: the backend's hook, else ``_resolve_run``'s own)."""
    return run.parent_values(ns, run.structure, interactive=False)


def resolved(run, typed, ns):
    """``cli._resolve_run`` as ``_Run.write`` calls it: (resolved with origins, the method descriptor)."""
    from mace.codes import cli
    sel, specs_, vals, res, refusals, method = cli._resolve_run(
        run.backend, run.code, run.calc_type, run.method_class, run.n, typed, run.model, run.parent_options,
        _kept_values(run, ns))
    assert not refusals, refusals
    return res, method


def defaults_view(run, typed, ns):
    """D: {key: [value, origin]} of every resolved spec, and the method axis."""
    res, method = resolved(run, typed, ns)
    out = {k: [plain(r.value), r.origin] for k, r in res.items()}
    out["method:name"] = [method.name, "method"]
    out["method:dispersion"] = [method.dispersion or "none", "method"]
    return out


def walk_arguments(run, typed):
    """What the interactive walk hands ``schema.ask`` (``_Run.ask`` with the axes given as ``--batch``'s are; an axis
    question it still asks, MD's ensemble, is answered with Enter): (specs, selection, keyword arguments)."""
    from mace.codes import schema
    from mace.utils import piped_answers, ui
    got = {}

    def stop(specs, selection, **kw):
        got.update(specs=tuple(specs), selection=selection, kw=kw)
        raise _Stop()
    saved = (schema.ask, piped_answers.read_answer, ui.print)
    schema.ask, piped_answers.read_answer, ui.print = stop, (lambda prompt: ""), (lambda *a, **k: None)
    try:
        model_dest = "convert_model" if run.model is not None else None
        run.ask(typed, run.n, True, model_dest, run.model)
    except _Stop:
        pass
    finally:
        schema.ask, piped_answers.read_answer, ui.print = saved
    assert got, "the walk asked nothing"
    return got["specs"], got["selection"], got["kw"]


def shown(run, typed):
    """The values the walk shows as its defaults: ``schema._ask_layout``'s ``resolve()`` over the walk's arguments."""
    from mace.codes import schema
    specs, sel, kw = walk_arguments(run, typed)
    res = schema.validate_with_origins(specs, dict(kw.get("values") or {}), sel, ctx=kw.get("ctx"),
                                       tier=kw.get("tier"), parent_values=kw.get("parent_values"),
                                       mapped=kw.get("mapped"), source="plan")[0]
    return specs, sel, kw, res


def shown_view(run, typed):
    """S: {key: value} the walk shows (values only: a parent's value given as ``values`` or as ``parent_values``
    shows alike)."""
    _, _, _, res = shown(run, typed)
    return {k: plain(r.value) for k, r in res.items()}


def options_view(run, typed):
    """O: {key: None | sorted offered values} of the specs the walk asks, for the values it shows."""
    from mace.codes import schema
    specs, sel, kw, res = shown(run, typed)
    values = {k: r.value for k, r in res.items()}
    out = {}
    for spec in specs:
        if spec.type in ("choice", "dynamic_choice"):
            out[spec.key] = sorted(str(c.value) for c in schema._offered_choices(spec, values, kw.get("ctx"),
                                                                                 run.code) if c.offered)
        else:
            out[spec.key] = None
    return out


def merged_view(run, typed, require=()):
    """M: {"<question id>:choices": [[label, offered], ...], "<question id>:shown": label} of the layout's merged
    questions, for the values the walk shows; ``LookupError`` when a question of ``require`` is not in the layout."""
    from mace.codes import schema
    specs, sel, kw, res = shown(run, typed)
    layout = kw.get("layout")
    values = {k: r.value for k, r in res.items()}
    merged = {m.id: m for m in (layout.merged if layout is not None else ())}
    missing = [q for q in require if q not in merged]
    if missing:
        raise LookupError("%s has no merged question %s" % (run.label, ", ".join(missing)))
    out = {}
    for qid, m in merged.items():
        options = schema.merged_options(m, sel.dimensionality, values, kw.get("ctx"))
        out[qid + ":choices"] = [[o.label, o.offered] for o in options]
        out[qid + ":shown"] = schema.merged_default(m, sel.dimensionality, values, options).label
    return out


def written(run, typed, ns, folder):
    """W: {file name: bytes} that ``_Run.write`` writes into ``folder`` (``--batch``: nothing asked)."""
    import os
    from pathlib import Path
    from mace.codes import cli
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    before = os.getcwd()
    os.chdir(folder)
    try:
        status = cli._Run.write(run, typed, ns, interactive=False, options_file=None)
    finally:
        os.chdir(before)
    assert status == 0
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()}


def _values_only(obj):
    """A JSON document with each ``options`` map reduced to its values (the origins and notes are D's)."""
    if isinstance(obj, list):
        return [_values_only(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
    for k, v in obj.items():
        if k == "options" and isinstance(v, dict) and all(isinstance(e, dict) and "value" in e for e in v.values()):
            out[k] = {key: e["value"] for key, e in v.items()}
        else:
            out[k] = _values_only(v)
    return out


def written_diff(expected, actual):
    """W's difference: {file: the changed lines (``difflib``, no context; "-" expected, "+" actual)}, or
    ``[ABSENT, WRITTEN]`` for a file one side does not write (its text is the other row's to compare)."""
    import difflib
    out = {}
    for name in sorted(set(expected) | set(actual)):
        a, b = expected.get(name, ABSENT), actual.get(name, ABSENT)
        if a == b:
            continue
        if ABSENT in (a, b):
            out[name] = [ABSENT if a == ABSENT else WRITTEN, ABSENT if b == ABSENT else WRITTEN]
            continue
        if not isinstance(a, str):
            import json
            a, b = (json.dumps(x, indent=0, sort_keys=True) for x in (a, b))
        out[name] = [line for line in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0)
                     if not line.startswith(("---", "+++", "@@"))]
    return out


WRITTEN = "<written>"


def written_view(run, typed, ns, folder):
    """W: {file name: text} of the input files ``_Run.write`` writes, byte for byte. The ``.mace.json`` run record is
    MACE's provenance, not the code's input (its options and origins are D's); a JSON input (FAKE's deck, which
    embeds the options map) is compared with its ``options`` maps reduced to their values."""
    import json
    out = {}
    for name, data in written(run, typed, ns, folder).items():
        if name.endswith(".mace.json"):
            continue
        text = data.decode("utf-8", "replace")
        if name.endswith(".json"):
            # its "parent" record is provenance (where the follow-up came from), left out as the .mace.json is
            out[name] = {k: v for k, v in _values_only(json.loads(text)).items() if k != "parent"}
        else:
            out[name] = text
    return out


# --- the exception set (§1.2) ---------------------------------------------------------------------------------------

def _derived_keys(code):
    """B6 "a" (Marcus rounds 52-53): the keys whose parent value is kept only when the user set it (LAMMPS's
    ``write.DERIVED_KEYS``); () for a code without such a rule."""
    import importlib
    try:
        return tuple(getattr(importlib.import_module("mace.codes.%s.write" % code), "DERIVED_KEYS", ()))
    except ImportError:
        return ()


#: the origins a child keeps from its parent's record where the code has no B6 "a" keys (MIXED §2.5a)
GIVEN_ORIGINS = ("user", "parent", "parent-mapped")


def kept(parent, child_specs):
    """The exception set, read from the parent's record (never from the child's route): {key: the parent's value}
    for each option the parent ran with that the child has a spec for (B6 "a" keys only when the user set them),
    and the method axis (``method:name``, ``method:dispersion``) from ``run.method_json``."""
    derived = _derived_keys(parent.code)
    keys = {s.key for s in child_specs}
    out = {}
    for key, entry in parent.options.items():
        if key not in keys or not isinstance(entry, dict) or entry.get("value") is None:
            continue
        if key in derived and entry.get("origin") != "user":
            continue
        if not derived and entry.get("origin") not in GIVEN_ORIGINS:
            continue
        out[key] = entry["value"]
    method = parent.method
    if method and "method.functional" in keys:
        out["method.functional"] = method.get("name")
        out["method.dispersion"] = method.get("dispersion") or "none"
    if method:
        out["method:name"] = method.get("name")
        out["method:dispersion"] = method.get("dispersion") or "none"
    return out


def method_argv(parent, kind):
    """The single setup's flags for the parent's method: the QE functional and dispersion specs, else the model flag
    (LAMMPS's force field, FAKE's method)."""
    from mace.codes import cli
    backend = codes.get(parent.code)
    method_class = cli._method_class(backend)
    keys = {s.key for s in cli.specs(parent.code, kind, method_class=method_class)}
    method = parent.method
    if not method:
        return []
    if "method.functional" in keys:
        return ["--method-functional", method["name"], "--method-dispersion", method.get("dispersion") or "none"]
    if cli._models(backend, method_class):
        return ["--method-%s" % method_class.replace("_", "-"), method["name"]]
    return []


def child_specs(code, kind):
    """Every spec a child of ``kind`` can have (``cli.specs``, visible or not)."""
    from mace.codes import cli
    return cli.specs(code, kind, method_class=cli._method_class(codes.get(code)))


def canonical(code, kind, values):
    """Record values (JSON) as typed values of the single setup (``schema.coerce``, source ``plan``, as
    ``cli._typed`` reads an options file)."""
    from mace.codes import schema
    by_key = {s.key: s for s in child_specs(code, kind)}
    return {k: schema.coerce(by_key[k], v, source="plan") for k, v in values.items() if k in by_key}


def reference(parent, kind, folder, values=None):
    """The single setup the follow-up of ``parent`` is compared with: ``mace convert --code X --batch`` on the
    parent's final structure with the parent's method and ``values`` (default: every value of the exception set)
    given. (run, typed, ns, kept)."""
    k = kept(parent, child_specs(parent.code, kind))
    run, typed, ns = single_run(parent.code, kind, parent.structure, _material(parent), parent.out,
                                method_argv(parent, kind), parent.dim)
    given = {key: v for key, v in k.items() if not key.startswith("method:")} if values is None else values
    for key, value in canonical(parent.code, kind, given).items():
        if _accepts(run, {**typed, key: value}):    # a value the single setup refuses as a flag stays the parent's
            typed[key] = value
    return run, typed, ns, k


def _accepts(run, typed):
    from mace.codes import cli
    return not cli._resolve_run(run.backend, run.code, run.calc_type, run.method_class, run.n, typed, run.model,
                                None, None)[4]


def _material(parent):
    return str(parent.record.get("material_id") or "")


def drawn(run, typed, ns):
    """The keys whose default is a fresh draw (``draw_seed``: a seed recorded per run): two resolutions differ."""
    first, _ = resolved(run, typed, ns)
    second, _ = resolved(run, typed, ns)
    return {k for k in first if plain(first[k].value) != plain(second.get(k, first[k]).value)}


#: the number every seed draw gives inside ``same_draw`` (any value below ``schema.SEED_LIMIT``)
SAME_DRAW = 424242


class same_draw:
    """Every seed drawn while entered is ``SAME_DRAW``: ``schema._resolve_all`` draws an unset seed with
    ``secrets.randbelow`` (the function patched here), so two writes that each draw one write the same number."""

    def __enter__(self):
        import secrets
        self.saved, secrets.randbelow = secrets.randbelow, (lambda n: SAME_DRAW % n)

    def __exit__(self, *exc):
        import secrets
        secrets.randbelow = self.saved


DRAWN = "<drawn>"


def as_parent(single, parent_kept, drawn_keys=()):
    """D's expected follow-up view: the reference's, each kept option with origin ``parent`` (the reference was given
    it), a drawn value not kept from the parent as ``DRAWN`` (its origin still compared)."""
    out = {}
    for key, entry in single.items():
        if key in parent_kept and not key.startswith("method:"):
            entry = [plain(parent_kept[key]), "parent"]
        elif key in drawn_keys:
            entry = [DRAWN, entry[1]]
        out[key] = entry
    return out


def mask_drawn(view, drawn_keys, parent_kept):
    return {k: ([DRAWN, e[1]] if k in drawn_keys and k not in parent_kept else e) for k, e in view.items()}


# --- the probes: does the route exist? (run inside the test, never at collection; §1.3) -----------------------------

class RouteRefused(AssertionError):
    """A route that is not built answers instead of raising (the GUI's note): its text, as the row's refusal."""


def probe_gui_follow(code, kind, folder):
    """``gui:follow``: GUI Setup reads a finished run (``code_setup._cif`` returns its path, not ``NO_CIF``)."""
    from mace.gui import code_setup
    out = _parent_for(code, "S", kind, 3, folder).out
    path, note = code_setup._cif(Root(out.parent), {"path": out.name})
    return path is not None


def plan_spec(code, kind, cif):
    """A one-step plan whose step names ``code`` (``mace workflow --spec``'s format, ``workflow/spec.py``)."""
    return {"version": 2, "inputs": {"type": "cif", "files": [str(cif)]}, "sequence": [kind],
            "steps": {"%s_1" % kind: {"code": code}}}


def probe_cli_plan(code, kind, cif):
    """``cli:plan``: the plan validation accepts a ``code: <code>`` step (``spec.py:429-432`` refuses it)."""
    from mace.workflow import spec
    try:
        spec.validate_spec(plan_spec(code, kind, cif), cif.parent)
    except spec.SpecError:
        return False
    return True


def probe_gui_plan(code, kind, folder):
    """``gui:plan``: the GUI workflow builder writes a draft step's ``code`` into its spec (PX-F1, P3-A)."""
    import json
    from mace.gui import workflow_build
    cif = _plan_cif(folder)
    inp = workflow_build.Inputs(kind="cif", folder=cif.parent, files=[cif], materials=[cif.stem])
    built = json.loads(workflow_build.spec_files(inp, {"sequence": [kind], "steps": {"%s_1" % kind: {"code": code}}})
                       ["spec.json"])
    return ((built.get("steps") or {}).get("%s_1" % kind) or {}).get("code") == code


class Root:
    """The served folder as ``code_setup`` reads it (``state.resolve``)."""

    def __init__(self, root):
        from pathlib import Path
        self.root = Path(root).resolve()

    def resolve(self, rel, must_exist=True):
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise PermissionError("outside the served directory")
        return p


class _Handler:
    def __init__(self, st):
        self.state, self.headers, self.out = st, {}, None

    def _json(self, obj, status=200, timing=""):
        import json
        self.out = (status, json.loads(json.dumps(obj)))

    def _error(self, status, message):
        self.out = (status, {"error": message})


def plan_view(code, kind, cif):
    """``cli:plan`` D: the plan's resolved settings of its one step (``spec.resolve_defaults``), {key: value}; the
    validation raises ``SpecError`` while plans run one code."""
    from mace.workflow import spec
    try:
        checked = spec.validate_spec(plan_spec(code, kind, cif), cif.parent)
    except spec.SpecError as exc:            # the row's refusal only when it is the one-code rule's
        assert 'needs a version 2 spec ("version": 2)' in str(exc), str(exc)
        raise
    (step,) = spec.resolve_defaults(checked, cif.parent).values()
    return {k: plain(v) for k, v in (step.get("settings") or {}).items()}


# --- the rows -------------------------------------------------------------------------------------------------------

#: check -> the parent's role (``PARENTS``)
ROLE = {"O": "default", "D": "method", "S": "set", "W": "default", "M": "set"}


def _parent_for(code, check, kind, dim, folder):
    role = ROLE[check]
    pkind = kind if role == "default" and (role, kind) in PARENTS[code] else "OPT"
    return parent_run(code, role, pkind, dim, folder / "parent")


def follow_diff(code, check, kind, dim, folder, require=()):
    """The ``cli:follow`` row ``check`` of a ``kind`` child on the ``dim`` parent: the comparator's difference
    (expected from the single setup, actual from the follow-up)."""
    parent = _parent_for(code, check, kind, dim, folder)
    child, ctyped, cns = follow_run(code, kind, parent.out)
    if check in ("O", "W"):
        single, styped, sns = single_run(code, kind, parent.structure, _material(parent), parent.out, (), dim)
        if check == "O":
            return diff(options_view(single, styped), options_view(child, ctyped))
        # a drawn default (the MD seed) is drawn anew in the follow-up unless the user set it on the parent (the
        # LAMMPS contract, G6; B6 "a"): the single setup is given a user-set one, and both writes draw the same number
        d = drawn(single, styped, sns)
        styped.update(canonical(code, kind, {k: e["value"] for k, e in parent.options.items()
                                             if k in d and e.get("origin") == "user"}))
        with same_draw():
            return written_diff(written_view(single, styped, sns, folder / "single"),
                                written_view(child, ctyped, cns, folder / "follow"))
    single, styped, sns, k = reference(parent, kind, folder)
    if check == "D":
        d = drawn(single, styped, sns)
        return diff(as_parent(defaults_view(single, styped, sns), k, d),
                    mask_drawn(defaults_view(child, ctyped, cns), d, k))
    if check == "S":
        return diff(shown_view(single, styped), shown_view(child, ctyped))
    return diff(merged_view(single, styped, require), merged_view(child, ctyped, require))


def kept_diff(code, folder, kind="OPT", dim=3):
    """Test 4 (§1.2): the keys the follow-up keeps from its parent (origin ``parent``, and the method axis) are
    exactly the parent's recorded keys that the single setup shows for the child: {key: [parent's, child's]}."""
    parent = parent_run(code, "method", "OPT", dim, folder / "parent")
    child, ctyped, cns = follow_run(code, kind, parent.out)
    single, styped, sns, k = reference(parent, kind, folder)
    shown_keys = set(defaults_view(single, styped, sns))
    expected = {key: plain(v) for key, v in k.items() if key in shown_keys}
    view = defaults_view(child, ctyped, cns)
    actual = {key: e[0] for key, e in view.items() if e[1] == "parent" or key.startswith("method:")}
    return diff(expected, actual)


# --- the routes not built yet (§1.3): each driver raises the refusal of the route as it is -------------------------

def probe_lammps_convergence():
    """LMP-SET1's Convergence list (LMP-SET1 §1.5): LAMMPS's OPT layout has the merged question ``min.convergence``."""
    from mace.codes.lammps import prompts
    from mace.core.selection import PartialSelection
    layout = prompts.layout(PartialSelection(code="lammps", calc_type="OPT", dimensionality=3))
    return any(m.id == "min.convergence" for m in layout.merged)


def gui_follow_diff(code, kind, dim, folder):
    """``gui:follow`` S: the Setup form posted with the finished run as its document shows the follow-up's defaults
    (the ``cli:follow`` reference's shown values); ``RouteRefused`` with the form's note while GUI Setup reads CIFs only
    (``code_setup.py:21`` ``NO_CIF``)."""
    from mace.gui import code_setup, server
    parent = _parent_for(code, "S", kind, dim, folder)
    root = parent.out.parent
    h = _Handler(Root(root))
    server._setup_form_route(h, {"selection": {"code": code, "calc_type": kind}, "values": {},
                                 "path": parent.out.relative_to(root).as_posix()})
    status, form = h.out
    assert status == 200, form
    if form["subject"].get("note") == code_setup.NO_CIF:
        raise RouteRefused(form["subject"]["note"])
    single, styped, sns, k = reference(parent, kind, folder)
    # like for like: the form's resolved values (visible keys, no display policy; the calculation type is its axis)
    return diff({key: v for key, v in shown_view(single, styped).items() if v is not None},
                {key: plain(v) for key, v in form["values"].items() if key != "calc_type"})


def cli_next_diff(code, kind, dim, folder):
    """``cli:next`` W: ``mace next --batch <finished run>`` (through ``mace_cli``) writes the input
    ``mace convert --code <code> --batch <run>`` writes."""
    import subprocess
    import sys
    from helpers import REPO_ROOT, mace_env
    parent = _parent_for(code, "W", kind, dim, folder)
    env = mace_env(folder, USER="tester")
    env.pop("PYTHONPATH", None)
    site = folder / "site.toml"
    site.write_text("", encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    work = folder / "next"
    work.mkdir()
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "next", "--batch",
                           "--calc-type", kind, str(parent.out)], cwd=str(work), env=env, capture_output=True,
                          text=True, timeout=170)
    assert proc.returncode == 0, proc.stderr[-2000:]
    child, ctyped, cns = follow_run(code, kind, parent.out)
    return written_diff(written_view(child, ctyped, cns, folder / "follow"),
                        {p.name: p.read_text(encoding="utf-8") for p in sorted(work.iterdir())
                         if p.is_file() and not p.name.endswith(".mace.json")})


#: the CIF of the plan rows (a suite structure, 3D)
PLAN_CIF = ("examples", "suite", "2-dense-3d", "diamond", "OPT", "diamond_opt.cif")


def _plan_cif(folder):
    import shutil
    from helpers import REPO_ROOT
    folder.mkdir(parents=True, exist_ok=True)
    cif = folder / PLAN_CIF[-1]
    shutil.copyfile(REPO_ROOT.joinpath(*PLAN_CIF), cif)
    return cif


def _plan_reference(code, kind, cif):
    """The single setup on the plan's CIF (``mace convert --code <code> --batch``): {key: value} (ASE reads CIFs)."""
    import pytest
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE (cli.py NO_ASE)")
    from mace.codes import cli
    atoms = cli._read_cif(cif)
    detected = cli.detected_pbc(atoms)
    structure = cli._structure(atoms, detected)
    run, typed, ns = single_run(code, kind, structure, cif.stem, cif, (), sum(detected))
    return {k: e[0] for k, e in defaults_view(run, typed, ns).items() if not k.startswith("method:")}


def plan_diff(code, kind, folder):
    """``cli:plan`` D: a one-step plan naming ``code`` resolves (``spec.resolve_defaults``) the single setup's values
    for its step; ``SpecError`` while plans run one code (``spec.py:429-432``)."""
    cif = _plan_cif(folder)
    found = plan_view(code, kind, cif)
    return diff(_plan_reference(code, kind, cif), found)


def gui_plan_diff(code, kind, folder):
    """``gui:plan`` D: the GUI workflow builder's spec (``workflow_build.spec_files``) for a one-step draft whose step
    names ``code`` names it, and resolves as ``cli:plan``; ``RouteRefused`` while the builder drops the step's code."""
    import json
    from mace.gui import workflow_build
    cif = _plan_cif(folder)
    inp = workflow_build.Inputs(kind="cif", folder=cif.parent, files=[cif], materials=[cif.stem])
    draft = {"sequence": [kind], "steps": {"%s_1" % kind: {"code": code}}}
    built = json.loads(workflow_build.spec_files(inp, draft)["spec.json"])
    step = (built.get("steps") or {}).get("%s_1" % kind) or {}
    if step.get("code") != code:
        raise RouteRefused("the workflow builder writes no step code (workflow_build.py spec_files)")
    from mace.workflow import spec
    checked = spec.validate_spec(built, cif.parent)
    (resolved_step,) = spec.resolve_defaults(checked, cif.parent).values()
    found = {k: plain(v) for k, v in (resolved_step.get("settings") or {}).items()}
    return diff(_plan_reference(code, kind, cif), found)


# --- CRYSTAL (§1.8): GUI Setup (gui/setup.run_setup: the CLI itself under answer_driver), the workflow builder's step
# forms (workflow_build.step_form), the planner (WorkflowPlanner) and mace convert's own menus, all in this process ----

CRY_CIF = ("examples", "gui", "structures", "MgO.cif")
#: a finished CRYSTAL run and its deck (PBE0, an external basis, TOLINTEG 8 8 8 8 16, FMIXING 80, MAXCYCLE 60)
CRY_RUN = ("examples", "gui", "outputs", "Si_sp.out")
#: CRY-KW1's GUI Setup rows (CRY-KW1 §1.2-§1.6, its branch's setup.FIELDS ids): opt2d12 only for GUESSP (§1.3)
CRY_KW1_ROWS = {"k_mesh": "both", "target_pressure": "both", "dispersion_form": "both", "gcp": "both",
                "fixed_atoms": "both", "guessp_restart": "follow"}
#: the follow-up's row of a CRY-KW1 row whose id differs there: opt2d12's k-point mesh row is the key both write
#: (setup.PATCH_FIELDS; the single setup's k_mesh Field writes k_points_for_all_files)
CRY_KW1_FOLLOW_ID = {"k_mesh": "k_points_for_all_files"}
_NO_CACHE = (lambda key: None, lambda key, value, size: None)


def _repo(*parts):
    from helpers import REPO_ROOT
    return REPO_ROOT.joinpath(*parts)


class State(Root):
    """The served folder as the workflow builder reads it (``st.root``, ``st.rel``)."""

    def rel(self, p):
        from pathlib import Path
        return Path(p).resolve().relative_to(self.root).as_posix()


def gui_setup(mode, calc, folder, source=None, answers=None, json_text=None, preview=False):
    """GUI Setup's run (``setup.run_setup``, as ``server._setup_job`` calls it with the Setup schema): the CLI asked
    with Enter (or ``answers``), or run on ``json_text``; a CIF run reads ``CRY_CIF`` (ASE, through NewCifToD12)."""
    from mace.gui import setup as S
    from mace.gui.workflow_build import setup_schema
    folder.mkdir(parents=True, exist_ok=True)
    body = {"answers": answers or {}, "patches": {}, "preview": preview, "form": True}
    if json_text is not None:
        body["json_text"] = json_text
    req = S.Request(body)
    if source is None:
        cif = _repo(*CRY_CIF)
        return S.run_setup(req, mode, calc, folder / "work", None, None, ("cif", cif.name), *_NO_CACHE, None,
                           cif_bytes=cif.read_bytes(), cif_name=cif.name, schema_info=setup_schema())
    return S.run_setup(req, mode, calc, folder / "work", source, source.name, S.source_key(mode, source), *_NO_CACHE,
                       None, schema_info=setup_schema())


def crystal_run(folder):
    """``CRY_RUN`` and its deck in ``folder``: the finished CRYSTAL parent."""
    import shutil
    folder.mkdir(parents=True, exist_ok=True)
    out = _repo(*CRY_RUN)
    for f in (out, out.with_suffix(".d12")):
        shutil.copyfile(f, folder / f.name)
    return folder / out.name


def form_options(res, drop_parent=False):
    """O: {row id: the option heads it lists, or None for a typed value} of a Setup form; ``drop_parent`` leaves out
    a follow-up's keep-the-parent's choices (``setup.parent_options``: what a follow-up keeps on purpose)."""
    from mace.gui import setup as S
    keep = set(S.parent_options()) if drop_parent else set()
    return {r["id"]: ([o.get("head") for o in r["options"] if o.get("head") not in keep] if r.get("options") else None)
            for r in res.get("form") or []}


def form_values(res):
    return {r["id"]: r.get("value") for r in res.get("form") or []}


def builder(folder, sequence=("OPT", "SP")):
    """A CIF workflow draft of ``sequence`` on ``CRY_CIF`` as the GUI builder holds it: (state, inputs, draft)."""
    import shutil
    from mace.gui import workflow_build as wb
    root = folder / "proj"
    root.mkdir(parents=True, exist_ok=True)
    cif = root / CRY_CIF[-1]
    shutil.copyfile(_repo(*CRY_CIF), cif)
    inp = wb.Inputs("cif", root, [cif], [cif.stem])
    draft = {"inputs": {"type": "cif", "files": [cif.name]}, "sequence": list(sequence), "steps": {}}
    return State(root), inp, draft


def builder_form(folder, i, sequence=("OPT", "SP")):
    """The builder's step form of step ``i`` (``workflow_build.step_form``, the route ``workflow/step-form`` runs)."""
    from mace.gui import workflow_build as wb
    st, inp, draft = builder(folder, sequence)
    return wb.step_form(st, inp, draft, list(sequence), i, {}, folder / ("form%d" % i), None, *_NO_CACHE)


def builder_plans_guessp(folder):
    """CRY-KW1 grant S3: a later step's GUESSP restart is the plan's own ``guessp_restart`` (the engine's guessp_chain),
    so the builder offers it when its spec carries the flag (``spec_files``' execution)."""
    import json
    from mace.gui import workflow_build as wb
    st, inp, draft = builder(folder)
    try:
        built = json.loads(wb.spec_files(inp, {**draft, "execution": {"guessp_restart": True}})["spec.json"])
    except wb.BuildError:
        return False
    return (built.get("execution") or {}).get("guessp_restart") is True


def builder_parent_run(folder, sequence=("OPT", "SP")):
    """The stand-in output the builder makes for step 2 from step 1's deck (``Builder.parent_deck``, ``stand_in``):
    the parent the builder's later step and GUI Setup's follow-up are both asked on."""
    from mace.gui import workflow_build as wb
    st, inp, draft = builder(folder, sequence)
    b = wb.Builder(st, inp, draft, folder / "parent", None, *_NO_CACHE)
    return wb.stand_in(folder / "standin", inp.materials[0], b.parent_deck(0))


@__import__("contextlib").contextmanager
def answered(keyed=None):
    """``input()`` and ``menu_nav``'s reader answer a prompt ``keyed`` names ({regex: answer}), every other Enter; the
    printed text is kept (yielded)."""
    import builtins
    import contextlib
    import io
    import re
    from mace.codes.crystal.d12 import menu_nav
    real, real_nav = builtins.input, menu_nav._REAL_INPUT
    buf = io.StringIO()

    def fake(prompt=""):
        answer = next((a for pat, a in (keyed or {}).items() if re.search(pat, str(prompt).strip())), "")
        buf.write("%s%s\n" % (prompt, answer))
        return answer
    builtins.input = menu_nav._REAL_INPUT = fake
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            yield buf
    finally:
        builtins.input, menu_nav._REAL_INPUT = real, real_nav


def planner_first_step(folder, keyed=None, calc="OPT"):
    """The planner's advanced first step (``get_advanced_customization``) answered ``keyed``: (cif_config, text)."""
    from mace.workflow.planner import WorkflowPlanner
    folder.mkdir(parents=True, exist_ok=True)
    with answered(keyed) as out:
        cfg = WorkflowPlanner(work_dir=str(folder)).get_advanced_customization(calc)
    return cfg, out.getvalue()


def convert_options(folder, keyed=None):
    """``mace convert`` (NewCifToD12.main, in process) on ``CRY_CIF`` answered ``keyed``: the options it saves."""
    import json
    import os
    import sys
    import pytest
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE (NewCifToD12)")
    from mace.codes.crystal.d12 import NewCifToD12
    (folder / "cif").mkdir(parents=True, exist_ok=True)
    cif = _repo(*CRY_CIF)
    (folder / "cif" / cif.name).write_bytes(cif.read_bytes())
    argv, cwd = sys.argv, os.getcwd()
    sys.argv = ["NewCifToD12.py", "--cif_dir", str(folder / "cif"), "--output_dir", str(folder / "out"),
                "--options_file", str(folder / "opts.json")]
    os.chdir(folder)
    try:
        with answered(keyed) as out:
            try:
                NewCifToD12.main()
            except SystemExit as exc:
                assert exc.code in (0, None), out.getvalue()[-3000:]
    finally:
        sys.argv = argv
        os.chdir(cwd)
    return json.loads((folder / "opts.json").read_text(encoding="utf-8"))


def probe_planner_method_menus(folder):
    """WF-METHOD (§1.2, Q-W1 A): the planner's advanced first step asks ``d12_interactive.configure_method``."""
    from mace.codes.crystal.d12 import d12_interactive
    real, called = d12_interactive.configure_method, []

    def spy(*args, **kw):
        called.append(True)
        return real(*args, **kw)
    d12_interactive.configure_method = spy
    try:
        planner_first_step(folder)
    finally:
        d12_interactive.configure_method = real
    return bool(called)


#: the method keys a CRYSTAL configuration names (planner cif_config and mace convert's options alike)
METHOD_KEYS = ("method", "dft_functional", "hf_method", "use_dispersion")


def crystal_diff(route, check, kind, folder):
    """The CRYSTAL rows (§1.8) other than CRY-KW1's: the comparator's difference, the single setup's side first."""
    import json
    from mace.workflow.planner import WorkflowPlanner
    if (route, check) == ("gui:plan", "O") and kind == "OPT":    # C-O1: GUI Setup on the CIF = the builder's step 1
        from mace.gui import batch
        planned = form_options(builder_form(folder, 0))
        rule = [f["key"] for f in batch.magnetic_fields()]        # MAG-SPEC 12.2: the builder's rows are Batch's rule rows
        mag = [k for k in planned if k.startswith("magnetic.")]
        if mag != rule:
            return {"magnetic rows": [mag, rule]}
        return diff(form_options(gui_setup("cif2d12", kind, folder / "single")),
                    {k: v for k, v in planned.items() if k not in rule})
    if (route, check) == ("gui:plan", "O"):                      # C-O1: GUI Setup on the step's parent = its form
        out = builder_parent_run(folder / "p")
        planned = form_options(builder_form(folder, 1))
        if "guessp_restart" not in planned and builder_plans_guessp(folder / "g"):
            planned["guessp_restart"] = ["Yes", "No"]           # S3: GUESSP is the plan's own flag, not a step row
        return diff(form_options(gui_setup("opt2d12", kind, folder / "follow", source=out)), planned)
    if (route, check) == ("gui:plan", "D"):                      # C-D1: GUI Setup's Enter = the builder's base_values
        return diff(form_values(gui_setup("cif2d12", kind, folder / "single")), builder_form(folder, 0)["base_values"])
    if (route, check) == ("gui:plan", "W"):                      # C-W2: GUI Setup's Enter deck = the step's deck
        out = builder_parent_run(folder / "p")
        single = gui_setup("opt2d12", kind, folder / "follow", source=out, preview=True)
        return written_diff({"deck": single.get("deck")}, {"deck": builder_form(folder, 1).get("deck")})
    if (route, check) == ("planner", "O"):                       # C-O1: the planner's method menus = convert's
        if not probe_planner_method_menus(folder / "probe"):
            raise RouteRefused("the planner asks its own method menus (planner.py get_advanced_customization)")
        from mace.codes.crystal.d12 import d12_interactive
        cfg, _ = planner_first_step(folder / "planner")
        with answered():
            opts = d12_interactive.configure_method({}, from_parent=False)
        return diff({k: opts.get(k) for k in METHOD_KEYS}, {k: cfg.get(k) for k in METHOD_KEYS})
    if (route, check) == ("planner", "D"):                       # C-D1: convert's Enter options = the planner's
        single = json.loads(gui_setup("cif2d12", kind, folder / "single")["json_text"])
        plan = WorkflowPlanner(work_dir=str(folder)).get_default_cif_config(kind)
        shared = [k for k in plan if k in single]                 # "every shared key" (§1.8 C-D1)
        return diff({k: single[k] for k in shared}, {k: plan[k] for k in shared})
    if (route, check) == ("planner", "H"):                       # C-D2: Hartree-Fock with spin on (round 74 H1)
        single = convert_options(folder / "convert", {r"use these default settings\?": "n",
                                                      r"^Select method type": "1"})
        cfg, _ = planner_first_step(folder / "planner", {r"^Method \[1\]": "2", r"^Select method type": "1"})
        return diff({k: single.get(k) for k in ("method", "hf_method", "is_spin_polarized")},
                    {k: cfg.get(k) for k in ("method", "hf_method", "is_spin_polarized")})
    if (route, check) == ("planner", "W"):                       # C-W1: the planner's default deck = convert's Enter
        plan = WorkflowPlanner(work_dir=str(folder)).get_default_cif_config(kind)
        single = gui_setup("cif2d12", kind, folder / "single", preview=True)
        planned = gui_setup("cif2d12", kind, folder / "plan", json_text=json.dumps(plan, indent=2), preview=True)
        return written_diff({"deck": single.get("deck")}, {"deck": planned.get("deck")})
    if (route, check) == ("planner", "T"):                       # C-D3: the plan's properties steps = opt2d3's types
        # GUI Setup's opt2d3 types are opt2d3 --calc-type's choices (test_crystal_calc_type_surfaces_agree[opt2d3])
        from mace.workflow import spec
        from mace.gui import setup as S
        return diff({"types": sorted(S.CALC_TYPES["opt2d3"])}, {"types": sorted(spec.D3_TYPES)})
    if (route, check) == ("planner", "G"):                       # C-K: GUESSP is the plan's own flag
        from mace.workflow.engine import WorkflowEngine

        class Plan:
            def __init__(self, settings):
                self.settings = settings

            def _load_workflow_plan(self, workflow_id):
                return {"execution_settings": self.settings}
        return diff({"on": True, "off": False},
                    {"on": WorkflowEngine._guessp_restart_enabled(Plan({"guessp_restart": True}), "w"),
                     "off": WorkflowEngine._guessp_restart_enabled(Plan({}), "w")})
    if check.startswith("K:") and route == "cli:follow":
        return cry_kw1_diff(check[2:], folder)
    if check.startswith("K:") and route == "planner":
        return planner_kw1_diff(check[2:], folder)
    raise ValueError((route, check, kind))


def probe_cry_kw1_row(field):
    """CRY-KW1's GUI Setup row ``field`` exists (``setup.FIELD``): one probe per key, as CRY-KW1 merges in parts."""
    from mace.gui import setup as S
    return field in S.FIELD


def cry_kw1_diff(field, folder):
    """C-K: CRY-KW1's row ``field`` lists the same choices on the single setup (GUI Setup on a CIF, cif2d12 OPT) and
    the follow-up (GUI Setup on a parent that qualifies for every row, opt2d12 OPT: the builder's stand-in of the CIF's
    HSE06-D3 deck, with its wavefunction for GUESSP); a follow-up-only row (GUESSP) on the follow-up only.
    ``LookupError`` while GUI Setup has no such row."""
    if not probe_cry_kw1_row(field):
        raise LookupError("GUI Setup has no %s row" % field)
    single = gui_setup("cif2d12", "OPT", folder / "single")
    follow = gui_setup("opt2d12", "OPT", folder / "follow", source=builder_parent_run(folder / "p"))
    if CRY_KW1_ROWS[field] == "follow":
        return diff({field: True}, {field: field in form_options(follow, drop_parent=True)})
    return diff({field: kw1_row(single, field)}, {field: kw1_row(follow, CRY_KW1_FOLLOW_ID.get(field, field), True)})


def kw1_row(res, row_id, drop_parent=False):
    """A Setup form's row ``row_id`` as C-K compares it: its label, kind, the keys it writes (a Field's keys, a patch
    row's own key) and the option heads it lists (``form_options``); ``ABSENT`` when the form has no such row."""
    from mace.gui import setup as S
    row = next((r for r in res.get("form") or [] if r["id"] == row_id), None)
    if row is None:
        return ABSENT
    writes = list(S.FIELD[row_id].keys) if row_id in S.FIELD else [row_id] if row_id in S.PATCH_FIELDS else None
    return {"label": row.get("label"), "kind": row.get("kind"), "writes": writes,
            "options": form_options(res, drop_parent)[row_id]}


def planner_asks(field, folder):
    """The planner's first step asks CRY-KW1's ``field`` question: a prompt GUI Setup's own pattern for the row matches
    (``setup.FIELD[field]``'s rules), Enter-through."""
    import re
    from mace.gui import setup as S
    f = S.FIELD.get(field)
    if f is None:
        return False
    _, text = planner_first_step(folder)
    patterns = [r["match"] for r in f.rules("cif2d12", "x")]
    return any(re.search(p, line, re.I) for p in patterns for line in text.splitlines())


def planner_kw1_diff(field, folder):
    """C-K planner: the planner's Enter-through first step gives CRY-KW1's ``field`` mace convert's Enter value;
    ``LookupError`` while the planner does not ask it (PX-C, P2-A)."""
    if not planner_asks(field, folder / "asks"):
        raise LookupError("the planner does not ask %s" % field)
    single = form_values(gui_setup("cif2d12", "OPT", folder / "single"))
    planned = form_values(gui_setup("cif2d12", "OPT", folder / "plan", json_text=__import__("json").dumps(
        planner_first_step(folder / "planner")[0], indent=2)))
    return diff({field: single.get(field)}, {field: planned.get(field)})


def crystal_kept_diff(folder):
    """Test 4 for CRYSTAL: the parent deck's settings (``d12_input_parser``, never opt2d12's reader) are the follow-up's
    for every key both name (GUI Setup's Enter-through ``mace opt2d12`` options on ``CRY_RUN``); a key the parser
    leaves unset (None) is not one the parent ran with."""
    import json
    from mace.codes.crystal.d12.d12_input_parser import CrystalInputParser
    out = crystal_run(folder / "run")
    parent = CrystalInputParser(str(out.with_suffix(".d12"))).parse()
    child = json.loads(gui_setup("opt2d12", "SP", folder / "follow", source=out)["json_text"])
    keys = [k for k, v in parent.items() if v is not None and k in child]
    return diff({k: parent[k] for k in keys}, {k: child[k] for k in keys})
