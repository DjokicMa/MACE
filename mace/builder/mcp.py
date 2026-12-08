"""The Builder's MCP tools (BUILDER §13.2; PB-A6): every kind is reached through ``builder_list`` (the index),
``builder_describe`` (one kind's settings and what it writes), ``builder_run`` (runs any kind) and ``builder_report``
(runs a kind that writes nothing, and is offered by a read-only server), beside ``builder_save``, ``builder_rebuild``
and ``builder_show``.

``kind_schema(kind)`` is one kind's settings as a JSON Schema (``to_mcp_schema`` of its specs, BK70's listed models in
a model setting's description): ``builder_describe`` answers it, and ``builder_run`` and ``builder_report`` check
``settings`` against it at the call. Both run the kind through ``_run_tool``: it reads the source through
``cli.read_structure``, confines every ``file``/``refs`` path to the served folder (``ctx.path``), runs the kind through
the registry's ``run`` (BK7), writes the structure and its sidecar (BK35) through ``ctx.write_file`` and returns
``{written, sidecar, summary, record}`` (a kind without a structure: ``{report, summary, record}``). The aliased cell
kinds keep ``structure_supercell``, ``structure_slab`` and ``structure_standardize`` (BK100). ``plugin_specs()`` gives
the three specs, which ``mace/mcp_server/plugins.py`` appends in one guarded block (BK99).

Guarded (BK3): the standard library, ``mace.core`` and guarded ``mace.builder`` modules at module level;
``mace.mcp_server.*`` and ``mace.codes.schema`` only inside functions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from mace.core.identity import canonical_json
from mace.core.refusal import RefusedError

from . import cli

GROUP = "builder"
#: the Builder's tools (plugins.py lists builder_list, builder_show, builder_rebuild and builder_save; plugin_specs()
#: gives the other three)
FIXED = ("builder_list", "builder_describe", "builder_run", "builder_report", "builder_save", "builder_rebuild",
         "builder_show")
#: an enumerating kind without ``out`` (the CLI's NEEDS_OUT in the tool's words; provisional)
NEEDS_OUT = "{kind} writes a job folder: give out, a folder inside the served folder"
#: the CLI's WRONG_SUFFIX in the tool's words (provisional)
WRONG_SUFFIX = "{what} is written as {ext}: give output a name ending in {ext}"
#: the CLI's SAVE_HINT and REBUILD_DB_HOW in the tool's words (provisional)
SAVE_HINT = "the record's relative input paths are read in the served folder: build it again there"
REBUILD_DB_HOW = "give db (the materials.db that holds it)"
#: a kind that builds on a structure, called without one (deps.NO_SOURCE in the tool's words; U-400 c)
NEEDS_PATH = "{kind} needs a structure: give path"
#: a target that is neither a file nor a material (U-400 h)
NO_TARGET = "{target} does not exist"
#: the CLI's flags in a refusal, as the tool's arguments (U-400 b)
_ARG_WORDS = (("give --db PATH", "give the argument db"),)
#: builder_run and builder_report: a wrong argument or setting, in the server's words for a call it refuses
INVALID = "Invalid arguments for {tool}: {why}"
#: an argument of builder_run the kind does not use
NOT_USED = "{arg} is not used by {kind}"
#: an aliased cell kind, run by its own tool (BK100)
OWN_TOOL = "Use {tool} for {kind}."
#: builder_report on a kind that writes
WRITES = "{kind} writes {what}: use builder_run"

_PATH = {"type": "string", "description": "the structure to build from (any file MACE reads), in the served folder"}
_FRAME = {"type": "integer", "default": -1, "description": "for a CRYSTAL output or a trajectory: the frame (-1 = last)"}
_OUTPUT = {"type": "string", "description": "the file to write (.cif for 3D, .extxyz for 0D-2D); default "
                                            "<formula>_<kind>, as the GUI names it, beside the input or in the "
                                            "served folder"}
_OUT = {"type": "string", "description": "the job folder the enumeration writes (inside the served folder)"}
_CONFIRM_LARGE = {"type": "boolean", "default": False,
                  "description": "start a large enumeration (ask the user first)"}
_DB = {"type": "string", "description": "the materials.db the results are saved into (default: materials.db in the "
                                        "served folder)"}
_KIND = {"type": "string", "description": "a kind id from builder_list"}
_SETTINGS = {"type": "object", "description": "the kind's settings as builder_describe's settings_schema names them; "
                                              "omitted settings take their defaults"}
#: the arguments builder_run shares across kinds, in its schema's order
SHARED = ("path", "frame", "output", "out", "db", "confirm_large")
#: an academic-only model's label ends so (``mace.preopt.registry.tag``; ``cli.listed_manifest`` reads it)
ACADEMIC_TAG = cli.ACADEMIC_TAG

#: kinds that write no structure yet leave files in the served folder (step 0 of the report rule: a run folder beside
#: the screened job, or a workflow folder beside the ranked index); never report kinds
LEAVES_FILES = ("screen.dedupe", "screen.dedupe_matcher", "screen.rank", "funnel.to_workflow")
#: what a kind writes, as builder_describe says it (and builder_report's refusal)
WRITES_STRUCTURE = "a structure file and its build record"
WRITES_JOB = "a job folder"
WRITES_FOLDER = "a results folder beside its input"
WRITES_DB = "a results folder beside its input and rows in a materials.db"
WRITES_NOTHING = "nothing: it returns a report"


def _data(kind) -> bool:
    from . import deps
    return any(deps.COMPONENTS[n].kind == "data" for n in kind.components if n in deps.COMPONENTS)


def _network(kind) -> bool:
    """The kind fetches data over the network: a ``data`` component whose probe names a host (RCSR's nets are a
    folder bundled with MACE, read from disk)."""
    from . import deps
    return any(deps.COMPONENTS[n].kind == "data" and "/" not in deps.COMPONENTS[n].target
               for n in kind.components if n in deps.COMPONENTS)


def _downloads(kind, reg) -> bool:
    """A component of the kind is fetched on first use: a model setting (BK70) loads its weights when first run."""
    return any(s.choices_fn == cli.MODEL_CHOICES for s in reg.specs(kind))


def is_report(kind, reg=None) -> bool:
    """A report kind: it neither enumerates, produces nor saves (``on_finish``), fetches nothing, downloads nothing
    on first use and leaves no file in the served folder (LEAVES_FILES); builder_report runs only these."""
    reg = reg or cli.registry()
    return not (kind.enumerates or kind.produces or kind.on_finish or kind.mcp_tool or _network(kind)
                or _downloads(kind, reg) or kind.id in LEAVES_FILES)


def _writes(kind) -> str:
    if kind.enumerates:
        return WRITES_JOB
    if kind.produces:
        return WRITES_STRUCTURE
    if kind.on_finish:
        return WRITES_DB
    if kind.id in LEAVES_FILES:
        return WRITES_FOLDER
    return WRITES_NOTHING


def _takes(kind) -> List[str]:
    """The shared arguments of builder_run the kind uses."""
    if kind.mcp_tool:
        return []
    out = ["path", "frame"] if kind.accepts else []
    if kind.enumerates:
        out += ["out", "confirm_large"]
    elif kind.produces:
        out.append("output")
    if kind.on_finish:                               # BK58: the database the kind's results are saved into
        out.append("db")
    return out


def _run_with(kind, reg) -> str:
    return kind.mcp_tool or ("builder_report" if is_report(kind, reg) else "builder_run")


def kind_schema(kind, academic: bool = False) -> Dict[str, Any]:
    """One kind's settings as a JSON Schema: ``to_mcp_schema`` of its specs, a model setting with BK70's listed models
    in its description (all of them with ``academic``). Built at each call, not cached: the listed models and a
    dynamic choice's values follow what is installed and acknowledged now."""
    from mace.codes import schema
    from mace.core.selection import PartialSelection
    specs = cli.registry().specs(kind)
    sch = schema.to_mcp_schema(specs, PartialSelection(extra={"kind": kind.id}))
    _listed_models(specs, sch, academic)
    return sch


def plugin_specs() -> List[Any]:
    """BK97: the three tools every kind is reached through (``builder_list`` is plugins.py's)."""
    from mace.mcp_server.registry import PluginSpec
    run_schema = {"type": "object", "required": ["kind"],
                  "properties": {"kind": dict(_KIND), "settings": dict(_SETTINGS), "path": dict(_PATH),
                                 "frame": dict(_FRAME), "output": dict(_OUTPUT), "out": dict(_OUT), "db": dict(_DB),
                                 "confirm_large": dict(_CONFIRM_LARGE)}}
    report_schema = {"type": "object", "required": ["kind"],
                     "properties": {"kind": dict(_KIND), "settings": dict(_SETTINGS), "path": dict(_PATH),
                                    "frame": dict(_FRAME)}}
    return [
        PluginSpec(name="builder_describe", target=f"{__name__}:builder_describe", title="Describe a Builder kind",
                   group=GROUP, kind="function"),
        PluginSpec(name="builder_run", target=f"{__name__}:builder_run", writes=True, confirm="on_overwrite",
                   open_world=True, title="Run a Builder kind", group=GROUP, schema=run_schema, kind="function"),
        PluginSpec(name="builder_report", target=f"{__name__}:builder_report", title="Run a Builder report",
                   group=GROUP, schema=report_schema, kind="function"),
    ]


#: a model setting's description: the models listed without builder_list(academic=true) (BK70, X1b-02; provisional)
LISTED_MODELS = ("{help}; models: {models}; builder_list(academic=true) lists the academic-only ones (one you "
                 "acknowledged runs)")
#: the same with ``academic``: every model, the academic-only ones named
LISTED_ALL_MODELS = "{help}; models: {models}; academic-only (one you acknowledged runs): {academic}"


def _listed_models(specs, sch: Dict[str, Any], academic: bool = False) -> None:
    """BK70: a model setting's property names only the models listed without the academic flag, in its description,
    and has no ``enum``: an acknowledged academic model runs without the flag, so an enum of the others would refuse
    it (``builder_list(academic=True)`` lists them all, and so does ``academic`` here)."""
    from mace.codes import schema
    for spec in specs:
        if spec.choices_fn != cli.MODEL_CHOICES:
            continue
        prop = sch["properties"][schema._mcp_name(spec)]
        prop.pop("enum", None)
        listed = [c.value for c in cli.listed_model_choices({}, None)]
        if not academic:
            prop["description"] = LISTED_MODELS.format(help=spec.help, models=", ".join(listed))
            continue
        from . import licenses
        every = [c.value for c in licenses.model_choices({}, None)]
        prop["description"] = LISTED_ALL_MODELS.format(help=spec.help, models=", ".join(every),
                                                       academic=", ".join(v for v in every if v not in listed)
                                                       or "none")


def _kind(kind: str):
    """The kind ``kind`` (an id or an alias), or the registry's "unknown kind" sentence as the tool's refusal."""
    from mace.mcp_server.context import ToolError
    reg = cli.registry()
    try:
        return reg, cli.get_kind(reg, kind)
    except KeyError as exc:                          # UnknownKind: the registry's sentence (the nearest ids)
        raise ToolError(str(exc), {"refusals": [str(exc)]}) from None


def _refuse(text: str) -> Exception:
    from mace.mcp_server.context import ToolError
    return ToolError(text, {"refusals": [text]})


def builder_describe(kind: str, academic: bool = False) -> Dict[str, Any]:
    """Describe one Builder kind before running it: its title, group, availability and license; settings_schema, the
    settings it takes with each one's type, limits and default; the arguments of builder_run it uses (takes); what it
    writes; whether it fetches data over the network; and the tool that runs it (run_with). Call builder_list first to
    find the kind's id; this reads and writes no file.

    Args:
        kind: a kind id (or alias) from builder_list
        academic: also list the academic-only (non-commercial) models of a model setting; an acknowledged one runs
            without it
    """
    reg, k = _kind(kind)
    # builder_list(kind=...)'s entry (the manifest's, BK26) without its form: settings_schema says it in the
    # tool's names; built for this kind alone
    out = {key: value for key, value in reg._entry(k, None).items() if key != "form"}
    out["settings_schema"] = None if k.mcp_tool else kind_schema(k, academic)
    out.update(takes=_takes(k), writes=_writes(k), network=_network(k), run_with=_run_with(k, reg))
    return out


def _call(ctx, tool: str, kind: str, settings: Optional[Dict[str, Any]], shared: Dict[str, Any]) -> Dict[str, Any]:
    """builder_run and builder_report: the kind checked, its settings checked against ``kind_schema``, then the one
    code path ``_run_tool``."""
    from mace.mcp_server.context import ToolError
    from mace.mcp_server.registry import ArgumentError, check
    reg, k = _kind(kind)
    if k.mcp_tool:
        raise _refuse(OWN_TOOL.format(tool=k.mcp_tool, kind=k.title))
    if tool == "builder_report" and not is_report(k, reg):
        raise _refuse(WRITES.format(kind=k.title, what=_writes(k) if _writes(k) != WRITES_NOTHING else
                                    "nothing but fetches data over the network"))
    takes = _takes(k)
    for arg in SHARED:
        if arg in shared and arg not in takes:
            raise _refuse(NOT_USED.format(arg=arg, kind=k.title))
    try:
        if k.accepts:
            check({"type": "object", "required": ["path"]}, shared)
        values = check(kind_schema(k), dict(settings or {}), where="settings")
    except ArgumentError as exc:
        raise ToolError(INVALID.format(tool=tool, why=exc)) from None     # as the server words it: no data
    return _run_tool(ctx, k.id, {**values, **shared})


def builder_run(ctx, kind: str, settings: Optional[Dict[str, Any]] = None, **shared: Any) -> Dict[str, Any]:
    """Run one Builder kind, the same build as the GUI's Build menu and mace build run: it writes the structure and
    its build record (.build.json), a job folder for a kind that enumerates, or what builder_describe's writes says.
    Call builder_describe first and send settings named as its settings_schema names them; settings left out take
    their defaults. It asks before it overwrites a file: without
    confirm: true it only says what it would replace. The supercell, slab and standardize kinds run through
    structure_supercell, structure_slab and structure_standardize instead."""
    return _call(ctx, "builder_run", kind, settings, shared)


def builder_report(ctx, kind: str, settings: Optional[Dict[str, Any]] = None, **shared: Any) -> Dict[str, Any]:
    """Run a Builder kind that only reports, such as special positions of a space group, topology identification,
    secondary structure or a 2D depiction: the answer is the report and its build record, and no file is written.
    Use it on a read-only server, or whenever nothing should be written; builder_describe's run_with names this tool
    for such kinds. A kind that writes files or fetches data is refused with the tool to use."""
    return _call(ctx, "builder_report", kind, settings, shared)


def _mcp_text(text: str, specs=(), values: Optional[Dict[str, Any]] = None) -> str:
    """A refusal in the tool's words (U-400 b, d): a leading quoted setting key as the tool's argument name
    (``'tube.m'`` -> ``tube_m``, as mace.codes.cli names it by its flag), the schema's "does not apply" sentence as
    what the argument is not used with, and the CLI's flags as the tool's arguments. The CLI keeps its own words."""
    t = str(text)
    for old, new in _ARG_WORDS:
        t = t.replace(old, new)
    by_key = {s.key: s for s in specs}
    for key, spec in by_key.items():
        arg = key.replace(".", "_")
        if t.startswith(f"'{key}' does not apply to "):
            ref = next((r for r in _field_refs(spec.visible_when) if r in by_key), None)
            if ref is not None:
                v = (values or {}).get(ref, by_key[ref].default)
                return f"{arg} is not used with {ref.replace('.', '_')} {v}"
            return f"{arg} is not used here"
        for head in (f"'{key}': ", f"'{key}' "):
            if t.startswith(head):
                return arg + head[len(key) + 2:] + t[len(head):]
    return t


def _field_refs(when: Any) -> List[str]:
    """The setting keys a ``visible_when`` reads (its ``field:<key>`` refs), in order."""
    if when is None:
        return []
    ref = getattr(when, "ref", "") or ""
    own = [ref[len("field:"):]] if ref.startswith("field:") else []
    return own + [r for p in getattr(when, "parts", ()) for r in _field_refs(p)]


def _refused(exc: Any, specs=(), values: Optional[Dict[str, Any]] = None) -> Exception:
    from mace.mcp_server.context import ToolError
    reasons = exc.reasons if isinstance(exc, cli.Refused) else [r.reason for r in exc.refusals]
    reasons = [_mcp_text(r, specs, values) for r in reasons]
    return ToolError("; ".join(reasons), {"refusals": reasons})


def _resolve_paths(ctx, specs, values: Dict[str, Any]) -> Dict[str, str]:
    """Every ``file``/``refs`` path made absolute inside the served folder (``ctx.path`` refuses one outside it);
    the map {absolute: as sent} that writes them back in the record."""
    paths: Dict[str, str] = {}
    for spec in specs:
        v = values.get(spec.key)
        if v is None or spec.type not in ("file", "refs"):
            continue
        items = v if spec.type == "refs" and isinstance(v, list) else [v]
        fixed = []
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("path"), str) and item["path"]:
                p = str(ctx.path(item["path"], must_exist=False))
                paths[p] = item["path"]
                item = {**item, "path": p}
            fixed.append(item)
        values[spec.key] = fixed if spec.type == "refs" and isinstance(v, list) else fixed[0]
    return paths


def _run_tool(ctx, kind_id: str, args: Dict[str, Any]) -> Dict[str, Any]:
    from . import record
    reg = cli.registry()
    kind = reg.get(kind_id)
    specs = reg.specs(kind)
    args = dict(args)
    path, frame = args.pop("path", None), args.pop("frame", None)
    output, out_dir = args.pop("output", None), args.pop("out", None)
    confirm_large = bool(args.pop("confirm_large", False))
    db = args.pop("db", None) if kind.on_finish else None
    by_name = {s.key.replace(".", "_"): s.key for s in specs}
    values = {by_name.get(k, k): v for k, v in args.items()}
    paths = _resolve_paths(ctx, specs, values)
    source, ref, src_path = None, None, None
    if kind.accepts and path is None:
        raise _refused(cli.Refused([NEEDS_PATH.format(kind=kind.title)]))
    if path is not None:
        src_path = ctx.path(path, kind="file")
        try:
            source = cli.read_structure(src_path, frame, kind)
        except cli.Refused as exc:
            raise _refused(exc) from None
        ref = {"path": ctx.show(src_path), "sha256": cli._sha(src_path)}
        if frame is not None:
            ref["frame"] = int(frame)
    if kind.enumerates:
        if not out_dir:
            raise _refused(cli.Refused([NEEDS_OUT.format(kind=kind.title)]))
        try:
            run = cli._jobs_run()
        except cli.Refused as exc:
            raise _refused(exc) from None
        res = run(kind, out=ctx.path(out_dir, must_exist=False), source=source, values=values, source_ref=ref,
                  surface="mcp", confirm_large=confirm_large, registry=reg)
        return dict(res or {})
    try:
        built = reg.run(kind, source=source, values=values, source_ref=ref, ctx=ctx, surface="mcp")
    except RefusedError as exc:
        raise _refused(exc, specs, values) from None
    rec = cli.with_paths(built.info["record"], paths)
    fin = None
    if kind.on_finish:                               # BK58: the GUI route's hook, with no lock
        from . import resolve
        target = str(_db(ctx, db or ""))
        fin = dict(resolve(kind.on_finish)({"report": built.report, "summary": built.summary}, built.info["record"],
                                           db=target, lock=None) or {})
    if built.structure is None:                      # a report kind (BK40): no file
        out = {"report": built.report, "summary": built.summary, "record": rec.to_dict()}
        # with the line the CLI prints and the GUI shows (F456-52)
        return out if fin is None else {**out, "on_finish": fin, "on_finish_line": cli.finish_line(fin, target)}
    from . import deps, store
    s = built.structure
    data, ext, _ = store._structure_bytes(s)        # BK36's one writer, as the CLI writes it: names kept (F456-121)
    if output:
        target = ctx.path(output, must_exist=False)
        if target.suffix.lower() != ext:
            raise _refused(cli.Refused([WRONG_SUFFIX.format(what=f"a {deps.period_label(s.periodicity)} result",
                                                            ext=ext)]))
    else:
        stem = cli.default_name(kind, s, rec.recipe_dict().get("params") or {})
        target = (src_path.parent if src_path is not None else Path(ctx.root)) / (stem + ext)
    reason = f"{kind.title} (mace mcp builder_run {kind.id})"
    written = ctx.write_file(target, data, reason=reason)
    data = canonical_json({"schema": record.SIDECAR_SCHEMA, "record": rec.to_dict()}).encode("utf-8")
    sidecar = ctx.write_file(record.sidecar_path(target), data, reason=reason)
    return {"written": written, "sidecar": sidecar, "summary": built.summary, "record": rec.to_dict()}


# ------------------------------------------------------------------------------------------- the four tools
#: the fields of one kind in builder_list's default answer, the index (U-066; the forms only on request)
INDEX_FIELDS = ("id", "title", "group", "available", "reason", "license")


def _index_entry(kind: Dict[str, Any]) -> Dict[str, Any]:
    """One kind in the index; its license in words, "default" or "opt-in" with its tag ("opt-in (non-commercial)"),
    whose details and citations ``kind`` and ``full`` give."""
    refusals = kind.get("refusals") or []
    reason = refusals[0].get("reason", "") if refusals and isinstance(refusals[0], dict) else ""
    lic = kind.get("license") or {}
    words = " ".join(x for x in (lic.get("verdict", ""), lic.get("tag", "")) if x)
    return {"id": kind["id"], "title": kind["title"], "group": kind["group"], "available": kind["available"],
            "reason": reason, "license": words}


def builder_list(academic: bool = False, kind: str = "", full: bool = False) -> Dict[str, Any]:
    """List the Builder's kinds as a short index: per kind its id, title, group, whether it is available and why not,
    and its license. Call builder_describe for one kind's settings before running it; kind gives that kind's whole entry
    with its form, and full gives every entry (a long answer). It writes nothing.

    Args:
        academic: also list the academic-only (non-commercial) models of a model setting; an acknowledged one runs
            without it
        kind: one kind's id (or alias): its whole entry, with its form
        full: every kind's whole entry, with its form (a long answer)
    """
    # BK70 (X1b-02): the listing only, as the GUI form's show_academic; the one filter of every listing
    reg = cli.registry()
    man = cli.listed_manifest(reg.manifest(include_hidden=cli.test_hooks()), academic)
    if full:
        return man
    if kind:
        try:
            wanted = cli.get_kind(reg, kind).id
        except KeyError as exc:                      # UnknownKind: the registry's sentence (the nearest ids)
            from mace.mcp_server.context import ToolError
            raise ToolError(str(exc), {"refusals": [str(exc)]}) from None
        return dict(man, kinds=[k for k in man["kinds"] if k["id"] == wanted])
    return dict(man, kinds=[_index_entry(k) for k in man["kinds"]])


def _target(ctx, target: str) -> Path:
    return ctx.path(target, must_exist=False)


def _db(ctx, db: str) -> Path:
    return ctx.path(db or cli.DEFAULT_DB, must_exist=False)


def _confine(ctx, rec, reg, db: Path, root: Optional[Path] = None) -> None:
    """REVIEW-P1-A M1: every path the record reads (its inputs', its ``file``/``refs`` parameters', a relative one
    under ``root``, by default the served folder) and every saved file of a material it builds from is inside the
    served folder; ``ctx.path`` refuses one outside it, in its own words, before anything is read."""
    from . import record
    for p in cli._recorded_paths(rec, reg):
        ctx.path(p if root is None or Path(p).is_absolute() else str(Path(root) / p), must_exist=False)
    reader = cli.reader_for(db)
    if reader is None:
        return
    for mid in cli.material_inputs(rec, reg):
        row = reader.get_material(mid)
        src = record.source_path(reader, row) if row else None
        if src is not None:
            ctx.path(str(src), must_exist=False)


def builder_show(ctx, target: str, db: str = "") -> Dict[str, Any]:
    """Show a build record as the GUI's Build tab and mace build show print it: the kind, its settings, inputs and
    provenance. Give a built file, its .build.json, a record or a material id. It writes nothing.

    Args:
        target: a built file, its .build.json, a record .json, or a material id in db
        db: the materials.db of a material id (default: materials.db in the served folder)
    """
    from . import record
    try:
        rec, _ = cli.record_of(target, db=_db(ctx, db), resolve=lambda t: _target(ctx, t))
    except cli.Refused as exc:
        # a file name that is no file (and no material of db): it does not exist, whatever db holds
        if Path(target).suffix and not _target(ctx, target).exists():
            raise _refused(cli.Refused([NO_TARGET.format(target=target)])) from None
        raise _refused(exc) from None
    return {"rows": [[k, v] for k, v in record.display_rows(rec)]}


def builder_save(ctx, path: str, name: str = "", db: str = "", folder: str = "") -> Dict[str, Any]:
    """Save a built file and its build record into materials.db as mace build save does: <material id>.cif or .extxyz
    and its .build.json are written in folder. The file needs its .build.json beside it; an edited file is refused.

    Args:
        path: the built file (with its .build.json beside it)
        name: the material id (default: one made from the kind and its numbers)
        db: the materials.db (default: materials.db in the served folder)
        folder: where the saved file goes (default: the file's folder)
    """
    reg = cli.registry()
    try:
        p = ctx.path(path, kind="file")
        if p.is_file():
            rec, _ = cli.record_of(str(p))
            _confine(ctx, rec, reg, _db(ctx, db))
        res = cli.save_file(p, name=name or None, db=_db(ctx, db),
                            folder=ctx.path(folder, must_exist=False) if folder else None, reg=reg,
                            root=Path(ctx.root), hint=SAVE_HINT)
    except cli.Refused as exc:
        raise _refused(exc) from None
    return {"material_id": res.material_id, "path": ctx.show(res.path), "sidecar": ctx.show(res.sidecar),
            "db": ctx.show(_db(ctx, db))}


def builder_rebuild(ctx, target: str, compare: str = "", db: str = "", root: str = "") -> Dict[str, Any]:
    """Rebuild a build record and compare the result, as mace build rebuild and the Build tab's Rebuild do: the verdict
    (same, within_tolerance, different, stored or refused), the drift, refusals, notes and the exit status the command
    would give. The record's relative input paths are read in root (default: the served folder). It writes no file.

    Args:
        target: a .build.json, a record .json, a built file, or a material id in db
        compare: a structure (or report JSON) to compare with (default: the saved file, when the fingerprint differs)
        db: the materials.db of a material id or input (default: materials.db in the served folder)
        root: the folder of the record's relative inputs, as --root, inside the served folder (default: that folder)
    """
    from . import record
    reg = cli.registry()
    try:
        base = ctx.path(root, kind="dir") if root else Path(ctx.root)
        rec, subject = cli.record_of(target, db=_db(ctx, db), resolve=lambda t: _target(ctx, t))
        _confine(ctx, rec, reg, _db(ctx, db), base)  # a recorded input outside the served folder is refused
        rec, paths = cli.rooted(rec, base, reg)
        reader = subject.get("reader") or cli.reader_for(_db(ctx, db))
        reference = None if compare else cli.saved_reference(subject, reader)
        if reference is not None:
            ctx.path(str(reference), must_exist=False)
        rep = cli.rebuild(rec, reg=reg, reader=reader, compare=ctx.path(compare, kind="file") if compare else None,
                          reference=reference, db_how=REBUILD_DB_HOW)
    except cli.Refused as exc:
        raise _refused(exc) from None
    return {"verdict": rep.verdict, "drift": list(rep.drift),
            "refusals": [cli._unmap(r.reason, paths) for r in rep.refusals],
            "notes": [cli._unmap(n, paths) for n in rep.notes], "exit": record.exit_code(rep.verdict)}
