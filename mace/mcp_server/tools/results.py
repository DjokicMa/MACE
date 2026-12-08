"""Result tools: which runs finished, what a run says, every parsed
property, an MD run's thermo view, and materials.db queries.

They read with MACE's own parsers: the completion checker's categories
(``mace completion``), the convergence parser (``mace analyze
--convergence``), the property extractor (``mace analyze``) with tracking
off (nothing is written to any database), and the GUI's read-only
materials.db queries (``mace.gui.db``). The outputs of the other codes
(Quantum ESPRESSO, LAMMPS) are read by their own code: ``mace.codes.outputs.scan``
(``mace completion``'s list), the code that claims a file
(``mace.codes.for_output``), its ``facts`` and its ``extract`` (the rows the
database stores). The thermo view is the GUI Properties tab's
(``properties_routes.thermo_view``, what ``mace plotting --thermo`` draws).
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Any, Dict, List

HEADLINE = ("calculation_type", "total_energy_au", "total_energy_ev", "total_energy_corrected_au",
            "total_energy_corrected_ev", "band_gap", "direct_band_gap", "indirect_band_gap",
            "electronic_classification", "magnetic_classification", "spin_polarized", "space_group_number",
            "crystal_system", "atoms_in_unit_cell", "density", "primitive_cell_volume", "optimization_converged",
            "optimization_cycles", "final_gradient_norm", "scf_cycles", "cpu_time_total_s", "wall_time_s")
DIMS = ["CRYSTAL", "SLAB", "POLYMER", "MOLECULE"]
SORTS = ["material_id", "formula", "space_group", "dimensionality", "status", "source_type", "updated_at",
         "created_at", "n_calcs", "n_completed"]
_DB = {"type": "string", "default": "materials.db",
       "description": "Path of the database (default: materials.db in the root)"}


def register(reg) -> None:
    reg.tool("outputs_scan", (
        "Classify every output in a folder as mace completion does: CRYSTAL outputs finished (by calculation type), "
        "failed (by error: memory, SCF, walltime, geometry, basis and more) or still running, and each Quantum ESPRESSO "
        "and LAMMPS run by its own code. Use output_summary for one output in detail. It writes nothing."),
        {"properties": {"directory": {"type": "string", "default": ".", "description": "Path of the folder to scan"},
                        "recursive": {"type": "boolean", "default": False,
                                      "description": "also scan the subfolders"},
                        "include_hidden": {"type": "boolean", "default": False,
                                           "description": "also read hidden folders and files (names that start with "
                                                          "a dot)"}}},
        title="Scan outputs", group="results")(outputs_scan)

    reg.tool("output_summary", (
        "Summarize one output (a CRYSTAL .out, a Quantum ESPRESSO .pwo or a LAMMPS log): finished or failed and why, "
        "calculation type, final energy as the database stores it, band gap, optimization steps and convergence, SCF "
        "cycles and timing. Use output_properties for every parsed property. It writes nothing."),
        {"properties": {"path": {"type": "string", "description": "Path of a CRYSTAL .out, a Quantum ESPRESSO .pwo or a "
                                                                  "LAMMPS .log"},
                        "energies": {"type": "boolean", "default": False,
                                     "description": "include the energy of every optimization step"}},
         "required": ["path"]},
        title="Output summary", group="results")(output_summary)

    reg.tool("output_properties", (
        "List every property MACE's extractor parses from one output: for CRYSTAL energies, gaps, lattice, Mulliken "
        "charges and spins, SCF settings, phonons, transport and more; for Quantum ESPRESSO and LAMMPS the rows their "
        "code stores in materials.db. Scalars by default; names picks properties, lists and tables included, and full "
        "returns everything. It writes nothing."),
        {"properties": {"path": {"type": "string", "description": (
                            "Path of a run's output (a CRYSTAL .out, a Quantum ESPRESSO .pwo, a LAMMPS log)")},
                        "names": {"type": "array", "items": {"type": "string"}, "maxItems": 200,
                                  "description": "the properties to return by name (lists and tables included)"},
                        "full": {"type": "boolean", "default": False,
                                 "description": "return every property, lists and tables included"}},
         "required": ["path"]},
        title="Output properties", group="results")(output_properties)

    reg.tool("properties_thermo", (
        "Show the thermo data of a LAMMPS MD run as the GUI's Properties tab and mace plotting --thermo draw it: the "
        "stored series (temperature, potential and total energy, pressure for a 3D cell) with units, where MSER cuts "
        "the equilibration, and the averages after it. It reads stored values only: a run that is in no materials.db "
        "answers state not-in-db."),
        {"properties": {"path": {"type": "string", "description": "Path of the run's log (or another file of the run)"},
                        "db": {"type": "string", "description": "Path of the materials.db to read (default: the one "
                                                                "beside the run, then the folders above it)"}},
         "required": ["path"]},
        title="Thermo view", group="results")(properties_thermo)

    reg.tool("db_summary", (
        "Give a materials.db at a glance: its materials, calculations by status and type, dimensionalities and property "
        "names. Use db_search to find materials and db_material for one. It only reads the database."),
        {"properties": {"db": _DB}}, title="Database summary", group="results")(db_summary)

    reg.tool("db_search", (
        "Search the materials of a materials.db by text in the id or formula, dimensionality, calculation type or "
        "status, a space-group range, or having a property. It answers one page at a time: pass the page's next value "
        "as after. It only reads the database."),
        {"properties": {"db": _DB,
                        "query": {"type": "string", "maxLength": 100,
                                  "description": "text to find in a material's id or formula"},
                        "dimensionality": {"type": "array", "items": {"type": "string", "enum": DIMS},
                                           "description": "only materials of these dimensionalities"},
                        "calc_type": {"type": "string",
                                      "description": "only materials with a calculation of this type (SP, OPT, ...)"},
                        "calc_status": {"type": "string",
                                        "description": "only materials with a calculation in this status"},
                        "sg_min": {"type": "integer", "minimum": 1, "maximum": 230,
                                   "description": "the lowest space group number"},
                        "sg_max": {"type": "integer", "minimum": 1, "maximum": 230,
                                   "description": "the highest space group number"},
                        "property": {"type": "string", "description": "only materials that store this property"},
                        "sort": {"type": "string", "enum": SORTS, "default": "material_id",
                                 "description": "the column the page is sorted by"},
                        "direction": {"type": "string", "enum": ["asc", "desc"], "default": "asc",
                                      "description": "ascending or descending order"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 50,
                                  "description": "number of materials per page"},
                        "after": {"type": ["string", "array", "null"],
                                  "description": "the 'next' value of the previous page"}}},
        title="Search materials", group="results")(db_search)

    reg.tool("db_material", (
        "Show one material of a materials.db: its record, every calculation (type, status, files, settings), every "
        "stored property and, when two or more of its runs hold comparable magnetic orderings, the orderings by "
        "energy per formula unit against the lowest (orderings; select names the ones a rule picks). Find its id with "
        "db_search. It only reads the database."),
        {"properties": {"db": _DB, "material_id": {"type": "string",
                                                   "description": "the material's id (db_search lists them)"},
                        "select": {"type": "string",
                                   "description": "a rule for the magnetic orderings: lowest, lowest:N, within:X "
                                                  "(meV per formula unit) or all; the answer's selected names the "
                                                  "orderings it picks (nothing is copied)"},
                        "code": {"type": "string",
                                 "description": "with select, for a material run in more than one code: the code "
                                                "whose table is ranked (e.g. crystal, qe); energies of different "
                                                "codes are never ranked together, so without it nothing is "
                                                "selected"},
                        "max_properties": {"type": "integer", "minimum": 1, "maximum": 20000, "default": 2000,
                                           "description": "the largest number of stored properties returned"}},
         "required": ["material_id"]},
        title="Material record", group="results")(db_material)


@contextlib.contextmanager
def _quiet():
    """The parsers print progress lines; they go to stderr, never the protocol stream."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def _default_run(f: Path, bucket: str) -> Dict[str, Any]:
    """The default code's run as the other codes' rows read (``outputs.OutputRow``'s fields): its code and product
    name, the outcome and error class of its completion checker's ``bucket`` (the backend's ``bucket_outcome``,
    what its ``classify`` answers) and its calculation kind (``calc_kind_of_output``)."""
    from mace import codes
    from mace.codes.crystal.read import bucket_outcome
    backend = codes.get(codes.code_or_default(None))
    outcome, error_class = bucket_outcome(bucket)
    try:
        text = f.read_text(errors="ignore")
    except OSError:
        text = ""
    return {"code": backend.name, "label": codes.entry(backend.name).display_name, "outcome": outcome,
            "error_class": error_class, "calc_kind": backend.calc_kind_of_output(f, text)}


def outputs_scan(ctx, args):
    top = ctx.path(args.get("directory") or ".", kind="dir")
    from mace.codes import outputs
    from mace.completion_checker import categorize_output_file
    recursive = bool(args.get("recursive"))
    hidden = bool(args.get("include_hidden"))
    files = sorted(outputs.walk_visible(top, "*.out", include_hidden=hidden, recursive=recursive))
    buckets: Dict[str, List[str]] = {}
    runs: List[Dict[str, Any]] = []
    with _quiet():
        for i, f in enumerate(files):
            ctx.check()
            if len(files) > 20:
                ctx.progress(i / len(files), f.name)
            cat, _ = categorize_output_file(f)
            buckets.setdefault(cat, []).append(ctx.show(f))
            runs.append({"path": ctx.show(f), **_default_run(f, cat)})
        rows = outputs.scan(top, recursive=recursive, include_hidden=hidden)
    runs += [{"path": ctx.show(r.path), "code": r.code, "label": r.label, "outcome": r.outcome,
              "error_class": r.error_class, "calc_kind": r.calc_kind} for r in rows]
    by_code: Dict[str, int] = {}
    run_counts: Dict[str, Dict[str, int]] = {}
    for r in runs:
        by_code[r["code"]] = by_code.get(r["code"], 0) + 1
        group = run_counts.setdefault(r["code"], {})
        group[r["outcome"]] = group.get(r["outcome"], 0) + 1
    return {"directory": ctx.show(top), "n_outputs": len(runs),
            "counts": {k: len(v) for k, v in sorted(buckets.items())}, "outputs": buckets,
            "runs": runs, "run_counts": run_counts, "by_code": by_code}


def _extract(p: Path) -> Dict[str, Any]:
    from mace.properties import registry
    from mace.utils.property_extractor import CrystalPropertyExtractor
    x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
    # no Bader partition or packing grid in a tool call (MACE_DERIVED_EXPENSIVE=1: computed)
    x.skip_derived = frozenset(registry.expensive())
    with _quiet():
        return x.extract_all_properties(p) or {}


def _scalar(v) -> bool:
    return v is None or isinstance(v, (bool, int, float, str))


def _other_code(p: Path):
    """The code other than the default one that claims ``p`` as its output, else None (the default's path)."""
    from mace import codes
    backend = codes.for_output(p)
    return None if backend.name == codes.code_or_default(None) else backend


def _code_rows(backend, p: Path) -> Dict[str, Any]:
    """The rows the code's extractor gives for ``p`` (what its store path writes to materials.db)."""
    with _quiet():
        return dict(backend.extract(p, p.stem, p.stem) or {})


def _code_summary(ctx, p: Path, backend) -> Dict[str, Any]:
    from mace import codes
    with _quiet():
        facts = backend.facts(p)
    outcome = facts.outcome.value
    out: Dict[str, Any] = {"path": ctx.show(p), "code": backend.name, "label": codes.entry(backend.name).display_name,
                           "status": outcome, "outcome": outcome, "complete": outcome == "completed",
                           "calc_kind": facts.calc_kind, "error_class": facts.error_class,
                           "energy_ev": facts.energy_ev, "scf_cycles": facts.scf_cycles,
                           "details": {k: v for k, v in dict(facts.raw).items() if _scalar(v)}}
    try:
        props = _code_rows(backend, p)
    except Exception as exc:  # boundary: an MCP summary returns its facts when the code's rows fail (properties_error)
        props = {}
        out["properties_error"] = f"{type(exc).__name__}: {exc}"
    head = {k: props[k] for k in HEADLINE if k in props}
    for k, v in props.items():
        if ("gap" in k or k.endswith(("_energy_ev", "_energy_au"))) and _scalar(v) and k not in head:
            head[k] = v
    out["properties"] = head
    out["more"] = "output_properties lists every row the code's extractor reads"
    return out


def _run_output(p: Path) -> None:
    """ValueError unless a registered code claims ``p`` as its output (``mace next``'s test of a run, the one
    ``setup_next_options`` refuses with) or ``p`` has the default code's output name (a CRYSTAL output whose head
    has no banner, which the completion checker reads), in the words of that refusal's list of outputs (S-34)."""
    import re
    from mace import codes
    from mace.codes import next as code_next
    default = codes.get(codes.code_or_default(None))
    own_name = Path(default.output_for(p)).suffix.lower() == p.suffix.lower()
    if not own_name and code_next._parent_of(p) is None:
        kinds = re.search(r"\((.*?)\)", code_next.NOT_A_RUN).group(1)
        raise ValueError(f"{p.name} is not a run's output ({kinds}).")


def output_summary(ctx, args):
    p = ctx.path(args["path"], kind="file")
    _run_output(p)
    other = _other_code(p)
    if other is not None:
        return _code_summary(ctx, p, other)
    from mace.completion_checker import categorize_output_file
    from mace.utils import out_convergence as oc
    with _quiet():
        status, _ = categorize_output_file(p)
        conv = oc.parse(p)
        run = {k: v for k, v in _default_run(p, status).items() if k != "label"}
    out: Dict[str, Any] = {"path": ctx.show(p), "status": status, **run, "complete": conv.get("complete"),
                           "terminated": conv.get("terminated"), "is_opt": conv.get("is_opt"),
                           "stop": oc.stop_sentence(conv)}
    pts = conv.get("points") or []
    if conv.get("is_opt"):
        last = pts[-1] if pts else {}
        out["optimization"] = {"steps": len(pts), "end": (conv.get("opt") or {}).get("end"),
                               "satisfied": (conv.get("opt") or {}).get("satisfied"),
                               "last_step": {k: last.get(k) for k in ("energy_au", "max_grad", "rms_grad", "max_disp",
                                                                      "rms_disp", "converged", "cell") if k in last},
                               "thresholds": {k: (v or {}).get("value") for k, v in (conv.get("thresholds") or {}).items()}}
        if args.get("energies"):
            out["optimization"]["energies_au"] = [q.get("energy_au") for q in pts]
    try:
        props = _extract(p)
    except Exception as exc:
        props = {}
        out["properties_error"] = f"{type(exc).__name__}: {exc}"
    head = {k: props[k] for k in HEADLINE if k in props}
    for k, v in props.items():
        if "gap" in k and _scalar(v) and k not in head:
            head[k] = v
    out["properties"] = head
    out["more"] = "output_properties lists everything the extractor parsed"
    return out


def output_properties(ctx, args):
    p = ctx.path(args["path"], kind="file")
    other = _other_code(p)
    props = _extract(p) if other is None else _code_rows(other, p)
    props.pop("_metadata", None)
    names = args.get("names")
    if names:
        missing = [n for n in names if n not in props]
        got = {n: props[n] for n in names if n in props}
        return {"path": ctx.show(p), "properties": got, "missing": missing,
                "available": sorted(props) if missing else None}
    if args.get("full"):
        return {"path": ctx.show(p), "properties": props}
    scal = {k: v for k, v in props.items() if _scalar(v)}
    rest = sorted(k for k in props if k not in scal)
    return {"path": ctx.show(p), "properties": scal, "tables": rest,
            "note": "tables (lists and objects) come with names: [...] or full: true"}


def properties_thermo(ctx, args):
    p = ctx.path(args["path"])
    from mace.gui import properties_routes
    from .codes import _Served
    hint = ctx.show(ctx.path(args["db"], kind="file")) if args.get("db") else None
    return properties_routes.thermo_view(_Served(ctx.root), p, hint)


def _db(ctx, args) -> Path:
    p = ctx.path(args.get("db") or "materials.db", kind="file")
    from mace.gui import db as gdb
    if not gdb.is_materials_db(p):
        from mace.database.materials import NOT_A_DATABASE
        raise ValueError(NOT_A_DATABASE.format(ctx.show(p)))       # the GUI's and the CLI's words (F456-96)
    return p


def db_summary(ctx, args):
    p = _db(ctx, args)
    from mace.gui import db as gdb
    return {"db": ctx.show(p), **gdb.stats(p), "property_names": gdb.property_names(p)}


def db_search(ctx, args):
    p = _db(ctx, args)
    from mace.gui import db as gdb
    f = gdb.Filters(args.get("query") or "", args.get("dimensionality") or (), args.get("calc_type") or "",
                    args.get("calc_status") or "", args.get("sg_min"), args.get("sg_max"), args.get("property") or "")
    after = args.get("after")
    if isinstance(after, (list, tuple)):
        import json
        after = json.dumps(list(after))
    page = gdb.page(p, sort=args.get("sort") or "material_id", direction=args.get("direction") or "asc",
                    after=after, limit=int(args.get("limit") or 50), filters=f, with_total=True)
    return {"db": ctx.show(p), "filters": f.describe(), **page}


def db_material(ctx, args):
    p = _db(ctx, args)
    from mace.gui import db as gdb
    rec = gdb.material(p, str(args["material_id"]))
    cap = int(args.get("max_properties") or 2000)
    props = rec.get("properties") or []
    if len(props) > cap:
        rec["properties"] = props[:cap]
        rec["properties_truncated"] = len(props)
    # the Material page's Magnetic orderings (mace.properties.rows.orderings, the one row builder): only a material
    # with a group of comparable runs has the key
    from mace.properties import rows
    mid = (rec.get("material") or {}).get("material_id") or str(args["material_id"])
    orderings = gdb.read(p, lambda conn: rows.orderings(conn, mid))
    if orderings["groups"]:
        rec["orderings"] = orderings
    if args.get("select"):
        picked = rows.select_orderings(orderings, str(args["select"]), code=args.get("code"))
        rec["selected"] = {"rule": picked["rule"], "group": picked["group"],
                           "orderings": [x["ordering"] for x in picked["selected"]],
                           "calc_ids": [x["calc_id"] for x in picked["selected"]],
                           "lines": picked["warnings"] + picked["lines"]}
    return {"db": ctx.show(p), **rec}
