"""The Builder's GUI routes (BUILDER §12.1, PB-A4): ``/api/builder/`` and ``{prefix}builder-assets/``.

``GET builder/manifest``, ``POST builder/form/<kind>``, ``POST builder/run/<kind>``,
``GET builder/jobs/<id>`` and ``POST builder/setup/<tool>`` (``handle``); the Build tab's ``POST builder/record``,
``POST builder/rebuild``, ``POST builder/save`` and ``GET``/``POST builder/classes`` (PB-A5b, BK47-BK49,
BK53, BK91); and the fetched assets at
``builder-assets/<tool>/<cap>/<path>`` (``asset``, from ``server._pre_auth``: its own capability, no session).
``server.py`` imports this module on the first such request, and this module imports ``mace.builder`` inside
its functions, so ``mace gui`` startup loads neither (BK1). Every build goes through the registry's ``run``
(BK7); the document carries the build record as ``doc_meta.provenance.build`` (BK85), and today's
``/api/build/<id>`` documents stay as they are. The pool worker reaches the ``pool_job`` functions through
its ``builder.`` prefix (``builder.run.<kind>``, ``builder.setup.<tool>``, ``builder.job.<kind>``,
``builder.rebuild.<kind>``). A kind's ``file`` values and a record's input paths are served-folder-relative
in every request and record; they are resolved through ``st.resolve`` before a kind or ``rebuild`` reads them.

Module level: the standard library only (a pool worker imports this module, never ``server``).
"""
from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import unquote

log = logging.getLogger(__name__)

#: BK86: the capability of the asset path, one per server run; only the manifest route hands it out
CAP = secrets.token_urlsafe(32)
ASSET_PREFIX = "builder-assets/"
#: the bundle manifest a fetched tool keeps at <data dir>/<tool>/manifest.json (fixed here for PB-S2, PB-EPI)
ASSET_SCHEMA = "mace.builder.assets/1"
#: BK86's policy, narrowed to what the asset stub needs in Firefox 158 and Chromium 156 (2026-11-04,
#: tests/gui/test_bld_api.py): ``connect-src`` only the tool's own capability path (fetch of its .wasm and
#: worker script; 'self' when the Host cannot be written as a CSP host source, e.g. [::1]) and
#: ``worker-src blob:`` (an opaque origin starts its Worker from a blob: URL); never allow-same-origin
ASSET_CSP = ("sandbox allow-scripts; default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; "
             "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; connect-src {connect}; "
             "worker-src blob:; frame-ancestors 'self'; base-uri 'none'; form-action 'none'")
#: the sandboxed frame is an opaque origin: its fetch of the tool's own files is a CORS request whose
#: Origin is "null" (without this header both browsers refuse it); no cookie is ever sent or set
ASSET_ALLOW_ORIGIN = "null"
_HOST_SOURCE = re.compile(r"^[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*(:[0-9]+)?$")      # CSP3 host-part [port-part]
ASSET_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
               ".mjs": "text/javascript; charset=utf-8", ".wasm": "application/wasm",
               ".css": "text/css; charset=utf-8", ".json": "application/json", ".map": "application/json",
               ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
               ".gif": "image/gif", ".ico": "image/x-icon", ".woff": "font/woff", ".woff2": "font/woff2",
               ".ttf": "font/ttf", ".otf": "font/otf", ".txt": "text/plain; charset=utf-8"}
#: the test-hooks kinds module (honored only with MACE_GUI_TEST_HOOKS=1; README §6.2 Q-b8)
TEST_KINDS_ENV = "MACE_GUI_TEST_BUILDER_KINDS"
#: a choice whose label ends with one of these is an academic entry, listed only when the form asks
#: (BK70, X1b-02): mace.preopt.registry.tag's suffix; the license components' own tags are added at use
ACADEMIC_TAGS = ("(academic license)",)

_lock = threading.Lock()
_registry = None
_bundles: Dict[str, Optional[Dict[str, str]]] = {}     # tool -> {relative path: sha256}, None = refused
_started: Dict[str, str] = {}                           # job id -> job folder, for jobs this server started


# ---------------------------------------------------------------- the registry
def registry():
    """The registry the routes and the pool workers use: ``mace.builder.default_registry()``, plus the
    kinds and setup hooks of the module named by MACE_GUI_TEST_BUILDER_KINDS when MACE_GUI_TEST_HOOKS=1
    is set too (both are read from the environment, which the pool workers inherit). Once per process."""
    global _registry
    with _lock:
        if _registry is None:
            import mace.builder as B
            name = os.environ.get(TEST_KINDS_ENV, "").strip()
            if name and os.environ.get("MACE_GUI_TEST_HOOKS") == "1":
                import importlib
                mod = importlib.import_module(name)
                d = B.default_registry()
                _registry = B.Registry(d.kinds(include_hidden=True) + tuple(mod.KINDS),
                                       {**d.setup_hooks(), **dict(getattr(mod, "SETUP", None) or {})})
            else:
                _registry = B.default_registry()
        return _registry


def _kind(handler, reg, kind_id: str):
    from mace.builder.base import UnknownKind
    kind = reg.get(kind_id)
    if kind.hidden and not handler.state.test_hooks:
        raise UnknownKind(f"unknown Builder kind {kind_id!r}")
    return kind


# ---------------------------------------------------------------- the API
def handle(handler, method: str, route: str, payload):
    """``/api/builder/...`` (``route`` without ``/api/``); ``payload`` is the query (GET) or the body (POST)."""
    from mace.builder.base import UnknownKind
    from mace.core.refusal import Refusal, RefusedError
    from . import editor
    sub = route[len("builder/"):]
    body = payload if isinstance(payload, dict) else {}
    try:
        if method == "GET" and sub == "manifest":
            return _manifest(handler)
        if method == "GET" and sub.startswith("jobs/"):
            return _jobs(handler, sub[len("jobs/"):], payload)
        if method == "POST" and sub.startswith("form/"):
            return _form(handler, sub[len("form/"):], body)
        if method == "POST" and sub.startswith("run/"):
            return _run(handler, sub[len("run/"):], body)
        if method == "POST" and sub.startswith("setup/"):
            return _setup(handler, sub[len("setup/"):], body)
        if method == "POST" and sub.startswith("acknowledge/"):
            return _acknowledge(handler, sub[len("acknowledge/"):], body)
        if method == "POST" and sub == "record":
            return _record(handler, body)
        if method == "POST" and sub == "rebuild":
            return _rebuild(handler, body)
        if method == "POST" and sub == "save":
            return _save(handler, body)
        if method == "GET" and sub == "classes":
            return _classes_get(handler, payload)
        if method == "POST" and sub == "classes":
            return _classes_post(handler, body)
        return handler._error(404, f"unknown API route {route}")
    except UnknownKind as exc:
        return handler._error(404, str(exc))
    except RefusedError as exc:
        return _refused(handler, exc.refusals)
    except ValueError as exc:
        # a bad body or a builder's own check: its text, as a refusal (BK85a); every other error, and the
        # ValueError kinds the server answers in their own way (KindConflict 409, HeldBudget, ...), and
        # WriterBusy (409 with the writer), PermissionError (403) etc., get the server's answers
        if type(exc) not in (ValueError, editor.EditError):
            raise
        return _refused(handler, [Refusal(str(exc) or type(exc).__name__, category="input")])


def _refused(handler, refusals):
    """BK85a: 400 ``{"error": <first reason>, "refusals": [<Refusal dicts>]}``."""
    return handler._json({"error": refusals[0].reason, "refusals": [r.to_dict() for r in refusals]}, 400)


def _manifest(handler):
    """BK26, BK28: the registry's manifest (hidden kinds with test hooks only) plus the GUI's own key, with no
    academic-only choice (BK70: the listing filter of mace build list and MCP; the form route lists them when
    asked, show_academic)."""
    from mace.builder.cli import listed_manifest
    m = listed_manifest(registry().manifest(include_hidden=handler.state.test_hooks, ctx=None))
    m["gui"] = {"asset_cap": CAP, "asset_prefix": ASSET_PREFIX}
    return handler._json(m)


def _academic(label: str) -> bool:
    from mace.builder.cli import is_academic_label      # the listing filter's own test (EFG-7)
    return is_academic_label(label)


def _form(handler, kind_id: str, body: Dict[str, Any]):
    """BK27: the form of a kind for the open document and the values so far. ``show_academic`` lists the
    academic entries of a choice (BK70, X1b-02); it never changes what validates."""
    from mace.codes import schema
    from mace.core.selection import OfferContext, PartialSelection
    reg = registry()
    kind = _kind(handler, reg, kind_id)
    values = body.get("values") or {}
    if not isinstance(values, dict):
        raise ValueError("values must be an object")
    _, structure, _ = _source(handler, body)
    values, paths = _file_values(handler.state, reg, kind, values)
    specs = _form_specs(reg.specs(kind))
    values = _plan_values(specs, values)
    academic = body.get("show_academic") is True
    form = schema.to_form_json(specs, PartialSelection(extra={"kind": kind.id, "academic": academic}),
                               host="builder", values=values,
                               ctx=None if structure is None else OfferContext(structure=structure))
    if not academic:
        for f in form["fields"]:
            if f.get("choices"):
                f["choices"] = [c for c in f["choices"] if not _academic(c.get("label", ""))]
    _form_texts(form)
    return handler._json(_unabs(form, paths, str(handler.state.root)))


#: UX-BLD1 §1.2: an unset lattice constant's line once the element is chosen (``_reference`` of mace.builder.nano)
REFERENCE_LATTICE = "Not set: ASE's reference, {a} Å for {element}"
#: lattice-constant key -> (its element key, its lattice key or the one lattice the kind uses)
_LATTICE_OF = {"wulff.lattice": ("wulff.element", "wulff.structure"), "cluster.lattice": ("cluster.element", "=fcc")}
#: the line of a required field left empty: the dialog shows a hint instead (B9); a Builder form draws only "Not set:"
#: lines, so this one is never drawn there
REQUIRED_LINE = "Required"


def _form_specs(specs) -> tuple:
    """The specs a Builder form draws: the common ``seed`` spec as the last, Advanced row of the kind's last section
    (UX-BLD1 §1.1, the treatment section); display only, the specs a build validates with are the registry's."""
    last = next((s.section for s in reversed(specs) if s.section and s.key != "seed"), "")
    return tuple(dataclasses.replace(s, section=last, advanced=True) if s.key == "seed" and last else s
                 for s in specs)


def _plan_values(specs, values: Dict[str, Any]) -> Dict[str, Any]:
    """The dialog's values (GUI surface: atom numbers from 1) as the canonical plan values ``to_form_json`` takes,
    one ``coerce(..., source="gui")`` per value (UX-BLD1 §1.4: the form answers the numbers it was sent). A value the
    GUI parse refuses goes on as sent (the form shows it), except an atom list, which would read one higher."""
    from mace.codes import schema
    by_key = {s.key: s for s in specs}
    out: Dict[str, Any] = {}
    for k, v in values.items():
        spec = by_key.get(k)
        if spec is None:
            out[k] = v
            continue
        try:
            out[k] = schema._surface(spec, schema.coerce(spec, v, source="gui"), "plan")
        except ValueError:
            if spec.type != "atoms":
                out[k] = v
    return out


#: F456-139 (F3-53): a model field left empty takes the registry's default model of this scope; its line names it
MODEL_DEFAULT_SCOPE = {"screen.model": "preopt"}
MODEL_DEFAULT_LINE = "Not set: the pre-optimization default, {label}"


def _model_default_line(scope: str) -> Optional[str]:
    """``MODEL_DEFAULT_LINE`` with the registry's default model of ``scope`` (``preopt.registry.default_id``)."""
    from mace.preopt import registry as models
    try:
        return MODEL_DEFAULT_LINE.format(label=models.get(models.default_id(scope))["label"])
    except (StopIteration, KeyError, TypeError, ValueError):
        return None


def _form_texts(form: Dict[str, Any]) -> None:
    """The Builder tables' display texts on a form (UX-BLD1 §1.2): a triple's ``presets``, a short choice's
    ``title``, the lattice constant's ``Not set:`` line naming ASE's value for the chosen element, and no line under
    an empty required field."""
    from mace.codes import labels
    shown = form.get("values") or {}
    for f in form["fields"]:
        key = f["key"]
        if key in labels.BUILDER_PRESETS:
            f["presets"] = [list(t) for t in labels.BUILDER_PRESETS[key]]
        for c in f.get("choices") or ():
            title = labels.BUILDER_CHOICE_TITLES.get((key, c.get("value")))
            if title:
                c["title"] = title
        if key in _LATTICE_OF:
            # the line names the chosen element and lattice: a change to either asks for the form again
            refresh = f.setdefault("refresh_on", [])
            refresh.extend(k for k in _LATTICE_OF[key] if not k.startswith("=") and k not in refresh)
        d = f.get("default") or {}
        if d.get("value") is not None:
            continue
        if key in _LATTICE_OF:
            el_key, lat_key = _LATTICE_OF[key]
            els = shown.get(el_key) or []
            lattice = lat_key[1:] if lat_key.startswith("=") else shown.get(lat_key)
            a = _reference_lattice(els[0], lattice) if len(els) == 1 and lattice else None
            if a is not None:
                d["line"] = REFERENCE_LATTICE.format(a=labels.fmt_num(a), element=els[0])
        elif key in MODEL_DEFAULT_SCOPE and str(d.get("line", "")).startswith("Not set"):
            d["line"] = _model_default_line(MODEL_DEFAULT_SCOPE[key]) or d["line"]
        elif f.get("required") and d.get("line") == "Not set":
            d["line"] = REQUIRED_LINE


def _reference_lattice(element: str, lattice: str) -> Optional[float]:
    """ASE's reference lattice constant the kind uses for an unset one (``mace.builder.nano._reference``, the one
    code path): only when the element's reference symmetry is ``lattice``; otherwise the kind refuses (R-nano-4),
    and the line stays the general one."""
    try:
        from mace.builder import nano
        return nano._reference(element, lattice, "")
    except (ImportError, KeyError, ValueError):
        return None


#: §1.4/§1.11 (PB-A5b): a path the request or a record names outside the served folder (or in a hidden one)
OUTSIDE = "the input {path} is outside the served folder"


def _inside(st, rel: str) -> Path:
    """A served-folder-relative path (or an absolute one inside the folder) as its absolute path; outside the
    served folder, through a link out of it, or in a hidden folder: a refusal (400) with OUTSIDE's text."""
    try:
        p = Path(rel)
        target = st.resolve(p.relative_to(st.root).as_posix() if p.is_absolute() else rel, must_exist=False)
        st.rel_new(target)
    except (PermissionError, ValueError):
        raise ValueError(OUTSIDE.format(path=rel)) from None
    return target


def _file_values(st, reg, kind, values: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """The kind's ``file`` values (a path relative to the served folder, or ``{path, sha256?}``) with their
    paths made absolute through ``st.resolve`` (a kind and the schema's sha256 check read the file from the
    server's or a pool worker's cwd otherwise), and the map {absolute: as sent} that turns them back."""
    out, paths = dict(values), {}
    for spec in reg.specs(kind):
        v = out.get(spec.key)
        if spec.type != "file" or v is None:
            continue
        rel = v.get("path") if isinstance(v, dict) else v
        if not isinstance(rel, str) or not rel:
            continue                                    # the schema refuses it with its own text
        p = str(_inside(st, rel))
        paths[p] = rel
        out[spec.key] = {**v, "path": p} if isinstance(v, dict) else p
    return out, paths


def _unabs(obj: Any, paths: Dict[str, str], root: Optional[str] = None) -> Any:
    """``obj`` with every absolute path of ``paths`` written back as the served-relative one it came from
    (exact substitution, longest first), and then any other path under ``root`` written relative to it: no
    answer shows the server's absolute paths (CRT-W20b M16)."""
    subs = sorted(paths.items(), key=lambda kv: -len(kv[0]))
    if root:
        subs.append((root.rstrip("/") + "/", ""))

    def fix(x):
        if isinstance(x, str):
            for a, r in subs:
                x = x.replace(a, r)
            return x
        if isinstance(x, dict):
            return {k: fix(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [fix(v) for v in x]
        return x
    return fix(obj) if subs else obj


def _source(handler, body: Dict[str, Any]) -> Tuple[Any, Any, Optional[Dict[str, Any]]]:
    """The request's source as (the server's _Source, a Structure, the record's source reference), or
    (None, None, None) without one. A source built here before keeps its record as the Structure's
    origin, so the next build inherits its license pairs (BK34)."""
    raw = body.get("source")
    if raw is None:
        return None, None, None
    from mace.core.structure import BuildRecord, Structure
    from . import cache as gui_cache, server as S, structures
    st = handler.state
    src = S._source(st, raw)
    # a session's atoms carry their chain and residue names (BK110); a held or file source's are in its payload
    names = None if all(src.atoms.has(k) for k in ("labels", "groups")) else structures.names_of(src.payload or {})
    structure = Structure.from_ase(src.atoms, pbc=tuple(bool(x) for x in src.atoms.pbc),
                                   **(dict(zip(("labels", "groups"), names)) if names else {}))
    hit = re.search(r"/builder/(?:run|form)/([^/?#]+)", str(getattr(handler, "path", "") or ""))
    try:
        kind = registry().get(unquote(hit.group(1))) if hit else None
    except KeyError:
        kind = None
    if kind is not None and src.kind == "path" and src.payload and src.payload.get("path"):
        # a biomolecule kind (the route's builder/run/<kind> or builder/form/<kind>) reads a PDB or mmCIF file's
        # chain, residue and atom names, as the CLI and MCP do (BK110); ASE's reader drops them
        from mace.builder import bio
        try:
            read = bio.source_for(kind, st.resolve(src.payload["path"]), raw.get("frame"))
        except (PermissionError, FileNotFoundError):
            read = None
        structure = read if read is not None else structure
    if getattr(kind, "group", None) == "bio" and structure.periodicity and structure.groups:
        # a named crystal (a fetched unit cell, a CRYST1 file) is its molecule to a bio kind, as source_for reads it
        structure = Structure.from_cell(structure.numbers, structure.positions, None, pbc=(False, False, False),
                                        labels=structure.labels, groups=structure.groups)
    rec = ((src.meta or {}).get("provenance") or {}).get("build") if isinstance(src.meta, dict) else None
    if isinstance(rec, dict):
        structure = dataclasses.replace(structure, origin=BuildRecord.from_dict(rec))
    elif src.kind == "path" and src.payload and src.payload.get("path"):
        side = _sidecar_record(st, src.payload["path"])     # a reopened built file: its X.build.json, as the CLI
        if side is not None:                                # reads it (BK35; its license pairs inherit, BK34a)
            structure = dataclasses.replace(structure, origin=side)
    ref: Dict[str, Any] = {}
    if src.kind == "path" and src.payload and src.payload.get("path"):
        try:
            ref = {"path": src.payload["path"],
                   "sha256": gui_cache.sha256_file(st.resolve(src.payload["path"]))}
        except (PermissionError, FileNotFoundError):
            ref = {}
        if ref and raw.get("frame") is not None:
            ref["frame"] = int(raw["frame"])
    return src, structure, ref or None


def _sidecar_record(st, rel: str):
    """The build record of the served file ``rel``'s sidecar (``record.sidecar_path``), or None without one."""
    from mace.builder import record as R
    from mace.core.refusal import RefusedError
    try:
        p = st.resolve(rel)
    except (PermissionError, FileNotFoundError):
        return None
    side = R.sidecar_path(p)
    if side == p or not side.is_file():
        return None
    try:
        return R.read_sidecar(side)
    except (RefusedError, OSError, ValueError, KeyError, TypeError):
        return None


def _check(reg, kind, structure, values: Dict[str, Any]) -> Dict[str, Any]:
    """``run``'s own checks, made first (BK7: ``Registry.run`` makes the same calls again): a missing
    source, the values, and the kind's availability; every refusal answers before anything starts. The
    validated values, as ``Registry.run`` gives them to the kind (atoms 0-based), are returned for the
    estimate (FC4 #1: the dialog's numbers are 1-based)."""
    from mace.codes import schema
    from mace.builder import deps
    from mace.core.refusal import Refusal, RefusedError
    from mace.core.selection import OfferContext, PartialSelection
    if kind.accepts and structure is None:
        raise RefusedError([Refusal(deps.NO_SOURCE.format(kind=kind.title), axis="source", category="structure")])
    offer = None if structure is None else OfferContext(structure=structure)
    resolved, refusals = schema.validate_with_origins(reg.specs(kind), dict(values),
                                                      PartialSelection(extra={"kind": kind.id}), ctx=offer,
                                                      source="gui", draw_seed=False)
    refusals = list(reg.availability(kind, offer)) + list(refusals)
    if refusals:
        raise RefusedError(refusals)
    return {k: r.value for k, r in resolved.items() if r.value is not None}


def _estimate(kind, structure, values):
    """The kind's estimate (BK15: inline-safe), or None when the size is unknown before running."""
    if not kind.estimate:
        return None
    from mace.builder import resolve
    from mace.core.refusal import Refusal, RefusedError
    try:
        return resolve(kind.estimate)(structure, values)
    except ValueError as exc:
        if isinstance(exc, RefusedError):
            raise
        raise RefusedError([Refusal(str(exc), category="input")]) from None


def _estimate_json(est) -> Optional[Dict[str, Any]]:
    """The estimate as JSON, with what the dialog's preview pane needs before anything is built (UX-BLD2
    §1.4): ``bbox``, the outline cell's side lengths less the box's vacuum (a 0D result's bounding box);
    ``view_only`` above the editor's limit; ``refusal``, the build route's own text above MAX_BUILD_ATOMS."""
    if est is None:
        return None
    from mace.builder.base import GUI_BOX_VACUUM_A
    from . import editor, server as S
    d = dataclasses.asdict(est)
    if d.get("cell") is not None:
        d["cell"] = [list(r) for r in d["cell"]]
        d["bbox"] = [max(0.0, math.sqrt(sum(x * x for x in r)) - GUI_BOX_VACUUM_A) for r in d["cell"]]
    n = d.get("n_atoms")
    if n is not None:
        d["view_only"] = n > editor.MAX_ATOMS
        if n > S.MAX_BUILD_ATOMS:
            d["refusal"] = f"this makes {n:,} atoms; builds stop at {S.MAX_BUILD_ATOMS:,}"
    return d


def _db(st, body: Dict[str, Any]) -> Optional[Path]:
    """The ``db`` a kind's ``on_finish`` writes: an existing MACE materials database inside the served
    folder and not in a hidden one (as the other db routes require), else a refusal (400)."""
    from . import db as gui_db
    rel = body.get("db")
    if not rel:
        return None
    try:
        db = st.resolve(str(rel))
        st.rel_new(db)                              # not in a hidden folder
    except (PermissionError, FileNotFoundError) as exc:
        raise ValueError(f"db: {exc}" if isinstance(exc, PermissionError) else f"db: {rel} does not exist") from None
    if not db.is_file() or not gui_db.is_materials_db(db):
        raise ValueError(f"{db.name} is not a MACE materials database")
    return db


def _finish_db(st, body: Dict[str, Any]) -> Path:
    """The database a kind's ``on_finish`` is given (BK58): the body's ``db`` (``_db``), else the served folder's
    materials.db, made by the first save when there is none, as ``mace build run`` makes ./materials.db and MCP the
    served folder's (the kind's own settings decide whether it saves); a file of that name that is not a MACE
    materials database is refused."""
    from mace.builder.cli import DEFAULT_DB
    from . import db as gui_db
    if body.get("db"):
        return _db(st, body)
    path = Path(st.root) / DEFAULT_DB
    if path.exists() and not (path.is_file() and gui_db.is_materials_db(path)):
        raise ValueError(f"{path.name} is not a MACE materials database")
    return path


def _timing(t0: float) -> str:
    return f"build;dur={(time.perf_counter() - t0) * 1000:.1f}"


def _run(handler, kind_id: str, body: Dict[str, Any]):
    """``POST builder/run/<kind>`` ``{source?, params, preview?, open_as?, confirm?, db?, out?, wait?}``
    (§12.1): a preview (packed, or the outline above PREVIEW_MAX), a document (a session, or a held
    view-only structure above editor.MAX_ATOMS), a report, or a pool task (202). A pool kind's preview and
    build are pool tasks (BK14), and so is a kind whose size is unknown (BK15); an enumerating kind is
    always a job task (``builder.job.<kind>``)."""
    from mace.builder.base import NOCTX
    from . import compute, editor, server as S, tasks as gui_tasks
    st = handler.state
    t0 = time.perf_counter()
    reg = registry()
    kind = _kind(handler, reg, kind_id)
    values = body.get("params") or {}
    if not isinstance(values, dict):
        raise ValueError("params must be an object")
    src, structure, ref = _source(handler, body)
    values, paths = _file_values(st, reg, kind, values)
    checked = _check(reg, kind, structure, values)
    client = handler.headers.get("X-Mace-Client")
    wait = body.get("wait", gui_tasks.WAIT_S)
    db = _finish_db(st, body) if kind.on_finish else None
    if db is not None and _saves(checked):        # Save survivors: No takes no writer (F456-51)
        from . import dbwriters
        if dbwriters.owner(db):                 # busy now: 409 before anything runs
            raise dbwriters.WriterBusy(dbwriters.owner(db))
    payload = {"kind": kind.id, "source": None if structure is None else structure.to_dict(), "source_ref": ref,
               "values": values, "paths": paths}
    if kind.pool and not kind.enumerates and "out" in body:   # the work folder the user chose (ctx.work_dir)
        payload["out"] = str(_out(st, kind, body.get("out"), NO_WORK, make=True))
    if kind.enumerates:                 # a preview is the estimate and the first candidates; a build is the job
        return (_estimate_task if body.get("preview") else _job)(handler, kind, payload, body, client)
    title = f"{kind.title} of {src.label}" if src is not None else kind.title
    job = "builder.run." + kind.id
    est = _estimate(kind, structure, checked)
    n = None if est is None else est.n_atoms
    if body.get("preview"):
        def preview(raw):
            return _preview(raw, est)
        if kind.pool or n is None:
            doc = str(body.get("doc") or "")
            # typing in the dialog asks again per change: the newer preview of a kind and document wins
            t = st.tasks.submit(job, "Preview: " + title, job, payload, doc=doc, client=client, finish=preview,
                                supersede=("builder.preview", kind.id, client, doc))
            return gui_tasks.answer(handler, st.tasks, t, wait)
        if n > S.PREVIEW_MAX:
            return handler._json({"outline_only": True, "n": n, "cell": _estimate_json(est)["cell"],
                                  "summary": est.summary, "estimate": _estimate_json(est)}, timing=_timing(t0))
        raw = compute.GATE.run(None, lambda: _execute(reg, kind, structure, ref, values, NOCTX, paths))
        return handler._json(preview(raw), timing=_timing(t0))
    if n is not None and n > S.MAX_BUILD_ATOMS:
        raise ValueError(f"this makes {n:,} atoms; builds stop at {S.MAX_BUILD_ATOMS:,}")
    if n is not None and n > editor.MAX_ATOMS:
        st.held.check_room(S.BYTES_PER_ATOM * n)       # refused before it runs
    open_as = body.get("open_as") if isinstance(body.get("open_as"), dict) else {}

    def finish(raw):
        return _finish(st, kind, raw, src, values, open_as, client, db)
    if n is not None and n <= S.INLINE_MAX and not kind.pool:
        with compute.GATE.slot(pool=False):
            raw = _execute(reg, kind, structure, ref, values, NOCTX, paths)
        return handler._json(finish(raw), timing=_timing(t0))

    def finish_task(raw):
        from . import dbwriters
        try:
            return finish(raw)
        except dbwriters.WriterBusy as exc:            # the lock was taken while the task ran
            raise gui_tasks.TaskFailed(str(exc), kind="busy") from None
    t = st.tasks.submit(job, title, job, payload, doc=str(body.get("doc") or ""), client=client, finish=finish_task)
    return gui_tasks.answer(handler, st.tasks, t, wait)


def _preview(raw: Dict[str, Any], est) -> Dict[str, Any]:
    from . import cache as gui_cache, server as S
    if "report" in raw:
        return {"report": raw["report"], "summary": raw["summary"], "seed": raw["seed"]}
    pl = S._built_payload(raw, "preview", {"available": False, "note": "preview"})
    return {"preview": gui_cache.pack(pl, raw["frac"]), "n": len(raw["numbers"]), "cell": raw["cell"],
            "summary": raw["summary"], "estimate": _estimate_json(est), "info": raw.get("info"), "seed": raw["seed"],
            "readout": _readout(raw)}


#: UX-BLD2 §1.5: the size the readout gives for a kind, computed from the preview's coordinates
READOUT_SIZE = {"nano.tube": "diameter", "nano.wire": "diameter", "nano.wulff": "diameter",
                "nano.cluster": "diameter", "nano.ribbon": "width"}


def _length(x: float) -> str:
    """A length of the readout: rounded to 0.01 Å and written by the one number format (README rule 9)."""
    from mace.codes.labels import fmt_num
    return f"{fmt_num(round(float(x), 2))} Å"


def _hill(numbers) -> str:
    from ase.data import chemical_symbols
    counts: Dict[str, int] = {}
    for z in numbers:
        counts[chemical_symbols[int(z)]] = counts.get(chemical_symbols[int(z)], 0) + 1
    order = (["C", "H"] if "C" in counts else []) + sorted(e for e in counts if not ("C" in counts and e in ("C", "H")))
    return "".join(f"{e}{counts[e] if counts[e] > 1 else ''}" for e in order if e in counts)


def _readout(raw: Dict[str, Any]) -> Dict[str, Any]:
    """The preview pane's readout texts (UX-BLD2 §1.5), every length formatted here, never by the client:
    ``formula`` (Hill order), ``dimensionality`` ("0D cluster", "1D, period 2.46 Å", "2D, 8.42 × 8.42 Å"),
    the kind's size (``diameter`` or ``width``, READOUT_SIZE) and ``notes``, the kind summary's clauses after
    its first one (the formula and count it repeats), verbatim."""
    cell, numbers, pbc = raw["cell"], raw["numbers"], list(raw.get("pbc") or [])
    cart = [[sum(f[i] * cell[i][x] for i in range(3)) for x in range(3)] for f in raw["frac"]]
    try:
        kind = json.loads(raw["record"]["recipe"]).get("kind", "")
    except (KeyError, TypeError, ValueError):
        kind = ""
    per = [i for i in range(3) if i < len(pbc) and pbc[i]]
    norm = lambda v: math.sqrt(sum(x * x for x in v))  # noqa: E731
    if not per:
        dim = "0D cluster" if kind.startswith("nano.") else "0D molecule"
    elif len(per) == 1:
        dim = f"1D, period {_length(norm(cell[per[0]]))}"
    else:
        dim = f"{len(per)}D, " + " × ".join(_length(norm(cell[i]))[:-2] for i in per) + " Å"
    out: Dict[str, Any] = {"formula": _hill(numbers), "dimensionality": dim}
    size = READOUT_SIZE.get(kind)
    if size and cart and len(per) <= 1:
        # about the atoms' centroid, and across the periodic axis for a 1D result
        c = [sum(p[k] for p in cart) / len(cart) for k in range(3)]
        u = [x / (norm(cell[per[0]]) or 1.0) for x in cell[per[0]]] if per else [0.0, 0.0, 0.0]
        pts = []
        for p in cart:
            d = [p[k] - c[k] for k in range(3)]
            t = sum(d[k] * u[k] for k in range(3))
            pts.append([d[k] - t * u[k] for k in range(3)])
        far = max(pts, key=norm)
        if size == "diameter":
            value = 2 * norm(far)            # twice the farthest atom's distance from the center (or the axis)
        else:
            # a ribbon: its extent along the direction of its farthest atom from the axis (in its plane)
            w = [x / (norm(far) or 1.0) for x in far]
            proj = [sum(p[k] * w[k] for k in range(3)) for p in pts]
            value = max(proj) - min(proj)
        out[size] = f"{size} {_length(value)}"
    parts = [p.strip() for p in str(raw.get("summary") or "").split(";")]
    out["notes"] = [p for p in parts[1:] if p]
    return out


def _finish(st, kind, raw: Dict[str, Any], src, values, open_as, client, db) -> Dict[str, Any]:
    """A run's result -> the route's answer (in the request thread, or the task's finish callback): a
    document through server._finish_build with the record (BK85), or the report; then the kind's
    ``on_finish`` under the database's writer lock (BK58), never in a pool worker."""
    from mace.core.structure import BuildRecord
    from . import server as S
    record = BuildRecord.from_dict(raw["record"])
    if "report" in raw:
        out: Dict[str, Any] = {"report": raw["report"], "summary": raw["summary"], "seed": raw["seed"]}
    else:
        if src is None:                 # a kind that builds from nothing: named after itself
            from ase import Atoms
            src = S._Source(Atoms(), kind.id.split(".", 1)[0], "builder", "", None)
            open_as = {"name": kind.id.replace(".", "_"), "label": kind.title, **open_as}
        op = kind.alias or kind.id.split(".", 1)[1]
        out = S._finish_build(st, raw, src, op, values, open_as, client, record=record)
        out["seed"] = raw["seed"]
        if isinstance(out.get("session"), dict):
            _remember_built(st, record, out["session"].get("session"))
    if kind.on_finish:
        from mace.builder.cli import finish_line
        fin = out["on_finish"] = _on_finish(kind, out, record, db, _saves(values))
        out["on_finish_line"] = finish_line(fin, db)       # the line the CLI prints (F456-52)
    return out


def _saves(values: Dict[str, Any]) -> bool:
    """Whether a run with these values saves into the database: Save survivors (``screen.save``) No saves
    nothing, so it neither checks nor takes the database's writer (F456-51)."""
    v = values.get("screen.save", True)
    return not (v is False or str(v).strip().lower() in ("false", "no", "0"))


def _on_finish(kind, result: Dict[str, Any], record, db: Optional[Path], saves: bool = True) -> Dict[str, Any]:
    """BK58: ``kind.on_finish(result, record, *, db, lock)`` inside ``dbwriters.holding(db, "Builder " +
    title)``; WriterBusy -> 409. ``result`` is the route's answer so far, ``lock`` the holder's token
    (None, and no lock, when the request names no database or the run saves nothing)."""
    from mace.builder import resolve
    from . import dbwriters
    fn = resolve(kind.on_finish)
    if db is None or not saves:
        return dict(fn(result, record, db=None if db is None else str(db), lock=None) or {})
    with dbwriters.holding(db, "Builder " + kind.title) as token:
        return dict(fn(result, record, db=str(db), lock=token) or {})


def _job(handler, kind, payload: Dict[str, Any], body: Dict[str, Any], client):
    """An enumerating kind: a job task ``builder.job.<kind>`` writing the job folder ``out`` (inside the
    served folder), answered at once (202). The job is registered here, so ``GET builder/jobs/<id>``
    serves it; its result is ``{"job", "out", "count", "capped"}`` (§12.1; the run itself is
    ``mace.builder.jobs.run``, PB-A7). ``resume: true`` continues the job in ``out`` (BK61, ``jobs.resume``); with
    ``wait`` the route waits that long for the task, so a refusal found before anything is written answers 400."""
    from mace.builder import jobs
    from . import tasks as gui_tasks
    st = handler.state
    rel = body.get("out")
    out = _out(st, kind, rel, NO_OUT)               # confined before the job runs: inside, not hidden, real
    jid = jobs.job_id(out)
    with _lock:
        _started[jid] = str(out)
    job = "builder.job." + kind.id
    resume = body.get("resume") is True
    payload = {**payload, "out": str(out), "rel": rel, "confirm": body.get("confirm") is True, "resume": resume}

    def finish(raw):
        res = dict(raw or {})
        res.update(job=jid, out=st.rel_new(out))
        return res
    t = st.tasks.submit(job, f"{kind.title}: {'resume ' if resume else ''}{rel}", job, payload,
                        doc=str(body.get("doc") or ""), client=client, finish=finish)
    # ``wait``: a refusal found before the job writes (the folder, the large run) answers 400 with its refusals
    return gui_tasks.answer(handler, st.tasks, t, body.get("wait", 0.0))


#: the folder a pool build works in (``ctx.work_dir``: Packmol's files), and an enumerating kind's job folder
NO_WORK = "{kind} works in a folder: choose one inside the served folder"
NO_OUT = "{kind} writes a job folder: choose a folder inside the served folder"
NO_CANDIDATE = "{kind}: these values give no candidate"
#: the Enumerate panel's preview: the first candidates, at most this many, drawn for at most this long
PREVIEW_CANDIDATES = 12
PREVIEW_LIMIT_S = 10.0


def _out(st, kind, rel: Any, empty: str, make: bool = False) -> Path:
    """``out`` confined to the served folder (not hidden, links resolved) or a refusal on the axis ``out``
    (``empty``'s text without one); ``make``: the folder is made when it does not exist."""
    from mace.core.refusal import Refusal, RefusedError
    if not rel or not isinstance(rel, str):
        raise RefusedError([Refusal(empty.format(kind=kind.title), axis="out", category="input")])
    try:
        out = st.out_dir(st.resolve(rel, must_exist=False))
    except PermissionError as exc:
        raise RefusedError([Refusal(f"out: {exc}", axis="out", category="input")]) from None
    if make:
        if out.exists() and not out.is_dir():
            raise RefusedError([Refusal(f"out: {rel} is a file; choose a folder", axis="out", category="input")])
        out.mkdir(parents=True, exist_ok=True)
    return out


def _estimate_task(handler, kind, payload: Dict[str, Any], body: Dict[str, Any], client):
    """``run/<kind>`` with ``preview`` on an enumerating kind: the pool task ``builder.estimate.<kind>`` (the
    newer one of a client, kind and document wins, as a preview), nothing written. Its answer is the first
    candidate's preview (``preview``, ``n``, ``cell``, ``readout``) and ``estimate`` (``jobs.describe``),
    ``count``, ``count_is_bound``, ``seconds``, ``bytes``, ``large``, ``candidates`` (``{label, formula, n,
    preview}``, up to PREVIEW_CANDIDATES) and ``seed``: the job route with that seed writes these candidates
    first (BK63, BK64)."""
    from . import tasks as gui_tasks
    st = handler.state
    job, doc = "builder.estimate." + kind.id, str(body.get("doc") or "")
    t = st.tasks.submit(job, "Estimate: " + kind.title, job, payload, doc=doc, client=client, finish=_estimate_answer,
                        supersede=("builder.preview", kind.id, client, doc))
    return gui_tasks.answer(handler, st.tasks, t, body.get("wait", gui_tasks.WAIT_S))


def _estimate_answer(raw: Dict[str, Any]) -> Dict[str, Any]:
    from . import cache as gui_cache, server as S
    cands = raw["candidates"]
    out = _preview({**cands[0], "seed": raw["seed"]}, None)
    out.update({k: raw[k] for k in ("estimate", "count", "count_is_bound", "seconds", "bytes", "large", "ask", "seed")})
    out["candidates"] = [{"label": c["label"], "formula": _hill(c["numbers"]), "n": len(c["numbers"]),
                          "preview": gui_cache.pack(S._built_payload(c, "preview", {"available": False}), c["frac"])}
                         for c in cands]
    return out


def _jobs(handler, jid: str, query):
    """BK65: ``GET builder/jobs/<id>?offset=&limit=`` for a job this server started, or
    ``?path=<job folder>`` for one the user opened (inside the served folder, and only with its own id)."""
    from mace.builder import jobs
    st = handler.state
    rel = handler._q(query, "path")
    if rel:
        out: Optional[str] = str(st.resolve(rel))
        if jobs.job_id(out) != jid:
            out = None
    else:
        with _lock:
            out = _started.get(jid)
    if out is None:
        return handler._error(404, f"unknown job {jid}")
    try:
        listing = jobs.listing(out, offset=handler._q(query, "offset", 0), limit=handler._q(query, "limit", 100))
    except FileNotFoundError:
        return handler._error(404, f"job {jid} has no job.json yet")
    return handler._json(listing)


def _license(tool: str) -> Dict[str, Any]:
    """What the GUI shows before a setup runs: the component's license row and, for an acknowledged
    (academic or non-commercial) component, the acknowledgment texts (licenses.texts_for, BK79)."""
    from mace.builder import licenses
    c = licenses.COMPONENTS.get(tool)
    if c is None:
        return {"component": tool, "license": "", "verdict": "", "url": "", "ack_required": False,
                "text": f"{tool} has no license row; nothing is fetched until its setup runs"}
    out = {"component": tool, "label": c.label or tool, "license": c.license, "verdict": c.verdict, "url": c.url,
           "ack_required": c.ack_required, "tag": c.tag}
    if c.ack_required:
        t = licenses.texts_for(tool)
        out["text"] = t["banner"].format(label=out["label"], license=c.license, url=c.url).replace(" ()", "").strip()
        out["statement"] = t["statement"].format(license=c.license)
    else:
        out["text"] = f"{tool} is distributed under {c.license}" + (f" ({c.url})" if c.url else "") + "."
    return out


def _plan(tool: str) -> List[str]:
    """What the setup of ``tool`` does, shown before anything runs: the lines ``mace build setup <tool>`` prints
    before it asks (the license and attribution, where it installs, the size and files against the free space and
    the quota, the GPU, the download), from the hook itself asked without consent and without a terminal, less the
    line that asks for ``--yes`` or the academic flag. Nothing is created, downloaded or recorded. Empty when the
    hook gives no plan."""
    from mace.builder import licenses, resolve
    hook = resolve(registry().setup_hooks()[tool])
    lines: List[str] = []
    try:
        hook(yes=False, accept_academic=False, tty=False, ask=None, out=lambda text: lines.append(str(text)))
    except Exception:  # boundary: a hook that cannot plan; the GUI then shows its command instead
        log.warning("the setup of %s gave no plan", tool, exc_info=True)
        return []
    asks = set()
    if tool in licenses.COMPONENTS and licenses.COMPONENTS[tool].ack_required:
        asks = {x.strip() for x in licenses.texts_for(tool)["no_flag"].splitlines() if x.strip()}
    return [x.strip() for x in "".join(lines).splitlines()
            if x.strip() and x.strip() not in asks and not x.strip().endswith("run it again with --yes to go ahead")]


def _setup(handler, tool: str, body: Dict[str, Any]):
    """BK25: ``POST builder/setup/<tool>`` ``{accept, accept_academic?, plan?, wait?}``: 404 for a tool with no
    hook; without ``accept`` a 409 with the license (and with ``plan`` the plan, ``_plan``) and nothing runs; else a
    pool task ``builder.setup.<tool>`` running the hook with tty=False, yes=True, ask=None."""
    from . import tasks as gui_tasks
    st = handler.state
    if tool not in registry().setup_hooks():
        return handler._error(404, f"no setup for {tool}")
    if body.get("accept") is not True:
        return handler._json({"license": _license(tool), **({"plan": _plan(tool)} if body.get("plan") is True else {})},
                             409)
    job = "builder.setup." + tool
    payload = {"tool": tool, "accept_academic": body.get("accept_academic") is True}

    def finish(raw):
        from mace.builder import deps
        deps.reset()                     # what the setup installed is probed again
        forget(tool)
        if int(raw.get("rc") or 0) != 0:
            tail = "\n".join(str(raw.get("output") or "").strip().splitlines()[-6:])
            raise gui_tasks.TaskFailed(f"Setting up {tool} stopped (exit code {raw['rc']})", hint=tail)
        return raw
    t = st.tasks.submit(job, f"Set up {tool}", job, payload, client=handler.headers.get("X-Mace-Client"),
                        finish=finish)
    return gui_tasks.answer(handler, st.tasks, t, body.get("wait", gui_tasks.WAIT_S))


#: a component the GUI cannot acknowledge (no acknowledgment, or not a component)
NO_ACK = "{tool} needs no acknowledgment"


def _acknowledge(handler, tool: str, body: Dict[str, Any]):
    """The GUI's acknowledgment (``licenses.ACK_HOW``, F456-30): ``POST builder/acknowledge/<component>``
    ``{accept?}``. Without ``accept`` a 409 with the license and its statement (``_license``), nothing recorded;
    with it the dated acknowledgment (``licenses.acknowledge(<component>, "gui")``), so the kind it refused runs
    and its results carry the tag and the date (``licenses.result_pairs``). 400 for a component that takes none."""
    from mace.builder import licenses
    c = licenses.COMPONENTS.get(tool)
    if c is None or not c.ack_required:
        return handler._error(400, NO_ACK.format(tool=tool))
    if body.get("accept") is not True:
        from mace.utils import license_ack
        return handler._json({"license": {**_license(tool), "where": str(license_ack.ack_dir())}}, 409)
    licenses.acknowledge(tool, "gui")
    return handler._json({"component": tool, "acknowledged": licenses.acknowledgment(tool)})


# ---------------------------------------------------------------- the Build tab (PB-A5b: BK47-BK49, BK53, BK91)
#: BK91's refusals (provisional texts, PB-A5b §1.2, §1.5)
NO_RECORD = "this structure has no build record"
NO_MATERIAL_RECORD = "the material {id} has no build record"
EDITED = ("this structure was changed after it was built, so its build record no longer describes it; rebuild it "
          "or build it again, or save the edited structure without its build record with File › Save As…")
NO_DB = "db: give the materials.db to save into"
#: Rebuild of a build made from a document that was never saved: the record holds only its fingerprint (FC4 #8;
#: provisional)
NEEDS_SOURCE = "rebuild needs the structure it was built from (open it, then Rebuild)"
#: the CLI's REBUILD_DB_HOW in the GUI's words (provisional)
REBUILD_DB_HOW = "open the materials.db that holds it, then Rebuild"


def _ReadOnlyDb(path):
    """The read-only materials reader, ``mace.builder.store._ReadOnlyDb`` (one reader for the GUI and
    ``mace build``, Q-A1 (a)); imported when called, as this module imports ``mace.builder``."""
    from mace.builder.store import _ReadOnlyDb as reader
    return reader(path)


def _subject(handler, body: Dict[str, Any]) -> Dict[str, Any]:
    """The record a request is about: ``{db, material_id}`` (a saved material, read only) or ``{source}``
    (a document: the record the server holds with its session, held structure or file, never one the page
    sends). ``{record, src, structure, db, material_id}``; no record: a refusal with BK91's text."""
    st = handler.state
    mid = body.get("material_id")
    if mid is not None:
        if not isinstance(mid, str) or not mid:
            raise ValueError("material_id must be a material id")
        db = _db(st, body)
        if db is None:
            raise ValueError("db: give the materials.db that holds the material")
        rec = _ReadOnlyDb(db).get_build_record(mid)
        if rec is None:
            raise ValueError(NO_MATERIAL_RECORD.format(id=mid))
        return {"record": rec, "src": None, "structure": None, "db": db, "material_id": mid}
    if body.get("source") is None:
        raise ValueError("give a source (the document) or db and material_id")
    raw = body["source"]
    if isinstance(raw, dict) and isinstance(raw.get("path"), str) and raw["path"].endswith(".json"):
        # a record file (a report's X.build.json, or a record JSON), as mace build show reads it (BK91)
        from mace.builder import cli as BC
        try:
            p = st.resolve(raw["path"])
            rec, _ = BC.record_of(str(p))
        except (PermissionError, FileNotFoundError):
            raise ValueError(f"{raw['path']} is not a file in the served folder") from None
        except BC.Refused as exc:
            raise ValueError(exc.reasons[0] if exc.reasons else NO_RECORD) from None
        return {"record": rec, "src": None, "structure": None, "db": _db(st, body), "material_id": None, "file": p}
    src, structure, _ = _source(handler, body)
    rec = structure.origin if structure is not None else None
    if rec is None and src is not None and src.kind == "path" and src.payload and src.payload.get("path"):
        from mace.builder import jobs                   # BK66: a job's candidate file, as the CLI reads it
        rec = jobs.candidate_record(st.resolve(src.payload["path"]))
    if rec is None:
        raise ValueError(NO_RECORD)
    file = st.resolve(src.payload["path"]) if src is not None and src.kind == "path" and src.payload else None
    return {"record": rec, "src": src, "structure": structure, "db": _db(st, body), "material_id": None, "file": file}


def _rel_or_none(st, p) -> Optional[str]:
    try:
        return st.rel(Path(p))
    except (ValueError, OSError):
        return None


def _recorded_files(rec, reg) -> List[Tuple[str, Optional[str]]]:
    """(path, sha256 or None) of every file the record names: its inputs' and its ``file``/``refs`` values'."""
    recipe = rec.recipe_dict()
    out = [(str(e["path"]), e.get("sha256")) for e in recipe.get("inputs") or () if e.get("path")]
    try:
        specs = {s.key: s for s in reg.specs(reg.get(str(recipe.get("kind", ""))))}
    except KeyError:                                 # UnknownKind: rebuild refuses it itself
        specs = {}
    for key, value in (recipe.get("params") or {}).items():
        t = specs[key].type if key in specs else ""
        items = value if t == "refs" and isinstance(value, list) else [value] if t == "file" else []
        out += [(str(i["path"]), i.get("sha256")) for i in items if isinstance(i, dict) and i.get("path")]
    return out


def _record_base(st, rec, near: Optional[Path]) -> Path:
    """The folder a record's relative paths are read in (§1.4): the nearest folder from ``near`` (the folder of the
    file the record belongs to) up to the served folder in which each of them is, unchanged where the record holds its
    sha256 (a build made with ``mace build run`` in its own folder, as the CLI's ``--root``); else the served folder
    (the GUI records its paths from there, and the rebuild says why an input is not found)."""
    from . import cache as gui_cache
    rel = [(p, sha) for p, sha in _recorded_files(rec, registry()) if not Path(p).is_absolute()]
    if not rel or near is None:
        return st.root

    def holds(folder: Path) -> bool:
        for p, sha in rel:
            f = folder / p
            try:
                if not f.is_file() or (sha and gui_cache.sha256_file(f) != sha):
                    return False
            except OSError:
                return False
        return True
    folder = Path(near)
    while folder != st.root and st.root in folder.parents:
        if holds(folder):
            return folder
        folder = folder.parent
    return st.root


def _under(st, base: Path, rel: str) -> str:
    """A recorded path in the form ``_inside`` reads, relative to the served folder: as recorded when ``base`` is
    the served folder (or the path is absolute), else under ``base``."""
    if Path(rel).is_absolute() or base == st.root:
        return rel
    return (base / rel).relative_to(st.root).as_posix()


def _parent_link(st, rec, db, near: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """BK91's parent link: the first input's file inside the served folder (read in ``_record_base``), or its
    material in ``db``."""
    inputs = rec.recipe_dict().get("inputs") or []
    first = inputs[0] if inputs else {}
    if first.get("path"):
        try:
            p = _inside(st, _under(st, _record_base(st, rec, near), str(first["path"])))
        except ValueError:
            return None
        return {"path": st.rel(p)} if p.is_file() else None
    if first.get("material_id") and db is not None and _ReadOnlyDb(db).get_material(first["material_id"]):
        return {"db": st.rel(db), "material_id": first["material_id"]}
    return None


def _record(handler, body: Dict[str, Any]):
    """``POST builder/record`` ``{source}`` | ``{db, material_id}`` (BK91): the record's rows through
    ``record.display_rows`` (the one function ``mace build show`` prints too), the parent link, the save
    dialog's defaults (``default_id``, the databases, the folder) and ``saved_as``."""
    from mace.builder import record as R, store
    from . import properties_routes
    st = handler.state
    s = _subject(handler, body)
    rec, src = s["record"], s["src"]
    recipe = rec.recipe_dict()
    on_disk = s.get("file") is not None                # a structure file, or a record file (a report's)
    run = s["file"] if on_disk else st.root / (src.name if src is not None else "built")
    folder = run.parent if on_disk else st.root
    dbs = [st.rel(p) for p in properties_routes.candidate_dbs(st, run, None)]
    out = {"rows": [[k, v] for k, v in R.display_rows(rec)], "kind": recipe.get("kind", ""),
           "parent": _parent_link(st, rec, s["db"], folder if on_disk else None), "inputs": recipe.get("inputs") or [],
           "material_class": rec.material_class, "default_id": store.default_id(rec), "recipe": rec.recipe,
           "saved_as": s["material_id"], "databases": dbs, "folder": "" if folder == st.root else st.rel(folder),
           "held": bool(src is not None and src.kind == "held")}
    if s["db"] is not None:
        out["db"] = st.rel(s["db"])
    return handler._json(out)


#: the documents the builds of this server opened, as opened: {record fingerprint: (numbers, positions,
#: lattice)}, the newest BUILT_KEEP (§1.5's reference for a restored draft or a file)
BUILT_KEEP = 64


def _shape(s) -> Tuple[Any, Any, Any]:
    return (list(s.numbers), [list(p) for p in s.positions], [None if v is None else list(v) for v in s.lattice])


def _remember_built(st, record, sid) -> None:
    """Keep the structure a build's new session opened with, under its record's fingerprint (§1.5)."""
    from collections import OrderedDict
    from mace.core.structure import Structure
    fp = dict(record.provenance).get("fingerprint")
    if not fp:
        return
    try:
        sess = st.sessions.get(str(sid))
    except KeyError:
        return
    with sess.lock:
        shape = _shape(Structure.from_ase(sess.atoms, pbc=tuple(bool(x) for x in sess.atoms.pbc)))
    with _lock:
        refs = st.__dict__.setdefault("_builder_built", OrderedDict())
        refs[fp] = shape
        refs.move_to_end(fp)
        while len(refs) > BUILT_KEEP:
            refs.popitem(last=False)


def _edited(st, raw, src, structure, rec, db=None) -> bool:
    """PB-A5b §1.5's rule: a held structure is never edited; a session or a file is unedited only when its
    structure is the record's: the record's fingerprint, or (the document is rebuilt from fractional
    coordinates and 0-2D are centered in the GUI box, so its fingerprint is not the record's) the structure
    this server's build opened for that record, within ``record.EXACT_TOL``. A session with an undo step is
    edited; a draft restored after a reload (its history empty) counts only by that comparison (the rule for a
    restored draft: "unedited only when its fingerprint equals the record's, or the structure equals, within
    record.EXACT_TOL, the one this server's build opened for that record"). A structure this server's build did
    not open (a reopened built file, a draft after a restart) is unedited when its record rebuilds to it, the
    CLI's rule (ii) (``_rebuilds_to``)."""
    from mace.builder.record import EXACT_TOL
    from mace.core.identity import approx_equal, structure_fingerprint
    if src.kind == "held":
        return False
    if src.kind == "session":
        sess = st.sessions.get(str(raw["session"]))
        with sess.lock:
            if sess.history:
                return True
    fp = dict(rec.provenance).get("fingerprint")
    if structure_fingerprint(structure) == fp:
        return False
    with _lock:
        ref = (st.__dict__.get("_builder_built") or {}).get(fp)
    if ref is None:
        path = st.resolve(src.payload["path"]) if src.kind == "path" and src.payload else None
        return not _rebuilds_to(st, structure, rec, db, path.parent if path is not None else None, path)
    now = _shape(structure)
    return not (now[0] == ref[0] and approx_equal(now[1], ref[1], tol=EXACT_TOL)
                and approx_equal(now[2], ref[2], tol=EXACT_TOL))


def _rebuilds_to(st, structure, rec, db=None, near: Optional[Path] = None, path: Optional[Path] = None) -> bool:
    """``mace build save``'s edit rule (ii) (``cli.edit_state``): the record, its relative inputs read in
    ``_record_base`` (the served folder, or the folder at or above ``near`` that holds them), rebuilds (same or
    within tolerance) to ``structure`` within ``record.EXACT_TOL`` once the GUI's vacuum box is undone. A record
    that reads a file outside the served folder is never rebuilt here (edited). ``path``: the file the structure was
    read from (a stored kind's job candidate is its file, F456-216 D8)."""
    from mace.builder import cli as BC
    reg = registry()
    reader = _ReadOnlyDb(db) if db else None
    base = _record_base(st, rec, near)
    try:
        for p in BC._recorded_paths(rec, reg):
            _inside(st, _under(st, base, p))
        if reader is not None:                          # a material it builds from: its saved file, here too
            from mace.builder import record as BR
            for mid in BC.material_inputs(rec, reg):
                row = reader.get_material(mid)
                saved = BR.source_path(reader, row) if row else None
                if saved is not None:
                    _inside(st, str(saved))
    except ValueError:
        return False
    try:
        rooted, _ = BC.rooted(rec, base, reg)
        return BC.edit_state(structure, rooted, reg=reg, reader=reader, path=path)[0] == "unedited"
    except Exception:  # boundary: a kind's rebuild is not trusted to refuse in its own words; edited is the safe answer
        return False


def _save(handler, body: Dict[str, Any]):
    """``POST builder/save`` ``{source, name?, db, folder}`` (BK47-BK49): ``store.save`` with the record the
    server holds, in the request thread under ``dbwriters.holding(db, "Builder save")`` (``WriterBusy`` ->
    the server's 409 with its text). ``db`` and ``folder`` inside the served folder and not hidden; an
    edited structure is refused (§1.5). ``{material_id, path, sidecar, db}``, served-folder-relative."""
    from mace.builder import store
    from mace.core.refusal import Refusal
    from . import dbwriters
    st = handler.state
    if body.get("material_id") is not None:
        raise ValueError("give the document to save (source); a material is saved already")
    db = _db(st, body)                              # the paths first: an escape is refused before any read
    if db is None:
        raise ValueError(NO_DB)
    rel, name = body.get("folder") or ".", body.get("name")
    if not isinstance(rel, str) or (name is not None and not isinstance(name, str)):
        raise ValueError("folder and name are text")
    try:
        folder = st.resolve(rel, must_exist=False)
        st.rel_new(folder)
    except PermissionError as exc:
        raise ValueError(f"folder: {exc}") from None
    if folder.exists() and not folder.is_dir():
        raise ValueError(f"folder: {rel} is not a folder")
    if not folder.is_dir():                         # store.save's own refusal, before the structure is read
        return _refused(handler, [Refusal(store.NO_FOLDER.format(folder=rel), axis="folder", category="input")])
    s = _subject(handler, body)
    src, structure, rec = s["src"], s["structure"], s["record"]
    if _edited(st, body["source"], src, structure, rec, db):
        raise ValueError(EDITED)
    res = store.save(structure, rec, name=name or None, db=db, folder=folder,
                     lock=dbwriters.holding(db, "Builder save"))
    if res.refusals:
        mapping = {str(folder): rel}
        return _refused(handler, [Refusal(_unabs(r.reason, mapping, str(st.root)), axis=r.axis,
                                          category=r.category) for r in res.refusals])
    return handler._json({"material_id": res.material_id, "path": st.rel(res.path), "sidecar": st.rel(res.sidecar),
                          "db": st.rel(db)})


def _class_dict(st, entry) -> Dict[str, Any]:
    loc = list(entry.location) if entry.source == "db" else [_rel_or_none(st, x) or Path(x).name
                                                             for x in entry.location]
    return {"tag": entry.cls.tag, "name": entry.cls.name, "version": entry.cls.version, "source": entry.source,
            "location": loc, "notes": entry.cls.notes, "class": entry.cls.to_dict()}


def _classes_get(handler, query):
    """``GET builder/classes?db=`` (BK53, BK55): the project library (``<served root>/.mace/builder/classes``),
    the user library and the classes the database's materials carry, with BK53's problems."""
    from mace.builder import classes as C
    st = handler.state
    db = _db(st, {"db": handler._q(query, "db")})
    listing = C.list_classes(st.root, db=db)
    return handler._json(_unabs({"classes": [_class_dict(st, e) for e in listing.entries],
                                 "problems": [p.reason for p in listing.problems]}, {}, str(st.root)))


def _classes_post(handler, body: Dict[str, Any]):
    """``POST builder/classes`` ``{class, library: "project"|"user"}`` (BK53): validated by
    ``MaterialClass.from_dict`` and written by ``save_class`` (the same class again: a no-op; another
    content under its ``name@version``: CONFLICT). The project library is confined to the served folder
    (``save_class`` follows links: a ``.mace``, ``builder`` or ``classes`` link out of it is refused)."""
    from mace.builder import classes as C
    st = handler.state
    doc = body.get("class")
    if not isinstance(doc, dict):
        raise ValueError("class must be an object")
    base = doc.get("base")
    if isinstance(base, dict) and set(base) == {"path"} and isinstance(base["path"], str):
        from . import cache as gui_cache        # a file base inside the served folder: its sha256 read here
        p = _inside(st, base["path"])
        if not p.is_file():
            raise ValueError(f"base: {base['path']} is not a file")
        doc = {**doc, "base": {"path": st.rel(p), "sha256": gui_cache.sha256_file(p)}}
    cls = C.MaterialClass.from_dict({"schema": C.SCHEMA, **doc}, what="this class")
    library = body.get("library") or "project"
    if library == "user":
        lib = C.user_library()
    elif library == "project":
        rel = C.project_library(".").as_posix()
        try:
            lib = st.resolve(rel, must_exist=False)
        except PermissionError:
            raise ValueError(f"the class library {rel} is a link out of the served folder") from None
    else:
        raise ValueError("library is project or user")
    path = C.save_class(cls, lib)
    return handler._json({"tag": cls.tag, "library": library, "path": _rel_or_none(st, path) or path.name})


def _rebuild(handler, body: Dict[str, Any]):
    """``POST builder/rebuild`` ``{source}`` | ``{db, material_id}`` (BK37-BK40): always a pool task
    ``builder.rebuild.<kind>`` (BK14), answered through ``gui_tasks.answer``; its result is ``{verdict,
    drift, refusals, notes, exit}``. The record's input paths and ``file``/``refs`` values are served-
    folder-relative: each is resolved through ``st.resolve`` (outside: OUTSIDE's refusal) and the job gets
    a record with the absolute paths (never stored) and the structure of its first input as ``source``;
    every path in the answer is written back as the served-relative one (§1.4, M16)."""
    from mace.core.identity import canonical_json
    from mace.core.structure import Structure
    from . import server as S, tasks as gui_tasks
    st = handler.state
    s = _subject(handler, body)
    rec = s["record"]
    recipe = rec.recipe_dict()
    paths: Dict[str, str] = {}
    base = _record_base(st, rec, s["file"].parent if s.get("file") is not None else None)

    def absolute(rel: str) -> str:
        p = str(_inside(st, _under(st, base, rel)))
        paths[p] = rel
        return p
    for entry in recipe.get("inputs") or []:
        if entry.get("path"):
            entry["path"] = absolute(str(entry["path"]))
    from mace.builder.base import UnknownKind
    reg = registry()
    try:
        specs = {sp.key: sp for sp in reg.specs(reg.get(recipe.get("kind", "")))}
    except UnknownKind:                                 # rebuild refuses an unknown kind itself
        specs = {}
    for key, value in (recipe.get("params") or {}).items():
        t = specs[key].type if key in specs else ""
        items = value if t == "refs" and isinstance(value, list) else [value] if t == "file" else []
        for item in items:
            if isinstance(item, dict) and item.get("path"):
                item["path"] = absolute(str(item["path"]))
    job_rec = dataclasses.replace(rec, recipe=canonical_json(recipe)) if recipe else rec
    source, refused = None, None
    first = (recipe.get("inputs") or [{}])[0]
    try:
        rec_kind = reg.get(recipe.get("kind", ""))
    except UnknownKind:
        rec_kind = None
    if first.get("path"):
        from mace.builder import bio
        named = bio.source_for(rec_kind, first["path"], first.get("frame"))   # a bio kind's names (BK110)
        try:
            if named is not None:
                source = named.to_dict()
            else:
                src = S._source(st, {"path": st.rel(Path(first["path"])), "frame": first.get("frame", -1)})
                source = Structure.from_ase(src.atoms, pbc=tuple(bool(x) for x in src.atoms.pbc)).to_dict()
        except (OSError, ValueError, PermissionError):
            source = None                               # rebuild's input check says why
    elif first.get("material_id") and s["db"] is not None:
        # a build from a material (FC4 #8, as mace build rebuild): its saved file, inside the served folder
        from mace.builder import cli as BC, record as BR
        reader = _ReadOnlyDb(s["db"])
        row = reader.get_material(first["material_id"])
        saved = BR.source_path(reader, row) if row else None
        if saved is not None:
            _inside(st, str(saved))
        try:
            source = BC.material_structure(reader, first["material_id"], rec_kind).to_dict()
        except BC.Refused:
            source = None                               # rebuild's input check says why
    elif set(first) == {"fingerprint"}:
        refused = NEEDS_SOURCE                          # a document never saved: only its fingerprint is known
    reference = None                                    # BUILDER §4.3: the saved file, or the open document
    if s["material_id"] is not None:
        from mace.builder import record as BR
        reader = _ReadOnlyDb(s["db"])
        saved = BR.source_path(reader, reader.get_material(s["material_id"]))
        if saved is not None and saved.is_file():
            reference = {"path": str(_inside(st, str(saved)))}
    elif s["structure"] is not None:
        reference = {"structure": dataclasses.replace(s["structure"], origin=None).to_dict()}
    kind = str(recipe.get("kind") or "unknown")
    payload = {"record": job_rec.to_dict(), "source": source, "db": None if s["db"] is None else str(s["db"]),
               "paths": paths, "root": str(st.root), "reference": reference, "refused": refused}
    label = s["material_id"] or (s["src"].label if s["src"] is not None else kind)
    job = "builder.rebuild." + kind
    t = st.tasks.submit(job, f"Rebuild {label}", job, payload, doc=str(body.get("doc") or ""),
                        client=handler.headers.get("X-Mace-Client"), finish=lambda raw: raw)
    return gui_tasks.answer(handler, st.tasks, t, body.get("wait", gui_tasks.WAIT_S))


def _rebuild_job(ctx, kind, record=None, source=None, db=None, paths=None, root=None, reference=None, refused=None,
                 **_):
    """``mace build rebuild``'s function (``cli.rebuild``: ``record.rebuild`` with the record's source, BK37-BK40)
    in a pool worker with the routes' registry; ``reference`` (a material's saved file, or the open document) is
    compared with when the rebuilt fingerprint is not the record's (BUILDER §4.3). ``{verdict, drift, refusals,
    notes, exit}``, every absolute path written back as served-relative (M16)."""
    from mace.builder import cli as BC, record as R
    from mace.core.structure import BuildRecord
    if refused:
        return {"verdict": "refused", "drift": [], "refusals": [refused], "notes": [], "exit": R.exit_code("refused")}
    ref = None
    if reference:
        ref = Path(reference["path"]) if reference.get("path") else _structure(reference.get("structure"))
    try:
        rep = BC.rebuild(BuildRecord.from_dict(record), reg=registry(), reader=_ReadOnlyDb(db) if db else None,
                         ctx=ctx, reference=ref, source=_structure(source), db_how=REBUILD_DB_HOW)
    except BC.Refused as exc:
        return _unabs({"verdict": "refused", "drift": [], "refusals": list(exc.reasons), "notes": [],
                       "exit": R.exit_code("refused")}, paths or {}, root)
    out = {"verdict": rep.verdict, "drift": list(rep.drift), "refusals": [r.reason for r in rep.refusals],
           "notes": list(rep.notes), "exit": R.exit_code(rep.verdict)}
    return _unabs(out, paths or {}, root)


# ---------------------------------------------------------------- runs (request thread and pool worker)
def _jsonable(info) -> Dict[str, Any]:
    out = {}
    for k, v in dict(info or {}).items():
        if k in ("record", "seed"):
            continue
        try:
            json.dumps(v)
        except (TypeError, ValueError):
            continue
        out[str(k)] = v
    return out


def _execute(reg, kind, structure, ref, values, ctx, paths=None) -> Dict[str, Any]:
    """One run through ``Registry.run`` (BK7), as plain data: ``{"cell", "frac", "numbers", "pbc",
    "summary", "info", "record", "seed"}`` (``report`` instead of the arrays for a report kind), with
    ``labels`` and ``groups`` for a result with chain and residue names. A 0-2D result becomes arrays
    through ``Structure.to_ase(vacuum=GUI_BOX_VACUUM_A)`` (CORE I3)."""
    from mace.builder.base import GUI_BOX_VACUUM_A
    built = reg.run(kind, source=structure, values=values, source_ref=ref, ctx=ctx, surface="gui")
    rec = built.info.get("record")
    out: Dict[str, Any] = {"summary": built.summary, "info": _jsonable(built.info), "seed": built.info.get("seed"),
                           "record": _unabs(rec.to_dict(), paths or {})}     # a file value as the user chose it
    if built.structure is None:
        out["report"] = json.loads(json.dumps(built.report or {}, default=str))
        return out
    s = built.structure
    atoms = s.to_ase(vacuum=GUI_BOX_VACUUM_A)
    out.update(cell=[[float(x) for x in r] for r in atoms.cell[:]],
               frac=[[float(x) for x in r] for r in atoms.get_scaled_positions(wrap=False)],
               numbers=[int(z) for z in atoms.numbers], pbc=[bool(x) for x in s.pbc])
    if s.groups and s.labels:           # chain and residue names (BK110): the new document keeps them
        out.update(labels=list(s.labels), groups=list(s.groups))
    return out


def _structure(d):
    if d is None:
        return None
    from mace.core.structure import Structure
    return Structure.from_dict(d)


def _run_job(ctx, kind, source=None, source_ref=None, values=None, paths=None, **_):
    reg = registry()
    return _execute(reg, reg.get(kind), _structure(source), source_ref, values or {}, ctx, paths)


def _setup_job(ctx, tool, accept_academic=False, **_):
    from mace.builder import resolve
    hook = resolve(registry().setup_hooks()[tool])
    lines = []
    rc = hook(yes=True, accept_academic=bool(accept_academic), tty=False, ask=None,
              out=lambda text: lines.append(str(text)))
    return {"tool": tool, "rc": int(rc or 0), "output": "".join(lines)}


def _enumerate_job(ctx, kind, source=None, source_ref=None, values=None, out="", confirm=False, resume=False,
                   rel=None, **_):
    """The job (``jobs.run``), or with ``resume`` its continuation (``jobs.resume``: the recipe from job.json).
    A refusal names the folder as the user gave it (``rel``); a folder that holds this job offers Resume (the
    refusal's ``fix``, BK61)."""
    from mace.builder import jobs
    from mace.core.refusal import RefusedError
    reg = registry()
    try:
        if resume:
            res = jobs.resume(out, kind=reg.get(kind), ctx=ctx, registry=reg, surface="gui")
        else:
            res = jobs.run(reg.get(kind), source=_structure(source), values=values or {}, out=out, ctx=ctx,
                           surface="gui", confirm_large=bool(confirm), registry=reg, source_ref=source_ref)
    except RefusedError as exc:
        same = jobs.SAME_JOB.format(out=Path(out))
        raise RefusedError([dataclasses.replace(
            r, reason=r.reason.replace(str(Path(out)), rel) if rel else r.reason,
            fix="resume" if r.reason == same else r.fix) for r in exc.refusals]) from None
    return dict(res)


def _estimate_job(ctx, kind, source=None, source_ref=None, values=None, **_):
    """``builder.estimate.<kind>``: ``jobs.run``'s own checks, estimate, stream and large-run question, with the
    seed it would draw (``jobs._validated``, ``jobs._estimate``, ``jobs._stream``, ``jobs._pair``, ``jobs._over``),
    and the first candidates of that stream as arrays (_execute's), nothing written; no candidate is a refusal."""
    from mace.builder import jobs
    from mace.builder.base import GUI_BOX_VACUUM_A
    from mace.core.refusal import Refusal, RefusedError
    reg = registry()
    k, src = reg.get(kind), _structure(source)
    _, _, vals, seed = jobs._validated(reg, k, src, values or {}, "gui")
    est, stream = jobs._estimate(k, reg, src, vals, seed, ctx, clock=time.monotonic, probe_limit_s=jobs.PROBE_LIMIT_S)
    stream = stream if stream is not None else jobs._stream(k, reg, src, vals, seed, ctx)
    cands, t0 = [], time.monotonic()
    while len(cands) < min(PREVIEW_CANDIDATES, est.count or PREVIEW_CANDIDATES):
        if cands and time.monotonic() - t0 > PREVIEW_LIMIT_S:
            break
        ctx.check()
        item = next(stream, None)
        if item is None:
            break
        s, variant = jobs._pair(k, item)
        atoms = s.to_ase(vacuum=GUI_BOX_VACUUM_A)
        label = variant.get("label")
        label = label if isinstance(label, str) else str(len(cands) + 1)
        cands.append({"label": label, "summary": f"{k.title}; {label}",
                      "info": {}, "record": {}, "cell": [[float(x) for x in r] for r in atoms.cell[:]],
                      "frac": [[float(x) for x in r] for r in atoms.get_scaled_positions(wrap=False)],
                      "numbers": [int(z) for z in atoms.numbers], "pbc": [bool(x) for x in s.pbc]})
    if not cands:
        raise RefusedError([Refusal(NO_CANDIDATE.format(kind=k.title), category="input")])
    limits = jobs.thresholds()
    over = jobs._over(est, limits)                  # BK64: the CLI's question, asked before the job starts
    return {"estimate": jobs.describe(est), "count": int(est.count or 0), "count_is_bound": bool(est.count_is_bound),
            "seconds": jobs.total_seconds(est), "bytes": jobs.disk_bytes(est), "large": bool(over),
            "ask": jobs.LARGE_ASK.format(why=", ".join(over)) if over else None, "seed": seed, "candidates": cands}


def pool_job(name: str) -> Callable:
    """The pool worker's ``builder.`` jobs (``pool_worker.run``): run, setup, job, estimate and rebuild."""
    _, what, rest = name.split(".", 2) if name.count(".") >= 2 else (name, "", "")
    fn = {"run": _run_job, "setup": _setup_job, "job": _enumerate_job, "estimate": _estimate_job,
          "rebuild": _rebuild_job}.get(what)
    if fn is None or not rest:
        raise ValueError(f"unknown pool job {name!r}")
    if what == "setup":
        return lambda ctx, **kw: fn(ctx, **{**kw, "tool": rest})
    return lambda ctx, **kw: fn(ctx, **{**kw, "kind": rest})


# ---------------------------------------------------------------- fetched assets (BK86)
def _safe_rel(rel: Any) -> bool:
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel or "\x00" in rel:
        return False
    return all(part not in ("", ".", "..") for part in rel.split("/"))


def _folder(tool: str) -> Optional[Path]:
    from mace.builder import deps
    probe = deps.COMPONENTS.get(tool)
    if probe is None or probe.kind != "asset":
        return None
    return deps._data_dir() / probe.target


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify(tool: str) -> Tuple[Optional[Dict[str, str]], bool]:
    """(the bundle's file table after every file's sha256 matched, or None; whether to keep the answer):
    a tool that is not set up yet is looked for again on the next request, a refused one is not."""
    folder = _folder(tool)
    if folder is None or not (folder / "manifest.json").is_file():
        return None, False
    try:
        man = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        man = None
    files = man.get("files") if isinstance(man, dict) else None
    if not (isinstance(man, dict) and man.get("schema") == ASSET_SCHEMA and man.get("tool") == tool
            and isinstance(files, dict)):
        log.warning("builder assets: %s: %s is not a %s manifest; the tool is refused", tool,
                    folder / "manifest.json", ASSET_SCHEMA)
        return None, True
    root = folder.resolve()
    table: Dict[str, str] = {}
    for rel, digest in files.items():
        try:
            ok = _safe_rel(rel) and isinstance(digest, str) and root in (root / rel).resolve().parents
            ok = ok and _sha256(root / rel) == digest.lower()
        except OSError:
            ok = False
        if not ok:
            log.warning("builder assets: %s: %s does not match its manifest; the tool is refused", tool, rel)
            return None, True
        table[rel] = digest.lower()
    return table, True


def _bundle(tool: str) -> Optional[Dict[str, str]]:
    """The verified file table, checked on the first request of a server run and cached (BK86)."""
    with _lock:
        if tool in _bundles:
            return _bundles[tool]
        table, keep = _verify(tool)
        if keep:
            _bundles[tool] = table
        return table


def forget(tool: str) -> None:
    """Check ``tool``'s bundle again on its next request (after its setup ran)."""
    with _lock:
        _bundles.pop(tool, None)


def _refuse(tool: str, rel: str) -> None:
    log.warning("builder assets: %s: %s changed after it was checked; the tool is refused", tool, rel)
    with _lock:
        _bundles[tool] = None


def asset(handler, path: str) -> bool:
    """``GET {prefix}builder-assets/<tool>/<cap>/<path>`` (BK86; ``path`` from the session prefix on),
    answered without a session: a wrong or missing cap is 403; a tool that is not a checked asset
    bundle, or a path not in its file table, is 404; the file is served as the table names it (no
    request text reaches the file system) with the asset policy and without a cookie. True: answered."""
    parts = path[len("/" + ASSET_PREFIX):].split("/", 2)
    tool = parts[0]
    cap = parts[1] if len(parts) > 1 else ""
    rel = unquote(parts[2]) if len(parts) > 2 else ""
    if not hmac.compare_digest(cap.encode("utf-8"), CAP.encode("utf-8")):
        handler._send(403, b"missing or wrong asset capability\n", "text/plain; charset=utf-8",
                      {"Cache-Control": "no-store"})
        return True
    table = _bundle(tool) if tool and _folder(tool) is not None else None
    digest = table.get(rel) if table else None
    data = None
    if digest is not None:
        try:
            data = (_folder(tool) / rel).read_bytes()
        except OSError:
            data = None
        if data is None or hashlib.sha256(data).hexdigest() != digest:
            _refuse(tool, rel)
            data = None
    if data is None:
        handler._send(404, b"not found\n", "text/plain; charset=utf-8", {"Cache-Control": "no-store"})
        return True
    ctype = ASSET_TYPES.get(os.path.splitext(rel)[1].lower(), "application/octet-stream")
    handler._send(200, data, ctype, _asset_headers(handler, tool))
    return True


def _asset_headers(handler, tool: str) -> Dict[str, str]:
    """The asset answer's headers: the policy with ``connect-src`` limited to this tool's capability path."""
    host = (handler.headers.get("Host") or "").strip()
    path = f"{handler.state.prefix}{ASSET_PREFIX}{tool}/{CAP}/"
    connect = host + path if _HOST_SOURCE.match(host) else "'self'"
    return {"Content-Security-Policy": ASSET_CSP.format(connect=connect), "Cache-Control": "private, no-cache",
            "Access-Control-Allow-Origin": ASSET_ALLOW_ORIGIN}
