"""Setup tools for the codes other than CRYSTAL (Quantum ESPRESSO, LAMMPS): a selection's options, an input's
preview and its write.

They take GUI Setup's own path (``mace.gui.code_setup``). The selection and values are resolved by
``code_setup.resolve`` (the CIF read by the CLI's reader, the detected dimensionality as the default, the charge),
refused with the first reason ``setup/code/command`` gives, turned into the ``mace convert --code <code> --batch``
command by ``code_setup.command``, and run as Setup's preview and write run it: the preview in a private
temporary folder (``code_setup._preview``), the write in a private folder inside the output folder whose new files
then move under Setup's rules (``server._move_staged``; a magnetic study, its study file and one folder per ordering,
by ``magnetic_routes.move`` into ``<output_dir>/<structure stem>/``, as Setup's Write input moves it). The menus and fields are ``setup/form``'s answer; the
``values`` schema is ``schema.to_mcp_schema`` of the same option specs, so every option, default and refusal is the
CLI's and the GUI's. A value's name is its option key with ``.`` -> ``_``; a number is in the unit its option lists
(the code's display unit, the one ``mace convert``'s flag takes), converted once by Setup. A finished run as the
structure is passed to Setup as the GUI passes it (its follow-up, where Setup reads runs). CRYSTAL keeps its own deck
tools (``setup_d12_*``, ``setup_d3_*``).
"""
from __future__ import annotations

import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

#: the selection axes the tools take (``PartialSelection``'s names)
AXIS_ARGS = ("code", "calc_type", "method", "dimensionality", "ensemble")
#: the menus ``setup_code_options`` lists (Setup's ``subject.axes``)
MENUS = ("code", "calc_type", "method", "ensemble", "dimensionality")
CRYSTAL_TEXT = "CRYSTAL decks: use setup_d12_preview / setup_d3_preview"
TEXT_MAX = 200_000
#: a file of the output folder that the folder's record of names gives to another structure (T-N8)
WRITTEN_BY_ANOTHER = ("{a} and {b} would both write {file} in {folder}: {b} is not written. Write it into "
                      "another output_dir, or rename one of them.")

_SELECTION = {
    "code": {"type": "string", "description": "the code: qe (Quantum ESPRESSO) or lammps (LAMMPS); CRYSTAL decks "
                                              "are setup_d12_preview's"},
    "calc_type": {"type": "string", "description": "the calculation (SP, OPT, MD, ...; setup_code_options lists the "
                                                   "code's)"},
    "method": {"type": "string", "description": "the functional or force field (default: the one mace convert "
                                                "writes without a method)"},
    "dimensionality": {"type": "integer", "minimum": 0, "maximum": 3,
                       "description": "3 crystal, 2 slab, 1 polymer, 0 molecule (default: detected from the "
                                      "structure)"},
    "ensemble": {"type": "string", "description": "MD: the ensemble (setup_code_options lists the code's)"},
}
_STRUCTURE = {"type": "string", "description": (
    "Path of a CIF or a magnetic CIF (.mcif, its collinear moments as the starting magnetization) in the served folder (a new "
    "calculation), or a finished run of the code (its follow-up, where GUI Setup reads runs)")}
_VALUES = {"type": "object", "description": (
    "option values by name (the option's key with . as _), as values_schema of setup_code_options lists them with "
    "their defaults; a number is in the unit its option lists (the code's own, as mace convert's flag takes it: "
    "Ry, Ry/bohr and bohr for Quantum ESPRESSO, the damping time in fs for LAMMPS); an option left out keeps its "
    "default")}
#: GUI Setup's rows that are not options (``gui.code_setup.REJOIN_ROWS``, the handoff row of a dispersion): the
#: arguments of mace convert's own flags, posted as Setup posts them
_ROWS = {
    "rejoin": {"type": "string", "enum": ["touching", "nearest", "off"], "description": (
        "a CIF with a non-periodic axis: atoms on the two sides of a cell boundary the run does not repeat, touching "
        "= joined only when in contact (default), nearest = always joined, off = as the file places them "
        "(--rejoin; default: MACE_REJOIN, then the folder file's [setup] rejoin)")},
    "rejoin_margin": {"type": "number", "minimum": 0, "description": (
        "touching: in contact up to the two covalent radii plus this many Å (--rejoin-margin; default 2.5)")},
    "dispersion_drop": {"type": "string", "enum": ["drop", "refuse"], "description": (
        "after another code's run: drop a D3 correction this code has no parameters for (default), or refuse "
        "(--handoff-dispersion-drop)")},
    # the other hand-off answers of mace next and GUI Setup's handoff rows (F456-124; one vocabulary:
    # mace.codes.handoff.HANDOFF_ANSWERS, the flags of mace.codes.next.HANDOFF_FLAGS)
    "frame": {"type": "string", "description": (
        "after an MD run: the frame the calculation starts from, representative (default), last, a frame number N "
        "or sample:K (--frame)")},
    "freq_geometry": {"type": "string", "enum": ["reoptimize", "direct"], "description": (
        "a FREQ after another code or an MD run: reoptimize first (default) or run directly on that geometry "
        "(--freq-geometry)")},
    "md_supercell": {"type": "string", "enum": ["use", "stop"], "description": (
        "after a LAMMPS run whose frame is a supercell: run on that frame, or stop (default) (--md-supercell)")},
}


def register(reg) -> None:
    reg.tool("setup_code_options", (
        "List the setup choices of Quantum ESPRESSO or LAMMPS as GUI Setup shows them: the calculation, method, "
        "ensemble and dimensionality menus (a grayed choice with its reason) and every option with its default and "
        "where the default comes from. values_schema is the options object setup_code_preview and setup_code_write "
        "take. With a structure, the menus and defaults are that structure's. It writes nothing."),
        {"properties": {**_SELECTION, "structure": _STRUCTURE, **_ROWS}, "required": ["code"]},
        title="Code setup options", group="setup")(setup_code_options)
    props = {**_SELECTION, "structure": _STRUCTURE, "values": _VALUES, **_ROWS}
    reg.tool("setup_code_preview", (
        "Show the Quantum ESPRESSO or LAMMPS input MACE would write for a structure, as mace convert --code does on a "
        "scratch copy; nothing is written in the served folder. It returns the input text, the command and every "
        "setting with where it came from, and refuses what the CLI and GUI Setup refuse. Read setup_code_options first "
        "for the choices; for CRYSTAL decks use setup_d12_preview."),
        {"properties": props, "required": ["code", "structure", "calc_type"]},
        title="Preview an input", group="setup")(setup_code_preview)
    reg.tool("setup_code_write", (
        "Write the Quantum ESPRESSO or LAMMPS input files for a structure into output_dir (default: the structure's "
        "folder) with mace convert --code, as setup_code_preview shows them. It asks before it overwrites a file, and a "
        "replaced file goes to File History."),
        {"properties": {**props, "output_dir": {"type": "string", "description": "Path of the folder the files go to"}},
         "required": ["code", "structure", "calc_type"]},
        title="Write an input", group="setup", writes=True, confirm="on_overwrite")(setup_code_write)
    reg.tool("setup_next_options", (
        "List what each code can run after a finished run (a CRYSTAL .out, a Quantum ESPRESSO .pwo or a LAMMPS log), as "
        "mace next --list does: one row per code and calculation, the parent's code first, with the route and the "
        "questions a hand-off asks. A grayed row gives its reason, which names what to run first. It writes nothing."),
        {"properties": {"run": {"type": "string", "description": "Path of a finished run in the served folder"}},
         "required": ["run"]},
        title="Next calculations", group="setup")(setup_next_options)


# ---------------------------------------------------------------- the served folder as Setup reads it
class _Served:
    """The served folder as GUI Setup's routes read and write it: ``GuiState``'s own path rules (inside the root,
    no credentials, no hidden folders, no protected files, no links out) over the server's root."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def note_names(self, *names: str) -> None:
        pass

    def resolve(self, rel, must_exist: bool = True) -> Path:
        from mace.gui.server import GuiState
        return GuiState.resolve(self, rel, must_exist)

    def rel(self, path: Path) -> str:
        from mace.gui.server import GuiState
        return GuiState.rel(self, path)

    def rel_new(self, path: Path) -> str:
        from mace.gui.server import GuiState
        return GuiState.rel_new(self, path)

    def check_write(self, target: Path, allow=()) -> None:
        from mace.gui.server import GuiState
        return GuiState.check_write(self, target, allow)


class _Answer:
    """What a Setup route reads of the request handler (its state and headers) and the answer it gives."""

    headers: Dict[str, str] = {}

    def __init__(self, state):
        self.state, self.out = state, None

    def _json(self, obj, status=200, timing=""):
        self.out = (status, obj)

    def _error(self, status, message):
        self.out = (status, {"error": message})


def _mapped(fn, *args):
    """``fn(*args)`` with the registry's and schema's errors as the tool's refusal (Setup's 400 texts)."""
    from mace import codes
    from mace.codes import schema
    try:
        return fn(*args)
    except (schema.LegacySchemaError, codes.UnknownCode) as exc:
        raise ValueError(str(exc).strip("'\"")) from None
    except codes.CodeUnavailable as exc:
        raise ValueError(exc.reason) from None


def _request(ctx, args, structure_required: bool) -> Tuple[_Served, Dict[str, Any], Optional[Path]]:
    """(the served folder, the body Setup's routes take, the structure) of a call; values not yet in the body."""
    from mace import codes
    code = str(args.get("code") or "")
    backend = _mapped(codes.get, code)
    if code == codes.code_or_default(None) or backend.capabilities.schema == "legacy":
        raise ValueError(CRYSTAL_TEXT)
    selection = {k: args[k] for k in AXIS_ARGS if args.get(k) not in (None, "")}
    body: Dict[str, Any] = {"selection": selection, "values": {}}
    p = None
    if args.get("structure") or structure_required:
        p = ctx.path(args.get("structure"), kind="file")
        if not ctx.inside(p):
            raise ValueError(f"{p}: Setup reads a structure inside the served folder {ctx.root}")
        body["path"] = ctx.show(p)
    return _Served(ctx.root), body, p


def _values(st: _Served, body: Dict[str, Any], raw: Any) -> Dict[str, Any]:
    """The client's values by option key, checked against ``to_mcp_schema`` of the selection's specs."""
    if not raw:
        return {}
    from mace.codes import schema
    from mace.gui import code_setup
    from mace.mcp_server import registry
    ans = _mapped(code_setup.resolve, st, dict(body, values={}))
    sch = schema.to_mcp_schema(ans.specs, ans.sel)
    # the names and JSON types here; a missing value, a bound and a choice are refused by validate, in the CLI's words
    loose = {"type": "object", "properties": {n: _types_only(x) for n, x in sch["properties"].items()},
             "additionalProperties": False}
    checked = registry.check(loose, raw, "values")
    by_name = {schema._mcp_name(s): s for s in ans.specs}
    return {by_name[n].key: _typed(by_name[n], v, ans.sel.code) for n, v in checked.items()}


def _unit(code: Optional[str], key: str):
    """The ``DisplayUnit`` a code shows ``key`` in (``labels.display_units``), or None."""
    from mace.codes import labels
    return labels.display_units(code).get(key)


def _typed(spec, value: Any, code: Optional[str]) -> Any:
    """A number of an option with a display unit, typed in that unit (the one ``setup_code_options`` lists and
    ``mace convert``'s flag takes), posted as GUI Setup posts a typed number (``{value, unit}``): Setup converts it
    once (``code_setup._from_unit``) and the flag gets the number as typed. Any other value as it is."""
    from mace.codes import labels
    if spec.type in ("int", "float") and _unit(code, spec.key) is not None and _number(value):
        return {"value": value, "unit": labels.display_unit_text(spec, code)}
    return value


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _shown(code: Optional[str], key: str, value: Any) -> Any:
    """A canonical number in the unit ``key``'s row lists (``labels.to_display``'s table, exact)."""
    du = _unit(code, key)
    if du is None or not _number(value):
        return value
    v = du.to_display(float(value))
    return v if not isinstance(v, float) or math.isfinite(v) else None


def _schema_shown(sch: Dict[str, Any], specs, code: Optional[str]) -> Dict[str, Any]:
    """``to_mcp_schema`` with each number of an option with a display unit in that unit: the default and the bounds
    (an order the conversion reverses, a damping time's, swaps them; an infinite bound is left out), the unit after
    the description as the CLI's help ends."""
    from mace.codes import labels, schema
    for s in specs:
        prop, du = sch["properties"].get(schema._mcp_name(s)), _unit(code, s.key)
        if prop is None or du is None or s.type not in ("int", "float"):
            continue
        if "default" in prop:
            prop["default"] = _shown(code, s.key, prop["default"])
        rising = du.to_display(2.0) >= du.to_display(1.0)
        bounds = {b: _shown(code, s.key, prop.pop(b)) for b in ("minimum", "maximum") if b in prop}
        for b, v in bounds.items():
            if v is not None:
                prop[b if rising else {"minimum": "maximum", "maximum": "minimum"}[b]] = v
        text = prop.get("description")
        prop["description"] = "%s (%s)" % (text, labels.display_unit_text(s, code)) if text else \
            labels.display_unit_text(s, code)
    return sch


_BOUNDS = ("minimum", "maximum", "enum", "minItems", "maxItems", "maxLength", "required")


def _types_only(prop: Dict[str, Any]) -> Dict[str, Any]:
    """A property of ``to_mcp_schema`` without its bounds and choices (nested items and properties too)."""
    out = {k: v for k, v in prop.items() if k not in _BOUNDS}
    if isinstance(out.get("items"), dict):
        out["items"] = _types_only(out["items"])
    if isinstance(out.get("properties"), dict):
        out["properties"] = {k: _types_only(v) for k, v in out["properties"].items()}
    return out


def _form(st: _Served, body: Dict[str, Any]) -> Dict[str, Any]:
    """Setup's ``setup/form`` answer for the body (the menus, fields and defaults the GUI draws)."""
    from mace.gui import server
    h = _Answer(st)
    server._setup_form_route(h, body)
    status, form = h.out
    if status != 200:
        raise ValueError(form.get("error") or f"setup/form answered {status}")
    return form


def _fields(form: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Setup's fields as the tools name them: each option's name (``schema._mcp_name``), value and default (in the
    row's units), the default's origin, its offered choices and the grayed ones with their reason."""
    values, code = form.get("values") or {}, (form.get("subject") or {}).get("code")
    out = []
    for f in form.get("fields") or ():
        d = f.get("default") or {}
        row = {"name": f["key"].replace(".", "_"), "key": f["key"], "label": f.get("label"), "type": f.get("type"),
               "section": f.get("section"), "advanced": f.get("advanced"), "units": f.get("units") or None,
               "value": _shown(code, f["key"], values.get(f["key"])), "default": _shown(code, f["key"], d.get("value")),
               "origin": d.get("origin"),
               "note": d.get("note") or None, "flag": f.get("cli_flag"), "help": f.get("help") or None}
        if f.get("grayed"):
            # a setting the code does not take (Magnetic order without spin): grayed with its reason, never set
            row["offered"], row["reason"] = False, f["grayed"]
        if f.get("choices") is not None:
            row["choices"] = [c["value"] for c in f["choices"] if c.get("offered")]
            grayed = {str(c["value"]): c.get("reason") or "" for c in f["choices"] if not c.get("offered")}
            if grayed:
                row["grayed"] = grayed
        out.append(row)
    return out


def _settings(form: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every value the input is written with (in its option's units) and where it comes from (user, parent, policy,
    manual, ...)."""
    values, code = form.get("values") or {}, (form.get("subject") or {}).get("code")
    return [{"key": f["key"], "value": _rounded(_shown(code, f["key"], values[f["key"]])),
             "origin": (f.get("default") or {}).get("origin")}
            for f in form.get("fields") or () if values.get(f["key"]) is not None]


def _rounded(value: Any) -> Any:
    """A float at 10 significant digits (a unit conversion's last digits are noise); any other value as it is."""
    return float("%.10g" % value) if isinstance(value, float) and math.isfinite(value) else value


#: a refused choice that a later MACE release brings (round 227's texts: "arrives in MACE 1.2.1", "arrives in the
#: MACE 1.2.0 full release"; ``mace.core.refusal.NOT_YET``)
LATER = re.compile(r"\barrives? in (?:the )?MACE \d+(?:\.\d+)*(?: full release)?\b")


def _menus(axes: Dict[str, Any]) -> Dict[str, Any]:
    """Setup's menus for the tool: a refused choice whose reason says a later release is ``"status": "later"`` and
    ``"later": true``; a code is named in full (``codes.entry(code).display_name``). The reasons stay Setup's."""
    from mace import codes
    out = {}
    for axis in MENUS:
        rows = []
        for c in axes.get(axis) or []:
            c = dict(c)
            if not c.get("offered") and LATER.search(c.get("reason") or ""):
                c["status"], c["later"] = "later", True
            if axis == "code":
                try:
                    c["label"] = codes.entry(str(c["value"])).display_name
                except KeyError:          # a code the registry does not list keeps Setup's label
                    pass
            rows.append(c)
        out[axis] = rows
    return out


def _checked(st: _Served, body: Dict[str, Any]):
    """Setup's ``setup/code/command`` check: the Answer, or ValueError with the first refusal (or Setup's note)."""
    from mace.gui import code_setup
    ans = _mapped(code_setup._checked, st, body)
    if isinstance(ans, str):
        raise ValueError(ans)
    return ans


def _cli(fn, *args):
    from mace.gui import clirun
    from ..context import Canceled, ToolError
    try:
        return fn(*args)
    except clirun.CliCanceled:
        raise Canceled() from None
    except clirun.CliTimeout as exc:
        raise ToolError(str(exc)) from None


def _cut(text: Optional[str]) -> Optional[str]:
    if text is None or len(text) <= TEXT_MAX:
        return text
    return text[:TEXT_MAX] + "\n... (cut)"


def _not_set(ans, cmd: Dict[str, Any]) -> Dict[str, Any]:
    """The command with ``--magnetic-order not-set`` when the code takes a magnetic order and none is given, so the
    question is never asked (MAG-SPEC §4.1, §6.4): the input is the one written without it."""
    takes = any(s.key == "magnetic.order" and not s.grayed_reason for s in ans.specs)
    if takes and "--magnetic-order" not in cmd["argv"]:
        return dict(cmd, argv=[*cmd["argv"], "--magnetic-order", "not-set"],
                    command=cmd["command"] + " --magnetic-order not-set")
    return cmd


def _head(ctx, ans, cmd: Dict[str, Any]) -> Dict[str, Any]:
    from mace.gui import code_setup
    sel = ans.sel
    return {"code": sel.code, "calc_type": sel.calc_type, "method": sel.method or code_setup.default_method(sel),
            "dimensionality": sel.dimensionality, "structure": ctx.show(ans.cif), "command": cmd["command"]}


# ---------------------------------------------------------------- the tools
def _rows(args) -> Dict[str, Any]:
    """The arguments of ``_ROWS`` that are given, as Setup posts its rows."""
    return {k: args[k] for k in _ROWS if args.get(k) not in (None, "")}


def setup_code_options(ctx, args):
    st, body, p = _request(ctx, args, structure_required=False)
    body["values"] = _rows(args)
    from mace.codes import schema
    from mace.gui import code_setup
    form = _form(st, body)
    ans = _mapped(code_setup.resolve, st, body)
    axes = form.get("subject", {}).get("axes") or {}
    out = {"selection": form.get("selection"), "axes": _menus(axes),
           "default_method": form.get("subject", {}).get("default_method"),
           "refusals": [r.get("reason") for r in form.get("refusals") or ()],
           "fields": _fields(form),
           "values_schema": _schema_shown(schema.to_mcp_schema(ans.specs, ans.sel), ans.specs, ans.sel.code)
           if ans.sel.calc_type else None}
    if p is not None:
        out["structure"] = ctx.show(p)
        subj = form.get("subject", {})
        out["note"] = " ".join(n for n in (subj.get("note"), subj.get("code_note")) if n) or None
        out["detected_dimensionality"] = form.get("subject", {}).get("detected_dimensionality")
    return out


def _record_notes(log: str) -> List[str]:
    """The written run record's notes as ``mace convert --code`` prints them after its "Wrote" lines
    (``cli.NOTE_LINE``), in order."""
    from mace.codes.cli import NOTE_LINE
    head = NOTE_LINE.format(text="")
    return [line[len(head):] for line in log.splitlines() if line.startswith(head)]


def setup_code_preview(ctx, args):
    st, body, p = _request(ctx, args, structure_required=True)
    body["values"] = {**_values(st, body, args.get("values")), **_rows(args)}
    from mace.gui import code_setup
    ans = _checked(st, body)
    cmd = _not_set(ans, _mapped(code_setup.command, st, ans))
    argv = list(cmd["argv"])
    argv[argv.index("--batch") + 1] = str(ans.cif)
    ctx.progress(0.1, cmd["command"])
    res = _cli(code_setup._preview, ctx, st, cmd, argv)
    if res["code"] != 0 or res.get("preview") is None:
        raise ValueError(res.get("refused") or ("mace convert wrote no input:\n" + res.get("log", "")))
    form = _form(st, body)
    return {**_head(ctx, ans, cmd), "input": res.get("preview_name"), "text": _cut(res["preview"]),
            "settings": _settings(form), "notes": ([ans.note] if ans.note else []) + _record_notes(res.get("log", "")),
            "log": res.get("log", ""),
            "next": "setup_code_write with the same arguments writes it"}


def setup_code_write(ctx, args):
    if ctx.config.read_only:
        raise ValueError("the server runs with --read-only")
    st, body, p = _request(ctx, args, structure_required=True)
    body["values"] = {**_values(st, body, args.get("values")), **_rows(args)}
    from mace.gui import clirun, code_setup, history, server
    ans = _checked(st, body)
    cmd = _not_set(ans, _mapped(code_setup.command, st, ans))
    argv = list(cmd["argv"])
    argv[argv.index("--batch") + 1] = str(ans.cif)
    outdir = ctx.path(args["output_dir"], must_exist=False, kind="dir") if args.get("output_dir") else ans.cif.parent
    st.check_write(outdir / "x.json")
    if outdir.is_symlink():
        raise PermissionError(f"{ctx.show(outdir)} is a symbolic link; nothing written")
    outdir.mkdir(parents=True, exist_ok=True)
    from mace.core import names as core_names
    from mace.gui import magnetic_routes
    from .setup import _recorded_folder, _study_block
    recorded = _recorded_folder(ans.cif, outdir)
    stage = Path(tempfile.mkdtemp(prefix=".mace-input-", dir=str(outdir)))
    into = outdir / ans.cif.stem                  # a magnetic study: <output_dir>/<structure stem>/ (MAG-SPEC §5.2)
    if magnetic_routes.ordered(argv):
        from mace.magnetic import study
        if (into / study.STUDY_FILE).is_file():
            # an ordering written before is written again in the stage; replacing it in the folder is asked below
            # (the clash list and confirm), as for any other file
            argv.append("--overwrite")
        magnetic_routes.seed(into, stage, ans.cif.stem)
    clash: List[Path] = []
    stem = None
    try:
        ctx.progress(0.2, cmd["command"])
        r = _cli(clirun.run, clirun.mace_argv("--no-banner", *argv), stage, ctx, 600)
        if r.returncode != 0:
            said = (r.stderr.strip() or r.stdout.strip()) or "mace convert wrote no input"
            # the stage is this tool's own folder: a path in it is said as the folder it is written into
            for form in sorted({str(stage.resolve()), str(stage)}, key=len, reverse=True):
                said = said.replace(form, ctx.show(outdir))
            raise ValueError(said)
        stem = magnetic_routes.study_of(stage)
        made = _staged_files(stage, outdir, into, stem)
        inp = next((s for s, _ in made if code_setup.claimed_input(s) is not None), None)
        clash = [target for _, target in made if target.exists()]
        for c in clash:
            st.check_write(c)
        if clash and recorded:
            # a file the folder's record gives to another structure is never replaced
            rec = core_names.record.read(outdir)
            for c in sorted(clash, key=lambda c: (inp is None or c.name != inp.name, c.name)):     # the input first
                key = c.relative_to(outdir).as_posix()
                entry = rec.get(key) if isinstance(rec, dict) else None
                if entry is not None and not core_names._owns(entry, ans.cif):
                    source = Path(os.path.normpath(str(outdir / entry["source"])))
                    raise ValueError(WRITTEN_BY_ANOTHER.format(a=ctx.show(source), b=ctx.show(ans.cif),
                                                               file=key, folder=ctx.show(outdir)))
        if clash:
            ctx.require_confirm("replace " + ", ".join(ctx.show(c) for c in clash),
                                {"existing": [ctx.show(c) for c in clash],
                                 "input": inp.name if inp is not None else None,
                                 "text": _cut(inp.read_text(encoding="utf-8", errors="replace")) if inp else None})
        if history.root() is None:
            history.configure(ctx.root)
        written, backups = magnetic_routes.move(st, stage, outdir, stem, server._move_staged, study_dir=into,
                                                overwrite=True, replaced="Replaced by mace mcp setup_code_write",
                                                created="Written by mace mcp setup_code_write", route="mcp")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    if not written:
        raise ValueError("mace convert wrote no input:\n" + ((r.stdout or "") + (r.stderr or "")).strip()[-4000:])
    top = [w for w in written if (ctx.root / w).parent == outdir]
    # the folder's record of names, as mace convert keeps it in an output folder: these files are this CIF's
    note = core_names.record.write(outdir, {Path(w).name: ans.cif for w in top}) if recorded and top else None
    inp_rel = next((w for w in written if code_setup.claimed_input(ctx.root / w) is not None), None)
    from mace.magnetic import study
    magnetic = _study_block(ctx, into) if stem is not None and (into / study.STUDY_FILE).is_file() else None
    return {**_head(ctx, ans, cmd), "output_dir": ctx.show(outdir), "written": written, "input": inp_rel,
            "text": _cut((ctx.root / inp_rel).read_text(encoding="utf-8", errors="replace")) if inp_rel else None,
            "replaced": [ctx.show(c) for c in clash], "backups": backups,
            **({"magnetic": magnetic} if magnetic is not None else {}),
            **({"notes": [note]} if note else {}),
            "next": "job_submit with the input (or its folder)"}


def _staged_files(stage: Path, outdir: Path, into: Path, stem: Optional[str]) -> List[Tuple[Path, Path]]:
    """(staged file, its place) of every file ``magnetic_routes.move`` moves: the study's own files and each
    ordering's folder into ``into``, the stage's top files into ``outdir``; never through a link."""
    pairs = []
    top = stage / stem if stem else None
    if top is not None and top.is_dir() and not top.is_symlink():
        for sub in sorted(x for x in top.iterdir() if x.is_dir() and not x.is_symlink()):
            pairs += [(x, into / sub.name / x.name) for x in sorted(sub.iterdir()) if x.is_file() and not x.is_symlink()]
        pairs += [(x, into / x.name) for x in sorted(top.iterdir()) if x.is_file() and not x.is_symlink()]
    pairs += [(x, outdir / x.name) for x in sorted(stage.iterdir()) if x.is_file() and not x.is_symlink()]
    return pairs


def setup_next_options(ctx, args):
    """List what each code can run after a finished run (a CRYSTAL .out, a Quantum ESPRESSO .pwo or a LAMMPS log), as
    mace next --list does: one row per code and calculation, the parent's code first, with the route and the questions a
    hand-off asks. A grayed row gives its reason, which names what to run first. It writes nothing.
    """
    p = ctx.path(args.get("run"), kind="file")
    if not ctx.inside(p):
        raise ValueError(f"{p}: the run must be inside the served folder {ctx.root}")
    from mace.codes import next as code_next
    rows = code_next.offers(p)                    # ValueError: not a finished run of a registered code
    return {"run": p.name, "code": rows[0]["code"], "rows": rows, "path": ctx.show(p),
            "next": "setup_code_write with code and calc_type writes a Quantum ESPRESSO or LAMMPS row's input; a "
                    "CRYSTAL row is setup_d12_write's or setup_d3_write's after a CRYSTAL run, `mace next --code "
                    "crystal` after another code's"}
