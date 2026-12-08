"""Deck tools: templates, D12/D3 deck previews and writes, preflight.

A preview is the GUI Setup's preview (mace.gui.setup.stage + run_printed):
the real CLI (``mace convert`` / ``opt2d12`` / ``opt2d3``) runs on a scratch
copy with the options file, and its deck comes back byte for byte. A write
runs the same command on the real files with the output folder given;
replacing an existing deck needs confirm (the old one goes to File History).
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .. import resources

D3_CALCS = ["BAND", "DOSS", "TRANSPORT", "CHARGE", "POTENTIAL", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP"]
DECK_TEXT_MAX = 200_000
_CHARGED = {"type": "object", "description": (
    "charged systems (D12 only), the CLI's switches: ion_charges ('auto'), net_charge, site_states, chemod "
    "('auto'|'yes'|'no'), fragment_bond_scale, spinlock, spinlock_cycles, atomspin (the starting spin per CIF "
    "site label or element, {\"Ni1\": 1, \"Ni2\": -1}, 1 alpha, -1 beta, 0; a follow-up: per atom number of the "
    "deck or element, {\"1\": 1, \"2\": -1}, replacing the parent's spins; or 'none' to turn a magnetic CIF's or "
    "the parent's spins off)")}
#: Magnetic order (a new deck from a CIF), mace convert's switches by the names of the Setup form without the prefix
_MAGNETIC = {"type": "object", "description": (
    "magnetic order (a new deck from a CIF only), the CLI's switches: order (nonmagnetic, ferromagnetic, "
    "antiferromagnetic, ferrimagnetic, custom), cell (this, 2x, 4x, supercell), supercell, pick (ids, all or "
    "first:N, as magnetic_orderings lists them), with_fm, with_nm, moments ({\"Ni\": 2}, μB), symprec (Å), "
    "lock_cycles (SCF cycles CRYSTAL holds the starting net spin of an ordering with a net moment when every "
    "moment is given: 10 by default, 0 off); one deck per ordering, each in a folder named by its id; left out: "
    "the deck as without magnetic order")}


#: a new MOLECULE or POLYMER deck's atoms across a cell boundary (mace convert's --rejoin and --rejoin-margin)
_REJOIN = {
    "rejoin": {"type": "string", "enum": ["touching", "nearest", "off"], "description": (
        "a new MOLECULE or POLYMER deck: atoms on the two sides of a cell boundary the deck does not repeat, "
        "touching = joined only when in contact (default), nearest = always joined, off = as the file places them "
        "(--rejoin; default: the options' \"rejoin\", then MACE_REJOIN, then the folder file's [setup] rejoin)")},
    "rejoin_margin": {"type": "number", "minimum": 0, "description": (
        "touching: in contact up to the two covalent radii plus this many Å (--rejoin-margin; default 2.5)")},
}


def _next_props() -> Dict[str, Any]:
    """A CRYSTAL deck after another code's run (F456-207: `mace next --code crystal`, GUI Setup's route): the
    calculation and the hand-off answers, the rows of ``codes._ROWS`` (one vocabulary with setup_code_*)."""
    from .codes import _ROWS
    return {"calc_type": {"type": "string", "description": (
                "after another code's run: the calculation (SP, OPT or FREQ; setup_next_options lists them)")},
            **{k: _ROWS[k] for k in NEXT_ROWS}}


#: the hand-off answers of a deck after another code's run (``codes._ROWS``' keys, ``mace next``'s flags)
NEXT_ROWS = ("dispersion_drop", "frame", "freq_geometry", "md_supercell")
_NEXT = _next_props()
#: arguments a deck after another code's run reads, and one from a CIF or a CRYSTAL run does not
NEXT_ONLY = "{names}: for a deck after another code's run (mace next --code crystal); {name} is not one"
NEXT_TEMPLATE = ("a deck after another code's run takes its settings as an options object (mace convert's options, "
                 "mace next --options-file), not a template")
#: deck_preflight's verdict when static_only checked every deck's structure and CRYSTAL never ran (mace preflight
#: --static-only, exit 0)
STATIC_VERDICT = "structural check only: CRYSTAL was not run"
#: a D3 preview of a run whose wavefunction is not beside its output
NO_WAVEFUNCTION = "No wavefunction file beside the output: no deck was written."
#: the md_supercell answer as this tool takes it (mace next's refusal names its flag)
MD_SUPERCELL_ARG = ' (set md_supercell to "use" to run on it)'


def _arg_words(text: str) -> str:
    """A refusal of ``mace next`` in the words of this tool's arguments: the flag that runs on an MD supercell
    frame becomes the ``md_supercell`` argument."""
    from mace.codes import next as code_next
    flag = code_next.MD_SUPERCELL_FLAG.format(flag=code_next.ASK_FLAGS["md_supercell"])
    return (text or "").replace(flag, MD_SUPERCELL_ARG)


def register(reg) -> None:
    reg.tool("setup_templates", (
        "List the CRYSTAL option templates MACE ships: D12 options for new calculations and follow-ups (OPT, SP, FREQ, "
        "3c composites, slabs, molecules and more) and D3 configurations (BAND, DOSS, TRANSPORT, CHARGE and more). Read "
        "one in full as the resource mace://templates/<d12|d3>/<name>. Pass a template's name to setup_d12_preview or "
        "setup_d3_preview."),
        {"properties": {"kind": {"type": "string", "enum": ["d12", "d3", "all"], "default": "all",
                                 "description": "which templates: D12 options, D3 configurations or both"},
                        "full": {"type": "boolean", "default": False,
                                 "description": "include each template's JSON"}}},
        title="Deck templates", group="setup")(setup_templates)

    d12_props = {"structure": {"type": "string", "description": (
                     "Path of a .cif or a magnetic .mcif (new calculation, `mace convert`; an .mcif's spins become ATOMSPIN), "
                     "a CRYSTAL .out or .d12 (follow-up, `mace opt2d12`), or a finished run of another code (a "
                     "Quantum ESPRESSO .pwo, a LAMMPS log: the cross-code follow-up, `mace next --code crystal`)")},
                 "template": {"type": "string", "description": "a D12 template name (setup_templates)"},
                 "options": {"type": "object", "description": (
                     "a full D12 options object (instead of template); after another code's run, the step's settings "
                     "as mace convert's options (`mace next --options-file`)")},
                 "charged": _CHARGED, "magnetic": _MAGNETIC, **_REJOIN, **_NEXT}
    reg.tool("setup_d12_preview", (
        "Show the CRYSTAL .d12 deck MACE would write for a structure, with a template or an options object, by running "
        "the real command on a scratch copy; nothing is written in the served folder. A follow-up takes the parent "
        "run's settings; after a Quantum ESPRESSO or LAMMPS run it shows what mace next --code crystal writes. For "
        "Quantum ESPRESSO or LAMMPS inputs use setup_code_preview."),
        {"properties": d12_props, "required": ["structure"]},
        title="Preview a D12 deck", group="setup")(setup_d12_preview)
    reg.tool("setup_d12_write", (
        "Write the CRYSTAL .d12 deck or decks for a structure into output_dir (default: the structure's folder) with "
        "the real command, as setup_d12_preview shows them. Check them with deck_preflight before job_submit. It asks "
        "before it overwrites a deck."),
        {"properties": {**d12_props, "output_dir": {"type": "string", "description": (
            "Path of the folder the deck goes to (default: the structure's folder)")}},
         "required": ["structure"]},
        title="Write a D12 deck", group="setup", writes=True, confirm="on_overwrite")(setup_d12_write)

    d3_props = {"output_file": {"type": "string", "description": "Path of the finished CRYSTAL .out (its .f9 beside it)"},
                "calc_type": {"type": "string", "enum": D3_CALCS,
                              "description": "default: the template's calculation type"},
                "template": {"type": "string", "description": "a D3 template name (setup_templates)"},
                "config": {"type": "object", "description": "a full D3 configuration object (instead of template)"},
                "reference": {"type": "string",
                              "description": "Path of SPOLBP's reference structure's SCF output (λ = 0), its .f9 beside it"}}
    reg.tool("setup_d3_preview", (
        "Show the CRYSTAL .d3 properties deck (BAND, DOSS, TRANSPORT, CHARGE, POTENTIAL, ORBITALS, COOP, XFAC, SPOLBP) "
        "MACE would write for a finished run, with a template or a configuration. It runs mace opt2d3 on a scratch copy "
        "and writes nothing in the served folder. The run's output and wavefunction must exist."),
        {"properties": d3_props, "required": ["output_file"]},
        title="Preview a D3 deck", group="setup")(setup_d3_preview)
    reg.tool("setup_d3_write", (
        "Write the CRYSTAL .d3 deck for a finished run into output_dir (default: the run's folder) with mace opt2d3, "
        "which also copies the wavefunction the deck reads. Preview it first with setup_d3_preview. It asks before it "
        "overwrites a deck."),
        {"properties": {**d3_props, "output_dir": {"type": "string", "description": (
            "Path of the folder the deck goes to (default: the run's folder)")}},
         "required": ["output_file"]},
        title="Write a D3 deck", group="setup", writes=True, confirm="on_overwrite")(setup_d3_write)

    reg.tool("deck_preflight", (
        "Check CRYSTAL .d12 decks with CRYSTAL's TESTPDIM before spending a job, as mace preflight does: a serial "
        "CRYSTAL reads a copy of each deck in seconds, and the deck is never changed. static_only checks the structure "
        "only and runs no CRYSTAL. Use it after setup_d12_write and before job_submit."),
        {"properties": {"paths": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 200,
                                  "description": "Paths of the .d12 decks, or of folders of decks"},
                        "static_only": {"type": "boolean", "default": False,
                                        "description": "check each deck's structure only, without running CRYSTAL"},
                        "recursive": {"type": "boolean", "default": False,
                                      "description": "also check the decks in the subfolders of a folder"},
                        "timeout": {"type": "integer", "minimum": 10, "maximum": 1800, "default": 120,
                                    "description": "seconds per deck"}},
         "required": ["paths"]},
        title="Preflight decks", group="setup")(deck_preflight)


# ---------------------------------------------------------------- helpers
def setup_templates(ctx, args):
    kinds = ["d12", "d3"] if (args.get("kind") or "all") == "all" else [args["kind"]]
    out: Dict[str, Any] = {}
    for kind in kinds:
        rows = []
        for p in resources.template_files(kind):
            row = resources.template_summary(p)
            row["uri"] = f"mace://templates/{kind}/{p.stem}"
            if args.get("full"):
                try:
                    row["json"] = json.loads(p.read_text())
                except (OSError, json.JSONDecodeError):
                    pass
            rows.append(row)
        out[kind] = rows
    return out


def _options(kind: str, args: Dict[str, Any], obj_key: str) -> Tuple[str, Dict[str, Any], str]:
    """(file text, parsed, where it came from) of the template or the object given."""
    if args.get("template") and args.get(obj_key) is not None:
        raise ValueError(f"give template or {obj_key}, not both")
    if args.get("template"):
        p = resources.template_path(kind, str(args["template"]))
        text = p.read_text()
        return text, json.loads(text), f"template {p.stem}"
    if args.get(obj_key) is not None:
        data = args[obj_key]
        return json.dumps(data, indent=2) + "\n", data, obj_key
    names = ", ".join(p.stem for p in resources.template_files(kind))
    raise ValueError(f"give a template ({names}) or {obj_key}")


def _conf_of(data: Dict[str, Any]) -> Dict[str, Any]:
    """The configuration block of a D3 options object (the envelope's, or the object itself)."""
    conf = data.get("configuration", data) if isinstance(data, dict) else {}
    return conf if isinstance(conf, dict) else {}


def _calc_of(data: Dict[str, Any]) -> Optional[str]:
    conf = data.get("configuration", data) if isinstance(data, dict) else {}
    calc = conf.get("calculation_type") if isinstance(conf, dict) else None
    calc = calc or (data.get("calculation_type") if isinstance(data, dict) else None)
    return str(calc).upper() if calc else None


def _rel(ctx, p: Path) -> str:
    return p.relative_to(ctx.root).as_posix() if ctx.inside(p) else p.name


def _charge_args(args, mode: str) -> List[str]:
    raw = args.get("charged")
    if not raw:
        return []
    from mace.gui import setup as gsetup
    if mode not in gsetup.CHARGE_MODES:
        raise ValueError("charged-system switches are for D12 decks only")
    return gsetup.flag_args(gsetup.charge_flags(raw), mode)


#: the refusal of ``magnetic`` for a follow-up or a D3 deck
MAGNETIC_CIF_ONLY = "magnetic is for a new deck from a CIF (a follow-up keeps its parent's spins)"


def _magnetic_args(args, mode: str) -> List[str]:
    """``mace convert``'s Magnetic order flags of the ``magnetic`` object (``mace.magnetic.specs``' flags), or
    ``--magnetic-order not-set`` when it is left out, so the question is never asked (MAG-SPEC §4.1, §6.4). The
    meaning of the values is the CLI's to check."""
    raw = args.get("magnetic")
    if mode != "cif2d12":
        if raw:
            raise ValueError(MAGNETIC_CIF_ONLY)
        return []
    if not raw:
        return ["--magnetic-order", "not-set"]
    from mace.magnetic import specs, study
    fields = {f.key[len("magnetic."):]: f for f in specs.FIELDS}
    unknown = sorted(set(raw) - set(fields))
    if unknown:
        raise ValueError("magnetic: %s is not a name of it (%s)" % (", ".join(unknown), ", ".join(fields)))
    if raw.get("order") in (None, ""):
        raise ValueError("magnetic needs order")
    out: List[str] = []
    for name, f in fields.items():
        v = raw.get(name)
        if v is None or v == "" or v is False:
            continue
        if f.type == "bool":
            out.append(f.cli_flag)
        elif name == "moments":
            try:
                moments = study.parse_moments(v) or {}
            except study.Refused as exc:
                raise ValueError(str(exc)) from None
            for k, x in moments.items():
                out += [f.cli_flag, "%s=%g" % (k, x)]
        elif isinstance(v, (list, tuple)):
            out += [f.cli_flag, ",".join(str(x) for row in v for x in (row if isinstance(row, (list, tuple))
                                                                        else [row]))]
        else:
            out += [f.cli_flag, "%g" % v if isinstance(v, float) else str(v)]
    return out


def _pick_needed(ctx, p: Path, args) -> None:
    """Several orderings fit and none is named: the CLI's refusal (T-26) with the list in the answer, before the
    CLI is run (``mace.magnetic.study.pick``'s rule)."""
    raw = args.get("magnetic") or {}
    if raw.get("pick") not in (None, "", []) or raw.get("order") not in ("antiferromagnetic", "ferrimagnetic"):
        return
    from mace.magnetic import texts
    from ..context import ToolError
    from .magnetic import magnetic_orderings
    from mace import codes
    answer = magnetic_orderings(ctx, {"structure": args["structure"], "code": codes.code_or_default(None),
                                      **{k: raw[k] for k in ("order", "cell", "supercell", "moments", "symprec")
                                         if raw.get(k) not in (None, "")}})
    if len(answer["orderings"]) > 1:
        raise ToolError(texts.T26.format(n=len(answer["orderings"])),
                        {"orderings": answer["orderings"]})


def _ordered(extra: List[str]) -> bool:
    """Whether the command's flags set a magnetic order (a study is written)."""
    return "--magnetic-order" in extra and extra[extra.index("--magnetic-order") + 1] != "not-set"


def _study_block(ctx, study_dir: Path) -> Dict[str, Any]:
    """The answer's ``magnetic``: the study, its folder and its orderings with their inputs."""
    from mace.magnetic import study
    data = json.loads((study_dir / study.STUDY_FILE).read_text(encoding="utf-8"))
    return {"study": data.get("study"), "folder": ctx.show(study_dir) if ctx.inside(study_dir) else study_dir.name,
            "orderings": [{"id": o.get("id"), "class": o.get("class"), "symmetry": o.get("symmetry"),
                           "structure": o.get("structure"), "inputs": list(o.get("inputs") or [])}
                          for o in data.get("orderings") or ()]}


def _study_files(folder: Path) -> Dict[Path, Tuple[int, int]]:
    """The study files of ``folder``'s subfolders with their stamps (a run with Magnetic order writes one)."""
    from mace.magnetic import study
    out = {}
    for x in sorted(folder.glob("*/" + study.STUDY_FILE)) if folder.is_dir() else ():
        st = x.stat()
        out[x] = (st.st_mtime_ns, st.st_size)
    return out


def _study_decks(study_dir: Path) -> List[Path]:
    """The decks a study lists, in its order."""
    from mace.magnetic import study
    data = json.loads((study_dir / study.STUDY_FILE).read_text(encoding="utf-8"))
    return [study_dir / i for o in data.get("orderings") or () for i in o.get("inputs") or ()
            if i.lower().endswith(".d12") and (study_dir / i).is_file()]


def _prepare(ctx, args, d3: bool):
    from mace.gui import decks, setup as gsetup
    key = "output_file" if d3 else "structure"
    p = ctx.path(args[key], kind="file")
    if d3:
        if p.suffix.lower() not in gsetup.OUT_SUFFIXES:
            raise ValueError(f"{p.name}: a D3 deck is made from a finished run's .out")
        text, data, source = _options("d3", args, "config")
        calc = (args.get("calc_type") or _calc_of(data) or "").upper()
        if not calc:
            raise ValueError("give calc_type (the configuration does not name one)")
        mode = "opt2d3"
        calc = gsetup.check_calc(mode, calc)
        extra: List[str] = []
        ref = args.get("reference") or (_conf_of(data).get("reference") if calc == "SPOLBP" else None)
        if ref:
            # the CLI runs on a scratch copy: the reference goes to it as an absolute path inside the root
            data = json.loads(json.dumps(data))
            _conf_of(data)["reference"] = str(ctx.path(str(ref), kind="file"))
            text = json.dumps(data, indent=2) + "\n"
    else:
        mode = gsetup.mode_for(str(p), None)
        text, data, source = _options("d12", args, "options")
        problems = decks.validate(mode, data)
        if problems:
            raise ValueError("; ".join(problems))
        calc = _calc_of(data) or gsetup.DEFAULT_CALC[mode]
        if calc not in gsetup.CALC_TYPES[mode]:
            calc = gsetup.DEFAULT_CALC[mode]
        extra = _charge_args(args, mode) + _rejoin_args(args, mode) + _magnetic_args(args, mode)
        if args.get("magnetic"):
            _pick_needed(ctx, p, args)
    return p, mode, calc, text, source, extra


def _rejoin_args(args, mode: str) -> List[str]:
    given = [(k, args[k]) for k in _REJOIN if args.get(k) not in (None, "")]
    if given and mode != "cif2d12":
        raise ValueError("rejoin and rejoin_margin are for a new deck from a CIF (a follow-up keeps its parent's atoms)")
    return [a for k, v in given for a in ("--" + k.replace("_", "-"), "%g" % v if k == "rejoin_margin" else str(v))]


def _preview(ctx, p: Path, mode: str, calc: str, text: str, extra: List[str]) -> Dict[str, Any]:
    from mace.gui import setup as gsetup
    work = Path(tempfile.mkdtemp(prefix="mace_mcp_setup_"))
    try:
        ctx.progress(0.1, "staging")
        st = gsetup.stage(mode, calc, work, p, _rel(ctx, p))
        ctx.check()
        ctx.progress(0.3, f"mace {mode}")
        res = gsetup.run_printed(st, text, ctx=ctx, extra_args=extra)
        magnetic = None
        out = st.tree / st.out_rel
        for study_dir in [x.parent for x in _study_files(out)] if _ordered(extra) else ():
            # Magnetic order: one deck per ordering in the study's folders (the run's tree is new: its one study),
            # the folder named where the write puts it
            magnetic = _study_block(ctx, study_dir)
            would = p.parent / study_dir.name
            magnetic["folder"] = ctx.show(would) if ctx.inside(would) else study_dir.name
            listed = _study_decks(study_dir)
            # run_printed names a study's decks <id>/<deck> (Setup's form); here each is named once, from the folder
            # the write puts the study in
            own = {d.relative_to(study_dir).as_posix() for d in listed}
            res["decks"] = [d for d in res["decks"] if d["name"] not in own]
            res["decks"] += [{"name": d.relative_to(out).as_posix(), "text": d.read_text(errors="replace")}
                             for d in listed]
        if res["code"] != 0 or not res["decks"]:
            if mode == "opt2d3" and "no wavefunction" in res["log"].lower():
                raise ValueError(NO_WAVEFUNCTION)       # opt2d3 stops without the run's .f9 (or .f98)
            raise ValueError("the CLI wrote no deck:\n" + gsetup.refusal(res["log"]))
        return {"decks": res["decks"], "log": res["log"][-4000:], "notes": list(st.notes),
                **({"magnetic": magnetic} if magnetic is not None else {})}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _cut(text: str) -> str:
    return text if len(text) <= DECK_TEXT_MAX else text[:DECK_TEXT_MAX] + "\n... (cut)"


def _preview_tool(ctx, args, d3: bool):
    p, mode, calc, text, source, extra = _prepare(ctx, args, d3)
    pv = _preview(ctx, p, mode, calc, text, extra)
    return {"input": ctx.show(p), "mode": mode, "calc_type": calc, "options_from": source,
            "decks": [{"name": d["name"], "text": _cut(d["text"])} for d in pv["decks"]],
            "notes": pv["notes"], "log": pv["log"], **({"magnetic": pv["magnetic"]} if "magnetic" in pv else {}),
            "next": f"setup_{'d3' if d3 else 'd12'}_write with the same arguments writes it"}


def setup_d12_preview(ctx, args):
    p = _foreign_run(ctx, args)
    if p is not None:
        return _next_tool(ctx, args, p, write=False)
    return _preview_tool(ctx, args, d3=False)


# ---------------------------------------------------------------- a CRYSTAL deck after another code's run (F456-207)
def _foreign_run(ctx, args) -> Optional[Path]:
    """The structure when it is a finished run of another code than CRYSTAL (its deck is ``mace next``'s), else None;
    the hand-off arguments with any other structure are refused."""
    from mace import codes
    from mace.codes import next as code_next
    p = ctx.path(args["structure"], kind="file")
    parent = None
    if p.suffix.lower() not in (".cif", ".mcif", ".d12"):
        parent = code_next._parent_of(p)
    if parent is not None and parent.name != codes.code_or_default(None):
        return p
    given = [k for k in _NEXT if args.get(k) not in (None, "")]
    if given:
        raise ValueError(NEXT_ONLY.format(names=", ".join(given), name=p.name))
    return None


def _next_tool(ctx, args, p: Path, write: bool) -> Dict[str, Any]:
    """GUI Setup's route (``code_setup.next_deck``, ``next_run``, ``next_move``): ``mace next --code crystal`` on
    the run with the calculation, the hand-off answers and the options object as its ``--options-file``, run in a
    private folder; the preview returns the deck, the write moves it (and its ``<job>.handoff/`` folder) into
    output_dir (default: the run's folder), replacing a file only after confirm."""
    from mace.gui import code_setup, history
    from .codes import _Served, _cli
    if args.get("template"):
        raise ValueError(NEXT_TEMPLATE)
    if write and ctx.config.read_only:
        raise ValueError("the server runs with --read-only")
    st = _Served(ctx.root)
    if not ctx.inside(p):
        raise ValueError(f"{p}: the run must be inside the served folder {ctx.root}")
    body = {"path": ctx.show(p), "calc_type": args.get("calc_type") or "",
            "values": {k: args[k] for k in NEXT_ROWS if args.get(k) not in (None, "")}}
    work = Path(tempfile.mkdtemp(prefix="mace_mcp_next_"))
    stage = None
    try:
        opts = None
        if args.get("options") is not None:
            opts = work / "options.json"
            opts.write_text(json.dumps(args["options"], indent=2) + "\n", encoding="utf-8")
        cmd = code_setup.next_deck(st, body, options_path=opts)
        if cmd["refusal"]:
            raise ValueError(_arg_words(cmd["refusal"]))
        child = cmd.pop("child")
        outdir = p.parent
        if write:
            outdir = ctx.path(args["output_dir"], must_exist=False, kind="dir") if args.get("output_dir") else p.parent
            st.check_write(outdir / "x.json")
            if outdir.is_symlink():
                raise PermissionError(f"{ctx.show(outdir)} is a symbolic link; nothing written")
            outdir.mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix=".mace-input-", dir=str(outdir)))
        else:
            stage = work / "stage"
            stage.mkdir()
        r = _cli(code_setup.next_run, ctx, st, cmd, child, stage)
        if r["code"] != 0 or r["deck"] is None:
            raise ValueError(_arg_words(r["refused"]) or ("mace next wrote no deck:\n" + r["log"]))
        deck = r["deck"]
        text = deck.read_text(encoding="utf-8", errors="replace")
        head = {"input": ctx.show(p), "mode": "next", "calc_type": cmd["calc_type"], "command": cmd["command"],
                "notes": list(cmd["banner"]), "log": r["log"][-4000:]}
        if not write:
            return {**head, "decks": [{"name": deck.name, "text": _cut(text)}],
                    "next": "setup_d12_write with the same arguments writes it"}
        clash = [t for _, t in code_setup.next_targets(stage, outdir) if t.exists()]
        for c in clash:
            st.check_write(c)
        if clash:
            ctx.require_confirm("replace " + ", ".join(ctx.show(c) for c in clash),
                                {"existing": [ctx.show(c) for c in clash],
                                 "new_decks": [{"name": deck.name, "text": _cut(text)}]})
        if history.root() is None:
            history.configure(ctx.root)
        written, _ = code_setup.next_move(st, stage, outdir, "Replaced by mace mcp setup_d12_write",
                                          "Written by mace mcp setup_d12_write", "mcp")
        made = outdir / deck.name
        return {**head, "output_dir": ctx.show(outdir), "written": written,
                "decks": [{"path": ctx.show(made), "text": _cut(made.read_text(errors="replace"))}],
                "replaced": [ctx.show(c) for c in clash],
                "next": "deck_preflight on the .d12 deck, then job_submit"}
    finally:
        if stage is not None and write:
            shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)


def setup_d3_preview(ctx, args):
    return _preview_tool(ctx, args, d3=True)


def _stamps(d: Path) -> Dict[str, Tuple[int, int]]:
    """{name: (mtime, size)} of the files in ``d``, and of the parent record of each deck there
    (``<deck stem>.handoff/handoff.json``, by its path from ``d``)."""
    if not d.is_dir():
        return {}
    out = {}
    for x in d.iterdir():
        try:
            if x.is_file():
                st = x.stat()
                out[x.name] = (st.st_mtime_ns, st.st_size)
            elif x.is_dir() and x.name.endswith(".handoff") and (x / "handoff.json").is_file():
                st = (x / "handoff.json").stat()
                out[f"{x.name}/handoff.json"] = (st.st_mtime_ns, st.st_size)
        except OSError:
            pass
    return out


def _recorded_folder(p: Path, outdir: Path) -> bool:
    """Whether a deck written from the CIF ``p`` into ``outdir`` is kept in the folder's record of names, as mace
    convert keeps it: an output folder that is not the CIF's own."""
    from mace.core import names as core_names
    try:
        return outdir.resolve() != p.parent.resolve() and not core_names.is_stage(outdir)
    except OSError:
        return False


def _run_name(ctx, p: Path, outdir: Path, decks: List[str]):
    """mace convert's rule for a deck of a CIF in a folder another input wrote into (``plan_decks``), for this one
    CIF: a deck of this name the folder's record gives to another input is not replaced; the CIF's deck takes a
    run name of its own (``NiO_B``), and a CIF that wrote a deck under such a name before keeps it. Returns (the
    run name or None to keep the CIF's own, the names rows when the rule acted or None, the notes)."""
    from mace.core import names as core_names
    from mace.codes.crystal.d12.CrystalOutToCif import WRITTEN_FROM
    from mace.codes.crystal.d12.NewCifToD12 import cif_stem
    if not decks or not _recorded_folder(p, outdir):
        return None, None, []
    rec = core_names.record.read(outdir)
    stem = cif_stem(str(p))
    if not isinstance(rec, dict) or not rec or not all(d.startswith(stem) for d in decks):
        return None, None, []
    rest = decks[0][len(stem):]
    for k, v in sorted(rec.items()):
        if len(k) > len(rest) and k.lower().endswith(rest.lower()) and core_names._owns(v, p):
            run = k[:-len(rest)]
            return (None if run == stem else run), None, []
    entry = {core_names.fold(k): v for k, v in rec.items()}.get(core_names.fold(decks[0]))
    if entry is None or core_names._owns(entry, p):
        return None, None, []
    taken = [f.name[:-len(rest)] for f in outdir.iterdir()
             if f.is_file() and len(f.name) > len(rest) and f.name.lower().endswith(rest.lower())]
    plan = core_names.plan([str(p)], key=lambda q: stem, owners={stem: entry}, taken=taken)
    run = plan.rows[0].run_name
    source = Path(os.path.normpath(str(outdir / entry["source"])))
    note = WRITTEN_FROM.format(target=ctx.show(outdir / decks[0]), a=ctx.show(source), b=ctx.show(p),
                               new=ctx.show(outdir / (run + rest)))
    return run, core_names.rows(plan), [note]


def _write_tool(ctx, args, d3: bool):
    if ctx.config.read_only:
        raise ValueError("the server runs with --read-only")
    from mace.gui import setup as gsetup
    p, mode, calc, text, source, extra = _prepare(ctx, args, d3)
    outdir = ctx.path(args["output_dir"], must_exist=False, kind="dir") if args.get("output_dir") else p.parent
    pv = _preview(ctx, p, mode, calc, text, extra)
    # a deck of an ordering is in its study's folder, which the CLI itself never overwrites (it refuses the ordering)
    names = [d["name"] for d in pv["decks"] if "/" not in d["name"]]
    run, name_rows, name_notes = (None, None, [])
    if mode == "cif2d12":
        # a deck of this name another CIF wrote here is kept: this CIF's deck is named apart, as mace convert does
        run, name_rows, name_notes = _run_name(ctx, p, outdir, names)
        if run is not None:
            from mace.codes.crystal.d12.NewCifToD12 import cif_stem
            cut = len(cif_stem(str(p)))
            names = [run + n[cut:] for n in names]
            pv["decks"] = [d if "/" in d["name"] else dict(d, name=run + d["name"][cut:]) for d in pv["decks"]]
    clash = [outdir / n for n in names if (outdir / n).exists()]
    if clash:
        from mace.gui import saving
        for c in clash:
            why = saving.protected_reason(c)
            if why:
                raise ValueError(why)
        ctx.require_confirm("replace " + ", ".join(ctx.show(c) for c in clash),
                            {"existing": [ctx.show(c) for c in clash],
                             "new_decks": [{"name": d["name"], "text": _cut(d["text"])} for d in pv["decks"]]})
        from mace.gui import history
        if history.root() is None:
            history.configure(ctx.root)
        history.snapshot(clash, "Replaced by mace mcp " + ("setup_d3_write" if d3 else "setup_d12_write"),
                         route="mcp")
    outdir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="mace_mcp_write_"))
    try:
        opts = work / "options.json"
        opts.write_text(text)
        if mode == "cif2d12":
            cif_dir = work / "cif"
            cif_dir.mkdir()
            shutil.copyfile(p, cif_dir / p.name)
            argv = ["convert", "--batch", "--options_file", str(opts), "--cif_dir", str(cif_dir),
                    "--output_dir", str(outdir)]
            if run is not None:
                argv += ["--name", f"{cif_dir / p.name}={run}"]
        elif mode == "opt2d12":
            argv = ["opt2d12", gsetup.source_flag(str(p)), str(p), "--config-file", str(opts), "--yes",
                    "--output-dir", str(outdir)]
        else:
            argv = ["opt2d3", "-i", str(p), "-t", calc, "--config-file", str(opts), "--output-dir", str(outdir)]
        argv += extra
        before = _stamps(outdir)
        studies = _study_files(outdir) if _ordered(extra) else None
        ctx.progress(0.7, f"mace {argv[0]}")
        r = ctx.run_cli(argv, cwd=p.parent, timeout=600)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    after = _stamps(outdir)
    written = sorted(n for n, s in after.items() if before.get(n) != s)
    decks = [n for n in written if n.lower().endswith((".d12", ".d3"))]
    magnetic = None
    changed = [x for x, s in _study_files(outdir).items() if studies.get(x) != s] if studies is not None else []
    for study_file in changed:
        # Magnetic order: the study the run wrote or added to, its files and decks
        study_dir = study_file.parent
        magnetic = _study_block(ctx, study_dir)
        listed = [study_dir / x for o in magnetic["orderings"] for x in [o["structure"], *o["inputs"]] if x]
        written += [x.relative_to(outdir).as_posix() for x in [study_file, *listed] if x.is_file()]
        decks += [d.relative_to(outdir).as_posix() for d in _study_decks(study_dir)]
    if r["code"] != 0 or not decks:
        raise ValueError("the CLI wrote no deck:\n" + gsetup.refusal(r["stdout"] + r["stderr"]))
    if mode == "cif2d12" and _recorded_folder(p, outdir):
        # the folder's record of names, as mace convert keeps it: these decks were written from this CIF
        from mace.core import names as core_names
        made = [n for n in decks if "/" not in n]
        note = core_names.record.write(outdir, {n: str(p) for n in made}) if made else None
        if note:
            name_notes.append(note)
    from mace.gui import history
    if history.root() is None:
        history.configure(ctx.root)
    for n in written:
        if n not in before:
            try:
                history.record_created(outdir / n, "Written by mace mcp", route="mcp")
            except Exception:
                pass
    shown = [str(a) for a in r["argv"]]
    return {"input": ctx.show(p), "mode": mode, "calc_type": calc, "options_from": source,
            "output_dir": ctx.show(outdir), "written": [ctx.show(outdir / n) for n in written],
            "decks": [{"path": ctx.show(outdir / n), "text": _cut((outdir / n).read_text(errors="replace"))}
                      for n in decks],
            "replaced": [ctx.show(c) for c in clash], "command": " ".join(shown),
            **({"magnetic": magnetic} if magnetic is not None else {}),
            # what the converter did with the setting of the CIF's space group, and how the CIF was read
            "notes": [p["message"] for p in gsetup.problems_from(r["stdout"] + "\n" + r["stderr"])
                      if p["severity"] == "info"] + name_notes,
            **({"names": name_rows} if name_rows else {}),
            "next": "deck_preflight on the .d12 deck(s), then job_submit"}


def setup_d12_write(ctx, args):
    p = _foreign_run(ctx, args)
    if p is not None:
        return _next_tool(ctx, args, p, write=True)
    return _write_tool(ctx, args, d3=False)


def setup_d3_write(ctx, args):
    return _write_tool(ctx, args, d3=True)


def deck_preflight(ctx, args):
    paths = [ctx.path(x) for x in args["paths"]]
    timeout = int(args.get("timeout") or 120)
    argv = ["preflight", *[str(p) for p in paths], "-t", str(timeout)]
    if args.get("static_only"):
        argv.append("--static-only")
    if args.get("recursive"):
        argv.append("-r")
    n = sum(1 for p in paths if p.is_file()) or len(paths) * 10
    r = ctx.run_cli(argv, cwd=ctx.root, timeout=min(4 * 3600, n * (timeout + 30) + 60))
    meaning = {0: "every deck CRYSTAL saw was accepted", 1: "at least one deck was REJECTED by CRYSTAL",
               2: "at least one deck could not be checked (or no decks / no CRYSTAL found)"}
    text = (r["stdout"] + ("\n" + r["stderr"] if r["stderr"].strip() else "")).strip()
    verdict = meaning.get(r["code"], "unexpected exit code")
    if args.get("static_only") and r["code"] == 0:
        verdict = STATIC_VERDICT
    return {"exit_code": r["code"], "verdict": verdict,
            "ok": r["code"] == 0, "report": text[-20000:], "command": " ".join(r["argv"])}
