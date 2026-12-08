"""Calculation Setup for a code other than the default (QE.md Q18, QE_PARITY.md §3.3-§3.5, LAMMPS.md "GUI
Setup"): the structure context of ``setup/form``, the layout the form is drawn by, and the launch.

``setup/code/command`` (POST ``{selection, values, path}``) answers the ``mace convert --code <code> --batch``
command for the form's values, built from the code's generated flags (one flag per value that differs from its
resolved default) and refused with ``validate``'s reasons when the form is refused. ``setup/code/write`` runs that
command as a task in a private folder inside the output folder and moves the new files under the same rules as
"Write decks now" (``server._move_staged``). The CIF is read by the CLI's own origin-resolving reader
(``mace.codes.cli._read_cif``), so the form's structure context and the written input agree. A finished run of a
registered code other than the default (its output, or its input when the output is beside it) is a follow-up
document: its final structure and the values ``mace convert --code <code> <run>`` writes from it (``_follow``, the
CLI's own follow-up route) are the form's structure and defaults (origin ``parent``), and the command is
``mace convert --code <code> --batch <run>``. Nothing here names a code: labels, layouts and flags come from the
registry."""
from __future__ import annotations

import os
import shlex
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

#: Setup's own text for a document that is not a CIF on disk (CRYSTAL's Save, server._setup_save_route)
NO_CIF = "Save the structure as a CIF first: the command reads a file in the folder"
#: an input of another code whose run has not written its output beside it (a follow-up reads the output)
NO_RUN = "{name} has no finished run beside it: a follow-up reads the run's output ({output})"
#: a posted dimensionality that is not one of the four (FC4 #9b: never Python's own int() text)
BAD_DIMENSIONALITY = "dimensionality is 3, 2, 1 or 0 (the periodic directions), not {value!r}"
#: the labels of LK37's supercell answers as the form lists them (the CLI asks them by these values)
ASK_LABELS = {"rule": "The rule for this structure", "parent": "Keep your supercell"}
#: the rows of a cross-code follow-up's handoff answers (``mace next``'s ``--frame``, ``--freq-geometry``,
#: ``--md-supercell``, ``--handoff-dispersion-drop``), by answer key: the frame of an MD parent first, then the
#: verdict's questions, then the dispersion the next code has no parameters for; the one table of these labels, which
#: the status lines (``mace workflow --status``, the Workflows view) print too
from mace.codes.handoff import ANSWER_LABELS as HANDOFF_ROWS  # noqa: E402
#: the rows of the rejoin setting of a CIF with a non-periodic axis (``mace convert``'s ``--rejoin`` and
#: ``--rejoin-margin``; labels ``cli.REJOIN_LABELS``), posted back by these keys and taken out by ``resolve``
REJOIN_ROWS = ("rejoin", "rejoin_margin")
#: how a rejoin row's default line names where the default comes from (``cli.rejoin_origins``' origins)
REJOIN_ORIGIN = {"default": "MACE", "your settings": "from your settings (Settings › Calculation defaults)"}
#: the frame rule a cross-code follow-up of an MD run takes when none is given (``--frame``'s default)
FRAME_DEFAULT = "representative"
#: the cross-code flag of a cell's net charge (CRYSTAL's convert and the generated charge specs share it)
NET_CHARGE_FLAG = "--net-charge"
#: the label of a section's Expert fold (the TUI's gate "<label> <Section> expert settings? [y/N]", schema.ask)
FOLD = "{section} expert settings"
#: the one fold of a layout without sections (the TUI's plain walk: its Expert gate)
PLAIN_FOLD = "Expert settings"


class Answer:
    """One posted form, resolved: the selection, the specs, the canonical values, the refusals, the context."""

    #: the rejoin rows of a CIF with a non-periodic axis (``_rejoin``), None otherwise
    rejoin: Optional[Dict[str, Any]] = None

    #: (key, value) of the Settings › Calculation defaults method the form took (``"method"`` for a model code's
    #: axis, else QE's functional key), None when the page sent none, a method is given, or the source is a run
    setting: Optional[Tuple[str, str]] = None

    #: the reasons of the grayed specs the page posted a value for (``resolve``): each is also a refusal
    grayed: Tuple[str, ...] = ()

    def __init__(self, sel, specs, canonical, refused, ctx, cif, note, detected, atoms, follow=None, typed=None):
        self.sel, self.specs, self.canonical, self.refused = sel, specs, canonical, refused
        self.ctx, self.cif, self.note, self.detected, self.atoms = ctx, cif, note, detected, atoms
        #: a finished run's follow-up (``_follow``), None for a CIF; ``typed``: key -> the number as typed in its
        #: display unit (FC3 #17: the flag takes that number)
        self.follow, self.typed = follow, dict(typed or {})

    @property
    def parent_values(self) -> Optional[Dict[str, Any]]:
        """The values the follow-up writes from its parent (origin ``parent``), None for a CIF."""
        return None if self.follow is None or self.follow.refusal else dict(self.follow.values)

    @property
    def mapped(self) -> Any:
        """Another code's run: the hand-off's verdict the defaults resolve with (origin ``parent-mapped``), as
        ``mace convert`` resolves them (``next.mapped``; F456-124); None for a CIF or the same code's run."""
        if self.follow is None or self.follow.refusal:
            return None
        from types import SimpleNamespace
        from mace.codes import next as code_next
        return code_next.mapped(SimpleNamespace(handoff={"verdict": self.follow.verdict}))

    @property
    def model(self) -> Optional[str]:
        """The model row's default (a code whose method is its model): the parent's model, else the Settings model
        of a source without a parent, else None."""
        if self.follow is None:
            return self.setting[1] if self.setting is not None and self.setting[0] == "method" else None
        return self.follow.model

    @property
    def ask(self):
        """LK37's supercell question of the follow-up (``core.handoff.Ask``), else None."""
        return None if self.follow is None else self.follow.ask


class Follow(NamedTuple):
    """A finished run as a follow-up's source (``mace convert --code <code> <run>``)."""
    structure: Any                       # the run's final Structure (None with a refusal)
    material: str
    parent_options: Mapping[str, Any]    # the run record's ``run.options``
    values: Dict[str, Any]               # the child's parent values (each applied with origin "parent")
    model: Optional[str]                 # the parent's model as the model axis's default, None for the CLI's own
    ask: Any                             # the backend's pending question (LAMMPS's LK37 supercell ask), else None
    answer: Optional[str]                # the ask's answer the values were made with (None: its default)
    refusal: Optional[str]               # why the run cannot be a source (the CLI's text), else None
    # another code's run (the cross-code follow-up ``mace next`` writes):
    answers: Mapping[str, str] = {}      # the handoff answers posted (frame, freq_geometry, md_supercell)
    asks: Tuple[Any, ...] = ()           # the verdict's questions, answered or not (``core.handoff.Ask``)
    frame: Optional[str] = None          # the frame rule of an MD parent's structure; None: not a trajectory
    banner: Tuple[str, ...] = ()         # decision 43's lines (the substitutions, the notes, what is not carried)
    drops: bool = False                  # the verdict drops a dispersion the code has no parameters for
    verdict: Any = None                  # the hand-off's verdict (``core.handoff``), None for the same code's run
    # an input without its run (MAG-SPEC §4.9 (b), ``cli.InputSource``): a new calculation of its structure, no parent
    input: bool = False
    notes: Tuple[str, ...] = ()          # its Note lines as ``mace convert`` prints them (without "Note: ")
    unread: Tuple[str, ...] = ()         # what a hand-written or hand-edited input sets and MACE does not read


def _follow(run_path: Path, code: str, selection=None, answer: Optional[str] = None,
            answers: Optional[Mapping[str, str]] = None, settings: Optional[Mapping[str, Any]] = None,
            cross_only: bool = False) -> Follow:
    """The follow-up of ``run_path`` for ``code`` as ``mace convert --code <code> <run_path>`` makes it: the CLI's
    follow-up values builder (``cli.follow_up_values``: its refusal, the parent's final structure, the values its
    write resolves with, LK37's ask answered with ``answer`` or its default as ``--batch`` does). For a code whose
    method is its model (LAMMPS's force field), the parent's model is the model row's default. Another code's run:
    the verdict with the handoff ``answers`` (``mace next``'s flags) and the step's ``settings`` (``mace next``'s
    ``_symmetry_options``), its questions, frame rule and banner; ``cross_only``: only those (the default code's deck
    after another code's run, which ``mace next`` writes)."""
    from mace.codes import cli
    answers = {k: v for k, v in (answers or {}).items() if v not in (None, "")}
    inputs = _input_code(Path(run_path)) is not None       # an input without its run: mace convert's own source
    found = cli.follow_up_values(Path(run_path), code, selection, answers=answers, options=settings, inputs=inputs)
    if found.refusal:
        return Follow(None, "", {}, {}, None, None, None, found.refusal, answers)          # (refuse: no drop)
    options = dict(found.parent_options or {})
    verdict = (found.handoff or {}).get("verdict")
    frame = None
    if found.handoff is not None and verdict is not None and verdict.frame is not None:
        frame = verdict.frame.rule.text()
    drops = verdict is not None and any(s.part == "dispersion" and s.step == "dropped"
                                        for s in verdict.substitutions)
    cross = dict(answers=answers, asks=tuple(verdict.asks) if verdict is not None else (), frame=frame,
                 banner=tuple(found.banner), drops=drops, verdict=verdict)
    if isinstance(found, cli.InputSource):
        cross.update(input=True, notes=tuple(found.notes), unread=tuple(found.unread))
    if selection is None or cross_only:
        return Follow(found.structure, found.material, options, {}, None, None, None, None, **cross)
    ask = found.ask
    answer = answer if ask is not None and answer in ask.choices else None
    if answer is not None:
        found = cli.follow_up_values(Path(run_path), code, selection, answer=answer, answers=answers, inputs=inputs)
    from mace import codes
    backend = codes.get(code)
    model = cli.parent_model_of(found, backend, cli._method_class(backend))     # the CLI's own filter
    return Follow(found.structure, found.material, options, dict(found.values or {}), model, ask, answer, None,
                  **cross)


def _follow_values(run_path: Path, code: str, selection, answer: Optional[str] = None):
    """The seam to the CLI's follow-up values: ``(parent_options, parent_values, refusal)`` (``_follow``)."""
    f = _follow(run_path, code, selection, answer)
    return f.parent_options, f.values, f.refusal


def _run_of(st, p: Path) -> Optional[Path]:
    """The finished run a document is (another code's output), or whose input or final structure it is
    (``properties_routes._other_code_run``: the output beside an input the same code claims); None otherwise."""
    from .properties_routes import _code_of, _other_code_run
    if _code_of(p) is not None:
        return p
    return _other_code_run(p, getattr(st, "root", None))


def _input_code(path: Path) -> Optional[str]:
    """The registered code whose input ``path`` is when no code claims it as its output (an input without its run,
    a source of its own: ``_cif``), else None. Such a source's code is the one that claims the input, not
    ``codes.for_output``'s (which falls back to the default code for an input)."""
    from mace import codes
    try:
        with open(path, "rb") as fh:
            head = fh.read(codes.HEAD_BYTES)
    except OSError:
        return None
    if codes.for_output(path).claims_output(path, head):
        return None
    b = claimed_input(path)
    return None if b is None else b.name


def _cif(st, body: Dict[str, Any]) -> Tuple[Optional[Path], str]:
    """The document inside the root: its CIF, or the finished run of a registered code it is (a follow-up); else
    (None, the note). A path outside the root raises (403)."""
    rel = body.get("path")
    if not rel or st is None:
        return None, NO_CIF
    p = st.resolve(str(rel), must_exist=False)
    if not p.is_file():
        return None, NO_CIF
    if p.suffix.lower() in (".cif", ".mcif"):
        return p, ""
    run = _run_of(st, p)
    if run is not None:
        return run, ""
    from mace.codes import next as code_next
    if code_next._parent_of(p) is not None:     # the default code's finished run: another code's source (mace next)
        return p, ""
    b = claimed_input(p)
    if b is not None:
        # an input without its run is the source of a new calculation of its structure as mace convert reads it
        # (MAG-SPEC §4.9 (b)); one it cannot read keeps mace convert's refusal
        from mace.codes import cli
        found = cli._input_source(p, b.name, b)
        if found is not None:
            return (p, "") if found.refusal is None else (None, found.refusal)
        return None, NO_RUN.format(name=p.name, output=Path(b.output_for(p)).name)
    return None, NO_CIF


def _is_run(path: Optional[Path]) -> bool:
    return path is not None and path.suffix.lower() not in (".cif", ".mcif")


def _structure_of(cif: Path):
    """(atoms, detected periodic flags) through the CLI's reader; (None, None, why) when it cannot be read. A
    finished run gives its final ``Structure`` and its periodic flags (the CLI reads no vacuum of a run)."""
    from mace.codes import cli
    if _is_run(cif):
        from mace import codes
        f = _follow(cif, _input_code(cif) or codes.for_output(cif).name)
        if f.refusal:
            return None, None, f.refusal
        return f.structure, tuple(bool(x) for x in f.structure.pbc), ""
    try:
        atoms = cli._read_cif(cif)
    except ImportError as exc:                       # ASE is optional: no structure context without it
        return None, None, str(exc)
    except (ValueError, OSError, cli._Refused) as exc:
        return None, None, str(exc)
    return atoms, cli.detected_pbc(atoms), ""


def _charge_key(specs) -> Optional[str]:
    from mace.codes import schema
    return next((s.key for s in specs if schema._flag(s) == NET_CHARGE_FLAG), None)


def resolve(st, body: Dict[str, Any]) -> Answer:
    """The posted selection and values with the document's structure (``OfferContext(structure, charge)``, with the
    installed versions and build features of ``versions.offer_context``: a finished run's banner, the pinned and the
    stored versions, as on the CLI). Raises the registry's and schema's errors."""
    from mace.codes import cli, schema
    from mace.core.selection import AXES, OfferContext, PartialSelection
    raw = body.get("selection") or {}
    values = body.get("values") or {}
    if not isinstance(raw, dict) or not isinstance(values, dict):
        raise ValueError("selection and values: two objects")
    axes: Dict[str, Any] = {}
    extra: Dict[str, Any] = {}
    for k, v in raw.items():
        k = k[5:] if isinstance(k, str) and k.startswith("axis:") else k
        (axes if k in AXES else extra)[k] = v
    cif, note = _cif(st, body)
    atoms = detected = follow = None
    # a cross-code follow-up's handoff answers (form rows, never specs): taken out before the values are checked
    values = dict(values)
    handoff = {k: str(values.pop(k)) for k in HANDOFF_ROWS if k in values and values[k] not in (None, "")}
    # the rejoin rows of a CIF (form rows, never specs), the same way
    rejoin = {k: values.pop(k) for k in REJOIN_ROWS if k in values}
    if _is_run(cif):
        # a finished run: the CLI's follow-up source (its refusal is the form's note, and nothing launches)
        from mace import codes
        if not axes.get("code"):
            axes["code"] = _input_code(cif) or codes.for_output(cif).name
        follow = _follow(cif, axes["code"], answers=handoff)
        if follow.refusal:
            note = follow.refusal
        else:
            atoms, detected = follow.structure, tuple(bool(x) for x in follow.structure.pbc)
    elif cif is not None:
        atoms, detected, why = _structure_of(cif)
        note = why
    if axes.get("dimensionality") in (None, "") and detected is not None:
        axes["dimensionality"] = sum(detected)        # round 27 item 5: the detected value is the default
    elif axes.get("dimensionality") not in (None, ""):
        axes["dimensionality"] = _dimensionality(axes["dimensionality"])
    sel = PartialSelection(extra=extra, **axes)
    # Settings › Calculation defaults' method: a model code's is the model row's default (Answer.model), QE's
    # functional the form's value; the pane's own selection is left as posted
    setting = _setting(sel, body, values) if follow is None else None
    if setting is not None and setting[0] != "method":
        values = {**values, setting[0]: setting[1]}
    if sel.method and sel.extra.get("method_class") is None:
        from mace.methods import method_class
        sel = sel.with_("method_class", method_class(sel.method))
    elif not sel.method and sel.extra.get("method_class") is None:
        # no method posted (UX-4b §1.1): the form is the one of the method mace convert writes without a method flag,
        # so its class gates the fields as the CLI's run does; the method axis itself stays unset (no flag)
        try:
            dm = default_method(sel)
        except Exception:  # boundary: an unknown or unloadable code; specs_for below raises with the reason
            dm = None
        if dm:
            from mace.methods import method_class
            sel = sel.with_("method_class", method_class(dm))
    ctx = None
    if atoms is not None and sel.dimensionality is not None:
        structure = cli._structure(atoms, cli._pbc(detected, sel.dimensionality))
        ctx = OfferContext(structure=structure)
    values = dict(values)
    if follow is not None and not follow.refusal:
        # the parent values the CLI's write resolves with, LK37's answer (a form row, never a spec) taken out first
        found = _follow(cif, sel.code, sel, answers=handoff)
        answer = values.pop(found.ask.id, None) if found.ask is not None else None
        follow = _follow(cif, sel.code, sel, answer, answers=handoff) if answer is not None else found
    specs = schema.specs_for(sel, ctx=ctx)
    by_key = {s.key: s for s in specs}
    typed: Dict[str, Any] = {}
    for k, v in list(values.items()):
        if k in by_key and _unit_posted(v):
            values[k], shown = _from_unit(by_key[k], v, sel.code)
            if shown is not None:
                typed[k] = shown
    canonical: Dict[str, Any] = {}
    for k, v in values.items():
        if k in by_key:
            try:
                canonical[k] = schema.coerce(by_key[k], v, source="gui")
            except ValueError:
                pass                       # refused below, with the codec's reason
    if ctx is not None:
        q = canonical.get(_charge_key(specs))
        if isinstance(q, (int, float)) and float(q).is_integer() and q:
            ctx = OfferContext(structure=ctx.structure, charge=int(q))
            specs = schema.specs_for(sel, ctx=ctx)
    from mace.codes import versions
    ctx = versions.offer_context(ctx, parents=versions.run_parents(sel.code, [cif] if follow is not None else ()))
    parents = None if follow is None or follow.refusal else follow.values
    _, refused = schema.validate(specs, values, sel, ctx=ctx, source="gui", parent_values=parents)
    # a setting the code does not use here (a grayed spec: drawn disabled, never set, CODES §11) posted anyway:
    # refused with the reason its row shows (the form's "grayed"), and never one of the command's flags
    posted = [s for s in specs if s.grayed_reason and values.get(s.key) not in (None, "")]
    grayed = tuple(s.grayed_reason for s in posted)
    if posted:
        from mace.core.refusal import Refusal
        refused = list(refused) + [Refusal(s.grayed_reason, axis=s.key, category="setting") for s in posted]
    ans = Answer(sel, specs, canonical, refused, ctx, cif, note, detected, atoms, follow, typed)
    ans.setting, ans.grayed = setting, grayed
    if follow is None and cif is not None and sel.dimensionality is not None and sel.dimensionality < 3:
        ans.rejoin = _rejoin(cif, rejoin, body)
        if ans.rejoin["error"]:
            from mace.core.refusal import Refusal
            ans.refused = list(ans.refused) + [Refusal(ans.rejoin["error"], axis="rejoin", category="setting")]
    return ans


def _rejoin(cif: Path, posted: Mapping[str, Any], body: Mapping[str, Any]) -> Dict[str, Any]:
    """The rejoin rows of a CIF with a non-periodic axis: ``default`` [(key, value, origin)] as ``mace convert``
    resolves it without the rows (``cli.rejoin_origins``: Settings › Calculation defaults' value the page sends,
    ``MACE_REJOIN*``, the folder file of the CIF's folder, MACE's), ``value`` the same with the rows posted, and
    ``error`` the reader's refusal (a value that is not allowed, named where it came from), else None."""
    from mace.codes import cli
    sent = tuple(body.get(k) if body.get(k) not in (None, "") else None for k in REJOIN_ROWS)
    rows = tuple(posted.get(k) if posted.get(k) not in (None, "") else None for k in REJOIN_ROWS)
    out: Dict[str, Any] = {"default": [], "value": [], "error": None}
    try:
        out["default"] = cli.rejoin_origins(sent, ("your settings",) * 2, start=cif.parent)
        out["value"] = cli.rejoin_origins(tuple(r if r is not None else d for r, d in zip(rows, sent)),
                                          tuple("Setup" if r is not None else "your settings" for r in rows),
                                          start=cif.parent)
    except ValueError as exc:
        out["error"] = str(exc)
    return out


def setting_sent(body: Dict[str, Any], code: Optional[str]) -> Tuple[bool, str]:
    """(sent, value) of the page's Settings › Calculation defaults method for ``code`` (``qe_functional``,
    ``lammps_force_field``: ``folder_settings.CODE_SETUP_ENV``'s keys after "setup."), which the page sends with
    each ``setup/form`` and ``setup/code/*`` body; the server never reads the variables (M6). Blank: MACE's own."""
    from mace.utils.folder_settings import CODE_SETUP_ENV
    entry = CODE_SETUP_ENV.get(code or "")
    name = entry[0].split(".", 1)[1] if entry else None
    if name is None or name not in body:
        return False, ""
    value = body.get(name)
    return True, value.strip() if isinstance(value, str) else ""


def _setting(sel, body: Dict[str, Any], values: Mapping[str, Any]) -> Optional[Tuple[str, str]]:
    """The page's method default as this form takes it, for a source without a parent and no method given: the
    model axis (``("method", name)``) or the method spec's value (QE's functional), the name as the method list
    offers it (``cli.setting_choice``, the CLI's own check); None otherwise."""
    from mace import codes
    from mace.codes import cli
    _, raw = setting_sent(body, sel.code)
    if not raw or sel.method or not sel.code or not sel.calc_type:
        return None
    backend = codes.get(sel.code)
    if sel.calc_type not in cli._calc_types(backend):
        return None
    mc = cli._method_class(backend)
    chosen = cli.setting_choice(sel.code, backend, sel.calc_type, mc, raw)
    if chosen is None:
        return None
    key = cli.method_dest(cli.specs(sel.code, sel.calc_type, method_class=mc), None)
    if key is None:                                  # a code whose method is its model (cli._parser's model flag)
        return ("method", chosen) if cli._models(backend, mc) else None
    return None if key in values else (key, chosen)


def _dimensionality(value) -> int:
    """A posted dimensionality as its int; 3, 2, 1 and 0 only (an int, or its digit as text)."""
    if isinstance(value, bool) or not (isinstance(value, int) or (isinstance(value, str) and value.strip().isdigit())):
        raise ValueError(BAD_DIMENSIONALITY.format(value=value))
    n = int(value)
    if n not in (0, 1, 2, 3):
        raise ValueError(BAD_DIMENSIONALITY.format(value=value))
    return n


def _unit_posted(v) -> bool:
    """A number posted with the unit it was typed in (``{"value", "unit"}``, schema_form.js; FC3 #17)."""
    return isinstance(v, dict) and set(v) == {"value", "unit"}


def _from_unit(spec, v, code) -> Tuple[Any, Any]:
    """(the canonical value, the number as typed) of a ``{value, unit}`` post: a number in the field's display unit
    (``labels.display_unit_text``) is converted back (``labels.from_display``, the table the flag converts with); the
    canonical unit, or a text the codec refuses, is passed on as posted (no typed number)."""
    from mace.codes import labels
    value, unit = v["value"], v["unit"]
    shown = labels.display_unit_text(spec, code)
    if unit and shown and unit == shown and isinstance(value, (int, float)) and not isinstance(value, bool):
        return labels.from_display(spec, value, code), value
    return value, None


# ------------------------------------------------------------------------------------------- the layout
def layout_json(backend, sel, specs, values, defaults=None, follow: Optional[Answer] = None
                ) -> Optional[Dict[str, Any]]:
    """``backend.prompt_layout(sel)`` (the TUI's sections, order, basic/expert split and merged questions) as the
    form's optional ``layout`` member; ``None`` when the backend has none (the fakes, the Builder). ``follow``: the
    Answer of a finished run's follow-up (its source, LK37's question as a row of the Structure section, the merged
    questions' default lines from the parent's values as the CLI's banner prints them)."""
    fn = getattr(backend, "prompt_layout", None)
    if fn is None:
        return None
    lay = fn(sel)
    from mace.codes import schema
    hidden = set(getattr(lay, "hidden_sections", ()) or ())      # G6: a section no surface draws or asks
    keys = [s.key for s in specs if (lay.section_of.get(s.key, "") or "") not in hidden]
    section_of = {k: lay.section_of.get(k, "") for k in keys}
    sections = [{"id": i, "label": label} for i, label in lay.sections if i not in hidden]
    if not sections or any(not section_of[k] for k in keys if k not in _merged_keys(lay)):
        sections.append({"id": "", "label": "Other settings" if lay.sections else ""})
    dim = sel.dimensionality
    merged = []
    for q in lay.merged:
        if not any(k in keys for k in q.keys) or (q.section or "") in hidden:
            continue
        merged.append(_merged_json(schema, q, dim, values, values if defaults is None else defaults, sel, specs,
                                   follow))
    advanced = {k: bool(lay.advanced.get(k, s.advanced)) for k, s in ((s.key, s) for s in specs) if k in section_of}
    order = [k for k in lay.order if k in section_of] + [k for k in keys if k not in lay.order]
    ask = None if follow is None else follow.ask
    if ask is not None:                          # LK37's question: before the supercell it decides
        before = next((k for k in order if k.endswith(".supercell")), order[0] if order else None)
        section_of[ask.id] = section_of.get(before, "") if before else ""
        order.insert(order.index(before) if before in order else 0, ask.id)
        advanced[ask.id] = False
    rows = [] if follow is None or follow.follow is None else [f["key"] for f in _handoff_fields(follow.follow)]
    rows += [] if follow is None else [f["key"] for f in _rejoin_fields(follow)]
    if rows:                                     # the handoff answers: first in the Structure section, as asked
        sid = next((x["id"] for x in sections if x["id"] == "structure" or x["label"] == "Structure"), "")
        at = next((i for i, k in enumerate(order) if section_of.get(k, "") == sid), 0)
        for k in rows:
            section_of[k], advanced[k] = sid, k == "rejoin_margin"
        order[at:at] = rows
    out = {"sections": sections, "key_section": section_of, "order": order, "advanced": advanced,
           "merged": merged, "fold": FOLD, "plain_fold": PLAIN_FOLD}
    if follow is not None and follow.follow is not None:
        out["follow"] = _follow_json(follow)
    if follow is not None and follow.setting is not None:      # Settings › Calculation defaults' method (M6)
        out["setting"] = _setting_json(follow, specs)
    # G9: the lists asked and never recorded (QE's Method type), drawn by the pane as rows before their key
    questions = [_question_json(q, sel.code) for q in getattr(lay, "questions", ()) or ()
                 if (q.section or "") not in hidden and q.before in section_of]
    if questions:
        out["questions"] = questions
    shorts = _group_shorts(sel.code, specs)
    if shorts:
        out["group_short"] = shorts
    groups = _key_groups(backend, specs)
    if groups:
        out["key_groups"] = groups
    notes = _section_notes(backend, {x["id"] for x in sections})
    if notes:
        out["section_notes"] = notes
    # U6: the value the code uses for each unset toggle (the CLI's [Y/n]), so the switch draws it, not No
    uses = _unset_toggles(sel.code, specs)
    if uses:
        out["unset_toggles"] = uses
    initial = _initial_labels(sel, specs, follow)
    if initial:
        out["initial"] = initial
    return out


def _initial_labels(sel, specs, ans: Optional[Answer]) -> Dict[str, str]:
    """key -> the default of each value the form sets, as its default line names it without "Default " and the source
    (U-032 b: the pane's line of a changed row is "<value> · yours (default: <this>)"): the key left unset and every
    other value as it stands, as the CLI resolves it; a default that is not set keeps its "Not set: ..." line."""
    if ans is None or not ans.canonical:
        return {}
    from mace.codes import schema
    by_key = {s.key: s for s in specs}
    backend = schema._backend(sel.code)
    out: Dict[str, str] = {}
    for key in ans.canonical:
        spec = by_key.get(key)
        if spec is None:
            continue
        rest = {k: v for k, v in ans.canonical.items() if k != key}
        res = schema.validate_with_origins(tuple(specs), rest, sel, ctx=ans.ctx, parent_values=ans.parent_values,
                                           mapped=ans.mapped)[0]
        r = res.get(key)
        if r is None:
            continue
        current = {k: x.value for k, x in res.items()}
        listed = (schema._offered_choices(spec, current, ans.ctx, sel.code)
                  if spec.type in ("choice", "dynamic_choice") else ())
        line = schema._default_line(spec, r, backend, sel, None, listed, ctx=ans.ctx, current=current)
        out[key] = line[len("Default "):].split(" · ", 1)[0] if line.startswith("Default ") else line
    return out


def _setting_json(ans: Answer, specs) -> Dict[str, Any]:
    """The method the form took from Settings › Calculation defaults: its key, the row's label and the value as the
    list shows it (the pane's line "<label>: <value> · from your settings")."""
    from mace import codes
    from mace.codes import cli, schema
    key, value = ans.setting
    code = ans.sel.code
    spec = next((s for s in specs if s.key == key), None)
    if spec is None:                                 # a model code's axis (LAMMPS's force field)
        label = cli._model_text(cli._method_class(codes.get(code))).capitalize()
        return {"key": key, "label": label, "display": value}
    listed = schema._offered_choices(spec, {}, None, code) if spec.type in ("choice", "dynamic_choice") else ()
    return {"key": key, "label": schema._text(spec, code), "display": schema._display(spec, value, code, listed)}


def _unset_toggles(code, specs) -> Dict[str, bool]:
    """Toggle key -> the value ``code`` uses while it is unset (``labels.unset_toggle``, the code's ``UNSET_TOGGLES``)."""
    from mace.codes import labels
    fn = getattr(labels, "unset_toggle", None)
    if fn is None:
        return {}
    out = {}
    for s in specs:
        if s.type == "bool":
            v = fn(s, code)
            if isinstance(v, bool):
                out[s.key] = v
    return out


def _section_notes(backend, ids) -> Dict[str, str]:
    """The backend's ``SECTION_NOTES`` (section id -> its note: a section the GUI draws grayed, holding no setting;
    QE's Spin-orbit coupling, UX-2 §1, Q7 (a)) for the layout's sections ``ids``, from its package's schema module."""
    import importlib
    package = type(backend).__module__.rpartition(".")[0]
    try:
        notes = getattr(importlib.import_module(package + ".schema"), "SECTION_NOTES", None) or {}
    except ImportError:
        return {}
    return {k: str(v) for k, v in dict(notes).items() if k in ids}


def _follow_json(ans: Answer) -> Dict[str, Any]:
    """The follow-up's source as the pane's Structure step names it: the run's file and code, and the CLI's
    refusal when the run cannot be a source (the form is then read-only)."""
    from mace import codes
    f, run = ans.follow, ans.cif
    try:
        product = codes.entry(ans.sel.code).display_name
    except Exception:  # boundary: an unknown code is refused by the form itself
        product = ans.sel.code
    out = {"run": run.name, "code": ans.sel.code, "product": product, "refusal": f.refusal or "",
           "parent_keys": sorted(f.values), "banner": list(f.banner)}
    if f.input:                  # an input without its run: its Note lines, what it does not read, its starting spins
        out.update(input=True, notes=list(f.notes), unread=list(f.unread),
                   spins=bool(f.structure is not None and any(getattr(f.structure, "magmoms", None) or ())))
    return out


#: the unknown-version note as Setup shows it under the Code row: one sentence (R456-F-8; the CLI banner keeps
#: ``base.NOTE_REFERENCE_ASSUMED``'s line)
VERSION_SENTENCE = "The installed {code} version is unknown; MACE assumes {code} {reference}, the reference."


def _setup_method(ans: Answer) -> Tuple[Optional[str], Dict[str, Any]]:
    """(the method the pane's command writes, the form's resolved values): the method axis; a model code's model row
    (its parent's or the Settings model, else the CLI's default); else the method spec's resolved value (QE's
    functional: the form's value, the parent's, the default). (None, {}) before the calculation is chosen or for one
    the code does not run."""
    sel = ans.sel
    from mace import codes
    from mace.codes import cli, schema
    if not sel.code or not sel.calc_type or sel.calc_type not in cli._calc_types(codes.get(sel.code)):
        return sel.method, {}
    resolved, _ = schema.validate(ans.specs, dict(ans.canonical), sel, ctx=ans.ctx,
                                  parent_values=ans.parent_values, mapped=ans.mapped)
    if sel.method:
        return sel.method, resolved
    key = cli.method_dest(ans.specs, None)
    if key is None:                                  # a code whose method is its model (cli._setting's rule)
        return ans.model or default_method(sel), resolved
    value = resolved.get(key)
    return (value if isinstance(value, str) and value else default_method(sel)), resolved


def _sentence(note: str) -> str:
    """A note as one sentence: one period, and a capital first letter when it starts with an ordinary word ("The
    closed spin mode …"); a name keeps its own spelling ("vdW-DF2 on QE 7.2 …", "r2SCAN …"; F3-V1-3)."""
    word = note.split(" ", 1)[0]
    head = note[:1].upper() if word.isalpha() and word.islower() else note[:1]
    return head + note[1:].rstrip(".") + "."


def add_version_note(subject: Dict[str, Any], ans: Answer) -> None:
    """The version notes of the selection being set up (``versions.selection_notes`` of its code, calculation type,
    method, dimensionality and spin mode: the unknown-version note, CODES §17 Q6, once per form, or each feature's
    note for the installed version, F-PVH-CAP-1, F3-V1-1) as ``subject["code_note"]``, one sentence each, the line
    the pane shows under the Code row (R456-F-8: not in the Structure section's note line); unchanged without one."""
    import re
    from mace.codes import base, versions
    method, resolved = _setup_method(ans)
    sel = ans.sel if ans.sel.method or not method else ans.sel.with_("method", method)
    notes = versions.selection_notes(sel, ans.ctx, values=resolved)
    pattern = re.escape(base.NOTE_REFERENCE_ASSUMED).replace(re.escape("{code}"), r"(?P<code>.+?)", 1)
    pattern = pattern.replace(re.escape("{code}"), r"(?P=code)").replace(re.escape("{reference}"), r"(?P<reference>.+)")
    out = []
    for n in notes:
        m = re.fullmatch(pattern, n)
        if not m:
            out.append(_sentence(n))
            continue
        # the product's name in a sentence ("Quantum ESPRESSO"), the code's short label stays the CLI's
        said = dict(m.groupdict())
        try:
            from mace import codes as _codes
            e = _codes.entry(sel.code)
            if said["code"] == e.label:
                said["code"] = e.display_name
        except (KeyError, AttributeError, TypeError):
            pass
        out.append(VERSION_SENTENCE.format(**said))
    if out:
        subject["code_note"] = " ".join(out)


def ask_fields(ans: Answer) -> List[Dict[str, Any]]:
    """LK37's supercell question of a follow-up as one choice field of the form (posted back by its id, taken out
    by ``resolve`` as the answer, written as ``--<code>-supercell-from``), after the handoff rows of a cross-code
    follow-up (``_handoff_fields``); [] without either."""
    out = [] if ans.follow is None else _handoff_fields(ans.follow, ans.sel.code)
    out += _rejoin_fields(ans)
    ask = ans.ask
    if ask is None:
        return out
    picked = ans.follow.answer or ask.default
    choices = [{"value": c, "label": ASK_LABELS.get(c, c), "offered": True, "reason": "", "status": "supported",
                "note": "", "short": "", "later": False, "num": n} for n, c in enumerate(ask.choices, 1)]
    num = next(c["num"] for c in choices if c["value"] == ask.default)
    flag = "--%s-supercell-from" % ans.sel.code.replace("_", "-")
    return [{"key": ask.id, "type": "choice", "label": "Supercell from", "section": "", "scope": ans.sel.code,
             "units": None, "help": ask.question, "required": False, "advanced": False,
             "default": {"value": picked, "origin": "policy", "note": "",
                         "display": ASK_LABELS.get(ask.default, ask.default),
                         "line": "Default %d - %s · MACE" % (num, ASK_LABELS.get(ask.default, ask.default))},
             "choices": choices, "constraints": None, "visible_when": None, "depends_on": [], "refresh_on": [],
             "cli_flag": flag, "dynamic": False}] + out


def custom_rows(form: Dict[str, Any], ans: Answer) -> Dict[str, Any]:
    """Magnetic order's Starting moments in another code's form as in CRYSTAL's pane (``setup.custom_rows``, one
    function for both): under Custom, a structure file's own pattern (a magnetic CIF's) as the rows and their values;
    a finished run's follow-up is left as it is."""
    from . import setup as gui_setup
    structure = None
    if ans.follow is not None and ans.follow.input:
        structure = ans.follow.structure            # an input without its run: its starting pattern (§4.9 (b))
    elif ans.cif is not None and not _is_run(ans.cif):
        try:
            from mace.magnetic import cli as magnetic_cli
            structure = magnetic_cli.read_structure(ans.cif)
        except Exception:  # boundary: a file the reader refuses has no pattern to offer (its refusal is the form's)
            structure = None
    gui_setup.custom_rows(form.get("fields") or [], dict(ans.canonical or {}), structure)
    return form


#: a default line naming the parent (``labels.default_line``), and the same line for an input without its run
PARENT_LINE, INPUT_LINE = " · from the parent", " · from the input"


def input_origins(form: Dict[str, Any], ans: Answer) -> Dict[str, Any]:
    """An input without its run (MAG-SPEC §4.9 (b)): the values read from it are the form's defaults with origin
    ``input`` and the line "· from the input", not the parent's; any other form is left as it is."""
    if ans.follow is None or not ans.follow.input:
        return form
    for f in form.get("fields") or []:
        d = f.get("default")
        if isinstance(d, dict) and d.get("origin") == "parent":
            d["origin"] = "input"
            if isinstance(d.get("line"), str) and d["line"].endswith(PARENT_LINE):
                d["line"] = d["line"][:-len(PARENT_LINE)] + INPUT_LINE
    return form


def _handoff_fields(f: Follow, code: Optional[str] = None) -> List[Dict[str, Any]]:
    """A cross-code follow-up's handoff answers as fields of the form, each posted back by its key (``resolve`` takes
    them out) and written as ``mace next``'s flag when it differs from its default (``command``): the frame rule of
    an MD parent (a text, ``--frame``, default representative) and each question of the verdict (``check_handoff``'s
    asks: ``--freq-geometry``, ``--md-supercell``), its choices numbered as the CLI asks them, its default marked."""
    from mace.codes import next as code_next
    flags = {key: (flag, text) for flag, key, text in code_next.HANDOFF_FLAGS}
    out: List[Dict[str, Any]] = []

    def field(key, typ, default, line, help_text, choices=None):
        return {"key": key, "type": typ, "label": HANDOFF_ROWS[key], "section": "", "scope": code,
                "units": None, "help": help_text, "required": False, "advanced": False,
                "default": {"value": default, "origin": "policy", "note": "", "display": default, "line": line},
                "choices": choices, "constraints": None, "visible_when": None, "depends_on": [], "refresh_on": [],
                "cli_flag": flags[key][0], "dynamic": False}
    if f.frame is not None or "frame" in f.answers:
        out.append(field("frame", "str", FRAME_DEFAULT, "Default %s · MACE" % FRAME_DEFAULT, flags["frame"][1]))
    if f.drops or "dispersion_drop" in f.answers:   # as the CLI's banner: only where a dispersion is dropped
        from mace.core.handoff import DISPERSION_DROP
        choices = [{"value": c, "label": c, "offered": True, "reason": "", "status": "supported", "note": "",
                    "short": "", "later": False, "num": n} for n, c in enumerate(DISPERSION_DROP, 1)]
        out.append(field("dispersion_drop", "choice", DISPERSION_DROP[0], "Default 1 - %s · MACE" % DISPERSION_DROP[0],
                         flags["dispersion_drop"][1], choices))
    for ask in f.asks:
        if ask.id not in HANDOFF_ROWS or ask.id not in flags:
            continue
        choices = [{"value": c, "label": c, "offered": True, "reason": "", "status": "supported", "note": "",
                    "short": "", "later": False, "num": n} for n, c in enumerate(ask.choices, 1)]
        num = list(ask.choices).index(ask.default) + 1
        out.append(field(ask.id, "choice", ask.default, "Default %d - %s · MACE" % (num, ask.default), ask.question,
                         choices))
    return out


def _rejoin_fields(ans: Answer) -> List[Dict[str, Any]]:
    """The rejoin setting of a CIF with a non-periodic axis as two fields of the form (``mace convert``'s
    ``--rejoin``, a numbered choice, and ``--rejoin-margin``, in Å), each default line naming where the default comes
    from ("· from your settings", "· from the folder", the variable, "· MACE"); [] for another source or a refusal."""
    r = ans.rejoin
    if r is None or r["error"] or not r["default"]:
        return []
    from mace.codes import cli
    from mace.core.whole import REJOIN
    out: List[Dict[str, Any]] = []
    for (key, default, origin), (_, value, _) in zip(r["default"], r["value"]):
        where = REJOIN_ORIGIN.get(origin) or ("from the folder (%s)" % origin if origin.startswith("setup.")
                                              else "from " + origin)
        flag = "--" + key.replace("_", "-")
        field = {"key": key, "label": cli.REJOIN_LABELS[key], "section": "", "scope": ans.sel.code, "units": None,
                 "required": False, "advanced": key == "rejoin_margin", "constraints": None, "visible_when": None,
                 "depends_on": [], "refresh_on": [], "cli_flag": flag, "dynamic": False, "value": value}
        if key == "rejoin":
            choices = [{"value": c, "label": c, "offered": True, "reason": "", "status": "supported", "note": "",
                        "short": "", "later": False, "num": n} for n, c in enumerate(REJOIN, 1)]
            num = REJOIN.index(default) + 1
            field.update(type="choice", choices=choices, help=(
                "atoms on the two sides of a cell boundary this run does not repeat: touching = joined only when "
                "bonded or in contact across it, nearest = always joined, off = as the file places them"),
                default={"value": default, "origin": origin, "note": "", "display": default,
                         "line": "Default %d - %s · %s" % (num, default, where)})
        else:
            field.update(type="float", choices=None, units="Å", help=(
                "touching: two atoms are in contact up to their covalent radii plus this many Å"),
                default={"value": default, "origin": origin, "note": "", "display": "%g" % default,
                         "line": "Default %g Å · %s" % (default, where)})
        out.append(field)
    return out


def _rejoin_argv(ans: Answer) -> List[str]:
    """``--rejoin`` and ``--rejoin-margin`` of the rows whose value is not MACE's own default (a row's, Settings',
    the folder's or the variable's), so the command reads the same outside this page; [] without the rows."""
    r = ans.rejoin
    if r is None:
        return []
    if r["error"]:
        raise ValueError(r["error"])
    argv: List[str] = []
    for key, value, origin in r["value"]:
        if origin != "default":
            argv += ["--" + key.replace("_", "-"), value if key == "rejoin" else "%g" % value]
    return argv


def _merged_json(schema, q, dim, values, defaults, sel=None, specs=None, follow=None) -> Dict[str, Any]:
    """One merged question as the form draws it: each choice numbered from the question's ``start`` (a tier list
    from 0, as the CLI numbers it), grayed ones with their reason and caption, a ``Custom…`` choice (``asks``) with
    the keys it shows; ``default`` the label of the resolved values, ``initial`` and ``line`` the defaults' alone."""
    start = int(getattr(q, "start", 1))
    # the default of this question is that of its own keys left unset with every other value as it stands (a
    # functional picked elsewhere changes what to optimize), not the form's untouched default
    defaults = {**values, **{k: defaults[k] for k in q.keys if k in defaults}}
    for k in q.keys:
        if k not in defaults or defaults[k] is None:
            defaults.pop(k, None)
    # a follow-up's structure is known (the run's): its choices and defaults as the CLI's walk lists them
    ctx = follow.ctx if follow is not None and follow.parent_values is not None else None
    if hasattr(schema, "merged_options"):
        opts = schema.merged_options(q, dim, values, ctx)
        cur = schema.merged_default(q, dim, values, opts).label
        first = schema.merged_default(q, dim, defaults, schema.merged_options(q, dim, defaults, ctx)).label
        choices = []
        for n, o in enumerate(opts, start):
            c = {"label": o.label, "values": _plain(o.values), "num": n, "offered": bool(o.offered)}
            if not o.offered:
                c.update(reason=o.reason, short=o.short)
            if o.asks:
                c.update(custom=True, shows=list(o.asks))
            if o.name:
                c["name"] = o.name
            choices.append(c)
    else:                                        # a layout without G1's options: the plain list
        choices = [{"label": label, "values": _plain(v), "num": n, "offered": True}
                   for n, (label, v) in enumerate(q.choices(dim), start)]
        cur, first = q.current(dim, values), q.current(dim, defaults)
    num = next((c["num"] for c in choices if c["label"] == first), None)
    out = {"id": q.id, "label": q.text, "section": q.section, "keys": list(q.keys), "choices": choices,
           "default": cur, "initial": first}
    if num is not None:
        out["line"] = "Default %d - %s" % (num, first)
        if ctx is not None and any(k in follow.parent_values for k in q.keys):
            # a follow-up: the line of the parent's values, as the CLI's banner prints it (R4, "· from the parent");
            # a Custom… default keeps its plain line (its keys show their own, as in the banner)
            by_key = {s.key: s for s in specs or ()}
            res = schema.validate_with_origins(tuple(specs or ()), {}, sel, ctx=ctx,
                                               parent_values=follow.parent_values)[0]
            line = schema._merged_default_line(q, by_key, res, schema._backend(sel.code), sel, None, ctx)[0]
            out["line"] = line or out["line"]
        elif sel is not None and hasattr(schema, "merged_line"):      # R4: the line names its source (FIX-W20 c4b1)
            out["line"] = schema.merged_line(q, sel, values, specs=specs) or out["line"]
    return out


def _question_json(q, code) -> Dict[str, Any]:
    """A display question (G9) as an axis-like row: numbered choices, grayed ones with their caption."""
    choices = []
    for n, ch in enumerate(q.choices(), 1):
        d = ch.to_dict() if hasattr(ch, "to_dict") else dict(ch)
        d["num"] = n
        choices.append(d)
    label = next((c["label"] for c in choices if c.get("value") == q.default), str(q.default))
    num = next((c["num"] for c in choices if c.get("value") == q.default), None)
    return {"id": q.id, "label": q.text, "section": q.section, "before": q.before, "choices": choices,
            "default": {"value": q.default, "line": ("Default %d - %s · MACE" % (num, label)) if num else ""}}


def _group_shorts(code, specs) -> Dict[str, Dict[str, str]]:
    """key -> {group label: caption} of the list groups a code has no entry in (``labels.SHORT_REASONS``'
    ``group:<id>`` rows; README rule 3: such a group keeps its place, grayed with its caption)."""
    try:
        from mace.codes import labels as lab
    except ImportError:
        return {}
    names = dict(getattr(lab, "DFT_GROUPS", ())) if hasattr(lab, "DFT_GROUPS") else {}
    names.update({k: v for k, v in getattr(lab, "HF_GROUPS", ()) if k not in names})
    rows = getattr(lab, "SHORT_REASONS", {})
    out: Dict[str, Dict[str, str]] = {}
    for s in specs:
        for g, _ in (getattr(s, "choice_groups", None) or ()):
            gid = next((i for i, label in names.items() if label == g), None)
            text = rows.get((code or "", s.key, "group:%s" % gid)) if gid else None
            if text:
                out.setdefault(s.key, {})[g] = text
    return out


def _merged_keys(lay) -> set:
    return {k for q in lay.merged for k in q.keys}


def _plain(v):
    return {k: (list(x) if isinstance(x, tuple) else x) for k, x in dict(v).items()}


def _key_groups(backend, specs) -> Dict[str, str]:
    """The namelist of each key-table spec (the Add key picker groups by it), from the backend's key rows."""
    from mace.codes import schema
    row_of = getattr(backend, "key_row", None)
    if row_of is None:
        import importlib
        package = type(backend).__module__.rpartition(".")[0]
        try:
            row_of = getattr(importlib.import_module(package + ".schema"), "key_row", None)
        except ImportError:
            row_of = None
    out = {}
    for s in specs:
        if s.section in schema.KEY_TABLE_SECTIONS and callable(row_of):
            row = row_of(s.key.partition(".")[2])
            where = getattr(row, "where", None) if row is not None else None
            if where:
                out[s.key] = str(where)
    return out


# ------------------------------------------------------------------------------------------- the command
def _tokens(spec, value) -> List[str]:
    """``value`` (canonical) as the generated flag takes it (``schema.add_arguments``; ``values_from_namespace``
    reads it back)."""
    from mace.codes import schema
    flag = schema._flag(spec)
    t = spec.type

    def txt(x):
        if isinstance(x, float):
            return str(int(x)) if x.is_integer() and abs(x) < 1e15 else repr(x)
        return str(x)
    if t == "bool":
        return [flag] if value else ["--no-" + flag[2:]]
    if t in ("triple_i", "vec3f"):
        return [flag, *[txt(x) for x in value]]
    if t in ("element_map", "site_map"):
        return [a for el, x in dict(value).items() for a in (flag, "%s=%s" % (el, txt(x)))]
    if t == "refs":
        return [a for r in value for a in (flag, str(r.get("path") or r.get("material_id")))]
    if t == "atoms":
        return [flag, ",".join(str(i + 1) for i in value)]
    if t == "elements":
        return [flag, ",".join(value)]
    if t == "matrix3i":
        return [flag, ",".join(str(x) for row in value for x in row)]
    if t == "range":
        return [flag, ":".join(txt(value[k]) for k in ("min", "max", "step"))]
    if t == "file":
        return [flag, str(dict(value)["path"])]
    if t == "orderings":                         # ids joined by commas, "all" or "first:N" (CODES §8)
        return [flag, value if isinstance(value, str) else ",".join(str(x) for x in value)]
    return [flag, txt(value)]


def write_dir(st, ans: Answer, layout: str) -> Path:
    """The folder Write Input writes into: "own" ``setup/<stem>/`` (or this CIF's own folder when that one holds
    another source's files: ``server.own_folder``), "beside" the CIF's (or the run's) folder."""
    if layout == "own":
        from . import server
        return server.own_folder(st, ans.cif)[0]
    if layout == "beside":
        return ans.cif.parent
    raise ValueError("layout is own or beside")


def command(st, ans: Answer, layout: Optional[str] = None) -> Dict[str, Any]:
    """The argv of ``mace convert --code <code> --batch <cif> <selection flags> <value flags>`` (the CIF right
    after ``--batch``: a triple flag takes ``nargs="+"`` and would swallow a CIF after it). A finished run's
    follow-up is ``mace convert --code <code> --batch <run> ...`` with the flags of the values that differ from
    what the CLI writes from that run (its parent values, model and LK37 answer). ``layout`` (the printed
    command): ``--output-dir`` the folder Write Input writes into, so the command run from the project folder
    writes there too; without it, the command a route runs in a folder of its own."""
    from mace import codes
    from mace.codes import cli, schema
    sel = ans.sel
    backend = codes.get(sel.code)
    parser, found, model_dest = cli._parser(sel.code, backend, sel.calc_type, cli._method_class(backend))
    opt = {a.dest: a.option_strings[0] for a in parser._actions if a.option_strings}
    rel = st.rel(ans.cif)
    argv = ["convert", "--code", sel.code, "--batch", rel]
    where = Path(os.path.relpath(write_dir(st, ans, layout), st.root)).as_posix() if layout is not None else "."
    if where != "." and "output_dir" in opt:
        argv += [opt["output_dir"], where]
    if "calc_type" in opt and sel.calc_type:
        argv += [opt["calc_type"], sel.calc_type]
    if sel.dimensionality is not None and (ans.detected is None or sum(ans.detected) != sel.dimensionality):
        argv += [opt["dimensionality"], str(sel.dimensionality)]
    follow = ans.follow is not None and not ans.follow.refusal
    model = sel.method or (ans.model if not follow else None)     # a Settings model is written as its flag (M6)
    if model_dest and model and not (follow and model == (ans.model or default_method(sel))):
        argv += [opt[model_dest], model]
    if follow and ans.ask is not None and ans.follow.answer not in (None, ans.ask.default) \
            and "parent_supercell_from" in opt:
        argv += [opt["parent_supercell_from"], ans.follow.answer]
    values = dict(ans.canonical)
    # the method axis as the CLI takes it: its model flag (above), or the first method.* spec's flag (QE's
    # functional; tests/test_surface_parity.py cli_axes reads the axis the same way)
    method_key = None if model_dest else next((s.key for s in found if s.key.startswith("method.")), None)
    if method_key and sel.method and method_key not in values:
        values[method_key] = sel.method
    # what the CLI resolves without a flag: its own selection (no method axis, no context, cli._resolve_run)
    cli_sel = sel.without("method")
    defaults, _ = schema.validate(schema.specs_for(cli_sel), {}, cli_sel, parent_values=ans.parent_values,
                                  mapped=ans.mapped)
    resolved, _ = schema.validate(ans.specs, values, sel, ctx=ans.ctx, parent_values=ans.parent_values,
                                  mapped=ans.mapped)
    flags = {s.key: s for s in found}
    # the Settings default is written as its flag, so the command reads the same outside this page (M6)
    forced = ans.setting[0] if ans.setting is not None else None
    for spec in ans.specs:
        k = spec.key
        if spec.grayed_reason:                   # never set (CODES §11); resolve refuses a posted value
            continue
        if k not in values or k not in resolved or (resolved[k] == defaults.get(k) and k != forced):
            continue
        if k not in flags:
            raise ValueError("%s has no flag of mace convert --code %s" % (k, sel.code))
        argv += _tokens(spec, _flag_value(spec, values[k], ans.typed.get(k), sel.code))
    if follow:                         # a cross-code follow-up's handoff answers that are not their row's default
        from mace.codes import next as code_next
        rows = {f["key"]: f["default"]["value"] for f in _handoff_fields(ans.follow)}
        argv += code_next.handoff_argv({k: v for k, v in ans.follow.answers.items() if k in rows and v != rows[k]})
    argv += _rejoin_argv(ans)                    # a CIF's rejoin rows that are not MACE's own default
    # Magnetic order unset: --magnetic-order not-set, so a driven command never meets its question (CODES §12); right
    # after the CIF, so the rows' own flags keep their places at the end (the k mesh's triple last)
    order = next((s for s in ans.specs if s.key == "magnetic.order" and not s.grayed_reason), None)
    if order is not None and order.key in flags and "magnetic.order" not in values:
        at = argv.index("--batch") + 2 if "--batch" in argv[:-1] else len(argv)
        argv[at:at] = [schema._flag(order), "not-set"]
    return {"argv": argv, "command": "mace " + " ".join(shlex.quote(a) for a in argv), "cif": rel}


def _flag_value(spec, value, typed, code):
    """The value as the flag takes it: in the code's display unit (``schema._from_display_flag`` converts it back),
    the number as typed when the form posted one (FC3 #17), else the canonical value converted
    (``labels.to_display``)."""
    if typed is not None:
        return typed
    from mace.codes import labels
    return labels.to_display(spec, value, code) if spec.type in ("int", "float") else value


def default_method(sel) -> Optional[str]:
    """The method ``mace convert --code <code>`` writes when no method flag is given, from the CLI's own resolver
    (``cli._resolve_run`` with no typed value): the pane's first pick, so the GUI and the CLI write the same
    default (QE's HSE06, never the menu's first entry). None before the calculation is chosen, and for a
    calculation the code does not run (e.g. one kept from another code)."""
    from mace import codes
    from mace.codes import cli
    if not sel.code or not sel.calc_type:
        return None
    backend = codes.get(sel.code)
    if sel.calc_type not in cli._calc_types(backend):
        return None
    method = cli._resolve_run(backend, sel.code, sel.calc_type, cli._method_class(backend), sel.dimensionality,
                              {}, None, None)[-1]
    return getattr(method, "name", None)


def _mapped(route):
    """``route`` answering the registry's and schema's errors as ``setup/form`` does: 400 with the reason (a
    selection of the default code's own Setup, an unknown code, a code that does not load)."""
    def run(handler, body: Dict[str, Any]):
        from mace import codes
        from mace.codes import schema
        try:
            return route(handler, body)
        except (schema.LegacySchemaError, codes.UnknownCode) as exc:
            return handler._error(400, str(exc))
        except codes.CodeUnavailable as exc:
            return handler._error(400, exc.reason)
    run.__name__, run.__doc__ = route.__name__, route.__doc__
    return run


@_mapped
def command_route(handler, body: Dict[str, Any]):
    st = handler.state
    ans = _checked(st, body)
    if isinstance(ans, str):
        return handler._error(400, ans)
    out = command(st, ans, str(body.get("layout") or "beside"))
    if ans.cif is not None and ans.follow is None:
        # the folder "Own folder" writes, when it is not setup/<stem>/ (another source's: server.own_folder)
        from . import server
        where = server.own_folder(st, ans.cif)[0]
        if where.name != ans.cif.stem:
            out["own_folder"] = st.rel_new(where) + "/"
    return handler._json(out)


def _checked(st, body):
    """The Answer, or the reason it cannot be launched (the first refusal, the note)."""
    ans = resolve(st, body)
    if ans.refused:
        return ans.refused[0].reason
    if ans.follow is not None and ans.follow.refusal:     # the CLI's refusal of the follow-up with these answers
        return ans.follow.refusal
    from mace.codes import base
    found = base.evaluate(ans.sel, ans.ctx)[0]
    if found:
        return found[0][1].reason
    if ans.cif is None or ans.atoms is None:
        return ans.note or NO_CIF
    return ans


@_mapped
def write_route(handler, body: Dict[str, Any]):
    """Run the command in a private folder inside the output folder (the CIF's folder, or "Own folder"
    ``setup/<stem>/``) and move the new files there; a refusal of ``mace convert`` moves nothing."""
    from . import server, tasks as gui_tasks
    st = handler.state
    ans = resolve(st, body)
    if ans.grayed:                      # a grayed row's value: its reason, nothing run (mace convert has no flag)
        return handler._error(400, ans.grayed[0])
    if ans.cif is None or ans.atoms is None:
        return handler._error(400, ans.note or NO_CIF)
    cmd = command(st, ans)              # a refused form still runs: mace convert answers its own reasons
    layout = str(body.get("layout") or "beside")
    out_dir = write_dir(st, ans, layout)
    own_line = server.own_folder(st, ans.cif)[2] if layout == "own" else None
    overwrite = bool(body.get("overwrite"))
    preview = bool(body.get("preview"))
    if not preview:                     # a preview writes nothing in the folder: a read-only folder still previews
        st.check_write(out_dir / "x.json")
        if out_dir.is_symlink():
            raise PermissionError(f"{st.rel_new(out_dir)} is a symbolic link; nothing written")
    argv = list(cmd["argv"])
    argv[argv.index("--batch") + 1] = str(ans.cif)
    env = _child_env(body, ans.sel.code)

    def job(ctx):
        from . import clirun
        if preview:
            return _preview(ctx, st, cmd, argv, env)
        out_dir.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".mace-input-", dir=str(out_dir)))
        rec_note: List[Optional[str]] = []
        from . import magnetic_routes
        stem = ans.cif.stem
        into = out_dir if layout == "own" else out_dir / stem          # a study: <target>/<name>/ (MAG-SPEC §5.2)
        if magnetic_routes.ordered(argv):
            magnetic_routes.seed(into, stage, stem)
        try:
            ctx.progress(0.2, f"Running {cmd['command']}")
            r = clirun.run(clirun.mace_argv("--no-banner", *argv), stage, ctx, timeout=600, env=env)
            written, backups = [], []
            if r.returncode == 0:
                _rebase_parent(stage, out_dir)
                written, backups = magnetic_routes.move(
                    st, stage, out_dir, magnetic_routes.study_of(stage), server._move_staged, study_dir=into,
                    overwrite=overwrite, replaced="Write input replaced the file",
                    created="Write input created the file", route="code_setup")
                top = [w for w in written if (st.root / w).parent == out_dir]
                if layout == "own" and top:
                    # the own folder's record of names: the files written there are this CIF's
                    from mace.core import names
                    rec_note[:] = [names.record.write(out_dir, {Path(w).name: ans.cif for w in top})]
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        log = r.log.replace(str(stage) + os.sep, "").replace(str(stage), st.rel_new(out_dir) or ".")
        log = log.replace(str(st.root) + os.sep, "")
        if rec_note and rec_note[0]:
            log += "\n" + rec_note[0]
        out = {**cmd, "written": written, "backups": backups, "code": r.returncode,
               "input": next((w for w in written if claimed_input(st.root / w) is not None), None),
               "refused": (r.stderr.strip() or r.stdout.strip()) if r.returncode else "", "log": log[-4000:]}
        if own_line and written:
            out["line"] = own_line
        return out
    t = server.cli_task(st, "deck", f"{'Preview' if preview else 'Write'} input: {cmd['command']}", job,
                        client=handler.headers.get("X-Mace-Client"))
    return gui_tasks.answer(handler, st.tasks, t, float(body.get("wait", 0.3)) if _num(body.get("wait")) else 0.3)


# ---------------------------------------------------------------- the default code's deck after another code's run
#: a document that is not another code's finished run, on the routes of the default code's deck after one (F456-207)
NOT_FOREIGN = "{name} is not a finished run of another code: mace next --code {code} writes a {label} deck from one"
#: an options file that is not a JSON file of the run's folder (the file ``mace next --options-file`` reads)
NO_OPTIONS_FILE = "{name} is not a JSON file in the run's folder (mace convert's options, read by --options-file)"


def next_deck(st, body: Mapping[str, Any], options_path: Optional[Path] = None) -> Dict[str, Any]:
    """The default code's deck after another code's finished run as ``mace next --code <default>`` writes it
    (F456-207, round 67's route parity): ``body`` = {path (the run), calc_type, values (the handoff rows by key,
    ``HANDOFF_ROWS``), options_file (a JSON file in the run's folder, ``mace next --options-file``: mace convert's
    options, the step's settings as one mapping; "" none)} -> {run, code, calc_type, argv (paths from the root),
    child (the same with absolute paths), driven (``child`` asking its questions), command, fields (the handoff rows,
    ``_handoff_fields``), banner, options_file, options_files, refusal}; ``options_path``: an options file outside the folder in place of
    ``options_file`` (MCP's options object, shown by its name). Every check is ``mace next``'s own function (``offers``,
    ``_symmetry_options``, ``cli.follow_up_values``, ``stop_for_insert``): ``refusal`` is its text for these answers
    (the command still runs and says it), ValueError for a document or a calculation it never writes. The deck is
    written by that command (``next_write_route``, MCP's ``setup_d12_*``): one code path."""
    import argparse
    from mace import codes
    from mace.codes import cli, next as code_next
    from mace.core.selection import PartialSelection
    code = codes.code_or_default(None)
    backend = codes.get(code)
    run, note = _cif(st, body)
    if run is None:
        raise ValueError(note)
    parent = code_next._parent_of(run) if _is_run(run) else None
    if parent is None or parent.name == code:
        raise ValueError(NOT_FOREIGN.format(name=run.name, code=code, label=backend.label))
    kind = str(body.get("calc_type") or "").upper()
    row = next((r for r in code_next.offers(run) if r["code"] == code and r["kind"] == kind), None)
    if row is None:
        raise ValueError(code_next.NOT_A_KIND.format(label=backend.label, kinds=", ".join(cli._calc_types(backend)),
                                                     kind=kind))
    if not row["offered"]:
        raise ValueError(code_next.NOT_OFFERED.format(label=backend.label, kind=kind, name=run.name,
                                                      reason=row["reason"]))
    posted = body.get("values") if isinstance(body.get("values"), Mapping) else {}
    answers = {k: str(posted[k]).strip() for k in HANDOFF_ROWS if posted.get(k) not in (None, "")}
    files = sorted(p.name for p in run.parent.iterdir() if p.is_file() and p.suffix.lower() == ".json"
                   and not p.name.startswith(".") and not p.name.endswith(".mace.json"))
    name = str(body.get("options_file") or "").strip()
    shown: List[str] = []
    child: List[str] = []
    if options_path is not None:
        name = ""
        shown, child = ["--options-file", Path(options_path).name], ["--options-file", str(options_path)]
    elif name:
        if name not in files:
            raise ValueError(NO_OPTIONS_FILE.format(name=name))
        shown, child = ["--options-file", st.rel(run.parent / name)], ["--options-file", str(run.parent / name)]
    refusal = None
    step = None
    try:                                         # the options file read and checked as mace next reads it
        step = code_next._symmetry_options(argparse.Namespace(**{f[1]: None for f in code_next.SYMMETRY_FLAGS}),
                                           child, kind, codes.entry(parent.name).label)
    except cli._Refused as exc:
        refusal = str(exc)
    sel = PartialSelection(code=code, calc_type=kind)
    f = _follow(run, code, sel, answers=answers, settings=step, cross_only=True)
    if f.refusal and step is not None:           # the rows of these answers, the refusal of the step's settings
        refusal = f.refusal
        f = _follow(run, code, sel, answers=answers, cross_only=True)
    if f.refusal:
        raise ValueError(f.refusal)
    fields = _handoff_fields(f, code)
    dflt = {x["key"]: x["default"]["value"] for x in fields}
    given = {k: v for k, v in answers.items() if k in dflt and v != dflt[k]}
    head = ["next", "--code", code, "--calc-type", kind, "--batch"] + code_next.handoff_argv(given)
    argv = head + shown + [st.rel(run)]
    filled = dict(answers)
    if refusal is None:
        try:                                     # the questions left open take --batch's answers, then the verdict
            for ask in f.asks:
                if ask.id not in filled:
                    filled[ask.id] = (code_next.answer_ask(ask, True, backend.label, f.structure)
                                      if ask.id == "md_supercell" else ask.default)
            g = _follow(run, code, sel, answers=filled, settings=step, cross_only=True) if filled != answers else f
            if g.refusal:
                raise cli._Refused(g.refusal, 2)
            code_next.stop_for_insert(g.verdict, backend, kind, Path(st.rel(run)))
        except cli._Refused as exc:
            refusal = str(exc)
    # the same command asking its questions (no --batch): the verdict's questions given as their flags, so only the
    # default code's own questions are asked (``next_run``'s ``rules``)
    rest = code_next.handoff_argv({k: v for k, v in filled.items() if k not in given})
    return {"run": st.rel(run), "code": code, "calc_type": kind, "argv": argv, "child": head + child + [str(run)],
            "driven": [a for a in head if a != "--batch"] + rest + child + [str(run)],
            "command": "mace " + " ".join(shlex.quote(a) for a in argv), "fields": fields, "banner": list(f.banner),
            "options_file": name, "options_files": files, "refusal": refusal}


#: the pane's end of the MD supercell stop (U-034 b): the row above it, where the CLI names its flag
MD_SUPERCELL_ROW = 'Set "{label}" above to Use to run on it.'


def next_form_route(handler, body: Dict[str, Any]):
    """POST setup/next/form: ``next_deck``'s answer without the child's absolute paths; 400 with its refusal. For the
    pane: ``groups`` (``_next_groups``), and a refusal that ends with ``mace next``'s MD supercell flag names the row
    instead (``_row_not_flag``). ``full`` (the pane) for a default code of the legacy schema: also the form of the
    questions ``mace next`` asks without ``--batch`` (``next_form``), as a task (its runs take seconds)."""
    from mace import codes
    from . import server, tasks as gui_tasks
    st = handler.state
    try:
        out = next_deck(st, body)
    except ValueError as exc:
        return handler._error(400, str(exc))
    out.pop("child")
    out["groups"] = _next_groups(st, out)
    out["refusal"] = _row_not_flag(out["refusal"])
    if not body.get("full") or codes.get(out["code"]).capabilities.schema != "legacy":
        out.pop("driven")
        return handler._json(out)
    answers = body.get("answers") if isinstance(body.get("answers"), Mapping) else {}

    def job(ctx):
        return next_form(ctx, st, out, answers)
    t = server.cli_task(st, "deck", f"Reading the questions of {out['command']}", job,
                        client=handler.headers.get("X-Mace-Client"))
    return gui_tasks.answer(handler, st.tasks, t, float(body.get("wait", 0.3)) if _num(body.get("wait")) else 0.3)


# ------------------------------------------------- the default code's own questions after another code's run
#: round 225 item 3 (C3-744): ``mace next <run> --code <default>`` without --batch asks the default code's own Setup
#: questions (mode cif2d12, less what the hand-off settles: the dimensionality, the calculation type, the symmetry
#: block); its form is that Setup's, made by the same tables (``setup.build_form``, ``setup.to_optionform``)
NEXT_MODE = "cif2d12"
#: the first section of that form: the hand-off's rows (``_handoff_fields``)
NEXT_HANDOFF = ("handoff", "From the parent run")
#: where a carried value's default comes from, in its row's default line (d's row 1 rule, wave 4)
NEXT_FROM_PARENT = "from the parent"
#: the answer driver met a question no rule knows: the form stops there, never at a default nobody chose
NEXT_UNKNOWN = "mace next did not ask what Setup expected: {error}. Answer it in the terminal: {command}"


def next_ask(ctx, st, cmd: Mapping[str, Any], rules: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One run of ``cmd["driven"]`` (``next_run`` with ``rules``) in a private temporary folder, cached by the run,
    the command, the rules and the CLI: {code, questions, error, deck (its text), options (the settings file the deck
    was written from, which mace next keeps in ``<job>.handoff/`` beside the hand-off record), log}."""
    import json
    from mace.codes import next as code_next
    from . import clirun
    run = st.root / cmd["run"]
    s = run.stat()
    key = ("setup-next-ask", json.dumps([cmd["run"], s.st_size, s.st_mtime_ns, cmd["driven"], rules,
                                         clirun.cli_hash(), sorted(_next_env(run).items())], default=str))
    hit = st.parse_cache.get(key)
    if hit is not None:
        return hit
    stage = Path(tempfile.mkdtemp(prefix="mace-next-ask-"))
    try:
        r = next_run(ctx, st, dict(cmd), list(cmd["driven"]), stage, rules=rules)
        deck = r["deck"].read_text(encoding="utf-8", errors="replace") if r["deck"] is not None else None
        name = r["deck"].name if r["deck"] is not None else None
        made = [p for s in sorted(stage.iterdir()) if s.is_dir() for p in sorted(s.glob("*.json"))]
        options = next((p.read_text(encoding="utf-8") for p in made if p.name != code_next.HANDOFF_RECORD), None)
        record = next((p.read_text(encoding="utf-8") for p in made if p.name == code_next.HANDOFF_RECORD), None)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    hit = {"code": r["code"], "questions": r["questions"], "error": r["error"], "deck": deck, "deck_name": name,
           "options": options, "record": record, "log": r["log"], "refused": r["refused"]}
    st.parse_cache.put(key, hit, len(json.dumps(hit)))
    st.ledger.enforce()
    return hit


#: the rows the parent's method sets when the hand-off carries it (the verdict's method, ``next._deck_spec``)
NEXT_METHOD_ROWS = ("method", "functional", "dispersion", "dispersion_form")


def _next_carried(record: Any) -> Tuple[str, ...]:
    """The rows whose default the hand-off carries, read from the record ``mace next`` wrote beside its deck
    (``next.record_crystal``): the method's rows unless the record says the method is not carried."""
    handoff = record.get("handoff") if isinstance(record, dict) else None
    if not isinstance(handoff, dict) or "method" in (handoff.get("not_carried") or ()):
        return ()
    return NEXT_METHOD_ROWS


def next_form(ctx, st, cmd: Mapping[str, Any], answers: Mapping[str, Any]) -> Dict[str, Any]:
    """``cmd`` (``next_form_route``'s answer) with the form of the questions ``cmd["driven"]`` asks, as the single
    Setup's ``run_setup`` makes it (round 225 item 3): three runs answered by the answer driver (every gate open: the
    questions and their menus; Enter: the defaults; ``answers``: the user's), read by ``setup.build_form`` (the
    settings file each run's deck was written from as its values) and ``setup.to_optionform``; only rows that post an
    answer (the flow asks no charged-system switch, no settings-file key). The hand-off rows (``cmd["fields"]``) are
    the first section ``NEXT_HANDOFF``; a row whose default the hand-off carries says so (``NEXT_FROM_PARENT``).
    Adds optionform, post, form (the rows, for model.js applyValues), problems, piped (the answers as typed, one per
    question, for the same deck from a pipe), command (without --batch once a question is answered) and
    preview/preview_name (the deck these answers write)."""
    import json
    from . import server, setup as gui_setup
    out = {k: v for k, v in cmd.items() if k != "driven"}
    kind = cmd["calc_type"]
    answers = gui_setup.retired_question_answers(NEXT_MODE, kind, {k: v for k, v in answers.items()})
    handoff = [{**f, "section": NEXT_HANDOFF[0]} for f in cmd["fields"]]
    sections = [{"id": NEXT_HANDOFF[0], "label": NEXT_HANDOFF[1]}] if handoff else []
    out.update(optionform={"schema": gui_setup.OPTIONFORM, "host": "setup",
                           "subject": {"code": cmd["code"], "calc_type": kind, "kind": None},
                           "selection": {"axis:code": cmd["code"], "axis:calc_type": kind}, "sections": sections,
                           "fields": handoff, "refusals": [], "substitutions": [],
                           "values": {f["key"]: f["default"]["value"] for f in handoff}},
               post={}, form=[], problems=[], piped=[], preview=None, preview_name=None)
    if cmd.get("refusal"):
        return out
    runs = [next_ask(ctx, st, cmd, gui_setup.survey_rules(NEXT_MODE)), next_ask(ctx, st, cmd, [])]
    if answers:
        runs.append(next_ask(ctx, st, cmd, gui_setup.answer_rules(NEXT_MODE, answers)))
    error = next((r["error"] for r in runs if r["error"]), None)
    if error:
        out["problems"] = [{"severity": "error", "source": "Setup",
                            "message": NEXT_UNKNOWN.format(error=error, command=out["command"])}]
        return out
    survey, defaults, base = runs[0], runs[1], runs[-1]

    def loads(text):
        try:
            return json.loads(text) if text else None
        except ValueError:
            return None
    obj, defaults_obj = loads(base["options"]), loads(defaults["options"])
    rows = gui_setup.build_form(NEXT_MODE, kind, survey["questions"], base["questions"] if answers else None, obj,
                                defaults_obj, dict(answers), {}, server._setup_schema())
    gui_setup.no_folder_picker(rows)
    if any(r["id"] == "k_mesh" for r in rows):
        # as the single Setup's pane (run_setup): first in its section, "From the structure (<mesh>)" with the SHRINK
        # the command writes for auto with these answers (this run's deck, or one more run without the typed mesh)
        gui_setup.k_mesh_first(rows)
        deck = base["deck"]
        if str(answers.get("k_mesh", "auto")).strip().lower() not in ("", "auto"):
            rest = {k: v for k, v in answers.items() if k != "k_mesh"}
            deck = (next_ask(ctx, st, cmd, gui_setup.answer_rules(NEXT_MODE, rest)) if rest else defaults)["deck"]
        gui_setup._k_mesh_choices(rows, gui_setup._shrink_of(deck) if deck else None)
    doc, post = gui_setup.to_optionform(rows, NEXT_MODE, kind, obj=obj)
    fields = [f for f in doc["fields"] if post.get(f["key"]) == "answers"]
    carried = _next_carried(loads(defaults["record"]))
    for f in fields:
        line = f["default"].get("line") or ""
        if f["key"] in carried and line.startswith("Default ") and " · " in line and not line.endswith(" · yours"):
            f["default"] = {**f["default"], "line": line.rsplit(" · ", 1)[0] + " · " + NEXT_FROM_PARENT}
    used = {f["section"] for f in fields}
    doc.update(fields=handoff + fields, sections=sections + [s for s in doc["sections"] if s["id"] in used],
               values={f["key"]: f["default"]["value"] for f in handoff + fields})
    out.update(optionform=doc, post={f["key"]: "answers" for f in fields}, form=rows,
               piped=[str(q.get("answer") if q.get("answer") is not None else "") for q in base["questions"]],
               preview=base["deck"], preview_name=base["deck_name"])
    if answers:
        argv = [a for a in out["argv"] if a != "--batch"]
        out.update(argv=argv, command="mace " + " ".join(shlex.quote(a) for a in argv))
    out["problems"] = [x for x in gui_setup.problems_from(base["log"] or "", row_words=True)
                       if not x["message"].startswith(gui_setup.PIPED_ANSWERS_NOTE)]
    if base["code"] or base["deck"] is None:
        out["refusal"] = gui_setup.refusal(base["log"] or "") or base["refused"] or out["refusal"]
    return out


def _next_groups(st, out: Mapping[str, Any]) -> Dict[str, str]:
    """kind -> the group sentence of each kind of ``out``'s code that cannot follow the run (``mace next``'s offers'
    ``group``, U-321: the pane's one line per group, U-034 a); a kind without one is not listed."""
    from mace.codes import next as code_next
    try:
        rows = code_next.offers(st.root / out["run"])
    except ValueError:
        return {}
    return {r["kind"]: r["group"] for r in rows
            if r["code"] == out["code"] and r["kind"] and not r["offered"] and r.get("group")}


def _row_not_flag(refusal: Optional[str]) -> Optional[str]:
    """``mace next``'s MD supercell stop with the row's sentence (``MD_SUPERCELL_ROW``) in place of its flag's tail
    (``next.MD_SUPERCELL_FLAG``, cut by the constant); any other refusal as it is."""
    if not refusal:
        return refusal
    from mace.codes import next as code_next
    flag = next((f for f, key, _ in code_next.HANDOFF_FLAGS if key == "md_supercell"), None)
    tail = code_next.MD_SUPERCELL_FLAG.format(flag=flag) if flag else None
    if not tail or not refusal.endswith(tail):
        return refusal
    return refusal[:-len(tail)] + ". " + MD_SUPERCELL_ROW.format(label=HANDOFF_ROWS["md_supercell"])


def _next_env(run: Path) -> Dict[str, str]:
    """The child's environment: ``clirun.cli_env()`` with the folder file the run's folder reads pinned (or "none"),
    so a preview in the system's temporary folder reads what ``mace next`` run in the run's folder reads."""
    from mace.utils import folder_settings
    from . import clirun
    env = clirun.cli_env()
    found = folder_settings.find(run.parent)
    env[folder_settings.ENV] = str(found) if found is not None else "none"
    return env


#: the decks a parent record can sit beside (CRYSTAL's inputs)
RECORD_DECKS = (".d12", ".d3")


def record_moves(st, stage: Path, out_dir: Path, names: Optional[Dict[str, str]] = None) -> List[Tuple[Path, Path]]:
    """(staged deck, its place in ``out_dir``) of every deck in ``stage`` with a parent record beside it
    (``<stem>.handoff/handoff.json``), under the name ``names`` gives it (file name -> the name it is written under).
    Every record's place is checked first (``st.check_write``; a ``<stem>.handoff`` there that is a symbolic link or
    not a folder is refused); nothing is written."""
    from mace.codes import parent_run
    moves = []
    for deck in sorted(x for x in stage.iterdir() if x.is_file() and not x.is_symlink()):
        rec = parent_run.record_path(deck)
        if deck.suffix.lower() not in RECORD_DECKS or rec.parent.is_symlink() or not rec.is_file():
            continue
        target = out_dir / (names or {}).get(deck.name, deck.name)
        dest = parent_run.record_path(target)
        st.check_write(dest)
        if dest.parent.is_symlink() or (dest.parent.exists() and not dest.parent.is_dir()):
            raise PermissionError(f"{st.rel_new(dest.parent)} is not a folder; nothing written")
        if dest.is_dir():
            raise PermissionError(f"{st.rel_new(dest)} is a folder; not overwritten")
        moves.append((deck, target))
    return moves


def move_records(st, stage: Path, out_dir: Path, names: Optional[Dict[str, str]] = None,
                 moves: Optional[List[Tuple[Path, Path]]] = None) -> List[Path]:
    """The parent record of each deck in ``stage`` moved into ``out_dir`` beside the deck's name there
    (``record_moves``, every place checked before anything is written; ``moves``: the ones already checked): written
    by ``parent_run.copy_record`` (``parent.path`` named from ``out_dir``), the staged record removed. Returns the
    records written."""
    from mace.codes import parent_run
    done = []
    for deck, target in (record_moves(st, stage, out_dir, names) if moves is None else moves):
        made = parent_run.copy_record(deck, target)
        if made is None:
            continue
        src = parent_run.record_path(deck)
        src.unlink()
        try:
            src.parent.rmdir()                   # its folder, when the record was all it held
        except OSError:
            pass
        done.append(made)
    return done


def next_run(ctx, st, cmd: Dict[str, Any], child: List[str], stage: Path,
             rules: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """``mace next`` (``next_deck``'s ``child`` argv) run in ``stage``: {code (the exit status), deck (the deck it
    wrote, a path in ``stage``, or None), refused (its refusal, the run named as in the command), log}. ``rules``:
    ``child`` (``driven``) asks its questions and the answer driver answers them by these rules with Setup's known
    questions of ``NEXT_MODE`` (its files in a folder of their own, so ``stage`` holds only what mace next wrote); the
    answer also holds the transcript's {questions, error}."""
    import json
    from mace import codes
    from . import clirun
    run = st.root / cmd["run"]
    backend = codes.get(cmd["code"])
    ctx.progress(0.2, f"Running {cmd['command']}")
    argv, side, tr = clirun.mace_argv("--no-banner", *child), None, None
    if rules is not None:
        from . import setup as gui_setup
        side = Path(tempfile.mkdtemp(prefix="mace-next-rules-"))
        (side / "rules.json").write_text(json.dumps({"rules": rules, "known": gui_setup.known_questions(NEXT_MODE),
                                                     "max_prompts": 400}))
        argv = clirun.driver_argv(side / "rules.json", side / "transcript.json", "--no-banner", *child)
    try:
        r = clirun.run(argv, stage, ctx, timeout=600, env=_next_env(run))
        if side is not None:
            try:
                tr = json.loads((side / "transcript.json").read_text())
            except (OSError, ValueError):
                tr = {"questions": [], "error": "no transcript"}
    finally:
        if side is not None:
            shutil.rmtree(side, ignore_errors=True)
    deck = None
    if r.returncode == 0:
        for p in sorted(x for x in stage.iterdir() if x.is_file() and not x.is_symlink()):
            if backend.claims_input(p, p.read_text(encoding="utf-8", errors="replace")[:codes.INPUT_TEXT_CAP]):
                deck = p
                break
    log = r.log.replace(str(stage) + os.sep, "").replace(str(stage), ".")
    log = log.replace(str(run.parent) + os.sep, "").replace(str(st.root) + os.sep, "")
    refused = (r.stderr.strip() or r.stdout.strip()).replace(str(run), cmd["run"]) if r.returncode else ""
    out = {"code": r.returncode, "deck": deck, "refused": refused, "log": log}
    if tr is not None:
        out.update(questions=tr.get("questions") or [], error=tr.get("error"))
    return out


def next_targets(stage: Path, out_dir: Path) -> List[Tuple[Path, Path]]:
    """(staged file, its place in ``out_dir``) of everything ``mace next`` wrote into ``stage``: the deck and the files
    of its ``<job>.handoff/`` folder."""
    subs = sorted(x for x in stage.iterdir() if x.is_dir() and not x.is_symlink())
    files = [x for x in sorted(stage.iterdir()) if x.is_file() and not x.is_symlink()]
    files += [y for s in subs for y in sorted(s.iterdir()) if y.is_file() and not y.is_symlink()]
    return [(x, out_dir / x.relative_to(stage)) for x in files]


def next_move(st, stage: Path, out_dir: Path, replaced: str, created: str, route: str) -> Tuple[List[str], List[str]]:
    """The files ``mace next`` wrote into ``stage`` moved into ``out_dir`` under Setup's rules (``server._move_staged``,
    replacing: the caller has checked or confirmed the existing ones): the deck's ``<job>.handoff/`` folder, its record
    naming the parent from ``out_dir`` (``move_records``), then the deck. (written, backups) from the root."""
    from . import server
    written: List[str] = [st.rel_new(p) for p in move_records(st, stage, out_dir)]
    backups: List[str] = []
    for s in sorted(x for x in stage.iterdir() if x.is_dir() and not x.is_symlink()):
        st.check_write(out_dir / s.name / "x.json")
        (out_dir / s.name).mkdir(exist_ok=True)
        w, b = server._move_staged(st, s, out_dir / s.name, overwrite=True, replaced=replaced, created=created,
                                   route=route)
        written += w
        backups += b
    w, b = server._move_staged(st, stage, out_dir, overwrite=True, replaced=replaced, created=created, route=route)
    return w + written, b + backups


@_mapped
def next_write_route(handler, body: Dict[str, Any]):
    """POST setup/next/write: ``next_deck``'s command run as a task in a private folder inside the run's folder, its
    new files (the deck, its ``<job>.handoff/`` folder) moved there under Setup's rules (``next_move``); ``preview``:
    in a private folder of the system's temporary folder, the deck's text, nothing moved. A refusal of ``mace next``
    moves nothing; without ``overwrite`` an existing file is refused before anything moves. ``answers`` (the pane's
    form, ``next_form``) for a default code of the legacy schema: the same command asking its questions, answered by
    them (``next_run``'s ``rules``), the deck ``mace next`` writes with those answers typed; none: the command as it is
    printed, with --batch."""
    from mace import codes
    from . import server, setup as gui_setup, tasks as gui_tasks
    st = handler.state
    try:
        cmd = next_deck(st, body)
    except ValueError as exc:
        return handler._error(400, str(exc))
    child, driven = cmd.pop("child"), cmd.pop("driven")
    answers = body.get("answers") if isinstance(body.get("answers"), Mapping) else {}
    rules = None
    if answers and codes.get(cmd["code"]).capabilities.schema == "legacy":
        answers = gui_setup.retired_question_answers(NEXT_MODE, cmd["calc_type"], dict(answers))
        child, rules = driven, gui_setup.answer_rules(NEXT_MODE, answers)
        cmd["argv"] = [a for a in cmd["argv"] if a != "--batch"]
        cmd["command"] = "mace " + " ".join(shlex.quote(a) for a in cmd["argv"])
    out_dir = (st.root / cmd["run"]).parent
    overwrite = bool(body.get("overwrite"))
    preview = bool(body.get("preview"))
    if not preview:
        st.check_write(out_dir / "x.json")
        if out_dir.is_symlink():
            raise PermissionError(f"{st.rel_new(out_dir)} is a symbolic link; nothing written")

    def job(ctx):
        stage = Path(tempfile.mkdtemp(prefix=".mace-input-", dir=None if preview else str(out_dir)))
        written: List[str] = []
        backups: List[str] = []
        text = name = made = None
        try:
            r = next_run(ctx, st, cmd, child, stage, rules=rules)
            if r.get("error"):                       # a question no rule knows: nothing written
                r = {**r, "deck": None, "code": r["code"] or 2,
                     "refused": NEXT_UNKNOWN.format(error=r["error"], command=cmd["command"])}
            deck = r["deck"]
            if deck is not None and preview:
                text, name = deck.read_text(encoding="utf-8", errors="replace"), deck.name
            elif deck is not None:
                if not overwrite:
                    for _, target in next_targets(stage, out_dir):
                        if target.exists():
                            raise gui_setup.SetupError(f"{st.rel_new(target)} already exists (tick overwrite to "
                                                       "replace it)")
                written, backups = next_move(st, stage, out_dir, "Write input replaced the file",
                                             "Write input created the file", "code_setup")
                made = st.rel_new(out_dir / deck.name)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        return {**cmd, "written": written, "backups": backups, "code": r["code"], "input": made,
                "preview": text, "preview_name": name, "refused": r["refused"], "log": r["log"][-4000:]}
    t = server.cli_task(st, "deck", f"{'Preview' if preview else 'Write'} input: {cmd['command']}", job,
                        client=handler.headers.get("X-Mace-Client"))
    return gui_tasks.answer(handler, st.tasks, t, float(body.get("wait", 0.3)) if _num(body.get("wait")) else 0.3)


# ------------------------------------------------------------------------------------------- the options file
#: the Options file section's refusals (Setup's own words; the file's own refusals are the CLI's)
NO_NAME = "name the options file: a file name in the CIF's folder (letters, digits, . _ -)"
OPTIONS_EXIST = "{name} exists: tick Overwrite to replace it"


@_mapped
def options_route(handler, body: Dict[str, Any]):
    """POST setup/code/options (U14): the code pane's Options file (JSON) section, one format with ``mace convert
    --code``. ``action`` ``view``: the file ``--save-options`` writes for this form (``options_of``: the form's
    command read back by the CLI's own parser); ``save``: that file, written in the CIF's folder as ``name``
    (default ``<code>_options.json``, the file ``--batch`` reads; ``overwrite`` to replace one); ``load``: the file
    ``name`` read as ``--options-file`` reads it (``cli._typed``: its refusals are the CLI's), as the form's
    selection and values; ``methods``: the code's method list for Settings › Calculation defaults (``code``), the
    default first."""
    from mace.codes import cli
    st = handler.state
    action = body.get("action")
    try:
        if action == "methods":
            return handler._json(method_list(str(body.get("code") or "")))
        if action not in ("view", "save", "load"):
            raise ValueError("action is view, save, load or methods")
        ans = resolve(st, body)
        if action == "load":
            return handler._json(load_options(st, ans, _options_path(st, body, ans, must_exist=True)))
        if ans.cif is None or ans.atoms is None:
            return handler._error(400, ans.note or NO_CIF)
        if ans.grayed:                  # a grayed row's value is in no options file
            return handler._error(400, ans.grayed[0])
        data = options_of(st, ans)
        text = cli.options_text(data)
        name = _options_name(body, ans)
        if action == "view":
            return handler._json({"text": text, "data": data, "name": name})
        path = _options_path(st, body, ans)
        if path.exists() and not body.get("overwrite"):
            return handler._error(409, OPTIONS_EXIST.format(name=path.name))
        st.check_write(path)
        path.write_text(text, encoding="utf-8")
        return handler._json({"text": text, "data": data, "name": name, "written": st.rel(path)})
    except cli._Refused as exc:
        return handler._error(400, str(exc))


def options_of(st, ans: Answer) -> Dict[str, Any]:
    """The options file ``mace convert --code <code> --batch <this form's command> --save-options`` writes: the
    form's command (``command``) read back by the CLI's own parser and ``cli._typed``, with the CLI's axes (the
    calculation, the dimensionality, a model code's model), through ``cli.options_data``."""
    from mace import codes
    from mace.codes import cli
    sel = ans.sel
    backend = codes.get(sel.code)
    parser, found, model_dest = cli._parser(sel.code, backend, sel.calc_type, cli._method_class(backend))
    try:
        ns = parser.parse_args(command(st, ans)["argv"][1:])
    except SystemExit:                                  # argparse's own refusal: the command line is the reason
        raise ValueError("mace convert --code %s cannot read this form's command" % sel.code)
    cli._magnetic_word(ns)              # --magnetic-order not-set taken off before the codec, as mace convert does
    typed = cli._typed(ns, found, None)
    typed.pop("calc_type", None)
    method = (getattr(ns, model_dest) or ans.model) if model_dest else None
    detected_n = sum(ans.detected) if ans.detected else None
    n = cli.saved_dimensionality(sel.dimensionality if sel.dimensionality is not None else detected_n, detected_n,
                                 getattr(ns, "dimensionality", None))       # the CLI's rule (U-304)
    data = cli.options_data(sel.code, sel.calc_type, n, method, typed)
    argv = _rejoin_argv(ans)           # a CIF's rejoin values that are not MACE's own: the options file's keys, as
    for flag, value in zip(argv[::2], argv[1::2]):       # --save-options keeps them (Batch Setup's template too)
        data["values"][flag[2:].replace("-", "_")] = value if flag == "--rejoin" else float(value)
    return data


def _options_name(body: Dict[str, Any], ans: Answer) -> str:
    """The file name the section reads or writes: ``name``, else ``<code>_options.json``; a plain file name."""
    from mace.codes import cli
    from mace.utils import folder_settings
    name = body.get("name") or cli.OPTIONS_FILE.format(code=ans.sel.code)
    if not isinstance(name, str) or folder_settings.check_value("setup.options_file_name", name) is not None:
        raise ValueError(NO_NAME)
    return name


def _options_path(st, body: Dict[str, Any], ans: Answer, must_exist: bool = False) -> Path:
    """The options file ``name`` in the CIF's folder (the folder ``--batch`` runs in), else in the served folder."""
    folder = ans.cif.parent if ans.cif is not None else st.root
    return st.resolve(st.rel_new(folder / _options_name(body, ans)), must_exist=must_exist)


def load_options(st, ans: Answer, path: Path) -> Dict[str, Any]:
    """An options file as the form takes it: ``selection`` (its calculation, dimensionality and model) and
    ``values`` (the GUI's JSON values), read as ``mace convert --code <code> --batch --options-file`` reads it
    (``cli._typed``: a key the code does not know is "<file>: unknown setting <key>"), and
    ``rows`` (each value's label and text, shown "· from <file>")."""
    import argparse
    from mace import codes
    from mace.codes import cli, schema
    sel = ans.sel
    backend = codes.get(sel.code)
    saved = cli.read_options(path, path.name)           # the CLI's one check and texts, the file by its name
    calc_type = saved.get("calc_type") or sel.calc_type
    mc = cli._method_class(backend)
    found = cli.specs(sel.code, calc_type, method_class=mc)
    values = cli._typed(argparse.Namespace(code=sel.code), found, path)
    values.pop("calc_type", None)
    by_key = {s.key: s for s in found}

    def shown(k, v):
        spec = by_key[k]
        listed = (schema._offered_choices(spec, values, None, sel.code)
                  if spec.type in ("choice", "dynamic_choice") else ())
        if spec.type in ("choice", "dynamic_choice"):
            return schema._display(spec, v, sel.code, listed)
        return schema._labels().fmt_value(spec, v, sel.code)          # with its unit, as the field shows it
    rows = [{"key": k, "label": schema._text(by_key[k], sel.code), "display": shown(k, v)} for k, v in values.items()]
    model = saved.get("method") if cli._models(backend, mc) else None
    if model:
        rows.insert(0, {"key": "method", "label": cli._model_text(mc).capitalize(), "display": model})
    selection = {"calc_type": calc_type, "dimensionality": saved.get("dimensionality"), "method": model}
    return {"file": st.rel(path), "name": path.name, "selection": selection,
            "values": {k: schema._surface(by_key[k], v, "gui") for k, v in values.items()}, "rows": rows}


def method_list(code: str) -> Dict[str, Any]:
    """Settings › Calculation defaults' list for ``code`` (QE's functionals, LAMMPS's force fields: what
    ``cli.setting_choice`` takes) for the default calculation, MACE's default first: ``{"code", "default",
    "choices": [{"value", "label"}]}``; a code without a method default gets an empty list."""
    from mace import codes
    from mace.codes import cli, schema
    from mace.core.selection import PartialSelection
    from mace.utils.folder_settings import CODE_SETUP_ENV
    if code not in CODE_SETUP_ENV:
        return {"code": code, "default": None, "choices": []}
    backend = codes.get(code)
    kinds = cli._calc_types(backend)
    calc = cli.DEFAULT_CALC if cli.DEFAULT_CALC in kinds else kinds[0]
    mc = cli._method_class(backend)
    default = default_method(PartialSelection(code=code, calc_type=calc))
    found = cli.specs(code, calc, method_class=mc)
    spec = next((s for s in found if s.key == cli.method_dest(found, None)), None)
    if spec is None:                                 # a code whose method is its model
        items = [(m, m) for m in cli._models(backend, mc)]
    else:
        items = [(c.value, c.label) for c in schema._offered_choices(spec, {}, None, code) if c.offered]
    items = sorted(items, key=lambda x: x[0] != default)        # the default first, the list's order kept
    return {"code": code, "default": default,
            "choices": [{"value": v, "label": lab} for v, lab in items
                        if cli.setting_choice(code, backend, calc, mc, v) is not None]}


def features_route(handler, query):
    """GET setup/code/features (round 229; CODES §11 beside J5): what this build of ``code`` runs, for the Code row's
    "What This Build Runs…" popover: the document ``mace codes CODE --json`` prints (``listing.feature_doc``, the
    rows of ``versions.feature_rows``), with the code's name as the Code menu shows it (``label``) and the line
    ``mace codes CODE`` prints under its versions (``note``, empty when it prints none). ``path`` as ``setup/codes``
    takes it: a finished run's document is read in the context ``resolve`` builds for it (the parent run's banner
    version, ``versions.run_parents``), so the popover and the version note beside it agree. Read only; an unknown
    code is refused with ``mace codes CODE``'s words."""
    from mace import codes
    from mace.codes import base, listing, versions
    from mace.utils import ui
    asked = str(handler._q(query, "code") or "")
    code, known = asked.strip().lower(), codes.names()
    if code not in known:
        near = ui.nearest(code, known)
        return handler._error(400, "unknown code %r. %s." % (asked, ("Nearest: " + ", ".join(near)) if near else
                                                            ("Codes: " + ", ".join(known))))
    run = None
    if handler._q(query, "path"):
        cif, _ = _cif(handler.state, {"path": handler._q(query, "path")})
        run = cif if _is_run(cif) else None
    ctx = versions.offer_context(parents=versions.run_parents(code, [run] if run is not None else ()))
    doc = listing.feature_doc(code, ctx)
    try:
        backend = codes.get(code)
    except codes.CodeUnavailable as exc:
        note = exc.reason
    else:
        table = backend.capabilities.versions
        if not doc["rows"]:
            note = listing.NO_TABLE % codes.entry(code).label
        elif doc["installed"] is None:
            note = listing.NO_VERSION
        elif base._key(backend, doc["installed"]) == base._key(backend, table.reference):
            note = listing.IS_REFERENCE
        else:
            note = ""
    return handler._json({**doc, "label": codes.entry(code).display_name, "note": note})


def _rebase_parent(stage: Path, out_dir: Path) -> None:
    """A follow-up's record names its parent relative to the folder it was written in (``run.parent.path``): the
    staged files move from ``stage`` to ``out_dir``, so the path is made relative to ``out_dir`` before the move."""
    import json
    from mace.core.identity import canonical_json
    for side in stage.glob("*.mace.json"):
        try:
            data = json.loads(side.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        parent = (data.get("run") or {}).get("parent") if isinstance(data, dict) else None
        if not isinstance(parent, dict) or not isinstance(parent.get("path"), str):
            continue
        target = os.path.normpath(os.path.join(str(stage), parent["path"]))
        parent["path"] = Path(os.path.relpath(target, str(out_dir))).as_posix()
        side.write_text(canonical_json(data) + "\n", encoding="utf-8")


def _child_env(body: Dict[str, Any], code: Optional[str]) -> Optional[Dict[str, str]]:
    """The CLI child's environment when the page sent its method default: ``clirun.cli_env()`` with that value as
    the code's variable (blank: MACE's own), so the child reads the page's value, never the server's variables or
    the folder file (M6); None (the default environment) when the page sent none."""
    from mace.utils.folder_settings import CODE_SETUP_ENV
    from . import clirun
    sent, value = setting_sent(body, code)
    if not sent:
        return None
    env = clirun.cli_env()
    env[CODE_SETUP_ENV[code][1]] = value
    return env


def _preview(ctx, st, cmd, argv, env=None) -> Dict[str, Any]:
    """Preview (UX-4b §1.4): the same command in a private folder of the system's temporary folder (never in the
    served folder, so a read-only folder previews and its listing never changes); the written input's text, nothing
    moved."""
    from . import clirun
    from .filekind import beside_input
    stage = Path(tempfile.mkdtemp(prefix=".mace-input-"))
    text, name, also, pseudo = None, None, [], None
    try:
        ctx.progress(0.2, f"Running {cmd['command']}")
        r = clirun.run(clirun.mace_argv("--no-banner", *argv), stage, ctx, timeout=600, env=env)
        if r.returncode == 0:
            files = sorted(x for x in stage.rglob("*") if x.is_file())
            for p in files:
                if claimed_input(p) is not None:
                    text, name = p.read_text(encoding="utf-8", errors="replace"), p.relative_to(stage).as_posix()
                    break
            # the files the Explorer lists beside the input (a LAMMPS data file, LIV-SPEC D5): named with their size
            names = {p.name for p in files}
            also = ["%s (%s)" % (p.relative_to(stage).as_posix(), _size_text(p.stat().st_size))
                    for p in files if beside_input(p.name, names)]
            pseudo = _pseudo_of(files)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    log = r.log.replace(str(stage) + os.sep, "").replace(str(stage), ".").replace(str(st.root) + os.sep, "")
    head, notes = _preview_notes(log, pseudo, str(st.root) + os.sep)
    return {**cmd, "written": [], "backups": [], "code": r.returncode, "input": None,
            "preview": text if r.returncode == 0 else None, "preview_name": name,
            "preview_also": ("also writes " + ", ".join(also)) if also and r.returncode == 0 else "",
            "preview_head": head if r.returncode == 0 else "", "notes": notes,
            "refused": (r.stderr.strip() or r.stdout.strip()) if r.returncode else "", "log": log[-4000:]}


#: the previewed input's pseudopotential line (U-016 i), from its run record's family
PSEUDO_HEAD = "Pseudopotentials: {name}"


def _pseudo_of(files) -> Optional[Mapping[str, Any]]:
    """The pseudopotential part (``run.pseudo``) of the run record among ``files``, else None."""
    import json
    for p in files:
        if not p.name.endswith(".mace.json"):
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        found = (data.get("run") or {}).get("pseudo") if isinstance(data, dict) else None
        if isinstance(found, Mapping):
            return found
    return None


def _preview_notes(log: str, pseudo: Optional[Mapping[str, Any]], root: str = "") -> Tuple[str, List[str]]:
    """(head, notes) of a previewed input: the run's notes as ``mace convert`` prints them (``cli.NOTE_LINE``), in
    order. A family's first use (U-016 i: the note naming the folder it was unpacked into, with its license) puts the
    family as one line first (``PSEUDO_HEAD``: the run record's label, else its family and version) and that note
    last, under the others; ("", the notes as printed) otherwise. ``root``: the served folder the log's paths are
    shown from (a folder inside it is named from there)."""
    from mace.codes import cli
    lead = cli.NOTE_LINE.format(text="")
    notes = [line[len(lead):] for line in log.splitlines() if line.startswith(lead)]
    folder = str((pseudo or {}).get("folder") or "")
    shown = folder[len(root):] if root and folder.startswith(root) else folder
    first = [n for n in notes if shown and shown in n]
    name = (pseudo or {}).get("label") or " ".join(str(x) for x in ((pseudo or {}).get("family"),
                                                                   (pseudo or {}).get("version")) if x)
    if not first or not name:
        return "", notes
    return PSEUDO_HEAD.format(name=name), [n for n in notes if n not in first] + first


def _size_text(n: int) -> str:
    """A file size as the text document's head line gives it (shell.js renderTextDoc): KB, MB from 1 MiB."""
    return "%.1f MB" % (n / 2 ** 20) if n >= 2 ** 20 else "%d KB" % max(1, round(n / 1024))


def claimed_input(path: Path):
    """The registered code other than the default that claims ``path`` as its input (by content), or None.
    The default code's backend is never built here (``properties_routes._code_of``'s rule)."""
    from mace import codes
    default = codes.code_or_default(None)
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read(codes.INPUT_TEXT_CAP)
    except OSError:
        return None
    for name in codes.names():
        if name == default:
            continue
        try:
            backend = codes.get(name)
        except codes.CodeUnavailable:
            continue
        if backend.claims_input(Path(path), text):
            return backend
    return None


def _num(v) -> bool:
    try:
        return 0 <= float(v) <= 600
    except (TypeError, ValueError):
        return False
