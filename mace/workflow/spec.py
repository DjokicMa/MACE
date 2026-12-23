"""Workflow specs: a whole workflow, with per-step settings, as one JSON file.

The GUI's workflow builder writes a spec; the CLI turns it into the plan
today's code writes (``mace workflow --spec SPEC --write-plan``) and launches
it (``mace submit --progress-plan PLAN`` for decks, ``mace workflow
--execute PLAN`` for CIFs). The GUI never writes plans, scripts or decks.

Format (version 1)::

    {"version": 1,
     "label": "perovskites-b3lyp",                       # optional
     "inputs": {"type": "cif" | "d12",
                "files": ["inputs/A.cif", ...]           # or "directory": "inputs"
               },
     "template": "full_electronic",                      # or
     "sequence": ["OPT", "SP", "BAND", "DOSS"],
     "steps": {                                          # all optional
       "OPT_1": {"settings_file": "opt.json", "resources": {"ntasks": 32}},
       "SP_2":  {"overrides": {"method_modifications": {"new_functional": "HSE06"}}},
       "BAND_3": {"settings_file": "band.json", "resources": {"memory": "48G"}},
       "SP2_5": {"overrides": {"soc": true, "soc_ecp": "inpsoc", "smear": 0.005}}},
     "execution": {"max_jobs": 100, "walltime": "2:00:00",
                   "auto_progression": true,
                   "job_arrays": {"first_step": true, "max_running": 20}}}

A CIF in ``files`` may be ``{"file": "B/NiO.cif", "name": "NiO_B"}``: the name it
runs under. Two CIFs of one name (``A/NiO.cif``, ``B/NiO.cif``) each run under
the name with its folder added (``NiO_A``, ``NiO_B``; mace.core.names).

Relative paths are relative to the spec file. A step without settings is the
template's step exactly: the plan, job scripts and decks are byte for byte
what ``mace submit --progress TEMPLATE`` / ``mace workflow --quick-start``
write (d12 follow-ups inherit their parent's settings, as always).

``settings_file`` is a Calculation Setup JSON: the cif2d12 options of the
first step of a CIF start (the plan's cif_conversion_config), else the
opt2d12 / opt2d3 config the engine passes to the generator
(``expert_config_file``; copied to ``workflow_configs/spec_<id>/``).
``overrides`` are merged into the step's plan entry; only keys the engine
reads are accepted, and not next to a ``settings_file`` (the engine
generates such a step from that file alone), except on a CIF start's first
step, whose overrides are merged into the conversion settings. ``resources`` set the step's job script.

Spin-orbit coupling is a setting of SP steps only (CRYSTAL23 runs a
two-component SCF as a single point, manual p. 166): the overrides ``soc``
(true, or false for a scalar step after a SOC parent), ``soc_ecp`` (inpsoc |
stutsc), ``soc_basis`` (pob-tzvp-rev2-soc), ``soc_guess`` (guesspso |
guesspnoso), ``smear`` (hartree) and ``soc_fmixing`` (the SOC deck's
FMIXING, 0-100), the keys of opt2d12's settings file,
checked as opt2d12 checks them. On a CIF start's first SP step they go into
the conversion settings (mace convert writes the SOC deck; no ``soc_guess``,
a CIF has no parent run). On any other step they are refused, with the
reason. A step that cannot start from a SOC run (soc_plan_problems) is
named in the check's ``warnings`` and by ``--write-plan``.

A TRANSPORT step's relaxation time (BOLTZTRA's RELAXTIM) is its override
``relaxation_time``: ``default`` (CRYSTAL's 10 fs), a number of fs, or
``auto``: from deformation potentials, computed by a TAU step before it
(mace/workflow/tau_step.py). ``auto`` puts a TAU step right before the
TRANSPORT step when the sequence has none (the steps after it move up one
key: ``TRANSPORT_5`` is then ``TRANSPORT_6``). A TAU step's overrides are its
options: ``axes`` (auto | [x, y, z]), ``strains``, ``carrier`` (auto |
electron | hole), ``m_star`` (auto | m_e), ``strict``, ``fallback_fs`` and
``temperature``; its resources default to the SP's, with 1.5x its walltime.

ELASTIC, EOS, QHA and CPHF steps (after an OPT or SP; nothing is built from
them) are opt2d12's module decks at the geometry and method of the OPT before
them (the SP's without one). Their override is ``elastic_settings``: the
module block as ``mace opt2d12 --elastic-settings`` takes it (e.g.
``{"mode": "ELAPIEZO", "numderiv": 5}``; none: CRYSTAL's defaults).

Version 2 lets a step run in another code: ``code`` names it (``crystal``, or
no key, is CRYSTAL), ``options`` holds that code's settings (the keys ``mace
convert --code <code>`` takes; ``method.functional`` and ``method.dispersion``
set the step's method) and ``handoff`` the answers of the edge into the step
(``frame``, ``freq_geometry``, ``md_supercell``, ``dispersion_drop``,
``lammps_supercell``). Every edge between two codes is checked when the spec
is checked; a FREQ after another code's (or an MD run's) geometry gets an OPT
of its own code before it unless ``handoff.freq_geometry`` is ``direct``. A
version 2 spec whose steps are all CRYSTAL is read as version 1, so its plan,
copy and decks are the version 1 ones; a plan with another code's step is
written with ``"plan_version": 2`` and needs MACE 1.1.7 or later.
"""
import copy
import dataclasses
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple, Union

from mace.workflow.common.constants import CALC_TYPES, D3_CALC_TYPES, MODULE_STEP_TYPES, WORKFLOW_TEMPLATES
from mace.core.calc_types import kinds as _kinds
from mace.workflow.tau_step import OPTION_KEYS as TAU_OPTION_KEYS
from mace.workflow.tau_step import TauOptionError, check_options, check_relaxation_time, insert_tau, tau_before

SPEC_VERSION = 1
# the versions this MACE reads: 1, and 2 (a step of another code; written only when a step is not CRYSTAL)
SPEC_VERSIONS = (1, 2)
PLAN_VERSION = 2
D12_TYPES = tuple(k.name for k in _kinds(domains={"electronic"}) if k.stage == "scf")
# A plan's properties steps: opt2d3's types in its order (CRYSTALOptToD3 --calc-type), the calculation kinds and
# Setup's CHARGE and POTENTIAL groups (not kinds; offer() offers them for CRYSTAL). The engine and the executor
# route a plan's properties steps by this one tuple.
PLAN_D3_TYPES = ("BAND", "DOSS", "TRANSPORT", "CHARGE", "POTENTIAL", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP")
D3_TYPES = PLAN_D3_TYPES
# the two Setup groups among them, which depend on what CHARGE+POTENTIAL depends on
PLAN_GROUPS = tuple(t for t in PLAN_D3_TYPES if t not in CALC_TYPES and t not in D3_CALC_TYPES)
# plan step keys the engine reads (engine.py: _build_numbered_calc_config,
# generate_d3_calculation, the FREQ generator)
# spin-orbit coupling: the opt2d12 settings-file keys the engine passes on
# (SP steps only; Crystal_d12/soc_ecp.py checks them)
SOC_KEYS = ("soc", "soc_ecp", "soc_basis", "soc_guess", "smear", "soc_fmixing")
# A later SCF step's other settings are the ones the planner's customization levels set (the plan keys
# the engine passes to CRYSTALOptToD12): the functional (method_modifications), the basis set
# (basis_modifications), SCF tolerances (tolerance_modifications), the rest of the SCF block
# (scf_modifications: MAXCYCLE, FMIXING, mixing method, LEVSHIFT, SMEAR, SPINLOCK, SPIN, PPAN), the DFT grid
# (grid_modifications) and the k-point mesh (kpoint_modifications) on every SCF step, the optimization type
# and OPTGEOM settings on an OPT step, the frequency settings on a FREQ step. A key left out keeps the
# parent's value for each structure. The D3 form and the gCP correction of a step that changes the method
# (dispersion_form, gcp) are step keys, as the planner writes them and the engine reads them.
SCF_STEP_KEYS = ("method_modifications", "basis_modifications", "tolerance_modifications",
                 "scf_modifications", "grid_modifications", "kpoint_modifications", "dispersion_form", "gcp")
OVERRIDE_KEYS = {
    "OPT": ("optimization_settings", "optimization_type") + SCF_STEP_KEYS,
    "SP": SCF_STEP_KEYS + SOC_KEYS,
    "FREQ": ("frequency_settings",) + SCF_STEP_KEYS + ("freq_rod_group",),
    "d3": ("d3_config", "d3_settings"),
    "TAU": TAU_OPTION_KEYS,
}
# opt2d12's modules (ELASTIC, EOS, QHA, CPHF): the module block's settings
# (Crystal_d12/d12_calc_elastic.py); the method, basis set and SCF settings
# are the parent's
OVERRIDE_KEYS.update({t: ("elastic_settings",) for t in MODULE_STEP_TYPES})
# a chain's FREQ and QHA decks: rod group 1 with every atom, or KEEP the group (NewCifToD12.FREQ_ROD_GROUP)
OVERRIDE_KEYS["QHA"] += ("freq_rod_group",)
# TRANSPORT only: default | auto | fs (a TAU step's tau with auto)
RELAXATION_KEY = "relaxation_time"
METHOD_MODIFICATION_KEYS = ("new_functional", "use_dispersion")
BASIS_MODIFICATION_KEYS = ("new_basis", "basis_set_type")
TOLERANCE_KEYS = ("TOLINTEG", "TOLDEE")
RESOURCE_KEYS = ("ntasks", "walltime", "memory", "memory_per_cpu", "account", "account_source", "constraint",
                 "partition", "exclude")
# another code's step gets its resources as mace submit's job size and placement (F456-164); its job script takes
# the site's account, so "no account line" cannot be asked of it
CODE_NO_ACCOUNT = ("steps.{key}.resources: a {label} step's job script takes the account the site gives (none when "
                   "the site sets none) and cannot be told to write no account line; leave account_source out, or "
                   "name the account")
# code: the step's calculation code; in a version 1 spec only the default code (CRYSTAL) is accepted,
# and it is not copied into the plan (an absent key means the same code)
STEP_KEYS = ("settings_file", "overrides", "resources", "note", "code")
# a version 2 step also takes another code's settings (options) and its edge's answers (handoff)
V2_STEP_KEYS = STEP_KEYS + ("options", "handoff")
HANDOFF_KEYS = ("frame", "freq_geometry", "md_supercell", "dispersion_drop", "lammps_supercell")
# the method of another code's step, given in its options (the user's method for the step)
METHOD_MIRRORS = ("method.functional", "method.dispersion")
# how a CIF start's first step joins atoms across a cell boundary (mace convert's --rejoin, --rejoin-margin): in a
# CRYSTAL step's overrides or another code's options, read where the CIF is read (cli.REJOIN_VALUES)
REJOIN_KEYS = ("rejoin", "rejoin_margin")
REJOIN_NOT_HERE = "steps.{key}.{where}.{k}: read where the CIF is read, so only on a CIF start's first step"
# the kinds another code's first step of a CIF start may be (it starts from the structure)
STRUCTURE_START_KINDS = ("OPT", "SP", "MD")
# the texts of a version 2 spec (the mixed-code contract's strings S1-S9, S11)
NEEDS_V2 = 'steps.{key}: code {name} needs a version 2 spec ("version": 2)'
KEY_NEEDS_V2 = 'steps.{key}.{k} needs a version 2 spec ("version": 2)'
DECK_START_CODE = "steps.{key}: a d12 start runs its decks in CRYSTAL, so its first step's code is crystal"
CIF_START_CODE = "a CIF start begins with a step its code runs from a structure ({kinds})"
HANDOFF_NOT_HERE = "steps.{key}.handoff.{k} does not apply here: {why}"
HANDOFF_WHY = {"frame": "the step before is not an MD run",
               "md_supercell": "the step before is not a LAMMPS run",
               "freq_geometry": "this step is not a FREQ after another code or an MD run",
               "dispersion_drop": "this edge stays in one code",
               "lammps_supercell": "this edge is not LAMMPS to LAMMPS"}
OPTIONS_ON_CRYSTAL = "steps.{key}.options: CRYSTAL steps take settings_file or overrides"
SETTINGS_IN_OPTIONS = "steps.{key}.{k}: a {label} step takes its settings in options"
SUPERCELL_UNANSWERED = ("steps.{key}: {question}; set steps.{key}.handoff.md_supercell to use or stop "
                        "(mace workflow --md-supercell)")
EDGE_FIX = ". Fix: add {fix} before {key}"


def edge_refusal(key: str, refusal: Any) -> str:
    """The line of a refused edge: "steps.<key>: <reason>", and EDGE_FIX after it when the refusal names its fix
    (the reason's own closing period trimmed, so the two read as two sentences)."""
    if not refusal.fix:
        return f"steps.{key}: {refusal.reason}"
    return f"steps.{key}: {str(refusal.reason).rstrip('.')}" + EDGE_FIX.format(fix=refusal.fix, key=key)


def code_name(code: str) -> str:
    """A code's name in prose ("CRYSTAL", "Quantum ESPRESSO", "LAMMPS"): its product name, without the release number of
    a product named by its family and release ("CRYSTAL23")."""
    from mace import codes
    e = codes.entry(code)
    release = e.display_name[len(e.label):]
    return e.label if e.display_name.startswith(e.label) and release.isdigit() else e.display_name


def edge_line(spec: Dict[str, Any], key: str, edge: Dict[str, Any]) -> str:
    """The check's line for one edge of edge_verdicts: "<parent> (<code>) → <key> (<code>): <what it hands on>"
    (geometry only, or geometry and method with what is not carried; an MD parent's frame; the supercell answer)."""
    v = edge["verdict"]
    said = ["geometry only" if v.status == "geometry_only" else "geometry and method"]
    if _base(edge["parent"].rsplit("_", 1)[0]) == "MD":
        rule = str(((spec["steps"].get(key) or {}).get("handoff") or {}).get("frame") or "representative")
        said.append(f"{rule} frame" if rule in ("last", "representative") else f"frame {rule}")
    for a in v.asks:
        if a.id in ("md_supercell", "lammps_supercell") and a.answered:
            said.append("supercell used" if a.answered == "use" else "stops at the supercell")
    if v.status != "geometry_only" and v.not_carried:
        said.append("not carried: " + ", ".join(v.not_carried))
    return (f"{edge['parent']} ({code_name(edge['parent_code'])}) → {key} ({code_name(edge['child'].code)}): "
            + ", ".join(said))


#: a TAU step inside a sampled-frame branch: its strained runs and its fit are grouped per material, not per branch
#: (the plan check refuses it here; the engine's run-time guard says the same)
BRANCH_TAU_NOT_RUN = ("a TAU step inside a sampled-frame branch is not run: its strained runs are grouped per material, "
                      "not per branch; give the step before the branch one frame (handoff.frame) instead of sample:K")
OTHER_KINDS = ", or a kind the step's code runs"
EXECUTION_KEYS = ("max_jobs", "walltime", "auto_progression", "job_arrays", "guessp_restart")
#: a workflow file takes ``inputs.magnetic`` and runs several magnetic orderings of a structure (MAG-SPEC §12.2)
MAGNETIC_INPUTS = True
TOP_KEYS =("version", "label", "inputs", "template", "sequence", "steps", "execution", "description")
LABEL_RE = re.compile(r"^[A-Za-z0-9._+-]{1,64}$")
WALLTIME_RE = re.compile(r"^(\d+-)?\d{1,3}(:\d{2}){0,2}$")
MEMORY_RE = re.compile(r"^\d+(\.\d+)?[KMGT]?B?$", re.I)
NAME_RE = re.compile(r"^[A-Za-z0-9._,\-\[\]&|()!*]{1,256}$")
STEP_TYPE_RE = re.compile(r"^(OPT|SP)(\d+)$")


class SpecError(ValueError):
    """The spec cannot be used; the message says why (nothing was written)."""


# ------------------------------------------------------------------ load
def load_spec(path: Union[str, Path], flags: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Read and validate a spec file; returns the normalized spec (absolute
    paths, ``sequence`` filled in from ``template``). ``flags`` are the
    command line's step keys (``fill_flags``), filled in before the check;
    their notes are the spec's ``_flag_notes``."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text())
    except OSError as e:
        raise SpecError(f"cannot read the spec {path}: {e}")
    except ValueError as e:
        raise SpecError(f"{path} is not JSON: {e}")
    notes = fill_flags(raw, flags) if flags else []
    spec = validate_spec(raw, path.resolve().parent)
    spec["_source"] = str(path.resolve())
    if notes:
        spec["_flag_notes"] = notes
    return spec


# the command line's form of a version 2 step's keys (mace workflow --spec): --step-code STEP=CODE fills
# steps.<STEP>.code, each other flag its handoff key on every edge where the key applies (handoff_applies); a
# step's own value always wins
HANDOFF_FLAGS = {"frame": "--frame", "freq_geometry": "--freq-geometry", "md_supercell": "--md-supercell",
                 "dispersion_drop": "--handoff-dispersion-drop", "lammps_supercell": "--lammps-supercell-from"}
NO_SUCH_STEP = "steps.{key}: no such step in this spec (steps: {keys})"
FLAG_FILLS_NOTHING = "{flag} applies to no step of this spec (at each step: {why})"


def fill_flags(raw: Any, flags: Dict[str, Any]) -> List[str]:
    """Fill the command line's step keys into a raw spec (as read from its file) where a step has none:
    ``flags["code"]`` {step key: code}, ``flags["handoff"]`` {handoff key: answer}. The steps are the file's
    own (a template's, before a TAU or an OPT is put in), codes read as ``_declared_code`` reads them, and an
    answer goes on each edge where a hand-written key is accepted (handoff_applies; version 2 only: a version 1
    spec has one code). Returns the notes of the answers that apply to no step; SpecError for a step the spec
    does not have. A spec whose sequence or steps cannot be read is left as it is (its check says why)."""
    if not isinstance(raw, dict):
        return []
    sequence = raw.get("sequence")
    if not isinstance(sequence, list):
        template = raw.get("template")
        sequence = WORKFLOW_TEMPLATES.get(template) if isinstance(template, str) else None
    steps = raw.get("steps") if raw.get("steps") is not None else {}
    if not sequence or not isinstance(steps, dict):
        return []
    sequence = [str(s) for s in sequence]
    keys = [f"{t}_{i + 1}" for i, t in enumerate(sequence)]
    filled = dict(steps)

    def fill(key: str, name: str, value: Any) -> None:
        e = filled.get(key) if filled.get(key) is not None else {}
        if not isinstance(e, dict):
            return
        if name == "code":
            if "code" not in e:
                filled[key] = dict(e, code=value)
            return
        handoff = e.get("handoff") if e.get("handoff") is not None else {}
        if isinstance(handoff, dict) and name not in handoff:
            filled[key] = dict(e, handoff=dict(handoff, **{name: value}))
    for key, code in (flags.get("code") or {}).items():
        if key not in keys:
            raise SpecError(NO_SUCH_STEP.format(key=key, keys=", ".join(keys)))
        fill(key, "code", code)
    notes: List[str] = []
    answers = {k: v for k, v in (flags.get("handoff") or {}).items() if v is not None}
    if answers:
        v2 = raw.get("version") == 2
        applies = handoff_applies(sequence, {k: {"code": _declared_code(v)} for k, v in filled.items()})
        for k, value in answers.items():
            where = [key for key in keys if v2 and applies[key][k]]
            if not where:
                notes.append(FLAG_FILLS_NOTHING.format(flag=HANDOFF_FLAGS[k], why=HANDOFF_WHY[k]))
            for key in where:
                fill(key, k, value)
    if filled != steps:
        raw["steps"] = filled
    return notes


def _is_step_type(t: str) -> bool:
    if t in CALC_TYPES or t in PLAN_GROUPS:
        return True
    m = STEP_TYPE_RE.match(t)
    return bool(m and int(m.group(2)) >= 2)


def step_kind(calc_type: str) -> str:
    base = calc_type.rstrip("0123456789") or calc_type
    return "d3" if base in D3_TYPES else base


def validate_spec(raw: Any, base_dir: Union[str, Path]) -> Dict[str, Any]:
    """Check everything that can be checked without writing anything."""
    base_dir = Path(base_dir)
    if not isinstance(raw, dict):
        raise SpecError("a workflow spec is a JSON object")
    unknown = sorted(set(raw) - set(TOP_KEYS))
    if unknown:
        raise SpecError(f"unknown spec key(s): {', '.join(unknown)} (allowed: {', '.join(TOP_KEYS)})")
    if raw.get("version") not in SPEC_VERSIONS:
        raise SpecError(f"spec version {raw.get('version')!r} is not supported (this MACE reads "
                        f"version {' or '.join(str(v) for v in SPEC_VERSIONS)})")
    v2 = raw.get("version") == 2
    spec: Dict[str, Any] = {"version": 2 if v2 else SPEC_VERSION}
    label = raw.get("label")
    if label is not None and not (isinstance(label, str) and LABEL_RE.match(label)):
        raise SpecError("label: letters, digits and . _ + - only, at most 64 characters")
    spec["label"] = label

    # inputs
    inputs = raw.get("inputs")
    if not isinstance(inputs, dict):
        raise SpecError('inputs: {"type": "cif" or "d12", "files": [...]} or "directory"')
    kind = inputs.get("type")
    if kind not in ("cif", "d12"):
        raise SpecError('inputs.type must be "cif" or "d12"')
    files: List[Path] = []
    given: Dict[Path, str] = {}          # a CIF named in the workflow file: {"file": PATH, "name": NAME}
    magnetic = None                      # inputs.magnetic: a rule, or studies MACE wrote (mace.magnetic.workflow)
    if "magnetic" in inputs:
        from mace.magnetic import workflow as mag_wf
        if not v2:
            raise SpecError(mag_wf.NEEDS_V2)
        if kind != "cif":
            raise SpecError(mag_wf.NOT_CIF)
        try:
            magnetic = mag_wf.parse(inputs["magnetic"], base_dir)
        except mag_wf.Refused as e:
            raise SpecError(str(e))
    studies = (magnetic or {}).get("studies") or []
    if inputs.get("files") is not None:
        if not isinstance(inputs["files"], list) or not (inputs["files"] or studies):
            raise SpecError("inputs.files must be a non-empty list of paths")
        for f in inputs["files"]:
            if not isinstance(f, dict):
                files.append((base_dir / str(f)).resolve())
                continue
            if set(f) - {"file", "name"} or not isinstance(f.get("file"), str) \
                    or not isinstance(f.get("name", ""), str):
                raise SpecError('inputs.files: an entry is a path or {"file": PATH, "name": NAME}')
            if kind != "cif" and "name" in f:
                raise SpecError("inputs.files: a name is given to a CIF; a d12 start lists its decks by path")
            files.append((base_dir / f["file"]).resolve())
            if "name" in f:
                given[files[-1]] = f["name"]
    elif inputs.get("directory") is not None:
        d = (base_dir / str(inputs["directory"])).resolve()
        if not d.is_dir():
            raise SpecError(f"inputs.directory {d} is not a directory")
        files = sorted([*d.glob(f"*.{kind}"), *(d.glob("*.mcif") if kind == "cif" else [])])
    elif not studies:
        raise SpecError("inputs needs files or directory")
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise SpecError(f"input file(s) not found: {', '.join(missing)}")
    wrong = [f.name for f in files if f.suffix.lower() not in ({".cif", ".mcif"} if kind == "cif" else {f".{kind}"})]
    if wrong:
        raise SpecError(f"inputs.type is {kind}, but these are not .{kind} files: {', '.join(wrong)}")
    if not files and not studies:
        raise SpecError(f"no .{kind} files in inputs")
    if len({f for f in files}) != len(files):
        raise SpecError("inputs.files lists a file twice")
    if kind == "d12" and len({f.parent for f in files}) > 1:
        raise SpecError("the decks of a d12 start must be in one folder (they are submitted "
                        "together, from there)")
    spec["inputs"] = {"type": kind, "files": [str(f) for f in files]}
    if magnetic is not None:
        # kept as checked, study paths absolute: the copy beside the plan is read again from another folder
        spec["inputs"]["magnetic"] = dict(magnetic["rule"]) if "rule" in magnetic else {"studies": list(studies)}
    if kind == "cif":
        # every structure file runs under a name of its own, settled before anything is written (mace.core.names):
        # the workflow's first step and its step folders are named by the material, so the key is the name
        from mace.core import names
        # the files of one magnetic study listed as files: that study's orderings, one structure under the study's
        # one name (mace.magnetic.workflow); a study of form 2 is named among the inputs by its material
        listed = []
        if sum(1 for f in files if f.suffix.lower() == ".mcif") > 1:
            from mace.magnetic import workflow as mag_wf
            listed = mag_wf.listed_groups(files)
            if listed and not v2:
                import os
                shown = [Path(os.path.relpath(x, base_dir)).as_posix() for x in listed[0][:2]]
                raise SpecError(mag_wf.LISTED_NEEDS_V2.format(first=shown[0], second=shown[1]))
        try:
            if studies or listed:
                from mace.magnetic import workflow as mag_wf
                run_names = names.plan(list(files) + [Path(f) for f in studies], explicit=given,
                                       named={f: mag_wf.study_material(f) for f in studies} or None,
                                       studies=[p for g in listed for p in g] or None)
            else:
                run_names = names.plan(files, explicit=given)
        except ValueError as e:
            raise SpecError(f"inputs.files: {e}")
        for row in run_names.rows:
            if row.why == names.WHY_USER:
                row.why = names.WHY_WORKFLOW
        if magnetic is not None or listed:
            spec["_magnetic_in"] = {"rule": (magnetic or {}).get("rule"), "studies": list(studies), "listed": listed}
        spec["_names"] = run_names
        if run_names.acted:
            # path -> run name, only when the rule acted (a workflow file without repeated names is as before)
            spec["inputs"]["names"] = {str(f): run_names.by_path[str(f)].run_name for f in files}
            spec["_given"] = {str(f): n for f, n in given.items()}
    else:
        # decks of one name: named apart as structure files are, or, when their calculation types differ, two
        # steps of one material (run as its steps, checked against the sequence below) or not shown to be one
        # (refused); the one rule mace submit --progress applies (manual_progress.deck_inputs)
        from mace.workflow.manual_progress import deck_inputs
        try:
            input_steps = deck_inputs(files)
        except ValueError as e:
            raise SpecError(f"inputs.files: {e}")
        run_names = input_steps.plan
        spec["_names"] = run_names
        if input_steps.steps:
            spec["_steps"] = input_steps
        if run_names.acted:
            spec["inputs"]["names"] = {str(f): run_names.by_path[str(f)].run_name for f in files}

    # sequence
    if raw.get("template") is not None and raw.get("sequence") is not None:
        # the copy an older MACE saved with its plan (spec_<id>/spec.json) holds both: accepted
        # when the sequence is the template's own (a TAU step put in before a TRANSPORT cleared
        # the template, so such a copy names its sequence alone)
        tpl = WORKFLOW_TEMPLATES.get(raw["template"]) if isinstance(raw["template"], str) else None
        if tpl is None or not isinstance(raw["sequence"], list) \
                or [str(s) for s in raw["sequence"]] != list(tpl):
            raise SpecError("give template or sequence, not both")
        raw = {k: v for k, v in raw.items() if k != "sequence"}
    if raw.get("template") is not None:
        if raw["template"] not in WORKFLOW_TEMPLATES:
            raise SpecError(f"unknown template {raw['template']!r} (one of: "
                            f"{', '.join(sorted(WORKFLOW_TEMPLATES))})")
        sequence = list(WORKFLOW_TEMPLATES[raw["template"]])
        spec["template"] = raw["template"]
    else:
        sequence = raw.get("sequence")
        if not isinstance(sequence, list) or not sequence:
            raise SpecError("sequence must be a non-empty list of calculation types")
        sequence = [str(s) for s in sequence]
        steps_given = raw.get("steps") if isinstance(raw.get("steps"), dict) else {}
        # version 2: a kind the step's own code runs (MD in LAMMPS), numbered as the other types
        bad = [s for i, s in enumerate(sequence) if not _is_step_type(s)
               and not (v2 and _other_code_runs(steps_given.get(f"{s}_{i + 1}"), s))]
        if bad:
            raise SpecError(f"unknown calculation type(s) in sequence: {', '.join(bad)} "
                            f"(types: {', '.join(CALC_TYPES)}, or OPT2/SP2/...{OTHER_KINDS if v2 else ''})")
        if len(set(sequence)) != len(sequence):
            raise SpecError("a calculation type appears twice in sequence; number repeats "
                            "(OPT, OPT2, ...)")
        spec["template"] = None
    steps_raw = raw.get("steps") or {}
    # another code's first step is checked with its code (_validate_step: S3, S5)
    other_first = v2 and isinstance(steps_raw, dict) and _declared_code(steps_raw.get(f"{sequence[0]}_1"))
    if kind == "cif" and not other_first and sequence[0] not in ("OPT", "SP"):
        raise SpecError("a CIF start begins with OPT or SP (the CIFs are converted to that deck)")
    inserted: Dict[str, str] = {}
    if isinstance(steps_raw, dict):
        sequence, steps_raw = _insert_tau_steps(sequence, steps_raw)
        if v2:
            before = (list(sequence), steps_raw)          # a reoptimized FREQ is checked as written (decision 4)
            sequence, steps_raw, inserted = _insert_freq_opt_steps(sequence, steps_raw)
            if inserted:
                # the keys a spec writes: its sequence's own, and an inserted OPT's under the key the check names
                okeys = [f"{t}_{m + 1}" for m, t in enumerate(before[0])]
                stray = [k for k in before[1] if k not in okeys and k not in inserted.values()]
                if stray:
                    puts = ", ".join(f"{o}, the OPT MACE puts before {f.rsplit('_', 1)[0]}" for f, o in inserted.items())
                    raise SpecError(f"steps {', '.join(stray)} are not in the sequence (its steps: {', '.join(okeys)}; "
                                    f"and {puts})")
                # the resource fields each inserted OPT took from its FREQ (every one its own entry does not name)
                took = {}
                for f, o in inserted.items():
                    mine = before[1].get(o) if isinstance(before[1].get(o), dict) else {}
                    named = mine.get("resources") if isinstance(mine.get("resources"), dict) else {}
                    res = steps_raw.get(o).get("resources") if isinstance(steps_raw.get(o), dict) else None
                    fields = [k for k in (res if isinstance(res, dict) else {}) if k not in named]
                    if fields:
                        took[o] = {"freq": f, "fields": fields}
        if spec.get("template") and sequence != list(WORKFLOW_TEMPLATES[spec["template"]]):
            spec["template"] = None
    for i, t in enumerate(sequence[1:], 1):
        deps = CALC_TYPES.get("CHARGE+POTENTIAL" if _base(t) in PLAN_GROUPS else t.rstrip("0123456789"),
                              {}).get("depends_on") or []
        # version 2: an MD run gives the next step its geometry, as an OPT does
        if deps and not any((s.rstrip("0123456789") or s) in deps or (v2 and _base(s) == "MD" and "OPT" in deps)
                            for s in sequence[:i]):
            raise SpecError(f"{t} needs one of {', '.join(deps)} before it in sequence")
    spec["sequence"] = sequence
    if spec.get("_steps") is not None:
        # two decks that are the steps of one material: the sequence has a step for each (T-N13 when not), and
        # the first in it is the first step
        from mace.workflow.manual_progress import deck_inputs
        try:
            spec["_steps"] = deck_inputs([Path(f) for f in spec["inputs"]["files"]], sequence)
        except ValueError as e:
            raise SpecError(f"inputs.files: {e}")
        spec["_names"] = spec["_steps"].plan

    # steps
    keys = [f"{t}_{i + 1}" for i, t in enumerate(sequence)]
    if not isinstance(steps_raw, dict):
        raise SpecError("steps must be an object keyed by step (OPT_1, SP_2, ...)")
    unknown = [k for k in steps_raw if k not in keys]
    if unknown:
        raise SpecError(f"steps {', '.join(unknown)} are not in the sequence (its steps: {', '.join(keys)})")
    steps: Dict[str, Dict[str, Any]] = {}
    from mace.workflow.status import parent_index
    for n, key in enumerate(inserted):
        # a FREQ an OPT is put before: first its own entry, under its own key, against its parent before the insert
        # (F456-174), so a refusal names the step the user wrote
        j = keys.index(key) - 1 - n
        okeys = [f"{t}_{m + 1}" for m, t in enumerate(before[0])]
        if before[1].get(okeys[j]) is None:
            continue                                    # a FREQ without an entry has nothing to check
        q = parent_index(before[0], j)
        _validate_step(okeys[j], before[0][j], j, before[1].get(okeys[j]), kind, base_dir, v2=v2,
                       parent_code=None if q is None else _declared_code(before[1].get(okeys[q])))
    choice = None
    for i, key in enumerate(keys):
        entry = steps_raw.get(key)
        if entry is None:
            continue
        if isinstance(entry, dict) and "magnetic_choice" in entry:
            if not v2:
                raise SpecError(KEY_NEEDS_V2.format(key=key, k="magnetic_choice"))
            from mace.magnetic import workflow as mag_wf
            try:
                choice = (key, mag_wf.check_choice(key, entry["magnetic_choice"], first=i == 0),
                          copy.deepcopy(entry["magnetic_choice"]))
            except mag_wf.Refused as e:
                raise SpecError(str(e))
            entry = {k: v for k, v in entry.items() if k != "magnetic_choice"}
        p = parent_index(sequence, i) if v2 else None
        steps[key] = _validate_step(key, sequence[i], i, entry, kind, base_dir, v2=v2,
                                    parent_code=None if p is None else _declared_code(steps_raw.get(keys[p])))
    if choice is not None:
        steps.setdefault(choice[0], {})["magnetic_choice"] = choice[2]
    spec["steps"] = steps
    if v2:
        _check_handoff_applies(sequence, steps)
        if not any(s.get("code") for s in steps.values()) and not spec.get("_magnetic_in"):
            # every step is CRYSTAL: the version 1 spec, so the plan, its copy and the decks are version 1's
            # (a step that only named crystal is a step without settings)
            spec["version"] = SPEC_VERSION
            spec["steps"] = {k: v for k, v in steps.items() if v}
        elif inserted:
            spec["_inserted"] = inserted
            if took:
                spec["_resources_of"] = took
    _check_pbs_resources(steps)
    _check_relaxation_times(sequence, steps)
    _check_dispersion_forms(spec)
    soc = two_component_orbitals_problem(spec)
    if soc:
        raise SpecError(soc)

    # execution
    ex = raw.get("execution") or {}
    if not isinstance(ex, dict):
        raise SpecError("execution must be an object")
    # null reads as not given (an older MACE's spec copy wrote "max_jobs": null)
    ex = {k: v for k, v in ex.items() if v is not None}
    unknown = sorted(set(ex) - set(EXECUTION_KEYS))
    if unknown:
        raise SpecError(f"unknown execution key(s): {', '.join(unknown)} (allowed: {', '.join(EXECUTION_KEYS)})")
    out_ex: Dict[str, Any] = {"max_jobs": None, "walltime": None, "auto_progression": True,
                              "job_arrays": None, "guessp_restart": None}
    if "max_jobs" in ex:
        if not isinstance(ex["max_jobs"], int) or isinstance(ex["max_jobs"], bool) or ex["max_jobs"] < 1:
            raise SpecError("execution.max_jobs must be a whole number of 1 or more")
        out_ex["max_jobs"] = ex["max_jobs"]
    if ex.get("walltime") is not None:
        out_ex["walltime"] = _walltime(ex["walltime"], "execution.walltime")
    if "auto_progression" in ex:
        if not isinstance(ex["auto_progression"], bool):
            raise SpecError("execution.auto_progression must be true or false")
        out_ex["auto_progression"] = ex["auto_progression"]
    if "guessp_restart" in ex:
        # every later SCF step restarts from its parent step's wavefunction (the engine's guessp_chain)
        if not isinstance(ex["guessp_restart"], bool):
            raise SpecError("execution.guessp_restart must be true or false")
        out_ex["guessp_restart"] = ex["guessp_restart"]
    ja = ex.get("job_arrays")
    if ja:
        if not isinstance(ja, dict) or set(ja) - {"first_step", "max_running"}:
            raise SpecError('execution.job_arrays: {"first_step": true, "max_running": N}')
        mr = ja.get("max_running")
        if mr is not None and (not isinstance(mr, int) or isinstance(mr, bool) or mr < 1):
            raise SpecError("execution.job_arrays.max_running must be a whole number of 1 or more")
        if ja.get("first_step", True):
            out_ex["job_arrays"] = {"first_step": True, "max_running": mr}
    spec["execution"] = out_ex
    spec["description"] = raw.get("description")
    if spec.get("_magnetic_in") is not None or choice is not None:
        _check_magnetic(spec, base_dir, choice)
    return spec


def _first_charge(spec: Dict[str, Any]) -> Any:
    """The net charge the first step's settings give a CRYSTAL deck (``net_charge``), else 0."""
    return _first_setting(spec, "net_charge", 0)


def _first_setting(spec: Dict[str, Any], name: str, default: Any = None) -> Any:
    """The first step's value of a CRYSTAL setting: its overrides', else its settings file's, else ``default``."""
    entry = spec["steps"].get(f"{spec['sequence'][0]}_1") or {}
    if (entry.get("overrides") or {}).get(name) is not None:
        return entry["overrides"][name]
    if entry.get("settings_file"):
        try:
            data = json.loads(Path(entry["settings_file"]).read_text())
        except (OSError, ValueError):
            data = {}
        if isinstance(data, dict) and data.get(name) is not None:
            return data[name]
    return default


def _explicit_mesh(spec: Dict[str, Any]) -> bool:
    """Whether the first step sets an explicit k mesh (``kpoint_modifications``, another code's ``kmesh.grid``)."""
    entry = spec["steps"].get(f"{spec['sequence'][0]}_1") or {}
    if (entry.get("overrides") or {}).get("kpoint_modifications") is not None:
        return True
    if (entry.get("options") or {}).get("kmesh.grid") is not None:
        return True
    if entry.get("settings_file"):
        try:
            data = json.loads(Path(entry["settings_file"]).read_text())
        except (OSError, ValueError):
            return False
        return isinstance(data, dict) and data.get("kpoint_modifications") is not None
    return False


def _check_magnetic(spec: Dict[str, Any], base_dir: Path, choice: Optional[Tuple[str, Dict[str, Any], Any]]) -> None:
    """Several orderings in one workflow (MAG-SPEC §12.2): every structure planned (``mace.magnetic.workflow``), the
    refusals of what such a workflow cannot hold, and ``spec["_magnetic"]`` (what the plan keeps, the check's lines,
    its notes and the first step's ``magnetic_choice``)."""
    from mace.core import names
    from mace.magnetic import workflow as mag_wf
    given = spec.get("_magnetic_in") or {"rule": None, "studies": [], "listed": []}
    seq = spec["sequence"]
    first = f"{seq[0]}_1"
    plan_choice = choice[1] if choice is not None else None
    run_names = spec.get("_names")
    listed_paths = {str(p) for g in given["listed"] for p in g}

    def run_name(path):
        row = run_names.by_path.get(str(Path(path).resolve())) if run_names is not None else None
        return row.run_name if row is not None else names.name(path)
    rule_files = [Path(f) for f in spec["inputs"]["files"] if f not in listed_paths]
    try:
        planned = mag_wf.structures(rule=given["rule"], studies=given["studies"], files=rule_files,
                                    listed=given["listed"], run_name=run_name, code=step_code(spec, 0),
                                    first_type=seq[0], choice=plan_choice, charge=_first_charge(spec),
                                    base_dir=base_dir, kind=_first_setting(spec, "dimensionality"))
    except mag_wf.Refused as e:
        raise SpecError(str(e))
    several = planned.branched()
    if choice is not None and not several:
        raise SpecError(mag_wf.CHOICE_NO_ORDERINGS.format(key=first))
    unlisted = [k for k in several if spec["inputs"].get("magnetic") is not None and k not in
                {run_name(p) for g in given["listed"] for p in g}]
    if unlisted and choice is None:
        raise SpecError(mag_wf.SEVERAL_NEED_CHOICE)
    if several:
        if any(_base(t) == "TAU" for t in seq):
            raise SpecError(mag_wf.TAU_REFUSED)
        if (spec["execution"].get("job_arrays") or {}).get("first_step"):
            raise SpecError(mag_wf.ARRAYS_REFUSED)
        for key, entry in spec["steps"].items():
            frame = str(((entry or {}).get("handoff") or {}).get("frame") or "")
            if frame.strip().lower().startswith("sample"):
                raise SpecError(mag_wf.SAMPLE_REFUSED.format(key=key))
    note = mag_wf.mesh_note(planned, first, _explicit_mesh(spec))
    if note:
        planned.notes.append(note)
    spec["_magnetic"] = {"plan": planned.to_plan(), "lines": planned.lines, "notes": planned.notes,
                         "choice": plan_choice if choice is not None and spec["inputs"].get("magnetic") is not None
                         else None, "first": first}


def _step_is_two_component(spec: Dict[str, Any], i: int) -> Optional[str]:
    """Why step ``i`` of a validated spec is a two-component (SOC) run, or None.

    Its settings file or its overrides ask for SOC ("soc": true; the GUI
    builder writes the overrides form, and on a CIF start's first step they
    are the conversion settings); "soc": false makes a scalar step; a step
    with neither inherits its parent's settings, so the parent decides; the
    first step of a d12 start is its decks (a TWOCOMPON block)."""
    from mace.utils.calc_detection import is_two_component_deck
    from mace.workflow.status import parent_index
    sequence = spec["sequence"]
    while i is not None:
        base = sequence[i].rstrip("0123456789") or sequence[i]
        if base not in ("SP",) and not (i == 0 and spec["inputs"]["type"] == "d12"):
            return None          # only a single point runs in 2c
        key = f"{sequence[i]}_{i + 1}"
        sf = (spec["steps"].get(key) or {}).get("settings_file")
        if sf:
            try:
                data = json.loads(Path(sf).read_text())
            except (OSError, ValueError):
                return None
            return f"{key} asks for SOC" if isinstance(data, dict) and data.get("soc") is True else None
        ov = (spec["steps"].get(key) or {}).get("overrides") or {}
        if isinstance(ov, dict) and "soc" in ov:
            return f"{key} asks for SOC" if ov.get("soc") is True else None
        if i == 0:
            if spec["inputs"]["type"] != "d12":
                return None
            names = []
            for f in spec["inputs"]["files"]:
                try:
                    if is_two_component_deck(Path(f).read_text(errors="replace")):
                        names.append(Path(f).name)
                except OSError:
                    pass
            if not names:
                return None
            more = f" and {len(names) - 3} more" if len(names) > 3 else ""
            return f"{key} runs the TWOCOMPON deck(s) {', '.join(names[:3])}{more}"
        i = parent_index(list(sequence), i)
    return None


def two_component_orbitals_problem(spec: Dict[str, Any]) -> Optional[str]:
    """Why an ORBITALS step of a validated spec cannot run (its wavefunction
    is from a two-component SCF; CRYSTAL23 crashes on it), or None."""
    from mace.orbitals.kchoice import SOC_REFUSAL
    from mace.workflow.status import parent_index
    sequence = spec["sequence"]
    for i, t in enumerate(sequence):
        if (t.rstrip("0123456789") or t) != "ORBITALS":
            continue
        j = parent_index(list(sequence), i)
        why = None if j is None else _step_is_two_component(spec, j)
        if why:
            return f"{t}_{i + 1} reads the wavefunction of {sequence[j]}_{j + 1}, and {why}: {SOC_REFUSAL}"
    return None


def _insert_tau_steps(sequence: List[str], steps_raw: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    """A TAU step before each TRANSPORT whose relaxation_time is auto and
    that has none; the steps after it move up one key."""
    seq = list(sequence)
    steps = dict(steps_raw)
    i = 0
    while i < len(seq):
        t = seq[i]
        entry = steps.get(f"{t}_{i + 1}")
        ov = entry.get("overrides") if isinstance(entry, dict) else None
        auto = isinstance(ov, dict) and str(ov.get(RELAXATION_KEY, "")).strip().lower() == "auto"
        if (t.rstrip("0123456789") or t) == "TRANSPORT" and auto and tau_before(seq, t) is None:
            for k in steps:
                # a key past the sequence names no step: refused here, as the moves below would read past its end
                m = re.match(r"^(.*)_(\d+)$", k)
                if m and int(m.group(2)) > len(seq):
                    raise SpecError(f"steps.{k}: names step {int(m.group(2))}; the workflow has {len(seq)} steps")
            new = insert_tau(seq, i)
            moved = {}
            for k, v in steps.items():
                m = re.match(r"^(.*)_(\d+)$", k)
                if m and int(m.group(2)) > i and m.group(1) == seq[int(m.group(2)) - 1]:
                    moved[f"{m.group(1)}_{int(m.group(2)) + 1}"] = v
                else:
                    moved[k] = v
            seq, steps = new, moved
            i += 1
        i += 1
    return seq, steps


def named_steps(raw: Dict[str, Any]) -> Dict[str, Any]:
    """A checked spec's step entries under the keys of its whole sequence, the steps MACE puts in included."""
    seq = list(raw.get("sequence") or WORKFLOW_TEMPLATES[raw["template"]])
    seq, steps = _insert_tau_steps([str(t) for t in seq], raw.get("steps") or {})
    return _insert_freq_opt_steps(seq, steps)[1] if raw.get("version") == 2 else steps


def _base(calc_type: str) -> str:
    return calc_type.rstrip("0123456789") or calc_type


def _declared_code(entry: Any) -> Optional[str]:
    """The code a raw step entry names when it is not the default code (CRYSTAL), else None."""
    from mace.core.run import DEFAULT_CODE
    name = entry.get("code") if isinstance(entry, dict) else None
    return name if isinstance(name, str) and name and name != DEFAULT_CODE else None


def _refusal_of(code: str, kind: str, structure: Any = None) -> Optional[str]:
    """offer()'s reason when ``code`` does not run ``kind`` (on ``structure``), else None."""
    from mace.codes.base import offer
    from mace.core.refusal import Refusal
    r = offer(code, kind, structure, None)
    return r.reason if isinstance(r, Refusal) else None


def _workflow_code(name: Optional[str]) -> Optional[str]:
    """``name`` when it is a registered code a plan step may name (not hidden), else None."""
    from mace import codes
    if not name:
        return None
    try:
        return None if codes.entry(name).hidden else name
    except codes.UnknownCode:
        return None


def _other_code_runs(entry: Any, calc_type: str) -> bool:
    """A version 2 step type outside CRYSTAL's: the step names another code, which runs the kind."""
    code = _workflow_code(_declared_code(entry))
    return code is not None and _refusal_of(code, _base(calc_type)) is None


def step_code(spec: Dict[str, Any], i: int) -> str:
    """The code of step ``i`` of a validated spec (CRYSTAL when the step names none)."""
    from mace.core.run import DEFAULT_CODE
    t = spec["sequence"][i]
    return (spec["steps"].get(f"{t}_{i + 1}") or {}).get("code") or DEFAULT_CODE


# the OPT put before a FREQ after another code runs with the FREQ's own settings (decision 4, F456-174)
INSERTED_TAKES = ", with the method, SCF, symmetry and settings file set for {freq}"


def _insert_freq_opt_steps(sequence: List[str], steps_raw: Dict[str, Any]
                           ) -> Tuple[List[str], Dict[str, Any], Dict[str, str]]:
    """An OPT of the FREQ's code right before each FREQ whose geometry comes from another code or an MD run, unless
    its handoff.freq_geometry is direct (the mixed-code contract §4.5): later keys move up one, the FREQ's answer is
    dropped (its parent is then an OPT of its own code). Returns (sequence, steps, {FREQ key: inserted OPT key})."""
    from mace.workflow.status import parent_index
    seq = list(sequence)
    steps = copy.deepcopy(steps_raw)
    inserted: Dict[str, str] = {}
    i = 1
    while i < len(seq):
        t = seq[i]
        entry = steps.get(f"{t}_{i + 1}")
        handoff = entry.get("handoff") if isinstance(entry, dict) else None
        answer = handoff.get("freq_geometry") if isinstance(handoff, dict) else None
        if _base(t) != "FREQ" or answer not in (None, "reoptimize"):
            i += 1
            continue
        child = _declared_code(entry)
        p = parent_index(seq, i)
        parent = _declared_code(steps.get(f"{seq[p]}_{p + 1}"))
        valid = all(c is None or _workflow_code(c) for c in (child, parent))
        if not valid or (parent == child and _base(seq[p]) != "MD"):
            i += 1
            continue
        n = 2
        while f"OPT{n}" in seq:
            n += 1
        name = f"OPT{n}"
        moved: Dict[str, Any] = {}
        for k, v in steps.items():
            m = re.match(r"^(.*)_(\d+)$", k)
            if m and i < int(m.group(2)) <= len(seq) and m.group(1) == seq[int(m.group(2)) - 1]:
                moved[f"{m.group(1)}_{int(m.group(2)) + 1}"] = v
            else:
                moved[k] = v              # a key of no step stays as written (validate_spec refuses it)
        seq = seq[:i] + [name] + seq[i:]
        opt: Dict[str, Any] = {"code": child} if child is not None else {}
        if isinstance(handoff, dict):
            # the edge's other answers go with the edge, now into the inserted OPT
            rest = {k: v for k, v in handoff.items() if k != "freq_geometry"}
            if rest:
                opt["handoff"] = rest
            moved[f"{t}_{i + 2}"] = {k: v for k, v in entry.items() if k != "handoff"}
        if child is None and isinstance(entry, dict):
            # a CRYSTAL FREQ (decision 4, F456-174): its OPT runs the FREQ's method, so the FREQ sits at a minimum of
            # its own Hamiltonian; the OPT is the deck from the other code's structure, so it also takes the keys only
            # that deck reads (the converter's symmetry). The FREQ keeps the rest; its settings file reaches the OPT
            # in the plan (_apply_v2), so the spec copy validates as it is.
            from mace.codes.crystal.handoff_in import SYMMETRY_KEYS
            ov = entry.get("overrides") if isinstance(entry.get("overrides"), dict) else {}
            carried = {k: copy.deepcopy(v) for k, v in ov.items() if k in SCF_STEP_KEYS + SYMMETRY_KEYS}
            if carried:
                opt["overrides"] = carried
            freq = {k: v for k, v in moved.get(f"{t}_{i + 2}", entry).items() if k != "handoff"}
            kept = {k: v for k, v in ov.items() if k not in SYMMETRY_KEYS}
            if kept:
                freq["overrides"] = kept
            else:
                freq.pop("overrides", None)
            moved[f"{t}_{i + 2}"] = freq
        own = moved.get(f"{name}_{i + 1}")
        res = entry.get("resources") if isinstance(entry, dict) else None
        if isinstance(res, dict) and res:
            # it runs the FREQ's method on the FREQ's structure (decision 4): the FREQ's job size and placement,
            # as a TAU step takes its SP's; a field the spec gives the inserted step itself wins below, and its
            # memory form replaces the FREQ's other one
            given = own.get("resources") if isinstance(own, dict) and isinstance(own.get("resources"), dict) else {}
            mem = {"memory", "memory_per_cpu"}
            opt["resources"] = {k: copy.deepcopy(v) for k, v in res.items() if not (k in mem and mem & set(given))}
        if isinstance(own, dict):
            # the spec names the inserted step itself (the key the check prints): its own entries win (decision 58)
            for k, v in own.items():
                if isinstance(v, dict) and isinstance(opt.get(k), dict):
                    _merge(opt[k], v)
                else:
                    opt[k] = copy.deepcopy(v)
        if opt:
            moved[f"{name}_{i + 1}"] = opt
        steps = moved
        inserted[f"{t}_{i + 2}"] = f"{name}_{i + 1}"
        i += 2
    return seq, steps, inserted


def _check_handoff_shape(key: str, handoff: Any) -> Dict[str, Any]:
    """A step's handoff answers: known keys, each value one of its choices (frame: a frame rule)."""
    from mace.codes.handoff import HANDOFF_ANSWERS
    from mace.core.trajectory import parse_frame_rule
    if not isinstance(handoff, dict):
        raise SpecError(f"steps.{key}.handoff must be an object")
    unknown = sorted(set(handoff) - set(HANDOFF_KEYS))
    if unknown:
        raise SpecError(f"steps.{key}.handoff: unknown key(s) {', '.join(unknown)} "
                        f"(allowed: {', '.join(HANDOFF_KEYS)})")
    for k in HANDOFF_KEYS:
        if k not in handoff:
            continue
        if k == "frame":
            try:
                parse_frame_rule(handoff[k])
            except ValueError as e:
                raise SpecError(f"steps.{key}.handoff.frame: {e}")
        elif handoff[k] not in HANDOFF_ANSWERS[k]:
            raise SpecError(f"steps.{key}.handoff.{k} must be one of {', '.join(HANDOFF_ANSWERS[k])}")
    return copy.deepcopy(handoff)


def _has_dynamics(code: Optional[str]) -> bool:
    """The code runs dynamics (its backend has the dynamics facet: LAMMPS, a dynamics fake)."""
    if code is None:
        return False
    from mace import codes
    from mace.codes.base import has_facet
    try:
        return has_facet(codes.get(code), "dynamics")
    except (codes.UnknownCode, codes.CodeUnavailable):
        return False


def handoff_applies(sequence: List[str], steps: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, bool]]:
    """{step key: {handoff key: whether it applies to the edge into the step}}: frame after an MD step,
    md_supercell after a dynamics code's step, freq_geometry on a FREQ after another code or an MD step,
    dispersion_drop on an edge between two codes, lammps_supercell on an edge within one dynamics code (a step's
    ``code`` is None for CRYSTAL). The one rule of the check (S7) and of the command line's flags (fill_flags)."""
    from mace.workflow.status import parent_index
    out: Dict[str, Dict[str, bool]] = {}
    for i, t in enumerate(sequence):
        p = parent_index(list(sequence), i)
        code = (steps.get(f"{t}_{i + 1}") or {}).get("code")
        pcode = (steps.get(f"{sequence[p]}_{p + 1}") or {}).get("code") if p is not None else None
        md = p is not None and _base(sequence[p]) == "MD"
        foreign = p is not None and pcode != code
        out[f"{t}_{i + 1}"] = {"frame": md, "md_supercell": _has_dynamics(pcode),
                               "freq_geometry": _base(t) == "FREQ" and (foreign or md),
                               "dispersion_drop": foreign,
                               "lammps_supercell": p is not None and not foreign and _has_dynamics(code)}
    return out


def _check_handoff_applies(sequence: List[str], steps: Dict[str, Dict[str, Any]]) -> None:
    """Each handoff answer only on an edge where it applies (S7; handoff_applies)."""
    if not any((s or {}).get("handoff") for s in steps.values()):
        return
    applies = handoff_applies(sequence, steps)
    for i, t in enumerate(sequence):
        key = f"{t}_{i + 1}"
        handoff = (steps.get(key) or {}).get("handoff")
        if not handoff:
            continue
        for k in HANDOFF_KEYS:
            if k in handoff and not applies[key][k]:
                raise SpecError(HANDOFF_NOT_HERE.format(key=key, k=k, why=HANDOFF_WHY[k]))


def _check_relaxation_times(sequence: List[str], steps: Dict[str, Dict[str, Any]]) -> None:
    """auto needs a TAU step before the TRANSPORT (put there by _insert_tau_steps);
    a fixed or default time beside one would leave its tau unused."""
    for i, t in enumerate(sequence):
        if (t.rstrip("0123456789") or t) != "TRANSPORT":
            continue
        rt = ((steps.get(f"{t}_{i + 1}") or {}).get("overrides") or {}).get(RELAXATION_KEY)
        tau = tau_before(sequence, t)
        if tau and rt not in (None, "auto"):
            raise SpecError(f"steps.{t}_{i + 1}: relaxation_time {rt} with the {tau} step before it, whose tau "
                            f"it would not use; use auto, or drop the {tau} step")


def _walltime(v: Any, where: str) -> str:
    v = str(v).strip()
    if not WALLTIME_RE.match(v):
        raise SpecError(f"{where}: {v!r} is not a SLURM time (D-HH:MM:SS, HH:MM:SS, MM)")
    return v


def _validate_step(key: str, calc_type: str, index: int, entry: Any, input_kind: str,
                   base_dir: Path, v2: bool = False, parent_code: Optional[str] = None) -> Dict[str, Any]:
    if not isinstance(entry, dict):
        raise SpecError(f"steps.{key} must be an object")
    allowed = V2_STEP_KEYS if v2 else STEP_KEYS
    unknown = sorted(set(entry) - set(allowed))
    if unknown:
        later = [k for k in V2_STEP_KEYS if k in unknown and k not in STEP_KEYS]
        if later:
            raise SpecError(KEY_NEEDS_V2.format(key=key, k=later[0]))
        raise SpecError(f"steps.{key}: unknown key(s) {', '.join(unknown)} (allowed: {', '.join(allowed)})")
    code = None
    if "code" in entry:
        # the default code is accepted and left out of the plan, which then equals the plan
        # without the key; another registered code needs a version 2 spec and must run the step's
        # kind; a hidden code is never a workflow code, and an unknown name gets the registry's
        # own text
        from mace import codes
        from mace.core.run import DEFAULT_CODE
        name = entry["code"]
        if not isinstance(name, str) or not name:
            raise SpecError(f"steps.{key}.code must be a code name such as {DEFAULT_CODE}")
        if name != DEFAULT_CODE:
            try:
                hidden = codes.entry(name).hidden
            except codes.UnknownCode as e:
                raise SpecError(f"steps.{key}: {e}")
            if hidden:
                raise SpecError(f"steps.{key}: {_refusal_of(name, _base(calc_type))}")
            if not v2:
                raise SpecError(NEEDS_V2.format(key=key, name=name))
            code = name
    if code is not None:
        return _validate_other_step(key, calc_type, index, entry, input_kind, code)
    if "options" in entry:
        raise SpecError(OPTIONS_ON_CRYSTAL.format(key=key))
    out: Dict[str, Any] = {}
    if "handoff" in entry:
        out["handoff"] = _check_handoff_shape(key, entry["handoff"])
    first_cif = index == 0 and input_kind == "cif"
    deck_start = index == 0 and input_kind == "d12"
    if deck_start and (entry.get("settings_file") or entry.get("overrides")):
        raise SpecError(f"steps.{key}: the first step of a d12 start runs the decks as they are; "
                        f"only its resources can be set")
    if entry.get("settings_file"):
        sf = (base_dir / str(entry["settings_file"])).resolve()
        try:
            data = json.loads(sf.read_text())
        except OSError:
            raise SpecError(f"steps.{key}.settings_file {sf} not found")
        except ValueError as e:
            raise SpecError(f"steps.{key}.settings_file {sf} is not JSON: {e}")
        if not isinstance(data, dict):
            raise SpecError(f"steps.{key}.settings_file must hold a JSON object")
        if first_cif and data.get("calculation_type") not in (None, calc_type):
            raise SpecError(f"steps.{key}.settings_file is for {_a(data.get('calculation_type'))} deck, "
                            f"but this step is {calc_type}")
        if step_kind(calc_type) == "d3":
            # opt2d3's file names its run (the envelope, its configuration, or both): the
            # engine hands it to CRYSTALOptToD3 as this step's
            base = re.sub(r"\d+$", "", calc_type)
            conf = data.get("configuration") if isinstance(data.get("configuration"), dict) else {}
            for t in {data.get("calculation_type"), conf.get("calculation_type")} - {None}:
                if t != base:
                    raise SpecError(f"steps.{key}.settings_file is for {_a(t)} step, but this step is {calc_type}")
        _check_module_settings_file(key, calc_type, data)
        from mace.core.run import DEFAULT_CODE as _crystal
        if not first_cif and parent_code not in (None, _crystal):
            # a CRYSTAL step after another code's step: the file's settings go into the deck from that structure
            # through the one mapping, a setting it cannot take refused by its key (F456-176)
            from mace.codes.crystal import handoff_in
            try:
                handoff_in.step_settings({}, _base(calc_type), data)
            except handoff_in.StepSettingError as e:
                raise SpecError(f"steps.{key}.settings_file.{e.key}: {e.reason}")
        out["settings_file"] = str(sf)
    ov = entry.get("overrides")
    if ov:
        if not isinstance(ov, dict):
            raise SpecError(f"steps.{key}.overrides must be an object")
        ov = copy.deepcopy(ov)
        base = calc_type.rstrip("0123456789") or calc_type
        if RELAXATION_KEY in ov:
            if base != "TRANSPORT":
                raise SpecError(f"steps.{key}.overrides.{RELAXATION_KEY}: a TRANSPORT step's setting")
            try:
                ov[RELAXATION_KEY] = check_relaxation_time(ov[RELAXATION_KEY], f"steps.{key}")
            except TauOptionError as e:
                raise SpecError(str(e))
            if entry.get("settings_file") and ov[RELAXATION_KEY] != "auto":
                raise SpecError(f"steps.{key}: with a settings file, its RELAXTIM is the relaxation time; "
                                f"set relaxation_time there, or auto (a TAU step's tau over the file's settings)")
        if base == "TAU":
            try:
                check_options(ov, f"steps.{key}.overrides")
            except TauOptionError as e:
                raise SpecError(str(e))
        _check_soc(f"steps.{key}.overrides", calc_type, ov, first_cif)
        if first_cif:
            _check_rejoin(f"steps.{key}.overrides", ov)
        _check_module_settings(f"steps.{key}.overrides", calc_type, ov)
        rest = {k: v for k, v in ov.items() if k != RELAXATION_KEY}
        if not first_cif and entry.get("settings_file") and rest:
            # the engine generates the step from its settings file alone
            # (--config-file); overrides beside it would be shown by the
            # check and never used
            raise SpecError(f"steps.{key}: with a settings file the engine reads only that file for "
                            f"this step; put the overrides ({', '.join(sorted(rest))}) in the settings "
                            f"file, or drop the settings file")
        if not first_cif:
            from mace.core.run import DEFAULT_CODE
            from mace.codes.crystal import handoff_in
            # a CRYSTAL step after another code's step writes its deck from that structure (handoff_in): the
            # converter's symmetry options too (R456-A-4)
            foreign = parent_code not in (None, DEFAULT_CODE)
            allowed = tuple(dict.fromkeys(OVERRIDE_KEYS.get(step_kind(calc_type), ()) + (
                (RELAXATION_KEY,) if base == "TRANSPORT" else ()) + (handoff_in.SYMMETRY_KEYS if foreign else ())))
            bad = sorted(set(ov) - set(allowed))
            if "cif_setting" in bad:            # Read as…: where a CIF is read, never a later step (one sentence)
                from mace.utils.read_as import FROM_A_RUN
                raise SpecError(f"steps.{key}.overrides: " + FROM_A_RUN.format(what=f"steps.{key}'s structure"))
            if bad:
                raise SpecError(f"steps.{key}.overrides: {', '.join(bad)} are not read for "
                                f"{_a(calc_type)} step (it reads: {', '.join(allowed) or 'nothing'})")
            why = (handoff_in.symmetry_refusal(ov, f"steps.{key}.overrides")
                   if foreign or "freq_rod_group" in ov else None)
            if why:
                raise SpecError(why)
            mm = ov.get("method_modifications")
            if mm is not None:
                if not isinstance(mm, dict) or set(mm) - set(METHOD_MODIFICATION_KEYS):
                    raise SpecError(f"steps.{key}.overrides.method_modifications: "
                                    f"{', '.join(METHOD_MODIFICATION_KEYS)} only")
            _check_modifications(f"steps.{key}.overrides", ov)
            if ov.get("soc") is True and "SPIN" in (ov.get("scf_modifications") or {}):
                raise SpecError(f"steps.{key}.overrides.scf_modifications.SPIN: a two-component (SOC) step "
                                f"treats spin itself (SPIN has no effect in a 2c run); set SPIN on the step "
                                f"it starts from")
            if foreign:
                # the deck from the other code's structure takes each key through the one mapping (F456-171)
                from mace import codes
                try:
                    handoff_in.step_settings(ov, _base(calc_type), parent_label=codes.entry(parent_code).label)
                except handoff_in.StepSettingError as e:
                    raise SpecError(f"steps.{key}.overrides.{e.key}: {e.reason}")
        out["overrides"] = copy.deepcopy(ov)
    return _resources_and_note(key, entry, out)


def _validate_other_step(key: str, calc_type: str, index: int, entry: Dict[str, Any], input_kind: str,
                         code: str) -> Dict[str, Any]:
    """A version 2 step in another code: the code runs its kind (S4), never a d12 start's first step (S3), a CIF
    start's first step only of a kind it runs from a structure (S5); its settings are options, checked by the code's
    own resolver (mace convert --code's), never CRYSTAL's settings_file or overrides (S9)."""
    from mace import codes
    base = _base(calc_type)
    if index == 0 and input_kind == "d12":
        raise SpecError(DECK_START_CODE.format(key=key))
    if index == 0 and input_kind == "cif":
        kinds = [k for k in STRUCTURE_START_KINDS if _refusal_of(code, k) is None]
        if base not in kinds:
            raise SpecError(CIF_START_CODE.format(kinds=", ".join(kinds)))
    why = _refusal_of(code, base)
    if why:
        raise SpecError(f"steps.{key}: {why}")
    for k in ("settings_file", "overrides"):
        if k in entry:
            raise SpecError(SETTINGS_IN_OPTIONS.format(key=key, k=k, label=codes.entry(code).label))
    out: Dict[str, Any] = {"code": code}
    if "options" in entry:
        options = entry["options"]
        if not isinstance(options, dict):
            raise SpecError(f"steps.{key}.options must be an object of the {codes.entry(code).label} settings")
        from mace.codes import cli
        if "cif_setting" in options and not (index == 0 and input_kind == "cif"):
            from mace.utils.read_as import FROM_A_RUN       # Read as…: only where the CIF is read (one sentence)
            raise SpecError(f"steps.{key}.options: " + FROM_A_RUN.format(what=f"steps.{key}'s structure"))
        from mace.codes.crystal.handoff_in import SYMMETRY_KEYS     # the converter's, never another code's (R456-A-4)
        symmetry = [k for k in SYMMETRY_KEYS if k in options]
        if symmetry:
            raise SpecError(f"steps.{key}.options: {', '.join(symmetry)}: a CRYSTAL deck's setting; set it in the "
                            f"overrides of a CRYSTAL step after another code's step, or of a CIF start's first "
                            f"CRYSTAL step")
        given = [k for k in REJOIN_KEYS if k in options]
        if given and not (index == 0 and input_kind == "cif"):
            raise SpecError(REJOIN_NOT_HERE.format(key=key, where="options", k=given[0]))
        _check_rejoin(f"steps.{key}.options", options)
        # cif_setting (Read as…) and the rejoin keys are mace convert's, not the code's settings: kept for its options file and flags
        typed = {k: v for k, v in options.items() if k not in METHOD_MIRRORS and k != "cif_setting" and k not in REJOIN_KEYS}
        method = options.get("method.functional")
        try:
            _, refusals = cli.resolve(code, base, typed, method=method)
        except (codes.UnknownCode, codes.CodeUnavailable) as e:
            raise SpecError(f"steps.{key}: {getattr(e, 'reason', e)}")
        if refusals:
            raise SpecError(f"steps.{key}.options: {refusals[0].reason}")
        if any(k in options for k in METHOD_MIRRORS):
            _, refusals = cli.resolve(code, base, {k: options[k] for k in METHOD_MIRRORS if k in options})
            if refusals:
                raise SpecError(f"steps.{key}.options: {refusals[0].reason}")
        out["options"] = copy.deepcopy(options)
    if "handoff" in entry:
        out["handoff"] = _check_handoff_shape(key, entry["handoff"])
    return _resources_and_note(key, entry, out)


def _check_rejoin(where: str, ov: Dict[str, Any]) -> None:
    """A rejoin key's value, refused in the reader's words (``folder_settings.rejoin_setting``) naming the spec's key."""
    if not any(k in ov for k in REJOIN_KEYS):
        return
    from mace.utils.folder_settings import rejoin_setting
    try:
        rejoin_setting(ov.get("rejoin"), ov.get("rejoin_margin"), env={},
                       names=(f"{where}.rejoin", f"{where}.rejoin_margin"))
    except ValueError as e:
        raise SpecError(str(e))


def _resources_and_note(key: str, entry: Dict[str, Any], out: Dict[str, Any]) -> Dict[str, Any]:
    res = entry.get("resources")
    if res:
        if not isinstance(res, dict):
            raise SpecError(f"steps.{key}.resources must be an object")
        bad = sorted(set(res) - set(RESOURCE_KEYS))
        if bad:
            raise SpecError(f"steps.{key}.resources: unknown key(s) {', '.join(bad)} "
                            f"(allowed: {', '.join(RESOURCE_KEYS)})")
        if "memory" in res and "memory_per_cpu" in res:
            raise SpecError(f"steps.{key}.resources: set memory or memory_per_cpu, not both")
        clean: Dict[str, Any] = {}
        for k, v in res.items():
            if k == "ntasks":
                if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                    raise SpecError(f"steps.{key}.resources.ntasks must be a whole number of 1 or more")
                clean[k] = v
            elif k == "walltime":
                clean[k] = _walltime(v, f"steps.{key}.resources.walltime")
            elif k in ("memory", "memory_per_cpu"):
                if not MEMORY_RE.match(str(v)):
                    raise SpecError(f"steps.{key}.resources.{k}: {v!r} is not a memory size (e.g. 48G)")
                clean[k] = str(v)
            else:
                if not NAME_RE.match(str(v)):
                    raise SpecError(f"steps.{key}.resources.{k}: {v!r} has characters SLURM does not take")
                clean[k] = str(v)
        if out.get("code") and (clean.get("account_source") == "none"
                                or (clean.get("account_source") == "set" and not clean.get("account"))):
            from mace import codes
            raise SpecError(CODE_NO_ACCOUNT.format(key=key, label=codes.entry(out["code"]).label))
        out["resources"] = clean
    if entry.get("note") is not None:
        out["note"] = str(entry["note"])
    return out


def _check_pbs_resources(steps: Dict[str, Dict[str, Any]]) -> None:
    """On a PBS site (the backend its job scripts are written for, ``scheduler.render_backend``) a step's
    ``resources.exclude`` or ``resources.constraint`` is refused when the spec is read, in ``pbs.spec_refusal``'s
    words (Marcus, round 209 item 8); other sites, and a site whose backend cannot be named, read it as before."""
    if not any(s.get("resources") for s in steps.values()):
        return
    from mace.submission.scheduler.pbs import SPEC_NO_PBS_FORM
    asked = [(key, k) for key, s in steps.items() for k in SPEC_NO_PBS_FORM if k in (s.get("resources") or {})]
    if not asked:
        return
    from mace.submission import scheduler, site as site_mod
    try:
        backend = scheduler.render_backend(site_mod.safe_load())
    except (scheduler.SchedulerUnavailable, KeyError):
        return
    refusal = getattr(backend, "spec_resource_refusal", None)      # the backend says which keys it cannot write
    why = refusal(*asked[0]) if callable(refusal) else None
    if why:
        raise SpecError(why)


def _a(word) -> str:
    """``word`` (a calculation type) with its article: an ELASTIC, an SP, a QHA
    (d12_constants.a_calc)."""
    return _d12_constants().a_calc(word)


def _d12_constants():
    """``mace.codes.crystal.d12.d12_constants``, the deck writer's own tables and checks."""
    from mace.codes.crystal.d12 import d12_constants
    return d12_constants


def _check_modifications(where: str, ov: Dict[str, Any]) -> None:
    """basis_modifications / tolerance_modifications / scf_modifications / grid_modifications of a step's
    overrides, as the planner writes them: {"new_basis": <an internal basis set>} (or <a basis library> with
    "basis_set_type": "EXTERNAL"),
    {"custom_tolerances": {"TOLINTEG": "n n n n n", "TOLDEE": n}}, {"MAXCYCLE": n, "FMIXING": n, ...}
    (d12_constants.check_scf_modifications) and {"new_grid": <grid>}; dispersion_form and gcp are the names
    opt2d12 records (d12_constants.DISPERSION_FORMS, GCP_OPTIONS). Whether CRYSTAL23 runs the form with the step's
    functional is checked once the whole spec is read (_check_dispersion_forms)."""
    for key, names in (("dispersion_form", "DISPERSION_FORMS"), ("gcp", "GCP_OPTIONS")):
        if ov.get(key) is not None:
            try:
                known = list(getattr(_d12_constants(), names))
            except ImportError:                                               # pragma: no cover
                known = None
            if known is not None and ov[key] not in known:
                raise SpecError(f"{where}.{key}: {ov[key]!r} is not one of {', '.join(known)}")
    bm = ov.get("basis_modifications")
    if bm is not None:
        if not isinstance(bm, dict) or set(bm) - set(BASIS_MODIFICATION_KEYS) or not bm.get("new_basis") \
                or bm.get("basis_set_type", "INTERNAL") not in ("INTERNAL", "EXTERNAL"):
            raise SpecError(f"{where}.basis_modifications: {{\"new_basis\": <an internal basis set>}}, or "
                            f"{{\"new_basis\": <a basis library>, \"basis_set_type\": \"EXTERNAL\"}}")
        if bm.get("basis_set_type") == "EXTERNAL":
            # MACE's bundled library (full.basis.triplezeta, ...) or a directory of per-element files: the
            # deck gets explicit basis input whatever its parent had (opt2d12's basis_set_path)
            _d12_constants()
            from mace.codes.crystal.d12 import basis_library
            if not basis_library.path_exists(str(bm["new_basis"])):
                raise SpecError(f"{where}.basis_modifications.new_basis: {bm['new_basis']!r} is not a basis library "
                                f"(MACE's bundled {', '.join(sorted(basis_library.FAMILY_LABELS))}, or a "
                                f"directory of per-element basis files)")
            return _check_rest(where, ov)
        try:
            known = list(_d12_constants().INTERNAL_BASIS_SETS)
        except ImportError:                                                   # pragma: no cover
            known = None
        if known is not None and bm["new_basis"] not in known:
            raise SpecError(f"{where}.basis_modifications.new_basis: {bm['new_basis']!r} is not an internal "
                            f"basis set (those are {', '.join(known)})")
    _check_rest(where, ov)


def _step_method_options(spec: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
    """The functional of CRYSTAL step ``i`` as d12_constants' option keys ({"functional", "dispersion",
    "method_type"}): the nearest method_modifications.new_functional up its chain of parents (status.parent_index),
    else a CIF start's conversion settings over MACE's defaults (HSE06 with D3, as _crystal_method reads them). None
    where the spec cannot know it: a deck start's own deck, a settings file or another code's step on the way."""
    from mace.workflow.status import parent_index
    seq = spec["sequence"]
    j: Optional[int] = i
    while j is not None:
        entry = spec["steps"].get(f"{seq[j]}_{j + 1}") or {}
        if entry.get("code"):
            return None
        ov = entry.get("overrides") or {}
        if j == 0 and spec["inputs"]["type"] == "cif":
            cfg: Dict[str, Any] = {}
            if entry.get("settings_file"):
                try:
                    cfg.update(json.loads(Path(entry["settings_file"]).read_text()))
                except (OSError, ValueError):
                    return None
            cfg.update(ov)
            name = cfg.get("dft_functional") or cfg.get("functional") or "HSE06"
            return {"functional": str(_d12_constants().functional_spelling(name)),
                    "dispersion": cfg.get("use_dispersion", cfg.get("dispersion", True)),
                    "method_type": str(cfg.get("method") or cfg.get("method_type") or "DFT").upper()}
        if entry.get("settings_file"):
            return None
        mm = ov.get("method_modifications") or {}
        if mm.get("new_functional"):
            return {"functional": str(_d12_constants().functional_spelling(mm["new_functional"])), "dispersion": mm.get("use_dispersion", True)}
        j = parent_index(list(seq), j) if j else None
    return None


def _step_basis(spec: Dict[str, Any], i: int) -> Optional[Dict[str, str]]:
    """The basis set of CRYSTAL step ``i``'s deck as d12_constants' option keys ({"basis_set", "basis_set_type"}):
    the nearest basis_modifications up its chain of parents (opt2d12 keeps the parent's basis set otherwise), else a
    CIF start's conversion settings over MACE's defaults. None where the spec cannot know it: a deck start's own deck,
    a settings file or another code's step on the way, or a 3c method on the way (its method names its basis set)."""
    from mace.workflow.status import parent_index
    K = _d12_constants()
    three_c = {f.upper() for f in K.FUNCTIONAL_CATEGORIES["3C"].get("functionals", ())}
    seq = spec["sequence"]
    j: Optional[int] = i
    while j is not None:
        entry = spec["steps"].get(f"{seq[j]}_{j + 1}") or {}
        if entry.get("code"):
            return None
        ov = entry.get("overrides") or {}
        if j == 0 and spec["inputs"]["type"] == "cif":
            cfg: Dict[str, Any] = {k: K.DEFAULT_SETTINGS[k] for k in ("dft_functional", "basis_set", "basis_set_type")}
            if entry.get("settings_file"):
                try:
                    cfg.update(json.loads(Path(entry["settings_file"]).read_text()))
                except (OSError, ValueError):
                    return None
            cfg.update(ov)
            if re.sub(r"-D3$", "", str(cfg.get("dft_functional") or cfg.get("functional") or ""),
                      flags=re.I).upper() in three_c:
                return None
            return {"basis_set": str(cfg.get("basis_set") or ""),
                    "basis_set_type": str(cfg.get("basis_set_type") or "INTERNAL").upper()}
        if entry.get("settings_file"):
            return None
        bm = ov.get("basis_modifications") or {}
        if bm.get("new_basis"):
            return {"basis_set": str(bm["new_basis"]), "basis_set_type": str(bm.get("basis_set_type") or "INTERNAL")}
        new = (ov.get("method_modifications") or {}).get("new_functional")
        if j != i and new and re.sub(r"-D3$", "", str(new), flags=re.I).upper() in three_c:
            return None
        j = parent_index(list(seq), j) if j else None
    return None


def _check_dispersion_forms(spec: Dict[str, Any]) -> None:
    """A step's dispersion_form that CRYSTAL23 does not run with the step's functional is refused with the table's
    reason (d12_constants.dispersion_form_refusals, the one the GUI and the prompts gray a form with). Where the spec
    cannot know the functional (a parent's output decides it), opt2d12 refuses the form when it writes the deck.
    GCPAUTO likewise, where the step's functional and basis set are known (F456-175): opt2d12's refusal of a DFT deck
    (d12_constants.gcp_refusal), as the deck writer words it; an inherited basis set it cannot know stays opt2d12's."""
    for i, t in enumerate(spec["sequence"]):
        entry = spec["steps"].get(f"{t}_{i + 1}") or {}
        ov = entry.get("overrides") or {}
        form, gcp = ov.get("dispersion_form"), ov.get("gcp") == "GCPAUTO"
        if entry.get("code") or (form is None and not gcp) or (i == 0 and spec["inputs"]["type"] == "cif"):
            continue
        K = _d12_constants()
        options = _step_method_options(spec, i)
        why = K.dispersion_form_refusals(options).get(form) if options and form is not None else None
        if why:
            raise SpecError(f"steps.{t}_{i + 1}.overrides.dispersion_form: {why}")
        hf = {f.upper() for f in K.FUNCTIONAL_CATEGORIES["HF"].get("functionals", ())}
        if not gcp or not options or str(options.get("method_type") or "DFT").upper() != "DFT" \
                or re.sub(r"-D3$", "", options["functional"], flags=re.I).upper() in hf:
            continue                    # opt2d12 writes (and refuses) GCPAUTO in a DFT deck's block only
        basis = _step_basis(spec, i)
        why = K.gcp_refusal(dict(options, method_type="DFT", **basis)) if basis else None
        if why:
            raise SpecError(f"steps.{t}_{i + 1}.overrides.gcp: {why}")


def _check_rest(where: str, ov: Dict[str, Any]) -> None:
    """The scf_modifications / grid_modifications / kpoint_modifications / tolerance_modifications of a
    step's overrides; kpoint_modifications is {"new_k_points": "IS ISP" | "IS1 IS2 IS3" | "auto"}
    (d12_constants.check_kpoint_modifications)."""
    if ov.get("scf_modifications") is not None:
        try:
            ov["scf_modifications"] = _d12_constants().check_scf_modifications(ov["scf_modifications"])
        except ValueError as e:
            raise SpecError(f"{where}.{e}")
    gm = ov.get("grid_modifications")
    if gm is not None:
        grids = _d12_constants().DFT_GRID_NAMES
        if not isinstance(gm, dict) or set(gm) != {"new_grid"} or gm["new_grid"] not in grids:
            raise SpecError(f"{where}.grid_modifications: {{\"new_grid\": <{' | '.join(grids)}>}} only")
    if ov.get("kpoint_modifications") is not None:
        try:
            ov["kpoint_modifications"] = _d12_constants().check_kpoint_modifications(ov["kpoint_modifications"])
        except ValueError as e:
            raise SpecError(f"{where}.{e}")
    tm = ov.get("tolerance_modifications")
    if tm is not None:
        ct = tm.get("custom_tolerances") if isinstance(tm, dict) else None
        if not isinstance(ct, dict) or not ct or set(tm) != {"custom_tolerances"} or set(ct) - set(TOLERANCE_KEYS):
            raise SpecError(f"{where}.tolerance_modifications: {{\"custom_tolerances\": {{TOLINTEG, TOLDEE}}}} only")
        if "TOLINTEG" in ct and not re.fullmatch(r"(\d+\s+){4}\d+", str(ct["TOLINTEG"]).strip()):
            raise SpecError(f"{where}.tolerance_modifications: TOLINTEG is five whole numbers (e.g. \"7 7 7 7 14\")")
        if "TOLDEE" in ct and (not isinstance(ct["TOLDEE"], int) or isinstance(ct["TOLDEE"], bool)):
            raise SpecError(f"{where}.tolerance_modifications: TOLDEE is a whole number")


def _soc_ecp():
    """Crystal_d12/soc_ecp.py, the deck writer's own SOC checks."""
    from mace.codes.crystal.d12 import soc_ecp
    return soc_ecp


def soc_refusal(calc_type: str) -> Optional[str]:
    """Why a step of ``calc_type`` has no SOC setting (None for SP), in the
    deck writer's words where it has them."""
    base = calc_type.rstrip("0123456789") or calc_type
    if base == "SP":
        return None
    E = _soc_ecp()
    if base == "OPT":
        return E.unsupported_message("OPTGEOM")
    if base == "FREQ":
        return E.unsupported_message("FREQCALC")
    if base in MODULE_STEP_TYPES:
        el = _elastic()
        try:
            el.validate(el.normalize({}, base), "CRYSTAL", two_component=True)
        except el.ElasticSettingsError as e:
            return str(e)
    return ("A properties step has no SOC setting: it reads the wavefunction of the run it is "
            "built from, so it is a two-component run when that run is a SOC single point "
            "(CRYSTAL23 manual sec. 6.4, p. 183)")


def _check_soc(where: str, calc_type: str, ov: Dict[str, Any], first_cif: bool) -> None:
    """The SOC keys of a step's overrides: SP steps only, values as the
    deck writer checks them, the options only with "soc": true."""
    keys = [k for k in SOC_KEYS if k in ov]
    if not keys:
        return
    why = soc_refusal(calc_type)
    if why:
        raise SpecError(f"{where}: {', '.join(keys)}: {calc_type} has no spin-orbit (SOC) setting. {why}")
    soc = ov.get("soc")
    if "soc" in ov and not isinstance(soc, bool):
        raise SpecError(f"{where}.soc must be true or false, not {soc!r}")
    options = [k for k in keys if k != "soc"]
    if options and soc is not True:
        raise SpecError(f"{where}: {', '.join(options)} set up a SOC deck: only with \"soc\": true")
    E = _soc_ecp()
    checks = {"soc_ecp": E._checked_ecp_form, "soc_basis": E._checked_soc_basis,
              "soc_guess": E._checked_guess, "smear": E.checked_smear,
              "soc_fmixing": E._checked_fmixing}
    for k in options:
        try:
            if k == "smear" and isinstance(ov[k], bool):
                raise E.SocError(f"smear must be a width in hartree above 0 (SMEAR, manual p. 126), "
                                 f"not {ov[k]!r}")
            checks[k](ov[k])
        except E.SocError as e:
            raise SpecError(f"{where}.{k}: {e}")
    if first_cif and ov.get("soc_guess") is not None:
        raise SpecError(f"{where}.soc_guess: {E.NO_PARENT_FOR_GUESS}")


def _elastic():
    """Crystal_d12/d12_calc_elastic.py, the module decks' own checks."""
    from mace.codes.crystal.d12 import d12_calc_elastic
    return d12_calc_elastic


def module_settings_problem(calc_type: str, settings: Any) -> Optional[str]:
    """Why ``settings`` cannot be an ELASTIC/EOS/QHA/CPHF step's module block
    (as mace opt2d12 --elastic-settings reads it), or None. The checks that
    need the structure (its dimensionality, functional, a two-component
    parent) are the deck writer's, when the step is generated."""
    base = calc_type.rstrip("0123456789") or calc_type
    if not isinstance(settings, dict):
        return "elastic_settings is an object of the module's sub-keywords (mace opt2d12 --help)"
    E = _elastic()
    try:
        s = E.normalize(settings, base)
        mode = str(settings.get("mode") or s["mode"]).upper()
        if base in E.OWN_TYPES and mode != base:
            return f"{_a(mode)} block is not {_a(base)} step's"
        if base == "ELASTIC" and s["mode"] in E.OWN_TYPES:
            return f"{_a(s['mode'])} block is {_a(s['mode'])} step's, not an ELASTIC step's"
        if s["mode"] not in E.MODES:
            return f"unknown module {s['mode']}: one of {', '.join(E.ELASTIC_MODES)}"
        E.block_lines(s)
    except (E.ElasticSettingsError, TypeError, ValueError) as e:
        return str(e)
    return None


def _check_module_settings(where: str, calc_type: str, ov: Dict[str, Any]) -> None:
    """An ELASTIC/EOS/QHA/CPHF step's elastic_settings; refused on any other step."""
    if "elastic_settings" not in ov:
        return
    base = calc_type.rstrip("0123456789") or calc_type
    if base not in MODULE_STEP_TYPES:
        return                       # the OVERRIDE_KEYS check names the steps that read it
    why = module_settings_problem(calc_type, ov["elastic_settings"])
    if why:
        raise SpecError(f"{where}.elastic_settings: {why}")


def _check_module_settings_file(key: str, calc_type: str, data: Dict[str, Any]) -> None:
    """An ELASTIC/EOS/QHA/CPHF step's settings file: an opt2d12 config of this
    type, its "elastic_settings" checked as the overrides' are."""
    base = calc_type.rstrip("0123456789") or calc_type
    if base not in MODULE_STEP_TYPES:
        return
    t = data.get("calculation_type")
    if t not in (None, base):
        raise SpecError(f"steps.{key}.settings_file is for {_a(t)} deck, but this step is {calc_type}")
    if "elastic_settings" in data:
        why = module_settings_problem(calc_type, data["elastic_settings"])
        if why:
            raise SpecError(f"steps.{key}.settings_file elastic_settings: {why}")


def soc_warnings(spec: Dict[str, Any]) -> Dict[str, List[str]]:
    """{step key: warnings}: the planner's own check (soc_plan_problems) of
    the steps that cannot start from a SOC single point of this spec."""
    seq = spec["sequence"]
    cfgs: Dict[str, Dict[str, Any]] = {}
    for i, t in enumerate(seq):
        key = f"{t}_{i + 1}"
        ov = (spec["steps"].get(key) or {}).get("overrides") or {}
        if ov.get("soc") is True:
            cfgs[key] = {"soc": True}
    out: Dict[str, List[str]] = {f"{t}_{i + 1}": [] for i, t in enumerate(seq)}
    if not cfgs:
        return out
    from mace.workflow.planner import soc_plan_problems
    errors, warnings = soc_plan_problems(list(seq), cfgs)
    if errors:
        # what the planner would refuse at --execute (or the step's
        # generation would refuse) is refused by the check too
        raise SpecError("; ".join(errors))
    for w in warnings:
        step = w.split(" follows", 1)[0]
        for i, t in enumerate(seq):
            if t == step:
                out[f"{t}_{i + 1}"].append(w)
    return out


def scf_warnings(spec: Dict[str, Any]) -> Dict[str, List[str]]:
    """{step key: warnings}: an SCF MAXCYCLE set below the floor a FREQ (or ELASTIC/EOS/QHA/CPHF) deck
    otherwise gets (d12_constants.tight_scf_maxcycle); the value set is written as given."""
    C = _d12_constants()
    out: Dict[str, List[str]] = {}
    for i, t in enumerate(spec["sequence"]):
        key = f"{t}_{i + 1}"
        mods = ((spec["steps"].get(key) or {}).get("overrides") or {}).get("scf_modifications") or {}
        n = mods.get("MAXCYCLE") if isinstance(mods, dict) else None
        base = t.rstrip("0123456789") or t
        if isinstance(n, int) and base in C.TIGHT_SCF_CALC_TYPES and n < C.TIGHT_SCF_MIN_MAXCYCLE:
            out.setdefault(key, []).append(
                f"{key}: SCF MAXCYCLE {n} is below the {C.TIGHT_SCF_MIN_MAXCYCLE} {_a(base)} deck otherwise gets "
                f"(its tighter TOLDEE may need more cycles); it is written as set")
    return out


def _deck_is_spin_polarized(text: str) -> bool:
    return any(line.strip().upper() in ("SPIN", "UHF") for line in text.splitlines()[1:])


def step_spin_states(spec: Dict[str, Any]) -> List[Optional[bool]]:
    """Whether each step of a validated spec runs spin-polarized (True), closed shell (False), or None
    when the spec does not say (a d12 start whose decks differ, a step whose settings file cannot be read).
    The first step of a CIF start is its conversion settings (MACE's default: spin-polarized), of a d12
    start its decks; a later SCF step is its own scf_modifications SPIN or settings file, else its
    parent's; any other step is its parent's."""
    from mace.workflow.status import parent_index
    seq = spec["sequence"]
    states: List[Optional[bool]] = []
    for i, t in enumerate(seq):
        key = f"{t}_{i + 1}"
        entry = spec["steps"].get(key) or {}
        ov = entry.get("overrides") or {}
        data: Any = {}
        if entry.get("settings_file"):
            try:
                data = json.loads(Path(entry["settings_file"]).read_text())
            except (OSError, ValueError):
                data = None
        if i == 0:
            if spec["inputs"]["type"] == "d12":
                found = set()
                for f in spec["inputs"]["files"]:
                    try:
                        found.add(_deck_is_spin_polarized(Path(f).read_text(errors="replace")))
                    except OSError:
                        found.add(None)
                states.append(found.pop() if len(found) == 1 else None)
                continue
            cfg = {**(data or {}), **ov} if data is not None else None
            if cfg is None:
                states.append(None)
            else:
                spin = cfg.get("is_spin_polarized", cfg.get("spin_polarized", True))
                states.append(bool(spin) or str(cfg.get("hf_method") or "").upper() == "UHF")
            continue
        j = parent_index(list(seq), i)
        inherited = states[j] if j is not None else None
        mods = ov.get("scf_modifications") if isinstance(ov.get("scf_modifications"), dict) else {}
        scf = step_kind(t) in ("OPT", "SP", "FREQ")
        if scf and "SPIN" in mods:
            states.append(bool(mods["SPIN"]))
        elif scf and data is None:
            states.append(None)
        elif scf and isinstance(data, dict) and isinstance(
                (data.get("scf_modifications") or {}).get("SPIN"), bool):
            states.append(data["scf_modifications"]["SPIN"])
        elif scf and isinstance(data, dict) and "spin_polarized" in data:
            states.append(bool(data["spin_polarized"]))
        else:
            states.append(inherited)
    return states


def spin_warnings(spec: Dict[str, Any]) -> Dict[str, List[str]]:
    """{step key: notes}: a step that turns spin polarization on or off (scf_modifications SPIN) starts
    from a fresh SCF guess, not its parent's wavefunction: CRYSTAL's restart reader stops on a density
    matrix of the other spin treatment (d12_constants.SPIN_CHANGE_GUESS). A SOC step restarting with
    GUESSPNOSO from a parent that runs closed shell is refused (manual p. 173: an unrestricted parent)."""
    from mace.workflow.status import parent_index
    seq = spec["sequence"]
    states = step_spin_states(spec)
    out: Dict[str, List[str]] = {}
    for i, t in enumerate(seq):
        key = f"{t}_{i + 1}"
        j = parent_index(list(seq), i)
        if j is None:
            continue
        pkey = f"{seq[j]}_{j + 1}"
        ov = (spec["steps"].get(key) or {}).get("overrides") or {}
        mods = ov.get("scf_modifications") if isinstance(ov.get("scf_modifications"), dict) else {}
        if ov.get("soc") is True and str(ov.get("soc_guess") or "").lower() == "guesspnoso" \
                and states[j] is False:
            raise SpecError(f"steps.{key}.overrides.soc_guess: GUESSPNOSO starts from an unrestricted "
                            f"one-component run (manual p. 173), and {pkey} runs closed shell; make {pkey} "
                            f"spin-polarized (scf_modifications \"SPIN\": true) or drop soc_guess")
        # SPINLOCK is written only in a spin-polarized deck (CRYSTAL stops on one in a closed-shell
        # run); opt2d12 refuses the deck, so refuse the plan before any job runs.
        if mods.get("SPINLOCK") and states[i] is False:
            raise SpecError(f"steps.{key}.overrides.scf_modifications.SPINLOCK: a SPINLOCK needs a "
                            f"spin-polarized deck, and {key} runs closed shell like {pkey}; add "
                            f"\"SPIN\": true to its scf_modifications or drop SPINLOCK")
        if "SPIN" not in mods:
            continue
        spin = "spin-polarized (SPIN)" if mods["SPIN"] else "closed shell (no SPIN)"
        if states[j] is None:
            out.setdefault(key, []).append(
                f"{key}: {spin}; a structure whose {pkey} ran "
                f"{'closed shell' if mods['SPIN'] else 'spin-polarized'} starts this step from a fresh SCF "
                f"guess, not {pkey}'s wavefunction (CRYSTAL cannot restart across a spin change)")
        elif states[j] != mods["SPIN"]:
            out.setdefault(key, []).append(
                f"{key}: {spin} after the {'closed-shell' if mods['SPIN'] else 'spin-polarized'} {pkey}: it "
                f"starts from a fresh SCF guess, not {pkey}'s wavefunction (CRYSTAL cannot restart across a "
                f"spin change)")
    return out


def step_warnings(spec: Dict[str, Any]) -> Dict[str, List[str]]:
    """Every step's warnings: SOC (soc_warnings), SCF (scf_warnings) and spin changes (spin_warnings)."""
    out = soc_warnings(spec)
    for extra in (scf_warnings(spec), spin_warnings(spec)):
        for key, msgs in extra.items():
            out.setdefault(key, []).extend(msgs)
    return out


# ------------------------------------------------------------------ apply
def _merge(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _merge(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)


def _set_resources(step_cfg: Dict[str, Any], res: Dict[str, Any]) -> None:
    slurm = step_cfg.get("slurm_config") or {}
    targets = []
    if isinstance(slurm.get("resources"), dict):
        targets.append(slurm["resources"])
    scripts = [s for s in (slurm.get("scripts") or {}).values() if isinstance(s, dict)]
    targets += [s["resources"] for s in scripts if isinstance(s.get("resources"), dict)
                and not any(s["resources"] is t for t in targets)]
    for t in targets:
        for k, v in res.items():
            if k == "exclude":
                continue
            if k == "memory":
                t.pop("memory_per_cpu", None)
                t["mem_form"] = "mem"
            elif k == "memory_per_cpu":
                t.pop("memory", None)
                t["mem_form"] = "mem_per_cpu"
            elif k == "account" and "account_source" not in res:
                t["account_source"] = "set" if v else "none"      # the spec's own value (brief section 8.4)
            t[k] = v
    if "exclude" in res:
        for s in scripts:
            s["node_exclusion"] = res["exclude"]


def spec_dir(work_dir: Union[str, Path], workflow_id: str) -> Path:
    return Path(work_dir) / "workflow_configs" / f"spec_{workflow_id[len('workflow_'):]}"


def apply_spec(plan: Dict[str, Any], spec: Dict[str, Any], work_dir: Optional[Union[str, Path]] = None,
               workflow_id: Optional[str] = None,
               applied: Optional[Dict[str, Dict[str, str]]] = None) -> Dict[str, Dict[str, str]]:
    """Put the spec's step settings and resources into ``plan`` (in place).
    With ``work_dir`` and ``workflow_id`` the settings files are copied to
    ``workflow_configs/spec_<id>/`` and the plan points there; without, the
    plan points at the spec's own files (a dry run). A version 2 spec also
    writes its plan keys (another code's step entries, the handoff answers
    with the defaults the edge check ``applied``). Returns the origins of
    what was set: {step: {"settings": origin, <resource key>: "spec"}}."""
    origins: Dict[str, Dict[str, str]] = {}
    seq = spec["sequence"]
    cif = spec["inputs"]["type"] == "cif"
    dest_dir = spec_dir(work_dir, workflow_id) if work_dir is not None and workflow_id else None
    for i, t in enumerate(seq):
        key = f"{t}_{i + 1}"
        entry = spec["steps"].get(key) or {}
        cfg = plan["step_configurations"][key]
        o: Dict[str, str] = {}
        # an OPT put before a FREQ: each resource field it took from the FREQ (_insert_freq_opt_steps) is
        # "spec (FREQ_n)", each its own entry names "spec"
        took = (spec.get("_resources_of") or {}).get(key) or {}

        def res_origin(k):
            return f"spec ({took['freq']})" if k in took.get("fields", ()) else "spec"
        if entry.get("code"):
            # another code's step: its options and resources go into its own entry (_apply_v2)
            if entry.get("options"):
                o["settings"] = "spec options"
            for k in entry.get("resources") or {}:
                o[k] = res_origin(k)
            origins[key] = o
            continue
        if entry.get("settings_file"):
            src = Path(entry["settings_file"])
            if i == 0 and cif:
                plan["cif_conversion_config"] = json.loads(src.read_text())
            else:
                target = src
                if dest_dir is not None:
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    target = dest_dir / f"{key}_config.json"
                    shutil.copyfile(src, target)
                cfg["expert_config_file"] = str(target)
            o["settings"] = "spec settings_file"
        if entry.get("overrides"):
            ov = entry["overrides"]
            if i == 0 and cif:
                _merge(plan["cif_conversion_config"], ov)
            elif (t.rstrip("0123456789") or t) == "TAU":
                cfg["tau"] = check_options({**(cfg.get("tau") or {}), **ov})
            else:
                _merge(cfg, ov)
                rt = ov.get(RELAXATION_KEY)
                if isinstance(rt, (int, float)) and isinstance(cfg.get("d3_config"), dict):
                    cfg["d3_config"]["relaxation_time"] = rt
            o["settings"] = "spec overrides" if "settings" not in o else "spec settings_file + overrides"
        if entry.get("resources"):
            _set_resources(cfg, entry["resources"])
            for k in entry["resources"]:
                o[k] = res_origin(k)
        elif (t.rstrip("0123456789") or t) == "TAU":
            # the strained single points run as the SP they strain does: its resources set
            # here, with 1.5x its walltime
            sp = next((j for j in range(i - 1, -1, -1) if (seq[j].rstrip("0123456789") or seq[j]) == "SP"), None)
            sp_res = dict((spec["steps"].get(f"{seq[sp]}_{sp + 1}") or {}).get("resources") or {}) \
                if sp is not None else {}
            if sp_res:
                from mace.workflow.tau_step import scale_walltime
                if sp_res.get("walltime"):
                    sp_res["walltime"] = scale_walltime(sp_res["walltime"])
                _set_resources(cfg, sp_res)
                for k in sp_res:
                    o[k] = f"spec ({seq[sp]}_{sp + 1}" + (", 1.5x)" if k == "walltime" else ")")
        origins[key] = o
    if spec.get("version") == 2:
        _apply_v2(plan, spec, applied)
    return origins


# ------------------------------------------------------------------ defaults
def _base_plan(spec: Dict[str, Any], work_dir: Union[str, Path]) -> Dict[str, Any]:
    from mace.run_mace import create_quick_workflow_plan
    files = [Path(f) for f in spec["inputs"]["files"]]
    ex = spec["execution"]
    args = SimpleNamespace(max_jobs=ex["max_jobs"], work_dir=str(work_dir),
                           array=bool(ex["job_arrays"]),
                           max_running=(ex["job_arrays"] or {}).get("max_running"))
    # a spec of magnetic studies alone (inputs.magnetic.studies, no files): its input folder is the first study's
    folder = files[0].parent if files else Path(spec["inputs"]["magnetic"]["studies"][0]).parent
    return create_quick_workflow_plan(folder, files, spec["inputs"]["type"],
                                      list(spec["sequence"]), args)


def _site_origin(site, key: str, kind: str, calc_type: str, value: Any) -> str:
    sources = getattr(site, "sources", {}) or {}
    raw = getattr(site, "res_raw", {}) or {}
    names = {"memory": "mem", "memory_per_cpu": "mem_per_cpu"}
    rk = names.get(key, key)
    typed = raw.get(calc_type) or {}
    if rk in typed and str(typed[rk]) == str(value):
        return f"site [resources.{calc_type}]"
    if key in ("account", "partition", "module", "modules"):
        tag = sources.get(key if key != "modules" else "crystal", "built-in")
        return "builtin" if tag == "built-in" else ("env" if str(tag).startswith("env") else "site")
    for level, label in ((("properties", "site [resources.properties]"),) if kind == "prop" else ()) + \
            (("", "site [resources]"),):
        tag = sources.get(f"resources.{level + '.' if level else ''}{rk}")
        if tag:
            return "env" if str(tag).startswith("env") else label
    return "builtin"


def _dimensionality(spec: Dict[str, Any]) -> Optional[int]:
    """The periodic dimensions of the spec's first input structure (None when it cannot be read here)."""
    s = next((s for s in input_structures(dict(spec, inputs=dict(spec["inputs"],
                                                                 files=spec["inputs"]["files"][:1])))), None)
    return None if s is None else s.periodicity


def _other_code_defaults(spec: Dict[str, Any], i: int, cfg: Dict[str, Any], origins: Dict[str, str],
                         warnings: List[str]) -> Dict[str, Any]:
    """resolve_defaults of another code's step: its options as mace convert --code resolves them for the
    structure's dimensionality (the step's options over the code's defaults; codes.cli, one code path)."""
    from mace import codes
    from mace.codes import cli
    code, kind = cfg["code"], cfg["calculation_type"]
    backend = codes.get(code)
    resolved = cli._resolve_run(backend, code, kind, cli._method_class(backend), _dimensionality(spec),
                                dict(cfg.get("options") or {}), None, None)[3]
    settings = {k: r.value for k, r in resolved.items()}
    res = dict(cfg.get("resources") or {})
    return {"calc_type": spec["sequence"][i], "settings": settings,
            "settings_origin": origins.get("settings") or f"builtin ({codes.entry(code).label} defaults)",
            "resources": res, "origins": {k: "spec" for k in res}, "warnings": warnings}


def resolve_defaults(spec: Dict[str, Any], work_dir: Union[str, Path] = ".",
                     applied: Optional[Dict[str, Dict[str, str]]] = None) -> Dict[str, Any]:
    """Each step's settings and resources as the plan will have them, with
    where every value comes from: builtin, site ([resources],
    [resources.properties], [resources.<TYPE>] where a site sets one), env,
    parent (inherited from the step it is built from) or spec. Writes
    nothing."""
    from mace.submission import site as site_mod
    try:
        site = site_mod.load()
    except Exception:
        site = None
    plan = _base_plan(spec, work_dir)
    if spec["execution"]["walltime"]:
        from mace.workflow.manual_progress import _apply_walltime
        _apply_walltime(plan["step_configurations"], spec["execution"]["walltime"])
    spec_origins = apply_spec(plan, spec, applied=applied)
    cif = spec["inputs"]["type"] == "cif"
    warnings = step_warnings(spec)
    out: Dict[str, Any] = {}
    for i, t in enumerate(spec["sequence"]):
        key = f"{t}_{i + 1}"
        cfg = plan["step_configurations"][key]
        if cfg.get("code"):
            out[key] = _other_code_defaults(spec, i, cfg, spec_origins.get(key, {}), warnings.get(key, []))
            continue
        kind = "prop" if step_kind(t) == "d3" else "scf"
        res = dict(((cfg.get("slurm_config") or {}).get("resources")) or {})
        res.pop("mem_form", None)
        # the account the job script gets (site.plan_account): no key resolves it now (a plan from before 1.2.0);
        # None means no -A line at all
        if "account" not in res:
            from mace.submission.site import plan_account as _plan_account
            res["account"] = _plan_account(res, out=lambda t: None)
        so = spec_origins.get(key, {})
        origins = {}
        for k, v in res.items():
            if k in so:
                origins[k] = so[k] if str(so[k]).startswith("spec (") else "spec"
            elif k == "walltime" and spec["execution"]["walltime"]:
                origins[k] = "spec (execution.walltime)"
            else:
                origins[k] = _site_origin(site, k, kind, t, v) if site is not None else "builtin"
        if "settings" in so:
            settings_origin = so["settings"]
        elif i == 0:
            settings_origin = "builtin (cif2d12 defaults)" if cif else "deck"
        elif step_kind(t) == "d3":
            settings_origin = "builtin (opt2d3 defaults)"
        elif step_kind(t) == "TAU":
            settings_origin = "builtin (TAU defaults)"
        else:
            settings_origin = "parent"
        steps_of = spec.get("_steps")
        if steps_of is not None and "settings" not in so and i > 0:
            # a deck given for this step of a material (two decks that are its steps): the step's settings source
            given = [(m, d) for m, by_step in steps_of.input_steps(spec["sequence"]).items()
                     for s, d in list(by_step.items())[1:] if s == t]
            if given:
                others = len({r.run_name for r in steps_of.plan.rows}) > len(given)
                settings_origin = ("deck " + ", ".join(f"{Path(d).name} ({m})" for m, d in given)
                                   + (f"; {settings_origin} for the others" if others else ""))
        settings = copy.deepcopy(plan["cif_conversion_config"]) if (i == 0 and cif) else \
            {k: v for k, v in cfg.items() if k != "slurm_config"}
        freq = next((f for f, o in (spec.get("_inserted") or {}).items() if o == key), None)
        if freq is not None and ("settings" in so or (spec["steps"].get(freq) or {}).get("settings_file")):
            settings_origin = f"spec ({freq}'s settings)"        # decision 4: the FREQ's, carried to its OPT
        out[key] = {"calc_type": t, "settings": settings, "settings_origin": settings_origin,
                    "resources": res, "origins": origins, "warnings": warnings.get(key, [])}
        if freq is not None:
            out[key]["inserted_for"] = freq                      # put in by the check; the user did not write it
    return out


# ------------------------------------------------------------------ edges (version 2)
def input_structures(spec: Dict[str, Any]) -> List[Any]:
    """The structure of each input file: a CIF as mace convert reads it (ase), a deck's own geometry (CRYSTAL's
    reader); None for a file that cannot be read here (no ase: the plan's edge checks then know no periodicity)."""
    from mace import codes
    from mace.core.run import DEFAULT_CODE
    out: List[Any] = []
    for f in spec["inputs"]["files"]:
        if spec["inputs"]["type"] == "d12":
            out.append(codes.get(DEFAULT_CODE).input_structure(Path(f)))
            continue
        from mace.codes import cli
        try:
            atoms = cli._read_cif(Path(f))
        except (ImportError, cli._Refused, OSError, ValueError, KeyError, IndexError, StopIteration):
            out.append(None)
            continue
        out.append(cli._structure(atoms, cli.detected_pbc(atoms)))
    return out


def step_method(code: str, kind: str, options: Optional[Dict[str, Any]] = None) -> Any:
    """The method of a step in ``code``: its options' method.functional/method.dispersion (the user's method),
    else the code's own default (``mace convert --code``'s, codes.cli)."""
    from mace import codes
    from mace.codes import cli
    backend = codes.get(code)
    values = {k: v for k, v in (options or {}).items() if k in METHOD_MIRRORS}
    if "method.functional" not in values:
        resolved, _ = cli.resolve(code, kind, {})
        values.update({k: resolved[k] for k in METHOD_MIRRORS if resolved.get(k) is not None and k not in values})
    return cli._method(backend, cli._method_class(backend), values, None)


def _crystal_method(cfg: Dict[str, Any]) -> Any:
    """The method of CRYSTAL settings (a CIF start's conversion settings, a later step's method_modifications):
    the functional with -D3 when its dispersion is on (MACE's default: HSE06 with D3, the conversion defaults of
    run_mace.create_quick_workflow_plan), a Hartree-Fock method by its name."""
    from mace.methods import descriptor
    if str(cfg.get("method") or cfg.get("method_type") or "DFT").upper() == "HF":
        return descriptor(str(cfg.get("hf_method") or "UHF")) or descriptor("HSE06-D3")
    name = str(cfg.get("dft_functional") or cfg.get("functional") or cfg.get("new_functional") or "HSE06")
    d3 = cfg.get("use_dispersion", cfg.get("dispersion", True))
    if d3 and not name.upper().endswith("-D3") and descriptor(name + "-D3") is not None:
        name += "-D3"
    return descriptor(name) or descriptor("HSE06-D3")


def _first_intent(spec: Dict[str, Any]) -> Any:
    """What the plan says the first step asks for (the parent intent of the first edge, the contract's X-m5): a
    deck start's first deck; a CIF start's conversion settings (its settings file and overrides over MACE's
    defaults); a first step of another code, its options' method or the code's default."""
    from mace import codes
    from mace.core.intent import Intent
    from mace.core.run import DEFAULT_CODE
    seq = spec["sequence"]
    entry = spec["steps"].get(f"{seq[0]}_1") or {}
    if entry.get("code"):
        return Intent(method=step_method(entry["code"], _base(seq[0]), entry.get("options")))
    if spec["inputs"]["type"] == "d12":
        from mace.codes.base import has_facet
        backend = codes.get(DEFAULT_CODE)
        return backend.intent_from_input(Path(spec["inputs"]["files"][0])) if has_facet(backend, "electronic") \
            else Intent()
    cfg: Dict[str, Any] = {}
    if entry.get("settings_file"):
        try:
            cfg.update(json.loads(Path(entry["settings_file"]).read_text()))
        except (OSError, ValueError):
            pass
    cfg.update(entry.get("overrides") or {})
    return Intent(method=_crystal_method(cfg))


def _child_spec(spec: Dict[str, Any], i: int) -> Any:
    """Step ``i`` as check_edge's child: its kind, code and method, with its handoff answers and whether the user
    set the method (another code's options, a CRYSTAL step's method_modifications). A CRYSTAL step after another
    code's step is the engine's child (``handoff_in.step_settings`` of its overrides and settings file: F456-172),
    so the check names what the deck writes."""
    from mace.core.calc_types import get_kind
    from mace.core.calculation import CalculationSpec
    from mace.core.run import DEFAULT_CODE
    from mace.workflow.status import parent_index
    t = spec["sequence"][i]
    entry = spec["steps"].get(f"{t}_{i + 1}") or {}
    code = step_code(spec, i)
    p = parent_index(list(spec["sequence"]), i) if i else None
    extra: Dict[str, Any] = {}
    if entry.get("code"):
        options = entry.get("options") or {}
        method = step_method(code, _base(t), options)
        method_set, dispersion_set = "method.functional" in options, "method.dispersion" in options
    elif p is not None and step_code(spec, p) != DEFAULT_CODE:
        from mace.codes.crystal import handoff_in
        freq = next((f for f, o in (spec.get("_inserted") or {}).items() if o == f"{t}_{i + 1}"), None)
        source = (spec["steps"].get(freq) or {}) if freq is not None else entry      # decision 4: the FREQ's file
        data = json.loads(Path(source["settings_file"]).read_text()) if source.get("settings_file") else None
        mapped = handoff_in.step_settings(entry.get("overrides") or {}, _base(t), data,
                                          file_kind="FREQ" if freq is not None else None)
        method, method_set, dispersion_set = mapped.method, mapped.method_set, mapped.dispersion_set
        extra["overrides"] = mapped.overrides
    else:
        mm = (entry.get("overrides") or {}).get("method_modifications") or {}
        method_set, dispersion_set = bool(mm.get("new_functional")), "use_dispersion" in mm
        method = _crystal_method(mm if method_set else {})
    md = None
    if get_kind(_base(t)).time_evolution:
        from mace.core.dynamics import MDIntent
        md = MDIntent()
    return CalculationSpec(method=method, calc_type=_base(t), code=code, md=md,
                           settings={"handoff": dict(entry.get("handoff") or {}), "method_set": method_set,
                                     "dispersion_set": dispersion_set, **extra})


def edge_verdicts(spec: Dict[str, Any], *, ctx: Any = None,
                  structures: Optional[List[Any]] = None) -> Dict[str, Dict[str, Any]]:
    """check_edge (mace.codes.handoff: the one plan-time check of every surface) for each edge of a validated
    version 2 spec whose two codes differ or whose parent is an MD step, on each input structure (the first
    refusal wins). The verdict intent of an edge is the parent intent of the next. {step key: {"parent",
    "parent_code", "child", "structure", "parent_intent", "verdict"}}; a version 1 spec has none."""
    if spec.get("version") != 2:
        return {}
    from mace.codes.handoff import check_edge
    from mace.workflow.status import parent_index
    seq = spec["sequence"]
    if structures is None:
        structures = input_structures(spec)
    candidates = [s for s in structures if s is not None] or [None]
    intents = {0: _first_intent(spec)}
    branched = set(frame_branches(spec))
    out: Dict[str, Dict[str, Any]] = {}
    for i in range(1, len(seq)):
        key = f"{seq[i]}_{i + 1}"
        p = parent_index(list(seq), i)
        code, pcode = step_code(spec, i), step_code(spec, p)
        child = _child_spec(spec, i)
        if key in branched and _base(seq[i]) == "TAU":
            # the engine never runs a TAU step in a branch (BRANCH_TAU_NOT_RUN): refused when the plan is checked
            from mace.core.handoff import HandoffVerdict
            from mace.core.refusal import Refusal
            out[key] = {"parent": f"{seq[p]}_{p + 1}", "parent_code": pcode, "child": child, "structure": None,
                        "parent_intent": intents[p],
                        "verdict": HandoffVerdict("refused", refusals=(Refusal(BRANCH_TAU_NOT_RUN),))}
            intents[i] = intents[p]
            continue
        if code == pcode and _base(seq[p]) != "MD":
            own = child.method if child.settings.get("method_set") else None
            intents[i] = dataclasses.replace(intents[p], method=own) if own is not None else intents[p]
            continue
        pentry = spec["steps"].get(f"{seq[p]}_{p + 1}") or {}
        # the parent step's options as the user set them (step 5c reads lammps.supercell's origin)
        planned = {k: {"value": v, "origin": "user"} for k, v in (pentry.get("options") or {}).items()}
        verdict, used = None, None
        for s in candidates:
            v = check_edge(pcode, _base(seq[p]), child, structure=s, parent_intent=intents[p], ctx=ctx,
                           answers=child.settings["handoff"], parent_options=planned or None)
            if verdict is None or v.status == "refused":
                verdict, used = v, s
            if v.status == "refused":
                break
        out[key] = {"parent": f"{seq[p]}_{p + 1}", "parent_code": pcode, "child": child, "structure": used,
                    "parent_intent": intents[p], "verdict": verdict}
        intents[i] = verdict.intent if verdict.intent is not None else intents[p]
    return out


def check_edges(spec: Dict[str, Any], edges: Dict[str, Dict[str, Any]]
                ) -> Tuple[Dict[str, Dict[str, str]], List[str]]:
    """The plan-time rules on ``edge_verdicts`` (the mixed-code contract §4.5): a refused edge is S6 (with its fix),
    an unanswered md_supercell S11; a default check_edge applied (lammps_supercell's rule) is recorded with its
    note, as is the note of an OPT put before a FREQ. ({step key: the applied answers}, the notes); SpecError."""
    from mace import codes
    from mace.codes.handoff import FREQ_REOPTIMIZE, LAMMPS_SUPERCELL_RULE
    applied: Dict[str, Dict[str, str]] = {}
    notes: List[str] = []
    keys = [f"{t}_{j + 1}" for j, t in enumerate(spec["sequence"])]
    for key, opt_key in (spec.get("_inserted") or {}).items():
        label = codes.entry(step_code(spec, keys.index(key))).label
        entry = spec["steps"].get(opt_key) or {}
        said = INSERTED_TAKES.format(freq=key) if entry.get("overrides") or (spec["steps"].get(key) or {}).get(
            "settings_file") else ""
        notes.append(f"{key}: {FREQ_REOPTIMIZE.format(child=label)} ({opt_key}{said})")
    for key, e in edges.items():
        v = e["verdict"]
        if v.status == "refused":
            raise SpecError(edge_refusal(key, v.refusals[0]))
        why = _deck_setting_refusal(spec, key, e)
        if why:
            raise SpecError(why)
        given = e["child"].settings.get("handoff") or {}
        for a in v.asks:
            if a.answered is None:
                if a.id == "md_supercell":
                    raise SpecError(SUPERCELL_UNANSWERED.format(key=key, question=a.question))
                raise SpecError(f"steps.{key}: {a.question}; set steps.{key}.handoff.{a.id} to "
                                f"{' or '.join(a.choices)}")
            if a.id not in given:
                applied.setdefault(key, {})[a.id] = a.answered
        if (applied.get(key) or {}).get("lammps_supercell"):
            notes.append(f"{key}: " + LAMMPS_SUPERCELL_RULE.format(child=codes.entry(e["child"].code).label))
    return applied, notes


def _deck_setting_refusal(spec: Dict[str, Any], key: str, edge: Dict[str, Any]) -> Optional[str]:
    """Why the deck of a CRYSTAL step after another code's step cannot take one of the step's settings with the method
    and basis set it is written with (the verdict's: the ladder's with the parts the step sets), as the run refuses it
    (``handoff_in.options_for`` → ``settings_refusal``); None when it can, or when no structure is known."""
    from mace.core.run import DEFAULT_CODE
    child, v, structure = edge["child"], edge["verdict"], edge.get("structure")
    if child.code != DEFAULT_CODE or edge.get("parent_code") == DEFAULT_CODE or structure is None \
            or "overrides" not in child.settings:
        return None
    from mace.codes.crystal import handoff_in
    method = v.intent.method if v.intent is not None and v.intent.method is not None else child.method
    options = handoff_in.options_for(dataclasses.replace(child, method=method, settings=dict(child.settings,
                                                                                            overrides={})),
                                     handoff_in._DIMENSIONALITY[sum(bool(x) for x in structure.pbc)])
    options.update(child.settings["overrides"])
    found = handoff_in.settings_refusal(options)
    if found is None:
        return None
    entry = spec["steps"].get(key) or {}
    where = "settings_file" if found[0] not in (entry.get("overrides") or {}) and entry.get("settings_file") \
        else "overrides"
    return f"steps.{key}.{where}.{found[0]}: {found[1]}"


def frame_branches(spec: Dict[str, Any]) -> List[str]:
    """The steps after a step whose frame rule samples an MD run (handoff.frame "sample:K"), and every step after
    those: each sampled frame heads its own branch through the rest of the sequence (Marcus, round 38: "2a")."""
    from mace.workflow.status import parent_index
    seq = spec["sequence"]
    marked: set = set()
    for i in range(1, len(seq)):
        p = parent_index(list(seq), i)
        frame = str(((spec["steps"].get(f"{seq[p]}_{p + 1}") or {}).get("handoff") or {}).get("frame") or "")
        if frame.strip().lower().startswith("sample") or p in marked:
            marked.add(i)
    return [f"{seq[i]}_{i + 1}" for i in sorted(marked)]


def _other_code_entry(entry: Dict[str, Any], calc_type: str, applied: Dict[str, str]) -> Dict[str, Any]:
    """The plan entry of another code's step: its code, kind, options and handoff answers (with the defaults the
    check applied), and the resources the spec set; nothing of CRYSTAL's."""
    out: Dict[str, Any] = {"code": entry["code"], "calculation_type": _base(calc_type)}
    if entry.get("options"):
        out["options"] = copy.deepcopy(entry["options"])
    handoff = dict(entry.get("handoff") or {}, **applied)
    if handoff:
        out["handoff"] = handoff
    if entry.get("resources"):
        out["resources"] = copy.deepcopy(entry["resources"])
    return out


def _apply_v2(plan: Dict[str, Any], spec: Dict[str, Any], applied: Optional[Dict[str, Dict[str, str]]]) -> None:
    """A version 2 plan's own keys (the mixed-code contract §4.3): plan_version, another code's step entries, every
    step's handoff answers, the OPT put before a FREQ, frame_branches."""
    applied = applied or {}
    plan["plan_version"] = PLAN_VERSION
    cfgs = plan["step_configurations"]
    inserted = spec.get("_inserted") or {}
    for i, t in enumerate(spec["sequence"]):
        key = f"{t}_{i + 1}"
        entry = spec["steps"].get(key) or {}
        if entry.get("code"):
            cfgs[key] = _other_code_entry(entry, t, applied.get(key) or {})
            continue
        handoff = dict(entry.get("handoff") or {}, **(applied.get(key) or {}))
        if key in inserted:
            handoff.update(freq_geometry="reoptimize", inserted=inserted[key])
        if handoff:
            cfgs[key]["handoff"] = handoff
        freq = next((f for f, o in inserted.items() if o == key), None)
        if freq is not None and cfgs.get(freq, {}).get("expert_config_file"):
            # the FREQ's settings file, read by the OPT put before it for its SCF settings (decision 4)
            cfgs[key]["expert_config_file"] = cfgs[freq]["expert_config_file"]
            cfgs[key]["settings_file_of"] = "FREQ"
    for key in frame_branches(spec):
        cfgs[key]["frame_branches"] = True


def plan_checks(spec: Dict[str, Any], *, ctx: Any = None, edges: Optional[Dict[str, Dict[str, Any]]] = None
                ) -> Tuple[Dict[str, Dict[str, str]], List[str]]:
    """What a version 2 spec must pass before its plan is written: no step of a code that is never submitted (a
    development fake), and every edge (check_edges). (the applied answers, the notes); SpecError."""
    if spec.get("version") != 2:
        return {}, []
    from mace import codes
    for i, t in enumerate(spec["sequence"]):
        code = (spec["steps"].get(f"{t}_{i + 1}") or {}).get("code")
        refusal = codes.submission_refusal(code) if code else None
        if refusal is not None:
            raise SpecError(f"steps.{t}_{i + 1}: {refusal.reason}")
    return check_edges(spec, edge_verdicts(spec, ctx=ctx) if edges is None else edges)


# ------------------------------------------------------------------ build
def build_plan(spec: Dict[str, Any], work_dir: Union[str, Path], db_path: str = "materials.db"
               ) -> Tuple[Path, str, Dict[str, Any]]:
    """Write the spec's plan in ``work_dir`` (and, for decks, its job
    scripts, as ``mace submit --progress`` does). Returns (plan file,
    workflow id, plan)."""
    work_dir = Path(work_dir).resolve()
    ex = spec["execution"]
    files = [Path(f) for f in spec["inputs"]["files"]]
    meta = {"label": spec.get("label"), "spec_version": spec["version"],
            "template": spec.get("template"), "source": spec.get("_source")}
    applied, notes = plan_checks(spec)

    for msgs in step_warnings(spec).values():
        for m in msgs:
            print(f"Warning: {m}")
    for m in notes:
        print(f"Note: {m}")

    def finish(plan: Dict[str, Any], workflow_id: str) -> None:
        apply_spec(plan, spec, work_dir, workflow_id, applied=applied)
        # the follow-up rule for PPAN, as the interactive planner applies it (planner.propagate_step_ppan): a
        # later CRYSTAL step without a PPAN answer gets its parent step's false
        from mace.workflow.planner import propagate_step_ppan
        cfgs = plan["step_configurations"]
        propagate_step_ppan(list(spec["sequence"]), {k: v for k, v in cfgs.items() if not v.get("code")},
                            plan.get("cif_conversion_config"))
        if not ex["auto_progression"]:
            plan.setdefault("execution_settings", {})["auto_progression"] = False
        if ex.get("guessp_restart") is not None:
            plan.setdefault("execution_settings", {})["guessp_restart"] = ex["guessp_restart"]

    if spec["inputs"]["type"] == "d12":
        from mace.workflow.manual_progress import build_progress_plan
        holder: Dict[str, Any] = {}

        def customize(plan, workflow_id):
            finish(plan, workflow_id)
            plan["spec"] = meta
            if spec.get("label"):
                plan["label"] = spec["label"]
            holder["id"] = workflow_id

        plan_file, workflow_id, _ = build_progress_plan(
            work_dir=work_dir, db_path=db_path, input_files=files,
            progress=spec.get("template") or "spec", max_jobs=ex["max_jobs"],
            walltime=ex["walltime"], job_arrays=ex["job_arrays"],
            sequence=list(spec["sequence"]), customize=customize)
    else:
        from mace.workflow.context import new_workflow_id
        from mace.workflow.manual_progress import _apply_walltime
        from mace.workflow.planner import WorkflowPlanner
        planner = WorkflowPlanner(str(work_dir), db_path)
        plan = _base_plan(spec, planner.work_dir)
        if spec["inputs"].get("names"):
            # input_names: {resolved path of an input file: its run name}, present only when two inputs share a
            # name (mace.core.names). The run name is the key a structure has in every later section of the plan,
            # its step folders and its study's name; a reader asks names.run_name(plan["input_names"], path)
            plan["input_names"] = dict(spec["inputs"]["names"])
        if ex["walltime"]:
            _apply_walltime(plan["step_configurations"], ex["walltime"])
        workflow_id = new_workflow_id(planner.work_dir)
        finish(plan, workflow_id)
        if spec.get("_magnetic"):
            # several orderings (MAG-SPEC §12.2 "The plan's keys"): the engine, the status and the choice read these
            plan["magnetic"] = json.loads(json.dumps(spec["_magnetic"]["plan"]))
            if spec["_magnetic"]["choice"] is not None:
                plan["step_configurations"][spec["_magnetic"]["first"]]["magnetic_choice"] = \
                    dict(spec["_magnetic"]["choice"])
        plan["workflow_id"] = workflow_id
        plan["spec"] = meta
        if spec.get("label"):
            plan["label"] = spec["label"]
        plan_file = planner.save_workflow_plan(plan)
    # the spec as launched, next to its settings copies, in the form validate_spec reads
    # (`mace workflow --spec` runs it again): template or sequence, execution without unset
    # values, label and description only when set
    copy: Dict[str, Any] = {"version": spec["version"]}
    for k in ("label", "description"):
        if spec.get(k) is not None:
            copy[k] = spec[k]
    copy["inputs"] = spec["inputs"]
    if spec["inputs"].get("names"):
        # the run names are settled again when the copy is read; a name the workflow file gave stays with its file
        given = spec.get("_given") or {}
        copy["inputs"] = {"type": spec["inputs"]["type"],
                          "files": [{"file": f, "name": given[f]} if f in given else f
                                    for f in spec["inputs"]["files"]]}
        if spec["inputs"].get("magnetic") is not None:
            copy["inputs"]["magnetic"] = spec["inputs"]["magnetic"]
    if spec.get("template"):
        copy["template"] = spec["template"]
    else:
        copy["sequence"] = spec["sequence"]
    copy["steps"] = spec.get("steps") or {}
    copy["execution"] = {k: v for k, v in ex.items() if v is not None}
    d = spec_dir(work_dir, workflow_id)
    d.mkdir(parents=True, exist_ok=True)
    (d / "spec.json").write_text(json.dumps(copy, indent=2) + "\n")
    plan = json.loads(Path(plan_file).read_text())
    return Path(plan_file), workflow_id, plan
