"""The workflow builder's server side (GUI_WORKFLOW_DESIGN.md sections 3-6,
Phase 4): a workflow made in the GUI is a **workflow spec** the CLI turns
into its plan, and it is launched by the CLI. The GUI never writes a plan,
a job script or a deck.

* **Spec.** The builder's draft (structures, steps, per-step settings and
  resources) becomes ``spec.json`` plus one settings file per step whose
  Calculation Setup form was changed, in
  ``<folder>/workflow_configs/gui_specs/<label>_<time>/``. ``<folder>`` is
  the folder of the structures: the CLI runs there.
* **CLI only.** ``mace workflow --spec SPEC --json`` (check only: each
  step's resources and settings with where they come from),
  ``mace workflow --spec SPEC --write-plan --json`` (the plan; it prints the
  launch command), then that command: ``mace workflow --execute PLAN``
  (CIFs) or ``mace submit --progress-plan PLAN <decks>`` (decks).
* **Preview == run.** The preview runs exactly those commands in a staged
  copy of the folder with ``slurm_preview_shim`` first on PATH (read-only
  SLURM queries reach the cluster, state changes are recorded), as Submit's
  preview does (submit.py). It shows the plan, the job-script templates,
  each structure's first deck and job script, and the later steps of one
  structure as the engine writes them from stand-in parents (projection.py:
  labeled "projected"). The run writes the same spec at the same place in
  the real folder and runs the same commands; its job scripts are compared
  with the preview's.
* **Once.** A run needs a fresh, unused preview id (HMAC, 15 minutes)
  whose inputs have not changed since; only one GUI launch at a time per
  folder (an O_EXCL lock file); structures with unfinished steps in this
  folder's workflows are refused; a network-bound server refuses the run.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import socket
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import clirun
from . import submit as sub
from . import slurm_preview_shim as shim
from . import workflow_spec_step as spec_step
# opt2d12's modules (Crystal_d12/d12_calc_elastic.py): steps after an OPT or SP, nothing built from them
from mace.constants import HARTREE_TO_EV
from mace.core.calc_types import kinds as _kinds
from mace.queue import trust
from mace.utils.own_programs import module_argv
from mace.workflow.common.constants import MODULE_STEP_TYPES, STAND_IN_FERMI_AU

SPEC_DIR = "workflow_configs/gui_specs"
DEFAULT_CODE_NAME = "crystal"        # mace.core.run.DEFAULT_CODE: a step that names no code
UI_DRAFT_NAME = "builder_draft.json"
LOCK_NAME = ".gui_launch.lock"
LOCK_STALE_S = 1800.0
MIRROR_MARKER = ".mace_preview_mirror"
MAX_INPUTS = 2000
D3_TYPES = tuple(k.name for k in _kinds(domains={"electronic"}) if k.stage == "properties")
METHOD_FIELDS = ("functional", "dispersion")
# A later SCF step's method rows, as Calculation Setup's follow-up lists them: the method type (Hartree-Fock or DFT),
# the functional and its dispersion, and the D3 form and gCP correction (step keys dispersion_form, gcp)
METHOD_ROWS = ("method",) + METHOD_FIELDS + ("dispersion_form", "gcp")
# The GUESSP restart row of every later SCF step: one value for the whole workflow, the spec's
# execution.guessp_restart (the engine's guessp_chain), shown on each step and stored once
GUESSP_ROW = "guessp_restart"
GUESSP_HELP = "every SCF step of this workflow restarts from its parent step's wavefunction (GUESSP)"
# A later SCF step's DFT grid and SCF block: each inherited from the structure's parent step unless set here
# (the spec's grid_modifications, tolerance_modifications and scf_modifications)
# (and its spin polarization, the spec's scf_modifications SPIN, and its k-point mesh, kpoint_modifications)
# (and its PPAN, scf_modifications PPAN: unless set here, the structure's parent step's, ppan_of)
# The k-point mesh row is Calculation Setup's opt2d12 patch row (k_points_for_all_files, the key opt2d12 reads
# for a mesh): its answer goes to the CLI as that patch, and to the spec as kpoint_modifications.
KMESH = "k_points_for_all_files"
SCF_FIELDS = ("dft_grid", "tolerance", "maxcycle", "fmixing", "scf_method", "levshift", "levshift_values",
              "spinlock", "smearing", "smear_width", "spin", "ppan", "scf_direct", "histdiis", "histdiis_size",
              "memory_sizes", "biposize", "exchsize", KMESH)
# What a later SCF step's form can change, per step type: the functional, the basis set, the DFT grid and the
# SCF block on every SCF step; OPT's type and convergence; FREQ's template, NUMDERIV and IR. Everything else
# stays what the structure's parent step had.
LATER_FIELDS = {
    "OPT": METHOD_ROWS + ("basis_set",) + SCF_FIELDS + ("opt_type", "opt_convergence"),
    "SP": METHOD_ROWS + ("basis_set",) + SCF_FIELDS,
    "FREQ": METHOD_ROWS + ("basis_set",) + SCF_FIELDS + ("freq_template", "numderiv", "ir"),
}
# A FREQ step whose template is the phonon band structure: its supercell (SCELPHONO) too, as "auto" (the
# smallest that makes the path's points exact, worked out from each structure's path when its deck is
# written), "1 1 1" (Γ only) or "n1 n2 n3" (rounds 27, 28; decision 58). Unset, the template's own.
PHONON_SUPERCELL = "phonon_supercell"
PHONON_TEMPLATES = ("Phonon band structure", "6")
RESOURCE_KEYS = ("ntasks", "walltime", "memory", "memory_per_cpu", "account", "account_source", "constraint",
                 "partition", "exclude")
NO_TEMPLATES = ("custom", "interactive")
LABEL_RE = re.compile(r"^[A-Za-z0-9._+-]{1,64}$")
STEP_KEY_RE = re.compile(r"^([A-Z+]+[0-9]*)_(\d+)$")
# the last line of a Python traceback: "<Exception>: <message>"
_EXC_LINE = re.compile(r"^(?:[A-Za-z_]\w*\.)*([A-Za-z_]\w*(?:Error|Exception)): (.*)$")
_MISSING_PROGRAM = re.compile(r"No such file or directory: '([^'/]+)'$")
_ABS_PATH = re.compile(r"(?<![\w.])/(?:[^\s'\"/]+/)*([^\s'\"/]+)")


def projection_failure(pj: Any, stderr: Optional[str]) -> str:
    """Why the later steps could not be previewed, as one sentence a user can act on: the projection's own refusal,
    else the message of the error it stopped with (a missing program by its name), never the traceback, the exception's
    class or a full path."""
    if isinstance(pj, dict) and pj.get("error"):
        text = str(pj["error"]).strip()
    else:
        lines = [x.strip() for x in (stderr or "").splitlines() if x.strip()]
        last = next((x for x in reversed(lines) if _EXC_LINE.match(x)), lines[-1] if lines else "")
        m = _EXC_LINE.match(last)
        miss = _MISSING_PROGRAM.search(last) if m and m.group(1) == "FileNotFoundError" else None
        if miss:
            return f"{miss.group(1)} was not found on this machine."
        text = m.group(2).strip() if m else last
    text = _ABS_PATH.sub(lambda x: x.group(1), text)
    if not text:
        return "the preview stopped without saying why."
    return text if text.endswith((".", "!", "?")) else text + "."


NOT_WRITING = re.compile(r"Not writing \S+?\.d12: (.+)$", re.M)
# opt2d12's refusal of an ELASTIC/EOS/QHA/CPHF deck (d12_calc_elastic.resolve_for_opt2d12)
NOT_WRITING_MODULE = re.compile(r"Not writing the (?:ELASTIC|EOS|QHA|CPHF) deck: (.+)$", re.M)

# Plain words for the builder (a student who never used the CLI reads these).
CALC_HELP = {
    "OPT": "Geometry optimization: moves the atoms (and the cell) to the lowest-energy structure.",
    "SP": "Single point: one SCF calculation on the optimized structure; it writes the wavefunction "
          "the property steps read.",
    "FREQ": "Vibrational frequencies at Γ (phonons; IR and Raman intensities when asked for).",
    "BAND": "Band structure along the high-symmetry path of the Brillouin zone.",
    "DOSS": "Density of states (total and projected).",
    "TRANSPORT": "Transport properties (conductivity, Seebeck coefficient) from the band structure.",
    "CHARGE+POTENTIAL": "Charge density and electrostatic potential maps.",
    "ORBITALS": "Every orbital as Molden files, at Γ and the band-edge k points (one file for a molecule), "
                "to draw single orbitals.",
    "XFAC": "X-ray structure factors of the SCF density and the powder pattern drawn from them (mace analyze pxrd, "
            "the PXRD tab)",
    "SPOLBP": "Spontaneous polarization by the Berry phase, relative to a reference structure's SCF output (the "
              "step's reference): two POLARI runs, then SPOLBP",
    "COOP": "Bonding populations (COOP and COHP) between the bonded atoms: which energies bond and which "
            "antibond, and each bond's integral to the Fermi level.",
    "TAU": "Relaxation time for TRANSPORT from deformation potentials: strained single points of the SP "
           "(4 per axis), fitted to E1 and C, with the masses from BAND and DOSS. TRANSPORT then runs with "
           "RELAXTIM = τ (10 fs, with the reason, when τ cannot be computed).",
    "ELASTIC": "Elastic constants (ELASTCON), with piezoelectric (ELAPIEZO, PIEZOCON, PIEZOCP) or photoelastic "
               "(PHOTOELA) constants: strained cells of the optimized structure, one CRYSTAL job.",
    "EOS": "Equation of state: energy against volume around the optimized cell, the bulk modulus and its "
           "pressure derivative (3D crystals).",
    "QHA": "Quasi-harmonic approximation: Γ phonons at several volumes, thermal expansion and thermodynamics "
           "against temperature (3D crystals).",
    "CPHF": "Dielectric response (CPHF/KS): polarizability and dielectric tensors, optionally the "
            "hyperpolarizabilities and frequency-dependent values.",
}


class BuildError(sub.SubmitError):
    """A draft the builder must correct (HTTP 400)."""


# ------------------------------------------------------------------ templates
def calc_kind(calc_type: str) -> str:
    return "d3" if base_type(calc_type) in D3_TYPES else "d12"


def base_type(calc_type: str) -> str:
    return calc_type.rstrip("0123456789") or calc_type


def templates_info() -> Dict[str, Any]:
    from mace.workflow.common.constants import (CALC_TYPES, WORKFLOW_TEMPLATE_DESCRIPTIONS,
                                                WORKFLOW_TEMPLATES)
    from mace.workflow.common.constants import planner_template_numbers
    nums = planner_template_numbers()          # the number the CLI's template menu gives each
    temps = [{"name": n, "sequence": list(seq), "help": WORKFLOW_TEMPLATE_DESCRIPTIONS.get(n, " → ".join(seq)),
              "num": nums.get(n)}
             for n, seq in WORKFLOW_TEMPLATES.items() if n not in NO_TEMPLATES]
    types = {t: {"name": v.get("name", t), "help": CALC_HELP.get(t, v.get("name", t)),
                 "depends_on": list(v.get("depends_on") or []), "kind": calc_kind(t),
                 "repeatable": t in ("OPT", "SP")}
             for t, v in CALC_TYPES.items()}
    return {"templates": temps, "calc_types": types, "first_types": {"cif": ["OPT", "SP"]}, "codes": code_list(),
            "magnetic": magnetic_info()}


# ------------------------------------------------------------------ several magnetic orderings (MAG-SPEC §12.2)
#: "Continue with" (the first step's magnetic_choice): the page's choices, as the planner numbers them
CONTINUE_CHOICES = (("lowest", "The lowest ordering"),
                    ("within", "Every ordering within {mev} meV of the lowest"),
                    ("all", "Every ordering"))
CONTINUE_LABEL = "Continue with"
WITHIN_MEV = 5.0


def magnetic_info() -> Dict[str, Any]:
    """What the page shows for a rule that can give several orderings (MAG-SPEC §12.2): whether the choice among them
    is built (``mace.magnetic.workflow.choice_available``: without it every ordering runs through every step and no
    "Continue with" row is shown), the choices, and why a TAU step and a fitted relaxation time are grayed then."""
    from mace.magnetic import workflow as mag_wf
    return {"choice_available": mag_wf.choice_available(), "every": mag_wf.EVERY_ORDERING,
            "label": CONTINUE_LABEL, "within_mev": WITHIN_MEV,
            "choices": [{"value": v, "label": lab} for v, lab in CONTINUE_CHOICES],
            "tau_refused": mag_wf.TAU_REFUSED}


def magnetic_rule(answers: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The first step's Magnetic order answers as the spec's ``inputs.magnetic`` rule (form 1: the batch rule's keys,
    ``mace.gui.batch.magnetic_values``), None when no order is set."""
    from . import batch
    values = batch.magnetic_values(answers or {})
    if not values.get("magnetic.order"):
        return None
    return {k[len(batch.MAGNETIC_PREFIX):]: v for k, v in values.items()}


def plain_answers(answers: Dict[str, Any]) -> Dict[str, Any]:
    """The first step's answers without the Magnetic order rows (they go to ``inputs.magnetic``, not to the
    conversion settings)."""
    return {k: v for k, v in (answers or {}).items() if not str(k).startswith("magnetic.")}


def magnetic_choice(inp: "Inputs", draft: Dict[str, Any], seq: List[str], rule: Dict[str, Any],
                    code: str) -> Optional[Dict[str, Any]]:
    """The first step's ``magnetic_choice`` for ``rule``: none when no structure gets several orderings (the spec
    refuses a choice then), ``{"rule": "all"}`` while the choice is not built, else the page's choice (the lowest by
    default)."""
    from mace.core import names
    from mace.magnetic import workflow as mag_wf
    run = {str(Path(f).resolve()): m for f, m in zip(inp.files, inp.materials)}
    try:
        planned = mag_wf.structures(rule=mag_wf.parse(rule, inp.folder)["rule"], studies=[], files=list(inp.files),
                                    listed=[], run_name=lambda p: run.get(str(Path(p).resolve()), names.name(p)),
                                    code=code,
                                    first_type=seq[0], choice=None, base_dir=inp.folder)
    except mag_wf.Refused:
        return {"rule": mag_wf.RULE_ALL}        # the check refuses the rule itself, with its own sentence
    if not planned.branched():
        return None
    if not mag_wf.choice_available():
        return {"rule": mag_wf.RULE_ALL}
    asked = ((draft.get("steps") or {}).get(f"{seq[0]}_1") or {}).get("magnetic_choice") or {}
    if asked.get("rule") == "all":
        return {"rule": mag_wf.RULE_ALL}
    if asked.get("rule") == "within":
        try:
            mev = float(asked.get("within_mev", WITHIN_MEV))
        except (TypeError, ValueError):
            raise BuildError("Continue with: the energy window is a number of meV")
        return {"rule": mag_wf.RULE_LOWEST, "within_mev": mev}
    return {"rule": mag_wf.RULE_LOWEST}


def code_list() -> List[Dict[str, Any]]:
    """The codes a workflow step can run here (mace.codes: registered, not hidden, not a development fake), CRYSTAL
    first: each with its product name and short label, its category (the Setup pane's Code row heading) and the
    kinds it runs (its capability record, as mace convert --code lists them; CRYSTAL's: the builder's step types)."""
    from mace import codes
    from mace.codes import cli
    from mace.core.run import DEFAULT_CODE
    from mace.workflow.common.constants import CALC_TYPES
    out = []
    for name in codes.names(include_dev=False):
        e = codes.entry(name)
        try:
            kinds = list(cli._calc_types(codes.get(name)))
        except (codes.UnknownCode, codes.CodeUnavailable):
            continue
        if name == DEFAULT_CODE:
            kinds = [k for k in CALC_TYPES if k in kinds]
        if kinds:
            out.append({"name": name, "label": e.display_name, "short": e.label, "category": e.category,
                        "category_label": codes.category_label(e.category), "kinds": kinds,
                        "default": name == DEFAULT_CODE})
    return out


def step_code(draft: Dict[str, Any], key: str) -> str:
    """A draft step's code (``steps[key].code``): CRYSTAL when it names none."""
    from mace.core.run import DEFAULT_CODE
    s = (draft.get("steps") or {}).get(key) if isinstance(draft.get("steps"), dict) else None
    code = s.get("code") if isinstance(s, dict) else None
    return code if isinstance(code, str) and code else DEFAULT_CODE


def parent_key(sequence: List[str], i: int) -> Optional[str]:
    from mace.workflow.status import parent_index
    j = parent_index(list(sequence), i)
    return None if j is None else f"{sequence[j]}_{j + 1}"


# ------------------------------------------------------------------ inputs
@dataclass
class Inputs:
    kind: str                     # cif | d12
    folder: Path                  # where the CLI runs (the structures' folder)
    files: List[Path]
    materials: List[str]          # each file's run name (mace.core.names; two steps of one material share it)
    plan: Any = None              # the names plan when the rule acted (files that give one material name)
    given: Dict[Path, str] = field(default_factory=dict)    # a CIF's name typed in "Runs as"
    refusal: Optional[str] = None  # why these files cannot start a workflow (two decks not shown to be one material)
    steps: bool = False           # two decks of one material run as its steps


def _material_id(p: Path) -> str:
    try:
        from mace.core.identity import material_id_from_file
        return material_id_from_file(str(p))
    except Exception:
        return p.stem


def scan_inputs(st, targets: Any, kind: Optional[str] = None) -> Inputs:
    """The structures a workflow starts from: CIFs or decks (.d12) of one
    folder, given as files or as the folder. A magnetic CIF (.mcif) is a CIF
    start: kind "cif" (mace convert and QE's writer read its site moments)."""
    CIF_SUFFIXES = (".cif", ".mcif")
    if not isinstance(targets, list) or not targets or len(targets) > MAX_INPUTS:
        raise BuildError("Pick CIF or .d12 files, or one folder of them")
    # a file is a path, or {"file": PATH, "name": NAME} (a CIF's name typed in "Runs as": the workflow file's form)
    typed: Dict[str, str] = {}
    for t in targets:
        if isinstance(t, dict):
            if set(t) - {"file", "name"} or not isinstance(t.get("file"), str) or not isinstance(t.get("name"), str):
                raise BuildError('A file is a path or {"file": PATH, "name": NAME}')
            typed[t["file"]] = t["name"].strip()
    paths = [st.resolve(str(t["file"] if isinstance(t, dict) else t)) for t in targets]
    dirs = [p for p in paths if p.is_dir()]
    if dirs:
        if len(paths) > 1:
            raise BuildError("Pick one folder, or files of one folder")
        d = dirs[0]
        # a symlink that leads out of the served folder is skipped, as the
        # Explorer skips it (never read, never named); one inside works
        entries = []
        for x in d.iterdir():
            try:
                r = x.resolve()
            except OSError:
                continue
            if (r == st.root or st.root in r.parents) and r.is_file():
                entries.append(x)
        cifs = sorted(x for x in entries if x.suffix.lower() in CIF_SUFFIXES)
        d12s = sorted(x for x in entries if x.suffix.lower() == ".d12")
        if kind == "cif" or (kind is None and cifs and not d12s):
            files = cifs
        elif kind == "d12" or (kind is None and d12s and not cifs):
            files = d12s
        elif cifs and d12s:
            raise BuildError(f"{st.rel(d) or 'This folder'} has CIF and .d12 files: pick the files to start from")
        else:
            raise BuildError(f"No CIF or .d12 files in {st.rel(d) or 'this folder'}")
        if not files:
            raise BuildError(f"No .{kind} files in {st.rel(d) or 'this folder'}")
    else:
        files = sorted(paths)
        for f in files:
            if not f.is_file():
                raise BuildError(f"{st.rel(f)} is not a file")
    kinds ={".cif" if f.suffix.lower() in CIF_SUFFIXES else f.suffix.lower() for f in files}
    if kinds - {".cif", ".d12"}:
        bad = [f.name for f in files if f.suffix.lower() not in (*CIF_SUFFIXES, ".d12")]
        raise BuildError(f"A workflow starts from CIF or .d12 files, not {', '.join(bad[:3])}")
    if len(kinds) > 1:
        raise BuildError("Start from CIF files or from .d12 decks, not both")
    if len({f.parent for f in files}) > 1:
        raise BuildError("Pick structures of one folder (the workflow runs in that folder)")
    for f in files:
        if not sub.path_ok(f):
            raise BuildError(f"File names with spaces or shell characters cannot run in a job; rename {f.name} "
                             f"(or its folder)")
    mats = [_material_id(f) for f in files]
    k = "cif" if ".cif" in kinds else "d12"
    if kind and kind != k:
        raise BuildError(f"The draft starts from {kind.upper()} files, these are {k.upper()}")
    given = {st.resolve(f): n for f, n in typed.items() if n}
    if given and k != "cif":
        raise BuildError("A deck runs under its material name; a name is given to a CIF")
    if not given and len(set(mats)) == len(mats):
        return Inputs(k, files[0].parent, files, mats)
    return _named_inputs(k, files, given)


def _named_inputs(kind: str, files: List[Path], given: Dict[Path, str]) -> Inputs:
    """Files that give one material name, named as the workflow file names them (``spec.validate_spec``): CIFs by
    ``mace.core.names.plan`` (a name typed in "Runs as" checked as the CLI checks it), decks by
    ``manual_progress.deck_inputs`` (two decks of one type each under a name of its own; an OPT and an SP deck shown
    to hold one structure the steps of one material; a pair not shown so: its refusal, nothing started)."""
    from mace.core import names
    refusal = None
    steps = False
    if kind == "cif":
        try:
            plan = names.plan([str(f) for f in files], explicit={str(f): n for f, n in given.items()})
        except ValueError as e:
            raise BuildError(str(e))
    else:
        from mace.workflow.manual_progress import deck_inputs
        try:
            got = deck_inputs(files)
            plan, steps = got.plan, bool(got.steps)
        except ValueError as e:
            refusal = str(e)
            plan = names.plan([str(f) for f in files])
    mats = [plan.by_path[str(f.resolve())].run_name for f in files]
    return Inputs(kind, files[0].parent, files, mats, plan if plan.acted else None, given, refusal, steps)


def inputs_view(st, inp: Inputs) -> Dict[str, Any]:
    out = {"type": inp.kind, "folder_rel": st.rel(inp.folder) if inp.folder != st.root else "",
           "files": [st.rel(f) for f in inp.files],
           "materials": [{"file": st.rel(f), "material_id": m} for f, m in zip(inp.files, inp.materials)]}
    if inp.kind == "d12":
        out["deck_types"] = sorted({sub.deck_calc_type(f) for f in inp.files})
        out["refused"] = input_refusals(inp)
    if inp.plan is not None:
        # T-N1 as the file list's table (File, Runs as, Why): shown only when the rule acted
        from mace.core import names
        from mace.workflow.manual_progress import inputs_table
        rel = {**{str(f): st.rel(f) for f in inp.files}, **{str(f.resolve()): st.rel(f) for f in inp.files}}
        out["names"] = [{"file": rel.get(r["file"], r["file"]), "runs_as": r["runs_as"], "why": r["why"],
                         "identical_to": rel.get(r["identical_to"], r["identical_to"]) if r["identical_to"] else None,
                         "given": r["why"] == names.WHY_USER}
                        for r in names.rows(inp.plan)]
        out["names_line"] = inputs_table(inp.plan, inp.steps)[0]
        out["names_editable"] = inp.kind == "cif"
    if inp.refusal:
        out["refusal"] = inp.refusal
    return out


def input_refusals(inp: Inputs) -> Dict[str, str]:
    """{step type: why} for the steps these inputs cannot have, which the
    builder grays out: ORBITALS when a deck is two-component (TWOCOMPON), on
    which CRYSTAL23 crashes (the spec check refuses it too)."""
    if inp.kind != "d12":
        return {}
    from mace.utils.calc_detection import is_two_component_run
    two_c = [f.name for f in inp.files if is_two_component_run(f)]
    if not two_c:
        return {}
    from mace.orbitals.kchoice import SOC_REFUSAL
    more = f" and {len(two_c) - 3} more" if len(two_c) > 3 else ""
    return {"ORBITALS": f"{', '.join(two_c[:3])}{more}: {SOC_REFUSAL}"}


# ------------------------------------------------------------------ the spec
_SCHEMA: Dict[str, Any] = {}


def setup_schema() -> Dict[str, Any]:
    """Calculation Setup's schema (the functional menus), read once."""
    if not _SCHEMA:
        from . import setup as gui_setup
        try:
            _SCHEMA.update(gui_setup.schema())
        except Exception:          # pragma: no cover - the form still works without the menus
            pass
    return _SCHEMA


def _hf_names() -> set:
    from . import setup as gui_setup
    return {n.upper() for n in gui_setup.hf_methods()}


def _schema_functionals() -> set:
    cats = setup_schema().get("functional_categories") or []
    if not cats:
        return set()
    return {str(f).upper() for c in cats for f in (c.get("functionals") or [])}


def draft_sequence(draft: Dict[str, Any]) -> Tuple[List[str], Optional[str]]:
    from mace.workflow.common.constants import WORKFLOW_TEMPLATES
    seq = draft.get("sequence")
    if not isinstance(seq, list) or not seq or not all(isinstance(s, str) for s in seq) or len(seq) > 30:
        raise BuildError("Add at least one step")
    from mace.workflow.common.constants import CALC_TYPES
    from mace.core.run import DEFAULT_CODE
    codes_of = [step_code(draft, f"{t}_{i + 1}") for i, t in enumerate(seq)]
    bad = [s for s, c in zip(seq, codes_of) if c == DEFAULT_CODE and base_type(s) not in CALC_TYPES]
    if bad:
        raise BuildError(f"not a workflow step type: {', '.join(bad[:3])} (the types are {', '.join(CALC_TYPES)})")
    if any(c != DEFAULT_CODE for c in codes_of):
        known = {c["name"]: c for c in code_list()}
        for i, (t, c) in enumerate(zip(seq, codes_of)):
            if c == DEFAULT_CODE:
                continue
            if c not in known:
                raise BuildError(f"{t}_{i + 1}: {c} is not a code a workflow runs here "
                                 f"(the codes are {', '.join(known)})")
            if base_type(t) not in known[c]["kinds"]:
                raise BuildError(f"{t}_{i + 1}: {known[c]['label']} does not run {base_type(t)} "
                                 f"(it runs {', '.join(known[c]['kinds'])})")
    tmpl = draft.get("template")
    if tmpl and (tmpl not in WORKFLOW_TEMPLATES or list(WORKFLOW_TEMPLATES[tmpl]) != list(seq)):
        tmpl = None                   # edited after a template was picked: a custom sequence
    return list(seq), tmpl


# ------------------------------------------------------------------ spin-orbit coupling
SOC_KEYS = ("soc", "soc_ecp", "soc_basis", "soc_guess", "smear", "soc_fmixing")
SOC_NO_RESTART = ("The builder starts a SOC single point from scratch: a restart (GUESSPSO, GUESSPNOSO) needs a "
                  "parent run known to be two-component or spin-polarized without symmetry, which the step before "
                  "is not known to be until it has run. Set soc_guess in the workflow spec by hand "
                  "(mace workflow --spec) when it is.")


def soc_patches(s: Dict[str, Any]) -> Dict[str, Any]:
    """A draft step's SOC choices (``steps[key].soc``) as the CLI's settings-file
    keys: nothing when SOC is off, empty values left out."""
    soc = s.get("soc") if isinstance(s, dict) else None
    if not isinstance(soc, dict) or soc.get("soc") is not True:
        return {}
    return {k: soc[k] for k in SOC_KEYS if soc.get(k) not in (None, "")}


def check_soc(key: str, calc_type: str, patches: Dict[str, Any], deck_start: bool = False) -> None:
    """SOC on this step: an SP step only (the CLI's reason otherwise), values
    checked by the CLI's own checks, from scratch only."""
    keys = [k for k in SOC_KEYS if k in patches]
    if not keys:
        return
    if deck_start:
        raise BuildError(f"{key}: the first step runs the decks as they are; make a SOC deck in Calculation Setup")
    from mace.workflow.spec import soc_refusal
    why = soc_refusal(calc_type)
    if why:
        raise BuildError(f"{key}: no spin-orbit coupling here. {why}")
    from . import setup as gui_setup
    for k in keys:
        if k == "soc_fmixing":
            # the CLI's own check (mace workflow --spec reads it the same way)
            from mace.workflow.spec import SpecError, _check_soc
            try:
                _check_soc(key, calc_type, {"soc": True, k: patches[k]}, False)
            except SpecError as e:
                raise BuildError(str(e))
            continue
        try:
            gui_setup.check_soc_value(k, patches[k])
        except gui_setup.SetupError as e:
            raise BuildError(f"{key}: {e}")
    if patches.get("soc_guess") is not None:
        raise BuildError(f"{key}: {SOC_NO_RESTART}")


def soc_group(inp: Inputs, seq: List[str], i: int) -> Dict[str, Any]:
    """What the step form's Spin-orbit coupling group shows: whether this step
    takes SOC, else why not (the CLI's words), and the CLI's own tables."""
    from mace.workflow.spec import soc_refusal
    why = soc_refusal(seq[i])
    if why is None and i == 0 and inp.kind == "d12":
        why = ("The first step runs your decks as they are. Make a SOC deck in Calculation Setup "
               "(or mace opt2d12 / mace convert with \"soc\": true) and start from it.")
    info = setup_schema().get("soc") or {}
    stutsc = None
    if why is None:
        from . import setup as gui_setup
        stutsc = gui_setup.stutsc_refusals(inp.files)      # STUTSC grayed out as in Setup (soc_ecp.py's table)
    return {"applies": why is None, "reason": why, "restart_reason": SOC_NO_RESTART, "stutsc": stutsc,
            "metal_smear": info.get("metal_smear"), "ecp_forms": info.get("ecp_forms") or ["inpsoc", "stutsc"],
            "soc_basis_families": info.get("soc_basis_families") or ["pob-tzvp-rev2-soc"],
            "guesses": info.get("guesses") or ["guesspso", "guesspnoso"]}


# A SOC deck needs explicit basis input (no BASISSET: soc_ecp.BASISSET_REFUSAL). The external library a
# step's SOC deck is written with when its basis is an internal set, and the official SOC set that matches
# a library's valence shells (pob-TZVP-rev2-SOC: pob-TZVP-rev2's shells with CRYSTAL's STUTSC ECP).
SOC_EXTERNAL_FOR = {"POB-TZVP-REV2": "full.basis.triplezeta", "POB-DZVP-REV2": "full.basis.doublezeta"}
SOC_SET_FOR = {"full.basis.triplezeta": "pob-tzvp-rev2-soc", "full.basis.triplezeta.rev2022": "pob-tzvp-rev2-soc"}


def _soc_tables():
    """d12_constants, basis_library and soc_ecp: the deck writer's own tables."""
    from mace.workflow.spec import _d12_constants
    C = _d12_constants()
    from mace.codes.crystal.d12 import basis_library as BL
    from mace.codes.crystal.d12 import soc_ecp as E
    return C, BL, E


def soc_takes(functional: str, d3: bool) -> bool:
    """Whether a two-component deck takes this Functional row choice with D3 on or off: the DFT block opt2d12
    writes for it (d12_writer.write_dft_section: PBE with D3 as PBE-D3, mPW1PW91 with D3 as PW1PW-D3, PBESOL
    as PBESOLXC) has no keyword the SOC deck check refuses (soc_ecp: TWOC_FUNCTIONALS, TWOC_D3_FUNCTIONALS,
    the EXCHANGE/CORRELAT pairs), so bare PBE is not taken while PBE with D3 is."""
    import io
    _, _, E = _soc_tables()
    from mace.codes.crystal.d12 import d12_writer
    buf = io.StringIO()
    try:
        d12_writer.write_dft_section(buf, str(functional), bool(d3), "DEFAULT", False)
    except (TypeError, ValueError):     # a parent's own EXCHANGE/CORRELAT records: not a row choice
        return False
    lines = buf.getvalue().splitlines()
    return len(lines) > 2 and not E._block3_problems(lines)[0]


def soc_functionals(heads=None, d3: bool = False) -> List[str]:
    """The Functional row choices (``heads``) a SOC step offers with D3 on or off: those soc_takes. Without
    ``heads``: the functional keywords a two-component deck takes, D3-qualified as the deck names them
    (soc_ecp.TWOC_FUNCTIONALS and TWOC_D3_FUNCTIONALS)."""
    if heads is None:
        _, _, E = _soc_tables()
        return sorted(E.TWOC_FUNCTIONALS | E.TWOC_D3_FUNCTIONALS)
    return [h for h in heads if soc_takes(h, d3)]


def _form_d3(form: Dict[str, Any]) -> bool:
    """Whether a step form's method has D3: a -D3 functional or the D3 dispersion row on."""
    value = str((form.get("functional") or {}).get("value") or "")
    disp = form.get("dispersion") or {}
    return value.upper().endswith("-D3") or any(str(disp.get(k)).lower() in ("true", "yes", "y", "1")
                                                for k in ("raw", "value"))


def soc_basis_default(inp: Inputs, kind: Optional[str], name: Optional[str]) -> Dict[str, Any]:
    """What a SOC deck of a step whose basis is ``kind``/``name`` (the step's own or inherited) is written with
    by default: the external library (``basis_set``, a Basis set row option; None keeps the step's), the
    official SOC set for its heavy atoms (``soc_basis``; None: MACE's INPSOC ECP, the default route), and a
    note saying why, naming the elements that have no SOC basis."""
    from . import setup as gui_setup
    C, BL, E = _soc_tables()
    label = lambda fam: BL.FAMILY_LABELS.get(fam, fam)                     # noqa: E731
    out: Dict[str, Any] = {"parent_kind": kind, "parent": name, "basis_set": None, "soc_basis": None,
                           "missing": [], "note": ""}
    words = []
    if kind == "INTERNAL":
        fam = SOC_EXTERNAL_FOR.get(str(name or "").upper(), "full.basis.triplezeta")
        out["basis_set"] = label(fam)
        same = str(name or "").upper() in SOC_EXTERNAL_FOR
        out["parent"] = f"{name} (internal)"
        words.append(f"A SOC deck needs explicit basis input, and {name} is an internal set (BASISSET): the "
                     f"basis set becomes {label(fam)}, MACE's external library"
                     + (f" with the same shells as {name}." if same else
                        f" (no external library matches {name}; pick another in Basis set)."))
    else:
        fam = BL.bundled_family_for(name) if name else None
        out["parent"] = label(fam) if fam else (name or "the parent's own records")
    soc_set = SOC_SET_FOR.get(fam)
    elements, unread = set(), []
    for f in inp.files:
        z = gui_setup._atomic_numbers(f)
        if isinstance(z, str):
            unread.append(z)
        else:
            elements |= set(z)
    ecp = sorted(z for z in elements if z in C.ECP_ELEMENTS_EXTERNAL)
    covered = set(BL.soc_basis_elements())
    out["missing"] = [E._symbol(z) for z in ecp if z not in covered]
    if soc_set and ecp and not out["missing"] and not unread:
        out["soc_basis"] = soc_set
        words.append(f"The ECP atoms ({', '.join(E._symbol(z) for z in ecp)}) take the official "
                     f"pob-TZVP-rev2-SOC basis set (its STUTSC spin-orbit ECP), which matches "
                     f"{label(fam)}'s shells.")
    elif soc_set and out["missing"]:
        words.append(f"{', '.join(out['missing'])} {'has' if len(out['missing']) == 1 else 'have'} no "
                     f"pob-TZVP-rev2-SOC basis set (it covers Rb-I but Tc, Cs, Ba and Hf-Bi), so the ECPs get "
                     f"MACE's INPSOC spin-orbit records (the default route).")
    elif soc_set and unread:
        words.append("The elements could not be read (" + "; ".join(unread[:2]) + "): the ECPs get MACE's INPSOC "
                     "records; pick the official SOC basis set by hand if every heavy element has one.")
    elif not ecp and elements:
        words.append(f"No element of these structures has an ECP in {label(fam) if fam else 'this basis'}: "
                     f"CRYSTAL puts spin-orbit coupling only in the ECP (manual p. 175), so the CLI notes "
                     f"that the all-electron atoms get no spin-orbit term.")
    else:
        words.append("The ECPs get MACE's INPSOC spin-orbit records (the default route).")
    out["note"] = " ".join(words)
    return out


def spec_files(inp: Inputs, draft: Dict[str, Any], spec_dir: Optional[Path] = None,
               step1_overrides: Optional[Dict[str, Any]] = None,
               later_overrides: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, str]:
    """``spec.json`` and the step settings files for this draft. Input paths
    are relative to the spec's folder (``<folder>/workflow_configs/gui_specs/<x>/``),
    or absolute when ``spec_dir`` is None (a check in the GUI's scratch).

    A CIF start's first step gets ``step1_overrides`` (cif_overrides: the
    keys the CLI changed for the form's answers) merged into the workflow's
    own conversion settings; a later SCF step its method; a properties step
    the opt2d3 settings file its form made (``settings_text``).

    A draft opened from a spec file (Open Workflow Spec…) or cloned from a
    launched spec (``workflow_actions._draft_of_spec``) carries the spec's own
    entries: a step's ``kept`` (its overrides, settings file and note) is
    written back unchanged while the step's settings are the spec's, and with
    only the changed settings' keys replaced once one is changed
    (``workflow_spec_step``). The spec's ``description``,
    ``execution.walltime``, its version 2, its Magnetic order rule
    (``magnetic_spec``) and ``inputs_directory`` (the structures named by
    their folder, while they are all of that folder's files of their kind)
    are kept too."""
    if not isinstance(draft, dict):
        raise BuildError("draft is an object")
    seq, tmpl = draft_sequence(draft)
    if spec_dir is None:
        files: List[Any] = [str(f) for f in inp.files]
    else:
        files = [os.path.relpath(f, spec_dir) for f in inp.files]
    # a CIF named in "Runs as": the workflow file's own entry form, checked again by the CLI
    files = [{"file": x, "name": inp.given[f]} if f in inp.given else x for f, x in zip(inp.files, files)]
    spec: Dict[str, Any] = {"version": 1, "inputs": {"type": inp.kind, "files": files}}
    if draft.get("inputs_directory") is True and not inp.given:
        # the folder's files as the CLI reads a directory (validate_spec: *.cif and *.mcif, or *.d12)
        globs = ("*.cif", "*.mcif") if inp.kind == "cif" else ("*.d12",)
        whole = sorted(p.resolve() for g in globs for p in inp.folder.glob(g))
        if whole == sorted(f.resolve() for f in inp.files):
            spec["inputs"] = {"type": inp.kind, "directory": str(inp.folder) if spec_dir is None
                              else os.path.relpath(inp.folder, spec_dir)}
    label = str(draft.get("label") or "").strip()
    if label:
        if not LABEL_RE.match(label):
            raise BuildError("Name: letters, digits and . _ + - only (no spaces), at most 64 characters")
        spec["label"] = label
    description = draft.get("description")
    if description not in (None, ""):
        if not isinstance(description, str) or len(description) > 10_000:
            raise BuildError("description is the spec's text (at most 10000 characters)")
        spec["description"] = description
    if tmpl:
        spec["template"] = tmpl
    else:
        spec["sequence"] = seq
    out: Dict[str, str] = {}
    steps_in = draft.get("steps") or {}
    if not isinstance(steps_in, dict):
        raise BuildError("steps is an object")
    keys = [f"{t}_{i + 1}" for i, t in enumerate(seq)]
    unknown = [k for k in steps_in if k not in keys]
    if unknown:
        raise BuildError(f"Settings for steps that are not in the chain: {', '.join(unknown)}")
    steps: Dict[str, Any] = {}
    functionals = None
    version2 = False
    for i, key in enumerate(keys):
        s = steps_in.get(key) or {}
        if not isinstance(s, dict):
            raise BuildError(f"{key}: settings are an object")
        entry: Dict[str, Any] = {}
        kept = _kept_entry(key, s.get("kept"))
        changed, full = None, s
        if kept is not None and spec_step.untouched(s, base_type(seq[i])):
            # the spec's own settings of this step, written back as they were: the forms' keys are not read
            s = {k: v for k, v in s.items() if k in ("code", "options", "handoff", "resources")}
        elif kept is not None:
            changed, kept = kept, None                  # a setting changed here: the others stay the spec's (below)
        code = step_code(draft, key)
        if code != DEFAULT_CODE_NAME:
            # another code's step: its code, its options (the code's form) and its edge's answers
            entry["code"] = code
            crystal_keys = sorted(k for k in ("settings_text", "method", "answers", "patches", "tau", "module",
                                              "relaxation_time", "soc") if s.get(k) not in (None, "", {}))
            if crystal_keys:
                from mace import codes as _codes
                raise BuildError(f"{key}: a {_codes.entry(code).label} step takes its settings in its code's form, not "
                                 f"{', '.join(crystal_keys)}")
            if s.get("options") not in (None, {}):
                if not isinstance(s["options"], dict):
                    raise BuildError(f"{key}: options are an object of the code's settings")
                entry["options"] = copy.deepcopy(s["options"])
            version2 = True
        if s.get("handoff") not in (None, {}):
            if not isinstance(s["handoff"], dict):
                raise BuildError(f"{key}: handoff is an object of the edge's answers")
            entry["handoff"] = copy.deepcopy(s["handoff"])
            version2 = True
        text = s.get("settings_text")
        if text not in (None, ""):
            if not isinstance(text, str) or len(text) > 1_000_000:
                raise BuildError(f"{key}: settings_text is the settings file's text")
            if i == 0 and inp.kind == "d12":
                raise BuildError(f"{key}: the first step runs the decks as they are; only its resources can change")
            if i == 0 or calc_kind(seq[i]) != "d3":
                raise BuildError(f"{key}: a settings file is set here only on a properties step "
                                 f"({', '.join(D3_TYPES)})")
            named = _d3_calc_types(text) - {base_type(seq[i])}
            if named:
                from mace.workflow.spec import _a
                raise BuildError(f"{key}: the settings file is for {_a(sorted(named)[0])} step")
            from . import setup as gui_setup
            bad = gui_setup.validate("opt2d3", text)
            if bad:
                raise BuildError(f"{key}: " + "; ".join(bad))
            name = f"{key.replace('+', '_')}_settings.json"
            out[name] = text if text.endswith("\n") else text + "\n"
            entry["settings_file"] = name
        if i == 0 and inp.kind == "cif" and step1_overrides and code == DEFAULT_CODE_NAME and kept is None:
            entry["overrides"] = copy.deepcopy(step1_overrides)
        m = s.get("method")
        if m:
            if i == 0 or calc_kind(seq[i]) != "d12":
                raise BuildError(f"{key}: the method is changed only on a later SCF step (SP, OPT2, FREQ)")
            if not isinstance(m, dict) or set(m) - set(METHOD_FIELDS):
                raise BuildError(f"{key}: method is {{functional, dispersion}}")
            fn = str(m.get("functional") or "").strip()
            if not fn:
                raise BuildError(f"{key}: name the functional")
            if functionals is None:
                functionals = _schema_functionals()
            base = re.sub(r"-D3$", "", fn, flags=re.I)
            if functionals and base.upper() not in functionals:
                raise BuildError(f"{key}: {fn} is not a functional MACE knows")
            mods = {"new_functional": base}
            if base.upper() in _hf_names():
                # a Hartree-Fock method (UHF with spin on, RHF with it off) by its name: the deck writer makes a
                # Hartree-Fock deck of an HF name (CRYSTALOptToD12 takes the method from the functional)
                mods = {"new_functional": base.upper()}
            elif m.get("dispersion") is not None:
                mods["use_dispersion"] = bool(m.get("dispersion"))
            elif re.search(r"-D3$", fn, flags=re.I):
                mods["use_dispersion"] = True
            # else: no word on dispersion, the parent's D3 is kept (engine + opt2d12)
            entry["overrides"] = {"method_modifications": mods}
        # a later SCF step's other settings (basis set, SCF convergence, OPT and FREQ settings): the CLI's own
        # answers to the form (Builder.later_overrides)
        extra = (later_overrides or {}).get(key) if kept is None else None
        if extra:
            if i == 0 or calc_kind(seq[i]) != "d12":
                raise BuildError(f"{key}: these settings are changed only on a later SCF step (SP, OPT2, FREQ)")
            from mace.workflow.spec import _merge
            _merge(entry.setdefault("overrides", {}), copy.deepcopy(extra))
        # a TAU step's options, a TRANSPORT step's relaxation time (mace/workflow/tau_step.py)
        tau_opts = s.get("tau")
        if tau_opts:
            if base_type(seq[i]) != "TAU":
                raise BuildError(f"{key}: these are a TAU step's settings")
            from mace.workflow.tau_step import TauOptionError, check_options
            try:
                check_options(tau_opts, key)
            except TauOptionError as e:
                raise BuildError(str(e))
            entry.setdefault("overrides", {}).update(copy.deepcopy(tau_opts))
        # an ELASTIC/EOS/QHA/CPHF step's module block (spec override elastic_settings)
        mod = s.get("module")
        if mod:
            if base_type(seq[i]) not in MODULE_STEP_TYPES:
                raise BuildError(f"{key}: these are an ELASTIC, EOS, QHA or CPHF step's settings")
            from mace.workflow.spec import module_settings_problem
            why = module_settings_problem(seq[i], mod)
            if why:
                raise BuildError(f"{key}: {why}")
            entry.setdefault("overrides", {})["elastic_settings"] = copy.deepcopy(mod)
        rt = s.get("relaxation_time")
        if rt not in (None, "", "default"):                  # default: CRYSTAL's 10 fs, nothing written
            if base_type(seq[i]) != "TRANSPORT":
                raise BuildError(f"{key}: the relaxation time is a TRANSPORT step's setting")
            from mace.workflow.tau_step import TauOptionError, check_relaxation_time
            try:
                entry.setdefault("overrides", {})["relaxation_time"] = check_relaxation_time(rt, key)
            except TauOptionError as e:
                raise BuildError(str(e))
        # spin-orbit coupling: an SP step's overrides (a CIF start's first step gets them through its
        # conversion settings: step1_overrides, from the form's patches)
        soc = soc_patches(s)
        check_soc(key, seq[i], soc, deck_start=(i == 0 and inp.kind == "d12"))
        if soc and not (i == 0 and inp.kind == "cif"):
            entry.setdefault("overrides", {}).update(soc)
        res = s.get("resources")
        if res:
            if not isinstance(res, dict):
                raise BuildError(f"{key}: resources are an object")
            bad = sorted(set(res) - set(RESOURCE_KEYS))
            if bad:
                raise BuildError(f"{key}: unknown resources {', '.join(bad)}")
            clean = {}
            for k, v in res.items():
                if v in (None, ""):
                    continue
                if k == "ntasks":
                    try:
                        v = int(v)
                    except (TypeError, ValueError):
                        raise BuildError(f"{key}: cores is a whole number")
                else:
                    v = str(v).strip()
                clean[k] = v
            if clean:
                entry["resources"] = clean
        if kept is not None:
            entry.update(copy.deepcopy(kept[0]))
            out.update(kept[1])
        if changed is not None:
            _keep_the_rest(entry, out, changed, full, i, seq[i], inp.kind)
        if entry:
            steps[key] = entry
    # the first step's Magnetic order rows: the rule of every structure (inputs.magnetic, a version 2 spec) and, when
    # some structure gets several orderings, what continues after the first step
    first = steps_in.get(keys[0]) or {}
    rule = magnetic_rule(first.get("answers") or {}) if inp.kind == "cif" and isinstance(first, dict) \
        and step_code(draft, keys[0]) == DEFAULT_CODE_NAME else None
    was = draft.get("magnetic_spec") if inp.kind == "cif" and isinstance(draft.get("magnetic_spec"), dict) else None
    if was is not None and isinstance(was.get("rule"), dict) and (step_code(draft, keys[0]) != DEFAULT_CODE_NAME or (
            {k: v for k, v in (first.get("answers") or {}).items() if str(k).startswith("magnetic.")}
            == was.get("answers") and first.get("magnetic_choice") in (None, was.get("shown")))):
        # the spec's own rule and choice, unchanged here
        spec["inputs"]["magnetic"] = copy.deepcopy(was["rule"])
        version2 = True
        if was.get("choice") is not None:
            steps.setdefault(keys[0], {})["magnetic_choice"] = copy.deepcopy(was["choice"])
    elif rule is not None:
        spec["inputs"]["magnetic"] = rule
        version2 = True
        choice = magnetic_choice(inp, draft, seq, rule, step_code(draft, keys[0]))
        if choice is not None:
            steps.setdefault(keys[0], {})["magnetic_choice"] = choice
    if steps:
        spec["steps"] = steps
    # an opened or cloned version 2 spec stays version 2 (validate_spec reads one without another code as version 1)
    if version2 or draft.get("version") == 2:
        spec["version"] = 2
    ex = draft.get("execution") or {}
    if not isinstance(ex, dict):
        raise BuildError("execution is an object")
    execution: Dict[str, Any] = {}
    if ex.get("max_jobs") not in (None, ""):
        try:
            execution["max_jobs"] = int(ex["max_jobs"])
        except (TypeError, ValueError):
            raise BuildError("At most this many jobs queued: a whole number")
    if ex.get("job_arrays"):
        ja = ex["job_arrays"] if isinstance(ex["job_arrays"], dict) else {}
        arr: Dict[str, Any] = {"first_step": True}
        if ja.get("max_running") not in (None, ""):
            try:
                arr["max_running"] = int(ja["max_running"])
            except (TypeError, ValueError):
                raise BuildError("At most this many array tasks at once: a whole number")
        execution["job_arrays"] = arr
    if ex.get("auto_progression") is False:
        execution["auto_progression"] = False
    if ex.get(GUESSP_ROW) is True:
        execution[GUESSP_ROW] = True
    if ex.get("walltime") not in (None, ""):
        # the spec's one time limit for every step (execution.walltime), kept where the spec put it
        if not isinstance(ex["walltime"], str):
            raise BuildError("execution.walltime is a time limit such as 1-00:00:00")
        execution["walltime"] = ex["walltime"].strip()
    if execution:
        spec["execution"] = execution
    out["spec.json"] = json.dumps(spec, indent=2) + "\n"
    return out


# the step keys a kept entry carries back (spec.STEP_KEYS without the ones the draft holds itself)
KEPT_KEYS = ("overrides", "settings_file", "note")
KEPT_MAX = 1_000_000


def _kept_entry(key: str, kept: Any) -> Optional[Tuple[Dict[str, Any], Dict[str, str]]]:
    """A draft step's ``kept`` ({entry, files}: the spec's own overrides, settings file and note, and the settings
    file's text by name) as (the spec entry's keys, {settings file name: text}); None when the step has none."""
    if kept in (None, {}):
        return None
    if not isinstance(kept, dict) or not isinstance(kept.get("entry"), dict):
        raise BuildError(f"{key}: kept is the spec's own settings of this step ({{entry, files}})")
    entry, files = kept["entry"], kept.get("files") or {}
    bad = sorted(set(entry) - set(KEPT_KEYS))
    if bad or not isinstance(files, dict):
        raise BuildError(f"{key}: kept carries {', '.join(KEPT_KEYS)} only")
    texts: Dict[str, str] = {}
    name = entry.get("settings_file")
    if name is not None:
        text = files.get(name)
        # a relative name under the spec's folder (an opened spec's subfolder kept), each part a plain name
        parts = name.split("/") if isinstance(name, str) else []
        if not parts or len(parts) > 4 or len(name) > 256 \
                or not all(re.match(r"^[A-Za-z0-9._+-]{1,128}$", p) and p not in (".", "..") for p in parts) \
                or name == "spec.json" or not isinstance(text, str) or len(text) > KEPT_MAX:
            raise BuildError(f"{key}: kept names its settings file and holds its text")
        texts[name] = text
    return entry, texts


def _keep_the_rest(entry: Dict[str, Any], out: Dict[str, str], kept: Tuple[Dict[str, Any], Dict[str, str]],
                   s: Dict[str, Any], i: int, calc_type: str, kind: str) -> None:
    """A step opened from a spec with a setting changed here: ``entry``, what its form writes, gets every other setting
    from the spec's own entry ``kept``."""
    was, files = kept
    calc = base_type(calc_type)
    ov, seed = was.get("overrides") or {}, spec_step.seed_of(s) or {}
    if i == 0 and kind == "cif":
        # the form's changes are over the spec's (Builder.step1_overrides gives both; a draft checked without the CLI
        # has the spec's alone)
        entry.setdefault("overrides", spec_step.first_overrides(ov, s, None))
    elif calc == "TAU" or calc in MODULE_STEP_TYPES:
        form = set(ov) if calc == "TAU" else {"elastic_settings"}
        for k, v in ov.items():
            if k not in form:
                entry.setdefault("overrides", {})[k] = copy.deepcopy(v)
    elif calc_kind(calc_type) == "d12":
        entry["overrides"] = spec_step.merged(ov, seed, s, entry.get("overrides") or {})
    else:
        for k, v in ov.items():
            if k != "relaxation_time":
                entry.setdefault("overrides", {})[k] = copy.deepcopy(v)
    if not entry.get("overrides"):
        entry.pop("overrides", None)
    if was.get("settings_file") and "settings_file" not in entry:
        entry["settings_file"] = was["settings_file"]
        out.update(files)
    if was.get("note") is not None:
        entry["note"] = was["note"]


def spec_folder_name(draft: Dict[str, Any]) -> str:
    label = str(draft.get("label") or "").strip()
    stem = label if label and LABEL_RE.match(label) else "workflow"
    return f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(2)}"


def write_files(d: Path, files: Dict[str, str], exclusive: bool = False) -> None:
    if exclusive and d.exists():
        raise sub.SubmitConflict(f"{d.name} exists already; preview again")
    d.mkdir(parents=True, exist_ok=not exclusive)
    for name, text in files.items():
        (d / name).parent.mkdir(parents=True, exist_ok=True)       # a kept settings file in its subfolder
        (d / name).write_text(text)


# ------------------------------------------------------------------ CLI helpers
def parse_json(stdout: str) -> Optional[Any]:
    """The JSON document a ``--json`` command printed (anything before it,
    such as a banner, is skipped)."""
    s = stdout.strip()
    try:
        return json.loads(s)
    except ValueError:
        pass
    lines = stdout.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("{"):
            try:
                return json.loads("\n".join(lines[i:]))
            except ValueError:
                continue
    return None


def cli_env() -> Dict[str, str]:
    return sub.submit_env()


def check_spec(root: Path, inp: Inputs, draft: Dict[str, Any], work: Path, ctx=None,
               step1_overrides: Optional[Dict[str, Any]] = None,
               later_overrides: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """``mace workflow --spec SPEC --json`` (nothing written) in the GUI's
    scratch: each step's settings and resources and where they come from,
    with the partition's time limit checked."""
    files = spec_files(inp, draft, None, step1_overrides, later_overrides)
    d = work / "check"
    write_files(d, files)
    wd = work / "wd"
    wd.mkdir(parents=True, exist_ok=True)
    argv = ["workflow", "--spec", str(d / "spec.json"), "--work-dir", str(wd), "--json"]
    r = clirun.run(clirun.mace_argv("--no-banner", *argv), work, ctx, timeout=300, env=cli_env())
    res = parse_json(r.stdout)
    if not isinstance(res, dict):
        raise BuildError("mace workflow --spec gave no answer: " + (r.stderr or r.stdout).strip()[-600:])
    verdicts = draft_edge_verdicts(files, d)
    if not res.get("ok"):
        if not verdicts:
            raise BuildError(res.get("error") or "the CLI refused the spec")
        # a refused edge: the CLI's error for the pass/fail, every step's verdict to show beside it
        return {"ok": False, "error": res.get("error") or "the CLI refused the spec", "verdicts": verdicts,
                "argv": ["mace", "workflow", "--spec", "SPEC", "--json"]}
    seq, _ = draft_sequence(draft)
    env = cli_env()
    steps = res.get("steps") or {}
    back, inserted = cli_key_map(files, d)
    if back:
        # the CLI put an OPT before a FREQ (its edge's verdict says so): the draft's steps by their own keys, and the
        # steps the CLI puts in beside them (their resources are the CLI's own)
        res["inserted"] = {back[f]: {"key": o, **(steps.get(o) or {})} for f, o in inserted.items() if f in back}
        steps = {back[k]: v for k, v in steps.items() if k in back}
    for i, key in enumerate(list(steps)):
        s = steps[key]
        s["parent"] = parent_key(seq, i)
        s["kind"] = "code" if s.get("code") not in (None, DEFAULT_CODE_NAME) else calc_kind(seq[i])
        s["help"] = CALC_HELP.get(base_type(seq[i]), "")
        s["checks"] = resource_checks(s.get("resources") or {}, env)
    res["argv"] = ["mace", "workflow", "--spec", "SPEC", "--json"]
    res["steps"] = steps
    if verdicts:
        res["verdicts"] = verdicts
    return res


def edge_verdicts_of(files: Dict[str, str], folder: Path) -> Dict[str, Dict[str, Any]]:
    """{step key: verdict} of a version 2 spec's edges, from the function ``mace workflow --spec`` calls
    (``spec.edge_verdicts`` on the validated spec, ``HandoffVerdict.to_dict()`` without the structure): status, the
    refusals with their ``fix``, the one-click ``inserts``, the asks with their defaults. {} for a version 1 spec or
    one the CLI's validation refuses (its error says why)."""
    from mace.workflow import spec as S
    raw = json.loads(files["spec.json"])
    if raw.get("version") != 2:
        return {}
    try:
        checked = S.validate_spec(raw, folder)
        edges = S.edge_verdicts(checked)
    except S.SpecError:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for key, e in edges.items():
        v = e["verdict"].to_dict()
        v.pop("structure", None)
        out[key] = {"parent": e["parent"], "parent_code": e["parent_code"], **v}
    return out


def cli_key_map(files: Dict[str, str], folder: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    """({the checked spec's step key: the draft's}, {FREQ key: the OPT key the CLI puts before it}) of a version 2
    spec (spec._insert_freq_opt_steps): the steps after an inserted OPT move up one. ({}, {}) when nothing is put in
    (or the spec does not validate: its check says why)."""
    from mace.workflow import spec as S
    raw = json.loads(files["spec.json"])
    if raw.get("version") != 2:
        return {}, {}
    try:
        checked = S.validate_spec(copy.deepcopy(raw), folder)
    except S.SpecError:
        return {}, {}
    inserted = checked.get("_inserted") or {}
    if not inserted:
        return {}, {}
    from mace.workflow.common.constants import WORKFLOW_TEMPLATES
    seq = [str(t) for t in (raw.get("sequence") or WORKFLOW_TEMPLATES.get(raw.get("template"), ()))]
    at = {int(k.rsplit("_", 1)[1]) - 1 for k in inserted.values()}
    back: Dict[str, str] = {}
    j = 0
    for n, t in enumerate(checked["sequence"]):
        if n in at:
            continue
        if j < len(seq):
            back[f"{t}_{n + 1}"] = f"{seq[j]}_{j + 1}"
        j += 1
    return back, inserted


def draft_edge_verdicts(files: Dict[str, str], folder: Path) -> Dict[str, Dict[str, Any]]:
    """``edge_verdicts_of`` keyed by the draft's own steps. Where the CLI puts an OPT before a FREQ (its geometry
    comes from another code or an MD run, and the FREQ's freq_geometry is unset or reoptimize; spec._insert_freq_
    opt_steps), the checked spec's keys after it move up one: they are mapped back, and the FREQ's own edge (the
    FREQ question, as the edge check asks it when the FREQ runs on the geometry as it is) is that FREQ's verdict,
    with the CLI's answer (reoptimize) applied and the OPT it puts in as the edge's insert."""
    from mace.codes.handoff import FREQ_DIRECT
    verdicts = edge_verdicts_of(files, folder)
    raw = json.loads(files["spec.json"])
    if raw.get("version") != 2 or not verdicts:
        return verdicts
    back, inserted = cli_key_map(files, folder)
    if not inserted:
        return verdicts
    out = {back[k]: v for k, v in verdicts.items() if k in back}
    freqs = [back[k] for k in inserted if k in back]
    direct = copy.deepcopy(raw)
    for k in freqs:
        e = direct.setdefault("steps", {}).setdefault(k, {})
        e["handoff"] = {**(e.get("handoff") or {}), "freq_geometry": "direct"}
    asked = edge_verdicts_of({"spec.json": json.dumps(direct)}, folder)
    for k in freqs:
        v = asked.get(k)
        if not v:
            continue
        answer = (((raw.get("steps") or {}).get(k) or {}).get("handoff") or {}).get("freq_geometry")
        v["asks"] = [{**a, "answered": answer} if a.get("id") == "freq_geometry" else a for a in v.get("asks") or []]
        v["notes"] = [x for x in v.get("notes") or [] if x != FREQ_DIRECT]
        v["status"] = "ask"
        code = ((raw.get("steps") or {}).get(k) or {}).get("code") or DEFAULT_CODE_NAME
        v["inserts"] = list(v.get("inserts") or []) + [f"OPT@{code}"]
        out[k] = v
    return out


def resource_checks(res: Dict[str, Any], env: Dict[str, str]) -> List[Dict[str, str]]:
    """What SLURM would refuse: a walltime over the partition's MaxTime."""
    from mace.submission import site
    out: List[Dict[str, str]] = []
    wt = res.get("walltime")
    if wt:
        secs = site.parse_walltime(str(wt))
        try:
            limit, part = site.partition_limit(res.get("partition") or None, env)
        except Exception:
            limit, part = None, None
        if secs and limit and secs > limit:
            out.append({"field": "walltime", "severity": "error",
                        "message": f"{wt} is longer than the {part or 'default'} partition allows "
                                   f"({_hms(limit)}): SLURM would refuse the job"})
    return out


def _hms(s: int) -> str:
    d, rem = divmod(int(s), 86400)
    h, rem = divmod(rem, 3600)
    m, sec = divmod(rem, 60)
    return (f"{d}-" if d else "") + f"{h:02d}:{m:02d}:{sec:02d}"


# ------------------------------------------------------------------ step forms
def step_request(draft: Dict[str, Any], step: str) -> Tuple[List[str], int]:
    seq, _ = draft_sequence(draft)
    m = STEP_KEY_RE.match(str(step or ""))
    if not m or not (1 <= int(m.group(2)) <= len(seq)) or seq[int(m.group(2)) - 1] != m.group(1):
        raise BuildError(f"{step} is not a step of this chain")
    return seq, int(m.group(2)) - 1


def split_kmesh(answers: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """A later SCF step's answers for Calculation Setup: (the answers to the CLI's questions, the patch of the
    k-point mesh row, which no question sets)."""
    ans = {k: v for k, v in (answers or {}).items() if k != KMESH}
    return ans, ({KMESH: str((answers or {})[KMESH]).strip()} if KMESH in (answers or {}) else {})


def kmesh_answer(key: str, value: Any) -> str:
    """The k-point mesh row's answer as the spec's kpoint_modifications new_k_points (BuildError if it is not
    one: d12_constants.check_kpoint_modifications)."""
    from mace.workflow.spec import _d12_constants
    try:
        return _d12_constants().check_kpoint_modifications({"new_k_points": str(value).strip()})["new_k_points"]
    except ValueError:
        raise BuildError(f"{key}: the k-point mesh is {_d12_constants().K_MESH_FORMS}, not {value!r}")


def check_form_answers(inp: Inputs, seq: List[str], i: int, body: Dict[str, Any]) -> None:
    """A later SCF step inherits its parent's settings: only the method changes there."""
    if i == 0 and inp.kind == "d12":
        return
    if base_type(seq[i]) == "TAU":
        # the step's options, checked as the CLI checks them (mace/workflow/tau_step.py)
        from mace.workflow.tau_step import TauOptionError, check_options
        key = f"{seq[i]}_{i + 1}"
        try:
            check_options(((body.get("draft") or {}).get("steps") or {}).get(key, {}).get("tau") or {}, key)
        except TauOptionError as e:
            raise BuildError(str(e))
    check_soc(f"{seq[i]}_{i + 1}", seq[i], {k: v for k, v in (body.get("patches") or {}).items() if k in SOC_KEYS})
    if i > 0 and calc_kind(seq[i]) == "d12":
        answers = body.get("answers") or {}
        # a FREQ step keeps a Phonon supercell answer while its template is another (used with the phonon one)
        allowed = LATER_FIELDS.get(base_type(seq[i]), METHOD_FIELDS) + (
            (PHONON_SUPERCELL,) if base_type(seq[i]) == "FREQ" else ())
        bad = sorted(set(answers) - set(allowed)) + (["the settings file"] if body.get("json_text") else []) \
            + sorted(k for k in (body.get("patches") or {}) if k not in SOC_KEYS)
        if bad:
            raise BuildError(f"{seq[i]} inherits its parent's settings for each structure; only the method, "
                             f"basis set, DFT grid, SCF settings and k-point mesh"
                             f"{' (and the optimization settings)' if base_type(seq[i]) == 'OPT' else ''}"
                             f"{' (and the frequency settings)' if base_type(seq[i]) == 'FREQ' else ''} "
                             f"can change here (not {', '.join(bad)})")
        if KMESH in answers:
            kmesh_answer(f"{seq[i]}_{i + 1}", answers[KMESH])
        if PHONON_SUPERCELL in answers:
            phonon_supercell_settings({}, answers[PHONON_SUPERCELL], f"{seq[i]}_{i + 1}")


class Builder:
    """What a step form or a preview works with: the served folder's state,
    the structures, the draft, a scratch folder, the task and Setup's cache."""

    def __init__(self, st, inp: Inputs, draft: Dict[str, Any], work: Path, ctx, cache_get, cache_put):
        self.st, self.inp, self.draft, self.work, self.ctx = st, inp, draft, work, ctx
        self.get, self.put = cache_get, cache_put
        self.seq, _ = draft_sequence(draft)

    def setup(self, req_body: Dict[str, Any], mode: str, calc: str, tag: str, source: Path, rel: str, key: Any,
              schema: bool = True) -> Dict[str, Any]:
        from . import setup as gui_setup
        return gui_setup.run_setup(gui_setup.Request(req_body), mode, calc, self.work / tag, source, rel, key,
                                   self.get, self.put, self.ctx, schema_info=setup_schema() if schema else None)

    # ---- a CIF start's first step: the workflow's own conversion settings
    def spec_base(self) -> Dict[str, Any]:
        """The first step's conversion settings with nothing changed here: the chain's (cif_base), with the settings
        file and overrides of the spec it was opened from over them, as ``mace workflow --spec`` merges them."""
        cfg = self.cif_base()
        s = (self.draft.get("steps") or {}).get(f"{self.seq[0]}_1") or {}
        kept = _kept_entry(f"{self.seq[0]}_1", s.get("kept"))
        if kept is None:
            return cfg
        from mace.workflow.spec import _merge
        if kept[0].get("settings_file"):
            cfg = json.loads(kept[1][kept[0]["settings_file"]])
        _merge(cfg, spec_step.first_overrides(kept[0].get("overrides") or {}, s, None))
        return cfg

    def cif_base(self) -> Dict[str, Any]:
        """The conversion settings a workflow gives its CIFs when nothing is
        changed (the plan's cif_conversion_config), from the CLI itself."""
        key = ("wf-cifbase", self.seq[0], clirun.cli_hash())
        hit = self.get(key)
        if hit is None:
            first = Inputs(self.inp.kind, self.inp.folder, self.inp.files[:1], self.inp.materials[:1])
            res = check_spec(self.st.root, first, {"sequence": [self.seq[0]], "steps": {}}, self.work / "base",
                             self.ctx)
            hit = (res.get("steps") or {}).get(f"{self.seq[0]}_1", {}).get("settings") or {}
            self.put(key, hit, len(json.dumps(hit)))
        return copy.deepcopy(hit)

    def cif_overrides(self, answers: Dict[str, Any], patches: Dict[str, Any]) -> Dict[str, Any]:
        """The settings the form's answers change, as the CLI works them out:
        ``mace convert`` asked with and without the answers (Setup's own
        runs); the keys that differ, and each answered field's own keys."""
        from . import setup as gui_setup
        if not answers and not patches:
            return {}
        first = self.inp.files[0]
        rel, src = self.st.rel(first), gui_setup.source_key("cif2d12", first)
        calc = base_type(self.seq[0])
        d0 = self.setup({"answers": {}, "form": False, "preview": False}, "cif2d12", calc, "ov0", first, rel, src)
        d1 = self.setup({"answers": answers, "patches": patches, "form": False, "preview": False}, "cif2d12", calc,
                        "ov1", first, rel, src)
        if not d1.get("json_text"):
            raise BuildError("mace convert wrote no settings for these answers: "
                             + ((d1.get("refused") or "").strip().splitlines() or ["?"])[-1])
        a, d = json.loads(d1["json_text"]), json.loads(d0.get("json_text") or "{}")
        keys = {k for k in set(a) | set(d) if a.get(k) != d.get(k)}
        for fid in answers:
            f = gui_setup.FIELD.get(fid)
            if f is not None:
                keys |= {k.split(".")[0] for k in f.keys}
        keys -= {"calculation_type", "dimensionality"}
        return {k: a[k] for k in sorted(keys) if k in a}

    def first_changes(self, answers: Dict[str, Any], patches: Dict[str, Any]) -> Dict[str, Any]:
        """What the first step's answers change (cif_overrides); on a step opened from a spec, over the spec's values:
        the keys that differ between ``mace convert`` answered with these and with the spec's values of the same
        fields, so a change of one field never carries the chain's value of another."""
        from . import setup as gui_setup
        s = (self.draft.get("steps") or {}).get(f"{self.seq[0]}_1") or {}
        if not s.get("kept") or not answers and not patches:
            return self.cif_overrides(answers, patches)
        first = self.inp.files[0]
        rel, src, calc = self.st.rel(first), gui_setup.source_key("cif2d12", first), base_type(self.seq[0])
        form = self.setup({"json_text": json.dumps(self.spec_base(), indent=2), "preview": False}, "cif2d12", calc,
                          "ovs", first, rel, src)
        out, _, new = spec_answers_change(self, form, answers, patches, "cif2d12", calc, first, rel, src)
        shown, new = {f["id"]: f.get("value") for f in form.get("form") or []}, json.loads(new)
        for fid in set(spec_step.first_values(self.spec_base(), shown, calc)) & set(answers):
            for path in spec_step.FIRST_KEYS[fid]:                # every key of the menu, not only those that differ
                has, value = spec_step._get(new, path)
                if has:
                    spec_step._put(out, path, value)
        return out

    def step1_overrides(self) -> Optional[Dict[str, Any]]:
        if self.inp.kind != "cif":
            return None
        s = (self.draft.get("steps") or {}).get(f"{self.seq[0]}_1") or {}
        patches = {**(s.get("patches") or {}), **soc_patches(s)}
        ov = self.first_changes(plain_answers(s.get("answers") or {}), patches)
        if s.get("kept"):
            ov = spec_step.first_overrides(spec_step.spec_overrides(s), s, ov)
        return ov or None

    # ---- a later SCF step's answers and what they change
    def phonon_supercell(self, key: str) -> Optional[str]:
        """A later FREQ step's Phonon supercell answer when its template is the phonon band structure, else None."""
        ans = ((self.draft.get("steps") or {}).get(key) or {}).get("answers") or {}
        if PHONON_SUPERCELL not in later_fields(base_type(key.rsplit("_", 1)[0]), ans):
            return None
        value = ans.get(PHONON_SUPERCELL)
        return None if value in (None, "") else str(value)

    def step_answers(self, key: str) -> Dict[str, Any]:
        """A later SCF step's answers for Calculation Setup: the form's, with the functional and
        dispersion of its method (the draft keeps both), limited to what that step type can change."""
        s = (self.draft.get("steps") or {}).get(key) or {}
        base = base_type(key.rsplit("_", 1)[0])
        allowed = LATER_FIELDS.get(base, METHOD_FIELDS)
        ans = {k: v for k, v in spec_step.cli_answers(s.get("answers") or {}, s).items() if k in allowed}
        if soc_patches(s):
            ans.pop("spin", None)        # a two-component step treats spin itself
        if ans.get("basis_set") in (None, "", "Keep the parent's basis set"):
            ans.pop("basis_set", None)
        m = s.get("method") or {}
        if m.get("functional"):
            ans["functional"] = re.sub(r"-D3$", "", str(m["functional"]), flags=re.I)
            if ans["functional"].upper() in _hf_names():
                from . import setup as gui_setup
                ans.setdefault("method", gui_setup.HF_METHOD_LABEL)        # the Hartree-Fock list holds it
                ans.pop("dispersion", None)
            elif m.get("dispersion") is not None:
                ans["dispersion"] = "Yes" if m.get("dispersion") else "No"
        if "ppan" in allowed and "ppan" not in ans and not self.parent_ppan(int(key.rsplit("_", 1)[1]) - 1):
            ans["ppan"] = "No"           # its parent step writes no PPAN: the spec says so (scf_modifications PPAN)
        return ans

    def parent_ppan(self, i: int) -> bool:
        """Whether step ``i``'s structure parent step writes PPAN (step_ppan)."""
        from mace.workflow.status import parent_index
        j = parent_index(self.seq, i)
        return True if j is None else self.step_ppan(j)

    def step_ppan(self, j: int) -> bool:
        """Whether step ``j``'s deck writes PPAN: a later OPT, SP or FREQ step's own answer, else its structure
        parent step's (the follow-up rule, through the plan); a CIF start's first step's "Enable PPAN?" answer
        (yes by default); a deck start's first step yes (the engine's follow-up writes PPAN unless the plan says
        false, and the deck is not read for it: D58-ppan)."""
        from mace.workflow.status import parent_index
        steps = self.draft.get("steps") or {}
        while j:
            if base_type(self.seq[j]) in LATER_FIELDS:
                ans = (steps.get(f"{self.seq[j]}_{j + 1}") or {}).get("answers") or {}
                if "ppan" in ans:
                    return _yes(ans["ppan"])
            j = parent_index(self.seq, j)
        if self.inp.kind != "cif":
            return True
        ans = (steps.get(f"{self.seq[0]}_1") or {}).get("answers") or {}
        return _yes(ans["ppan"]) if "ppan" in ans else True

    def later_overrides(self) -> Dict[str, Dict[str, Any]]:
        """{step key: overrides} for the later SCF steps whose form changed more than the method: the
        spec keys the engine reads (basis_modifications, tolerance_modifications, optimization_settings,
        frequency_settings), worked out from the CLI's own saved settings for the answers (Setup run on a
        stand-in parent, as for the first step) and never written by the GUI."""
        out: Dict[str, Dict[str, Any]] = {}
        for i in range(1, len(self.seq)):
            if calc_kind(self.seq[i]) != "d12" or step_code(self.draft, f"{self.seq[i]}_{i + 1}") != DEFAULT_CODE_NAME:
                continue
            if spec_step.untouched((self.draft.get("steps") or {}).get(f"{self.seq[i]}_{i + 1}") or {},
                                   base_type(self.seq[i])):
                continue                             # its spec entry is written back as it is
            why = self.soc_basis_problem(i)
            if why:
                raise BuildError(why)
            key = f"{self.seq[i]}_{i + 1}"
            ans, kp = split_kmesh(self.step_answers(key))
            ov = {"kpoint_modifications": {"new_k_points": kmesh_answer(key, kp[KMESH])}} if kp else {}
            # a method type answered alone (Hartree-Fock picked, its method left at the CLI's default): the method
            # the CLI saved for it, as the functional row would name it
            own = (((self.draft.get("steps") or {}).get(key) or {}).get("method") or {}).get("functional")
            by_type = "method" in ans and not own
            if set(ans) - set(METHOD_FIELDS) - {"method"} or by_type:
                ov.update(self._derive_overrides(i, key, ans, by_type))
            phonon = self.phonon_supercell(key)
            if phonon is not None and isinstance(ov.get("frequency_settings"), dict):
                ov["frequency_settings"] = phonon_supercell_settings(ov["frequency_settings"], phonon, key)
            if ov:
                out[key] = ov
        return out

    def _derive_overrides(self, i: int, key: str, ans: Dict[str, Any], by_type: bool = False) -> Dict[str, Any]:
        pkey = parent_key(self.seq, i)
        pdeck = self.parent_deck(int(pkey.rsplit("_", 1)[1]) - 1)
        out_path = stand_in(self.work / f"ovstandin_{i}", self.inp.materials[0], pdeck)
        res = self.setup({"answers": ans, "form": False, "preview": False}, "opt2d12", base_type(self.seq[i]),
                         f"ov{i}", out_path, f"projected/{out_path.name}",
                         ("wf-standin", hashlib.sha256(pdeck.encode()).hexdigest(), "opt2d12"), schema=False)
        if not res.get("json_text"):
            raise BuildError(f"{key}: the CLI wrote no settings for these answers: " + refusal_line(res))
        data = json.loads(res["json_text"])
        ov: Dict[str, Any] = {}
        if by_type:
            ov["method_modifications"] = method_of_settings(key, data)
        if "basis_set" in ans:
            ov["basis_modifications"] = basis_modifications(key, data)
        if "tolerance" in ans and isinstance(data.get("tolerances"), dict):
            tol = {k: data["tolerances"][k] for k in ("TOLINTEG", "TOLDEE") if k in data["tolerances"]}
            if tol:
                ov["tolerance_modifications"] = {"custom_tolerances": tol}
        if "dft_grid" in ans and data.get("dft_grid"):
            ov["grid_modifications"] = {"new_grid": data["dft_grid"]}
        scf = scf_modifications(ans, data)
        if scf:
            ov["scf_modifications"] = scf
        # the D3 form and gCP correction: step keys, as the planner writes them for a step that changes the method
        for k in ("dispersion_form", "gcp"):
            if k in ans and data.get(k) is not None:
                ov[k] = data[k]
        if {"opt_type", "opt_convergence"} & set(ans):
            if data.get("optimization_type"):
                ov["optimization_type"] = data["optimization_type"]
            if isinstance(data.get("optimization_settings"), dict):
                ov["optimization_settings"] = data["optimization_settings"]
        if {"freq_template", "numderiv", "ir"} & set(ans) and isinstance(data.get("freq_settings"), dict):
            ov["frequency_settings"] = data["freq_settings"]
        return ov

    def step_basis(self, i: int) -> Tuple[Optional[str], Optional[str]]:
        """(INTERNAL | EXTERNAL, the set's name or library) of step ``i``'s deck for the first structure: its
        own Basis set answer, else its parent's (a CIF start's conversion settings, a deck start's deck)."""
        key = f"{self.seq[i]}_{i + 1}"
        if i > 0 and calc_kind(self.seq[i]) == "d12":
            ans = ((self.draft.get("steps") or {}).get(key) or {}).get("answers") or {}
            b = ans.get("basis_set")
            if b == spec_step.SPEC_VALUE:
                s = (self.draft.get("steps") or {}).get(key) or {}
                return "EXTERNAL", (spec_step.spec_overrides(s).get("basis_modifications") or {}).get("new_basis")
            if b not in (None, "", "Keep the parent's basis set"):
                from . import setup as gui_setup
                _, BL, _ = _soc_tables()
                fam = {v: k for k, v in BL.FAMILY_LABELS.items()}.get(str(b))
                if fam or str(b) in gui_setup.external_basis_labels() or "/" in str(b):
                    return "EXTERNAL", fam or str(b)
                return "INTERNAL", str(b)
        if i == 0 or calc_kind(self.seq[i]) != "d12":
            if i == 0 and self.inp.kind == "cif":
                cfg = self.cif_effective()
                kind = "EXTERNAL" if str(cfg.get("basis_set_type") or "").upper() == "EXTERNAL" else "INTERNAL"
                return kind, cfg.get("basis_set_path") if kind == "EXTERNAL" and cfg.get("basis_set_path") \
                    else cfg.get("basis_set")
            if i == 0:
                m = re.search(r"^BASISSET\s*\n\s*(\S+)", self.inp.files[0].read_text(errors="replace"), re.M)
                return ("INTERNAL", m.group(1)) if m else ("EXTERNAL", None)
        pkey = parent_key(self.seq, i)
        return self.step_basis(int(pkey.rsplit("_", 1)[1]) - 1) if pkey else (None, None)

    def soc_basis_problem(self, i: int) -> Optional[str]:
        """Why step ``i``'s SOC deck cannot be written with its basis set (an internal set), with the external
        library to pick; None when SOC is off or the basis is external."""
        key = f"{self.seq[i]}_{i + 1}"
        s = (self.draft.get("steps") or {}).get(key) or {}
        if not soc_patches(s) or i == 0:
            return None
        kind, name = self.step_basis(i)
        if kind != "INTERNAL":
            return None
        d = soc_basis_default(self.inp, kind, name)
        return (f"{key}: a spin-orbit (SOC) deck needs an external basis set (explicit basis input for its "
                f"spin-orbit ECPs), and {name} is an internal one; pick {d['basis_set']} (or another external "
                f"set) in Basis set")

    def cif_effective(self) -> Dict[str, Any]:
        from mace.workflow.spec import _merge
        cfg = self.spec_base()
        _merge(cfg, self.step1_overrides() or {})
        return cfg

    # ---- decks
    def parent_deck(self, i: int) -> str:
        """The deck step ``i`` writes for the first structure: a CIF start's
        conversion with the workflow's settings, a deck start's deck, a later
        SCF step from a stand-in of its own parent (with its method)."""
        seq = self.seq
        key = f"{seq[i]}_{i + 1}"
        s = (self.draft.get("steps") or {}).get(key) or {}
        first = self.inp.files[0]
        if i == 0:
            if self.inp.kind == "d12":
                return first.read_text(errors="replace")
            from . import setup as gui_setup
            res = self.setup({"json_text": json.dumps(self.cif_effective(), indent=2), "form": False, "preview": True},
                             "cif2d12", base_type(seq[0]), "p0", first, self.st.rel(first),
                             gui_setup.source_key("cif2d12", first), schema=False)
        else:
            pkey = parent_key(seq, i)
            if step_code(self.draft, pkey) != DEFAULT_CODE_NAME or step_code(self.draft, key) != DEFAULT_CODE_NAME:
                from mace import codes as _codes
                raise BuildError(f"{key}: its deck comes from a {_codes.entry(step_code(self.draft, pkey)).label} run, "
                                 f"which the builder "
                                 f"cannot stand in for; the engine writes it when {pkey} has finished")
            pdeck = self.parent_deck(int(pkey.rsplit("_", 1)[1]) - 1)
            out_path = stand_in(self.work / f"pstandin_{i}", self.inp.materials[0], pdeck)
            answers, kp = split_kmesh(self.step_answers(key) if calc_kind(seq[i]) == "d12" else {})
            res = self.setup({"answers": answers, "patches": {**soc_patches(s), **kp}, "form": False, "preview": True},
                             "opt2d12", base_type(seq[i]),
                             f"p{i}", out_path, f"projected/{out_path.name}",
                             ("wf-standin", hashlib.sha256(pdeck.encode()).hexdigest(), "opt2d12"), schema=False)
            if calc_kind(seq[i]) == "d12":
                res = self.with_spec_values(key, s.get("answers") or {}, res, base_type(seq[i]), f"p{i}sp", out_path,
                                            pdeck)
        if not res.get("deck"):
            raise BuildError(f"No {key} deck to build the next step's form from: " + refusal_line(res))
        return res["deck"]

    def with_spec_values(self, key: str, answers: Dict[str, Any], res: Dict[str, Any], calc: str, tag: str,
                         out_path: Path, pdeck: str) -> Dict[str, Any]:
        """``res`` (opt2d12 asked with a later step's answers) with the deck of the settings its spec sets and no menu
        names too (``workflow_spec_step.left``), or of the spec's own settings file."""
        s = (self.draft.get("steps") or {}).get(key) or {}
        kept = _kept_entry(key, s.get("kept"))
        if kept is None:
            return res
        if kept[0].get("settings_file"):
            text = kept[1][kept[0]["settings_file"]]
        else:
            keys = spec_step.left(kept[0].get("overrides") or {}, answers, bool(soc_patches(s)))
            if not keys or not res.get("json_text"):
                return res
            text = json.dumps(spec_step.applied(json.loads(res["json_text"]), keys), indent=2)
        got = self.setup({"json_text": text, "form": False, "preview": True}, "opt2d12", calc, tag, out_path,
                         f"projected/{out_path.name}",
                         ("wf-standin", hashlib.sha256(pdeck.encode()).hexdigest(), "opt2d12", "spec"), schema=False)
        out = {**res, "json_text": text, "deck": got.get("deck")}
        if not got.get("deck"):
            out.update(refused=got.get("refused"), log=got.get("log"),
                       problems=(got.get("problems") or []) + (res.get("problems") or []))
        return out


def basis_modifications(key: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """The spec's basis_modifications for the basis set the CLI saved (its settings file ``data``): an internal
    set by name, or an external library (MACE's bundled family name, else its directory), either way whatever
    the parent step had."""
    if data.get("basis_set_type") == "EXTERNAL":
        lib = data.get("basis_set_path") or data.get("basis_set")
        if not lib or str(lib).startswith("EXTERNAL (from"):
            raise BuildError(f"{key}: the CLI named no external basis library for this choice")
        try:
            from mace.workflow.spec import _d12_constants
            _d12_constants()
            from mace.codes.crystal.d12 import basis_library
            lib = basis_library.portable_path(str(lib))
        except ImportError:                                                  # pragma: no cover
            pass
        return {"new_basis": str(lib), "basis_set_type": "EXTERNAL"}
    if not data.get("basis_set"):
        raise BuildError(f"{key}: the CLI named no basis set for this choice")
    return {"new_basis": data["basis_set"]}


def method_of_settings(key: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """The spec's method_modifications for the method the CLI saved (its settings file ``data``): a Hartree-Fock
    method by its name (UHF with spin on, RHF with it off), a DFT functional with its D3 answer."""
    if str(data.get("method") or data.get("method_type") or "").upper() == "HF":
        name = data.get("hf_method") or data.get("functional")
        if not name:
            raise BuildError(f"{key}: the CLI named no Hartree-Fock method for this choice")
        return {"new_functional": str(name).upper()}
    fn = str(data.get("dft_functional") or data.get("functional") or "")
    if not fn:
        raise BuildError(f"{key}: the CLI named no functional for this choice")
    d3 = bool(data.get("dispersion", data.get("use_dispersion"))) or fn.upper().endswith("-D3")
    return {"new_functional": re.sub(r"-D3$", "", fn, flags=re.I), "use_dispersion": d3}


def scf_modifications(ans: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
    """The spec's scf_modifications for a later step's answered SCF fields: the values the CLI saved for
    them (its settings file ``data``), as the keys CRYSTALOptToD12 reads (d12_constants.SCF_MODIFICATION_KEYS)."""
    scf = data.get("scf_settings") if isinstance(data.get("scf_settings"), dict) else {}
    out: Dict[str, Any] = {}
    if "maxcycle" in ans and scf.get("maxcycle") is not None:
        out["MAXCYCLE"] = int(scf["maxcycle"])
    if "fmixing" in ans and scf.get("fmixing") is not None:
        out["FMIXING"] = int(scf["fmixing"])
    if "scf_method" in ans and scf.get("method"):
        out["METHOD"] = str(scf["method"]).upper()
    if {"levshift", "levshift_values"} & set(ans):
        lv = scf.get("levshift")
        out["LEVSHIFT"] = [int(lv[0]), int(lv[1])] if isinstance(lv, (list, tuple)) and len(lv) >= 2 else None
    if {"smearing", "smear_width"} & set(ans):
        width = data.get("smearing_width")
        out["SMEAR"] = float(width) if data.get("use_smearing") and width else None
    if "spin" in ans:
        out["SPIN"] = bool(data.get("spin_polarized", data.get("is_spin_polarized")))
    if "spinlock" in ans and out.get("SPIN") is not False:
        out["SPINLOCK"] = int(data.get("spinlock") or 0)
    if "ppan" in ans:
        out["PPAN"] = bool(scf.get("ppan", True))
    if "scf_direct" in ans:
        out["SCFDIR"] = bool(scf.get("scf_direct", True))
    if {"histdiis", "histdiis_size"} & set(ans):
        out["HISTDIIS"] = int(scf["histdiis"]) if scf.get("histdiis") else None
    if {"memory_sizes", "biposize", "exchsize"} & set(ans):
        for key in ("biposize", "exchsize"):
            if scf.get(key) is not None:
                out[key.upper()] = int(scf[key])
    return out


def guessp_row(res: Dict[str, Any], draft: Dict[str, Any]) -> None:
    """A later SCF step's GUESSP restart row: Calculation Setup's follow-up row, bound to the one workflow value
    (the spec's execution.guessp_restart, "ex"), so every later SCF step shows the same answer."""
    on = (draft.get("execution") or {}).get(GUESSP_ROW) is True
    for f in res.get("form") or []:
        if f.get("id") == GUESSP_ROW:
            f.update(ex=GUESSP_ROW, value="Yes" if on else "No", raw=on, answered=on, hint=GUESSP_HELP)


def _yes(value: Any) -> bool:
    return value is True or str(value).strip().lower() in ("y", "yes", "true")


def later_fields(calc: str, answers: Dict[str, Any]) -> Tuple[str, ...]:
    """What a later step of type ``calc`` can change: LATER_FIELDS, and a FREQ step's phonon supercell when
    its template is the phonon band structure."""
    if calc == "FREQ":
        return freq_step_fields(answers)
    return LATER_FIELDS.get(calc, METHOD_FIELDS)


def freq_step_fields(answers: Dict[str, Any]) -> Tuple[str, ...]:
    """A later FREQ step's fields for these answers: the phonon supercell only with the phonon template."""
    phonon = str((answers or {}).get("freq_template") or "").strip() in PHONON_TEMPLATES
    return LATER_FIELDS["FREQ"] + ((PHONON_SUPERCELL,) if phonon else ())


def phonon_supercell_settings(freq_settings: Dict[str, Any], value: Any, key: str = "FREQ") -> Dict[str, Any]:
    """The step's frequency_settings with the Phonon supercell answer (stored as the CLI stores it: "auto",
    [n1, n2, n3] or 9 integers, never a resolved copy)."""
    from mace.codes.crystal.d12.d12_calc_freq import parse_phonon_supercell
    try:
        scel = parse_phonon_supercell(value)
    except ValueError as e:
        raise BuildError(f"{key}: Phonon supercell {e}")
    return {**(freq_settings or {}), "scelphono": scel}


def phonon_supercell_row(res: Dict[str, Any], answers: Dict[str, Any]) -> Dict[str, Any]:
    """The Phonon supercell row of a later FREQ step with the phonon template: the template's supercell
    (from the CLI's settings) as the default, "auto" and "1 1 1" offered beside it."""
    try:
        scel = (json.loads(res.get("json_text") or "{}").get("freq_settings") or {}).get("scelphono")
    except ValueError:
        scel = None
    default = " ".join(str(v) for v in scel) if isinstance(scel, (list, tuple)) else (str(scel) if scel else None)
    answered = answers.get(PHONON_SUPERCELL) not in (None, "")
    value = str(answers[PHONON_SUPERCELL]) if answered else default
    return {"id": PHONON_SUPERCELL, "label": "Phonon supercell (SCELPHONO)", "section": "Frequencies", "kind": "value",
            "unit": "", "how": "cli", "question": "Phonon supercell", "default": default, "value": value, "raw": value,
            "answered": answered, "suggestions": [s for s in ("auto", "1 1 1", default) if s],
            "hint": "auto: the smallest supercell that makes the band path's points exact, worked out from each "
                    "structure's path when its deck is written; 1 1 1: Γ only; or n1 n2 n3. Empty keeps the "
                    "template's"}


def refusal_line(res: Dict[str, Any]) -> str:
    """The CLI's reason for writing no deck, in one line: its "Not writing <deck>: <reason>" (a SOC
    refusal), else the last line that says something (never the bare "[ERROR]" tag it ends with)."""
    from . import setup as gui_setup
    soc = (res.get("soc") or {}).get("refusal") or gui_setup.soc_refusal(res.get("log") or "")
    if soc:
        return soc
    words = [ln.strip() for ln in (res.get("refused") or "").splitlines()
             if re.sub(r"^\W*(\[?(ERROR|ERR|X)\]?)\W*", "", ln.strip())]
    return words[-1] if words else "the CLI wrote none"


STAND_IN_KPATH_NOISE = re.compile(r"no computed geometry block found|seekpath library failed|"
                                  r"Shrink factor \d+ cannot represent the k-path points exactly")
# fields of a CIF start's first step that are not changed here (the structure's own; the chain's)
STEP1_FIXED = ("calc_type", "dimensionality")
# The step's settings as the one Setup form draws them (PX-F2, U-022: Setup's mace.optionform/1 document, adapted
# per step here): its default is the chain's, a row the step cannot change is read-only with its reason, and the
# chain's spin-orbit rules gray the choices a SOC step cannot take.
WORKFLOW_HOST = "workflow"
SOC_NO_INTERNAL_BASIS = "a spin-orbit (SOC) deck needs an external basis set"
SOC_NO_TWO_COMPONENT = "no two-component form in CRYSTAL23 (manual ch. 6)"


def _step_display(row: Dict[str, Any], value: Any, later: bool = False) -> Tuple[Any, Optional[str]]:
    """(the value as the form holds it, its words) of ``value`` in Setup's row ``row``; a later step names an inherited
    spin as the spin treatment and a row's inherited value in the deck's own words (the k-point mesh: "SHRINK 8 16")."""
    from . import setup as gui_setup
    if value is None or value == "":
        return None, None
    if row.get("kind") == "yesno":
        on = value in (True, "Yes", "y", "yes")
        if later and row.get("id") == "spin":
            return on, "spin-polarized" if on else "closed shell"
        return on, "Yes" if on else "No"
    if later and row.get("default_label") and str(value) == str(row.get("default")):
        return str(value), str(row["default_label"])
    opt = gui_setup._row_option(row, value) if row.get("kind") == "menu" else None
    return str(value), (gui_setup._short_label(row["id"], opt) if opt else str(value))


def _choice_value(fld: Dict[str, Any], row: Dict[str, Any], raw: Any) -> Any:
    """The value of the document's entry for ``raw`` (the row's option head), None when the menu has none."""
    choices = fld.get("choices") or []
    if any(c.get("value") == raw for c in choices):
        return raw
    for c, o in zip(choices, row.get("options") or []):
        if o.get("head") == raw:
            return c.get("value")
    return None


SOC_SWITCH_WORDS = ("On", "Off")     # the builder's Spin-orbit coupling switch (1.1.6), not Yes/No
SOC_OFF_LINE = "off (scalar deck)"


def workflow_form(res: Dict[str, Any], first: bool, soc_on: bool = False) -> None:
    """``res["optionform"]`` (run_setup's document of this step) adapted for the builder (host "workflow"):

    * a CIF start's first step: each field's default is the value the chain converts with (``base_values``), its
      line "<value> · workflow default";
    * a later SCF step: an unchanged field's line names the step it is inherited from ("<value> · inherited from
      SP (step 2)");
    * a field outside ``editable`` is read-only (``grayed``) with the reason the step's row gives;
    * a SOC step (``soc_on``, where SOC applies): an internal basis set and a functional without a two-component
      form are offered no more, each with its reason;
    * the Spin-orbit coupling section only where the chain lets SOC be set (elsewhere its note is the chain's
      reason); its starting guess is a restart, not offered in a workflow;
    * the builder's own rows: the GUESSP restart (the workflow's ``execution.guessp_restart``) and a later FREQ
      step's Phonon supercell.
    No value, answer or deck changes: the page posts what the step's rows post."""
    from . import setup as gui_setup
    doc = res.get("optionform")
    if not isinstance(doc, dict):
        return
    doc = copy.deepcopy(doc)
    doc["host"] = WORKFLOW_HOST
    rows = {f.get("id"): f for f in res.get("form") or []}
    editable, base = res.get("editable"), res.get("base_values") or {}
    parent = res.get("parent")
    m = STEP_KEY_RE.match(str(parent or ""))
    pname = f"{m.group(1)} (step {m.group(2)})" if m else str(parent or "")
    g = res.get("soc_group") or {}
    socnow = soc_on and not first and bool(g.get("applies"))
    keep_internal = ((g.get("basis") or {}).get("parent_kind") == "INTERNAL")
    fields = doc.setdefault("fields", [])
    # the builder's own rows beside run_setup's: a later FREQ step's Phonon supercell (the spec's frequency_settings)
    ph = rows.get(PHONON_SUPERCELL)
    if ph is not None and not any(f.get("key") == PHONON_SUPERCELL for f in fields):
        at = next((n + 1 for n, f in enumerate(fields) if f.get("key") == "ir"),
                  max((n + 1 for n, f in enumerate(fields) if f.get("section") == "freq"), default=len(fields)))
        fields.insert(at, gui_setup._row_field(ph, None, not first, "out", {}))
        res.setdefault("post", {})[PHONON_SUPERCELL] = "answers"
    later = res.get("mode") == "opt2d12"
    for fld in fields:
        row = rows.get(fld.get("key"))
        if row is None:
            continue
        d = fld.setdefault("default", {})
        if row.get("note") and not fld.get("note"):
            # the row's note under its box, as the builder's own row had it (a later step's spin change, its "auto"
            # k-point mesh, a low MAXCYCLE)
            fld["note"] = row["note"]
        for c in fld.get("choices") or []:
            if fld.get("key") in gui_setup.PRESET_FIELDS and c.get("title"):
                # a preset's entry reads the values it sets, as the builder's own menu listed it ("Standard
                # (TOLINTEG: 7 7 7 7 14, TOLDEE: 7)"), not in its title only
                c["label"] = f"{c.get('label')} ({c.pop('title')})"
        if row.get("ex"):
            # the GUESSP restart: one workflow value (execution.guessp_restart), the same on every later SCF step
            on = row.get("raw") is True
            d.update(value=on, display="Yes" if on else "No", initial="No",
                     line=f"{'Yes' if on else 'No'} on every later SCF step of this workflow")
            if row.get("hint"):
                fld["help"] = row["hint"]
            continue
        if editable is not None and row["id"] not in editable and not fld.get("grayed"):
            fld["grayed"] = ("set by the chain and the structures" if first
                             else f"inherited from {pname} (each structure's own)")
        if first:
            was = base.get(row["id"])
            value, words = _step_display(row, was)
            line = f"{words if words is not None else 'Not set'} · workflow default"
            now = row.get("value")
            if not fld.get("grayed") and now not in (None, "") and str(now) != str(was if was is not None else ""):
                # a value changed here: its own words, then the chain's value it replaces
                _, nw = _step_display(row, now)
                d.update(value=value, display=words, initial=line, line=f"Default {nw} · yours")
            else:
                d.update(value=value, display=words, initial=words if words is not None else d.get("initial"), line=line)
        elif later:
            _, words = _step_display(row, row.get("default", row.get("value")), True)
            line = f"{words} · inherited from {pname}" if words is not None else f"inherited from {pname}"
            if not row.get("changed") and not row.get("answered"):
                d["line"] = line
            else:
                d["initial"] = line
        if not first and d.get("value") is None:
            # the row shows the value the step has with nothing changed (a later step's inherited one, also on a
            # read-only row, a properties step's MACE default), as the builder's own row did (its box held "12 24",
            # its menu "1 - Automatic", a read-only Target pressure "0"): the default says it where run_setup's
            # document has none
            inh, inh_words = _step_display(row, row.get("default"))
            if inh is not None and fld.get("choices"):
                inh = _choice_value(fld, row, inh)
            if inh is not None:
                d.update(value=inh, display=inh_words)
        if socnow and fld.get("choices") and row["id"] in ("basis_set", "functional"):
            take = g.get("functionals")
            for c, o in zip(fld["choices"], row.get("options") or []):
                if c.get("value") == row.get("value"):
                    continue
                why = (SOC_NO_INTERNAL_BASIS if row["id"] == "basis_set" and (
                    str(o.get("group") or "").startswith("Internal")
                    or (o.get("head") == "Keep the parent's basis set" and keep_internal))
                    else SOC_NO_TWO_COMPONENT if row["id"] == "functional" and take is not None
                    and o.get("head") not in take else "")
                if why:
                    c.update(offered=False, reason=why)
    if "soc_group" in res and res.get("soc_group") is not None:
        if not g.get("applies"):
            # the chain lets no SOC deck be written here: the section says why, nothing to set
            doc["fields"] = [f for f in fields if f.get("section") != "soc"]
            secs = [s for s in doc.get("sections") or [] if s.get("id") != "soc"]
            if g.get("reason"):
                secs.append({"id": "soc", "label": "Spin-orbit coupling", "note": str(g["reason"])})
            doc["sections"] = secs
        else:
            basis_set = any(f.get("key") == "soc_basis" and (f.get("default") or {}).get("value") not in (None, "")
                            for f in fields)
            for f in fields:
                d = f.setdefault("default", {})
                unset = gui_setup.SOC_NOT_SET.get(f.get("key"))
                if f.get("section") == "soc" and f.get("choices") is not None and unset and d.get("value") is None \
                        and not (f.get("key") == "soc_ecp" and basis_set):
                    # a SOC menu with nothing set shows the choice the deck is written with (Setup's "Not set:
                    # <choice>"), as the builder's own menus did ("INPSOC", "From scratch"): its own entry where it
                    # has one, else that choice as the menu's first entry (posting nothing); never "Not set"
                    c = next((c for c in f["choices"] if str(c.get("label")).lower() == unset.lower()), None)
                    if c is None:
                        c = {"value": "", "label": unset[:1].upper() + unset[1:], "offered": True}
                        f["choices"].insert(0, c)
                    d.update(value=c["value"], display=c["label"])
                if f.get("key") == "soc_guess":
                    # a restart is not offered in a workflow: each restart entry says why (the chain's reason)
                    why = str(g.get("restart_reason") or "a restart: not offered in a workflow")
                    for c in f.get("choices") or []:
                        if c.get("value"):
                            c.update(offered=False, reason=why)
                elif f.get("key") == "soc":
                    # the switch reads On or Off as the builder's did; off is the scalar deck, never "Not set"
                    f["switch_words"] = list(SOC_SWITCH_WORDS)
                    d = f.setdefault("default", {})
                    if d.get("value") is None:
                        d.update(value=False, display=SOC_SWITCH_WORDS[1], initial=SOC_OFF_LINE, line=SOC_OFF_LINE)
    res["optionform"] = doc


def step_form(st, inp: Inputs, draft: Dict[str, Any], seq: List[str], i: int, body: Dict[str, Any],
              work: Path, ctx, cache_get, cache_put) -> Dict[str, Any]:
    """The Calculation Setup form of one step (gui/setup.py's run_setup,
    the CLI's own questions):

    * a CIF start's first step: the form of the workflow's own conversion
      settings (not ``mace convert``'s defaults: a workflow converts with
      the plan's cif_conversion_config), with the answers' changes merged in;
      ``base_values`` are the values with nothing changed;
    * a later SCF step: opt2d12 on a stand-in parent made from its parent
      step's deck; the method, basis set, DFT grid and SCF settings (and OPT's
      or FREQ's own) can change, everything else is each structure's parent's
      (``editable``; an unanswered field shows the parent step's value);
    * a properties step: opt2d3 on a stand-in parent, every field.
    """
    from . import setup as gui_setup
    b = Builder(st, inp, draft, work, ctx, cache_get, cache_put)
    key = f"{seq[i]}_{i + 1}"
    calc = base_type(seq[i])
    first = inp.files[0]
    preview_deck = body.get("preview", True) is not False
    if step_code(draft, key) != DEFAULT_CODE_NAME:
        return code_form(st, inp, draft, seq, i)
    if i == 0 and inp.kind == "d12":
        return {"mode": "deck", "step": key, "calc_type": seq[0], "readonly": True, "form": [],
                "deck": first.read_text(errors="replace"), "deck_name": first.name, "parent": None,
                "note": "The first step runs your decks as they are.", "soc_group": soc_group(inp, seq, i)}
    if i == 0:
        answers, patches = body.get("answers") or {}, body.get("patches") or {}
        bad = [a for a in answers if a in STEP1_FIXED]
        if bad:
            raise BuildError(f"{', '.join(bad)} is set by the chain and the structures, not here")
        src = gui_setup.source_key("cif2d12", first)
        base = b.spec_base()
        chain = b.cif_base()
        mag_answers = {k: v for k, v in answers.items() if str(k).startswith("magnetic.")}
        answers = plain_answers(answers)
        ov = b.first_changes(answers, patches)
        s = (draft.get("steps") or {}).get(key) or {}
        from mace.workflow.spec import _merge
        eff = copy.deepcopy(base)
        _merge(eff, ov)
        res = b.setup({"json_text": json.dumps(eff, indent=2), "preview": preview_deck}, "cif2d12", calc, "s0",
                      first, st.rel(first), src)
        base_res = b.setup({"json_text": json.dumps(base, indent=2), "preview": False}, "cif2d12", calc, "s0b",
                           first, st.rel(first), src)
        magnetic_rows(res, mag_answers)
        res.update(step=key, parent=None, material_id=inp.materials[0], overrides=ov,
                   base_values={f["id"]: f.get("value") for f in base_res.get("form") or []},
                   editable=[f["id"] for f in res.get("form") or [] if f["id"] not in STEP1_FIXED
                             and not str(f["id"]).startswith("q:") and f.get("how") != "patch"],
                   soc_group=soc_group(inp, seq, i))
        workflow_form(res, True)
        for fid, value in ((draft.get("magnetic_spec") or {}).get("answers") or {}).items():
            d = (_doc_field(res, fid) or {}).get("default") or {}
            if d.get("line") and mag_answers.get(fid) == value:         # the spec's Magnetic order rule, as it was read
                d["line"] = d["line"].replace(" · yours", f" · {SPEC_SOURCE}")
        if s.get("kept"):
            chain_res = b.setup({"json_text": json.dumps(chain, indent=2), "preview": False}, "cif2d12", calc, "s0c",
                                first, st.rel(first), src)
            was = {f["id"]: f.get("value") for f in chain_res.get("form") or []}
            mark_base(res, {k: v for k, v in res["base_values"].items() if v != was.get(k)}, answers)
            mark_soc(res, s, patches)
            for fid, words in spec_step.first_values(base, res["base_values"], calc).items():
                res["base_values"][fid] = spec_step.SPEC_VALUE
                fld = _doc_field(res, fid)
                if fld is None or fld.get("grayed"):
                    continue
                spec_choice(fld, words)
                d, line = fld.setdefault("default", {}), f"{words} · {SPEC_SOURCE}"
                d["initial"] = line
                if fid not in answers:
                    d.update(line=line, value=spec_step.SPEC_VALUE, display=words)
                    row = next((f for f in res.get("form") or [] if f.get("id") == fid), {})
                    row["value"] = spec_step.SPEC_VALUE
                elif answers[fid] != spec_step.SPEC_VALUE:
                    d["line"] = f"Default {_row_words(res, fid, answers[fid])} · yours"
                fld["spec"] = True
        return res
    pkey = parent_key(seq, i)
    pdeck = b.parent_deck(int(pkey.rsplit("_", 1)[1]) - 1)
    if calc == "TAU":
        return tau_form(inp, draft, seq, i, pkey, pdeck)
    if calc in MODULE_STEP_TYPES:
        return module_form(inp, draft, seq, i, pkey, pdeck, work, ctx, cache_get, cache_put)
    out_path = stand_in(work / f"standin_{i}", inp.materials[0], pdeck)
    mode = "opt2d3" if calc_kind(seq[i]) == "d3" else "opt2d12"
    s = (draft.get("steps") or {}).get(key) or {}
    kept = _kept_entry(key, s.get("kept"))
    file_text = kept[1][kept[0]["settings_file"]] if kept is not None and kept[0].get("settings_file") else None
    if file_text is not None and mode == "opt2d12" or kept is not None and mode == "opt2d3" \
            and set(kept[0].get("overrides") or {}) - {"relaxation_time"}:
        return closed_form(b, key, calc, mode, kept, file_text, pkey, out_path, pdeck, seq, i)
    # a stand-in output has no real structure for SeeK-path: its BAND form shows the static table path
    given = spec_step.cli_answers(body.get("answers") or {}, s)
    answers, kp = split_kmesh(given) if mode == "opt2d12" else (given, {})
    # the phonon supercell is the builder's own row (the spec's frequency_settings), not a CLI answer
    answers = {k: v for k, v in answers.items() if k != PHONON_SUPERCELL}
    # a parent step without PPAN: this step's deck has none either unless its row says Yes (the follow-up rule)
    ppan_parent = b.parent_ppan(i)
    ppan_inherited = mode == "opt2d12" and "ppan" in LATER_FIELDS.get(calc, ()) and "ppan" not in answers \
        and not ppan_parent
    if ppan_inherited:
        answers = {**answers, "ppan": "No"}
    src = ("wf-standin", hashlib.sha256(pdeck.encode()).hexdigest(), mode)
    rel = f"projected/{out_path.name}"
    if file_text is not None:
        res = file_form(b, calc, file_text, answers, body.get("patches") or {}, preview_deck, out_path, rel, src)
    else:
        res = b.setup({"answers": answers, "patches": {**(body.get("patches") or {}), **kp},
                       "json_text": body.get("json_text"), "preview": preview_deck, "stand_in_kpath": mode == "opt2d3"},
                      mode, calc, f"s{i}", out_path, rel, src)
    if kept is not None and mode == "opt2d12" and preview_deck:
        res = b.with_spec_values(key, body.get("answers") or {}, res, calc, f"s{i}sp", out_path, pdeck)
    if mode == "opt2d3" and calc == "TRANSPORT":
        res["stand_in_fermi_note"] = STAND_IN_FERMI_NOTE.format(STAND_IN_FERMI_AU * HARTREE_TO_EV)
    if mode == "opt2d3" and calc == "BAND":
        # what the CLI says about the stand-in's missing structure is the stand-in's, not the user's to act on
        res["problems"] = [p for p in res.get("problems") or []
                           if not STAND_IN_KPATH_NOISE.search(str(p.get("message")))]
        res["static_kpath_note"] = ("The path in this deck is the static table path of the space group: the real step "
                                    "computes SeeK-path's path (the default) from the finished output.")
    res.update(step=key, parent=pkey, material_id=inp.materials[0], standin=True,
               editable=list(later_fields(calc, body.get("answers") or {})) + [GUESSP_ROW] if mode == "opt2d12"
               else None, soc_group=soc_group(inp, seq, i))
    if mode == "opt2d12":
        guessp_row(res, draft)
    if mode == "opt2d12" and PHONON_SUPERCELL in (res.get("editable") or ()):
        row = phonon_supercell_row(res, body.get("answers") or {})
        form = res.setdefault("form", [])
        at = next((n + 1 for n, f in enumerate(form) if f.get("id") == "ir"), len(form))
        form.insert(at, row)
        if row["answered"] and res.get("json_text") and preview_deck:
            # the projected deck with this supercell (the CLI writes it from the settings the spec carries)
            data = json.loads(res["json_text"])
            data["freq_settings"] = phonon_supercell_settings(data.get("freq_settings") or {}, row["value"], key)
            text = json.dumps(data, indent=2)
            res2 = b.setup({"json_text": text, "form": False, "preview": True}, mode, calc, f"s{i}ph", out_path,
                           f"projected/{out_path.name}",
                           ("wf-standin", hashlib.sha256(pdeck.encode()).hexdigest(), mode, row["value"]),
                           schema=False)
            if res2.get("deck"):
                res["deck"] = res2["deck"]
    if mode == "opt2d12":
        maxcycle_hint(res, calc)
        spin_hint(res, (body.get("patches") or {}).get("soc") is True)
        ppan_hint(res, ppan_parent, ppan_inherited)
        kmesh_hint(res, pdeck)
        g = res.get("soc_group") or {}
        if g.get("applies"):
            # inherited basis (the parent's) and what a SOC deck of this step is written with by default
            g["basis"] = soc_basis_default(inp, *b.step_basis(int(pkey.rsplit("_", 1)[1]) - 1))
            form = {f.get("id"): f for f in res.get("form") or []}
            g["functionals"] = soc_functionals([o.get("head") for o in (form.get("functional") or {}).get("options")
                                                or []], _form_d3(form))
            if (body.get("patches") or {}).get("soc") is True:
                # this form's answers and SOC choices, over the draft's
                d2 = copy.deepcopy(draft)
                st2 = d2.setdefault("steps", {}).setdefault(key, {})
                st2["answers"] = dict(body.get("answers") or {})
                st2["soc"] = {k: v for k, v in (body.get("patches") or {}).items() if k in SOC_KEYS}
                soc_problems(res, Builder(st, inp, d2, work, ctx, cache_get, cache_put), i)
    if calc == "TRANSPORT":
        from mace.workflow.tau_step import tau_before
        tau = tau_before(seq, seq[i])
        rt = ((draft.get("steps") or {}).get(key) or {}).get("relaxation_time")
        res["relaxation"] = {"value": "auto" if tau else (rt if rt not in (None, "") else "default"),
                             "tau_step": f"{tau}_{seq.index(tau) + 1}" if tau else None, "default_fs": 10}
        text_now = res.get("file_text") or res.get("json_text")
        if preview_deck and res.get("deck") and text_now and not tau and rt not in (None, "", "default", "auto"):
            # the projected deck with this step's relaxation time (the spec's override, not in the settings file)
            data = json.loads(text_now)
            conf = data["configuration"] if isinstance(data.get("configuration"), dict) else data
            from mace.workflow.tau_step import check_relaxation_time
            conf["relaxation_time"] = check_relaxation_time(rt, key)
            got = b.setup({"json_text": json.dumps(data, indent=2), "form": False, "preview": True}, mode, calc,
                          f"s{i}rt", out_path, rel, src + (str(rt),), schema=False)
            res["deck"] = got.get("deck") or res["deck"]
    workflow_form(res, False, (body.get("patches") or {}).get("soc") is True)
    if kept is not None and mode == "opt2d12":
        mark_answers(res, s, body.get("answers") or {})
        mark_soc(res, s, body.get("patches") or {})
    elif file_text is not None:
        mark_base(res, res.pop("spec_values"), answers)
    return res


# ------------------------------------------------------------------ a step opened from a spec: what its form says
SPEC_SOURCE = "from the spec"


def _own_keys(answers: Dict[str, Any]) -> Tuple[str, ...]:
    from . import setup as gui_setup
    return tuple(k for f in answers if f in gui_setup.FIELD for k in gui_setup.FIELD[f].keys)


def spec_answers_change(b: "Builder", form: Dict[str, Any], answers: Dict[str, Any], patches: Dict[str, Any],
                        mode: str, calc: str, source: Path, rel: str, src: Any) -> Tuple[Dict[str, Any], str, str]:
    """(the settings' keys that these answers change from the values ``form`` shows for the same fields, the CLI's
    settings for those values, its settings for the answers). A value of the form the CLI does not take as an answer
    counts as unanswered."""
    from . import setup as gui_setup

    def ask(ans, pat, tag):
        try:
            return b.setup({"answers": ans, "patches": pat, "form": False, "preview": False,
                            "stand_in_kpath": mode == "opt2d3"}, mode, calc, tag, source, rel, src, schema=False)
        except gui_setup.SetupError as e:
            return {"refused": str(e)}
    rows = [f for f in form.get("form") or [] if f.get("value") not in (None, "") and f.get("how") == "cli"]
    was = {f["id"]: f["value"] for f in rows if f["id"] in answers}
    # the spec's other values too: a question can hang on one (the DOSS points on a Custom resolution)
    rest = {f["id"]: f["value"] for f in rows if f["id"] not in answers and f.get("value") != f.get("default")}
    old = new = None
    for n, more in enumerate((rest, {})):
        old, new = (ask({**more, **x}, y, f"sa{n}{z}") for x, y, z in ((was, {}, "o"), (answers, patches, "n")))
        if old.get("json_text") and new.get("json_text"):
            break
    if not new.get("json_text"):
        raise BuildError("the CLI wrote no settings for these answers: " + refusal_line(new))
    old = old.get("json_text") or ask({}, {}, "sap").get("json_text") or "{}"
    diff = spec_step.difference(json.loads(new["json_text"]), json.loads(old), _own_keys(answers))
    for k in ("calculation_type", "dimensionality"):
        diff.pop(k, None)
    return diff, old, new["json_text"]


def file_form(b: "Builder", calc: str, text: str, answers: Dict[str, Any], patches: Dict[str, Any], preview: bool,
              out_path: Path, rel: str, src: Any) -> Dict[str, Any]:
    """A properties step with the spec's settings file: opt2d3's form of that file, the form's changes made in it.
    ``file_text``: the file as it is written then; ``spec_values``: the rows the file sets to another value than
    MACE's default, each row's default being the file's value."""
    def run(body, tag):
        return b.setup({"stand_in_kpath": True, **body}, "opt2d3", calc, tag, out_path, rel, src)
    base = run({"json_text": text, "preview": False}, "sf0")
    now = text
    if answers or patches:
        _, old, new = spec_answers_change(b, base, answers, patches, "opt2d3", calc, out_path, rel, src)
        now = spec_step.merged_file(text, old, new, _own_keys(answers))
    res = run({"json_text": now, "answers": answers, "preview": preview}, "sf3")
    was = {f["id"]: f for f in base.get("form") or []}
    values = {}
    for f in res.get("form") or []:
        w = was.get(f["id"])
        if w is None:
            continue
        if w.get("value") != w.get("default"):
            values[f["id"]] = w.get("value")
        f["default"] = w.get("value")                    # Reset, and a value typed back, is the file's
    res.update(file_text=now, spec_values=values)
    return res


def closed_form(b: "Builder", key: str, calc: str, mode: str, kept: Tuple[Dict[str, Any], Dict[str, str]],
                text: Optional[str], pkey: str, out_path: Path, pdeck: str, seq: List[str], i: int) -> Dict[str, Any]:
    """A step whose spec settings the form cannot hold (an SCF step's settings file, a properties step's raw
    configuration): what the spec runs, with the projected deck of a settings file, and no fields."""
    out = {"mode": "spec", "step": key, "calc_type": seq[i], "parent": pkey, "material_id": b.inp.materials[0],
           "form": [], "soc_group": None, "standin": True, "deck": None}
    if text is not None and mode == "opt2d12":
        res = b.with_spec_values(key, {}, {}, calc, f"s{i}sp", out_path, pdeck)
        out["deck"] = res.get("deck")
        if not res.get("deck"):
            out["refusal"] = f"No {key} deck for {b.inp.materials[0]}: {refusal_line(res)}"
    return out


def _doc_field(res: Dict[str, Any], key: str) -> Optional[Dict[str, Any]]:
    return next((f for f in ((res.get("optionform") or {}).get("fields") or []) if f.get("key") == key), None)


def _row_words(res: Dict[str, Any], fid: str, value: Any) -> str:
    row = next((f for f in res.get("form") or [] if f.get("id") == fid), {})
    return str(_step_display(row, value)[1] if value not in (None, "") else "Not set")


def mark_base(res: Dict[str, Any], values: Dict[str, Any], answers: Dict[str, Any]) -> None:
    """The rows the spec sets (``values``) on a form that starts from the spec's settings: their default is the spec's
    value and says so."""
    for fid, value in values.items():
        fld = _doc_field(res, fid)
        if fld is None or fld.get("grayed"):
            continue
        d = fld.setdefault("default", {})
        line = f"{_row_words(res, fid, value)} · {SPEC_SOURCE}"
        if fid in answers:
            d["initial"] = line
        else:
            d.update(line=line, initial=line)
            row = next((f for f in res.get("form") or [] if f.get("id") == fid), {})
            shown = _step_display(row, value)[0]
            if fld.get("choices"):
                shown = _choice_value(fld, row, shown)
            if shown is not None:
                d["value"] = shown
        fld["spec"] = True


def spec_choice(fld: Dict[str, Any], words: str) -> None:
    """The menu entry of a spec's value the menu cannot name, first."""
    fld.setdefault("choices", []).insert(0, {"value": spec_step.SPEC_VALUE, "label": words, "offered": True})
    if fld.get("groups"):
        fld["groups"].insert(0, {"label": spec_step.SPEC_VALUE, "values": [spec_step.SPEC_VALUE]})


def mark_answers(res: Dict[str, Any], s: Dict[str, Any], answers: Dict[str, Any]) -> None:
    """A later SCF step's rows still at the spec's value say so beside the value they replace; a menu that cannot name
    the spec's value gets it as an entry of its own, first."""
    seed = spec_step.seed_of(s) or {}
    was = seed.get("answers") or {}
    named = spec_step.values_shown(spec_step.spec_overrides(s), seed)
    for fid, value in was.items():
        fld = _doc_field(res, fid)
        if fld is None:
            continue
        words = named.get(fid)
        row = next((f for f in res.get("form") or [] if f.get("id") == fid), {})
        if words is None and str(answers.get(fid)) == str(value):
            row["value"] = value
        if words is not None:
            spec_choice(fld, words)
            if str(answers.get(fid)) == spec_step.SPEC_VALUE:
                row.update(value=spec_step.SPEC_VALUE, answered=True)
        if str(answers.get(fid)) != str(value):
            continue
        d = fld.setdefault("default", {})
        if "initial" not in d or not str(d.get("initial") or "").count("inherited"):
            d["initial"] = d.get("line")
        shown = words if words is not None else _row_words(res, fid, value)
        unit = f" {fld['units']}" if fld.get("units") else ""
        d["line"] = f"Default {shown}{unit} · {SPEC_SOURCE}"
        fld["spec"] = True


def mark_module(res: Dict[str, Any], seed: Dict[str, Any], module: Dict[str, Any]) -> None:
    """The module rows still at the spec's value."""
    for k, v in (seed.get("module") or {}).items():
        fld = _doc_field(res, k)
        if fld is None or isinstance(v, (dict, list)) or k == "print" and not v or module.get(k) != v:
            continue
        shown = next((c.get("label") for c in fld.get("choices") or [] if c.get("value") == v),
                     "Yes" if v is True else "No" if v is False else v)
        d = fld.setdefault("default", {})
        d["initial"] = d.get("initial") or d.get("line")
        d["line"] = f"Default {shown} · {SPEC_SOURCE}"
        fld["spec"] = True


def mark_soc(res: Dict[str, Any], s: Dict[str, Any], patches: Dict[str, Any]) -> None:
    """The spin-orbit rows still at the spec's value; a restart guess, which the builder does not offer, as its row's
    value."""
    seed = (spec_step.seed_of(s) or {}).get("soc") or {}
    for k, v in seed.items():
        fld = _doc_field(res, k)
        if fld is None or patches.get(k) != v:
            continue
        shown = SOC_SWITCH_WORDS[0] if v is True else next(
            (c.get("label") for c in fld.get("choices") or [] if c.get("value") == v), v)
        d = fld.setdefault("default", {})
        d["initial"] = d.get("initial") or d.get("line")
        d["line"] = f"Default {shown} · {SPEC_SOURCE}"
        fld["spec"] = True
    guess = spec_step.spec_overrides(s).get(spec_step.SOC_GUESS)
    fld = _doc_field(res, spec_step.SOC_GUESS)
    if guess and fld is not None and patches.get("soc") is True:
        label = next((c.get("label") for c in fld.get("choices") or [] if c.get("value") == guess), str(guess))
        fld.setdefault("default", {}).update(value=guess, display=label, line=f"{label} · {SPEC_SOURCE}",
                                             initial=f"{label} · {SPEC_SOURCE}")
        fld["spec"] = True


def magnetic_rows(res: Dict[str, Any], answers: Dict[str, Any]) -> None:
    """A CIF start's first step: the Magnetic order rows of one rule for every structure (Batch Setup's,
    ``mace.gui.batch.magnetic_fields``) in its form document, after Spin polarized, and as rows the page writes its
    answers through; ``res["magnetic"]``: the rule as the spec gets it, and the page's "Continue with" choices."""
    from . import batch
    from . import setup as gui_setup
    doc = res.get("optionform")
    if not isinstance(doc, dict):
        return
    values = batch.magnetic_values(answers)
    fields = batch.magnetic_fields()
    for f in fields:
        if f["key"] in values:
            f["value"] = values[f["key"]]
    at = next((n + 1 for n, f in enumerate(doc.get("fields") or []) if f.get("key") == "spin"), None)
    if at is None:
        at = max((n + 1 for n, f in enumerate(doc.get("fields") or []) if f.get("section") == "method"),
                 default=len(doc.get("fields") or []))
    doc.setdefault("fields", [])[at:at] = fields
    doc.setdefault("values", {}).update({f["key"]: values.get(f["key"]) for f in fields})
    res.setdefault("post", {}).update({f["key"]: "answers" for f in fields})
    res.setdefault("form", []).extend(gui_setup._magnetic_row(f, values) for f in fields)
    res["magnetic"] = {"rule": magnetic_rule(answers), **magnetic_info()}


def units_to_code(st, inp: Inputs, draft: Dict[str, Any]) -> None:
    """Another code's step holds a number typed in its field's display unit as the form posts it (``{value,
    unit}``, schema_form.js): each such option is replaced, in ``draft``, by its value in the code's own unit, by GUI
    Setup's own conversion (``code_setup.resolve`` on the body ``code_form`` asks with), so the spec holds only what
    the CLI reads. A value that conversion refuses stays as posted: the CLI's check then gives its reason."""
    from . import code_setup
    steps = draft.get("steps")
    if not isinstance(steps, dict):
        return
    try:
        seq, _ = draft_sequence(draft)
    except BuildError:
        return                                   # spec_files refuses the draft with its reason
    for i, name in enumerate(seq):
        key = f"{name}_{i + 1}"
        s = steps.get(key)
        opts = s.get("options") if isinstance(s, dict) else None
        if not isinstance(opts, dict) or not any(code_setup._unit_posted(v) for v in opts.values()):
            continue
        code = step_code(draft, key)
        if code == DEFAULT_CODE_NAME:
            continue
        body = {"selection": {"code": code, "calc_type": base_type(name)}, "values": dict(opts)}
        if inp.kind == "cif":
            body["path"] = st.rel(inp.files[0])
        try:
            ans = code_setup.resolve(st, body)
        except Exception:  # boundary: an unknown code or selection; the CLI's check refuses the step with its reason
            continue
        for k, v in opts.items():
            if code_setup._unit_posted(v) and k in ans.canonical:
                opts[k] = ans.canonical[k]


def code_form(st, inp: Inputs, draft: Dict[str, Any], seq: List[str], i: int) -> Dict[str, Any]:
    """Another code's step: that code's form (``schema.to_form_json`` and ``code_setup.layout_json``, the JSON GUI
    Setup's code pane draws) for the step's options, on the first structure; after a step of another code, the
    values its edge carries (the method mirrors) are the defaults, origin ``parent-mapped`` (``spec.edge_verdicts``,
    the plan's own check), and the edge's verdict is beside the form."""
    from mace import codes
    from mace.codes import schema
    from . import code_setup
    key = f"{seq[i]}_{i + 1}"
    code = step_code(draft, key)
    s = (draft.get("steps") or {}).get(key) or {}
    body = {"selection": {"code": code, "calc_type": base_type(seq[i])}, "values": dict(s.get("options") or {})}
    if inp.kind == "cif":
        body["path"] = st.rel(inp.files[0])
    ans = code_setup.resolve(st, body)
    verdicts: Dict[str, Any] = {}
    mapped = None
    if i > 0:
        from mace.workflow import spec as S
        try:
            checked = S.validate_spec(json.loads(spec_files(inp, draft)["spec.json"]), inp.folder)
            edge = S.edge_verdicts(checked).get(key)
        except S.SpecError as e:
            edge, verdicts["error"] = None, str(e)
        if edge is not None:
            mapped = edge["verdict"] if edge["verdict"].status != "refused" else None
            verdicts = edge["verdict"].to_dict()
            verdicts.pop("structure", None)
    form = schema.to_form_json(ans.specs, ans.sel, values=ans.canonical, host="setup", ctx=ans.ctx, mapped=mapped)
    layout = code_setup.layout_json(codes.get(code), ans.sel, ans.specs,
                                    schema.validate(ans.specs, ans.canonical, ans.sel, ctx=ans.ctx)[0],
                                    schema.validate(ans.specs, {}, ans.sel, ctx=ans.ctx)[0])
    if layout is not None:
        form["layout"] = layout
    e = codes.entry(code)
    return {"mode": "code", "step": key, "calc_type": seq[i], "code": code, "code_label": e.display_name,
            "code_category": codes.category_label(e.category), "parent": parent_key(seq, i),
            "form": form, "verdict": verdicts or None, "note": ans.note or ""}


def soc_problems(res: Dict[str, Any], b: "Builder", i: int) -> None:
    """A SOC step's form: the CLI's refusal of an internal basis or of a functional the 2c-SCF does not take,
    said in the form's words (the row to change) instead of the settings-file keys the CLI names."""
    probs = [p for p in res.get("problems") or []
             if not (p.get("field") == "soc" and "internal basis-set library (BASISSET)" in str(p.get("message")))]
    why = b.soc_basis_problem(i)
    if why:
        probs.insert(0, {"severity": "error", "source": "Workflow", "field": "soc", "message": why.split(": ", 1)[1]})
    form = {f.get("id"): f for f in res.get("form") or []}
    value = str((form.get("functional") or {}).get("value") or "")
    name = re.sub(r"-D3$", "", value, flags=re.I)
    if name:
        # the functional this SOC step takes (soc_ecp.two_component_functional, opt2d12's own rule)
        d3 = _form_d3(form)
        _, _, E = _soc_tables()
        new, note = E.two_component_functional(f"{name}-D3" if d3 else name)
        if note:
            probs.append({"severity": "warning", "source": "Workflow", "field": "soc", "message": note})
            name = re.sub(r"-D3$", "", str(new), flags=re.I)
        if not soc_takes(name, d3):
            probs.insert(0, {"severity": "error", "source": "Workflow", "field": "soc",
                             "message": f"{name} has no two-component form in CRYSTAL23 (manual ch. 6): pick one of "
                                        f"{E.two_component_choices()} in Functional"})
    res["problems"] = probs


def maxcycle_hint(res: Dict[str, Any], calc: str) -> None:
    """A FREQ step's SCF max cycles row says what the deck gets when it is left inherited (the parent's value,
    at least the floor; d12_constants.tight_scf_maxcycle) and that a value set here is written as given."""
    from mace.workflow.spec import _d12_constants
    C = _d12_constants()
    if calc not in C.TIGHT_SCF_CALC_TYPES:
        return
    for f in res.get("form") or []:
        if f.get("id") == "maxcycle":
            f["hint"] = (f"inherited: the parent's value, at least {C.TIGHT_SCF_MIN_MAXCYCLE} for {calc}'s tighter "
                         f"TOLDEE; a value set here is written as given")
            try:
                n = int(str(f.get("value")))
            except (TypeError, ValueError):
                n = None
            if f.get("answered") and n is not None and n < C.TIGHT_SCF_MIN_MAXCYCLE:
                f["note"] = (f"{n} is below the {C.TIGHT_SCF_MIN_MAXCYCLE} {C.a_calc(calc)} deck otherwise gets: "
                             f"its tighter TOLDEE may need more cycles")


def spin_hint(res: Dict[str, Any], soc: bool) -> None:
    """A later step's Spin polarized row: inherited from the step before, and a change starts the step from a
    fresh SCF guess (CRYSTAL cannot restart across a spin change: d12_constants.SPIN_CHANGE_GUESS). A SOC
    step treats spin itself: the row stays its parent's."""
    for f in res.get("form") or []:
        if f.get("id") != "spin":
            continue
        if soc:
            res["editable"] = [e for e in res.get("editable") or [] if e != "spin"]
            f["hint"] = "a two-component (SOC) step treats spin itself; set it on the step it starts from"
            return
        f["hint"] = ("inherited from the step before; a change starts this step from a fresh SCF guess, since "
                     "CRYSTAL cannot restart from a wavefunction of the other spin treatment")
        parent = str(f.get("default")) == "Yes"
        now = str(f.get("value")) == "Yes"
        if f.get("answered") and now != parent:
            f["note"] = ("starts from a fresh guess: the parent's wavefunction has no spin" if now else
                         "starts from a fresh guess: the parent's wavefunction is spin-polarized")


def ppan_hint(res: Dict[str, Any], parent: bool, inherited: bool) -> None:
    """A later step's PPAN row: the structure's parent step's PPAN unless set here (the follow-up rule; the
    spec's scf_modifications PPAN). ``inherited``: the row was not answered and shows the parent's No."""
    for f in res.get("form") or []:
        if f.get("id") != "ppan":
            continue
        f["default"] = "Yes" if parent else "No"
        if inherited:
            f["answered"] = False
        f["changed"] = bool(f.get("answered")) and str(f.get("value")) != f["default"]
        f["hint"] = ("inherited from the step it is built from; No leaves the Mulliken population analysis out "
                     "of this step and of the steps built from it")


def _mesh_factors(text: Optional[str]) -> Optional[Tuple[int, ...]]:
    """The shrinking factors of a SHRINK record as Setup shows it ("8 16", "0 16 / 8 8 1") or of a mesh answer
    ("8 16", "8 8 4"): one-line IS ISP is IS along every direction."""
    if not text:
        return None
    nums = re.findall(r"\d+", str(text).split("/")[-1])
    if "/" not in str(text) and len(nums) == 2:
        nums = nums[:1] * 3
    return tuple(int(n) for n in nums) if len(nums) == 3 else None


def kmesh_hint(res: Dict[str, Any], pdeck: str) -> None:
    """A later step's k-point mesh row: the parent step's SHRINK record as inherited (``default_label``, the
    deck's own record; ``default`` and an unchanged row's value in the form an answer takes), "auto" offered
    beside it, and what the step's own deck gets when that is not what was typed (auto; a mesh whose
    symmetry-equivalent directions differ, raised to agree, d12_constants.symmetric_k_points). The SCF still
    restarts from the parent's density matrix: GUESSP is kept across a k-point change."""
    from . import setup as gui_setup
    for f in res.get("form") or []:
        if f.get("id") != KMESH:
            continue
        lines = pdeck.splitlines()
        dim = lines[1].strip().upper() if len(lines) > 1 else "CRYSTAL"
        shrink = gui_setup._shrink_of(pdeck)
        f["label"] = "k-point mesh"
        if not shrink or dim == "MOLECULE":
            res["editable"] = [e for e in res.get("editable") or [] if e != KMESH]
            f["hint"] = "a molecule has no k points"
            return
        short = shrink.split(" / ", 1)[1] if " / " in shrink else shrink
        f.update(default=short, default_label=f"SHRINK {shrink}", suggestions=["auto", short])
        if not f.get("answered"):
            f["value"] = short
        f["hint"] = ("inherited from the step before. IS ISP (8 16), per axis IS1 IS2 IS3 (8 8 4; a slab's third "
                     "factor is 1, a polymer's second and third), or auto: MACE's mesh from each structure's cell. "
                     "The SCF still restarts from the parent's density matrix (GUESSP)")
        written = gui_setup._shrink_of(res.get("deck") or "")
        if not f.get("answered") or not written:
            return
        typed = str(f.get("value") or "").strip()
        n = {"SLAB": 2, "POLYMER": 1}.get(dim, 3)
        want, got = _mesh_factors(typed), _mesh_factors(written)
        if typed.lower() == "auto":
            f["note"] = f"auto: SHRINK {written} for {res.get('material_id')}, from its cell; each structure gets its own"
        elif want and got and want[:n] != got[:n]:
            f["note"] = (f"written as SHRINK {written}: directions the symmetry makes equivalent need the same "
                         f"factor (CRYSTAL stops on SHRINK BREAKS SYMMETRY)")


def tau_form(inp: Inputs, draft: Dict[str, Any], seq: List[str], i: int, pkey: str, pdeck: str) -> Dict[str, Any]:
    """A TAU step's settings: its options (the defaults filled in) and how many
    strained single points each structure gets, from the parent deck's symmetry."""
    from mace.workflow import tau_step as T
    key = f"{seq[i]}_{i + 1}"
    raw = ((draft.get("steps") or {}).get(key) or {}).get("tau") or {}
    try:
        opts = T.check_options(raw, key)
    except T.TauOptionError as e:
        raise BuildError(str(e))
    out = {"mode": "tau", "step": key, "calc_type": seq[i], "parent": pkey, "material_id": inp.materials[0],
           "options": opts, "defaults": T.check_options({}), "form": [], "soc_group": None,
           "masses": [s for s in seq if base_type(s) in ("BAND", "DOSS")],
           "transport": next((f"{s}_{j + 1}" for j, s in enumerate(seq)
                              if base_type(s) == "TRANSPORT" and T.tau_before(seq, s) == seq[i]), None)}
    try:
        dim, axes, why = T.symmetry_axes(pdeck)
        if opts["axes"] != "auto":
            axes, why = list(opts["axes"]), "the axes chosen here"
        out.update(dimensionality=dim, axes=axes, axes_reason=why, n_runs=T.member_count(axes, opts["strains"]))
    except ValueError as e:
        out["refusal"] = f"No strained decks for {inp.materials[0]}: {e}. TRANSPORT then runs with " \
                         f"{opts['fallback_fs']:g} fs."
    return out


def check_module_settings(draft: Dict[str, Any], seq: List[str], i: int) -> None:
    """An ELASTIC/EOS/QHA/CPHF step's module block, checked as the CLI checks
    a spec's elastic_settings (before its form is run)."""
    key = f"{seq[i]}_{i + 1}"
    raw = ((draft.get("steps") or {}).get(key) or {}).get("module")
    if not raw:
        return
    if base_type(seq[i]) not in MODULE_STEP_TYPES:
        raise BuildError(f"{key}: these are an ELASTIC, EOS, QHA or CPHF step's settings")
    from mace.workflow.spec import module_settings_problem
    why = module_settings_problem(seq[i], raw)
    if why:
        raise BuildError(f"{key}: {why}")


def module_form(inp: Inputs, draft: Dict[str, Any], seq: List[str], i: int, pkey: str, pdeck: str, work: Path,
                ctx, cache_get, cache_put) -> Dict[str, Any]:
    """An ELASTIC, EOS, QHA or CPHF step's settings: its module block (the
    draft's ``module``: mace opt2d12's --elastic-settings, Calculation
    Setup's module fields), the modules it can be (mace/gui/mechanics_routes.py)
    and the deck mace opt2d12 writes with it from a stand-in of the parent
    (or the CLI's reason for writing none)."""
    from mace.workflow.spec import _elastic
    from . import mechanics_routes
    E = _elastic()
    key = f"{seq[i]}_{i + 1}"
    calc = base_type(seq[i])
    check_module_settings(draft, seq, i)
    raw = ((draft.get("steps") or {}).get(key) or {}).get("module") or {}
    meta = mechanics_routes.modes()
    own = calc in E.OWN_TYPES
    modes = [m for m in meta["modes"] if (m["mode"] == calc if own else m["mode"] in E.ELASTIC_MODES)]
    norm = E.normalize(raw, calc)
    out = {"mode": "module", "step": key, "calc_type": seq[i], "parent": pkey, "material_id": inp.materials[0],
           "settings": raw, "module": norm["mode"], "describe": E.describe(norm), "modes": modes,
           "defaults": meta["defaults"], "toldee": E.QHA_TOLDEE if calc == "QHA" else E.MODULE_TOLDEE,
           "form": [], "soc_group": None}
    # the module's settings as Calculation Setup's form draws them (PX-F2): setup.module_form, without what is not a
    # workflow step's setting (RESTART continues one run from its own info file; the step's folder is the workflow's)
    from . import setup as gui_setup
    doc = gui_setup.module_form(calc, meta)
    doc["host"] = WORKFLOW_HOST
    doc["fields"] = [f for f in doc.get("fields") or [] if f.get("key") not in ("restart", "output_dir")]
    out["optionform"] = doc
    mark_module(out, spec_step.seed_of((draft.get("steps") or {}).get(key) or {}) or {}, raw)
    ck = ("wf-module", hashlib.sha256(pdeck.encode()).hexdigest(), calc, json.dumps(raw, sort_keys=True),
          clirun.cli_hash())
    hit = cache_get(ck)
    if hit is None:
        out_path = stand_in(work / f"mstandin_{i}", inp.materials[0], pdeck)
        dest = out_path.parent / "deck"
        dest.mkdir(exist_ok=True)
        # as the engine writes the step's deck: the step's config file (its type and module
        # block), so the stand-in parent is not checked as the run a deck asked for directly is
        step_cfg = out_path.parent / "module_step.json"
        step_cfg.write_text(json.dumps({"calculation_type": calc, **({"elastic_settings": raw} if raw else {})}))
        argv = clirun.mace_argv("--no-banner", "opt2d12", "--out-file", str(out_path), "--config-file",
                                str(step_cfg), "--non-interactive", "--output-dir", str(dest))
        r = clirun.run(argv, out_path.parent, ctx, timeout=180)
        decks = sorted(dest.glob("*.d12"))
        refusal = None
        if r.returncode != 0 or not decks:
            m = NOT_WRITING_MODULE.search(r.log)
            refusal = m.group(1).strip() if m else refusal_line({"refused": r.log})
        hit = {"deck": decks[0].read_text(errors="replace") if decks and r.returncode == 0 else None,
               "refusal": refusal}
        cache_put(ck, hit, len(json.dumps(hit)))
    out.update(deck=hit["deck"], standin=True)
    if hit["refusal"]:
        out["refusal"] = f"No {calc} deck for {inp.materials[0]}: {hit['refusal']}"
    return out


def _d3_calc_types(text: str) -> set:
    """The calculation types an opt2d3 settings file names (its envelope, its configuration)."""
    try:
        data = json.loads(text)
    except ValueError:
        return set()
    if not isinstance(data, dict):
        return set()
    conf = data.get("configuration") if isinstance(data.get("configuration"), dict) else {}
    return {t for t in (data.get("calculation_type"), conf.get("calculation_type")) if isinstance(t, str)}


STAND_IN_FERMI_NOTE = ("The chemical potentials and the transport distribution range in this deck are placed around a "
                       "stand-in Fermi level ({:.2f} eV): the real step places them around its parent's E_F (the SCF's, "
                       "else a BAND or DOSS run of it), and refuses the deck without one.")


def stand_in(d: Path, material: str, deck_text: str) -> Path:
    """A stand-in parent: the deck, an output DummyFileCreator makes from it
    and an empty-ish wavefunction (as a finished job leaves them)."""
    from mace.workflow.dummy_file_creator import DummyFileCreator
    d.mkdir(parents=True, exist_ok=True)
    deck = d / f"{material}.d12"
    deck.write_text(deck_text)
    out = d / f"{material}.out"
    c = DummyFileCreator()
    c.create_dummy_out(out, c.extract_d12_settings(deck))
    # a stand-in Fermi level: a TRANSPORT step's E_F-relative ranges (and a DOSS window) need one to be
    # written at all; the real step places them around its parent's (STAND_IN_FERMI_NOTE)
    from mace.workflow.dummy_file_creator import append_stand_in_fermi
    append_stand_in_fermi(out)
    c.create_dummy_f9(d / f"{material}.f9")
    return out


# ------------------------------------------------------------------ fingerprint
def active_rows(folder: Path, inp: Inputs) -> List[Dict[str, Any]]:
    """Unfinished steps (submitted, queued, running, held; pending with a
    job id) of these structures in this folder's databases."""
    import sqlite3
    mats = set(inp.materials)
    decks = {str(f) for f in inp.files} | {str(f.resolve()) for f in inp.files}
    out = []
    for db in sub.context_dbs([folder]):
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
        except sqlite3.Error:
            continue
        try:
            rows = con.execute("SELECT calc_id, material_id, calc_type, status, slurm_job_id, input_file "
                               f"FROM calculations WHERE lower(status) IN ({', '.join('?' * len(sub.QUEUED_STATES))})",
                               sub.QUEUED_STATES).fetchall()
        except sqlite3.Error:
            rows = []
        finally:
            con.close()
        for calc_id, mid, ctype, status, job, inpf in rows:
            if not job and str(status or "").lower() == "pending":
                continue
            if mid in mats or (inpf and inpf in decks):
                out.append({"calc_id": calc_id, "material_id": mid, "calc_type": ctype, "status": status,
                            "job_id": job, "db": str(db)})
    return out


def fingerprint(root_gen: Any, inp: Inputs, files: Dict[str, str], env: Dict[str, str]) -> Dict[str, Any]:
    stamps = [sub._stamp(f) for f in inp.files]
    if inp.kind == "d12":
        for f in inp.files:
            # a finished output is not run again (its job script is never read: the decks run in step folders)
            out = f.with_suffix(".out")
            stamps.append([str(out), sub.out_bucket(out)] if out.exists() else [str(out), "absent"])
    blocked = sorted(json.dumps(r, sort_keys=True) for r in active_rows(inp.folder, inp))
    return {"root_gen": root_gen, "spec": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sorted(files.items())},
            "inputs": stamps, "blocked": blocked, "site": sub.site_inputs(env), "module": sub.site_resolution(env)}


# ------------------------------------------------------------------ preview
@dataclass
class WfPreview:
    id: str
    created: float
    folder: Path
    inputs: Inputs
    spec_rel: str                       # the spec's folder, relative to the workflow folder
    files: Dict[str, str]
    fp: Dict[str, Any]
    result: Dict[str, Any]
    launch_shape: List[str] = field(default_factory=list)
    scripts: Dict[str, str] = field(default_factory=dict)   # root-relative path -> normalized text
    needs: Dict[str, bool] = field(default_factory=dict)
    used: bool = False


CKSUM_RE = re.compile(r"(# MACE-generated; cksum of the lines above: )\d+ \d+")


def normalize_script(text: str, mirror: Optional[Path] = None, root: Optional[Path] = None) -> str:
    """A job script with this run's ids, times and paths normalized (submit.normalize),
    and the trailing checksum of the lines above (which hold the workflow id) too."""
    return sub.normalize(CKSUM_RE.sub(r"\1<CKSUM>", text), mirror, root)


def _unmirror(text: str, mirror: Path, root: Path) -> str:
    return str(text).replace(str(mirror), str(root))


def _shape(argv: List[str]) -> List[str]:
    """A launch command with its plan's id and paths normalized."""
    return [sub.normalize(a) for a in argv]


def _display(argv: List[str], folder: Path) -> str:
    """The command as a user types it in ``folder``."""
    parts = []
    for a in argv:
        try:
            p = Path(a)
            if p.is_absolute():
                a = os.path.relpath(a, folder)
        except (ValueError, OSError):
            pass
        parts.append(shlex.quote(a))
    return " ".join(parts)


def preview(st, root: Path, root_gen: Any, inp: Inputs, draft: Dict[str, Any], work: Path, ctx=None,
            network: bool = False, cache_get=None, cache_put=None,
            ui_draft: Optional[str] = None) -> Tuple[WfPreview, Dict[str, Any]]:
    env = cli_env()
    folder = inp.folder
    folder_rel = sub._rel(root, folder)
    spec_name = spec_folder_name(draft)
    spec_rel = f"{SPEC_DIR}/{spec_name}"
    builder = Builder(st, inp, draft, work / "forms", ctx, cache_get or (lambda k: None),
                      cache_put or (lambda k, v, n: None))
    ov = builder.step1_overrides()
    files = spec_files(inp, draft, folder / spec_rel, ov, builder.later_overrides())
    if ui_draft:                      # the builder's own draft, for Clone (the CLI never reads it)
        files[UI_DRAFT_NAME] = ui_draft
    fp = fingerprint(root_gen, inp, files, env)
    if "error" in fp["module"]:
        raise BuildError(fp["module"]["error"])
    warnings: List[str] = []
    if network:
        warnings.append("Submitting is turned off while MACE GUI is open to the network")
    linked = trust.linked_folders(folder, ask=None, env=env)       # before the lock and the draft are written there
    if linked:
        raise BuildError(linked)
    blocked_rows = active_rows(folder, inp)
    blocked = sorted({r["material_id"] for r in blocked_rows})
    # the staged copy: the structures, the folder's workflow state and databases
    mirror = work / "mirror"
    mirror.mkdir(parents=True, exist_ok=True)
    sel = sub.Selection(folder, ["."], list(inp.files), True)
    staged = sub.stage(sel, root, mirror)
    # a deck whose own output finished is not run again: the CLI reads that output, so the copy has it
    finished: List[Dict[str, str]] = []
    if inp.kind == "d12":
        from mace.workflow.manual_progress import finished_output
        for f in inp.files:
            out = finished_output(f, sub.deck_calc_type(f))
            if out is not None:
                finished.append({"deck": f.name, "out_rel": sub._rel(root, out)})
                (mirror / sub._rel(root, out)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(out, mirror / sub._rel(root, out))
                staged += out.stat().st_size
    (mirror / MIRROR_MARKER).write_text("a MACE GUI workflow preview copy\n")
    mfolder = mirror / folder_rel if folder_rel else mirror
    # (this preview's list first: the draft's files would look like a workflow that came with the folder)
    trust_env = trust.preview_list(root, mirror, work / "trust.json")
    trust.planned(mfolder, env=dict(env, **trust_env))
    write_files(mfolder / spec_rel, files)
    shim_dir, log_file = work / "shim", work / "shim.log"
    real = {t: sub.which(t, env) for t in shim.TOOLS}
    shim.install(shim_dir, real, log_file)
    if not real.get("sbatch"):
        warnings.append("No SLURM here: the preview uses default cluster limits")
    penv = dict(env)
    penv["PATH"] = f"{shim_dir}{os.pathsep}{env.get('PATH', '')}"
    # the preview never queues a job for real, as Submit's (the same variables: sub.preview_env)
    penv.update(sub.preview_env(env, work, penv["PATH"], log_file), **trust_env)
    penv = clirun.folder_env(root, penv, copy=mirror)
    before = sub.listing(mirror)
    logs: List[str] = []
    code = 0
    # 1. the plan
    write_argv = ["workflow", "--spec", f"{spec_rel}/spec.json", "--write-plan", "--json"]
    r = clirun.run(clirun.mace_argv("--no-banner", *write_argv), mfolder, ctx, timeout=sub.PREVIEW_TIMEOUT_S, env=penv)
    logs.append(r.log)
    w = parse_json(r.stdout)
    commands = [f"{'cd ' + shlex.quote(folder_rel) + ' && ' if folder_rel else ''}mace "
                + " ".join(shlex.quote(a) for a in write_argv[:-1])]
    seq, _ = draft_sequence(draft)
    n = len(dict.fromkeys(inp.materials))          # two decks of one material are one structure
    title = (f"{str(draft.get('label') or '').strip() or 'workflow'}: {' → '.join(seq)} for "
             f"{n} structure{'' if n == 1 else 's'}")
    result: Dict[str, Any] = {"folder_rel": folder_rel, "inputs": inputs_view(st, inp), "warnings": warnings,
                              "title": title, "sequence": seq,
                              "blocked": blocked, "blocked_rows": blocked_rows, "commands": commands,
                              "spec": {"rel": f"{folder_rel + '/' if folder_rel else ''}{spec_rel}/spec.json",
                                       "text": files["spec.json"],
                                       "settings": {k: v for k, v in files.items() if k not in ("spec.json", UI_DRAFT_NAME)}},
                              "staged_bytes": staged, "first_step": [], "projected": [], "workflow_scripts": [],
                              "writes": [], "intercepted": [], "plan": None, "launch": None}
    launch: List[str] = []
    wid = None
    if r.returncode != 0 or not isinstance(w, dict) or not w.get("ok"):
        code = r.returncode or 1
        why = (w or {}).get("error") if isinstance(w, dict) else None
        result["refused"] = why or (r.stderr or r.stdout).strip()[-800:]
    else:
        wid = w["workflow_id"]
        launch = list(w["launch"])
        plan_file = Path(w["plan_file"])
        result["plan"] = {"rel": sub._rel(root, Path(_unmirror(plan_file, mirror, root))),
                          "text": _unmirror(plan_file.read_text(), mirror, root)}
        plan_data = parse_json(plan_file.read_text())
        if isinstance(plan_data, dict) and plan_data.get("magnetic"):
            # the job count the spec check prints for several orderings (mace.magnetic.workflow.count)
            from mace.magnetic import workflow as mag_wf
            result["magnetic_jobs"] = mag_wf.count(plan_data)
        result["launch"] = [_unmirror(a, mirror, root) for a in launch]
        commands.append(_display([_unmirror(a, mirror, root) for a in launch], folder))
        # 2. the launch: the first step "submitted" through the recording shim
        r2 = clirun.run(clirun.mace_argv(*launch[1:]), mfolder, ctx, timeout=sub.PREVIEW_TIMEOUT_S, env=penv)
        logs.append(r2.log)
        code = r2.returncode
        if code != 0:
            why = next((ln.strip() for ln in (r2.log or "").splitlines() if re.search(r"\bError:", ln)), "")
            result["refused"] = re.sub(r"^\W*(\[?ERROR\]?\W*)?(Error:\s*)?", "", why) or None
    after = sub.listing(mirror)
    calls = [json.loads(l) for l in log_file.read_text().splitlines() if l.strip()] if log_file.exists() else []
    if any(c.get("no_slurm") for c in calls) and "No SLURM here: the preview uses default cluster limits" not in warnings:
        warnings.append("No SLURM here: the preview uses default cluster limits")
    writes = sorted(k for k in after if k not in before or after[k][2] != before[k][2])
    result["writes"] = [w_ for w_ in writes if not w_.endswith(MIRROR_MARKER)]
    scripts: Dict[str, str] = {}
    for c in calls:
        c["argv"] = [_unmirror(a, mirror, root) for a in c["argv"]]
        c["cwd"] = _unmirror(c.get("cwd", ""), mirror, root)
    sbatches = [c for c in calls if c["tool"] in sub.SUBMIT_TOOLS and c.get("intercepted")]
    from mace.submission.job_array import read_manifest
    for c in sbatches:
        text = c.get("script_text") or ""
        spath = Path(c.get("script") or "")
        if not spath.is_absolute():
            spath = Path(_unmirror(c.get("cwd") or "", root, mirror)) / spath
        try:
            srel = spath.relative_to(mirror).as_posix()
        except ValueError:
            srel = spath.name
        res = sub._resources(text)
        members = []
        if res.get("array"):
            for m in (spath.parent.glob("*manifest*") if spath.parent.exists() else []):
                try:
                    members = read_manifest(m)
                    break
                except OSError:
                    pass
        targets = [(Path(m["script"]), m["job"]) for m in members] if members else [(spath, spath.stem)]
        for sp, job in targets:
            try:
                stext = sp.read_text() if sp != spath else text
            except OSError:
                stext = text
            deck = sp.with_suffix(".d12")
            try:
                rel = sp.relative_to(mirror).as_posix()
            except ValueError:
                rel = sp.name
            scripts[rel] = normalize_script(stext, mirror, root)
            result["first_step"].append({
                "material_id": job, "script_rel": rel,
                "calc_type": sub.deck_calc_type(deck) if deck.exists() else None, "script_text": _unmirror(stext, mirror, root),
                "deck_rel": sub._rel(mirror, deck) if deck.exists() else None, "deck_name": deck.name,
                "deck_text": deck.read_text(errors="replace") if deck.exists() else None,
                "resources": sub._resources(stext), "array": bool(res.get("array")), "wrapper": srel})
    result["first_step"].sort(key=lambda x: x["material_id"])
    result["intercepted"] = [c["argv"] for c in calls if c.get("intercepted")]
    for rel in result["writes"]:
        if "/workflow_scripts/" in f"/{rel}" and rel.endswith(".sh"):
            text = (mirror / rel).read_text(errors="replace")
            scripts[rel] = normalize_script(text, mirror, root)
            result["workflow_scripts"].append({"rel": rel, "text": _unmirror(text, mirror, root)})
    # 3. the later steps of one structure, as the engine writes them from stand-in parents
    if code == 0 and wid and len(seq) > 1:
        pr = clirun.run(module_argv("mace.workflow.projection", "--folder", str(mfolder), "--workflow-id", wid,
                                    "--json"), mfolder, ctx, timeout=sub.PREVIEW_TIMEOUT_S,
                        env=dict(penv, PYTHONPATH=str(clirun.REPO)))
        pj = parse_json(pr.stdout)
        if isinstance(pj, dict) and pj.get("ok"):
            for s in pj.get("steps") or []:
                deck = Path(s["input_file"])
                sh = Path(s["script"]) if s.get("script") else None
                result["projected"].append({
                    "step": s["step"], "calc_type": s["calc_type"], "material_id": s["material_id"],
                    "parent": s["parent"], "projected": True, "deck_name": deck.name,
                    "deck_text": deck.read_text(errors="replace") if deck.is_file() else None,
                    "script_text": _unmirror(sh.read_text(), mirror, root) if sh and sh.is_file() else None,
                    "resources": sub._resources(sh.read_text()) if sh and sh.is_file() else {}})
            result["not_projected"] = pj.get("not_projected") or []
            if not result["projected"] and not trust.own_workflow_folder(folder, env):
                warnings.append("The later steps are not previewed, and MACE does not start them by itself: this folder "
                                "holds files of a workflow you did not start. To allow both: "
                                + trust.shown(trust.command(folder / "materials.db")))
            if any(base_type(str(x.get("calc_type"))) == "BAND" for x in result["projected"]):
                result["projected_notes"] = ["The BAND k-path shown is the static table path of the deck's space group: "
                                             "the real step computes SeeK-path's path from the finished output."]
            if any(base_type(str(x.get("calc_type"))) == "TAU" for x in result["projected"]):
                result.setdefault("projected_notes", []).append(
                    "The TAU step's strained decks are written from a stand-in SP. Stand-in outputs give no relaxation "
                    "time, so the TRANSPORT deck shown has CRYSTAL's 10 fs: the real step runs with τ from the finished "
                    "strained runs (or 10 fs, with the reason, when τ cannot be computed).")
            # a step the engine's deck writer refused (a SOC deck it cannot write): its reason, in its words
            for why in dict.fromkeys(m.group(1).strip() for m in NOT_WRITING.finditer(pr.stderr or "")):
                warnings.append(f"Projection: a later step's deck was not written: {why}")
            for why in dict.fromkeys(m.group(1).strip() for m in NOT_WRITING_MODULE.finditer(pr.stderr or "")):
                warnings.append(f"Projection: a later step's deck was not written: {why}")
            if pj.get("problems"):
                warnings.extend(f"Projection: {p}" for p in pj["problems"])
        else:
            warnings.append("The later steps could not be previewed: " + projection_failure(pj, pr.stderr))
    log = "\n".join(logs).replace(str(mirror) + os.sep, "").replace(str(mirror), ".")
    result["cli_log"] = log[-8000:]
    result["code"] = code
    result["workflow_id_preview"] = wid
    for wline in sub._cli_warnings(log):
        # Python's own notices about the CLI's code (a DeprecationWarning on stderr) are not the user's business
        if re.search(r"(Deprecation|Future|Pending\w*|Syntax|Resource)Warning", wline):
            continue
        if wline not in warnings:
            warnings.append(wline)
    result["n_jobs"] = len(result["first_step"])
    # decks start in the workflow's own step folders (workflow_outputs/<id>/step_NNN_<TYPE>/<material>/), so
    # nothing of the folder is overwritten; a deck whose own output finished is not run again
    result["finished"] = finished
    p = WfPreview(id="", created=time.time(), folder=folder, inputs=inp, spec_rel=spec_rel, files=files, fp=fp,
                  result=result, launch_shape=_shape(result["launch"] or []), scripts=scripts, needs={})
    return p, result


def finalize(store: sub.Store, p: WfPreview) -> Dict[str, Any]:
    p.id = "wf-" + store.sign(p.fp)
    store.put(p)
    p.result["preview_id"] = p.id
    p.result["needs"] = dict(p.needs)
    return p.result


# ------------------------------------------------------------------ run
def check_run(store: sub.Store, pid: str, root: Path, root_gen: Any, ticks: Dict[str, bool]) -> WfPreview:
    p = store.take(pid)
    if p.fp.get("root_gen") != root_gen:
        raise sub.SubmitConflict("The folder changed; reload")
    env = cli_env()
    now = fingerprint(root_gen, p.inputs, p.files, env)
    if now["blocked"]:
        mats = sorted({json.loads(b)["material_id"] for b in now["blocked"]})
        raise sub.SubmitConflict(f"{', '.join(mats)} already have unfinished steps in a workflow in this folder; "
                                 f"wait for them or cancel that workflow first")
    if now["inputs"] != p.fp["inputs"] or now["spec"] != p.fp["spec"]:
        raise sub.SubmitConflict("The structures changed since the preview; preview again")
    if now["site"] != p.fp["site"]:
        raise sub.SubmitConflict("Site settings changed since the preview; preview again")
    if now["module"] != p.fp["module"]:
        raise sub.SubmitConflict("The CRYSTAL module MACE would load changed since the preview; preview again")
    if now["blocked"] != p.fp["blocked"]:
        raise sub.SubmitConflict("The queue changed since the preview; preview again")
    if p.result.get("code"):
        raise sub.SubmitConflict("The preview failed; nothing can be submitted (see its log)")
    return p


def launched_job_ids(folder: Path, workflow_id: str) -> List[str]:
    """The SLURM job ids the launch recorded in the workflow's database."""
    from mace.workflow import status
    try:
        db = status.database_of(folder, workflow_id, status.load_plan(folder, workflow_id))
        rows = status.read_rows(db, workflow_id) if db is not None else []
    except Exception:
        return []
    out: List[str] = []
    for r in rows:
        j = str(r.get("slurm_job_id") or "").strip()
        if j and j not in out:
            out.append(j)
    return out


class LaunchLock:
    """One GUI launch at a time in a folder: ``workflow_configs/.gui_launch.lock``
    made with O_EXCL. It records the launching process and host: a lock of
    this host whose process is gone is a crashed launch's, and one of a
    running process holds however long the launch takes; a lock of another
    host (or an older one without the host) is a crashed launch's after half
    an hour."""

    def __init__(self, folder: Path):
        self.path = folder / "workflow_configs" / LOCK_NAME
        self.fd = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            try:
                self.fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                os.write(self.fd, f"{os.getpid()} {time.time():.0f} {socket.gethostname()}\n".encode())
                return self
            except FileExistsError:
                old = self._stale()
                if attempt == 0 and old:
                    try:
                        self.path.unlink()
                    except OSError:
                        pass
                    continue
                raise sub.SubmitConflict("Another workflow is being launched from this folder; wait for it to finish")
        raise sub.SubmitConflict("Another workflow is being launched from this folder; wait for it to finish")

    def _stale(self) -> bool:
        try:
            parts = self.path.read_text().split()
            age = time.time() - self.path.stat().st_mtime
        except OSError:
            return True
        if len(parts) >= 3 and parts[2] == socket.gethostname():
            try:
                pid = int(parts[0])
            except ValueError:
                return age > LOCK_STALE_S
            if pid <= 0:
                return True
            from .registry import pid_alive      # os.kill(pid, 0) would end the process on Windows
            return not pid_alive(pid)            # another user's live process counts as alive
        return age > LOCK_STALE_S

    def __exit__(self, *a):
        try:
            if self.fd is not None:
                os.close(self.fd)
            self.path.unlink()
        except OSError:
            pass
        return False


def run(session: sub.Store, p: WfPreview, root: Path, ctx=None, on_output=None) -> Dict[str, Any]:
    """The real run of a checked preview: the spec written where the preview
    wrote it, then the same two commands, in the folder, with the
    environment ``mace gui`` was started with (no time limit, no cancel).
    ``session`` is Submit's store: this session's job ids, and the count of
    launches a server shutdown waits for."""
    env = clirun.folder_env(root, cli_env())
    t0 = time.time()
    folder = p.folder
    session.running += 1
    try:
        linked = trust.linked_folders(folder, ask=None, env=env)
        if linked:
            raise BuildError(linked)
        trust.planned(folder, env=env)          # before the lock and the draft: files in workflow_configs/
        with LaunchLock(folder):
            write_files(folder / p.spec_rel, p.files, exclusive=True)
            write_argv = ["workflow", "--spec", f"{p.spec_rel}/spec.json", "--write-plan", "--json"]
            r = clirun.run(clirun.mace_argv("--no-banner", *write_argv), folder, ctx, timeout=None, env=env,
                           nice=False, cancelable=False, on_output=on_output)
            logs = [r.log]
            w = parse_json(r.stdout)
            if r.returncode != 0 or not isinstance(w, dict) or not w.get("ok"):
                why = (w or {}).get("error") if isinstance(w, dict) else (r.stderr or r.stdout).strip()[-800:]
                return {"code": r.returncode or 1, "log": "\n".join(logs)[-8000:], "error": why, "job_ids": [],
                        "script_drift": []}
            launch = list(w["launch"])
            drift = []
            if _shape(launch) != p.launch_shape:
                drift.append({"command": " ".join(launch), "diff": "the launch command differs from the preview's: "
                              + " ".join(p.launch_shape)})
            r2 = clirun.run(clirun.mace_argv(*launch[1:]), folder, ctx, timeout=None, env=env, nice=False,
                            cancelable=False, on_output=on_output)
            logs.append(r2.log)
        log = "\n".join(logs)
        ids = launched_job_ids(folder, w["workflow_id"]) or sub.job_ids_of(log, [folder], t0)
        for j in ids:
            session.session_jobs[j] = {"t": time.time(), "workdir": str(folder)}
        import difflib
        prev_wid = p.result.get("workflow_id_preview") or ""
        for prel, text in p.scripts.items():
            rel = prel.replace(prev_wid, w["workflow_id"]) if prev_wid else prel
            try:
                now = normalize_script((root / rel).read_text())
            except OSError:
                drift.append({"script": rel, "diff": "the preview wrote this job script; the run did not"})
                continue
            if now != text:
                diff = "".join(difflib.unified_diff(text.splitlines(True), now.splitlines(True),
                                                    "preview/" + rel, rel, n=1))
                drift.append({"script": rel, "diff": diff[-4000:]})
        return {"code": r2.returncode, "workflow_id": w["workflow_id"],
                "plan_rel": sub._rel(root, Path(w["plan_file"])), "folder_rel": sub._rel(root, folder),
                "job_ids": ids, "script_drift": drift, "log": log.replace(str(root) + os.sep, "")[-8000:],
                "commands": p.result.get("commands")}
    finally:
        session.running -= 1
