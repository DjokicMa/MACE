#!/usr/bin/env python3
"""
CRYSTAL Workflow Planner
========================
Comprehensive workflow planning system that handles the complete calculation pipeline
from input preparation (CIFs or D12s) through all desired calculation steps.

Features:
- Flexible input handling (CIFs or D12s)
- Complete workflow pre-planning
- Integration with NewCifToD12.py and CRYSTALOptToD12.py
- JSON configuration management
- Custom workflow sequences (e.g., Opt1 → Opt2 → SP → Band/DOS)
- Resource planning and optimization

Author: Enhanced workflow planning system
"""

import copy
import os
import sys
import json
import argparse
import subprocess
import shutil
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Any
from datetime import datetime
import yaml

# Guarded UI facade import with a stdlib fallback shim so ``ui`` is always usable.
try:
    from mace.utils import ui
except Exception:
    import sys as _sys, re as _re
    class _UIShim:
        # Mirror ui.py _MARKUP_TOKEN: also strip the bare [/] close tag (the old
        # r"\[/?[a-z#]..." required a char after /, so [/] leaked through).
        _TAG = _re.compile(r"\[/[^\[\]]*\]|\[[a-z#][^\[\]]*\]")
        def _p(self, m): return self._TAG.sub("", str(m))
        def ok(self, m): print(self._p(m))
        def info(self, m): print(self._p(m))
        def print(self, m): print(self._p(m))
        def warn(self, m): print(self._p(m), file=_sys.stderr)
        def err(self, m): print(self._p(m), file=_sys.stderr)
        def rule(self, t=""): print(self._p(t))
        def table(self, cols, rows, title=None):
            if title: print(self._p(title))
            for r in rows: print("  ".join(str(c) for c in r))
        def progress(self, it, **k): return it
        def badge(self, s): return str(s).upper()
    ui = _UIShim()

from mace.workflow.plan_functionals import normalize_plan_functionals
from mace.workflow.context import new_workflow_id
from mace.workflow.common.constants import (opt2d3_default_band_config, opt2d3_default_coop_config, opt2d3_default_xfac_config,
                                          opt2d3_default_spolbp_config,
                                          opt2d3_default_doss_config, opt2d3_default_transport_config)
from mace.workflow.common.constants import PROPERTIES_MEMORY, PROPERTIES_NTASKS
from mace.workflow.common.constants import MODULE_STEP_TYPES
from mace.utils.piped_answers import read_answer, stop_if_answers_refused, stop_if_out_of_step, stop_if_step_stopped
# The SLURM script and resource questions live in planner_resources.py (P4-F, 1.1.7); the old names stay importable here.
from mace.workflow.planner_resources import (PlannerResourcesMixin, _account_label, _fallback_account,
                                             _folder_walltime, _site_account, _site_overlay,
                                             _site_plan_resources, yes_no_prompt)


class _BlankLinesFirst:
    """ui, with the newlines a message starts with printed before its mark: a blank line before a block, and no
    mark alone on a line."""

    def __init__(self, base):
        self._base = base

    def __getattr__(self, name):
        say = getattr(self._base, name)
        if name not in ("info", "ok", "warn", "err"):
            return say

        def first_blank_lines(text="", *args, **kwargs):
            if isinstance(text, str) and text.startswith("\n"):
                rest = text.lstrip("\n")
                print("\n" * (len(text) - len(rest) - 1), file=sys.stderr if name in ("warn", "err") else sys.stdout)
                if not rest:
                    return None
                text = rest
            return say(text, *args, **kwargs)
        return first_blank_lines


ui = _BlankLinesFirst(ui)

# The job-script generators (submitcrystal23.sh, submit_prop.sh): one copy, in
# mace/submission. (mace/workflow had symbolic links to them, which a Windows
# zip or a git checkout without symlinks turns into text stubs.)
TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "submission"

# Import MACE components
try:
    from mace.database.materials import create_material_id_from_file
    from mace.queue.manager import EnhancedCrystalQueueManager
    from mace.workflow.engine import WorkflowEngine
    from mace.utils.node_exclusion import (
        NodeExclusionManager, PLANNER_MENU, menu_choice, menu_default_answer, site_menu,
    )
except ImportError:
    try:
        from .engine import WorkflowEngine
    except ImportError:
        WorkflowEngine = None
    NodeExclusionManager = None

try:



    # Import from the new modular structure
    from mace.codes.crystal.d12.d12_constants import FREQ_TEMPLATES, ATOMIC_NUMBER_TO_SYMBOL, SPACEGROUP_SYMBOLS, D3_FUNCTIONALS
    # The convergence presets (opt2d12's levels): every planner default below
    # comes from this one table.
    from mace.codes.crystal.d12.d12_constants import (OPT_CONVERGENCE_PRESETS, SCF_TOLERANCE_PRESETS, FREQ_SCF_LEVEL,
                               opt_convergence, scf_tolerances,
                               describe_opt_preset, describe_scf_preset,
                               default_grid_for, describe_opt_type)
    # Import succeeded, we should have access to these constants
    D12_CONSTANTS_AVAILABLE = True
    # The planner's convergence menus: 0 keeps the previous step's values (never
    # a table key here), 1-3 are opt2d12's levels and 4 is Loose, opt2d12's
    # level 0. Planner answer -> d12_constants preset key.
    PLANNER_LEVELS = {"1": "1", "2": "2", "3": "3", "4": "0"}
    
    # Now try to import DummyFileCreator using relative import
    try:
        from .dummy_file_creator import DummyFileCreator
    except ImportError:
        try:
            from mace.workflow.dummy_file_creator import DummyFileCreator
        except ImportError:
            DummyFileCreator = None
except ImportError as e:
    ui.warn(f"Warning: Could not import d12_constants: {e}")
    D12_CONSTANTS_AVAILABLE = False
    # Provide minimal fallbacks
    FREQ_TEMPLATES = {}
    D3_FUNCTIONALS = []
    ATOMIC_NUMBER_TO_SYMBOL = {
        1: 'H', 2: 'He', 3: 'Li', 4: 'Be', 5: 'B', 6: 'C', 7: 'N', 8: 'O',
        9: 'F', 10: 'Ne', 11: 'Na', 12: 'Mg', 13: 'Al', 14: 'Si', 15: 'P',
        16: 'S', 17: 'Cl', 18: 'Ar', 19: 'K', 20: 'Ca', 26: 'Fe', 29: 'Cu',
        47: 'Ag', 79: 'Au'
    }
    SPACEGROUP_SYMBOLS = {
        1: 'P1', 2: 'P-1', 
        115: 'P -4 m 2',  # Tetragonal
        166: 'R -3 m',    # Rhombohedral/Trigonal
        227: 'Fd-3m'      # Cubic
    }
    # If d12_constants import failed, still try to get DummyFileCreator
    if 'DummyFileCreator' not in locals():
        try:
            from .dummy_file_creator import DummyFileCreator
        except ImportError:
            try:
                # Try absolute import
                from mace.workflow.dummy_file_creator import DummyFileCreator
            except ImportError:
                DummyFileCreator = None
                ui.warn("Warning: DummyFileCreator not available - will use fallback dummy files")


# Steps that cannot start from a two-component (SOC) run. CRYSTAL23 has no
# geometry optimization or frequency calculation in 2c (manual p. 166), and
# properties from a 2c wavefunction are only those of manual sec. 6.4
# (p. 183), which has no BOLTZTRA (TRANSPORT), no POT3/POTC (POTENTIAL) and no
# COOP/COHP.
_NOT_FROM_A_SOC_RUN = ("OPT", "FREQ", "TRANSPORT", "POTENTIAL", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC",
                       "SPOLBP",
                       # opt2d12's modules optimize strained cells or run CPHF (manual p. 166)
                       "ELASTIC", "EOS", "QHA", "CPHF")
# opt2d12's modules as workflow steps (the planner's menus)
MODULE_STEP_DESCRIPTIONS = {
    "ELASTIC": "Elastic, piezoelectric or photoelastic constants",
    "EOS": "Equation of state",
    "QHA": "Quasi-harmonic approximation",
    "CPHF": "Dielectric response (CPHF/KS)",
}
# ...of which these are errors, not warnings: CRYSTAL23 crashes on them in
# 2c rather than refusing them (ORBITALS: NEWK segfaults, spec sec. 6).
_NEVER_FROM_A_SOC_RUN = ("ORBITALS",)


def _soc_refusal() -> str:
    from mace.orbitals.kchoice import SOC_REFUSAL
    return SOC_REFUSAL


def soc_plan_problems(sequence: List[str],
                      step_configs: Dict[str, Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    """(errors, warnings) about the SOC steps of a workflow plan.

    An error: a step other than a single point asks for "soc": true - CRYSTAL
    runs SOC as a 2c-SCF single point only (manual p. 166), and the deck
    writer would refuse it. A warning: a step that cannot start from a SOC run
    has a SOC SP as its source - for OPT and FREQ the step straight before it
    (OPT and SP steps provide the geometry), for TRANSPORT and
    CHARGE+POTENTIAL the nearest SP or OPT before it (whose wavefunction they
    read); such a step would inherit SOC and be refused, or be a properties
    run CRYSTAL does not do in 2c. An ORBITALS step after a SOC SP is an
    error: CRYSTAL23 crashes on it (mace.orbitals.kchoice.SOC_REFUSAL).
    """
    errors, warnings = [], []
    soc_steps = set()
    for key, cfg in (step_configs or {}).items():
        if not isinstance(cfg, dict) or cfg.get("soc") is not True:
            continue
        step = key.rsplit("_", 1)[0]
        base = step.rstrip("0123456789") or step
        if base != "SP":
            errors.append(f"{key}: SOC is only for single-point (SP) steps; CRYSTAL23 has "
                          f"no {base} calculation in a two-component SCF (manual p. 166)")
        else:
            soc_steps.add(step)
    for i, after in enumerate(sequence[1:], start=1):
        base = after.rstrip("0123456789") or after
        before = sequence[i - 1]
        if base in _NOT_FROM_A_SOC_RUN and base not in ("OPT", "FREQ") + MODULE_STEP_TYPES:
            # A properties step reads the wavefunction of the nearest SP or
            # OPT before it, not of the step before it (the engine's
            # _find_dependency_in_sequence): SP, BAND, DOSS, TRANSPORT takes
            # TRANSPORT from the SP.
            before = next((s for s in reversed(sequence[:i])
                           if (s.rstrip("0123456789") or s) in ("SP", "OPT")), before)
        if base in MODULE_STEP_TYPES:
            # a module step is built from the nearest OPT, the nearest SP without one
            before = next((s for want in ("OPT", "SP") for s in reversed(sequence[:i])
                           if (s.rstrip("0123456789") or s) == want), before)
        if before in soc_steps and base in _NEVER_FROM_A_SOC_RUN:
            errors.append(f"{after} follows the SOC step {before}: {_soc_refusal()}")
        elif before in soc_steps and base in _NOT_FROM_A_SOC_RUN:
            warnings.append(f"{after} follows the SOC step {before}: CRYSTAL23 cannot run "
                            f"{base} from a two-component SCF (manual pp. 166, 183), so "
                            f"it will be refused if generated from {before}")
    return errors, warnings


# The later SCF steps whose plan can set PPAN (scf_modifications PPAN), as the GUI builder's later-step forms
PPAN_STEP_TYPES = ("OPT", "SP", "FREQ")


def propagate_step_ppan(sequence: List[str], step_configs: Dict[str, Any],
                        cif_config: Optional[Dict[str, Any]] = None) -> None:
    """The follow-up rule for PPAN, through the plan: a later OPT, SP or FREQ step whose plan sets no
    scf_modifications PPAN gets its structure parent step's false (the engine's follow-up deck writes PPAN
    unless the plan says false; the parent's deck is not read for it, D58-ppan). A CIF start's first step is
    its conversion's "Enable PPAN?" answer (scf_settings.ppan, yes by default); a deck start's first step
    keeps yes. A plan without the key is left as it is."""
    from mace.workflow.status import parent_index
    seq = list(sequence or [])
    first = bool(((cif_config or {}).get("scf_settings") or {}).get("ppan", True)) if cif_config else True
    ppan: Dict[int, bool] = {}
    for i, calc in enumerate(seq):
        if i == 0:
            ppan[0] = first
            continue
        j = parent_index(seq, i)
        inherited = ppan.get(j, True) if j is not None else True
        cfg = step_configs.get(f"{calc}_{i + 1}")
        if (calc.rstrip("0123456789") or calc) not in PPAN_STEP_TYPES or not isinstance(cfg, dict):
            ppan[i] = inherited
            continue
        mods = cfg.get("scf_modifications")
        if isinstance(mods, dict) and isinstance(mods.get("PPAN"), bool):
            ppan[i] = mods["PPAN"]
            continue
        ppan[i] = inherited
        if not inherited:
            if not isinstance(mods, dict):
                mods = cfg["scf_modifications"] = {}
            mods["PPAN"] = False


# --- a step of another code (plan schema version 2; the mixed-code contract §4, MX-C15) -------------------------------
CODE_QUESTION = "Code for this step"
FRAME_QUESTION = "Which MD frame does {kind} (step {n}) start from?"
#: an MD supercell into a step of another kind (the hand-off's md_supercell ask, its default "stop"), as a yes/no;
#: ``size``: " (216 atoms)" when the plan knows it (_md_supercell_size), else ""
MD_SUPERCELL_RUN = "Run {child} on the MD supercell{size}?"
DISPERSION_DROP_QUESTION = ("If {child} has no D3 parameters for the functional: drop the correction or refuse the "
                            "step")
FRAME_DEFAULT = "representative"


def configured_codes(site: Any, folder_cfg: Any = None) -> Tuple[str, ...]:
    """The calculation codes other than CRYSTAL a plan may use here, in registration order: registered, not hidden,
    not a development fake, and configured: the loaded site settings hold a non-empty table of the code (what
    ``mace site set <code>.*`` writes; ``site.safe_load()``: a broken site file counts as none) or the folder's
    settings name it as ``code``. PATH, a module or a code's runtime defaults never count."""
    from mace import codes
    from mace.core.run import DEFAULT_CODE
    tables = getattr(site, "code_values", None)
    if tables is None and isinstance(site, dict):
        tables = site
    tables = tables or {}
    named = folder_cfg.get("code") if folder_cfg is not None and hasattr(folder_cfg, "get") else None
    out = []
    for name in codes.names(include_dev=False):
        entry = codes.entry(name)
        if name == DEFAULT_CODE or entry.hidden or entry.dev:
            continue
        if tables.get(name) or named == name:
            out.append(name)
    return tuple(out)


def _codes_here(work_dir: Any) -> Tuple[str, ...]:
    """configured_codes for the planner's folder (its site and folder settings)."""
    from mace.submission import site as site_mod
    from mace.utils import folder_settings
    return configured_codes(site_mod.safe_load(), folder_settings.load(work_dir))


def _code_kinds(code: str) -> List[str]:
    """The calculation kinds ``code`` runs (its capability record, as mace convert --code lists them)."""
    from mace import codes
    from mace.codes import cli
    return cli._calc_types(codes.get(code))


#: the parts of mace workflow --interactive in the order it shows them: its intro lists them, its headings number them
PLANNER_STEPS = (("Input", "the CIF or D12 files"),
                 ("Workflow sequence", "a template or your own steps"),
                 ("CIF conversion", "CRYSTAL's first step from the CIF files"),
                 ("Steps", "each step's settings"),
                 ("Advanced options", "isolation, clean-up and queue"),
                 ("Scripts and files", "the job scripts and the plan"),
                 ("Execute", "submit the first step now, or later"))

#: the Expert level's CRYSTALOptToD12 session wrote no settings (it failed, was canceled or its answers ran out)
EXPERT_NOTHING = ("Error: the Expert setup of {calc_type} (step {step}) wrote no settings (CRYSTALOptToD12 failed or "
                  "was canceled), so the plan stops here. Choose another level for this step, or answer the Expert "
                  "questions at a terminal.")

#: the planner's "Continue with:" question for a rule that gives several orderings (MAG-SPEC §12.2), once the choice
#: among them is built in (``mace.magnetic.workflow.choice_available``); each answer is the first step's
#: ``magnetic_choice``
CONTINUE_WITH = ("Continue with:", "  1: The lowest ordering",
                 "  2: Every ordering within 5 meV per formula unit of the lowest", "  3: Every ordering")
CONTINUE_PROMPT = "Select what continues (1-3) [1]: "
CONTINUE_CHOICES = {"1": {"rule": "lowest"}, "2": {"rule": "lowest", "within_mev": 5}, "3": {"rule": "all"}}


def _jobs_line(structures: int, steps: int) -> str:
    """The summary's count of jobs before submission: one per structure and step."""
    return "Jobs: %d (%d structure%s × %d step%s)" % (structures * steps, structures, "s" * (structures != 1),
                                                     steps, "s" * (steps != 1))


def _plan_orderings(request: Any, plan: Dict[str, Any], ask: Callable[[str], str] = input,
                    say: Callable[[str], Any] = print) -> None:
    """The plan of a Magnetic order answer (MAG-SPEC §12.2, the keys a workflow file's plan has): every CIF of
    the plan planned by the batch rule (``mace.magnetic.workflow.structures``) under its run name (``input_names``),
    ``plan["magnetic"]`` written and, for a rule that gives some structure several orderings, the first step's
    ``magnetic_choice``: ``{"rule": "all"}`` with ``EVERY_ORDERING`` said while the choice among them is not built
    in, else the answer to ``CONTINUE_WITH``. ``plan_version`` is written whatever the steps' codes. Raises
    ``mace.magnetic.workflow.Refused``."""
    from mace.core import names
    from mace.core.run import DEFAULT_CODE
    from mace.magnetic import workflow as mag_wf
    from mace.workflow import spec as plan_spec
    saved, left = request.saved("_")
    if left:
        raise mag_wf.Refused("; ".join(left))
    rule = {k[len("magnetic_"):]: v for k, v in saved.items()}
    if not request.with_nm:
        rule.pop("with_nm", None)       # absent: the default of the rule (MAG-SPEC §12.2, the Nonmagnetic calculation)
    seq = plan["workflow_sequence"]
    first = f"{seq[0]}_1"
    cfg = plan["step_configurations"].setdefault(first, {})
    input_names = plan.get("input_names") or {}

    def run_name(path):
        return names.run_name(input_names, path) if input_names else names.name(path)

    def planned(choice):
        return mag_wf.structures(rule=rule, studies=[], files=[Path(f) for f in plan["input_files"]["cif"]],
                                 listed=[], run_name=run_name, code=cfg.get("code") or DEFAULT_CODE,
                                 first_type=seq[0], choice=choice, base_dir=Path(plan["input_directory"]))
    out = planned(None)
    if out.branched():
        if mag_wf.choice_available():
            for line in CONTINUE_WITH:
                say(line)
            answer = ""
            while answer not in CONTINUE_CHOICES:
                answer = (ask(CONTINUE_PROMPT).strip() or "1")
            choice = mag_wf.check_choice(first, CONTINUE_CHOICES[answer], first=True)
        else:
            say(mag_wf.EVERY_ORDERING)
            choice = mag_wf.check_choice(first, {"rule": mag_wf.RULE_ALL}, first=True)
        out = planned(choice)
        cfg["magnetic_choice"] = choice
    no_nm = mag_wf.NO_NM.split("{name}", 1)[1]
    for line in out.lines:              # the question showed the table; a structure left without its NM run is said
        if line.endswith(no_nm):
            say(line)
    plan["magnetic"] = out.to_plan()
    plan["plan_version"] = plan_spec.PLAN_VERSION


def _expert_or_stop(config: Optional[Dict[str, Any]], calc_type: str, step: int) -> Dict[str, Any]:
    """An Expert step's settings, or a stop with EXPERT_NOTHING when the session gave none (F456-210: the plan
    went on with None and ended in a TypeError)."""
    if config is None:
        raise SystemExit(EXPERT_NOTHING.format(calc_type=calc_type, step=step))
    return config


def _other_code_step(code: str, kind: str) -> Dict[str, Any]:
    """A plan step of another code: its options asked as mace convert --code asks them (the code's option specs
    and prompt layout, codes.schema.ask); only what the user typed is recorded."""
    from mace import codes
    from mace.codes import cli, schema
    backend = codes.get(code)
    sel = cli._selection(code, kind, None, cli._method_class(backend), None)
    specs = tuple(s for s in schema.specs_for(sel) if s.key != "calc_type")
    make = getattr(backend, "prompt_layout", None)
    kw = {"layout": make(sel)} if make is not None else {}
    typed = schema.ask(specs, sel, label=codes.entry(code).label, **kw)
    config: Dict[str, Any] = {"code": code, "calculation_type": kind}
    if typed:
        config["options"] = json.loads(json.dumps(schema._thaw(typed)))
    return config


def _ask_choice(question: str, choices: Sequence[str], default: str) -> str:
    """One of ``choices`` through a numbered menu, ``default`` preselected."""
    options = {str(i): c for i, c in enumerate(choices, 1)}
    picked = get_user_input(question, options, next(k for k, c in options.items() if c == default))
    return options[picked]


def _ask_level(levels: range, default: int, lead: str) -> int:
    """A step's customization level from its menu ``levels``: Enter takes the level marked default; the prompt, the
    refusal and a piped run's stop line all show this menu's own range (one prompt string)."""
    prompt = f"{lead}Select customization level ({levels[0]}-{levels[-1]}) [{default}]: "
    invalid = 0
    while True:
        text = input(prompt).strip()         # the end of the input: the top level's one line, as before
        if not text:
            return default
        if text.isdigit() and int(text) in levels:
            return int(text)
        invalid += 1
        stop_if_out_of_step(invalid, prompt, f"a number from {levels[0]} to {levels[-1]}")
        ui.err(f"{lead.lstrip(chr(10))}Enter a number from {levels[0]} to {levels[-1]}.")


def _ask_frame(step: str) -> Optional[str]:
    """The frame rule of an edge from an MD step (Enter: the representative frame, recorded as nothing)."""
    from mace.core.trajectory import parse_frame_rule
    kind, n = step.rsplit("_", 1)
    question = FRAME_QUESTION.format(kind=kind, n=n)
    invalid = 0
    while True:
        text = read_answer(f"\n  {question} [{FRAME_DEFAULT}]: ").strip()
        if not text or text == FRAME_DEFAULT:
            return None
        try:
            parse_frame_rule(text)
            return text
        except ValueError as e:
            invalid += 1
            stop_if_out_of_step(invalid, question, "a frame rule")
            ui.err(str(e))


def plan_edge_answers(planner: Any, sequence: List[str], step_configs: Dict[str, Any], input_type: str,
                      files: Sequence[Any], cif_config: Optional[Dict[str, Any]] = None
                      ) -> Optional[Tuple[List[str], Dict[str, Any]]]:
    """The interactive planner's edge questions for a plan with another code's step (spec.edge_verdicts, the check
    every surface uses): each ask with its own text and choices, its default preselected (md_supercell is always
    asked), the frame of an MD step's child and dispersion_drop on an edge that carries a dispersion; a FREQ set to
    reoptimize gets an OPT of its own code before it. Returns the sequence and step configurations, or None after
    printing a refused edge's text (as soc_plan_problems' errors return)."""
    from mace.workflow import spec as S
    seq, cfgs = list(sequence), step_configs
    asked = getattr(planner, "edges_asked", None) or set()
    for _ in range(len(sequence) + 1):
        spec = _edge_spec(seq, cfgs, input_type, files, cif_config)
        edges = S.edge_verdicts(spec)
        for key, e in edges.items():
            v = e["verdict"]
            if v.status == "refused":
                r = v.refusals[0]
                ui.err(S.edge_refusal(key, r))
                return None
            if id(cfgs[key]) not in asked:      # not asked when its step was configured
                _ask_edge(key, e, cfgs, spec)
        # a FREQ set to reoptimize (or left at it) gets its OPT, and the questions run again for the new edge
        raw = {k: {x: copy.deepcopy(c[x]) for x in ("code", "handoff") if c.get(x)} for k, c in cfgs.items()}
        new_seq, _, inserted = S._insert_freq_opt_steps(seq, raw)
        if not inserted:
            return seq, cfgs
        cfgs = _with_inserted(planner, seq, new_seq, cfgs, inserted)
        seq = new_seq
    return seq, cfgs


def _edge_spec(seq: List[str], cfgs: Dict[str, Any], input_type: str, files: Sequence[Any],
               cif_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The version 2 spec of the steps planned so far, as spec.edge_verdicts checks it."""
    steps: Dict[str, Any] = {}
    for i, t in enumerate(seq):
        key = f"{t}_{i + 1}"
        cfg = cfgs.get(key) or {}
        entry = {k: copy.deepcopy(cfg[k]) for k in ("code", "options", "handoff") if cfg.get(k)}
        if i == 0 and cif_config and not cfg.get("code"):
            entry["overrides"] = dict(cif_config)
        steps[key] = entry
    return {"version": 2, "inputs": {"type": input_type, "files": [str(f) for f in files]},
            "sequence": list(seq), "steps": steps}


def _md_supercell_size(spec: Optional[Dict[str, Any]], e: Dict[str, Any]) -> str:
    """" (216 atoms)", or " (96 to 216 atoms)" over several input structures: the supercell the edge's parent MD step
    writes (mace.codes.handoff.md_supercell_atoms) when that step starts from the plan's input structures (the first
    step); "" when it does not, or when no count is known."""
    if spec is None or not e["parent"].endswith("_1"):
        return ""
    from mace.codes.handoff import md_supercell_atoms
    from mace.workflow import spec as S
    options = (spec["steps"].get(e["parent"]) or {}).get("options") or {}
    calc = S._child_spec(spec, 0)
    counts = sorted({n for n in (md_supercell_atoms(e["parent_code"], calc, s, options)
                                 for s in S.input_structures(spec)) if n})
    if not counts:
        return ""
    return " (%d atoms)" % counts[0] if len(counts) == 1 else " (%d to %d atoms)" % (counts[0], counts[-1])


def _ask_edge(key: str, e: Dict[str, Any], cfgs: Dict[str, Any], spec: Optional[Dict[str, Any]] = None) -> None:
    """The questions of one checked edge (``e``, spec.edge_verdicts' on ``spec``), answered into its step's handoff:
    each ask with its own choices and its default preselected (the MD supercell as a yes/no with its atom count, its
    default "stop"), the frame of an MD step's child, and dispersion_drop on an edge that carries a dispersion."""
    from mace.workflow import spec as S
    handoff = cfgs[key].setdefault("handoff", {})
    child = S.code_name(e["child"].code)
    for a in e["verdict"].asks:
        if a.id in handoff:
            continue
        if a.id == "md_supercell":
            use = yes_no_prompt("\n  " + MD_SUPERCELL_RUN.format(child=child, size=_md_supercell_size(spec, e)),
                                "yes" if (a.answered or a.default) == "use" else "no")
            handoff[a.id] = "use" if use else "stop"
        elif a.answered is None or a.id == "lammps_supercell":
            handoff[a.id] = _ask_choice(f"  {key}: {a.question}", a.choices, a.answered or a.default)
    if S._base(e["parent"].rsplit("_", 1)[0]) == "MD" and "frame" not in handoff:
        frame = _ask_frame(key)
        if frame:
            handoff["frame"] = frame
    carried = e["parent_intent"].method is not None and e["parent_intent"].method.dispersion
    if e["parent_code"] != e["child"].code and carried and "dispersion_drop" not in handoff:
        answer = _ask_choice(f"  {key}: " + DISPERSION_DROP_QUESTION.format(child=child), ("drop", "refuse"), "drop")
        if answer != "drop":
            handoff["dispersion_drop"] = answer
    if not handoff:
        cfgs[key].pop("handoff")


def _with_inserted(planner: Any, old: List[str], new: List[str], cfgs: Dict[str, Any],
                   inserted: Dict[str, str]) -> Dict[str, Any]:
    """The step configurations under ``new``'s keys: each OPT put before a FREQ is its code's OPT (CRYSTAL's with
    the parent's settings and the FREQ's job: it runs the FREQ's method on the FREQ's structure), and the FREQ
    records it."""
    from mace.run_mace import _get_quick_slurm_config
    from mace.workflow import spec as S
    opt_keys = set(inserted.values())
    olds = iter(f"{t}_{i + 1}" for i, t in enumerate(old))
    out: Dict[str, Any] = {}
    for i, t in enumerate(new):
        key = f"{t}_{i + 1}"
        if key in opt_keys:
            freq = next(k for k, v in inserted.items() if v == key)
            fcfg = cfgs.get(next(k for k in cfgs if k.rsplit("_", 1)[0] == freq.rsplit("_", 1)[0])) or {}
            code = fcfg.get("code")
            if code:
                out[key] = {"code": code, "calculation_type": "OPT"}
            else:
                out[key] = {"calculation_type": "OPT", "source": "CRYSTALOptToD12.py", "inherit_settings": True,
                            "slurm_config": _get_quick_slurm_config(t, i + 1)}
                # the FREQ's job size and placement, as the spec route gives them (spec._set_resources, F-PXH-2)
                job = next(iter(((fcfg.get("slurm_config") or {}).get("scripts") or {}).values()), None)
                if isinstance(job, dict) and isinstance(job.get("resources"), dict):
                    res = {k: copy.deepcopy(v) for k, v in job["resources"].items() if k in S.RESOURCE_KEYS}
                    if job.get("node_exclusion"):
                        res["exclude"] = job["node_exclusion"]
                    S._set_resources(out[key], res)
            continue
        cfg = cfgs[next(olds)]
        if key in inserted:
            cfg = dict(cfg, handoff={k: v for k, v in (cfg.get("handoff") or {}).items() if k != "freq_geometry"})
            cfg["handoff"].update(freq_geometry="reoptimize", inserted=inserted[key])
        out[key] = cfg
    return out


def plan_soc_problems(plan: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """soc_plan_problems of a saved plan: its step configurations, and a CIF
    start's first step, whose SOC is in the conversion settings."""
    sequence = list(plan.get("workflow_sequence") or [])
    cfgs = dict(plan.get("step_configurations") or {})
    conv = plan.get("cif_conversion_config")
    if sequence and isinstance(conv, dict) and conv.get("soc") is True:
        key = f"{sequence[0]}_1"
        cfgs[key] = dict(cfgs.get(key) or {}, soc=True)
    return soc_plan_problems(sequence, cfgs)


def _report_plan_functionals(plan: Dict[str, Any]) -> None:
    """Write a plan's functionals as CRYSTAL23 keywords (1.1.1 plans hold
    prose spellings) and say what changed or cannot be used."""
    messages, errors = normalize_plan_functionals(plan)
    for msg in messages:
        ui.warn(f"Plan step {msg}")
    for err in errors:
        ui.err(f"Plan step {err}")



def queue_defaults(max_jobs, reserve):
    """(max_jobs, reserve) a plan's job scripts carry when nobody chose
    them: the site's queue budget plus its reserve (site.resolve_queue: the
    callback keeps max_jobs - reserve queued); the built-in 950/50 when the
    site says nothing."""
    from mace.submission import site
    try:
        s = site.load()
        account = site.resolve_account(s)[0]
        mj, rs, _src = site.resolve_queue(s, account)
    except Exception:
        return max_jobs, reserve
    return mj, rs


def clamp_queue_config(max_jobs, reserve):
    """(max_jobs, reserve): never more than this user's SLURM MaxSubmitJobs
    allows (mace/submission/site.py clamp_queue, at plan time only)."""
    from mace.submission import site
    try:
        s = site.load()
        account = site.resolve_account(s)[0]
        mj, rs, note = site.clamp_queue(max_jobs, reserve, account)
    except Exception:
        return max_jobs, reserve
    if note:
        site.say_once(note, ui.info)
    return mj, rs


def _site_memory_line(line, resources):
    from mace.submission import site
    return site.memory_line(line, resources)


def _stand_in_fermi(out_file) -> None:
    """A sample output's stand-in Fermi level, so opt2d3 keeps TRANSPORT's ranges relative to E_F (each
    material's deck places them around its own)."""
    try:
        from mace.workflow.dummy_file_creator import append_stand_in_fermi
        append_stand_in_fermi(Path(out_file))
    except Exception:
        pass


class WorkflowPlanner(PlannerResourcesMixin):
    """
    Comprehensive workflow planning system for CRYSTAL calculations.

    Handles the complete pipeline from input preparation through execution:
    1. Input handling (CIFs or D12s)
    2. Workflow planning and configuration
    3. JSON settings management
    4. Queue management and execution
    """

    def __init__(self, work_dir: str = ".", db_path: str = "materials.db"):
        self.work_dir = Path(work_dir).resolve()
        self.db_path = db_path
        # Database is not needed during planning phase - will be created by executor if needed
        # self.db = MaterialDatabase(db_path)  # Removed to prevent unnecessary database creation

        # Initialize node exclusion manager
        self.node_manager = NodeExclusionManager() if NodeExclusionManager else None

        # Create necessary directories
        self.configs_dir = self.work_dir / "workflow_configs"
        self.outputs_dir = self.work_dir / "workflow_outputs"
        self.temp_dir = self.work_dir / "workflow_temp"
        self.scripts_dir = self.work_dir / "workflow_scripts"

        for dir_path in [
            self.configs_dir,
            self.outputs_dir,
            self.temp_dir,
            self.scripts_dir,
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # Available calculation types and their dependencies
        # Note: This only includes base types - numbered versions are handled dynamically
        # Dependencies are now "soft" - they indicate preferred order but not strict requirements
        self.calc_types = {
            "OPT": {
                "name": "Geometry Optimization",
                "depends_on": [],
                "generates": ["optimized_geometry"],
            },
            "SP": {
                "name": "Single Point",
                "depends_on": [],
                "generates": ["electronic_structure", "wavefunction"],
            },
            "BAND": {
                "name": "Band Structure",
                "depends_on": ["SP", "OPT"],
                "generates": ["band_structure"],
            },
            "DOSS": {
                "name": "Density of States",
                "depends_on": ["SP", "OPT"],
                "generates": ["density_of_states"],
            },
            "FREQ": {
                "name": "Frequencies",
                "depends_on": ["OPT"],
                "generates": ["vibrational_modes"],
            },
            "TRANSPORT": {
                "name": "Transport Properties",
                "depends_on": ["SP", "OPT"],  # Requires wavefunction from SP or OPT
                "generates": ["conductivity", "seebeck_coefficient"],
                # Note: Runs sequentially after BAND/DOSS, not in parallel
            },
            # CHARGE and POTENTIAL alone, as mace opt2d3 runs them (ECH3/ECHG, POT3/POTC)
            "CHARGE": {
                "name": "Charge Density",
                "depends_on": ["SP", "OPT"],  # Requires wavefunction from SP or OPT
                "generates": ["charge_density"],
            },
            "POTENTIAL": {
                "name": "Electrostatic Potential",
                "depends_on": ["SP", "OPT"],  # Requires wavefunction from SP or OPT
                "generates": ["electrostatic_potential"],
            },
            "CHARGE+POTENTIAL": {
                "name": "Charge Density & Potential",
                "depends_on": ["SP", "OPT"],  # Requires wavefunction from SP or OPT
                "generates": ["charge_density", "electrostatic_potential"],
                # Note: Runs sequentially after BAND/DOSS, not in parallel
            },
            "ORBITALS": {
                "name": "Orbitals (Molden files)",
                "depends_on": ["SP", "OPT"],  # Requires wavefunction from SP or OPT
                "generates": ["orbitals"],
            },
            "COOP": {
                "name": "Bonding Populations (COOP/COHP)",
                "depends_on": ["SP", "OPT"],  # Requires wavefunction from SP or OPT
                "generates": ["bonding_populations"],
            },
            "XFAC": {
                "name": "X-ray Structure Factors (XFAC)",
                "depends_on": ["SP", "OPT"],  # Requires wavefunction from SP or OPT
                "generates": ["structure_factors"],
            },
            "SPOLBP": {
                "name": "Spontaneous Polarization (Berry phase)",
                "depends_on": ["SP", "OPT"],  # the structure's wavefunction; the reference is an SCF output given
                "generates": ["spontaneous_polarization"],
            },
            # the relaxation time of a TRANSPORT step after it (tau_step.py)
            "TAU": {
                "name": "Relaxation Time (deformation potentials)",
                "depends_on": ["SP"],  # strained single points of the SP deck
                "generates": ["relaxation_time"],
            },
        }
        # opt2d12's modules (ELASTIC, EOS, QHA, CPHF): from the OPT before them (the SP without one)
        from mace.workflow.common.constants import CALC_TYPES as _CALC_TYPES
        for _t in MODULE_STEP_TYPES:
            self.calc_types[_t] = dict(_CALC_TYPES[_t])

        # Numbered calculations (OPT2, SP2, etc.) are handled dynamically
        # They have the same dependencies as their base types

        # Predefined workflow templates: the one list (constants.py). The
        # menu keeps the numbers it always had (piped answers and the default
        # "3" stay valid), so a template added later comes after "custom".
        from mace.workflow.common.constants import PLANNER_TEMPLATE_MENU, WORKFLOW_TEMPLATES
        menu = list(PLANNER_TEMPLATE_MENU)
        self.workflow_templates = {k: list(WORKFLOW_TEMPLATES[k]) for k in menu}
        self.workflow_templates["custom"] = "user_defined"
        for k, seq in WORKFLOW_TEMPLATES.items():
            if k not in self.workflow_templates:
                self.workflow_templates[k] = list(seq)

    def display_welcome(self):
        """Display welcome message and overview"""
        # The startup banner is shown by mace_cli (ui.banner); here we show only the
        # planner title — themed through the ui facade so it matches the banner's
        # palette (no jarring plain ASCII box after a colored animation).
        lines = ["Workflow planning for CRYSTAL, Quantum ESPRESSO and LAMMPS calculations", "",
                 "The planner's steps:"]
        lines += [f"  {n}. {title}: {what}" for n, (title, what) in enumerate(PLANNER_STEPS, 1)]
        try:
            from mace.utils import ui
            ui.rule("MACE Workflow Planner")
            for line in lines:
                ui.print(line)
        except Exception:
            # Fallback to the original plain header if the ui facade is unavailable.
            print("=" * 60)
            print("MACE Workflow Planner")
            print("=" * 60)
            for line in lines:
                print(line)

    def create_material_id_from_file(self, filepath: Path) -> str:
        """Wrapper for the imported create_material_id_from_file function"""
        return create_material_id_from_file(str(filepath))

    #: True in mace workflow --interactive, whose headings number its steps (PLANNER_STEPS); a command that asks some
    #: of the same questions (mace submit --progress interactive) shows their titles alone
    numbered_steps = False

    def _heading(self, title: str) -> None:
        """A step's heading: "Step <n>: <title>" when the planner numbers its steps, else the title."""
        number = [t for t, _ in PLANNER_STEPS].index(title) + 1
        ui.info(f"\nStep {number}: {title}" if self.numbered_steps else f"\n{title}")
        ui.rule()

    def get_input_type(self) -> str:
        """Determine input type and location"""
        self._heading("Input")

        input_options = {
            "1": "CIF files (will convert to D12s)",
            "2": "Existing D12 files",
            "3": "Mixed (some CIFs, some D12s)",
        }

        input_choice = get_user_input("Select input type", input_options, "1")
        input_type_map = {"1": "cif", "2": "d12", "3": "mixed"}

        return input_type_map[input_choice]

    def get_input_directory(self, input_type: str) -> Path:
        """Get input directory from user"""
        if input_type == "cif":
            default_prompt = "Directory containing CIF files"
        elif input_type == "d12":
            default_prompt = "Directory containing D12 files"
        else:
            default_prompt = "Directory containing input files"

        while True:
            input_dir = input(
                f"\n{default_prompt} (default: current directory): "
            ).strip()
            if not input_dir:
                input_dir = "."

            input_path = Path(input_dir).resolve()
            if input_path.exists() and input_path.is_dir():
                return input_path
            else:
                ui.err(f"Directory {input_path} does not exist. Please try again.")

    def scan_input_files(
        self, input_dir: Path, input_type: str
    ) -> Dict[str, List[Path]]:
        """Scan directory for input files"""
        ui.info(f"\nScanning {input_dir} for input files...")

        files = {"cif": [], "d12": []}

        if input_type in ["cif", "mixed"]:
            # CIF and magnetic CIF files, as mace convert --cif-dir and a workflow file's directory read them
            files["cif"] = sorted([*input_dir.glob("*.cif"), *input_dir.glob("*.mcif")])

        if input_type in ["d12", "mixed"]:
            files["d12"] = sorted(input_dir.glob("*.d12"))

        total_files = len(files["cif"]) + len(files["d12"])
        n_cif, n_d12 = len(files["cif"]), len(files["d12"])
        ui.info(f"Found {n_cif} CIF file{'s' * (n_cif != 1)} and {n_d12} D12 file{'s' * (n_d12 != 1)}")
        ui.info(f"Total: {total_files} input file{'s' * (total_files != 1)}")

        if total_files == 0:
            ui.info("No input files found!")
            return files

        # Show sample files
        if files["cif"]:
            ui.info(f"\nSample CIF files:")
            for i, f in enumerate(files["cif"][:3]):
                ui.info(f"  {f.name}")
            if len(files["cif"]) > 3:
                ui.info(f"  ... and {len(files['cif']) - 3} more")

        if files["d12"]:
            ui.info(f"\nSample D12 files:")
            for i, f in enumerate(files["d12"][:3]):
                ui.info(f"  {f.name}")
            if len(files["d12"]) > 3:
                ui.info(f"  ... and {len(files['d12']) - 3} more")

        return files

    def setup_cif_conversion(
        self, cif_files: List[Path], first_calc_type: str = "OPT"
    ) -> Dict[str, Any]:
        """Set up CIF to D12 conversion using NewCifToD12.py"""
        self._heading("CIF conversion")
        ui.info(f"Configuring CIF to D12 conversion for {first_calc_type} calculation")
        self.cif_files = list(cif_files)        # the rows a kind decides read their detected kinds (_plan_kinds)

        # Ask if user wants to use default settings or customize
        use_defaults = yes_no_prompt("Use default CIF conversion settings?", "yes")

        if use_defaults:
            # Use sensible defaults
            cif_config = self.enter_cif_config(first_calc_type)
            ui.info("Using default settings for CIF conversion:")
            ui.info(f"  Method: DFT/HSE06-D3")
            ui.info(f"  Basis set: POB-TZVP-REV2 (internal)")
            ui.info(f"  Calculation: {first_calc_type} ({'Geometry optimization' if first_calc_type != 'SP' else 'Single point energy'})")
            ui.info(f"  Dimensionality: {_kinds_line(_plan_kinds(cif_files, cif_config), cif_config)}")
            ui.info(f"  Symmetry: Use CIF symmetry information")
            self.ask_magnetic_order()
        else:
            ui.info("Custom CIF conversion setup:")
            ui.info("Choose customization level:")
            ui.info("  1: Basic (functional + basis set)")
            ui.info("     - Time to configure: ~30 seconds")
            ui.info("     - Good for: Quick calculations with different methods")
            ui.info("  2: Advanced (most common settings)")
            ui.info("     - Time to configure: ~2-3 minutes")
            ui.info("     - Good for: Production calculations, specific requirements")
            ui.info("  3: Expert (full NewCifToD12.py integration)")
            ui.info("     - Time to configure: ~5-10 minutes")
            ui.info("     - Good for: Complex systems, special basis sets, custom settings")

            level_choice = self.get_safe_choice_input(
                "Customization level", valid_choices=["1", "2", "3"], default="1"
            )

            if level_choice == "1":
                cif_config = self.get_basic_customization(first_calc_type)
            elif level_choice == "2":
                cif_config = self.get_advanced_customization(first_calc_type)
            elif level_choice == "3":
                ui.info("\nLaunching NewCifToD12.py for full configuration...")
                ui.info("This will run the interactive configuration and save the results.")
                cif_config = self.run_full_cif_customization(
                    cif_files[0], first_calc_type
                )
            else:
                ui.err("Invalid choice. Using basic customization.")
                cif_config = self.get_basic_customization(first_calc_type)

        saved = self._saved_magnetic(cif_config)            # an Expert session's saved answer
        if saved is not None:
            # the rule moves out of the conversion's settings into the plan (plan["magnetic"]): each ordering is
            # converted from its own magnetic CIF
            self.magnetic_request = saved
            cif_config = {k: v for k, v in cif_config.items() if not str(k).startswith("magnetic")}
        cif_config_file = self.save_cif_config(cif_config)
        ui.ok(f"CIF conversion config saved to: {cif_config_file}")

        return cif_config

    def ask_magnetic_order(self) -> None:
        """Magnetic order (MAG-SPEC §6.2), asked once in CRYSTAL's grammar over the plan's CIF files (the folder
        form: one rule for every structure) when one of them holds an element that can carry a magnetic moment and
        no moments of its own. "Not set" (Enter) stores nothing: the plan is the one written without the question.
        Any other answer is kept as the plan's rule (``magnetic_request``): each structure's orderings run through
        the workflow (MAG-SPEC §12.2, ``_plan_orderings``)."""
        files = [Path(f) for f in getattr(self, "cif_files", None) or ()]
        if not files or getattr(self, "magnetic_asked", False):
            return
        self.magnetic_asked = True
        from mace.core.structure import MOMENT_KNOWN_MUB
        from mace.magnetic import cli as magnetic_cli, crystal as magnetic_crystal, sites, texts

        def asked(path):
            try:
                st = magnetic_cli.read_structure(path)
            except Exception:  # boundary: a file that cannot be read is the conversion's to report, not the question's
                return False
            own = any(abs(m) >= MOMENT_KNOWN_MUB for m in (getattr(st, "magmoms", None) or ()))
            return not own and bool(sites.asks(st, magnetic_cli._oxidation(path)))
        if not any(asked(f) for f in files):
            return
        wrong = {v for v in texts.WRONG.values() if isinstance(v, str)}
        seen = {"prompt": "", "invalid": 0}

        def read(prompt):
            if prompt != seen["prompt"]:
                seen["prompt"], seen["invalid"] = prompt, 0
            return input(prompt)

        def write(line):
            print(line)
            if line in wrong:           # a refused piped answer: the answers after it are out of step (Rule B)
                seen["invalid"] += 1
                expected = line[len("Enter "):].rstrip(".") if line.startswith("Enter ") else line
                stop_if_out_of_step(seen["invalid"], seen["prompt"], expected)
        req = magnetic_cli.ask([str(f) for f in files], magnetic_crystal.CODE, grammar=magnetic_crystal.CODE,
                               read=read, write=write, width=magnetic_crystal.width())
        if req is not None:
            self.magnetic_request = req

    @staticmethod
    def _saved_magnetic(cif_config: Optional[Dict[str, Any]]) -> Any:
        """The Magnetic order request a CIF conversion's settings hold (its ``magnetic_*`` keys), or None."""
        if not cif_config or not any(str(k).startswith("magnetic") for k in cif_config):
            return None
        from mace.magnetic import study
        try:
            return study.Request.from_mapping(cif_config)
        except study.Refused as exc:
            ui.err(f"mace workflow: {exc}")
            raise SystemExit(2)

    @staticmethod
    def enter_cif_config(first_calc_type: str) -> Dict[str, Any]:
        """The CIF conversion settings Enter takes at "Use default CIF conversion settings?". No dimensionality:
        the launch's one mace convert --batch run detects each CIF's own, as mace convert does."""
        return {
            "symmetry_handling": "CIF",
            "write_only_unique": True,
            "calculation_type": "SP" if first_calc_type == "SP" else "OPT",
            "optimization_type": "FULLOPTG" if first_calc_type != "SP" else None,
            "method": "DFT",
            "dft_functional": "HSE06",
            "use_dispersion": True,
            "basis_set_type": "INTERNAL",
            "basis_set": "POB-TZVP-REV2",
            "dft_grid": default_grid_for("HSE06"),
            "is_spin_polarized": True,
            "use_smearing": False,
            "tolerances": scf_tolerances("1"),
            "scf_method": "DIIS",
            "scf_maxcycle": 800,
            "fmixing": 30,
        }

    def save_cif_config(self, cif_config: Dict[str, Any]) -> Path:
        """Save the plan's CIF conversion settings (cif_conversion_config.json)."""
        cif_config_file = self.configs_dir / "cif_conversion_config.json"
        stop_if_answers_refused()      # a refused piped answer: no plan file (Rule B)
        with open(cif_config_file, "w") as f:
            json.dump(cif_config, f, indent=2)
        return cif_config_file

    def get_default_cif_config(self, calc_type: str = "OPT") -> Dict[str, Any]:
        """Return sensible default CIF configuration (no dimensionality: each CIF's own, as mace convert detects it)"""
        return {
            "symmetry_handling": "CIF",
            "write_only_unique": True,
            "calculation_type": "SP" if calc_type == "SP" else "OPT",
            "optimization_type": "FULLOPTG" if calc_type != "SP" else None,
            # mace convert's options-file spelling (d12_constants.DEFAULT_OPT_SETTINGS: its type, Standard
            # convergence and lower-case keys); a plan saved with the upper-case keywords writes the same deck
            "optimization_settings": (dict(_d12_defaults().DEFAULT_OPT_SETTINGS) if calc_type != "SP"
                                      else opt_convergence("1", upper=True)),
            "method": "DFT",
            "dft_functional": "HSE06",
            "use_dispersion": True,
            "basis_set_type": "INTERNAL",
            "basis_set": "POB-TZVP-REV2",
            "dft_grid": default_grid_for("HSE06"),
            "is_spin_polarized": True,
            "use_smearing": False,
            "tolerances": scf_tolerances("1"),
            "scf_method": "DIIS",
            "scf_maxcycle": 800,
            "fmixing": 30,
        }

    def get_basic_customization(self, first_calc_type: str = "OPT") -> Dict[str, Any]:
        """Get basic CIF customization options"""
        ui.info("\nBasic customization options:")

        # Common functionals for quick selection
        ui.info("Common DFT Functionals:")
        ui.info("  1: HSE06 (hybrid, good for band gaps)")
        ui.info("  2: PBE0 (hybrid)")
        ui.info("  3: B3LYP (hybrid)")
        ui.info("  4: PBE (GGA)")
        ui.info("  5: PBESOL (GGA for solids)")
        # HF-3c is a Hartree-Fock method (manual sec. 5.3.1 p. 158): a DFT
        # block naming it is refused (KEYWORD HF3C NOT RECOGNIZED)
        ui.info("Hartree-Fock:")
        ui.info("  6: HF3C (low-cost HF with corrections, MINIX basis)")
        ui.info("Other:")
        ui.info("  7: Custom (type any functional name)")

        func_choice = input("Select functional [1]: ").strip() or "1"
        func_map = {
            "1": "HSE06",
            "2": "PBE0",
            "3": "B3LYP",
            "4": "PBE",
            "5": "PBESOL",
            "6": "HF3C",
        }

        if func_choice == "7":
            functional_choice = input("Enter functional name: ").strip().upper()
        else:
            functional_choice = func_map.get(func_choice, "HSE06")

        # Map special functionals
        functional_keyword_map = {"PBESOL": "PBESOLXC", "SOGGA": "SOGGAXC"}
        crystal_functional = functional_keyword_map.get(
            functional_choice, functional_choice
        )

        # Basis set - handle 3c methods
        three_c_basis_map = {
            "HF3C": "MINIX",
            "HFSOL3C": "SOLMINIX",
            "PBEH3C": "def2-mSVP",
            "PBE03C": "def2-mSVP",
            "HSE3C": "def2-mSVP",
            "B973C": "mTZVP",
            "PBESOL03C": "SOLDEF2MSVP",
            "HSESOL3C": "SOLDEF2MSVP",
        }

        if functional_choice in three_c_basis_map:
            basis_choice = three_c_basis_map[functional_choice]
            ui.info(f"{functional_choice} requires specific basis set: {basis_choice}")
        else:
            basis_choice = (
                input("Basis set [POB-TZVP-REV2]: ").strip() or "POB-TZVP-REV2"
            )

        cif_config = self.get_default_cif_config(first_calc_type)
        if functional_choice in ("HF3C", "HFSOL3C"):
            # HF-3c and HFsol-3c: an HF run with its own corrections, no DFT block
            cif_config.pop("dft_functional", None)
            cif_config.update(method="HF", hf_method=functional_choice, basis_set=basis_choice,
                              basis_set_type="INTERNAL", use_dispersion=False)
            ui.info(f"\nUsing customized settings:")
            ui.info(f"  Method: HF ({functional_choice})")
            ui.info(f"  Basis set: {basis_choice}")
            ui.info(f"  Dispersion: No")
            ui.info(f"  Other settings: Using defaults")
            return cif_config
        cif_config["dft_functional"] = crystal_functional
        cif_config["basis_set"] = basis_choice

        # Check D3 support
        d3_supported = functional_choice in [
            "BLYP",
            "PBE",
            "B97",
            "B3LYP",
            "PBE0",
            "mPW1PW91",
            "M06",
            "HSE06",
            "HSEsol",
            "LC-wPBE",
        ]
        if d3_supported and functional_choice not in three_c_basis_map:
            cif_config["use_dispersion"] = yes_no_prompt(
                f"Use D3 dispersion? ({functional_choice} supports it)", "yes"
            )
        elif functional_choice in three_c_basis_map:
            cif_config["use_dispersion"] = False  # Already included in 3c methods

        ui.info(f"\nUsing customized settings:")
        ui.info(f"  Method: DFT/{functional_choice}")
        ui.info(f"  Basis set: {basis_choice}")
        ui.info(f"  Dispersion: {'Yes' if cif_config.get('use_dispersion') else 'No'}")
        ui.info(f"  Other settings: Using defaults")

        return cif_config

    def get_advanced_customization(
        self, first_calc_type: str = "OPT"
    ) -> Dict[str, Any]:
        """Get advanced CIF customization options"""
        ui.info("\nAdvanced customization options:")

        # The method as mace convert asks it (rounds 53, 58, 59; round 67's route parity): the method
        # type, then the DFT functional's group and the functional with its D3 question, or the
        # Hartree-Fock group and method (Enter: UHF, the spin-polarized default)
        chosen = _method_menus()
        method = chosen["method"]
        hf_method = chosen["hf_method"] if method == "HF" else None
        functional = hf_method or chosen["dft_functional"]
        dispersion = bool(chosen.get("use_dispersion")) if method == "DFT" else False

        # Basis set
        # Check if 3c method selected - they use specific basis sets
        three_c_basis_map = {
            "HF3C": "MINIX",
            "HFSOL3C": "SOLMINIX",
            "PBEH3C": "def2-mSVP",
            "PBE03C": "def2-mSVP",  # PBEH3C and PBE03C are the same
            "HSE3C": "def2-mSVP",
            "B973C": "mTZVP",
            "PBESOL03C": "SOLDEF2MSVP",
            "HSESOL3C": "SOLDEF2MSVP",
        }

        if functional in three_c_basis_map:
            basis_set = three_c_basis_map[functional]
            ui.info(f"\n{functional} requires specific basis set: {basis_set}")
            basis_type = "INTERNAL"
            # 3c methods include dispersion by design
            dispersion = False
        else:
            ui.info("\nBasis set:")
            ui.info("  1: POB-TZVP-REV2 (internal)")
            ui.info("  2: 6-31G* (internal)")
            ui.info("  3: def2-TZVP (internal)")
            ui.info("  4: Custom external")
            basis_choice = input("Basis set [1]: ").strip() or "1"
            basis_options = {
                "1": "POB-TZVP-REV2",
                "2": "6-31G*",
                "3": "def2-TZVP",
                "4": "EXTERNAL",
            }
            basis_set = basis_options.get(basis_choice, "POB-TZVP-REV2")
            basis_type = "EXTERNAL" if basis_choice == "4" else "INTERNAL"
            # D3 was asked with the functional (configure_method, for D3_FUNCTIONALS)

        # Spin polarization; plain RHF/UHF answer it (UHF is the spin-polarized Hartree-Fock, manual p. 131)
        if hf_method in ("RHF", "UHF"):
            spin_polarized = hf_method == "UHF"
        else:
            spin_polarized = yes_no_prompt("Use spin polarization?", "yes")
            if spin_polarized:
                self.ask_magnetic_order()

        # Optimization type
        ui.info("Optimization type:")
        ui.info("  1: FULLOPTG - cell and atoms")
        ui.info("  2: CELLONLY - cell only (fixed atoms)")
        ui.info("  3: ATOMONLY - atoms only (fixed cell)")
        opt_choice = input("Optimization [1]: ").strip() or "1"
        opt_types = {"1": "FULLOPTG", "2": "CELLONLY", "3": "ATOMONLY"}
        opt_type = opt_types.get(opt_choice, "FULLOPTG")

        # Map functionals to their correct CRYSTAL keywords
        functional_keyword_map = {
            "PBESOL": "PBESOLXC",
            "SOGGA": "SOGGAXC",
        }

        # Apply functional mapping if needed
        crystal_functional = functional_keyword_map.get(functional, functional)

        # Build configuration
        cif_config = self.get_default_cif_config(first_calc_type)
        cif_config.update(
            {
                "method": method,
                "dft_functional": crystal_functional,
                "basis_set": basis_set,
                "basis_set_type": basis_type,
                "use_dispersion": dispersion,
                "is_spin_polarized": spin_polarized,
                "optimization_type": opt_type,
                # no grid keyword for a meta-GGA (CRYSTAL's own grid), else XLGRID
                "dft_grid": default_grid_for(crystal_functional),
            }
        )
        if hf_method:
            # a Hartree-Fock run: its method, no DFT block
            cif_config.pop("dft_functional")
            cif_config["hf_method"] = hf_method
        if first_calc_type != "SP":
            cif_config["optimization_settings"]["type"] = opt_type
        kinds = _plan_kinds(getattr(self, "cif_files", None) or (), cif_config)
        dim = _rows_kind(kinds)
        _ask_first_step_rows(cif_config, first_calc_type, method, crystal_functional, dispersion, basis_set,
                             basis_type, dim, mesh=_mesh_asked(kinds))

        ui.info(f"\nAdvanced configuration:")
        if hf_method:
            ui.info(f"  Method: HF ({hf_method})")
        else:
            ui.info(f"  Method: {method}/{functional}")
        ui.info(f"  Basis set: {basis_set} ({basis_type})")
        ui.info(f"  Dispersion: {'Yes' if dispersion else 'No'}")
        ui.info(f"  Spin polarized: {'Yes' if spin_polarized else 'No'}")
        ui.info(f"  Optimization: {describe_opt_type(opt_type)}")
        if kinds:
            ui.info(f"  Dimensionality: {_kinds_line(kinds, cif_config)}")
        # the first step's own rows (_ask_first_step_rows) that were asked, their defaults when Enter was given
        from mace.codes.crystal.d12.d12_constants import (DISPERSION_FORMS, EXTPRESS_OPT_TYPES, GCP_OPTIONS,
                                                          fixed_atoms_refusal, gcp_asked)
        if _mesh_asked(kinds):
            ui.info(f"  K-point mesh: {cif_config.get('k_points_for_all_files') or 'auto (from the structure)'}")
        if first_calc_type != "SP":
            opt = cif_config.get("optimization_settings") or {}
            if opt.get("type") in EXTPRESS_OPT_TYPES and dim in (None, "CRYSTAL"):
                pressure = (opt.get("external_pressure") or {}).get("pressure")
                ui.info(f"  Target pressure: {f'{pressure:g} GPa' if pressure else 'none'}")
            if fixed_atoms_refusal(opt.get("type"), dim) is None:
                fixed = opt.get("fixed_atoms")
                fixed = " ".join(str(a) for a in fixed) if isinstance(fixed, (list, tuple)) else fixed
                ui.info(f"  Fixed atoms: {fixed or 'none (every atom moves)'}")
        if dispersion:
            form = cif_config.get("dispersion_form") or "D3BJ"
            ui.info(f"  D3 form: {DISPERSION_FORMS.get(form, (form,))[0]}")
        if gcp_asked(_method_options(method, crystal_functional, dispersion, basis_set, basis_type)):
            gcp = cif_config.get("gcp") or "NONE"
            ui.info(f"  gCP: {GCP_OPTIONS.get(gcp, gcp)}")

        return cif_config

    def run_full_cif_customization(
        self, sample_cif: Path, first_calc_type: str = "OPT"
    ) -> Dict[str, Any]:
        """Run full NewCifToD12.py customization"""
        # Find NewCifToD12.py - it's now in the root Crystal_d12 directory
        script_path = Path(__file__).parent.parent.parent / "Crystal_d12" / "NewCifToD12.py"

        if not script_path.exists():
            ui.err(f"Error: NewCifToD12.py not found at {script_path}")
            ui.info("Using advanced customization instead...")
            return self.get_advanced_customization(first_calc_type)

        ui.info(f"\nRunning NewCifToD12.py with sample file: {sample_cif.name}")
        ui.info("This will launch the full interactive configuration.")
        ui.info("At the end, choose to SAVE the configuration for batch processing.")
        ui.info("Press Enter to continue...")
        input()

        # Create temporary options file
        temp_options = self.temp_dir / "temp_cif_options.json"

        # Run NewCifToD12.py interactively
        cmd = [
            sys.executable,
            str(script_path),
            "--cif_dir",
            str(sample_cif.parent),
            "--save_options",
            "--options_file",
            str(temp_options),
        ]

        ui.info("Launching NewCifToD12.py...")
        try:
            # Run interactively (not captured)
            result = subprocess.run(cmd, cwd=str(sample_cif.parent))
            stop_if_step_stopped(result.returncode, "mace convert")   # stopped on the piped answers: no defaults

            if result.returncode == 0 and temp_options.exists():
                # Load the saved configuration
                with open(temp_options, "r") as f:
                    cif_config = json.load(f)
                ui.ok("Successfully loaded configuration from NewCifToD12.py")
                return cif_config
            else:
                ui.err("NewCifToD12.py configuration failed or was canceled.")
                ui.info("Using default configuration...")
                return self.get_default_cif_config(first_calc_type)

        except Exception as e:
            ui.err(f"Error running NewCifToD12.py: {e}")
            ui.info("Using default configuration...")
            return self.get_default_cif_config(first_calc_type)

    def plan_workflow_sequence(self) -> List[str]:
        """Plan the complete workflow sequence"""
        self._heading("Workflow sequence")

        ui.info("Available workflow templates:")
        # the steps of each template, by the number it always had (piped answers and the GUI's builder use it)
        for i, (key, sequence) in enumerate(self.workflow_templates.items(), 1):
            if key == "custom":
                ui.info(f"{i}: Custom (your own sequence)")
            else:
                ui.info(f"{i}: {', '.join(sequence)}")

        template_options = {
            str(i): key for i, key in enumerate(self.workflow_templates.keys(), 1)
        }

        template_choice = get_user_input(
            "Select workflow template", template_options, "3", listed=True
        )
        selected_template = template_options[template_choice]
        ui.info(f"Selected template: {selected_template}")

        if selected_template == "custom":
            return self.design_custom_workflow()
        else:
            sequence = self.workflow_templates[selected_template]
            ui.info(f"\nSelected workflow: {' → '.join(sequence)}")

            # Ask if user wants to modify
            modify = yes_no_prompt("Modify this workflow?", "no")
            if modify:
                return self.modify_workflow_sequence(sequence)
            else:
                return sequence

    def design_custom_workflow(self) -> List[str]:
        """Design a custom workflow sequence"""
        ui.info("\nCustom Workflow Designer")
        ui.info("Available calculation types:")

        for calc_type, info in self.calc_types.items():
            deps = (
                " (depends on: " + ", ".join(info["depends_on"]) + ")"
                if info["depends_on"]
                else ""
            )
            ui.info(f"  {calc_type}: {info['name']}{deps}")
        # the kinds only another configured code runs (MD), each with its code's label
        other = self._other_kinds()
        for calc_type, info in other.items():
            ui.info(f"  {calc_type}: {info['name']}")

        ui.info("\nNOTE: Numbered calculations (OPT2, SP2, BAND2, etc.) will be automatically assigned")
        ui.info("when you add multiple calculations of the same type.\n")

        ui.info("Build your workflow sequence:")
        ui.info("Enter calculation types in order (e.g., OPT SP BAND DOSS)")
        ui.info("Type 'help' for workflow examples, 'list' to see available types again")

        sequence = []
        invalid = 0
        while True:
            # Display current sequence
            if sequence:
                self._display_workflow_sequence(sequence)
            else:
                ui.info("\nCurrent sequence: Empty")

            prompt = "\nNext calculation (or 'done'): "
            user_input = read_answer(prompt).strip().upper()
            # A blank answer or an unknown type, three in a row, stops a
            # piped run (a blank lists the types again at a terminal)
            if user_input == "" or (user_input not in self.calc_types and user_input not in other
                                    and user_input not in ("DONE", "HELP", "LIST")):
                invalid += 1
            else:
                invalid = 0

            if user_input == "DONE":
                break
            elif user_input == "HELP":
                self.show_workflow_help()
            elif user_input == "LIST" or user_input == "":
                # Show available types again
                ui.info("\nAvailable calculation types:")
                for calc_type, info in self.calc_types.items():
                    deps = (
                        " (depends on: " + ", ".join(info["depends_on"]) + ")"
                        if info["depends_on"]
                        else ""
                    )
                    ui.info(f"  {calc_type}: {info['name']}{deps}")
                for calc_type, info in other.items():
                    ui.info(f"  {calc_type}: {info['name']}")
                ui.info("\nType 'help' for workflow examples")
            elif user_input in other:
                # a kind of another code: it starts from the structure the step before gives it
                numbered_calc = self._get_next_numbered_calc(sequence, user_input)
                sequence.append(numbered_calc)
                ui.ok(f"Added {numbered_calc}")
            elif user_input in self.calc_types:
                # Get properly numbered version
                numbered_calc = self._get_next_numbered_calc(sequence, user_input)
                if self._validate_numbered_calc_addition(sequence, numbered_calc):
                    sequence.append(numbered_calc)
                    ui.ok(f"Added {numbered_calc}")
                else:
                    deps = ", ".join(self.calc_types[user_input]["depends_on"])
                    ui.err(f"Cannot add {user_input}. Missing dependencies: {deps}")
            else:
                ui.info(f"Unknown calculation type: {user_input}")
                print("Available types:", ", ".join(list(self.calc_types) + list(other)))
                ui.info("Type 'list' to see full descriptions")
            stop_if_out_of_step(invalid, prompt, "a calculation type, 'done', 'help' or 'list'")

        if not sequence:
            ui.info("No calculations selected. Using basic optimization.")
            sequence = ["OPT"]

        return sequence

    def _other_kinds(self) -> Dict[str, Dict[str, Any]]:
        """The calculation kinds the configured other codes run and CRYSTAL's list lacks (MD), each named with its
        codes' labels; none without a configured code (configured_codes)."""
        from mace import codes
        from mace.core.calc_types import get_kind
        out: Dict[str, Dict[str, Any]] = {}
        for code in _codes_here(self.work_dir):
            for kind in _code_kinds(code):
                if kind in self.calc_types:
                    continue
                entry = out.setdefault(kind, {"title": get_kind(kind).title, "labels": [], "depends_on": [],
                                              "generates": []})
                entry["labels"].append(codes.entry(code).label)
        for entry in out.values():
            entry["name"] = f"{entry['title']} ({', '.join(entry['labels'])})"
        return out

    def modify_workflow_sequence(self, sequence: List[str]) -> List[str]:
        """Modify an existing workflow sequence"""
        ui.info(f"\nModifying workflow: {' → '.join(sequence)}")

        invalid = 0
        while True:
            ui.info("\nOptions:")
            ui.info("1: Add calculation")
            ui.info("2: Remove calculation")
            ui.info("3: Insert calculation")
            ui.info("4: Show current sequence")
            ui.info("5: Done")

            choice = input("Select option: ").strip()

            if choice == "1":
                # Show available calculation types with smart numbering
                ui.info("\nAvailable calculation types to add:")
                available_types = self._get_available_calc_types(sequence)
                for i, calc_type in enumerate(available_types, 1):
                    base = calc_type.rstrip("0123456789")
                    desc = {
                        "OPT": "Geometry Optimization",
                        "SP": "Single Point Energy",
                        "BAND": "Band Structure",
                        "DOSS": "Density of States",
                        "FREQ": "Vibrational Frequencies",
                        "TRANSPORT": "Transport Properties",
                        "CHARGE+POTENTIAL": "Charge Density & Electrostatic Potential",
                        "ORBITALS": "Orbitals as Molden files",
                        "COOP": "Bonding Populations (COOP/COHP)",
                        "XFAC": "X-ray Structure Factors (XFAC)",
                        "SPOLBP": "Spontaneous Polarization (Berry phase)",
                        "TAU": "Relaxation time from deformation potentials (for TRANSPORT)",
                        **MODULE_STEP_DESCRIPTIONS,
                    }.get(base, base)
                    ui.info(f"  {i}. {calc_type} - {desc}")
                ui.info("\nEnter number or type name directly")

                calc_input = input("\nAdd calculation: ").strip()

                # Handle numeric input
                if calc_input.isdigit():
                    idx = int(calc_input) - 1
                    if 0 <= idx < len(available_types):
                        calc = available_types[idx]
                    else:
                        ui.err("Invalid number")
                        continue
                else:
                    calc = calc_input.upper()

                # Check if it's in the available types list (handles numbered versions like OPT2, SP3)
                if calc in available_types:
                    if self._validate_numbered_calc_addition(sequence, calc):
                        sequence.append(calc)
                        ui.info(f"Added {calc}. Current: {' → '.join(sequence)}")
                    else:
                        ui.err(f"Cannot add {calc} - check dependencies")
                # Handle base calculations (OPT, SP, etc.) - auto-number them
                elif calc in ["OPT", "SP", "BAND", "DOSS", "FREQ", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP", "TAU",
                              *MODULE_STEP_TYPES]:
                    numbered_calc = self._get_next_numbered_calc(sequence, calc)
                    if self._validate_numbered_calc_addition(sequence, numbered_calc):
                        sequence.append(numbered_calc)
                        ui.info(f"Added {numbered_calc}. Current: {' → '.join(sequence)}")
                    else:
                        ui.err(f"Cannot add {numbered_calc} - check dependencies")
                else:
                    ui.info(f"Unknown calculation type: {calc}")

            elif choice == "2":
                if sequence:
                    ui.info(f"\nCurrent sequence: {' → '.join(sequence)}")
                    ui.info("Enter the exact calculation to remove (e.g., OPT2, SP, BAND2):")
                    calc = input("Remove: ").strip().upper()
                    if calc in sequence:
                        sequence.remove(calc)
                        ui.info(f"Removed {calc}. Current: {' → '.join(sequence)}")
                    else:
                        ui.err(f"{calc} not found in sequence")

            elif choice == "3":
                ui.info("\nAvailable calculation types to insert:")
                available_types = self._get_available_calc_types(sequence)
                for calc_type in available_types:
                    ui.info(f"  {calc_type}")

                calc = input("\nInsert calculation type: ").strip().upper()

                # Handle numbered calculations
                if calc in ["OPT", "SP", "BAND", "DOSS", "FREQ", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP", "TAU",
                            *MODULE_STEP_TYPES]:
                    numbered_calc = self._get_next_numbered_calc(sequence, calc)

                    ui.info(f"\nCurrent sequence: {' → '.join(sequence)}")
                    ui.info("Positions:")
                    for i in range(len(sequence) + 1):
                        if i == 0:
                            ui.info(f"  1: Before {sequence[0]}")
                        elif i == len(sequence):
                            ui.info(f"  {i + 1}: After {sequence[-1]}")
                        else:
                            ui.info(f"  {i + 1}: Between {sequence[i - 1]} and {sequence[i]}")

                    pos = input("Insert at position: ").strip()
                    try:
                        pos = int(pos) - 1
                        if 0 <= pos <= len(sequence):
                            if self._validate_numbered_calc_addition(
                                sequence[:pos] + sequence[pos:], numbered_calc
                            ):
                                sequence.insert(pos, numbered_calc)
                                ui.info(f"Inserted {numbered_calc}. Current: {' → '.join(sequence)}")
                            else:
                                ui.err(f"Cannot insert {numbered_calc} at this position - check dependencies")
                    except ValueError:
                        ui.err("Invalid position")

            elif choice == "4":
                self._display_workflow_sequence(sequence)

            elif choice == "5":
                if not sequence:
                    ui.err("\nError: Cannot have empty workflow!")
                    continue
                break
            else:
                invalid += 1
                stop_if_out_of_step(invalid, "Select option", "one of 1-5")
                continue
            invalid = 0

        return sequence

    def _get_available_calc_types(self, current_sequence: List[str]) -> List[str]:
        """Get list of available calculation types with proper numbering"""
        available = []
        base_types = ["OPT", "SP", "BAND", "DOSS", "FREQ", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP", "TAU",
                      *MODULE_STEP_TYPES]

        for base_type in base_types:
            # Count how many of this type already exist
            count = sum(1 for calc in current_sequence if calc.startswith(base_type))

            if count == 0:
                # First instance doesn't need a number
                available.append(base_type)
            else:
                # Subsequent instances need numbers
                available.append(f"{base_type}{count + 1}")

        return available

    def _get_next_numbered_calc(self, sequence: List[str], base_type: str) -> str:
        """Get the next numbered version of a calculation type"""
        # Count existing instances of this base type
        count = 0
        for calc in sequence:
            if (
                calc == base_type
                or calc.startswith(base_type)
                and calc[len(base_type) :].isdigit()
            ):
                count += 1

        if count == 0:
            return base_type
        else:
            return f"{base_type}{count + 1}"

    def _display_workflow_sequence(self, sequence: List[str]):
        """Display the workflow sequence with details"""
        ui.info(f"\nCurrent workflow sequence ({len(sequence)} steps):")
        ui.info("─" * 70)

        if not sequence:
            ui.info("  (Empty workflow)")
            return

        # a kind the table below does not name: the name the step menu gives it (the planner's calculation types,
        # and the kinds another configured code runs: MD as "Molecular dynamics (LAMMPS)"), else the core table's
        from mace.core.calc_types import get_kind
        menu = {t: info["name"] for t, info in self.calc_types.items()}
        menu.update({k: v["name"] for k, v in self._other_kinds().items()})

        # Create visual representation
        for i, calc in enumerate(sequence):
            # Parse calculation type
            base = calc.rstrip("0123456789")
            num = calc[len(base) :] or "1"

            # Get description
            desc = {
                "OPT": "Geometry Optimization",
                "SP": "Single Point Energy",
                "BAND": "Band Structure",
                "DOSS": "Density of States",
                "FREQ": "Vibrational Frequencies",
                **MODULE_STEP_DESCRIPTIONS,
            }.get(base) or menu.get(base)
            if desc is None:
                try:
                    desc = get_kind(base).title
                except (KeyError, ValueError):
                    desc = base

            # Determine source
            if i == 0:
                source = "Input files"
            elif base == "OPT":
                source = f"From step {i}"
            elif base == "SP":
                # Find most recent OPT
                for j in range(i - 1, -1, -1):
                    if sequence[j].startswith("OPT"):
                        source = f"From {sequence[j]} (step {j + 1})"
                        break
                else:
                    source = "From previous step"
            elif base in ["BAND", "DOSS"]:
                # Find most recent SP or OPT
                for j in range(i - 1, -1, -1):
                    if sequence[j].startswith("SP") or sequence[j].startswith("OPT"):
                        source = f"From {sequence[j]} (step {j + 1})"
                        break
                else:
                    source = "From previous step"
            elif base == "FREQ":
                # Find most recent OPT
                for j in range(i - 1, -1, -1):
                    if sequence[j].startswith("OPT"):
                        source = f"From {sequence[j]} (step {j + 1})"
                        break
                else:
                    source = "From previous step"
            elif base in MODULE_STEP_TYPES:
                # the most recent OPT, the most recent SP without one (the engine's choice)
                from mace.workflow.status import parent_index
                j = parent_index(list(sequence), i)
                source = f"From {sequence[j]} (step {j + 1})" if j is not None else "From previous step"
            else:
                source = "From previous step"

            # Print step info
            ui.info(f"  Step {i + 1}: {calc:<8} - {desc:<25} [{source}]")

            if i < len(sequence) - 1:
                ui.info("    ↓")

        ui.info("─" * 70)

    def _validate_numbered_calc_addition(
        self, sequence: List[str], new_calc: str
    ) -> bool:
        """Validate addition of numbered calculation types"""
        # Parse the calculation type
        import re

        match = re.match(r"^([A-Z+]+)(\d*)$", new_calc)
        if not match:
            return False

        base_type = match.group(1)

        # Check dependencies based on base type
        if base_type == "SP":
            # SP can be added at any time (no dependencies)
            return True
        elif base_type in [
                "BAND", "DOSS", "TRANSPORT", "CHARGE", "POTENTIAL", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP"]:
            # BAND/DOSS/TRANSPORT/CHARGE/POTENTIAL/CHARGE+POTENTIAL/ORBITALS/COOP need at least one SP or OPT
            return any(
                calc.startswith("SP") or calc.startswith("OPT") for calc in sequence
            )
        elif base_type == "FREQ":
            # FREQ needs at least one OPT
            return any(calc.startswith("OPT") for calc in sequence)
        elif base_type == "TAU":
            # TAU strains an SP deck
            return any(calc.startswith("SP") for calc in sequence)
        elif base_type in MODULE_STEP_TYPES:
            # opt2d12's modules: at the geometry of an OPT (or an SP) before them
            return any(calc.startswith("OPT") or calc.startswith("SP") for calc in sequence)
        elif base_type == "OPT":
            # OPT can always be added
            return True

        return False

    def validate_calc_addition(
        self, current_sequence: List[str], new_calc: str
    ) -> bool:
        """Validate that a calculation can be added to the sequence"""
        dependencies = self.calc_types[new_calc]["depends_on"]

        for dep in dependencies:
            if dep not in current_sequence:
                return False

        return True

    def show_workflow_help(self):
        """Show workflow design help"""
        ui.info("\nWorkflow Help:")
        ui.info("Common patterns:")
        ui.info("  Basic: OPT")
        ui.info("  Single point: SP")
        ui.info("  Electronic: OPT SP  or  SP BAND DOSS")
        ui.info("  Analysis: OPT SP BAND DOSS")
        ui.info("  Complete: OPT SP BAND DOSS FREQ")
        ui.info("  Transport: OPT SP TRANSPORT")
        ui.info("  Charge analysis: OPT SP CHARGE+POTENTIAL")
        ui.info("  Orbitals: OPT SP ORBITALS")
        ui.info("  Bonding: OPT SP COOP")
        ui.info("  Diffraction: OPT SP XFAC")
        ui.info("  Polarization: OPT SP SPOLBP (with a reference structure's SCF output)")
        ui.info("  Double opt: OPT OPT2 SP")
        ui.info("\nAdvanced patterns:")
        ui.info("  SP-first: SP BAND DOSS")
        ui.info("  Multi-stage: OPT SP BAND DOSS OPT2 OPT3 SP2 BAND2 DOSS2 FREQ")
        ui.info("  Combined analysis: OPT SP BAND DOSS TRANSPORT CHARGE+POTENTIAL")
        ui.info("  Iterative opt: OPT OPT2 OPT3 SP")
        ui.info("  Multiple properties: OPT SP BAND DOSS BAND2 DOSS2")
        ui.info("\nDependencies:")
        for calc, info in self.calc_types.items():
            if info["depends_on"]:
                ui.info(f"  {calc} requires: {', '.join(info['depends_on'])}")
        ui.info("\nNOTE: Numbered calculations (OPT2, SP2, etc.) are automatically assigned")
        ui.info("      when you add multiple calculations of the same type.")

    def configure_workflow_steps(
        self, sequence: List[str], has_cifs: bool
    ) -> Dict[str, Dict[str, Any]]:
        """Configure settings for each workflow step"""
        self._heading("Steps")
        # one question for every step's job resources (S-36); "yes" asks each step's questions as before
        self.resource_questions = yes_no_prompt("Change resources or SLURM options for any step?", "no")

        step_configs = {}
        # the other codes configured here (configured_codes): none, and every question is CRYSTAL's
        others = _codes_here(self.work_dir)
        kinds_of = {code: _code_kinds(code) for code in others}

        for i, calc_type in enumerate(sequence):
            # Parse calc_type to get base type for looking up info
            base_type = calc_type.rstrip("0123456789") or calc_type
            if base_type in self.calc_types:
                calc_name = self.calc_types[base_type]["name"]
            else:
                calc_name = calc_type
            ui.info(f"\nConfiguring {calc_type} ({calc_name}):")

            if others and (i > 0 or base_type not in self.calc_types):
                # "Code for this step": CRYSTAL first (when it runs the kind) and default, then each configured
                # code that runs it; a kind one code runs alone is that code's, also as the first step (MD from
                # the CIFs: F456-209)
                from mace import codes
                from mace.core.run import DEFAULT_CODE
                choices = ([DEFAULT_CODE] if base_type in self.calc_types else []) + \
                    [c for c in others if base_type in kinds_of[c]]
                code = choices[0] if len(choices) == 1 else None
                if len(choices) > 1:
                    from mace.workflow.spec import code_name
                    menu = {str(n): code_name(c) for n, c in enumerate(choices, 1)}
                    code = choices[int(get_user_input(f"  {CODE_QUESTION}", menu, "1")) - 1]
                if code is not None and code != DEFAULT_CODE:
                    ui.info(f"  {codes.entry(code).label} step: its settings, as mace convert --code {code} asks them")
                    step_configs[f"{calc_type}_{i + 1}"] = _other_code_step(code, base_type)
                    self._ask_step_edge(sequence[:i + 1], step_configs)
                    continue

            if (calc_type == "OPT" or calc_type == "SP") and i == 0 and has_cifs:
                ui.info(f"  Using CIF conversion configuration for first {calc_type} step")
                step_configs[f"{calc_type}_1"] = {"source": "cif_conversion"}

            elif (calc_type == "OPT" or calc_type == "SP") and i == 0 and not has_cifs:
                ui.info(f"  Using existing D12 files for first {calc_type} step")
                ui.info("    Settings from D12 files will be used as-is")
                ui.info("    This includes: functional, basis set, tolerances, grid, etc.")
                step_configs[f"{calc_type}_1"] = {"source": "existing_d12"}

            elif calc_type == "OPT2":
                # OPT2 is always configured via CRYSTALOptToD12.py
                config = self.configure_optimization_step(calc_type, i + 1)
                step_configs[f"{calc_type}_{i + 1}"] = config

            elif calc_type == "OPT" and i > 0:
                # a later OPT is OPT2, OPT3, ...; a plain OPT here is CRYSTAL's first OPT after another code's step
                # (MD from the CIFs: F456-209), not a duplicate
                if "OPT" in sequence[:i]:
                    ui.warn(f"  Warning: Found duplicate OPT at position {i + 1}. This should be OPT2.")
                config = self.configure_optimization_step(calc_type, i + 1)
                step_configs[f"{calc_type}_{i + 1}"] = config

            elif calc_type.startswith("OPT") and calc_type[3:].isdigit():
                # Handle OPT3, OPT4, etc.
                config = self.configure_optimization_step(calc_type, i + 1)
                step_configs[f"{calc_type}_{i + 1}"] = config

            elif calc_type == "SP" or (
                calc_type.startswith("SP") and calc_type[2:].isdigit()
            ):
                # Single point calculation (SP, SP2, SP3, etc.)
                config = self.configure_single_point_step(calc_type, i + 1)
                step_configs[f"{calc_type}_{i + 1}"] = config

            elif calc_type.startswith("BAND"):
                # Band structure calculations (BAND, BAND2, etc.)
                config = self.configure_analysis_step("BAND", i + 1)
                step_configs[f"{calc_type}_{i + 1}"] = config

            elif calc_type.startswith("DOSS"):
                # DOS calculations (DOSS, DOSS2, etc.)
                config = self.configure_analysis_step("DOSS", i + 1)
                step_configs[f"{calc_type}_{i + 1}"] = config

            elif calc_type.startswith("FREQ"):
                # Frequency calculations (FREQ, FREQ2, FREQ3, etc.)
                config = self.configure_frequency_step(calc_type, i + 1)
                step_configs[f"{calc_type}_{i + 1}"] = config

            elif calc_type.startswith("TRANSPORT"):
                # Transport calculations (TRANSPORT, TRANSPORT2, etc.)
                config = self.configure_analysis_step("TRANSPORT", i + 1)
                from mace.workflow.tau_step import tau_before
                tau = tau_before(sequence, calc_type)
                if tau:
                    config["relaxation_time"] = "auto"
                    ui.info(f"  Relaxation time (RELAXTIM): from the {tau} step (deformation potentials; "
                            f"10 fs when it cannot be computed)")
                else:
                    ui.info("  (The relaxation time can come from deformation potentials: add a TAU step "
                            "before TRANSPORT.)")
                step_configs[f"{calc_type}_{i + 1}"] = config

            elif calc_type.startswith("TAU"):
                config = self.configure_tau_step(calc_type, i + 1)
                step_configs[f"{calc_type}_{i + 1}"] = config

            elif calc_type.rstrip("0123456789") in MODULE_STEP_TYPES:
                # ELASTIC, EOS, QHA, CPHF: opt2d12's module questions
                config = self.configure_module_step(calc_type, i + 1)
                step_configs[f"{calc_type}_{i + 1}"] = config

            elif base_type in ("CHARGE", "POTENTIAL"):
                # CHARGE or POTENTIAL alone: opt2d3's own defaults where the level asks nothing more
                from mace.run_mace import _get_basic_d3_config_for_quick_start
                config = self.configure_analysis_step(base_type, i + 1)
                if config.get("d3_config_mode") in ("basic", "advanced"):
                    config["d3_config"] = {**_get_basic_d3_config_for_quick_start(base_type),
                                           **(config.get("d3_config") or {})}
                step_configs[f"{calc_type}_{i + 1}"] = config

            elif calc_type.startswith("CHARGE+POTENTIAL"):
                # Charge+Potential calculations
                config = self.configure_analysis_step("CHARGE+POTENTIAL", i + 1)
                step_configs[f"{calc_type}_{i + 1}"] = config

            elif calc_type.startswith("ORBITALS"):
                # Orbitals as Molden files (ORBITALS, ORBITALS2, etc.)
                config = self.configure_analysis_step("ORBITALS", i + 1)
                step_configs[f"{calc_type}_{i + 1}"] = config

            elif calc_type.startswith("COOP"):
                # Bonding populations (COOP, COOP2, etc.)
                config = self.configure_analysis_step("COOP", i + 1)
                step_configs[f"{calc_type}_{i + 1}"] = config

            elif calc_type.startswith("XFAC"):
                # X-ray structure factors (XFAC, XFAC2, etc.)
                config = self.configure_analysis_step("XFAC", i + 1)
                step_configs[f"{calc_type}_{i + 1}"] = config

            elif calc_type.startswith("SPOLBP"):
                # spontaneous polarization (SPOLBP, SPOLBP2, etc.): its reference is asked at every level
                config = self.configure_analysis_step("SPOLBP", i + 1)
                step_configs[f"{calc_type}_{i + 1}"] = config

            if base_type == "OPT" and i > 0 and \
                    step_configs[f"{calc_type}_{i + 1}"].get("customization_level") in (1, 2):
                cif_config = getattr(self, "auto_cif_config", None)
                _ask_later_opt_rows(step_configs[f"{calc_type}_{i + 1}"],
                                    _planned_opt(sequence, step_configs, cif_config, i),
                                    _rows_kind(_plan_kinds(getattr(self, "cif_files", None) or (), cif_config))
                                    if cif_config else None)

            # Configure SLURM scripts for this step
            slurm_config = self.configure_slurm_scripts(calc_type, i + 1)
            step_configs[f"{calc_type}_{i + 1}"]["slurm_config"] = slurm_config
            self._ask_step_edge(sequence[:i + 1], step_configs)

        return step_configs

    def _ask_step_edge(self, seq: List[str], cfgs: Dict[str, Any]) -> None:
        """mace workflow --interactive: the edge into the step just configured, checked (spec.edge_verdicts on the
        steps so far) and its questions asked now, after the step's own; plan_edge_answers checks the whole chain
        after the last step and asks only what is new there (the OPT put before a FREQ), and says a refused edge."""
        inputs = getattr(self, "edge_inputs", None)
        if inputs is None or len(seq) < 2 or not any(isinstance(c, dict) and c.get("code") for c in cfgs.values()):
            return
        from mace.workflow import spec as S
        key = f"{seq[-1]}_{len(seq)}"
        spec = _edge_spec(seq, cfgs, *inputs, getattr(self, "auto_cif_config", None))
        e = S.edge_verdicts(spec).get(key)
        if e is None or e["verdict"].status == "refused":
            return
        _ask_edge(key, e, cfgs, spec)
        self.edges_asked.add(id(cfgs[key]))

    def configure_module_step(self, calc_type: str, step_num: int) -> Dict[str, Any]:
        """An ELASTIC, EOS, QHA or CPHF step: opt2d12's module deck
        (CRYSTALOptToD12 with the step's "elastic_settings") at the geometry
        and method of the OPT before it (the SP's without one). The questions
        are opt2d12's own (d12_calc_elastic.configure_elastic); blank answers
        keep CRYSTAL's defaults."""
        from mace.codes.crystal.d12 import d12_calc_elastic as E
        base = calc_type.rstrip("0123456789") or calc_type
        ui.info(f"  {MODULE_STEP_DESCRIPTIONS.get(base, base)} ({base}): one deck per structure, written by")
        ui.info("  mace opt2d12 from the OPT before it (the SP's without one): its geometry, functional, basis set")
        ui.info(f"  and SCF settings, with SCF TOLDEE at least {E.QHA_TOLDEE if base == 'QHA' else E.MODULE_TOLDEE} "
                f"and SCF MAXCYCLE at least 200. Nothing is built from it.")
        invalid = 0
        while True:
            try:
                settings = E.configure_elastic(base, "CRYSTAL", ask=lambda p: read_answer("    " + p))
                break
            except E.ElasticSettingsError as e:
                ui.err(f"    {e}")
                invalid += 1
                stop_if_out_of_step(invalid, f"{base} settings", f"values {base} takes")
        return {
            "calculation_type": base,
            "source": "CRYSTALOptToD12.py",
            "inherit_settings": True,
            "elastic_settings": settings,
        }

    def configure_tau_step(self, calc_type: str, step_num: int) -> Dict[str, Any]:
        """The TAU step: strained single points of the SP, fitted to the
        relaxation time of the TRANSPORT step after it (tau_step.py)."""
        from mace.workflow.tau_step import TauOptionError, check_options
        opts = check_options({})
        ui.info("  Strained single points of the SP (4 per axis, the axes from the symmetry: one for a cubic")
        ui.info("  crystal), fitted to the deformation potential E1 and the elastic constant C; the masses come")
        ui.info("  from the workflow's BAND and DOSS runs. TRANSPORT then runs with RELAXTIM = tau (10 fs when")
        ui.info("  tau cannot be computed: a metal, failed runs, no mass; the reason is recorded).")
        if yes_no_prompt("  Change the relaxation-time settings?", "no"):
            ans = {"carrier": get_user_input("  Carrier", {"1": "auto", "2": "electron", "3": "hole"}, "1")}
            ans["carrier"] = {"1": "auto", "2": "electron", "3": "hole"}.get(ans["carrier"], ans["carrier"])
            for key, prompt in (("m_star", "  Effective mass m* in m_e (auto: from BAND/DOSS) [auto]: "),
                                ("axes", "  Axes to strain, e.g. x z (auto: from the symmetry) [auto]: ")):
                v = read_answer(prompt).strip()
                if v and v.lower() != "auto":
                    ans[key] = v
            ans["strict"] = yes_no_prompt("  Hold TRANSPORT when tau falls back or the fit is poor?", "no")
            try:
                opts = check_options(ans)
            except TauOptionError as e:
                ui.err(f"  {e}; the defaults are used")
        return {"calculation_type": "TAU", "source": "mace.transport.strain", "tau": opts}

    def configure_optimization_step(
        self, calc_type: str, step_num: int
    ) -> Dict[str, Any]:
        """Configure optimization calculation step"""
        ui.info(f"  Configuring {calc_type} step {step_num}")

        ui.info(f"    Choose {calc_type} customization level:")
        ui.info(f"      0: Inherit everything from the previous step (default)")
        ui.info(f"         - Optimization type and OPTGEOM convergence of the previous OPT")
        ui.info(f"           (Standard, {describe_opt_preset('1')}, when it has none)")
        ui.info(f"         - Method/basis/SCF settings: inherited from previous step")
        ui.info(f"      1: Basic (optimization type + tolerances)")
        ui.info(f"         - Configure: what is optimized (FULLOPTG cell and atoms, ATOMONLY atoms only, "
                f"CELLONLY cell only), convergence level")
        ui.info(f"         - Time impact: Can reduce optimization time by 30-50%")
        ui.info(f"      2: Advanced (method + basis set modifications)")
        ui.info(f"         - Configure: Change functional/basis from initial calculation")
        ui.info(f"         - Use case: Re-optimize with better method")
        ui.info(f"      3: Expert (every opt2d12 question)")
        ui.info(f"         - Configure: All CRYSTAL keywords interactively")
        ui.info(f"         - Use case: Complex optimizations, constraints, special settings")

        level = _ask_level(range(0, 4), 0, "    ")

        if level == 0:
            # Inherit the previous step's settings, OPTGEOM included: no
            # optimization type or settings, so the parent's are kept.
            config = {
                "calculation_type": "OPT",
                "source": "CRYSTALOptToD12.py",
                "inherit_settings": True,
                "customization_level": 0,
            }
            ui.info(f"\n    Using default {calc_type} configuration")
        else:
            # Get detailed configuration for levels 1-3
            config = {
                "calculation_type": "OPT",
                "source": "CRYSTALOptToD12.py",
                "customization_level": level,
            }
            
            if level == 1:
                # Basic configuration: optimization type and tolerances
                config.update(self._get_basic_opt_config())
            elif level == 2:
                # Advanced configuration: method/basis modifications
                config.update(self._get_advanced_opt_config())
            elif level == 3:
                # Expert configuration: full interactive setup
                config.update(_expert_or_stop(self._get_expert_opt_config(calc_type, step_num), calc_type, step_num))

            # Show summary of selected configuration
            if config.get("customization_level") == 1:
                ui.info(f"\n    {calc_type} configuration summary:")
                opt_type = config.get("optimization_type")
                ui.info(f"      - Type: {describe_opt_type(opt_type) if opt_type else 'inherited from the previous OPT'}")
                opt_settings = config.get("optimization_settings")
                if opt_settings:
                    ui.info(f"      - TOLDEG: {opt_settings['TOLDEG']:.1E}")
                    ui.info(f"      - TOLDEX: {opt_settings['TOLDEX']:.1E}")
                    ui.info(f"      - TOLDEE: {opt_settings['TOLDEE']}")
                    ui.info(f"      - MAXCYCLE: {opt_settings['MAXCYCLE']}")
                else:
                    ui.info("      - Convergence: inherited from the previous OPT")
                if config.get("custom_tolerances"):
                    tol = config["custom_tolerances"]
                    if tol.get("TOLINTEG"):
                        ui.info(f"      - TOLINTEG: {tol['TOLINTEG']}")
                    if tol.get("TOLDEE"):
                        ui.info(f"      - SCF TOLDEE: {tol['TOLDEE']}")

        return config

    def configure_single_point_step(
        self, calc_type: str = "SP", step_num: int = 2
    ) -> Dict[str, Any]:
        """Configure single point calculation with customization levels"""
        ui.info(f"  Configuring {calc_type} calculation")

        ui.info("    Choose SP customization level:")
        ui.info("      0: Inherit all settings from the previous OPT (default)")
        ui.info("         - Best for: Energy comparison at same level of theory")
        ui.info("      1: Basic (modify method/basis set)")
        ui.info("         - Best for: Testing different functionals/basis sets")
        ui.info("         - Example: OPT with PBE → SP with B3LYP for better energies")
        ui.info("      2: Advanced (detailed SCF/convergence settings)")
        ui.info("         - Best for: Difficult convergence, custom requirements")
        ui.info("      3: Expert (every opt2d12 question)")
        ui.info("         - Best for: Complete control over all parameters")
        ui.info("      4: Spin-orbit coupling (two-component SOC single point)")
        ui.info("         - Inherits all settings, adds SOC (needs an ECP basis set)")

        level = _ask_level(range(0, 5), 0, "    ")

        config = {
            "calculation_type": "SP",
            "source": "CRYSTALOptToD12.py",
            "customization_level": level,
        }

        if level == 4:
            # Everything inherited, as level 0, plus "soc": true for the deck
            # writer (Crystal_d12/soc_ecp.py).
            config["inherit_settings"] = True
            config["soc"] = True
            ui.info(f"    {calc_type}: two-component SCF with spin-orbit coupling. The deck is")
            ui.info("    refused unless every ECP is a spin-orbit ECP's scalar part;")
            ui.info("    later OPT, FREQ, TRANSPORT, CHARGE+POTENTIAL and ORBITALS steps")
            ui.info("    cannot start from a SOC run (manual pp. 166, 183; CRYSTAL23")
            ui.info("    crashes on ORBITALS in 2c).")
        elif level == 0:
            # Default: inherit all settings
            config["inherit_settings"] = True
        elif level == 1:
            # Basic: method/basis modifications
            config.update(self._get_basic_sp_config())
        elif level == 2:
            # Advanced: detailed settings
            config.update(self._get_advanced_sp_config())
        elif level == 3:
            # Expert: full customization
            config.update(_expert_or_stop(self._get_expert_sp_config(calc_type, step_num), calc_type, step_num))

        return config

    def _get_basic_sp_config(self) -> Dict[str, Any]:
        """Get basic SP configuration"""
        ui.info("\n    Basic SP Setup:")
        ui.info("    (Single point calculation with modified method/basis)")

        config = {"inherit_geometry": True, "inherit_settings": False}

        # Method modifications - streamlined
        config["method_modifications"] = self._get_method_modifications()

        # Basis set modifications - streamlined
        config["basis_modifications"] = self._get_basis_modifications()

        # Ask about tight convergence
        ui.info("\n    Convergence settings for single point energy:")
        ui.info("      Standard: Good for energy differences (~0.001 Ha accuracy)")
        ui.info("      Tight: Required for accurate absolute energies (~0.00001 Ha)")
        ui.info("      Resource impact of tight convergence:")
        ui.info("        - Time: +20-50% more SCF iterations")
        ui.info("        - Memory: No significant change")
        ui.info("        - Use for: Benchmark calculations, basis set comparisons")

        ui.info("      SCF convergence level:")
        ui.info("        0: Keep the previous step's tolerances (default)")
        for key, level in PLANNER_LEVELS.items():
            ui.info(f"        {key}: {self._level_name(SCF_TOLERANCE_PRESETS, level)} - "
                    f"{describe_scf_preset(level, 'SP')}")
        choice = self._ask_convergence_level(
            "      Choose convergence level (0-4) [0]: ", PLANNER_LEVELS,
            "'Use tight convergence?'", "3",
            f"{SCF_TOLERANCE_PRESETS['3']['name']} ({describe_scf_preset('3')})",
            "0", "0 (keep the previous step's tolerances)")
        if choice in PLANNER_LEVELS:
            level = PLANNER_LEVELS[choice]
            ui.info(f"      Using {SCF_TOLERANCE_PRESETS[level]['name']} convergence: "
                    f"{describe_scf_preset(level, 'SP')}")
            config["tolerance_modifications"] = {"custom_tolerances": scf_tolerances(level, "SP")}

        return config

    def _get_advanced_sp_config(self) -> Dict[str, Any]:
        """Get advanced SP configuration"""
        config = self._get_basic_sp_config()

        ui.info("\n    Advanced SP Setup:")

        # SCF modifications
        modify_scf = yes_no_prompt("    Modify SCF convergence settings?", "no")
        if modify_scf:
            config["scf_modifications"] = self._get_scf_modifications()

        # Grid modifications
        modify_grid = yes_no_prompt("    Modify DFT integration grid?", "no")
        if modify_grid:
            method = config.get("method_modifications") or {}
            config["grid_modifications"] = self._get_grid_modifications(
                method.get("new_functional") or method.get("custom_functional"))

        self._ask_step_spin(config)
        self._ask_step_ppan(config)
        self._ask_step_kpoints(config)
        return config

    def _get_expert_sp_config(self, calc_type: str, step_num: int) -> Dict[str, Any]:
        """Get expert SP configuration"""
        ui.info(f"\n    Expert {calc_type} Setup:")

        # Skip individual vs shared question for initial step (D12s already have settings)
        if step_num == 1:
            ui.info("    Initial step - modifying existing D12 settings")
        else:
            # Ask if user wants per-material configs (to preserve symmetry)
            ui.info("    Material Configuration Strategy:")
            print("")
            ui.info("    1. Individual material handling (STRONGLY RECOMMENDED)")
            ui.info("       Process: Interactive setup (1x) → Automatic per-material optimization")
            ui.info("       Preserves: Symmetry, k-points, cell parameters, origin settings")
            ui.info("       Generates: Unique configuration file per material")
            print("       ")
            ui.info("    2. Batch uniform handling (USE WITH CAUTION)")
            ui.info("       Process: Interactive setup (1x) → Same config for all")
            ui.warn("       WARNING: Forces all materials to use first material's symmetry")
            ui.info("       Risk: Incorrect k-points, wrong space groups, failed calculations")

            config_choice = (
                input("    Choose configuration mode (1/2) [1]: ").strip() or "1"
            )

            if config_choice == "1":
                return self._get_per_material_expert_config(calc_type, step_num)

        # Copy required scripts early so we can use them
        self._copy_required_scripts_for_expert_mode()

        # Try to find a real D12 file from previous steps or current directory
        real_d12 = None
        
        # Search for D12 files in likely locations
        search_patterns = [
            f"workflow_outputs/*/step_{step_num-1:03d}_*/*/*.d12",
            f"workflow_inputs/step_{step_num:03d}_*/*.d12",
            "*.d12",
        ]
        
        for pattern in search_patterns:
            found_files = list(self.work_dir.glob(pattern))
            if found_files:
                real_d12 = found_files[0]
                ui.info(f"    Found D12 file for configuration: {real_d12.name}")
                break
                
        # Run CRYSTALOptToD12.py interactively NOW during planning
        expert_config = self._run_interactive_crystal_opt_config("SP", real_d12)

        if expert_config:
            ui.ok(f"    Expert SP configuration completed successfully")
            return expert_config
        else:
            ui.err(f"    Expert SP configuration failed, falling back to advanced mode")
            return self._get_advanced_sp_config()

    def _get_basis_modifications(self) -> Dict[str, Any]:
        """Get basis set modification settings"""
        modifications = {}

        ui.info("\n      Select basis set (will inherit from previous if unchanged):")
        ui.info("        1: Keep current basis set")
        ui.info("        2: POB-TZVP-REV2 (high quality triple-zeta, recommended)")
        ui.info("        3: POB-TZVP (standard triple-zeta)")
        ui.info("        4: def2-TZVP (alternative triple-zeta)")
        ui.info("        5: POB-DZVP-REV2 (double-zeta, faster)")
        ui.info("        6: STO-3G (minimal, very fast)")
        ui.info("        7: Custom basis set")
        # MACE's bundled external libraries (explicit basis input, as a SOC deck needs); a later step
        # may switch between internal and external sets in either direction
        ui.info("        8: TZVP-REV2 external (MACE's bundled full.basis.triplezeta)")
        ui.info("        9: DZVP-REV2 external (MACE's bundled full.basis.doublezeta)")

        invalid = 0
        while True:
            basis_choice = input("      Choose basis set (1-9) [1]: ").strip() or "1"
            if basis_choice in ["1", "2", "3", "4", "5", "6", "7", "8", "9"]:
                break
            invalid += 1
            stop_if_out_of_step(invalid, "Choose basis set (1-9)", "a number from 1 to 9")
            ui.info("      Please enter a number from 1 to 9")

        if basis_choice == "1":
            modifications["inherit_basis"] = True
        elif basis_choice in ("8", "9"):
            modifications["new_basis"] = {"8": "full.basis.triplezeta", "9": "full.basis.doublezeta"}[basis_choice]
            modifications["basis_set_type"] = "EXTERNAL"
        else:
            basis_map = {
                "2": "POB-TZVP-REV2",
                "3": "POB-TZVP",
                "4": "def2-TZVP",
                "5": "POB-DZVP-REV2",
                "6": "STO-3G",
            }

            if basis_choice == "7":
                custom_basis = input("      Enter custom basis set name: ").strip()
                if custom_basis:
                    modifications["new_basis"] = custom_basis
            else:
                modifications["new_basis"] = basis_map[basis_choice]

        return modifications

    def _get_scf_modifications(self) -> Dict[str, Any]:
        """Get SCF modification settings"""
        modifications = {}

        # The step's scf_modifications (d12_constants.SCF_MODIFICATION_KEYS): a blank answer keeps the
        # parent's value for each structure. Each answer is checked as the deck writer checks it
        # (check_scf_modifications), so FMIXING 150 or TOLDEE 0 is asked again here instead of
        # stopping the step's deck when the workflow reaches it.
        from mace.workflow.spec import _d12_constants
        C = _d12_constants()

        def ask(key: str, prompt: str) -> None:
            invalid = 0
            while True:
                answer = input(prompt).strip()
                if not answer:
                    return
                try:
                    modifications.update(C.check_scf_modifications({key: answer}))
                    return
                except ValueError as exc:
                    invalid += 1
                    stop_if_out_of_step(invalid, prompt, f"a valid {key} or blank")
                    ui.err(f"      {exc}; enter another value or leave it blank")

        # TOLDEE
        ui.info("\n      SCF convergence threshold (TOLDEE):")
        ui.info("        Blank keeps the parent step's value")
        ui.info("        Common values: 7 (standard), 8 (tighter), 9 (very tight), 10+ (ultra-tight)")
        ask("TOLDEE", "      New TOLDEE value [keep current]: ")

        # MAXCYCLE
        ui.info("\n      SCF cycle limit (MAXCYCLE):")
        ui.info("        Blank keeps the parent step's value (a FREQ step's is at least 200)")
        ask("MAXCYCLE", "      New MAXCYCLE value [keep current]: ")

        # FMIXING
        ui.info("\n      SCF mixing factor (FMIXING):")
        ui.info("        Blank keeps the parent step's value")
        ui.info("        Common values: 30 (standard), 20 (more stable), 50 (aggressive)")
        ask("FMIXING", "      New FMIXING value [keep current]: ")

        # The mixing method
        method = input("      SCF mixing method (DIIS, BROYDEN, ANDERSON) [keep current]: ").strip().upper()
        if method in ("DIIS", "BROYDEN", "ANDERSON"):
            modifications["METHOD"] = method
        elif method:
            ui.err("      Not DIIS, BROYDEN or ANDERSON, keeping current")

        return modifications

    def _ask_step_spin(self, config: Dict[str, Any], indent: str = "    ") -> None:
        """The step's spin polarization (scf_modifications SPIN): blank keeps the parent step's for each
        structure; a change starts the step from a fresh SCF guess (CRYSTAL cannot restart from a
        wavefunction of the other spin treatment)."""
        ui.info(f"\n{indent}Spin polarization for this step:")
        ui.info(f"{indent}  Blank keeps the parent step's (MACE's default is spin-polarized)")
        ui.info(f"{indent}  A change starts the step from a fresh SCF guess, not the parent's wavefunction")
        invalid = 0
        while True:
            answer = input(f"{indent}Spin-polarized (y), closed shell (n) [keep current]: ").strip().lower()
            if answer in ("", "y", "yes", "n", "no"):
                break
            invalid += 1
            stop_if_out_of_step(invalid, "Spin-polarized (y), closed shell (n)", "y, n or blank")
            ui.info(f"{indent}Please enter y, n or leave it blank")
        if answer:
            mods = config.get("scf_modifications")
            if not isinstance(mods, dict):
                mods = config["scf_modifications"] = {}
            mods["SPIN"] = answer.startswith("y")
            if not mods["SPIN"]:
                mods.pop("SPINLOCK", None)

    def _ask_step_ppan(self, config: Dict[str, Any], indent: str = "    ") -> None:
        """The step's PPAN (scf_modifications PPAN): blank keeps the parent step's (yes unless the step it is
        built from turned it off: propagate_step_ppan); no leaves the Mulliken population analysis out of
        this step's deck and of the steps built from it."""
        ui.info(f"\n{indent}Mulliken population analysis (PPAN) for this step:")
        ui.info(f"{indent}  Blank keeps the parent step's (MACE's default writes PPAN)")
        invalid = 0
        while True:
            answer = input(f"{indent}Enable PPAN (Mulliken population analysis)? (y/n) "
                           f"[keep current]: ").strip().lower()
            if answer in ("", "y", "yes", "n", "no"):
                break
            invalid += 1
            stop_if_out_of_step(invalid, "Enable PPAN (Mulliken population analysis)? (y/n)", "y, n or blank")
            ui.info(f"{indent}Please enter y, n or leave it blank")
        if answer:
            mods = config.get("scf_modifications")
            if not isinstance(mods, dict):
                mods = config["scf_modifications"] = {}
            mods["PPAN"] = answer.startswith("y")

    def _ask_step_kpoints(self, config: Dict[str, Any], indent: str = "    ") -> None:
        """The step's k-point mesh (kpoint_modifications): blank keeps the parent step's SHRINK for each
        structure; a mesh is CRYSTAL's SHRINK record, "auto" MACE's density rule from each structure's cell.
        A changed mesh keeps the GUESSP restart (the manual lets computational conditions change)."""
        from mace.workflow.spec import _d12_constants
        C = _d12_constants()
        ui.info(f"\n{indent}k-point mesh (SHRINK) for this step:")
        ui.info(f"{indent}  Blank keeps the parent step's mesh for each structure")
        ui.info(f"{indent}  IS ISP (8 16), per axis IS1 IS2 IS3 (8 8 4; a slab's third is 1, a polymer's")
        ui.info(f"{indent}  second and third), or auto (MACE's mesh from each structure's cell)")
        invalid = 0
        while True:
            answer = input(f"{indent}k-point mesh [keep current]: ").strip()
            mesh = C.k_mesh_text(answer) if answer else None
            if not answer or mesh:
                break
            invalid += 1
            stop_if_out_of_step(invalid, "k-point mesh", "1 to 3 whole numbers, auto or blank")
            ui.info(f"{indent}Please enter 1 to 3 whole numbers (8 16 or 8 8 4), auto, or leave it blank")
        if mesh:
            config["kpoint_modifications"] = {"new_k_points": mesh}

    def _get_grid_modifications(self, functional: Optional[str] = None) -> Dict[str, Any]:
        """Get DFT grid modification settings. ``functional`` is the step's own new functional, if any: a
        grid coarser than XLGRID for HSEsol-3c gets d12_constants.grid_warning's warning here, at plan
        time, as well as when opt2d12 writes the deck."""
        modifications = {}

        ui.info("\n      DFT integration grid (accuracy vs speed):")
        ui.info("        Current: the previous step's grid; DEFAULT = CRYSTAL's own grid for the functional")
        ui.info("        1: Keep the previous step's grid [default]")
        print("        2: XLGRID - Extra large grid (75,974 points/atom)")
        ui.info("        3: XXLGRID - Extra extra large (99,1454 points/atom)")
        ui.info("        4: LGRID - Large grid (75,434 points/atom)")
        ui.info("        5: DEFAULT - CRYSTAL's own grid for the functional (no grid keyword; "
                "XXXLGRID for meta-GGAs, HUGEGRID for SCAN-based)")
        ui.info("        6: OLDGRID - Legacy grid from CRYSTAL09 (55,434 points/atom)")
        ui.info("        7: XXXLGRID - Ultra large (150,1454 points/atom) for high accuracy")
        ui.info("        8: HUGEGRID - Huge grid (300,1454 points/atom) for SCAN functional")

        invalid = 0
        while True:
            grid_choice = input("      Choose grid (1-8) [1]: ").strip() or "1"
            if grid_choice in ["1", "2", "3", "4", "5", "6", "7", "8"]:
                break
            invalid += 1
            stop_if_out_of_step(invalid, "Choose grid (1-8)", "a number from 1 to 8")
            ui.info("      Please enter a number from 1 to 8")

        if grid_choice != "1":
            grid_map = {
                "2": "XLGRID",
                "3": "XXLGRID",
                "4": "LGRID",
                "5": "DEFAULT",
                "6": "OLDGRID",
                "7": "XXXLGRID",
                "8": "HUGEGRID",
            }
            modifications["new_grid"] = grid_map[grid_choice]
            if functional:
                from mace.workflow.spec import _d12_constants
                warning = _d12_constants().grid_warning(functional, modifications["new_grid"])
                if warning:
                    ui.warn(f"      Warning: {warning}")

        return modifications

    def configure_analysis_step(self, calc_type: str, step_num: int = None) -> Dict[str, Any]:
        """Configure D3 property calculations (BAND, DOSS, TRANSPORT, CHARGE, POTENTIAL)"""
        ui.info(f"  Configuring {calc_type} calculation")
        
        # All D3 calculations now use CRYSTALOptToD3.py
        config = {
            "calculation_type": calc_type,
            "source": "CRYSTALOptToD3.py",
            "requires_wavefunction": True,
            "d3_calculation": True,  # Flag to indicate this is a D3 calculation
        }
        
        # Ask for customization level
        ui.info(f"\n  {calc_type} Calculation Customization Level:")
        ui.info("    1. Basic (default)")
        ui.info("    2. Advanced (customize key parameters)")
        ui.info("    3. Expert (every opt2d3 question)")

        level = _ask_level(range(1, 4), 1, "\n  ")

        if level == 1:
            # Basic - use default configurations
            config["d3_config_mode"] = "basic"
            config["d3_config"] = self._get_basic_d3_config(calc_type)
            
        elif level == 2:
            # Advanced - customize key parameters
            config["d3_config_mode"] = "advanced"
            config["d3_config"] = self._get_advanced_d3_config(calc_type)

        else:
            # Expert - full interactive configuration
            config["d3_config_mode"] = "expert"
            config["expert_mode"] = True
            config["interactive_setup"] = True
            ui.info("\n  Expert mode: Full interactive configuration")
            
            # Ask whether to create individual configs per material
            ui.info("\n  Expert Setup:")
            ui.info("  Material Configuration Strategy:")
            print("")
            ui.info("  1. Individual material handling (STRONGLY RECOMMENDED)")
            ui.info("     Process: Interactive setup (1x) → Automatic per-material optimization")
            ui.info("     Preserves: Symmetry, k-points, cell parameters, origin settings")
            ui.info("     Generates: Unique configuration file per material")
            print("     ")
            ui.info("  2. Batch uniform handling (USE WITH CAUTION)")
            ui.info("     Process: Interactive setup (1x) → Same config for all")
            ui.warn("     WARNING: Forces all materials to use first material's symmetry")
            ui.info("     Risk: Incorrect k-points, wrong space groups, failed calculations")
            
            config_mode = input("  Choose configuration mode (1/2) [1]: ").strip() or "1"
            
            if config_mode == "1":
                # Individual configs per material
                config["per_material_config"] = True
                ui.info("\n  Individual configuration mode selected")
                
                # Create per-material expert configurations immediately
                per_material_config = self._get_per_material_expert_d3_config(calc_type, step_num)
                if per_material_config:
                    ui.ok(f"  Per-material {calc_type} configurations created successfully")
                    config.update(per_material_config)
                else:
                    ui.err(f"  Per-material {calc_type} configuration failed, falling back to basic mode")
                    config["d3_config_mode"] = "basic"
                    config["d3_config"] = self._get_basic_d3_config(calc_type)
            else:
                # Single config for all materials
                config["per_material_config"] = False
                ui.info("\n  Shared configuration mode selected")
                ui.info("  Preparing to launch interactive configuration...")
                
                # Run CRYSTALOptToD3.py interactively NOW during planning
                expert_config = self._run_interactive_d3_config(calc_type, step_num)
                if expert_config:
                    ui.ok(f"  Expert {calc_type} configuration completed successfully")
                    config.update(expert_config)
                else:
                    ui.err(f"  Expert {calc_type} configuration failed, falling back to basic mode")
                    config["d3_config_mode"] = "basic"
                    config["d3_config"] = self._get_basic_d3_config(calc_type)

        if level in (1, 2) and calc_type == "SPOLBP":
            # Basic and Advanced ask SPOLBP's reference here; Expert's opt2d3 session asks it itself
            config["d3_config"]["reference"] = self._ask_spolbp_reference()

        return config
    
    def _get_basic_d3_config(self, calc_type: str) -> Dict[str, Any]:
        """Get basic D3 configuration with sensible defaults"""
        configs = {
            # opt2d3's answers when Enter is pressed through it
            "BAND": opt2d3_default_band_config(),
            "DOSS": opt2d3_default_doss_config(),
            "TRANSPORT": opt2d3_default_transport_config(),
            "CHARGE+POTENTIAL": {
                "calculation_type": "CHARGE+POTENTIAL",
                "charge_config": {
                    "type": "ECH3",
                    "n_points": 100,
                    "scale": 3,
                    "use_range": False
                },
                "potential_config": {
                    "type": "POT3",
                    "n_points": 100,
                    "scale": 3,
                    "use_range": False
                }
            },
            # opt2d3's answer when Enter is pressed: the band-edge k points
            "ORBITALS": {
                "calculation_type": "ORBITALS",
                "kmesh": "band_edges"
            },
            # opt2d3's answers when Enter is pressed: both quantities of the bonded pairs
            "COOP": opt2d3_default_coop_config(),
            "XFAC": opt2d3_default_xfac_config(),
            "SPOLBP": opt2d3_default_spolbp_config()
        }
        
        config = configs.get(calc_type, {})
        ui.info(f"\n  Using basic {calc_type} configuration:")
        
        if calc_type == "BAND":
            ui.info("    - Automatic SeeK-path k-path (the cell's full path, as k-point vectors)")
            ui.info("    - All available bands included")
            ui.info("    - 1000 k points along the path (opt2d3's defaults)")
            
        elif calc_type == "DOSS":
            ui.info("    - DOS projected on each element's orbital types, with element totals")
            ui.info("    - All bands at the Standard energy step (0.02 eV; 1000-20000 points) (opt2d3's defaults)")
            
        elif calc_type == "TRANSPORT":
            ui.info("    - Chemical potential range: -2 to +2 eV relative to Fermi")
            ui.info("    - Temperature range: 100-800 K")
            ui.info("    - Constant relaxation time: 10 fs")
            
        elif calc_type == "CHARGE+POTENTIAL":
            ui.info("    - 3D charge density and electrostatic potential grids")
            ui.info("    - 100x100x100 grid points")
            ui.info("    - Gaussian-compatible output format (cube files)")

        elif calc_type == "ORBITALS":
            ui.info("    - Every orbital, as Molden files")
            ui.info("    - k points: Γ and the real k points of the band edges")
            ui.info("      (NEWK IS 1, or IS 2 when an edge is off Γ; a molecule has none)")

        elif calc_type == "COOP":
            ui.info("    - COOP and COHP of the symmetry-distinct bonded pairs (at most 12)")
            ui.info("    - The valence bands and the conduction bands above them, by band index")
            ui.info("    - One energy point per 0.02 eV, NPOL 14 (opt2d3's defaults)")

        elif calc_type == "XFAC":
            ui.info("    - The structure factors of every reflection of the pattern's range (5-90° at Cu Kα)")
            ui.info("    - Miller indices of the conventional cell, the SCF density; no XRDSPEC")

        elif calc_type == "SPOLBP":
            ui.info("    - NEWK + POLARI on the reference and on the structure, the parents' mesh (IS at least 4)")
            ui.info("    - then SPOLBP: the polarization and its quantum (CRYSTAL23 manual pp. 361-362)")
            
        return config
    
    def _ask_spolbp_reference(self) -> Optional[str]:
        """SPOLBP's reference structure: an SCF output with its .f9 beside it, stored as an absolute path (MACE never
        invents one; without one the step is refused when it is written)."""
        from mace.codes.crystal.d3.d3_interactive import SPOLBP_REFERENCE_QUESTION
        raw = read_answer(f"  {SPOLBP_REFERENCE_QUESTION}: ").strip()
        if not raw:
            ui.warn("  No reference given: the SPOLBP step is refused when it is written; set the step's reference "
                    "in the plan file.")
            return None
        path = Path(raw).expanduser()
        if not path.is_file():
            ui.warn(f"  {raw} is not a file here: it is kept as given (absolute, or relative to the plan file).")
            return raw
        return str(path.resolve())

    def _get_advanced_d3_config(self, calc_type: str) -> Dict[str, Any]:
        """Get advanced D3 configuration with user customization"""
        config = {"calculation_type": calc_type}
        
        if calc_type == "BAND":
            ui.info("\n  Advanced BAND configuration:")
            
            # Path configuration
            ui.info("\n  K-point path:")
            ui.info("    1. Automatic (SeeK-path based on space group)")
            ui.info("    2. Custom path specification")
            
            path_choice = self._ask_menu_choice("  Select path option [1]: ", ["1", "2"], "1")
            
            if path_choice == "1":
                config["path"] = "auto"
                config["auto_path"] = True
                
                # Path format selection
                ui.info("\n  Path format for automatic k-path:")
                ui.info("    1. High-symmetry labels (CRYSTAL-compatible subset)")
                ui.info("    2. K-point vectors (fractional coordinates)")
                ui.info("    3. Literature path with vectors (comprehensive)")
                ui.info("    4. SeeK-path full paths (extended Bravais lattice notation)")
                
                ui.info("    (Enter: SeeK-path for a 3D crystal, the labels for a slab or polymer)")
                format_choice = self._ask_menu_choice("  Select format [4]: ", ["1", "2", "3", "4", "default"],
                                                      "default")
                if format_choice == "default":
                    # opt2d3's Enter (Crystal_d3/d3_kpoints.default_band_format)
                    format_choice = "4"
                    config["kpath_default"] = True
                format_map = {
                    "1": "labels",
                    "2": "vectors",
                    "3": "literature",
                    "4": "seekpath_full"
                }
                config["path_format"] = format_map.get(format_choice, "labels")
                config["labels"] = "auto" if config["path_format"] == "labels" else "none"
                # The keys opt2d3 itself saves for these formats, which are
                # the ones CRYSTALOptToD3 reads: "labels" came out as k-point
                # vectors, and "literature"/"seekpath" as a deck with no path.
                if config["path_format"] == "labels":
                    config["path_method"] = "labels"
                    config["shrink"] = 0
                else:
                    config["path_method"] = "coordinates"
                    if config["path_format"] == "literature":
                        config["literature_path"] = True
                    elif config["path_format"] == "seekpath_full":
                        config["seekpath_full"] = True
            else:
                # The workflow runs unattended, so the path is asked for now
                # (opt2d3's "Custom labels" path).
                ui.info("  Custom path: space-separated labels (e.g. G X M G);")
                ui.info("  | starts a new, unconnected segment")
                config["path"] = self._ask_band_labels("  Path [GAMMA X M GAMMA]: ",
                                                       ["GAMMA", "X", "M", "GAMMA"])
                config["path_method"] = "labels"
                config["shrink"] = 0
                config["kpath_source"] = "manual"
            
            # Band selection
            if not yes_no_prompt("\n  Use all bands?", "yes"):
                # opt2d3's custom band range: first and last band (0: all)
                config["first_band"] = self.get_safe_integer_input("  First band [1]: ", 1)
                last = self.get_safe_integer_input("  Last band [all]: ", 0, min_val=0)
                config["last_band"] = last if last > 0 else None
            else:
                config["bands"] = "auto"
            
            # NSUB: total k points along the whole path (manual p.309)
            config["n_points"] = self.get_safe_integer_input(
                "  Total k-points along the whole path (NSUB) [1000]: ", 1000)
            
        elif calc_type == "DOSS":
            ui.info("\n  Advanced DOSS configuration:")
            
            # Projection type
            ui.info("\n  DOS projection type:")
            ui.info("    0. Total DOS only")
            ui.info("    1. Atom contributions")
            ui.info("    2. Shell contributions")
            ui.info("    3. Atomic orbital contributions")
            ui.info("    4. Shell + AO contributions")
            
            config["projection_type"] = self.get_safe_integer_input(
                "  Select projection type [4]: ", 4, min_val=0, max_val=4)
            
            if config["projection_type"] > 0:
                # Auto projections based on basis set
                auto_proj = input("  Auto-generate projections from basis set? [Y/n]: ").strip().lower()
                if auto_proj != 'n':
                    config["project_orbital_types"] = True
                    ui.ok("  Projections will be generated automatically")
                else:
                    ui.info("  Manual projection configuration selected")
                    config["manual_projections"] = True
            
            # Energy range
            config["e_range"] = [
                self.get_safe_float_input("\n  Energy minimum (eV) [-20]: ", -20),
                self.get_safe_float_input("  Energy maximum (eV) [20]: ", 20),
            ]
            
            # Energy resolution: opt2d3's choices (each structure's points follow from the step)
            config.update(self._ask_doss_resolution())
            
        elif calc_type == "TRANSPORT":
            ui.info("\n  Advanced TRANSPORT configuration:")
            
            # Chemical potential reference
            ui.info("\n  Chemical potential reference:")
            ui.info("    1. Relative to Fermi energy (automatic)")
            ui.info("    2. Relative to VBM (manual)")
            ui.info("    3. Absolute values")
            
            mu_ref = input("  Select reference [1]: ").strip() or "1"
            
            if mu_ref == "1":
                config["mu_reference"] = "fermi"
                config["mu_range_type"] = "auto_fermi"
                config["mu_range"] = [
                    self.get_safe_float_input("  Min μ relative to Fermi (eV) [-2]: ", -2.0),
                    self.get_safe_float_input("  Max μ relative to Fermi (eV) [2]: ", 2.0),
                    0.01
                ]
            elif mu_ref == "2":
                config["mu_reference"] = "vbm"
                ui.info("  You will need to specify VBM value during execution")
            else:
                config["mu_reference"] = "absolute"
                config["mu_range"] = [
                    self.get_safe_float_input("  Min μ absolute (eV): "),
                    self.get_safe_float_input("  Max μ absolute (eV): "),
                    0.01
                ]
            
            # Temperature range
            # floats, as opt2d3 reads them (TRANGE "100.0 800.0 50.0")
            config["temperature_range"] = [
                float(self.get_safe_float_input("\n  Min temperature (K) [100]: ", 100.0, min_val=1)),
                float(self.get_safe_float_input("  Max temperature (K) [800]: ", 800.0, min_val=1)),
                float(self.get_safe_float_input("  Temperature step (K) [50]: ", 50.0, min_val=1)),
            ]
            
            # Relaxation time
            config["relaxation_time"] = self.get_safe_float_input(
                "  Relaxation time (fs) [10]: ", 10)

            # BOLTZTRA's k mesh: opt2d3's choices (each structure's IS follows from the spacing)
            config.update(self._ask_transport_k())
            
        elif calc_type == "CHARGE+POTENTIAL":
            ui.info(f"\n  Advanced {calc_type} configuration:")
            
            # Output type
            ui.info("\n  Output type:")
            ui.info("    1. 3D grid (for visualization)")
            ui.info("    2. 2D plane")
            ui.info("    3. 1D line")
            ui.info("    4. Points at atomic positions")
            
            out_type = self._ask_menu_choice(
                "  Select output type [1]: ", ["1", "2", "3", "4"], "1")
            
            type_map = {"1": 6, "2": 3, "3": 2, "4": 7}
            config["option_type"] = type_map[out_type]
            
            if out_type == "1":
                # 3D grid
                config["mapnet"] = [
                    self.get_safe_integer_input("  Grid points in x [100]: ", 100),
                    self.get_safe_integer_input("  Grid points in y [100]: ", 100),
                    self.get_safe_integer_input("  Grid points in z [100]: ", 100),
                ]
            elif out_type in ["2", "3"]:
                ui.info("  Plane/line parameters will be configured during execution")
                config["requires_geometry_input"] = True
            
            # Output format
            ui.info("\n  Output format:")
            ui.info("    1. GAUSSIAN (cube file)")
            ui.info("    2. XCRYSDEN")
            ui.info("    3. Standard CRYSTAL")
            
            fmt_choice = input("  Select format [1]: ").strip() or "1"
            format_map = {"1": "GAUSSIAN", "2": "XCRYSDEN", "3": "CRYSTAL"}
            config["output_format"] = format_map[fmt_choice]

        elif calc_type == "ORBITALS":
            ui.info(f"\n  Advanced {calc_type} configuration:")
            ui.info("\n  k points to write (every orbital at each):")
            ui.info("    1. Γ and the real k points of the band edges (default)")
            ui.info("    2. Γ only (IS 1, one file)")
            ui.info("    3. All real k points (IS 2)")
            ui.info("    4. Custom shrinking factor IS (1D only above 2: complex k points")
            ui.info("       are not usable in 2D/3D)")
            k_choice = self._ask_menu_choice("  Select k points [1]: ", ["1", "2", "3", "4"], "1")
            config["kmesh"] = {"1": "band_edges", "2": "gamma", "3": "all_real",
                               "4": "custom"}[k_choice]
            if config["kmesh"] == "custom":
                config["is"] = self.get_safe_integer_input("  Shrinking factor IS [2]: ", 2)
                if config["is"] > 2:
                    ui.warn("  IS above 2 writes complex k points: a 2D or 3D material's deck "
                            "is refused at generation (its complex-k files fail validation)")

        elif calc_type == "COOP":
            from mace.codes.crystal.d3.d3_config import COOP_DEFAULTS, DOSS_DEFAULT_WINDOW_EV, DOSS_MAX_NPTS
            from mace.constants import EV_TO_HARTREE
            config.update(COOP_DEFAULTS)
            ui.info(f"\n  Advanced {calc_type} configuration:")
            ui.info("\n  Quantity:")
            ui.info("    1. COOP and COHP (both in one run) (default)")
            ui.info("    2. COOP - crystal orbital overlap population (bond order)")
            ui.info("    3. COHP - crystal orbital Hamiltonian population (bond strength)")
            q_choice = self._ask_menu_choice("  Select quantity [1]: ", ["1", "2", "3"], "1")
            config["quantity"] = {"1": "both", "2": "coop", "3": "cohp"}[q_choice]
            ui.info("\n  Interactions (atoms numbered in each output's basis-set order):")
            ui.info("    1. The symmetry-distinct bonded pairs, at most 12 (default)")
            ui.info("    2. Every bonded pair")
            ui.info("    3. Your own list: atoms (1-2), elements (C-H) or orbitals (1 s / 2 p)")
            i_choice = self._ask_menu_choice("  Select interactions [1]: ", ["1", "2", "3"], "1")
            if i_choice == "2":
                config["interactions"] = "all_bonds"
            elif i_choice == "3":
                text = read_answer("  Interactions, separated by commas (e.g. 1-2, C-H, 1 s / 2 p): ").strip()
                listed = [s.strip() for s in text.split(",") if s.strip()]
                if listed:
                    config["interactions"] = listed
                    ui.info("  (Each material's deck checks the list against its own atoms when it is written.)")
                else:
                    ui.info("  No interaction given: the symmetry-distinct bonded pairs are used.")
            ui.info("\n  Energy range:")
            ui.info("    1. Bands by index: the valence bands and the conduction bands above them (default)")
            ui.info("    2. An energy window around E_F (eV; CRYSTAL needs its bounds in band gaps, manual p. 322)")
            if self._ask_menu_choice("  Select energy range [1]: ", ["1", "2"], "1") == "2":
                lo, hi = DOSS_DEFAULT_WINDOW_EV
                lo = self.get_safe_float_input(f"  Lower energy limit (eV below Fermi) [{lo:g}]: ", lo)
                hi = self.get_safe_float_input(f"  Upper energy limit (eV above Fermi) [{hi:g}]: ", hi)
                config["energy_range"] = "window"
                config["energy_window"] = [-abs(lo) * EV_TO_HARTREE, abs(hi) * EV_TO_HARTREE]
            points = read_answer("  Number of energy points (auto: one per 0.02 eV, as DOSS) [auto]: ").strip().lower()
            if points.isdigit() and 2 <= int(points) <= DOSS_MAX_NPTS:
                config["n_points"] = int(points)
            elif points not in ("", "auto"):
                ui.info(f"  Not auto or a number from 2 to {DOSS_MAX_NPTS}: auto is used.")
            npol = self.get_safe_integer_input("  Number of Legendre polynomials (NPOL, 1-25) [14]: ", 14)
            config["npol"] = npol if 1 <= npol <= 25 else 14
            if not 1 <= npol <= 25:
                ui.info("  NPOL is 1 to 25 (CRYSTAL23 manual, p. 322): 14 is used.")

        elif calc_type == "XFAC":
            from mace.codes.crystal.d3.d3_config import XFAC_DEFAULTS, xfac_wavelength
            config.update(XFAC_DEFAULTS)
            ui.info(f"\n  Advanced {calc_type} configuration:")
            raw = read_answer("  Wavelength (CuKa, MoKa, CoKa, CrKa, FeKa, AgKa, or Angstrom) [CuKa]: ").strip() or "CuKa"
            try:
                xfac_wavelength(raw)
                config["wavelength"] = raw
            except (ValueError, KeyError):
                ui.info(f"  '{raw}' is neither a source nor a wavelength: Cu Kα is used.")
            ui.info("\n  Miller indices refer to:")
            ui.info("    1. The conventional cell (as the PXRD tab indexes) (default)")
            ui.info("    2. The primitive cell")
            if self._ask_menu_choice("  Select cell [1]: ", ["1", "2"], "1") == "2":
                config["cell"] = "primitive"
            ui.info("\n  Density:")
            ui.info("    1. The SCF density (default)")
            ui.info("    2. The superposition of atomic densities (PATO)")
            if self._ask_menu_choice("  Select density [1]: ", ["1", "2"], "1") == "2":
                config["density"] = "pato"
            ans = read_answer("  Also write CRYSTAL's own XRD table (XRDSPEC; its intensities are 0 for a "
                              "spin-polarized parent)? [y/N]: ").strip().lower()
            config["xrdspec"] = ans in ("y", "yes")

        elif calc_type == "SPOLBP":
            from mace.codes.crystal.d3.d3_config import SPOLBP_DEFAULTS
            config.update(SPOLBP_DEFAULTS)
            ui.info(f"\n  Advanced {calc_type} configuration:")
            raw = read_answer("  NEWK IS ISP of both POLARI runs (IS at least 4; Enter: the parents' mesh): ").strip()
            try:
                is_, isp = (int(x) for x in raw.split())
                if is_ >= 4 and isp >= is_:
                    config["newk"] = [is_, isp]
                else:
                    ui.info("  IS is at least 4 and ISP at least IS (CRYSTAL23 manual p. 361): the parents' mesh is used.")
            except ValueError:
                if raw:
                    ui.info(f"  '{raw}' is not IS ISP: the parents' mesh is used.")

        return config

    def configure_frequency_step(
        self, calc_type: str = "FREQ", step_num: int = 2
    ) -> Dict[str, Any]:
        """Configure frequency calculation with customization levels"""
        ui.info(f"  Configuring {calc_type} calculation")
        ui.warn("\n  Note: To calculate IR or Raman spectra, use Advanced or Expert mode")
        ui.info("  Basic mode provides frequencies for thermodynamics only")

        # Ask for customization level
        ui.info("\n  Frequency Calculation Customization Level:")
        ui.info("    1. Basic (default)")
        ui.info("    2. Advanced (customize key parameters)")
        ui.info("    3. Expert (full control)")

        level = _ask_level(range(1, 4), 1, "\n  ")

        if level == 1:
            # Basic - use defaults
            ui.info("\n  Using simple frequency calculation defaults:")
            ui.info("    - Mode: FREQCALC (gamma point vibrational analysis)")
            ui.info("    - IR/Raman intensities: No (faster calculation), or the parent's")
            ui.info("      own when it is a FREQ calculation")
            ui.info(f"    - SCF tolerances: opt2d12's FREQ default ({describe_scf_preset(FREQ_SCF_LEVEL)},")
            ui.info("      the parent's value wherever it is tighter), or the parent's own when it is")
            ui.info("      a FREQ calculation")
            ui.info("    - SCF MAXCYCLE: the parent's, at least 200 (800 when it has none)")
            ui.info("\n  Resource estimate:")
            ui.info("    - Time: ~1-3x optimization time")
            ui.info("    - Memory: Similar to optimization")
            ui.info("    - Quality: Good for thermodynamics, no spectroscopy")
            ui.info("    - Numerical derivatives: CRYSTAL's default (no NUMDERIV keyword); "
                    "2 for a molecule written in its point group")
            ui.info("    - Method/basis: inherited from optimized geometry")

            config = {
                "calculation_type": "FREQ",
                "source": "CRYSTALOptToD12.py",
                "inherit_base_settings": True,
                "frequency_settings": {
                    "mode": "GAMMA",
                    "temperatures": [298.15],
                },
            }

        elif level == 2:
            # Advanced - comprehensive frequency settings
            ui.info("\n    Advanced frequency calculation setup:")

            config = {
                "calculation_type": "FREQ",
                "source": "CRYSTALOptToD12.py",
                "inherit_base_settings": True,
                "frequency_settings": {},
            }

            # Frequency calculation mode
            ui.info("\n  Frequency calculation mode:")
            ui.info("    1. Gamma point only (REQUIRED for IR/Raman spectra)")
            ui.info("       - Fastest option, suitable for molecules and large cells")
            ui.info("       - Provides: frequencies, ZPE, thermal corrections, entropy")
            ui.info("       - Enables: IR and Raman intensity calculations")
            ui.info("       - Time: ~1-3x optimization time")
            ui.info("       - Memory: Similar to optimization")
            ui.info("    2. Phonon calculations (band structure, DOS, or custom k-points)")
            ui.info("       - For solid-state phonon properties (NOT for IR/Raman spectra)")
            ui.info("       - Options: Full dispersion, specific k-points, or custom paths")
            ui.info("       - Time: Varies (4-60x optimization time)")
            ui.info("       - Memory: Scales with calculation type")
            ui.info("       - Note: Cannot calculate molecular IR/Raman intensities")

            mode_choice = input("  Select mode [1]: ").strip() or "1"
            if mode_choice == "1":
                config["frequency_settings"]["mode"] = "GAMMA"
                ui.ok("\nGamma point mode selected - IR/Raman intensities available")
            elif mode_choice == "2":
                # Phonon calculations - ask for sub-option
                ui.info("\n  Phonon calculation type:")
                ui.info("    1. Full dispersion with supercell (recommended)")
                ui.info("       - Complete phonon band structure and DOS")
                ui.info("       - Uses SCELPHONO for supercell generation")
                ui.info("       - Time: ~4-20x optimization (depends on supercell size)")
                ui.info("    2. Custom k-points only")
                ui.info("       - Calculate at specific k-points without full dispersion")
                ui.info("       - Faster for targeted analysis")
                ui.info("       - Time: Proportional to number of k-points")
                ui.info("    3. High-symmetry points only")
                ui.info("       - Just critical points (Gamma, X, M, etc.)")
                ui.info("       - Quick check of key phonon frequencies")
                ui.info("       - Time: ~2-4x optimization")

                phonon_type = input("  Select phonon type [1]: ").strip() or "1"

                if phonon_type == "1":
                    config["frequency_settings"]["mode"] = "DISPERSION"
                    config["frequency_settings"]["dispersion"] = True
                    ui.ok("\nFull phonon dispersion mode selected")
                    ui.warn("  Note: IR/Raman intensities NOT available in this mode")
                    ui.info("  For molecular spectra, use gamma point mode instead")

                    # Ask for output type
                    ui.info("\n  Phonon calculation output type:")
                    ui.info("    1. Phonon band structure")
                    ui.info("    2. Phonon density of states")
                    ui.info("    3. Both band structure and DOS")
                    
                    output_type = input("  Select output type [1]: ").strip() or "1"
                    
                    # opt2d12's "6: Phonon band structure" Enter-through
                    # path (the automatic high-symmetry label path) and its
                    # "7: Phonon density of states" Enter-through PDOS
                    # (2000 cm-1 as opt2d12 reads it, a float; 200 bins;
                    # atom-projected). "Both" is opt2d12's custom dispersion
                    # route without INTERPHESS: the two together.
                    opt2d12_bands = {
                        "shrink": 0, "npoints": 100, "path": "AUTO", "auto_path": True,
                        "path_method": "labels", "format": "labels",
                    }
                    opt2d12_pdos = {"max_freq": 2000.0, "nbins": 200, "projected": True}
                    if output_type == "1":
                        config["frequency_settings"]["calculation_type"] = "bands"
                        config["frequency_settings"]["bands"] = opt2d12_bands
                        ui.ok("  Phonon band structure selected")
                    elif output_type == "2":
                        config["frequency_settings"]["calculation_type"] = "dos"
                        config["frequency_settings"]["pdos"] = opt2d12_pdos
                        ui.ok("  Phonon density of states selected")
                    elif output_type == "3":
                        config["frequency_settings"]["calculation_type"] = "both"
                        config["frequency_settings"]["bands"] = opt2d12_bands
                        config["frequency_settings"]["pdos"] = opt2d12_pdos
                        ui.ok("  Both phonon bands and DOS selected")
                    else:
                        config["frequency_settings"]["calculation_type"] = "bands"
                        config["frequency_settings"]["bands"] = opt2d12_bands
                        ui.err("  Invalid choice - defaulting to band structure")

                    # Supercell for phonon calculation
                    ui.info("\n  Supercell for phonon calculation (SCELPHONO):")
                    ui.info("    Larger supercells = better accuracy but much higher cost")
                    ui.info("    1. Default 2x2x2 (8x more atoms)")
                    ui.info("       - Time: ~4-8x optimization time")
                    ui.info("       - Memory: ~8x optimization memory")
                    ui.info("       - Quality: Good for most phonon properties")
                    ui.info("    2. Custom expansion factors")
                    ui.info("       - 3x3x3: ~10-20x time, ~27x memory, better for soft modes")
                    ui.info("       - 4x4x4: ~30-60x time, ~64x memory, publication quality")
                    ui.info("    Note: For 2D materials, use 2x2x1 or 3x3x1")
                    supercell_choice = input("  Select supercell [1]: ").strip() or "1"
                    if supercell_choice == "2":
                        config["frequency_settings"]["scelphono"] = [
                            self.get_safe_integer_input("    Expansion in x [2]: ", 2),
                            self.get_safe_integer_input("    Expansion in y [2]: ", 2),
                            self.get_safe_integer_input("    Expansion in z [2]: ", 2),
                        ]
                    else:
                        config["frequency_settings"]["scelphono"] = [2, 2, 2]

                    # Fourier interpolation: off unless asked, as opt2d12's
                    # phonon templates write no INTERPHESS.
                    use_interphess = (
                        input("\n  Use Fourier interpolation (INTERPHESS)? [y/N]: ")
                        .strip()
                        .lower()
                    )
                    if use_interphess == "y":
                        config["frequency_settings"]["interphess"] = {
                            "expand": [2, 2, 2],  # Default values
                            "print": 0,
                        }

                elif phonon_type == "2":
                    # Custom k-points
                    config["frequency_settings"]["mode"] = "CUSTOM"
                    config["frequency_settings"]["custom_kpoints"] = True
                    ui.ok("\nCustom k-point mode selected")
                    ui.info("  You'll specify k-points manually in the configuration")
                    ui.info("  Example: Calculate at specific q-points for testing")

                    # Ask how many k-points
                    config["frequency_settings"]["num_kpoints"] = self.get_safe_integer_input(
                        "\n  Number of k-points to calculate [4]: ", 4
                    )

                elif phonon_type == "3":
                    # High-symmetry points only: opt2d12's "8: Custom settings"
                    # phonon dispersion with "2: High-symmetry points only" (no
                    # INTERPHESS, no DOS): SCELPHONO (asked below), DISPERSION and BANDS at
                    # the path's points. Without "dispersion" and "bands" the
                    # deck was a Gamma-point FREQCALC.
                    config["frequency_settings"]["mode"] = "DISPERSION"
                    config["frequency_settings"]["dispersion"] = True
                    config["frequency_settings"]["high_symmetry_only"] = True
                    config["frequency_settings"]["scelphono"] = [1, 1, 1]
                    config["frequency_settings"]["bands"] = {
                        "shrink": 1, "npoints": 1, "path": "AUTO",
                    }
                    ui.ok("\nHigh-symmetry points mode selected")
                    # The supercell, as opt2d12 asks it (rounds 27, 28): auto (the
                    # smallest that makes the path's points exact, worked out from
                    # each structure's path when its deck is written), 1 1 1 or any.
                    from mace.codes.crystal.d12.d12_calc_freq import (
                        ask_high_symmetry_supercell, describe_supercell_choice)
                    config["frequency_settings"]["scelphono"] = ask_high_symmetry_supercell(
                        config["frequency_settings"], None, read=lambda p: input(f"  {p}"),
                        say=lambda t: ui.info("\n  " + t[1:] if t.startswith("\n") else "  " + t))
                    ui.info("  " + describe_supercell_choice(config["frequency_settings"]["scelphono"]))
                    ui.warn("  Note: IR/Raman intensities NOT available in this mode")

            else:
                # Invalid choice - default to gamma
                config["frequency_settings"]["mode"] = "GAMMA"
                ui.err("\n  Invalid choice - defaulting to gamma point mode")

            # Numerical derivative method
            ui.info("\n  Numerical derivative method:")
            ui.info("    0: No NUMDERIV keyword (CRYSTAL's default)")
            ui.info("    1: One displacement per atom (faster, less accurate)")
            ui.info("       - Forward difference: (g(x+t)-g(x))/t where t=0.001 Å")
            ui.info("       - Time: N atoms × 1 SCF per atom")
            ui.info("       - Error: O(t), suitable for quick estimates")
            ui.info("       - Quality: May miss soft modes, less accurate frequencies")
            ui.info("    2: Two displacements per atom")
            ui.info("       - Central difference: (g(x+t)-g(x-t))/2t where t=0.001 Å")
            ui.info("       - Time: N atoms × 2 SCF per atom (2x slower)")
            ui.info("       - Error: O(t²), much more accurate")
            ui.info("       - Quality: Reliable frequencies, better for publication")
            # NUMDERIV is written only when asked for. Blank keeps a FREQ
            # parent's NUMDERIV (none otherwise), as opt2d12 does; 0 is an
            # explicit "no keyword".
            ui.info("    Enter: the parent's, else 0, or 2 for a molecule written in its point group")
            numderiv = input("  Select method (0-2) [parent's, else 0]: ").strip()
            if numderiv in ("1", "2"):
                config["frequency_settings"]["numderiv"] = int(numderiv)
            elif numderiv == "0":
                config["frequency_settings"]["numderiv"] = None

            # Gamma point spectroscopy options
            if config["frequency_settings"]["mode"] == "GAMMA":
                ui.info("\n  Gamma point calculation type:")
                ui.info("    1. Pure frequencies (thermodynamics only)")
                ui.info("       - Fastest: Just vibrational frequencies")
                ui.info("       - Provides: ZPE, thermal corrections, entropy")
                ui.info("       - No spectroscopy data")
                ui.info("    2. IR spectroscopy")
                ui.info("       - Always calculates IR intensities")
                ui.info("       - Optional: Generate spectrum plot (IRSPEC)")
                ui.info("       - Multiple methods available (Berry phase, Wannier, CPHF)")
                ui.info("    3. Raman spectroscopy")
                ui.info("       - Always calculates Raman activities")
                ui.info("       - Optional: Generate spectrum plot (RAMSPEC)")
                ui.info("       - Requires CPHF calculation")
                ui.info("       - Significantly more expensive than IR")
                ui.info("    4. Both IR and Raman")
                ui.info("       - Always calculates both IR intensities and Raman activities")
                ui.info("       - Optional: Generate spectrum plots (IRSPEC/RAMSPEC)")
                ui.info("       - Complete vibrational spectroscopy")
                ui.info("       - Most expensive option")
                
                # Blank keeps a FREQ parent's intensity settings (none
                # otherwise), as opt2d12 does; 1 is an explicit "none".
                gamma_type = input("\n  Select calculation type [parent's, else 1]: ").strip()
                
                if not gamma_type:
                    ui.ok("\nIntensities: the parent's when it is a FREQ calculation, else none")
                elif gamma_type == "1":
                    # Pure frequencies - no intensities
                    config["frequency_settings"]["intensities"] = False
                    config["frequency_settings"]["raman"] = False
                    ui.ok("\nPure frequency calculation selected")
                    ui.info("  No IR or Raman intensities will be calculated")
                    
                elif gamma_type == "2":
                    # IR only
                    config["frequency_settings"]["intensities"] = True
                    config["frequency_settings"]["raman"] = False
                    ui.ok("\nIR spectroscopy selected")
                    ui.info("  Note: IR intensities are ALWAYS calculated when IR is selected")
                    ui.info("        Spectrum plot generation is optional (asked later)")
                    
                    ui.info("\n  IR intensity calculation method:")
                    ui.info("    1. Berry phase (INTPOL) - Default, efficient")
                    ui.info("       - Best for: Periodic solids, semiconductors, insulators")
                    ui.info("       - Works well: Covalent materials, MOFs, zeolites")
                    ui.info("       - Limitations: Requires insulating state")
                    ui.info("       - Time: +10-20% over base frequency")
                    ui.info("       - Memory: Minimal overhead")
                    ui.info("    2. Wannier functions (INTLOC) - Localized approach")
                    ui.info("       - Best for: Molecular crystals, ionic solids")
                    ui.info("       - Works well: Systems with localized bonds/charges")
                    ui.info("       - Limitations: Requires insulating state, higher memory")
                    ui.info("       - Time: +20-30% over base frequency")
                    ui.info("       - Memory: +10-20% overhead")
                    ui.info("    3. CPHF (INTCPHF) - Most accurate, analytical")
                    ui.info("       - Best for: Any material (metals, semiconductors, insulators)")
                    ui.info("       - Works well: Small unit cells, high accuracy needed")
                    ui.info("       - Benefits: Also enables Raman, most reliable")
                    ui.info("       - Time: +50-100% over base frequency")
                    ui.info("       - Memory: ~2x base requirement")
                    
                    ui.info("\n  Note: Berry phase (1) is the default as it works well for most")
                    ui.info("        periodic systems and has the best speed/accuracy balance")
                    ir_method = input("\n  Select method [1]: ").strip() or "1"
                    ir_methods = {"1": "BERRY", "2": "WANNIER", "3": "CPHF"}
                    config["frequency_settings"]["ir_method"] = ir_methods.get(ir_method, "BERRY")
                    
                    # CPHF settings if selected
                    if config["frequency_settings"]["ir_method"] == "CPHF":
                        config["frequency_settings"]["cphf_max_iter"] = self.get_safe_integer_input(
                            "  CPHF max iterations [30]: ", 30)
                        config["frequency_settings"]["cphf_tolerance"] = self.get_safe_integer_input(
                            "  CPHF convergence (10^-x) [6]: ", 6)
                    
                    # Ask about minimal IR
                    ui.info("\n  Spectrum plot generation:")
                    ui.info("    By default: Intensities only (no spectrum plot)")
                    ui.info("    Optional: Generate broadened IR spectrum plot (IRSPEC)")
                    ui.info("\n  Do you want to skip spectrum plot generation?")
                    ui.info("    - YES (minimal): Only calculate intensities")
                    ui.info("    - NO: Calculate intensities AND generate spectrum plot")
                    ui.info("\n  Computational cost of spectrum generation:")
                    ui.info("    - Minimal overhead (<1% additional time)")
                    ui.info("    - Can be generated later from .out file if needed")
                    minimal_ir = input("  Skip IR spectrum plot (minimal mode)? [Y/n]: ").strip().lower()
                    if minimal_ir != "n":
                        config["frequency_settings"]["minimal_ir"] = True
                        
                elif gamma_type == "3":
                    # Raman only
                    config["frequency_settings"]["intensities"] = True  # Needed for CPHF
                    config["frequency_settings"]["raman"] = True
                    config["frequency_settings"]["ir_method"] = "CPHF"  # Required for Raman
                    ui.ok("\nRaman spectroscopy selected")
                    ui.info("  Note: Raman activities are ALWAYS calculated when Raman is selected")
                    ui.info("        Spectrum plot generation is optional (asked later)")
                    ui.info("        CPHF will be used (required for Raman)")
                    
                    # CPHF settings
                    config["frequency_settings"]["cphf_max_iter"] = self.get_safe_integer_input(
                        "\n  CPHF max iterations [30]: ", 30)
                    config["frequency_settings"]["cphf_tolerance"] = self.get_safe_integer_input(
                        "  CPHF convergence (10^-x) [6]: ", 6)
                    
                    # Ask about minimal Raman
                    ui.info("\n  Spectrum plot generation:")
                    ui.info("    By default: Activities only (no spectrum plot)")
                    ui.info("    Optional: Generate broadened Raman spectrum plot (RAMSPEC)")
                    ui.info("\n  Do you want to skip spectrum plot generation?")
                    ui.info("    - YES (minimal): Only calculate activities")
                    ui.info("    - NO: Calculate activities AND generate spectrum plot")
                    ui.info("\n  Computational cost of spectrum generation:")
                    ui.info("    - Minimal overhead (<1% additional time)")
                    ui.info("    - Can be generated later from .out file if needed")
                    minimal = input("  Skip Raman spectrum plot (minimal mode)? [Y/n]: ").strip().lower()
                    if minimal != "n":
                        config["frequency_settings"]["minimal_raman"] = True
                        
                elif gamma_type == "4":
                    # Both IR and Raman
                    config["frequency_settings"]["intensities"] = True
                    config["frequency_settings"]["raman"] = True
                    config["frequency_settings"]["ir_method"] = "CPHF"  # Required for Raman
                    ui.ok("\nBoth IR and Raman spectroscopy selected")
                    ui.info("  Note: IR intensities AND Raman activities are ALWAYS calculated")
                    ui.info("        Spectrum plot generation is optional (asked later)")
                    ui.info("        CPHF will be used (required for Raman)")
                    
                    # CPHF settings
                    config["frequency_settings"]["cphf_max_iter"] = self.get_safe_integer_input(
                        "\n  CPHF max iterations [30]: ", 30)
                    config["frequency_settings"]["cphf_tolerance"] = self.get_safe_integer_input(
                        "  CPHF convergence (10^-x) [6]: ", 6)
                    
                    # Ask about minimal options
                    ui.info("\n  Spectrum plot generation options:")
                    ui.info("  Note: Intensities/activities are ALWAYS calculated")
                    ui.info("        You're choosing whether to also generate spectrum plots")
                    
                    ui.info("\n  IR spectrum plot:")
                    ui.info("    - Skip plot (minimal): Only intensities in .out file")
                    ui.info("    - Generate plot: Intensities + broadened spectrum (IRSPEC)")
                    ui.info("    - Cost: <1% additional time, can be done later")
                    minimal_ir = input("  Skip IR spectrum plot (minimal mode)? [Y/n]: ").strip().lower()
                    if minimal_ir != "n":
                        config["frequency_settings"]["minimal_ir"] = True
                        
                    ui.info("\n  Raman spectrum plot:")
                    ui.info("    - Skip plot (minimal): Only activities in .out file")
                    ui.info("    - Generate plot: Activities + broadened spectrum (RAMSPEC)")
                    ui.info("    - Cost: <1% additional time, can be done later")
                    minimal_raman = input("  Skip Raman spectrum plot (minimal mode)? [Y/n]: ").strip().lower()
                    if minimal_raman != "n":
                        config["frequency_settings"]["minimal_raman"] = True
                else:
                    # Default to pure frequencies
                    config["frequency_settings"]["intensities"] = False
                    config["frequency_settings"]["raman"] = False
                    ui.err("\n  Invalid choice - defaulting to pure frequencies")
                    
                # Spectral generation (only ask if not minimal)
                if (config["frequency_settings"].get("intensities") or config["frequency_settings"].get("raman")) and \
                   not (config["frequency_settings"].get("minimal_ir", False) and config["frequency_settings"].get("minimal_raman", False)):
                    
                    # Only ask about spectra if we have non-minimal IR or Raman
                    has_ir_spectra = config["frequency_settings"].get("intensities") and not config["frequency_settings"].get("minimal_ir", False)
                    has_raman_spectra = config["frequency_settings"].get("raman") and not config["frequency_settings"].get("minimal_raman", False)
                    
                    if has_ir_spectra or has_raman_spectra:
                        if has_ir_spectra and has_raman_spectra:
                            spectra_prompt = "\n  Generate IR and Raman spectra plots? [y/N]: "
                        elif has_ir_spectra:
                            spectra_prompt = "\n  Generate IR spectrum plot? [y/N]: "
                        else:
                            spectra_prompt = "\n  Generate Raman spectrum plot? [y/N]: "
                            
                        gen_spectra = input(spectra_prompt).strip().lower()
                        if gen_spectra == "y":
                            if has_ir_spectra:
                                config["frequency_settings"]["irspec"] = True
                                config["frequency_settings"]["spec_dampfac"] = self.get_safe_float_input(
                                    "  IR peak width (cm^-1) [10]: ", 10)

                                # Dielectric information required for IRSPEC
                                ui.info("\n  Dielectric information (required for IR spectrum):")
                                ui.info("    1. Constant - Single isotropic value")
                                ui.info("    2. Tensor - Full 3x3 anisotropic tensor")
                                diel_type = input("  Select type [1]: ").strip() or "1"

                                if diel_type == "1":
                                    config["frequency_settings"]["dielectric_constant"] = self.get_safe_float_input(
                                        "  Dielectric constant [2.5]: ", 2.5)
                                    ui.ok(f"  Using dielectric constant: {config['frequency_settings']['dielectric_constant']}")
                                else:
                                    ui.info("  Enter 3x3 dielectric tensor (9 values, row-wise):")
                                    ui.info("  Example: 2.5 0.0 0.0 0.0 2.5 0.0 0.0 0.0 2.5")
                                    tensor_input = input("  Tensor values: ").strip()
                                    if tensor_input:
                                        try:
                                            tensor_values = [float(x) for x in tensor_input.split()]
                                            if len(tensor_values) == 9:
                                                config["frequency_settings"]["dielectric_tensor"] = tensor_values
                                                ui.ok("  Using dielectric tensor")
                                            else:
                                                ui.err("  Invalid tensor (using default constant 2.5)")
                                                config["frequency_settings"]["dielectric_constant"] = 2.5
                                        except ValueError:
                                            ui.err("  Invalid tensor values (using default constant 2.5)")
                                            config["frequency_settings"]["dielectric_constant"] = 2.5
                                    else:
                                        config["frequency_settings"]["dielectric_constant"] = 2.5
                            if has_raman_spectra:
                                config["frequency_settings"]["ramspec"] = True
                                if has_ir_spectra:
                                    # Ask for Raman width only if different from IR
                                    use_same = input("  Use same peak width for Raman? [Y/n]: ").strip().lower()
                                    if use_same == "n":
                                        config["frequency_settings"]["raman_dampfac"] = self.get_safe_float_input(
                                            "  Raman peak width (cm^-1) [10]: ", 10)
                                else:
                                    config["frequency_settings"]["spec_dampfac"] = self.get_safe_float_input(
                                        "  Raman peak width (cm^-1) [10]: ", 10)
            else:
                # Not gamma point mode - no intensities possible
                config["frequency_settings"]["intensities"] = False
                config["frequency_settings"]["raman"] = False

            # Vibrational mode calculation selection
            if config["frequency_settings"].get("mode") == "GAMMA":
                ui.info("\n  Vibrational mode calculation:")
                ui.info("    1. IRRAMAN - Both IR and Raman modes (default)")
                ui.info("    2. IR - Only IR active modes")
                ui.info("    3. RAMAN - Only Raman active modes")
                ui.info("    4. ALL - All vibrational modes")
                mode_choice = input("  Select mode type [1]: ").strip() or "1"
                mode_map = {"1": "IRRAMAN", "2": "IR", "3": "RAMAN", "4": "ALL"}
                config["frequency_settings"]["mode_selection"] = mode_map.get(mode_choice, "IRRAMAN")

                if mode_choice != "1":
                    mode_name = mode_map[mode_choice]
                    ui.ok(f"  Mode selection: {mode_name}")
                else:
                    ui.ok("  Using default mode (IRRAMAN)")

            # Anharmonic calculations
            calc_anharm = (
                input("\n  Include anharmonic corrections? [y/N]: ").strip().lower()
            )
            if calc_anharm == "y":
                config["frequency_settings"]["anharmonic"] = True
                ui.info("\n  Anharmonic calculation type:")
                ui.info("    1. ANHARM (basic X-H stretches)")
                ui.info("       - Time: ~5-10x base frequency time")
                ui.info("       - Quality: Good for X-H stretches only")
                ui.info("       - Use for: H-bonded systems, OH/NH/CH groups")
                ui.info("    2. VSCF (Vibrational SCF)")
                ui.info("       - Time: ~10-20x base frequency time")
                ui.info("       - Memory: ~2-3x base requirement")
                ui.info("       - Quality: Good for fundamental transitions")
                ui.info("       - Use for: Moderately anharmonic systems")
                ui.info("    3. VCI (Vibrational CI)")
                ui.info("       - Time: ~30-50x base frequency time")
                ui.info("       - Memory: ~4-5x base requirement")
                ui.info("       - Quality: Includes overtones and combinations")
                ui.info("       - Use for: Highly anharmonic systems, complete spectra")
                anharm_type = input("  Select type [1]: ").strip() or "1"
                anharm_types = {"1": "ANHARM", "2": "VSCF", "3": "VCI"}
                config["frequency_settings"]["anharm_type"] = anharm_types.get(
                    anharm_type, "ANHARM"
                )

            # Temperature list
            if config["frequency_settings"].get("mode") == "GAMMA":
                config["frequency_settings"]["temperatures"] = self.get_safe_float_list_input(
                    "\n  Temperatures (K) space-separated [298.15]: ", [298.15]
                )

            # No tolerances in the plan: opt2d12's FREQ default applies
            ui.info(f"\n  SCF tolerances: opt2d12's FREQ default ({describe_scf_preset(FREQ_SCF_LEVEL)},")
            ui.info("  the parent's value wherever it is tighter), or the parent's own when it is a")
            ui.info("  FREQ calculation")
            ui.info("  SCF MAXCYCLE: the parent's, at least 200 (800 when it has none)")
            self._ask_step_spin(config, indent="  ")
            self._ask_step_ppan(config, indent="  ")
            self._ask_step_kpoints(config, indent="  ")

        else:
            # Expert - run CRYSTALOptToD12.py interactively
            ui.info("\n  Expert mode: Full interactive configuration")

            # Ask whether to create individual configs per material
            ui.info("\n  Expert Setup:")
            ui.info("  Material Configuration Strategy:")
            print("")
            ui.info("  1. Individual material handling (STRONGLY RECOMMENDED)")
            ui.info("     Process: Interactive setup (1x) → Automatic per-material optimization")
            ui.info("     Preserves: Symmetry, k-points, cell parameters, origin settings")
            ui.info("     Generates: Unique configuration file per material")
            print("     ")
            ui.info("  2. Batch uniform handling (USE WITH CAUTION)")
            ui.info("     Process: Interactive setup (1x) → Same config for all")
            ui.warn("     WARNING: Forces all materials to use first material's symmetry")
            ui.info("     Risk: Incorrect k-points, wrong space groups, failed calculations")

            config_choice = (
                input("  Choose configuration mode (1/2) [1]: ").strip() or "1"
            )

            if config_choice == "1":
                return self._get_per_material_expert_config(calc_type, step_num)

            # Copy required scripts early
            self._copy_required_scripts_for_expert_mode()

            ui.info("\n    Expert mode: Full interactive configuration")

            # Try to find a real D12 file from previous steps or current directory
            real_d12 = None
            
            # Search for D12 files in likely locations
            search_patterns = [
                f"workflow_outputs/*/step_*/*/*.d12",
                f"workflow_inputs/step_*/*.d12",
                "*.d12",
            ]
            
            for pattern in search_patterns:
                found_files = list(self.work_dir.glob(pattern))
                if found_files:
                    real_d12 = found_files[0]
                    ui.info(f"    Found D12 file for configuration: {real_d12.name}")
                    break
                    
            # Run CRYSTALOptToD12.py interactively for FREQ configuration
            expert_config = self._run_interactive_crystal_opt_config("FREQ", real_d12)

            if expert_config:
                ui.ok("  Expert FREQ configuration completed successfully")
                return expert_config
            else:
                ui.err("  Expert FREQ configuration failed, using opt2d12's FREQ defaults:")
                ui.err("     Gamma-point frequencies, no IR/Raman intensities (or the parent's")
                ui.err("     own when it is a FREQ calculation)")
                # Fall back to what opt2d12's interactive FREQ route gives on
                # default answers: no intensity setting named, so none, or a
                # FREQ parent's own.
                config = {
                    "calculation_type": "FREQ",
                    "source": "CRYSTALOptToD12.py",
                    "inherit_base_settings": True,
                    "frequency_settings": {
                        "mode": "GAMMA",
                        "temperatures": [298.15],
                    },
                }
                return config

        return config


        return config

    def _get_basic_opt_config(self) -> Dict[str, Any]:
        """Get basic optimization configuration"""
        ui.info("\n    Basic Optimization Setup:")
        # Optimization type: CRYSTAL's keyword is ATOMONLY (the plural form the
        # planner used to write is not one). A blank answer keeps the
        # previous OPT's type.
        ui.info("    Optimization type:")
        ui.info("      0: Keep the previous OPT's type (default)")
        ui.info("      1: FULLOPTG - cell and atoms")
        ui.info("      2: ATOMONLY - atoms only (fixed cell)")
        ui.info("      3: CELLONLY - cell only (fixed atoms)")

        opt_choice = self._ask_menu_choice(
            "    Choose optimization type (0-3, default 0): ", ["0", "1", "2", "3"], "0")
        opt_types = {"1": "FULLOPTG", "2": "ATOMONLY", "3": "CELLONLY"}

        # Convergence: opt2d12's three levels, or the previous OPT's values
        ui.info("\n    Convergence level:")
        ui.info("      0: Keep the previous OPT's convergence (default)")
        for key, level in PLANNER_LEVELS.items():
            ui.info(f"      {key}: {self._level_name(OPT_CONVERGENCE_PRESETS, level)} - "
                    f"{describe_opt_preset(level)}")
        conv_choice = self._ask_convergence_level(
            "    Choose convergence level (0-4, default 0): ", PLANNER_LEVELS,
            "'Use tighter convergence?'", "tight",
            "the 1.1.1 tighter values (TOLDEG=0.000015, TOLDEX=0.00006, "
            "TOLDEE=8, MAXCYCLE=1000)",
            "not-tight", "the 1.1.1 values for 'n' (TOLDEG=0.00003, "
            "TOLDEX=0.00012, TOLDEE=7, MAXCYCLE=800)")

        config = {"inherit_base_settings": True}
        if opt_choice in opt_types:
            config["optimization_type"] = opt_types[opt_choice]
        if conv_choice in PLANNER_LEVELS:
            config["optimization_settings"] = opt_convergence(PLANNER_LEVELS[conv_choice], upper=True)
        elif conv_choice == "tight":
            # What "yes" to "Use tighter convergence?" wrote up to 1.1.1
            config["optimization_settings"] = {
                "TOLDEG": 1.5e-5, "TOLDEX": 6e-5, "TOLDEE": 8, "MAXCYCLE": 1000}
        elif conv_choice == "not-tight":
            # What "no" to "Use tighter convergence?" wrote up to 1.1.1
            config["optimization_settings"] = {
                "TOLDEG": 3e-5, "TOLDEX": 1.2e-4, "TOLDEE": 7, "MAXCYCLE": 800}
        return config

    @staticmethod
    def _level_name(presets: Dict[str, Any], level: str) -> str:
        """A preset's menu name; Loose says which opt2d12 level it is."""
        name = presets[level]["name"]
        return f"{name} (opt2d12's level 0)" if level == "0" else name

    @staticmethod
    def _ask_convergence_level(prompt: str, presets: Dict[str, Any], old_question: str,
                               yes_choice: str, yes_meaning: str,
                               no_choice: str, no_meaning: str) -> str:
        """Ask a 0-4 convergence menu that was a yes/no question up to 1.1.1.

        Returns "0" (keep the previous step's values), a key of ``presets``
        (PLANNER_LEVELS; "loose" is taken as Loose's key), or yes_choice for
        y/yes and no_choice for n/no, which keep the old question's meaning.
        Any other answer is asked again rather than being taken as 0.
        """
        valid = ", ".join(["0", *presets])
        loose = next((k for k, v in presets.items() if v == "0"), None)
        invalid = 0
        while True:
            answer = read_answer(prompt).strip().lower() or "0"
            if answer == "loose" and loose:
                answer = loose
            if answer == "0" or answer in presets:
                return answer
            if answer in ("y", "yes", "n", "no"):
                yes = answer.startswith("y")
                ui.info(f"      Note: {old_question} is now a 0-3 menu (plus 4: Loose). Taking "
                        f"'{answer}' as {yes_meaning if yes else no_meaning}.")
                return yes_choice if yes else no_choice
            invalid += 1
            stop_if_out_of_step(invalid, prompt, f"one of {valid}")
            ui.info(f"      Please enter one of {valid} (blank for 0)")

    @staticmethod
    def _ask_menu_choice(prompt: str, valid: List[str], default: str) -> str:
        """Ask a numbered menu: blank is ``default``, an off-menu answer is
        asked again (and stops a piped run after three in a row)."""
        invalid = 0
        while True:
            answer = read_answer(prompt).strip() or default
            if answer in valid:
                return answer
            invalid += 1
            stop_if_out_of_step(invalid, prompt, f"one of {', '.join(valid)}")
            ui.info(f"      Please enter one of {', '.join(valid)} (blank for {default})")

    @staticmethod
    def _ask_band_labels(prompt: str, default: List[str]) -> List[str]:
        """Ask for a k-path as space-separated labels ("|" breaks the path):
        blank is ``default``; an answer that is not at least two labels is
        asked again (and stops a piped run after three in a row)."""
        invalid = 0
        while True:
            labels = read_answer(prompt).split()
            if not labels:
                return list(default)
            if (sum(1 for l in labels if l != "|") >= 2
                    and all(l == "|" or (l[0].isalpha() and l.replace("_", "").isalnum())
                            for l in labels)):
                return labels
            invalid += 1
            stop_if_out_of_step(invalid, prompt, "k-point labels such as G X M G")
            ui.info("      Please enter k-point labels such as G X M G (| starts a new segment)")

    def _get_advanced_opt_config(self) -> Dict[str, Any]:
        """Get advanced optimization configuration"""
        config = self._get_basic_opt_config()

        ui.info("\n    Advanced Optimization Setup:")

        # Method modifications - always ask
        config["method_settings"] = self._get_method_modifications()

        # Basis set modifications
        config["basis_settings"] = self._get_basis_modifications()

        # 3C composite methods are parametrized for one specific basis set;
        # pairing them with an inherited basis gives meaningless energies
        three_c_basis_map = {
            "HF3C": "MINIX",
            "HFSOL3C": "SOLMINIX",
            "PBEH3C": "def2-mSVP",
            "HSE3C": "def2-mSVP",
            "B973C": "mTZVP",
            "PBESOL03C": "SOLDEF2MSVP",
            "HSESOL3C": "SOLDEF2MSVP",
        }
        selected_3c = config["method_settings"].get("custom_functional")
        if selected_3c in three_c_basis_map:
            config["basis_settings"].pop("inherit_basis", None)
            config["basis_settings"]["new_basis"] = three_c_basis_map[selected_3c]
            ui.info(f"    {selected_3c} requires basis set {three_c_basis_map[selected_3c]}")

        # Custom tolerances
        ui.info("\n    Convergence tolerances:")
        config["custom_tolerances"] = self._get_custom_tolerances()

        self._ask_step_spin(config)
        self._ask_step_ppan(config)
        self._ask_step_kpoints(config)
        return config

    def _get_expert_opt_config(self, calc_type: str, step_num: int) -> Dict[str, Any]:
        """Get expert optimization configuration with full CRYSTALOptToD12.py integration"""
        ui.info(f"\n    Expert {calc_type} Setup:")

        # Skip individual vs shared question for initial step (D12s already have settings)
        if step_num == 1:
            ui.info("    Initial step - modifying existing D12 settings")
        else:
            # For subsequent OPT steps, ask if user wants per-material configs
            ui.info("    Material Configuration Strategy:")
            print("")
            ui.info("    1. Individual material handling (STRONGLY RECOMMENDED)")
            ui.info("       Process: Interactive setup (1x) → Automatic per-material optimization")
            ui.info("       Preserves: Symmetry, k-points, cell parameters, origin settings")
            ui.info("       Generates: Unique configuration file per material")
            print("       ")
            ui.info("    2. Batch uniform handling (USE WITH CAUTION)")
            ui.info("       Process: Interactive setup (1x) → Same config for all")
            ui.warn("       WARNING: Forces all materials to use first material's symmetry")
            ui.info("       Risk: Incorrect k-points, wrong space groups, failed calculations")

            config_choice = (
                input("    Choose configuration mode (1/2) [1]: ").strip() or "1"
            )

            if config_choice == "1":
                return self._get_per_material_expert_config(calc_type, step_num)

        # Copy required scripts early so we can use them
        self._copy_required_scripts_for_expert_mode()

        # Try to find a real D12 file from previous steps or current directory
        real_d12 = None
        
        # Search for D12 files in likely locations
        search_patterns = [
            f"workflow_outputs/*/step_{step_num-1:03d}_*/*/*.d12",
            f"workflow_inputs/step_{step_num:03d}_*/*.d12",
            "*.d12",
        ]
        
        for pattern in search_patterns:
            found_files = list(self.work_dir.glob(pattern))
            if found_files:
                real_d12 = found_files[0]
                ui.info(f"    Found D12 file for configuration: {real_d12.name}")
                break
                
        # Run CRYSTALOptToD12.py interactively NOW during planning
        # For OPT2, OPT3 etc., we pass "OPT" as calc type to CRYSTALOptToD12.py
        crystal_calc_type = "OPT" if calc_type.startswith("OPT") else calc_type
        # Pass the full calc_type (e.g., OPT2, OPT3) instead of just "OPT"
        expert_config = self._run_interactive_crystal_opt_config(calc_type, real_d12)

        if expert_config:
            # Add step-specific information
            expert_config["step_num"] = step_num
            expert_config["workflow_calc_type"] = (
                calc_type  # Keep original OPT2, OPT3 etc.
            )
            ui.ok(f"    Expert {calc_type} configuration completed successfully")
            return expert_config
        else:
            ui.err(f"    Expert {calc_type} configuration failed, falling back to advanced mode")
            return self._get_advanced_opt_config()

    def _get_method_modifications(self) -> Dict[str, Any]:
        """Get DFT method modification settings"""
        modifications = {}

        # Functional change - always ask which functional to use
        ui.info("      Select DFT functional (will inherit from previous if unchanged):")
        ui.info("        1: Keep current functional")
        ui.info("        2: PBE-D3 (GGA, fast and reliable)")
        ui.info("        3: B3LYP-D3 (hybrid, good for organics)")
        ui.info("        4: HSE06 (hybrid, accurate band gaps)")
        ui.info("        5: PBE0 (hybrid, general purpose)")
        ui.info("        6: M062X (meta-GGA, for kinetics)")
        ui.info("        7: Custom functional (select from full list)")

        invalid = 0
        while True:
            func_choice = input("      Choose functional (1-7) [1]: ").strip() or "1"
            if func_choice in ["1", "2", "3", "4", "5", "6", "7"]:
                break
            invalid += 1
            stop_if_out_of_step(invalid, "Choose functional (1-7)", "a number from 1 to 7")
            ui.info("      Please enter a number from 1 to 7")

        if func_choice == "1":
            modifications["inherit_functional"] = True
        elif func_choice == "7":
            # Custom functional: mace convert's method menus, with their D3 question (asked only for
            # the functionals CRYSTAL has D3 parameters for)
            modifications["custom_functional"] = self._select_custom_functional()
        else:
            # Map choices to functionals
            functional_map = {
                "2": "PBE",
                "3": "B3LYP",
                "4": "HSE06",
                "5": "PBE0",
                "6": "M062X",
            }
            modifications["new_functional"] = functional_map[func_choice]
            # Check if D3 dispersion should be added
            if func_choice in ["2", "3", "4", "5"]:
                modifications["use_dispersion"] = True

        return modifications

    def _select_custom_functional(self) -> str:
        """The step's functional through mace convert's method menus (_method_menus): the
        Hartree-Fock method, or the DFT functional with -D3 when its D3 was chosen."""
        chosen = _method_menus("      ")
        return chosen["hf_method"] if chosen["method"] == "HF" else chosen["functional"]

    @staticmethod
    def _toldee_hint(level: str) -> str:
        """'Standard 7', or 'Loose 6 (SP) / 7 (OPT)' when the TOLDEE depends on the step's type."""
        sp, opt = scf_tolerances(level, "SP")["TOLDEE"], scf_tolerances(level, "OPT")["TOLDEE"]
        name = SCF_TOLERANCE_PRESETS[level]["name"]
        return f"{name} {sp}" if sp == opt else f"{name} {sp} (SP) / {opt} (OPT)"

    def _get_custom_tolerances(self) -> Dict[str, Any]:
        """Get custom tolerance settings"""
        tolerances = {}

        # TOLINTEG
        ui.info("      TOLINTEG (Coulomb/exchange integral tolerances):")
        ui.info("        Blank keeps the previous step's value. Presets:")
        for level in PLANNER_LEVELS.values():
            ui.info(f"        {SCF_TOLERANCE_PRESETS[level]['name']}: {SCF_TOLERANCE_PRESETS[level]['TOLINTEG']}")
        custom_tolinteg = input("      New TOLINTEG [keep current]: ").strip()
        if custom_tolinteg:
            tolerances["TOLINTEG"] = custom_tolinteg

        # TOLDEE
        ui.info("\n      TOLDEE (SCF energy convergence):")
        ui.info("        Blank keeps the previous step's value. Presets: "
                + ", ".join(self._toldee_hint(level) for level in PLANNER_LEVELS.values()))
        custom_toldee = input("      New TOLDEE [keep current]: ").strip()
        if custom_toldee:
            try:
                tolerances["TOLDEE"] = int(custom_toldee)
            except ValueError:
                ui.err("      Invalid TOLDEE, keeping current")

        return tolerances

    def _create_expert_opt_template(
        self, config_path: Path, calc_type: str, step_num: int
    ):
        """Create expert configuration template for CRYSTALOptToD12.py"""
        template = {
            "calculation_type": "OPT",
            "step_number": step_num,
            "optimization_type": "FULLOPTG",
            "description": f"Expert configuration for {calc_type} step {step_num}",
            "created": datetime.now().isoformat(),
            # Base settings to inherit or modify
            "inherit_geometry": True,
            "inherit_basis_set": True,
            "inherit_method": True,
            # Customizable parameters
            "optimization_settings": opt_convergence("1", upper=True),
            # Advanced options (to be filled interactively)
            "method_modifications": {
                "change_functional": False,
                "new_functional": "",
                "change_basis": False,
                "new_basis": "",
                "change_grid": False,
                "new_grid": "",
            },
            "scf_modifications": {
                "change_tolerances": False,
                "TOLINTEG": "",
                "TOLDEE": "",
                "change_mixing": False,
                "FMIXING": "",
            },
            # Instructions for interactive use
            "_instructions": {
                "usage": "This file will be used by CRYSTALOptToD12.py for interactive configuration",
                "modify": "Set change_* flags to true and provide new values for customization",
                "inherit": "Set inherit_* flags to false to completely override settings",
            },
        }

        # Ensure directory exists
        config_path.parent.mkdir(parents=True, exist_ok=True)

        # Save template
        stop_if_answers_refused()      # a refused piped answer: no plan file (Rule B)
        with open(config_path, "w") as f:
            json.dump(template, f, indent=2)

        return template

    def _copy_required_scripts_for_expert_mode(self):
        """Copy required scripts early for expert mode configuration"""
        # With MACE setup, all scripts are already in PATH via setup_mace.py
        # No need to copy scripts to the working directory
        pass
    
    def _get_per_material_expert_d3_config(
        self, calc_type: str, step_num: int
    ) -> Dict[str, Any]:
        """Create individual expert D3 configurations for each material"""
        ui.info(f"\n    Creating per-material {calc_type} configurations...")
        
        # Find OUT files from SP step (or previous appropriate step)
        out_files = []
        prev_step = step_num - 1
        
        # Look for OUT files in likely locations
        search_patterns = [
            f"workflow_outputs/*/step_{prev_step:03d}_*/*/*.out",
            f"workflow_outputs/*/step_*_SP/*/*.out",  # Look for SP specifically
            "*.out",
        ]
        
        for pattern in search_patterns:
            found_files = list(self.work_dir.glob(pattern))
            if found_files:
                out_files.extend(found_files)
                break
                
        if not out_files:
            ui.info("    No OUT files found. Using single configuration mode.")
            return self._run_interactive_d3_config(calc_type, step_num)
            
        ui.info(f"    Found {len(out_files)} materials to configure")
        
        # Create config directory
        config_dir = (
            self.work_dir / "workflow_configs" / f"expert_{calc_type.lower()}_configs"
        )
        config_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy required scripts
        self._copy_required_scripts_for_expert_mode()
        
        # Find CRYSTALOptToD3.py
        local_script = self.work_dir / "CRYSTALOptToD3.py"
        if local_script.exists():
            script_path = local_script
        else:
            script_path = (
                Path(__file__).parent.parent.parent / "Crystal_d3" / "CRYSTALOptToD3.py"
            )
            
        if not script_path.exists():
            ui.err("    Error: CRYSTALOptToD3.py not found")
            return self._get_advanced_d3_config(calc_type)
            
        # Create individual configurations for each material
        material_configs = {}
        ui.info(f"\n    Creating per-material {calc_type} configurations...")
        ui.info(f"    Note: You will configure each material interactively")
        
        run_of = _run_names(out_files)        # the run names the engine looks the settings up by
        for i, out_file in enumerate(out_files):
            material_name = run_of[str(Path(out_file).resolve())]
            
            ui.info(f"\n    Material {i+1}/{len(out_files)}: {material_name}")
            ui.info(f"    Source file: {out_file.name}")
            
            # Create config file path
            config_file = (
                config_dir / f"{material_name}_{calc_type.lower()}_expert_config.json"
            )
            
            # Strip instance numbers for CRYSTALOptToD3.py compatibility
            base_calc_type = re.sub(r'\d+$', '', calc_type)
            
            # Run CRYSTALOptToD3.py interactively for this material
            cmd = [
                sys.executable,
                str(script_path),
                "--input",
                str(out_file),
                "--calc-type",
                base_calc_type,
                "--output-dir",
                str(config_dir),  # Temporary output for config generation
                "--save-config",
                "--options-file",
                str(config_file),
            ]
            
            try:
                ui.info(f"    Launching interactive configuration for {material_name}...")
                result = subprocess.run(cmd, cwd=str(self.work_dir))
                stop_if_step_stopped(result.returncode, "mace opt2d3")   # stopped on the piped answers: no defaults
                
                if result.returncode == 0 and config_file.exists():
                    material_configs[material_name] = {
                        "config_file": str(config_file),
                        "source_out": str(out_file),
                    }
                    ui.ok(f"      {material_name}: {calc_type} configuration saved")
                else:
                    ui.err(f"      {material_name}: Configuration failed or canceled")
                    
            except Exception as e:
                ui.err(f"      Error configuring {material_name}: {e}")
            
        if not material_configs:
            ui.err("    No configurations created successfully")
            return self._get_advanced_d3_config(calc_type)
            
        return {
            "expert_mode": True,
            "per_material_configs": True,
            "config_directory": str(config_dir),
            "material_configs": material_configs,
            "step_num": step_num,
            "workflow_calc_type": calc_type,
            "d3_config_mode": "expert",
        }
    
    def _create_base_expert_d3_config(
        self, calc_type: str, template_out: Path
    ) -> Optional[Dict[str, Any]]:
        """Create base expert D3 configuration using one OUT as template"""
        # Create temporary directory
        temp_dir = self.temp_dir / f"expert_d3_config_{calc_type.lower()}_base"
        temp_dir.mkdir(exist_ok=True)
        
        # Create sample files from template OUT
        sample_out = temp_dir / "sample.out"
        sample_f9 = temp_dir / "fort.9"
        
        # Copy the actual OUT file if it exists
        try:
            import shutil
            if template_out.exists():
                shutil.copy2(template_out, sample_out)
                ui.info(f"      Using real output file as template: {template_out.name}")
            else:
                raise FileNotFoundError("Template OUT file not found")
        except Exception as e:
            ui.warn(f"      Warning: Could not copy template OUT: {e}")
            # Create minimal dummy output file
            with open(sample_out, "w") as f:
                f.write("CRYSTAL23 OUTPUT\n")
                f.write("FINAL OPTIMIZED GEOMETRY - DIMENSIONALITY OF THE SYSTEM      3\n")
                f.write(
                    "LATTICE PARAMETERS (ANGSTROMS AND DEGREES) - BOHR = 0.5291772083 ANGSTROM\n"
                )
                f.write(
                    "A              B              C           ALPHA      BETA       GAMMA\n"
                )
                f.write(
                    "5.0000         5.0000         5.0000      90.000     90.000     90.000\n"
                )
                
        # Create dummy fort.9 file
        with open(sample_f9, "w") as f:
            f.write("DUMMY WAVEFUNCTION FILE\n")
            
        # Config file
        base_config_file = temp_dir / f"{calc_type.lower()}_base_config.json"
        
        # Find CRYSTALOptToD3.py
        local_script = self.work_dir / "CRYSTALOptToD3.py"
        if local_script.exists():
            script_path = local_script
        else:
            script_path = (
                Path(__file__).parent.parent.parent / "Crystal_d3" / "CRYSTALOptToD3.py"
            )
            
        # Strip any instance numbers for CRYSTALOptToD3.py compatibility
        base_calc_type = re.sub(r'\d+$', '', calc_type)
        
        ui.info(f"\n      Launching CRYSTALOptToD3.py for {calc_type} base configuration...")
        ui.info(f"      Note: This creates the base configuration for all materials")
        print("")
        
        # Run CRYSTALOptToD3.py interactively
        cmd = [
            sys.executable,
            str(script_path),
            "--input",
            str(sample_out),
            "--calc-type",
            base_calc_type,  # Pass stripped calc type (BAND2 -> BAND)
            "--output-dir",
            str(temp_dir),
            "--save-config",
            "--options-file",
            str(base_config_file),
        ]
        
        try:
            result = subprocess.run(cmd, cwd=str(self.work_dir))
            stop_if_step_stopped(result.returncode, "mace opt2d3")   # stopped on the piped answers: no defaults
            
            if result.returncode == 0 and base_config_file.exists():
                with open(base_config_file, "r") as f:
                    return json.load(f)
                    
        except Exception as e:
            ui.err(f"      Error running CRYSTALOptToD3.py: {e}")
            
        return None

    def _run_interactive_d3_config(
        self, calc_type: str, step_num: Optional[int] = None, real_out_path: Optional[Path] = None
    ) -> Optional[Dict[str, Any]]:
        """Run CRYSTALOptToD3.py interactively for expert D3 configuration"""
        # Find CRYSTALOptToD3.py
        local_script = self.work_dir / "CRYSTALOptToD3.py"
        if local_script.exists():
            script_path = local_script
        else:
            script_path = (
                Path(__file__).parent.parent.parent / "Crystal_d3" / "CRYSTALOptToD3.py"
            )

        if not script_path.exists():
            ui.err(f"      Error: CRYSTALOptToD3.py not found")
            return None

        # Create a temporary directory for configuration
        temp_dir = self.temp_dir / f"expert_d3_{calc_type.lower()}"
        temp_dir.mkdir(parents=True, exist_ok=True)

        # Create sample files for CRYSTALOptToD3.py to read
        sample_out = temp_dir / "sample.out"
        sample_f9 = temp_dir / "sample.f9"

        # Try to find a real .out file
        real_out_found = False
        
        # Use provided real .out if available
        if real_out_path and real_out_path.exists():
            source_out = real_out_path
            real_out_found = True
            ui.info(f"      Using provided output file: {source_out.name}")
        else:
            # Search for .out files
            out_search_dirs = [
                self.work_dir,
                self.work_dir.parent if self.work_dir.parent.exists() else None,
                Path.cwd(),
            ]

            for search_dir in out_search_dirs:
                if search_dir and search_dir.exists():
                    out_files = list(search_dir.glob("*.out"))
                    if out_files:
                        source_out = out_files[0]
                        ui.info(f"      Using real output file as template: {source_out.name}")
                        real_out_found = True
                        break
                        
        if real_out_found:
            try:
                # Copy the real .out file
                with open(source_out, "r") as f:
                    out_content = f.read()
                with open(sample_out, "w") as f:
                    f.write(out_content)
            except Exception as e:
                ui.warn(f"      Warning: Could not read output file: {e}")
                real_out_found = False
        
        # Also try to find a D12 file for extracting settings
        real_d12_found = False
        real_d12_path = None
        
        # Search for .d12 files
        d12_search_dirs = [
            self.work_dir,
            self.work_dir.parent if self.work_dir.parent.exists() else None,
            Path.cwd(),
        ]
        
        for search_dir in d12_search_dirs:
            if search_dir and search_dir.exists():
                d12_files = list(search_dir.glob("*.d12"))
                if d12_files:
                    real_d12_path = d12_files[0]
                    real_d12_found = True
                    break
                
        if not real_out_found:
            # Create a more informative dummy output file by extracting settings from D12
            if DummyFileCreator and real_d12_found and real_d12_path and real_d12_path.exists():
                creator = DummyFileCreator()
                d12_settings = creator.extract_d12_settings(real_d12_path)
                creator.create_dummy_out(sample_out, d12_settings)
                _stand_in_fermi(sample_out)
            elif DummyFileCreator:
                # Create minimal dummy output file
                creator = DummyFileCreator()
                creator.create_minimal_dummy_out(sample_out)
            else:
                # Fallback minimal output file
                with open(sample_out, "w") as f:
                    f.write("CRYSTAL23 OUTPUT\n")
                    f.write("FINAL OPTIMIZED GEOMETRY - DIMENSIONALITY OF THE SYSTEM      3\n")
                    f.write(
                        "LATTICE PARAMETERS (ANGSTROMS AND DEGREES) - PRIMITIVE CELL\n"
                    )
                    f.write(
                        "         A              B              C           ALPHA      BETA       GAMMA \n"
                    )
                    f.write(
                        "     5.00000000     5.00000000     5.00000000    90.000000  90.000000  90.000000\n"
                    )
                    f.write("\n")
                    f.write("TYPE OF CALCULATION :  RESTRICTED CLOSED SHELL\n")

        # Create a dummy fort.9 file
        with open(sample_f9, "w") as f:
            f.write("DUMMY WAVEFUNCTION FILE\n")

        ui.info(f"\n      Launching CRYSTALOptToD3.py for {calc_type} configuration...")
        ui.info(f"      Note: This is for configuration only - actual files will be processed during execution")
        print("")

        # Generate config filename with step info and timestamp to ensure uniqueness
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        step_str = f"step_{step_num}_" if step_num else ""
        config_filename = f"d3_{calc_type.lower()}_{step_str}config_{timestamp}.json"
        
        # Save in workflow_configs directory instead of temp
        config_dir = self.configs_dir / "expert_d3_configs"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_filepath = config_dir / config_filename
        
        # Build command
        cmd = [
            sys.executable,
            str(script_path),
            "--input",
            str(sample_out),
            "--calc-type",
            calc_type,
            "--output-dir",
            str(temp_dir),
            "--save-config",
            "--options-file",
            str(config_filepath),  # Use full path
        ]

        try:
            # Run interactively (no capture_output so user can interact)
            result = subprocess.run(cmd, cwd=str(self.work_dir))
            stop_if_step_stopped(result.returncode, "mace opt2d3")   # stopped on the piped answers: no defaults

            if result.returncode == 0:
                # Look for the saved configuration file
                # First check for the exact file we specified
                config_file = config_filepath
                
                if not config_file.exists():
                    # Fallback: CRYSTALOptToD3.py might save configs with different patterns
                    config_files = []
                    
                    # Try different naming patterns in both temp_dir and config_dir
                    patterns = [
                        f"d3_config_{calc_type}_*.json",  # With timestamp
                        f"d3_{calc_type.lower()}_config.json",  # Default name
                        f"d3_config_CHARGE+POTENTIAL_*.json",  # Special case
                        f"d3_charge+potential_config.json",  # Special case default
                        "d3_*_config.json",  # Any d3 config
                    ]
                    
                    search_dirs = [temp_dir, config_dir]
                    for search_dir in search_dirs:
                        for pattern in patterns:
                            config_files.extend(list(search_dir.glob(pattern)))
                    
                    # Remove duplicates
                    config_files = list(set(config_files))
                    
                    if config_files:
                        # Use the most recent config file
                        config_file = max(config_files, key=lambda p: p.stat().st_mtime)
                    else:
                        config_file = None
                
                if config_file and config_file.exists():
                    
                    # Load the saved configuration
                    with open(config_file, "r") as f:
                        saved_config = json.load(f)

                    # Convert to our workflow config format
                    workflow_config = {
                        "expert_mode": True,
                        "expert_config_file": str(config_file),
                        "d3_settings": saved_config,
                        "calculation_type": calc_type,
                        "source": "CRYSTALOptToD3.py",
                    }

                    ui.ok(f"      Configuration saved: {config_file.name}")
                    return workflow_config
                else:
                    ui.warn(f"      Warning: No configuration file found after running CRYSTALOptToD3.py")
                    return None

        except Exception as e:
            ui.err(f"      Error running CRYSTALOptToD3.py: {e}")

        return None


    def _create_base_expert_config(
        self, calc_type: str, template_d12: Path
    ) -> Optional[Dict[str, Any]]:
        """Create base expert configuration using one D12 as template"""
        # Create temporary directory
        temp_dir = self.temp_dir / f"expert_config_{calc_type.lower()}_base"
        temp_dir.mkdir(exist_ok=True)

        # Create sample files from template D12
        sample_out = temp_dir / "sample.out"
        sample_d12 = temp_dir / "sample.d12"

        # Copy the actual D12 file so all settings are preserved
        try:
            import shutil
            shutil.copy2(template_d12, sample_d12)
        except Exception as e:
            ui.err(f"      Error copying template D12: {e}")
            return None

        # Use DummyFileCreator to create proper dummy output file
        if DummyFileCreator:
            creator = DummyFileCreator()
            d12_settings = creator.extract_d12_settings(template_d12)
            creator.create_dummy_out(sample_out, d12_settings)
            _stand_in_fermi(sample_out)
        else:
            # Fallback to minimal dummy file
            with open(sample_out, "w") as f:
                f.write("CRYSTAL23 OUTPUT\n")
                f.write("FINAL OPTIMIZED GEOMETRY - DIMENSIONALITY OF THE SYSTEM      3\n")
                f.write("LATTICE PARAMETERS (ANGSTROMS AND DEGREES) - PRIMITIVE CELL\n")
                f.write("         A              B              C           ALPHA      BETA       GAMMA \n")
                f.write("     5.00000000     5.00000000     5.00000000    90.000000  90.000000  90.000000\n")
                f.write("\n")
                f.write("TYPE OF CALCULATION :  RESTRICTED CLOSED SHELL\n")
                f.write("KOHN-SHAM HAMILTONIAN\n")
                f.write("\n")
                f.write("(EXCHANGE)[CORRELATION] FUNCTIONAL:(BECKE 88)[LEE-YANG-PARR]\n")
                f.write("\n")
                f.write("== SCF ENDED - CONVERGENCE ON ENERGY      E(AU) -1.0000000000000E+02 CYCLES   1\n")

        # Config file
        base_config_file = temp_dir / f"{calc_type.lower()}_base_config.json"

        # Find CRYSTALOptToD12.py
        local_script = self.work_dir / "CRYSTALOptToD12.py"
        if local_script.exists():
            script_path = local_script
        else:
            script_path = (
                Path(__file__).parent.parent.parent / "Crystal_d12" / "CRYSTALOptToD12.py"
            )

        # Strip any instance numbers for CRYSTALOptToD12.py compatibility
        # Handle up to 99 instances (OPT, OPT2, OPT3, ..., OPT99)
        base_calc_type = re.sub(r'\d+$', '', calc_type)
        
        # Run CRYSTALOptToD12.py with calc-type to skip the menu
        cmd = [
            sys.executable,
            str(script_path),
            "--out-file",
            str(sample_out),
            "--d12-file",
            str(sample_d12),
            "--output-dir",
            str(temp_dir),
            "--calc-type",
            base_calc_type,  # Pass stripped calc type to skip the menu (OPT2 -> OPT)
            "--save-options",
            "--options-file",
            str(base_config_file),
        ]

        try:
            result = subprocess.run(cmd, cwd=str(self.work_dir))
            stop_if_step_stopped(result.returncode, "mace opt2d12")   # stopped on the piped answers: no defaults

            if result.returncode == 0 and base_config_file.exists():
                with open(base_config_file, "r") as f:
                    return json.load(f)

        except Exception as e:
            ui.err(f"      Error running CRYSTALOptToD12.py: {e}")

        return None

    def _get_per_material_expert_config(
        self, calc_type: str, step_num: int
    ) -> Dict[str, Any]:
        """Create individual expert configurations for each material"""
        ui.info(f"\n    Creating per-material {calc_type} configurations...")

        # Find D12 files from previous step
        d12_files = []
        prev_step = step_num - 1

        # Look for D12 files in likely locations
        search_patterns = [
            f"workflow_outputs/*/step_{prev_step:03d}_*/*/*.d12",
            f"workflow_inputs/step_{prev_step:03d}_*/*.d12",
            "*.d12",
        ]

        for pattern in search_patterns:
            found_files = list(self.work_dir.glob(pattern))
            if found_files:
                d12_files.extend(found_files)
                break

        if not d12_files:
            ui.info("    No D12 files found. Using single configuration mode.")
            return self._run_interactive_crystal_opt_config(calc_type)

        ui.info(f"    Found {len(d12_files)} materials to configure")

        # Create config directory
        config_dir = (
            self.work_dir / "workflow_configs" / f"expert_{calc_type.lower()}_configs"
        )
        config_dir.mkdir(parents=True, exist_ok=True)

        # Copy required scripts
        self._copy_required_scripts_for_expert_mode()

        # Find CRYSTALOptToD12.py
        local_script = self.work_dir / "CRYSTALOptToD12.py"
        if local_script.exists():
            script_path = local_script
        else:
            script_path = (
                Path(__file__).parent.parent.parent / "Crystal_d12" / "CRYSTALOptToD12.py"
            )

        if not script_path.exists():
            ui.err("    Error: CRYSTALOptToD12.py not found")
            return self._get_advanced_opt_config()

        # First, create base configuration using first D12 as template
        ui.info("\n    Creating base configuration...")
        base_config = self._create_base_expert_config(calc_type, d12_files[0])

        if not base_config:
            ui.err("    Failed to create base configuration")
            return self._get_advanced_opt_config()

        ui.ok("    Base configuration created")

        # Now create per-material configs by modifying only symmetry fields
        material_configs = {}

        ui.info(f"\n    Creating per-material symmetry configurations...")
        run_of = _run_names(d12_files)        # the run names the engine looks the settings up by
        for i, d12_file in enumerate(d12_files):
            material_name = run_of[str(Path(d12_file).resolve())]

            # Extract symmetry settings from this D12
            if DummyFileCreator:
                creator = DummyFileCreator()
                symmetry_settings = creator.extract_d12_settings(d12_file)
            else:
                # Fallback to basic settings
                symmetry_settings = {
                    "spacegroup": 1,
                    "origin_setting": "0 0 0",
                    "dimensionality": "CRYSTAL"
                }

            # Create material-specific config by updating base config
            material_config = base_config.copy()
            material_config.update(
                {
                    "spacegroup": symmetry_settings.get("spacegroup", 1),
                    "origin_setting": symmetry_settings.get("origin_setting", "0 0 0"),
                    "dimensionality": symmetry_settings.get(
                        "dimensionality", "CRYSTAL"
                    ),
                    # Set write_only_unique based on space group
                    "write_only_unique": symmetry_settings.get("spacegroup", 1) != 1,
                    # Ensure correct calculation type
                    "calculation_type": calc_type,
                }
            )
            
            # Add calculated k-points if available
            if symmetry_settings.get("k_points"):
                material_config["k_points"] = symmetry_settings["k_points"]
                
            # Store cell parameters if extracted
            if symmetry_settings.get("cell_parameters"):
                material_config["cell_parameters"] = symmetry_settings["cell_parameters"]

            # Save material-specific config
            config_file = (
                config_dir / f"{material_name}_{calc_type.lower()}_expert_config.json"
            )
            stop_if_answers_refused()      # a refused piped answer: no plan file (Rule B)
            with open(config_file, "w") as f:
                json.dump(material_config, f, indent=2)

            material_configs[material_name] = {
                "config_file": str(config_file),
                "source_d12": str(d12_file),
            }

            kpoints_str = material_config.get('k_points', 'not calculated')
            ui.ok(f"      {material_name}: spacegroup={material_config['spacegroup']}, "
                + f"origin={material_config['origin_setting']}, k-points={kpoints_str}")

        if not material_configs:
            ui.err("    No configurations created successfully")
            return self._get_advanced_opt_config()

        return {
            "expert_mode": True,
            "per_material_configs": True,
            "config_directory": str(config_dir),
            "material_configs": material_configs,
            "step_num": step_num,
            "workflow_calc_type": calc_type,
        }

    def _run_interactive_crystal_opt_config(
        self, calc_type: str, real_d12_path: Optional[Path] = None
    ) -> Optional[Dict[str, Any]]:
        """Run CRYSTALOptToD12.py interactively for expert configuration"""
        # Find CRYSTALOptToD12.py
        local_script = self.work_dir / "CRYSTALOptToD12.py"
        if local_script.exists():
            script_path = local_script
        else:
            script_path = (
                Path(__file__).parent.parent.parent / "Crystal_d12" / "CRYSTALOptToD12.py"
            )

        if not script_path.exists():
            ui.err(f"      Error: CRYSTALOptToD12.py not found")
            return None

        # Create a temporary output and D12 file for configuration (none after a refused piped answer: Rule B; the
        # sample below is converted in this process, where the refusal would stop it unsaid)
        stop_if_answers_refused()
        temp_dir = self.temp_dir / f"expert_config_{calc_type.lower()}"
        temp_dir.mkdir(exist_ok=True)

        # Create minimal sample files for CRYSTALOptToD12.py to read
        sample_out = temp_dir / "sample.out"
        sample_d12 = temp_dir / "sample.d12"

        # Try to find and copy a real D12 file
        real_d12_found = False
        
        # Use provided real D12 if available
        if real_d12_path and real_d12_path.exists():
            source_d12 = real_d12_path
            real_d12_found = True
            ui.info(f"      Using provided D12 as template: {source_d12.name}")
        else:
            # Search for D12 files
            d12_search_dirs = [
                self.work_dir,
                self.work_dir.parent if self.work_dir.parent.exists() else None,
                Path.cwd(),
            ]

            for search_dir in d12_search_dirs:
                if search_dir and search_dir.exists():
                    d12_files = list(search_dir.glob("*.d12"))
                    if d12_files:
                        # Copy the first D12 file found
                        source_d12 = d12_files[0]
                        ui.info(f"      Using real D12 as template: {source_d12.name}")
                        real_d12_found = True
                        break
                        
        if real_d12_found:
            try:
                with open(source_d12, "r") as f:
                    lines = f.readlines()

                # Copy the actual D12 file so all settings are preserved
                import shutil
                shutil.copy2(source_d12, sample_d12)

            except Exception as e:
                ui.warn(f"      Warning: Could not process D12 file: {e}")
                real_d12_found = False

        structures = sorted([*self.work_dir.glob("*.cif"), *self.work_dir.glob("*.mcif")])
        if not real_d12_found and structures:
            # no CRYSTAL deck yet (a step after a QE or LAMMPS step): the deck the hand-off writes from the plan's
            # input structure (F456-210), at the method the plan converts the CIFs with (F456-V2F-2)
            from mace.codes.crystal import handoff_in
            from mace.core.refusal import RefusedError
            try:
                deck, said = handoff_in.plan_sample(structures[0],
                                                    re.sub(r'\d+$', '', calc_type), temp_dir / "sample_from_cif",
                                                    conversion=getattr(self, "auto_cif_config", None))
                sample_d12.write_bytes(deck.read_bytes())
                real_d12_found = True
                ui.info(f"      {said}")
            except (RefusedError, ValueError, OSError) as exc:
                ui.warn(f"      Warning: no deck from the input structure: {exc}")
        if not real_d12_found:
            ui.info("      No real D12 found, using minimal template")
            # Fall back to minimal template
            with open(sample_d12, "w") as f:
                f.write("Sample D12 for configuration\n")
                f.write("CRYSTAL\n")
                f.write("0 0 0\n")
                f.write("1\n")
                f.write("5.0 5.0 5.0 90.0 90.0 90.0\n")
                f.write("1\n")
                f.write("6 0.0 0.0 0.0\n")
                f.write("OPTGEOM\n")
                f.write("FULLOPTG\n")
                f.write("ENDOPT\n")
                f.write("END\n")

        # Try to find corresponding .out file if we have a real D12
        real_out_found = False
        if real_d12_path and real_d12_path.exists():
            # Look for corresponding .out file
            out_path = real_d12_path.with_suffix('.out')
            if out_path.exists():
                try:
                    # Copy the real .out file
                    with open(out_path, "r") as f:
                        out_content = f.read()
                    with open(sample_out, "w") as f:
                        f.write(out_content)
                    real_out_found = True
                    ui.info(f"      Using real output file: {out_path.name}")
                except Exception as e:
                    ui.warn(f"      Warning: Could not read output file: {e}")
                    
        if not real_out_found:
            # Write minimal output file using DummyFileCreator
            if DummyFileCreator:
                creator = DummyFileCreator()
                creator.create_minimal_dummy_out(sample_out)
            else:
                # Fallback
                with open(sample_out, "w") as f:
                    f.write("CRYSTAL23 OUTPUT\n")
                    f.write("FINAL OPTIMIZED GEOMETRY - DIMENSIONALITY OF THE SYSTEM      3\n")
                    f.write(
                        "LATTICE PARAMETERS (ANGSTROMS AND DEGREES) - BOHR = 0.5291772083 ANGSTROM\n"
                    )
                    f.write(
                        "A              B              C           ALPHA      BETA       GAMMA\n"
                    )
                    f.write(
                        "5.0000         5.0000         5.0000      90.000     90.000     90.000\n"
                    )
                    # Add Method line to avoid AttributeError
                    f.write("\nMETHOD SECTION\n")
                    f.write("Method: DFT (B3LYP)\n")
                    f.write("END OF METHOD SECTION\n")

        # Create a JSON config file to save the results
        config_file = temp_dir / f"{calc_type.lower()}_expert_config.json"

        # Strip any instance numbers for CRYSTALOptToD12.py compatibility
        # Handle up to 99 instances (OPT, OPT2, OPT3, ..., OPT99)
        base_calc_type = re.sub(r'\d+$', '', calc_type)
        
        # Display appropriate calc type in messages
        display_calc_type = calc_type
        if calc_type.startswith('OPT') and calc_type != 'OPT':
            display_calc_type = f"{calc_type} (Optimization)"
        
        ui.info(f"\n      Launching CRYSTALOptToD12.py for Expert {display_calc_type} configuration...")

        # Build command with calc-type to pre-select calculation type
        # But still run interactively like the D3 scripts do
        cmd = [
            sys.executable,
            str(script_path),
            "--out-file",
            str(sample_out),
            "--d12-file",
            str(sample_d12),
            "--output-dir",
            str(temp_dir),
            "--calc-type",
            base_calc_type,  # Pre-select calc type but stay interactive (OPT2 -> OPT)
            "--save-options",
            "--options-file",
            str(config_file),
        ]

        try:
            # Run interactively (no capture_output so user can interact)
            result = subprocess.run(cmd, cwd=str(self.work_dir))
            stop_if_step_stopped(result.returncode, "mace opt2d12")   # stopped on the piped answers: no defaults

            if result.returncode == 0 and config_file.exists():
                # Load the saved configuration
                with open(config_file, "r") as f:
                    saved_config = json.load(f)

                # Convert to our workflow config format
                # Ensure the saved config has the correct calculation type
                # For FREQ calculations, always use "FREQ" not FREQ2, FREQ3, etc.
                if calc_type.startswith("FREQ"):
                    saved_config["calculation_type"] = "FREQ"
                else:
                    saved_config["calculation_type"] = calc_type

                # Save the corrected config back to file
                stop_if_answers_refused()      # a refused piped answer: no plan file (Rule B)
                with open(config_file, "w") as f:
                    json.dump(saved_config, f, indent=2)

                expert_config = {
                    "expert_mode": True,
                    "interactive_setup": False,  # Already done
                    "crystal_opt_config": saved_config,
                    "source": "CRYSTALOptToD12.py",
                    "calculation_type": calc_type,
                    "inherit_geometry": True,
                    "config_file": str(config_file),
                    "options_file": str(config_file),  # Store path to saved options
                }

                return expert_config
            else:
                ui.err(f"      CRYSTALOptToD12.py configuration failed or was canceled")
                return None

        except Exception as e:
            ui.err(f"      Error running CRYSTALOptToD12.py: {e}")
            return None

    def get_custom_sp_settings(self) -> Dict[str, Any]:
        """Get custom single point settings"""
        return {"modify_functional": False, "modify_basis": False, "modify_grid": False}

    def get_safe_choice_input(
        self, prompt: str, valid_choices: list, default: str = None
    ) -> str:
        """Get user choice with validation against a list of valid options"""
        invalid = 0
        while True:
            if default:
                user_input = read_answer(f"{prompt} [{default}]: ").strip() or default
            else:
                user_input = read_answer(f"{prompt}: ").strip()

            if user_input in valid_choices:
                return user_input
            else:
                invalid += 1
                stop_if_out_of_step(invalid, prompt, f"one of {', '.join(valid_choices)}")
                ui.warn(f"Invalid choice '{user_input}'. Valid options: {', '.join(valid_choices)}")
                continue

    def _ask_transport_k(self) -> Dict[str, Any]:
        """A TRANSPORT step's k mesh, as opt2d3 asks it (Crystal_d3/d3_config.transport_mesh): a preset
        spacing (Standard by default), the parent's mesh, another spacing, or an IS as given."""



        from mace.codes.crystal.d3 import d3_config as C
        ui.info("\n  k-point mesh for the transport distribution (each structure's IS follows from the spacing;")
        ui.info("  never coarser than its SCF's):")
        ui.info("    1. Screening - the parent SCF's mesh")
        std = "/".join(f"{C.TRANSPORT_K_STANDARD[d]:g}" for d in (3, 2, 1))
        fine = "/".join(f"{C.TRANSPORT_K_FINE[d]:g}" for d in (3, 2, 1))
        ui.info(f"    2. Standard - {std} 1/Å k spacing (3D/2D/1D)")
        ui.info(f"    3. Fine - {fine} 1/Å k spacing (3D/2D/1D)")
        ui.info("    4. Another k spacing (1/Å)")
        ui.info("    5. A shrinking factor IS, as given")
        choice = self.get_safe_integer_input("  Select k-point mesh [2]: ", 2, min_val=1, max_val=5)
        if choice <= 3:
            return {"k_resolution": C.TRANSPORT_K_RESOLUTIONS[choice - 1]}
        if choice == 4:
            return {"k_resolution": "spacing", "k_spacing": self.get_safe_float_input(
                f"  k-point spacing (1/Å) [{C.TRANSPORT_K_STANDARD[3]:g}]: ", C.TRANSPORT_K_STANDARD[3], min_val=1e-6)}
        return {"k_resolution": "is", "newk_is": self.get_safe_integer_input("  NEWK shrinking factor IS [12]: ", 12)}

    def _ask_doss_resolution(self) -> Dict[str, Any]:
        """A DOSS step's energy resolution, as opt2d3 asks it (Crystal_d3/d3_config): a preset step
        (Standard by default), another step, or a number of points written as given."""



        from mace.codes.crystal.d3 import d3_config as C
        ui.info("\n  Energy resolution (the energy step of the DOS grid; each structure's points follow from it):")
        ui.info(f"    1. Screening - {C.DOSS_STEP_PRESETS['screening']} eV step")
        ui.info(f"    2. Standard - {C.DOSS_STEP_PRESETS['standard']} eV step")
        ui.info(f"    3. Fine - {C.DOSS_STEP_PRESETS['fine']} eV step")
        ui.info("    4. Another energy step (eV)")
        ui.info("    5. A number of energy points, as given (e.g. 1000 to screen many structures)")
        choice = self.get_safe_integer_input("  Select energy resolution [2]: ", 2, min_val=1, max_val=5)
        if choice <= 3:
            out = {"energy_resolution": C.DOSS_RESOLUTIONS[choice - 1], "n_points": "auto"}
        elif choice == 4:
            step = self.get_safe_float_input(f"  DOS energy step (eV) [{C.DOSS_DEFAULT_STEP_EV}]: ",
                                             C.DOSS_DEFAULT_STEP_EV, min_val=1e-6)
            out = {"energy_resolution": "step", "energy_step_ev": step, "n_points": "auto"}
        else:
            out = None
        if out is not None:
            # opt2d3's default: over every band (core levels to the highest virtual bands) a fine step needs
            # tens of thousands of points, so above DOSS_WINDOW_OFFER_NPTS the deck covers a window around E_F
            # (3D, 2D; its bounds moved into band gaps by a BAND run of the SCF), or a 1D structure's valence and
            # low conduction bands by index, since CRYSTAL needs a window's bounds in gaps (the deck writer applies
            # it per material, as every route does); No keeps every band
            lo, hi = C.DOSS_DEFAULT_WINDOW_EV
            ui.info(f"\n  Over all bands this step needs more than {C.DOSS_WINDOW_OFFER_NPTS} points for most "
                    "structures (the core levels are hundreds of eV below E_F).")
            if yes_no_prompt(f"  Use a window around E_F ({lo:g} to +{hi:g} eV; a 1D structure: its bands by "
                             f"index) instead?", "yes"):
                lo_ev = self.get_safe_float_input(f"  Window below E_F (eV) [{lo:g}]: ", lo, max_val=-1e-6)
                hi_ev = self.get_safe_float_input(f"  Window above E_F (eV) [{hi:g}]: ", hi, min_val=1e-6)
                if (lo_ev, hi_ev) != (lo, hi):
                    out["energy_window"] = list(C.doss_window_ha(lo_ev, hi_ev))
                raw = read_answer("  1D: conduction bands above the highest occupied band [auto]: ").strip().lower()
                while raw not in ("", "auto") and not (raw.isdigit() and int(raw) >= 1):
                    raw = read_answer("  A number of bands (at least 1), or Enter for auto: ").strip().lower()
                if raw not in ("", "auto"):
                    out["conduction_bands"] = int(raw)
            else:
                out["all_bands"] = True
            return out
        return {"energy_resolution": "points",
                "n_points": self.get_safe_integer_input("  Number of energy points [1000]: ", 1000, min_val=2,
                                                        max_val=C.DOSS_MAX_NPTS)}

    def get_safe_integer_input(
        self, prompt: str, default: int, min_val: int = 1, max_val: int = None
    ) -> int:
        """Get integer input with validation and re-prompting on error"""
        invalid = 0
        while True:
            user_input = read_answer(prompt).strip()
            if not user_input:
                return default

            try:
                value = int(user_input)
                if value < min_val:
                    message = f"Value must be at least {min_val}. Please try again."
                elif max_val and value > max_val:
                    message = f"Value must be at most {max_val}. Please try again."
                else:
                    return value
            except ValueError:
                message = f"Invalid input '{user_input}'. Please enter a number."
            invalid += 1
            stop_if_out_of_step(invalid, prompt, "a whole number in range")
            ui.warn(f"          {message}")

    def get_safe_float_input(self, prompt: str, default=None, min_val=None, max_val=None):
        """Read a number, asking again on anything else.

        A blank answer returns ``default`` exactly as passed (an int default
        stays an int); with no default a blank answer is asked again.
        """
        invalid = 0
        while True:
            user_input = read_answer(prompt).strip()
            if not user_input and default is not None:
                return default
            try:
                value = float(user_input)
            except ValueError:
                message = (f"Invalid input '{user_input}'. Please enter a number." if user_input
                           else "Please enter a number.")
            else:
                if min_val is not None and value < min_val:
                    message = f"Value must be at least {min_val}. Please try again."
                elif max_val is not None and value > max_val:
                    message = f"Value must be at most {max_val}. Please try again."
                else:
                    return value
            invalid += 1
            stop_if_out_of_step(invalid, prompt, "a number in range")
            ui.warn(f"          {message}")

    def get_safe_float_list_input(self, prompt: str, default: list) -> list:
        """Read space-separated numbers, asking again if any is not a number.
        A blank answer returns ``default``."""
        invalid = 0
        while True:
            user_input = read_answer(prompt).strip()
            if not user_input:
                return default
            try:
                return [float(x) for x in user_input.split()]
            except ValueError:
                invalid += 1
                stop_if_out_of_step(invalid, prompt, "numbers separated by spaces")
                ui.warn(f"          Invalid input '{user_input}'. Please enter numbers separated by spaces.")

    def get_safe_memory_input(self, prompt: str, default: str) -> str:
        """Get memory input with validation"""
        import re

        invalid = 0
        while True:
            user_input = read_answer(prompt).strip()
            if not user_input:
                return default

            # A number with its unit, G or M (optional B), as `mace submit -i`
            # takes it. A bare number is refused: it used to become <n>G per
            # CPU ("4096" -> 4096G, a job that can never be scheduled), and
            # K was taken although no job needs memory in kilobytes.
            if re.fullmatch(r"\d+[GM]B?", user_input, re.IGNORECASE):
                return user_input.upper()
            else:
                invalid += 1
                stop_if_out_of_step(invalid, prompt, "a memory size such as 5G or 4000M")
                ui.warn(f"          Invalid memory format '{user_input}'.")
                ui.info(f"          Valid formats: 4G, 4GB, 4000M, 4000MB")
                ui.info(f"          Examples: 5G, 48G, 4000M")
                continue

    def get_safe_walltime_input(self, prompt: str, default: str) -> str:
        """Get walltime input with validation"""
        import re

        invalid = 0
        while True:
            user_input = read_answer(prompt).strip()
            if not user_input:
                return default

            # Valid walltime formats: HH:MM:SS, D-HH:MM:SS, DD-HH:MM:SS
            patterns = [
                r"^\d{1,2}:\d{2}:\d{2}$",  # HH:MM:SS
                r"^\d-\d{1,2}:\d{2}:\d{2}$",  # D-HH:MM:SS
                r"^\d{1,2}-\d{1,2}:\d{2}:\d{2}$",  # DD-HH:MM:SS
            ]

            if any(re.match(pattern, user_input) for pattern in patterns):
                return user_input
            else:
                invalid += 1
                stop_if_out_of_step(invalid, prompt, "a walltime such as 24:00:00 or 3-00:00:00")
                ui.warn(f"          Invalid walltime format '{user_input}'.")
                ui.info(f"          Valid formats: HH:MM:SS, D-HH:MM:SS, or DD-HH:MM:SS")
                ui.info(f"          Examples: 24:00:00, 3-00:00:00, 7-00:00:00")
                continue

    def prompt_node_exclusion(self) -> Optional[str]:
        """Prompt user for node exclusion configuration"""
        if not self.node_manager:
            return None

        ui.info("\n        " + "="*60)
        ui.info("        SLURM Node Exclusion Configuration")
        ui.info("        " + "="*60)

        ui.info("\n        Select node exclusion option:")
        menu = site_menu(PLANNER_MENU)
        for line in self.node_manager.menu_lines(menu):
            ui.info(f"        {line}")

        choice = menu_choice(menu, input(
            f"\n        Enter choice [1-{len(menu)}] "
            f"(default: {menu_default_answer(menu)}): "))

        if choice == "none":
            ui.info("        No node exclusions will be applied.")
            return None

        elif choice == "amd20":
            # Exclude AMD20 nodes
            ui.info("        Querying SLURM for all AMD20 nodes (amr + nvf)...")
            amd20_nodes = self.node_manager.get_amd20_nodes()
            if amd20_nodes:
                amr_count = sum(1 for n in amd20_nodes if n.startswith('amr-'))
                nvf_count = sum(1 for n in amd20_nodes if n.startswith('nvf-'))
                ui.info(f"        Found {len(amd20_nodes)} AMD20 nodes:")
                ui.info(f"          - amr (AMD EPYC 7452): {amr_count} nodes")
                ui.info(f"          - nvf (AMD EPYC 7452 + V100): {nvf_count} nodes")
                exclude_str = self.node_manager.create_exclude_string(amd20_nodes)
                ui.info(f"        Exclude string: {exclude_str}")
                return exclude_str
            else:
                ui.warn("        Warning: No AMD20 nodes found")
                return None

        elif choice == "mendoza":
            exclude_str = self.node_manager.mendoza_exclude_string()
            ui.info(f"        Excluding Mendoza nodes: {exclude_str}")
            notice = self.node_manager.stale_exclusion_notice()
            if notice:
                ui.warn(f"        {notice}")
            return exclude_str

        elif choice == "by_type":
            return self._exclude_by_type_prompt()

        elif choice == "manual":
            return self._custom_exclusion_prompt()

        else:
            ui.err("        Invalid choice. No exclusions will be applied.")
            return None

    def _exclude_by_type_prompt(self) -> Optional[str]:
        """Handle exclusion of all nodes by type"""
        known = self.node_manager.node_types()
        ui.info("\n        Available node types:")
        for i, node_type in enumerate(known, 1):
            ui.info(f"        {i}) {node_type}")
        ui.info(f"        {len(known) + 1}) Enter custom type")

        choice = input(
            f"\n        Select node type [1-{len(known) + 1}]: "
        ).strip()

        try:
            choice_num = int(choice)
            if 1 <= choice_num <= len(known):
                node_type = known[choice_num - 1]
            elif choice_num == len(known) + 1:
                node_type = input("        Enter custom node type prefix: ").strip()
            else:
                ui.err("        Invalid choice.")
                return None
        except ValueError:
            ui.err("        Invalid input.")
            return None

        ui.info(f"\n        Querying SLURM for all '{node_type}' nodes...")
        nodes = self.node_manager.query_nodes_by_type(node_type)

        if not nodes:
            ui.info(f"        No nodes found for type '{node_type}'")
            return None

        ui.info(f"        Found {len(nodes)} nodes: {nodes[0]} to {nodes[-1]}")

        confirm = input(
            f"\n        Exclude all {len(nodes)} '{node_type}' nodes? [y/N]: "
        ).strip().lower()

        if confirm == 'y':
            exclude_str = self.node_manager.create_exclude_string(nodes)
            ui.info(f"        Exclude string: {exclude_str}")
            return exclude_str
        else:
            ui.info("        Exclusion canceled.")
            return None

    def _custom_exclusion_prompt(self) -> Optional[str]:
        """Handle custom node exclusion list"""
        single, ranges = self.node_manager.node_examples()
        ui.info("\n        Enter nodes to exclude (comma-separated).")
        ui.info("        Examples:")
        ui.info(f"          - Single nodes: {single}")
        ui.info(f"          - With ranges: {ranges}")

        custom_input = input("\n        Nodes to exclude: ").strip()

        if not custom_input:
            ui.info("        No exclusions specified.")
            return None

        # Check if already in SLURM format
        if '[' in custom_input and ']' in custom_input:
            ui.info(f"        Using provided exclude string: {custom_input}")
            return custom_input

        exclude_str = self.node_manager.exclude_string_from_node_list(
            custom_input, warn=lambda m: ui.warn(f"        {m}")
        )
        ui.info(f"        Compact exclude string: {exclude_str}")

        return exclude_str

    def copy_and_customize_scripts(
        self, step_configs: Dict[str, Dict[str, Any]], workflow_id: str, queue_config: Dict[str, Any]
    ):
        """Copy and customize all SLURM scripts for the workflow"""
        self._heading("Scripts and files")

        scripts_dir = self.work_dir / "workflow_scripts"
        scripts_dir.mkdir(exist_ok=True)
        # Other workflows in this folder keep the templates they have now.
        from mace.workflow.context import freeze_shared_scripts
        freeze_shared_scripts(self.work_dir, workflow_id)

        bin_scripts_dir = TEMPLATE_DIR

        # Copy SLURM scripts
        for step_key, config in step_configs.items():
            if "slurm_config" in config:
                slurm_config = config["slurm_config"]

                for script_name, script_config in slurm_config["scripts"].items():
                    # Add workflow_id to script_config for context environment variables
                    script_config['workflow_id'] = workflow_id
                    self.create_customized_script(
                        bin_scripts_dir, scripts_dir, script_config, step_key, queue_config
                    )

        # Copy additional required files
        self.copy_additional_files(bin_scripts_dir, workflow_id)

    def create_customized_script(
        self,
        bin_dir: Path,
        scripts_dir: Path,
        script_config: Dict[str, Any],
        step_key: str,
        queue_config: Dict[str, Any],
    ):
        """Create a customized version of a SLURM script"""

        source_script = bin_dir / script_config["source_script"]
        target_script = scripts_dir / script_config["step_specific_name"]

        ui.info(f"    Creating {target_script.name} for {step_key}")

        if not source_script.exists():
            ui.warn(f"      Warning: Source script {source_script} not found")
            return

        # Read source script
        with open(source_script, "r") as f:
            content = f.read()

        # Apply customizations
        modified_content = self.apply_script_customizations(content, script_config, queue_config)

        # Write customized script
        stop_if_answers_refused()      # a refused piped answer: no plan file (Rule B)
        with open(target_script, "w") as f:
            f.write(modified_content)

        # Make executable
        target_script.chmod(0o755)

        ui.ok(f"      Created: {target_script}")
        ui.info(f"      Resources: {script_config['resources']['ntasks']} cores, "
            f"{script_config['resources']['walltime']} walltime")

    def apply_script_customizations(
        self, content: str, script_config: Dict[str, Any], queue_config: Dict[str, Any]
    ) -> str:
        """Apply resource and directive customizations to script content"""

        resources = script_config["resources"]
        # A plan from before 1.1.5 may hold the old "--array=1-10" preset
        from mace.submission import site
        from mace.submission.job_array import drop_array_directives
        customizations = drop_array_directives(script_config.get("customizations", []),
                                               script_config.get("step_specific_name") or "")

        lines = content.split("\n")
        modified_lines = []

        for line in lines:
            # the site's memory form, when it set one (either template line)
            site_mem = _site_memory_line(line, resources)
            # Modify resource directives
            if line.startswith("echo '#SBATCH --ntasks="):
                modified_lines.append(
                    f"echo '#SBATCH --ntasks={resources['ntasks']}' >> $1.sh"
                )
            elif line.startswith("echo '#SBATCH -t "):
                modified_lines.append(
                    f"echo '#SBATCH -t {resources['walltime']}' >> $1.sh"
                )
            elif site_mem:
                modified_lines.append(site_mem)
            elif (
                line.startswith("echo '#SBATCH --mem-per-cpu=")
                and "memory_per_cpu" in resources
            ):
                modified_lines.append(
                    f"echo '#SBATCH --mem-per-cpu={resources['memory_per_cpu']}' >> $1.sh"
                )
            elif line.startswith("echo '#SBATCH --mem=") and "memory" in resources:
                modified_lines.append(
                    f"echo '#SBATCH --mem={resources['memory']}' >> $1.sh"
                )
            elif line.startswith("echo '#SBATCH -A ") or line.rstrip() == site.ACCOUNT_MARKER:
                # the plan's account (site.plan_account; None: no -A line, SLURM charges the default account),
                # after the marker, which stays (the partition's place); a 1.1.4-1.1.6 copy's line is replaced
                if line.rstrip() == site.ACCOUNT_MARKER:
                    modified_lines.append(line)
                account = site.plan_account(resources)
                if account:
                    modified_lines.append(f"echo '#SBATCH -A {account}' >> $1.sh")
            elif (
                line.startswith("echo '#SBATCH --constraint=")
                and "constraint" in resources
            ):
                modified_lines.append(
                    f"echo '#SBATCH --constraint={resources['constraint']}' >> $1.sh"
                )
            # Add workflow context environment variables after export JOB line
            elif line.startswith("echo 'export JOB="):
                modified_lines.append(line)
                # Add workflow context environment variables ('or'-form: a
                # None/missing id must never mint a second, divergent one)
                workflow_id = script_config.get('workflow_id') or new_workflow_id(self.work_dir)
                # Use absolute path to workflow context directory
                context_dir = str(Path(self.work_dir).resolve() / f".mace_context_{workflow_id}")
                modified_lines.append(f"echo '# Workflow context for queue manager' >> $1.sh")
                modified_lines.append(f"echo 'export MACE_WORKFLOW_ID=\"{workflow_id}\"' >> $1.sh")
                modified_lines.append(f"echo 'export MACE_CONTEXT_DIR=\"{context_dir}\"' >> $1.sh")
                modified_lines.append(f"echo 'export MACE_ISOLATION_MODE=\"isolated\"' >> $1.sh")
                continue  # Skip the normal append since we already added the line
            # CRYSTAL module loading (Python module already in base template)
            elif "module load CRYSTAL" in line and ">> $1.sh" in line:
                modified_lines.append(line)
                # Note: Python module loading is already in the base template
            else:
                modified_lines.append(line)

        # Add node exclusion directive if specified
        node_exclusion = script_config.get("node_exclusion")
        if node_exclusion:
            # Find where to insert (after last #SBATCH directive)
            insert_pos = -1
            for i, line in enumerate(modified_lines):
                if line.startswith("echo '#SBATCH"):
                    insert_pos = i

            if insert_pos >= 0:
                exclude_line = f"echo '#SBATCH --exclude={node_exclusion}' >> $1.sh"
                modified_lines.insert(insert_pos + 1, exclude_line)

        # Add custom directives after the main SBATCH directives
        if customizations:
            # Find where to insert (after last #SBATCH directive, including node exclusion)
            insert_pos = -1
            for i, line in enumerate(modified_lines):
                if line.startswith("echo '#SBATCH"):
                    insert_pos = i

            if insert_pos >= 0:
                for custom in customizations:
                    directive = custom["directive"]
                    custom_line = f"echo '#SBATCH {directive}' >> $1.sh"
                    modified_lines.insert(insert_pos + 1, custom_line)
                    insert_pos += 1

        # Apply queue management configuration to callback parameters
        content_str = "\n".join(modified_lines)
        # the plan's partition, CRYSTAL module and Python modules (site.py);
        # a plan without them (made before site settings) changes nothing
        from mace.submission.site import customize_workflow_text
        content_str = customize_workflow_text(content_str, resources)
        # the step's own node features: one --constraint directive (executor.py)
        from mace.workflow.executor import apply_constraint
        content_str = apply_constraint(content_str, resources)
        
        # Replace hardcoded callback parameters with configured values
        # Pattern: --max-jobs 250 --reserve 30 --max-submit 5
        import re
        callback_pattern = r'--max-jobs\s+\d+\s+--reserve\s+\d+\s+--max-submit\s+\d+'
        replacement = f"--max-jobs {queue_config['max_jobs']} --reserve {queue_config['reserve_slots']} --max-submit {queue_config['max_submit_batch']}"
        
        content_str = re.sub(callback_pattern, replacement, content_str)
        
        # Also handle --max-recovery-attempts if present  
        recovery_pattern = r'--max-recovery-attempts\s+\d+'
        recovery_replacement = f"--max-recovery-attempts {queue_config['max_recovery_attempts']}"
        content_str = re.sub(recovery_pattern, recovery_replacement, content_str)

        return content_str

    def copy_additional_files(self, bin_dir: Path, workflow_id: str):
        """Copy additional required files (minimal with centralized installation)"""
        ui.info("    Setting up workflow directory...")

        # With centralized MACE installation, we only need to ensure directories exist
        # All scripts are accessible via PATH or $MACE_HOME
        
        # Create essential directories
        essential_dirs = [
            self.work_dir / "workflow_configs",
            self.work_dir / "workflow_scripts",  # For generated SLURM scripts
            self.work_dir / "workflow_inputs",   # For input files
            self.work_dir / "workflow_outputs"   # For output files
        ]
        
        for dir_path in essential_dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
            
        ui.ok(f"    Created essential workflow directories")

        # With centralized installation, scripts are accessed via:
        # - Direct execution: enhanced_queue_manager.py (via PATH)
        # - Module imports: from mace.database.materials import MaterialDatabase
        # - Environment paths: $MACE_HOME/mace/config/recovery_config.yaml
        
        return 0, 0  # No files copied, no files missing

    def should_update_file(self, source_file: Path, dest_file: Path) -> bool:
        """Check if we should update the destination file"""
        if not dest_file.exists():
            return True

        # Compare modification times
        source_mtime = source_file.stat().st_mtime
        dest_mtime = dest_file.stat().st_mtime

        return source_mtime > dest_mtime

    def save_workflow_plan(self, workflow_plan: Dict[str, Any]) -> Path:
        """Save complete workflow plan to JSON"""
        # Use the workflow_id timestamp to ensure the plan file matches
        # `or`, not a default argument: the default was evaluated (and an id
        # reserved in .workflow_ids/) on every save, even when the plan had one
        workflow_id = workflow_plan.get("workflow_id") or new_workflow_id(self.work_dir)
        timestamp = workflow_id.replace("workflow_", "")
        plan_file = self.configs_dir / f"workflow_plan_{timestamp}.json"
        # `mace workflow --interactive --array`: the first step goes in as
        # SLURM job arrays (the executor reads this key)
        if getattr(self, "job_arrays", None):
            workflow_plan["job_arrays"] = self.job_arrays

        _report_plan_functionals(workflow_plan)
        stop_if_answers_refused()      # a refused piped answer: no plan file (Rule B)
        with open(plan_file, "w") as f:
            json.dump(workflow_plan, f, indent=2, default=str)

        ui.ok(f"\nWorkflow plan saved to: {plan_file}")
        ui.info(f"\nConfiguration locations:")
        ui.info(f"   Main plan: {plan_file}")
        ui.info(f"   CIF config: {self.configs_dir}/cif_conversion_config.json")
        ui.info(f"   Step configs: {self.configs_dir}/step_configs/workflow_*_step_*.json")
        ui.info(f"   All configs: {self.configs_dir}/")
        return plan_file

    def execute_workflow_plan(self, plan_file: Path):
        """Execute the planned workflow using WorkflowExecutor for proper isolation support"""
        self._heading("Execute")

        with open(plan_file, "r") as f:
            plan = json.load(f)
        _report_plan_functionals(plan)

        soc_errors, soc_warnings = plan_soc_problems(plan)
        for message in soc_warnings:
            ui.warn(f"Warning: {message}")
        if soc_errors:
            for message in soc_errors:
                ui.err(message)
            ui.err(f"Not executing {plan_file}")
            return

        ui.info("Workflow execution summary:")
        ui.info(f"  Input files: {len(plan['input_files']['cif'])} CIFs, {len(plan['input_files']['d12'])} D12s")
        ui.info(f"  Workflow sequence: {' → '.join(plan['workflow_sequence'])}")
        ui.info(f"  Total materials: {len(plan['input_files']['cif']) + len(plan['input_files']['d12'])}")
        if plan.get('magnetic'):
            from mace.magnetic import workflow as mag_wf
            ui.info("  " + mag_wf.count(plan))
        else:
            ui.info("  " + _jobs_line(len(plan['input_files']['cif']) + len(plan['input_files']['d12']),
                                      len(plan['workflow_sequence'])))
        
        # Show isolation mode if set
        isolation_mode = plan.get('isolation_mode', 'shared')
        if isolation_mode != 'shared':
            ui.info(f"  Isolation mode: {isolation_mode}")
            post_action = plan.get('post_completion_action', 'keep')
            ui.info(f"  Post-completion: {post_action}")

        proceed = yes_no_prompt("Proceed with workflow execution?", "yes")
        if not proceed:
            ui.info("Workflow execution canceled.")
            return

        # Use WorkflowExecutor for proper isolation support
        try:
            from mace.workflow.executor import WorkflowExecutor
            
            ui.info("\nStarting workflow execution...")
            executor = WorkflowExecutor(str(self.work_dir), self.db_path)
            
            # Execute through the proper workflow executor which handles contexts
            executor.execute_workflow_plan(plan_file)
            
        except Exception as e:
            ui.err(f"\nError during workflow execution: {e}")
            import traceback
            traceback.print_exc()
            
            # Ask if user wants to try fallback execution
            use_fallback = yes_no_prompt("\nTry fallback execution without isolation?", "no")
            if use_fallback:
                ui.info("\nUsing fallback execution (no isolation support)...")
                # Initialize queue manager for fallback
                queue_manager = EnhancedCrystalQueueManager(
                    d12_dir=str(Path.cwd()),
                    max_jobs=200,
                    enable_tracking=True,
                    db_path=self.db_path,
                    enable_error_recovery=True,
                )
                self.run_workflow_execution(plan, queue_manager)

    def run_workflow_execution(self, plan: Dict[str, Any], queue_manager):
        """Run the actual workflow execution"""
        ui.info("\nStarting workflow execution...")

        # Phase 1: Convert CIFs to D12s if needed
        if plan["input_files"]["cif"]:
            ui.info("Phase 1: Converting CIF files to D12 format...")
            self.convert_cifs_to_d12s(plan)

        # Phase 2: Execute planned calculation sequence using WorkflowExecutor
        ui.info("Phase 2: Executing calculation sequence...")
        try:
            from mace.workflow.executor import WorkflowExecutor

            executor = WorkflowExecutor(str(self.work_dir), self.db_path)

            # Use the workflow ID from the plan - CRITICAL for workflow progression!
            workflow_id = plan.get("workflow_id")
            if not workflow_id:
                # Only generate a new one if missing (shouldn't happen)
                workflow_id = new_workflow_id(self.work_dir)
                ui.warn(f"WARNING: No workflow_id in plan, generated new one: {workflow_id}")

            # Prepare the workflow directory structure for the executor
            workflow_dir = executor.outputs_dir / workflow_id
            workflow_dir.mkdir(exist_ok=True)

            # Set up step_001_OPT directory with D12 files
            step_001_dir = workflow_dir / "step_001_OPT"
            step_001_dir.mkdir(exist_ok=True)

            # Copy D12 files from input directory to step directory with clean naming
            input_dir = Path(plan["input_directory"])
            d12_files = list(input_dir.glob("*.d12"))

            ui.info(f"  Found {len(d12_files)} D12 files for workflow execution")
            # Don't copy files here - let the executor handle it to avoid duplication
            # The executor will create individual material folders and copy files there

            # Execute the workflow using the proper executor
            executor.execute_workflow_steps(plan, workflow_id)

        except Exception as e:
            ui.err(f"Error executing workflow: {e}")
            ui.info("Falling back to basic execution...")
            self.execute_calculation_sequence(plan, queue_manager)

    def convert_cifs_to_d12s(self, plan: Dict[str, Any]):
        """Convert CIF files to D12 format using saved configuration"""
        # Check if D12 files already exist (skip if already done)
        input_dir = Path(plan["input_directory"])
        existing_d12s = list(input_dir.glob("*.d12"))
        cif_files = [*input_dir.glob("*.cif"), *input_dir.glob("*.mcif")]     # as scan_input_files reads them

        if len(existing_d12s) >= len(cif_files):
            ui.info(f"Found {len(existing_d12s)} D12 files already exist for {len(cif_files)} CIF files.")
            ui.warn("Skipping CIF conversion - using existing D12 files.")

            # D12 files already exist in input directory, no need to copy to separate input directory
            # They will be used directly by the workflow executor
            ui.info(f"  Using existing D12 files from: {input_dir}")

            return

        # If we need to convert, use the WorkflowExecutor
        ui.info("Converting CIF files to D12 format...")
        try:
            from mace.workflow.executor import WorkflowExecutor

            executor = WorkflowExecutor(str(self.work_dir), self.db_path)

            # Create a temporary workflow ID for this conversion
            workflow_id = f"temp_conversion_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

            # Run the conversion using the proper executor
            executor.convert_cifs_with_config(plan, workflow_id)
            ui.ok("CIF conversion completed successfully!")

        except Exception as e:
            ui.err(f"CIF conversion failed: {e}")
            ui.info("Please check the configuration and try again.")

    def execute_calculation_sequence(self, plan: Dict[str, Any], queue_manager):
        """Execute the planned calculation sequence"""
        ui.info("Starting calculation sequence execution...")

        # Get the input files for the first step from the input directory
        input_dir = Path(plan["input_directory"])
        d12_files = list(input_dir.glob("*.d12"))

        if not d12_files:
            ui.err("Error: No D12 files found for job submission!")
            return

        ui.info(f"Found {len(d12_files)} D12 files to submit")

        # Submit the initial OPT calculations using the enhanced queue manager
        try:
            # Copy D12 files to working directory for submission with clean names,
            # in name order: of two decks of this plan with one copy name the later
            # keeps its own name, or the first free <name>_<n>.d12 when this run
            # already wrote that one too; an earlier copy with the same content is
            # reused, one with other content is neither overwritten nor submitted
            import filecmp
            from mace.database.materials import create_material_id_from_file as stored_id
            work_dir = Path.cwd()
            prepared, reused, conflicts = [], 0, []
            written_from = {}
            for d12_file in sorted(d12_files, key=lambda p: p.name):
                # a name in MACE's naming grammar (<material>_dft_crys_...) gives its material, as
                # materials.db's id does (create_material_id_from_file), so the copy stays one material
                # with it; any other name keeps the 1.1.6 rule
                from mace.core.naming import parse_name
                grammar = parse_name(d12_file.stem)
                # a deck the plan named (input_names: two of one name) is copied under its run name
                planned = (plan.get("input_names") or {}).get(str(Path(d12_file).resolve()))
                clean_material_id = planned or (grammar.material if grammar is not None
                                                else self.create_clean_material_id(d12_file))
                clean_filename = f"{clean_material_id}_opt.d12"
                clash = None
                if clean_filename in prepared:
                    clash = clean_filename
                    clean_filename = d12_file.name
                    n = 2
                    while clean_filename in prepared:
                        clean_filename = f"{Path(d12_file.name).stem}_{n}.d12"
                        n += 1
                if clash:
                    kept = ("keeps its own name" if clean_filename == d12_file.name
                            else f"is copied as {clean_filename}")
                    ui.info(f"  {clash} is the copy of {written_from[clash]} in this run, "
                            f"so {d12_file.name} {kept}")
                dest_file = work_dir / clean_filename
                if dest_file.exists():
                    if os.path.samefile(dest_file, d12_file) or filecmp.cmp(d12_file, dest_file, shallow=False):
                        reused += 1
                        ui.info(f"  Reused: {clean_filename} (the same deck as {d12_file.name})")
                    else:
                        conflicts.append(d12_file)
                        ui.warn(f"  Not prepared: {d12_file} -> {dest_file} already exists with other "
                                f"content (not overwritten); remove or rename {dest_file}, then launch again")
                        continue
                else:
                    shutil.copy2(d12_file, dest_file)
                    ui.info(f"  Prepared: {d12_file.name} → {clean_filename}")
                prepared.append(clean_filename)
                written_from[clean_filename] = d12_file.name

            message = (f"\nPrepared {len(prepared)} OPT deck{'' if len(prepared) == 1 else 's'} "
                       f"in {work_dir} ({reused} reused)")
            if conflicts:
                message += f"; not prepared: {len(conflicts)} (listed above)"
            ui.info(message)
            by_material = {}
            for name in prepared:
                by_material.setdefault(stored_id(name), []).append(name)
            for material_id, names in sorted(by_material.items()):
                if len(names) > 1:
                    ui.info(f"  {', '.join(names)}: one material ({material_id}); "
                            f"the queue runs one job per material")
            if conflicts:
                ui.warn("Nothing submitted in this run: resolve the files listed above, then launch again.")
            else:
                # Submit jobs using the queue manager
                queue_manager.process_new_d12_files()
                ui.ok("Job submission completed!")
            ui.info("Monitor progress with:")
            ui.info(f"  mace monitor --status")
            ui.info(f"  Database: {self.db_path}")

        except Exception as e:
            ui.err(f"Error during job submission: {e}")
            ui.info("You can manually submit jobs using:")
            ui.info(f"  cd {input_dir}")
            ui.info("  mace submit --max-jobs 200")

    def configure_queue_management(self) -> Dict[str, Any]:
        """Configure SLURM queue management settings with streamlined interface"""
        # a block of the planner's Advanced options (no step number of its own); mace submit --progress
        # interactive asks it alone
        ui.info("\nQueue management")

        default_config = self.queue_management_defaults()
        ui.info("Default queue management settings:")
        ui.info(f"  • Maximum total jobs: {default_config['max_jobs']}")
        ui.info(f"  • Reserve slots: {default_config['reserve_slots']}")
        ui.info(f"  • Max submit per callback: {default_config['max_submit_batch']}")
        ui.info(f"  • Recovery attempts: {default_config['max_recovery_attempts']}")
        ui.info("\nThese settings prevent hitting SLURM job limits and are optimized")
        ui.info("for most HPC clusters with 1000-job limits.")
        
        modify = yes_no_prompt("\nModify queue management settings?", "no")
        
        if not modify:
            return default_config
            
        ui.info("\nCustomizing queue management settings:")
        config = {}
        
        # Max total jobs
        ui.info(f"\n1. Maximum total SLURM jobs allowed:")
        ui.info(f"   Current default: {default_config['max_jobs']}")
        ui.info(f"   This prevents exceeding your cluster's job limit")
        ui.info(f"   Recommended: 950 for clusters with 1000-job limits")
        config['max_jobs'] = self.get_safe_integer_input(
            f"   Enter value [{default_config['max_jobs']}]: ", default_config['max_jobs'])
        
        # Reserve slots
        ui.info(f"\n2. SLURM slots to keep in reserve:")
        ui.info(f"   Current default: {default_config['reserve_slots']}")
        ui.info(f"   Safety buffer to prevent submitting too close to limit")
        config['reserve_slots'] = self.get_safe_integer_input(
            f"   Enter value [{default_config['reserve_slots']}]: ", default_config['reserve_slots'], min_val=0)
        
        # Max submit per callback
        ui.info(f"\n3. Maximum jobs to submit per callback:")
        ui.info(f"   Current default: {default_config['max_submit_batch']}")
        ui.info(f"   Controls batch size when completed jobs trigger new submissions")
        ui.info(f"   Higher values = faster throughput, lower values = more stability")
        config['max_submit_batch'] = self.get_safe_integer_input(
            f"   Enter value [{default_config['max_submit_batch']}]: ", default_config['max_submit_batch'])
        
        # Recovery attempts
        ui.info(f"\n4. Maximum error recovery attempts:")
        ui.info(f"   Current default: {default_config['max_recovery_attempts']}")
        ui.info(f"   How many times to retry failed calculations with fixes")
        config['max_recovery_attempts'] = self.get_safe_integer_input(
            f"   Enter value [{default_config['max_recovery_attempts']}]: ", default_config['max_recovery_attempts'], min_val=0)
        
        config['max_jobs'], config['reserve_slots'] = self._clamp_queue(config['max_jobs'], config['reserve_slots'])
        ui.info(f"\nQueue management configuration:")
        for key, value in config.items():
            ui.info(f"  {key}: {value}")
            
        return config

    def queue_management_defaults(self) -> Dict[str, Any]:
        """The queue settings Enter keeps at "Modify queue management settings?"."""
        # Default settings optimized for 1000-job SLURM limit
        default_config = {
            "max_jobs": 950,           # Buffer below 1000 limit
            "reserve_slots": 50,       # Safety buffer
            "max_submit_batch": 10,    # Jobs to submit per callback
            "max_recovery_attempts": 3 # Error recovery attempts
        }
        
        # the site's queue budget, never more than this user's MaxSubmitJobs
        # allows (site.resolve_queue, site.clamp_queue)
        default_config["max_jobs"], default_config["reserve_slots"] = queue_defaults(
            default_config["max_jobs"], default_config["reserve_slots"])
        default_config["max_jobs"], default_config["reserve_slots"] = self._clamp_queue(
            default_config["max_jobs"], default_config["reserve_slots"])
        return default_config

    @staticmethod
    def _clamp_queue(max_jobs: int, reserve: int):
        """(max_jobs, reserve) lowered to this user's SLURM MaxSubmitJobs
        when they would exceed it (site.clamp_queue; said once)."""
        return clamp_queue_config(max_jobs, reserve)

    def main_interactive_workflow(self):
        """Main interactive workflow planning interface"""
        # a run of piped answers: every answer counted and each refused one kept (mace convert's questions
        # asked here too), so a plan with a refused answer is not written (Rule B, round 259)
        from mace.codes.crystal.d12 import menu_nav
        menu_nav.set_command("mace workflow")
        self.numbered_steps = True
        self.display_welcome()

        # Step 1: Determine input type and location
        input_type = self.get_input_type()
        input_dir = self.get_input_directory(input_type)
        input_files = self.scan_input_files(input_dir, input_type)

        if not input_files["cif"] and not input_files["d12"]:
            ui.info("No input files found. Exiting.")
            return
        # every structure file and deck runs under a name of its own, settled before anything is written
        # (mace.core.names): files of one name are named apart, shown here, and the plan keeps the names
        try:
            self.input_names, lines = plan_input_names(input_files)
        except ValueError as e:
            ui.err(f"Error: {e}")
            raise SystemExit(1)
        if lines:
            for line in lines:
                print(line)

        # Step 2: Plan workflow sequence first to know what type of calculation we're starting with
        workflow_sequence = self.plan_workflow_sequence()

        # Step 3: CIF conversion setup if needed (now we know the first calculation type)
        cif_config = None
        self.cif_files = list(input_files["cif"])
        if input_files["cif"]:
            # Pass the first calculation type to setup_cif_conversion
            first_calc_type = workflow_sequence[0] if workflow_sequence else "OPT"
            if first_calc_type in self.calc_types:
                cif_config = self.setup_cif_conversion(input_files["cif"], first_calc_type)
            else:
                # a first step CRYSTAL does not run (MD): its own code converts the CIF files, and its settings are
                # asked in Step 4; the plan keeps the settings Enter gave here (later steps and the checks read them)
                cif_config = self.enter_cif_config(first_calc_type)
                self.save_cif_config(cif_config)

        # Step 4: Configure workflow steps (the inputs size the job offers
        # when the site turned size-aware suggestions on: [resources] auto)
        self.auto_inputs = list(input_files["d12"]) + list(input_files["cif"])
        self.auto_cif_config = cif_config
        # each edge between two codes is checked and asked when its step is configured (_ask_step_edge)
        self.edge_inputs = ("cif" if input_files["cif"] else "d12", list(input_files["cif"]) or list(input_files["d12"]))
        self.edges_asked = set()
        step_configs = self.configure_workflow_steps(
            workflow_sequence, bool(input_files["cif"])
        )
        propagate_step_ppan(workflow_sequence, step_configs, cif_config)
        soc_errors, soc_warnings = soc_plan_problems(workflow_sequence, step_configs)
        for message in soc_warnings:
            ui.warn(f"Warning: {message}")
        if soc_errors:
            for message in soc_errors:
                ui.err(message)
            return
        # a step of another code: every edge between two codes is checked and its questions asked (a plan
        # schema version 2 plan); a refused edge stops here as the SOC errors do
        other_code = any(isinstance(c, dict) and c.get("code") for c in step_configs.values())
        if other_code:
            files = list(input_files["cif"]) or list(input_files["d12"])
            planned = plan_edge_answers(self, workflow_sequence, step_configs,
                                        "cif" if input_files["cif"] else "d12", files, cif_config)
            if planned is None:
                return
            workflow_sequence, step_configs = planned
        
        # Step 5: the advanced options (isolation, clean-up, queue)
        self._heading("Advanced options")
        if yes_no_prompt("Advanced workflow options (isolation, clean-up, queue)?", "no"):
            ui.info("Choose how this workflow should handle its data:")
            ui.info("  1. Isolated (recommended) - Separate database per workflow")
            ui.info("     • No conflicts with other workflows")
            ui.info("     • Clean separation of data")
            ui.info("     • Easy to archive/delete")
            ui.info("  2. Shared - Use shared database (legacy behavior)")
            ui.info("     • All workflows share same database")
            ui.info("     • Traditional MACE behavior")
            ui.info("     • Risk of conflicts with concurrent workflows")
            ui.info("  3. Hybrid - Shared schema, isolated data")
            ui.info("     • Uses shared database structure")
            ui.info("     • But keeps data separate")
        
            isolation_choice = input("\nSelect isolation mode [1]: ").strip() or "1"
            isolation_map = {"1": "isolated", "2": "shared", "3": "hybrid"}
            isolation_mode = isolation_map.get(isolation_choice, "isolated")
        
            # Ask about post-completion actions if using isolation
            post_completion_action = "keep"
            if isolation_mode != "shared":
                ui.info("\nPost-completion actions:")
                ui.info("  1. Keep workflow context active (default)")
                ui.info("  2. Archive workflow context when the last step finishes")
                ui.info("  3. Export results and delete context when the last step finishes")
            
                action_choice = input("\nSelect action [1]: ").strip() or "1"
                action_map = {"1": "keep", "2": "archive", "3": "export_and_delete"}
                post_completion_action = action_map.get(action_choice, "keep")

            queue_config = self.configure_queue_management()
        else:
            # what Enter takes in each block: an isolated workflow, its context kept, the queue's defaults
            isolation_mode, post_completion_action = "isolated", "keep"
            queue_config = self.queue_management_defaults()

        # Step 5: Create comprehensive workflow plan
        workflow_plan = {
            "created": datetime.now().isoformat(),
            "input_type": input_type,
            "input_directory": str(input_dir),
            "input_files": {k: [str(f) for f in v] for k, v in input_files.items()},
            "workflow_sequence": workflow_sequence,
            "step_configurations": step_configs,
            "cif_conversion_config": cif_config,
            "isolation_mode": isolation_mode,
            "post_completion_action": post_completion_action,
            "queue_management": queue_config,
            "execution_settings": {
                # none: workflows share the user-wide queue budget ([queue] in site.toml)
                "max_concurrent_jobs": None,
                "enable_material_tracking": True,
                "auto_progression": True,
            },
        }

        if self.input_names:
            # {resolved path of an input file: its run name}, only when two inputs share a name (as a workflow
            # file's plan keeps them): the key a structure has in every later section of the plan and its folders
            workflow_plan["input_names"] = dict(self.input_names)

        if other_code:
            # the version 2 plan's own keys (mace.workflow.spec, the same as a spec's plan)
            from mace.workflow import spec as plan_spec
            workflow_plan["plan_version"] = plan_spec.PLAN_VERSION
            marked = {"sequence": workflow_sequence,
                      "steps": {k: {"handoff": c.get("handoff")} for k, c in step_configs.items()}}
            for key in plan_spec.frame_branches(marked):
                step_configs[key]["frame_branches"] = True

        if getattr(self, "magnetic_request", None) is not None and input_files["cif"]:
            # the Magnetic order answer: each structure's orderings run through the workflow (plan["magnetic"])
            from mace.magnetic import workflow as mag_wf
            try:
                _plan_orderings(self.magnetic_request, workflow_plan)
            except mag_wf.Refused as e:
                ui.err(f"mace workflow: {e}")
                raise SystemExit(2)

        # Step 5: Copy and customize SLURM scripts
        workflow_id = new_workflow_id(self.work_dir)
        self.copy_and_customize_scripts(step_configs, workflow_id, queue_config)

        # Add script information to workflow plan
        workflow_plan["workflow_id"] = workflow_id
        workflow_plan["scripts_directory"] = str(self.work_dir / "workflow_scripts")

        # Step 6: Save and execute
        plan_file = self.save_workflow_plan(workflow_plan)

        if workflow_plan.get("magnetic"):
            from mace.magnetic import workflow as mag_wf
            print(mag_wf.count(workflow_plan))      # the jobs before anything is submitted
        execute_now = yes_no_prompt("Execute workflow now?", "yes")
        if execute_now:
            self.execute_workflow_plan(plan_file)
        else:
            try:
                shown = Path(plan_file).resolve().relative_to(Path.cwd().resolve())
            except ValueError:
                shown = plan_file
            ui.ok(f"\nWorkflow plan saved. Run it later: mace workflow --execute {shown}")

    def create_clean_material_id(self, file_path: Path) -> str:
        """Create a clean material ID from file path using smart suffix removal"""
        name = file_path.stem

        # First, extract the core material identifier (before the first technical suffix)
        # Look for pattern like "materialname_opt_BULK_..." or "materialname_BULK_..."
        parts = name.split("_")

        # Find the first part that looks like a technical suffix
        core_parts = []
        for i, part in enumerate(parts):
            # Special case: if this is "opt" and we only have one core part so far,
            # and the core part ends with a number, this might be a calc type rather than material identifier
            if (
                part.upper() == "OPT"
                and len(core_parts) == 1
                and core_parts[0]
                and core_parts[0][-1].isdigit()
            ):
                # This looks like "test1_opt" - the opt is a calc type, not part of material name
                break
            # Check if this part is a technical suffix (removed OPT from this list since we handle it specially)
            elif part.upper() in [
                "SP",
                "FREQ",
                "BAND",
                "DOSS",
                "BULK",
                "OPTGEOM",
                "CRYSTAL",
                "SLAB",
                "POLYMER",
                "MOLECULE",
                "SYMM",
                "TZ",
                "DZ",
                "SZ",
            ]:
                break
            # Check if this part is a DFT functional
            elif part.upper() in [
                "PBE",
                "B3LYP",
                "HSE06",
                "PBE0",
                "SCAN",
                "BLYP",
                "BP86",
            ]:
                break
            # Check if this part contains basis set info
            elif (
                "POB" in part.upper()
                or "TZVP" in part.upper()
                or "DZVP" in part.upper()
            ):
                break
            # Check if this part is a dispersion correction
            elif "D3" in part.upper():
                break
            else:
                core_parts.append(part)

        # If we found core parts, use them
        if core_parts:
            clean_name = "_".join(core_parts)
        else:
            # Fallback: just use the first part
            clean_name = parts[0] if parts else name

        # Handle special characters that might need preservation
        # Don't remove things like numbers, hyphens in material names

        return clean_name


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="MACE Workflow Planner")
    parser.add_argument("--work-dir", default=".", help="Working directory")
    parser.add_argument("--db-path", default="materials.db", help="Database path")
    parser.add_argument("--execute", help="Execute saved workflow plan")

    args = parser.parse_args()

    planner = WorkflowPlanner(args.work_dir, args.db_path)

    if args.execute:
        plan_file = Path(args.execute)
        if plan_file.exists():
            planner.execute_workflow_plan(plan_file)
        else:
            ui.err(f"Workflow plan file not found: {plan_file}")
    else:
        planner.main_interactive_workflow()


def _method_menus(indent: str = "") -> Dict[str, Any]:
    """mace convert's method menus (d12_interactive.configure_method, one code path; rounds 53, 58, 59
    and round 67's route parity) for a plan's step: the method type, then the DFT functional's group and
    the functional with its D3 question, or the Hartree-Fock group and method. Enter gives HSE06 with D3,
    and UHF for Hartree-Fock (the planner's spin default; RHF and UHF answer its spin question).
    ``indent``: the step's indent, put before each line they print (mace convert's text otherwise).
    Imported here, so `mace workflow`'s import set does not grow."""
    from mace.codes.crystal.d12.d12_interactive import configure_method
    if not indent:
        return configure_method({}, from_parent=False, hf_default="UHF")
    import contextlib
    with contextlib.redirect_stdout(_Indented(sys.stdout, indent)):
        return configure_method({}, from_parent=False, hf_default="UHF")


class _Indented:
    """A text stream that puts ``indent`` before every line written to ``out`` (blank lines stay blank); inside
    ``prompts()`` the input prompts get it too."""

    def __init__(self, out: Any, indent: str):
        self.out, self.indent, self.at_start, self.raw = out, indent, True, False

    def write(self, text: str) -> int:
        if self.raw:                    # a prompt indented by prompts(), written by input() or its stand-in
            self.out.write(str(text))
            return len(text)
        for piece in str(text).splitlines(keepends=True):
            if self.at_start and piece.strip():
                self.out.write(self.indent)
            self.out.write(piece)
            self.at_start = piece.endswith("\n")
        return len(text)

    def indented(self, text: Any) -> str:
        """``text`` with the indent before each of its lines that is not blank, as write() would put it."""
        out, start = [], self.at_start
        for piece in str(text).splitlines(keepends=True):
            out.append((self.indent if start and piece.strip() else "") + piece)
            start = piece.endswith("\n")
        return "".join(out)

    def prompts(self):
        """A context in which input() and the menu reader (menu_nav) show their prompts at the indent: a terminal's
        input() writes the prompt itself, past sys.stdout, so the prompt is indented before it is asked."""
        import builtins
        import contextlib
        from mace.codes.crystal.d12 import menu_nav

        def asking(read):
            def ask(prompt: Any = "") -> str:
                shown, self.raw = self.indented(prompt), True
                try:
                    return read(shown)
                finally:
                    self.raw, self.at_start = False, True        # the answer's Enter ends the line
            return ask

        @contextlib.contextmanager
        def scope():
            real, real_nav = builtins.input, menu_nav._REAL_INPUT
            builtins.input, menu_nav._REAL_INPUT = asking(real), asking(real_nav)
            try:
                yield self
            finally:
                builtins.input, menu_nav._REAL_INPUT = real, real_nav
        return scope()

    def flush(self) -> None:
        self.out.flush()

    def isatty(self) -> bool:
        return bool(getattr(self.out, "isatty", lambda: False)())

    def __getattr__(self, name: str) -> Any:
        return getattr(self.out, name)


# --- mace convert's and opt2d12's optimization and method rows on the planner's steps (round 67's route parity) -------

def _d12_defaults():
    """``mace.codes.crystal.d12.d12_constants``, the deck writer's own tables."""
    from mace.codes.crystal.d12 import d12_constants
    return d12_constants


def _method_options(method: str, functional: Optional[str], dispersion: bool, basis_set: Optional[str] = None,
                    basis_type: Optional[str] = None, **extra: Any) -> Dict[str, Any]:
    """A step's method as the D3 form and gCP questions read it (mace convert's option names)."""
    out = {"method_type": method, "functional": functional or "", "dispersion": bool(dispersion),
           "basis_set": basis_set or "", "basis_set_type": basis_type or "INTERNAL"}
    out.update({k: v for k, v in extra.items() if v is not None})
    return out


#: the summary's word for each kind of a folder of several (mace convert's order)
_KIND_WORDS = {"CRYSTAL": "crystal", "SLAB": "slab", "POLYMER": "chain", "MOLECULE": "molecule"}


def _plan_kinds(cif_files: Sequence[Any], cif_config: Optional[Dict[str, Any]] = None) -> List[str]:
    """The kind of each CIF of a CIF start: the plan's typed dimensionality when its CIF conversion names one (a
    saved options file's), else each file's as the launch's mace convert --batch detects it (NewCifToD12.detected_kind,
    the one rule of the three codes); empty when no CIF is known, or with no ASE to read them (the plan is still
    written; its launch converts with ASE)."""
    typed = (cif_config or {}).get("dimensionality")
    if typed:
        return [typed]
    from mace.codes.crystal.d12.NewCifToD12 import detected_kind
    try:
        return [detected_kind(str(f))[0] for f in cif_files]
    except ImportError:
        return []


def _rows_kind(kinds: Sequence[str]) -> Optional[str]:
    """The kind mace convert's questions are asked for, for CIFs of ``kinds`` (its rule for a folder of several,
    d12_interactive.get_calculation_options_new): the one kind; with several the first low-dimensional one, so the
    target pressure (3D only) is asked only when every file is 3D; None when no file is known (asked as for a deck
    start). The k-point mesh is not asked by this kind: _mesh_asked."""
    found = set(kinds)
    if len(found) < 2:
        return next(iter(found), None)
    from mace.codes.crystal.d12.d12_interactive import DIMENSIONALITY_KINDS
    return next(k for k in DIMENSIONALITY_KINDS[1:] if k in found)


def _run_names(files) -> Dict[str, str]:
    """{resolved path: run name} of ``files`` (``mace.core.names.plan``, the key the material name): a file's
    material name, or, for two files of one name, the run name the rule gives each (the engine's material id)."""
    from mace.core import names
    return {path: row.run_name for path, row in names.plan(files).by_path.items()}


def plan_input_names(input_files: Dict[str, Sequence], relative_to=None) -> Tuple[Dict[str, str], List[str]]:
    """The run names of a plan's input files (``{"cif": [...], "d12": [...]}``), as a workflow file's plan settles
    them: (``input_names`` {resolved path: run name}, only when the rule acted; T-N1's lines, the paths relative to
    ``relative_to``, the working folder by default). Structure files by ``mace.core.names.plan``, decks by
    ``manual_progress.deck_names`` (ValueError for two decks of one material)."""
    from mace.core import names
    from mace.workflow.manual_progress import deck_names
    where = Path.cwd() if relative_to is None else relative_to
    out: Dict[str, str] = {}
    lines: List[str] = []
    for kind, plan_of in (("cif", names.plan), ("d12", deck_names)):
        files = [str(f) for f in input_files.get(kind) or []]
        if not files:
            continue
        run_names = plan_of(files)
        if run_names.acted:
            out.update({path: row.run_name for path, row in run_names.by_path.items()})
            lines += names.table(run_names, relative_to=where)
    return out, lines


def _mesh_asked(kinds: Sequence[str]) -> bool:
    """Whether the first step's k-point mesh is asked for CIFs of ``kinds``: unless every file is a molecule (mace
    convert's rule, d12_interactive.get_calculation_options_new); a molecule's deck takes no mesh."""
    return set(kinds) != {"MOLECULE"}


def _kinds_line(kinds: Sequence[str], cif_config: Optional[Dict[str, Any]] = None) -> str:
    """The summary's dimensionality: a typed one as mace convert names it, one detected kind marked detected, several
    as "detected per file (1 crystal, 1 slab, 1 chain, 1 molecule)"."""
    from mace.codes.crystal.d12.d12_interactive import DIMENSIONALITY_KINDS, dimensionality_line
    typed = (cif_config or {}).get("dimensionality")
    if typed or len(set(kinds)) < 2:
        return dimensionality_line(list(kinds), given=typed)
    counts = [(kinds.count(k), _KIND_WORDS[k]) for k in DIMENSIONALITY_KINDS if k in kinds]
    return "detected per file (%s)" % ", ".join("%d %s%s" % (n, word, "s" if n > 1 else "") for n, word in counts)


def _ask_first_step_rows(cif_config: Dict[str, Any], calc_type: str, method: str, functional: Optional[str],
                         dispersion: bool, basis_set: str, basis_type: str, dim: Optional[str] = None,
                         mesh: Optional[bool] = None) -> None:
    """The first step's target pressure, fixed atoms, k-point mesh, D3 form and gCP: mace convert's own
    questions (d12_calc_basic, d12_constants, d12_interactive), recorded under mace convert's keys; Enter
    records nothing, as in mace convert's options file. ``dim``: the kind the CIFs' rows are asked for
    (_rows_kind); ``mesh``: whether the k-point mesh is asked (_mesh_asked; by ``dim`` when not given)."""
    from mace.codes.crystal.d12 import d12_calc_basic, d12_interactive
    C = _d12_defaults()
    if calc_type != "SP":
        opt = cif_config["optimization_settings"]
        d12_calc_basic.ask_target_pressure(opt, dim)
        d12_calc_basic.ask_fixed_atoms(opt, dim)
    if (dim != "MOLECULE") if mesh is None else mesh:
        typed = C.ask_k_mesh()
        if typed != C.AUTO_K_POINTS:
            cif_config["k_points_for_all_files"] = typed
    options = _method_options(method, functional, dispersion, basis_set, basis_type)
    form = d12_interactive.ask_dispersion_form(options)
    if form is not None:
        cif_config["dispersion_form"] = form
    gcp = d12_interactive.ask_gcp(options)
    if gcp is not None:
        cif_config["gcp"] = gcp


def _planned_opt(sequence: List[str], step_configs: Dict[str, Any], cif_config: Optional[Dict[str, Any]],
                 i: int) -> Dict[str, Any]:
    """What the plan gives step ``i``'s parent for opt2d12's optimization and method rows: its optimization type,
    target pressure and fixed atoms (as opt2d12 reads a parent: FRAGMENT records with their type), D3 form and gCP;
    the first step's from the CIF conversion settings (a deck start's are its decks', unknown here); and its basis set
    (``basis_set``, ``basis_set_type``), which a later step keeps unless it names a new one."""
    from mace.workflow.status import parent_index
    j = parent_index(list(sequence), i)
    if j is None:
        return {}
    if j == 0:
        cfg = cif_config or {}
        opt = dict(cfg.get("optimization_settings") or {}) if cfg else {}
        planned = {"type": opt.get("type") or cfg.get("optimization_type"),
                   "external_pressure": opt.get("external_pressure"), "fixed_atoms": opt.get("fixed_atoms"),
                   "dispersion_form": cfg.get("dispersion_form"), "gcp": cfg.get("gcp"),
                   "basis_set": cfg.get("basis_set"), "basis_set_type": cfg.get("basis_set_type")}
    else:
        planned = _planned_opt(sequence, step_configs, cif_config, j)
        cfg = step_configs.get(f"{sequence[j]}_{j + 1}") or {}
        if (sequence[j].rstrip("0123456789") or sequence[j]) != "OPT":
            planned = {k: planned.get(k) for k in ("dispersion_form", "gcp", "basis_set", "basis_set_type")}
        basis = cfg.get("basis_settings") or {}
        if basis.get("new_basis"):
            planned["basis_set"], planned["basis_set_type"] = basis["new_basis"], basis.get("basis_set_type")
        opt = cfg.get("optimization_settings") or {}
        if cfg.get("optimization_type"):
            planned["type"] = cfg["optimization_type"]
        for key in ("external_pressure", "fixed_atoms"):
            if key in opt:
                planned[key] = opt[key]
        for key in ("dispersion_form", "gcp"):
            if cfg.get(key):
                planned[key] = cfg[key]
    return planned


def _ask_later_opt_rows(config: Dict[str, Any], parent: Dict[str, Any], dimensionality: Optional[str] = None) -> None:
    """A later OPT step's target pressure and fixed atoms, with the parent step's values as defaults (Enter keeps
    them and records nothing), and, when the step changes the method, its D3 form and gCP with the parent's as
    defaults: opt2d12's own questions, recorded under the names opt2d12 reads. ``dimensionality``: the plan's
    (its CIF conversion's; None for a deck start, which the questions read as unknown)."""
    import contextlib
    with contextlib.redirect_stdout(_Indented(sys.stdout, "    ")) as out, out.prompts():      # the step's indent
        _later_opt_rows(config, parent, dimensionality)


def _later_opt_rows(config: Dict[str, Any], parent: Dict[str, Any], dimensionality: Optional[str] = None) -> None:
    from mace.codes.crystal.d12 import d12_calc_basic, d12_interactive
    ptype = parent.get("type") or "FULLOPTG"
    opt = {"type": config.get("optimization_type") or ptype}
    fixed = parent.get("fixed_atoms")
    as_parent = {"type": ptype, "external_pressure": parent.get("external_pressure"),
                 "kept_records": ["FRAGMENT"] if fixed else [], "kept_records_type": ptype}
    d12_calc_basic.ask_target_pressure(opt, dimensionality, as_parent)
    d12_calc_basic.ask_fixed_atoms(opt, dimensionality, as_parent)
    settings = config.get("optimization_settings")
    for key in ("external_pressure", "fixed_atoms"):
        if key in opt and not (key == "external_pressure" and opt[key] == parent.get("external_pressure")):
            if not isinstance(settings, dict):
                settings = config["optimization_settings"] = {}
            settings[key] = opt[key]
    mm = config.get("method_settings") or {}
    name = mm.get("custom_functional") or mm.get("new_functional")
    if not name:
        return
    hf = name.upper() in ("RHF", "UHF", "HF3C", "HFSOL3C")
    d3 = bool(mm.get("use_dispersion")) or name.upper().endswith("-D3")
    # the step's basis set: a new one, else the one it keeps (the plan's, as opt2d12 reads the parent's)
    new = (config.get("basis_settings") or {}).get("new_basis")
    basis, basis_type = (new, (config.get("basis_settings") or {}).get("basis_set_type")) if new else \
        (parent.get("basis_set"), parent.get("basis_set_type"))
    options = _method_options("HF" if hf else "DFT", name, d3, basis, basis_type,
                              dispersion_form=parent.get("dispersion_form"), gcp=parent.get("gcp"))
    form = d12_interactive.ask_dispersion_form(options)
    if form is not None and form != parent.get("dispersion_form"):
        config["dispersion_form"] = form
    gcp = d12_interactive.ask_gcp(options)
    if gcp is not None and gcp != parent.get("gcp"):
        config["gcp"] = gcp


def get_user_input(prompt: str, options: Dict[str, str], default: str = "", *, listed: bool = False) -> str:
    """Get user input with options. listed: the caller has printed the options (described), so only
    the prompt line is printed (round 70, 10a: a menu prints its options once)."""
    ui.info(f"\n{prompt}:")
    if not listed:
        for key, desc in options.items():
            ui.info(f"  {key}: {desc}")

    invalid = 0
    while True:
        choice = input(f"Enter choice [{default}]: ").strip()
        if not choice and default:
            return default
        elif choice in options:
            return choice
        else:
            invalid += 1
            stop_if_out_of_step(invalid, prompt, f"one of {', '.join(options.keys())}")
            ui.err(f"Invalid choice. Please select from: {', '.join(options.keys())}")


if __name__ == "__main__":
    main()
