#!/usr/bin/env python3
"""
CRYSTAL Workflow Engine
-----------------------
Orchestrates the complete CRYSTAL calculation workflow while maintaining
material tracking and handling the real file naming conventions and
directory requirements of existing scripts.

Key Features:
- Maintains material ID consistency across complex file naming
- Creates isolated directories for each calculation step
- Handles the directory requirements of D3 calculations
- Integrates with CRYSTALOptToD12.py for geometry extraction
- Preserves all existing script behavior and file naming

Author: Based on implementation plan for material tracking system
"""

import os
import sys
import subprocess
import shutil
import tempfile
import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Set
import threading

# Define which calculations are optional (can fail without blocking workflow)
# These calculations can fail without preventing the workflow from continuing
from mace.core.calc_types import kinds as _core_kinds
OPTIONAL_CALC_TYPES = {k.name for k in _core_kinds(domains={"electronic"}) if k.optional}

# Import MACE components
from mace.database.materials import MaterialDatabase, create_material_id_from_file, extract_formula_from_d12
from mace.queue.slurm_ids import note_submission as _note_submission
from mace.database.materials_contextual import ContextualMaterialDatabase
from mace.workflow.context import get_current_context, new_workflow_id
from mace.workflow.common.constants import (opt2d3_default_band_config, opt2d3_default_coop_config, opt2d3_default_xfac_config,
                                          opt2d3_default_spolbp_config,
                                          opt2d3_default_doss_config, opt2d3_default_transport_config)
from mace.workflow.common.constants import D3_CALC_TYPES, MODULE_STEP_TYPES
from mace.workflow import tau_step
# a TAU step inside a sampled-frame branch is refused by the plan check and here with one text
from mace.workflow.spec import BRANCH_TAU_NOT_RUN
from mace.utils.settings_extractor import extract_input_settings
from mace.workflow.plan_functionals import (normalize_plan_functionals,
                                            normalize_step_functionals)
from mace.utils.calc_detection import set_orbitals_root, staged_2c_guess as _staged_2c_guess


def deck_has_2c_guess(deck_path) -> bool:
    """Whether a deck asks for a two-component restart (GUESSPSO/GUESSPNOSO),
    which a 1c GUESSP restart must leave alone."""
    return _staged_2c_guess(deck_path) is not None


def _name_is_material_step(name: str, core: str, calc: Optional[str] = None) -> bool:
    """True when a step folder's name is "<core>_<calc>" or "<core>_<calc><n>"
    (n >= 2), as the steps name their folders; ``calc`` None accepts every
    calculation type. A name that only starts with the core ("1_dia3_sp" for
    "1_dia") is another material's."""
    if not name.startswith(f"{core}_"):
        return False
    rest = name[len(core) + 1:]
    calcs = [calc.lower()] if calc else [kind.name.lower() for kind in _core_kinds()]
    for c in calcs:
        if rest == c or (rest.startswith(c) and re.fullmatch(r"[2-9]|[1-9]\d+", rest[len(c):])):
            return True
    return False


#: the mixed-code workflow contract's S10: a plan this MACE cannot read
PLAN_TOO_NEW = "this workflow plan was written by a newer MACE (plan version {v}); update MACE to run it"
#: the newest plan version this engine runs (2: steps in other codes)
PLAN_VERSION_MAX = 2
#: another code's method mirrors in a step's options: the method the user set, never a recorded option (§2.2a)
METHOD_MIRRORS = ("method.functional", "method.dispersion")


def plan_version_refusal(plan) -> Optional[str]:
    """S10 for a plan whose ``plan_version`` is newer than this MACE's (or not a whole number), else None."""
    v = plan.get('plan_version') if isinstance(plan, dict) else None
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or v > PLAN_VERSION_MAX or v < 1:
        return PLAN_TOO_NEW.format(v=v)
    return None


#: the queue budget's message for a submission a completion step leaves to its own end (mace/queue/budget.py)
DRAIN_MESSAGE = "held until the queue drain"


def queue_hold_line(outcome) -> str:
    """The line for a submission the queue budget held. Inside a completion step every submission waits for the
    step's end, where the queue drain submits it: nothing is full. Otherwise the budget's own reason. The stored
    hold reason stays "budget" either way."""
    if outcome.message == DRAIN_MESSAGE:
        return "  Queued: submitted at the end of this step"
    from mace.queue import budget
    return (f"  Held under the queue budget ({budget.REASON_WORDS.get(outcome.reason)}): "
            f"submitted as slots free up")


def _planless_progression_allowed() -> bool:
    """Whether a completed calculation with NO workflow plan may still spawn
    follow-ups from the built-in defaults (OPT -> SP, SP -> BAND + DOSS).

    Off by default. Every job script MACE writes ends with the queue-manager
    completion callback, so leaving this on meant a single hand-run
    `mace submit` grew itself a 4-step workflow — in a synthesized
    `workflow_outputs/workflow_<timestamp>/` directory — with settings the
    user never chose. Progression is a workflow feature: it needs a plan.
    `mace submit --progress` writes one; MACE_PLANLESS_PROGRESSION=1 restores
    the old defaults-driven behavior for anyone who relied on it.
    """
    return os.environ.get('MACE_PLANLESS_PROGRESSION', '').strip().lower() in ('1', 'true', 'yes')


#: What the planless SP step pipes to `mace opt2d12 --calc-type SP --non-interactive`: "n" (not the parent's
#: exact settings), then a blank line for every later prompt, so each takes its parent-based default. The
#: longest walk on the corpus reads 21 lines after the "n" (a parent with LEVSHIFT and SPINLOCK, measured
#: 2026-11-14 on all 118 OPT parents); 39 leave room for more. Unused lines are never read.
OPT2D12_SP_ANSWERS = "n\n" + "\n" * 39


class WorkflowEngine:
    """
    Orchestrates CRYSTAL calculation workflows with material tracking.
    
    Handles the complex file naming from NewCifToD12.py and CRYSTALOptToD12.py
    while maintaining material ID consistency and directory isolation for
    scripts like CRYSTALOptToD3.py.
    """
    
    def __init__(self, db_path: str = "materials.db", base_work_dir: str = None, auto_submit: bool = True,
                 staging: bool = True, existing: bool = False):
        # Check for active workflow context
        ctx = get_current_context()
        if ctx:
            # Use contextual database which automatically uses workflow-specific paths
            self.db = ContextualMaterialDatabase(db_path=db_path if db_path != "materials.db" else None)
            print(f"Using workflow context: {ctx.workflow_id}")
        elif existing:
            # `mace engine`: the database must exist (FileNotFoundError, nothing created)
            self.db = MaterialDatabase.open_existing(db_path)
        else:
            # Initialize traditional database connection
            self.db = MaterialDatabase(db_path)
        self.base_work_dir = Path(base_work_dir or os.getcwd())
        self.script_paths = self.get_script_paths()
        self.lock = threading.RLock()
        self.auto_submit = auto_submit  # Enable automatic submission by default
        self.allow_planless_progression = _planless_progression_allowed()
        # `mace engine --action process` sets this: a person continuing a
        # plan whose auto_progression is off (see _auto_progression_off).
        self.manual_progression = False
        
        # Create workflow working directories (staging=False: `mace engine`'s reads, which create nothing)
        self.workflow_dir = self.base_work_dir / "workflow_staging"
        if staging:
            self.workflow_dir.mkdir(exist_ok=True)

            # Clean up old workflow staging directories (older than 7 days)
            self._cleanup_old_workflow_dirs()
        
    def _load_workflow_plan(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Locate and parse ``workflow_configs/workflow_plan_<id>.json``.

        Single source for everything the plan carries (sequence AND per-step
        settings). Returns the parsed plan dict, or None when the plan file
        cannot be found/read.
        """
        if not workflow_id:
            return None

        # Search multiple locations for workflow_configs directory
        search_paths = [
            self.base_work_dir / "workflow_configs",
            Path.cwd() / "workflow_configs",
            Path.cwd().parent / "workflow_configs",
            Path.cwd().parent.parent / "workflow_configs",
            Path.cwd().parent.parent.parent / "workflow_configs",
            Path.cwd().parent.parent.parent.parent / "workflow_configs"
        ]

        for search_dir in search_paths:
            if search_dir.exists():
                candidate = search_dir / f"workflow_plan_{workflow_id.replace('workflow_', '')}.json"
                if candidate.exists():
                    try:
                        with open(candidate, 'r') as f:
                            plan = json.load(f)
                        # 1.1.1 plans hold prose functional spellings
                        normalize_plan_functionals(plan)
                    except Exception as e:
                        print(f"Error reading workflow plan {candidate}: {e}")
                        return None
                    too_new = plan_version_refusal(plan)
                    if too_new:
                        print(too_new)
                        return None
                    return plan

        print(f"Could not find the workflow plan file for {workflow_id}")
        print(f"  Searched in: {[str(p) for p in search_paths if p.exists()]}")
        return None

    def get_workflow_sequence(self, workflow_id: str) -> Optional[List[str]]:
        """Get the planned workflow sequence for a workflow ID"""
        plan = self._load_workflow_plan(workflow_id)
        if plan is None:
            return None
        sequence = plan.get('workflow_sequence', [])
        return sequence

    def _get_plan_step_config(self, workflow_id: str, calc_type: str) -> Dict[str, Any]:
        """The plan's ``step_configurations`` entry for ``calc_type``, or ``{}``.

        Keys are ``f"{calc_type}_{position}"`` (``BAND_3``, ``CHARGE+POTENTIAL_6``,
        ``OPT2_7``) — match on the type part. This is what makes progression
        execute the USER'S plan: SP method modifications, BAND/DOSS/C+P d3
        settings and OPT2 optimization settings all live here and were
        previously ignored in favor of engine defaults / pure inheritance.
        """
        plan = self._load_workflow_plan(workflow_id) if workflow_id else None
        if not plan:
            return {}
        for key, cfg in (plan.get('step_configurations') or {}).items():
            if key.rsplit('_', 1)[0] == calc_type and isinstance(cfg, dict):
                return cfg
        return {}

    @staticmethod
    def _workflow_id_of(calc: Optional[Dict]) -> Optional[str]:
        """The workflow id a calculation row carries, else MACE_WORKFLOW_ID."""
        try:
            wid = json.loads((calc or {}).get('settings_json') or '{}').get('workflow_id')
        except (json.JSONDecodeError, TypeError, AttributeError):
            wid = None
        return wid or os.environ.get('MACE_WORKFLOW_ID')

    def _auto_progression_off(self, workflow_id: Optional[str]) -> bool:
        """True when the plan says ``execution_settings.auto_progression``
        false and nobody asked to continue by hand (``manual_progression``)."""
        if not workflow_id or getattr(self, 'manual_progression', False):
            return False
        try:
            plan = self._load_workflow_plan(workflow_id) or {}
        except Exception:       # unreadable plan: progression as before
            return False
        auto = (plan.get('execution_settings') or {}).get('auto_progression', True)
        if isinstance(auto, str):
            auto = auto.strip().lower() not in ('false', 'no', 'off', '0')
        return auto is False or auto == 0

    # database statuses of a job still in the queue (submitted or running)
    LIVE_STATUSES = ('submitted', 'pending', 'queued', 'running')

    def _job_cap(self, workflow_id: Optional[str]) -> Optional[int]:
        """The plan's ``execution_settings.max_concurrent_jobs`` (a spec's
        ``execution.max_jobs``, the GUI builder's "Keep at most N of this
        workflow's jobs queued"), or None."""
        try:
            plan = self._load_workflow_plan(workflow_id) or {}
        except Exception:
            return None
        # None unless set explicitly: the 200 every plan up to 1.1.5 stored
        # whether or not the user chose it counts as unset (workflows share
        # the user-wide queue budget, mace/queue/budget.py); a plan since
        # 1.1.6 says when its cap was chosen, so a chosen 200 counts
        from mace.queue.budget import plan_cap
        return plan_cap(plan)

    def _live_workflow_jobs(self, workflow_id: str) -> int:
        """The workflow's calculations this database lists as queued or
        running (in a shared database only the rows stamped with its id)."""
        own = self._is_own_database(workflow_id)
        n = 0
        for status in self.LIVE_STATUSES:
            for row in self.db.get_calculations_by_status(status):
                try:
                    wid = json.loads(row.get('settings_json') or '{}').get('workflow_id')
                except (TypeError, ValueError, AttributeError):
                    wid = None
                if wid == workflow_id or (own and not wid):
                    n += 1
        return n

    def _held_by_job_cap(self, workflow_id: Optional[str], what: str) -> bool:
        """True (and says so) when the workflow already has its plan's
        maximum of jobs queued or running: the completion stays unprocessed,
        and the next completion step of this workflow (or `mace workflow
        --process`) starts its next steps once there is room."""
        cap = self._job_cap(workflow_id)
        if cap is None:
            return False
        live = self._live_workflow_jobs(workflow_id)
        if live < cap:
            return False
        self._held_by_cap = True
        print(f"{workflow_id} has {live} job(s) queued or running, its maximum (max_jobs {cap}): "
              f"the next steps of {what} wait until one of them finishes.")
        return True

    def _held_by_control(self, workflow_id: Optional[str], what: str) -> bool:
        """True (and says so) when ``mace workflow --pause/--cancel`` holds
        the workflow: its control file next to the plan (control.py)."""
        from mace.workflow.control import held_state
        state = held_state(workflow_id, [getattr(self, 'base_work_dir', None), Path.cwd()])
        if not state:
            return False
        print(f"{workflow_id} is {state} (mace workflow --{'pause' if state == 'paused' else 'cancel'}): "
              f"{what} is recorded as completed and its next steps are not submitted.")
        if state == "paused":
            print(f"  To continue: mace workflow --resume {workflow_id} (in {getattr(self, 'base_work_dir', Path.cwd())})")
        return True

    def _print_held_by_plan(self, workflow_id: str, what: str) -> None:
        db_path = getattr(self.db, 'db_path', None) or 'materials.db'
        print(f"The plan of {workflow_id} has auto_progression off: {what} is recorded as "
              f"completed and its next steps are not submitted.")
        print(f"  To continue, run in {self.base_work_dir}:")
        print(f"    mace engine --action process --db {db_path} --work-dir {self.base_work_dir}")

    def _plan_expert_config_file(self, workflow_id: Optional[str],
                                 calc_type: str) -> Optional[Path]:
        """The plan step's ``expert_config_file`` for a d12 step, or None.

        A path that does not exist here (a plan from another machine) is
        retried by name in workflow_configs/expert_<type>_configs/.
        """
        step_cfg = self._get_plan_step_config(workflow_id, calc_type) if workflow_id else {}
        expert_path = step_cfg.get('expert_config_file')
        if not expert_path:
            return None
        cand = self._find_plan_config(expert_path, workflow_id, f"expert_{calc_type.lower()}_configs")
        if cand is not None:
            print(f"  Using plan expert config for {calc_type}: {cand.name}")
            return cand
        print(f"  Warning: the plan's expert config for {calc_type} was not found "
              f"({expert_path}); using the step's other settings")
        return None

    def _find_plan_config(self, expert_path: str, workflow_id: Optional[str],
                          folder: str) -> Optional[Path]:
        """A plan step's settings file: its path, else (a plan from another
        machine, or a moved folder) the same name in this run's
        workflow_configs/<folder>/ or in the spec's copies
        (workflow_configs/spec_<id>/); None when none exists."""
        cand = Path(expert_path)
        tries = [cand, self.base_work_dir / "workflow_configs" / folder / cand.name]
        if workflow_id:
            from mace.workflow.spec import spec_dir
            tries.append(spec_dir(self.base_work_dir, workflow_id) / cand.name)
        return next((t for t in tries if t.exists()), None)

    def _build_numbered_calc_config(self, workflow_id: str, target_calc_type: str,
                                    target_base_type: str,
                                    functional: Optional[str]) -> Optional[Dict[str, Any]]:
        """Config dict for a numbered d12 generation (SP/OPT2/OPT3/...).

        Merges the functional extracted from the parent deck with the plan
        step's inline overrides — previously ignored, so an SP step planned
        with ``new_functional: B3LYP`` silently re-ran the parent's PBE-D3 and
        OPT2 ``optimization_settings`` only ever came from inheritance.
        Returns None when there is nothing usable to write.
        """
        plan_cfg = self._get_plan_step_config(workflow_id, target_calc_type)
        mm = plan_cfg.get('method_modifications') or {}
        if mm.get('new_functional'):
            functional = str(mm['new_functional'])
            if mm.get('use_dispersion') and not functional.upper().endswith('-D3'):
                functional += '-D3'
            print(f"    Plan method modification: functional -> {functional}"
                  + (" (D3 as the parent's)" if 'use_dispersion' not in mm else ""))

        opt_settings = (plan_cfg.get('optimization_settings')
                        if target_base_type == "OPT" else None)
        # A planned two-component SOC single point ("soc": true), or a scalar
        # step after a SOC parent ("soc": false; without it a deck derived
        # from a SOC deck is one too). The deck writer refuses SOC for
        # anything but a single point (CRYSTAL23 manual p. 166), so a plan
        # asking for it on another step fails there, with its reason.
        soc = plan_cfg.get('soc')
        soc = soc if isinstance(soc, bool) else None
        # The SOC deck options a plan step may name (the deck writer checks
        # them): "soc_ecp", "soc_basis", the 2c restart "soc_guess" and the
        # SMEAR width "smear" (hartree) and the SOC deck's FMIXING
        # "soc_fmixing" (percent).
        soc_options = {k: plan_cfg[k] for k in ('soc_ecp', 'soc_basis', 'soc_guess', 'smear', 'soc_fmixing')
                       if plan_cfg.get(k) is not None}
        # The step's D3 form ("dispersion_form": D3BJ, D3ZERO, ...) and gCP choice ("gcp": GCPAUTO or NONE),
        # under the keys opt2d12's own questions record them, so the deck writes its DFTD3 VERSION block
        # or GCPAUTO line (opt2d12 copies every config key into its options).
        method_options = {k: plan_cfg[k] for k in ('dispersion_form', 'gcp') if plan_cfg.get(k) is not None}

        if not functional and not opt_settings and soc is None and not soc_options and not method_options:
            return None

        config_data: Dict[str, Any] = {"calculation_type": target_base_type}
        if soc is not None:
            config_data["soc"] = soc
            print(f"    Plan: {'two-component spin-orbit (SOC)' if soc else 'scalar'} "
                  f"deck for {target_calc_type}")
        if soc_options:
            config_data.update(soc_options)
            print(f"    Plan SOC options for {target_calc_type}: {soc_options}")
        if method_options:
            config_data.update(method_options)
            print(f"    Plan dispersion options for {target_calc_type}: {method_options}")
        if functional:
            config_data["functional"] = functional
        if mm.get('new_functional') and 'use_dispersion' not in mm:
            # no word on dispersion: the deck writer keeps the parent's D3
            # (a follow-up preserves what the plan does not change)
            config_data["method_modifications"] = {"new_functional": functional}
        if mm.get('use_dispersion'):
            config_data["dispersion"] = True
        if opt_settings:
            # apply_config_to_options maps these onto optimization_type +
            # opt_* keys for the d12 writer
            config_data["optimization_settings"] = dict(opt_settings)
            # A step that names no type keeps the parent's (a planner
            # "keep the previous OPT's type" answer); FULLOPTG here
            # replaced an ATOMONLY/CELLONLY parent's type.
            if plan_cfg.get('optimization_type'):
                config_data["optimization_type"] = plan_cfg['optimization_type']
            print(f"    Plan optimization settings applied: {sorted(opt_settings)}")
        return config_data
    
    def _module_step_config(self, workflow_id: Optional[str], target_calc_type: str,
                            target_base_type: str) -> Dict[str, Any]:
        """An ELASTIC/EOS/QHA/CPHF step's part of the config CRYSTALOptToD12
        reads: its type and the plan step's module block ("elastic_settings",
        as mace opt2d12 --elastic-settings takes it). Without one the deck has
        CRYSTAL's defaults, or an elastic parent's own block of the same
        module (d12_calc_elastic.resolve_for_opt2d12). The method, basis set
        and SCF settings stay the parent's; the SCF TOLDEE and MAXCYCLE floors
        of these modules are the deck writer's."""
        out: Dict[str, Any] = {"calculation_type": target_base_type}
        cfg = self._get_plan_step_config(workflow_id, target_calc_type) if workflow_id else {}
        es = cfg.get('elastic_settings')
        if isinstance(es, dict) and es:
            out["elastic_settings"] = json.loads(json.dumps(es))
            print(f"    Plan {target_base_type} settings: {json.dumps(es, sort_keys=True)}")
        return out

    def get_workflow_step_number(self, workflow_id: str, calc_type: str) -> int:
        """Get the correct step number for a calculation type in the workflow"""
        workflow_sequence = self.get_workflow_sequence(workflow_id)
        if not workflow_sequence:
            # Fallback to hardcoded values if no workflow plan
            default_steps = {"OPT": 1, "SP": 2, "BAND": 3, "DOSS": 4, "FREQ": 5}
            base_type = calc_type.rstrip('0123456789')
            return default_steps.get(base_type, 1)
            
        # Find the step number in the workflow sequence
        for i, step in enumerate(workflow_sequence, 1):
            if step == calc_type:
                return i
                
        # If not found, return next available step
        return len(workflow_sequence) + 1
    
    def get_workflow_step_config(self, workflow_id: str, calc_type: str) -> Optional[Dict[str, Any]]:
        """Get workflow step configuration for a specific calculation type"""
        if not workflow_id:
            return None
            
        # Search multiple locations for workflow_configs directory
        search_paths = [
            self.base_work_dir / "workflow_configs",
            Path.cwd() / "workflow_configs",
            Path.cwd().parent / "workflow_configs",
            Path.cwd().parent.parent / "workflow_configs",
            Path.cwd().parent.parent.parent / "workflow_configs",
            Path.cwd().parent.parent.parent.parent / "workflow_configs"
        ]
        
        workflow_plan_file = None
        for search_dir in search_paths:
            if search_dir.exists():
                candidate = search_dir / f"workflow_plan_{workflow_id.replace('workflow_', '')}.json"
                if candidate.exists():
                    workflow_plan_file = candidate
                    break
        
        if not workflow_plan_file:
            return None
            
        try:
            with open(workflow_plan_file, 'r') as f:
                plan = json.load(f)
                step_configs = plan.get('step_configurations', {})
                
                # Find configuration for this calc type — keys are
                # "{CALC_TYPE}_{position}"; exact type match required
                # (substring matching made "SP" hit "TRANSPORT_3")
                for step_key, config in step_configs.items():
                    if step_key.rsplit('_', 1)[0] == calc_type:
                        return config
                        
                return None
        except Exception:
            return None
    
    def retry_failed_calculation(self, calc_id: str, max_retries: int = 3) -> Optional[str]:
        """
        Retry a failed calculation in the same directory.
        
        Args:
            calc_id: ID of the failed calculation
            max_retries: Maximum number of retry attempts
            
        Returns:
            Job ID if resubmitted successfully, None otherwise
        """
        calc = self.db.get_calculation(calc_id)
        if not calc:
            print(f"Calculation {calc_id} not found")
            return None
            
        # Check retry count
        retry_count = calc.get('retry_count', 0)
        if retry_count >= max_retries:
            print(f"Max retries ({max_retries}) reached for {calc_id}")
            return None
            
        calc_type = calc['calc_type']
        work_dir = Path(calc['work_dir'])
        
        # Apply error recovery fixes if available
        if hasattr(self, 'error_recovery') and self.error_recovery:
            try:
                fixed = self.error_recovery.fix_calculation_errors(calc_id)
                if not fixed:
                    print(f"Could not fix errors for {calc_id}")
                    return None
            except Exception as e:
                print(f"Error recovery failed: {e}")
                
        # Find SLURM script in the directory
        slurm_scripts = list(work_dir.glob("*.sh"))
        if not slurm_scripts:
            print(f"No SLURM script found in {work_dir}")
            return None
            
        slurm_script = slurm_scripts[0]
        
        # Re-submit the job
        job_id = self._submit_calculation_to_slurm(slurm_script, work_dir, calc_id)
        if not job_id and self._was_held():
            print(f"Retry of {calc_type} {calc_id} is held under the queue budget")
            return None
        if job_id:
            # Update database with new submission
            self.db.update_calculation_status(calc_id, 'submitted', slurm_job_id=job_id)
            # Note: update_calculation_retry_count should be added to MaterialDatabase
            # For now, update the settings
            settings = json.loads(calc.get('settings_json', '{}'))
            settings['retry_count'] = retry_count + 1
            self.db.update_calculation_settings(calc_id, settings)
            print(f"Retried {calc_type} calculation as job {job_id} (attempt {retry_count + 1}/{max_retries})")
            return job_id
        else:
            print(f"Failed to resubmit {calc_type} calculation")
            return None
        
    def _cleanup_old_workflow_dirs(self):
        """Clean up old workflow staging directories to prevent accumulation"""
        if not self.workflow_dir.exists():
            return
            
        # Clean up directories older than 7 days
        cutoff_time = datetime.now().timestamp() - (7 * 24 * 60 * 60)
        
        for item in self.workflow_dir.iterdir():
            if item.is_dir():
                # Check directory age
                try:
                    dir_mtime = item.stat().st_mtime
                    if dir_mtime < cutoff_time:
                        # Remove old directory
                        shutil.rmtree(item, ignore_errors=True)
                        print(f"Cleaned up old workflow directory: {item.name}")
                except Exception as e:
                    # Skip if we can't access the directory
                    pass
                    
        # Also clean up failed workflow directories
        self._cleanup_failed_workflow_dirs()
                    
    def _cleanup_failed_workflow_dirs(self):
        """Remove the workflow folders a failed generation left empty: a
        ``workflow_outputs/workflow_*`` folder older than a day that holds no
        file at all, of a workflow with no step waiting or running. A folder
        with any file in it is kept: a workflow's first steps are staged
        there (deck and job script, no output yet) and can wait in the queue,
        or be held, for days."""
        workflow_outputs_dir = self.base_work_dir / "workflow_outputs"
        if not workflow_outputs_dir.exists():
            return
            
        for workflow_dir in workflow_outputs_dir.glob("workflow_*"):
            try:
                if not workflow_dir.is_dir() or workflow_dir.is_symlink():
                    continue
                age_hours = (datetime.now().timestamp() - workflow_dir.stat().st_mtime) / 3600
                if age_hours <= 24:
                    continue
                if any(not p.is_dir() or p.is_symlink() for p in workflow_dir.rglob("*")):
                    continue
                if self._workflow_has_active_steps(workflow_dir.name):
                    continue
                shutil.rmtree(workflow_dir, ignore_errors=True)
                print(f"Removed empty workflow directory: {workflow_dir.name}")
            except Exception:
                # Skip if we can't access the directory
                pass

    _ACTIVE_STEP_STATES = ('submitted', 'pending', 'queued', 'running', 'held')

    def _workflow_has_active_steps(self, workflow_id: str) -> bool:
        """True when a step of ``workflow_id`` is submitted, pending, queued,
        running or held (any such row of its context database, or one of
        this engine's database that names it), or a database cannot be read."""
        import sqlite3
        marks = ",".join("?" * len(self._ACTIVE_STEP_STATES))
        own_db = self.base_work_dir / f".mace_context_{workflow_id}" / "materials.db"
        for db_path, any_row in ((own_db, True), (getattr(self.db, 'db_path', None), False)):
            if not db_path or not Path(db_path).is_file():
                continue
            try:
                con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
                try:
                    rows = con.execute(f"SELECT settings_json, work_dir FROM calculations "
                                       f"WHERE status IN ({marks})",
                                       self._ACTIVE_STEP_STATES).fetchall()
                finally:
                    con.close()
            except sqlite3.Error:
                return True
            for settings, work_dir in rows:
                if any_row or workflow_id in (settings or '') or workflow_id in (work_dir or ''):
                    return True
        return False
                    
    def get_workflow_id_from_calculation(self, calc_dir: Path) -> Optional[str]:
        """Get workflow ID from calculation directory metadata"""
        metadata_file = calc_dir / '.workflow_metadata.json'
        if metadata_file.exists():
            try:
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                    return metadata.get('workflow_id')
            except Exception as e:
                print(f"Error reading workflow metadata: {e}")
        return None
    
    
    def get_script_paths(self) -> Dict[str, Path]:
        """Get paths to all the CRYSTAL workflow scripts."""
        current_dir = Path.cwd()
        # Get the reorganization directory (parent of mace)
        base_path = Path(__file__).parent.parent.parent
        
        # Check for local copies first (in current working directory)
        scripts = {
            'crystal_to_d12': "CRYSTALOptToD12.py",
            'newcif_to_d12': "NewCifToD12.py",
            'crystal_to_d3': "CRYSTALOptToD3.py",
            'd3_interactive': "d3_interactive.py",
            'd3_config': "d3_config.py",
            # Legacy scripts removed - use CRYSTALOptToD3.py instead
            # 'alldos': "alldos.py",  # Deprecated - use CRYSTALOptToD3.py
            # 'create_band': "create_band_d3.py",  # Deprecated - use CRYSTALOptToD3.py
            'd12creation': "d12creation.py"
        }
        
        script_paths = {}
        
        for key, script_name in scripts.items():
            # First check local working directory
            local_path = current_dir / script_name
            if local_path.exists():
                script_paths[key] = local_path
            else:
                # Fall back to repository location
                if key in ['crystal_to_d12', 'newcif_to_d12', 'd12creation']:
                    script_paths[key] = base_path / "Crystal_d12" / script_name
                elif key in ['crystal_to_d3', 'd3_interactive', 'd3_config']:
                    script_paths[key] = base_path / "Crystal_d3" / script_name
        
        return script_paths
    
    def _create_slurm_script_for_calculation(self, calc_dir: Path, material_name: str, 
                                           calc_type: str, step_num: int, workflow_id: str) -> Path:
        """Create SLURM script for a calculation"""
        import os
        
        # Find appropriate template script
        # Use the base_work_dir from the workflow engine, not current directory
        base_dir = self.base_work_dir
        workflow_scripts_dir = base_dir / "workflow_scripts"
        # The workflow's own templates when it keeps them (isolated and
        # hybrid workflows); the folder's shared ones otherwise (shared mode,
        # and workflows planned before workflows kept their own copy).
        if workflow_id:
            from mace.workflow.context import workflow_scripts_dir as own_scripts_dir
            own = own_scripts_dir(base_dir, workflow_id)
            if own.is_dir():
                workflow_scripts_dir = own

        base_type, type_num = self._parse_calc_type(calc_type)

        def _find_template(workflow_scripts_dir):
            # Look for templates with flexible numbering
            template_script = None
        
            if base_type == "SP":
                # Try numbered templates first (for SP2, SP3, etc.)
                if type_num > 1:
                    # Try specific numbered templates
                    numbered_patterns = [
                        f"submitcrystal23_sp{type_num}_*.sh",
                        f"submitcrystal23_sp{type_num}.sh"
                    ]
                    for pattern in numbered_patterns:
                        candidates = sorted(workflow_scripts_dir.glob(pattern))
                        if candidates:
                            template_script = candidates[0]
                            break
            
                # If no specific template found, try general SP templates
                if not template_script:
                    for name in ["submitcrystal23_sp_*.sh", "submitcrystal23_sp.sh"]:
                        candidates = sorted(workflow_scripts_dir.glob(name))
                        if candidates:
                            template_script = candidates[0]
                            break
            elif base_type == "FREQ":
                # Try numbered templates first (for FREQ2, FREQ3, etc.)
                if type_num > 1:
                    # Try specific numbered templates
                    numbered_patterns = [
                        f"submitcrystal23_freq{type_num}_*.sh",
                        f"submitcrystal23_freq{type_num}.sh"
                    ]
                    for pattern in numbered_patterns:
                        candidates = sorted(workflow_scripts_dir.glob(pattern))
                        if candidates:
                            template_script = candidates[0]
                            break
            
                # If no specific template found, try general FREQ templates
                if not template_script:
                    for pattern in ["submitcrystal23_freq_*.sh", "submitcrystal23_freq.sh"]:
                        candidates = sorted(workflow_scripts_dir.glob(pattern))
                        if candidates:
                            template_script = candidates[0]
                            break
            elif base_type == "BAND":
                # Try numbered templates first (for BAND2, BAND3, etc.)
                if type_num > 1:
                    numbered_patterns = [
                        f"submit_prop_band{type_num}_*.sh",
                        f"submit_prop_band{type_num}.sh"
                    ]
                    for pattern in numbered_patterns:
                        candidates = sorted(workflow_scripts_dir.glob(pattern))
                        if candidates:
                            template_script = candidates[0]
                            break
            
                # If no specific template found, try general BAND templates
                if not template_script:
                    for pattern in ["submit_prop_band_*.sh", "submit_prop_band.sh"]:
                        candidates = sorted(workflow_scripts_dir.glob(pattern))
                        if candidates:
                            template_script = candidates[0]
                            break
            elif base_type == "DOSS":
                # Try numbered templates first (for DOSS2, DOSS3, etc.)
                if type_num > 1:
                    numbered_patterns = [
                        f"submit_prop_doss{type_num}_*.sh",
                        f"submit_prop_doss{type_num}.sh"
                    ]
                    for pattern in numbered_patterns:
                        candidates = sorted(workflow_scripts_dir.glob(pattern))
                        if candidates:
                            template_script = candidates[0]
                            break
            
                # If no specific template found, try general DOSS templates
                if not template_script:
                    for pattern in ["submit_prop_doss_*.sh", "submit_prop_doss.sh"]:
                        candidates = sorted(workflow_scripts_dir.glob(pattern))
                        if candidates:
                            template_script = candidates[0]
                            break
            elif base_type in MODULE_STEP_TYPES:
                # ELASTIC, EOS, QHA, CPHF: the plan's template of this step, else
                # the OPT's (the same week-long CRYSTAL job size), else the SP's
                for pattern in [f"submitcrystal23_{calc_type.lower()}_*.sh",
                                f"submitcrystal23_{base_type.lower()}_*.sh",
                                "submitcrystal23_opt_*.sh", "submitcrystal23_sp_*.sh", "submitcrystal23.sh"]:
                    candidates = sorted(workflow_scripts_dir.glob(pattern))
                    if candidates:
                        template_script = candidates[0]
                        break
            elif base_type == "TAU":
                # the strained single points: the plan's TAU template (the SP's
                # resources, a longer walltime), else the SP's
                for pattern in [f"submitcrystal23_{calc_type.lower()}_*.sh", "submitcrystal23_tau_*.sh",
                                "submitcrystal23_sp_*.sh", "submitcrystal23_sp.sh"]:
                    candidates = sorted(workflow_scripts_dir.glob(pattern))
                    if candidates:
                        template_script = candidates[0]
                        break
            else:
                # For other calculation types (OPT, OPTn, etc.)
                if base_type == "OPT":
                    # Try numbered templates first (for OPT2, OPT3, etc.)
                    if type_num > 1:
                        # Try specific numbered templates
                        numbered_patterns = [
                            f"submitcrystal23_opt{type_num}_*.sh",
                            f"submitcrystal23_opt{type_num}.sh"
                        ]
                        for pattern in numbered_patterns:
                            candidates = sorted(workflow_scripts_dir.glob(pattern))
                            if candidates:
                                template_script = candidates[0]
                                break
                    
                    # If no specific template found, try general OPT templates
                    if not template_script:
                        for pattern in ["submitcrystal23_opt_*.sh", "submitcrystal23_opt.sh", "submitcrystal23.sh"]:
                            candidates = sorted(workflow_scripts_dir.glob(pattern))
                            if candidates:
                                template_script = candidates[0]
                                break
        
            # If still no template found, use the first available one that matches the pattern
            if not template_script:
                if calc_type in ["OPT", "SP", "FREQ"]:
                    pattern = f"submitcrystal23_*{calc_type.lower()}*.sh"
                else:
                    pattern = f"submit_prop_*{calc_type.lower()}*.sh"
            
                templates = sorted(workflow_scripts_dir.glob(pattern))
                if templates:
                    template_script = templates[0]
            return template_script

        template_script = _find_template(workflow_scripts_dir)
        shared_scripts_dir = base_dir / "workflow_scripts"
        if not template_script and workflow_scripts_dir != shared_scripts_dir:
            # An own copy missing this step's template (a copy that failed
            # part way): the shared one keeps the plan's resources, where
            # the generic script would not.
            template_script = _find_template(shared_scripts_dir)
            if template_script:
                print(f"  The {calc_type} template is not in this workflow's own templates "
                      f"({workflow_scripts_dir}); using {template_script}")

        # Debug: Print template path being used
        print(f"  Using template: {template_script}")
        if template_script:
            print(f"  Template exists: {template_script.exists()}")
        
        if not template_script or not template_script.exists():
            # Fall back to basic template
            if calc_type in ["OPT", "SP", "FREQ"] or base_type == "TAU" or base_type in MODULE_STEP_TYPES:
                template_script = base_dir / "submitcrystal23.sh"
                print(f"  Fallback template: {template_script}")
                print(f"  Fallback exists: {template_script.exists()}")
            else:
                template_script = base_dir / "submit_prop.sh"

        if template_script.exists():
            # Read template content
            with open(template_script, 'r') as f:
                template_content = f.read()
            # a 1.1.4-1.1.6 copy's account line in the template's own form is MACE's: resolved now (PX-ACCT 8.3/8.4)
            from mace.submission import site as _account_site
            template_content = _account_site.legacy_copy_account(
                template_content, plan=lambda: self._load_workflow_plan(workflow_id), script=template_script.name)
            # A workflow planned before 1.1.3 keeps its copied scripts; say so
            # rather than silently running without the scratch guard.
            from mace.submission.job_script_age import (
                predates_scratch_guard, workflow_template_warning)
            if predates_scratch_guard(template_content):
                rebuilt = self._rebuild_pre_guard_template(template_script, template_content,
                                                           workflow_id)
                if rebuilt is not None:
                    template_content = rebuilt
                else:
                    print(workflow_template_warning(template_script.name))
        else:
            # Bare manual directory: no workflow_scripts/ and no local template
            # copy. Emit a script with the same generator `mace submit` uses,
            # so tracked manual progression can submit follow-ups anywhere.
            template_content = self._generate_template_with_submit_generator(
                calc_dir, material_name, base_type)
            if template_content is None:
                raise FileNotFoundError(f"No SLURM template found for {calc_type}")
            
        # A generator template (all shipped ones are) is run at submission,
        # from a separate copy: see _submit_calculation_to_slurm.

        print(f"  Template content starts with: {template_content[:100]}...")
        
        # Create individual script for this material  
        # Use clean naming without mat_ prefix throughout
        material_script_name = f"{material_name}.sh"
        script_path = calc_dir / material_script_name
        
        # Customize script content using material name for file references
        customized_content = self._customize_slurm_script(
            template_content, material_name, calc_type, workflow_id, step_num
        )
        
        # Write script
        try:
            with open(script_path, 'w') as f:
                f.write(customized_content)
            
            # Make executable
            script_path.chmod(0o755)
            
            print(f"  Successfully created script: {script_path}")
            print(f"  Script exists: {script_path.exists()}")
            
            return script_path
        except Exception as e:
            print(f"  Error creating script {script_path}: {e}")
            raise
    
    def _rebuild_pre_guard_template(self, template_script: Path, old_content: str,
                                    workflow_id: str) -> Optional[str]:
        """Rebuild a workflow_scripts/ template copied before 1.1.3 from the
        current generator and the plan's own script settings, or None.

        A workflow executed by 1.1.1/1.1.2 keeps the template copies taken
        then (no scratch guard, no RESTART/GUESSP staging), and every later
        step is built from them. Execution builds each template as the
        plan's source script with the plan's resources, node exclusion and
        custom directives applied; doing the same here gives the step what
        a fresh execution of the same plan gives it. Only a template the
        plan names is rebuilt. The old copy is kept beside it as
        <name>.pre-1.1.3 (hand edits are there to re-apply).
        """
        from types import SimpleNamespace
        from mace.submission.job_script_age import predates_scratch_guard
        try:
            plan = self._load_workflow_plan(workflow_id)
            script_name = script_config = None
            for step in ((plan or {}).get('step_configurations') or {}).values():
                for name, cfg in (((step or {}).get('slurm_config') or {}).get('scripts') or {}).items():
                    if isinstance(cfg, dict) and cfg.get('step_specific_name') == template_script.name:
                        script_name, script_config = name, dict(cfg)
                        break
                if script_config:
                    break
            if not script_config:
                return None
            source = Path(__file__).resolve().parent.parent / "submission" / \
                Path(script_config.get('source_script') or script_name).name
            if not source.is_file():
                return None
            script_config['workflow_id'] = (plan or {}).get('workflow_id') or workflow_id
            # A plan from before 1.1.5 may hold the old "--array=1-10" preset
            from mace.submission.job_array import drop_array_directives
            script_config['customizations'] = drop_array_directives(
                script_config.get('customizations'), template_script.name)
            from mace.workflow.executor import WorkflowExecutor
            stub = SimpleNamespace(work_dir=Path(self.base_work_dir), isolation_mode='isolated')
            content = WorkflowExecutor.apply_script_customizations(
                stub, source.read_text(), script_config)
            # Keep the workflow context the old copy points the job at.
            for var in ("MACE_WORKFLOW_ID", "MACE_CONTEXT_DIR", "MACE_ISOLATION_MODE"):
                m = re.search(rf"^echo 'export {var}=.*$", old_content, re.M)
                if m:
                    content = re.sub(rf"^echo 'export {var}=.*$", lambda _m: m.group(0),
                                     content, count=1, flags=re.M)
            if predates_scratch_guard(content):
                return None
            backup = template_script.with_name(template_script.name + ".pre-1.1.3")
            if not backup.exists():
                backup.write_text(old_content)
            template_script.write_text(content)
            print(f"  workflow_scripts/{template_script.name} was copied from an older MACE "
                  f"(before 1.1.3: no scratch guard, no GUESSP restart staging).\n"
                  f"    Rebuilt it from the current {source.name} with this plan's resources; "
                  f"the old copy is kept as {backup.name}.")
            return content
        except Exception as e:
            print(f"  Could not rebuild workflow_scripts/{template_script.name}: {e}")
            return None

    def _generate_template_with_submit_generator(self, calc_dir: Path,
                                                 material_name: str,
                                                 base_type: str) -> Optional[str]:
        """Emit a direct SLURM script with the generators `mace submit` uses.

        Manual (bare-directory) tracked runs have no workflow_scripts/ and no
        local template, so follow-up submission died with FileNotFoundError —
        a lone `mace submit --track` job could never progress past its first
        step. The generator writes <job>.sh in cwd; capture its content and
        remove the file — the normal customization/write path takes over.
        """
        gen_name = ("submitcrystal23.sh" if base_type in ("OPT", "SP", "FREQ", "TAU") + MODULE_STEP_TYPES
                    else "submit_prop.sh")
        generator = Path(__file__).resolve().parent.parent / "submission" / gen_name
        if not generator.exists():
            return None
        print(f"  No template available - generating with mace submit generator: {gen_name}")
        # the site's account, partition and modules (mace/submission/site.py);
        # in a completion callback the CRYSTAL module is the one the parent
        # job loaded, never a new probe
        try:
            from mace.submission import site
            deck = calc_dir / f"{material_name}{'.d12' if gen_name == 'submitcrystal23.sh' else '.d3'}"
            auto = site.auto_for(deck, None, base_type) if deck.is_file() else None
            site.say_suggestion(auto, [deck.name])
            generator, site_cleanup, _ = site.generator_for(generator, None, calc_dir, calc_type=base_type, auto=auto)
        except Exception as e:      # an invalid site setting: generate nothing
            print(f"  Generator not run: {e}")
            return None
        try:
            result = subprocess.run(["bash", str(generator), material_name, "100"],
                                    cwd=str(calc_dir), capture_output=True, text=True)
        finally:
            site_cleanup()
        emitted = calc_dir / f"{material_name}.sh"
        if result.returncode != 0 or not emitted.exists():
            if (result.stderr or "").strip():
                print(f"  Generator failed: {result.stderr.strip()}")
            return None
        content = emitted.read_text()
        emitted.unlink()
        return content

    def _customize_slurm_script(self, template_content: str, material_name: str, 
                              calc_type: str, workflow_id: str, step_num: int) -> str:
        """Customize SLURM script template for specific calculation"""
        import re
        
        customized = template_content
        
        # Replace $1 placeholders with actual material name
        customized = customized.replace("$1", material_name)
        
        # Fix any incorrect MACE_CONTEXT_DIR settings from templates
        # Remove lines setting MACE_CONTEXT_DIR to SLURM_SUBMIT_DIR
        customized = re.sub(
            r'^export MACE_CONTEXT_DIR="\$\{SLURM_SUBMIT_DIR\}/\.mace_context_[^"]+"\s*$',
            '',
            customized,
            flags=re.MULTILINE
        )
        
        # Strip any pre-existing context exports before injecting ours:
        # generic workflow_scripts/ templates carry the workflow id minted
        # when the TEMPLATE was created — one second after the plan id in
        # real runs (....000104 vs ....000103) — so trusting them sent
        # follow-up callbacks to a nonexistent .mace_context_*; the runtime
        # [ -f "$MACE_CONTEXT_DIR/materials.db" ] check failed and the
        # callback opened a fresh cwd-local materials.db in the step dir.
        if 'export MACE_WORKFLOW_ID=' in customized:
            stale = ('export MACE_WORKFLOW_ID=', 'export MACE_CONTEXT_DIR=',
                     'export MACE_ISOLATION_MODE=')
            customized = '\n'.join(
                l for l in customized.split('\n')
                if not l.strip().startswith(stale)
                and l.strip() != '# Workflow context for queue manager')

        # Add workflow context environment variables with absolute paths
        # (any template-provided exports were stripped above, so this always
        # injects the authoritative pair)
        if 'export MACE_WORKFLOW_ID=' not in customized:
            # Find where to insert - after export JOB= line
            lines = customized.split('\n')
            insert_index = -1
            for i, line in enumerate(lines):
                if line.strip().startswith('export JOB='):
                    insert_index = i + 1
                    break
                    
            if insert_index > 0:
                # Determine the absolute context directory path
                # Get the workflow root directory
                ctx = get_current_context()
                if ctx:
                    context_dir_path = str(ctx.context_dir)
                else:
                    # Fallback - try to determine from current structure
                    # We're in workflow_outputs/workflow_ID/step_XXX/material/
                    # Need to go up to find the base directory
                    current = Path.cwd()
                    for _ in range(10):
                        if current.name.startswith('workflow_') and current.parent.name == 'workflow_outputs':
                            # Found the workflow directory
                            base_dir = current.parent.parent
                            context_dir_path = str(base_dir / f'.mace_context_{workflow_id}')
                            break
                        current = current.parent
                    else:
                        # Last resort: prefer the directory that holds the DB
                        # this engine is actually using. Manual (bare-dir) runs
                        # have no .mace_context_* dir — the .sh runtime check
                        # [ -f "$MACE_CONTEXT_DIR/materials.db" ] then fails,
                        # the callback falls back to a cwd-relative DB, and a
                        # nested follow-up job opens a fresh empty database in
                        # its own directory and resubmits itself forever.
                        guess = self.base_work_dir / f'.mace_context_{workflow_id}'
                        db_path = getattr(getattr(self, 'db', None), 'db_path', None)
                        if guess.exists() or not db_path:
                            context_dir_path = str(guess)
                        else:
                            context_dir_path = str(Path(db_path).resolve().parent)
                
                context_exports = f'''# Workflow context for queue manager
export MACE_WORKFLOW_ID="{workflow_id}"
export MACE_CONTEXT_DIR="{context_dir_path}"
export MACE_ISOLATION_MODE="isolated"'''
                
                lines.insert(insert_index, context_exports)
                customized = '\n'.join(lines)
        
        # Update scratch directory to be workflow-specific
        if "export scratch=" in customized:
            scratch_dir = f"$SCRATCH/{workflow_id}/step_{step_num:03d}_{calc_type}/{material_name}"
            customized = re.sub(
                r'export scratch=\$SCRATCH/[\w/]+',
                f'export scratch={scratch_dir}',
                customized
            )
        
        # Enhance queue manager path resolution to handle workflow directory
        # structure - for an old template only. The shipped generators carry
        # this logic already (with the context and MACE_DB_PATH database
        # choice), and the replacement below cut theirs from '# ADDED' to the
        # 'fi' in the word 'file' of the scratch-cleanup comment, leaving a
        # script that stopped with a syntax error before its callback.
        if ("# ADDED: Auto-submit new jobs when this one completes" in customized
                and "mace/queue/manager.py" not in customized):
            # Replace the existing queue manager logic with enhanced path resolution
            queue_manager_logic = '''
# ADDED: Auto-submit new jobs when this one completes
# Check multiple possible locations for queue managers
cd $DIR

# First check if MACE_HOME is set and use it
if [ ! -z "$MACE_HOME" ]; then
    if [ -f "$MACE_HOME/mace/queue/manager.py" ]; then
        QUEUE_MANAGER="$MACE_HOME/mace/queue/manager.py"
    elif [ -f "$MACE_HOME/enhanced_queue_manager.py" ]; then
        QUEUE_MANAGER="$MACE_HOME/enhanced_queue_manager.py"
    fi
else
    # MACE_HOME not set, try to find in PATH or relative locations
    # Try using which to find mace_cli (which we know works)
    MACE_CLI=$(which mace_cli 2>/dev/null)
    if [ ! -z "$MACE_CLI" ]; then
        # Found mace_cli, derive MACE_HOME from it
        MACE_HOME=$(dirname "$MACE_CLI")
        if [ -f "$MACE_HOME/mace/queue/manager.py" ]; then
            QUEUE_MANAGER="$MACE_HOME/mace/queue/manager.py"
        fi
    fi
fi

# If still not found, check standard relative locations
if [ -z "$QUEUE_MANAGER" ]; then
    if [ -f $DIR/mace/queue/manager.py ]; then
        QUEUE_MANAGER="$DIR/mace/queue/manager.py"
    elif [ -f $DIR/../../../../mace/queue/manager.py ]; then
        QUEUE_MANAGER="$DIR/../../../../mace/queue/manager.py"
    elif [ -f $DIR/../../../../../mace/queue/manager.py ]; then
        QUEUE_MANAGER="$DIR/../../../../../mace/queue/manager.py"
    elif [ -f $DIR/enhanced_queue_manager.py ]; then
        QUEUE_MANAGER="$DIR/enhanced_queue_manager.py"
    elif [ -f $DIR/../../../../enhanced_queue_manager.py ]; then
        QUEUE_MANAGER="$DIR/../../../../enhanced_queue_manager.py"
    elif [ -f $DIR/crystal_queue_manager.py ]; then
        QUEUE_MANAGER="$DIR/crystal_queue_manager.py"
    elif [ -f $DIR/../../../../crystal_queue_manager.py ]; then
        QUEUE_MANAGER="$DIR/../../../../crystal_queue_manager.py"
    fi
fi

if [ ! -z "$QUEUE_MANAGER" ]; then
    echo "Found queue manager at: $QUEUE_MANAGER"
    # Use the workflow context database if available
    if [ ! -z "$MACE_CONTEXT_DIR" ] && [ -f "$MACE_CONTEXT_DIR/materials.db" ]; then
        echo "Using workflow context database: $MACE_CONTEXT_DIR/materials.db"
        python "$QUEUE_MANAGER" --max-jobs 250 --reserve 30 --max-submit 5 --callback-mode completion --max-recovery-attempts 3 --db-path "$MACE_CONTEXT_DIR/materials.db"
    else
        python "$QUEUE_MANAGER" --max-jobs 250 --reserve 30 --max-submit 5 --callback-mode completion --max-recovery-attempts 3
    fi
else
    echo "Warning: Queue manager not found. Checked:"
    echo "  - \\$MACE_HOME/mace/queue/manager.py"
    echo "  - Various relative paths from $DIR"
    echo "  Workflow progression may not continue automatically"
fi'''
            
            # Replace the entire queue manager section
            import re
            # First try to find and replace the complete queue manager section
            # Look for the pattern that includes potentially duplicated logic
            pattern = r'# ADDED: Auto-submit new jobs when this one completes.*?(?:fi\s*){1,2}'
            if re.search(pattern, customized, re.DOTALL):
                customized = re.sub(
                    pattern,
                    queue_manager_logic.strip(),
                    customized,
                    flags=re.DOTALL
                )
            else:
                # If not found, append it
                customized = customized.rstrip() + '\n\n' + queue_manager_logic
        
        # Ensure memory reporting is correct
        customized = self._fix_memory_reporting(customized)
        
        return customized
    
    def _fix_memory_reporting(self, script_content: str) -> str:
        """
        Fix memory reporting to handle both --mem and --mem-per-cpu formats.
        Ensure consistent reporting of expected memory usage.
        """
        import re
        
        # Check which memory format is used
        mem_per_cpu_match = re.search(r'#SBATCH\s+--mem-per-cpu[=\s]+(\d+)([GMK]?)B?', script_content)
        mem_total_match = re.search(r'#SBATCH\s+--mem[=\s]+(\d+)([GMK]?)B?', script_content)
        
        if mem_per_cpu_match:
            # Using per-CPU memory
            value = int(mem_per_cpu_match.group(1))
            unit = mem_per_cpu_match.group(2) or 'G'
            
            # Find number of CPUs/tasks
            ntasks_match = re.search(r'#SBATCH\s+--ntasks[=\s]+(\d+)', script_content)
            cpus_match = re.search(r'#SBATCH\s+--cpus-per-task[=\s]+(\d+)', script_content)
            
            num_cpus = 1
            if ntasks_match:
                num_cpus = int(ntasks_match.group(1))
            elif cpus_match:
                num_cpus = int(cpus_match.group(1))
                
            # Calculate total memory
            total_gb = self._convert_to_gb(value * num_cpus, unit)
            
            # Add comment with total memory calculation
            comment = f"\n# Total memory: {value}{unit} per CPU × {num_cpus} CPUs = {total_gb:.1f}GB total\n"
            script_content = re.sub(
                r'(#SBATCH\s+--mem-per-cpu[=\s]+\d+[GMK]?B?)',
                r'\1' + comment,
                script_content
            )
            
        elif mem_total_match:
            # Using total memory - add clarifying comment
            value = int(mem_total_match.group(1))
            unit = mem_total_match.group(2) or 'G'
            total_gb = self._convert_to_gb(value, unit)
            
            comment = f"\n# Total memory: {total_gb:.1f}GB\n"
            script_content = re.sub(
                r'(#SBATCH\s+--mem[=\s]+\d+[GMK]?B?)',
                r'\1' + comment,
                script_content
            )
            
        return script_content
    
    def _convert_to_gb(self, value: int, unit: str) -> float:
        """Convert memory value to GB"""
        if unit == 'M':
            return value / 1024
        elif unit == 'K':
            return value / (1024 * 1024)
        else:  # G or no unit
            return float(value)
    
    def _submit_calculation_to_slurm(self, script_path: Path, work_dir: Path,
                                     calc_id: Optional[str] = None) -> Optional[str]:
        """Submit calculation to SLURM and return job ID. Every sbatch goes
        through the user-wide queue budget: a job that does not fit leaves
        the row ``calc_id`` held (budget.last_outcome() says so) and a queue
        drain submits it later."""
        from mace.queue import budget
        budget.clear_last()
        with budget.row(getattr(self.db, 'db_path', None), calc_id):
            return self._submit_calculation_to_slurm_gated(script_path, work_dir)

    def _was_held(self) -> bool:
        from mace.queue import budget
        o = budget.last_outcome()
        return bool(o is not None and o.held)

    def _submit_calculation_to_slurm_gated(self, script_path: Path, work_dir: Path) -> Optional[str]:
        import subprocess
        import re
        import os
        from mace.queue import budget

        original_cwd = os.getcwd()
        try:
            os.chdir(work_dir)
            
            # Extract job name from the script path (using clean naming throughout)
            job_name = script_path.stem
            
            # Use the script file name relative to work_dir since we changed to work_dir
            script_filename = script_path.name
            
            # Check if the script contains script generation logic
            print(f"  Reading script file: {script_filename} (from work_dir: {work_dir})")
            with open(script_filename, 'r') as f:
                script_content = f.read()
            
            from mace.submission.generator_run import is_script_generator, run_script_generator
            if is_script_generator(script_content):
                # A script generator: it writes <job_name>.sh, which is this
                # very file, so it runs from a separate copy.
                print(f"  Running script generator locally: {script_filename} with job name: {job_name}")
                here = os.getcwd()
                result = budget.run_generator(
                    lambda env: run_script_generator(script_filename, job_name, here, env=env), here)
                
                if result.returncode == 0:
                    if 'Submitted batch job' in result.stdout:      # the template ran sbatch itself
                        _note_submission()
                    # Extract job ID from sbatch output (the template runs sbatch at the end)
                    output = result.stdout.strip()
                    job_id_match = re.search(r'Submitted batch job (\d+)', output)
                    if job_id_match:
                        return job_id_match.group(1)
                    
                    # Maybe the template just generated the script but didn't submit it
                    # Look for generated script and submit it manually
                    generated_script = work_dir / f"{job_name}.sh"
                    if generated_script.exists():
                        print(f"  Found generated script: {generated_script.name}")
                        from mace.queue.manager import scheduler_submit   # the site's backend (P5-I)
                        outcome = scheduler_submit(['sbatch', generated_script.name], work_dir)  # _note_submission()
                        if outcome.submitted:
                            return outcome.job_id
                        if outcome.held:
                            print(queue_hold_line(outcome))
                        else:
                            print(f"Error submitting job: {outcome.message}")
                else:
                    print(f"Error running script generator: {result.stderr}")
                    
            else:
                # This is a regular SLURM script - submit directly
                print(f"  Submitting SLURM script directly: {script_path.name}")
                from mace.queue.manager import scheduler_submit       # the site's backend (P5-I)
                outcome = scheduler_submit(['sbatch', str(script_path)], work_dir)   # _note_submission() inside
                if outcome.submitted:
                    if not outcome.job_id:
                        print(f"Could not extract job ID from: {outcome.stdout.strip()}")
                    return outcome.job_id
                if outcome.held:
                    print(queue_hold_line(outcome))
                else:
                    print(f"Error submitting job: {outcome.message}")
                return None
                
        finally:
            os.chdir(original_cwd)
        
    def extract_core_material_id_from_complex_filename(self, filename: str) -> str:
        """
        Extract core material ID from complex CRYSTAL filenames.
        
        Handles the real naming patterns from NewCifToD12.py:
        'material_CRYSTAL_OPTGEOM_symm_PBE-D3_POB-TZVP-REV2.d12'
        'material_CRYSTAL_SCFDIR_P1_HSE06_POB-TZVP-REV2.d12'
        
        Returns the core material identifier that remains consistent.
        """
        # Use the smart suffix removal function - no additional cleanup needed
        return create_material_id_from_file(filename)
        
    def get_material_id_from_any_file(self, file_path: Path) -> str:
        """Get material ID from any calculation file, handling complex naming."""
        # First try the database to see if this file is already tracked (its runs: a machine-learned pre-screen
        # has no deck; a run recorded from its output alone neither)
        from mace.core.screen_rows import runs
        existing_calcs = runs(self.db.get_all_calculations())
        
        # a row of this file: by its path, or by its own stem (never a stem inside another file's name: NiO.d12 is
        # not NiO_A.d12)
        file_str = str(file_path)
        for calc in existing_calcs:
            if (calc.get('input_file') == file_str or 
                calc.get('output_file') == file_str or
                (calc.get('input_file') and Path(calc['input_file']).stem == file_path.stem)):
                return calc['material_id']
        
        # If not found, extract from filename
        return self.extract_core_material_id_from_complex_filename(file_path.name)
        
    def ensure_material_exists(self, file_path: Path, source_type: str = "unknown") -> str:
        """Ensure material exists in database, create if needed."""
        material_id = self.get_material_id_from_any_file(file_path)
        
        # Check if material already exists
        existing_material = self.db.get_material(material_id)
        if existing_material:
            return material_id
            
        # Create new material
        if file_path.suffix == '.d12':
            formula = extract_formula_from_d12(str(file_path))
        else:
            formula = "Unknown"
            
        self.db.create_material(
            material_id=material_id,
            formula=formula,
            source_type=source_type,
            source_file=str(file_path),
            metadata={
                'workflow_created': True,
                'original_filename': file_path.name,
                'creation_timestamp': datetime.now().isoformat()
            }
        )
        
        print(f"Created material record: {material_id}")
        return material_id
        
    def create_isolated_calculation_directory(self, material_id: str, calc_type: str, 
                                            source_files: List[Path]) -> Path:
        """
        Create isolated directory for calculation with only required files.
        
        This is critical for scripts like CRYSTALOptToD3.py which may
        expect to run in a clean directory with only the relevant files.
        """
        # Create unique directory name with timestamp and UUID to prevent collisions
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = str(uuid.uuid4())[:8]
        calc_dir_name = f"{material_id}_{calc_type}_{timestamp}_{unique_id}"
        calc_dir = self.workflow_dir / calc_dir_name
        calc_dir.mkdir(exist_ok=True)
        
        # Copy only the required files
        copied_files = []
        for source_file in source_files:
            if source_file.exists():
                dest_file = calc_dir / source_file.name
                shutil.copy2(source_file, dest_file)
                copied_files.append(dest_file)
                print(f"Copied {source_file.name} to isolated directory")
            else:
                print(f"Warning: Source file not found: {source_file}")
                
        return calc_dir
        
    def run_script_in_isolated_directory(self, script_path: Path, work_dir: Path, 
                                       args: List[str] = None, input_data: str = None) -> Tuple[bool, str, str]:
        """
        Run a script in an isolated directory and capture output.
        
        Args:
            script_path: Path to the script to run
            work_dir: Directory to run the script in
            args: Additional command line arguments
            input_data: Input data to provide to the script (for interactive scripts)
            
        Returns:
            (success, stdout, stderr)
        """
        script_path = Path(script_path)
        if not script_path.exists():
            return False, "", f"Script not found: {script_path}"
            
        cmd = [sys.executable, str(script_path)]
        if args:
            cmd.extend(args)
            
        try:
            result = subprocess.run(
                cmd,
                cwd=work_dir,
                capture_output=True,
                text=True,
                input=input_data,
                timeout=3600  # 1 hour timeout
            )
            
            success = result.returncode == 0
            return success, result.stdout, result.stderr
            
        except subprocess.TimeoutExpired:
            return False, "", "Script execution timed out"
        except Exception as e:
            return False, "", f"Error running script: {e}"
    
    def find_workflow_context(self, input_file_path: str) -> Optional[Tuple[str, str]]:
        """
        Find the workflow ID and step from a file path.
        
        Args:
            input_file_path: Path to an input file
            
        Returns:
            Tuple of (workflow_id, step_dir) if found, None otherwise
        """
        path = Path(input_file_path)
        
        # Look for workflow_outputs/workflow_YYYYMMDD_HHMMSS/step_XXX_TYPE pattern
        for parent in path.parents:
            if parent.name.startswith("workflow_") and len(parent.name) > 15:
                # Check if parent's parent is workflow_outputs
                if parent.parent.name == "workflow_outputs":
                    workflow_id = parent.name
                    # Find the step directory
                    for part in path.parts:
                        if part.startswith("step_") and "_" in part[5:]:
                            return workflow_id, part
        return None
    
    def get_workflow_output_base(self, opt_calc: Dict) -> Path:
        """
        Get the base workflow output directory for placing new calculations.
        
        Args:
            opt_calc: OPT calculation record
            
        Returns:
            Path to workflow outputs directory
        """
        # First try to get workflow_id from calculation settings. The column is
        # often NULL (not the string '{}'), so `.get(..., '{}')` returns None and
        # json.loads(None) would raise — use `or '{}'`.
        try:
            settings = json.loads(opt_calc.get('settings_json') or '{}')
        except (json.JSONDecodeError, TypeError):
            settings = {}
        workflow_id = settings.get('workflow_id')

        # The record may legitimately carry no workflow_id: in an isolated
        # context the completion callback re-registers the finished job from its
        # output file (_populate_completed_jobs_from_outputs), and that scan
        # records no workflow metadata. The job script still exports the
        # authoritative id, so trust it before synthesizing a new one — the same
        # fallback execute_workflow_step and generate_d3_calculation_new use.
        # Without this the follow-up landed in a freshly minted
        # workflow_<timestamp> directory that has no plan file, so the NEXT step
        # found no plan and the chain stopped after SP (HPCC 15338060).
        if not workflow_id:
            workflow_id = os.environ.get('MACE_WORKFLOW_ID')
        
        if workflow_id:
            return self.base_work_dir / "workflow_outputs" / workflow_id
        
        # Try to find from file path context
        opt_input_file = opt_calc.get('input_file', '')
        workflow_context = self.find_workflow_context(opt_input_file)
        
        if workflow_context:
            workflow_id, _ = workflow_context
            return self.base_work_dir / "workflow_outputs" / workflow_id
        
        # Try to find most recent workflow directory for this material
        material_id = opt_calc.get('material_id')
        if material_id and (self.base_work_dir / "workflow_outputs").exists():
            # Look for workflows containing this material
            workflow_dirs = sorted(
                [d for d in (self.base_work_dir / "workflow_outputs").iterdir() 
                 if d.is_dir() and d.name.startswith("workflow_")],
                key=lambda d: d.stat().st_mtime,
                reverse=True
            )
            
            for wf_dir in workflow_dirs:
                # Check if this workflow contains our material
                for step_dir in wf_dir.iterdir():
                    if step_dir.is_dir() and step_dir.name.startswith("step_"):
                        for mat_dir in step_dir.iterdir():
                            if mat_dir.is_dir() and self._folder_is_material(mat_dir, material_id):
                                print(f"Found existing workflow {wf_dir.name} for material {material_id}")
                                return wf_dir

        # Last resort - create new workflow (this should rarely happen)
        print(f"WARNING: Creating new workflow directory - could not find existing workflow context")
        print(f"  opt_calc: {opt_calc}")
        from datetime import datetime
        workflow_id = new_workflow_id(self.base_work_dir)
        return self.base_work_dir / "workflow_outputs" / workflow_id

    def _folder_is_material(self, mat_dir: Path, material_id: str) -> bool:
        """True when a step folder holds this material: the material_id its
        .workflow_metadata.json records, when it has one; otherwise its exact
        name, "<core>_<calc>" or "<core>_<calc><n>" (n >= 2, as the steps name
        their folders), or the material id or its core (the first step's
        folder: a 1.1.6 deck start records no metadata). A name that only
        contains the core ("1_dia" in "11_dia_sp") is another material."""
        meta = mat_dir / '.workflow_metadata.json'
        if meta.is_file():
            try:
                recorded = json.loads(meta.read_text())
            except (OSError, ValueError):
                recorded = None
            if isinstance(recorded, dict) and 'material_id' in recorded:
                return recorded['material_id'] == material_id
        core = self.extract_core_material_name(material_id)
        name = mat_dir.name
        if name in (material_id, core):
            return True
        return _name_is_material_step(name, core)

    def extract_core_material_name(self, material_id: str) -> str:
        """Extract the core material name with proper handling of numbered materials"""
        # Handle both full filenames and stems
        from pathlib import Path
        if material_id.endswith('.d12') or material_id.endswith('.d3'):
            name = Path(material_id).stem
        else:
            name = material_id
        
        # Strategy: Remove known calculation suffixes from the end
        # IMPORTANT: Check numbered suffixes BEFORE base suffixes to avoid 
        # stripping numbers that are part of the material name (e.g., test2_sp)
        
        # Generate suffixes dynamically for any number (up to 99 seems reasonable)
        calc_suffixes = []
        base_types = ['opt', 'sp', 'freq', 'band', 'doss']
        
        # Add numbered suffixes in reverse order (higher numbers first)
        for num in range(99, 1, -1):
            for base in base_types:
                calc_suffixes.append(f'_{base}{num}')
        
        # Then add base suffixes
        for base in base_types:
            calc_suffixes.append(f'_{base}')
        
        # Remove calc suffix if present
        clean_name = name
        for suffix in calc_suffixes:
            if clean_name.endswith(suffix):
                clean_name = clean_name[:-len(suffix)]
                break
        
        # If name still contains technical keywords, extract the core
        if any(keyword in clean_name.upper() for keyword in ['BULK', 'OPTGEOM', 'CRYSTAL', 'PBE', 'B3LYP']):
            # Use the original logic for complex names
            parts = clean_name.split('_')
            core_parts = []
            
            for part in parts:
                # Stop at technical keywords
                if part.upper() in ['BULK', 'OPTGEOM', 'CRYSTAL', 'SLAB', 'POLYMER', 
                                   'MOLECULE', 'SYMM', 'TZ', 'DZ', 'SZ', 'PBE', 'B3LYP', 
                                   'HSE06', 'PBE0', 'SCAN', 'BLYP', 'BP86']:
                    break
                elif 'POB' in part.upper() or 'TZVP' in part.upper() or 'DZVP' in part.upper():
                    break
                elif 'D3' in part.upper():
                    break
                else:
                    core_parts.append(part)
                    
            if core_parts:
                clean_name = '_'.join(core_parts)
        
        return clean_name
        # Only replace truly problematic characters for filesystem compatibility
        # Preserve ^ and , as they are commonly used in chemical notation
        clean_name = clean_name.replace(' ', '_')  # Spaces to underscores
        clean_name = clean_name.replace('/', '_').replace('\\', '_')  # Path separators
        # Keep other characters like ^, ,, ., - as they are common in chemical names
        
        return clean_name
    
    def clean_material_name(self, material_id: str) -> str:
        """
        Clean material name for use in directory names - wrapper for backward compatibility
        """
        return self.extract_core_material_name(material_id)
        
    def get_next_calc_suffix(self, core_name: str, calc_type: str, workflow_base: Path) -> str:
        """
        Get the next available suffix for a calculation type (e.g., _sp, _sp2, _sp3)
        
        Args:
            core_name: Core material name (e.g., "1_dia")
            calc_type: Calculation type ("SP", "OPT", "BAND", "DOSS", "FREQ")
            workflow_base: Base workflow directory to check for existing calculations
            
        Returns:
            Clean suffix like "_sp", "_sp2", "_opt", "_opt2", etc.
        """
        type_suffix = calc_type.lower()
        
        # Check what calculation directories already exist
        # of this material only: the folder's .workflow_metadata.json when it
        # has one, else the step folders' name rule ("1_dia3_sp" is not 1_dia's;
        # the glob is only a prefilter)
        existing_dirs = []
        for step_dir in workflow_base.glob(f"step_*_{calc_type}"):
            if step_dir.is_dir():
                for material_dir in step_dir.glob(f"{core_name}*"):
                    recorded = None
                    meta = material_dir / '.workflow_metadata.json'
                    if meta.is_file():
                        try:
                            recorded = json.loads(meta.read_text())
                        except (OSError, ValueError):
                            recorded = None
                    if isinstance(recorded, dict) and 'material_id' in recorded:
                        if self.extract_core_material_name(str(recorded['material_id'])) != core_name:
                            continue
                    elif not _name_is_material_step(material_dir.name, core_name, type_suffix):
                        continue
                    existing_dirs.append(material_dir.name)
        
        # Determine the next number
        if not existing_dirs:
            # First calculation of this type
            return f"_{type_suffix}"
        
        # Find highest existing number
        max_num = 0
        for dir_name in existing_dirs:
            # Look for pattern like 1_dia_sp2 or 1_dia_sp  
            if f"_{type_suffix}" in dir_name:
                parts = dir_name.split(f"_{type_suffix}")
                if len(parts) > 1 and parts[1]:
                    # Has a number after the type
                    try:
                        num = int(parts[1])
                        max_num = max(max_num, num)
                    except ValueError:
                        pass
                else:
                    # No number means it's the first one
                    max_num = max(max_num, 1)
        
        # Return next available suffix
        next_num = max_num + 1
        if next_num == 1:
            return f"_{type_suffix}"
        else:
            return f"_{type_suffix}{next_num}"
            
    def generate_sp_from_opt(self, opt_calc_id: str) -> Optional[str]:
        """
        Generate SP calculation from completed OPT using CRYSTALOptToD12.py.
        
        Args:
            opt_calc_id: ID of completed OPT calculation
            
        Returns:
            New SP calculation ID if successful, None otherwise
        """
        print(f"Generating SP calculation from OPT {opt_calc_id}")
        
        # Get OPT calculation details
        opt_calc = self.db.get_calculation(opt_calc_id)
        if not opt_calc or opt_calc['status'] != 'completed':
            print(f"OPT calculation {opt_calc_id} not completed")
            return None
            
        material_id = opt_calc['material_id']
        opt_output_file = Path(opt_calc['output_file'])
        opt_input_file = Path(opt_calc['input_file'])
        
        if not opt_output_file.exists():
            print(f"OPT output file not found: {opt_output_file}")
            return None
            
        # Create isolated directory for CRYSTALOptToD12.py
        work_dir = self.create_isolated_calculation_directory(
            material_id, "SP_generation", [opt_output_file, opt_input_file]
        )
        
        try:
            # Run CRYSTALOptToD12.py in isolated directory
            crystal_to_d12_script = self.script_paths['crystal_to_d12']
            
            # Find the specific out and d12 files in the work directory
            out_files = list(work_dir.glob("*.out"))
            d12_files = list(work_dir.glob("*.d12"))
            
            if not out_files:
                print(f"No .out file found in {work_dir}")
                return None
                
            out_file = out_files[0]
            d12_file = d12_files[0] if d12_files else None
            
            # Use single file mode with command-line arguments for non-interactive execution
            # Use just the filename, not the full path, since we'll run in the work directory
            args = [
                "--out-file", out_file.name,
                "--output-dir", ".",
                "--non-interactive",
                "--calc-type", "SP"
            ]
            
            if d12_file:
                args.extend(["--d12-file", d12_file.name])
            
            # Still need input responses even in non-interactive mode
            # The script asks for confirmation and some settings. Every answer
            # after "n" is blank so each prompt takes its parent-based default;
            # a scripted "2" at "Select method type" turned HF parents into
            # HSE06-D3. OPT2D12_SP_ANSWERS has enough for every parent.
            input_responses = OPT2D12_SP_ANSWERS
            
            success, stdout, stderr = self.run_script_in_isolated_directory(
                crystal_to_d12_script, work_dir, args, input_data=input_responses
            )
            
            if not success:
                print(f"CRYSTALOptToD12.py failed: {stderr}")
                return None
                
            # Debug output
            print(f"CRYSTALOptToD12.py output (first 500 chars): {stdout[:500]}...")
            print(f"Files in work_dir after script: {list(work_dir.glob('*.d12'))}")
                
            # Find generated SP .d12 file
            sp_files = list(work_dir.glob("*SP*.d12"))
            if not sp_files:
                # Try other patterns
                sp_files = list(work_dir.glob("*_sp*.d12")) + list(work_dir.glob("*SCFDIR*.d12"))
                
            if not sp_files:
                print("No SP input file generated by CRYSTALOptToD12.py")
                return None
                
            sp_input_file = sp_files[0]
            
            # Get workflow output directory and create material-specific directory
            workflow_base = self.get_workflow_output_base(opt_calc)
            
            # Get core material name and determine SP suffix
            core_name = self.extract_core_material_name(material_id)
            sp_suffix = self.get_next_calc_suffix(core_name, "SP", workflow_base)
            
            # Use core name directly (already clean)
            clean_job_name = core_name
            
            # Create material-specific directory for SP calculation
            dir_name = f"{core_name}{sp_suffix}"
            sp_step_dir = workflow_base / "step_002_SP" / dir_name
            sp_step_dir.mkdir(parents=True, exist_ok=True)
            
            # Create workflow metadata file for this calculation
            metadata = {
                'workflow_id': workflow_base.name,
                'step_num': 2,
                'calc_type': 'SP',
                'material_id': material_id
            }
            metadata_file = sp_step_dir / '.workflow_metadata.json'
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            # Move SP file to material's directory with consistent naming
            clean_sp_name = f"{core_name}{sp_suffix}.d12"
            sp_final_location = sp_step_dir / clean_sp_name
            shutil.move(sp_input_file, sp_final_location)
            # its parent record names the OPT's own output (the isolated copy's record is removed with it)
            from mace.codes import parent_run
            parent_run.write_record(sp_final_location, opt_output_file, calc_id=opt_calc_id)
            
            # Create SLURM script for SP calculation  
            # Use the clean material name for the job
            sp_job_name = f"{clean_job_name}{sp_suffix}"
            slurm_script_path = self._create_slurm_script_for_calculation(
                sp_step_dir, sp_job_name, "SP", 2, workflow_base.name
            )
            
            # Create SP calculation record
            # Extract workflow_id from parent calculation if it exists
            workflow_id = None
            workflow_step = None
            if opt_calc.get('settings_json'):
                try:
                    parent_settings = json.loads(opt_calc['settings_json'])
                    workflow_id = parent_settings.get('workflow_id')
                    workflow_step = parent_settings.get('workflow_step')
                except json.JSONDecodeError:
                    pass
            
            # Build settings with workflow_id propagation
            settings = {
                'generated_from_opt': opt_calc_id,
                'generation_method': 'CRYSTALOptToD12.py',
                'workflow_step': True,
                'slurm_script': str(slurm_script_path)
            }
            
            # Add workflow_id if it exists
            if workflow_id:
                settings['workflow_id'] = workflow_id
                if workflow_step is not None:
                    settings['workflow_step'] = workflow_step + 1
            
            sp_calc_id = self.db.create_calculation(
                material_id=material_id,
                calc_type="SP",
                input_file=str(sp_final_location),
                work_dir=str(sp_step_dir),
                settings=settings
            )
            if hasattr(self.db, '_get_connection'):
                from mace.codes.next import store_deck_lineage
                store_deck_lineage(self.db, sp_calc_id, sp_final_location)
            
            # Submit SP calculation
            slurm_job_id = self._submit_calculation_to_slurm(slurm_script_path, sp_step_dir, sp_calc_id)
            if slurm_job_id:
                self.db.update_calculation_status(sp_calc_id, 'submitted', slurm_job_id=slurm_job_id)
                print(f"Generated and submitted SP calculation {sp_calc_id}: Job {slurm_job_id}")
            elif self._was_held():
                print(f"Generated SP calculation {sp_calc_id}: held, submitted as queue slots free up")
            else:
                print(f"Generated SP calculation {sp_calc_id} but submission failed: {sp_final_location}")
            
            return sp_calc_id
            
        finally:
            # Clean up isolated directory
            shutil.rmtree(work_dir, ignore_errors=True)
            
    def generate_doss_from_sp(self, sp_calc_id: str) -> Optional[str]:
        """
        Generate DOSS calculation from completed SP using CRYSTALOptToD3.py.
        
        Args:
            sp_calc_id: ID of completed SP calculation
            
        Returns:
            New DOSS calculation ID if successful, None otherwise
        """
        # Use new D3 generation if available, fall back to legacy
        if self._use_new_d3_generation():
            return self.generate_d3_calculation_new(sp_calc_id, "DOSS")
        else:
            return self.generate_property_calculation(sp_calc_id, "DOSS")
            
    def generate_band_from_sp(self, sp_calc_id: str) -> Optional[str]:
        """
        Generate BAND calculation from completed SP using CRYSTALOptToD3.py.
        
        Args:
            sp_calc_id: ID of completed SP calculation
            
        Returns:
            New BAND calculation ID if successful, None otherwise
        """
        # Use new D3 generation if available, fall back to legacy
        if self._use_new_d3_generation():
            return self.generate_d3_calculation_new(sp_calc_id, "BAND")
        else:
            return self.generate_property_calculation(sp_calc_id, "BAND")
    
    def generate_transport_from_sp(self, sp_calc_id: str) -> Optional[str]:
        """Generate TRANSPORT calculation from completed SP"""
        if self._use_new_d3_generation():
            return self.generate_d3_calculation_new(sp_calc_id, "TRANSPORT")
        else:
            print("TRANSPORT calculations require new CRYSTALOptToD3.py")
            return None
    
    def generate_charge_potential_from_sp(self, sp_calc_id: str) -> Optional[str]:
        """Generate CHARGE+POTENTIAL calculation from completed SP"""
        if self._use_new_d3_generation():
            return self.generate_d3_calculation_new(sp_calc_id, "CHARGE+POTENTIAL")
        else:
            print("CHARGE+POTENTIAL calculations require new CRYSTALOptToD3.py")
            return None
    
    def generate_orbitals_from_sp(self, sp_calc_id: str) -> Optional[str]:
        """Generate ORBITALS calculation from completed SP"""
        if self._use_new_d3_generation():
            return self.generate_d3_calculation_new(sp_calc_id, "ORBITALS")
        else:
            print("ORBITALS calculations require new CRYSTALOptToD3.py")
            return None

    def generate_coop_from_sp(self, sp_calc_id: str) -> Optional[str]:
        """Generate COOP (bonding populations) calculation from completed SP"""
        if self._use_new_d3_generation():
            return self.generate_d3_calculation_new(sp_calc_id, "COOP")
        else:
            print("COOP calculations require new CRYSTALOptToD3.py")
            return None

    def generate_xfac_from_sp(self, sp_calc_id: str) -> Optional[str]:
        """Generate XFAC (X-ray structure factors) calculation from completed SP"""
        if self._use_new_d3_generation():
            return self.generate_d3_calculation_new(sp_calc_id, "XFAC")
        else:
            print("XFAC calculations require new CRYSTALOptToD3.py")
            return None

    def generate_spolbp_from_sp(self, sp_calc_id: str) -> Optional[str]:
        """Generate SPOLBP (spontaneous polarization: two POLARI runs, then SPOLBP) from completed SP"""
        if self._use_new_d3_generation():
            return self.generate_d3_calculation_new(sp_calc_id, "SPOLBP")
        else:
            print("SPOLBP calculations require new CRYSTALOptToD3.py")
            return None

    def _use_new_d3_generation(self) -> bool:
        """Check if we should use new CRYSTALOptToD3.py for D3 generation"""
        # Check if CRYSTALOptToD3.py is available
        crystal_to_d3 = self.script_paths.get('crystal_to_d3')
        if crystal_to_d3 and Path(crystal_to_d3).exists():
            return True
        return False
    
    def generate_d3_calculation_new(self, source_calc_id: str, target_calc_type: str) -> Optional[str]:
        """
        Generate D3 calculation using new CRYSTALOptToD3.py script.
        
        Supports BAND, DOSS, TRANSPORT, CHARGE, POTENTIAL, ORBITALS, COOP, XFAC and SPOLBP calculations (SPOLBP: its
        two POLARI decks are submitted, and the SPOLBP deck when both have finished, _spolbp_after_part).
        
        Args:
            source_calc_id: ID of source calculation (SP or OPT with wavefunction)
            target_calc_type: Target D3 calculation type
            
        Returns:
            New calculation ID if successful, None otherwise
        """
        print(f"Generating {target_calc_type} calculation using CRYSTALOptToD3.py")
        
        # Get source calculation details
        source_calc = self.db.get_calculation(source_calc_id)
        if not source_calc:
            print(f"Source calculation {source_calc_id} not found")
            return None
            
        material_id = source_calc['material_id']

        # A TRANSPORT step after a TAU step runs with the TAU step's relaxation
        # time: it waits for it (checked before any folder is made, so a wait
        # leaves nothing behind) and is held only by the TAU step's strict.
        tau_summary = None
        if self._parse_calc_type(target_calc_type)[0] == "TRANSPORT":
            tau_wid = self._workflow_id_of(source_calc)
            tau_seq = self.get_workflow_sequence(tau_wid) if tau_wid else None
            gate, tau_summary = tau_step.transport_gate(self, material_id, tau_wid, tau_seq or [],
                                                        target_calc_type)
            if gate == "wait":
                print(f"  {target_calc_type} waits for its relaxation time "
                      f"({tau_step.tau_before(tau_seq, target_calc_type)})")
                return None
            if gate == "held":
                print(f"  {target_calc_type} is held: {tau_step.line(tau_summary)} and the TAU step is strict")
                return None
        
        # Find the most recent calculation with a wavefunction
        wavefunction_calc_id = self._find_most_recent_wavefunction_calc(material_id)
        if not wavefunction_calc_id:
            print(f"No completed calculation with wavefunction found for material {material_id}")
            return None
            
        wf_calc = self.db.get_calculation(wavefunction_calc_id)
        if not wf_calc or wf_calc['status'] != 'completed':
            print(f"Wavefunction calculation {wavefunction_calc_id} not completed")
            return None
            
        wf_output_file = Path(wf_calc['output_file'])

        # The Fermi energy of the deck's E_F-relative ranges (TRANSPORT's chemical
        # potentials, a DOSS window; B17, A8): MACE's one reader, a BAND/DOSS
        # value, then an SP's, then an OPT's, first over the wavefunction's own
        # SCF and the BAND/DOSS rows run from it (prerequisite_calc_id), then
        # over this material's finished outputs in this workflow (newest first;
        # twentieth round "TRANSPORT b"). opt2d3 reads the list the value came
        # from in MACE_WORKFLOW_FERMI_PARENTS.
        fermi_wid = self._workflow_id_of(source_calc)
        rows_of = getattr(self.db, 'get_calculations_by_status', None)    # a stand-in database may lack it
        from mace.core.screen_rows import runs                              # runs, not machine-learned pre-screens
        done = [c for c in runs(rows_of(material_id=material_id) if rows_of else [])
                if c.get('status') == 'completed' and c.get('output_file')
                and self._workflow_id_of(c) == fermi_wid and Path(c['output_file']).is_file()
                and os.path.abspath(c['output_file']) != os.path.abspath(str(wf_output_file)) and self._in_branch(c)]
        done.sort(key=lambda c: c.get('completed_at') or '', reverse=True)
        from mace.codes.crystal.calculations import engine_writers
        own = [c['output_file'] for c in done if c.get('prerequisite_calc_id') == wavefunction_calc_id
               and self._parse_calc_type(c.get('calc_type') or '')[0] in engine_writers.OWN_SCF_FERMI_KINDS]
        from mace.codes.crystal.properties.fermi_level import workflow_fermi
        fermi_parents = own
        wf_fermi = workflow_fermi(wf_output_file, fermi_parents)
        if not wf_fermi.fermi.known and len(own) < len(done):
            fermi_parents = [c['output_file'] for c in done]
            wf_fermi = workflow_fermi(wf_output_file, fermi_parents)
        base_target = self._parse_calc_type(target_calc_type)[0]

        # Get workflow base directory and determine proper step location
        workflow_base = self.get_workflow_output_base(source_calc)

        # Find the step number for this calculation type
        step_num = self._get_next_step_number(workflow_base, target_calc_type)

        # Create work directory in proper workflow step location
        core_name = self.extract_core_material_name(material_id)
        tag = self._branch_tag()
        if tag:
            # a sampled-frame branch: the step's own name, as the generic path's child (_make_child)
            base_type, type_num = self._parse_calc_type(target_calc_type)
            calc_suffix = f"_{base_type.lower()}{type_num if type_num > 1 else ''}{tag}"
        else:
            calc_suffix = self.get_next_calc_suffix(core_name, target_calc_type, workflow_base)
        dir_name = f"{core_name}{calc_suffix}"

        step_dir = workflow_base / f"step_{step_num:03d}_{target_calc_type}" / dir_name
        work_dir = step_dir / "tmp_d3_generation"
        work_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # Get CRYSTALOptToD3.py script path
            script_path = self.script_paths.get('crystal_to_d3')
            if not script_path or not Path(script_path).exists():
                print("CRYSTALOptToD3.py not found")
                return None
                
            # Resolve the D3 configuration with plan-aware precedence. The
            # workflow plan's step_configurations were previously ignored here:
            # BAND ran with the 10000-point default table path while the plan
            # said 1000-point seekpath, and DOSS energy windows were dropped.
            #   1. the plan step's expert_config_file (planner-written JSON)
            #   2. the plan step's inline d3_settings (full envelope) or
            #      d3_config (bare configuration block)
            #   3. engine defaults (_get_default_d3_config)
            plan_workflow_id = None
            try:
                plan_workflow_id = json.loads(
                    source_calc.get('settings_json') or '{}').get('workflow_id')
            except (json.JSONDecodeError, TypeError):
                pass
            if not plan_workflow_id:
                # Recovery resubmissions (and other re-created records) can
                # lose the parent's workflow_id in settings_json — 9T2's
                # recovered SP generated a 10000-pt default BAND though the
                # plan said 1000-pt seekpath. Every workflow job script
                # exports MACE_WORKFLOW_ID; trust it as the fallback.
                plan_workflow_id = os.environ.get('MACE_WORKFLOW_ID')
            step_cfg = self._get_plan_step_config(plan_workflow_id, target_calc_type)

            config_file = None
            expert_path = step_cfg.get('expert_config_file')
            if expert_path:
                # The plan may carry an absolute path from another machine;
                # retried by name in this run's workflow_configs.
                cand = self._find_plan_config(expert_path, plan_workflow_id, "expert_d3_configs")
                if cand is not None:
                    config_file = cand
                    print(f"  Using plan expert D3 config: {config_file.name}")
                else:
                    print(f"  Warning: the plan's expert config for {target_calc_type} was not "
                          f"found ({expert_path}); using the step's other settings")

            # Expert, individual material handling: one opt2d3 configuration
            # per material, saved at planning time.
            if config_file is None and step_cfg.get('material_configs'):
                config_file = self._per_material_d3_config(
                    step_cfg['material_configs'], material_id, target_calc_type)
                if config_file is not None:
                    print(f"  Using plan per-material D3 config: {config_file.name}")
                else:
                    print(f"  Warning: the plan has no {target_calc_type} configuration for "
                          f"{material_id}; using the default one")

            if config_file is None:
                if step_cfg.get('d3_settings'):
                    json_config = step_cfg['d3_settings']
                    print(f"  Using plan d3_settings for {target_calc_type}")
                elif step_cfg.get('d3_config'):
                    json_config = {
                        "version": "1.0",
                        "type": "d3_configuration",
                        "calculation_type": target_calc_type,
                        "configuration": step_cfg['d3_config']
                    }
                    print(f"  Using plan d3_config for {target_calc_type}")
                else:
                    json_config = {
                        "version": "1.0",
                        "type": "d3_configuration",
                        "calculation_type": target_calc_type,
                        "configuration": self._get_default_d3_config(target_calc_type)
                    }
                config_file = work_dir / f"{target_calc_type.lower()}_config.json"
                with open(config_file, 'w') as f:
                    json.dump(json_config, f, indent=2)

            tau_note = None
            if tau_summary is not None:
                # RELAXTIM from the TAU step, over whichever configuration the plan gave
                tau_config = tau_step.apply_to_config(json.loads(Path(config_file).read_text()), tau_summary)
                config_file = work_dir / f"{target_calc_type.lower()}_tau_config.json"
                config_file.write_text(json.dumps(tau_config, indent=2))
                tau_rows = tau_step.group_rows(self.db, material_id, tau_summary.get("step", "TAU"))
                tau_note = tau_step.provenance(
                    tau_summary, Path(tau_rows[0]["work_dir"]) if tau_rows and tau_rows[0].get("work_dir") else None)
                print(f"  {target_calc_type}: {tau_step.line(tau_summary)}")

            # A TRANSPORT whose chemical potentials are relative to E_F, with no
            # trustworthy E_F in the workflow's BAND/DOSS, SP or OPT outputs (a
            # spin-locked SCF prints CRYSTAL's -1.0 placeholder): a DOSS run gives
            # one (its DOSS.DAT), so TRANSPORT waits for the DOSS the plan or an
            # earlier pass made, or a DOSS step is added first. Once a DOSS has
            # finished without one, opt2d3 refuses (never a second DOSS). The
            # folders made above are removed: a wait leaves nothing behind.
            if base_target == "TRANSPORT" and not wf_fermi.fermi.known:
                try:
                    cfg = json.loads(Path(config_file).read_text())
                except (OSError, ValueError):
                    cfg = {}
                cfg = cfg.get("configuration", cfg) if isinstance(cfg, dict) else {}
                if isinstance(cfg, dict) and cfg.get("mu_reference") in ("fermi", "vbm"):
                    why = wf_fermi.fermi.note
                    shutil.rmtree(work_dir, ignore_errors=True)
                    for d in (step_dir, step_dir.parent):
                        try:
                            d.rmdir()
                        except OSError:
                            pass
                    doss = [c for c in (rows_of(material_id=material_id) if rows_of else [])
                            if self._parse_calc_type(c['calc_type'])[0] == "DOSS"
                            and self._workflow_id_of(c) == fermi_wid and self._in_branch(c)]
                    seq = (self.get_workflow_sequence(plan_workflow_id) if plan_workflow_id else None) or []
                    planned = [t for t in seq if self._parse_calc_type(t)[0] == "DOSS"
                               and not any(c['calc_type'] == t for c in doss)]
                    if planned or any(c['status'] not in self.FINISHED_STATUSES for c in doss):
                        print(f"  {target_calc_type} waits for DOSS ({why})")
                        return None
                    if not doss:
                        print(f"  {material_id}: no trustworthy E_F in BAND/DOSS, SP or OPT ({why}): a DOSS "
                              f"step is added first; {target_calc_type} follows it")
                        branch = getattr(self, '_branch', None)
                        if branch:
                            # in a sampled-frame branch the DOSS stays in it; it is no plan step of its own
                            self._branch = dict(branch, workflow_step=None)
                        try:
                            doss_id = self.generate_d3_calculation_new(source_calc_id, "DOSS")
                        finally:
                            if branch:
                                self._branch = branch
                        if doss_id:
                            self.db.update_calculation_settings(
                                doss_id, {'inserted_for': target_calc_type, 'inserted_reason': why}, merge=True)
                        return None

            # Run CRYSTALOptToD3.py
            cmd = [
                sys.executable, str(script_path),
                "--input", str(wf_output_file),
                "--calc-type", target_calc_type,
                "--output-dir", str(work_dir),
                "--config-file", str(config_file)
            ]
            
            if base_target == "SPOLBP":
                ref = self._spolbp_reference_of(config_file)
                if ref is None:
                    print(f"  {target_calc_type}: the step names no reference structure's SCF output (its reference); "
                          "not written")
                    return None
                cmd += ["--reference", str(ref)]

            print(f"Running: {' '.join(cmd)}")
            # this MACE importable in the script (its one Fermi reader, as `mace opt2d3` has it)
            mace_root = str(Path(__file__).resolve().parents[2])
            run_env = dict(os.environ, MACE_WORKFLOW_FERMI_PARENTS=os.pathsep.join(fermi_parents))
            run_env["PYTHONPATH"] = os.pathsep.join(p for p in (mace_root, os.environ.get("PYTHONPATH")) if p)
            # a folder the workflow writes for itself: the converter keeps no name record in it (mace.core.names)
            from mace.core import names
            run_env[names.STAGE_ENV] = "1"
            result = subprocess.run(cmd, capture_output=True, text=True, env=run_env)
            
            if result.returncode != 0:
                print(f"CRYSTALOptToD3.py failed: {result.stderr}")
                return None
                
            # Find generated D3 file
            # With --output-dir, files will be in work_dir
            # an XFAC deck of the atomic superposition (PATO) is <base>_xfac_pato.d3 (F456-188)
            d3_files = list(work_dir.glob(f"*_{target_calc_type.lower()}.d3")) or \
                list(work_dir.glob(f"*_{target_calc_type.lower()}_pato.d3"))
            if not d3_files:
                print(f"No D3 file generated in {work_dir}")
                return None
                
            # Get the generated D3 file
            d3_file = d3_files[0]
            
            # Final location is the material's step directory itself. The old
            # extra {BAND1,DOSS1,...} instance level was redundant: repeat
            # property runs are already disambiguated by BOTH the material dir
            # suffix (get_next_calc_suffix -> 1_dia_band2) and the step folder
            # (step_0XX_BAND2), so every calc just landed in a needless
            # single-child subdirectory.
            final_dir = step_dir
            final_dir.mkdir(parents=True, exist_ok=True)
            
            # Copy files to final location
            final_d3 = final_dir / f"{material_id}_{target_calc_type.lower()}{tag}.d3"
            if base_target == "SPOLBP":
                return self._submit_spolbp_parts(material_id, target_calc_type, d3_file, final_d3, final_dir,
                                                 wavefunction_calc_id, reference=ref)
            self._restart("d3_wavefunction", wavefunction_calc_id, target_calc_type,
                          d3_file, final_d3, final_dir, material_id, target_calc_type)
            
            # Create and submit calculation
            calc_id = self._create_and_submit_d3_calculation(
                material_id, target_calc_type, final_d3, final_dir, wavefunction_calc_id
            )
            if calc_id and tau_note:
                self.db.update_calculation_settings(calc_id, {'relaxation_time': tau_note}, merge=True)
            if calc_id and base_target in engine_writers.FERMI_SOURCE_KINDS \
                    and hasattr(self.db, 'update_calculation_settings'):
                # which output the E_F of its ranges came from (None: no window around E_F)
                self.db.update_calculation_settings(calc_id, {
                    'fermi_au': wf_fermi.fermi.value_au if wf_fermi.fermi.known else None,
                    'fermi_source': str(wf_fermi.source) if wf_fermi.source else None,
                    'fermi_tier': wf_fermi.tier}, merge=True)

            return calc_id
            
        except Exception as e:
            print(f"Error generating {target_calc_type}: {e}")
            import traceback
            traceback.print_exc()
            return None
        finally:
            # Clean up temp directory
            if work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)
    
    def _spolbp_reference_of(self, config_file) -> Optional[Path]:
        """The reference structure's SCF output a SPOLBP step's configuration names: absolute, or relative to the
        workflow's folder or its workflow_configs (where the plan file is); None when it names none or it is not
        there."""
        try:
            cfg = json.loads(Path(config_file).read_text())
        except (OSError, ValueError):
            return None
        ref = (cfg.get("configuration", cfg) if isinstance(cfg, dict) else {}).get("reference")
        if not ref:
            return None
        ref = Path(ref).expanduser()
        cands = [ref] if ref.is_absolute() else [self.base_work_dir / ref, self.base_work_dir / "workflow_configs" / ref]
        return next((c.resolve() for c in cands if c.is_file()), None)

    def _submit_spolbp_parts(self, material_id: str, calc_type: str, d3_file: Path, final_d3: Path, final_dir: Path,
                             wavefunction_calc_id: str, reference: Optional[Path] = None) -> Optional[str]:
        """SPOLBP's step: the three decks (and their wavefunctions) in the step folder, the two POLARI decks
        submitted now; the SPOLBP deck is submitted when both have finished (_spolbp_after_part). Returns the
        reference structure's POLARI calculation id. The "ref" run runs on the reference's wavefunction: its row is
        the reference structure's (its material, its SP as parent: the calculation that records ``reference``,
        R456-B-9, as the folder build files it); without such a record, the structure's as before."""
        final_dir.mkdir(parents=True, exist_ok=True)
        self._restart("d3_wavefunction", wavefunction_calc_id, calc_type, d3_file, final_d3, final_dir, material_id,
                      calc_type)
        ids = []
        ref_row = self._spolbp_reference_row(reference) if reference is not None else None
        for part in ("ref", "pol"):
            src = d3_file.with_name(f"{d3_file.stem}_{part}.d3")
            dst = final_dir / f"{final_d3.stem}_{part}.d3"
            shutil.copy2(src, dst)
            if src.with_suffix(".f9").is_file():
                shutil.copy2(src.with_suffix(".f9"), dst.with_suffix(".f9"))
            mat, parent = (ref_row if part == "ref" and ref_row else (material_id, wavefunction_calc_id))
            cid = self._create_and_submit_d3_calculation(mat, calc_type, dst, final_dir, parent)
            if cid and hasattr(self.db, 'update_calculation_settings'):
                # both parts name the structure's material and SP: the SPOLBP deck is the structure's
                self.db.update_calculation_settings(cid, {'spolbp_part': part, 'spolbp_main_deck': str(final_d3),
                                                          'spolbp_material': material_id,
                                                          'spolbp_materials': list(dict.fromkeys(
                                                              [material_id, ref_row[0] if ref_row else material_id])),
                                                          'spolbp_parent': wavefunction_calc_id}, merge=True)
            ids.append(cid)
        return ids[0] if all(ids) else None

    def _spolbp_reference_row(self, reference: Path) -> Optional[Tuple[str, str]]:
        """(material, calc_id) of the calculation that records the reference structure's SCF output, or None."""
        from mace.utils.db_build import spellings
        conn_of = getattr(self.db, '_get_connection', None)
        if conn_of is None:
            return None
        outs = spellings(Path(reference))
        with conn_of() as conn:
            row = conn.execute(f"SELECT material_id, calc_id FROM calculations WHERE output_file IN "
                               f"({','.join('?' * len(outs))}) ORDER BY created_at DESC LIMIT 1", outs).fetchone()
        return (row[0], row[1]) if row else None

    def _spolbp_after_part(self, part_calc: Dict, settings: Dict[str, Any]) -> List[str]:
        """After one of SPOLBP's two POLARI runs: when both have completed, their unit 27 is copied to the SPOLBP
        deck's .f28 and .f29 and the deck is submitted (once); the step's own completion is the SPOLBP run's."""
        from mace.codes.crystal.properties import spolbp
        main = Path(settings['spolbp_main_deck'])
        rows_of = getattr(self.db, 'get_calculations_by_status', None)
        # the two parts may be rows of two materials (the "ref" run is the reference structure's, R456-B-9)
        mats = list(dict.fromkeys([*(settings.get('spolbp_materials') or []), part_calc['material_id']]))
        rows = [c for m in mats for c in rows_of(material_id=m)] if rows_of else []
        mine = [c for c in rows if self._row_settings(c).get('spolbp_main_deck') == str(main)]
        if any(c.get('input_file') == str(main) for c in rows):
            return []                      # submitted already (the other part's callback)
        parts = {self._row_settings(c).get('spolbp_part'): c for c in mine}
        failed = [p for p, c in parts.items() if c.get('status') in ('failed', 'error')]
        if failed:
            print(f"  {main.name}: its POLARI run{'s' if len(failed) > 1 else ''} {', '.join(failed)} failed; "
                  "SPOLBP is not submitted")
            return []
        if not all(parts.get(p, {}).get('status') == 'completed' for p in ("ref", "pol")):
            print(f"  {main.name} waits for its other POLARI run")
            return []
        why = spolbp.stage_units(main)
        if why:
            print(f"  {why}; SPOLBP is not submitted")
            return []
        # the structure's (the "pol" part's), whichever part finished last
        cid = self._create_and_submit_d3_calculation(settings.get('spolbp_material') or part_calc['material_id'],
                                                     part_calc['calc_type'], main, main.parent,
                                                     settings.get('spolbp_parent') or part_calc.get('prerequisite_calc_id'))
        if cid and hasattr(self.db, 'update_calculation_settings'):
            self.db.update_calculation_settings(cid, {'spolbp_part': 'main'}, merge=True)
        return [cid] if cid else []

    def _per_material_d3_config(self, material_configs: Dict[str, Any], material_id: str,
                                calc_type: str) -> Optional[Path]:
        """This material's saved per-material D3 configuration file, or None.

        Matched on the material id, else on its core name; a path saved on
        another machine is looked up again under this run's
        workflow_configs/expert_<type>_configs.
        """
        entry = material_configs.get(material_id)
        if entry is None:
            core = self.extract_core_material_name(material_id)
            entry = next((v for k, v in material_configs.items()
                          if self.extract_core_material_name(k) == core), None)
        if not isinstance(entry, dict) or not entry.get('config_file'):
            return None
        cand = Path(entry['config_file'])
        if not cand.exists():
            base_type = re.sub(r'\d+$', '', calc_type).lower()
            cand = (self.base_work_dir / "workflow_configs"
                    / f"expert_{base_type}_configs" / cand.name)
        return cand if cand.exists() else None

    @staticmethod
    def _d3_types() -> Tuple[str, ...]:
        """The properties step types of a plan (opt2d3's: CHARGE and POTENTIAL besides the CalcKinds), the one
        tuple the planner, the executor and this engine read."""
        from mace.workflow.spec import PLAN_D3_TYPES
        return tuple(PLAN_D3_TYPES)

    def _get_default_d3_config(self, calc_type: str) -> Dict[str, Any]:
        """Get default D3 configuration for different calculation types"""
        charge = {"type": "ECH3", "n_points": 100, "scale": 3, "use_range": False}
        potential = {"type": "POT3", "n_points": 100, "scale": 3, "use_range": False}
        configs = {
            # opt2d3's answers when Enter is pressed through it
            "BAND": opt2d3_default_band_config(),
            "DOSS": opt2d3_default_doss_config(),
            "TRANSPORT": opt2d3_default_transport_config(),
            "CHARGE+POTENTIAL": {
                "calculation_type": "CHARGE+POTENTIAL",
                "charge_config": dict(charge),
                "potential_config": dict(potential)
            },
            # each alone: the same blocks as the combined step's (opt2d3's defaults)
            "CHARGE": dict(charge, calculation_type="CHARGE"),
            "POTENTIAL": dict(potential, calculation_type="POTENTIAL"),
            # opt2d3's answer when Enter is pressed: the band-edge k points
            "ORBITALS": {
                "calculation_type": "ORBITALS",
                "kmesh": "band_edges"
            },
            # opt2d3's answers when Enter is pressed: both quantities of the bonded pairs
            "COOP": opt2d3_default_coop_config(),
            # opt2d3's answers when Enter is pressed: the generated reflections, no XRDSPEC
            "XFAC": opt2d3_default_xfac_config(),
            # opt2d3's answers when Enter is pressed: the parents' mesh; the plan step gives the reference
            "SPOLBP": opt2d3_default_spolbp_config()
        }
        
        # Extract base type for numbered calculations (BAND2, DOSS3, etc)
        base_type, _ = self._parse_calc_type(calc_type)
        return configs.get(base_type, {})
    
    def _create_and_submit_d3_calculation(self, material_id: str, calc_type: str, 
                                         d3_file: Path, work_dir: Path, 
                                         parent_calc_id: str) -> Optional[str]:
        """Create and submit a D3 calculation"""
        # Parse calculation type
        base_type, calc_num = self._parse_calc_type(calc_type)
        
        # Determine step number based on calculation type
        default_steps = {"BAND": 3, "DOSS": 4, "TRANSPORT": 5, "CHARGE+POTENTIAL": 6,
                         "ORBITALS": 7, "COOP": 8, "XFAC": 9, "SPOLBP": 10}
        step_num = default_steps.get(base_type, 3)
        if calc_num > 1:
            step_num += (calc_num - 1) * 10
            
        # Get workflow ID from parent calculation (stored inside settings_json,
        # not as a calculations column). If the parent has none recorded, fall
        # back to the workflow output directory name (which get_workflow_output_base
        # resolves from path/material context) — matching the SP/numbered-step
        # paths. The old literal 'manual' fallback broke workflow continuation:
        # the next step looks calculations up by workflow_id and 'manual' never
        # matched the real workflow.
        parent_calc = self.db.get_calculation(parent_calc_id)
        workflow_id = None
        if parent_calc:
            try:
                workflow_id = json.loads(parent_calc.get('settings_json') or '{}').get('workflow_id')
            except (json.JSONDecodeError, TypeError):
                workflow_id = None
            if not workflow_id:
                try:
                    workflow_id = self.get_workflow_output_base(parent_calc).name
                except Exception:
                    workflow_id = None
        workflow_id = workflow_id or 'manual'
        
        # Generate SLURM script. The job name MUST be the on-disk deck's stem
        # (e.g. '1_dia_band'), not the bare material_id: submit_prop.sh does
        # `cp $DIR/$JOB.d3 INPUT` / `cp $DIR/$JOB.f9 fort.9`, so a bare
        # 'JOB=1_dia' against '1_dia_band.d3' copied nothing and Pproperties
        # MPI_Aborted with an empty INPUT — every workflow BAND/DOSS failed.
        # (All the d12 call sites already pass their suffixed stem.)
        slurm_script = self._create_slurm_script_for_calculation(
            work_dir, d3_file.stem, calc_type, step_num, workflow_id
        )
        
        if not slurm_script:
            print(f"Failed to create SLURM script for {calc_type}")
            return None
            
        # its parent record names the parent row's output (SPOLBP's "ref" part: the reference structure's SCF)
        from mace.codes import parent_run
        from mace.codes.next import store_deck_lineage
        if parent_calc and parent_calc.get('output_file'):
            parent_run.write_record(d3_file, Path(parent_calc['output_file']), calc_id=parent_calc_id)

        # Create calculation record
        calc_id = self.db.create_calculation(
            material_id=material_id,
            calc_type=calc_type,
            input_file=str(d3_file),
            work_dir=str(work_dir),
            prerequisite_calc_id=parent_calc_id,
            settings={'workflow_id': workflow_id, 'step_number': step_num, **self._branch_records(calc_type)}
        )
        if calc_id and hasattr(self.db, '_get_connection'):
            store_deck_lineage(self.db, calc_id, d3_file)
        
        # Submit job
        job_id = self._submit_calculation_to_slurm(slurm_script, work_dir, calc_id)
        if job_id:
            self.db.update_calculation_status(calc_id, 'submitted', slurm_job_id=job_id)
            print(f"Submitted {calc_type} calculation: Job ID {job_id}, Calc ID {calc_id}")
            return calc_id
        elif self._was_held():
            # each fan-out job is admitted on its own: this one waits for a slot
            print(f"Held {calc_type} calculation {calc_id}: submitted as queue slots free up")
            return calc_id
        else:
            from mace.queue import budget
            o = budget.last_outcome()
            self.db.update_calculation_status(
                calc_id, 'failed', error_message=(f"sbatch refused it: {o.message}" if o and o.message
                                                  else "SLURM submission failed"))
            return None
        
    def generate_property_calculation(self, source_calc_id: str, target_calc_type: str) -> Optional[str]:
        """
        Generate property calculation (BAND, DOSS) from a source calculation with wavefunction.
        
        For BAND/DOSS, this will use the most recent SP or OPT calculation with a wavefunction.
        
        Args:
            source_calc_id: ID of source calculation (used as hint, may find more recent)
            target_calc_type: Target calculation type (BAND, DOSS, BAND2, DOSS2, etc.)
            
        Returns:
            New calculation ID if successful, None otherwise
        """
        print(f"Generating {target_calc_type} calculation")
        
        # Validate templates exist before attempting generation
        if not self._validate_property_templates(target_calc_type):
            print(f"ERROR: Required templates for {target_calc_type} generation not found")
            return None
        
        # Parse target calculation type to get base type and number
        base_type, calc_num = self._parse_calc_type(target_calc_type)
        
        # Get source calculation details
        source_calc = self.db.get_calculation(source_calc_id)
        if not source_calc:
            print(f"Source calculation {source_calc_id} not found")
            return None
            
        material_id = source_calc['material_id']
        
        # Find the most recent calculation with a wavefunction (SP or OPT)
        wavefunction_calc_id = self._find_most_recent_wavefunction_calc(material_id)
        if not wavefunction_calc_id:
            print(f"No completed calculation with wavefunction found for material {material_id}")
            return None
            
        # Get the wavefunction calculation details
        wf_calc = self.db.get_calculation(wavefunction_calc_id)
        if not wf_calc or wf_calc['status'] != 'completed':
            print(f"Wavefunction calculation {wavefunction_calc_id} not completed")
            return None
            
        wf_output_file = Path(wf_calc['output_file'])
        wf_input_file = Path(wf_calc['input_file'])
        
        # Find associated .f9 file
        wf_f9_file = wf_output_file.with_suffix('.f9')
        if not wf_f9_file.exists():
            work_dir = Path(wf_calc.get('work_dir', wf_output_file.parent))
            wf_f9_file = work_dir / f"{wf_output_file.stem}.f9"
            
        if not wf_f9_file.exists() or wf_f9_file.stat().st_size == 0:
            print(f"Wavefunction .f9 file not found (or empty) for {wavefunction_calc_id}")
            return None
            
        # Determine which script to use based on target type
        if base_type in self._d3_types():
            # Use new CRYSTALOptToD3.py for all D3 calculation types
            return self.generate_d3_calculation_new(wavefunction_calc_id, target_calc_type)
        else:
            print(f"Unsupported property calculation type: {target_calc_type}")
            return None
            
    def generate_freq_from_sp(self, sp_calc_id: str) -> Optional[str]:
        """
        Generate FREQ calculation from completed SP using CRYSTALOptToD12.py.
        
        Args:
            sp_calc_id: ID of completed SP calculation
            
        Returns:
            New FREQ calculation ID if successful, None otherwise
        """
        return self.generate_numbered_calculation(sp_calc_id, "FREQ")
        
    def generate_freq_from_opt(self, opt_calc_id: str, target_calc_type: str = "FREQ") -> Optional[str]:
        """
        Generate FREQ calculation from completed OPT using CRYSTALOptToD12.py.
        Supports numbered variants (FREQ, FREQ2, FREQ3, etc.)
        
        Args:
            opt_calc_id: ID of completed OPT calculation
            target_calc_type: Target calculation type (FREQ, FREQ2, etc.)
            
        Returns:
            New FREQ calculation ID if successful, None otherwise
        """
        # Simply delegate to generate_numbered_calculation which handles all types
        return self.generate_numbered_calculation(opt_calc_id, target_calc_type)

    def _crystal(self):
        """This engine's ``(CrystalBackend, EngineWriters)``, built on first use (CODES §4 B6a)."""
        pair = getattr(self, "_crystal_facade", None)
        if pair is None:
            from mace.codes.crystal.backend import CrystalBackend
            from mace.codes.crystal.calculations.engine_writers import EngineWriters
            pair = self._crystal_facade = (CrystalBackend(), EngineWriters(self))
        return pair

    def _write(self, route: str, source_calc_id: str, target_calc_type: Optional[str] = None, *,
               step_cfg: Optional[Dict] = None) -> Optional[str]:
        """Generate the next calculation; returns its calc id or None. Through the CRYSTAL backend (the generator
        ``route`` names, ``engine_writers.ROUTES``, looked up on this engine at call time), unless the target step
        of a plan with ``plan_version`` names another code or the source row ran in another code: then through the
        generic path ``_write_edge`` (the mixed-code contract §5). ``step_cfg`` is not read: a step's code comes
        from the plan (§4.4)."""
        from mace.codes.crystal.calculations.engine_writers import EngineStep
        if target_calc_type is not None:
            edge = self._edge_of(source_calc_id, target_calc_type)
            if edge is not None:
                made = self._write_edge(*edge)
                return made[0] if made else None
        backend, writers = self._crystal()
        return backend.write_input(EngineStep(route, source_calc_id, target_calc_type), writers=writers)

    def _restart(self, kind: str, source_calc_id: str, target_calc_type: str, *args) -> bool:
        """Stage restart ``kind`` (``engine_writers.RESTARTS``) through the CRYSTAL backend: the
        engine's helper called with ``args``; returns its bool."""
        from mace.codes.crystal.calculations.engine_writers import EngineStep
        backend, writers = self._crystal()
        return backend.stage_restart(EngineStep(kind, source_calc_id, target_calc_type), None, None, None,
                                     writers=writers, kind=kind, args=args)

    # --- mixed-code steps (the mixed-code workflow contract, §2.1-§2.5a, §3, §4.4, §5) ----------------------
    #
    # A plan with ``plan_version`` may name another code per step (``step_configurations[<KEY>]["code"]``). An edge
    # whose target step or source row is not CRYSTAL takes the generic path ``_write_edge``: the source run is the
    # parent, the child is built from the step as ``mace convert --code`` builds it, ``check_handoff`` gives the one
    # verdict, the code's ``write_input`` writes it and ``mace submit --track``'s route submits it. A plan without
    # ``plan_version`` never reads a step's code: every row and step is CRYSTAL and today's path runs.

    def _plan_quiet(self, workflow_id: Optional[str]) -> Optional[Dict[str, Any]]:
        """``_load_workflow_plan`` without its messages (these lookups run on every follow-up; a missing plan is
        reported where the sequence is read)."""
        if not workflow_id:
            return None
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            return self._load_workflow_plan(workflow_id)

    @staticmethod
    def _plan_step(plan: Optional[Dict[str, Any]], calc_type: str) -> Tuple[Optional[str], Dict[str, Any]]:
        """(key, config) of the plan's step of type ``calc_type`` (keys ``<type>_<position>``), else (None, {})."""
        for key, cfg in ((plan or {}).get('step_configurations') or {}).items():
            if key.rsplit('_', 1)[0] == calc_type and isinstance(cfg, dict):
                return key, cfg
        return None, {}

    @staticmethod
    def _codes_of_plan(plan: Optional[Dict[str, Any]]) -> Dict[str, str]:
        """{step type: code} of a plan with ``plan_version`` (``resolve_code`` of the step, never the folder or
        site level, §4.4); {} for a plan without it, whose code keys are not read."""
        if not (isinstance(plan, dict) and plan.get('plan_version')):
            return {}
        from mace.core.selection import resolve_code
        return {key.rsplit('_', 1)[0]: resolve_code(cfg, None, None, None)[0]
                for key, cfg in (plan.get('step_configurations') or {}).items() if isinstance(cfg, dict)}

    @staticmethod
    def _row_settings(row: Optional[Dict]) -> Dict[str, Any]:
        try:
            s = json.loads((row or {}).get('settings_json') or '{}')
        except (json.JSONDecodeError, TypeError, AttributeError):
            return {}
        return s if isinstance(s, dict) else {}

    @classmethod
    def _step_type_of(cls, row: Dict) -> str:
        """The plan step a row stands for: its ``workflow_calc_type`` (every row the generic path makes records it;
        another code's ``calc_type`` column holds its base kind, so a QE SP2 row says SP), else its calc type."""
        wct = cls._row_settings(row).get('workflow_calc_type')
        return wct if isinstance(wct, str) and wct else row.get('calc_type')

    def _fitting_rows(self, material_id: str, workflow_id: Optional[str] = None,
                      rows: Optional[List[Dict]] = None) -> List[Dict]:
        """The material's rows that may stand for their plan step, the one filter every selector reads: the row's
        code is its step's code (CRYSTAL for every step of a plan without ``plan_version``), and in a database
        other workflows share, a row stamped with another workflow's id is not this workflow's. In a shared
        database a tracked QE SP row used to stand in for a planned CRYSTAL SP, and BAND and DOSS started from it."""
        from mace.core.run import DEFAULT_CODE, code_of
        if rows is None:
            rows = self.db.get_calculations_by_status(material_id=material_id)
        wid = workflow_id if workflow_id is not None else getattr(self, '_step_wid', None)
        codes = self._codes_of_plan(self._plan_quiet(wid))
        shared = bool(wid) and not self._is_own_database(wid)
        out = []
        for row in rows:
            if code_of(row) != codes.get(self._step_type_of(row), DEFAULT_CODE):
                continue
            if self._row_settings(row).get('run_mode') == 'recorded':
                # a run a folder build recorded (populate_completed_jobs.RECORDED): never a plan step's row
                continue
            if shared:
                other = self._row_settings(row).get('workflow_id')
                if other and str(other).replace('workflow_', '') != str(wid).replace('workflow_', ''):
                    continue
            out.append(row)
        return out

    def _rows_for_step(self, material_id: str, calc_type: str, *, workflow_id: Optional[str] = None,
                       frame_branch: Optional[int] = None, rows: Optional[List[Dict]] = None) -> List[Dict]:
        """The rows a selector may use for the plan step ``calc_type`` (``_fitting_rows`` of that step); with
        ``frame_branch``, only the rows of that sampled-frame branch."""
        out = []
        for row in self._fitting_rows(material_id, workflow_id, rows):
            if self._step_type_of(row) != calc_type:
                continue
            if frame_branch is not None and self._row_settings(row).get('frame_branch') != frame_branch:
                continue
            out.append(row)
        return out

    def _completed_by_type(self, material_id: str, rows: Optional[List[Dict]] = None) -> Dict[str, List[Dict]]:
        """{step type: [completed rows]} of ``_fitting_rows``, in the database's order."""
        out: Dict[str, List[Dict]] = {}
        for row in self._fitting_rows(material_id, rows=rows):
            if row['status'] == 'completed':
                out.setdefault(self._step_type_of(row), []).append(row)
        return out

    def _edge_of(self, source_calc_id: str, target_calc_type: str) -> Optional[Tuple[Dict, str, Optional[str], Dict]]:
        """(source row, target, workflow id, plan) when the edge takes the generic path: the target step of a plan
        with ``plan_version`` names another code, or the source row ran in another code; else None."""
        from mace.core.run import DEFAULT_CODE, code_of
        get = getattr(getattr(self, 'db', None), 'get_calculation', None)
        source = get(source_calc_id) if get is not None else None
        if not isinstance(source, dict):
            return None
        wid = self._workflow_id_of(source)
        plan = self._plan_quiet(wid)
        if self._codes_of_plan(plan).get(target_calc_type, DEFAULT_CODE) == DEFAULT_CODE \
                and code_of(source) == DEFAULT_CODE:
            return None
        return source, target_calc_type, wid, plan or {}

    @staticmethod
    def _run_handle(row: Dict):
        """The parent ``RunHandle`` of a row: its output's folder and stem (else its input's)."""
        from mace.core.run import RunHandle, code_of
        path = Path(row.get('output_file') or row.get('input_file') or '')
        work_dir = str(path.parent) if path.name else str(row.get('work_dir') or '')
        return RunHandle(material_id=row['material_id'], code=code_of(row), work_dir=work_dir,
                         job_name=path.stem, calc_id=row.get('calc_id'))

    def _store_refusal(self, parent: Dict, step: str, reason: str, fix: Optional[str]) -> None:
        """A refused edge writes no child row: the reason goes on the parent row, ``settings_json.handoff_refused``,
        a list with one ``{"step", "reason", "fix"}`` entry per refused child step (the entry of a step refused
        again is replaced; §3), and one line is printed. The parent stays as it is."""
        entries = [e for e in (self._row_settings(parent).get('handoff_refused') or [])
                   if isinstance(e, dict) and e.get('step') != step]
        entries.append({"step": step, "reason": reason, "fix": fix or None})
        self.db.update_calculation_settings(parent['calc_id'], {"handoff_refused": entries}, merge=True)
        print(f"{step}: not started from {parent['calc_id']}: {reason}")

    def _write_edge(self, source: Dict, target_calc_type: str, workflow_id: Optional[str], plan: Dict, *,
                    frame_branch: Optional[int] = None) -> List[str]:
        """The generic path of one plan edge, the row ``source`` -> the plan step ``target_calc_type``; the new calc
        ids. In a sampled-frame branch (the source row's ``frame_branch``) the child stays in the branch; a
        ``sample:K`` frame rule on the step makes one branch per sampled frame (round 38 "2a"). A CRYSTAL step after
        a CRYSTAL row of a branch is written by CRYSTAL's own generator (``_write_in_branch``)."""
        from mace.core.run import DEFAULT_CODE, code_of
        from mace.core.trajectory import parse_frame_rule
        key, cfg = self._plan_step(plan, target_calc_type)
        key = key or target_calc_type
        code = self._codes_of_plan(plan).get(target_calc_type, DEFAULT_CODE)
        if frame_branch is None:
            frame_branch = self._row_settings(source).get('frame_branch')
        if frame_branch is not None and code == DEFAULT_CODE and code_of(source) == DEFAULT_CODE:
            return self._write_in_branch(source, target_calc_type, key, frame_branch)
        rule = None
        text = (cfg.get('handoff') or {}).get('frame') if isinstance(cfg.get('handoff'), dict) else None
        if text:
            try:
                rule = parse_frame_rule(str(text))
            except ValueError as exc:
                self._store_refusal(source, key, str(exc), None)
                return []
        parent = self._run_handle(source)
        if rule is not None and rule.kind == "sample" and frame_branch is None:
            return self._fan_out(source, parent, target_calc_type, key, cfg, code, rule, workflow_id, plan)
        made = self._edge(source, parent, target_calc_type, key, cfg, code, rule, workflow_id, plan,
                          frame_branch=frame_branch)
        return [made] if made else []

    def _write_in_branch(self, source: Dict, target_calc_type: str, key: str, frame_branch: int) -> List[str]:
        """A CRYSTAL step after a CRYSTAL row of the sampled-frame branch ``frame_branch`` (round 38 "2a"): the
        generator ``execute_workflow_step``'s CRYSTAL branches choose for the step's kind (``_write``), run with the
        branch set (``_branch``), so it picks its source rows in the branch, names the child's folder and job
        ``_f<i>`` and records the branch, the plan step and its position (``_branch_records``)."""
        base = self._parse_calc_type(target_calc_type)[0]
        if base == "TAU":
            self._store_refusal(source, key, BRANCH_TAU_NOT_RUN, None)
            return []
        route = ("freq_from_opt" if base == "FREQ" else "property" if base in self._d3_types() else "numbered")
        position = int(key.rsplit('_', 1)[-1]) if key and key.rsplit('_', 1)[-1].isdigit() else None
        saved = getattr(self, '_branch', None)
        self._branch = {"frame_branch": frame_branch, "workflow_step": position}
        try:
            made = self._write(route, source['calc_id'], target_calc_type)
        finally:
            self._branch = saved
        return [made] if made else []

    def _branch_tag(self) -> str:
        """``_f<i>`` while a generator runs inside the sampled-frame branch ``i`` (``_write_in_branch``), else ""."""
        branch = getattr(self, '_branch', None)
        return f"_f{branch['frame_branch']}" if branch else ""

    def _branch_records(self, calc_type: str) -> Dict[str, Any]:
        """The settings a row made inside a sampled-frame branch records (as ``_store_edge`` records them): its
        ``frame_branch``, the plan step it stands for and that step's 1-based plan position; {} outside a branch."""
        branch = getattr(self, '_branch', None)
        if not branch:
            return {}
        out = {"frame_branch": branch["frame_branch"], "workflow_calc_type": calc_type}
        if branch.get("workflow_step") is not None:
            out["workflow_step"] = branch["workflow_step"]
        return out

    def _in_branch(self, row: Dict) -> bool:
        """The row belongs to the sampled-frame branch a generator runs in (every row outside a branch)."""
        branch = getattr(self, '_branch', None)
        return not branch or self._row_settings(row).get('frame_branch') == branch['frame_branch']

    def _fan_out(self, source, parent, target_calc_type, key, cfg, code, rule, workflow_id, plan) -> List[str]:
        """Round 38 "2a": the frames ``sample:K`` picks, chosen once on the parent's trajectory (its statistics and
        MSER-5 cut once), then one child per index, each through its own ``check_handoff`` with the frame
        ``FrameRule("index", i)`` and ``frame_branch = i``. A parent with no trajectory gets one child (the rule
        is a note there)."""
        from mace import codes
        from mace.codes.handoff import parent_structure
        from mace.core.refusal import RefusedError
        from mace.core.trajectory import FrameRule
        try:
            _, choice, _ = parent_structure(parent, frame=rule)
        except RefusedError as exc:
            self._store_refusal(source, key, exc.refusals[0].reason, exc.refusals[0].fix)
            return []
        except (codes.UnknownCode, codes.CodeUnavailable) as exc:
            self._store_refusal(source, key, getattr(exc, 'reason', None) or str(exc), None)
            return []
        if choice is None:
            made = self._edge(source, parent, target_calc_type, key, cfg, code, rule, workflow_id, plan)
            return [made] if made else []
        out = []
        for i in choice.indices:
            made = self._edge(source, parent, target_calc_type, key, cfg, code, FrameRule("index", index=i),
                              workflow_id, plan, frame_branch=i, sampled=rule.text())
            if made:
                out.append(made)
        return out

    def _child_calc(self, cfg: Dict, code: str, kind: str, source: Dict):
        """The child ``CalculationSpec`` of a plan step before its verdict: the step's ``handoff`` answers and the
        material in its settings; the method the user set for the step with its markers (the mixed-code contract
        §2.2a: another code's method mirrors ``method.functional``/``method.dispersion`` in ``options``, CRYSTAL's
        cif2d12 method keys in ``overrides``), else the code's default; ``MDIntent()`` for an MD step."""
        import dataclasses
        from mace import codes
        from mace.core.calc_types import get_kind
        from mace.core.calculation import CalculationSpec
        from mace.core.run import DEFAULT_CODE, code_of
        import mace.methods
        handoff = dict(cfg.get('handoff') or {}) if isinstance(cfg.get('handoff'), dict) else {}
        settings: Dict[str, Any] = {"handoff": handoff, "material_id": source['material_id']}
        md = None
        if get_kind(kind).time_evolution:
            from mace.core.dynamics import MDIntent
            md = MDIntent()
        if code == DEFAULT_CODE:
            from mace.codes.crystal import handoff_in
            # the plan step's keys (flat, as apply_spec merges a spec's overrides and the planner writes them) and
            # its settings file (a spec's settings_file, the planner's Expert level) through the one mapping
            # (F456-171, F456-176); a setting the deck cannot take is the step's refusal, never dropped
            data = None
            if cfg.get('expert_config_file'):
                found = self._find_plan_config(str(cfg['expert_config_file']), None,
                                               f"expert_{kind.lower()}_configs")
                if found is None:
                    raise ValueError(f"the plan's settings file for this step was not found "
                                     f"({cfg['expert_config_file']})")
                data = json.loads(found.read_text())
            try:
                mapped = handoff_in.step_settings(cfg, kind, data, parent_label=codes.entry(code_of(source)).label,
                                                  file_kind=cfg.get('settings_file_of'))
            except handoff_in.StepSettingError as exc:
                raise ValueError(str(exc))
            settings["overrides"] = mapped.overrides
            if mapped.method_set:
                settings["method_set"] = True
            if mapped.dispersion_set:
                settings["dispersion_set"] = True
            # CRYSTAL's own default (cif2d12's preset: HSE06 with D3) with the parts the step sets; the ladder's
            # method replaces the rest
            return CalculationSpec(method=mapped.method, calc_type=kind, code=code, md=md, settings=settings)
        from mace.codes import cli as code_cli
        backend = codes.get(code)
        options = dict(cfg.get('options') or {}) if isinstance(cfg.get('options'), dict) else {}
        method_class = code_cli._method_class(backend)
        functional, dispersion = options.get("method.functional"), options.get("method.dispersion")
        if functional is not None or dispersion is not None:
            from mace.codes import schema
            sel = code_cli._selection(code, kind, None, method_class)
            first, _ = schema.validate_with_origins(schema.specs_for(sel), {}, sel)
            base = mace.methods.descriptor(str(functional if functional is not None
                                               else first["method.functional"].value))
            if base is None:
                raise ValueError("options: %s has no functional %s" % (backend.label, functional))
            disp = dispersion if dispersion is not None else (
                first["method.dispersion"].value if "method.dispersion" in first else base.dispersion)
            method = dataclasses.replace(base, dispersion=None if disp in (None, "none") else disp)
            if functional is not None:
                settings["method_set"] = True
            if dispersion is not None:
                settings["dispersion_set"] = True
        else:
            method = code_cli._method(backend, method_class, {}, None)
            if "method.functional" in {s.key for s in code_cli.specs(code, kind, method_class=method_class)}:
                from mace.codes import schema
                sel = code_cli._selection(code, kind, None, method_class)
                first, _ = schema.validate_with_origins(schema.specs_for(sel), {}, sel)
                method = code_cli._method(backend, method_class,
                                          {k: first[k].value for k in METHOD_MIRRORS if k in first}, None)
        return CalculationSpec(method=method, calc_type=kind, code=code, md=md, settings=settings)

    @staticmethod
    def _same_code_values(code: str, backend, source: Dict, structure, handoff: Dict, sel):
        """A same-code child's parent (the mixed-code contract §2.5a) through the one follow-up builder the CLI and
        the GUI follow-up read: ``cli.follow_up_values`` of the parent's output, then ``cli.with_values`` for the
        step's selection, with the structure of the verdict. Its ``values`` are the backend's own route where it has
        one (``child_parent_values`` with the ``lammps_supercell`` answer), else the parent's recorded options with
        origin user, parent or parent-mapped and, for a code whose method is a spec (QE), the parent's functional
        and dispersion from ``run.method_json`` (decision 43: a follow-up keeps its parent's values); its ``method``
        gives the model axis through ``cli.parent_model_of``. None when the builder refuses the parent as a source."""
        from mace.codes import cli as code_cli
        out = source.get('output_file')
        if not out:
            return None
        found = code_cli.follow_up_values(Path(out), code, None)
        if found.refusal is not None:
            return None
        return code_cli.with_values(found._replace(structure=structure), backend, sel,
                                    answer=handoff.get("lammps_supercell"))

    def _edge(self, source, parent, target_calc_type, key, cfg, code, rule, workflow_id, plan, *,
              frame_branch: Optional[int] = None, sampled: Optional[str] = None) -> Optional[str]:
        """One child of the generic path: its verdict, then its input and row (``_make_child``); a refusal, or a
        question nobody answered, is stored on the parent (``_store_refusal``) and no row is made. An unanswered
        ``md_supercell`` counts as stop at run time (ruling 11: "11. sure")."""
        from mace import codes
        from mace.codes.handoff import MD_SUPERCELL_STOP, _supercell_copies, check_handoff
        from mace.core.refusal import RefusedError
        kind = self._parse_calc_type(target_calc_type)[0]
        handoff = dict(cfg.get('handoff') or {}) if isinstance(cfg.get('handoff'), dict) else {}
        try:
            backend = codes.get(code)
            child = self._child_calc(cfg, code, kind, source)
            verdict = check_handoff(parent, child, ctx=None, frame=rule, freq_geometry=handoff.get('freq_geometry'))
        except (codes.UnknownCode, codes.CodeUnavailable, ValueError, RefusedError) as exc:
            reason = (exc.refusals[0].reason if isinstance(exc, RefusedError) else
                      getattr(exc, 'reason', None) or str(exc))
            self._store_refusal(source, key, reason, None)
            return None
        if verdict.status == "refused":
            first = verdict.refusals[0]
            self._store_refusal(source, key, first.reason, first.fix)
            return None
        unanswered = [a for a in verdict.asks if a.answered is None]
        if unanswered:
            ask = unanswered[0]
            reason = (MD_SUPERCELL_STOP.format(m=_supercell_copies(verdict.structure), child=backend.label)
                      if ask.id == "md_supercell" else ask.question)
            self._store_refusal(source, key, reason, None)
            return None
        try:
            return self._make_child(source, parent, target_calc_type, key, cfg, code, kind, backend, child,
                                    verdict, workflow_id, plan, rule, frame_branch, sampled)
        except (RefusedError, ValueError, NotImplementedError) as exc:
            reason = (exc.refusals[0].reason if isinstance(exc, RefusedError) else str(exc))
            self._store_refusal(source, key, reason, None)
            return None

    def _make_child(self, source, parent, target_calc_type, key, cfg, code, kind, backend, child, verdict,
                    workflow_id, plan, rule, frame_branch, sampled) -> Optional[str]:
        """Write and submit the child of a verdict: the step folder ``step_<n>_<TYPE>/<core><suffix>`` as the
        generators form it (``_f<i>`` in a branch); CRYSTAL's deck through ``write_input`` (the deck ``mace
        convert`` writes from the structure's CIF) with the row, job script, metadata and submission the generators
        make; another code's input through ``write_input`` with the options resolved as ``mace convert --code``
        resolves them, submitted and recorded by ``mace submit --track``'s route. Then ``_store_edge``."""
        import dataclasses
        from mace.core.run import DEFAULT_CODE, code_of
        from mace.core.refusal import RefusedError
        foreign = code != code_of(source)
        structure = verdict.structure
        method = verdict.intent.method if verdict.intent is not None and verdict.intent.method is not None \
            else child.method
        material_id = source['material_id']
        workflow_base = self.get_workflow_output_base(source)
        step_num = self._get_next_step_number(workflow_base, target_calc_type)
        base_type, type_num = self._parse_calc_type(target_calc_type)
        suffix = f"_{base_type.lower()}{type_num}" if type_num > 1 else f"_{base_type.lower()}"
        branch = f"_f{frame_branch}" if frame_branch is not None else ""
        core = self.extract_core_material_name(material_id)
        step_dir = workflow_base / f"step_{step_num:03d}_{target_calc_type}" / f"{core}{suffix}{branch}"
        handoff = dict(child.settings.get("handoff") or {})
        settings = dict(child.settings)
        settings["handoff"] = handoff
        if code == DEFAULT_CODE:
            calc = dataclasses.replace(child, method=method, settings=settings)
            job = f"{core}{suffix}{branch}"
            step_dir.mkdir(parents=True, exist_ok=True)
            deck = Path(backend.write_input(calc, step_dir, structure=structure, parent=parent, job_name=job)[0])
            calc_id = self._crystal_child_row(source, target_calc_type, deck, step_dir, job, step_num,
                                              workflow_base, workflow_id)
            notes = list(verdict.notes)
            try:
                from mace.codes.crystal import handoff_in
                notes += [n for n in handoff_in.prepare(calc, structure, step_dir / f"{job}.handoff", name=job).notes
                          if n not in notes]
            except (RefusedError, ValueError):
                pass
            if calc_id is not None and parent is not None:
                # the parent record beside the CIF and options (mace next's for the same edge), read by the row
                from mace.codes import next as code_next
                given = cfg.get('handoff') if isinstance(cfg.get('handoff'), dict) else {}
                code_next.record_crystal(step_dir / f"{job}.handoff", parent, backend, step_dir, verdict, given,
                                         target_calc_type)
                if hasattr(self.db, '_get_connection'):
                    code_next.store_deck_lineage(self.db, calc_id, deck)
        else:
            from mace.codes import cli as code_cli, schema
            if foreign and verdict.kmesh is not None:
                handoff["kmesh"] = verdict.kmesh.to_dict()
            method_class = code_cli._method_class(backend)
            sel = code_cli._selection(code, kind, None, method_class, structure.periodicity)
            specs_ = schema.specs_for(sel)
            by_key = {s.key: s for s in specs_}
            typed = {}
            for k, v in (cfg.get('options') or {}).items():
                # another code's step takes its method from the verdict; a same-code step's mirror is a user value
                if k in METHOD_MIRRORS and (foreign or k not in by_key):
                    continue
                if k not in by_key:
                    raise ValueError("options: %s has no setting %s for %s" % (backend.label, k, kind))
                typed[k] = schema.coerce(by_key[k], v, source="plan")
            found = None if foreign else self._same_code_values(code, backend, source, structure, handoff, sel)
            parent_values = found.values if found is not None else None
            resolved, refusals = schema.validate_with_origins(
                specs_, typed, sel, parent_values=parent_values,
                mapped=verdict if foreign and verdict.status == "ok" else None, draw_seed=True)
            if refusals:
                raise RefusedError(list(refusals))
            settings["options"] = schema.provenance_settings(resolved, specs_)["options"]
            if found is not None:     # a follow-up keeps the parent's method, the half the step sets is the user's
                method = code_cli._method(backend, method_class,
                                          {k: resolved[k].value for k in METHOD_MIRRORS
                                           if k in resolved and resolved[k].value is not None},
                                          code_cli.parent_model_of(found, backend, method_class))
            calc = dataclasses.replace(child, method=method, settings=settings)
            job = code_cli.run_name(backend, calc, {k: r.value for k, r in resolved.items()}, structure) + branch
            step_dir.mkdir(parents=True, exist_ok=True)
            paths = backend.write_input(calc, step_dir, structure=structure, parent=parent, job_name=job)
            inp = next((Path(p) for p in paths if backend.claims_input(Path(p), Path(p).read_text(errors="replace"))),
                       None)
            if inp is None:
                raise ValueError("%s wrote no input for %s" % (backend.label, target_calc_type))
            calc_id = self._submit_code_input(inp, backend, workflow_id, cfg.get('resources'),
                                              parent=source['calc_id'])
            notes = list(verdict.notes)
        if calc_id is None:
            print(f"Generated {target_calc_type} input {step_dir} but no calculation was recorded")
            return None
        self._store_edge(calc_id, source, key, target_calc_type, step_num, workflow_id, verdict, foreign,
                         notes, frame_branch, sampled, dict(cfg.get('handoff') or {}) if isinstance(
                             cfg.get('handoff'), dict) else {})
        return calc_id

    def _crystal_child_row(self, source, target_calc_type, deck, step_dir, job, step_num, workflow_base,
                           workflow_id) -> Optional[str]:
        """A CRYSTAL child of another code's run: the job script, row, metadata and submission
        ``generate_numbered_calculation`` makes for its deck, with ``generation_method`` "handoff" (no GUESSP: a
        foreign parent has no wavefunction)."""
        slurm_script_path = self._create_slurm_script_for_calculation(
            step_dir, job, target_calc_type, step_num, workflow_base.name)
        wid = workflow_id or workflow_base.name
        settings = {'workflow_id': wid, 'step_number': step_num, 'generated_from': source['calc_id'],
                    'generation_method': 'handoff', 'parent_calc_id': source['calc_id']}
        calc_id = self.db.create_calculation(material_id=source['material_id'], calc_type=target_calc_type,
                                             input_file=str(deck), work_dir=str(step_dir), settings=settings)
        metadata = {'workflow_id': wid, 'step_num': step_num, 'calc_type': target_calc_type,
                    'material_id': source['material_id'], 'calc_id': calc_id, 'generated_from': source['calc_id']}
        with open(step_dir / '.workflow_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        if getattr(self, 'auto_submit', False):
            job_id = self._submit_calculation_to_slurm(slurm_script_path, step_dir, calc_id)
            if job_id:
                self.db.update_calculation_status(calc_id, 'submitted', slurm_job_id=job_id)
                print(f"Submitted {target_calc_type} calculation as job {job_id}: {deck}")
            elif self._was_held():
                print(f"Generated {target_calc_type} calculation {calc_id}: held, submitted as queue slots free up")
            else:
                print(f"Generated {target_calc_type} calculation {calc_id} but submission failed: {deck}")
        else:
            print(f"Generated {target_calc_type} calculation {calc_id} (pending submission): {deck}")
        return calc_id

    def _submit_code_input(self, inp: Path, backend, workflow_id: Optional[str],
                           resources: Optional[Dict[str, Any]] = None, parent: Optional[str] = None) -> Optional[str]:
        """``mace submit --track`` of one input of another code (``submit_code_inputs``) into this engine's
        database, ``MACE_WORKFLOW_ID`` in the environment the job inherits (so its first callback already belongs to
        the workflow); without auto-submission the job script is written and the row recorded as pending. The
        step's ``resources`` go in as mace submit's own options (``--walltime``, the node exclusion) and the
        ``MACE_SLURM_*`` values the site layer reads (``site.step_env``), for the job script only, in the one
        form the first step's submission uses too (``executor.code_step_options``). ``parent``: the calc id of the
        run the step's input was made from; the row joins its material. The row's calc id, or None (the reason was
        printed)."""
        from mace.submission.crystal import submit_code_inputs
        from mace.workflow.executor import code_step_options
        db_path = str(getattr(self.db, 'db_path', None) or 'materials.db')
        opts = code_step_options(resources, db_path, nosubmit=not getattr(self, 'auto_submit', False))
        opts.parent_calc_id = parent
        saved = os.environ.get('MACE_WORKFLOW_ID')
        if workflow_id:
            os.environ['MACE_WORKFLOW_ID'] = workflow_id
        try:
            rc = submit_code_inputs([inp], opts, backends=[backend])
            if rc == 0 and opts.nosubmit:
                from mace.queue.manager import EnhancedCrystalQueueManager
                manager = EnhancedCrystalQueueManager(d12_dir=str(inp.parent), enable_tracking=True,
                                                      organize_outputs=False, db_path=db_path)
                manager.register_run(inp, work_dir=inp.parent, status='pending', parent=parent)
        finally:
            if saved is None:
                os.environ.pop('MACE_WORKFLOW_ID', None)
            else:
                os.environ['MACE_WORKFLOW_ID'] = saved
        with self.db._get_connection() as conn:
            hit = conn.execute("SELECT calc_id FROM calculations WHERE input_file = ? ORDER BY created_at DESC "
                               "LIMIT 1", (str(Path(inp).absolute()),)).fetchone()
        return hit[0] if hit else None

    def _store_edge(self, calc_id, source, key, target_calc_type, step_num, workflow_id, verdict, foreign, notes,
                    frame_branch, sampled, given: Dict) -> None:
        """The records of a row the generic path made (§5; the DB is the complete record): the plan step
        (``workflow_step`` = its 1-based plan position, ``workflow_calc_type``, ``step_number``), the parent
        (``parent_calc_id``, ``generated_from``) and, on an edge from another code or an MD frame,
        ``geometry_source_calc_id``, ``flags_json`` (``from_trajectory_frame``, ``frame_fallback``,
        ``nonstationary``) and ``settings_json.handoff`` = the verdict's ``answers``, ``substitutions``,
        ``not_carried``, ``notes``, ``frame`` and ``kmesh`` (a same-code edge: ``answers`` and ``notes`` only)."""
        from mace.core.calc_types import base_kind
        from mace.codes.handoff import HANDOFF_ANSWERS
        answers = {k: given[k] for k in HANDOFF_ANSWERS if given.get(k) is not None}
        answers.update({a.id: a.answered for a in verdict.asks if a.answered is not None})
        frame = verdict.frame
        position = None
        if key and key.rsplit('_', 1)[-1].isdigit():
            position = int(key.rsplit('_', 1)[-1])
        settings: Dict[str, Any] = {"workflow_id": workflow_id, "workflow_calc_type": target_calc_type,
                                    "step_number": step_num, "parent_calc_id": source['calc_id'],
                                    "generated_from": source['calc_id']}
        if position is not None:
            settings["workflow_step"] = position
        if frame_branch is not None:
            settings["frame_branch"] = frame_branch
        record: Dict[str, Any] = {}
        if answers:
            record["answers"] = answers
        if notes:
            record["notes"] = list(notes)
        if foreign or frame is not None:
            if verdict.substitutions:
                record["substitutions"] = [s.to_dict() for s in verdict.substitutions]
            if verdict.not_carried:
                record["not_carried"] = list(verdict.not_carried)
            if frame is not None:
                record["frame"] = frame.to_dict()
            if verdict.kmesh is not None:
                record["kmesh"] = verdict.kmesh.to_dict()
            flags: Dict[str, Any] = {}
            if frame is not None:
                index = frame.indices[0]
                # the run record's form (RunRecord.settings_json_additions, mace next's record_handoff)
                settings.update(geometry_frame=frame.to_dict(), frame_rule=frame.rule.text(),
                                frame_method=frame.method)
                flags["from_trajectory_frame"] = {"rule": sampled or frame.rule.text(), "index": index}
                if frame.method == "fallback_last":
                    flags["frame_fallback"] = True
            if base_kind(target_calc_type) == "FREQ" and answers.get("freq_geometry") == "direct":
                flags["nonstationary"] = True
            columns = {"geometry_source_calc_id": source['calc_id']}
            if flags:
                columns["flags_json"] = json.dumps(flags, sort_keys=True)
            self.db.store_run_columns(calc_id, **columns)
        if record:
            settings["handoff"] = record
        self.db.update_calculation_settings(calc_id, {k: v for k, v in settings.items() if v is not None},
                                            merge=True)

    def _plan_index(self, row: Dict, sequence: List[str]) -> int:
        """The plan position of a completed row: its ``workflow_calc_type`` when the sequence has it (never counted
        by type: the K rows of a sampled step would map to later positions), else today's count."""
        wct = self._row_settings(row).get('workflow_calc_type')
        if isinstance(wct, str) and wct in sequence:
            return sequence.index(wct)
        return self._find_calc_position_in_sequence(row['calc_type'], row, sequence)

    def _advance_edges(self, row: Dict, sequence: List[str], workflow_id: Optional[str], plan: Dict, *,
                       only_unlisted: bool = False) -> List[str]:
        """Start the plan steps built from the completed ``row`` (``status.parent_index`` names the step's parent)
        through ``_write_edge``, each once per branch; with ``only_unlisted``, only the steps of a kind the CRYSTAL
        branches of ``execute_workflow_step`` do not dispatch (MD)."""
        from mace.workflow.common.constants import CALC_TYPES
        from mace.workflow.status import parent_index
        i = self._plan_index(row, sequence)
        branch = self._row_settings(row).get('frame_branch')
        out = []
        for j in range(i + 1, len(sequence)):
            if parent_index(sequence, j) != i:
                continue
            target = sequence[j]
            if only_unlisted and self._parse_calc_type(target)[0] in CALC_TYPES:
                continue
            if self._calculation_already_exists(row['material_id'], target, frame_branch=branch):
                continue
            out.extend(self._write_edge(row, target, workflow_id, plan, frame_branch=branch))
        return out

    def _after_inserted(self, row: Dict, sequence: List[str], workflow_id: Optional[str], plan: Dict) -> List[str]:
        """A DOSS of a sampled-frame branch has completed, one the plan names or one the engine added (the DOSS a
        TRANSPORT with no trustworthy E_F waits for: ``inserted_for``, no plan step of its own): the steps of its
        branch that waited for it start (``_start_waiting_in_branch``). The completion of any other step starts
        nothing here: only a DOSS is waited for."""
        branch = self._row_settings(row).get('frame_branch')
        if branch is None or self._parse_calc_type(self._step_type_of(row))[0] != "DOSS":
            return []
        return self._start_waiting_in_branch(row['material_id'], branch, sequence, workflow_id, plan)

    def _start_waiting_in_branch(self, material_id: str, branch: int, sequence: List[str],
                                 workflow_id: Optional[str], plan: Dict) -> List[str]:
        """Start, in plan order, every plan step that has no row in the sampled-frame branch ``branch`` and whose
        parent step (``status.parent_index``) has a completed row in that branch, from that row, as the pending
        sweep starts a step outside a branch ("Triggering pending ... calculation"; the sweep never starts branch
        steps). The wait ignores plan order (a TRANSPORT waits for every DOSS of the plan, also a later one), so
        the whole plan is read, not only the steps after the DOSS. A step that still has to wait prints its line
        again and makes no row; a refused step stores its refusal as before."""
        from mace.workflow.status import parent_index
        out = []
        for j, target in enumerate(sequence):
            p = parent_index(sequence, j)
            # a row of the step in any state (also a canceled or timed-out one, which
            # _calculation_already_exists does not count) means the step was started: never a second row here
            if p is None or self._rows_for_step(material_id, target, frame_branch=branch):
                continue
            parents = [r for r in self._rows_for_step(material_id, sequence[p], frame_branch=branch)
                       if r['status'] == 'completed']
            if not parents:
                continue
            print(f"Triggering pending {target} calculation...")
            out.extend(self._write_edge(parents[-1], target, workflow_id, plan, frame_branch=branch))
        return out

    @staticmethod
    def _first_branch_index(plan: Dict, sequence: List[str], material_id: Optional[str] = None) -> Optional[int]:
        """The position of the first sampled step (``frame_branches`` or a ``sample:K`` frame rule) of a plan with
        ``plan_version``; the steps from it on belong to the branches, which the pending sweep does not start. A
        material the plan lists with more than one magnetic ordering (``plan["magnetic"]["structures"][<material>]
        ["branches"]``) runs every step from the first in its branches: 0."""
        if not (isinstance(plan, dict) and plan.get('plan_version')):
            return None
        if material_id is not None and isinstance(plan.get('magnetic'), dict):
            entry = (plan['magnetic'].get('structures') or {}).get(material_id)
            if isinstance(entry, dict) and len(entry.get('branches') or {}) > 1:
                return 0
        for key, cfg in (plan.get('step_configurations') or {}).items():
            if not isinstance(cfg, dict):
                continue
            frame = (cfg.get('handoff') or {}).get('frame') if isinstance(cfg.get('handoff'), dict) else None
            if cfg.get('frame_branches') or str(frame or '').startswith('sample:'):
                step = key.rsplit('_', 1)[0]
                if step in sequence:
                    return sequence.index(step)
        return None

    def _check_and_trigger_pending_calculations(self, material_id: str, planned_sequence: List[str],
                                                skip_geometry_steps: bool = False,
                                                workflow_id: Optional[str] = None) -> List[str]:
        """
        Check for any calculations in the planned sequence that should have been triggered
        but haven't been yet. This handles cases where workflow steps might have been missed.

        With ``skip_geometry_steps=True`` (the dependency-driven sweep run after every
        completion), OPT-type steps are left to strict sequence order: launching e.g. a
        trailing OPT2 as soon as OPT completes would be computationally valid but could
        race downstream steps that select "the highest completed OPT" as their geometry
        source. Property/analysis steps (SP/FREQ/BAND/DOSS/TRANSPORT/CHARGE+POTENTIAL)
        only consume existing results, so they fire as soon as their real dependency
        is satisfied.

        Returns:
            List of new calculation IDs created
        """
        new_calc_ids = []

        if not planned_sequence:
            return new_calc_ids
        self._step_wid = workflow_id or os.environ.get('MACE_WORKFLOW_ID')
            
        # Get all calculations for this material
        all_calcs = self.db.get_calculations_by_status(material_id=material_id)
        
        # Build a map of completed calculations by type (the rows that may stand for their step)
        completed_by_type = self._completed_by_type(material_id, all_calcs)
        # A plan's sampled-frame branches start their own steps (round 38 "2a"), never the sweep
        branched = self._first_branch_index(self._plan_quiet(workflow_id or os.environ.get('MACE_WORKFLOW_ID')),
                                            planned_sequence, material_id)

        # Check if any pending calculations can now be started
        for position, planned_type in enumerate(planned_sequence):
            base_type, type_num = self._parse_calc_type(planned_type)
            if branched is not None and position >= branched:
                continue

            # Geometry-chain steps stay strictly sequence-ordered in sweep mode.
            if skip_geometry_steps and base_type == "OPT":
                continue

            # A TAU step: its strained single points once its SP has finished
            # (beside BAND and DOSS), then the fit once they have all finished
            # (tau_step.py; the TRANSPORT after it waits for that)
            if base_type == "TAU":
                tau_wid = workflow_id or os.environ.get('MACE_WORKFLOW_ID')
                if tau_step.started(self, material_id, planned_type, tau_wid):
                    tau_step.try_fit(self, material_id, tau_wid, planned_type, planned_sequence)
                    continue
                prev_step = self._find_dependency_in_sequence(planned_type, planned_sequence)
                if prev_step and prev_step in completed_by_type:
                    print(f"Triggering pending {planned_type} calculation...")
                    new_calc_ids.extend(tau_step.generate(
                        self, completed_by_type[prev_step][-1]['calc_id'], planned_type, tau_wid))
                continue

            # Skip if already completed or in progress
            if self._calculation_already_exists(material_id, planned_type):
                existing_status = [c['status'] for c in all_calcs if c['calc_type'] == planned_type]
                print(f"Calculation {planned_type} already exists (status: {existing_status}), skipping...")
                continue
                
            # Check dependencies
            can_start = False
            source_calc_id = None
            
            if base_type == "SP":
                # SP calculations depend on their previous step in the workflow sequence
                # Find what step comes before this SP in the planned sequence
                prev_step = self._find_dependency_in_sequence(planned_type, planned_sequence)
                if prev_step and prev_step in completed_by_type:
                    can_start = True
                    source_calc_id = completed_by_type[prev_step][-1]['calc_id']
                    
            elif base_type == "FREQ":
                # FREQ calculations need an optimized geometry from an OPT calculation
                # Wait for the dependency step to complete, but use the highest numbered OPT
                # that has been COMPLETED up to this point (not future OPTs in the sequence)
                prev_step = self._find_dependency_in_sequence(planned_type, planned_sequence)
                if prev_step and prev_step in completed_by_type:
                    # Find the highest numbered OPT calculation that's been completed
                    # This correctly handles cases like: OPT → OPT2 → SP → OPT3 → FREQ → OPT4
                    # where FREQ uses OPT3 (not OPT4 which hasn't run yet)
                    opt_source = self._find_highest_numbered_calc_of_type(completed_by_type, 'OPT')
                    if opt_source:
                        can_start = True
                        source_calc_id = opt_source  # Use highest completed OPT for FREQ generation
                    
            elif base_type in MODULE_STEP_TYPES:
                # ELASTIC, EOS, QHA, CPHF: opt2d12's module deck from the OPT
                # before it in the sequence (the SP when there is none)
                prev_step = self._find_dependency_in_sequence(planned_type, planned_sequence)
                if prev_step and prev_step in completed_by_type:
                    can_start = True
                    source_calc_id = completed_by_type[prev_step][-1]['calc_id']

            elif base_type in self._d3_types():
                # D3 property calculations need a wavefunction from SP or OPT
                # (_find_dependency_in_sequence resolves to the real provider).
                prev_step = self._find_dependency_in_sequence(planned_type, planned_sequence)
                if prev_step and prev_step in completed_by_type:
                    can_start = True
                    source_calc_id = completed_by_type[prev_step][-1]['calc_id']
                    if base_type == "TRANSPORT":
                        # after a TAU step: once its relaxation time is known
                        gate, _ = tau_step.transport_gate(
                            self, material_id, workflow_id or os.environ.get('MACE_WORKFLOW_ID'),
                            planned_sequence, planned_type)
                        if gate in ("wait", "held"):
                            can_start = False
                    
            elif base_type == "OPT":
                # OPT calculations need appropriate source geometry
                prev_step = self._find_dependency_in_sequence(planned_type, planned_sequence)
                if prev_step and prev_step in completed_by_type:
                    # Check if previous step can provide geometry
                    prev_base, _ = self._parse_calc_type(prev_step)
                    
                    if prev_base in ['OPT', 'SP']:  # These can provide geometry
                        can_start = True
                        source_calc_id = completed_by_type[prev_step][-1]['calc_id']
                    else:
                        # Previous step can't provide geometry (e.g., FREQ, BAND, DOSS)
                        # Find the highest numbered OPT completed so far
                        opt_source = self._find_highest_numbered_calc_of_type(completed_by_type, 'OPT')
                        if not opt_source:
                            # No OPT has completed yet: optimize the latest
                            # completed SP's geometry, keeping its settings.
                            opt_source = self._find_highest_numbered_calc_of_type(completed_by_type, 'SP')
                        if opt_source:
                            can_start = True
                            source_calc_id = opt_source
            
            # Trigger the calculation if dependencies are met
            if can_start and source_calc_id:
                print(f"Triggering pending {planned_type} calculation...")
                
                if base_type == "SP":
                    calc_id = self._write("numbered", source_calc_id, planned_type)
                elif base_type == "FREQ":
                    # FREQ always uses generate_freq_from_opt with an OPT calculation
                    # source_calc_id should already be from an OPT due to fixed dependency logic
                    calc_id = self._write("freq_from_opt", source_calc_id, planned_type)
                elif base_type in self._d3_types():
                    # Same new-vs-legacy gate as generate_band_from_sp/doss_from_sp
                    if self._use_new_d3_generation():
                        calc_id = self._write("d3", source_calc_id, planned_type)
                    else:
                        calc_id = self._write("property", source_calc_id, planned_type)
                elif base_type == "OPT":
                    calc_id = self._write("numbered", source_calc_id, planned_type)
                elif base_type in MODULE_STEP_TYPES:
                    calc_id = self._write("numbered", source_calc_id, planned_type)
                else:
                    calc_id = None
                    
                if calc_id:
                    new_calc_ids.append(calc_id)
                    
        return new_calc_ids

    def execute_workflow_step(self, material_id: str, completed_calc_id: str) -> List[str]:
        """The next workflow step(s) for a material after ``completed_calc_id`` (``_execute_workflow_step``), then the
        magnetic ordering of the completed run carried to the rows made from it (``_carry_orderings``): on every
        pass that reaches the row, so a pass killed in between is repaired by the next one. The new calc ids."""
        made = self._execute_workflow_step(material_id, completed_calc_id)
        self._carry_orderings(self.db.get_calculation(completed_calc_id))
        return made

    def _carry_orderings(self, row: Optional[Dict]) -> None:
        """MAG-SPEC §12.3 item 6: the study link of the run ``row`` carried to every row made from it that has none:
        a row whose ``parent_calc_id`` or ``generated_from`` is its calc id, a row whose ``prerequisite_calc_id`` is
        (a property step), and a row of its material and branch the engine added (``inserted_for``, the DOSS of a
        TRANSPORT). Each gets ``study.carry(<the run's input>, <its folder>)`` with the entry ``"*"`` (an engine step
        folder holds one run). Idempotent; ``mace.magnetic`` is imported only when the run's folder holds a
        pointer or the folder above it a study file; never raises (one ``Warning:`` line)."""
        try:
            if not row or not row.get('input_file'):
                return
            parent_input = Path(row['input_file'])
            if not ((parent_input.parent / "magnetic_ordering.json").exists()
                    or (parent_input.parent.parent / "magnetic_orderings.json").exists()):
                return
            from mace.magnetic import study
            if study.find(parent_input) is None:
                return
            calc_id = row['calc_id']
            settings = self._row_settings(row)
            branch, wid = settings.get('frame_branch'), settings.get('workflow_id')
            for child in self.db.get_calculations_by_status(material_id=row['material_id']):
                s = self._row_settings(child)
                if child['calc_id'] == calc_id or not child.get('input_file'):
                    continue
                made_from = calc_id in (s.get('parent_calc_id'), s.get('generated_from'),
                                        child.get('prerequisite_calc_id'))
                added = (s.get('inserted_for') is not None and s.get('frame_branch') == branch
                         and s.get('workflow_id') == wid)
                if not (made_from or added):
                    continue
                child_input = Path(child['input_file'])
                if child_input.parent == parent_input.parent or study.find(child_input) is not None:
                    continue
                study.carry(parent_input, child_input.parent)
        except Exception as exc:  # boundary: the ordering's link never stops a workflow's progression
            print(f"Warning: the magnetic ordering of {(row or {}).get('calc_id')} was not carried to its next "
                  f"steps: {exc}")

    def _pattern_not_carried(self, source_calc: Dict, parent_deck, deck, workflow_id: Optional[str],
                             target_calc_type: str, stdout: str) -> bool:
        """MAG-SPEC §12.3 item 7, in the CRYSTAL generator once the deck is final: for a parent run a magnetic study
        knows whose deck has an ATOMSPIN record (or whose settings keep ``guessp_atomspin``), an open-shell child
        deck with neither ATOMSPIN nor GUESSP (the converter printed why it did not carry the record) is refused
        with that reason (``_store_refusal`` on the parent; no row, no job; the caller removes the deck): True. A step
        asking ``"atomspin": "none"`` is not refused. The two ``Path.exists`` tests come first."""
        folder = Path(parent_deck).parent
        if not ((folder / "magnetic_ordering.json").exists() or (folder.parent / "magnetic_orderings.json").exists()):
            return False
        from mace.magnetic import study
        from mace.magnetic.workflow import NOT_CARRIED
        if study.find(parent_deck) is None:
            return False
        from mace.codes.crystal.d12.CRYSTALOptToD12 import OPEN_SHELL_KEYS, parent_atomspin
        if parent_atomspin(Path(parent_deck).read_text(errors="replace")) is None \
                and not self._row_settings(source_calc).get('guessp_atomspin'):
            return False
        keys = {line.split("#", 1)[0].strip().upper() for line in Path(deck).read_text(errors="replace").splitlines()}
        if not OPEN_SHELL_KEYS & keys or "ATOMSPIN" in keys or any(k.startswith("GUESSP") for k in keys):
            return False
        if str((self.get_workflow_step_config(workflow_id, target_calc_type) or {}).get('atomspin', '')).lower() \
                == 'none':
            return False
        from mace.magnetic.choice import start_for
        if start_for(source_calc) == 'none':          # the chosen run ended nonmagnetic (MAG-SPEC §12.4)
            return False
        said = re.search(r"ATOMSPIN: the parent's starting spins are not written: (.+)", stdout or "")
        why = said.group(1).strip() if said else "the deck was written without them"
        key = self._plan_step(self._plan_quiet(workflow_id), target_calc_type)[0] or target_calc_type
        self._store_refusal(source_calc, key, NOT_CARRIED.format(why=why), None)
        return True

    def _execute_workflow_step(self, material_id: str, completed_calc_id: str) -> List[str]:
        """
        Execute the next workflow step(s) for a material.
        
        Args:
            material_id: Material identifier
            completed_calc_id: ID of just-completed calculation
            
        Returns:
            List of new calculation IDs created
        """
        new_calc_ids = []
        
        # Clean up any failed workflow directories proactively
        self._cleanup_failed_workflow_dirs()
        
        # Get the completed calculation
        completed_calc = self.db.get_calculation(completed_calc_id)
        if not completed_calc:
            print(f"Completed calculation not found: {completed_calc_id}")
            return new_calc_ids
            
        calc_type = completed_calc['calc_type']
        
        print(f"Executing workflow step after {calc_type} completion for {material_id}")
        
        # Determine next steps based on completed calculation type and workflow plan
        # Check if workflow metadata exists to determine planned sequence
        # Look for workflow_id in settings (where it's stored) or metadata
        settings_json = completed_calc.get('settings_json')
        if settings_json:
            try:
                settings = json.loads(settings_json)
            except (json.JSONDecodeError, TypeError):
                settings = {}
        else:
            settings = {}
            
        # Also check for workflow_id from environment when in workflow context
        workflow_id = settings.get('workflow_id') or completed_calc.get('metadata', {}).get('workflow_id')
        if not workflow_id and os.environ.get('MACE_WORKFLOW_ID'):
            workflow_id = os.environ.get('MACE_WORKFLOW_ID')

        # one of SPOLBP's two POLARI runs: the step goes on when both have finished (its SPOLBP run)
        if settings.get('spolbp_part') in ('ref', 'pol') and settings.get('spolbp_main_deck'):
            return self._spolbp_after_part(completed_calc, settings)
        
        
        planned_sequence = self.get_workflow_sequence(workflow_id) if workflow_id else None

        # No plan -> no progression. A hand-submitted calculation reaches this
        # method through the same completion callback a workflow uses, and the
        # default branches below would hand it OPT -> SP -> BAND + DOSS built
        # from template settings it never asked for. Plan first
        # (`mace submit --progress`, `mace workflow`), then progress.
        if not planned_sequence and not getattr(self, 'allow_planless_progression', False):
            print(f"No workflow plan for {calc_type} {completed_calc_id} - recording completion only.")
            print("  (this calculation was not submitted as part of a workflow;")
            print("   use 'mace submit --progress' or 'mace workflow' to plan follow-up steps)")
            return new_calc_ids

        if planned_sequence and self._held_by_control(workflow_id, f"{calc_type} {completed_calc_id}"):
            return new_calc_ids

        if planned_sequence and self._auto_progression_off(workflow_id):
            self._print_held_by_plan(workflow_id, f"{calc_type} {completed_calc_id}")
            return new_calc_ids

        if planned_sequence and self._held_by_job_cap(workflow_id, f"{calc_type} {completed_calc_id}"):
            return new_calc_ids

        # The workflow whose plan steps the selectors below match rows to (_fitting_rows); a row that stands
        # for no step of it (another code's run in a database other runs share) progresses nothing
        self._step_wid = workflow_id
        if planned_sequence and not self._fitting_rows(material_id, workflow_id, [completed_calc]):
            print(f"{calc_type} {completed_calc_id} is not a step of {workflow_id} (it ran in another code or "
                  f"workflow) - recording completion only.")
            return new_calc_ids
        # A plan with plan_version may run steps in other codes (the mixed-code contract §4.3-§4.4): a
        # completed row of another code, or of a sampled-frame branch, starts the steps built from it
        # (status.parent_index) through the generic path, and nothing else runs for it; a CRYSTAL row first
        # starts its children of a kind the branches below do not dispatch (MD), then the branches run.
        plan = self._plan_quiet(workflow_id) if planned_sequence else None
        if isinstance(plan, dict) and plan.get('plan_version'):
            from mace.core.run import DEFAULT_CODE, code_of
            if code_of(completed_calc) != DEFAULT_CODE or settings.get('frame_branch') is not None:
                # a screening row of a structure whose orderings are chosen among: the gate (MAG-SPEC §12.4)
                gated = isinstance(plan.get('magnetic'), dict) and settings.get('frame_branch') is not None
                if gated:
                    from mace.magnetic import choice
                    gated = choice.gates(plan, completed_calc, planned_sequence)
                new_calc_ids.extend(choice.gate(self, workflow_id, material_id, plan, planned_sequence, completed_calc)
                                    if gated else self._advance_edges(completed_calc, planned_sequence, workflow_id,
                                                                      plan))
                new_calc_ids.extend(self._after_inserted(completed_calc, planned_sequence, workflow_id, plan))
                import sqlite3
                try:
                    self.db.update_workflow_state(workflow_id, completed_step=self._step_type_of(completed_calc))
                except (sqlite3.Error, OSError, ValueError) as e:
                    print(f"Failed to update workflow state: {e}")
                if new_calc_ids:
                    print(f"Generated {len(new_calc_ids)} new calculations: {new_calc_ids}")
                else:
                    print(f"No follow-up calculations generated for {self._step_type_of(completed_calc)}")
                return new_calc_ids
            new_calc_ids.extend(self._advance_edges(completed_calc, planned_sequence, workflow_id, plan,
                                                    only_unlisted=True))

        # Parse current calculation type to handle numbered types
        base_type, type_num = self._parse_calc_type(calc_type)
        
        if base_type == "OPT":
            # Generate next steps based on workflow plan or default behavior
            if planned_sequence:
                # Find current position in sequence and get next step
                current_index = self._find_calc_position_in_sequence(calc_type, completed_calc, planned_sequence)
                next_steps = self._get_next_steps_from_sequence(current_index, planned_sequence, calc_type)
                
                # Track completed and failed calculations for dependency checking
                all_calcs = self.db.get_calculations_by_status(material_id=material_id)
                completed_calcs = set(self._completed_by_type(material_id, all_calcs))
                failed_generations = set()  # Track failures in this execution
                
                for next_calc_type in next_steps:
                    # Check if calculation already exists (submitted, running, or completed)
                    if self._calculation_already_exists(material_id, next_calc_type):
                        print(f"Calculation {next_calc_type} already exists for {material_id}, skipping...")
                        continue
                    
                    # Check dependencies first
                    deps_met, blocking_calc = self._check_dependencies_met(
                        next_calc_type, material_id, planned_sequence, 
                        completed_calcs, failed_generations, workflow_id
                    )
                    
                    if not deps_met:
                        print(f"Skipping {next_calc_type} - dependency {blocking_calc} not met")
                        continue
                    
                    next_base_type, next_num = self._parse_calc_type(next_calc_type)
                    
                    if next_base_type == "OPT":
                        # Generate another optimization (OPT2, OPT3, etc.)
                        opt_calc_id = self._write("numbered", completed_calc_id, next_calc_type)
                        if opt_calc_id:
                            new_calc_ids.append(opt_calc_id)
                        else:
                            failed_generations.add(next_calc_type)
                            # OPT is usually critical
                            print(f"CRITICAL: Failed to generate {next_calc_type}")
                    elif next_base_type == "SP":
                        sp_calc_id = self._write("numbered", completed_calc_id, next_calc_type)
                        if sp_calc_id:
                            new_calc_ids.append(sp_calc_id)
                        else:
                            failed_generations.add(next_calc_type)
                            # SP is usually critical if BAND/DOSS follow
                            print(f"CRITICAL: Failed to generate {next_calc_type}")
                    elif next_base_type == "FREQ":
                        # FREQ needs optimized geometry from the highest numbered OPT calculation
                        all_calcs = self.db.get_calculations_by_status(material_id=material_id)
                        
                        # Build completed_by_type dict for finding highest OPT
                        completed_by_type = self._completed_by_type(material_id, all_calcs)
                        
                        # Find the highest numbered OPT
                        opt_calc_id = self._find_highest_numbered_calc_of_type(completed_by_type, 'OPT')
                        
                        if opt_calc_id:
                            freq_calc_id = self._write("freq_from_opt", opt_calc_id, next_calc_type)
                            if freq_calc_id:
                                new_calc_ids.append(freq_calc_id)
                            else:
                                failed_generations.add(next_calc_type)
                                if self._is_calculation_optional(next_calc_type):
                                    print(f"Failed to generate optional {next_calc_type}, continuing...")
                                else:
                                    print(f"CRITICAL: Failed to generate {next_calc_type}")
                        else:
                            print(f"No completed OPT calculation found for {next_calc_type} generation")
                            failed_generations.add(next_calc_type)
            else:
                # Default behavior: generate SP only (FREQ should be explicitly requested in workflow)
                # Idempotency guard: progression can re-fire for the same
                # completed calc (retry callbacks, concurrent completions) —
                # without this check every re-fire generated ANOTHER SP
                # (sp2, sp3, ...) for manual/no-plan submissions.
                if self._calculation_already_exists(material_id, 'SP'):
                    print(f"SP already exists for {material_id}, skipping default generation")
                else:
                    sp_calc_id = self._write("sp_from_opt", completed_calc_id)
                    if sp_calc_id:
                        new_calc_ids.append(sp_calc_id)
                # Note: FREQ generation removed from default behavior - should be explicitly in workflow plan
        
        elif base_type == "SP":
            # Generate next steps based on workflow plan or default behavior
            print(f"SP completed. Planned sequence: {planned_sequence}")
            if planned_sequence:
                # Find current position and get next steps
                current_index = self._find_calc_position_in_sequence(calc_type, completed_calc, planned_sequence)
                next_steps = self._get_next_steps_from_sequence(current_index, planned_sequence, calc_type)
                
                # Track completed and failed calculations for dependency checking
                all_calcs = self.db.get_calculations_by_status(material_id=material_id)
                completed_calcs = set(self._completed_by_type(material_id, all_calcs))
                failed_generations = set()  # Track failures in this execution
                
                # Generate calculations for all next steps (which may be parallel)
                for next_calc_type in next_steps:
                    # Check if calculation already exists (submitted, running, or completed)
                    if self._calculation_already_exists(material_id, next_calc_type):
                        print(f"Calculation {next_calc_type} already exists for {material_id}, skipping...")
                        continue
                    
                    # Check dependencies first
                    deps_met, blocking_calc = self._check_dependencies_met(
                        next_calc_type, material_id, planned_sequence, 
                        completed_calcs, failed_generations, workflow_id
                    )
                    
                    if not deps_met:
                        print(f"Skipping {next_calc_type} - dependency {blocking_calc} not met")
                        continue
                    
                    try:
                        next_base_type, next_num = self._parse_calc_type(next_calc_type)
                        
                        if next_base_type == "DOSS":
                            print(f"Generating {next_calc_type} from planned sequence...")
                            doss_calc_id = self._write("property", completed_calc_id, next_calc_type)
                            if doss_calc_id:
                                new_calc_ids.append(doss_calc_id)
                            else:
                                # Generation failed
                                failed_generations.add(next_calc_type)
                                if self._is_calculation_optional(next_calc_type):
                                    print(f"Failed to generate optional {next_calc_type}, continuing...")
                                else:
                                    print(f"CRITICAL: Failed to generate {next_calc_type}")
                        elif next_base_type == "BAND":
                            print(f"Generating {next_calc_type} from planned sequence...")
                            band_calc_id = self._write("property", completed_calc_id, next_calc_type)
                            if band_calc_id:
                                new_calc_ids.append(band_calc_id)
                            else:
                                # Generation failed
                                failed_generations.add(next_calc_type)
                                if self._is_calculation_optional(next_calc_type):
                                    print(f"Failed to generate optional {next_calc_type}, continuing...")
                                else:
                                    print(f"CRITICAL: Failed to generate {next_calc_type}")
                        elif next_base_type == "TRANSPORT":
                            print(f"Generating {next_calc_type} from planned sequence...")
                            transport_calc_id = self._write("property", completed_calc_id, next_calc_type)
                            if transport_calc_id:
                                new_calc_ids.append(transport_calc_id)
                            else:
                                failed_generations.add(next_calc_type)
                                if self._is_calculation_optional(next_calc_type):
                                    print(f"Failed to generate optional {next_calc_type}, continuing...")
                                else:
                                    print(f"CRITICAL: Failed to generate {next_calc_type}")
                        elif next_base_type in ("CHARGE", "POTENTIAL", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC",
                                                "SPOLBP"):
                            print(f"Generating {next_calc_type} from planned sequence...")
                            charge_potential_calc_id = self._write("property", completed_calc_id, next_calc_type)
                            if charge_potential_calc_id:
                                new_calc_ids.append(charge_potential_calc_id)
                            else:
                                failed_generations.add(next_calc_type)
                                if self._is_calculation_optional(next_calc_type):
                                    print(f"Failed to generate optional {next_calc_type}, continuing...")
                                else:
                                    print(f"CRITICAL: Failed to generate {next_calc_type}")
                        elif next_base_type == "OPT":
                            # Check if we have a previous OPT to use
                            all_calcs = self.db.get_calculations_by_status(material_id=material_id)
                            completed_by_type = self._completed_by_type(material_id, all_calcs)
                            
                            # Find any completed OPT
                            opt_source = self._find_highest_numbered_calc_of_type(completed_by_type, 'OPT')
                            
                            if opt_source:
                                # Use existing OPT as source
                                print(f"Generating {next_calc_type} from previous OPT...")
                                opt_calc_id = self._write("numbered", opt_source, next_calc_type)
                            else:
                                # No OPT has completed: optimize the geometry of
                                # the SP that just completed, in this workflow.
                                print(f"No previous OPT found. Generating {next_calc_type} from SP...")
                                opt_calc_id = self._write("numbered", completed_calc_id, next_calc_type)
                            
                            if opt_calc_id:
                                new_calc_ids.append(opt_calc_id)
                            else:
                                # Generation failed
                                failed_generations.add(next_calc_type)
                                if self._is_calculation_optional(next_calc_type):
                                    print(f"Failed to generate optional {next_calc_type}, continuing...")
                                else:
                                    print(f"CRITICAL: Failed to generate {next_calc_type}")
                        elif next_base_type == "SP":
                            # Generate another SP from current SP
                            print(f"Generating {next_calc_type} from SP...")
                            sp_calc_id = self._write("numbered", completed_calc_id, next_calc_type)
                            if sp_calc_id:
                                new_calc_ids.append(sp_calc_id)
                        elif next_base_type == "FREQ":
                            # FREQ needs optimized geometry from the highest numbered OPT calculation
                            all_calcs = self.db.get_calculations_by_status(material_id=material_id)
                            
                            # Build completed_by_type dict for finding highest OPT
                            completed_by_type = self._completed_by_type(material_id, all_calcs)
                            
                            # Find the highest numbered OPT
                            opt_calc_id = self._find_highest_numbered_calc_of_type(completed_by_type, 'OPT')
                            
                            if opt_calc_id:
                                print(f"Generating {next_calc_type} from OPT...")
                                freq_calc_id = self._write("freq_from_opt", opt_calc_id, next_calc_type)
                                if freq_calc_id:
                                    new_calc_ids.append(freq_calc_id)
                                else:
                                    print(f"Failed to generate {next_calc_type}")
                                    failed_generations.add(next_calc_type)
                            else:
                                print(f"No completed OPT found for {next_calc_type} generation")
                                failed_generations.add(next_calc_type)
                                if self._is_calculation_optional(next_calc_type):
                                    print(f"Failed to generate optional {next_calc_type}, continuing...")
                                else:
                                    print(f"CRITICAL: Failed to generate {next_calc_type}")
                    except Exception as e:
                        print(f"Exception generating {next_calc_type}: {e}")
                        failed_generations.add(next_calc_type)
                        
                        # Check if this is a critical calculation
                        if self._is_calculation_optional(next_calc_type):
                            print(f"Optional calculation {next_calc_type} failed, continuing...")
                        else:
                            print(f"CRITICAL: Required calculation {next_calc_type} failed!")
                            print(f"This may block dependent calculations.")
                        continue
            else:
                # Default behavior: generate both DOSS and BAND
                # (idempotency-guarded — see the OPT default branch: unguarded
                # re-fires produced 4x duplicate band/doss jobs in manual mode)
                print("No planned sequence found. Using default: generating both DOSS and BAND...")
                if self._calculation_already_exists(material_id, 'DOSS'):
                    print(f"DOSS already exists for {material_id}, skipping default generation")
                else:
                    doss_calc_id = self._write("doss_from_sp", completed_calc_id)
                    if doss_calc_id:
                        new_calc_ids.append(doss_calc_id)

                if self._calculation_already_exists(material_id, 'BAND'):
                    print(f"BAND already exists for {material_id}, skipping default generation")
                else:
                    band_calc_id = self._write("band_from_sp", completed_calc_id)
                    if band_calc_id:
                        new_calc_ids.append(band_calc_id)
                
        elif base_type == "FREQ" or base_type in self._d3_types() \
                or base_type in MODULE_STEP_TYPES:
            # These calculations are often terminal, but sometimes workflow continues.
            # None of them changes the geometry, so a later OPT is built from
            # the highest completed OPT (or SP), never from the step itself.
            if planned_sequence:
                current_index = self._find_calc_position_in_sequence(calc_type, completed_calc, planned_sequence)
                # Use the new function that skips already-existing calculations
                next_steps = self._get_next_unstarted_steps(current_index, planned_sequence, material_id)
                
                # Only generate next steps if we have them in the plan
                if next_steps:
                    for next_calc_type in next_steps:
                        next_base_type, next_num = self._parse_calc_type(next_calc_type)
                        
                        if next_base_type == "OPT":
                            # OPT after FREQ/BAND/DOSS needs geometry from highest completed OPT
                            all_calcs = self.db.get_calculations_by_status(material_id=material_id)
                            completed_by_type = self._completed_by_type(material_id, all_calcs)
                            
                            # Find highest completed OPT; with none yet (an SP-first
                            # plan), the SP carries the starting geometry.
                            opt_source = (self._find_highest_numbered_calc_of_type(completed_by_type, 'OPT')
                                          or self._find_highest_numbered_calc_of_type(completed_by_type, 'SP'))
                            if opt_source:
                                opt_calc_id = self._write("numbered", opt_source, next_calc_type)
                                if opt_calc_id:
                                    new_calc_ids.append(opt_calc_id)
                            else:
                                print(f"No completed OPT or SP found to use as source for {next_calc_type}")
                        elif next_base_type == "FREQ":
                            # Another FREQ calculation - also needs OPT geometry
                            all_calcs = self.db.get_calculations_by_status(material_id=material_id)
                            completed_by_type = self._completed_by_type(material_id, all_calcs)
                            
                            opt_source = self._find_highest_numbered_calc_of_type(completed_by_type, 'OPT')
                            if opt_source:
                                freq_calc_id = self._write("freq_from_opt", opt_source, next_calc_type)
                                if freq_calc_id:
                                    new_calc_ids.append(freq_calc_id)
                        # Add other calculation types as needed
        
        # Dependency-driven sweep: after the sequence-order handling above,
        # trigger ANY later planned step whose REAL dependency is now satisfied
        # (e.g. FREQ needs only OPT — without this it sat dammed behind
        # BAND/DOSS, and a single failed DOSS meant FREQ/TRANSPORT/... never
        # ran at all). _calculation_already_exists() makes this idempotent
        # (steps just created above are skipped), and skip_geometry_steps=True
        # keeps OPT2/OPT3 chains strictly sequence-ordered so geometry
        # provenance can't race.
        if planned_sequence:
            try:
                for pending_id in self._check_and_trigger_pending_calculations(
                        material_id, planned_sequence, skip_geometry_steps=True, workflow_id=workflow_id):
                    if pending_id not in new_calc_ids:
                        new_calc_ids.append(pending_id)
            except Exception as e:
                print(f"Warning: dependency-driven trigger sweep failed: {e}")

        # Update workflow state if we have a workflow_id
        if workflow_id:
            try:
                self.db.update_workflow_state(workflow_id, completed_step=calc_type)
            except Exception as e:
                print(f"Failed to update workflow state: {e}")
        
        if new_calc_ids:
            print(f"Generated {len(new_calc_ids)} new calculations: {new_calc_ids}")
        else:
            print(f"No follow-up calculations generated for {calc_type}")
            
        return new_calc_ids
        
    def _find_calc_position_in_sequence(self, calc_type: str, completed_calc: Dict, planned_sequence: List[str]) -> int:
        """
        Find the position of the current calculation in the planned sequence.
        
        Handles numbered calculation types (OPT2, OPT3, SP2, BAND2, etc.)
        """
        # Extract base type and number from calc_type (e.g., OPT2 -> OPT, 2)
        base_type, type_num = self._parse_calc_type(calc_type)
        
        # Count how many calculations of this base type have been completed for this material
        material_id = completed_calc['material_id']
        all_calcs = self.db.get_calculations_by_status(material_id=material_id)
        
        # Count completed calculations of this base type (the rows that may stand for their step)
        completed_count = 0
        for calc in self._fitting_rows(material_id, rows=all_calcs):
            calc_base, _ = self._parse_calc_type(self._step_type_of(calc))
            if calc_base == base_type and calc['status'] == 'completed':
                completed_count += 1
        
        # Find all positions of this base type in the sequence
        type_positions = []
        for i, seq_type in enumerate(planned_sequence):
            seq_base, _ = self._parse_calc_type(seq_type)
            if seq_base == base_type:
                type_positions.append(i)
        
        
        # Return the position corresponding to the just-completed calculation
        # completed_count = 1 means we just finished the first OPT, so we're at position 0
        if completed_count > 0 and completed_count <= len(type_positions):
            position = type_positions[completed_count - 1]
            return position
        elif type_positions:
            # We've done more than planned, return last position of this type
            position = type_positions[-1]
            return position
        else:
            # Not found in sequence, return end
            position = len(planned_sequence) - 1
            return position
                
    def _get_next_steps_from_sequence(self, current_index: int, planned_sequence: List[str], 
                                     completed_calc_type: str) -> List[str]:
        """
        Get the next calculation steps from the planned sequence.
        
        Returns the immediate next step(s) in the sequence. For parallel calculations
        (e.g., BAND and DOSS which both read from the same SP wavefunction), returns
        both if they're adjacent in the sequence.
        
        Args:
            current_index: Current position in the sequence
            planned_sequence: The full planned calculation sequence
            completed_calc_type: The type of calculation that just completed
            
        Returns:
            List of calculation types that should be started next
        """
        if not planned_sequence or current_index >= len(planned_sequence) - 1:
            return []
        
        # Get the immediate next step
        next_index = current_index + 1
        next_steps = []
        
        if next_index < len(planned_sequence):
            next_calc = planned_sequence[next_index]
            next_steps.append(next_calc)
            
            # Only handle truly parallel cases where calculations can share the same input
            next_base, _ = self._parse_calc_type(next_calc)
            
            # BAND and DOSS can run in parallel as they both just read the wavefunction
            # TRANSPORT and CHARGE+POTENTIAL should run sequentially after BAND/DOSS
            if next_base in ["BAND", "DOSS"]:
                # Check if the other property calculation is also in the sequence
                other_base = "DOSS" if next_base == "BAND" else "BAND"
                # Look for the other property calculation nearby in the sequence
                for i in range(max(0, next_index - 1), min(len(planned_sequence), next_index + 2)):
                    if i != next_index:
                        # Parse the calculation type at this position
                        check_base, check_num = self._parse_calc_type(planned_sequence[i])
                        # If it's the complementary calculation type (BAND/DOSS only)
                        if check_base == other_base:
                            # Check if it hasn't been started yet
                            if planned_sequence[i] not in next_steps:
                                next_steps.append(planned_sequence[i])
                            break
            # Note: TRANSPORT and CHARGE+POTENTIAL are not included in parallel execution
            # They will run sequentially as defined in the workflow sequence
        
        return next_steps
    
    def _get_next_unstarted_steps(self, current_index: int, planned_sequence: List[str], 
                                  material_id: str) -> List[str]:
        """
        Get the next unstarted calculation steps from the planned sequence.
        
        This function looks ahead in the sequence to find calculations that haven't
        been started yet, skipping over any that already exist.
        
        Args:
            current_index: Current position in the sequence
            planned_sequence: The full planned calculation sequence
            material_id: Material ID to check for existing calculations
            
        Returns:
            List of calculation types that should be started next
        """
        if not planned_sequence or current_index >= len(planned_sequence) - 1:
            return []
        
        next_steps = []
        
        # Look ahead in the sequence for unstarted calculations
        for i in range(current_index + 1, len(planned_sequence)):
            calc_type = planned_sequence[i]
            
            # Check if this calculation already exists
            if self._calculation_already_exists(material_id, calc_type):
                continue
                
            # Add this unstarted calculation
            next_steps.append(calc_type)
            
            # Check if we should also include parallel calculations
            base_type, _ = self._parse_calc_type(calc_type)
            
            # For BAND/DOSS, check if the complementary calculation should also be included
            if base_type in ["BAND", "DOSS"] and i + 1 < len(planned_sequence):
                next_calc = planned_sequence[i + 1]
                next_base, _ = self._parse_calc_type(next_calc)
                
                # If the next calculation is the complementary property calculation
                if (base_type == "BAND" and next_base == "DOSS") or \
                   (base_type == "DOSS" and next_base == "BAND"):
                    if not self._calculation_already_exists(material_id, next_calc):
                        next_steps.append(next_calc)
                    # Skip the next iteration since we've already processed it
                    i += 1
            
            # For most cases, only return the immediate next unstarted step(s)
            # Exception: BAND/DOSS parallel execution handled above
            if next_steps:
                break
        
        return next_steps
        
    def _validate_property_templates(self, calc_type: str) -> bool:
        """
        Validate that required scripts exist for property calculations.
        
        Args:
            calc_type: Calculation type (BAND, DOSS, etc.)
            
        Returns:
            True if templates/scripts exist, False otherwise
        """
        base_type, _ = self._parse_calc_type(calc_type)
        
        if base_type in self._d3_types():
            # Check for CRYSTALOptToD3.py script
            if 'crystal_to_d3' not in self.script_paths:
                print(f"CRYSTALOptToD3.py script not found")
                return False
                
            script_path = self.script_paths['crystal_to_d3']
            if not script_path.exists():
                print(f"CRYSTALOptToD3.py script not found at: {script_path}")
                return False
            return True
            
        # Other calculation types don't need special templates
        return True
    
    def _parse_calc_type(self, calc_type: str) -> Tuple[str, int]:
        """
        Parse calculation type to extract base type and number.
        
        Examples:
            OPT -> (OPT, 1)
            OPT2 -> (OPT, 2)
            OPT_1 -> (OPT, 1)
            OPT_2 -> (OPT, 2)
            SP -> (SP, 1)
            SP2 -> (SP, 2)
            SP_2 -> (SP, 2)
            BAND3 -> (BAND, 3)
            BAND_3 -> (BAND, 3)
            CHARGE+POTENTIAL -> (CHARGE+POTENTIAL, 1)
            CHARGE+POTENTIAL_2 -> (CHARGE+POTENTIAL, 2)
        """
        import re
        # Handle both formats: TYPE_N and TYPEN
        match = re.match(r'^([A-Z]+(?:\+[A-Z]+)?)(?:_|)(\d*)$', calc_type)
        if match:
            base_type = match.group(1)
            num_str = match.group(2)
            num = int(num_str) if num_str else 1
            return base_type, num
        else:
            # Fallback for unexpected formats
            return calc_type, 1
    
    def _find_dependency_in_sequence(self, calc_type: str, planned_sequence: List[str]) -> Optional[str]:
        """
        Find what calculation type this step depends on based on the planned sequence.
        
        This understands the actual computational dependencies, not just sequence order.
        For example, BAND and DOSS both depend on SP/OPT (for wavefunction), not on each other.
        
        Args:
            calc_type: The calculation type we're checking dependencies for
            planned_sequence: The full planned calculation sequence
            
        Returns:
            The calculation type this depends on, or None if not found
        """
        if not planned_sequence or calc_type not in planned_sequence:
            return None
            
        # Find the position of this calc type in the sequence
        try:
            calc_index = planned_sequence.index(calc_type)
        except ValueError:
            return None
            
        # If it's the first step, it has no dependencies
        if calc_index == 0:
            return None
            
        base_type, type_num = self._parse_calc_type(calc_type)
        
        # Define actual computational dependencies
        if base_type == "SP":
            # SP depends on the previous OPT (or previous numbered OPT)
            # Look backwards for the most recent OPT
            for i in range(calc_index - 1, -1, -1):
                prev_base, _ = self._parse_calc_type(planned_sequence[i])
                if prev_base == "OPT":
                    return planned_sequence[i]
            return None
            
        elif base_type in self._d3_types():
            # All D3 property calculations depend on SP or OPT (they consume the
            # fort.9 wavefunction) — NOT on whatever step happens to precede
            # them in the sequence. The old previous-step fallback made
            # CHARGE+POTENTIAL "depend on" FREQ, serializing property runs
            # behind unrelated steps.
            for i in range(calc_index - 1, -1, -1):
                prev_base, _ = self._parse_calc_type(planned_sequence[i])
                if prev_base in ["SP", "OPT"]:
                    return planned_sequence[i]
            return None
            
        elif base_type in MODULE_STEP_TYPES:
            # ELASTIC, EOS, QHA, CPHF run at an equilibrium geometry with its
            # method: the most recent OPT, as FREQ (the SP in a chain without one)
            for want in ("OPT", "SP"):
                for i in range(calc_index - 1, -1, -1):
                    if self._parse_calc_type(planned_sequence[i])[0] == want:
                        return planned_sequence[i]
            return None

        elif base_type == "TAU":
            # the strained single points are made from the SP deck before it
            for i in range(calc_index - 1, -1, -1):
                prev_base, _ = self._parse_calc_type(planned_sequence[i])
                if prev_base == "SP":
                    return planned_sequence[i]
            return None

        elif base_type == "FREQ":
            # FREQ depends on the previous OPT (needs optimized geometry)
            # Look backwards for the most recent OPT
            for i in range(calc_index - 1, -1, -1):
                prev_base, _ = self._parse_calc_type(planned_sequence[i])
                if prev_base == "OPT":
                    return planned_sequence[i]
            return None
            
        elif base_type == "OPT":
            # OPT can depend on:
            # - Previous OPT (for multi-stage optimization)
            # - Previous calculation that can provide geometry
            # - Nothing (it is the first step of the plan)
            
            # For OPT2, OPT3, etc., look for the previous OPT
            if type_num > 1:
                # Look for OPT with number = type_num - 1
                target_type = f"OPT{type_num - 1}" if type_num > 2 else "OPT"
                if target_type in planned_sequence:
                    return target_type
                    
            # For any OPT after FREQ/BAND/DOSS, it depends on the previous OPT
            # (since FREQ/BAND/DOSS don't produce new geometries)
            for i in range(calc_index - 1, -1, -1):
                prev_base, _ = self._parse_calc_type(planned_sequence[i])
                if prev_base == "OPT":
                    return planned_sequence[i]
                elif prev_base == "SP":
                    # SP can provide geometry too
                    return planned_sequence[i]
                elif prev_base in ["FREQ", "BAND", "DOSS"]:
                    # These don't provide geometry, keep looking
                    continue
                    
            # No dependency found - this OPT is the first step of the plan
            return None
            
        else:
            # For any other calculation type, use the previous step
            return planned_sequence[calc_index - 1]
    
    def _find_highest_numbered_calc_of_type(self, completed_by_type: Dict[str, List[Dict]], base_type: str) -> Optional[str]:
        """
        Find the highest numbered completed calculation of a given base type.
        
        Args:
            completed_by_type: Dictionary mapping calc_type to list of completed calculations
            base_type: Base calculation type (e.g., 'OPT', 'SP')
            
        Returns:
            Calculation ID of the highest numbered calc of this type, or None
        """
        highest_calc_id = None
        highest_num = 0
        
        # Check all completed calculations
        for calc_type, calcs in completed_by_type.items():
            calc_base, calc_num = self._parse_calc_type(calc_type)
            if calc_base == base_type and calc_num > highest_num:
                highest_num = calc_num
                if calcs:  # Make sure there are calculations
                    highest_calc_id = calcs[-1]['calc_id']  # Take the most recent
        
        return highest_calc_id
    
    def _is_calculation_optional(self, calc_type: str) -> bool:
        """
        Check if a calculation type is optional (can fail without blocking workflow).
        
        Args:
            calc_type: Calculation type (e.g., 'BAND', 'BAND2', 'DOSS', 'FREQ2')
            
        Returns:
            True if the calculation is optional
        """
        base_type, _ = self._parse_calc_type(calc_type)
        return base_type in OPTIONAL_CALC_TYPES
    
    def _calculation_already_exists(self, material_id: str, calc_type: str,
                                    frame_branch: Optional[int] = None) -> bool:
        """
        Check if a calculation of this type already exists for the material
        (in any state: submitted, running, completed, failed).
        
        Args:
            material_id: Material ID
            calc_type: Calculation type (e.g., 'BAND2', 'OPT3'): the plan step, which a row
                stands for by its workflow_calc_type (else its calc type) and its code
            frame_branch: only the rows of this sampled-frame branch
            
        Returns:
            True if calculation already exists
        """
        all_calcs = self._rows_for_step(material_id, calc_type, frame_branch=frame_branch)
        for calc in all_calcs:
            # Check if it's not in a terminal failed state that needs retry
            # ('pending' = created but not yet submitted, 'held' = waiting
            # for a queue slot — both still exist)
            if calc['status'] in ['pending', 'held', 'submitted', 'running', 'completed']:
                return True
            elif calc['status'] == 'failed':
                # Could check if it's eligible for retry, but for now just say it exists
                return True
        # a deck of the plan (input_steps) that continues its material's finished first step, staged by the launch
        # in this step's folder: it runs as it is, so no deck is made for the step
        staged = self._continued_input_step(material_id, calc_type)
        if staged is not None:
            print(f"{calc_type} of {material_id} runs {staged.name} as the launch staged it, skipping...")
            return True
        return False

    def _continued_input_step(self, material_id: str, calc_type: str) -> Optional[Path]:
        """The staged copy of the plan's deck for this step (``input_steps``, ``manual_progress.continued_deck``),
        when the launch staged it, else None."""
        workflow_id = getattr(self, '_step_wid', None) or os.environ.get('MACE_WORKFLOW_ID')
        plan = self._plan_quiet(workflow_id) if workflow_id else None
        if not isinstance(plan, dict) or not plan.get('input_steps'):
            return None
        from mace.workflow import manual_progress
        if manual_progress.input_step_deck(plan, material_id, calc_type) is None:
            return None
        staged = manual_progress.continued_deck(self.base_work_dir, workflow_id,
                                                list(plan.get('workflow_sequence') or []), material_id, calc_type)
        return staged if staged.is_file() else None

    def _input_step_settings(self, workflow_id: Optional[str], material_id: str,
                             calc_type: str) -> Optional[Path]:
        """The deck the plan gives as the settings source of ``material_id``'s step ``calc_type``
        (``input_steps``: an OPT deck and an SP deck of one material, round 252 B), when it exists, else None."""
        plan = self._plan_quiet(workflow_id) if workflow_id else None
        if not isinstance(plan, dict) or not plan.get('input_steps'):
            return None
        from mace.workflow.manual_progress import input_step_deck
        deck = input_step_deck(plan, material_id, calc_type)
        if deck is not None and not deck.is_file():
            print(f"  Warning: the plan gives {deck} as the settings of {material_id}'s {calc_type} step, but it "
                  f"is not there: the step takes its parent's settings")
            return None
        return deck
    
    def _check_dependencies_met(self, calc_type: str, material_id: str, 
                               planned_sequence: List[str], 
                               completed_calcs: Set[str],
                               failed_calcs: Set[str],
                               workflow_id: Optional[str] = None) -> Tuple[bool, Optional[str]]:
        """
        Check if dependencies for a calculation are met based on the workflow sequence.
        
        Args:
            calc_type: The calculation type to check
            material_id: Material ID
            planned_sequence: The planned workflow sequence
            completed_calcs: Set of completed calculation types
            failed_calcs: Set of failed calculation types in this execution
            
        Returns:
            (dependencies_met, blocking_calc_type)
        """
        # Find what this calculation depends on in the sequence
        dependency = self._find_dependency_in_sequence(calc_type, planned_sequence)

        # A TRANSPORT after a TAU step also waits for its relaxation time
        if self._parse_calc_type(calc_type)[0] == "TRANSPORT":
            tau_type = tau_step.tau_before(planned_sequence, calc_type)
            if tau_type:
                gate, _ = tau_step.transport_gate(self, material_id,
                                                  workflow_id or os.environ.get('MACE_WORKFLOW_ID'),
                                                  planned_sequence, calc_type)
                if gate in ("wait", "held"):
                    return False, tau_type
        
        if not dependency:
            # No dependency - this is the first step
            return True, None
            
        # Check if the dependency is completed
        # Need to check both exact match and base type match
        if dependency in completed_calcs:
            return True, None
            
        # Also check if base type matches (e.g., OPT_1 dependency satisfied by OPT)
        dep_base, dep_num = self._parse_calc_type(dependency)
        for completed in completed_calcs:
            comp_base, comp_num = self._parse_calc_type(completed)
            if comp_base == dep_base:
                # For numbered dependencies, check if we have the right one
                if dep_num == 1 or comp_num == dep_num:
                    return True, None
            
        # Check if the dependency failed in this execution
        if dependency in failed_calcs:
            # Check if the failed dependency was optional
            if self._is_calculation_optional(dependency):
                # Optional dependency failed - we might still continue
                # For BAND/DOSS, we need SP; for others, check sequence
                base_type, _ = self._parse_calc_type(calc_type)
                dep_base, _ = self._parse_calc_type(dependency)
                
                # Special case: D3 calculations really need wavefunction
                if base_type in self._d3_types() and dep_base == 'SP':
                    return False, dependency
                    
                # For other cases, try to find alternative source
                # This will be handled by the existing logic in execute_workflow_step
                return True, None
            else:
                # Critical dependency failed
                return False, dependency
                
        # Dependency not completed yet
        return False, dependency
        
    def generate_opt2_from_opt(self, opt_calc_id: str) -> Optional[str]:
        """
        Generate OPT2 calculation from completed OPT using CRYSTALOptToD12.py.
        
        Args:
            opt_calc_id: ID of completed OPT calculation
            
        Returns:
            New OPT2 calculation ID if successful, None otherwise
        """
        return self.generate_numbered_calculation(opt_calc_id, "OPT2")
    
    def generate_numbered_calculation(self, source_calc_id: str, target_calc_type: str) -> Optional[str]:
        """
        Generate a numbered calculation (OPT2, OPT3, SP2, etc.) from a source calculation.
        
        Args:
            source_calc_id: ID of source calculation
            target_calc_type: Target calculation type (e.g., OPT2, SP2)
            
        Returns:
            New calculation ID if successful, None otherwise
        """
        print(f"Generating {target_calc_type} calculation from {source_calc_id}")
        
        # Get source calculation details
        source_calc = self.db.get_calculation(source_calc_id)
        if not source_calc or source_calc['status'] != 'completed':
            print(f"Source calculation {source_calc_id} not completed")
            return None
            
        material_id = source_calc['material_id']
        
        # Get output file path - try both direct column and settings
        output_file_path = source_calc.get('output_file')
        if not output_file_path:
            # Try to get from settings
            try:
                settings = json.loads(source_calc.get('settings_json') or '{}')
                output_file_path = settings.get('output_file')
            except:
                pass
                
        if not output_file_path:
            # Try to infer from input file
            input_file_path = source_calc.get('input_file')
            if input_file_path:
                input_path = Path(input_file_path)
                output_file_path = str(input_path.with_suffix('.out'))
                
        if not output_file_path:
            print(f"Could not determine output file path for {source_calc_id}")
            return None
            
        source_output_file = Path(output_file_path)
        source_input_file = Path(source_calc.get('input_file', ''))
        
        if not source_output_file.exists():
            print(f"Source output file not found: {source_output_file}")
            return None
            
        # Parse target calculation type
        target_base_type, target_num = self._parse_calc_type(target_calc_type)
        # the parent deck a GUESSP restart compares the carried ATOMSPIN with (F456-200: the work folder's copy)
        spins_parent = source_input_file
        
        # Extract workflow_id from parent calculation early so we can use it
        workflow_id = None
        workflow_step = None
        if source_calc.get('settings_json'):
            try:
                parent_settings = json.loads(source_calc['settings_json'])
                workflow_id = parent_settings.get('workflow_id')
                workflow_step = parent_settings.get('workflow_step')
            except json.JSONDecodeError:
                pass
        
        # The plan step's own expert_config_file comes first, as for the D3
        # steps (generate_d3_calculation); every d12 step, the first SP too.
        expert_config_file = self._plan_expert_config_file(
            workflow_id or os.environ.get('MACE_WORKFLOW_ID'), target_calc_type)

        # Check for expert config file for numbered calculations (OPT2/OPT3/SP2/FREQ)
        if expert_config_file is None and (target_base_type in ["OPT", "SP", "FREQ"]) \
                and (target_num > 1 or target_base_type == "FREQ"):
            # First check for material-specific config
            config_search_paths = [
                # Material-specific config in workflow_configs
                self.base_work_dir / "workflow_configs" / f"expert_{target_calc_type.lower()}_configs" / f"{material_id}_{target_calc_type.lower()}_expert_config.json",
                # Legacy location in workflow_temp (general config)
                self.base_work_dir / "workflow_temp" / f"expert_config_{target_calc_type.lower()}" / f"{target_calc_type.lower()}_expert_config.json"
            ]
            
            for config_path in config_search_paths:
                if config_path.exists():
                    expert_config_file = config_path
                    print(f"  Found expert config for {target_calc_type}: {expert_config_file}")
                    break
            
            # If no material-specific config, look for any config in the directories
            if not expert_config_file:
                for config_dir in [p.parent for p in config_search_paths if p.parent.exists()]:
                    config_files = list(config_dir.glob("*_expert_config.json"))
                    if config_files:
                        expert_config_file = config_files[0]
                        print(f"  Found expert config for {target_calc_type}: {expert_config_file}")
                        break
            
        # For OPT2/OPT3, we need to find the ORIGINAL input file (from CIF or initial OPT)
        # to preserve symmetry information
        original_input_file = None
        if target_base_type == "OPT" and target_num > 1:
            # Try to find the original OPT input file: this workflow's CRYSTAL OPT rows (another code's OPT, which
            # fits its own step, has no deck to read the symmetry from)
            from mace.core.run import DEFAULT_CODE, code_of
            all_calcs = self.db.get_calculations_by_status(material_id=material_id)
            for calc in self._fitting_rows(material_id, rows=all_calcs):
                if code_of(calc) != DEFAULT_CODE:
                    continue
                if calc['calc_type'] == 'OPT' and calc['status'] in ['completed', 'running', 'submitted']:
                    if not calc.get('input_file'):
                        continue                # a run recorded from its output alone: no deck to read
                    original_opt_input = Path(calc['input_file'])
                    if original_opt_input.exists() and original_opt_input != source_input_file:
                        original_input_file = original_opt_input
                        print(f"  Found original OPT input for symmetry: {original_input_file.name}")
                        break
        
        # A deck the plan gives for this step (input_steps: an OPT deck and an SP deck of one material) is the
        # step's settings source in place of the parent's deck: its functional, basis, k-points, tolerances, spin
        # and keywords, on the parent's final geometry (CRYSTALOptToD12 reads the geometry from the .out). The
        # plan step's own settings still apply over it.
        settings_deck = self._input_step_settings(workflow_id or os.environ.get('MACE_WORKFLOW_ID'),
                                                  material_id, target_calc_type)

        # Create isolated directory for CRYSTALOptToD12.py
        files_to_copy = [source_output_file, source_input_file]
        if original_input_file and original_input_file.exists():
            files_to_copy.append(original_input_file)
        # A planned 2c restart ("soc_guess") reads the parent's density matrix:
        # CRYSTALOptToD12 looks for <parent stem>.f9 next to the .out, and
        # refuses the deck without it.
        if self._get_plan_step_config(workflow_id, target_calc_type).get('soc_guess'):
            from mace.workflow import guessp_chain
            parent_f9 = guessp_chain.predecessor_f9(source_calc)
            if parent_f9 is not None and parent_f9.stem == source_output_file.stem:
                files_to_copy.append(parent_f9)
        
        work_dir = self.create_isolated_calculation_directory(
            material_id, f"{target_calc_type}_generation", files_to_copy
        )
        
        try:
            # Run CRYSTALOptToD12.py in isolated directory
            crystal_to_d12_script = self.script_paths['crystal_to_d12']
            
            # Find the specific out and d12 files in the work directory
            out_files = list(work_dir.glob("*.out"))
            d12_files = list(work_dir.glob("*.d12"))
            
            if not out_files:
                print(f"No .out file found in {work_dir}")
                return None
                
            out_file = out_files[0]
            # The parent's own deck, not the first OPT's copied beside it for
            # an OPT3 (in directory order either came first): the new deck
            # inherits the step before's settings, its k-point mesh too.
            own_d12 = work_dir / source_input_file.name
            d12_file = own_d12 if own_d12 in d12_files else (d12_files[0] if d12_files else None)
            if settings_deck is not None:
                # kept apart from the parent's files (the generated deck is found by its name in work_dir)
                (work_dir / "settings").mkdir(exist_ok=True)
                d12_file = work_dir / "settings" / settings_deck.name
                shutil.copy2(settings_deck, d12_file)
                spins_parent = d12_file
                print(f"  Settings of {target_calc_type}: {settings_deck.name} (the plan's deck for this step)")
            elif d12_file == own_d12:
                self._give_back_guessp_atomspin(source_calc, own_d12)
                spins_parent = own_d12

            # Use single file mode with automatic input responses
            args = [
                "--out-file", str(out_file),
                "--output-dir", str(work_dir)
            ]
            
            if d12_file:
                args.extend(["--d12-file", str(d12_file)])
            
            # No functional is re-derived from the parent here. CRYSTALOptToD12
            # already reads the functional, dispersion, UHF and 3c method from
            # the parent .d12, and a config "functional" key overrides that.
            # The old substring match on the extracted exchange turned PBE0,
            # PBESOL, PBESOL0, LC-wPBE and PBEH3C into PBE and every UHF parent
            # into RHF. Only the plan may change the method (see below).

            # If we have an expert config file for OPT2/OPT3, use it
            if expert_config_file and expert_config_file.exists():
                args.extend(["--config-file", str(expert_config_file)])
                print(f"  Using expert config file for {target_calc_type}")
                print(f"  Config file path: {expert_config_file}")
                # Read and display config contents for debugging
                try:
                    with open(expert_config_file, 'r') as f:
                        config_content = json.load(f)
                        print(f"  Config functional: {config_content.get('functional', 'N/A')}")
                        print(f"  Config dispersion: {config_content.get('dispersion', 'N/A')}")
                except Exception as e:
                    print(f"  Error reading config file: {e}")
                
                # With expert config file, we need different responses based on calc type
                if target_base_type == "FREQ":
                    # For FREQ with config file:
                    # 1. Apply config? → y (yes)
                    # Additional newlines for any prompts CRYSTALOptToD12 might have
                    input_responses = "y\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
                else:
                    # For other types with config file:
                    # 1. Apply config? → y (yes)
                    input_responses = "y\n"
            elif not expert_config_file:
                # Check if workflow configuration has settings for this calculation type
                workflow_config = self.get_workflow_step_config(workflow_id, target_calc_type)
                if workflow_config:
                    fn_msgs, fn_errs = normalize_step_functionals(workflow_config)
                    for msg in fn_msgs:
                        print(f"  Warning: plan step {target_calc_type}: {msg}")
                    if fn_errs:
                        for err in fn_errs:
                            print(f"  Error: plan step {target_calc_type}: {err}")
                        print(f"  No {target_calc_type} deck written for {material_id}")
                        return None
                # Plan method_modifications / optimization_settings. No functional
                # is passed in: without a plan override the parent's own method
                # must survive.
                plan_overrides = self._build_numbered_calc_config(
                    workflow_id, target_calc_type, target_base_type, None)
                if workflow_config:
                    # Create temporary expert config based on calculation type
                    temp_config = {
                        "calculation_type": target_base_type,
                        "inherit_settings": workflow_config.get('inherit_settings', workflow_config.get('inherit_base_settings', True))
                    }
                    
                    # Add optimization-specific settings
                    if target_base_type == "OPT" and 'optimization_type' in workflow_config:
                        temp_config["optimization_type"] = workflow_config.get('optimization_type', 'FULLOPTG')
                        temp_config["optimization_settings"] = workflow_config.get('optimization_settings', {})
                    
                    # Add frequency-specific settings
                    # Check both possible keys for frequency settings
                    if target_base_type == "FREQ":
                        freq_settings = workflow_config.get('frequency_settings') or workflow_config.get('freq_settings')
                        if freq_settings:
                            # Check if it's the new comprehensive format or old format
                            if isinstance(freq_settings, dict):
                                # New comprehensive format - pass through directly
                                temp_config['freq_settings'] = freq_settings
                                # Also add as frequency_settings for compatibility
                                temp_config['frequency_settings'] = freq_settings
                            else:
                                # Old format compatibility
                                if 'mode' in freq_settings:
                                    temp_config['freq_mode'] = freq_settings['mode']
                                if 'intensities' in freq_settings:
                                    temp_config['ir_intensities'] = freq_settings['intensities']
                                if 'raman' in freq_settings:
                                    temp_config['raman_intensities'] = freq_settings['raman']
                    
                    # a chain's FREQ or QHA deck keeps its rod group only when the step asks (freq_rod_group)
                    if target_base_type in ("FREQ", "QHA") and workflow_config.get('freq_rod_group') is not None:
                        temp_config['freq_rod_group'] = workflow_config['freq_rod_group']

                    # Add method settings if present
                    if 'method_settings' in workflow_config:
                        method_settings = workflow_config['method_settings']
                        if 'custom_functional' in method_settings:
                            temp_config['functional'] = method_settings['custom_functional']
                        elif 'new_functional' in method_settings:
                            temp_config['functional'] = method_settings['new_functional']
                            if method_settings.get('use_dispersion'):
                                temp_config['dispersion'] = True
                    # SP plans name their custom functional under
                    # method_modifications. Hand it to CRYSTALOptToD12 as a
                    # method modification so a 3c choice also gets its basis.
                    # (new_functional arrives through plan_overrides below.)
                    mm = workflow_config.get('method_modifications') or {}
                    if mm.get('custom_functional') and not mm.get('new_functional'):
                        temp_config['method_modifications'] = {
                            'functional': mm['custom_functional'],
                            **{k: mm[k] for k in ('keep_spin', 'keep_grid') if k in mm},
                        }

                    # Add basis settings if present
                    basis_settings = (workflow_config.get('basis_settings')
                                      or workflow_config.get('basis_modifications') or {})
                    if 'new_basis' in basis_settings:
                        temp_config['basis_set'] = basis_settings['new_basis']
                        # A step may switch between an internal set (BASISSET)
                        # and an external library (explicit basis input) in
                        # either direction, whatever its parent had.
                        if str(basis_settings.get('basis_set_type') or 'INTERNAL').upper() == 'EXTERNAL':
                            temp_config['basis_set_type'] = 'EXTERNAL'
                            temp_config['basis_set_path'] = basis_settings['new_basis']
                        else:
                            temp_config['basis_set_type'] = 'INTERNAL'
                        temp_config['use_original_external_basis'] = False

                    # Plan tolerances, in the form CRYSTALOptToD12 reads.
                    # (FREQ steps carry theirs inside frequency_settings.)
                    custom_tol = dict(workflow_config.get('custom_tolerances') or {})
                    custom_tol.update((workflow_config.get('tolerance_modifications') or {})
                                      .get('custom_tolerances') or {})
                    if custom_tol:
                        temp_config['tolerance_modifications'] = {'custom_tolerances': custom_tol}
                    # Plan SCF records (MAXCYCLE, FMIXING, mixing method,
                    # LEVSHIFT, SMEAR, SPINLOCK, TOLDEE) and DFT grid over the
                    # parent's; CRYSTALOptToD12 reads scf_modifications itself.
                    scf_mods = workflow_config.get('scf_modifications')
                    if isinstance(scf_mods, dict) and scf_mods:
                        temp_config['scf_modifications'] = dict(scf_mods)
                    new_grid = (workflow_config.get('grid_modifications') or {}).get('new_grid')
                    if new_grid:
                        temp_config['dft_grid'] = new_grid
                    # The step's own k-point mesh over the parent's (SHRINK, or
                    # "auto"); CRYSTALOptToD12 reads kpoint_modifications itself.
                    k_mods = workflow_config.get('kpoint_modifications')
                    if isinstance(k_mods, dict) and k_mods:
                        temp_config['kpoint_modifications'] = dict(k_mods)
                    # The plan's method_modifications / optimization_settings
                    # override on top of the translated step settings, so a
                    # plan that changes the functional keeps its FREQ settings.
                    if plan_overrides:
                        temp_config.update(plan_overrides)
                elif plan_overrides:
                    temp_config = plan_overrides
                else:
                    # No plan step: still name the target type. Without a
                    # config, "Use these exact settings? y" keeps the parent's
                    # OPT type and the SP/FREQ step finds no deck.
                    temp_config = {"calculation_type": target_base_type}
                if target_base_type in MODULE_STEP_TYPES:
                    temp_config.update(self._module_step_config(workflow_id, target_calc_type, target_base_type))
                # a chosen ordering whose run ended in another state starts from the state it reached (MAG-SPEC §12.4)
                if isinstance((self._plan_quiet(workflow_id) or {}).get('magnetic'), dict):
                    from mace.magnetic.choice import start_for
                    if start_for(source_calc) is not None:
                        temp_config['atomspin'] = start_for(source_calc)
                # Write to temporary file in work directory
                temp_config_file = work_dir / f"{target_calc_type}_temp_config.json"
                with open(temp_config_file, 'w') as f:
                    json.dump(temp_config, f, indent=2)
                args.extend(["--config-file", str(temp_config_file)])
                print(f"  Created temporary config file for {target_calc_type}")
                print(f"  Config contents:")
                for key, value in temp_config.items():
                    if key == 'optimization_settings':
                        print(f"    {key}:")
                        for k, v in value.items():
                            print(f"      {k}: {v}")
                    elif key in ['freq_settings', 'frequency_settings'] and isinstance(value, dict):
                        print(f"    {key}:")
                        for k, v in value.items():
                            print(f"      {k}: {v}")
                    else:
                        print(f"    {key}: {value}")
                # With config file, we need different responses based on calc type
                if target_base_type == "FREQ":
                    # For FREQ with config file:
                    # 1. Apply config? → y (yes)
                    # Additional newlines for any prompts CRYSTALOptToD12 might have
                    input_responses = "y\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
                else:
                    # For other types with config file:
                    # 1. Apply config? → y (yes)
                    input_responses = "y\n"
            else:
                # Prepare input responses for non-interactive execution based on target type
                # 1. Keep settings? → y (yes, keep original settings)
                if target_base_type == "OPT":
                    # 2. Calc type → 2 (OPT)
                    # 3. Symmetry choice → 1 (Write only unique atoms)
                    input_responses = "y\n2\n1\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
                elif target_base_type == "SP":
                    # 2. Calc type → 1 (SP)
                    # 3. Symmetry choice → 1 (Write only unique atoms)
                    input_responses = "y\n1\n1\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
                elif target_base_type == "FREQ":
                    # 2. Calc type → 3 (FREQ)
                    input_responses = "y\n3\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
                else:
                    # Default to SP for unknown types
                    input_responses = "y\n1\n1\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
            
            success, stdout, stderr = self.run_script_in_isolated_directory(
                crystal_to_d12_script, work_dir, args, input_data=input_responses
            )
            
            if not success:
                print(f"CRYSTALOptToD12.py failed: {stderr}")
                return None
            
            from mace.codes.crystal.d12.d12_calc_freq import BAND_TEMPLATE_WARNING
            for line in stdout.splitlines():
                if line.startswith(BAND_TEMPLATE_WARNING):
                    print(f"  {line}")

            # Debug: show some output to verify config was applied
            if expert_config_file and expert_config_file.exists():
                print(f"  CRYSTALOptToD12.py output (last 10 lines):")
                output_lines = stdout.strip().split('\n')
                for line in output_lines[-10:]:
                    print(f"    {line}")
                
            # Get the original input file name to exclude it from results
            original_d12_name = source_input_file.name
            
            # Find generated .d12 file based on target type
            if target_base_type == "OPT":
                generated_files = list(work_dir.glob("*OPT*.d12"))
                if not generated_files:
                    generated_files = list(work_dir.glob("*_opt*.d12")) + list(work_dir.glob("*OPTGEOM*.d12"))
            elif target_base_type == "SP":
                generated_files = list(work_dir.glob("*SP*.d12"))
                if not generated_files:
                    generated_files = list(work_dir.glob("*_sp*.d12")) + list(work_dir.glob("*SCFDIR*.d12"))
            elif target_base_type == "FREQ":
                generated_files = list(work_dir.glob("*FREQ*.d12"))
                if not generated_files:
                    generated_files = list(work_dir.glob("*_freq*.d12"))
            else:
                # Generic pattern
                generated_files = list(work_dir.glob("*.d12"))
            
            # Filter out the original input file and look for files with optimized/B3LYP/modified in name
            filtered_files = []
            for f in generated_files:
                if f.name != original_d12_name:
                    # Prefer files with these indicators that they were modified
                    if any(x in f.name.lower() for x in ['b3lyp', 'optimized', 'modified', f'_{target_base_type.lower()}_']):
                        filtered_files.insert(0, f)  # Put at beginning
                    else:
                        filtered_files.append(f)
            
            if filtered_files:
                generated_files = filtered_files
            else:
                # If no filtered files, exclude just the original
                generated_files = [f for f in generated_files if f.name != original_d12_name]
                
            if not generated_files:
                print(f"No {target_base_type} input file generated by CRYSTALOptToD12.py")
                return None
                
            generated_input_file = generated_files[0]
            print(f"  Selected generated file: {generated_input_file.name}")
            
            # Get workflow output directory and create material-specific directory
            workflow_base = self.get_workflow_output_base(source_calc)
            
            # Get core material name
            core_name = self.extract_core_material_name(material_id)
            
            # Create directory naming based on target type and number (and a sampled-frame branch's _f<i>)
            if target_num > 1:
                suffix = f"_{target_base_type.lower()}{target_num}"
            else:
                suffix = f"_{target_base_type.lower()}"
            suffix += self._branch_tag()
            
            # Find the step number for this calculation type
            step_num = self._get_next_step_number(workflow_base, target_calc_type)
            
            dir_name = f"{core_name}{suffix}"
            # Use the full calculation type in the step directory name
            step_dir = workflow_base / f"step_{step_num:03d}_{target_calc_type}" / dir_name
            step_dir.mkdir(parents=True, exist_ok=True)
            
            # Move generated file to material's directory with proper naming
            clean_name = f"{core_name}{suffix}.d12"
            final_location = step_dir / clean_name
            shutil.move(generated_input_file, final_location)
            # A 2c restart deck (GUESSPSO/GUESSPNOSO) has its parent's matrix
            # staged next to it as <deck stem>.f20; it moves with the deck,
            # renamed to the job's name. Without it CRYSTAL stops on GUESSPSO
            # (measured), so the step fails rather than leave such a deck.
            if not self._restart("move_2c", source_calc_id, target_calc_type,
                                 generated_input_file, final_location):
                return None
            
            # Fix naming for numbered calculations if needed
            if target_num > 1:
                self._fix_numbered_naming(step_dir, core_name, target_base_type, target_num)
            
            # Create SLURM script for calculation
            job_name = f"{core_name}{suffix}"
            # Pass the full numbered type (e.g. OPT2) so the numbered SLURM
            # templates are selected instead of the step-1 base template
            slurm_script_path = self._create_slurm_script_for_calculation(
                step_dir, job_name, target_calc_type, step_num, workflow_base.name
            )
            
            # Create calculation record
            # workflow_id was already extracted at the beginning of the method
            
            # Use extracted workflow_id or fallback to workflow_base.name
            if not workflow_id:
                workflow_id = workflow_base.name
            
            # Build settings with workflow_id propagation
            settings = {
                'workflow_id': workflow_id,
                'step_number': step_num,
                'generated_from': source_calc_id,
                'generation_method': 'CRYSTALOptToD12.py',
                'parent_calc_id': source_calc_id
            }
            if settings_deck is not None:
                settings['settings_deck'] = str(settings_deck)
            
            if self._guessp_restart_enabled(workflow_id) and not deck_has_2c_guess(final_location):
                # the parent's ATOMSPIN opt2d12 carried does not work with GUESSP: out for the restart, back if unused
                from mace.codes.crystal.d12.CRYSTALOptToD12 import (ATOMSPIN_GUESSP_NOTE, atomspin_out_for_guessp,
                                                                     put_deck_back)
                # the parent deck as opt2d12 read it: the work folder's copy, with spins a GUESSP parent was given
                # back (F456-200)
                spins_before = atomspin_out_for_guessp(final_location, spins_parent)
                try:
                    restarted = self._restart("guessp", source_calc_id, target_calc_type,
                                              source_calc, source_input_file,
                                              final_location, slurm_script_path,
                                              job_name)
                except BaseException:
                    if spins_before is not None:        # the deck keeps its spins when the restart fails (FIX-P3r B7)
                        put_deck_back(final_location, spins_before)
                    raise
                if restarted:
                    settings['guessp_from'] = source_calc_id
                    if spins_before is not None:
                        print(f"  {ATOMSPIN_GUESSP_NOTE}")
                        # the record taken out, for this step's own follow-up (F456-200)
                        from mace.codes.crystal.d12.CRYSTALOptToD12 import parent_atomspin
                        settings['guessp_atomspin'] = parent_atomspin(spins_before)
                elif spins_before is not None:
                    put_deck_back(final_location, spins_before)

            # Add workflow_step if it exists
            if workflow_step is not None:
                settings['workflow_step'] = workflow_step + 1
            settings.update(self._branch_records(target_calc_type))
            # an ordering's starting spins that should be carried and are not: a stored refusal, no row, no job
            if self._pattern_not_carried(source_calc, source_input_file, final_location, workflow_id,
                                         target_calc_type, stdout):
                # nothing of the refused step is kept (as a deck without its 2c matrix is not kept): its deck, its
                # job script, and its folder when they were all it held
                for made in (final_location, slurm_script_path):
                    if made is not None:
                        Path(made).unlink(missing_ok=True)
                try:
                    step_dir.rmdir()
                except OSError:
                    pass
                return None

            
            # its parent record names the source row's output (the isolated copy's record is removed with it)
            from mace.codes import parent_run
            from mace.codes.next import store_deck_lineage
            parent_run.write_record(final_location, source_output_file, calc_id=source_calc_id)
            calc_id = self.db.create_calculation(
                material_id=material_id,
                calc_type=target_calc_type,
                input_file=str(final_location),
                work_dir=str(step_dir),
                settings=settings
            )
            if calc_id and hasattr(self.db, '_get_connection'):
                store_deck_lineage(self.db, calc_id, final_location)
            

            # Create workflow metadata file for callback tracking
            metadata = {
                'workflow_id': workflow_id,  # Use the extracted/propagated workflow_id
                'step_num': step_num,
                'calc_type': target_calc_type,
                'material_id': material_id,
                'calc_id': calc_id,
                'generated_from': source_calc_id
            }
            metadata_file = step_dir / '.workflow_metadata.json'
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            # Submit if auto-submission is enabled
            if hasattr(self, 'auto_submit') and self.auto_submit:
                job_id = self._submit_calculation_to_slurm(slurm_script_path, step_dir, calc_id)
                if job_id:
                    self.db.update_calculation_status(calc_id, 'submitted', slurm_job_id=job_id)
                    print(f"Submitted {target_calc_type} calculation as job {job_id}: {final_location}")
                elif self._was_held():
                    print(f"Generated {target_calc_type} calculation {calc_id}: held, submitted as queue "
                          f"slots free up")
                else:
                    print(f"Generated {target_calc_type} calculation {calc_id} but submission failed: {final_location}")
            else:
                print(f"Generated {target_calc_type} calculation {calc_id} (pending submission): {final_location}")
            
            return calc_id
            
        finally:
            # Clean up isolated directory
            shutil.rmtree(work_dir, ignore_errors=True)
            
    @staticmethod
    def _copy_d3_wavefunction(d3_file: Path, final_d3: Path, final_dir: Path, material_id: str,
                              target_calc_type: str) -> bool:
        """Copy the deck CRYSTALOptToD3.py wrote to ``final_d3`` (an ORBITALS deck's Molden root
        renamed with it) and its wavefunction beside it as ``<material>_<type>.f9``. True when the
        wavefunction was copied; False (a warning printed) when CRYSTALOptToD3.py left none."""
        shutil.copy2(d3_file, final_d3)
        if re.sub(r"_?\d+$", "", target_calc_type) == "ORBITALS":
            # the Molden root follows the deck's new name (the job script
            # copies back <deck>_orb*.molden)
            final_d3.write_text(set_orbitals_root(final_d3.read_text(), final_d3.stem))
        
        # Also copy the wavefunction file
        # CRYSTALOptToD3.py creates a wavefunction file with matching name
        wf_file = d3_file.with_suffix('.f9')
        if wf_file.exists():
            # the job's name (the deck's stem: <material>_<type>, with _f<i> in a sampled-frame branch)
            final_wf = final_dir / f"{final_d3.stem}.f9"
            shutil.copy2(wf_file, final_wf)
            return True
        print(f"Warning: Wavefunction file not found: {wf_file}")
        return False

    @staticmethod
    def _move_staged_2c_guess(generated_deck: Path, final_deck: Path) -> bool:
        """Move the .f20 CRYSTALOptToD12 staged beside a 2c restart deck to
        ``<final deck stem>.f20``. True when the deck asks for no 2c restart
        or the file was moved; False (deck removed, reason printed) when the
        deck asks for one and nothing was staged."""
        from mace.utils.calc_detection import missing_2c_matrix_note, staged_2c_guess
        staged = staged_2c_guess(final_deck)
        if staged is None:
            return True
        record, _ = staged
        source = Path(generated_deck).with_suffix('.f20')
        target = Path(final_deck).with_suffix('.f20')
        if not source.is_file() or source.stat().st_size == 0:
            print(f"  {record}: no {source.name} was staged with {Path(generated_deck).name}; "
                  f"{missing_2c_matrix_note(record)}, so "
                  f"{Path(final_deck).name} is not kept")
            Path(final_deck).unlink()
            return False
        shutil.move(str(source), str(target))
        print(f"  {record}: the parent's density matrix moved with the deck as {target.name}")
        return True

    @staticmethod
    def _give_back_guessp_atomspin(source_calc: Dict[str, Any], deck: Path) -> None:
        """A parent that restarted from its own parent's matrix (GUESSP) had its carried ATOMSPIN taken out
        (CRYSTAL23 manual p. 99) and its settings keep the record (``guessp_atomspin``): the work folder's copy of
        its deck gets the record back before its last END, so opt2d12 carries the spins on to this follow-up as it
        carries any parent's (F456-200: two steps down an antiferromagnet started ferromagnetic). A deck that has
        an ATOMSPIN record of its own is left as it is."""
        from mace.codes.crystal.d12.CRYSTALOptToD12 import parent_atomspin
        try:
            record = json.loads(source_calc.get('settings_json') or '{}').get('guessp_atomspin')
        except (json.JSONDecodeError, AttributeError):
            return
        if not record or not deck.is_file():
            return
        with open(deck, newline="") as fh:
            text = fh.read()
        if parent_atomspin(text) is not None:
            return
        lines = text.splitlines(keepends=True)
        keys = [line.split("#", 1)[0].strip().upper() for line in lines]
        last_end = max((i for i, key in enumerate(keys) if key == "END"), default=None)
        if last_end is None:
            return
        newline = "\r\n" if lines[last_end].endswith("\r\n") else "\n"
        with open(deck, "w", newline="") as fh:
            fh.write("".join(lines[:last_end] + [str(line) + newline for line in record] + lines[last_end:]))

    def _guessp_restart_enabled(self, workflow_id: Optional[str]) -> bool:
        """The plan's opt-in ``execution_settings.guessp_restart`` (default off)."""
        plan = self._load_workflow_plan(workflow_id) if workflow_id else None
        settings = (plan or {}).get('execution_settings') or {}
        return settings.get('guessp_restart') is True

    def _stage_guessp_restart(self, source_calc: Dict, source_input_file: Path,
                              deck_path: Path, script_path: Path, job_name: str) -> bool:
        """Start a chained SCF step from its predecessor's density matrix.

        Copies the predecessor's non-empty .f9 to ``<job>.f20`` next to the
        deck - the file submitcrystal23.sh stages as fort.20 - and adds GUESSP
        to the deck. Only when the two decks have the same symmetry, atom list,
        basis set and spin treatment (guessp_chain.refusal); otherwise nothing
        is changed and the reason is printed.
        """
        from mace.workflow import guessp_chain

        def skip(reason: str) -> bool:
            print(f"  GUESSP restart not used for {job_name}: {reason}")
            return False

        source_base, _ = self._parse_calc_type(source_calc.get('calc_type') or '')
        if source_base not in ('OPT', 'SP'):
            return skip(f"the previous step is {source_calc.get('calc_type')}, not an OPT or SP")
        f9 = guessp_chain.predecessor_f9(source_calc)
        if f9 is None:
            return skip("the previous step left no non-empty .f9")
        try:
            source_deck = Path(source_input_file).read_text()
            with open(deck_path, newline='') as f:
                deck = f.read()
            script = Path(script_path).read_text()
        except (OSError, UnicodeDecodeError) as e:
            return skip(f"could not read the decks or the job script ({e})")
        if not guessp_chain.script_stages_f20(script):
            return skip("its job script does not stage a .f20 (re-plan the workflow to update the scripts)")
        reason = guessp_chain.refusal(source_deck, deck)
        if reason:
            return skip(reason)
        staged = guessp_chain.stage(f9, deck_path.parent, job_name)
        with open(deck_path, 'w', newline='') as f:
            f.write(guessp_chain.add_guessp(deck))
        print(f"  GUESSP restart: {f9.name} staged as {staged.name}")
        return True

    def _get_next_step_number(self, workflow_base: Path, calc_type: str) -> int:
        """Get the next available step number for a calculation type."""
        # First try to get from workflow plan
        workflow_id = workflow_base.name
        step_num = self.get_workflow_step_number(workflow_id, calc_type)
        if step_num:
            return step_num
            
        # Fallback to the original logic if no workflow plan
        # For numbered calculations (OPT2, OPT3, SP2, etc.), we need to check the base type
        # but create separate steps for each numbered variant
        base_type, type_num = self._parse_calc_type(calc_type)
        
        # Check if a step already exists for this EXACT calculation type (including number)
        for step_dir in workflow_base.glob("step_*"):
            if step_dir.is_dir():
                # Check if the directory name contains this calc_type
                dir_parts = step_dir.name.split('_')
                if len(dir_parts) >= 3:
                    # For numbered types, match exact type (OPT2, not just OPT)
                    if type_num > 1:
                        step_calc_type = '_'.join(dir_parts[2:])  # Handle names like step_002_OPT2
                        if step_calc_type == calc_type or step_calc_type == base_type + str(type_num):
                            try:
                                return int(dir_parts[1])
                            except ValueError:
                                pass
                    else:
                        # For base types (OPT, SP, etc.), only match if it's the base type
                        if dir_parts[2] == calc_type:
                            try:
                                return int(dir_parts[1])
                            except ValueError:
                                pass
        
        # No existing step for this calc type, find the next available number
        existing_steps = []
        for step_dir in workflow_base.glob("step_*"):
            if step_dir.is_dir():
                # Extract step number from directory name
                try:
                    step_num = int(step_dir.name.split('_')[1])
                    existing_steps.append(step_num)
                except (IndexError, ValueError):
                    pass
                    
        # Return next available number
        return max(existing_steps) + 1 if existing_steps else 1
        
        
    def _fix_numbered_naming(self, output_dir: Path, core_name: str, base_type: str, type_num: int):
        """Fix naming for numbered calculation files generated by CRYSTALOptToD12.py"""
        # CRYSTALOptToD12.py might generate files with duplicate type suffixes
        # e.g., material_sp_sp.d12 should be material_sp2.d12
        
        type_lower = base_type.lower()
        for file_path in output_dir.glob("*.d12"):
            # Check for duplicate suffixes like _sp_sp or _opt_opt
            if f"_{type_lower}_{type_lower}" in file_path.name:
                # Create new name with number
                new_name = f"{core_name}_{type_lower}{type_num}.d12"
                new_path = output_dir / new_name
                
                if not new_path.exists():
                    file_path.rename(new_path)
                    print(f"        Renamed: {file_path.name} → {new_name}")
                    
    def _find_most_recent_wavefunction_calc(self, material_id: str) -> Optional[str]:
        """
        Find the most recent completed calculation with a wavefunction (SP or OPT).
        
        BAND and DOSS calculations need the wavefunction from the most recent SP or OPT.
        
        Returns:
            Calculation ID of the most recent wavefunction calculation, or None if not found
        """
        from mace.core.run import DEFAULT_CODE, code_of
        # a CRYSTAL wavefunction (fort.9) for a CRYSTAL properties step: the rows that may stand for
        # their step, of CRYSTAL (inside a sampled-frame branch, of that branch)
        all_calcs = [c for c in self._fitting_rows(material_id) if code_of(c) == DEFAULT_CODE and self._in_branch(c)]
        
        # Filter for completed calculations that produce wavefunctions
        wf_calcs = []
        for calc in all_calcs:
            if calc['status'] == 'completed':
                calc_base, _ = self._parse_calc_type(calc['calc_type'])
                if calc_base in ['SP', 'OPT']:
                    # Check if output file exists and wavefunction file exists.
                    # Size must be non-zero: an OOM-killed SP (phase-3 QA,
                    # job 12086824) left a 0-byte f9 and BAND/DOSS generated
                    # from it aborted instantly — skip it so the selector
                    # falls back to the previous valid wavefunction (OPT).
                    output_file = Path(calc.get('output_file', ''))
                    if output_file.exists():
                        wf_file = output_file.parent / 'fort.9'
                        f9_file = output_file.with_suffix('.f9')
                        if any(f.exists() and f.stat().st_size > 0
                               for f in (wf_file, f9_file)):
                            wf_calcs.append(calc)
        
        # Sort by completion time and return most recent
        if wf_calcs:
            wf_calcs.sort(key=lambda c: c.get('end_time', c.get('start_time', '')), reverse=True)
            return wf_calcs[0]['calc_id']
        
        return None
        
    def get_workflow_status(self, material_id: str) -> Dict:
        """Get comprehensive workflow status for a material."""
        material = self.db.get_material(material_id)
        if not material:
            return {"error": f"Material {material_id} not found"}
            
        # Get all calculations for this material (its runs, not its machine-learned pre-screens)
        from mace.core.screen_rows import runs
        calculations = runs(self.db.get_calculations_by_status(material_id=material_id))
        
        # Organize by calculation type and status
        workflow_status = {
            "material_id": material_id,
            "formula": material.get("formula", "Unknown"),
            "total_calculations": len(calculations),
            "by_type": {},
            "completed_workflow_steps": [],
            "pending_workflow_steps": [],
            "failed_calculations": [],
            "workflow_complete": False
        }
        
        calc_types = ["OPT", "SP", "BAND", "DOSS", "FREQ", "TRANSPORT", "ORBITALS", "COOP", "XFAC", "SPOLBP"]
        
        for calc_type in calc_types:
            type_calcs = [c for c in calculations if c['calc_type'] == calc_type]
            workflow_status["by_type"][calc_type] = {
                "total": len(type_calcs),
                "completed": len([c for c in type_calcs if c['status'] == 'completed']),
                "running": len([c for c in type_calcs if c['status'] == 'running']),
                "failed": len([c for c in type_calcs if c['status'] == 'failed']),
                "pending": len([c for c in type_calcs if c['status'] == 'pending'])
            }
            
            # Track completed and failed
            if workflow_status["by_type"][calc_type]["completed"] > 0:
                workflow_status["completed_workflow_steps"].append(calc_type)
                
            if workflow_status["by_type"][calc_type]["failed"] > 0:
                failed_calcs = [c for c in type_calcs if c['status'] == 'failed']
                workflow_status["failed_calculations"].extend([
                    {
                        "calc_id": c['calc_id'],
                        "calc_type": c['calc_type'],
                        "error_type": c.get('error_type', 'unknown'),
                        "error_message": c.get('error_message', '')
                    } for c in failed_calcs
                ])
        
        # Determine next steps
        if "OPT" in workflow_status["completed_workflow_steps"]:
            if "SP" not in workflow_status["completed_workflow_steps"]:
                workflow_status["pending_workflow_steps"].append("SP")
            if "FREQ" not in workflow_status["completed_workflow_steps"]:
                workflow_status["pending_workflow_steps"].append("FREQ")
            if "SP" in workflow_status["completed_workflow_steps"]:
                if "BAND" not in workflow_status["completed_workflow_steps"]:
                    workflow_status["pending_workflow_steps"].append("BAND")
                if "DOSS" not in workflow_status["completed_workflow_steps"]:
                    workflow_status["pending_workflow_steps"].append("DOSS")
        else:
            workflow_status["pending_workflow_steps"].append("OPT")
            
        # Check if complete workflow is finished (OPT -> SP/FREQ -> BAND/DOSS)
        if all(step in workflow_status["completed_workflow_steps"] for step in ["OPT", "SP", "BAND", "DOSS", "FREQ"]):
            workflow_status["workflow_complete"] = True
            
        return workflow_status
        
    # A calculation in one of these states will not change on its own.
    FINISHED_STATUSES = frozenset({'completed', 'failed', 'resubmitted', 'error',
                                   'timeout', 'cancelled', 'canceled'})  # british-ok: status value

    def finish_workflow_if_done(self, db_path) -> Optional[Path]:
        """Carry out the plan's post_completion_action once the workflow is done.

        Called by the job callback (under the queue lock) after it has
        recorded its job and chained the next steps. The workflow is done
        when every calculation in its context database is finished
        (completed, or failed with nothing resubmitted) and every completed
        one has been through progression. Then 'archive' moves the context
        to ``archived_workflows/`` and 'export_and_delete' copies the results
        to ``workflow_results/<id>/`` and removes the context. Returns where
        the context went, or None when nothing was done.
        """
        db_file = Path(db_path).resolve()
        context_dir = db_file.parent
        prefix = '.mace_context_'
        if not context_dir.name.startswith(prefix) or not db_file.is_file():
            return None                 # shared mode: nothing to archive
        workflow_id = context_dir.name[len(prefix):]
        plan = self._load_workflow_plan(workflow_id) or {}
        action = plan.get('post_completion_action', 'keep')
        isolation_mode = plan.get('isolation_mode', 'isolated')
        if action not in ('archive', 'export_and_delete') or isolation_mode == 'shared':
            return None

        # a machine-learned pre-screen is never progressed, so it is not waited for
        from mace.core.screen_rows import runs
        calcs = runs(MaterialDatabase(str(db_file)).get_calculations_by_status())
        if not calcs:
            return None
        for calc in calcs:
            if calc.get('status') not in self.FINISHED_STATUSES:
                return None
            if calc.get('status') == 'completed':
                try:
                    settings = json.loads(calc.get('settings_json') or '{}')
                except (json.JSONDecodeError, TypeError):
                    settings = {}
                if not settings.get('workflow_processed'):
                    return None         # its next steps are not made yet

        # a structure whose orderings are chosen among keeps the context while its choice is missing, held or
        # blocked, or its chosen ordering has not gone on (MAG-SPEC §12.4)
        if isinstance(plan.get('magnetic'), dict):
            from mace.magnetic import choice
            if not choice.may_finish(plan, calcs, workflow_id):
                return None

        from mace.workflow.context import WorkflowContext
        base_dir = context_dir.parent
        ctx = WorkflowContext(workflow_id, base_dir=base_dir, isolation_mode=isolation_mode)
        try:
            if action == 'archive':
                print(f"  Every step of {workflow_id} has finished; archiving its context "
                      f"(post-completion action 'archive')")
                target = ctx.archive(base_dir / 'archived_workflows')
                # the lock this callback holds was in the context folder
                shutil.rmtree(target / '.queue_locks', ignore_errors=True)
            else:
                target = base_dir / 'workflow_results' / workflow_id
                print(f"  Every step of {workflow_id} has finished; exporting its results to "
                      f"{target} and deleting its context (post-completion action "
                      f"'export_and_delete')")
                ctx.export_results(target)
                shutil.rmtree(context_dir)
        except Exception as e:
            print(f"  Could not carry out the post-completion action '{action}' "
                  f"for {workflow_id}: {e}")
            return None
        return target

    def _is_own_database(self, workflow_id: str) -> bool:
        """True when this engine's database is the workflow's own
        (``.mace_context_<id>/materials.db``), where unstamped rows are its."""
        path = getattr(self.db, 'db_path', None)
        if not path:
            return False
        parent = Path(path).parent.name
        return parent == f".mace_context_{workflow_id}" or parent.startswith(f"{workflow_id}_")

    @staticmethod
    def _refused(calcs: List[Dict]) -> Set[str]:
        """The materials with a completed run whose files may not be read (``files_may_open``: started by MACE GUI, a
        file outside the open folder or hidden): a next step reads the runs before it. None on the command line."""
        from mace.recovery.resubmit import files_may_open
        return {c['material_id'] for c in calcs if not files_may_open(c)}

    refused: Set[str] = frozenset()

    def leave_out(self, material_id: str) -> bool:
        """Whether this pass starts no step of ``material_id`` (``_refused``); it is then named in ``left_out``."""
        if material_id not in self.refused:
            return False
        if material_id not in self.left_out:
            self.left_out.append(material_id)
        return True

    def process_completed_calculations(self, workflow_id: Optional[str] = None) -> int:
        """
        Process all recently completed calculations and trigger workflow steps.

        Args:
            workflow_id: only the calculations of this workflow (``mace
                workflow --resume``); None processes every one.

        Returns:
            Number of new workflow steps initiated
        """
        # Get recently completed calculations that haven't been processed,
        # oldest first: the material that finished first gets its next step
        # first (the next steps are held and drained in that order)
        # (a machine-learned pre-screen is no step of a workflow: never progressed, never stamped)
        from mace.core.screen_rows import runs
        completed_calcs = sorted(runs(self.db.get_calculations_by_status('completed')),
                                 key=lambda c: (c.get('completed_at') or c.get('created_at') or '',
                                                c.get('created_at') or ''))
        own_db = bool(workflow_id) and self._is_own_database(workflow_id)
        self.refused, self.left_out = self._refused(completed_calcs), []

        new_steps = 0
        for calc in completed_calcs:
            # Check if this calculation has already triggered workflow steps
            settings_json = calc.get('settings_json')
            if settings_json:
                try:
                    settings = json.loads(settings_json)
                except (json.JSONDecodeError, TypeError):
                    settings = {}
            else:
                settings = {}
                
            if settings.get('workflow_processed'):
                continue

            # Held by the plan (auto_progression off): left unprocessed, so
            # `mace engine --action process` continues it later.
            held_id = settings.get('workflow_id') or os.environ.get('MACE_WORKFLOW_ID')
            if workflow_id and held_id and held_id != workflow_id:
                continue
            # A shared database (the folder's materials.db) holds other runs
            # too: only rows stamped with this workflow's id are its own.
            if workflow_id and not settings.get('workflow_id') and not own_db:
                continue
            # Held by `mace workflow --pause/--cancel`: left unprocessed too.
            if held_id and self._held_by_control(held_id, f"{calc['calc_type']} {calc['calc_id']}"):
                continue
            if held_id and self._auto_progression_off(held_id):
                self._print_held_by_plan(held_id, f"{calc['calc_type']} {calc['calc_id']}")
                continue
            # Scoped to one workflow (`mace workflow --process/--resume`): a
            # row of its own database without the stamp (the output scan
            # records such rows) belongs to it, and the step generator
            # finds the id through MACE_WORKFLOW_ID; with no plan to read,
            # the row is left unprocessed so a later run can still start
            # its next step.
            env_patch = {}
            if workflow_id and not settings.get('workflow_id') and own_db:
                env_patch['MACE_WORKFLOW_ID'] = workflow_id
                ctx_dir = Path(self.db.db_path).resolve().parent
                if ctx_dir.name.startswith('.mace_context_'):
                    env_patch['MACE_CONTEXT_DIR'] = str(ctx_dir)
            if workflow_id and not self.get_workflow_sequence(held_id or workflow_id):
                print(f"No workflow plan of {held_id or workflow_id} for {calc['calc_type']} "
                      f"{calc['calc_id']}: left unprocessed.")
                continue
            if self.leave_out(calc['material_id']):
                continue

            # Execute workflow step
            saved_env = {k: os.environ.get(k) for k in env_patch}
            os.environ.update(env_patch)
            self._held_by_cap = False
            try:
                new_calc_ids = self.execute_workflow_step(calc['material_id'], calc['calc_id'])
            finally:
                for k, v in saved_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
            if self._held_by_cap:
                # the workflow's job maximum is reached: left unprocessed, a
                # later completion step starts its next steps
                continue
            
            if new_calc_ids:
                new_steps += len(new_calc_ids)
            
            # Always mark this calculation as workflow processed, even if no new calculations were generated
            # This prevents re-processing the same calculation multiple times
            # (only the three stamp keys, merged: what the step wrote into the row meanwhile, a stored refusal or
            # the choice's display copy, is kept)
            self.db.update_calculation_settings(calc['calc_id'], {
                'workflow_processed': True, 'workflow_process_timestamp': datetime.now().isoformat(),
                'workflow_steps_generated': len(new_calc_ids) if new_calc_ids else 0}, merge=True)

        # A TAU group whose last strained run failed leaves no completion to
        # progress from: its fit (and the TRANSPORT waiting for it) start here
        new_steps += self._sweep_tau_groups(workflow_id)
        # a structure whose orderings are chosen among: the choice once every screening branch has finished (a
        # branch whose last job ended without a completion of its own leaves nothing to progress from)
        new_steps += self._sweep_magnetic_choices(workflow_id)
                
        return new_steps

    def _sweep_magnetic_choices(self, only_workflow: Optional[str] = None) -> int:
        """The gate of every structure whose orderings are chosen among (``mace.magnetic.choice.sweep``), for the
        workflows of this database whose plan has orderings; ``mace.magnetic`` is imported only for such a plan. The
        number of steps started."""
        wids = {only_workflow} if only_workflow else {
            self._row_settings(r).get('workflow_id') or os.environ.get('MACE_WORKFLOW_ID')
            for r in self.db.get_calculations_by_status() if self._row_settings(r).get('frame_branch') is not None}
        if not any(isinstance((self._plan_quiet(w) or {}).get('magnetic'), dict) for w in wids if w):
            return 0
        from mace.magnetic import choice
        return choice.sweep(self, only_workflow)

    def _sweep_tau_groups(self, only_workflow: Optional[str] = None) -> int:
        """Fit every TAU group of this database that has finished without a
        summary, and start the steps waiting for it; the number started."""
        started = 0
        for material_id, tau_type, wid in tau_step.pending_groups(self.db):
            wid = wid or os.environ.get('MACE_WORKFLOW_ID')
            if not wid or (only_workflow and wid != only_workflow):
                continue
            if self._held_by_control(wid, f"{tau_type} of {material_id}") or self._auto_progression_off(wid):
                continue
            sequence = self.get_workflow_sequence(wid)
            if not sequence or self.leave_out(material_id):
                continue
            try:
                if tau_step.try_fit(self, material_id, wid, tau_type, sequence) is None:
                    continue
                started += len(self._check_and_trigger_pending_calculations(
                    material_id, sequence, skip_geometry_steps=True, workflow_id=wid))
            except Exception as e:
                print(f"Warning: the {tau_type} group of {material_id} could not be fitted: {e}")
        return started


def main():
    """CLI interface for workflow engine."""
    import argparse
    from mace.utils import helpfmt

    parser = helpfmt.parser("engine", "Advance workflows: process finished runs and submit the next steps")
    parser.add_argument("--action", choices=['status', 'process', 'workflow'],
                       default='status',
                       help="Action to perform (default: status; 'process' "
                            "submits the next workflow calculations)")
    parser.add_argument("--material-id", help="Material ID for status checking")
    parser.add_argument("--db", default="materials.db", help="Path to materials database")
    parser.add_argument("--db-path", dest="db", help=argparse.SUPPRESS)   # the spelling of mace database
    parser.add_argument("--work-dir", default=".", help="Base working directory")
    
    args = parser.parse_args()

    # Initialize workflow engine; only --action process stages files (a status call creates no folder), and
    # no call creates a database (S-21)
    try:
        workflow_engine = WorkflowEngine(args.db, args.work_dir, staging=args.action == 'process', existing=True)
    except FileNotFoundError:
        if Path(args.db).is_file():
            raise
        print(f"mace engine: no {os.path.basename(args.db)} in {os.path.dirname(args.db) or 'this folder'}",
              file=sys.stderr)
        sys.exit(2)

    if args.action == 'status':
        if not args.material_id:
            # the help's first example (`mace engine`): every material's summary
            print_workflow_summary(workflow_engine)
        else:
            status = workflow_engine.get_workflow_status(args.material_id)
            if "error" in status:
                print(f"mace engine: no material '{args.material_id}' in {os.path.basename(args.db)}",
                      file=sys.stderr)
                sys.exit(2)
            print(f"\n=== Workflow Status for {args.material_id} ===")
            print(f"Formula: {status['formula']}")
            print(f"Total calculations: {status['total_calculations']}")
            print(f"Completed steps: {', '.join(status['completed_workflow_steps'])}")
            print(f"Pending steps: {', '.join(status['pending_workflow_steps'])}")
            print(f"Workflow complete: {status['workflow_complete']}")
            
            if status['failed_calculations']:
                print(f"\nFailed calculations:")
                from mace.utils import ui
                for failed in status['failed_calculations']:
                    print(ui.wrap(f"  - {failed['calc_id']} ({failed['calc_type']}): {failed['error_type']}"))

    elif args.action == 'process':
        print("Processing completed calculations...")
        # run by hand: also continues plans whose auto_progression is off
        workflow_engine.manual_progression = True
        new_steps = workflow_engine.process_completed_calculations()
        print(f"Initiated {new_steps} new workflow steps")

    elif args.action == 'workflow':
        # Show workflow status for all materials
        print_workflow_summary(workflow_engine)


def print_workflow_summary(workflow_engine: WorkflowEngine) -> None:
    """`mace engine --action workflow` and `mace engine` alone: one line per material."""
    import contextlib
    import io
    from mace.core.screen_rows import runs
    from mace.utils import ui
    all_materials = workflow_engine.db.get_all_materials()
    n = len(all_materials)
    print("\n" + ui.wrap(f"=== Workflow Status Summary ({n} material{'' if n == 1 else 's'}) ==="))

    for material in all_materials:
        material_id = material['material_id']
        status = workflow_engine.get_workflow_status(material_id)
        calcs = runs(workflow_engine.db.get_calculations_by_status(material_id=material_id))
        finished = {c['calc_type'] for c in calcs if c['status'] == 'completed'}
        # the plan of the material's newest row that names a workflow (its inserted steps included)
        sequence = None
        for c in sorted(calcs, key=lambda c: c.get('created_at') or '', reverse=True):
            try:
                wid = json.loads(c.get('settings_json') or '{}').get('workflow_id')
            except (ValueError, AttributeError):
                wid = None
            if wid:
                with contextlib.redirect_stdout(io.StringIO()):     # a missing plan file is said below
                    sequence = workflow_engine.get_workflow_sequence(wid)
                break
        if sequence:
            done = sum(1 for step in dict.fromkeys(sequence) if step in finished)
            total = len(sequence)
            print(ui.wrap(f"{material_id}: {done} of {total} calculation type{'' if total == 1 else 's'} "
                          f"of its workflow finished"))
        else:
            print(ui.wrap(f"{material_id}: {len(finished)} calculation type{'' if len(finished) == 1 else 's'} "
                          f"finished (no workflow plan)"))
        if status['failed_calculations']:
            print(ui.wrap(f"  ⚠️  {len(status['failed_calculations'])} failed calculations"))


if __name__ == "__main__":
    main()