#!/usr/bin/env python3
"""
CRYSTAL Workflow Executor
=========================
Enhanced execution engine that integrates with the workflow planner to execute
complex calculation sequences with full configuration management.

Features:
- JSON-based configuration management
- Integration with NewCifToD12.py and CRYSTALOptToD12.py
- Intelligent job submission and dependency management
- Progress tracking and error recovery
- Resource optimization

Author: Workflow execution system
"""

import os
import sys
import json
import subprocess
import shutil
import tempfile
import time
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import threading

from mace.queue.slurm_ids import note_submission as _note_submission
from mace.queue import budget
from mace.workflow.common.constants import PROPERTIES_MEMORY

# The job-script generators (submitcrystal23.sh, submit_prop.sh): one copy, in
# mace/submission. (mace/workflow had symbolic links to them, which a Windows
# zip or a git checkout without symlinks turns into text stubs.)
TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "submission"

# Import MACE components
try:
    from mace.database.materials import STATUS_CANCELED_DB, MaterialDatabase
    from mace.queue.manager import EnhancedCrystalQueueManager
    from mace.workflow.context import (WorkflowContext, workflow_context, get_current_context,
                                       new_workflow_id)
    from mace.workflow.plan_functionals import normalize_plan_functionals
    # Crystal_d12 modules no longer needed here - handled by subprocess calls
except ImportError as e:
    print(f"Error importing required modules: {e}")
    sys.exit(1)

# Visual layer facade. rich-OPTIONAL and adaptive: plain text when non-TTY (the
# unattended HPCC path), styled when interactive. The guarded import + shim below
# is ESSENTIAL — if mace.utils.ui ever fails to import on a compute node, this
# module must fall back to plain print() and keep the unattended pipeline working.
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


def _basis_path_exists(path) -> bool:
    """Whether a basis set path is usable. The bundled families are single
    library files (mace/codes/crystal/d12/basis_sets/<family>.lib), so their directory
    paths no longer exist on disk; mace/codes/crystal/d12/basis_library.py knows them.
    If it cannot be loaded, fall back to the plain existence check."""
    try:
        try:
            from mace.codes.crystal.d12 import basis_library
        except ImportError:
            import importlib.util
            lib_path = Path(__file__).parent.parent.parent / "mace" / "codes" / "crystal" / "d12" / "basis_library.py"
            spec = importlib.util.spec_from_file_location("basis_library", lib_path)
            basis_library = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(basis_library)
        return basis_library.path_exists(path)
    except Exception:
        return Path(path).exists()



def _site_memory_line(line, resources):
    """The memory directive in the site's form when the plan carries one
    (site.memory_line), else None: the line's own form, as before."""
    from mace.submission import site
    return site.memory_line(line, resources)


# a SLURM constraint expression (node features and & | , [ ] * ! ( ) :)
CONSTRAINT_RE = re.compile(r"^[A-Za-z0-9._,\-\[\]&|()!*:]{1,256}$")
_CONSTRAINT_LINE_RE = re.compile(r"""^echo ['"]#SBATCH (?:--constraint=|-C )""")


def apply_constraint(content: str, resources: Optional[Dict[str, Any]]) -> str:
    """The step's own ``constraint`` (a workflow spec's resources.constraint)
    as the template's one ``#SBATCH --constraint=`` directive: it replaces
    any constraint the template or the site put there and goes after the
    last directive, as a node exclusion does. Without one (or with a value
    SLURM would not take, e.g. a hand-edited plan) the text is unchanged."""
    value = (resources or {}).get('constraint')
    if not value or not CONSTRAINT_RE.match(str(value)):
        return content
    lines = [l for l in content.split('\n') if not _CONSTRAINT_LINE_RE.match(l)]
    last = -1
    for i, line in enumerate(lines):
        if line.startswith("echo '#SBATCH") or line.startswith('echo "#SBATCH'):
            last = i
    if last < 0:
        return content
    lines.insert(last + 1, f"echo '#SBATCH --constraint={value}' >> $1.sh")
    return '\n'.join(lines)


def code_step_options(resources: Optional[Dict[str, Any]], db_path: str, nosubmit: bool = False):
    """``mace submit --track``'s options (``submit_code_inputs``) for one input of a workflow step in another
    code: the step's ``resources`` as mace submit's job size and placement (``--walltime``, the node exclusion,
    and the ``MACE_SLURM_*`` values the site layer reads, ``site.step_env``), for the job script only. The one
    form for the first step (``WorkflowExecutor._submit_code_inputs``) and a later one (the engine's
    ``_submit_code_input``), so the two cannot drift (F456-164)."""
    import types
    from mace.submission import site as site_mod
    res = dict(resources or {})
    return types.SimpleNamespace(nosubmit=nosubmit, overwrite_sh=False, walltime=res.get('walltime') or None,
                                 scratch=None, no_scratch=False, exclude=res.get('exclude') or None, track=True,
                                 db_path=db_path, env=site_mod.step_env(res))


class PlanInputMissing(Exception):
    """A file the plan lists is not there: `mace workflow` says so in one sentence and ends with status 1."""


class WorkflowExecutor:
    """
    Executes planned workflows with full configuration management and error handling.
    
    Integrates deeply with NewCifToD12.py and CRYSTALOptToD12.py to ensure
    consistent settings across all calculation steps.
    """
    
    def __init__(self, work_dir: str = ".", db_path: str = "materials.db"):
        self.work_dir = Path(work_dir).resolve()
        self._held: List[str] = []        # first-step materials held under the queue budget
        # (material, job id) of every first-step job submitted: the quick start's own lines
        self.submitted: List[Tuple[str, str]] = []

        # Check for active context and use its paths if available
        ctx = get_current_context()
        if ctx:
            # Use context-specific database path
            self.db_path = str(ctx.get_database_path())
            ui.info(f"Using context database: {self.db_path}")
            # In isolated mode, don't create database here - it will be created by context
            self.db = None  # Will be set when context is activated
        else:
            # Only create database in shared mode
            self.db_path = db_path
            if db_path == "materials.db" and not Path(db_path).exists():
                # Delay database creation until isolation mode is determined
                # This prevents creating materials.db before we know if we're in isolation mode
                self.db = None
            else:
                # Create database for non-default paths or existing databases
                self.db = MaterialDatabase(self.db_path, auto_initialize=True)
        
        # Set up directories
        self.configs_dir = self.work_dir / "workflow_configs"
        self.outputs_dir = self.work_dir / "workflow_outputs"
        self.temp_dir = self.work_dir / "workflow_temp"
        
        for dir_path in [self.configs_dir, self.outputs_dir, self.temp_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
            
        # Initialize queue manager - delay if in isolated mode or if no database exists yet
        if ctx:
            # In isolated mode, don't create queue manager here
            self.queue_manager = None  # Will be set when context is activated
        elif db_path == "materials.db" and not Path(db_path).exists():
            # If using default path and database doesn't exist, delay initialization
            # This prevents creating materials.db before we know the isolation mode
            self.queue_manager = None
            # Queue manager will be created later when isolation mode is determined
        else:
            # Only create queue manager in shared mode with existing database
            # Use default settings for now - will be updated from plan during execution
            self.queue_manager = EnhancedCrystalQueueManager(
                d12_dir=str(self.outputs_dir),
                max_jobs=200,  # Will be updated from workflow plan
                enable_tracking=True,
                enable_error_recovery=True,
                max_recovery_attempts=3,  # Will be updated from workflow plan
                db_path=self.db_path
            )
        
        # Track active workflows
        self.active_workflows = {}
        self.execution_lock = threading.RLock()
        
    def recreate_workflow_scripts(self, plan: Dict[str, Any]):
        """Recreate workflow_scripts directory from JSON configuration"""
        ui.rule("Phase 0: Recreating workflow scripts from configuration...")
        
        scripts_dir = self.work_dir / "workflow_scripts"
        scripts_dir.mkdir(exist_ok=True)
        
        # Get the base MACE directory
        mace_dir = Path(__file__).parent.parent
        
        # Get workflow_id from plan. 'or'-form + write-back: quick-start
        # plans arrive without a workflow_id, and independent minting here
        # produced an id one second after execute_workflow_plan's (e.g.
        # ..._000104 vs ..._000103) — templates then pointed every job
        # callback at a shadow context, splitting the workflow across two
        # databases.
        workflow_id = plan.get('workflow_id') or new_workflow_id(self.work_dir)
        plan['workflow_id'] = workflow_id

        # Other workflows in this folder keep the templates they have now.
        from mace.workflow.context import freeze_shared_scripts, keep_workflow_scripts
        freeze_shared_scripts(self.work_dir, workflow_id)
        written = []

        # Iterate through all step configurations
        for step_key, step_config in plan.get('step_configurations', {}).items():
            if 'slurm_config' in step_config and 'scripts' in step_config['slurm_config']:
                for script_name, script_config in step_config['slurm_config']['scripts'].items():
                    # Add workflow_id to script config
                    script_config['workflow_id'] = workflow_id
                    
                    # Try to get source script - handle both absolute and relative paths
                    source_script_path = script_config.get('source_script', '')
                    if source_script_path.startswith('/'):
                        # Absolute path provided - use it directly
                        source_script = Path(source_script_path)
                    else:
                        # Relative path - use standard location
                        source_script = mace_dir / "submission" / script_name
                    
                    target_script = scripts_dir / script_config['step_specific_name']
                    
                    if source_script.exists():
                        # Read source script as-is (keep as script generators)
                        with open(source_script, 'r') as f:
                            content = f.read()
                        
                        # Apply customizations from config
                        content = self.apply_script_customizations(content, script_config)
                        
                        # Write customized script
                        with open(target_script, 'w') as f:
                            f.write(content)
                        
                        # Make executable
                        target_script.chmod(0o755)
                        written.append(target_script.name)

                        ui.ok(f"  Created {target_script.name} for {step_key}")
                    else:
                        ui.warn(f"  Warning: Source script {source_script} not found")

        # An isolated workflow keeps its own copy, which its steps are built
        # from (execution sets isolation_mode before this runs).
        if getattr(self, 'isolation_mode', None) in ('isolated', 'hybrid'):
            keep_workflow_scripts(self.work_dir, workflow_id, written)

        print("")
        
    def apply_script_customizations(self, content: str, script_config: Dict[str, Any]) -> str:
        """Apply customizations to SLURM script content"""
        # Apply resource customizations
        if 'resources' in script_config:
            resources = script_config['resources']

            # SLURM directive mappings - handle both short and long forms
            # Format: (short_flag, long_flag, new_value)
            # the plan's account (site.plan_account: a 1.2.0 plan's account_source, or a legacy plan's name
            # where it is one of the user's accounts); None: no -A line, so SLURM charges the default account
            from mace.submission import site as _site_mod
            account = _site_mod.plan_account(resources)
            slurm_mappings = [
                ('-n ', '--ntasks=', str(resources.get('ntasks', 32))),
                ('--ntasks=', '--ntasks=', str(resources.get('ntasks', 32))),
                ('-N ', '--nodes=', str(resources.get('nodes', 1))),
                ('--nodes=', '--nodes=', str(resources.get('nodes', 1))),
                ('-t ', '--time=', resources.get('walltime', '7-00:00:00')),
                ('--time=', '--time=', resources.get('walltime', '7-00:00:00')),
                ('-A ', '-A ', account),
                ('--account=', '--account=', account),
                ('--mem-per-cpu=', '--mem-per-cpu=', resources.get('memory_per_cpu', '5G')),
                ('--mem=', '--mem=', resources.get('memory', PROPERTIES_MEMORY)),
            ]

            # Apply replacements line by line
            lines = content.split('\n')
            modified_lines = []

            for line in lines:
                # Check for SLURM directive replacements
                replaced = False

                # Handle script generator format: echo '#SBATCH ...' >> $1.sh
                # (the memory line in the site's form, when it set one)
                site_mem = _site_memory_line(line, resources)
                if site_mem:
                    modified_lines.append(site_mem)
                    replaced = True
                elif "echo '#SBATCH" in line or 'echo "#SBATCH' in line:
                    for short_flag, long_flag, new_value in slurm_mappings:
                        # Check if this line contains this SLURM flag
                        flag_pattern = f"#SBATCH {short_flag}" if not short_flag.startswith('--') else f"#SBATCH {short_flag}"
                        if flag_pattern in line:
                            if new_value is None:          # no account line
                                replaced = True
                                break
                            # Preserve the echo format and quotes
                            if "echo '#SBATCH" in line:
                                # Single-quoted echo
                                new_line = f"echo '#SBATCH {long_flag}{new_value}' >> $1.sh"
                            else:
                                # Double-quoted echo
                                new_line = f'echo "#SBATCH {long_flag}{new_value}" >> $1.sh'
                            modified_lines.append(new_line)
                            replaced = True
                            break

                # Handle direct SLURM directive format: #SBATCH ...
                elif line.strip().startswith('#SBATCH'):
                    for short_flag, long_flag, new_value in slurm_mappings:
                        flag_pattern = f"#SBATCH {short_flag}"
                        if flag_pattern in line:
                            if new_value is None:          # no account line
                                replaced = True
                                break
                            new_line = f"#SBATCH {long_flag}{new_value}"
                            modified_lines.append(new_line)
                            replaced = True
                            break

                if not replaced:
                    # Add workflow context environment variables after 'export JOB=' line
                    if line.startswith("echo 'export JOB="):
                        modified_lines.append(line)
                        # Add workflow context environment variables for script generators
                        # ('or'-form: a None/missing id must never mint a
                        # second, divergent workflow id here)
                        workflow_id = script_config.get('workflow_id') or new_workflow_id(self.work_dir)
                        modified_lines.append(f"echo '# Workflow context for queue manager' >> $1.sh")
                        modified_lines.append(f"echo 'export MACE_WORKFLOW_ID=\"{workflow_id}\"' >> $1.sh")
                        # Use absolute path for MACE_CONTEXT_DIR
                        context_dir = str(self.work_dir / f".mace_context_{workflow_id}")
                        modified_lines.append(f"echo 'export MACE_CONTEXT_DIR=\"{context_dir}\"' >> $1.sh")
                        modified_lines.append(f"echo 'export MACE_ISOLATION_MODE=\"{getattr(self, 'isolation_mode', 'isolated')}\"' >> $1.sh")
                    else:
                        modified_lines.append(line)
            
            # a template's marker gets the account line after it (no line to replace there)
            _site_mod.set_account_line(modified_lines, account)
            content = '\n'.join(modified_lines)
            # the plan's partition, CRYSTAL module and Python modules (site.py)
            from mace.submission.site import customize_workflow_text
            content = customize_workflow_text(content, resources)

        # The planner collects a node exclusion into the plan (planner.py
        # writes it into the scripts it generates), but Phase 0 regenerates
        # every script from that plan at execution time and used to drop it:
        # the template ships the directive commented out, and nothing in the
        # resource mapping above matches --exclude. Workflow jobs therefore
        # ran with no exclusion at all while `mace submit`, which honors the
        # same setting, kept it - so the choice silently applied to one path
        # and not the other.
        #
        # Only an explicitly configured exclusion is written. With none, the
        # script keeps whatever the template says, unchanged.
        node_exclusion = script_config.get('node_exclusion')
        if node_exclusion:
            lines = content.split('\n')
            insert_pos = -1
            for i, line in enumerate(lines):
                if line.startswith("echo '#SBATCH"):
                    insert_pos = i
            if insert_pos >= 0:
                lines.insert(insert_pos + 1,
                             f"echo '#SBATCH --exclude={node_exclusion}' >> $1.sh")
                content = '\n'.join(lines)

        # A step's own node features (a spec's resources.constraint): every
        # job of the step is built from this template, so the first
        # submission, the next steps and recovery all carry it.
        content = apply_constraint(content, script_config.get('resources'))

        # Apply any additional customizations
        if 'customizations' in script_config:
            for customization in script_config['customizations']:
                if 'find' in customization and 'replace' in customization:
                    content = content.replace(customization['find'], customization['replace'])
        
        return content
        
    def _persist_plan_for_callbacks(self, plan: Dict[str, Any], workflow_id: str):
        """Write the plan to <work_dir>/workflow_configs/workflow_plan_<id>.json.

        The engine's _load_workflow_plan searches workflow_configs/ from the
        callback's cwd upward and from its base dir — the plan must exist in
        the EXECUTION tree for progression to honor step_configurations.
        """
        try:
            self.configs_dir.mkdir(parents=True, exist_ok=True)
            dest = self.configs_dir / (
                f"workflow_plan_{workflow_id.replace('workflow_', '')}.json")
            if not dest.exists():
                with open(dest, 'w') as f:
                    json.dump(plan, f, indent=2)
                ui.info(f"Plan persisted for callbacks: {dest}")
        except Exception as e:
            ui.warn(f"Could not persist plan into {self.configs_dir}: {e}")

    def _persist_job_arrays_setting(self, plan: Dict[str, Any], workflow_id: str):
        """Write plan['job_arrays'] into the persisted plan copy as well (it
        is only written by _persist_plan_for_callbacks when new)."""
        dest = self.configs_dir / f"workflow_plan_{workflow_id.replace('workflow_', '')}.json"
        try:
            data = json.loads(dest.read_text())
            if data.get('job_arrays') != plan.get('job_arrays'):
                data['job_arrays'] = plan.get('job_arrays')
                dest.write_text(json.dumps(data, indent=2))
        except (OSError, ValueError) as e:
            ui.warn(f"Could not record the job array setting in {dest}: {e}")

    def copy_config_files(self, plan: Dict[str, Any], workflow_id: str):
        """Copy configuration files from temp to workflow_configs directory"""
        # Only copy if there are config files to copy
        if not self.temp_dir.exists():
            return
            
        config_files = list(self.temp_dir.glob(f"workflow_{workflow_id}_*.json"))
        if config_files:
            ui.info("  Copying configuration files...")
            for config_file in config_files:
                dest_file = self.configs_dir / config_file.name
                if not dest_file.exists():
                    shutil.copy2(config_file, dest_file)
                    ui.ok(f"  Copied {config_file.name}")
                    
        # Also save the CIF conversion config if present
        if plan.get('cif_conversion_config'):
            cif_config_file = self.configs_dir / "cif_conversion_config.json"
            if not cif_config_file.exists():
                with open(cif_config_file, 'w') as f:
                    json.dump(plan['cif_conversion_config'], f, indent=2)
                ui.ok("  Saved cif_conversion_config.json")
                
    def execute_workflow_plan(self, plan_file: Path) -> List[str]:
        """Execute a complete workflow plan. Returns the inputs that did not start (empty when every one did),
        each named in one closing line on stderr; the caller ends with exit status 1 when there are any."""
        ui.info(f"Executing workflow plan: {plan_file}")
        self.not_started: List[Tuple[str, str]] = []
        WorkflowExecutor.last_not_started = []
        
        with open(plan_file, 'r') as f:
            plan = json.load(f)
        # 1.1.1 plans hold prose functional spellings CRYSTAL23 rejects
        fn_msgs, fn_errs = normalize_plan_functionals(plan)
        for msg in fn_msgs:
            ui.warn(f"Plan step {msg}")
        for err in fn_errs:
            ui.err(f"Plan step {err}")
        # a step CRYSTAL23 cannot run from a SOC single point (ORBITALS
        # crashes on a two-component wavefunction): refused before anything
        # is submitted, whichever route launched the plan
        from mace.workflow.planner import plan_soc_problems
        soc_errors, _soc_warnings = plan_soc_problems(plan)
        if soc_errors:
            for message in soc_errors:
                ui.err(message)
            ui.err(f"Not executing {plan_file}")
            return []

        # Use workflow_id from plan, or generate new one if missing/None —
        # and write it back so every later consumer of this plan dict
        # (script preparation, step execution) sees the SAME id instead of
        # minting its own a second later.
        workflow_id = (plan.get('workflow_id') or getattr(self, 'default_workflow_id', None)
                       or new_workflow_id(self.work_dir))
        plan['workflow_id'] = workflow_id
        ui.info(f"Using workflow_id: {workflow_id}")

        # `mace workflow --execute plan.json --array`: the flag decides, and
        # the plan copy the callbacks read says so too.
        job_arrays_override = getattr(self, 'job_arrays_override', None)
        if job_arrays_override is not None:
            plan['job_arrays'] = job_arrays_override
        if plan.get('magnetic'):
            self._check_orderings(plan)

        # Persist the plan into THIS work dir's workflow_configs: job
        # callbacks locate the plan by searching workflow_configs/ upward
        # from their job dirs, so executing a plan FILE that lives in some
        # other tree left the engine planless — it silently fell back to
        # template defaults (wrong SP functional, 10000-pt BAND, band-index
        # DOSS, and no FREQ/CHARGE+POTENTIAL/OPT2 steps at all).
        self._persist_plan_for_callbacks(plan, workflow_id)
        if job_arrays_override is not None:
            self._persist_job_arrays_setting(plan, workflow_id)

        # Get isolation mode from plan (default to 'isolated' if not specified)
        isolation_mode = plan.get('isolation_mode', 'isolated')
        post_completion_action = plan.get('post_completion_action', 'keep')
        
        # Check if we should use workflow isolation
        if isolation_mode == 'shared':
            # Traditional behavior - no context needed
            ui.info(f"Using shared mode (no workflow isolation)")
            self._execute_workflow_plan_impl(plan, workflow_id, isolation_mode)
        else:
            # Use workflow context for isolation
            ui.info(f"Using {isolation_mode} isolation mode")
            ui.info(f"Post-completion action: {post_completion_action}")
            
            with workflow_context(workflow_id, base_dir=self.work_dir, isolation_mode=isolation_mode) as ctx:
                # Update database and queue manager paths to use context-specific ones
                original_db_path = self.db_path
                original_db = self.db
                original_queue_manager = self.queue_manager
                
                try:
                    # Create context-aware instances
                    self.db_path = str(ctx.get_database_path())
                    self.db = MaterialDatabase(self.db_path)
                    
                    # Get queue config from pending config or use defaults
                    queue_config = getattr(self, '_pending_queue_config', {
                        'max_jobs': 200,
                        'reserve_slots': 30,
                        'max_submit_batch': 5,
                        'max_recovery_attempts': 3
                    })

                    # Recreate queue manager with context paths and proper configuration
                    self.queue_manager = EnhancedCrystalQueueManager(
                        d12_dir=str(self.outputs_dir),
                        max_jobs=queue_config['max_jobs'],
                        reserve_slots=queue_config['reserve_slots'],
                        enable_tracking=True,
                        enable_error_recovery=True,
                        max_recovery_attempts=queue_config['max_recovery_attempts'],
                        db_path=self.db_path
                    )
                    self.queue_manager.max_submit_per_callback = queue_config['max_submit_batch']

                    ui.info(f"  Created isolated queue manager with max_jobs={queue_config['max_jobs']}")
                    
                    # Execute workflow within context
                    self._execute_workflow_plan_impl(plan, workflow_id, isolation_mode)
                    
                    # The post-completion action runs when the last step
                    # finishes (the job callback, WorkflowEngine.
                    # finish_workflow_if_done): archiving here, right after the
                    # first wave was submitted, took the context away from the
                    # running jobs and the workflow stopped.
                    if post_completion_action == 'archive':
                        ui.info(f"The workflow context will be moved to "
                                f"{self.work_dir / 'archived_workflows'} when its last step finishes")
                    elif post_completion_action == 'export_and_delete':
                        ui.info(f"The results will be exported to "
                                f"{self.work_dir / 'workflow_results' / workflow_id} and the "
                                f"context deleted when the last step finishes")
                    
                finally:
                    # Restore original instances
                    self.db_path = original_db_path
                    self.db = original_db
                    self.queue_manager = original_queue_manager
        return self._close_not_started(plan)

    # the inputs of the last plan executed in this process that did not start (the interactive planner runs its
    # own executor: `mace workflow --interactive` reads its exit status here)
    last_not_started: List[str] = []

    def _close_not_started(self, plan: Dict[str, Any]) -> List[str]:
        """The closing line: each input that did not start, with its reason ("1 of 3 structures did not start:
        bad.cif: no CRYSTAL input was written"), on stderr. Returns those inputs."""
        missed = list(dict.fromkeys(getattr(self, 'not_started', [])))
        WorkflowExecutor.last_not_started = [path for path, _ in missed]
        if not missed:
            return []
        n = sum(len((plan.get('input_files') or {}).get(k) or []) for k in ('cif', 'd12')) or len(missed)
        here = os.getcwd()

        def shown(path: str) -> str:
            p = os.path.abspath(path)
            return p[len(here) + 1:] if p.startswith(here + os.sep) else path
        print(f"mace workflow: {len(missed)} of {n} structure{'' if n == 1 else 's'} did not start: "
              + "; ".join(f"{shown(path)}: {why}" for path, why in missed), file=sys.stderr)
        return WorkflowExecutor.last_not_started

    def _note_unconverted(self, plan: Dict[str, Any], written: List[str]) -> None:
        """A listed CIF none of whose ``written`` decks reads back as its run name did not start."""
        from mace.core import names
        from mace.core.run import DEFAULT_CODE
        from mace.workflow.spec import code_name
        label = code_name(DEFAULT_CODE)
        input_names = plan.get('input_names') or {}
        got = {self.create_material_id_from_file(Path(p)) for p in written}
        for cif in (plan.get('input_files') or {}).get('cif') or []:
            run = names.run_name(input_names, cif) if input_names else self.create_material_id_from_file(Path(cif))
            if run not in got:
                self._did_not_start(cif, f"no {label} input was written")

    def _did_not_start(self, path, why: str) -> None:
        if not hasattr(self, 'not_started'):
            self.not_started = []
        self.not_started.append((str(path), why))

    def _configure_queue_manager_from_plan(self, plan: Dict[str, Any]):
        """Extract queue configuration from workflow plan and update queue manager"""
        # Extract queue configuration from plan — the planner writes
        # queue_management at the plan top level; keep the old nested
        # location as a fallback
        execution_settings = plan.get('execution_settings', {})
        queue_config = plan.get('queue_management') or execution_settings.get('queue_management', {})

        # Default values (conservative fallback)
        max_jobs = queue_config.get('max_jobs', 200)
        reserve_slots = queue_config.get('reserve_slots', 30)
        max_submit_batch = queue_config.get('max_submit_batch', 5)
        max_recovery_attempts = queue_config.get('max_recovery_attempts', 3)

        ui.info(f"Queue Configuration from Plan:")
        ui.info(f"  • Max jobs: {max_jobs}")
        ui.info(f"  • Reserve slots: {reserve_slots}")
        ui.info(f"  • Max submit batch: {max_submit_batch}")
        ui.info(f"  • Recovery attempts: {max_recovery_attempts}")

        # Recreate queue manager with correct settings if it exists
        if self.queue_manager:
            ui.info(f"  Updating existing queue manager configuration...")
            # Update the existing queue manager parameters
            self.queue_manager.max_jobs = max_jobs
            self.queue_manager.reserve_slots = reserve_slots
            self.queue_manager.max_submit_per_callback = max_submit_batch
            if hasattr(self.queue_manager, 'max_recovery_attempts'):
                self.queue_manager.max_recovery_attempts = max_recovery_attempts
        else:
            # If queue manager doesn't exist yet, store config for later creation
            self._pending_queue_config = {
                'max_jobs': max_jobs,
                'reserve_slots': reserve_slots,
                'max_submit_batch': max_submit_batch,
                'max_recovery_attempts': max_recovery_attempts
            }
            ui.info(f"  Queue manager not yet created, storing configuration for later...")

    def _validate_workflow_plan(self, plan: Dict[str, Any]) -> bool:
        """Comprehensive validation of workflow plan before execution"""
        ui.info("🔍 Validating workflow plan...")
        validation_errors = []

        # 1. Check for required plan components
        required_fields = ['workflow_sequence', 'input_directory', 'input_type']
        for field in required_fields:
            if field not in plan:
                validation_errors.append(f"Missing required field: {field}")

        # 2. Validate input directory and files
        input_dir = Path(plan.get('input_directory', ''))
        if not input_dir.exists():
            validation_errors.append(f"Input directory does not exist: {input_dir}")
        else:
            input_type = plan.get('input_type', 'cif')
            input_files = plan.get('input_files', {})

            if input_type == 'cif' and not input_files.get('cif', []) \
                    and not (plan.get('magnetic') or {}).get('structures'):
                # Check if CIF files exist in directory
                cif_files = list(input_dir.glob("*.cif"))
                if not cif_files:
                    validation_errors.append(f"No CIF files found in {input_dir}")

            elif input_type == 'd12' and not input_files.get('d12', []):
                # Check if D12 files exist in directory
                d12_files = list(input_dir.glob("*.d12"))
                if not d12_files:
                    validation_errors.append(f"No D12 files found in {input_dir}")

        # 3. Validate workflow sequence
        from mace.workflow.engine import plan_version_refusal
        too_new = plan_version_refusal(plan)
        if too_new:
            validation_errors.append(too_new)
        workflow_sequence = plan.get('workflow_sequence', [])
        if not workflow_sequence:
            validation_errors.append("Empty workflow sequence")
        else:
            from mace.workflow.spec import PLAN_D3_TYPES
            valid_calc_types = ['OPT', 'SP', 'FREQ', *PLAN_D3_TYPES, 'TAU', 'ELASTIC', 'EOS', 'QHA', 'CPHF']
            for calc_type in workflow_sequence:
                # Planner legitimately emits numbered types (OPT2, SP2, BAND3...)
                base_type = calc_type.rstrip('0123456789')
                if base_type not in valid_calc_types and not self._code_step_kind(plan, calc_type):
                    validation_errors.append(f"Invalid calculation type: {calc_type}")

        # 4. Validate step configurations
        step_configs = plan.get('step_configurations', {})
        for step_key, config in step_configs.items():
            if not isinstance(config, dict):
                validation_errors.append(f"Invalid step configuration for {step_key}")

        # 5. Check execution settings
        execution_settings = plan.get('execution_settings', {})
        if 'max_concurrent_jobs' in execution_settings:
            max_jobs = execution_settings['max_concurrent_jobs']
            if max_jobs is not None and (not isinstance(max_jobs, int) or max_jobs <= 0):
                validation_errors.append(f"Invalid max_concurrent_jobs: {max_jobs}")

        # 6. Validate queue management configuration
        queue_config = plan.get('queue_management', {})
        if queue_config:
            max_jobs = queue_config.get('max_jobs', 200)
            if not isinstance(max_jobs, int) or max_jobs <= 0:
                validation_errors.append(f"Invalid queue max_jobs: {max_jobs} (must be a positive number)")

        # Report validation results
        if validation_errors:
            ui.err("❌ Validation failed with the following errors:")
            for error in validation_errors:
                ui.err(f"   • {error}")
            return False
        else:
            ui.ok("Workflow plan validation passed")
            return True

    def _apply_execution_settings(self, plan: Dict[str, Any]):
        """Apply execution settings from workflow plan"""
        execution_settings = plan.get('execution_settings', {})

        ui.info("🔧 Applying execution settings...")

        # Material tracking
        enable_tracking = execution_settings.get('enable_material_tracking', True)
        if hasattr(self, 'queue_manager') and self.queue_manager:
            # Update queue manager tracking settings
            ui.info(f"   • Material tracking: {'enabled' if enable_tracking else 'disabled'}")

        # Auto progression
        auto_progression = execution_settings.get('auto_progression', True)
        ui.info(f"   • Auto progression: {'enabled' if auto_progression else 'disabled'}")
        if not auto_progression:
            ui.info("     (each completed step is recorded and the next ones wait; submit them "
                    "with `mace engine --action process`)")

        # Max concurrent jobs
        max_concurrent = budget.normalize_cap(execution_settings.get('max_concurrent_jobs'),
                                              explicit=bool(execution_settings.get('max_jobs_explicit')))
        ui.info(f"   • Max concurrent jobs: "
                f"{max_concurrent if max_concurrent else 'none (shares your queue budget, mace queue status)'}")

    def _execute_workflow_plan_impl(self, plan: Dict[str, Any], workflow_id: str, isolation_mode: str = 'isolated'):
        """Internal implementation of workflow execution"""
        # Store isolation mode for use in customize_slurm_script
        self.isolation_mode = isolation_mode

        # CRITICAL: Extract and apply queue configuration from workflow plan
        self._configure_queue_manager_from_plan(plan)

        # CRITICAL: Validate workflow plan and inputs before execution
        if not self._validate_workflow_plan(plan):
            ui.err("❌ Workflow validation failed. Aborting execution.")
            return

        # Apply execution settings from the plan
        self._apply_execution_settings(plan)

        try:
            # Phase 0: Recreate workflow scripts from configuration
            self.recreate_workflow_scripts(plan)
            
            # Phase 0.5: Copy configuration files
            self.copy_config_files(plan, workflow_id)
            
            # Phase 1: Prepare input files
            self.prepare_input_files(plan, workflow_id)
            
            # Phase 2: Execute calculation sequence
            # Always use the same method as interactive mode
            self.execute_workflow_steps(plan, workflow_id)
            
            # Phase 3: Monitor and manage execution
            # Only the first step has been submitted; each job's
            # completion callback submits the steps after it.
            ui.info("Phase 3: The first step is submitted; each job submits the next "
                    "step when it completes. Follow them with `mace monitor --status`.")
            
        except Exception as e:
            if not isinstance(e, PlanInputMissing):       # a refusal: the caller says it in one sentence
                ui.err(f"Workflow execution failed: '{workflow_id}'")
            self.cleanup_workflow(workflow_id)
            raise
            
    def prepare_input_files(self, plan: Dict[str, Any], workflow_id: str):
        """Prepare all input files according to the plan"""
        ui.info("Phase 1: Preparing input files...")
        
        # Create workflow-specific directories
        workflow_dir = self.outputs_dir / workflow_id
        workflow_dir.mkdir(exist_ok=True)
        
        # Copy monitoring scripts to current working directory (where D12 files are)
        # This matches the interactive mode behavior
        self.setup_workflow_monitoring(self.work_dir)
        
        # Phase 1a: Convert CIFs if needed (a first step in another code: that code's inputs, as
        # mace convert --code writes them)
        first_code = self._code_first_step(plan)
        # several orderings (plan["magnetic"]): their structures are the fan-out's (_first_step_orderings), never
        # the flat conversion's, and a structure that has its first-step row is not converted again
        flat = self._flat_plan(plan, workflow_id) if plan.get('magnetic') else plan
        if flat['input_files']['cif'] and first_code:
            ui.info(f"  Converting CIF files to {first_code[2]} inputs...")
            self._convert_cifs_for_code(flat, workflow_id, *first_code)
        elif flat['input_files']['cif']:
            ui.info("  Converting CIF files to D12 format...")
            self.convert_cifs_with_config(flat, workflow_id)
        if flat is not plan:
            for key in ('generated_d12s', 'generated_code_inputs'):
                if key in flat:
                    plan[key] = flat[key]
            
        # Phase 1b: Organize existing D12s
        if plan['input_files']['d12']:
            ui.info("  Organizing existing D12 files...")
            self.organize_existing_d12s(plan, workflow_id)
            
        # Phase 1c: Generate subsequent calculation inputs
        ui.info("  Pre-generating calculation configurations...")
        self.generate_calculation_configs(plan, workflow_id)
        
    def organize_existing_d12s(self, plan: Dict[str, Any], workflow_id: str):
        """Create workflow directory structure without copying D12 files"""
        workflow_dir = self.outputs_dir / workflow_id
        first_calc_type = plan.get('workflow_sequence', ['OPT'])[0]
        step_001_dir = workflow_dir / f"step_001_{first_calc_type}"
        step_001_dir.mkdir(parents=True, exist_ok=True)
        
        # Just create the directory structure - don't copy files
        # The execute_step method will copy files directly to individual material folders
        ui.info(f"    Created workflow directory structure for {len(plan.get('input_files', {}).get('d12', []))} D12 files")
        
    def execute_workflow_steps(self, plan: Dict[str, Any], workflow_id: str):
        """Execute the complete workflow with proper calculation folder structure"""
        ui.info("Phase 2: Executing workflow calculations...")
        
        workflow_dir = self.outputs_dir / workflow_id
        workflow_sequence = plan['workflow_sequence']
        
        # Get initial D12 files (from CIF conversion or existing)
        # Check for the first calculation type in the sequence
        first_calc_type = workflow_sequence[0] if workflow_sequence else 'OPT'
        step_001_dir = workflow_dir / f"step_001_{first_calc_type}"
        
        # Get D12 files from their original location (execute mode) or step directory (interactive mode)
        d12_files = []
        # several orderings (plan["magnetic"], MAG-SPEC §12.3): every listed structure's first step, on every path;
        # the flat steps below only for the structures left (none left: neither runs)
        magnetic = bool(plan.get('magnetic'))
        self._held = []
        ordered: List[str] = []
        if magnetic:
            ordered = self._first_step_orderings(plan, workflow_id)
            flat = self._flat_plan(plan, workflow_id)
            if not flat['input_files']['cif'] and not (plan.get('input_files') or {}).get('d12'):
                self._orderings_submitted(plan, workflow_id, first_calc_type, ordered)
                return
        # a first step in another code: the inputs prepare_input_files wrote (no deck)
        if self._code_first_step(plan):
            inputs = sorted((Path(p) for p in plan.get('generated_code_inputs') or [] if Path(p).is_file()),
                            key=str)
            if magnetic:
                inputs = [p for p in inputs if not self._has_first_row(plan, workflow_id, p.parent.name)]
            if not inputs:
                if magnetic:
                    self._orderings_submitted(plan, workflow_id, first_calc_type, ordered)
                    return
                ui.err(f"Error: No {first_calc_type} inputs were written for workflow execution!")
                return
            ui.info(f"Found {len(inputs)} materials to process")
            ui.info(f"Workflow sequence: {' → '.join(workflow_sequence)}")
            print(f"\nExecuting Step 1: {first_calc_type}")
            if not magnetic:
                self._held = []
            submitted_jobs = self.execute_step(plan, workflow_id, first_calc_type, 1, inputs, step_001_dir)
            if magnetic:
                self._orderings_submitted(plan, workflow_id, first_calc_type, ordered + list(submitted_jobs))
                return
            if submitted_jobs:
                ui.ok(f"Successfully submitted {len(submitted_jobs)} {first_calc_type} calculations")
            else:
                ui.warn(f"Warning: No {first_calc_type} jobs were submitted")
            return
        
        # First check if files are in step directory (from CIF conversion or interactive mode)
        step_d12_files = list(step_001_dir.glob("*.d12"))
        if step_d12_files:
            d12_files = step_d12_files
            ui.info(f"  Using D12 files from step directory")
        # Check for generated D12s from CIF conversion
        elif 'generated_d12s' in plan:
            for d12_path in plan['generated_d12s']:
                d12_file = Path(d12_path)
                if d12_file.exists():
                    d12_files.append(d12_file)
            ui.info(f"  Using D12 files from CIF conversion")
        # Otherwise get them from original location (execute mode with existing D12s)
        elif 'input_files' in plan and 'd12' in plan['input_files']:
            for d12_path in plan['input_files']['d12']:
                d12_file = Path(d12_path)
                if d12_file.exists():
                    d12_files.append(d12_file)
                else:
                    # Try filename only in current directory
                    local_file = self.work_dir / d12_file.name
                    if local_file.exists():
                        d12_files.append(local_file)
            ui.info(f"  Using D12 files from original location")
        
        # Final fallback: For CIF workflows, check if D12s exist in the input directory
        # This handles the case where CIF conversion happened but generated_d12s wasn't saved
        if not d12_files and plan.get('input_type') == 'cif':
            input_dir = Path(plan.get('input_directory', self.work_dir))
            d12_files = list(input_dir.glob("*.d12"))
            if d12_files:
                ui.info(f"  Found D12 files from CIF conversion in input directory")
        
        # a deck that is a later step of its material (the plan's input_steps: an OPT deck and an SP deck of one
        # material) is not started with the first step: the engine makes that step with it as the settings source
        from mace.workflow.manual_progress import later_step_decks
        later = later_step_decks(plan)
        if later:
            d12_files = [f for f in d12_files if str(Path(f).resolve()) not in later]
        if magnetic:
            # a structure that has its first-step row is not submitted again (a second --execute)
            d12_files = [f for f in d12_files if not self._has_first_row(
                plan, workflow_id, self._planned_name(plan, Path(f)) or self.create_material_id_from_file(Path(f)))]
            if not d12_files:
                self._orderings_submitted(plan, workflow_id, first_calc_type, ordered)
                return
        if not d12_files:
            ui.err("Error: No D12 files found for workflow execution!")
            return
        # one order on every file system (the first step's job order and array task numbers)
        d12_files = sorted(d12_files, key=str)
            
        ui.info(f"Found {len(d12_files)} materials to process")
        ui.info(f"Workflow sequence: {' → '.join(workflow_sequence)}")
        
        # Execute first step (always OPT)
        first_step = workflow_sequence[0]
        step_dir = workflow_dir / f"step_001_{first_step}"
        
        print(f"\nExecuting Step 1: {first_step}")
        if not magnetic:
            self._held = []
        submitted_jobs = ordered + self.execute_step(plan, workflow_id, first_step, 1, d12_files, step_dir)
        if self.db is not None:
            budget.register(self.db.db_path, workflow_id, budget.plan_cap(plan))
        if self._held:
            cfg = budget.resolve(quiet=True)
            ui.info(f"Submitted {len(submitted_jobs)}, held {len(self._held)} ({cfg.describe()}); "
                    f"the held ones start as slots free up")
            if self.db is not None:
                try:
                    budget.drain(dbs=[self.db.db_path], out=ui.info, quiet=True)
                except Exception as e:
                    ui.warn(f"Queue drain skipped: {e}")
        
        if submitted_jobs:
            ui.ok(f"Successfully submitted {len(submitted_jobs)} {first_step} calculations")
            ui.info("Monitor progress with:")
            print(f"  mace monitor --status")
            from mace.submission.scheduler import queue_hint
            hint = queue_hint()
            if hint != "":          # MACE's local queue: mace monitor --status lists its jobs, no queue command
                print(f"  {hint or 'squeue -u $USER'}")
        else:
            ui.warn(f"Warning: No {first_step} jobs were submitted")
            
    def execute_step(self, plan: Dict[str, Any], workflow_id: str, calc_type: str, 
                    step_num: int, d12_files: List[Path], step_dir: Path) -> List[str]:
        """Execute a single workflow step with individual calculation folders and database tracking"""
        if d12_files and all(Path(f).suffix != '.d12' for f in d12_files):
            for f in d12_files:         # another code's input of a .mcif a study knows: its link, as a deck's below
                self._carry_input(plan, Path(f).parent.name, Path(f).parent)
            return self._submit_code_inputs(plan, workflow_id, calc_type, step_num, d12_files)
        # The plan's job_arrays setting covers the first wave only; every
        # later step is chained per material by its job's own callback.
        job_arrays = plan.get('job_arrays') or {}
        if step_num == 1 and isinstance(job_arrays, dict) and job_arrays.get('first_step'):
            return self._execute_step_as_arrays(plan, workflow_id, calc_type, step_num,
                                                d12_files, step_dir,
                                                job_arrays.get('max_running'))

        submitted_jobs = []
        existing_materials = []  # Track material IDs already used in this workflow
        
        for d12_file in d12_files:
            # Extract core material ID for database consistency
            base_material_id = self.create_material_id_from_file(d12_file)
            
            # Make unique if duplicate (a deck the plan named, input_names: its run name)
            material_id = (self._planned_name(plan, d12_file)
                           or self.make_unique_material_id(base_material_id, d12_file, existing_materials))
            existing_materials.append(material_id)
            
            if material_id != base_material_id:
                ui.info(f"  Note: Using unique ID '{material_id}' for duplicate material '{base_material_id}'")
            
            # Create individual calculation folder using material_id
            calc_dir = step_dir / material_id
            calc_dir.mkdir(exist_ok=True)
            
            # Copy D12 file to calculation folder with clean name (matching interactive mode behavior)
            # Create clean filename: material_id.d12
            clean_filename = f"{material_id}.d12"
            calc_d12_file = calc_dir / clean_filename
            if not calc_d12_file.exists():
                shutil.copy2(str(d12_file), str(calc_d12_file))
            self._carry_input(plan, material_id, calc_dir)
            
            # Submit via workflow-specific queue manager that respects our directory structure
            ui.info(f"  Submitting {material_id} via workflow queue manager...")
            calc_id = self.submit_workflow_calculation(
                d12_file=calc_d12_file,
                calc_type=calc_type,
                material_id=material_id,
                workflow_id=workflow_id,
                step_num=step_num,
                calc_dir=calc_dir
            )
            
            if calc_id:
                submitted_jobs.append(calc_id)
                self.submitted.append((material_id, str(calc_id)))
                ui.ok(f"  Submitted {material_id}: Job ID {calc_id}")
            elif self._held and self._held[-1] == material_id:
                ui.info(f"  Held {material_id}: submitted as queue slots free up")
            else:
                ui.err(f"  Failed to submit {material_id}")
                
        return submitted_jobs
        
    @staticmethod
    def _plan_d3_types() -> Tuple[str, ...]:
        """The plan's properties step types (opt2d3's, CHARGE and POTENTIAL included): they run on submit_prop.sh."""
        from mace.workflow.spec import PLAN_D3_TYPES
        return tuple(PLAN_D3_TYPES)

    @staticmethod
    def _code_step_kind(plan: Dict[str, Any], calc_type: str) -> Optional[str]:
        """The base kind of a sequence entry of a plan with ``plan_version`` whose step names another code that
        offers that kind (``offer(code, kind, None, None)``; the mixed-code contract §4.2's executor list), else
        None. A plan without ``plan_version`` never reads a step's code."""
        if not plan.get('plan_version'):
            return None
        from mace import codes
        from mace.codes.base import offer
        from mace.core.refusal import Refusal
        from mace.core.run import DEFAULT_CODE
        from mace.core.selection import resolve_code
        kind = calc_type.rstrip('0123456789')
        for key, cfg in (plan.get('step_configurations') or {}).items():
            if key.rsplit('_', 1)[0] != calc_type or not isinstance(cfg, dict) or 'code' not in cfg:
                continue
            code = resolve_code(cfg, None, None, None)[0]
            try:
                offered = offer(code, kind, None, None)
            except (codes.UnknownCode, codes.CodeUnavailable, KeyError, ValueError):
                return None
            return kind if code != DEFAULT_CODE and not isinstance(offered, Refusal) else None
        return None

    def _code_first_step(self, plan: Dict[str, Any]) -> Optional[Tuple[str, str, str, Dict[str, Any]]]:
        """(code, base kind, the code's label, step config) of a plan whose first step names another code (a CIF
        start; a deck start is always CRYSTAL), else None."""
        sequence = plan.get('workflow_sequence') or []
        if not sequence or not plan.get('plan_version'):
            return None
        from mace import codes
        from mace.core.run import DEFAULT_CODE
        from mace.core.selection import resolve_code
        cfg = next((c for k, c in (plan.get('step_configurations') or {}).items()
                    if k.rsplit('_', 1)[0] == sequence[0] and isinstance(c, dict)), {})
        code = resolve_code(cfg, None, None, None)[0]
        if code == DEFAULT_CODE:
            return None
        return code, sequence[0].rstrip('0123456789'), codes.entry(code).label, cfg

    def _convert_cifs_for_code(self, plan: Dict[str, Any], workflow_id: str, code: str, kind: str, label: str,
                               cfg: Dict[str, Any]) -> None:
        """Each CIF of the plan through ``mace convert --code <code> --batch`` (the one input writer of that
        code), the step's options as its options file (``mace convert``'s saved form), into
        ``step_001_<TYPE>/<material>/``; the inputs are listed in ``plan['generated_code_inputs']``."""
        from mace import codes
        from mace.codes import cli as code_cli
        first = plan['workflow_sequence'][0]
        step_dir = self.outputs_dir / workflow_id / f"step_001_{first}"
        backend = codes.get(code)
        written = []
        # two inputs of one name (the plan's input_names): each converted from a copy named by its run name, so the
        # input, its folder and its material carry that name
        input_names = plan.get('input_names') or {}
        if input_names:
            from mace.core import names
            staged = self.temp_dir / f"{workflow_id}_cifs"
            if staged.exists():
                shutil.rmtree(staged)
            staged.mkdir(parents=True)
        for cif in plan['input_files']['cif']:
            cif = Path(cif)
            source = cif
            if input_names:
                run = names.run_name(input_names, cif)
                source = staged / f"{run}{cif.suffix.lower()}"
                shutil.copy2(cif, source)
            folder = step_dir / self.create_material_id_from_file(source)
            folder.mkdir(parents=True, exist_ok=True)
            options = folder / code_cli.OPTIONS_FILE.format(code=code)
            values = dict(cfg.get('options') or {})
            setting = values.pop('cif_setting', None)          # Read as…: the reader's flag, not a code setting
            options.write_text(json.dumps({"schema": code_cli.OPTIONS_SCHEMA, "code": code, "calc_type": kind,
                                           "dimensionality": None, "method": None, "values": values},
                                          indent=1, sort_keys=True) + "\n", encoding="utf-8")
            before = set(folder.iterdir())
            cwd = os.getcwd()
            os.chdir(folder)
            try:
                rc = code_cli.convert_main(["--code", code, "--calc-type", kind, "--batch", "--options-file",
                                            str(options), str(source.absolute())]
                                           + (["--cif-setting", str(setting)] if setting else []))
            finally:
                os.chdir(cwd)
            new = [p for p in sorted(set(folder.iterdir()) - before) if p.is_file()]
            inputs = [p for p in new if backend.claims_input(p, p.read_text(errors="replace"))]
            if rc != 0 or not inputs:
                ui.err(f"    {cif.name}: mace convert --code {code} wrote no {label} input (exit {rc})")
                from mace.workflow.spec import code_name
                self._did_not_start(cif, f"no {code_name(code)} input was written")
                continue
            written.extend(str(p) for p in inputs)
            ui.info(f"    {cif.name}: {inputs[0].name}")
        plan['generated_code_inputs'] = written

    def _submit_code_inputs(self, plan: Dict[str, Any], workflow_id: str, calc_type: str, step_num: int,
                            inputs: List[Path]) -> List[str]:
        """A first step in another code: each input through ``mace submit --track``'s route
        (``submit_code_inputs``) into the workflow's database, ``MACE_WORKFLOW_ID`` in the job's environment,
        then the workflow's keys on its row. One job per input: the plan's ``job_arrays`` covers CRYSTAL first
        steps only. The step's ``resources`` are its jobs' size and placement (``code_step_options``)."""
        from mace.submission.crystal import submit_code_inputs
        if (plan.get('job_arrays') or {}).get('first_step'):
            ui.info("  job arrays cover CRYSTAL first steps: each input is submitted as its own job")
        if self.db is None:
            context_dir = self.work_dir / f".mace_context_{workflow_id}"
            if getattr(self, 'isolation_mode', None) == 'isolated' and context_dir.exists():
                self.db_path = str(context_dir / "materials.db")
            self.db = MaterialDatabase(self.db_path, auto_initialize=True)
        db_path = str(getattr(self.db, 'db_path', None) or self.db_path)
        cfg = next((c for k, c in (plan.get('step_configurations') or {}).items()
                    if k.rsplit('_', 1)[0] == calc_type and isinstance(c, dict)), {})
        submitted = []
        for inp in inputs:
            opts = code_step_options(cfg.get('resources'), db_path)
            saved = os.environ.get('MACE_WORKFLOW_ID')
            os.environ['MACE_WORKFLOW_ID'] = workflow_id
            try:
                submit_code_inputs([Path(inp)], opts)
            finally:
                if saved is None:
                    os.environ.pop('MACE_WORKFLOW_ID', None)
                else:
                    os.environ['MACE_WORKFLOW_ID'] = saved
            with self.db._get_connection() as conn:
                hit = conn.execute("SELECT calc_id FROM calculations WHERE input_file = ? ORDER BY created_at DESC "
                                   "LIMIT 1", (str(Path(inp).absolute()),)).fetchone()
            if not hit:
                ui.err(f"  Failed to submit {Path(inp).name}")
                continue
            self.db.update_calculation_settings(hit[0], {"workflow_id": workflow_id, "workflow_step": step_num,
                                                         "workflow_calc_type": calc_type, "step_number": step_num},
                                                merge=True)
            submitted.append(hit[0])
            self.submitted.append((Path(inp).parent.name, str(hit[0])))
            ui.ok(f"  Submitted {Path(inp).parent.name}: {hit[0]}")
        return submitted

    # ------------------------------------------------------------ several orderings (plan["magnetic"])
    def _check_orderings(self, plan: Dict[str, Any]) -> None:
        """Before anything is written: a job array for the first step of a plan with branches is refused, and so
        is a study the plan names that cannot be read (``PlanInputMissing``, one sentence)."""
        from mace.magnetic import study
        from mace.magnetic import workflow as mag_wf
        structs = (plan.get('magnetic') or {}).get('structures') or {}
        if (plan.get('job_arrays') or {}).get('first_step') and any(mag_wf.branched(s) for s in structs.values()):
            raise PlanInputMissing(mag_wf.EXECUTE_ARRAYS)
        for name, s in structs.items():
            src = Path(str(s.get('source')))
            if src.name == study.STUDY_FILE and study._read_json(src, study.SCHEMA) is None:
                raise PlanInputMissing(mag_wf.STUDY_UNREADABLE.format(name=name, path=src))

    def _workflow_db(self, workflow_id: str) -> MaterialDatabase:
        """The workflow's database, opened as ``submit_workflow_calculation`` opens it."""
        if self.db is None:
            context_dir = self.work_dir / f".mace_context_{workflow_id}"
            if getattr(self, 'isolation_mode', None) == 'isolated' and context_dir.exists():
                self.db_path = str(context_dir / "materials.db")
            self.db = MaterialDatabase(self.db_path, auto_initialize=True)
        return self.db

    def _first_row(self, workflow_id: str, material_id: str, calc_type: str,
                   branch: Optional[int]) -> Optional[str]:
        """The first-step row of this workflow, material, step and branch (``frame_branch``; None: unbranched)."""
        db = self._workflow_db(workflow_id)
        with db._get_connection() as conn:
            rows = conn.execute("SELECT calc_id, calc_type, settings_json FROM calculations WHERE material_id = ?",
                                (material_id,)).fetchall()
        for calc_id, row_type, settings in rows:
            try:
                st = json.loads(settings or '{}')
            except ValueError:
                st = {}
            if st.get('workflow_id') != workflow_id:
                continue
            if (st.get('workflow_calc_type') or row_type) != calc_type:
                continue
            if st.get('frame_branch') == branch:
                return calc_id
        return None

    def _has_first_row(self, plan: Dict[str, Any], workflow_id: str, material_id: str) -> bool:
        first = (plan.get('workflow_sequence') or ['OPT'])[0]
        return self._first_row(workflow_id, material_id, first, None) is not None

    def _flat_plan(self, plan: Dict[str, Any], workflow_id: str) -> Dict[str, Any]:
        """The plan the flat conversion reads: its CIFs without the structures ``plan["magnetic"]`` lists (their
        source, one study's listed files) and without a structure that has its first-step row."""
        from mace.core import names
        from mace.magnetic import workflow as mag_wf
        structs = (plan.get('magnetic') or {}).get('structures') or {}
        sources = {os.path.realpath(str(s.get('source'))) for s in structs.values()}
        input_names = plan.get('input_names') or {}
        kept = []
        for f in (plan.get('input_files') or {}).get('cif') or []:
            if os.path.realpath(str(f)) in sources or mag_wf.listed_file(f, structs):
                continue
            run = names.run_name(input_names, f) if input_names else self.create_material_id_from_file(Path(f))
            if self._has_first_row(plan, workflow_id, run):
                continue
            kept.append(f)
        flat = dict(plan)
        flat['input_files'] = dict(plan.get('input_files') or {}, cif=kept)
        return flat

    def _orderings_submitted(self, plan: Dict[str, Any], workflow_id: str, first: str, submitted: List[str]) -> None:
        """The end of a first step with orderings, on every path: the plan's job cap registered, held rows drained,
        the count of submitted jobs."""
        db = self._workflow_db(workflow_id)
        budget.register(db.db_path, workflow_id, budget.plan_cap(plan))
        if self._held:
            cfg = budget.resolve(quiet=True)
            ui.info(f"Submitted {len(submitted)}, held {len(self._held)} ({cfg.describe()}); "
                    f"the held ones start as slots free up")
            try:
                budget.drain(dbs=[db.db_path], out=ui.info, quiet=True)
            except Exception as e:  # boundary: the held rows stay held for the next drain
                ui.warn(f"Queue drain skipped: {e}")
        if submitted:
            ui.ok(f"Successfully submitted {len(submitted)} {first} calculations")
        elif not self._held:
            ui.warn(f"Warning: No {first} jobs were submitted")

    def _ordering_study(self, plan: Dict[str, Any], name: str, structure: Dict[str, Any], step_dir: Path,
                        code: str) -> Dict[str, Any]:
        """The study of a listed structure in ``step_001_<TYPE>/<run name>/``: read when it is there (never planned
        or written again); else written by ``mace.magnetic.study`` (a rule) or copied (studies, one study's listed
        files: byte for byte when its ``material`` is the run name, else ``study.copy`` under the run name)."""
        from mace.magnetic import cli as mag_cli
        from mace.magnetic import study
        from mace.magnetic import workflow as mag_wf
        dest = step_dir / name / study.STUDY_FILE
        if dest.is_file():
            return json.loads(dest.read_text())
        src = Path(str(structure['source']))
        ids = [str(x) for x in (structure.get('branches') or {}).values()]
        request = (plan.get('magnetic') or {}).get('request')
        if request is not None and src.name != study.STUDY_FILE:
            mapping = {"magnetic_" + k: v for k, v in request.items()}
            mapping["magnetic_with_nm"] = "NM" in ids
            planned = study.plan(mag_cli.read_structure(src), study.Request.from_mapping(mapping), code=code,
                                 source=src)
            picked = study.pick(planned)
            now = ["NM" if o.get("cls") == "nonmagnetic" else str(o["id"]) for o in picked]
            if now != ids:
                raise mag_wf.Refused(mag_wf.NOT_PLANNED_SO.format(name=name, now=", ".join(now),
                                                                  listed=", ".join(ids)))
            study.write(planned, picked, step_dir, name=name)
        else:
            data = json.loads(src.read_text())
            if data.get('material') == name:
                dest.parent.mkdir(parents=True, exist_ok=True)
                for o in data.get('orderings') or []:
                    if o.get('structure'):
                        (dest.parent / o['structure']).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(src.parent / o['structure'], dest.parent / o['structure'])
                shutil.copyfile(src, dest)
            else:
                study.copy(src, step_dir, name=name)
        return json.loads(dest.read_text())

    def _convert_ordering(self, plan: Dict[str, Any], workflow_id: str, source: Path, job: str, folder: Path,
                          spin_off: bool) -> Optional[Path]:
        """One ordering's deck by the converter (NewCifToD12, the plan's cif_conversion_config, its own 300 s
        limit): ``source`` staged as ``<job><suffix>`` in a folder of its own, the deck copied to
        ``<folder>/<job>.d12``; Spin polarized off for the nonmagnetic entry. None when no deck was written."""
        from mace.core import names
        stage = self.temp_dir / f"{workflow_id}_ordering_{job}"
        if stage.exists():
            shutil.rmtree(stage)
        (stage / "in").mkdir(parents=True)
        (stage / "out").mkdir()
        shutil.copy2(source, stage / "in" / f"{job}{source.suffix.lower()}")
        cfg = dict(plan.get('cif_conversion_config') or {})
        if spin_off:
            cfg.update(is_spin_polarized=False, spin_polarized=False)
        (stage / "cif_config.json").write_text(json.dumps(cfg, indent=2))
        local_script_path = self.work_dir / "NewCifToD12.py"
        script_path = local_script_path if local_script_path.exists() else \
            Path(__file__).parent.parent.parent / "Crystal_d12" / "NewCifToD12.py"
        cmd = [sys.executable, str(script_path), "--batch", "--options_file", str(stage / "cif_config.json"),
               "--cif_dir", str(stage / "in"), "--output_dir", str(stage / "out")]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                                    env=dict(os.environ, **{names.STAGE_ENV: "1"}))
        except subprocess.TimeoutExpired:
            ui.err(f"    {job}: the conversion timed out after 5 minutes")
            return None
        decks = sorted((stage / "out").rglob("*.d12"), key=str)
        if result.returncode != 0 or not decks:
            ui.err(f"    {job}: no deck was written (exit {result.returncode}) {result.stderr[-400:]}")
            return None
        dest = folder / f"{job}.d12"
        shutil.copyfile(decks[0], dest)
        shutil.rmtree(stage, ignore_errors=True)
        return dest

    def _first_step_orderings(self, plan: Dict[str, Any], workflow_id: str) -> List[str]:
        """The first step of every structure ``plan["magnetic"]`` lists (MAG-SPEC §12.3): its study in
        ``step_001_<TYPE>/<run name>/``; a branched structure gets one folder and one job per ordering, named as
        the engine names a branch child, the pointer written before its input, the row through the existing
        calls with ``frame_branch`` and the display copy ``magnetic``; a structure with one entry runs unbranched
        where the flat path puts it. A row of this workflow, material, step and branch is never made twice.
        Returns the submitted job ids."""
        from mace.core.run import DEFAULT_CODE
        from mace.magnetic import study
        from mace.magnetic import workflow as mag_wf
        structs = (plan.get('magnetic') or {}).get('structures') or {}
        first = plan['workflow_sequence'][0]
        step_dir = self.outputs_dir / workflow_id / f"step_001_{first}"
        step_dir.mkdir(parents=True, exist_ok=True)
        code_step = self._code_first_step(plan)
        self._workflow_db(workflow_id)
        submitted: List[str] = []
        for name, s in structs.items():
            try:
                data = self._ordering_study(plan, name, s, step_dir, code_step[0] if code_step else DEFAULT_CODE)
            except (study.Refused, mag_wf.Refused, OSError, ValueError, KeyError) as e:
                ui.err(f"  {name}: {e}")
                self._did_not_start(s.get('source'), str(e))
                continue
            study_file = step_dir / name / study.STUDY_FILE
            many = mag_wf.branched(s)
            for key, oid in (s.get('branches') or {}).items():
                i = int(key) if many else None
                entry = next((o for o in data.get('orderings') or [] if o.get('id') == oid), None)
                if entry is None:
                    ui.err(f"  {name}: the study lists no ordering {oid}")
                    self._did_not_start(s.get('source'), mag_wf.NOT_WRITTEN)
                    continue
                if self._first_row(workflow_id, name, first, i) is not None:
                    continue
                nm = not entry.get('structure')
                src = mag_wf.nm_source(s, data) if nm else study_file.parent / entry['structure']
                if src is None:
                    why = mag_wf.NO_NM_SOURCE.format(name=name, file=(data.get('source') or {}).get('file'))
                    ui.err(f"  {why}")
                    self._did_not_start(s.get('source'), why)
                    continue

                def point(folder, entry=entry):
                    study.point(folder, data, entry, study_file=os.path.relpath(study_file, folder))
                if code_step is None:
                    job = mag_wf.branch_job(name, first, i) if many else name
                    folder = step_dir / job
                    folder.mkdir(parents=True, exist_ok=True)
                    point(folder)
                    deck = self._convert_ordering(plan, workflow_id, Path(src), job, folder, nm)
                    if deck is None:
                        self._did_not_start(s.get('source'), mag_wf.NOT_WRITTEN)
                        continue
                    job_id = self.submit_workflow_calculation(deck, first, name, workflow_id, 1, folder,
                                                              job_name=job if many else None)
                    calc_ids = [self._row_of_input(deck)]
                else:
                    code, kind, label, cfg = code_step
                    try:
                        folder, inputs = mag_wf.code_input(code, kind, cfg.get('options'), Path(src), step_dir,
                                                           material=name, tag=f"f{i}" if many else None,
                                                           spin_off=nm, before=point)
                    except Exception as e:  # boundary: the code's own refusal of this ordering's input
                        ui.err(f"  {name} {oid}: {e}")
                        self._did_not_start(s.get('source'), mag_wf.NOT_WRITTEN)
                        continue
                    calc_ids = self._submit_code_inputs(plan, workflow_id, first, 1, inputs)
                    job_id = calc_ids[0] if calc_ids else None
                    job = folder.name
                for calc_id in [c for c in calc_ids if c]:
                    extra = {"magnetic": mag_wf.display(data, entry)}
                    if many:
                        extra["frame_branch"] = i
                    self.db.update_calculation_settings(calc_id, extra, merge=True)
                if job_id:
                    submitted.append(str(job_id))
                    self.submitted.append((job, str(job_id)))
                    ui.ok(f"  Submitted {job} ({name} {oid}): {job_id}")
        return submitted

    def _row_of_input(self, input_file: Path) -> Optional[str]:
        with self.db._get_connection() as conn:
            hit = conn.execute("SELECT calc_id FROM calculations WHERE input_file = ? ORDER BY created_at DESC "
                               "LIMIT 1", (str(input_file),)).fetchone()
        return hit[0] if hit else None

    def _carry_input(self, plan: Dict[str, Any], material_id: str, calc_dir: Path) -> None:
        """An unbranched ``.mcif`` input a magnetic study knows keeps its study link in its first-step folder
        (``study.carry`` from the input's own path: the staged copy has lost its folder). Imports
        ``mace.magnetic`` only when a study file or a pointer file is beside the input."""
        from mace.core import names
        input_names = plan.get('input_names') or {}
        for f in (plan.get('input_files') or {}).get('cif') or []:
            f = Path(f)
            if f.suffix.lower() != ".mcif":
                continue
            run = names.run_name(input_names, f) if input_names else self.create_material_id_from_file(f)
            if run != material_id:
                continue
            if not ((f.parent.parent / "magnetic_orderings.json").exists()
                    or (f.parent / "magnetic_ordering.json").exists()):
                return
            from mace.magnetic import study
            try:
                study.carry(f.resolve(), calc_dir)
            except OSError as e:
                ui.warn(f"  {material_id}: the magnetic study link was not written: {e}")
            return

    def _execute_step_as_arrays(self, plan: Dict[str, Any], workflow_id: str, calc_type: str,
                                step_num: int, d12_files: List[Path], step_dir: Path,
                                max_running: Optional[int] = None) -> List[str]:
        """execute_step for the first wave of a plan with job_arrays set.

        Every material gets the folder, database row, metadata file and job
        script execute_step gives it; the scripts are then submitted as
        SLURM job arrays (one per resource request, see
        mace/submission/job_array.py): held, the rows written in one
        transaction, then released. A material whose request no other has,
        or whose generator submits its own script, is submitted exactly as
        execute_step submits it.
        """
        from mace.submission import job_array
        from mace.submission.generator_run import is_script_generator, run_script_generator
        submitted_jobs: List[str] = []
        existing_materials: List[str] = []
        members, singles_pre = [], []
        for d12_file in d12_files:
            base_material_id = self.create_material_id_from_file(d12_file)
            material_id = (self._planned_name(plan, d12_file)
                           or self.make_unique_material_id(base_material_id, d12_file, existing_materials))
            existing_materials.append(material_id)
            if material_id != base_material_id:
                ui.info(f"  Note: Using unique ID '{material_id}' for duplicate material "
                        f"'{base_material_id}'")
            calc_dir = step_dir / material_id
            calc_dir.mkdir(exist_ok=True)
            calc_d12_file = calc_dir / f"{material_id}.d12"
            if not calc_d12_file.exists():
                shutil.copy2(str(d12_file), str(calc_d12_file))
            self._carry_input(plan, material_id, calc_dir)
            ui.info(f"  Preparing {material_id} for a job array...")
            calc_id, script_file = self._create_workflow_calculation(
                calc_d12_file, calc_type, material_id, workflow_id, step_num, calc_dir)
            prep = (calc_id, material_id, calc_dir, calc_d12_file)
            try:
                script_content = script_file.read_text(errors='replace')
            except OSError:
                singles_pre.append(prep)
                continue
            if not is_script_generator(script_content):
                # A ready-made SLURM script (a plan's source_script can be
                # one): submit_slurm_job hands it to sbatch as it is, so it is
                # never run here either; it is the task's script itself.
                members.append(job_array.ArrayMember(dir=calc_dir, job=script_file.stem,
                                                     script=script_file, calc_id=calc_id,
                                                     data={'prep': prep}))
                continue
            env, marker = job_array.sbatch_shim()
            try:
                result = run_script_generator(script_file, script_file.stem, calc_dir, env=env)
                kind, value = job_array.generator_outcome(result, marker)
            finally:
                job_array.cleanup_shim(marker)
            if kind == 'submitted':
                self.db.update_calculation_status(calc_id, 'submitted', slurm_job_id=value,
                                                  output_file=str(calc_dir / f"{material_id}.out"))
                submitted_jobs.append(value)
                self.submitted.append((material_id, str(value)))
                ui.ok(f"  Submitted {material_id}: Job ID {value} (its job script generator "
                      f"submitted it itself)")
            elif kind == 'generated' and result.returncode == 0 and script_file.exists():
                members.append(job_array.ArrayMember(dir=calc_dir, job=script_file.stem,
                                                     script=script_file, calc_id=calc_id,
                                                     data={'prep': prep}))
            else:
                singles_pre.append(prep)

        def fail(preps, why):
            for calc_id, material_id, _, _ in preps:
                self.db.update_calculation_status(calc_id, 'failed',
                                                  error_message=f"SLURM submission failed: {why}")
                ui.err(f"  Failed to submit {material_id}")

        try:
            arrays, singles = job_array.plan_groups(members)
            prepared = job_array.prepare_arrays(arrays, step_dir, calc_type.lower(),
                                                max_running) if arrays else []
        except job_array.ArrayRefusal as e:
            ui.err(f"Error: {e}")
            fail([m.data['prep'] for m in members] + singles_pre, str(e))
            return submitted_jobs

        def record_rows(subs):
            rows = []
            for p in subs:
                for i, m in enumerate(p.members):
                    calc_id, material_id, calc_dir, _ = m.data['prep']
                    rows.append({'calc_id': calc_id, 'slurm_job_id': p.task_id(i),
                                 'job_script': str(m.script),
                                 'output_file': str(calc_dir / f"{material_id}.out"),
                                 'slurm_array': {'array_job_id': p.array_job_id, 'task': i,
                                                 'tag': p.tag,
                                                 'array_dir': str(p.array_dir.resolve())}})
            self.db.update_array_rows(rows)

        def hold_overflow(rest, reason='budget'):
            # tasks the queue budget has no room for: held rows, each with
            # its own job script, which a queue drain submits as a single job
            for m in rest:
                calc_id, material_id, calc_dir, _ = m.data['prep']
                budget.hold_row(budget.RowRef(str(Path(self.db.db_path).resolve()), calc_id,
                                              {'output_file': str(calc_dir / f"{material_id}.out")}),
                                reason, ['sbatch'] + [str(Path(m.script).resolve())],
                                Path(calc_dir).resolve())
                self._held.append(material_id)
                ui.info(f"  Held {material_id}: submitted as queue slots free up")

        try:
            subs = job_array.submit_prepared(prepared, record_rows, on_overflow=hold_overflow) \
                if prepared else []
        except (job_array.ArrayRefusal, job_array.ArraySubmitError) as e:
            ui.err(f"Error: {e}")
            fail([m.data['prep'] for m in members] + singles_pre, str(e))
            return submitted_jobs
        for p in subs:
            for i, m in enumerate(p.members):
                submitted_jobs.append(p.task_id(i))
                self.submitted.append((m.data['prep'][1], str(p.task_id(i))))
                ui.ok(f"  Submitted {m.data['prep'][1]}: Job ID {p.task_id(i)}")
        for m, reason in singles:
            calc_id, material_id, calc_dir, _ = m.data['prep']
            ui.info(f"  {material_id}: {reason}")
            budget.clear_last()
            with budget.row(self.db.db_path, calc_id, output_file=str(calc_dir / f"{material_id}.out")):
                job_id = self._sbatch_in(calc_dir, m.script.name)
            if not job_id and (budget.last_outcome() or budget.Outcome('failed')).held:
                self._held.append(material_id)
                ui.info(f"  Held {material_id}: submitted as queue slots free up")
                continue
            if job_id:
                self.db.update_calculation_status(calc_id, 'submitted', slurm_job_id=job_id,
                                                  output_file=str(calc_dir / f"{material_id}.out"))
                submitted_jobs.append(job_id)
                self.submitted.append((material_id, str(job_id)))
                ui.ok(f"  Submitted {material_id}: Job ID {job_id}")
            else:
                fail([m.data['prep']], "sbatch refused it")
        for calc_id, material_id, calc_dir, calc_d12_file in singles_pre:
            # exactly as execute_step submits it: the generator again, then sbatch
            script_file = self.generate_individual_slurm_script(
                calc_d12_file, calc_type, material_id, calc_dir, workflow_id, step_num)
            budget.clear_last()
            with budget.row(self.db.db_path, calc_id, output_file=str(calc_dir / f"{material_id}.out")):
                job_id = self.submit_slurm_job(script_file, calc_dir)
            if not job_id and (budget.last_outcome() or budget.Outcome('failed')).held:
                self._held.append(material_id)
                ui.info(f"  Held {material_id}: submitted as queue slots free up")
                continue
            if job_id:
                self.db.update_calculation_status(calc_id, 'submitted', slurm_job_id=job_id,
                                                  output_file=str(calc_dir / f"{material_id}.out"))
                submitted_jobs.append(job_id)
                self.submitted.append((material_id, str(job_id)))
                ui.ok(f"  Submitted {material_id}: Job ID {job_id}")
            else:
                fail([(calc_id, material_id, calc_dir, calc_d12_file)], "sbatch refused it")
        job_array.summarize(subs, singles, max_running, say=ui.info)
        return submitted_jobs

    def _sbatch_in(self, calc_dir: Path, script_name: str) -> Optional[str]:
        """sbatch <script> from its directory, as submit_slurm_job does."""
        original_cwd = os.getcwd()
        try:
            os.chdir(calc_dir)
            from mace.queue.manager import scheduler_submit       # the site's backend (P5-I; slurm: budget.sbatch)
            outcome = scheduler_submit(['sbatch', script_name], calc_dir)   # _note_submission() inside
            if outcome.submitted:
                return outcome.job_id
            if not outcome.held:
                ui.err(f"SLURM submission failed: {outcome.message}")
        finally:
            os.chdir(original_cwd)
        return None

    def _create_workflow_calculation(self, d12_file: Path, calc_type: str, material_id: str,
                                     workflow_id: str, step_num: int, calc_dir: Path,
                                     job_name: Optional[str] = None):
        """The database row, metadata file and job script generator of
        submit_workflow_calculation, without the submission.
        Returns (calc_id, script_file)."""
        if self.db is None:
            if hasattr(self, 'isolation_mode') and self.isolation_mode == 'isolated':
                context_dir = self.work_dir / f".mace_context_{workflow_id}"
                if context_dir.exists():
                    self.db_path = str(context_dir / "materials.db")
                    self.db = MaterialDatabase(self.db_path, auto_initialize=True)
                else:
                    raise RuntimeError(f"Context directory not found: {context_dir}")
            else:
                self.db = MaterialDatabase(self.db_path, auto_initialize=True)
        calc_id = self.db.create_calculation(
            material_id=material_id, calc_type=calc_type, calc_subtype=None,
            input_file=str(d12_file), work_dir=str(calc_dir),
            settings={"workflow_id": workflow_id, "workflow_step": step_num,
                      "workflow_calc_type": calc_type})
        metadata = {'workflow_id': workflow_id, 'step_num': step_num, 'calc_type': calc_type,
                    'material_id': material_id, 'calc_id': calc_id}
        with open(calc_dir / '.workflow_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        script_file = self.generate_individual_slurm_script(
            d12_file, calc_type, material_id, calc_dir, workflow_id, step_num, job_name=job_name)
        return calc_id, script_file

    def submit_workflow_calculation(self, d12_file: Path, calc_type: str, material_id: str,
                                   workflow_id: str, step_num: int, calc_dir: Path,
                                   job_name: Optional[str] = None) -> str:
        """Submit calculation using workflow-specific directory structure and database tracking. ``job_name``:
        the job's own name where it is not the material id (an ordering's branch, ``NiO_sp_f2``): its script,
        job, output and scratch folder are named by it; the row and the metadata keep the material."""
        job = job_name or material_id
        # Ensure database is initialized
        if self.db is None:
            # Initialize database if not already done (happens when default path was used)
            # In isolation mode, the context should have created the database by now
            if hasattr(self, 'isolation_mode') and self.isolation_mode == 'isolated':
                # In isolated mode, use the context database path
                context_dir = self.work_dir / f".mace_context_{workflow_id}"
                if context_dir.exists():
                    self.db_path = str(context_dir / "materials.db")
                    self.db = MaterialDatabase(self.db_path, auto_initialize=True)
                else:
                    raise RuntimeError(f"Context directory not found: {context_dir}")
            else:
                # In shared mode, create the default database
                self.db = MaterialDatabase(self.db_path, auto_initialize=True)
        
        # Create calculation record in database first
        calc_id = self.db.create_calculation(
            material_id=material_id,
            calc_type=calc_type,
            calc_subtype=None,
            input_file=str(d12_file),
            work_dir=str(calc_dir),
            settings={
                "workflow_id": workflow_id,
                "workflow_step": step_num,
                "workflow_calc_type": calc_type
            }
        )
        
        
        # Create workflow metadata file for callback tracking
        metadata = {
            'workflow_id': workflow_id,
            'step_num': step_num,
            'calc_type': calc_type,
            'material_id': material_id,
            'calc_id': calc_id
        }
        metadata_file = calc_dir / '.workflow_metadata.json'
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        # Generate SLURM script in the calculation directory
        script_file = self.generate_individual_slurm_script(
            d12_file, calc_type, material_id, calc_dir, workflow_id, step_num, job_name=job_name
        )
        
        # Submit job (through the user-wide queue budget: a job that does not
        # fit leaves the row held, and a queue drain submits it later)
        budget.clear_last()
        with budget.row(self.db.db_path, calc_id, output_file=str(calc_dir / f"{job}.out")):
            job_id = self.submit_slurm_job(script_file, calc_dir)
        
        if job_id:
            # Update calculation with SLURM job ID
            self.db.update_calculation_status(
                calc_id, 'submitted', 
                slurm_job_id=job_id,
                output_file=str(calc_dir / f"{job}.out")
            )
            return job_id
        outcome = budget.last_outcome()
        if outcome is not None and outcome.held:
            self._held.append(material_id)
            return None
        # Mark as failed, with SLURM's own message
        msg = f"SLURM submission failed: {outcome.message}" if outcome and outcome.message \
            else "SLURM submission failed"
        self.db.update_calculation_status(calc_id, 'failed', error_message=msg)
        return None
            
    def generate_individual_slurm_script(self, d12_file: Path, calc_type: str, 
                                       material_id: str, calc_dir: Path, 
                                       workflow_id: str, step_num: int,
                                       job_name: Optional[str] = None) -> Path:
        """Generate individual SLURM script for workflow calculation (``<job_name or material_id>.sh``)"""
        # Look for template scripts - first try workflow_scripts, then fallback to Job_Scripts
        scripts_dir = self.work_dir / "workflow_scripts"
        job_scripts_dir = TEMPLATE_DIR  # the shipped generators (mace/submission)
        
        # Determine template names
        base_type = calc_type.rstrip('0123456789')  # Remove trailing numbers
        
        if calc_type == 'OPT2' or base_type == 'OPT':
            specific_template = f"submitcrystal23_opt_{step_num}.sh"
            generic_template = "submitcrystal23.sh"
        elif base_type in ['SP', 'FREQ', 'ELASTIC', 'EOS', 'QHA', 'CPHF']:
            specific_template = f"submitcrystal23_{base_type.lower()}_{step_num}.sh"
            generic_template = "submitcrystal23.sh"
        elif base_type in self._plan_d3_types():
            # All D3 property calculations use the same template
            specific_template = f"submit_prop_{calc_type.lower()}_{step_num}.sh"
            generic_template = "submit_prop.sh"
        else:
            specific_template = f"submit_{calc_type.lower()}_{step_num}.sh"
            generic_template = "submitcrystal23.sh"
            
        # Try to find the template script
        template_script = None
        
        # First try specific template in workflow_scripts
        if scripts_dir.exists():
            specific_path = scripts_dir / specific_template
            if specific_path.exists():
                template_script = specific_path
        
        # If not found, try generic template in Job_Scripts
        if not template_script:
            generic_path = job_scripts_dir / generic_template
            if generic_path.exists():
                template_script = generic_path
        
        if not template_script or not template_script.exists():
            raise FileNotFoundError(f"Template script not found. Looked for {specific_template} in {scripts_dir} and {generic_template} in {job_scripts_dir}")
            
        # Read and customize template
        with open(template_script, 'r') as f:
            template_content = f.read()
            
        # Customize for this specific calculation
        script_content = self.customize_workflow_slurm_script(
            template_content, d12_file, calc_type, material_id, 
            calc_dir, workflow_id, step_num, job_name=job_name
        )
        
        # Write individual script
        script_file = calc_dir / f"{job_name or material_id}.sh"
        with open(script_file, 'w') as f:
            f.write(script_content)
            
        script_file.chmod(0o755)
        return script_file
        
    def customize_workflow_slurm_script(self, template_content: str, d12_file: Path,
                                      calc_type: str, material_id: str, calc_dir: Path,
                                      workflow_id: str, step_num: int, job_name: Optional[str] = None) -> str:
        """Customize SLURM script for workflow calculation; ``job_name`` (default: the material id) names the job,
        its output, its scratch folder and its files (two branches of one material never share a scratch folder)"""
        script_content = template_content
        material_id = job_name or material_id
        
        # Replace job name
        script_content = script_content.replace(
            f'--job-name={calc_type.lower()}',
            f'--job-name={material_id}_{calc_type.lower()}'
        )
        
        # Replace output file
        script_content = script_content.replace(
            f'--output={calc_type.lower()}.o%j',
            f'--output={material_id}_{calc_type.lower()}.o%j'
        )
        
        # Set working directory to our calculation directory
        script_content = script_content.replace(
            'cd ${SLURM_SUBMIT_DIR}',
            f'cd {calc_dir}'
        )
        
        # Set up scratch directory
        scratch_dir = f"$SCRATCH/{workflow_id}/step_{step_num:03d}_{calc_type}/{material_id}"
        script_content = script_content.replace(
            'export scratch=$SCRATCH/crys23',
            f'export scratch={scratch_dir}'
        )
        script_content = script_content.replace(
            'export scratch=$SCRATCH/crys23/prop',
            f'export scratch={scratch_dir}'
        )
        
        # Add workflow context environment variables
        # Find the line with module loads and add after it
        module_pattern = r'(module\s+load[^\n]+\n)'
        context_dir = str(self.work_dir / f".mace_context_{workflow_id}")
        
        # Create the export statements
        context_exports = (
            '\n# Workflow context for queue manager callback\n'
            f'export MACE_WORKFLOW_ID="{workflow_id}"\n'
            f'export MACE_CONTEXT_DIR="{context_dir}"\n'
            f'export MACE_ISOLATION_MODE="isolated"\n\n'
        )
        
        if re.search(module_pattern, script_content):
            # Add after last module load
            script_content = re.sub(
                r'((?:module\s+load[^\n]+\n)+)',
                r'\1' + context_exports,
                script_content
            )
        else:
            # If no module loads found, add after shebang
            script_content = script_content.replace(
                '#!/bin/bash\n',
                '#!/bin/bash\n' + context_exports
            )
        
        # Replace file references
        script_content = script_content.replace('$1', material_id)
        
        # Fix the queue manager path for workflow structure
        # From material directory: ~/test/workflow_outputs/workflow_ID/step_XXX_TYPE/material_name/
        # To base directory: ~/test/ (4 levels up: ../../../../)
        #
        # Path breakdown:
        # 1. material_name/ → step_XXX_TYPE/ (1 level: ../)
        # 2. step_XXX_TYPE/ → workflow_ID/ (2 levels: ../../)  
        # 3. workflow_ID/ → workflow_outputs/ (3 levels: ../../../)
        # 4. workflow_outputs/ → test/ (4 levels: ../../../../)
        
        # The workflow templates already have correct multi-location callback logic
        # Add max-recovery-attempts parameter if not already present
        if '--max-recovery-attempts' not in script_content:
            script_content = script_content.replace(
                '--callback-mode completion',
                '--callback-mode completion --max-recovery-attempts 3'
            )
        
        return script_content
        
    def customize_slurm_script(self, template_content: str, workflow_id: str, 
                              calc_type: str, step_num: int, material_name: str, 
                              calc_dir: Path) -> str:
        """Customize SLURM script template for specific calculation"""
        
        # Define scratch directory structure for workflow isolation
        # Set scratch to parent directory so that mkdir -p $scratch/$JOB works correctly
        if calc_type in ['BAND', 'DOSS']:
            scratch_base_dir = f"$SCRATCH/{workflow_id}/step_{step_num:03d}_{calc_type}"
        else:
            scratch_base_dir = f"$SCRATCH/{workflow_id}/step_{step_num:03d}_{calc_type}"
        
        # Replace placeholders in template following the existing pattern
        script_content = template_content
        
        # Replace $1 placeholders with material name
        script_content = script_content.replace('$1', material_name)
        
        # Add workflow context environment variables for queue manager context detection
        # Since these are script generators, we need to add echo commands
        context_export_commands = f'''echo '# Workflow context for queue manager' >> $1.sh
echo 'export MACE_WORKFLOW_ID="{workflow_id}"' >> $1.sh
echo 'export MACE_CONTEXT_DIR="{self.work_dir}/.mace_context_{workflow_id}"' >> $1.sh
echo 'export MACE_ISOLATION_MODE="{getattr(self, 'isolation_mode', 'isolated')}"' >> $1.sh
'''
        
        # For script generators, insert after the echo 'export JOB=' line
        if "echo 'export JOB=" in script_content:
            lines = script_content.split('\n')
            for i, line in enumerate(lines):
                if "echo 'export JOB=" in line:
                    # Insert context export echo commands after this line
                    lines.insert(i + 1, context_export_commands)
                    script_content = '\n'.join(lines)
                    break
        # For direct scripts (non-generators), use the original approach
        elif 'export JOB=' in script_content and 'echo' not in script_content:
            context_exports = f'''
# Workflow context for queue manager
export MACE_WORKFLOW_ID="{workflow_id}"
export MACE_CONTEXT_DIR="{self.work_dir}/.mace_context_{workflow_id}"
export MACE_ISOLATION_MODE="{getattr(self, 'isolation_mode', 'isolated')}"
'''
            lines = script_content.split('\n')
            for i, line in enumerate(lines):
                if line.strip().startswith('export JOB='):
                    lines.insert(i + 1, context_exports)
                    script_content = '\n'.join(lines)
                    break
        
        # Update scratch directory paths to use base directory
        # This preserves the original template pattern of mkdir -p $scratch/$JOB
        # where $JOB will be the material_name, creating the full path
        script_content = script_content.replace(
            'export scratch=$SCRATCH/crys23',
            f'export scratch={scratch_base_dir}'
        )
        script_content = script_content.replace(
            'export scratch=$SCRATCH/crys23/prop',
            f'export scratch={scratch_base_dir}'
        )
        
        # Add Python module loading for the callback scripts
        # Find the line with "module load CRYSTAL" and add Python module after it
        # Note: Python module loading is already in the base template, no need to add it again
        
        # Fix callback mechanism - check multiple possible locations for queue managers
        enhanced_callback = '''# ADDED: Auto-submit new jobs when this one completes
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
    
    # Check if we're in a workflow context by looking for the context directory
    if [ ! -z "$MACE_CONTEXT_DIR" ] && [ -d "$MACE_CONTEXT_DIR" ]; then
        # In workflow context - pass the context database path
        CONTEXT_DB="$MACE_CONTEXT_DIR/materials.db"
        if [ -f "$CONTEXT_DB" ]; then
            echo "Using workflow context database: $CONTEXT_DB"
            python "$QUEUE_MANAGER" --max-jobs 250 --reserve 30 --max-submit 5 --callback-mode completion --max-recovery-attempts 3 --db-path "$CONTEXT_DB"
        else
            echo "Warning: Context database not found at $CONTEXT_DB, using default"
            python "$QUEUE_MANAGER" --max-jobs 250 --reserve 30 --max-submit 5 --callback-mode completion --max-recovery-attempts 3
        fi
    else
        # Not in workflow context - use default behavior
        python "$QUEUE_MANAGER" --max-jobs 250 --reserve 30 --max-submit 5 --callback-mode completion --max-recovery-attempts 3
    fi
else
    echo "Warning: Queue manager not found. Checked:"
    echo "  - \\$MACE_HOME/mace/queue/manager.py"
    echo "  - Various relative paths from $DIR"
    echo "  Workflow progression may not continue automatically"
fi'''
        
        # Replace the existing callback section - handle both old and new formats
        import re
        
        # Check if this is a template script that generates another script
        if "echo" in script_content and ">> $1.sh" in script_content:
            # This is a template script like submitcrystal23.sh
            # We need to replace the callback line with proper echo commands
            
            # Convert our enhanced callback to echo format
            echo_callback_lines = []
            for line in enhanced_callback.strip().split('\n'):
                if line.strip():  # Skip empty lines
                    # Escape special characters for echo
                    escaped_line = line.replace('$', '\\$').replace('"', '\\"').replace('`', '\\`')
                    echo_callback_lines.append(f"echo '{escaped_line}' >> $1.sh")
            
            enhanced_callback_echo = '\n'.join(echo_callback_lines)
            
            # Pattern for the original callback in template format
            callback_pattern = r"echo '# ADDED: Auto-submit new jobs when this one completes.*?enhanced_queue_manager\.py.*?' >> \$1\.sh"
            if re.search(callback_pattern, script_content, flags=re.DOTALL):
                script_content = re.sub(callback_pattern, enhanced_callback_echo, script_content, flags=re.DOTALL)
            else:
                # Try simpler pattern without echo
                callback_pattern2 = r"# ADDED: Auto-submit new jobs when this one completes.*?enhanced_queue_manager\.py.*"
                if re.search(callback_pattern2, script_content, flags=re.DOTALL):
                    # Replace with echo version
                    script_content = re.sub(callback_pattern2, enhanced_callback_echo, script_content, flags=re.DOTALL)
        else:
            # This is a regular script, not a template
            # First try the pattern with 'fi' at the end (for scripts that already have if-else logic)
            callback_pattern1 = r'# ADDED: Auto-submit new jobs when this one completes.*?fi'
            if re.search(callback_pattern1, script_content, flags=re.DOTALL):
                script_content = re.sub(callback_pattern1, enhanced_callback, script_content, flags=re.DOTALL)
            else:
                # Try simpler pattern
                callback_pattern2 = r"cd \$DIR\s*\n\s*enhanced_queue_manager\.py.*"
                if re.search(callback_pattern2, script_content):
                    script_content = re.sub(callback_pattern2, enhanced_callback.strip(), script_content)
        
        # Add workflow metadata as comments at the top
        metadata_lines = [
            f"# Generated by CRYSTAL Workflow Manager",
            f"# Workflow ID: {workflow_id}",
            f"# Calculation Type: {calc_type}",
            f"# Step: {step_num}",
            f"# Material: {material_name}",
            f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            ""
        ]
        
        # Insert metadata after shebang line
        lines = script_content.split('\n')
        if lines[0].startswith('#!/bin/bash'):
            lines = [lines[0]] + metadata_lines + lines[1:]
        else:
            lines = metadata_lines + lines
            
        return '\n'.join(lines)
        
    def submit_slurm_job(self, script_file: Path, calc_dir: Path) -> Optional[str]:
        """Submit SLURM job and return job ID"""
        try:
            # Change to calculation directory
            original_cwd = os.getcwd()
            os.chdir(calc_dir)
            
            # Check if this is a script generator (template) or actual SLURM script
            job_name = script_file.stem
            
            # Check if the script contains script generation logic
            with open(script_file, 'r') as f:
                script_content = f.read()
            
            from mace.submission.generator_run import is_script_generator, run_script_generator
            if is_script_generator(script_content):
                # A script generator: it writes <job_name>.sh, which is this
                # very file, so it runs from a separate copy.
                ui.info(f"  Running script generator locally: {script_file.name}")
                here = os.getcwd()
                result = budget.run_generator(
                    lambda env: run_script_generator(script_file.name, job_name, here, env=env), here)
                
                if result.returncode == 0:
                    if 'Submitted batch job' in result.stdout:      # the template ran sbatch itself
                        _note_submission()
                    # Extract job ID from sbatch output (the template runs sbatch at the end)
                    output_lines = result.stdout.strip().split('\n')
                    for line in output_lines:
                        if 'Submitted batch job' in line:
                            job_id = line.split()[-1]
                            return job_id
                    
                    # Maybe the template just generated the script but didn't submit it
                    # Look for generated script and submit it manually
                    generated_script = calc_dir / f"{job_name}.sh"
                    if generated_script.exists():
                        ui.info(f"  Found generated script: {generated_script.name}")
                        from mace.queue.manager import scheduler_submit   # the site's backend (P5-I)
                        outcome = scheduler_submit(['sbatch', generated_script.name], calc_dir)  # _note_submission()
                        if outcome.submitted:
                            return outcome.job_id
                        if not outcome.held:
                            ui.err(f"SLURM submission failed: {outcome.message}")
                else:
                    ui.err(f"Error running script generator: {result.stderr}")
                    
            else:
                # This is a regular SLURM script - submit directly
                ui.info(f"  Submitting SLURM script directly: {script_file.name}")
                from mace.queue.manager import scheduler_submit       # the site's backend (P5-I)
                outcome = scheduler_submit(['sbatch', script_file.name], calc_dir)   # _note_submission() inside
                if outcome.submitted:
                    return outcome.job_id
                if not outcome.held:
                    ui.err(f"SLURM submission failed: {outcome.message}")

        except Exception as e:
            ui.err(f"Error submitting job: {e}")

        finally:
            os.chdir(original_cwd)
            
        return None
        
    def _picked_cif_dir(self, plan: Dict[str, Any], workflow_id: str) -> Path:
        """The folder NewCifToD12 converts: the plan's input directory when
        its CIFs are exactly the plan's ``input_files.cif``, else a staged
        copy of only those files (a spec or the GUI builder picked a subset:
        the others are not converted or submitted). The converter reads every
        ``*.cif`` and ``*.mcif`` there and names a deck by its file's stem, so
        the folder is used only when its ``.cif`` and ``.mcif`` files (suffix
        compared without case) are the listed ones, each listed suffix is in
        lower case and no two inputs share a name; otherwise each file is
        staged as ``<run name><suffix in lower case>`` (``input_names``)."""
        from mace.core import names
        input_dir = Path(plan['input_directory'])
        listed = [Path(f) for f in ((plan.get('input_files') or {}).get('cif') or [])]
        if not listed:
            return input_dir
        input_names = plan.get('input_names') or {}
        try:
            in_folder = {p.resolve() for p in input_dir.iterdir()
                         if p.is_file() and p.suffix.lower() in ('.cif', '.mcif')}
        except OSError:
            in_folder = set()
        # a listed path as it is when it is absolute or found from the working folder (the quick start lists
        # them as found there: cifs/a.cif for --cif-dir ./cifs), else a bare name in the input directory
        picked = [f if (f.is_absolute() or f.exists()) else input_dir / f for f in listed]
        missing = [f for f, p in zip(listed, picked) if not p.is_file()]
        if missing:
            raise PlanInputMissing(f"{', '.join(str(f) for f in missing)} "
                                   f"{'is' if len(missing) == 1 else 'are'} not in {input_dir} (the plan lists "
                                   f"{'it' if len(missing) == 1 else 'them'})")
        if not input_names and all(p.suffix in ('.cif', '.mcif') for p in picked) \
                and {p.resolve() for p in picked} == in_folder:
            return input_dir
        staged = self.temp_dir / f"{workflow_id}_cifs"
        if staged.exists():
            shutil.rmtree(staged)
        staged.mkdir(parents=True)
        for f in picked:
            stem = names.run_name(input_names, f) if input_names else f.stem
            shutil.copy2(f, staged / f"{stem}{f.suffix.lower()}")
        ui.info(f"    Converting the {len(picked)} picked CIF(s) of {input_dir}")
        return staged

    def convert_cifs_with_config(self, plan: Dict[str, Any], workflow_id: str):
        """Convert CIF files using saved configuration"""
        cif_config = plan.get('cif_conversion_config')
        if not cif_config:
            raise ValueError("CIF conversion config not found in plan")
            
        workflow_dir = self.outputs_dir / workflow_id
        
        # Determine first calculation type from workflow sequence
        first_calc_type = plan.get('workflow_sequence', ['OPT'])[0]
        cif_output_dir = workflow_dir / f"step_001_{first_calc_type}"
        cif_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save CIF config for this workflow
        cif_config_file = self.temp_dir / f"{workflow_id}_cif_config.json"
        with open(cif_config_file, 'w') as f:
            json.dump(cif_config, f, indent=2)
            
        # Run NewCifToD12.py in batch mode
        # Check for local copy first
        local_script_path = self.work_dir / "NewCifToD12.py"
        if local_script_path.exists():
            script_path = local_script_path
        else:
            script_path = Path(__file__).parent.parent.parent / "Crystal_d12" / "NewCifToD12.py"
        
        cif_dir = self._picked_cif_dir(plan, workflow_id)
        conversion_cmd = [
            sys.executable, str(script_path),
            "--batch",
            "--options_file", str(cif_config_file),
            "--cif_dir", str(cif_dir),
            "--output_dir", str(cif_output_dir)
        ]
        
        ui.info(f"    Running: {' '.join(conversion_cmd)}")
        ui.info(f"    Working directory: {os.getcwd()}")
        ui.info(f"    Script path exists: {script_path.exists()}")
        ui.info(f"    Config file exists: {cif_config_file.exists()}")
        ui.info(f"    Input directory exists: {Path(plan['input_directory']).exists()}")
        
        # Add timeout to prevent hanging
        # (the step folder is one MACE writes for itself: the converter keeps no name record there)
        from mace.core import names
        try:
            result = subprocess.run(conversion_cmd, capture_output=True, text=True, timeout=300,  # 5 minute timeout
                                    env=dict(os.environ, **{names.STAGE_ENV: "1"}))
        except subprocess.TimeoutExpired:
            ui.err("    CIF conversion timed out after 5 minutes")
            raise RuntimeError("CIF conversion timed out")

        ui.info(f"    Return code: {result.returncode}")
        if result.stdout:
            ui.info(f"    STDOUT: {result.stdout}")
        if result.stderr:
            ui.info(f"    STDERR: {result.stderr}")

        if result.returncode != 0:
            ui.err(f"CIF conversion failed:")
            raise RuntimeError("CIF conversion failed")

        ui.ok(f"    CIF conversion completed. Files in: {cif_output_dir}")
        
        # Update plan with generated D12 files
        generated_d12s = sorted(cif_output_dir.glob("*.d12"), key=str)
        plan['generated_d12s'] = [str(f) for f in generated_d12s]
        ui.info(f"    Generated {len(generated_d12s)} D12 files")
        self._note_unconverted(plan, plan['generated_d12s'])
        
        # Save the updated plan back to disk so generated_d12s is persisted
        if 'workflow_id' in plan:
            updated_plan_file = self.configs_dir / f"workflow_plan_{plan['workflow_id']}_updated.json"
            with open(updated_plan_file, 'w') as f:
                json.dump(plan, f, indent=2)
            ui.info(f"    Updated plan saved with D12 paths")
        
    # DEPRECATED: Removed in refactoring - organize_existing_d12s_old()
    # This old method copied D12 files but is no longer used.
    # The new organize_existing_d12s() method keeps files in their original location.
        
    def generate_calculation_configs(self, plan: Dict[str, Any], workflow_id: str):
        """Pre-generate all calculation step configurations"""
        ui.info("  Generating calculation step configurations...")
        
        step_configs = plan['step_configurations']
        workflow_sequence = plan['workflow_sequence']
        
        for i, calc_type in enumerate(workflow_sequence):
            step_num = i + 1
            step_key = f"{calc_type}_{step_num}"
            
            if step_key in step_configs:
                config = step_configs[step_key]
                self.prepare_step_configuration(config, calc_type, step_num, workflow_id)
                
    def prepare_step_configuration(self, config: Dict[str, Any], calc_type: str, 
                                 step_num: int, workflow_id: str):
        """Prepare configuration for a specific calculation step"""
        step_configs_dir = self.configs_dir / "step_configs"
        step_configs_dir.mkdir(exist_ok=True)
        config_file = step_configs_dir / f"{workflow_id}_step_{step_num:03d}_{calc_type}_config.json"
        
        # Enhance config with workflow-specific information
        enhanced_config = config.copy()
        enhanced_config.update({
            "workflow_id": workflow_id,
            "step_number": step_num,
            "calculation_type": calc_type,
            "timestamp": datetime.now().isoformat()
        })
        
        with open(config_file, 'w') as f:
            json.dump(enhanced_config, f, indent=2)
            
        ui.info(f"    Generated config for step {step_num}: {calc_type}")
        
    def create_material_id_from_file(self, file_path: Path) -> str:
        """Create a material ID using the canonical database derivation.

        The executor previously kept workflow filenames as-is ("1_dia_opt"),
        while the queue manager, populate_completed_jobs scan, and the
        workflow engine all derive the canonical ID ("1_dia"). That split the
        same material across two IDs: the submitted record never matched the
        completion scan, every completed job was re-registered as a duplicate
        material, and follow-up steps hung off the duplicate.
        """
        from mace.database.materials import create_material_id_from_file as canonical_material_id
        return canonical_material_id(file_path)
        
    def extract_functional_from_filename(self, file_path: Path) -> str:
        """Extract DFT functional from filename for duplicate differentiation"""
        name = file_path.stem
        parts = name.split('_')
        
        # Look for functional names in the filename
        functionals = ['PBE', 'B3LYP', 'HSE06', 'PBE0', 'SCAN', 'BLYP', 'BP86', 'M06', 'TPSS', 'LDA']
        
        for part in parts:
            # Check direct functional match
            if part.upper() in functionals:
                # Check if it has dispersion correction
                if 'D3' in name.upper():
                    return f"{part.upper()}-D3"
                elif 'D2' in name.upper():
                    return f"{part.upper()}-D2"
                else:
                    return part.upper()
            # Check for M06 variants
            elif part.upper().startswith('M06'):
                if 'D3' in name.upper():
                    return f"{part.upper()}-D3"
                else:
                    return part.upper()
                    
        # No functional found in filename
        return None
        
    @staticmethod
    def _planned_name(plan: Dict[str, Any], d12_file: Path) -> Optional[str]:
        """The run name the plan gave this deck (``input_names``: a deck start whose decks share a name), else None:
        a plan an older MACE wrote, a CIF start's converted deck and a deck of its own name keep the rule below."""
        input_names = plan.get('input_names') or {}
        return input_names.get(str(Path(d12_file).resolve())) if input_names else None

    def make_unique_material_id(self, base_material_id: str, d12_file: Path, 
                               existing_materials: List[str]) -> str:
        """
        Create a unique material ID by adding functional-based suffix if needed.
        
        Args:
            base_material_id: The base material identifier
            d12_file: The D12 file path to extract functional info from
            existing_materials: List of already used material IDs
            
        Returns:
            Unique material ID, possibly with functional suffix
        """
        # If base ID is not in existing materials, use it as-is
        if base_material_id not in existing_materials:
            return base_material_id
            
        # Try to extract functional from filename
        functional = self.extract_functional_from_filename(d12_file)
        
        if functional:
            # Try functional-based suffix first
            unique_id = f"{base_material_id}_{functional}"
            if unique_id not in existing_materials:
                return unique_id
                
            # If that's taken too, add a counter
            counter = 2
            while f"{unique_id}_{counter}" in existing_materials:
                counter += 1
            return f"{unique_id}_{counter}"
        else:
            # No functional found, use generic counter
            counter = 2
            while f"{base_material_id}_{counter}" in existing_materials:
                counter += 1
            return f"{base_material_id}_{counter}"
        
    def generate_inputs_with_crystal_opt(self, workflow_id: str, step_num: int, 
                                       calc_type: str, config: Dict[str, Any]):
        """Generate inputs using CRYSTALOptToD12.py

        Legacy path, called only by tests; workflows progress through
        WorkflowEngine.execute_workflow_step. The plan's
        ``execution_settings.guessp_restart`` is applied by the engine only,
        so here it is reported and the decks are written without GUESSP.
        """
        ui.info(f"    Using CRYSTALOptToD12.py for {calc_type} inputs")
        plan = self.active_workflows[workflow_id]['plan']
        if (plan.get('execution_settings') or {}).get('guessp_restart') is True:
            ui.warn(f"    guessp_restart is applied only by the workflow engine; "
                    f"the {calc_type} inputs made here start without GUESSP")

        # Get completed calculations from previous step
        prev_step_key = f"step_{step_num}_{self.active_workflows[workflow_id]['plan']['workflow_sequence'][step_num-1]}"
        prev_job_ids = self.active_workflows[workflow_id]["submitted_jobs"].get(prev_step_key, [])
        
        workflow_dir = self.outputs_dir / workflow_id
        next_step_dir = workflow_dir / f"step_{step_num + 1:03d}_{calc_type}"
        next_step_dir.mkdir(exist_ok=True)
        
        # Generate inputs for each completed calculation
        for job_id in prev_job_ids:
            calc = self.db.get_calculation(job_id)
            if calc and calc.get('status') == 'completed':
                output_file = calc.get('output_file')
                input_file = calc.get('input_file')
                
                if output_file and input_file and Path(output_file).exists():
                    self.run_crystal_opt_conversion(
                        output_file, input_file, next_step_dir, calc_type, config
                    )
                    
    def run_crystal_opt_conversion(self, output_file: str, input_file: str, 
                                 output_dir: Path, calc_type: str, config: Dict[str, Any]):
        """Run CRYSTALOptToD12.py conversion"""
        # Check for local copy first
        local_script_path = self.work_dir / "CRYSTALOptToD12.py"
        if local_script_path.exists():
            script_path = local_script_path
        else:
            script_path = Path(__file__).parent.parent.parent / "Crystal_d12" / "CRYSTALOptToD12.py"
        
        # Check if expert mode was already configured during planning
        if config.get("expert_mode", False) and config.get("crystal_opt_config"):
            ui.info(f"      Using expert configuration from planning phase for {calc_type}")
            # Use the saved configuration from planning phase
            saved_config = config.get("crystal_opt_config", {})
            
            # Create a temporary config file with the saved settings
            temp_config = self.temp_dir / f"expert_{calc_type.lower()}_config_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(temp_config, 'w') as f:
                json.dump(saved_config, f, indent=2)
            
            # Run CRYSTALOptToD12.py with the saved configuration
            cmd = [
                sys.executable, str(script_path),
                "--out-file", output_file,
                "--d12-file", input_file,
                "--output-dir", str(output_dir),
                # --options-file is only where --save-options writes
                "--config-file", str(temp_config), "--non-interactive"
            ]
            
            try:
                ui.info(f"      Running CRYSTALOptToD12.py with expert configuration...")
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode == 0:
                    ui.ok(f"      Successfully generated {calc_type} input with expert settings")
                    
                    # Fix naming for OPT2 files
                    if calc_type == "OPT2":
                        self._fix_opt2_naming(output_dir, Path(output_file).stem)
                else:
                    ui.err(f"      Error generating {calc_type} input: {result.stderr}")
            except Exception as e:
                ui.err(f"      Error running with expert config: {e}")
            
            # Clean up temp config
            if temp_config.exists():
                temp_config.unlink()
            return
            
        # Check if this should run interactively (fallback for old configs)
        elif config.get("run_interactive", False) or config.get("interactive", False):
            ui.info(f"      Running CRYSTALOptToD12.py interactively for expert {calc_type} configuration")
            
            # Run CRYSTALOptToD12.py interactively
            cmd = [
                sys.executable, str(script_path),
                "--out-file", output_file,
                "--d12-file", input_file,
                "--output-dir", str(output_dir),
                "--calc-type", calc_type if calc_type != "OPT2" else "OPT"
            ]
            
            try:
                # Run interactively (no capture_output so user can interact)
                ui.info(f"      Launching interactive configuration...")
                ui.info(f"      Command: {' '.join(cmd)}")
                result = subprocess.run(cmd)
                if result.returncode == 0:
                    ui.ok(f"      Successfully generated {calc_type} input interactively")
                    
                    # Fix naming for OPT2 files
                    if calc_type == "OPT2":
                        self._fix_opt2_naming(output_dir, Path(output_file).stem)
                else:
                    ui.err(f"      Interactive {calc_type} generation failed or was canceled")
            except Exception as e:
                ui.err(f"      Error running interactive mode: {e}")
            return
        
        # Non-interactive mode (batch with config file)
        # Create temporary config for CRYSTALOptToD12.py
        temp_config = self.temp_dir / f"temp_crystal_opt_config_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        # Ensure we pass the correct calculation type (OPT for OPT2, not SP)
        actual_calc_type = "OPT" if calc_type == "OPT2" else calc_type
        
        crystal_opt_config = {
            "calculation_type": actual_calc_type,
            "keep_current_settings": config.get("inherit_settings", True)
        }

        # CRITICAL: Extract and preserve external basis set information from input file
        if Path(input_file).exists():
            try:
                # Import the D12 parser to extract basis set info
                from mace.codes.crystal.d12.d12_parsers import CrystalInputParser

                from mace.codes.crystal.d12.d12_constants import required_basis_for

                parser = CrystalInputParser(input_file)
                d12_data = parser.parse()

                # A 3c step is written with its own basis whatever the parent
                # had; name that one instead of the parent's. The step's
                # functional is found the way CRYSTALOptToD12 finds it.
                method_mods = config.get("method_modifications") or {}
                step_functional = method_mods.get("new_functional") or method_mods.get("functional")
                if not step_functional and str(config.get("method") or "").upper() == "HF":
                    step_functional = config.get("hf_method") or config.get("functional") or "RHF"
                if not step_functional:
                    step_functional = config.get("functional")
                step_basis = required_basis_for(step_functional)
                basis_note = (f"      Basis set: {step_basis} (required by "
                              f"{str(step_functional).upper()}; the parent's basis is not used)"
                              if step_basis else None)

                # Check if this was an external basis set calculation
                if d12_data.get("basis_set_type") == "EXTERNAL" or self._has_external_basis(input_file):
                    ui.info(f"      Detected external basis set in {Path(input_file).name}")
                    crystal_opt_config["basis_set_type"] = "EXTERNAL"

                    # Try to determine the basis set path from the input file
                    basis_path = self._extract_basis_path_from_d12(input_file)
                    if basis_path == "USE_ORIGINAL_EXTERNAL_BASIS":
                        # Use the original external basis data from the D12 file
                        crystal_opt_config["use_original_external_basis"] = True
                        ui.info(basis_note or f"      Using original external basis data from {Path(input_file).name}")
                    elif basis_path:
                        crystal_opt_config["basis_set_path"] = basis_path
                        crystal_opt_config["use_original_external_basis"] = False
                        ui.info(basis_note or f"      Using external basis from: {basis_path}")
                    else:
                        # Fallback: try to use original basis data if possible
                        crystal_opt_config["use_original_external_basis"] = True
                        if basis_note:
                            ui.info(basis_note)
                        else:
                            ui.warn(f"      Warning: External basis detected but path not found, using original basis data")

                elif d12_data.get("basis_set"):
                    # Internal basis set - preserve the specific basis set name
                    crystal_opt_config["basis_set_type"] = "INTERNAL"
                    crystal_opt_config["basis_set"] = d12_data.get("basis_set")
                    ui.info(basis_note or f"      Preserving internal basis set: {d12_data.get('basis_set')}")

            except Exception as e:
                ui.warn(f"      Warning: Could not extract basis set info from {input_file}: {e}")
                ui.warn(f"      Falling back to keep_current_settings")
        
        # Add optimization-specific settings if provided
        if calc_type in ["OPT", "OPT2"] and "optimization_settings" in config:
            crystal_opt_config["optimization_settings"] = config["optimization_settings"]
        if calc_type in ["OPT", "OPT2"] and "optimization_type" in config:
            crystal_opt_config["optimization_type"] = config["optimization_type"]
            
        # Add frequency-specific settings if provided
        if calc_type == "FREQ" and "frequency_settings" in config:
            crystal_opt_config["frequency_settings"] = config["frequency_settings"]
            # Pass custom tolerances if defined
            if "custom_tolerances" in config.get("frequency_settings", {}):
                crystal_opt_config["custom_tolerances"] = config["frequency_settings"]["custom_tolerances"]
        
        # ELASTIC, EOS, QHA, CPHF: the module block's settings (d12_calc_elastic)
        if calc_type.rstrip("0123456789") in ("ELASTIC", "EOS", "QHA", "CPHF") and "elastic_settings" in config:
            crystal_opt_config["elastic_settings"] = config["elastic_settings"]

        # Add modifications for SP and other calculation types
        if "tolerance_modifications" in config:
            crystal_opt_config["tolerance_modifications"] = config["tolerance_modifications"]
        if "method_modifications" in config:
            crystal_opt_config["method_modifications"] = config["method_modifications"]
        if "basis_modifications" in config:
            crystal_opt_config["basis_modifications"] = config["basis_modifications"]
        if config.get("soc") is True:
            # A planned two-component SOC single point
            crystal_opt_config["soc"] = True
        
        with open(temp_config, 'w') as f:
            json.dump(crystal_opt_config, f)
            
        # Run CRYSTALOptToD12.py
        cmd = [
            sys.executable, str(script_path),
            "--out-file", output_file,
            "--d12-file", input_file,
            "--output-dir", str(output_dir),
            # --options-file is only where --save-options writes
            "--config-file", str(temp_config), "--non-interactive"
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if result.returncode == 0:
                ui.info(f"      Generated {calc_type} input from {Path(output_file).name}")

                # Fix naming for OPT2 files (CRYSTALOptToD12.py generates files with _opt suffix)
                if calc_type == "OPT2":
                    self._fix_opt2_naming(output_dir, Path(output_file).stem)
            else:
                ui.err(f"      Failed to generate {calc_type} input: {result.stderr}")
        except subprocess.TimeoutExpired:
            ui.err(f"      Timeout generating {calc_type} input")
        finally:
            if temp_config.exists():
                temp_config.unlink()

    def _has_external_basis(self, d12_file: str) -> bool:
        """Check if a D12 file contains external basis set data"""
        try:
            with open(d12_file, 'r') as f:
                content = f.read()
                # Look for typical external basis indicators
                # External basis sets have numeric data patterns and "99 0" terminator
                return "99 0" in content and any(
                    line.strip().startswith(('0 0 ', '0 2 ', '0 3 '))
                    for line in content.split('\n')
                )
        except Exception:
            return False

    def _extract_basis_path_from_d12(self, d12_file: str) -> Optional[str]:
        """Extract basis set path from D12 filename for external basis sets"""
        # Extract basis set path from filename patterns like:
        # material_CRYSTAL_OPT_symm_HSE06-D3_full.basis.triplezeta.d12
        filename = Path(d12_file).name

        # The opt-in 2022 update of the triplezeta family is checked first: its
        # name contains "full.basis.triplezeta", so the override and bundled
        # checks below would hand it the older TZ set. It has no per-site
        # override; it is always the bundled library.
        if "full.basis.triplezeta.rev2022" in filename:
            return str(Path(__file__).parent.parent.parent / "mace" / "codes" / "crystal" / "d12" / "basis_sets"
                       / "full.basis.triplezeta.rev2022") + "/"

        # Explicit per-site override wins (set by the user); avoids hardcoding any
        # one institution's basis directory. MACE_TZ_BASIS_PATH / MACE_DZ_BASIS_PATH
        # point directly at a tz/dz dir; MACE_BASIS_DIR is a parent holding both.
        basis_dir = os.environ.get("MACE_BASIS_DIR")
        if "full.basis.triplezeta" in filename:
            for cand in (os.environ.get("MACE_TZ_BASIS_PATH"),
                         os.path.join(basis_dir, "full.basis.triplezeta") if basis_dir else None):
                if cand and Path(cand).exists():
                    return cand
        elif "full.basis.doublezeta" in filename:
            for cand in (os.environ.get("MACE_DZ_BASIS_PATH"),
                         os.path.join(basis_dir, "full.basis.doublezeta") if basis_dir else None):
                if cand and Path(cand).exists():
                    return cand

        # Next, try MACE config for bundled basis sets that ship with the repo.
        try:
            # mace_config.py lives at the repo root: mace/workflow/ -> mace/ ->
            # repo root is three parents up (the old parent.parent pointed at
            # mace/ so this block silently never ran -> bundled sets were unused).
            config_path = Path(__file__).parent.parent.parent / "mace_config.py"
            if config_path.exists():
                import importlib.util
                spec = importlib.util.spec_from_file_location("mace_config", config_path)
                mace_config = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mace_config)

                # Check for bundled basis set indicators in filename
                if any(tz_indicator in filename.lower() for tz_indicator in ['full.basis.triplezeta', 'triplezeta', 'tz', 'tzvp']):
                    bundled_tz_path = getattr(mace_config, 'DEFAULT_TZ_PATH', None)
                    if bundled_tz_path and _basis_path_exists(bundled_tz_path):
                        return bundled_tz_path

                elif any(dz_indicator in filename.lower() for dz_indicator in ['full.basis.doublezeta', 'doublezeta', 'dz', 'dzvp']):
                    bundled_dz_path = getattr(mace_config, 'DEFAULT_DZ_PATH', None)
                    if bundled_dz_path and _basis_path_exists(bundled_dz_path):
                        return bundled_dz_path
        except Exception:
            pass

        # Fallback: Look for common basis set directory patterns in filename
        # This handles cases where custom paths were used

        # Legacy HPC paths (for backward compatibility). The institutional path
        # below is MSU/Mendoza-group specific and simply won't exist off-cluster
        # (set MACE_*_BASIS_PATH above for other sites); ./ and ../ are last-resort.
        if "full.basis.triplezeta" in filename:
            legacy_paths = [
                "/mnt/research/mendozacortes_group/bin/helpscripts/code/full.basis.triplezeta/",
                "./full.basis.triplezeta/",
                "../full.basis.triplezeta/"
            ]
            for path in legacy_paths:
                if Path(path).exists():
                    return path
        elif "full.basis.doublezeta" in filename:
            legacy_paths = [
                "/mnt/research/mendozacortes_group/bin/helpscripts/code/full.basis.doublezeta/",
                "./full.basis.doublezeta/",
                "../full.basis.doublezeta/"
            ]
            for path in legacy_paths:
                if Path(path).exists():
                    return path

        # If we can't determine the exact path, try to parse it from the D12 file itself
        # by looking for basis set content and trying to match it to known locations
        try:
            with open(d12_file, 'r') as f:
                content = f.read()

            # If it has external basis content, we should preserve it even if we can't
            # determine the exact original path. CRYSTALOptToD12.py can use the
            # original external basis data from the file itself.
            if "99 0" in content and any(line.strip().startswith(('0 0 ', '0 2 ', '0 3 ')) for line in content.split('\n')):
                # Return a special marker indicating we should use original basis data
                return "USE_ORIGINAL_EXTERNAL_BASIS"
        except Exception:
            pass

        return None

    def _fix_opt2_naming(self, output_dir: Path, base_name: str):
        """Fix naming for OPT2 files generated by CRYSTALOptToD12.py"""
        # CRYSTALOptToD12.py might generate files with patterns like material_opt_opt.d12
        # We want to rename them to material_opt2.d12
        
        for file_path in output_dir.glob("*.d12"):
            if "_opt_opt" in file_path.name or "_opt.d12" in file_path.name:
                # Extract material name
                material_name = file_path.stem
                if material_name.endswith("_opt"):
                    material_name = material_name[:-4]  # Remove _opt suffix
                    
                # Create new name with opt2
                new_name = f"{material_name}_opt2.d12"
                new_path = output_dir / new_name
                
                if not new_path.exists():
                    file_path.rename(new_path)
                    ui.info(f"        Renamed: {file_path.name} → {new_name}")
    
    # DEPRECATED: Removed in refactoring - generate_inputs_with_analysis_script()
    # This stub function was never implemented and referenced old scripts (create_band_d3.py, alldos.py)
    # that have been replaced by CRYSTALOptToD3.py
        
    def cleanup_workflow(self, workflow_id: str):
        """Clean up workflow resources"""
        if workflow_id in self.active_workflows:
            del self.active_workflows[workflow_id]
            
        # Clean up temporary files
        temp_files = self.temp_dir.glob(f"{workflow_id}_*")
        for temp_file in temp_files:
            try:
                temp_file.unlink()
            except:
                pass
                
    def setup_workflow_monitoring(self, workflow_dir: Path):
        """Create monitoring documentation for workflow directory."""
        try:
            ui.info("  Creating workflow monitoring guide...")
            
            # Create monitoring documentation instead of copying scripts
            readme_content = """# Workflow Monitoring Guide

This workflow is managed by MACE. Use these commands to monitor your workflow:

## Quick Commands

### Workflow Progress
```bash
cd {}
# The workflows planned in this folder, with their IDs and state
mace workflow --list
# One workflow's steps per material (add --json for JSON)
mace workflow --status <ID>
# Hold its progression (completions are recorded, nothing new is submitted)
mace workflow --pause <ID>
# Continue it (starts the steps held while it was paused)
mace workflow --resume <ID>
```

### Check Workflow Status
```bash
# View status of all calculations
mace monitor --status

# Live monitoring dashboard
mace monitor
# or
mace monitor --dashboard
# Press Ctrl+C to stop
```

### Check SLURM Queue
```bash
# View your running jobs
squeue -u $USER

# View jobs for this workflow
squeue -u $USER | grep workflow_
```

### Direct Script Access

If you need more detailed control, you can run the scripts directly:

### Material Monitor
```bash
cd {}
python $MACE_HOME/mace/material_monitor.py --action stats
python $MACE_HOME/mace/material_monitor.py --action dashboard
```

### Queue Manager
```bash
cd {}
python $MACE_HOME/mace/queue/manager.py --status
```

### Error Recovery
```bash
cd {}
python $MACE_HOME/mace/recovery/recovery.py --action stats
python $MACE_HOME/mace/recovery/recovery.py --action recover
```

### Workflow Engine
```bash
cd {}
python $MACE_HOME/mace/workflow/engine.py --action status
```

## Notes
- The primary interface is through `mace monitor` for checking status
- All other functionality requires running scripts directly from MACE installation
- The workflow uses an isolated database in .mace_context_workflow_*/
- If MACE_HOME is not set, replace $MACE_HOME with the path to your MACE installation
""".format(workflow_dir, workflow_dir, workflow_dir, workflow_dir, workflow_dir)
            from mace.submission.scheduler import queue_hint
            hint = queue_hint()
            if hint is not None:
                # another job scheduler than SLURM (PBS): its own command; MACE's local queue: mace status
                slurm_section = ("### Check SLURM Queue\n```bash\n# View your running jobs\nsqueue -u $USER\n\n"
                                 "# View jobs for this workflow\nsqueue -u $USER | grep workflow_\n```\n")
                shown = (f"# View your queued and running jobs\n{hint}" if hint else
                         "# View your queued and running jobs (MACE's local queue)\nmace status")
                readme_content = readme_content.replace(slurm_section, f"### Check the Job Queue\n```bash\n"
                                                        f"{shown}\n```\n")
            
            readme_path = workflow_dir / "WORKFLOW_MONITORING.md"
            with open(readme_path, 'w') as f:
                f.write(readme_content)
                
            ui.ok("    Created workflow monitoring guide")

        except Exception as e:
            ui.warn(f"    Warning: Could not setup monitoring scripts: {e}")
            ui.warn(f"    Error details: {type(e).__name__}: {str(e)}")
            ui.warn("    You can manually run: python setup_workflow_monitoring.py")


def main():
    """Main entry point for workflow executor"""
    import argparse
    
    parser = argparse.ArgumentParser(description="MACE Workflow Executor")
    parser.add_argument("plan_file", help="Workflow plan file to execute")
    parser.add_argument("--work-dir", default=".", help="Working directory")
    parser.add_argument("--db-path", default="materials.db", help="Database path")
    
    args = parser.parse_args()
    
    plan_file = Path(args.plan_file)
    if not plan_file.exists():
        ui.err(f"Plan file not found: {plan_file}")
        sys.exit(1)
        
    executor = WorkflowExecutor(args.work_dir, args.db_path)
    executor.execute_workflow_plan(plan_file)


if __name__ == "__main__":
    main()