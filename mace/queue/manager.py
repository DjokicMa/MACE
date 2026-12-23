#!/usr/bin/env python3
"""
Enhanced CRYSTAL Queue Manager with Material Tracking
----------------------------------------------------
Extends the existing crystal_queue_manager.py with comprehensive material tracking,
early failure detection, and automated workflow progression.

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group

Key Features:
- Material tracking database integration
- Early job failure detection and cancellation
- Automated workflow progression (OPT -> SP -> BAND/DOSS)
- Separate calculation folders for organization
- Integration with existing SLURM scripts

Author: Based on implementation plan for material tracking system
"""

import os
import sys

# An empty PYTHONPATH entry (a ":" at an end) is the folder at hand, whose files Python would import before its own.
if __name__ == "__main__" and "" in (os.environ.get("PYTHONPATH") or "-").split(os.pathsep):
    _kept = [p for p in os.environ["PYTHONPATH"].split(os.pathsep) if p]
    os.environ["PYTHONPATH"] = os.pathsep.join(_kept)
    if os.getcwd() not in [os.path.dirname(os.path.realpath(__file__)), *map(os.path.abspath, _kept)]:
        sys.path[:] = [p for p in sys.path if p != os.getcwd()]

import subprocess
import time
import argparse
import json
import tempfile
import shutil
import re
import signal
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import threading

# Import MACE components
from mace.database.materials import STATUS_CANCELED_DB, MaterialDatabase, create_material_id_from_file, extract_formula_from_d12, find_material_by_similarity
from mace.database.materials_contextual import ContextualMaterialDatabase
from mace.database import dbsafety
from mace.workflow.context import get_current_context
from mace.recovery import opt_restart, screened_hybrid
from mace.queue import budget, trust
from mace.utils import links
from mace.codes.crystal.recovery import crystal_errors
from mace.queue.slurm_ids import (
    ABSENT_WINDOW_SECONDS, Truncated, accounting_state_of_task, expand_queue_id,
    is_array_task_id, own_job_ids, own_rows, queue_states_of_array,
    note_submission, remaining_walltime_seconds, safe_scancel, scancel_refusal, slurm_env, split_job_id,
    split_squeue_line, submissions, verified_array_task)
from mace.utils.calc_detection import (
    PROPERTY_CALC_TYPES, calc_type_from_filename, d12_calc_type, d3_calc_type,
    deck_records, empty_cube_reason, is_orbitals_output, orbitals_missing_reason, orbitals_molden_files,
    two_component_guess)

# Import lock manager for race condition prevention
try:
    from mace.queue.queue_lock_manager import QueueLockManager, CallbackThrottler, QUEUE_STATE_LOCK
    LOCKING_AVAILABLE = True
except ImportError:
    try:
        # Fallback to importing from current directory
        from .queue_lock_manager import QueueLockManager, CallbackThrottler, QUEUE_STATE_LOCK
        LOCKING_AVAILABLE = True
    except ImportError:
        LOCKING_AVAILABLE = False
        print("Warning: Queue locking not available - race conditions possible with simultaneous callbacks")


# The lines that make the check of running jobs (is_job_failing_early) cancel
# a job, matched case-insensitively. Kept apart from the shared table
# (crystal_errors): these lines only decide to cancel; the canceled job is
# then classified by the end-of-job check like any failed job (duplicate D8;
# 1.1.7 parity table, row 5).
EARLY_FAILURE_PATTERNS = (
    "CRYSTAL STOPS",  # Fatal CRYSTAL error
    "FORTRAN STOP",   # Fortran runtime error
    "segmentation fault",  # Segfault
    "killed by signal",    # Process killed
    "out of memory",       # Memory error
    "disk full",           # Disk space error
    "SLURMSTEPD: error",   # SLURM error
    "DUE TO TIME LIMIT",   # Time limit exceeded early
)


def parent_search_enabled() -> bool:
    """Whether a workflow root may be any folder above the current one that holds
    workflow folders (MACE 1.1.6's search): MACE_WORKFLOW_PARENT_SEARCH (1/0) over
    site.toml's ``[workflow] parent_search`` (default false)."""
    raw = os.environ.get('MACE_WORKFLOW_PARENT_SEARCH', '').strip().lower()
    if raw in ('1', 'true', 'yes'):
        return True
    if raw in ('0', 'false', 'no'):
        return False
    try:
        from mace.submission import site as _site
        return bool(_site.load().workflow_parent_search)
    except (ImportError, ValueError, OSError):      # SiteConfigError is a ValueError: the default
        return False


def _array_search_dirs(manager, calc: Optional[Dict] = None) -> List[str]:
    """Where a job array MACE submitted may have left its submitted.json
    (looked at before a bare job id is canceled)."""
    dirs = []
    db_path = getattr(manager, 'db_path', None)
    if db_path:
        dirs.append(str(Path(db_path).resolve().parent))
    if getattr(manager, 'd12_dir', None):
        dirs.append(str(manager.d12_dir))
    if calc and calc.get('work_dir'):
        dirs.append(str(calc['work_dir']))
    return dirs


def _scheduler():
    """(the site's job scheduler backend, None), or (None, why) when its [scheduler]
    backend cannot act here (mace.submission.scheduler.for_site). Under ``slurm`` every
    submit, queue read and cancel below runs its own SLURM code, as before."""
    from mace.submission import scheduler
    try:
        return scheduler.for_site(), None
    except scheduler.SchedulerUnavailable as exc:
        return None, str(exc)


def scheduler_submit(argv, work_dir):
    """Submit ``argv`` (sbatch and the job script) from ``work_dir`` through the site's
    backend (a mace.queue.budget.Outcome): the queue budget's ``budget.sbatch`` under
    slurm, as before; the backend's submit otherwise (MACE's local queue, none); a
    failed submit with the reason when the backend cannot act here. The queue
    manager's, the workflow executor's and the engine's submits go through it."""
    backend, why = _scheduler()
    if backend is None:
        return budget.Outcome("failed", message=why, returncode=1)
    if backend.name == "slurm":
        return budget.sbatch(list(argv), work_dir)
    no = trust.refusal()
    if no:
        return budget.Outcome("failed", message=no, returncode=1)
    return backend.submit(list(argv), str(work_dir))


def _callback_log(*args, **kw) -> None:
    """A line of the job callback's log: printed in a job's completion step, whose output goes to the job's
    output file (budget.in_completion_step); a command a user runs does not print it."""
    if budget.in_completion_step():
        print(*args, **kw)


#: the completion step of a job no database records says what it did (U-294; 1.1.6 created an empty materials.db)
UNTRACKED_STEP_LINE = ("  This job was submitted without tracking: nothing was recorded and no follow-up "
                       "jobs were submitted.")


def _records_job(db_path, ids) -> bool:
    """Whether the database at ``db_path`` holds a calculation of one of the job ids ``ids``, read without
    writing anything (an unreadable database counts as one that does)."""
    if not Path(db_path).is_file():
        return False
    import sqlite3
    try:
        uri = Path(db_path).resolve().as_uri() + "?mode=ro&immutable=1"
        conn = sqlite3.connect(uri, uri=True)
        try:
            marks = ",".join("?" * len(ids))
            return conn.execute(f"SELECT 1 FROM calculations WHERE slurm_job_id IN ({marks}) LIMIT 1",
                                sorted(ids)).fetchone() is not None
        finally:
            conn.close()
    except Exception:   # boundary: an unreadable database is treated as one that records the job (as before)
        return True


def _untracked_job_step(args, db_named: bool) -> bool:
    """The completion step of a job no MACE database records (``mace submit`` without --track, the GUI's
    Submit without Track): its job script names no database (no --db-path), no workflow is active, and the
    database it would open does not exist or holds no row of this job (an older tracked script without the
    database line still finds its row). Outside a job (a completion sweep run by hand) it is never one."""
    if args.callback_mode != 'completion' or args.disable_tracking or db_named:
        return False
    if os.environ.get('MACE_WORKFLOW_ID') or os.environ.get('MACE_CONTEXT_DIR') or get_current_context():
        return False
    ids = own_job_ids()
    return bool(ids) and not _records_job(args.db_path, ids)


def _orbitals_deck_refusal(deck) -> Optional[str]:
    """Why an ORBITALS .d3 would fail (mace.submission.preflight's
    orbitals_deck_problem), or None for any other deck."""
    deck = Path(deck)
    if deck.suffix.lower() != '.d3':
        return None
    from mace.submission.preflight import is_orbitals_deck, orbitals_deck_problem, read_deck
    try:
        text = read_deck(deck)
    except OSError:
        return None
    if not is_orbitals_deck(text):
        return None
    return orbitals_deck_problem(deck, text)


class EnhancedCrystalQueueManager:
    """
    Enhanced queue manager with material tracking and workflow automation.
    
    Maintains compatibility with existing crystal_queue_manager.py while adding:
    - Material tracking database
    - Early failure detection
    - Automated workflow progression  
    - Organized calculation folders
    - Integration with analysis scripts
    """
    
    def __init__(self, d12_dir, max_jobs=250, reserve_slots=30,
                 db_path="materials.db", enable_tracking=True,
                 enable_error_recovery=True, max_recovery_attempts=3,
                 organize_outputs=True, walltime_override=None, status_only=False, untracked_step=False):
        # status_only: a manager that only reads (the queue's counts, a status view): the database is
        # opened only if it exists (MaterialDatabase.open_existing raises FileNotFoundError otherwise), no
        # recovery engine and no lock manager are made (no .queue_locks/), and nothing is printed.
        # untracked_step: the completion step of a job no database records (main, _untracked_job_step):
        # tracking is off, so no database is opened or created; a workflow folder's step keeps its database.
        self.status_only = status_only
        self.d12_dir = Path(d12_dir).resolve()
        self.max_jobs = max_jobs
        self.reserve_slots = reserve_slots
        self.enable_tracking = enable_tracking
        # When False (manual `mace manager` default), inputs are submitted in place
        # instead of being copied into a <calc_type>/<material_id>/ tree. Workflow runs
        # keep organize_outputs=True (and use their own workflow dirs anyway).
        self.organize_outputs = organize_outputs
        # SLURM walltime for jobs this manager submits, overriding whatever the
        # template carries. Only set for explicit user requests (mace submit
        # --walltime); None leaves the templates untouched.
        self.walltime_override = walltime_override
        self.enable_error_recovery = enable_error_recovery and not status_only
        self.max_recovery_attempts = max_recovery_attempts
        self.db_path = db_path
        
        # Detect workflow context and setup script paths
        self.is_workflow_context = self._detect_workflow_context()
        self.script_paths = self._setup_script_paths()
        self.untracked_step = untracked_step and not self.is_workflow_context
        if self.untracked_step:
            self.enable_tracking = False
        
        # Initialize material tracking database
        if self.enable_tracking:
            # Check for active workflow context
            ctx = get_current_context()
            if ctx:
                # Use contextual database with explicit db_path if provided
                # This ensures we use the context's database path
                self.db = ContextualMaterialDatabase(db_path=db_path if db_path != "materials.db" else None)
                if not status_only:
                    print(f"Using workflow context database: {self.db.get_context_info()['db_path']}")
            elif status_only:
                self.db = MaterialDatabase.open_existing(db_path)     # FileNotFoundError: the caller says so
            else:
                # Traditional database
                self.db = MaterialDatabase(db_path)
            # The database opened above is the one every helper must use
            # (property and settings extraction, the workflow engine, error
            # recovery). With a workflow context active it is the context's,
            # not the 'materials.db' default this was called with.
            self.db_path = str(getattr(self.db, 'db_path', db_path) or db_path)
        else:
            self.db = None
            
        # Initialize error recovery system
        self.error_recovery_engine = None
        if self.enable_error_recovery and self.enable_tracking:
            try:
                # Lazy import to avoid pandas/pyarrow conflicts
                from mace.recovery.recovery import ErrorRecoveryEngine
                self.error_recovery_engine = ErrorRecoveryEngine(self.db_path)
                if budget.in_completion_step():     # the job's output file says it; a command does not
                    print(f"Error recovery enabled with max {self.max_recovery_attempts} attempts per job")
            except ImportError as e:
                # one plain sentence per process (a callback can build more than one manager): the module, what stops
                missing = {"yaml": "yaml (PyYAML)"}.get(e.name, e.name) if e.name else str(e)
                if not getattr(EnhancedCrystalQueueManager, "_said_no_recovery", False):
                    step = "completion step" if budget.in_completion_step() else "run"
                    print(f"mace: error recovery is off for this {step}: its Python cannot import {missing}, "
                          f"so a failed run is recorded but not fixed and resubmitted automatically (site key "
                          f"[modules] python)")
                    EnhancedCrystalQueueManager._said_no_recovery = True
                self.enable_error_recovery = False
            except Exception as e:
                print(f"Warning: Error recovery disabled due to error: {e}")
                self.enable_error_recovery = False
                self.error_recovery_engine = None
        
        # Input settings extraction is integrated directly into database storage
            
        # Legacy job status for compatibility
        # Use context-specific status file if available
        ctx = get_current_context()
        if ctx:
            self.legacy_status_file = ctx.get_storage_path() / "crystal_job_status.json"
        else:
            self.legacy_status_file = self.d12_dir / "crystal_job_status.json"
        self.legacy_job_status = self.load_legacy_status()
        self._sacct_end = {}            # job id -> sacct End of a job that left the queue
        
        # Job monitoring
        self.early_failure_checks = 5  # Number of checks before considering early failure
        self.min_job_runtime = 300  # Minimum seconds before checking for early failure
        self.max_submit_per_callback = 5  # Maximum jobs to submit per callback
        
        # Workflow settings
        self.workflow_enabled = True
        self.auto_submit_followups = True
        
        # Initialize lock manager for race condition prevention
        self.lock_manager = None
        self.throttler = None
        if LOCKING_AVAILABLE and not status_only:
            try:
                # Use context-specific lock directory if available
                ctx = get_current_context()
                if ctx:
                    lock_dir = ctx.get_lock_dir()
                else:
                    # Anchor the lock to the DATABASE being protected, not the
                    # callback's cwd: follow-up jobs run in their own dirs, so
                    # cwd-anchored locks gave every concurrent completion
                    # callback its own lock dir — no mutual exclusion at all,
                    # and near-simultaneous completions duplicated the same
                    # follow-up calculations (sp2, 4x band/doss).
                    lock_dir = Path(self.db_path).resolve().parent / ".queue_locks"
                    
                self.lock_manager = QueueLockManager(lock_dir=lock_dir, lock_timeout=300)
                self.throttler = CallbackThrottler(min_delay=0.5, max_delay=2.0)
                if budget.in_completion_step():
                    print(f"Queue locking enabled - lock directory: {lock_dir}")
            except Exception as e:
                print(f"Warning: Could not initialize lock manager: {e}")
                self.lock_manager = None
                self.throttler = None
        
    def _detect_workflow_context(self) -> bool:
        """Detect if we're running in a workflow context."""
        cwd = Path.cwd()
        
        # First, check if we have MACE_WORKFLOW_ID environment variable set
        # This is a more reliable indicator when running from SLURM scripts
        if os.environ.get('MACE_WORKFLOW_ID'):
            # Try to find the workflow root based on the workflow ID
            workflow_id = os.environ.get('MACE_WORKFLOW_ID')
            
            # Check current directory and up to 10 parent directories for the workflow root
            current = cwd
            for _ in range(10):
                # Look for workflow indicators at this level
                if (current / "workflow_outputs" / workflow_id).exists():
                    self.workflow_root = current
                    print(f"  workflow root {current} (its workflow ID)")
                    return True
                if current.parent == current:
                    break
                current = current.parent
        
        # Fallback to directory-based detection: the current folder, or the
        # project whose workflow_outputs/ it lies in (walk-up (c), 1.1.7). Any
        # folder above with workflow folders (1.1.6's search, up to 7 levels)
        # only with [workflow] parent_search / MACE_WORKFLOW_PARENT_SEARCH=1:
        # a new folder inside an older project is not a step of its workflow.
        search = parent_search_enabled()
        check_dirs = [cwd]
        current = cwd
        for _ in range(7):
            if current.parent != current:
                current = current.parent
                check_dirs.append(current)
            else:
                break
        
        # Check for workflow indicators in any of these directories
        workflow_root_candidate = None
        for check_dir in check_dirs:
            workflow_indicators = [
                check_dir / "workflow_scripts",
                check_dir / "workflow_configs", 
                check_dir / "workflow_outputs",
                check_dir / "workflow_inputs"
            ]
            
            if any(indicator.exists() for indicator in workflow_indicators):
                # Store the first (deepest) candidate
                if workflow_root_candidate is None:
                    workflow_root_candidate = check_dir
                
                # Check if this is the true workflow root by verifying it has multiple indicators
                indicators_found = sum(1 for ind in workflow_indicators if ind.exists())
                if indicators_found >= 3:  # Strong indication this is the root
                    if search:
                        rule = "parent search on"
                    elif check_dir == cwd:
                        rule = "its project folder"
                    elif check_dir / "workflow_outputs" in cwd.parents:
                        rule = "inside its workflow_outputs"
                    else:
                        continue
                    self.workflow_root = check_dir
                    print(f"  workflow root {check_dir} ({rule})")
                    return True
        
        # If we found a candidate but not a strong match, use the highest level candidate
        if workflow_root_candidate and search:
            # Find the highest level directory with workflow indicators
            for check_dir in reversed(check_dirs):
                workflow_indicators = [
                    check_dir / "workflow_scripts",
                    check_dir / "workflow_configs", 
                    check_dir / "workflow_outputs",
                    check_dir / "workflow_inputs"
                ]
                if any(indicator.exists() for indicator in workflow_indicators):
                    self.workflow_root = check_dir
                    print(f"  workflow root {check_dir} (parent search on)")
                    return True
        
        self.workflow_root = None
        return False
        
    def _setup_script_paths(self) -> dict:
        """Setup script paths based on context (workflow vs repository)."""
        script_paths = {}
        
        if self.is_workflow_context and hasattr(self, 'workflow_root'):
            # In workflow context - look for workflow-specific scripts first
            # (the folder's copies only where this user started a workflow; one that came with them is not run)
            workflow_scripts_dir = self.workflow_root / "workflow_scripts"
            own = trust.own_workflow_folder(self.workflow_root)
            if not own and any(workflow_scripts_dir.glob("*.sh")):
                print(trust.TEMPLATES_LINE.format(trust.shown(workflow_scripts_dir)))
            if workflow_scripts_dir.exists() and own:
                script_paths.update({
                    'submitcrystal23_opt': workflow_scripts_dir / "submitcrystal23_opt_1.sh",
                    'submitcrystal23_sp': workflow_scripts_dir / "submitcrystal23_sp_2.sh", 
                    'submit_prop_band': workflow_scripts_dir / "submit_prop_band_3.sh",
                    'submit_prop_doss': workflow_scripts_dir / "submit_prop_doss_4.sh",
                    'submitcrystal23_freq': workflow_scripts_dir / "submitcrystal23_freq_5.sh"
                })
            
            # Fallback to repository scripts if workflow scripts don't exist
            # (templates live in mace/submission, not mace/queue)
            repo_scripts_dir = Path(__file__).parent.parent / "submission"
            script_paths.setdefault('submitcrystal23', repo_scripts_dir / "submitcrystal23.sh")
            script_paths.setdefault('submit_prop', repo_scripts_dir / "submit_prop.sh")
        else:
            # In repository context - use the submission script directory
            script_dir = Path(__file__).parent.parent / "submission"
            script_paths.update({
                'submitcrystal23': script_dir / "submitcrystal23.sh",
                'submit_prop': script_dir / "submit_prop.sh"
            })
        
        return script_paths
        
    def _get_submit_script_for_calc_type(self, calc_type: str) -> Optional[str]:
        """Get the appropriate submit script for a calculation type."""
        if self.is_workflow_context:
            # In workflow context, use specific workflow scripts
            if calc_type == 'OPT':
                return str(self.script_paths.get('submitcrystal23_opt', 
                          self.script_paths.get('submitcrystal23')))
            elif calc_type == 'SP':
                return str(self.script_paths.get('submitcrystal23_sp',
                          self.script_paths.get('submitcrystal23')))
            elif calc_type == 'FREQ':
                return str(self.script_paths.get('submitcrystal23_freq',
                          self.script_paths.get('submitcrystal23')))
            elif calc_type in ['ELASTIC', 'EOS', 'QHA', 'CPHF'] or calc_type.rstrip('0123456789') == 'TAU':
                # (a TAU step's strained single point resubmitted keeps its
                # job's resources: carry_resources_from)
                return str(self.script_paths.get('submitcrystal23'))
            elif calc_type == 'BAND':
                return str(self.script_paths.get('submit_prop_band',
                          self.script_paths.get('submit_prop')))
            elif calc_type == 'DOSS':
                return str(self.script_paths.get('submit_prop_doss',
                          self.script_paths.get('submit_prop')))
            elif calc_type in ['TRANSPORT', 'CHARGE+POTENTIAL', 'ORBITALS', 'COOP', 'XFAC', 'SPOLBP']:
                return str(self.script_paths.get('submit_prop'))
        else:
            # In repository context, use general scripts
            if calc_type in ['OPT', 'SP', 'FREQ', 'ELASTIC', 'EOS', 'QHA', 'CPHF'] \
                    or calc_type.rstrip('0123456789') == 'TAU':
                return str(self.script_paths.get('submitcrystal23'))
            elif calc_type in ['BAND', 'DOSS', 'TRANSPORT', 'CHARGE+POTENTIAL', 'ORBITALS', 'COOP', 'XFAC', 'SPOLBP']:
                return str(self.script_paths.get('submit_prop'))
        
        return None
        
    def _populate_completed_jobs_from_outputs(self):
        """Populate database with completed jobs found in workflow outputs."""
        if not self.enable_tracking:
            return
            
        try:
            # Import the population script functionality
            from mace.database.populate_completed_jobs import scan_for_completed_calculations, populate_database
            
            print("  Scanning for completed calculations...")
            
            # If in workflow context, scan the entire workflow directory
            scan_dir = Path.cwd()
            if self.is_workflow_context:
                # Try to find the workflow root directory
                workflow_id = os.environ.get('MACE_WORKFLOW_ID')
                if workflow_id:
                    # Look for the workflow directory in parent paths
                    current = Path.cwd()
                    for _ in range(10):  # Check up to 10 levels up
                        # Check if current directory name matches workflow_id
                        if current.name == workflow_id and current.parent.name == "workflow_outputs":
                            scan_dir = current
                            print(f"  Scanning entire workflow directory: {scan_dir}")
                            break
                        # Also check for workflow_outputs/workflow_id pattern
                        potential_workflow = current / "workflow_outputs" / workflow_id
                        if potential_workflow.exists():
                            scan_dir = potential_workflow
                            print(f"  Scanning entire workflow directory: {scan_dir}")
                            break
                        current = current.parent
                        if current == current.parent:  # Reached root
                            break
            
            completed_calcs = scan_for_completed_calculations(scan_dir, include_hidden=getattr(self, "include_hidden", False))
            
            if completed_calcs:
                print(f"  Found {len(completed_calcs)} completed calculations")
                added_count = populate_database(completed_calcs, self.db)
                if added_count > 0:
                    print(f"  Added {added_count} new calculations to database")
                
                # Extract properties for all completed calculations (new and existing without properties)
                print("  Checking property extraction for completed calculations...")
                self._extract_properties_for_completed_jobs(completed_calcs)
            
        except ImportError:
            print("  Warning: Could not import populate_completed_jobs module")
        except Exception as e:
            print(f"  Error populating completed jobs: {e}")
    
    def _extract_properties_for_completed_jobs(self, completed_calcs: List[Dict]):
        """Extract and store properties for completed calculations."""
        for calc_info in completed_calcs:
            try:
                # Find the calculation in the database by matching output file
                output_file = calc_info.get('output_file')
                if not output_file:
                    continue
                
                # Find database calculation by output file
                calc = self._find_calculation_by_output_file(output_file)
                if not calc:
                    print(f"  ⚠️  No database record found for {Path(output_file).name}")
                    continue
                
                calc_id = calc['calc_id']
                
                # Check if this calculation already has properties extracted
                has_properties = self._calculation_has_properties(calc_id)
                
                if not has_properties:
                    print(f"  🔍 Processing completed calculation: {calc_id}")
                    
                    # Extract and store properties
                    self.extract_and_store_properties(calc)
                    
                    # Update material information 
                    self.update_material_information(calc)
                else:
                    print(f"  ✅ Skipping {calc_id} - properties already extracted")
                
            except Exception as e:
                material_id = calc_info.get('material_id', 'unknown')
                calc_type = calc_info.get('calc_type', 'unknown')
                print(f"  ❌ Error processing {material_id}_{calc_type}: {e}")
    
    def _find_calculation_by_output_file(self, output_file: str) -> Optional[Dict]:
        """Find a calculation in the database by its output file path.

        A recovered run can write the output of the failed run it supersedes
        (the same deck name in the same folder): the newest completed row owns
        it, else the newest row that is not a superseded ('resubmitted') one."""
        try:
            with self.db._get_connection() as conn:
                cursor = conn.execute(
                    "SELECT * FROM calculations WHERE output_file = ? "
                    "ORDER BY (status = 'resubmitted'), (status != 'completed'), created_at DESC, rowid DESC",
                    (output_file,)
                )
                row = cursor.fetchone()
                return dict(row) if row else None
        except:
            return None
    
    def _calculation_has_properties(self, calc_id: str) -> bool:
        """Check if a calculation already has properties extracted."""
        try:
            with self.db._get_connection() as conn:
                cursor = conn.execute(
                    "SELECT COUNT(*) FROM properties WHERE calc_id = ?",
                    (calc_id,)
                )
                count = cursor.fetchone()[0]
                return count > 0
        except:
            return False
            
    def _trigger_workflow_progression(self):
        """Trigger workflow progression using the workflow engine."""
        if not self.enable_tracking:
            return
            
        try:
            print("  Triggering workflow progression...")
            
            # Import and use WorkflowEngine for proper workflow handling
            from mace.workflow.engine import WorkflowEngine
            
            # Determine the correct base directory for workflow engine
            if self.is_workflow_context and hasattr(self, 'workflow_root'):
                # Use the workflow root directory when in workflow context
                base_dir = str(self.workflow_root)
            else:
                # Use the d12_dir for non-workflow contexts
                base_dir = str(self.d12_dir)
            
            # Initialize workflow engine with same database and correct base directory
            workflow_engine = WorkflowEngine(self.db_path, base_dir)
            
            # Process completed calculations and generate next steps
            new_calc_ids = workflow_engine.process_completed_calculations()
            
            if new_calc_ids > 0:
                print(f"  Workflow engine initiated {new_calc_ids} new workflow steps")
                print("  Automatic progression to next calculation type initiated")
            else:
                print("  No new workflow steps needed at this time")
                
        except ImportError as e:
            print(f"  Could not import workflow_engine: {e}")
            print("  Falling back to basic queue processing")
            self.process_new_d12_files()
        except Exception as e:
            if dbsafety.is_busy(e):
                # the callback decides (retry the locked run, or, after a
                # submission, record its own row and leave the rest to the next sweep)
                raise
            print(f"  Error in workflow progression: {e}")
            print("  Check workflow engine and database integrity")
        
    def load_legacy_status(self):
        """Load legacy job status for backward compatibility."""
        default_status = {"submitted": {}, "pending": [], "completed": []}
        
        status_paths = [
            self.legacy_status_file,
            Path.home() / self.legacy_status_file.name,
            Path(tempfile.gettempdir()) / self.legacy_status_file.name
        ]
        
        for status_path in status_paths:
            if status_path.exists():
                try:
                    with open(status_path, 'r') as f:
                        data = json.load(f)
                        print(f"Loaded legacy status from {status_path}")
                        return data
                except Exception as e:
                    print(f"Error reading legacy status file {status_path}: {e}")
                    
        return default_status
        
    def save_legacy_status(self):
        """Save legacy status for backward compatibility."""
        try:
            links.stop(self.legacy_status_file)
            with open(self.legacy_status_file, 'w') as f:
                json.dump(self.legacy_job_status, f, indent=2)
        except Exception as e:
            print(f"Warning: Could not save legacy status: {e}")
            
    def create_calculation_folder(self, material_id: str, calc_type: str,
                                  source_file=None, work_dir=None) -> Path:
        """
        Create organized folder structure for calculations.

        Structure:
        - Workflow: Uses existing workflow structure (no new folders created)
        - Standard (organize_outputs=True): base_dir/calc_type/material_id/
        - In-place (organize_outputs=False): the source file's own directory, with no
          new folders created (manual `mace manager` default). Requires source_file.

        ``work_dir``: the folder recorded for the calculation being submitted
        again (error recovery). In a workflow it is used as it is: a later
        step's folder is named after its calculation (step_002_SP/A_sp), not
        the material, and the current directory can be another job's.
        """
        if self.is_workflow_context and hasattr(self, 'workflow_root'):
            if work_dir and Path(work_dir).is_dir():
                return Path(work_dir)
            # In workflow context, don't create new folders
            # The workflow executor has already created the proper structure
            # Just return the current directory if we're already in the right place
            cwd = Path.cwd()
            
            # Check if we're in a material-specific directory already
            if cwd.name == material_id or cwd.parent.name.startswith('step_'):
                return cwd
            
            # Otherwise, try to find the material directory in workflow outputs
            workflow_outputs = self.workflow_root / "workflow_outputs"
            if workflow_outputs.exists():
                # Look for the material directory in any workflow/step
                for workflow_dir in workflow_outputs.iterdir():
                    if workflow_dir.is_dir() and workflow_dir.name.startswith('workflow_'):
                        for step_dir in workflow_dir.iterdir():
                            if step_dir.is_dir() and step_dir.name.startswith('step_'):
                                material_dir = step_dir / material_id
                                if material_dir.exists():
                                    return material_dir
            
            # If not found, fall back to the current directory
            # This shouldn't happen in normal workflow operation
            print(f"Warning: no folder of {material_id} under {workflow_outputs}; "
                  f"submitting from the current directory ({cwd})")
            return cwd
        else:
            if not self.organize_outputs and source_file is not None:
                # In-place: submit the file where it already lives; no copying, no
                # <calc_type>/<material_id>/ tree. The DB still records this as work_dir.
                return Path(source_file).resolve().parent
            # Standard behavior - create folder structure
            calc_type_dir = self.d12_dir / calc_type.lower()
            material_dir = calc_type_dir / material_id
            material_dir.mkdir(parents=True, exist_ok=True)
            return material_dir
        
    def extract_material_info_from_d12(self, d12_file: Path) -> Tuple[str, str, Dict]:
        """Extract material information from .d12 file."""
        material_id = create_material_id_from_file(d12_file)
        # the folder build's reading of the deck (U-297): the formula a failed run keeps is a build's
        from mace.codes.crystal.formula_extractor import registration_info
        formula = registration_info(d12_file)["formula"]
        
        # Extract additional info from d12 file
        metadata = {
            'original_file': str(d12_file),
            'file_size': d12_file.stat().st_size,
            'created_time': datetime.fromtimestamp(d12_file.stat().st_ctime).isoformat()
        }
        
        # Try to determine calculation type from filename or content
        calc_type = self.determine_calc_type_from_file(d12_file)
        metadata['detected_calc_type'] = calc_type
        
        return material_id, formula, metadata
        
    def determine_calc_type_from_file(self, d12_file: Path) -> str:
        """Determine calculation type from the deck's records, else its name.

        The records decide: a .d12 is OPT (OPTGEOM), FREQ (FREQCALC) or SP, a
        .d3 is TRANSPORT (BOLTZTRA), CHARGE+POTENTIAL (ECH3/POT3/ECHG/POTC),
        ORBITALS, COOP (COOP/COHP), XFAC, SPOLBP (POLARI/SPOLBP), DOSS or BAND. The file name only breaks a tie. MACE chains the type
        into every follow-up name ("X_opt_..._optimized_sp_..._optimized",
        "..._optimized_charge+potential.d3"), so name substrings such as
        "_opt" read nearly every chained SP, FREQ and properties deck as OPT,
        and `mace submit` then sent .d3 decks to the CRYSTAL SCF script.
        """
        is_d3 = d12_file.suffix.lower() == '.d3'
        try:
            with open(d12_file, 'r', errors='ignore') as f:
                # Whole lines only, never the .d12 title (line 1) or a BAND
                # title: MACE titles decks after the file name.
                records = deck_records(f.read(), is_d3=is_d3)
        except OSError:
            records = None
        name_type = calc_type_from_filename(d12_file.name)

        if is_d3:
            calc_type = d3_calc_type(records) if records is not None else None
            if calc_type:
                return calc_type
            # Still a properties deck: keep it on the properties script
            return name_type if name_type in PROPERTY_CALC_TYPES else 'BAND'

        if records is not None:
            return d12_calc_type(records)
        return name_type if name_type in ('OPT', 'SP', 'FREQ') else 'SP'

    def submit_calculation(self, d12_file: Path, calc_type: str = None,
                          material_id: str = None, prerequisite_calc_id: str = None,
                          job_script_override: Path = None,
                          carry_resources_from: Path = None,
                          work_dir: Path = None, stamp=None, settings: Dict = None,
                          template: str = None, branch: int = None) -> Optional[str]:
        """
        Submit a calculation with material tracking.

        Args:
            d12_file: Path to .d12 input file
            calc_type: Type of calculation (OPT, SP, BAND, DOSS)
            material_id: Material ID (generated if None)
            prerequisite_calc_id: Calculation this depends on
            job_script_override: A ready-made SLURM script to submit directly
                instead of regenerating one from the template. Used by error
                recovery to honor a bumped --mem/--time script.
            carry_resources_from: A job script whose SLURM resource lines
                (ntasks, memory, walltime, partition, exclude, account, ...)
                replace the template's in the generated script. Used by error
                recovery so a fixed deck keeps the original job's resources.
            work_dir: The folder recorded for the calculation submitted
                again (error recovery; create_calculation_folder).
            stamp: ``stamp(calc_id, calc_type)`` writes the workflow settings
                into the new row before it is submitted (the queue budget
                reads the workflow's max_jobs from them).
            settings: the settings_json the new row is created with (a
                recorded job's recovery: its run_mode, from the first write).
            template: the job-script template to write the job from instead
                of the calculation type's (a workflow step's own, recovered).
            branch: the sampled-frame branch of the calculation submitted
                again: its deck and job keep the branch's ``_f<i>``.

        Returns:
            calc_id if successful, None if failed
        """
        # A two-component restart (GUESSPSO/GUESSPNOSO) with no density
        # matrix beside the deck would stop in CRYSTAL: not submitted.
        from mace.submission.preflight import restart_file_problem
        missing = restart_file_problem(d12_file)
        if missing:
            print(f"    Not submitting {Path(d12_file).name}: {missing}")
            return None
        # An ORBITALS deck known to fail (mace preflight's check): not submitted.
        orbitals = _orbitals_deck_refusal(d12_file)
        if orbitals:
            print(f"    Not submitting {Path(d12_file).name}: {orbitals}")
            return None

        material_id, calc_type, calc_dir, calc_input_file, calc_id = self._prepare_calculation(
            d12_file, calc_type, material_id, prerequisite_calc_id, work_dir=work_dir, settings=settings,
            branch=branch)
        if stamp and calc_id:
            stamp(calc_id, calc_type)

        # Submit to SLURM (through the user-wide queue budget: a job that
        # does not fit leaves this row held, and a drain submits it later)
        extra = {'carry_resources_from': carry_resources_from} if carry_resources_from else {}
        if template:
            extra['template'] = template
        budget.clear_last()
        with budget.row(self.db_path if self.enable_tracking else None, calc_id):
            slurm_job_id = self.submit_to_slurm(calc_input_file, calc_dir, calc_type,
                                                submit_script_override=job_script_override, **extra)

        return self._record_submission(calc_id, calc_input_file, calc_dir, material_id,
                                       calc_type, slurm_job_id, job_script_override)

    def material_for_run(self, name: str, input_file, row, *, output_file=None, parent=None, code=None,
                         keeps_name: bool = True) -> str:
        """The material a recorded run of the name ``name`` joins (``names_join.material_for``: a magnetic study's,
        the parent's or a lineage record's parent's; the material of the name when the run is the same input,
        continues one of its runs or is the same structure; else one of its own, ``<name>_<folder>``), created from
        ``row()`` (``create_material``'s other columns) when the database has none of that id. A second input joined
        by its bytes or its structure is added to the material's ``inputs``. The one line of a material of its own
        goes to stderr after ``note_prefix``, with the name the run's files keep when they keep it (``keeps_name``:
        in place). Returns the material id."""
        from mace.database.names_join import material_for
        path = Path(os.path.abspath(str(input_file)))
        join = material_for(self.db, name, path, output_path=output_file, parent=parent, code=code)
        material_id = join.material_id
        if not self.db.get_material(material_id):
            columns = dict(row())
            columns['metadata'] = {**(columns.get('metadata') or {}), **join.metadata}
            self.db.create_material(material_id=material_id, **columns)
        elif join.metadata:
            with self.db._get_connection() as conn:
                held = conn.execute("SELECT metadata_json FROM materials WHERE material_id = ?",
                                    (material_id,)).fetchone()
                try:
                    metadata = json.loads(held[0]) if held and held[0] else {}
                except ValueError:
                    metadata = None             # not ours to rewrite
                if isinstance(metadata, dict):
                    metadata.update(join.metadata)
                    conn.execute("UPDATE materials SET metadata_json = ?, updated_at = ? WHERE material_id = ?",
                                 (json.dumps(metadata), datetime.now().isoformat(), material_id))
        if join.line:
            # the path as the working folder names it (the line holds the absolute one it was asked with)
            try:
                shown = os.path.relpath(path)
            except ValueError:                  # another drive (Windows)
                shown = '..'
            line = join.line.replace(str(path), str(input_file) if shown.startswith('..') else shown)
            if keeps_name:
                line += f"; its files keep the name {name}"
            print(getattr(self, 'note_prefix', '') + line, file=sys.stderr, flush=True)
        return material_id

    def _prepare_calculation(self, d12_file: Path, calc_type: str = None,
                             material_id: str = None, prerequisite_calc_id: str = None,
                             work_dir: Path = None, settings: Dict = None, branch: int = None):
        """Material row, calculation folder, input copy and calculation row of
        one submission (created with ``settings``; ``branch`` as submission_target takes it): everything
        submit_calculation does before sbatch.
        Returns (material_id, calc_type, calc_dir, calc_input_file, calc_id)."""
        # Extract material information
        named = material_id is not None
        if material_id is None:
            material_id, formula, metadata = self.extract_material_info_from_d12(d12_file)
            _callback_log(f"    Enhanced QM: extracted material_id='{material_id}' from {d12_file.name}")
        else:
            from mace.codes.crystal.formula_extractor import registration_info
            formula = registration_info(d12_file)["formula"]
            metadata = {}
            _callback_log(f"    Enhanced QM: using provided material_id='{material_id}' for {d12_file.name}")
            
        if calc_type is None:
            calc_type = self.determine_calc_type_from_file(d12_file)
            
        # Create material record if it doesn't exist: a material the caller names (a workflow step, a recovery)
        # as before; else the material of the deck's name only when it is the same input, continues one of its
        # runs or is the same structure (names_join.material_for), a parent's first
        if self.enable_tracking:
            from mace.codes.crystal.formula_extractor import registration_info

            def row():
                return dict(formula=formula, dimensionality=registration_info(d12_file)["dimensionality"] or 'CRYSTAL',
                            source_type='d12', source_file=str(d12_file), metadata=metadata)
            if named:
                if not self.db.get_material(material_id):
                    self.db.create_material(material_id=material_id, **row())
            else:
                # in place the deck, the job and the output keep the deck's name whatever material it joins
                in_place = (not self.organize_outputs) and (not self.is_workflow_context)
                material_id = self.material_for_run(material_id, d12_file, row, parent=prerequisite_calc_id,
                                                    keeps_name=in_place)

        # Create calculation folder (organized) or resolve in-place directory.
        # (a recovery resubmission passes the failed calculation's recorded folder: work_dir)
        calc_dir, calc_input_file = self.submission_target(d12_file, calc_type, material_id, work_dir=work_dir,
                                                           branch=branch)

        in_place = (not self.organize_outputs) and (not self.is_workflow_context)
        if not in_place:
            # Copy input file to calculation directory. A recovery
            # resubmission can hand us the previous round's copy — the very
            # same path — and shutil then raised SameFileError, killing the
            # resubmission (phase-3 QA: 3,4^2T7_CA second memory bump).
            if Path(d12_file).resolve() != calc_input_file.resolve():
                shutil.copy2(d12_file, calc_input_file)
                # its parent record goes with it, naming the same parent from the new folder
                from mace.codes import parent_run
                parent_run.copy_record(d12_file, calc_input_file)
                # A 2c restart's staged matrix goes with its deck, renamed:
                # the .f20, or for GUESSPSO without one the job's own .f9
                # (what the job script stages as fort.20 for each).
                staged = Path(d12_file).with_suffix('.f20')
                own_f9 = Path(d12_file).with_suffix('.f9')
                guess = two_component_guess(Path(d12_file).read_text(errors='replace'))
                if staged.is_file() and guess:
                    shutil.copy2(staged, calc_input_file.with_suffix('.f20'))
                elif guess == 'GUESSPSO' and own_f9.is_file() and own_f9.stat().st_size > 0:
                    shutil.copy2(own_f9, calc_input_file.with_suffix('.f9'))
        
        # Create calculation record
        calc_id = None
        if self.enable_tracking:
            _callback_log(f"    Enhanced QM: creating calculation record for {material_id} {calc_type}")
            calc_id = self.db.create_calculation(
                material_id=material_id,
                calc_type=calc_type,
                input_file=str(calc_input_file),
                work_dir=str(calc_dir),
                prerequisite_calc_id=prerequisite_calc_id,
                settings=settings
            )
            from mace.codes.next import store_deck_lineage    # a deck mace next wrote from another code's run
            store_deck_lineage(self.db, calc_id, d12_file)
            _callback_log(f"    Enhanced QM: created calc_id='{calc_id}'")
        return material_id, calc_type, calc_dir, calc_input_file, calc_id

    def submission_target(self, d12_file: Path, calc_type: str, material_id: str,
                          work_dir: Path = None, branch: int = None) -> Tuple[Path, Path]:
        """(calculation folder, input file submitted) for a deck: the deck
        itself in place, else <material_id>_<calc_type>.d12/.d3 in the
        calculation folder (which the organized mode creates). ``work_dir``:
        the folder recorded for a calculation being resubmitted (a workflow
        step's own), as submit_calculation takes it. ``branch``: the
        sampled-frame branch of that calculation: the name ends in its
        ``_f<i>``, so two branches of one material never share a job name or
        its scratch folder. An organized target that
        holds another input's deck is refused (DeckTargetTaken, N-09)."""
        calc_dir = self.create_calculation_folder(material_id, calc_type, source_file=d12_file,
                                                  work_dir=work_dir)
        if (not self.organize_outputs) and (not self.is_workflow_context):
            # Submit the original file as-is: no copy, no rename, no extra subfolder.
            return calc_dir, Path(d12_file).resolve()
        if calc_type.rstrip('0123456789') == 'TAU':
            # the strained single points of a TAU step share its folder: each
            # keeps its own deck name (its strain), a recovery deck included
            target = calc_dir / Path(d12_file).name
        else:
            is_d3_calc = calc_type.rstrip('0123456789') in ['BAND', 'DOSS', 'TRANSPORT', 'CHARGE+POTENTIAL', 'ORBITALS', 'COOP', 'XFAC', 'SPOLBP']
            file_extension = '.d3' if is_d3_calc else '.d12'
            tag = f"_f{branch}" if branch is not None else ""
            target = calc_dir / f"{material_id}_{calc_type.lower()}{tag}{file_extension}"
        # another input's deck there is never written over
        _refuse_taken_target(self, target, d12_file, work_dir)
        return calc_dir, target

    def _record_submission(self, calc_id, calc_input_file: Path, calc_dir: Path,
                           material_id: str, calc_type: str, slurm_job_id,
                           job_script_override: Path = None) -> Optional[str]:
        """Record one submitted job (or its failure): everything
        submit_calculation does after sbatch."""
        if slurm_job_id:
            # Update tracking database
            if self.enable_tracking and calc_id:
                self.db.update_calculation_status(
                    calc_id,
                    'submitted',
                    slurm_job_id=slurm_job_id
                )
                if not job_script_override:
                    self._record_site_module(calc_id)
                # Record the SLURM script that was ACTUALLY submitted so the
                # memory/timeout recovery handlers (which edit resource
                # directives) can find it. On a recovered resubmission that is
                # the bumped *_recovery_N.sh override — recording the original
                # generated script instead made every subsequent bump restart
                # from the original resources (escalation plateaued at one
                # bump instead of compounding).
                try:
                    if job_script_override:
                        submitted_script = Path(job_script_override)
                    else:
                        submitted_script = calc_dir / f"{calc_input_file.stem}.sh"
                    if submitted_script.exists():
                        with self.db._get_connection() as conn:
                            conn.execute(
                                "UPDATE calculations SET job_script = ? WHERE calc_id = ?",
                                (str(submitted_script), calc_id)
                            )
                except Exception:
                    pass
                
            # Update legacy tracking
            self.legacy_job_status["submitted"][slurm_job_id] = {
                "file": str(calc_input_file),
                "calc_id": calc_id,
                "material_id": material_id,
                "calc_type": calc_type,
                "submitted_time": datetime.now().isoformat()
            }
            self.save_legacy_status()
            
            print(f"Submitted {calc_type} calculation for {material_id}: Job {slurm_job_id}")
            return calc_id
        outcome = budget.last_outcome()
        if outcome is not None and outcome.held and self.enable_tracking and calc_id:
            # Held under the queue budget: the row keeps the job script that
            # a drain submits; it starts as slots free up.
            if not job_script_override:
                self._record_site_module(calc_id)
            try:
                submitted_script = Path(job_script_override) if job_script_override \
                    else calc_dir / f"{calc_input_file.stem}.sh"
                if submitted_script.exists():
                    with self.db._get_connection() as conn:
                        conn.execute("UPDATE calculations SET job_script = ? WHERE calc_id = ?",
                                     (str(submitted_script), calc_id))
            except Exception:
                pass
            if outcome.message == "held until the queue drain":
                # the completion step's own drain submits it at the end of this step (the queue is not full)
                print("  Queued: submitted at the end of this step")
                return calc_id
            why = budget.REASON_WORDS.get(outcome.reason, outcome.reason)
            print(f"Held {calc_type} calculation for {material_id} ({why}): "
                  f"it is submitted as queue slots free up")
            return calc_id
        print(f"Failed to submit calculation for {material_id}")
        return None
            
    def _generate_batch_script(self, input_file: Path, work_dir: Path,
                               calc_type: str) -> Tuple[str, Optional[object]]:
        """Write <job>.sh for a job array member without submitting it.

        The generator branch of submit_to_slurm (walltime template, generator
        run, database path export) without its sbatch, and with an sbatch on
        PATH that refuses to submit. Returns ('generated', <job>.sh),
        ('submitted', job_id) when the generator submitted the job itself all
        the same, or ('single', None) when the job goes through
        submit_to_slurm as an ordinary job (not a generator, or a generator
        that submits its own script).
        """
        from mace.submission import job_array
        submit_script = self._get_submit_script_for_calc_type(calc_type)
        if not submit_script or not Path(submit_script).exists():
            return 'single', None
        try:
            content = Path(submit_script).read_text()
        except OSError:
            return 'single', None
        if not ('echo \'#!/bin/bash --login\' >' in content or 'echo "#SBATCH' in content):
            return 'single', None
        original_cwd = os.getcwd()
        try:
            os.chdir(work_dir)
            job_name = input_file.stem
            script_path = Path(submit_script)
            if not trust.may_run(script_path, getattr(self, 'db_path', '')) or \
                    self._job_script_is_a_link(work_dir / f"{job_name}.sh"):
                return 'single', None
            print(f"  Running script generator: {script_path.name}")
            site_gen, site_cleanup = self._site_generator(script_path, work_dir, calc_type, input_file)
            if site_gen is None:
                return 'single', None
            script_path = self._template_with_walltime(site_gen, work_dir) or site_gen
            env, marker = job_array.sbatch_shim()
            try:
                result = subprocess.run(['bash', str(script_path), job_name],
                                        capture_output=True, text=True, env=env)
                kind, value = job_array.generator_outcome(result, marker)
            finally:
                job_array.cleanup_shim(marker)
                site_cleanup()
            if kind == 'submitted':
                return kind, value
            if kind == 'shim':
                print(f"  {script_path.name} submits its job itself: submitted as a normal job")
                return 'single', None
            if result.returncode != 0:
                return 'single', None
            generated_script = work_dir / f"{job_name}.sh"
            if not generated_script.exists():
                return 'single', None
            print(f"  Found generated script: {generated_script}")
            self._export_db_path(generated_script)
            trust.wrote_script(generated_script)
            return 'generated', generated_script
        finally:
            os.chdir(original_cwd)

    @staticmethod
    def _job_script_is_a_link(script: Path) -> bool:
        """The template would write through a link at ``script``: said, and kept as the reason of the failed submit."""
        why = links.refusal(script)
        if why:
            print(f"  {why}")
            budget._set_last(budget.Outcome("failed", message=why, returncode=1))
        return bool(why)

    @staticmethod
    def _carry_resources(original_name: str, original_text: str, generated: Path) -> None:
        """Put the SLURM resource lines of the failed job's script (its name
        and text) into ``generated``, its recovery deck's fresh script; keep
        the template's when that script is not one MACE can read."""
        from mace.submission.job_resources import carry_resources
        try:
            text, carried = carry_resources(original_text, Path(generated).read_text())
        except (OSError, UnicodeDecodeError):
            text, carried = None, []
        if text is None:
            print(f"  {original_name} is not a job script MACE can read: "
                  f"{Path(generated).name} keeps the template's resources")
            return
        Path(generated).write_text(text)
        print(f"  Kept the resources of {original_name} ({', '.join(carried)})")

    def _sbatch_generated(self, script: Path, work_dir: Path) -> Optional[str]:
        """sbatch <job>.sh from its directory, as submit_to_slurm does."""
        original_cwd = os.getcwd()
        try:
            os.chdir(work_dir)
            outcome = scheduler_submit(['sbatch', str(script)], work_dir)   # note_submission() inside
            if outcome.submitted:
                return outcome.job_id
            if not outcome.held:
                print(f"Error submitting batch file: {outcome.message}")
            return None
        finally:
            os.chdir(original_cwd)

    def submit_calculations_as_arrays(self, files: List[Path], max_running: Optional[int] = None,
                                      stamp=None, folders=None) -> List[Tuple[Optional[str], Optional[str]]]:
        """`mace submit --array --track`: submit_calculation for many decks,
        with the job scripts of identical requests submitted as job arrays.

        Every deck gets the row, folder, input copy and job script
        submit_calculation gives it. Then the scripts are grouped by request
        (mace.submission.job_array): the arrays are submitted held, every
        row of the wave is written in one transaction (slurm_job_id A_T,
        job_script = the deck's own script, settings.slurm_array), and the
        arrays are released. A deck with a request of its own, or whose
        generator submits by itself, goes in as an ordinary job. If any array
        is refused, the held ones are removed and no row gets a job id (as a
        failed single submission leaves it). ``stamp(calc_id, calc_type)``
        writes the workflow settings first (--progress). ``folders`` maps a
        deck (str path) to its (material_id, folder): a workflow's first step,
        staged in its step folder (--progress, --progress-plan), whose arrays
        are written in that step's folder (workflow_outputs/<id>/
        step_NNN_<TYPE>/.mace_arrays, as the workflow's later steps), not in
        the decks' folder.
        Returns [(calc_id, job_id or None)].
        """
        from mace.submission import job_array
        results: List[Tuple[Optional[str], Optional[str]]] = []
        members, deferred, pending = [], [], []
        from mace.submission.preflight import restart_file_problem
        for f in files:
            # A two-component restart with no density matrix beside the deck
            # would stop in CRYSTAL: not submitted (as in submit_calculation).
            missing = restart_file_problem(f) or _orbitals_deck_refusal(f)
            if missing:
                print(f"    Not submitting {Path(f).name}: {missing}")
                results.append((None, None))
                continue
            try:
                mid, folder = (folders or {}).get(str(f), (None, None))
                prep = self._prepare_calculation(Path(f), material_id=mid, work_dir=folder)
            except Exception as e:
                print(f"  Failed to prepare {Path(f).name}: {e}")
                results.append((None, None))
                continue
            material_id, calc_type, calc_dir, calc_input_file, calc_id = prep
            if stamp and calc_id:
                stamp(calc_id, calc_type)
            kind, value = self._generate_batch_script(calc_input_file, calc_dir, calc_type)
            if kind == 'generated':
                self._record_site_module(calc_id)
                members.append(job_array.ArrayMember(
                    dir=Path(calc_dir), job=calc_input_file.stem, script=Path(value),
                    calc_id=calc_id, kind='d3' if calc_input_file.suffix == '.d3' else 'd12',
                    data={'prep': prep}))
            elif kind == 'submitted':
                print(f"  {calc_input_file.name}: its job script generator submitted the job "
                      f"itself (job {value}); not part of an array")
                results.append((calc_id, self._record_submission(
                    calc_id, calc_input_file, calc_dir, material_id, calc_type, value) and value))
            else:
                deferred.append(prep)

        # the folder each member's arrays go in: a staged first step's step
        # folder, else the decks' folder
        staged = {Path(folder).resolve() for _mid, folder in (folders or {}).values() if folder}
        by_base: Dict[Path, list] = {}
        for m in members:
            base = Path(m.dir).resolve().parent if Path(m.dir).resolve() in staged else Path(self.d12_dir)
            by_base.setdefault(base, []).append(m)
        try:
            planned = [(base, *job_array.plan_groups(ms)) for base, ms in by_base.items()]
        except job_array.ArrayRefusal as e:
            print(f"Error: {e}")
            return results + [(m.calc_id, None) for m in members] + \
                [(p[4], None) for p in deferred]
        singles = [s for _base, _groups, ones in planned for s in ones]

        def label(groups):
            types = {m.data['prep'][1].lower() for g in groups for m in g.members}
            return types.pop() if len(types) == 1 else 'mixed'
        try:
            prepared = [p for base, groups, _singles in planned if groups
                        for p in job_array.prepare_arrays(groups, base, label(groups), max_running)]
        except Exception as e:
            print(f"Error: could not write the job arrays: {e}")
            return results + [(m.calc_id, None) for m in members] + \
                [(p[4], None) for p in deferred]

        def record_rows(subs):
            rows = []
            for p in subs:
                for i, m in enumerate(p.members):
                    rows.append({'calc_id': m.calc_id, 'slurm_job_id': p.task_id(i),
                                 'job_script': str(m.script),
                                 'slurm_array': {'array_job_id': p.array_job_id, 'task': i,
                                                 'tag': p.tag,
                                                 'array_dir': str(p.array_dir.resolve())}})
            if self.enable_tracking:
                self.db.update_array_rows(rows)
            for p in subs:
                for i, m in enumerate(p.members):
                    material_id, calc_type, calc_dir, calc_input_file, calc_id = m.data['prep']
                    self.legacy_job_status["submitted"][p.task_id(i)] = {
                        "file": str(calc_input_file), "calc_id": calc_id,
                        "material_id": material_id, "calc_type": calc_type,
                        "submitted_time": datetime.now().isoformat()}
            self.save_legacy_status()

        held_members = []

        def hold_overflow(rest, reason='budget'):
            # the tasks the queue budget has no room for: each row is held
            # with its own job script, which a drain submits as a single job
            for m in rest:
                held_members.append(m)
                if self.enable_tracking and m.calc_id:
                    budget.hold_row(budget.RowRef(str(Path(self.db_path).resolve()), m.calc_id), reason,
                                    ['sbatch'] + [str(Path(m.script).resolve())], Path(m.dir).resolve())
                    with self.db._get_connection() as conn:
                        conn.execute("UPDATE calculations SET job_script = ? WHERE calc_id = ?",
                                     (str(m.script), m.calc_id))

        try:
            with trust.acting_for(getattr(self, 'db_path', '')):
                subs = job_array.submit_prepared(prepared, record_rows, on_overflow=hold_overflow) \
                    if prepared else []
        except (job_array.ArrayRefusal, job_array.ArraySubmitError) as e:
            print(f"Error: {e}")
            hint = job_array.invalid_account_hint(str(e))
            if hint:
                print(f"  {hint}")
            print("  Nothing of this submission was left in the queue; the calculations "
                  "are recorded without a job id.")
            return results + [(m.calc_id, None) for m in members] + \
                [(p[4], None) for p in deferred]
        if held_members:
            print(f"Held {len(held_members)} calculation(s) under the queue budget "
                  f"({budget.resolve(quiet=True).describe()}); they are submitted as slots free up")
            results.extend((m.calc_id, None) for m in held_members)
        for p in subs:
            for i, m in enumerate(p.members):
                material_id, calc_type = m.data['prep'][0], m.data['prep'][1]
                print(f"Submitted {calc_type} calculation for {material_id}: Job {p.task_id(i)}")
                results.append((m.calc_id, p.task_id(i)))
        for m, reason in singles:
            material_id, calc_type, calc_dir, calc_input_file, calc_id = m.data['prep']
            print(f"  {calc_input_file.name}: {reason}")
            budget.clear_last()
            with budget.row(self.db_path if self.enable_tracking else None, calc_id):
                job_id = self._sbatch_generated(Path(m.script), Path(calc_dir))
            results.append((calc_id, job_id if self._record_submission(
                calc_id, calc_input_file, calc_dir, material_id, calc_type, job_id) else None))
        for material_id, calc_type, calc_dir, calc_input_file, calc_id in deferred:
            budget.clear_last()
            with budget.row(self.db_path if self.enable_tracking else None, calc_id):
                job_id = self.submit_to_slurm(calc_input_file, calc_dir, calc_type)
            results.append((calc_id, job_id if self._record_submission(
                calc_id, calc_input_file, calc_dir, material_id, calc_type, job_id) else None))
        job_array.summarize(subs, singles, max_running)
        return results

    def _site_generator(self, script_path: Path, work_dir: Path, calc_type: Optional[str] = None,
                        deck: Optional[Path] = None):
        """(generator, cleanup): MACE's own template with this site's account,
        partition and modules (mace/submission/site.py), as a copy beside the
        job when anything differs; any other script as it is. Inside a SLURM
        job (a completion callback) the CRYSTAL module is the one the job
        loaded, never a new probe. (None, cleanup) when a site setting is
        invalid: nothing is generated. ``calc_type`` adds its
        [resources.<TYPE>] table; ``deck`` its size-aware suggestion when
        the site turned them on ([resources] auto)."""
        self._last_site_resolution = None
        try:
            from mace.submission import site
        except ImportError:          # pragma: no cover
            return script_path, (lambda: None)
        try:
            auto = None
            if deck is not None:
                deck_path = Path(deck) if Path(deck).is_absolute() else Path(work_dir) / Path(deck).name
                auto = site.auto_for(deck_path, None, calc_type)
                site.say_suggestion(auto, [deck_path.name])
            gen, cleanup, res = site.generator_for(script_path, None, work_dir, calc_type=calc_type, auto=auto)
        except site.SiteConfigError as e:
            print(f"Error: {e}")
            return None, (lambda: None)
        self._last_site_resolution = res
        return gen, cleanup

    def _record_site_module(self, calc_id) -> None:
        """settings_json.crystal_module of a new calculation row: the CRYSTAL
        module its job script loads (and a note when it differs from the
        module its parent calculation ran with)."""
        res = getattr(self, '_last_site_resolution', None)
        if res is None or not (self.enable_tracking and calc_id):
            return
        if res.source == "unchecked" or not res.modules:   # nothing known to record (no module system, bin_dir)
            return
        try:
            self.db.update_calculation_settings(
                calc_id, {"crystal_module": res.module, "crystal_module_source": res.source}, merge=True)
            calc = self.db.get_calculation(calc_id) or {}
            parent_id = calc.get('prerequisite_calc_id')
            if parent_id:
                parent = self.db.get_calculation(parent_id) or {}
                before = json.loads(parent.get('settings_json') or '{}').get('crystal_module')
                if before and before != res.module:
                    print(f"Follow-up {calc_id} loads {res.module}, its parent ran with {before}: "
                          f"results of different CRYSTAL builds are mixed in this chain.")
        except Exception as e:
            print(f"  Warning: could not record the CRYSTAL module of {calc_id}: {e}")

    def _template_with_walltime(self, script_path: Path, work_dir: Path) -> Optional[Path]:
        """A copy of the generator template with ``-t`` set to the override.

        Returns None when no override is configured (callers fall back to the
        original template). The copy lives beside the job so a failed run leaves
        the evidence in place, and is regenerated per submission.
        """
        walltime = getattr(self, 'walltime_override', None)
        if not walltime:
            return None
        try:
            text = Path(script_path).read_text()
            # The real templates build the value from shell vars:
            #     time=7 ; wall=-00:00:00 ; timewall=$time$wall
            #     echo '#SBATCH -t '$timewall >> $1.sh
            # so the WHOLE emit line is replaced with a literal (the same thing
            # mace/submission/crystal.py's create_custom_slurm_script does).
            # Patching only the quoted part left `-t 2:00:007-00:00:00` and the
            # job was rejected -- see HPCC job 15337604.
            new_text, n = re.subn(r"(?m)^\s*echo\s+'#SBATCH\s+-t\s*'?.*$",
                                  f"echo '#SBATCH -t {walltime}' >> $1.sh", text)
            if not n:
                print(f"  Warning: no -t directive in {Path(script_path).name}; "
                      f"walltime override not applied")
                return None
            out = Path(work_dir) / f".{Path(script_path).stem}_walltime.sh"
            out.write_text(new_text)
            out.chmod(0o755)
            print(f"  Walltime override: {walltime}")
            return out
        except Exception as e:
            print(f"  Warning: could not apply walltime override: {e}")
            return None

    def _export_db_path(self, job_script: Path) -> None:
        """Tell the job's completion callback which database recorded it.

        Without a workflow context the callback opened materials.db in the
        job directory. For an --organize job (<calc_type>/<material>/) or a
        --d12-dir away from the database that is a new, empty database, so
        the record the manager wrote never left 'submitted'. The generators
        pass MACE_DB_PATH to the callback as --db-path.
        """
        if not (self.enable_tracking and self.db_path):
            return
        why = links.refusal(job_script)
        if why:
            print(f"  {why}: the end of the job is recorded without the path of its database")
            return
        try:
            db_file = str(Path(self.db_path).resolve())
            if any(c in db_file for c in '"$`\\\n'):
                return
            lines = job_script.read_text().split('\n')
            if any(l.startswith('export MACE_DB_PATH=') for l in lines):
                return
            for i, line in enumerate(lines):
                if line.startswith('export JOB='):
                    lines.insert(i + 1, f'export MACE_DB_PATH="{db_file}"')
                    # the cksum marker covers the script as written, this line included;
                    # a script edited by hand keeps its old marker, so it stays edited
                    from mace.submission.job_resources import _restamp
                    from mace.submission.job_script_age import generated_unmodified
                    text = '\n'.join(lines)
                    with trust.editing(job_script):
                        job_script.write_text(_restamp(text) if generated_unmodified(job_script) else text)
                    return
        except OSError as e:
            print(f"  Warning: could not record the database path in {job_script.name}: {e}")

    def submit_to_slurm(self, input_file: Path, work_dir: Path, calc_type: str,
                        submit_script_override: Path = None,
                        carry_resources_from: Path = None, template: str = None) -> Optional[str]:
        """
        Submit job to SLURM using appropriate submission script.

        Args:
            input_file: Path to .d12 input file
            work_dir: Working directory for calculation
            calc_type: Type of calculation (determines which script to use)
            submit_script_override: A ready-made SLURM script to submit directly,
                bypassing template selection. Used by error recovery so a bumped
                --mem/--time script is honored instead of being regenerated away.
            carry_resources_from: A job script whose SLURM resource lines go
                into the generated script (see submit_calculation).
            template: the template to use instead of the calculation type's
                (see submit_calculation).

        Returns:
            SLURM job ID if successful, None if failed
        """
        # Read the script whose resources are carried now: the generator may
        # write over it (a deck resubmitted under its own name).
        carry = None
        if carry_resources_from:
            try:
                carry = (Path(carry_resources_from).name, Path(carry_resources_from).read_text())
            except (OSError, UnicodeDecodeError):
                carry = (Path(carry_resources_from).name, "")
        # An error-recovery override (a concrete, already-bumped SLURM script)
        # takes precedence over the per-calc-type template.
        override = bool(submit_script_override and Path(submit_script_override).exists())
        if override:
            submit_script = str(Path(submit_script_override).resolve())
        else:
            # Determine which submission script to use based on context
            submit_script = template or self._get_submit_script_for_calc_type(calc_type)
        if not submit_script:
            print(f"Unknown calculation type: {calc_type}")
            return None
            
        if not Path(submit_script).exists():
            print(f"Submit script not found: {submit_script}")
            return None
            
        # Change to working directory
        original_cwd = os.getcwd()
        try:
            os.chdir(work_dir)
            
            # Check if this is a script generator (template) or actual SLURM script
            script_path = Path(submit_script)
            job_name = input_file.stem  # Remove .d12 extension
            
            # Check if the script contains script generation logic
            with open(script_path, 'r') as f:
                script_content = f.read()
            
            # (an override is a job script of the folder: it goes to the scheduler, and never runs on this machine)
            if not override and ('echo \'#!/bin/bash --login\' >' in script_content
                                 or 'echo "#SBATCH' in script_content):
                # This is a script generator template - run locally to generate actual script
                if not trust.may_run(script_path, getattr(self, 'db_path', '')) or \
                        self._job_script_is_a_link(work_dir / f"{job_name}.sh"):
                    return None
                print(f"  Running script generator: {script_path.name}")
                # A walltime override has to be applied to the TEMPLATE: it emits
                # the #SBATCH lines and then submits, so rewriting the generated
                # file afterwards would be too late. Only the -t line is touched,
                # leaving ntasks/memory/account from the template intact.
                site_gen, site_cleanup = self._site_generator(script_path, work_dir, calc_type, input_file)
                if site_gen is None:
                    return None
                try:
                    script_path = self._template_with_walltime(site_gen, work_dir) or site_gen
                    cmd = ['bash', str(script_path), job_name]
                    # a generator that runs sbatch itself goes through the queue budget too
                    result = budget.run_generator(
                        lambda env: subprocess.run(cmd, capture_output=True, text=True, env=env), work_dir)
                finally:
                    site_cleanup()
                
                if result.returncode == 0:
                    if 'Submitted batch job' in result.stdout:      # the template ran sbatch itself
                        note_submission()
                    # Extract job ID from sbatch output (the template runs sbatch at the end)
                    output = result.stdout.strip()
                    job_id_match = re.search(r'Submitted batch job (\d+)', output)
                    if job_id_match:
                        return job_id_match.group(1)
                    else:
                        # The shipped generators write <job>.sh and leave the
                        # submission to the caller.
                        generated_script = work_dir / f"{job_name}.sh"
                        if generated_script.exists():
                            print(f"  Found generated script: {generated_script}")
                            if carry:
                                self._carry_resources(carry[0], carry[1], generated_script)
                            self._export_db_path(generated_script)
                            trust.wrote_script(generated_script)
                            outcome = scheduler_submit(['sbatch', str(generated_script)], work_dir)  # note_submission()
                            if outcome.submitted:
                                return outcome.job_id
                            if not outcome.held:
                                print(f"Error submitting batch file: {outcome.message}")
                        return None
                else:
                    print(f"Error running script generator: {result.stderr}")
                    return None
                    
            elif override or re.search(r'(?m)^\s*#SBATCH\b', script_content):
                # A ready-made SLURM batch file (e.g. an error-recovery bumped
                # --mem/--time script returned via submit_script_override). It must
                # be handed to sbatch, NOT executed directly: executing the batch
                # body would run the payload on the login node and never print a
                # 'Submitted batch job N' line, and such files are typically not +x
                # (raising PermissionError that gets swallowed upstream, so recovery
                # silently never resubmits). Submit via sbatch and parse the job id.
                print(f"  Submitting SLURM batch file via sbatch: {script_path.name}")
                outcome = scheduler_submit(['sbatch', str(script_path)], work_dir)   # note_submission() inside
                if outcome.submitted:
                    if not outcome.job_id:
                        print(f"Could not extract job ID from: {outcome.stdout.strip()}")
                    return outcome.job_id
                if not outcome.held:
                    print(f"Error submitting batch file: {outcome.message}")
                return None

            else:
                # A self-submitting executable script (legacy path) - run it directly.
                if not trust.may_run(script_path, getattr(self, 'db_path', '')):
                    return None
                print(f"  Submitting SLURM script: {script_path.name}")
                cmd = [str(script_path), job_name]
                result = budget.run_generator(
                    lambda env: subprocess.run(cmd, capture_output=True, text=True, env=env), work_dir)

                if result.returncode == 0:
                    if 'Submitted batch job' in result.stdout:      # the script ran sbatch itself
                        note_submission()
                    # Extract job ID from sbatch output
                    output = result.stdout.strip()
                    job_id_match = re.search(r'Submitted batch job (\d+)', output)
                    if job_id_match:
                        return job_id_match.group(1)
                    else:
                        print(f"Could not extract job ID from: {output}")
                        return None
                else:
                    print(f"Error submitting job: {result.stderr}")
                    return None
                
        finally:
            os.chdir(original_cwd)
            
    def check_queue(self) -> Tuple[int, int]:
        """Check SLURM queue and return (running, pending) job counts.
        
        Returns:
            Tuple of (running_jobs, pending_jobs)
        """
        backend, why = _scheduler()
        if backend is None:
            raise Exception(f"Error checking queue: {why}")
        if backend.name != "slurm":
            rows = self._own_jobs_other(backend)
            if rows is None:
                raise Exception(f"Error checking queue: {backend.label} did not list the jobs")
            return (sum(r.get('state') == 'RUNNING' for r in rows),
                    sum(r.get('state') in ('PENDING', 'CONFIGURING') for r in rows))
        try:
            if shutil.which('squeue') is None:
                raise FileNotFoundError('squeue')
            # The jobs SLURM counts against the submit limit, read as the queue
            # budget reads them (mace queue status): every partition, hidden
            # ones included (squeue -a), one row per array task (-r).
            snap = budget.squeue_snapshot(slurm_env())
            if snap is None:
                raise Exception("squeue error: squeue -a -u <user> failed")
            running = 0
            pending = 0
            for jid, state, _ in snap.rows:
                ids = expand_queue_id(jid)
                n = 1 if isinstance(ids, Truncated) else max(len(ids), 1)
                if state == 'RUNNING':
                    running += n
                elif state in ['PENDING', 'CONFIGURING']:
                    pending += n
            return running, pending
            
        except FileNotFoundError:
            raise Exception("SLURM (squeue) not found - this command requires SLURM to be available")
        except Exception as e:
            raise Exception(f"Error checking queue: {e}")
    
    def check_queue_status(self):
        """Check SLURM queue and update calculation statuses."""
        backend, why = _scheduler()
        if backend is None or backend.name != "slurm":
            # another backend (MACE's local queue): its own list; a backend that cannot act here: no read
            rows = self._own_jobs_other(backend) if backend is not None else None
            if rows is None:
                if self.enable_tracking:
                    print(f"  The queue could not be read ({why or backend.label}) - skipping queue status check")
                return
            queue_jobs = {str(r.get('id')): r.get('state') for r in rows if r.get('id')}
            unknown_arrays = set()
        else:
            # Get current queue status
            try:
                result = subprocess.run(
                    ['squeue', '-u', os.environ.get('USER', 'unknown'), '-o', '%i,%T,%S'],
                    capture_output=True, text=True, env=slurm_env()
                )
            
                if result.returncode != 0:
                    print(f"Error checking queue: {result.stderr}")
                    return
                
                # Parse squeue output. The pending tasks of a job array come as
                # one token with commas inside its brackets (A_[1,4-6%3]): the
                # line is split outside the brackets and the token expanded to
                # A_1, A_4, ... An array whose token SLURM cut short is
                # "unknown": none of its rows is judged in this sweep.
                queue_jobs = {}
                unknown_arrays = set()
                for line in result.stdout.strip().split('\n')[1:]:  # Skip header
                    if line.strip():
                        parts = split_squeue_line(line.strip(), 3)
                        if len(parts) >= 2:
                            job_id, state = parts[0], parts[1]
                            ids = expand_queue_id(job_id)
                            if isinstance(ids, Truncated):
                                unknown_arrays.add(ids.array_id)
                                continue
                            for jid in ids:
                                queue_jobs[jid] = state
                        
            except FileNotFoundError:
                # SLURM not available
                if self.enable_tracking:
                    print("  SLURM not available - skipping queue status check")
                return
            except Exception as e:
                print(f"Error checking queue status: {e}")
                return
            
        # Update calculation statuses
        if self.enable_tracking:
            # A completion callback runs as the final line of the job script
            # itself, so squeue still lists the invoking job as RUNNING even
            # though its CRYSTAL run has finished. Classify that calc from its
            # output file instead of queue state — a lone manual job has no
            # later callback to sweep it up and would stay 'running' forever.
            # Inside a job array task that is the task's A_T, never its raw
            # SLURM_JOB_ID (see mace.queue.slurm_ids).
            own_ids = own_job_ids()
            handled = set()

            running_calcs = self.db.get_calculations_by_status('submitted') + \
                           self.db.get_calculations_by_status('running')

            for calc in running_calcs:
                slurm_job_id = calc['slurm_job_id']
                if not slurm_job_id:
                    continue
                handled.add(calc['calc_id'])
                # A job array task (A_T): judged from its own output only,
                # and an array whose task list SLURM cut short is left alone.
                array_task = is_array_task_id(slurm_job_id)
                if array_task and split_job_id(slurm_job_id)[0] in unknown_arrays:
                    continue

                if str(slurm_job_id) in own_ids:
                    self.check_completed_or_failed_job(calc, own_job=True,
                                                       own_output_only=array_task)
                    continue

                if slurm_job_id in queue_jobs:
                    slurm_state = queue_jobs[slurm_job_id]

                    # SLURM says COMPLETED for a job whose ranks were killed
                    # (OOM, segfault) as well: only the .out says whether
                    # CRYSTAL finished, so classify from it, as for a job that
                    # has left the queue.
                    if slurm_state == 'COMPLETED':
                        self.check_completed_or_failed_job(calc, slurm_state=slurm_state,
                                                           own_output_only=array_task)
                        continue

                    # Map SLURM state to our status
                    if slurm_state in ['PENDING', 'CONFIGURING']:
                        status = 'submitted'
                    elif slurm_state in ['RUNNING']:
                        status = 'running'
                    elif slurm_state in ['FAILED', 'CANCELLED', 'TIMEOUT', 'NODE_FAIL']:
                        status = 'failed'
                    else:
                        continue  # Unknown state, don't update

                    # Update database BEFORE invoking handlers so they see
                    # the final status (handlers previously ran first and
                    # their status-based lookups found nothing)
                    # only from the status read at the start of this sweep: a
                    # job array task that waited out the lock may have recorded
                    # its own 'completed' meanwhile (classify_own_row)
                    if calc['status'] != status and self.db.update_calculation_status(
                            calc['calc_id'], status, slurm_state=slurm_state,
                            only_from=(calc['status'],)) is False:
                        continue

                    if status == 'failed':
                        self.handle_failed_calculation(calc['calc_id'], slurm_state)
                        
                elif array_task:
                    self._check_array_task_not_in_queue(calc, str(slurm_job_id))
                else:
                    # Job not in queue. squeue transiently returns an empty
                    # or partial list on gateway nodes (observed repeatedly),
                    # and a callback firing in that window marked every
                    # in-flight job failed from its half-written output.
                    # Confirm with sacct — authoritative — before classifying.
                    state = self._sacct_job_state(slurm_job_id)
                    ended_at = self._sacct_end.get(str(slurm_job_id))
                    if state in ('RUNNING', 'COMPLETING', 'SUSPENDED'):
                        if calc['status'] != 'running':
                            self.db.update_calculation_status(
                                calc['calc_id'], 'running', slurm_state=state,
                                only_from=(calc['status'],))
                        continue
                    if state in ('PENDING', 'CONFIGURING', 'REQUEUED'):
                        continue
                    # terminal, unknown to sacct, or sacct unavailable:
                    # classify from the output file as before
                    self.check_completed_or_failed_job(
                        calc, slurm_state=state, **({'ended_at': ended_at} if ended_at else {}))

            # Inside a MACE array task: the task's own row, found through
            # the array manifest even before the submission recorded its
            # A_T (a task can end within seconds).
            if verified_array_task():
                for calc in own_rows(self.db):
                    if calc['calc_id'] in handled:
                        continue
                    if calc.get('status') in ('pending', 'submitted', 'running', None, ''):
                        self.check_completed_or_failed_job(calc, own_job=True,
                                                           own_output_only=True)

            # a row its own callback left UNKNOWN_END: SLURM's verdict, once its job has ended
            self._revisit_unknown_ends()

    def _revisit_unknown_ends(self) -> None:
        """A row of another code that its job's own callback recorded UNKNOWN_END (the code stopped while SLURM
        still ran the job, so its verdict was not written yet; a memory kill is one) is asked the scheduler's
        accounting state once, after its job has ended: OUT_OF_MEMORY re-classifies it (_code_verdict: MEMORY),
        any other end state is only recorded. The answer goes in settings_json.accounting_state, so a row is never
        asked twice; a job not ended yet, or one accounting has no record of yet (an empty answer), leaves the row
        as it is and is asked again at a later sweep, until [queue] accounting_max_age_days (site.toml, default 3)
        have passed since the row was recorded: then it gets accounting_state NOT_IN_ACCOUNTING and is not asked
        again (F456-64). A missing, slow or failing accounting tool (no answer) ends the question for this sweep:
        the next row would wait for the same tool again."""
        own = own_job_ids()
        max_age = None
        for calc in self.db.get_calculations_by_status('failed'):
            job = str(calc.get('slurm_job_id') or '')
            if calc.get('error_type') != 'UNKNOWN_END' or not job or job in own or not self._other_code(calc):
                continue
            try:
                settings = json.loads(calc.get('settings_json') or '{}')
            except (json.JSONDecodeError, TypeError):
                settings = {}
            if 'accounting_state' in settings:
                continue
            state = self._sacct_job_state(job)
            if state is None:
                break
            if state == '':
                max_age = self._accounting_max_age_days() if max_age is None else max_age
                age = self._days_since(calc.get('completed_at'))
                if age is not None and age > max_age:
                    self.db.update_calculation_settings(calc['calc_id'], {
                        'accounting_state': 'NOT_IN_ACCOUNTING',
                        'accounting_note': (f"no accounting record {age:.1f} days after the run was recorded "
                                            f"([queue] accounting_max_age_days = {max_age:g}): not asked again")},
                        merge=True)
                continue
            if state not in self._TERMINAL_SLURM_STATES:
                continue
            self.db.update_calculation_settings(calc['calc_id'], {'accounting_state': state}, merge=True)
            if state == 'OUT_OF_MEMORY':
                fresh = self.db.get_calculation(calc['calc_id']) or calc
                self._finish_code_row(fresh, slurm_state=state, ended=True, ended_at=self._sacct_end.get(job))

    @staticmethod
    def _accounting_max_age_days() -> float:
        """[queue] accounting_max_age_days of the site settings (the user's site.toml, as the job that runs this
        sweep reads it; default 3)."""
        from mace.submission import site as _site
        try:
            return float(_site.load().queue_accounting_max_age_days)
        except _site.SiteConfigError:
            return float(_site.Site().queue_accounting_max_age_days)

    @staticmethod
    def _days_since(stamp) -> Optional[float]:
        """Days since an ISO time stamp (a row's completed_at), None when there is none to read."""
        try:
            return (datetime.now() - datetime.fromisoformat(str(stamp))).total_seconds() / 86400
        except (TypeError, ValueError):
            return None

    def _check_array_task_not_in_queue(self, calc: Dict, task_id: str):
        """A job array task squeue does not list: classify it only on
        positive evidence (see _array_task_state)."""
        state = self._sacct_job_state(task_id)
        if state in ('', None):
            state = self._array_task_state(calc, task_id)
        if state == 'COMPLETED_BY_OUTPUT':
            self.check_completed_or_failed_job(calc, own_output_only=True)
            return
        if state in ('RUNNING', 'COMPLETING', 'SUSPENDED'):
            if calc['status'] != 'running':
                self.db.update_calculation_status(calc['calc_id'], 'running', slurm_state=state,
                                                  only_from=(calc['status'],))
            return
        if not state or state in ('PENDING', 'CONFIGURING', 'REQUEUED', 'RESIZING'):
            return
        self.check_completed_or_failed_job(calc, slurm_state=state, own_output_only=True)

    def _array_settings(self, calc: Dict) -> Dict:
        try:
            settings = json.loads(calc.get('settings_json') or '{}')
        except (json.JSONDecodeError, TypeError):
            settings = {}
        arr = settings.get('slurm_array')
        return dict(arr) if isinstance(arr, dict) else {}

    def _set_absent_since(self, calc: Dict, value: Optional[str]):
        arr = self._array_settings(calc)
        if arr.get('absent_since') == value or (value is None and 'absent_since' not in arr):
            return
        if value is None:
            arr.pop('absent_since', None)
        else:
            arr['absent_since'] = value
        self.db.update_calculation_settings(calc['calc_id'], {'slurm_array': arr}, merge=True)

    def _array_task_state(self, calc: Dict, task_id: str) -> str:
        """State of job array task A_T that neither squeue nor sacct -j A_T
        reports, or '' (keep the record as it is).

        SLURM keeps no record at all of a task canceled while pending, and
        sacct can lag behind a task that just ended, so nothing is inferred
        from absence alone:
        1. while any task of A is still queued -> '' (T itself -> its state);
        2. the calculation's own output, newer than its submission ->
           'COMPLETED_BY_OUTPUT' (classified from that file);
        3. an accounting record that covers T -> that state;
        4. A gone from the queue, known to sacct, T nowhere: the first sweep
           records slurm_array.absent_since; a sweep at least
           ABSENT_WINDOW_SECONDS later with the same evidence -> 'CANCELLED'.
        """
        array_id, _ = split_job_id(task_id)
        queued = queue_states_of_array(array_id)
        if queued is None or isinstance(queued, Truncated):
            return ''
        if task_id in queued:
            self._set_absent_since(calc, None)
            return queued[task_id]
        if queued:
            return ''
        if self._own_output(calc):
            self._set_absent_since(calc, None)
            return 'COMPLETED_BY_OUTPUT'
        recorded = accounting_state_of_task(task_id)
        if recorded is None or isinstance(recorded, Truncated):
            return ''
        if recorded:
            self._set_absent_since(calc, None)
            return recorded
        since = self._array_settings(calc).get('absent_since')
        now = datetime.now()
        if not since:
            self._set_absent_since(calc, now.isoformat())
            print(f"  Array task {task_id} is gone from the queue with no record of it; "
                  f"kept as it is (canceled while pending if it is still missing in "
                  f"{ABSENT_WINDOW_SECONDS // 60} minutes)")
            return ''
        try:
            elapsed = (now - datetime.fromisoformat(since)).total_seconds()
        except ValueError:
            self._set_absent_since(calc, now.isoformat())
            return ''
        return 'CANCELLED' if elapsed >= ABSENT_WINDOW_SECONDS else ''

    def _own_output(self, calc: Dict) -> Optional[Path]:
        """The calculation's own <input stem>.out, when it was written after
        the calculation was submitted; else None. Never another .out of the
        directory: the tasks of a job array often share one directory."""
        if self._other_code(calc):
            got = self._code_backend(calc)
            try:
                return self._code_output(calc, got[0])[0] if got else None
            except self._code_errors() as e:
                self._cannot_read(calc, got[1], e)
                return None
        work_dir = Path(calc.get('work_dir') or '.')
        stem = Path(calc['input_file']).stem if calc.get('input_file') else None
        if not stem:
            return None
        out = work_dir / f"{stem}.out"
        try:
            mtime = out.stat().st_mtime
        except OSError:
            return None
        submitted = calc.get('submitted_at')
        if submitted:
            try:
                # 2 s of slack for the clocks of the node and this host
                if mtime < datetime.fromisoformat(submitted).timestamp() - 2:
                    return None
            except ValueError:
                pass
        return out

    @staticmethod
    def _own_jobs_other(backend):
        """The user's jobs of a backend other than slurm (its own list and parser), or None."""
        try:
            res = subprocess.run(backend.own_jobs_argv(os.environ.get('USER', 'unknown'), '%i,%T,%S'),
                                 capture_output=True, text=True, timeout=60, env=slurm_env())
        except (OSError, subprocess.SubprocessError) as e:
            print(f"Error checking queue: {e}")
            return None
        if res.returncode != 0:
            print(f"Error checking queue: {res.stderr.strip()}")
            return None
        return backend.parse_own_jobs(res.stdout)

    def _job_state_other(self, backend, job_id):
        """A job's state from a backend other than slurm (its state command: the state
        word first, then its end time when it has ended), '' when unknown, None when
        unavailable."""
        try:
            res = subprocess.run(backend.state_argv(str(job_id)), capture_output=True, text=True, timeout=30,
                                 env=slurm_env())
        except (OSError, subprocess.SubprocessError):
            return None
        if res.returncode != 0:
            return None
        lines = [l.strip() for l in res.stdout.splitlines() if l.strip()]
        if not lines:
            return ''
        parts = lines[-1].split()
        if len(parts) > 1 and not is_array_task_id(job_id):
            try:
                self._sacct_end[str(job_id)] = datetime.fromisoformat(parts[1])
            except ValueError:
                pass
        return self._sacct_state_word(parts[0])

    @staticmethod
    def _cancel_through_scheduler(job_id, db, search_dirs) -> subprocess.CompletedProcess:
        """Cancel one job: ``safe_scancel`` under slurm, as before; another backend's cancel
        after the same refusal check (never a bare array id); nothing when the backend
        cannot act here."""
        backend, why = _scheduler()
        if backend is not None and backend.name == "slurm":
            return safe_scancel(job_id, db=db, search_dirs=search_dirs)
        text = str(job_id or "").strip()
        if backend is None:
            return subprocess.CompletedProcess(["cancel", text], 1, "", why)
        refusal = scancel_refusal(text, db=db, search_dirs=search_dirs)
        if refusal:
            return subprocess.CompletedProcess(backend.cancel_argv([text]), 1, "", f"refused: {refusal}")
        return subprocess.run(backend.cancel_argv([text]), capture_output=True, text=True, timeout=60)

    def _sacct_job_state(self, job_id):
        """Job state per sacct, '' if sacct has no record, None if unavailable."""
        backend, _ = _scheduler()
        if backend is None:
            return None
        if backend.name != "slurm":
            return self._job_state_other(backend, job_id)
        if is_array_task_id(job_id):
            # A job array task: parsable output, and the LAST record - a
            # requeued task keeps its earlier record (REQUEUED) first.
            try:
                result = subprocess.run(
                    ['sacct', '-j', str(job_id), '--format=State', '-n', '-X', '-P'],
                    capture_output=True, text=True, timeout=30, env=slurm_env())
                if result.returncode != 0:
                    return None
                lines = [l.strip() for l in result.stdout.splitlines() if l.strip()]
                return self._sacct_state_word(lines[-1]) if lines else ''
            except Exception:
                return None
        try:
            # -P: unpadded and never cut short (without it sacct cuts State
            # at 10 characters: OUT_OF_MEMORY reads OUT_OF_ME+)
            result = subprocess.run(
                ['sacct', '-j', str(job_id), '--format=State,End', '-n', '-X', '-P'],
                capture_output=True, text=True, timeout=30, env=slurm_env()
            )
            if result.returncode != 0:
                return None
            lines = [l.strip() for l in result.stdout.splitlines() if l.strip()]
            if not lines:
                return ''
            state, _, end = lines[0].partition('|')
            try:
                self._sacct_end[str(job_id)] = datetime.fromisoformat(end.strip())
            except ValueError:
                pass                    # Unknown, None: still running, or not recorded
            return self._sacct_state_word(state)
        except Exception:
            return None

    # A job that left the queue unseen and ended longer ago than this (sacct
    # End) is recorded failed but not recovered automatically: after an
    # upgrade, rows stuck 'submitted' since long-forgotten jobs must not be
    # resubmitted. MACE_RECOVER_MAX_AGE_DAYS overrides it.
    STALE_END_DAYS = 3.0

    def _stale_end_days(self) -> float:
        try:
            return float(os.environ.get('MACE_RECOVER_MAX_AGE_DAYS') or self.STALE_END_DAYS)
        except ValueError:
            return self.STALE_END_DAYS

    def _handle_failed_unless_stale(self, calc: Dict, state: str, ended_at=None):
        """handle_failed_calculation (recovery, resubmission), unless the job
        ended more than _stale_end_days() ago: then the failure is still
        classified and recorded (so `mace recover` can prepare it), but no
        recovery runs and one line says so."""
        if ended_at is not None and datetime.now() - ended_at > timedelta(days=self._stale_end_days()):
            if self.enable_tracking:
                self._record_failure(calc['calc_id'], state)
            name = Path(calc['input_file']).stem if calc.get('input_file') else calc['calc_id']
            print(f"  job {calc.get('slurm_job_id')} ({name}) ended {state} on "
                  f"{ended_at:%Y-%m-%d %H:%M}; not resubmitted automatically - run "
                  f"`mace recover --db {self.db_path}` to retry")
            return
        self.handle_failed_calculation(calc['calc_id'], state)

    @staticmethod
    def _sacct_state_word(line: str) -> str:
        """The state of a sacct State field: "CANCELLED by 12345" ->
        "CANCELLED", "CANCELLED+" -> "CANCELLED"."""
        words = line.split()
        return words[0].rstrip('+') if words else ''

    def check_early_job_failure(self):
        """Check for jobs that are failing early and cancel them if needed."""
        if not self.enable_tracking or not self._continues():
            return

        # An optimization caught in a FINALRUN loop is not a crash: it is
        # recovered (tighter TOLINTEG), not just canceled.
        self.recover_running_finalrun_loops()

        # Get jobs that have been running for a while
        cutoff_time = datetime.now() - timedelta(seconds=self.min_job_runtime)
        
        running_calcs = self.db.get_calculations_by_status('running')
        
        for calc in running_calcs:
            if not calc['started_at']:
                continue
                
            started_time = datetime.fromisoformat(calc['started_at'])
            if started_time > cutoff_time:
                continue  # Too recent to check
                
            # Check if output file shows signs of early failure
            if self.is_job_failing_early(calc):
                if self._record_only(calc) or not self._is_own_job(calc):
                    continue
                print(f"Detected early failure for {calc['calc_id']}, canceling job")
                if not self.cancel_job(calc['slurm_job_id'], calc['calc_id']):
                    continue
                # One verdict per output (gate A7, P7_PARITY.md row 5): the
                # canceled job is recorded as failed with the answer the
                # end-of-job check gives its .out, and gets the same recovery
                # (more memory for an OOM kill; an odd-electron HSE crash is
                # caught first and never gets more memory). A canceled row
                # alone was never recovered: `mace recover` reads failed rows.
                self.db.update_calculation_status(calc['calc_id'], 'failed',
                                                  slurm_state='CANCELLED',
                                                  output_file=self._live_output_file(calc))
                self.handle_failed_calculation(calc['calc_id'], 'CANCELLED')
                
    def recover_running_finalrun_loops(self):
        """Cancel and recover running optimizations caught in a FINALRUN loop.

        The loop shows within minutes (alternating ~2.2E-4 Ha jumps after each
        FINALRUN re-start) but the job itself never ends it: it loops to
        MAXCYCLE or its walltime, and a walltime kill runs no completion
        callback. So every check of running jobs looks for it, cancels the
        job and hands it to the finalrun_loop recovery at once.
        """
        if not self.enable_tracking or not trust.trusted(getattr(self, 'db_path', '')):
            return
        own_ids = own_job_ids()
        for calc in self.db.get_calculations_by_status('running'):
            job_id = calc.get('slurm_job_id')
            if not job_id or str(job_id) in own_ids:
                continue
            if self._other_code(calc):
                continue            # a CRYSTAL optimization's FINALRUN loop only
            if self._record_only(calc):
                continue            # a job mace submit recorded: never canceled or resubmitted
            if not str(calc.get('calc_type') or '').upper().startswith('OPT'):
                continue
            output_file = self._live_output_file(calc)
            if not output_file:
                continue
            try:
                with open(output_file, 'r', errors='replace') as f:
                    loop = opt_restart.finalrun_loop(f.read())
            except OSError:
                continue
            if not loop:
                continue
            if not self._is_own_job(calc):
                continue
            print(f"FINALRUN loop in running job {job_id} ({calc['calc_id']}): {loop}")
            try:
                # A_T for a job array task: never the bare array id.
                result = self._cancel_through_scheduler(job_id, self.db, self._array_search_dirs(calc))
            except Exception as e:
                print(f"  Could not cancel job {job_id}: {e}")
                continue
            if result.returncode != 0:
                print(f"  Could not cancel job {job_id}: {result.stderr.strip()}")
                continue
            print(f"  Canceled job {job_id}; recovering it now")
            self.db.update_calculation_status(calc['calc_id'], 'failed',
                                              slurm_state='CANCELLED',
                                              output_file=output_file)
            self.handle_failed_calculation(calc['calc_id'], 'CANCELLED')

    def _live_output_file(self, calc: Dict) -> Optional[str]:
        """The .out a submitted or running calculation is writing, or None."""
        from mace.recovery.resubmit import files_may_open
        if not files_may_open(calc):
            return None             # MACE GUI, as check_completed_or_failed_job
        if self._other_code(calc):
            out = self._own_output(calc)
            return str(out) if out else None
        output_file = calc.get('output_file')
        if output_file and os.path.exists(output_file):
            return output_file
        work_dir = Path(calc['work_dir'])
        possible_outputs = [work_dir / f"{calc['material_id']}_{calc['calc_type'].lower()}.out"]
        if calc.get('input_file'):
            possible_outputs.append(work_dir / f"{Path(calc['input_file']).stem}.out")
        for possible_output in possible_outputs:
            if possible_output.exists():
                return str(possible_output)
        return None

    def is_job_failing_early(self, calc: Dict) -> bool:
        """
        Check if a job is failing early by examining output files.
        
        Args:
            calc: Calculation record dictionary
            
        Returns:
            True if job appears to be failing early
        """
        if self._other_code(calc):
            return False            # CRYSTAL's patterns; another code's run is classified when it ends
        output_file = calc.get('output_file')
        if not output_file or not os.path.exists(output_file):
            # No output file yet, check for common output name
            work_dir = Path(calc['work_dir'])
            material_id = calc['material_id']
            calc_type = calc['calc_type']
            
            # Try common output file patterns
            possible_outputs = [
                work_dir / f"{material_id}_{calc_type.lower()}.out",
                work_dir / f"{Path(calc['input_file']).stem}.out"
            ]
            
            for possible_output in possible_outputs:
                if possible_output.exists():
                    output_file = str(possible_output)
                    break
            else:
                return False  # No output file found
                
        try:
            with open(output_file, 'r') as f:
                content = f.read()
                
            # Check for early failure indicators
            content_upper = content.upper()
            for pattern in EARLY_FAILURE_PATTERNS:
                if pattern.upper() in content_upper:
                    return True
                    
            # Check if file is too small for runtime (might indicate immediate crash)
            if len(content) < 1000 and calc.get('calc_type') == 'OPT':
                # OPT jobs should produce more output
                return True
                
        except Exception as e:
            print(f"Error checking output file {output_file}: {e}")
            
        return False
        
    def _array_search_dirs(self, calc: Optional[Dict] = None) -> List[str]:
        return _array_search_dirs(self, calc)

    def cancel_job(self, slurm_job_id: str, calc_id: str) -> bool:
        """Cancel a SLURM job and update tracking. True when scancel succeeded."""
        try:
            db = self.db if getattr(self, 'enable_tracking', False) else None
            try:
                calc = db.get_calculation(calc_id) if db is not None else None
            except Exception:
                calc = None
            # A job array task is canceled as A_T; a bare array id is refused
            # (scancel A would cancel every task).
            # the static method through its class: any self reaches it (a stand-in manager too)
            result = EnhancedCrystalQueueManager._cancel_through_scheduler(slurm_job_id, db,
                                                                          _array_search_dirs(self, calc))
            
            if result.returncode == 0:
                print(f"Canceled job {slurm_job_id}")
                if self.enable_tracking:
                    self.db.update_calculation_status(
                        calc_id, STATUS_CANCELED_DB,
                        error_type='early_failure',
                        error_message='Job canceled due to early failure detection'
                    )
                return True
            else:
                print(f"Error canceling job {slurm_job_id}: {result.stderr}")
                
        except Exception as e:
            print(f"Error canceling job {slurm_job_id}: {e}")
        return False
            
    def handle_completed_calculation(self, calc_id: str):
        """Handle a completed calculation - extract properties and plan next steps."""
        if not self.enable_tracking:
            return
            
        # calc_id is a calculation ID; look it up directly (slurm-id lookup
        # kept as fallback for legacy callers that pass a SLURM job id)
        calc = self.db.get_calculation(calc_id) or \
               self.db.get_calculation_by_slurm_id(calc_id)

        if not calc:
            return
        if self._other_code(calc):
            self._finish_code_row(calc)
            return

        print(f"Handling completed calculation: {calc_id}")
        
        # Extract and store input settings directly in database
        self.extract_and_store_input_settings(calc)
        
        # Update file records
        self.update_file_records(calc)
        
        # A TAU step's strained single point is not the structure: its band
        # gap and space group are the strained cell's (the step fits them)
        if str(calc.get('calc_type') or '').rstrip('0123456789') != 'TAU':
            # Extract and store properties from completed calculation
            self.extract_and_store_properties(calc)

            # Update material information with formula and space group
            self.update_material_information(calc)
            
        # Plan next calculation in workflow — workflow runs only. A manual
        # `mace submit` reaches this callback too, and progressing it built a
        # whole workflow (and workflow directory) out of one hand-run job.
        if self.workflow_enabled and self.auto_submit_followups and self._belongs_to_workflow(calc):
            self.plan_next_calculation(calc['material_id'], calc['calc_id'])
            
    def handle_failed_calculation(self, calc_id: str, slurm_state: str):
        """Handle a failed calculation - analyze error and attempt recovery."""
        if not self.enable_tracking:
            return
            
        # calc_id is a calculation ID; look it up directly (slurm-id lookup
        # kept as fallback for legacy callers that pass a SLURM job id)
        calc = self.db.get_calculation(calc_id) or \
               self.db.get_calculation_by_slurm_id(calc_id)

        if not calc:
            return
        from mace.recovery.resubmit import files_may_open
        if not files_may_open(calc):
            return                  # MACE GUI, as check_completed_or_failed_job
        if self._other_code(calc):
            self._finish_code_row(calc, slurm_state=slurm_state)
            return

        print(f"Handling failed calculation: {calc_id} (SLURM state: {slurm_state})")
        calc, error_type, error_message = self._record_failure(calc['calc_id'], slurm_state, calc)
        if self._record_only(calc):
            print(f"{calc['calc_id']}: failed ({error_type}); recorded only: "
                  f"`mace recover --calc-id {calc['calc_id']}` retries it")
            return False

        # `mace workflow --pause/--cancel`: the failure is recorded, nothing
        # is resubmitted (after --resume, mace recover --calc-id runs it by hand).
        held = self._workflow_hold(calc)
        if held:
            print(f"Workflow {held[0]} is {held[1]}: {calc['calc_id']} is recorded as failed and not "
                  f"recovered now (mace workflow --resume {held[0]}, then mace recover --calc-id "
                  f"{calc['calc_id']})")
            return False

        if not self._continues(calc):
            print(f"{calc['calc_id']} is recorded as failed and not recovered")
            return False

        # Attempt automatic error recovery
        if self.enable_error_recovery and self.error_recovery_engine:
            recovery_success = self.attempt_error_recovery(calc, error_type, error_message)
            if recovery_success:
                print(f"✅ Error recovery successful for {calc_id} - job resubmitted")
            else:
                print(f"❌ Error recovery failed or not applicable for {calc_id}")
        else:
            print(f"Error analysis: {error_type} - {error_message}")

    def _is_own_job(self, calc: Dict) -> bool:
        """The scheduler lists the row's job among the user's own, and in the row's folder: asked before MACE cancels a
        job by itself. A row's job number alone can name any job of the user."""
        from mace.cluster import reader
        job_id = str(calc.get('slurm_job_id') or '').strip()
        try:
            res = reader.squeue_own(fresh=True, tag="callback-cancel")
            jobs = res.value if res is not None and not res.error and isinstance(res.value, list) else []
        except Exception:       # boundary: a queue that cannot be read names no job
            jobs = []
        here = Path(os.path.realpath(calc.get('work_dir') or '/'))
        for job in jobs:
            if str(job.get('id', '')).strip() == job_id and job.get('workdir'):
                there = Path(os.path.realpath(job['workdir']))
                # (the tasks of a job array run from DIR/.mace_arrays/<array>, their rows' folders lie in DIR)
                if there == here or (there.parent.name == ".mace_arrays" and here.is_relative_to(there.parents[1])):
                    return True
        print(f"  Job {job_id} ({calc['calc_id']}) is left running: the queue does not list it as yours in "
              f"{calc.get('work_dir')}")
        return False

    def _records_only_here(self) -> bool:
        """In a database MACE does not continue by itself (``mace.queue.trust``): record results, take no other step.
        Inside a job that is the job's own row; run by hand, every row whose job ended."""
        if not self.enable_tracking or trust.may_continue(getattr(self, 'db_path', '')):
            return False
        own = own_rows(self.db)
        if not own:
            self.check_queue_status()
        for calc in own:
            if calc.get('status') in ('pending', 'submitted', 'running'):
                self.classify_own_row()
                calc = self.db.get_calculation(calc['calc_id']) or calc
            if calc.get('status') in ('pending', 'submitted', 'running') and not self._other_code(calc):
                out = self._own_output(calc)
                self._record_failure(calc['calc_id'], None, dict(calc, output_file=str(out)) if out else calc)
        return True

    def _continues(self, calc: Optional[Dict] = None) -> bool:
        """Whether MACE may continue this database's jobs by itself (``mace.queue.trust``); the first no says so."""
        try:
            settings = json.loads((calc or {}).get('settings_json') or '{}')
        except (json.JSONDecodeError, TypeError):
            settings = {}
        wid = settings.get('workflow_id') if isinstance(settings, dict) else None
        return trust.may_continue(getattr(self, 'db_path', ''), wid if isinstance(wid, str) else None)

    def _record_failure(self, calc_id: str, slurm_state: Optional[str], calc: Optional[Dict] = None):
        """Classify a failed calculation and record it 'failed' with its
        error type: the half of handle_failed_calculation that a stale job
        (not recovered automatically) still needs, so that `mace recover`
        finds it. Returns (calc, error_type, error_message)."""
        if calc is None:
            calc = self.db.get_calculation(calc_id) or {'calc_id': calc_id}

        # Analyze error type from output file
        error_type, error_message = self.analyze_calculation_error(calc)

        # A walltime kill leaves nothing in CRYSTAL's .out - SLURM cuts it
        # off mid-line and writes "CANCELLED ... DUE TO TIME LIMIT" to the
        # job's own -o log instead (measured on HPCC) - so the .out alone
        # classified every timeout as unknown_error and the timeout recovery
        # never ran. SLURM's verdict wins over whatever the truncated .out
        # happens to contain.
        # Except for an optimization caught in a FINALRUN loop: more walltime
        # would only let it loop longer.
        timed_out = self._walltime_kill_evidence(calc, slurm_state)
        if timed_out and error_type != 'finalrun_loop':
            error_type, error_message = 'timeout_error', timed_out
        # A job SLURM killed for memory before CRYSTAL wrote its .out: SLURM's
        # verdict is the only evidence, and it names a recoverable cause.
        elif error_type == 'no_output' and str(slurm_state or '').upper().startswith('OUT_OF_MEMORY'):
            error_type, error_message = 'memory_error', f"SLURM state OUT_OF_MEMORY; {error_message}"

        # Update database with error information (and SLURM's end state,
        # when it is one)
        state_word = str(slurm_state or '').upper()
        self.db.update_calculation_status(
            calc_id, 'failed',
            slurm_state=state_word if state_word in self._TERMINAL_SLURM_STATES else None,
            error_type=error_type,
            error_message=error_message
        )
        return calc, error_type, error_message

    def _walltime_kill_evidence(self, calc: Dict, slurm_state: str) -> Optional[str]:
        """Why this job counts as killed by its walltime, or None."""
        if str(slurm_state or '').upper().startswith('TIMEOUT'):
            return "SLURM state TIMEOUT (walltime reached)"
        job_id = calc.get('slurm_job_id')
        work_dir = calc.get('work_dir')
        if not job_id or not work_dir:
            return None
        try:
            for log in Path(work_dir).glob(f"*-{job_id}.o"):
                with open(log, 'r', errors='ignore') as f:
                    if 'DUE TO TIME LIMIT' in f.read():
                        return f"{log.name}: CANCELLED DUE TO TIME LIMIT"
        except OSError:
            pass
        return None

    def analyze_calculation_error(self, calc: Dict) -> Tuple[str, str]:
        """
        Analyze the error in a failed calculation.
        
        Returns:
            Tuple of (error_type, error_message)
        """
        if self._other_code(calc):
            # the code's own class (one verdict per output, round 28)
            got = self._code_backend(calc)
            if got is None:
                return 'UNKNOWN_END', f"this MACE cannot read {self._other_code(calc)} runs here"
            try:
                out, name = self._code_output(calc, got[0])
                _, cls, message = self._code_verdict(calc, got[0], got[1], out, name, calc.get('slurm_state'), True)
            except self._code_errors() as e:
                return 'UNKNOWN_END', str(e)
            return cls or 'UNKNOWN_END', message or ''
        # Try to find and read output file
        output_file = calc.get('output_file')
        if not output_file or not os.path.exists(output_file):
            # check_completed_or_failed_job records which job ended without
            # an .out; keep that rather than the bare default.
            if calc.get('error_type') == 'no_output' and calc.get('error_message'):
                return "no_output", calc['error_message']
            return "no_output", "No output file found"
            
        try:
            with open(output_file, 'r') as f:
                content = f.read()

            # The job script stopped before CRYSTAL ran: no writable scratch
            # directory. Decided here, before fort.87 is read - the scratch
            # directory on record is the last run's, so its fort.87 would be
            # that run's error. Not recovered automatically: the guard has
            # already tried /mnt/scratch/$USER, the submit directory and
            # $TMPDIR, and the submit directory is on the shared file system,
            # so a resubmission fails the same way until a person fixes the
            # permissions or quota.
            stopped = opt_restart.scratch_guard_stop(content)
            if stopped:
                return "scratch_error", stopped

            # A run that did not reach CRYSTAL's normal end may have left its
            # real error in the scratch fort.87 only (the .out just shows the
            # MPI_Abort - measured on HPCC), so read that too.
            fort87 = None
            if not opt_restart.ended_normally(content):
                fort87 = self._scratch_error_text(calc)

            # An optimization FINALRUN keeps re-starting between two reference
            # geometries (measured on CRYSTAL23 with TOLINTEG 7 7 7 7 14):
            # recovered by a fresh optimization from the best geometry with
            # TOLINTEG one level up. Decided first - the run ends in OPT END -
            # FAILED and MPI_Abort at MAXCYCLE, or is cut off by the walltime.
            loop = opt_restart.finalrun_loop(content)
            if loop:
                return "finalrun_loop", loop

            # An optimization whose step size collapsed (a RESTART rerun that
            # re-evaluated its best point): recovered by a fresh optimization
            # from the best geometry, not by the generic patterns below.
            collapsed = opt_restart.trust_radius_abort(content, fort87)
            if collapsed:
                return "opt_trust_radius_error", collapsed

            # An HSE-type screened hybrid on an odd-electron open-shell system
            # blows up in its first SCF cycles and its ranks die by signal -
            # lines the memory patterns below would take for an OOM crash.
            # More memory cannot help and the functional is the user's to
            # change, so it is reported as its own, non-recoverable error.
            hse_odd = screened_hybrid.odd_electron_crash(content)
            if hse_odd:
                return screened_hybrid.ERROR_TYPE, hse_odd

            # The same crash on an even-electron, high-spin state (a
            # ferromagnetic CrI3 layer at HSEsol-3c): its own error, not
            # recovered either.
            hse_spin = screened_hybrid.high_spin_crash(content)
            if hse_spin:
                return screened_hybrid.SPIN_ERROR_TYPE, hse_spin

            # OPTGEOM MAXCYCLE reached ("* OPT END - FAILED * E(AU): ... POINTS
            # n", then MPI_Abort): an unconverged optimization, continued from
            # its best geometry - not the runtime error the abort suggests.
            failed_end = next((l.strip() for l in content.splitlines()
                               if 'OPT END - FAILED' in l), None)
            if failed_end:
                return "opt_unconverged_error", failed_end

            # The shared classification (mace.codes.crystal.recovery.crystal_errors), in its
            # priority order: an OOM kill ("KILLED BY SIGNAL: 9", job
            # 12091685, which SLURM still recorded COMPLETED), then CRYSTAL's
            # own errors, over the .out and the scratch fort.87. The generic
            # MPI/SLURM lines name no cause: they fall through to the fort.87
            # and CRYSTAL-message reporting below.
            text = content if not fort87 else content + "\n" + fort87
            match = crystal_errors.classify(text)
            if match and match.key != "runtime":
                return match.error_type, f"Detected: {match.pattern.upper()}"
            content_upper = text.upper()

            # CRYSTAL said what stopped it, just not in a form handled above:
            # report its own words rather than "unknown".
            if fort87:
                line = next((l.strip() for l in fort87.splitlines() if 'ERROR' in l.upper()),
                            fort87.splitlines()[0].strip())
                return "crystal_error", f"fort.87: {line}"

            # Same type as before (recovery routing is unchanged), but say
            # what CRYSTAL printed. Under Pcrystal an input error such as
            # "ERROR **** INPBAS **** UNIT CELL NOT NEUTRAL" is often not
            # printed at all - the .out ends in MPI_Abort; a serial run of
            # the same deck shows it (measured on CRYSTAL23).
            crystal_error = next((l.strip() for l in content.splitlines()
                                  if l.strip().startswith('ERROR ****')), None)
            if crystal_error:
                return "unknown_error", f"CRYSTAL: {crystal_error}"
            # An ORBITALS run that ended normally without its Molden files
            # (CRYSTAL can, after an ORBITALS input error)
            try:
                deck = Path(output_file).with_suffix('.d3').read_text(errors='ignore')
                is_orb = d3_calc_type(deck_records(deck, is_d3=True)) == 'ORBITALS'
            except OSError:
                is_orb = is_orbitals_output(content)
            missing = orbitals_missing_reason(output_file) if is_orb else None
            if missing:
                return "orbitals_no_files", missing
            empty = empty_cube_reason(output_file)
            if empty:
                return "cube_empty", empty
            if 'MPI_ABORT' in content_upper:
                return ("unknown_error",
                        "CRYSTAL stopped with MPI_Abort and printed no error: under Pcrystal an "
                        "input error (e.g. INPBAS UNIT CELL NOT NEUTRAL - a charged periodic cell "
                        "without CHARGED) may be hidden; run the deck serially (crystal < INPUT) "
                        "or check fort.87 in the scratch directory to see it")

            # If no specific error found, return generic
            return "unknown_error", "Calculation failed with unknown error"
            
        except Exception as e:
            return "file_error", f"Error reading output file: {e}"
            
    def _scratch_error_text(self, calc: Dict) -> Optional[str]:
        """fort.87 of this job's scratch directory, when it is from the run
        that just ended (see opt_restart.scratch_error_text)."""
        try:
            script = calc.get('job_script')
            if not script and calc.get('input_file'):
                script = str(Path(calc['input_file']).with_suffix('.sh'))
            if not script or not Path(script).is_file():
                return None
            text = Path(script).read_text(errors='ignore')
            name = opt_restart.job_name(text) or Path(calc.get('input_file') or script).stem
            submit_dir = Path(calc.get('work_dir') or Path(calc.get('input_file') or script).parent)
            return opt_restart.scratch_error_text(
                opt_restart.job_scratch_dir(text, name, submit_dir=submit_dir))
        except OSError:
            return None

    def _error_retry_count(self, calc_id: str, error_type: str) -> int:
        """Recoveries of this error type already spent on the lineage: the
        superseded ('resubmitted') links keep the error type they failed with."""
        try:
            with self.db._get_connection() as conn:
                row = conn.execute(
                    "SELECT COUNT(*) FROM calculations c2 JOIN calculations c1"
                    "  ON c2.material_id = c1.material_id AND c2.calc_type = c1.calc_type"
                    " WHERE c1.calc_id = ? AND c2.calc_id != c1.calc_id"
                    "   AND c2.status = 'resubmitted' AND c2.error_type = ?",
                    (calc_id, error_type)).fetchone()
                return (row[0] or 0) if row else 0
        except Exception:
            return 0

    # Error types with an automatic recovery. disk_space_error routes to the
    # engine's cleanup_handler (frees scratch >100MB, protecting wavefunction
    # files) -- previously 'DISK FULL' was lumped into io_error and excluded
    # here, so the advertised disk-space recovery was unreachable.
    # `mace recover` reads the same list.
    RECOVERABLE_ERRORS = ('shrink_error', 'memory_error', 'convergence_error',
                          'timeout_error', 'scf_error', 'disk_space_error',
                          'opt_trust_radius_error', 'finalrun_loop',
                          'opt_unconverged_error')

    def attempt_error_recovery(self, calc: Dict, error_type: str, error_message: str,
                               reuse_job_script: bool = False) -> bool:
        """
        Attempt automatic error recovery for a failed calculation.

        Args:
            calc: Calculation record from database
            error_type: Type of error detected
            error_message: Error message details
            reuse_job_script: `mace recover`: when the fix leaves the job
                script alone, submit the <job>.sh already beside the deck
                instead of writing it again from the template (as `mace
                submit` does without --overwrite-sh).

        Returns:
            bool: True if recovery was successful and job resubmitted, False otherwise
        """
        calc_id = calc['calc_id']
        if self._other_code(calc):
            # the code's own recovery table (QE.md Q13, LAMMPS.md LK31); CRYSTAL's handlers never run on it
            from mace.recovery import code_recovery
            return code_recovery.recover(self, calc, error_type, error_message, reuse_job_script=reuse_job_script)

        # Check if error type is recoverable.
        if error_type not in self.RECOVERABLE_ERRORS:
            why = next((c.no_recovery for c in crystal_errors.ERROR_CLASSES
                        if c.error_type == error_type and c.no_recovery), None)
            print(f"⚠️  Error type '{error_type}' is not recoverable for {calc_id}"
                  + (f": {why}" if why else ""))
            return False
        
        # Check recovery attempt limits
        recovery_count = self.get_recovery_attempt_count(calc_id)
        if recovery_count >= self.max_recovery_attempts:
            print(f"⚠️  Max recovery attempts ({self.max_recovery_attempts}) reached for {calc_id}")
            return False

        # ... and the per-error cap of the recovery configuration
        # (recovery_config.yaml max_retries), counted over the lineage too.
        try:
            from mace.recovery.recovery import canonical_error_type
            per_error = self.error_recovery_engine.config.get("error_recovery", {}) \
                .get(canonical_error_type(error_type), {}).get("max_retries")
        except Exception:
            per_error = None
        if per_error is not None:
            spent = self._error_retry_count(calc_id, error_type)
            if spent >= int(per_error):
                print(f"⚠️  {error_type} already recovered {spent} time(s) in this job's lineage "
                      f"(max_retries {per_error}) - not retrying {calc_id}")
                return False
        
        _callback_log(f"🔧 Attempting error recovery for {calc_id} (attempt {recovery_count + 1}/{self.max_recovery_attempts})")
        print(f"   Error: {error_type} - {error_message}")      # the error found, in every mode
        
        try:
            # Use ErrorRecoveryEngine to attempt recovery. The calc dict was
            # fetched before the error info was written, so inject the
            # analyzed error type/message the engine keys its handlers on.
            calc = dict(calc)
            calc['error_type'] = error_type
            calc['error_message'] = error_message
            # create_record=False: we create the single submission row below via
            # resubmit, so the engine should not also create an (unsubmitted,
            # orphaned) recovery row.
            recovery = self.error_recovery_engine.attempt_recovery(calc, create_record=False)

            if recovery:
                # Increment recovery attempt count
                self.increment_recovery_attempt_count(calc_id)

                # Resubmit the FIXED input the handler produced — NOT the
                # original failing input — honoring any bumped job script.
                if self.resubmit_fixed_calculation(
                    calc,
                    fixed_input=recovery.get('fixed_input_file'),
                    fixed_job_script=recovery.get('fixed_job_script'),
                    reuse_job_script=reuse_job_script,
                ):
                    _callback_log(f"🚀 Successfully resubmitted recovered job for {calc_id}")
                    return True
                else:
                    print(f"❌ Failed to resubmit recovered job for {calc_id}")
                    return False
            else:
                _callback_log(f"🔧 Recovery not successful for {calc_id}")
                return False
                
        except Exception as e:
            print(f"❌ Error during recovery attempt for {calc_id}: {e}")
            return False
    
    def get_recovery_attempt_count(self, calc_id: str) -> int:
        """Recovery attempts already spent on this calculation's LINEAGE.

        Every recovery resubmission creates a fresh calc record whose own
        recovery_attempts starts at 0 — counting per-record reset the
        3-attempt cap on every link, so a persistently failing job spawned
        recovery chains forever (phase-3 QA: 9 resubmitted OPT records and
        climbing). Superseded links in the lineage carry
        status='resubmitted' for the same material and calc type; count
        them in addition to this record's own attempts.
        """
        if not self.db:
            return 0
        try:
            calc = self.db.get_calculation(calc_id) or {}
            try:
                member = json.loads(calc.get('settings_json') or '{}').get('tau_member')
            except (json.JSONDecodeError, TypeError, AttributeError):
                member = None
            if member:
                # the strained runs of a TAU step share material and type: the
                # lineage is the runs of the same member
                with self.db._get_connection() as conn:
                    rows = conn.execute(
                        "SELECT calc_id, settings_json FROM calculations WHERE material_id = ? AND calc_type = ?"
                        " AND status = 'resubmitted' AND calc_id != ?",
                        (calc.get('material_id'), calc.get('calc_type'), calc_id)).fetchall()
                spent = 0
                for _, sj in rows:
                    try:
                        spent += json.loads(sj or '{}').get('tau_member') == member
                    except (json.JSONDecodeError, TypeError, AttributeError):
                        pass
                return int(calc.get('recovery_attempts') or 0) + spent
            # MaterialDatabase has no execute_query method — the old call
            # raised AttributeError, the bare except returned 0, and
            # max_recovery_attempts was never enforced
            with self.db._get_connection() as conn:
                cursor = conn.execute(
                    "SELECT COALESCE(c1.recovery_attempts, 0) + ("
                    "  SELECT COUNT(*) FROM calculations c2"
                    "  WHERE c2.material_id = c1.material_id"
                    "    AND c2.calc_type = c1.calc_type"
                    "    AND c2.status = 'resubmitted'"
                    "    AND c2.calc_id != c1.calc_id)"
                    " FROM calculations c1 WHERE c1.calc_id = ?",
                    (calc_id,)
                )
                row = cursor.fetchone()
                total = (row[0] or 0) if row else 0
                # an attempt `mace recover --prepare-only` wrote and something else submitted or ran (mace run
                # --track): a recovery row that moved on from 'pending' whose parent was never marked
                # 'resubmitted' (the callback's links are counted above), once per such row of the lineage
                lineage = conn.execute(
                    "SELECT calc_id, status, slurm_job_id, settings_json FROM calculations "
                    "WHERE material_id = ? AND calc_type = ?", (calc.get('material_id'), calc.get('calc_type'))
                ).fetchall()
            status = {r[0]: r[1] for r in lineage}
            for cid, st, job, sj in lineage:
                try:
                    settings = json.loads(sj or '{}')
                except (json.JSONDecodeError, TypeError):
                    continue
                parent = settings.get('parent_calc_id') if isinstance(settings, dict) else None
                if (parent and settings.get('is_recovery_attempt') and (job or (st or 'pending') != 'pending')
                        and status.get(parent, 'resubmitted') != 'resubmitted'):
                    total += 1
            return total
        except Exception:
            return 0

    def increment_recovery_attempt_count(self, calc_id: str):
        """Increment the recovery attempt count for a calculation."""
        if not self.db:
            return
        try:
            with self.db._get_connection() as conn:
                conn.execute(
                    "UPDATE calculations SET recovery_attempts = COALESCE(recovery_attempts, 0) + 1 "
                    "WHERE calc_id = ?",
                    (calc_id,)
                )
        except Exception as e:
            print(f"Warning: Could not update recovery attempt count for {calc_id}: {e}")
    
    def resubmit_fixed_calculation(self, calc: Dict, fixed_input=None, fixed_job_script=None,
                                   reuse_job_script: bool = False) -> bool:
        """Resubmit a calculation after error recovery.

        Args:
            calc: the original failed calculation record.
            fixed_input: the recovery-generated input (e.g. a ``*_recovery_*.d12``
                with a bumped MAXCYCLE). When given we submit THIS — submitting
                the original failing input instead was the core recovery bug.
            fixed_job_script: a recovery-generated SLURM script carrying bumped
                ``--mem``/``--time`` (resource handlers). When given it is
                submitted directly rather than regenerating a default script
                from the template, which would discard the resource bump.
        """
        try:
            work_dir = Path(calc['work_dir'])
            calc_id = calc['calc_id']

            d12_file = None
            # Prefer the recovery-generated fix.
            if fixed_input:
                fixed_input = Path(fixed_input)
                if fixed_input.exists():
                    d12_file = fixed_input
                else:
                    print(f"⚠️  Recovery input {fixed_input} missing; falling back to work_dir input")

            if d12_file is None:
                # Fallback: locate an input in the work_dir. Prefer the one whose
                # stem matches this calc's recorded input_file: in in-place mode
                # several calculations can share one work_dir, so a bare glob()[0]
                # could resubmit the wrong input. Then recorded path, then first match.
                d12_files = list(work_dir.glob("*.d12"))
                if not d12_files:
                    print(f"❌ No D12 file found in {work_dir} for resubmission")
                    return False
                recorded = calc.get('input_file')
                if recorded:
                    recorded_path = Path(recorded)
                    if recorded_path.exists():
                        d12_file = recorded_path
                    else:
                        for f in d12_files:
                            if f.stem == recorded_path.stem:
                                d12_file = f
                                break
                if d12_file is None:
                    d12_file = d12_files[0]

            # a workflow row: its sampled-frame branch and its step's own template
            branch, template = _workflow_row_target(self, calc)
            if reuse_job_script and not fixed_job_script:
                # The script the template would write already exists: submit
                # it as it is (never replaced without --overwrite-sh).
                _, target = self.submission_target(d12_file, calc.get('calc_type'),
                                                   calc.get('material_id'), work_dir=work_dir, branch=branch)
                existing = target.with_suffix('.sh')
                if existing.is_file():
                    print(f"  Reusing the existing job script {existing.name}")
                    fixed_job_script = existing

            # Submit the calculation using existing submit logic
            # (submit_single_calculation never existed on this class —
            # recovered jobs were silently never resubmitted)
            # A fixed deck gets a fresh script from the template; it keeps the
            # failed job's resources (the user's ntasks, memory, walltime,
            # partition, exclude, account) from that job's script.
            carry_from = None
            if not fixed_job_script:
                recorded_script = calc.get('job_script')
                if recorded_script:
                    carry_from = Path(recorded_script)
                elif calc.get('input_file'):
                    carry_from = Path(calc['input_file']).with_suffix('.sh')
                if carry_from is not None and not carry_from.is_file():
                    carry_from = None
            new_calc_id = self.submit_calculation(
                d12_file, calc_type=calc.get('calc_type'),
                material_id=calc.get('material_id'),
                job_script_override=fixed_job_script,
                carry_resources_from=carry_from,
                # the failed calculation's own folder (a workflow step's)
                work_dir=work_dir,
                # a recorded job's recovery stays recorded only (C3-819), from its row's first write
                settings={'run_mode': 'submitted'} if self._record_only(calc) else None,
                template=None if fixed_job_script else template,
                branch=branch,
            )
            if new_calc_id is None:
                print(f"❌ Resubmission produced no calculation for {calc_id}; "
                      f"leaving record failed for a later retry")
                return False

            # Carry the parent's workflow lineage into the successor: the
            # fresh record otherwise loses workflow_id, so its completion
            # callback could not find the plan and generated follow-ups with
            # template defaults (9T2's recovered SP -> 10000-pt BAND instead
            # of the plan's 1000-pt seekpath).
            try:
                parent_settings = json.loads(calc.get('settings_json') or '{}')
                lineage = {k: parent_settings[k] for k in
                           ('workflow_id', 'workflow_step', 'workflow_calc_type',
                            'crystal_module', 'crystal_module_source',
                            # a TAU step's job group: which member it runs
                            'tau_group', 'tau_member', 'tau_axis', 'tau_strain', 'step_number',
                            # a sampled-frame branch's row stays in its branch
                            'frame_branch')
                           if k in parent_settings}
                if lineage:
                    new_calc = self.db.get_calculation(new_calc_id)
                    new_settings = json.loads(
                        (new_calc or {}).get('settings_json') or '{}')
                    new_settings.update(lineage)
                    with self.db._get_connection() as conn:
                        conn.execute(
                            "UPDATE calculations SET settings_json = ? WHERE calc_id = ?",
                            (json.dumps(new_settings), new_calc_id))
            except Exception as e:
                print(f"⚠️  Could not propagate workflow lineage to {new_calc_id}: {e}")

            # Supersede the parent only AFTER the successor exists — marking
            # it 'resubmitted' before submitting orphaned the lineage when
            # the submission failed (no active and no failed record left, so
            # nothing ever retried it).
            self.db.update_calculation_status(calc_id, 'resubmitted',
                                            error_type=None, error_message="Recovered and resubmitted")

            # Mark this as a recovery resubmission
            try:
                with self.db._get_connection() as conn:
                    conn.execute(
                        "UPDATE calculations SET completion_type = 'recovery_attempt' WHERE calc_id = ?",
                        (calc_id,)
                    )
            except Exception:
                pass  # Column might not exist in older databases

            return True
            
        except Exception as e:
            print(f"❌ Error resubmitting calculation {calc['calc_id']}: {e}")
            return False
    
    def extract_and_store_properties(self, calc: Dict):
        """Extract properties from completed calculation and store in database."""
        try:
            # Import property extractor
            from mace.utils.property_extractor import CrystalPropertyExtractor
            
            output_file = calc.get('output_file')
            if not output_file or not Path(output_file).exists():
                print(f"  ⚠️  No output file found for property extraction: {calc['calc_id']}")
                return
            
            print(f"  🔍 Extracting properties from {Path(output_file).name}")
            
            # Initialize property extractor with same database; the slow
            # derived properties (a Bader partition, a packing grid) are left to
            # `mace analyze --extract-properties` (MACE_DERIVED_EXPENSIVE=1: here too)
            extractor = CrystalPropertyExtractor(self.db_path)
            try:
                from mace.properties import registry
                extractor.skip_derived = frozenset(registry.expensive())
            except Exception:
                pass
            
            # Extract properties
            properties = extractor.extract_all_properties(
                Path(output_file),
                material_id=calc['material_id'],
                calc_id=calc['calc_id']
            )
            
            if properties:
                # Save properties to database
                saved_count = extractor.save_properties_to_database(properties)
                # the run record a folder build writes (mace analyze --register): inferred lineage, code
                # version, method and the material's group; the queue's times and a recorded edge are kept
                import sqlite3
                from mace.database import run_record
                try:
                    run_record.finish_build(extractor.db, [calc['calc_id']])
                except (sqlite3.Error, OSError, ValueError) as e:
                    print(f"  ⚠️  {calc['calc_id']}: its run record (lineage, method, version) is not recorded: {e}")
                print(f"  ✅ Extracted and saved {saved_count} properties")
            else:
                print(f"  ⚠️  No properties extracted from {Path(output_file).name}")
                
        except ImportError:
            print(f"  ⚠️  Property extractor not available - skipping property extraction")
        except Exception as e:
            print(f"  ❌ Error during property extraction for {calc['calc_id']}: {e}")
    
    def update_material_information(self, calc: Dict):
        """Update material information with formula and space group from files."""
        try:
            # Import formula extractor
            from mace.utils.formula_extractor import update_materials_table_info
            
            material_id = calc['material_id']
            input_file = calc.get('input_file')
            output_file = calc.get('output_file')
            
            # Find associated CIF file if available
            work_dir = Path(calc['work_dir'])
            cif_files = list(work_dir.glob("*.cif"))
            cif_file = cif_files[0] if cif_files else None
            deck = Path(input_file) if input_file else None
            # a properties run (a .d3; its output prints no structure) of a material that has no formula yet: the
            # material's own deck (its source_file) gives it, through the path the folder build takes, not the
            # first CIF of the folder (a SPOLBP chain's reference run read "C3O3H4" from it: F456-V1F-1)
            own = self._unformulated_deck(material_id) if deck is not None and deck.suffix.lower() != '.d12' else None
            if own is not None:
                deck, cif_file = own, None
            
            # Update material information
            update_materials_table_info(
                self.db,
                material_id,
                d12_file=deck,
                cif_file=cif_file,
                output_file=Path(output_file) if output_file else None
            )
            
        except ImportError:
            print(f"  ⚠️  Formula extractor not available - skipping material info update")
        except Exception as e:
            print(f"  ⚠️  Error updating material information for {calc['calc_id']}: {e}")
            
    def _unformulated_deck(self, material_id: str) -> Optional[Path]:
        """The .d12 a material was made from (``source_file``) when the material has no formula yet, else None."""
        import sqlite3
        try:
            with self.db._get_connection() as conn:
                row = conn.execute("SELECT formula, source_file FROM materials WHERE material_id = ?",
                                   (material_id,)).fetchone()
        except (sqlite3.Error, AttributeError):       # no materials table, or a database object without connections
            return None
        if not row or (row[0] and row[0] != 'Unknown') or not row[1]:
            return None
        src = Path(row[1])
        return src if src.suffix.lower() == '.d12' and src.is_file() else None

    def update_file_records(self, calc: Dict):
        """Update file records for a completed calculation."""
        if not self.enable_tracking:
            return
        if self._other_code(calc):
            out = calc.get('output_file')
            self._code_file_records(calc, Path(out) if out else None)
            return
            
        work_dir = Path(calc['work_dir'])
        calc_id = calc['calc_id']
        
        # Common file patterns to track
        file_patterns = {
            'output': ['*.out'],
            'log': ['*.log', '*.err'],
            'property': ['*.dat', '*.csv'],
            'wavefunction': ['*.f9', 'fort.9'],
            'plot': ['*.png', '*.pdf'],
        }
        
        # In a directory with more than one deck only the calculation's own
        # files (its input's stem, then a dot) are its: the others are its
        # neighbors'. A run alone in its directory keeps every file of these
        # patterns (fort.9 and the like).
        own = _own_files(work_dir, calc.get('input_file'))
        for file_type, patterns in file_patterns.items():
            for pattern in patterns:
                for file_path in work_dir.glob(pattern):
                    if own is not None and not own(file_path.name):
                        continue
                    self.db.add_file_record(
                        calc_id=calc_id,
                        file_type=file_type,
                        file_name=file_path.name,
                        file_path=str(file_path)
                    )
        # ORBITALS: the Molden files this run wrote (an index only; the GUI and
        # mace plotting read them, the database stores no grids). Only this
        # calculation's own <stem>_orb... files: a folder-wide *.molden gave
        # every calculation a row for every ORBITALS job's files.
        run_file = calc.get('output_file') or calc.get('input_file')
        if run_file and str(calc.get('calc_type') or '').upper().startswith('ORBITALS'):
            run_path = Path(run_file)
            if not run_path.is_absolute():
                run_path = work_dir / run_path
            for file_path in orbitals_molden_files(run_path):
                self.db.add_file_record(
                    calc_id=calc_id,
                    file_type='orbitals',
                    file_name=file_path.name,
                    file_path=str(file_path)
                )
                    
    def extract_and_store_input_settings(self, calc: Dict):
        """Extract input settings and store directly in materials database."""
        if not self.enable_tracking:
            return
        if self._other_code(calc):
            return                  # the .d12 settings extractor; another code's settings are its sidecar's
            
        try:
            from mace.utils.settings_extractor import extract_and_store_input_settings

            calc_id = calc['calc_id']
            input_file = calc.get('input_file')
            
            if not input_file:
                print(f"  ⚠️  No input file found for settings extraction: {calc_id}")
                return
            
            input_path = Path(input_file)
            if not input_path.exists():
                print(f"  ⚠️  Input file not found: {input_path}")
                return
            
            print(f"  ⚙️  Extracting input settings from {input_path.name}")
            
            # Extract and store settings directly in materials.db
            success = extract_and_store_input_settings(calc_id, input_path, self.db_path)
            
            if success:
                print(f"  ✅ Input settings stored in materials.db for {calc_id}")
            else:
                print(f"  ⚠️  Failed to extract input settings for {calc_id}")
                
        except ImportError:
            print(f"  ⚠️  Input settings extractor not available")
        except Exception as e:
            print(f"  ❌ Error extracting input settings for {calc_id}: {e}")
        
    def extract_properties(self, calc: Dict):
        """Extract properties from completed calculation."""
        # This will be implemented in Phase 3
        # For now, just placeholder
        print(f"TODO: Extract properties from {calc['calc_id']}")
        
    def _workflow_hold(self, calc: Dict):
        """(workflow id, 'paused'|'canceled') when the calculation's workflow
        is held by its control file (mace/workflow/control.py), else None."""
        try:
            settings = json.loads(calc.get('settings_json') or '{}')
        except (json.JSONDecodeError, TypeError):
            settings = {}
        wid = (settings.get('workflow_id') if isinstance(settings, dict) else None) \
            or os.environ.get('MACE_WORKFLOW_ID')
        if not wid:
            return None
        try:
            from mace.workflow.control import held_state
            state = held_state(wid, [getattr(self, 'workflow_root', None), self.d12_dir, Path.cwd()])
        except Exception:
            return None
        return (wid, state) if state else None

    @staticmethod
    def _record_only(calc: Dict) -> bool:
        """Whether ``calc`` is a job `mace submit` recorded without --track (settings_json.run_mode
        "submitted"): its completion step records its end state, and no automatic recovery, resubmission or
        cancel ever acts on it (`mace recover --calc-id` is the user's own)."""
        try:
            settings = json.loads(calc.get('settings_json') or '{}')
        except (json.JSONDecodeError, TypeError):
            return False
        return isinstance(settings, dict) and settings.get('run_mode') == 'submitted'

    def _belongs_to_workflow(self, calc: Dict) -> bool:
        """Whether ``calc`` was submitted as part of a planned workflow.

        Two independent signals, either of which is authoritative:
        ``workflow_id`` in the calculation's settings (written by the executor
        and by `mace submit --progress`), or ``MACE_WORKFLOW_ID`` exported into
        the job script by the engine. A hand-run `mace submit` has neither, and
        must not progress — see `_planless_progression_allowed` in the engine.

        Note this deliberately does NOT consult ``is_workflow_context``: that
        is a directory heuristic (it walks up to 7 parents looking for
        ``workflow_*`` dirs), so a manual run inside — or merely below — a tree
        that once held a workflow would otherwise be adopted into it.
        """
        if os.environ.get('MACE_WORKFLOW_ID'):
            return True
        try:
            settings = json.loads(calc.get('settings_json') or '{}')
        except (json.JSONDecodeError, TypeError):
            settings = {}
        if settings.get('workflow_id'):
            return True
        metadata = calc.get('metadata') or {}
        return bool(isinstance(metadata, dict) and metadata.get('workflow_id'))

    def plan_next_calculation(self, material_id: str, completed_calc_id: str):
        """Plan and submit the next calculation in the workflow using WorkflowEngine."""
        if not self.enable_tracking:
            return
            
        print(f"Triggering workflow progression for material {material_id}")
        
        try:
            # Import and use WorkflowEngine for proper workflow handling
            from mace.workflow.engine import WorkflowEngine
            
            # Determine the correct base directory for workflow engine
            if self.is_workflow_context and hasattr(self, 'workflow_root'):
                # Use the workflow root directory when in workflow context
                base_dir = str(self.workflow_root)
            else:
                # Use the d12_dir for non-workflow contexts
                base_dir = str(self.d12_dir)
            
            # Initialize workflow engine with same database and correct base directory
            workflow_engine = WorkflowEngine(self.db_path, base_dir)
            
            # Process completed calculations and generate next steps
            new_calc_ids = workflow_engine.execute_workflow_step(material_id, completed_calc_id)
            
            if new_calc_ids:
                print(f"Workflow engine initiated {len(new_calc_ids)} new calculations for {material_id}")
                
                # If auto-submission is enabled, submit the new calculations
                if self.auto_submit_followups:
                    for calc_id in new_calc_ids:
                        calc = next((c for c in self.db.get_all_calculations()
                                   if c['calc_id'] == calc_id), None)
                        if calc and calc.get('slurm_job_id'):
                            # execute_workflow_step already submitted it (and
                            # its script carries the workflow context exports).
                            # Re-submitting here launched a duplicate job AND
                            # re-ran the raw script generator in place, wiping
                            # those exports — so the duplicate's callbacks
                            # opened a fresh cwd-local DB and fanned out again.
                            continue
                        if calc and calc.get('input_file'):
                            print(f"Auto-submitting generated calculation: {calc_id}")
                            slurm_job_id = self.submit_to_slurm(
                                Path(calc['input_file']), 
                                Path(calc['input_file']).parent,
                                calc['calc_type']
                            )
                            if slurm_job_id:
                                self.db.update_calculation_status(calc_id, 'submitted', slurm_job_id=slurm_job_id)
                                print(f"Submitted {calc_id} as SLURM job {slurm_job_id}")
            else:
                print(f"No new workflow steps needed for {material_id}")
                
        except ImportError as e:
            print(f"Could not import workflow_engine: {e}")
            print("Falling back to basic workflow progression")
            # Fallback to basic next step determination if workflow_engine not available
            next_calc_type = self.db.get_next_calculation_in_workflow(material_id)
            if next_calc_type:
                print(f"Next step needed: {next_calc_type} (manual generation required)")
            else:
                print(f"Workflow complete for material {material_id}")
        except Exception as e:
            print(f"Error in workflow progression: {e}")
            print("Workflow progression failed - check logs for details")
            
    def generate_followup_input_file(self, completed_calc: Dict, next_calc_type: str) -> Optional[Path]:
        """
        Generate input file for follow-up calculation.
        
        This is a placeholder - full implementation will use:
        - CRYSTALOptToD12.py for OPT -> SP
        - CRYSTALOptToD3.py for SP -> DOSS  
        - CRYSTALOptToD3.py for SP -> BAND
        """
        print(f"TODO: Generate {next_calc_type} input from {completed_calc['calc_id']}")
        return None
        
    def check_completed_or_failed_job(self, calc: Dict, slurm_state: Optional[str] = None,
                                      own_job: bool = False, own_output_only: bool = False,
                                      ended_at: Optional[datetime] = None):
        """Check if a job that's not in queue has completed or failed.

        own_output_only (job array tasks): read only the calculation's own
        <input stem>.out written after its submission - never another .out
        of the directory, which with `mace submit DIR --array` holds the
        outputs of every other task.
        """
        from mace.recovery.resubmit import files_may_open
        if not files_may_open(calc):
            return                  # MACE GUI: a file it records is outside the open folder or hidden (left as it is)
        if self._other_code(calc):
            # ended: this job's own callback, a SLURM end state, or no accounting record ('' or None) once
            # the job left the queue, which is how the sweep calls this (CRYSTAL's branch below accepts the
            # same; the guard against squeue's empty moment is the sweep's accounting read before this)
            self._finish_code_row(calc, slurm_state=slurm_state,
                                  ended=bool(own_job or slurm_state in self._TERMINAL_SLURM_STATES
                                             or not slurm_state), ended_at=ended_at)
            return
        self._record_run_node(calc)
        # Check for output files to determine completion status
        work_dir = Path(calc['work_dir'])
        
        # Look for output files
        if own_output_only:
            own = self._own_output(calc)
            output_files = [own] if own else []
        else:
            output_files = list(work_dir.glob("*.out"))
            own_stem = Path(calc['input_file']).stem if calc.get('input_file') else None
            if own_stem and not any(f.stem == own_stem for f in output_files):
                # No output of this deck: the run wrote none. Another .out of
                # the directory (a neighbor deck's, a stray or an older one) is
                # never this calculation's result; the run is settled below as
                # a run that wrote no output once its job has left the queue.
                output_files = []

        if output_files:
            # Prefer the output matching this calculation's input file name
            input_stem = Path(calc['input_file']).stem if calc.get('input_file') else None
            output_file = next(
                (f for f in output_files if f.stem == input_stem), output_files[0]
            )

            try:
                # Reuse the validated completion detection from completion_checker:
                # real CRYSTAL outputs signal success via "OPT END" / "TOTAL CPU
                # TIME =" — the old "CRYSTAL ENDS"/"CALCULATION TERMINATED"
                # markers match zero real outputs, so every finished job that had
                # left the queue was marked failed.
                from mace.completion_checker import categorize_output_file
                category, _ = categorize_output_file(output_file)

                if category.startswith('complete'):
                    # Successful completion
                    self.db.update_calculation_status(
                        calc['calc_id'], 'completed',
                        output_file=str(output_file)
                    )
                    self.handle_completed_calculation(calc['calc_id'])
                else:
                    # Job left the queue without a completion signal -> failed.
                    # Record the output file BEFORE invoking the handler so
                    # error analysis reads the real output (the stale in-memory
                    # record had output_file=None -> "no_output"), and route
                    # through handle_failed_calculation so error recovery runs
                    # for this path too.
                    self.db.update_calculation_status(
                        calc['calc_id'], 'failed',
                        output_file=str(output_file)
                    )
                    self._handle_failed_unless_stale(calc, slurm_state or 'NOT_IN_QUEUE', ended_at)

            except Exception as e:
                print(f"Error checking output file {output_file}: {e}")
        elif own_job or slurm_state in self._TERMINAL_SLURM_STATES:
            # The job has ended and wrote no .out: canceled while pending,
            # killed before CRYSTAL started, or a job script that never
            # reached CRYSTAL. Left 'submitted', the record blocked its
            # workflow forever and no recovery ever looked at it. Without a
            # definite end state (sacct unavailable) the record is kept:
            # squeue alone transiently drops jobs that are still queued.
            input_stem = Path(calc['input_file']).stem if calc.get('input_file') else calc['calc_id']
            state = slurm_state or 'ENDED'
            message = (f"Job {calc.get('slurm_job_id')} left the queue ({state}) "
                       f"without writing {input_stem}.out in {work_dir}")
            print(f"  {message}")
            self.db.update_calculation_status(
                calc['calc_id'], 'failed', slurm_state=slurm_state,
                error_type='no_output', error_message=message)
            self._handle_failed_unless_stale(calc, state, ended_at)

    # SLURM end states: the job will not write anything more.
    _TERMINAL_SLURM_STATES = frozenset({
        'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'NODE_FAIL',
        'OUT_OF_MEMORY', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE', 'REVOKED'})

    # --- runs of another registered code ------------------------------------------------------------
    # A row whose code (code_of, the calculations.code column) is not the default code goes through its
    # backend at every point of this callback: its output by output_for (never another file of the
    # folder), its verdict by classify with SLURM's out-of-memory and time-limit verdict first, its
    # properties and final structure by the backend's optional store_run, the file records of the
    # input's own <stem>.* files. CRYSTAL's handlers, recovery and workflow progression never run on
    # such a row; a failed one is recovered through its code's own table (mace.recovery.code_recovery).

    # file types of a run's own files, as update_file_records names them; any other file is 'output'
    _CODE_FILE_TYPES = {'.log': 'log', '.err': 'log', '.dat': 'property', '.csv': 'property',
                        '.f9': 'wavefunction', '.png': 'plot', '.pdf': 'plot',
                        '.json': 'input', '.sha256': 'input'}

    @staticmethod
    def _other_code(calc) -> Optional[str]:
        """The row's code when it is not the default code, else None (CORE R1: code_of only)."""
        from mace.core.run import DEFAULT_CODE, code_of
        code = code_of(calc)
        return code if code != DEFAULT_CODE else None

    @staticmethod
    def _code_errors() -> tuple:
        """What the registry, a backend and its store path raise (never a broad handler)."""
        import sqlite3
        from mace import codes
        from mace.core.refusal import RefusedError
        return (RefusedError, codes.UnknownCode, codes.CodeUnavailable, NotImplementedError, OSError,
                ValueError, sqlite3.Error, json.JSONDecodeError)

    def _code_backend(self, calc: Dict):
        """(backend, label) of the row's code, or None after one line saying why it cannot be read."""
        from mace import codes
        code = self._other_code(calc)
        try:
            return codes.get(code), codes.entry(code).label
        except (codes.UnknownCode, codes.CodeUnavailable) as e:
            self._cannot_read(calc, code, getattr(e, 'reason', None) or str(e))
            return None

    @staticmethod
    def _cannot_read(calc: Dict, label: str, reason) -> None:
        print(f"  {calc.get('calc_id')}: this MACE cannot read {label} runs here: {reason}; "
              f"the row is left for a later callback")

    @staticmethod
    def _code_input(calc: Dict) -> Optional[Path]:
        if not calc.get('input_file'):
            return None
        inp = Path(calc['input_file'])
        return inp if inp.is_absolute() else Path(calc.get('work_dir') or '.') / inp

    def _code_output(self, calc: Dict, backend) -> Tuple[Optional[Path], str]:
        """(the run's own output when it was written after the submission, else None; its file name):
        _own_output's rule on the path the code's output_for gives."""
        inp = self._code_input(calc)
        if inp is None:
            return None, 'its output'
        out = Path(backend.output_for(inp))
        try:
            mtime = out.stat().st_mtime
        except OSError:
            return None, out.name
        submitted = calc.get('submitted_at')
        if submitted:
            try:
                # 2 s of slack for the clocks of the node and this host
                if mtime < datetime.fromisoformat(submitted).timestamp() - 2:
                    return None, out.name
            except ValueError:
                pass
        return out, out.name

    def _code_verdict(self, calc: Dict, backend, label: str, out: Optional[Path], out_name: str,
                      slurm_state: Optional[str], ended: bool):
        """(DB status or None to leave the row, error class, message): one classifier, the code's own
        (round 28), SLURM's verdict first for a job that ended without completing (QE.md Q12)."""
        from mace.core.run import OUTCOME_TO_DB_STATUS
        state = str(slurm_state or '').upper()
        status, cls = backend.classify(out) if out is not None else (None, None)
        if ended and status != 'completed':
            if state.startswith('OUT_OF_MEMORY'):
                return 'failed', 'MEMORY', f"SLURM state OUT_OF_MEMORY ({out_name})"
            # SLURM's TIMEOUT, or the job log's time-limit line (a CANCELLED job), as CRYSTAL reads it
            timed = self._walltime_kill_evidence(calc, slurm_state)
            if timed:
                return 'failed', 'WALLTIME_HARD', timed
        if out is None:
            if not ended:
                return None, None, None
            work_dir = calc.get('work_dir') or '.'
            if calc.get('slurm_job_id'):
                message = (f"Job {calc.get('slurm_job_id')} left the queue ({state or 'ENDED'}) "
                           f"without writing {out_name} in {work_dir}")
            else:
                message = f"The run ended without writing {out_name} in {work_dir}"
            return 'failed', 'no_output', message
        db_status = OUTCOME_TO_DB_STATUS.get(status)
        if db_status in (None, 'running') and ended:
            with open(out, 'r', errors='replace') as f:
                lines = [l.strip() for l in f.read().splitlines() if l.strip()]
            last = lines[-1][:200] if lines else '(empty)'
            return ('failed', 'UNKNOWN_END',
                    f"{out_name} gives no verdict and the job ended ({state or 'ENDED'}); its last line: {last}")
        if db_status in (None, 'completed'):
            return db_status, None, None
        return db_status, cls, f"{label} reported {cls or status} in {out_name}"

    def _code_file_records(self, calc: Dict, out: Optional[Path]) -> None:
        """The input, the output and every other existing <stem>.* file of the input (its exact stem,
        never a folder-wide glob: the ORBITALS lesson of update_file_records)."""
        import glob
        inp = self._code_input(calc)
        if inp is None:
            return
        with self.db._get_connection() as conn:
            have = {r[0] for r in conn.execute("SELECT file_path FROM files WHERE calc_id = ?",
                                               (calc['calc_id'],))}
        for file_path in sorted(inp.parent.glob(glob.escape(inp.stem) + '.*')):
            if not file_path.is_file() or str(file_path) in have:
                continue
            if file_path == inp:
                file_type = 'input'
            elif out is not None and file_path == out:
                file_type = 'output'
            else:
                file_type = self._CODE_FILE_TYPES.get(file_path.suffix.lower(), 'output')
            self.db.add_file_record(calc_id=calc['calc_id'], file_type=file_type,
                                    file_name=file_path.name, file_path=str(file_path))

    def _code_failed_records(self, calc: Dict, backend, out: Optional[Path]) -> None:
        """A failed row's records (the DB is the complete record): the file records of the input's own
        <stem>.* files, the flags its code's facts give (a LAMMPS box relaxation left above its threshold:
        box_relax_unconverged, as a completed row's store records them) and the code version its output
        prints, when the row has none."""
        self._code_file_records(calc, out)
        if out is None:
            return
        try:
            flags = (backend.facts(out).raw or {}).get('flags') or {}
            if flags:
                from mace.database import run_record
                run_record.merge_flags(self.db, calc['calc_id'], **flags)
        except Exception as e:  # boundary: a failed run's output may stop its reader anywhere; the row stays failed
            print(f"  {calc['calc_id']}: its flags are not recorded: {e}")
        if calc.get('code_version'):
            return
        try:
            with open(out, 'r', errors='replace') as f:
                version = backend.detect_version(f.read(65536))
            if version:
                self.db.store_run_columns(calc['calc_id'], code_version=version)
        except self._code_errors() as e:
            print(f"  {calc['calc_id']}: its code version is not recorded: {e}")

    def _code_store(self, calc: Dict, backend, label: str, out: Path, strict: bool = False) -> str:
        """Properties and final structure through the code's store path, then the file records; what
        was stored, as a phrase for the row's one line. With ``strict`` a failure of the database or the
        file system (not the store's own refusal of the run) is raised, for the caller to record."""
        import sqlite3
        store = getattr(backend, 'store_run', None)
        if store is None:
            note = f"no store path for {label} runs yet: the result is recorded, its properties are not"
        else:
            try:
                result = store(self.db, out, material_id=calc['material_id'], calc_id=calc['calc_id'])
            except self._code_errors() as e:        # RefusedError: the store's own reason
                if strict and isinstance(e, (sqlite3.Error, OSError)):
                    raise
                note = f"not stored: {e}"
            else:
                files = [Path(p).name for p in result.get('files') or []]
                note = f"stored {len(result.get('stored') or [])} properties"
                if files:
                    note += f" and {', '.join(files)}"
                for extra in result.get('notes') or []:
                    note += f"; {extra}"
        self._code_file_records(calc, out)
        return note

    def _recover_stop(self, calc: Dict, cls: Optional[str]) -> Optional[str]:
        """None when `mace recover` would retry this failed row of another code, else why it would not
        (the class's own text): the code's recovery table, its caps and the handler's own stop (a single
        point out of time), read as `mace recover` reads them (mace.recovery.code_recovery.plan) with the
        recovery config of the row's folder."""
        import contextlib
        import io
        from mace.recovery import code_recovery
        from mace.recovery.recovery import RECOVERY_CONFIG_NAME, ErrorRecoveryEngine
        row = dict(self.db.get_calculation(calc['calc_id']) or calc, error_type=cls)
        local = Path(row.get('work_dir') or '.') / RECOVERY_CONFIG_NAME
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                engine = ErrorRecoveryEngine(str(self.db_path), str(local) if local.is_file() else None)
                entry = code_recovery.plan(engine, row)
        except Exception as e:  # boundary: the note is advice; a lookup that fails never stops the callback
            return f"its recovery could not be looked up ({e})"
        if entry.get('handler') and not entry.get('stop'):
            return None
        return entry.get('stop') or f"{cls} is never retried automatically"

    @staticmethod
    def run_node(host: Optional[str] = None) -> Dict[str, str]:
        """Where a run ran, as its row's settings: ``host`` (the node list SLURM gave the job, or the host of a
        local run) and ``cpu_model``, the ``model name`` of this machine's /proc/cpuinfo (called on the node that
        ran the job, never elsewhere). What cannot be read is left out, never guessed."""
        out = {'host': str(host)} if host else {}
        try:
            with open('/proc/cpuinfo', 'r', errors='replace') as f:
                for line in f:
                    key, _, value = line.partition(':')
                    if key.strip() == 'model name' and value.strip():
                        out['cpu_model'] = value.strip()
                        break
        except OSError:
            pass
        return out

    def _record_run_node(self, calc: Dict) -> None:
        """The row's settings_json.host and cpu_model (run_node) when this process is its job's own callback, on
        the node that ran the job; a sweep run by another job is on another node and records neither. Every
        code's completion records them here."""
        if str(calc.get('slurm_job_id') or '') in own_job_ids():
            node = self.run_node(os.environ.get('SLURM_JOB_NODELIST') or os.environ.get('SLURMD_NODENAME'))
            if node:
                self.db.update_calculation_settings(calc['calc_id'], node, merge=True)

    def _finish_code_row(self, calc: Dict, slurm_state: Optional[str] = None, ended: bool = True,
                         ended_at: Optional[datetime] = None):
        """The verdict of a row of another code, recorded, and for a completed run its store path;
        one line per row. Returns the DB status recorded, or None when the row was left as it is."""
        got = self._code_backend(calc)
        if got is None:
            return None
        backend, label = got
        try:
            out, out_name = self._code_output(calc, backend)
            db_status, cls, message = self._code_verdict(calc, backend, label, out, out_name, slurm_state, ended)
        except self._code_errors() as e:
            self._cannot_read(calc, label, e)
            return None
        if db_status is None:
            print(f"  {calc['calc_id']}: {label} run, no verdict from {out_name} yet; left as it is")
            return None
        state = str(slurm_state or '').upper()
        self._record_run_node(calc)
        note = None
        if db_status == 'completed':
            # stored before the row says completed: a run whose results could not be stored (the database
            # or the file system failed; not the store's own refusal) is recorded failed, never completed
            # with nothing stored, and no workflow advances on it
            try:
                note = self._code_store(self.db.get_calculation(calc['calc_id']) or calc, backend, label, out,
                                        strict=True)
            except Exception as e:  # boundary: any failure of the store but its refusal fails the row (STORE_FAILED)
                db_status, cls = 'failed', 'STORE_FAILED'
                message = f"{label} run {out_name} completed, but its results could not be stored: {e}"
        self.db.update_calculation_status(
            calc['calc_id'], db_status,
            slurm_state=state if state in self._TERMINAL_SLURM_STATES else None,
            output_file=str(out) if out is not None else None,
            error_type=cls, error_message=message)
        if db_status == 'completed':
            fresh = self.db.get_calculation(calc['calc_id']) or calc
            print(f"  {calc['calc_id']}: {label} run {out_name} completed; {note}")
            # a workflow step of another code progresses its workflow as a CRYSTAL step does
            # (handle_completed_calculation's guard)
            if self.workflow_enabled and self.auto_submit_followups and self._belongs_to_workflow(fresh):
                self.plan_next_calculation(fresh['material_id'], fresh['calc_id'])
        else:
            self._code_failed_records(calc, backend, out)
            line = f"  {calc['calc_id']}: {label} run {db_status}: {message}"
            held = self._workflow_hold(calc) if db_status == 'failed' else None
            if db_status != 'failed':
                print(line)
            elif self._record_only(calc):
                print(f"{line}; recorded only: `mace recover --calc-id {calc['calc_id']}` retries it")
            elif not (self.enable_error_recovery and self.error_recovery_engine):
                stop = self._recover_stop(calc, cls)
                if stop is None:
                    print(f"{line}; automatic recovery is off; `mace recover --db {self.db_path}` retries it")
                else:
                    print(f"{line}; needs a person: {cls}: {stop}")
            elif held:
                print(f"{line}; workflow {held[0]} is {held[1]}: not recovered now (mace workflow --resume "
                      f"{held[0]}, then mace recover --calc-id {calc['calc_id']})")
            elif ended_at is not None and datetime.now() - ended_at > timedelta(days=self._stale_end_days()):
                print(f"{line}; the job ended on {ended_at:%Y-%m-%d %H:%M}: not resubmitted automatically - "
                      f"run `mace recover --db {self.db_path}` to retry")
            else:
                fresh = self.db.get_calculation(calc['calc_id']) or calc
                self.attempt_error_recovery(fresh, cls, message)
        return db_status

    def _classify_own_code_row(self, calc: Dict) -> None:
        """classify_own_row for a row of another code: its verdict by the same row-scoped update,
        then its store path, without the lock."""
        import sqlite3
        got = self._code_backend(calc)
        if got is None:
            return
        backend, label = got
        try:
            out, out_name = self._code_output(calc, backend)
            db_status, cls, message = self._code_verdict(calc, backend, label, out, out_name, None, True)
        except self._code_errors() as e:
            self._cannot_read(calc, label, e)
            return
        if db_status is None:
            print(f"  {calc['calc_id']}: no verdict from {out_name} yet; left for the next sweep")
            return
        changed = 0
        for attempt in range(6):
            try:
                with self.db._get_connection() as conn, dbsafety.immediate(conn):
                    changed = conn.execute(
                        "UPDATE calculations SET status = ?, output_file = ?, completed_at = ?, "
                        "error_type = ?, error_message = ? WHERE calc_id = ? AND status IN "
                        "('pending', 'submitted', 'running')",
                        (db_status, str(out) if out is not None else None, datetime.now().isoformat(),
                         cls, message, calc['calc_id'])).rowcount
                break
            except sqlite3.Error as e:
                if 'locked' not in str(e).lower() or attempt == 5:
                    print(f"  {calc['calc_id']}: could not record its result: {e}")
                    break
                time.sleep(1.0 + attempt)
        if not changed:
            return
        if db_status == 'completed':
            fresh = self.db.get_calculation(calc['calc_id']) or calc
            print(f"  {calc['calc_id']}: {label} run {out_name} completed (recorded without the lock); "
                  f"{self._code_store(fresh, backend, label, out)}")
        else:
            self._code_failed_records(calc, backend, out)
            print(f"  {calc['calc_id']}: {label} run {db_status}: {message} (recorded without the lock); "
                  f"recover it with `mace recover`")

    def register_run(self, input_file, *, work_dir=None, slurm_job_id=None, status="submitted",
                     settings=None, parent=None) -> str:
        """Create the calculations row of a run of any registered code and return its calc id.

        The code is the one that claims the input by content; a code that is never stored (a dev fake)
        is refused (G6). Another code's run record is its sidecar <stem>.mace.json, written first for
        a hand-written input when the code can (QC13); the material id, formula and metadata come from
        the code's run-time material_record (CORE R2: never from the file name, except through that
        sidecar). The row gets the sidecar's six run columns and its settings (``settings`` merged in).
        An input already registered with a status that is not final returns its calc id. A status of
        'submitted' with no job id sets no submitted_at. ``parent``: the calc id of the run the caller made this
        input from (a workflow step's parent), whose material the run joins. RefusedError when it cannot be
        registered."""
        from mace import codes
        from mace.core.refusal import Refusal, RefusedError
        inp = Path(input_file).absolute()
        backend = codes.for_input(inp)
        if backend is None:
            raise RefusedError([Refusal(f"no registered code reads {inp.name}", category="input")])
        code = backend.name
        refusal = codes.submission_refusal(code)
        if refusal is not None:
            raise RefusedError([refusal])
        with self.db._get_connection() as conn:
            known = conn.execute(
                "SELECT calc_id FROM calculations WHERE input_file = ? AND status IN "
                "('pending', 'submitted', 'running') ORDER BY created_at DESC LIMIT 1", (str(inp),)).fetchone()
        if known:
            return known[0]
        columns, run_settings, calc_subtype, dimensionality, edge = {}, {}, None, None, None
        if not self._other_code({'code': code}):
            material_id, formula, metadata = self.extract_material_info_from_d12(inp)
            from mace.codes.crystal.formula_extractor import registration_info
            dimensionality = registration_info(inp)["dimensionality"]
            calc_type = self.determine_calc_type_from_file(inp)
            from mace.codes.next import deck_record     # a deck written from a finished run: its parent record
            with self.db._get_connection() as conn:
                columns, run_settings, edge = deck_record(inp, conn=conn)
        else:
            # the run record's row: one helper with the folder build's store_code_run
            from mace.database.run_record import code_run_row
            try:
                with self.db._get_connection() as conn:
                    rec = code_run_row(backend, inp, conn=conn)
            except RefusedError:
                raise
            except ValueError as e:
                raise RefusedError([Refusal(str(e), code=code, category="input")]) from None
            material_id, formula, metadata = rec['material_id'], rec['formula'], rec['metadata']
            columns, run_settings, calc_subtype = rec['columns'], rec['settings'], rec['calc_subtype']
            edge = rec.get('edge')
            dimensionality = rec.get('dimensionality')      # the run's declared one, as the folder build stores
            from mace.codes.input_kind import kind_or_refusal
            calc_type, why = kind_or_refusal(backend, inp, inp.read_text(errors='replace'))
            if why:
                raise RefusedError([Refusal(f"{inp.name}: {why}", code=code, category="input")])
        # the material of the name (another code's: its run record's) only when the run is the same input,
        # continues one of its runs or is the same structure (names_join.material_for); a workflow step's and a
        # recovery's is its parent's, a lineage record's parent first
        if parent is None and (settings or {}).get('is_recovery_attempt'):
            parent = (settings or {}).get('parent_calc_id')
        material_id = self.material_for_run(
            material_id, inp,
            lambda: dict(formula=formula, dimensionality=dimensionality or 'CRYSTAL',
                         source_type=inp.suffix.lstrip('.'), source_file=str(inp), metadata=metadata),
            parent=parent, code=code)
        merged = dict(run_settings)
        merged.update(settings or {})
        calc_id = self.db.create_calculation(
            material_id=material_id, calc_type=calc_type, calc_subtype=calc_subtype, input_file=str(inp),
            work_dir=str(work_dir or inp.parent), settings=merged or None)
        if columns:
            self.db.store_run_columns(calc_id, **columns)
        if edge is not None:
            from mace.database.run_record import store_edge
            store_edge(self.db, calc_id, edge)
        if status:
            self.db.update_calculation_status(calc_id, status, slurm_job_id=slurm_job_id)
        return calc_id

    def finish_run(self, calc_id: str, *, slurm_state: Optional[str] = None) -> Optional[str]:
        """Record the result of one ended run: for another code its verdict, store path and file
        records (no recovery); a CRYSTAL row goes through check_completed_or_failed_job. Returns the
        row's status afterwards."""
        calc = self.db.get_calculation(calc_id)
        if not calc:
            return None
        if self._other_code(calc):
            self._finish_code_row(calc, slurm_state=slurm_state, ended=True)
        else:
            self.check_completed_or_failed_job(calc, slurm_state=slurm_state, own_job=True,
                                               own_output_only=True)
        return (self.db.get_calculation(calc_id) or {}).get('status')

    def ingest_finished(self, input_file) -> str:
        """A finished run recorded after the fact (a hand-written input with no sidecar included):
        register_run with no submission time, then finish_run. Returns its calc id."""
        calc_id = self.register_run(input_file)
        self.finish_run(calc_id)
        return calc_id

    def _queued_job_count(self) -> int:
        """The user's jobs in the queue (running and pending, each array task
        counted) for the max-jobs throttle: squeue, else this database's
        active rows. Never crystal_job_status.json: its entries are never
        pruned, and it was also read from ~ and the temp folder."""
        try:
            running, pending = self.check_queue()
            return running + pending
        except Exception as e:
            print(f"  Could not read the queue ({e}); counting this database's active jobs")
        if self.enable_tracking:
            try:
                return sum(len(self.db.get_calculations_by_status(status=s))
                           for s in ('submitted', 'running'))
            except Exception as e:
                print(f"  Could not count the database's active jobs: {e}")
        return 0

    def process_new_d12_files(self):
        """Submit the decks under ``d12_dir`` that have no calculation of their own (N-08; round 252 C).

        A deck is left alone when a calculation records it (any spelling of its path; a symlink is the file it
        points to) or its organized copy, or when its own ``<stem>.out`` beside it is complete; a workflow's
        deck (its folder's ``.workflow_metadata.json`` names a row) is never submitted here. The new decks of a
        name the database does not hold are named together, as a build of the tree names them (``NiO_A``,
        ``NiO_B``; decks proven one material stay one). Before the first job the decks 1.1.6 skipped (another
        deck of their material name had a calculation) are listed. The decks go in the order of their paths; the
        per-pass limit and the queue limit hold as before, and the rest wait for the next pass."""
        found = {}
        for d12_file in sorted(self.d12_dir.glob("**/*.d12")):     # the folder itself and every folder below
            found.setdefault(os.path.realpath(str(d12_file)), d12_file)
        index = _DeckIndex(self.db) if self.enable_tracking else None
        decks = [d for d in found.values() if not _deck_settled(self, index, d)]
        named, lines = ({}, []) if index is None else _name_new_decks(self.db, decks)
        if index is not None:
            first_time = _skipped_before(self.db, decks)
            if first_time:
                lines = lines + _first_time_lines(first_time)

        submitted_count = 0
        queued = None

        for d12_file in decks:
            # Check if we've reached the submission limit for this callback
            if submitted_count >= self.max_submit_per_callback:
                print(f"Reached max submissions per callback ({self.max_submit_per_callback})")
                break
            # Check queue capacity: the jobs really in the queue, plus the
            # ones this callback submitted
            if queued is None:
                queued = self._queued_job_count()
            current_jobs = queued + submitted_count
            if current_jobs >= (self.max_jobs - self.reserve_slots):
                print(f"Queue nearly full ({current_jobs}/{self.max_jobs}), skipping new submissions")
                break
            # the names given here and the decks submitted for the first time: said before the first job
            for line in lines:
                print(line)
            lines = []
            material_id, name = named.get(d12_file, (None, None))
            try:
                if material_id is None:
                    calc_id = self.submit_calculation(d12_file)
                else:
                    calc_id = self.submit_calculation(d12_file, material_id=material_id)
            except DeckTargetTaken as e:
                print(e, file=sys.stderr, flush=True)
                continue
            if calc_id:
                submitted_count += 1
                if material_id is not None:
                    _record_named_input(self.db, material_id, d12_file, name)

    def run_monitoring_cycle(self):
        """Run one cycle of queue monitoring and management."""
        print(f"\n=== Queue Monitoring Cycle - {datetime.now().replace(microsecond=0)} ===")
        
        # Check queue status and update calculations
        self.check_queue_status()
        
        # Check for early job failures
        self.check_early_job_failure()
        
        # Process new .d12 files for submission
        self.process_new_d12_files()
        
        # Print status summary
        if self.enable_tracking:
            stats = self.db.get_database_stats()
            print(f"Database Stats: {stats['total_materials']} materials, "
                  f"{sum(stats.get('calculations_by_status', {}).values())} calculations")
                  
        print("=== End Monitoring Cycle ===\n")
        
    @staticmethod
    def _forget_missing_crystal_module():
        """The finished job found no Pcrystal/Pproperties under its CRYSTAL
        module: drop that module from the cached site choice (a file edit,
        never a module probe), so the next submit checks the modules again."""
        job = os.environ.get('JOB')
        folder = os.environ.get('DIR') or os.environ.get('SLURM_SUBMIT_DIR')
        if not job or not folder:
            return
        try:
            from mace.submission import site
            for name in (f"{job}.out",):
                p = Path(folder) / name
                if not p.is_file():
                    continue
                with open(p, 'rb') as fh:
                    fh.seek(max(0, p.stat().st_size - 65536))
                    tail = fh.read().decode('utf-8', 'replace')
                if site.missing_binary_re(site.safe_load()).search(tail):
                    loaded = [m for m in (os.environ.get('LOADEDMODULES') or '').split(':')
                              if site.is_crystal_module(m)]
                    site.forget_crystal_cache(loaded[-1] if loaded else None)
        except Exception:
            pass

    @staticmethod
    def _analyze_finished_phonopy_set():
        """The job script exports the job (JOB) and its folder (DIR): when that
        folder is a phonopy displacement set (mace opt2d12 --calc-type PHONOPY)
        and every job of it has ended, analyze it as mace analyze phonopy does.
        Never fails the callback."""
        try:
            from mace.phonopy_bridge.cli import analyze_when_complete
            analyze_when_complete(os.environ.get("DIR"), os.environ.get("JOB"))
        except Exception as e:
            print(f"  phonopy analysis skipped: {e}")

    def run_callback_check(self, mode='completion'):
        """Run a single callback check cycle based on trigger mode."""
        self._forget_missing_crystal_module()
        if mode == 'completion':
            # The last displaced job of a phonopy set to end runs the set's
            # analysis (mace analyze phonopy), once, outside the queue lock.
            self._analyze_finished_phonopy_set()
        # Apply throttling to reduce simultaneous callbacks
        if self.throttler:
            self.throttler.throttle(f"callback_{mode}")

        # Inside a MACE job array task: the tasks of one array have the same
        # request and often end together, so the lock is waited for longer
        # (within the task's walltime), and the task's own row is recorded
        # even when the lock never comes free.
        array_task = verified_array_task()
        if self.lock_manager and array_task:
            self._run_array_task_callback(mode, array_task)
            return

        # Acquire distributed lock
        if self.lock_manager:
            import random
            # one lock for every mode: all of them change the queue state
            lock_name = QUEUE_STATE_LOCK
            scale = self._array_lock_scale()
            db_retries = 0
            while True:
                started_with = submissions()
                try:
                    # Execute callback with lock
                    self.lock_manager.with_lock(
                        lock_name,
                        self._run_callback_check_locked,
                        mode,
                        timeout=60 * scale
                    )
                    return
                except TimeoutError:
                    # Record this job's own result (a row-scoped update)
                    # instead of nothing; its follow-up comes with the next sweep
                    print(f"⚠️  Could not acquire lock for {mode} callback - another instance may be running")
                    self.classify_own_row()
                    print(self.NEXT_SWEEP_HINT)
                    return
                except Exception as e:
                    if not dbsafety.is_busy(e):
                        print(f"❌ Error in callback with locking: {e}")
                        if submissions() != started_with:
                            # it failed after submitting a follow-up: running it again
                            # (with or without the lock) would submit that job twice
                            self.classify_own_row()
                            print(self.FOLLOWUP_SUBMITTED_HINT)
                            return
                        # Fall back to running without lock
                        self._run_callback_check_locked(mode)
                        return
                    # The database stayed busy. Never re-run the callback
                    # unlocked, and never after it submitted a job: a re-run
                    # would submit that follow-up a second time.
                    if submissions() != started_with:
                        print(f"⚠️  The database was busy after this callback submitted a job ({e}).")
                        self.classify_own_row()
                        print(self.FOLLOWUP_SUBMITTED_HINT)
                        return
                    if db_retries >= 5:
                        print(f"❌ The database stayed busy ({e}); recording this job's own result only.")
                        self.classify_own_row()
                        print(self.NEXT_SWEEP_HINT)
                        return
                    db_retries += 1
                    time.sleep(random.uniform(0.5, 1.5) * 2.0 * scale)
        else:
            # No lock manager available, run directly
            try:
                self._run_callback_check_locked(mode)
            except Exception as e:
                if not dbsafety.is_busy(e):
                    raise
                print(f"⚠️  The database was busy ({e}); recording this job's own result only.")
                self.classify_own_row()
                print(self.NEXT_SWEEP_HINT)

    NEXT_SWEEP_HINT = ("  Its follow-up step comes with the next sweep "
                       "(mace manager --callback-mode completion)")
    FOLLOWUP_SUBMITTED_HINT = ("  A follow-up was already submitted in this callback; the rest is left for "
                               "the next sweep (mace manager --callback-mode completion)")
            
    # Lock waits of a callback inside a job array task (seconds; scaled by
    # MACE_ARRAY_LOCK_SCALE, which only the tests set).
    ARRAY_LOCK_BUDGET = 900
    ARRAY_LOCK_WALLTIME_MARGIN = 300
    ARRAY_LOCK_BASE, ARRAY_LOCK_FACTOR, ARRAY_LOCK_CAP = 5.0, 1.5, 60.0

    def _array_lock_scale(self) -> float:
        try:
            return max(float(os.environ.get('MACE_ARRAY_LOCK_SCALE') or 1.0), 1e-3)
        except ValueError:
            return 1.0

    def _run_array_task_callback(self, mode: str, task_id: str):
        """The callback of job array task A_T.

        The lock is retried with jittered backoff (5 s, x1.5, at most 60 s
        between tries) for up to 15 minutes, never past the task's walltime
        less 5 minutes. A 'database is locked' error inside the locked run is
        retried up to 5 times. When the lock never comes free, the task's own
        row is classified outside the lock (a row-scoped update), and the
        next callback or `mace manager --callback-mode completion` chains its
        follow-up.
        """
        import random
        import sqlite3
        scale = self._array_lock_scale()
        lock_name = QUEUE_STATE_LOCK
        budget = self.ARRAY_LOCK_BUDGET * scale
        left_in_job = remaining_walltime_seconds()
        if left_in_job is not None:
            budget = min(budget, max(left_in_job - self.ARRAY_LOCK_WALLTIME_MARGIN * scale, 0))
        deadline = time.time() + budget
        wait = self.ARRAY_LOCK_BASE * scale
        db_retries = 0
        while True:
            started_with = submissions()
            try:
                self.lock_manager.with_lock(lock_name, self._run_callback_check_locked, mode,
                                            timeout=max(min(2.0 * scale, deadline - time.time()),
                                                        0.05))
                return
            except TimeoutError:
                pass
            except sqlite3.OperationalError as e:
                if 'locked' not in str(e).lower() or db_retries >= 5:
                    print(f"❌ Error in array task callback: {e}")
                    break
                if submissions() != started_with:
                    # this attempt already submitted a job: a re-run would submit it again
                    print(f"⚠️  The database was busy after this callback submitted a job ({e}).")
                    self.classify_own_row()
                    print(self.FOLLOWUP_SUBMITTED_HINT)
                    return
                db_retries += 1
                time.sleep(random.uniform(0.5, 1.5) * 2.0 * scale)
                continue
            except Exception as e:
                print(f"❌ Error in callback with locking: {e}")
                break
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            time.sleep(min(wait * random.uniform(0.7, 1.3), remaining))
            wait = min(wait * self.ARRAY_LOCK_FACTOR, self.ARRAY_LOCK_CAP * scale)
        print(f"⚠️  Array task {task_id}: the queue lock did not come free; "
              f"recording this task's own result without it")
        self.classify_own_row()

    def classify_own_row(self):
        """Record the result of this job array task's own calculation
        without the global lock: completed, from its own output, by a
        row-scoped update; then its properties. Its follow-up step is
        submitted by the next sweep (any later callback, or
        `mace manager --callback-mode completion`), which chains every
        completed row not yet processed. A run that did not complete is left
        for that sweep, which also starts its recovery."""
        if not self.enable_tracking:
            return
        from mace.completion_checker import categorize_output_file
        for calc in own_rows(self.db):
            if calc.get('status') not in ('pending', 'submitted', 'running'):
                continue
            if self._other_code(calc):
                self._classify_own_code_row(calc)
                continue
            out = self._own_output(calc)
            if not out:
                print(f"  {calc['calc_id']}: no output of its own yet; left for the next sweep")
                continue
            try:
                category, _ = categorize_output_file(out)
            except Exception as e:
                print(f"  {calc['calc_id']}: could not read {out.name}: {e}")
                continue
            if not category.startswith('complete'):
                print(f"  {calc['calc_id']}: did not complete; the next sweep classifies it "
                      f"and starts its recovery")
                continue
            now = datetime.now().isoformat()
            changed = 0
            for attempt in range(6):
                try:
                    with self.db._get_connection() as conn, dbsafety.immediate(conn):
                        changed = conn.execute(
                            "UPDATE calculations SET status = 'completed', output_file = ?, "
                            "completed_at = ? WHERE calc_id = ? AND status IN "
                            "('pending', 'submitted', 'running')",
                            (str(out), now, calc['calc_id'])).rowcount
                    break
                except Exception as e:
                    if 'locked' not in str(e).lower() or attempt == 5:
                        print(f"  {calc['calc_id']}: could not record completion: {e}")
                        break
                    time.sleep(1.0 + attempt)
            if changed:
                print(f"  {calc['calc_id']}: completed (recorded without the lock). Its next "
                      f"step follows with the next callback; to run it now: "
                      f"mace manager --callback-mode completion")
                fresh = self.db.get_calculation(calc['calc_id']) or calc
                self.extract_and_store_input_settings(fresh)
                self.update_file_records(fresh)
                self.extract_and_store_properties(fresh)
                self.update_material_information(fresh)

    def _completion_steps(self):
        """The completion callback's own work: record results, recover
        failures, progress the workflow (submissions are held by the caller
        and drained afterwards)."""
        if self._records_only_here():
            return
        # First, populate database with any completed jobs not yet tracked
        if self.is_workflow_context:
            self._populate_completed_jobs_from_outputs()

        self.check_queue_status()

        # Another job's optimization may be looping on FINALRUN: the
        # completion callbacks are what runs in an unattended workflow.
        self.recover_running_finalrun_loops()

        # In workflow context, use workflow engine for progression instead of basic D12 processing
        if self.is_workflow_context and self.workflow_enabled:
            self._trigger_workflow_progression()
            # A job array task holding the lock: its siblings, which end
            # together with it, may have recorded their results while it
            # ran; chain those too before letting go.
            if verified_array_task():
                self._trigger_workflow_progression()
        else:
            # Manual run: record status and stop. This used to fall through
            # to process_new_d12_files(), which globs **/*.d12 and submits
            # every deck with no DB record — so the SP/D3 the user had just
            # generated by hand got submitted the moment an unrelated job
            # finished. Keeping the queue fed is what `mace manager` and
            # `--callback-mode submit_new` are for; both still do it. (Held
            # jobs are still submitted: that is the queue drain, not progression.)
            if getattr(self, 'untracked_step', False):
                print(UNTRACKED_STEP_LINE)
            else:
                print("  Manual submission (no workflow plan) - status recorded, "
                      "no follow-up jobs submitted.")

    def _drain_queue(self):
        """Submit held jobs (this database's and those of every workflow this
        MACE install registered) while the user-wide queue budget has room;
        never fails the callback. An untracked job's step has no database of
        its own: it drains the registered ones."""
        untracked = getattr(self, 'untracked_step', False)
        if not self.enable_tracking and not untracked:
            return
        try:
            # a short wait for the budget lock: its holder is submitting
            # anyway, and a later completion or drain releases what is held
            rep = budget.drain(dbs=[] if untracked else [self.db_path], out=lambda m: print(m), timeout=20)
        except Exception as e:
            if dbsafety.is_busy(e):
                raise
            print(f"  Queue drain skipped: {e}")
            return
        released, held = len(rep.get("released") or []), sum((rep.get("held") or {}).values())
        if not rep.get("lock", True):
            print("  Queue drain skipped: another MACE process holds the queue budget lock")
        elif released or held:
            print(f"  Queue: submitted {released} held job(s); {held} still held "
                  f"({rep.get('used')} of {rep.get('budget')} queued)")

    def _run_callback_check_locked(self, mode='completion'):
        """Internal callback implementation with lock protection."""
        print(f"\n=== Queue Manager Callback ({mode}) - {datetime.now().replace(microsecond=0)} ===")
        
        if mode == 'completion':
            # Job completion callback - check status and trigger workflow progression.
            # Every job this callback makes (recovery resubmissions, next steps)
            # is held first and then submitted by the queue drain below, in the
            # [queue] order, together with the held work of every workflow.
            with budget.deferred():
                self._completion_steps()
            if os.environ.get('SLURM_JOB_ID'):
                budget.job_is_ending()       # this job ends with this callback
            self._drain_queue()
        elif mode == 'early_failure':
            # Early failure detection
            self.check_early_job_failure()
            
        elif mode == 'status_check':
            # General status check
            if not self._records_only_here():
                self.check_queue_status()
                self.recover_running_finalrun_loops()
            self._drain_queue()
            
        elif mode == 'submit_new':
            # Submit new jobs if capacity available
            if not self.enable_tracking or self._continues():
                self.process_new_d12_files()
            self._drain_queue()
            
        elif mode == 'full_check':
            # Full monitoring cycle
            if not self._records_only_here():
                self.run_monitoring_cycle()
            self._drain_queue()
            
        # Print status summary (a full_check's monitoring cycle has printed it)
        if self.enable_tracking and mode != 'full_check':
            stats = self.db.get_database_stats()
            print(f"Database Stats: {stats['total_materials']} materials, "
                  f"{sum(stats.get('calculations_by_status', {}).values())} calculations")

        # The plan's post-completion action (archive / export and delete),
        # once this callback finds every step of the workflow finished. Last,
        # since it can move the database this callback works on.
        if mode == 'completion' and self.is_workflow_context and self.workflow_enabled:
            try:
                from mace.workflow.engine import WorkflowEngine
                base_dir = str(getattr(self, 'workflow_root', None) or self.d12_dir)
                WorkflowEngine(self.db_path, base_dir).finish_workflow_if_done(self.db_path)
            except Exception as e:
                print(f"  Could not check whether the workflow has finished: {e}")

        print("=== Callback Complete ===\n")
            
    def get_status_report(self) -> Dict:
        """Generate a comprehensive status report."""
        report = {
            'timestamp': datetime.now().isoformat(),
            'queue_info': {},
            'database_stats': {}
        }
        
        # Legacy queue info
        report['queue_info'] = {
            'submitted_jobs': len(self.legacy_job_status.get("submitted", {})),
            'max_jobs': self.max_jobs,
            'reserve_slots': self.reserve_slots
        }
        
        # Database statistics
        if self.enable_tracking:
            report['database_stats'] = self.db.get_database_stats()
            
        return report


    def store_workflow_configuration_as_template(self, workflow_config_file: Path = None):
        """Store current workflow configuration as a template in the database."""
        if not self.enable_tracking:
            return
            
        try:
            # Find workflow configuration file if not provided
            if not workflow_config_file:
                config_dir = Path.cwd() / "workflow_configs"
                # not the CIF-conversion copy, workflow_plan_<id>_updated.json
                config_files = [p for p in config_dir.glob("workflow_plan_*.json")
                                if not p.stem.endswith("_updated")]
                if not config_files:
                    print("  ⚠️  No workflow configuration files found")
                    return
                workflow_config_file = sorted(config_files)[-1]  # Use most recent
            
            if not workflow_config_file.exists():
                print(f"  ⚠️  Workflow config file not found: {workflow_config_file}")
                return
                
            print(f"  📋 Storing workflow configuration as template: {workflow_config_file.name}")
            
            # Load workflow configuration
            with open(workflow_config_file, 'r') as f:
                config = json.load(f)
            
            # Extract template information
            template_id = f"template_{config['created'].replace(':', '').replace('-', '').replace('.', '_')}"
            template_name = f"{config['input_type'].upper()} → {' → '.join(config['workflow_sequence'])}"
            description = f"Auto-generated from {workflow_config_file.name}"
            
            # Convert workflow steps to template format
            workflow_steps = []
            for step_num, calc_type in enumerate(config['workflow_sequence'], 1):
                step_key = f"{calc_type}_{step_num}"
                step_config = config['step_configurations'].get(step_key, {})
                
                workflow_steps.append({
                    'step_number': step_num,
                    'calc_type': calc_type,
                    'source': step_config.get('source', 'unknown'),
                    'slurm_config': step_config.get('slurm_config', {}),
                    'dependencies': [step_num - 1] if step_num > 1 else []
                })
            
            # Store template in database
            self.db.create_workflow_template(
                template_id=template_id,
                template_name=template_name,
                workflow_steps=workflow_steps,
                description=description
            )
            
            print(f"  ✅ Stored workflow template: {template_id}")
            return template_id
            
        except Exception as e:
            print(f"  ❌ Error storing workflow template: {e}")
            return None
    
    def create_workflow_instance_for_material(self, material_id: str, template_id: str = None):
        """Create a workflow instance for a material."""
        if not self.enable_tracking:
            return None
            
        try:
            # Use most recent template if not specified
            if not template_id:
                templates = self.db.get_all_workflow_templates()
                if not templates:
                    print(f"  ⚠️  No workflow templates found")
                    return None
                template_id = templates[0]['template_id']
            
            # Create workflow instance
            instance_id = self.db.create_workflow_instance(material_id, template_id)
            print(f"  📋 Created workflow instance: {instance_id}")
            return instance_id
            
        except Exception as e:
            print(f"  ❌ Error creating workflow instance for {material_id}: {e}")
            return None


def _own_files(work_dir, input_file):
    """The test of a file name for a run's file records (N-27): None when ``work_dir`` holds at most one deck
    (.d12, .d3), so every file there is the run's; else a file is the run's when its input's stem is the longest
    deck stem its name starts with (``<stem>.``), never a neighbor deck's."""
    if not input_file:
        return None
    try:
        decks = [p for p in Path(work_dir).iterdir() if p.suffix.lower() in ('.d12', '.d3') and p.is_file()]
    except OSError:
        return None
    if len(decks) <= 1:
        return None
    mine = Path(input_file).stem
    stems = {p.stem for p in decks} | {mine}

    def own(name):
        hits = [stem for stem in stems if name.startswith(stem + '.')]
        return bool(hits) and max(hits, key=len) == mine
    return own


# --- the decks mace manager submits (N-08; PLAN-NAMES section 3.5, 3.8) -------------------------------------------

def _file_sha256(path) -> Optional[str]:
    import hashlib
    h = hashlib.sha256()
    try:
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                h.update(block)
    except OSError:
        return None
    return h.hexdigest()


def _shown_path(path) -> str:
    """A path as the working folder names it (as given when it lies outside the working folder)."""
    try:
        rel = os.path.relpath(str(path))
    except ValueError:                  # another drive (Windows)
        return str(path)
    return str(path) if rel.startswith('..') else rel


class _DeckIndex:
    """What one pass over the decks reads once: the real paths of the inputs the calculations record (pre-screen
    rows left out), and every material's source file and listed ``inputs`` ({real path: [(material id, whether
    it is the source file)]})."""

    def __init__(self, db):
        from mace.core.screen_rows import runs_sql
        from mace.database.populate_completed_jobs import _recorded_path
        self.db = db
        with db._get_connection() as conn:
            inputs = conn.execute("SELECT input_file FROM calculations WHERE input_file IS NOT NULL AND %s"
                                  % runs_sql(conn)).fetchall()
            materials = conn.execute("SELECT material_id, source_file, metadata_json FROM materials").fetchall()
        self.recorded = {p for p in (_recorded_path(db, r[0]) for r in inputs) if p}
        self.inputs: Dict[str, List[Tuple[str, bool]]] = {}
        for material_id, source, metadata in materials:
            listed = [(source, True)] if source else []
            if metadata and '"inputs"' in metadata:
                try:
                    entries = json.loads(metadata).get('inputs') or []
                except (ValueError, AttributeError):
                    entries = []
                listed += [(e['path'], False) for e in entries if isinstance(e, dict) and e.get('path')]
            for path, is_source in listed:
                real = _recorded_path(db, path)
                if real:
                    self.inputs.setdefault(real, []).append((material_id, is_source))

    def records(self, deck) -> bool:
        return os.path.realpath(str(deck)) in self.recorded


def _workflow_deck(deck) -> bool:
    """A workflow's deck: its folder's ``.workflow_metadata.json`` names a row (an engine step's or branch's
    folder), or the folder is a branch of a step (``step_<n>_<TYPE>/<run>/``) with its ordering pointer
    ``magnetic_ordering.json`` beside the deck, written before the deck and the row: the workflow submits it,
    never mace manager."""
    folder = Path(deck).parent
    try:
        metadata = json.loads((folder / '.workflow_metadata.json').read_text())
    except (OSError, ValueError):
        metadata = None
    if isinstance(metadata, dict) and metadata.get('calc_id'):
        return True
    return (folder / 'magnetic_ordering.json').is_file() and bool(re.fullmatch(r'step_\d+_\w+', folder.parent.name))


def _complete_output(deck) -> bool:
    """The deck's own ``<stem>.out`` beside it is a finished run."""
    out = Path(deck).with_suffix('.out')
    if not out.is_file():
        return False
    try:
        from mace.completion_checker import categorize_output_file
        return categorize_output_file(out)[0].startswith('complete')
    except Exception:  # boundary: an output the checker cannot read is not a finished run
        return False


def _organized_copy_recorded(manager, index, deck) -> bool:
    """A calculation records the deck's organized copy (``submission_target``'s organized form under the
    manager's folder: ``<type>/<material>/<material>_<type>.d12``, a TAU step's under the deck's own name) for a
    material whose source file or listed input the deck is. The copy is the deck's when the deck is the
    material's source file or the copy holds the deck's bytes (a second input of the material has a copy of its
    own only when its bytes went there)."""
    claims = index.inputs.get(os.path.realpath(str(deck)))
    if not claims:
        return False
    calc_type = EnhancedCrystalQueueManager.determine_calc_type_from_file(manager, Path(deck))
    kind = calc_type.lower()
    mine = None
    for material_id, is_source in claims:
        name = Path(deck).name if calc_type.rstrip('0123456789') == 'TAU' else f"{material_id}_{kind}.d12"
        copy = Path(manager.d12_dir) / kind / material_id / name
        if os.path.realpath(str(copy)) not in index.recorded:
            continue
        if is_source:
            return True
        mine = mine or _file_sha256(deck)
        if mine is not None and _file_sha256(copy) == mine:
            return True
    return False


def _deck_settled(manager, index, deck) -> bool:
    """Whether mace manager leaves ``deck`` alone: a workflow's deck; with a database (``index``), a deck a
    calculation records (itself or its organized copy) or whose own output beside it is finished."""
    if _workflow_deck(deck):
        return True
    if index is None:
        return False
    return index.records(deck) or _organized_copy_recorded(manager, index, deck) or _complete_output(deck)


def _name_new_decks(db, decks):
    """The material ids the new decks of one name take together, as a build of the tree names them (C2N-221):
    ({deck: (material id, name)} for the decks named here, the lines that say so (T-N1)). A deck a magnetic study
    lists (test 0) and a name the database holds are left to ``names_join.material_for`` (its joins and
    split-offs). The rest, grouped by name without case and in the order of their paths: decks proven one
    material (``names_join.same_material``: one structure, a lineage record, a finished run of one that ended in
    the other's structure) are one class; a class that meets a material split off the name before joins it;
    the others get ``names`` run names (``NiO_A``, ``NiO_B``) when there are several of them or the name was
    split before."""
    if not decks:
        return {}, []
    from mace.core import names
    from mace.database import names_join as J
    from mace.magnetic import study
    groups: Dict[str, List[Path]] = {}
    for deck in decks:
        if study.find(deck) is not None:
            continue
        groups.setdefault(names.fold(create_material_id_from_file(deck)), []).append(deck)
    named, lines = {}, []
    for key in sorted(groups):
        members = groups[key]
        name = create_material_id_from_file(members[0])
        if J._spellings(db, name):
            continue
        splits = J._split_offs(db, name, members[0])
        if len(members) < 2 and not splits:
            continue
        classes: List[List[Path]] = []
        for deck in members:
            for cls in classes:
                if J.same_material(cls[0], deck, db=db).same:
                    cls.append(deck)
                    break
            else:
                classes.append([deck])
        if len(classes) < 2 and not splits:
            continue
        ids: Dict[int, str] = {}
        for k, cls in enumerate(classes):
            clock = J._Clock()
            first = Path(cls[0])
            start = (lambda path=first: J._start(path, None, None))
            joined = next((m for m in splits if J._ask(J._Material(db, m), first, start, clock) is not None), None)
            if joined is not None:
                ids[k] = joined
        new = [k for k in range(len(classes)) if k not in ids]
        if new:
            taken = {names.fold(t) for t in J._taken(db)} | ({names.fold(name)} if splits else set())
            run_names, kind = names._distinct([(str(classes[k][0]), name) for k in new], taken, True)
            for k in new:
                ids[k] = run_names[str(classes[k][0])]
            why = (names.WHY_REST if kind == "rest" else names.WHY_FOLDER).format(
                k=sum(len(cls) for cls in classes), name=name)
            plan = names.NamePlan(rows=[names.NameRow(path=str(deck), name=name, key=names.fold(name),
                                                      run_name=ids[k], why=why)
                                        for k, cls in enumerate(classes) for deck in cls])
            plan.rows.sort(key=lambda r: (names.fold(r.run_name), r.path))
            from mace.utils import ui
            cols = ui._terminal_columns(sys.stdout)          # the lines are printed two columns in
            lines += [f"  {line}" for line in names.table(plan, relative_to=os.getcwd(),
                                                          width=None if cols is None else cols - 2)]
        for k, cls in enumerate(classes):
            for deck in cls:
                named[deck] = (ids[k], name)
    return named, lines


def _record_named_input(db, material_id, deck, name) -> None:
    """A material named here keeps what a build's new material keeps in ``metadata_json``: its ``inputs`` (path,
    sha256) and ``split_from`` (the name it was split off), merged into what it holds."""
    entry = {"path": str(deck), "sha256": _file_sha256(deck)}
    with db._get_connection() as conn:
        held = conn.execute("SELECT metadata_json FROM materials WHERE material_id = ?", (material_id,)).fetchone()
        if not held:
            return
        try:
            metadata = json.loads(held[0]) if held[0] else {}
        except ValueError:
            return                      # not ours to rewrite
        if not isinstance(metadata, dict):
            return
        inputs = [e for e in (metadata.get('inputs') or []) if isinstance(e, dict)]
        if all(e.get('path') != entry['path'] for e in inputs):
            inputs.append(entry)
        metadata['inputs'] = inputs
        metadata.setdefault('split_from', name)
        conn.execute("UPDATE materials SET metadata_json = ?, updated_at = ? WHERE material_id = ?",
                     (json.dumps(metadata), datetime.now().isoformat(), material_id))


class DeckTargetTaken(Exception):
    """An organized submission whose target already holds another input's deck (N-09): nothing is copied."""


#: T-N8 for a deck whose organized target holds another input's deck
TARGET_TAKEN = ("mace manager: {a} and {b} would both write {file} in {folder}: {b} is not submitted. Submit it in "
                "place (without --organize), or give one of the two another name.")


def _copy_source(db, target, digest) -> Optional[str]:
    """The input an organized copy ``target`` (its bytes' sha256 ``digest``) was written from: of the materials
    whose calculations record the copy, the source file or listed input that holds those bytes now, or did when
    it was listed; None when none does (a copy no record explains)."""
    from mace.database.populate_completed_jobs import _recorded_forms, _recorded_path
    from mace.properties.reference import may_compare
    forms = _recorded_forms(db, target)
    with db._get_connection() as conn:
        found = [r[0] for r in conn.execute("SELECT DISTINCT material_id FROM calculations WHERE input_file IN (%s)"
                                            % ",".join("?" * len(forms)), forms)]
        rows = [conn.execute("SELECT source_file, metadata_json FROM materials WHERE material_id = ?",
                             (m,)).fetchone() for m in found]
    for row in rows:
        if not row:
            continue
        source, metadata = row
        listed = [(source, None)] if source else []
        try:
            entries = (json.loads(metadata).get('inputs') or []) if metadata else []
        except (ValueError, AttributeError):
            entries = []
        listed += [(e['path'], e.get('sha256')) for e in entries if isinstance(e, dict) and e.get('path')]
        for path, recorded in listed:
            real = _recorded_path(db, path)
            if recorded == digest or (real and os.path.isfile(real) and may_compare(real) and _file_sha256(real) == digest):
                return real or path
    return None


def _refuse_taken_target(manager, target, deck, work_dir) -> None:
    """N-09: an organized submission (not a resubmission's, not a workflow step's) whose target holds another
    input's deck (other bytes, copied from another source path) raises DeckTargetTaken: nothing is copied over
    it. A target no record explains is replaced, as 1.1.6 did (round 252 A); the same input (by its path) or the
    same bytes replace it too."""
    if work_dir is not None or getattr(manager, 'is_workflow_context', False) or not Path(target).is_file():
        return
    if os.path.realpath(str(target)) == os.path.realpath(str(deck)):
        return
    db = getattr(manager, 'db', None) if getattr(manager, 'enable_tracking', False) else None
    if db is None:
        return
    theirs = _file_sha256(target)
    if theirs is None or theirs == _file_sha256(deck):
        return
    source = _copy_source(db, target, theirs)
    if source is None or os.path.realpath(source) == os.path.realpath(str(deck)):
        return
    raise DeckTargetTaken(TARGET_TAKEN.format(a=_shown_path(source), b=_shown_path(deck), file=Path(target).name,
                                              folder=_shown_path(Path(target).parent)))


def _workflow_row_target(manager, calc) -> Tuple[Optional[int], Optional[str]]:
    """(branch, template) of a workflow row submitted again (a recovery): its sampled-frame branch
    (``settings_json.frame_branch``, None outside one), and the template its step's job was written from, named as
    the workflow executor names it (``submitcrystal23_<type>_<step>.sh``, ``submit_prop_<type>_<step>.sh``), in
    the workflow's own copy of its templates, else in the folder's ``workflow_scripts/``; None when neither holds
    it (the calculation type's template then). The table of _setup_script_paths names the templates of one plan
    only (OPT first, SP second): a workflow whose first step is the SP has no ``submitcrystal23_sp_2.sh``."""
    try:
        settings = json.loads(calc.get('settings_json') or '{}')
    except (json.JSONDecodeError, TypeError):
        settings = {}
    if not isinstance(settings, dict):
        settings = {}
    branch = settings.get('frame_branch')
    if not isinstance(branch, int) or isinstance(branch, bool):
        branch = None
    root = getattr(manager, 'workflow_root', None)
    step = settings.get('workflow_step')
    if not (getattr(manager, 'is_workflow_context', False) and root and isinstance(step, int)):
        return branch, None
    calc_type = str(calc.get('calc_type') or '')
    base = calc_type.rstrip('0123456789')
    if base in ('OPT', 'SP', 'FREQ', 'ELASTIC', 'EOS', 'QHA', 'CPHF'):
        name = f"submitcrystal23_{base.lower()}_{step}.sh"
    elif base in ('BAND', 'DOSS', 'TRANSPORT', 'CHARGE+POTENTIAL', 'ORBITALS', 'COOP', 'XFAC', 'SPOLBP'):
        name = f"submit_prop_{calc_type.lower()}_{step}.sh"
    else:
        return branch, None
    folders = [Path(root) / "workflow_scripts"]
    if settings.get('workflow_id'):
        from mace.workflow.context import workflow_scripts_dir
        folders.insert(0, workflow_scripts_dir(root, settings['workflow_id']))
    for folder in folders:
        if (folder / name).is_file():
            return branch, str(folder / name)
    return branch, None


def _skipped_before(db, decks) -> List[Path]:
    """The decks 1.1.6's pass skipped: their material name (the id of the file name) had a calculation, or
    another deck of that name came before them in the same pass (round 252 C)."""
    from mace.core.screen_rows import runs
    seen, out = set(), []
    for deck in decks:
        material_id = create_material_id_from_file(deck)
        if material_id in seen or runs(db.get_calculations_by_status(material_id=material_id)):
            out.append(deck)
        seen.add(material_id)
    return out


def _first_time_lines(decks) -> List[str]:
    """T-N15: the decks submitted for the first time, at most 20 named."""
    k = len(decks)
    lines = [f"{k} deck not submitted before is submitted now:" if k == 1 else
             f"{k} decks not submitted before are submitted now:"]
    lines += [f"  {_shown_path(deck)}" for deck in decks[:20]]
    if k > 20:
        lines.append(f"  … and {k - 20} more")
    return lines


def main():
    """Main function with command-line interface."""
    # Follow-up jobs this run submits pin this install, as `mace` does.
    from mace.utils.install_home import pin_install_home
    pin_install_home()
    parser = argparse.ArgumentParser(
        description="Enhanced CRYSTAL Queue Manager with Material Tracking"
    )
    parser.add_argument(
        "--d12-dir", 
        default=".", 
        help="Directory containing .d12 files (default: current directory)"
    )
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help="Old queue limit (a job script's line): at most max_jobs - reserve jobs of yours "
             "queued, or your queue budget ([queue] in site.toml) when that is smaller"
    )
    parser.add_argument(
        "--reserve",
        type=int,
        default=None,
        help="Job slots --max-jobs leaves free (see --max-jobs)"
    )
    parser.add_argument(
        "--db",
        dest="db_path",
        metavar="PATH",
        default=None,
        help="Path to materials database (default: materials.db)"
    )
    parser.add_argument("--db-path", dest="db_path", help=argparse.SUPPRESS)   # the older spelling (job scripts)
    parser.add_argument(
        "--callback-mode", 
        choices=['completion', 'early_failure', 'status_check', 'submit_new', 'full_check'],
        default='completion',
        help="Callback mode (default: completion)"
    )
    parser.add_argument(
        "--disable-tracking", 
        action="store_true", 
        help="Disable material tracking (legacy mode)"
    )
    parser.add_argument(
        "--status", 
        action="store_true", 
        help="Show status report and exit"
    )
    parser.add_argument(
        "--submit-file", 
        help="Submit a specific .d12 file and exit"
    )
    parser.add_argument(
        "--max-submit", 
        type=int, 
        default=5, 
        help="Maximum number of new jobs to submit in one callback (default: 5)"
    )
    parser.add_argument(
        "--disable-error-recovery", 
        action="store_true", 
        help="Disable automatic error recovery"
    )
    parser.add_argument(
        "--max-recovery-attempts",
        type=int,
        default=3,
        help="Maximum recovery attempts per job (default: 3)"
    )
    parser.add_argument(
        "--organize",
        action="store_true",
        help="Copy each input into a <calc_type>/<material_id>/ folder (organized). "
             "Default is in-place: submit files where they are, no copies."
    )
    parser.add_argument("--include-hidden", action="store_true",
                        help="Also register outputs inside hidden folders and with hidden names (names that start with a dot)")

    args = parser.parse_args()
    db_named = args.db_path is not None
    args.db_path = args.db_path or "materials.db"
    # A job script's --max-jobs/--reserve (1.1.5/1.1.6 write 950/50): the
    # queue budget is the smaller of max_jobs - reserve and the site budget.
    if args.max_jobs is not None:
        budget.set_legacy_cap(args.max_jobs, args.reserve or 0)
        max_jobs, reserve = args.max_jobs, args.reserve or 0
    else:
        if args.reserve is not None:
            print("Warning: --reserve is ignored without --max-jobs: the queue budget applies. Set the reserve with [queue] reserve in site.toml (mace queue status shows it), or pass --max-jobs N too.", file=sys.stderr)
        cfg = budget.resolve(quiet=True)
        max_jobs, reserve = cfg.budget + cfg.reserve, cfg.reserve
    # the mode this process runs (a job's completion step prints its start-up and log lines; a command does not)
    budget.set_callback_mode(None if (args.status or args.submit_file) else args.callback_mode)

    # Create queue manager
    manager = EnhancedCrystalQueueManager(
        d12_dir=args.d12_dir,
        max_jobs=max_jobs,
        reserve_slots=reserve,
        db_path=args.db_path,
        enable_tracking=not args.disable_tracking,
        enable_error_recovery=not args.disable_error_recovery,
        max_recovery_attempts=args.max_recovery_attempts,
        organize_outputs=args.organize,
        untracked_step=not (args.status or args.submit_file) and _untracked_job_step(args, db_named)
    )
    
    manager.max_submit_per_callback = args.max_submit
    manager.include_hidden = args.include_hidden
    
    if args.status:
        # Print status report and exit
        report = manager.get_status_report()
        print(json.dumps(report, indent=2))
        
    elif args.submit_file:
        # Submit specific file and exit
        d12_file = Path(args.submit_file)
        if not d12_file.exists():
            print(f"Error: File {d12_file} not found")
            sys.exit(1)
            
        try:
            with trust.user_asked():
                calc_id = manager.submit_calculation(d12_file)
        except DeckTargetTaken as e:
            print(e, file=sys.stderr)
            sys.exit(2)
        if calc_id:
            print(f"Successfully submitted calculation: {calc_id}")
        else:
            print("Failed to submit calculation")
            sys.exit(1)
            
    else:
        # Run callback check
        if trust.ask_first() and not args.disable_tracking and Path(args.db_path).is_file():
            trust.consent(args.db_path)
        if args.callback_mode == 'completion':
            # inside a job of MACE's local queue: its runner then runs no second completion step (F456-37)
            from mace.submission.scheduler.local import own_completion_started
            own_completion_started()
        manager.run_callback_check(args.callback_mode)


if __name__ == "__main__":
    main()