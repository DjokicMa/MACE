#!/usr/bin/env python3
"""
CRYSTAL Error Recovery Engine
-----------------------------
Automated error detection and recovery for CRYSTAL calculations.
Integrates with existing error detection scripts and provides
configurable recovery strategies.

Key Features:
- Integration with existing fixk.py and updatelists2.py
- YAML-based configuration for recovery rules
- Automatic job resubmission with fixes applied
- Recovery attempt tracking and escalation
- Support for common CRYSTAL error patterns

Author: Based on implementation plan for material tracking system
"""

import contextlib
import io
import os
import sys
import yaml
import subprocess
import shutil
import re
import json
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import threading

# Import MACE components
try:
    from mace.database.materials import MaterialDatabase
    from mace.database.materials_contextual import ContextualMaterialDatabase
    from mace.workflow.context import get_current_context
    from mace.recovery.detector import CrystalErrorDetector
    from mace.recovery import opt_geometry, opt_restart, slurm_limits
    from mace.core.run import DEFAULT_CODE, code_of
except ImportError as e:
    print(f"Error importing required modules: {e}")
    print(f"Make sure all required Python files are in the same directory as {__file__}")
    sys.exit(1)


# The detector and older manager versions store error types under different
# names than the recovery-config keys; map them to canonical config keys so
# those failures are actually recoverable
ERROR_TYPE_ALIASES = {
    'time_limit': 'timeout_error',
    'scf_convergence': 'convergence_error',
    'scf_error': 'convergence_error',
    'disk_quota': 'disk_space_error',
}


def canonical_error_type(error_type: str) -> str:
    """Normalize an error type to the recovery-config key naming."""
    return ERROR_TYPE_ALIASES.get(error_type, error_type)


def in_job_callback() -> bool:
    """True in a job's callback: the queue manager run by the job script's last line (``manager.py
    --callback-mode ...``), whose output goes to the job's output file."""
    return "--callback-mode" in sys.argv[1:]


def log(text: str) -> None:
    """One of the engine's log lines ("Attempting recovery for ...", "Applying ... fix for ..."): printed in a
    job's callback, where it goes to the job's output file; an interactive command (mace recover, its dry run,
    --prepare-only) prints its own lines instead."""
    if in_job_callback():
        print(text)


def _same_numbers(a: str, b: str, tol: float = 1e-6) -> bool:
    """Two decks equal up to how their numbers are written."""
    la, lb = a.split(), b.split()
    if len(la) != len(lb):
        return False
    for x, y in zip(la, lb):
        if x == y:
            continue
        try:
            if abs(float(x) - float(y)) > tol:
                return False
        except ValueError:
            return False
    return True


def carry_external_geometry(original: Path, fixed: Path) -> Optional[Path]:
    """A fixed deck under a new name that reads its geometry from fort.34
    (EXTERNAL/DLVINPUT): the file the failed job staged as fort.34
    (external_geometry.fort34_source: what its own job script copies, else
    <stem>.ext) copied to <fixed stem>.ext, which the job script MACE writes
    for the fixed deck stages. Without it the recovered job has no geometry.
    Returns the .ext written, or None."""
    from mace.submission.external_geometry import deck_keyword, fort34_source
    original, fixed = Path(original), Path(fixed)
    if deck_keyword(fixed) is None:
        return None
    src = fort34_source(original)
    dst = fixed.with_suffix('.ext')
    if src is None:
        print(f"{fixed.name} reads its geometry from fort.34, and {original.name} has none to take along")
        return None
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
        print(f"EXTERNAL geometry: {src.name} copied to {dst.name}")
    return dst


def _resolve_job_script(calc: Dict) -> Optional[Path]:
    """The job script recorded for a calc, or the <input>.sh convention.

    Workflow-submitted calcs can carry job_script=None (key present, so a
    dict.get default doesn't apply) — Path(None) raised TypeError inside the
    memory handler and the recovery chain died before ever bumping resources
    (phase-3 QA, 3,4^2T7_CA OPT OOM). The submit generators always write the
    script as <input stem>.sh beside the input, so fall back to that.
    """
    path = calc.get('job_script')
    if not path:
        input_file = calc.get('input_file')
        if input_file:
            candidate = Path(input_file).with_suffix('.sh')
            if candidate.exists():
                return candidate
        return None
    p = Path(path)
    return p if p.exists() else None


RECOVERY_CONFIG_NAME = "recovery_config.yaml"
#: The configuration shipped with MACE (mace/config/recovery_config.yaml).
PACKAGED_RECOVERY_CONFIG = Path(__file__).resolve().parent.parent / "config" / RECOVERY_CONFIG_NAME


def resolve_recovery_config_path(explicit: Optional[str] = None) -> Optional[Path]:
    """The recovery configuration file to load, or None for the built-in
    defaults alone.

    In order: a path given explicitly (--config, or the config_path argument),
    recovery_config.yaml in the current directory (the job directory when the
    queue manager runs as a job's completion callback), then the one shipped
    in mace/config. An explicit path that does not exist is reported and the
    search goes on.
    """
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file():
            return path
        # The old default spelled out; saying it is missing would be noise.
        if str(explicit) != RECOVERY_CONFIG_NAME:
            print(f"Recovery config {explicit} not found - looking for "
                  f"{RECOVERY_CONFIG_NAME} here, then the one shipped with MACE")
    local = Path.cwd() / RECOVERY_CONFIG_NAME
    if local.is_file():
        return local
    if PACKAGED_RECOVERY_CONFIG.is_file():
        return PACKAGED_RECOVERY_CONFIG
    return None


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """base with override laid over it, mappings merged key by key (lists and
    scalars are replaced). Neither argument is modified."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


#: The handler name older recovery_config.yaml files gave an error type a
#: person has to deal with (the shipped file used it for disk-space errors).
MANUAL_HANDLER = "manual_escalation"


def merge_recovery_config(defaults: Dict, user: Dict, known_handlers: set,
                          source=None) -> Dict:
    """A recovery configuration file laid over the built-in defaults.

    Merged key by key, so a file that sets one value of one error type keeps
    every other default - a whole section is never replaced by a partial one.

    An error_recovery entry whose handler does not exist can never run as
    written. When MACE has a built-in recovery for that error type, the
    built-in handler is used with the entry's OTHER settings laid over it, so
    what the file says about the error type still applies - above all
    `max_retries: 0`, which keeps the recovery off. `manual_escalation` (what
    older copies of the shipped file named for errors a person has to handle)
    means the same as `max_retries: 0`. A file can therefore never switch ON a
    recovery it switched off; a handler name that is merely misspelt keeps the
    built-in recovery rather than losing it. An unknown handler for an error
    type MACE does not recover is reported and ignored, as is an entry that is
    not a mapping.
    """
    where = f" in {source}" if source else ""
    user = dict(user)
    entries = user.pop("error_recovery", None) or {}
    merged = _deep_merge(defaults, user)
    recovery = dict(defaults.get("error_recovery", {}))
    if not isinstance(entries, dict):
        print(f"Recovery config{where}: error_recovery is not a mapping - ignored")
        entries = {}
    for error_type, entry in entries.items():
        if not isinstance(entry, dict):
            print(f"Recovery config{where}: {error_type} is not a mapping - ignored")
            continue
        combined = _deep_merge(recovery.get(error_type, {}), entry)
        handler = combined.get("handler")
        if handler not in known_handlers:
            if error_type not in recovery:
                print(f"Recovery config{where}: {error_type} names handler {handler!r}, "
                      f"which does not exist - entry ignored")
                continue
            builtin = recovery[error_type]
            settings = {k: v for k, v in entry.items() if k != "handler"}
            if handler == MANUAL_HANDLER:
                settings["max_retries"] = 0
            combined = _deep_merge(builtin, settings)
            try:
                off = int(combined.get("max_retries", 1)) <= 0
            except (TypeError, ValueError):
                off = False
            if off:
                what = "automatic recovery stays off (max_retries 0)"
            else:
                what = (f"using {builtin.get('handler')} with the entry's other settings "
                        f"(max_retries {combined.get('max_retries')})")
            print(f"Recovery config{where}: {error_type} names handler {handler!r}, "
                  f"which does not exist - {what}")
        recovery[error_type] = combined
    merged["error_recovery"] = recovery
    return merged


class ErrorRecoveryEngine:
    """
    Automated error recovery system for CRYSTAL calculations.

    Handles common calculation failures using configurable recovery strategies
    and integrates with existing error detection and fixing scripts.
    """
    
    def __init__(self, db_path: str = "materials.db", config_path: Optional[str] = None, existing: bool = False):
        # Check for active workflow context
        ctx = get_current_context()
        if ctx:
            # Use contextual database which automatically uses workflow-specific paths
            self.db = ContextualMaterialDatabase(db_path=db_path if db_path != "materials.db" else None)
            print(f"Using workflow context: {ctx.workflow_id}")
        elif existing:
            # `mace recover --action stats`: the database must exist (FileNotFoundError, nothing created)
            self.db = MaterialDatabase.open_existing(db_path)
        else:
            # Initialize traditional database connection
            self.db = MaterialDatabase(db_path)
            
        self.explicit_config_path = Path(config_path) if config_path else None
        self.config_path = resolve_recovery_config_path(config_path)
        # another code's caps and values (``codes:`` of the user's file; never part of self.config)
        self.code_overrides = {}
        self.config = self.load_recovery_config()
        self.error_detector = CrystalErrorDetector(db_path=db_path)
        self.lock = threading.RLock()
        
        # Track recovery attempts to prevent infinite loops
        self.recovery_attempts = {}
        # What the last detect_and_recover_errors() left to submit: one dict
        # per calculation ({calc_id, work_dir, fixed_input_file,
        # fixed_job_script, already_prepared}); see next_commands().
        self.prepared: List[Dict] = []

        # How SLURM client commands are run (tests substitute a fake).
        self.slurm_runner = slurm_limits.run_slurm
        
    def load_recovery_config(self) -> Dict:
        """Load recovery configuration from YAML file."""
        default_config = {
            "error_recovery": {
                "shrink_error": {
                    "handler": "fixk_handler",
                    "max_retries": 3,
                    "resubmit_delay": 300,  # seconds; read, not applied yet (1.1.6)
                    "escalate_on_failure": True
                },
                "memory_error": {
                    "handler": "memory_handler", 
                    "memory_factor": 1.5,
                    "max_memory": "200GB",
                    "max_retries": 2,
                    "resubmit_delay": 600
                },
                "convergence_error": {
                    "handler": "convergence_handler",
                    "max_cycles_increase": 1000,
                    "fmixing_adjustment": 10,
                    "max_retries": 2,
                    "resubmit_delay": 300
                },
                "timeout_error": {
                    "handler": "timeout_handler",
                    "walltime_factor": 2.0,
                    # 7-day HPCC limit (matches mace/config/recovery_config.yaml);
                    # the old "48:00:00" both contradicted the YAML and would cap a
                    # multi-day OPT below its original walltime.
                    "max_walltime": "7-00:00:00",
                    # As in recovery_config.yaml: the queue manager now enforces
                    # this cap, and these defaults are what it runs with when no
                    # recovery_config.yaml is in the job directory.
                    "max_retries": 2,
                    "resubmit_delay": 900,
                    # OPT killed mid-optimization: OPTGEOM RESTART, or a fresh
                    # OPT from the best point (see timeout_handler).
                    "enable_restart": True
                },
                "opt_trust_radius_error": {
                    "handler": "opt_fresh_start_handler",
                    "max_retries": 2,
                    "resubmit_delay": 300
                },
                # OPTGEOM MAXCYCLE reached (OPT END - FAILED): a fresh
                # optimization from the best point reached.
                "opt_unconverged_error": {
                    "handler": "opt_fresh_start_handler",
                    "max_retries": 2,
                    "resubmit_delay": 300
                },
                # FINALRUN re-start loop: as above, with TOLINTEG one
                # preset level up.
                "finalrun_loop": {
                    "handler": "finalrun_loop_handler",
                    "max_retries": 2,
                    "resubmit_delay": 300
                },
                "disk_space_error": {
                    "handler": "cleanup_handler",
                    "cleanup_scratch": True,
                    "max_retries": 1,
                    "resubmit_delay": 1800
                }
            },
            "global_settings": {
                "max_concurrent_recoveries": 10,
                "recovery_log_retention_days": 30,
                "enable_auto_escalation": True,
                "notification_enabled": False
            }
        }
        
        if self.config_path is None:
            return default_config
        try:
            with open(self.config_path, 'r') as f:
                user_config = yaml.safe_load(f) or {}
            if not isinstance(user_config, dict):
                raise ValueError("expected a mapping at the top level")
        except Exception as e:
            print(f"Error loading recovery config {self.config_path}: {e}")
            print("Using default configuration")
            return default_config
        if "codes" in user_config:
            from mace.recovery import code_recovery
            user_config = dict(user_config)
            self.code_overrides = code_recovery.read_overrides(user_config.pop("codes"), self.config_path)
        return merge_recovery_config(default_config, user_config,
                                     known_handlers=self.known_handlers(),
                                     source=self.config_path)

    @classmethod
    def known_handlers(cls) -> set:
        """Names a recovery configuration may give as `handler`: CRYSTAL's
        handler names (mace.codes.crystal.recovery.handlers, which imports
        no recovery engine and no code backend)."""
        from mace.codes.crystal.recovery import handlers
        return set(handlers.HANDLER_NAMES)

    def save_default_config(self):
        """Save the effective configuration to a file for user customization:
        the path given explicitly, else recovery_config.yaml here."""
        target = self.explicit_config_path or Path(RECOVERY_CONFIG_NAME)
        with open(target, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False, indent=2)
        print(f"Saved the recovery configuration to {target}")
        
    def detect_and_recover_errors(self, max_recoveries: int = None, skip=None) -> int:
        """
        Main entry point - detect failed calculations and attempt recovery.
        
        Args:
            max_recoveries: Maximum number of recoveries to attempt in this run
            skip: the ``run_mode`` values left out (``get_recoverable_calculations``)
            
        Returns:
            Number of recovery attempts made
        """
        if max_recoveries is None:
            max_recoveries = self.config["global_settings"].get("max_concurrent_recoveries", 10)

        # Get failed calculations that haven't exceeded retry limits
        failed_calcs = self.get_recoverable_calculations(skip)
        self.prepared = []

        recovery_count = 0
        for calc in failed_calcs[:max_recoveries]:
            waiting = self.unsubmitted_recovery(calc['calc_id'])
            if waiting is not None:
                # Prepared by an earlier run and never submitted: the same
                # files again, not another copy of them.
                print(f"Recovery of {calc['calc_id']} was already prepared ({waiting['calc_id']}) "
                      "and has not been submitted")
                self.prepared.append(self._prepared_entry(calc, waiting, already=True))
                continue
            result = self.attempt_recovery(calc)
            if result:
                recovery_count += 1
                self.prepared.append({
                    'calc_id': calc['calc_id'],
                    'work_dir': calc.get('work_dir'),
                    'fixed_input_file': result['fixed_input_file'],
                    'fixed_job_script': result['fixed_job_script'],
                    'already_prepared': False,
                })

        return recovery_count

    @staticmethod
    def _was_submitted(row: Dict) -> bool:
        """A recovery row that reached SLURM (it has a job id, or moved on
        from 'pending'). `mace recover` itself never submits its rows."""
        return bool(row.get('slurm_job_id')) or (row.get('status') or 'pending') != 'pending'

    def _recovery_rows(self, calc_id: str) -> List[Dict]:
        """The recovery rows created for this calculation (any state)."""
        calc = self.db.get_calculation(calc_id)
        if not calc:
            return []
        rows = []
        for row in self.db.get_calculations_by_status(material_id=calc['material_id']):
            try:
                settings = json.loads(row.get('settings_json') or '{}')
            except (json.JSONDecodeError, TypeError):
                continue
            if settings.get('parent_calc_id') == calc_id and settings.get('is_recovery_attempt'):
                rows.append(dict(row, _settings=settings))
        return rows

    def unsubmitted_recovery(self, calc_id: str) -> Optional[Dict]:
        """The newest recovery row of this calculation that was prepared but
        never submitted, or None."""
        waiting = [r for r in self._recovery_rows(calc_id) if not self._was_submitted(r)]
        return waiting[-1] if waiting else None

    @staticmethod
    def _prepared_entry(calc: Dict, row: Dict, already: bool) -> Dict:
        script = (row.get('_settings') or {}).get('recovery_job_script')
        return {
            'calc_id': calc['calc_id'],
            'work_dir': row.get('work_dir') or calc.get('work_dir'),
            'fixed_input_file': Path(row['input_file']) if row.get('input_file') else None,
            'fixed_job_script': Path(script) if script else None,
            'already_prepared': already,
        }

    @staticmethod
    def next_command(entry: Dict) -> Optional[str]:
        """The command that submits one prepared recovery: its bumped job
        script with sbatch, else its fixed deck with mace submit (which
        keeps a job script already beside the deck)."""
        import shlex
        deck = entry.get('fixed_input_file')
        script = entry.get('fixed_job_script')
        where = entry.get('work_dir') or (str(Path(deck).parent) if deck else None)
        if script and not (deck and Path(script) == Path(deck).with_suffix('.sh')):
            # the site's scheduler: sbatch on SLURM as before, qsub on PBS, mace recover on the local queue
            from mace.recovery.resubmit import queue_command
            return queue_command(where or str(Path(script).parent), Path(script).name, dry_run=False)
        elif deck:
            cmd = f"mace submit {shlex.quote(Path(deck).name)}"
        else:
            return None
        return f"cd {shlex.quote(str(where))} && {cmd}" if where else cmd
        
    def get_recoverable_calculations(self, skip=None) -> List[Dict]:
        """Get calculations that failed but can still be recovered. ``skip``: the ``run_mode`` values left
        out, by default the sweep's (``resubmit.NOT_SUBMITTED``: a folder build's record and a `mace run`); the
        hand-run ``mace recover --prepare-only`` passes ``resubmit.COMMAND_SKIPS`` (a folder build's record)."""
        from mace.recovery.resubmit import NOT_SUBMITTED, _settings
        skip = NOT_SUBMITTED if skip is None else skip
        failed_calcs = self.db.get_calculations_by_status('failed')
        recoverable = []
        
        for calc in failed_calcs:
            calc_id = calc['calc_id']
            if _settings(calc).get('run_mode') in skip:
                continue        # a folder build's record (and, for the sweep, a `mace run`): not MACE's job
            if code_of(calc) != DEFAULT_CODE:
                # another code's row: its own table and caps (mace.recovery.code_recovery)
                from mace.recovery import code_recovery
                handler, _cap, _options, _spent, stop = code_recovery.decide(self, calc)
                if stop is None:
                    recoverable.append(calc)
                elif handler is not None:
                    # the class has a recovery whose limit is reached: say so (a class without one is left out)
                    print(f"  {calc_id}: no automatic recovery: {stop}")
                continue
            error_type = canonical_error_type(calc.get('error_type', 'unknown'))

            # Check if this error type is recoverable
            if error_type not in self.config["error_recovery"]:
                continue
                
            # Check retry limits
            retry_count = self.get_retry_count(calc_id)
            max_retries = self.config["error_recovery"][error_type].get("max_retries", 3)
            
            if retry_count < max_retries:
                recoverable.append(calc)
                
        return recoverable
        
    def get_retry_count(self, calc_id: str) -> int:
        """Recovery attempts spent on a calculation: its recovery rows that
        were submitted. A row `mace recover` prepared but nobody submitted
        is no attempt (it used to count, so preparing the fix twice could use
        up max_retries without a single run)."""
        # The markers live inside settings_json — they are not columns, so
        # reading them off the row directly always returned 0 and the
        # per-error max_retries cap was never enforced.
        return sum(1 for row in self._recovery_rows(calc_id) if self._was_submitted(row))
        
    def attempt_recovery(self, calc: Dict, create_record: bool = True) -> Optional[Dict]:
        """
        Attempt to recover a failed calculation.

        Args:
            calc: Failed calculation record
            create_record: When True (standalone / `mace recover` CLI use) a
                recovery calculation row is created here. The queue manager
                passes False because it creates the single submission row
                itself when it resubmits — avoiding an orphaned pending row.

        Returns:
            On success, a dict of the artifacts the resubmitter needs:
              {'fixed_input_file': Path,
               'fixed_job_script': Optional[Path],   # bumped --mem/--time script
               'recovery_calc_id': Optional[str]}
            None if recovery was skipped or failed. (Truthy on success / falsy
            otherwise, so existing ``if attempt_recovery(...)`` callers still work.)
        """
        if code_of(calc) != DEFAULT_CODE:
            # another code's row: its code's recovery table, never this file's handlers
            from mace.recovery import code_recovery
            return code_recovery.prepare(self, calc, create_record=create_record)
        calc_id = calc['calc_id']
        error_type = canonical_error_type(calc.get('error_type', 'unknown'))
        self.last_stop = None

        log(f"Attempting recovery for calculation {calc_id} (error: {error_type})")

        # Get recovery configuration for this error type
        error_config = self.config["error_recovery"].get(error_type, {})
        handler_name = error_config.get("handler")

        if not handler_name:
            print(f"No handler configured for error type: {error_type}")
            return None

        import mace.codes
        try:
            # Get the handler: the code's recovery_handlers() (CRYSTAL's map
            # names this engine's own methods), looked up on every call; a code
            # that cannot be loaded skips this calculation, not the whole run
            try:
                handler_method = mace.codes.get(getattr(self, "code", "crystal")).recovery_handlers().get(handler_name)
            except (mace.codes.CodeUnavailable, mace.codes.UnknownCode) as e:
                print(f"Recovery skipped for {calc_id}: {e}")
                return None
            if not handler_method:
                print(f"Handler method not found: {handler_name}")
                return None

            # Apply recovery fix. Handlers return either the fixed input Path
            # (back-compat) or a (fixed_input, fixed_job_script) tuple where the
            # job script carries bumped resources — normalize both shapes.
            # Its lines are printed as before and its last one is kept: why a
            # fix that produced nothing stopped (last_stop, `mace recover`'s why)
            said = io.StringIO()
            try:
                with contextlib.redirect_stdout(said):
                    result = handler_method(self, calc, error_config)
            finally:
                sys.stdout.write(said.getvalue())
            if isinstance(result, tuple):
                fixed_input_file, fixed_job_script = result
            else:
                fixed_input_file, fixed_job_script = result, None

            if not fixed_input_file:
                last = [line.strip() for line in said.getvalue().splitlines() if line.strip()]
                self.last_stop = "the fix produced nothing" + (f": {last[-1]}" if last else "")
                print(f"Recovery handler failed to generate fixed input for {calc_id}")
                return None

            recovery_calc_id = None
            if create_record:
                # Create new calculation with recovery attempt
                recovery_calc_id = self.create_recovery_calculation(
                    calc, fixed_input_file, error_config,
                    fixed_job_script=fixed_job_script,
                )
            return {
                'fixed_input_file': Path(fixed_input_file),
                'fixed_job_script': Path(fixed_job_script) if fixed_job_script else None,
                'recovery_calc_id': recovery_calc_id,
            }

        except Exception as e:
            print(f"Error during recovery attempt for {calc_id}: {e}")
            return None
            
    def fixk_handler(self, calc: Dict, config: Dict) -> Optional[Path]:
        """
        Handler for SHRINK parameter errors using existing fixk.py script.
        
        Args:
            calc: Failed calculation record
            config: Recovery configuration for this error type
            
        Returns:
            Path to fixed input file, or None if fix failed
        """
        log(f"Applying fixk.py fix for SHRINK error in {calc['calc_id']}")
        
        # Get original input file
        original_input = Path(calc['input_file'])
        if not original_input.exists():
            print(f"Original input file not found: {original_input}")
            return None
            
        # Create temporary directory for fix
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_dir = Path(temp_dir)
            
            # Copy input file to temp directory
            temp_input = temp_dir / original_input.name
            shutil.copy2(original_input, temp_input)
            
            # Run fixk.py in temp directory
            # fixk.py lives in code/Check_Scripts at the repo root, not
            # under the mace package
            fixk_script = Path(__file__).parent.parent.parent / "code" / "Check_Scripts" / "fixk.py"
            
            try:
                # Change to temp directory and run fixk.py
                result = subprocess.run(
                    [sys.executable, str(fixk_script)],
                    cwd=temp_dir,
                    capture_output=True,
                    text=True,
                    timeout=300
                )
                
                if result.returncode == 0:
                    # Create fixed input file with recovery suffix
                    recovery_suffix = f"_recovery_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    fixed_name = original_input.stem + recovery_suffix + original_input.suffix
                    fixed_path = original_input.parent / fixed_name
                    
                    # Copy fixed file back
                    shutil.copy2(temp_input, fixed_path)
                    carry_external_geometry(original_input, fixed_path)

                    print(f"SHRINK fix applied successfully: {fixed_path}")
                    # (fixed input, no job-script change)
                    return (fixed_path, None)
                else:
                    print(f"fixk.py failed: {result.stderr}")
                    return None
                    
            except subprocess.TimeoutExpired:
                print("fixk.py timed out")
                return None
            except Exception as e:
                print(f"Error running fixk.py: {e}")
                return None
                
    def memory_handler(self, calc: Dict, config: Dict) -> Optional[Path]:
        """
        Handler for memory-related errors - increases memory allocation.
        
        Args:
            calc: Failed calculation record
            config: Recovery configuration for this error type
            
        Returns:
            Path to fixed input file, or None if fix failed
        """
        log(f"Applying memory fix for {calc['calc_id']}")

        # Parse original job script to get current memory
        job_script = _resolve_job_script(calc)
        if job_script is None:
            print(f"Job script not found for {calc['calc_id']}")
            return None
            
        try:
            with open(job_script, 'r') as f:
                script_content = f.read()
                
            # Find current memory allocation. Capture the directive itself so we
            # can preserve whether it is per-cpu (--mem-per-cpu) or total (--mem):
            # the standard CRYSTAL template uses --mem-per-cpu=5G, and rewriting
            # that to a total --mem would silently collapse a 5G x ntasks
            # allocation (e.g. 160GB) into a few GB total -- the opposite of the
            # bump this handler exists to perform.
            memory_match = re.search(r'#SBATCH\s+(--mem(?:-per-cpu)?)[=\s]+(\d+)([GMK]?)B?', script_content)

            if memory_match:
                mem_directive = memory_match.group(1)  # '--mem' or '--mem-per-cpu'
                current_memory = int(memory_match.group(2))
                unit = memory_match.group(3) or 'G'
                
                # Convert to GB for calculations
                if unit == 'M':
                    current_memory_gb = current_memory / 1024
                elif unit == 'K':
                    current_memory_gb = current_memory / (1024 * 1024)
                else:  # G or no unit
                    current_memory_gb = current_memory
                    
                # Apply memory factor
                memory_factor = config.get('memory_factor', 1.5)
                new_memory_gb = int(current_memory_gb * memory_factor)
                
                # Check against maximum
                max_memory_str = config.get('max_memory', '200GB')
                max_memory_gb = int(re.search(r'(\d+)', max_memory_str).group(1))
                
                if new_memory_gb > max_memory_gb:
                    new_memory_gb = max_memory_gb
                    
                # Update job script, preserving the original directive form so a
                # per-cpu allocation stays per-cpu (and a total stays total).
                new_memory_line = f"#SBATCH {mem_directive}={new_memory_gb}GB"
                updated_script = re.sub(
                    r'#SBATCH\s+--mem(?:-per-cpu)?[=\s]+\d+[GMK]?B?',
                    new_memory_line,
                    script_content
                )
                
                # Create new job script
                recovery_suffix = f"_recovery_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                new_script_name = job_script.stem + recovery_suffix + job_script.suffix
                new_script_path = job_script.parent / new_script_name
                
                with open(new_script_path, 'w') as f:
                    f.write(updated_script)
                    
                print(f"Memory increased from {current_memory_gb}GB to {new_memory_gb}GB")

                # Input is unchanged; the fix lives in the bumped job script.
                # Return both so the resubmitter submits the bumped script
                # instead of regenerating a default one from the template.
                return (Path(calc['input_file']), new_script_path)
                
            else:
                print("Could not find memory allocation in job script")
                return None
                
        except Exception as e:
            print(f"Error applying memory fix: {e}")
            return None
            
    def convergence_handler(self, calc: Dict, config: Dict) -> Optional[Path]:
        """
        Handler for SCF convergence errors - adjusts convergence parameters.
        
        Args:
            calc: Failed calculation record
            config: Recovery configuration for this error type
            
        Returns:
            Path to fixed input file, or None if fix failed
        """
        log(f"Applying convergence fix for {calc['calc_id']}")
        
        original_input = Path(calc['input_file'])
        if not original_input.exists():
            print(f"Original input file not found: {original_input}")
            return None
            
        try:
            with open(original_input, 'r') as f:
                lines = f.readlines()
                
            # Find and update SCF parameters. CRYSTAL d12 format puts the
            # value on the line AFTER the keyword (MAXCYCLE\n800), which the
            # old same-line parsing never matched, so this handler always
            # reported "no convergence parameters found".
            updated_lines = []
            found_maxcycle = False
            found_fmixing = False

            # An SCF-convergence failure must bump only the SCF MAXCYCLE, not the
            # geometry-step MAXCYCLE inside OPTGEOM. Track the OPTGEOM block so we
            # leave its MAXCYCLE untouched (a d12 can carry both — verified on real
            # OPT inputs: OPTGEOM MAXCYCLE near the top, SCF MAXCYCLE after ENDDFT).
            in_optgeom = False

            i = 0
            while i < len(lines):
                line = lines[i]
                keyword = line.strip().upper()

                # Maintain OPTGEOM block state before acting on MAXCYCLE.
                if keyword == 'OPTGEOM':
                    in_optgeom = True
                elif keyword in ('ENDOPT', 'ENDOPTGEOM') or (in_optgeom and keyword == 'END'):
                    in_optgeom = False

                if keyword == 'MAXCYCLE' and not in_optgeom and i + 1 < len(lines):
                    try:
                        current_cycles = int(lines[i + 1].strip())
                        new_cycles = current_cycles + config.get('max_cycles_increase', 1000)
                        updated_lines.append(line)
                        updated_lines.append(f"{new_cycles}\n")
                        found_maxcycle = True
                        print(f"Increased MAXCYCLE from {current_cycles} to {new_cycles}")
                        i += 2
                        continue
                    except ValueError:
                        pass

                elif keyword == 'FMIXING' and i + 1 < len(lines):
                    try:
                        current_fmix = int(lines[i + 1].strip())
                        new_fmix = max(10, current_fmix - config.get('fmixing_adjustment', 10))
                        updated_lines.append(line)
                        updated_lines.append(f"{new_fmix}\n")
                        found_fmixing = True
                        print(f"Adjusted FMIXING from {current_fmix} to {new_fmix}")
                        i += 2
                        continue
                    except ValueError:
                        pass

                # Same-line form (MAXCYCLE 800) kept as fallback
                if 'MAXCYCLE' in keyword and not in_optgeom and len(line.split()) > 1:
                    parts = line.split()
                    for j, part in enumerate(parts):
                        if part.upper() == 'MAXCYCLE' and j + 1 < len(parts):
                            try:
                                current_cycles = int(parts[j + 1])
                                parts[j + 1] = str(current_cycles + config.get('max_cycles_increase', 1000))
                                found_maxcycle = True
                            except ValueError:
                                pass
                    updated_lines.append(' '.join(parts) + '\n')
                elif 'FMIXING' in keyword and len(line.split()) > 1:
                    parts = line.split()
                    for j, part in enumerate(parts):
                        if part.upper() == 'FMIXING' and j + 1 < len(parts):
                            try:
                                current_fmix = int(parts[j + 1])
                                parts[j + 1] = str(max(10, current_fmix - config.get('fmixing_adjustment', 10)))
                                found_fmixing = True
                            except ValueError:
                                pass
                    updated_lines.append(' '.join(parts) + '\n')
                else:
                    updated_lines.append(line)
                i += 1
                    
            # Create recovery input file
            recovery_suffix = f"_recovery_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            fixed_name = original_input.stem + recovery_suffix + original_input.suffix
            fixed_path = original_input.parent / fixed_name
            
            with open(fixed_path, 'w') as f:
                f.writelines(updated_lines)
                
            if found_maxcycle or found_fmixing:
                carry_external_geometry(original_input, fixed_path)
                print(f"Convergence parameters updated: {fixed_path}")
                # (fixed input, no job-script change)
                return (fixed_path, None)
            else:
                print("No convergence parameters found to modify")
                return None
                
        except Exception as e:
            print(f"Error applying convergence fix: {e}")
            return None
            
    @staticmethod
    def _parse_walltime_seconds(value) -> Optional[int]:
        """Parse a SLURM walltime to seconds. Handles the forms this repo emits
        and the common SLURM variants: 'D-HH:MM:SS', 'HH:MM:SS', plus 'D-HH[:MM]',
        'MM:SS', and bare minutes. Returns None if unparseable."""
        if not value:
            return None
        value = str(value).strip()
        days = 0
        days_present = False
        if '-' in value:
            d, _, value = value.partition('-')
            try:
                days = int(d)
            except ValueError:
                return None
            days_present = True
        try:
            nums = [int(p) for p in value.split(':')]
        except ValueError:
            return None
        if days_present:                       # D-HH[:MM[:SS]]
            h = nums[0] if len(nums) > 0 else 0
            m = nums[1] if len(nums) > 1 else 0
            s = nums[2] if len(nums) > 2 else 0
        elif len(nums) == 1:                   # bare minutes
            h, m, s = 0, nums[0], 0
        elif len(nums) == 2:                   # MM:SS
            h, m, s = 0, nums[0], nums[1]
        else:                                  # HH:MM:SS
            h, m, s = nums[0], nums[1], nums[2]
        return ((days * 24 + h) * 60 + m) * 60 + s

    @staticmethod
    def _format_walltime(total_seconds: int) -> str:
        """Format seconds as SLURM's 'D-HH:MM:SS'."""
        days, rem = divmod(int(total_seconds), 86400)
        hours, rem = divmod(rem, 3600)
        minutes, seconds = divmod(rem, 60)
        return f"{days}-{hours:02d}:{minutes:02d}:{seconds:02d}"

    def timeout_handler(self, calc: Dict, config: Dict) -> Optional[Path]:
        """Handler for timeout errors - increases walltime."""
        log(f"Applying timeout fix for {calc['calc_id']}")
        
        # Similar to memory_handler but adjusts walltime
        job_script = _resolve_job_script(calc)
        if job_script is None:
            print(f"Job script not found for {calc['calc_id']}")
            return None
            
        try:
            with open(job_script, 'r') as f:
                script_content = f.read()
                
            # Find current walltime. SLURM accepts both -t and --time, and the
            # value may carry a days field (D-HH:MM:SS) -- the form this repo's own
            # templates emit ('#SBATCH -t 7-00:00:00'). Match either directive and
            # the optional days, and preserve whichever was used (mirrors the
            # --mem/--mem-per-cpu form preservation in memory_handler).
            time_match = re.search(
                r'#SBATCH\s+(--time|-t)[=\s]+((?:\d+-)?\d+(?::\d+){0,2})', script_content)

            if time_match:
                directive = time_match.group(1)
                total_seconds = self._parse_walltime_seconds(time_match.group(2))
                if not total_seconds:
                    print("Could not parse walltime in job script")
                    return None

                # Apply time factor, then cap at what the job's OWN queue
                # allows, asked of SLURM live (7 days on the general
                # partitions and a buy-in partition, 14 on its long-job one). The
                # configured max_walltime only applies when SLURM can't be
                # asked. Never below the original walltime -- it already ran
                # with it -- and never onto another partition or account.
                time_factor = config.get('walltime_factor', 2.0)
                target_seconds = int(total_seconds * time_factor)
                max_total = self._parse_walltime_seconds(config.get('max_walltime', '7-00:00:00'))
                new_total_seconds, why = slurm_limits.capped_walltime(
                    job_script, script_content, total_seconds, target_seconds,
                    max_total, runner=self.slurm_runner)
                new_total_seconds = max(new_total_seconds, total_seconds)
                print(f"Walltime limit: {why}")

                new_walltime = self._format_walltime(new_total_seconds)

                # An OPT killed mid-optimization continues from its last
                # completed step (OPTGEOM RESTART) or, when that can't work,
                # starts a fresh optimization from the best geometry it
                # reached. (recovery_config.yaml's enable_restart: false turns
                # both off.)
                mode = None
                if config.get('enable_restart', True):
                    mode = self._prepare_opt_restart(calc, script_content)

                # At the queue's limit the same walltime is all there is, so
                # a rerun helps only if it does not repeat the work: RESTART
                # continues the optimization, the fallback starts it from the
                # best point. An SP/FREQ, an OPT killed in its first SCF, or
                # one that has to start over would just time out again.
                if new_total_seconds <= total_seconds and mode not in ('restart', 'fallback'):
                    what = {None: 'the calculation cannot continue from where it was killed',
                            'cold': 'the optimization would have to start over'}.get(mode, mode)
                    print(f"Not resubmitting {calc['calc_id']}: already at the queue walltime "
                          f"limit {new_walltime} and {what} - it would time out again. "
                          f"Needs a manual decision (a faster setup or a longer queue).")
                    return None

                # Update job script, preserving the original directive form.
                if directive == '-t':
                    new_time_line = f"#SBATCH -t {new_walltime}"
                else:
                    new_time_line = f"#SBATCH --time={new_walltime}"
                updated_script = re.sub(
                    r'#SBATCH\s+(?:--time|-t)[=\s]+(?:\d+-)?\d+(?::\d+){0,2}',
                    new_time_line,
                    script_content
                )

                # A job script generated before the RESTART staging existed
                # (a workflow copies the generator into workflow_scripts/ when
                # it is planned) gets it in this copy, so the compute node still checks for
                # OPTINFO.DAT and keeps the killed run's fort.20.
                if mode == 'restart':
                    updated_script, what = opt_restart.refresh_restart_staging(updated_script)
                    print(f"Job script RESTART staging: {what}")
                
                # Create new job script
                recovery_suffix = f"_recovery_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                new_script_name = job_script.stem + recovery_suffix + job_script.suffix
                new_script_path = job_script.parent / new_script_name
                
                with open(new_script_path, 'w') as f:
                    f.write(updated_script)
                    
                if new_total_seconds > total_seconds:
                    print(f"Walltime increased from {self._format_walltime(total_seconds)} to {new_walltime}")
                else:
                    print(f"Walltime stays at {new_walltime}; resubmitting because the "
                          f"optimization continues ({mode})")

                # The bumped job script carries the walltime; the input is the
                # same file (possibly with RESTART added, or a new geometry, in
                # place - the job script reads $JOB.d12, and the same $JOB
                # means the same scratch directory, which holds OPTINFO.DAT).
                return (Path(calc['input_file']), new_script_path)
                
            else:
                print("Could not find walltime in job script")
                return None
                
        except Exception as e:
            print(f"Error applying timeout fix: {e}")
            return None
            
    @staticmethod
    def _output_path(calc: Dict, input_file: Path) -> Path:
        work_dir = Path(calc.get('work_dir') or input_file.parent)
        return Path(calc['output_file']) if calc.get('output_file') \
            else work_dir / f"{input_file.stem}.out"

    def _prepare_opt_restart(self, calc: Dict, job_script_text: str) -> Optional[str]:
        """Let a timed-out OPT continue instead of starting over.

        RESTART needs the killed run's OPTINFO.DAT, which exists only once an
        optimization cycle has completed. So it is added when the output shows
        a completed cycle (or the run was already a restart) and the job's
        scratch directory does not show OPTINFO.DAT missing. When the scratch
        directory can't be seen from here ($SCRATCH empty on this node), the
        output decides: the job script re-checks for OPTINFO.DAT on the compute
        node and drops RESTART from its scratch copy if it is not there.

        When the scratch directory is visibly without OPTINFO.DAT, the
        optimization starts afresh - from the best geometry the killed runs
        reached when that can be carried into the deck (see
        _fresh_opt_from_best), otherwise from the deck's geometry.

        The killed run's .out is kept as <JOB>.out.timeout<N> either way.
        Returns 'restart', 'fallback', 'cold' or None (not an OPT deck /
        nothing to do).
        """
        try:
            input_file = Path(calc.get('input_file') or '')
            if not input_file.is_file():
                return None
            d12_text = input_file.read_text(errors='ignore')
            if not opt_restart.has_optgeom(d12_text):
                return None  # not a geometry optimization

            out_path = self._output_path(calc, input_file)
            out_text = out_path.read_text(errors='ignore') if out_path.is_file() else ''
            kept = opt_restart.keep_timed_out_output(out_path)
            if kept:
                print(f"Kept the timed-out output as {kept.name}")

            progressed = opt_restart.optimization_has_progress(out_text)
            job_name = opt_restart.job_name(job_script_text) or input_file.stem
            scratch = opt_restart.job_scratch_dir(
                job_script_text, job_name,
                submit_dir=Path(calc.get('work_dir') or input_file.parent))
            state = opt_restart.optinfo_state(scratch)
            if progressed and state != 'absent':
                new_text, changed = opt_restart.add_optgeom_restart(d12_text)
                if changed:
                    input_file.write_text(new_text)
                    print(f"Added RESTART to OPTGEOM in {input_file.name}: the optimization "
                          f"continues from its last completed step (OPTINFO.DAT {state})")
                else:
                    print(f"{input_file.name} already restarts the optimization (RESTART kept)")
                return 'restart'
            if not progressed:
                print("Timed out before the first optimization step completed (no OPTINFO.DAT "
                      "yet): resubmitting from the start")
                return 'cold'
            print(f"No OPTINFO.DAT in {scratch}: RESTART is not possible")
            if self._fresh_opt_from_best(input_file, d12_text, out_path) == 'fresh':
                return 'fallback'
            print("Resubmitting the optimization from the start")
            return 'cold'
        except Exception as e:
            print(f"Could not prepare an optimization restart: {e}")
            return None

    def _fresh_opt_from_best(self, input_file: Path, d12_text: str, out_path: Path) -> Optional[str]:
        """Rewrite the deck as a fresh optimization from the best point reached.

        The candidates are the optimization points with an energy in this
        job's runs that started from the deck as it is now: the last .out and
        the earlier ones kept as <JOB>.out.timeout<N> / <JOB>.out.optabort<N>
        whose input geometry is the deck's (RESTART reruns included). The
        lowest energy wins (point 1 of a run is the deck geometry itself).
        Runs from an older geometry - before an earlier fallback - are left
        out: CRYSTAL fixes the integral screening at the optimization's
        reference geometry, so their energies are on another scale (measured
        on HPCC: the same PbTiO3 cell, a = 3.92491474, is -1268.3449049 Ha in
        the run that started from a = 3.94649838 and -1268.3450671 Ha in the
        run that started from it). Only the cell
        parameters and atom coordinates change, RESTART is removed, nothing
        else is touched, and the deck as it was is kept first as
        <JOB>.d12.orig (then .orig2, ...; never overwritten).

        Returns 'fresh' when the deck now starts a fresh optimization that
        differs from the one that ran, 'unchanged' when there is nothing to
        change, None when the geometry could not be carried over safely.
        """
        try:
            opt_geometry.parse_deck_geometry(d12_text.splitlines())
        except opt_geometry.GeometryTransferError as e:
            print(f"Best geometry not carried over: {e}")
            return None
        candidates = [p for p in [out_path, *opt_restart.kept_outputs(out_path)] if p.is_file()]
        title = d12_text.splitlines()[0].strip()[:60] if d12_text.strip() else ''
        header = None
        points = []
        for p in candidates:
            text = p.read_text(errors='ignore')
            # Only runs of this deck (CRYSTAL echoes the deck's title line).
            if title and title not in text[:20000]:
                continue
            # Did this run start from the deck as it is now? Its header
            # geometry then fixes how output and deck frames correspond, its
            # point 1 is the deck's own geometry, and its energies are
            # comparable with the other runs of this deck.
            h = opt_geometry.header_geometry(text)
            same_deck = False
            if h is not None:
                try:
                    same_deck = _same_numbers(opt_geometry.rewrite_geometry(d12_text, h, h),
                                              d12_text)
                except opt_geometry.GeometryTransferError:
                    same_deck = False
            if not same_deck:
                continue
            if header is None:
                header = h
            points.extend(opt_geometry.optimization_points(text, source=p.name))
        best = opt_geometry.best_point(points)
        if best is None:
            print("No completed optimization point in the runs of this deck (none shows "
                  "the deck's geometry as its input, or none got past its first point)")
            return None

        new_text = d12_text
        if best.geometry is not None:
            try:
                new_text = opt_geometry.rewrite_geometry(d12_text, header, best.geometry)
            except opt_geometry.GeometryTransferError as e:
                print(f"Best geometry not carried over: {e}")
                return None
        new_text, _ = opt_restart.remove_optgeom_restart(new_text)
        if _same_numbers(new_text, d12_text):
            print(f"Nothing to change in {input_file.name}: its own geometry is the best "
                  f"point reached and it does not RESTART")
            return 'unchanged'

        geometry_changed = not _same_numbers(opt_restart.remove_optgeom_restart(d12_text)[0],
                                             new_text)
        if geometry_changed:
            backup = opt_restart.backup_deck(input_file)
            print(f"Kept the deck as it was in {backup.name}")
        input_file.write_text(new_text)
        where = (f"point {best.number} of {best.source}, E = {best.energy:.10f} Ha"
                 if best.geometry is not None else "its own geometry (the best point reached)")
        print(f"{input_file.name}: fresh optimization (no RESTART) from {where}")
        return 'fresh'

    def opt_fresh_start_handler(self, calc: Dict, config: Dict):
        """Handler for an optimization whose step size collapsed.

        Measured on HPCC: a RESTART rerun re-evaluates the lowest-energy
        point, sees (almost) no energy change, drops the trust radius to zero
        and aborts ("PXK TOO SMALL" in fort.87). Keeping RESTART would repeat
        that forever, so the optimization starts afresh - new trust radius,
        new model Hessian - from the best geometry reached, in the same deck
        and under the same job name. HESSOPT is deliberately not used: the
        stored Hessian belongs to the run that collapsed.

        The failed .out is kept as <JOB>.out.optabort<N>; the job script that
        ran is resubmitted as it is (same walltime).
        """
        log(f"Starting a fresh optimization from the best point for {calc['calc_id']}")
        input_file = Path(calc.get('input_file') or '')
        if not input_file.is_file():
            print(f"Input file not found: {input_file}")
            return None
        d12_text = input_file.read_text(errors='ignore')
        if not opt_restart.has_optgeom(d12_text):
            print(f"{input_file.name} is not a geometry optimization")
            return None
        out_path = self._output_path(calc, input_file)
        kept = opt_restart.keep_output(out_path, opt_restart.ABORT_TAG)
        if kept:
            print(f"Kept the aborted output as {kept.name}")
        if self._fresh_opt_from_best(input_file, d12_text, out_path) != 'fresh':
            print("Not resubmitting: the same deck would stop the same way")
            return None
        return (input_file, _resolve_job_script(calc))

    def finalrun_loop_handler(self, calc: Dict, config: Dict):
        """Handler for an optimization caught in a FINALRUN re-start loop.

        Measured on CRYSTAL23: the energy jumps alternately down and up by
        the same amount at every FINALRUN re-start, the reference geometry
        moving between two states, until MAXCYCLE or the walltime; raising
        TOLINTEG from 7 7 7 7 14 to 8 8 8 9 24 converged it in four points.
        So the optimization starts afresh from the best geometry reached
        (as opt_fresh_start_handler does) with TOLINTEG one preset level up
        (opt_restart.raise_tolinteg) - the one change to the deck besides
        its geometry and RESTART; SPIN and every other setting stay. Nothing
        is lowered; a deck already at the highest level is not resubmitted.

        The looping .out is kept as <JOB>.out.finalrunloop<N>, the deck as
        it was as <JOB>.d12.orig (then .orig2, ...); the job script that ran
        is resubmitted as it is.
        """
        log(f"Restarting the looping optimization of {calc['calc_id']} with a tighter TOLINTEG")
        input_file = Path(calc.get('input_file') or '')
        if not input_file.is_file():
            print(f"Input file not found: {input_file}")
            return None
        d12_text = input_file.read_text(errors='ignore')
        if not opt_restart.has_optgeom(d12_text):
            print(f"{input_file.name} is not a geometry optimization")
            return None
        _, old, raised = opt_restart.raise_tolinteg(d12_text)
        if raised is None:
            print(f"Not resubmitting: {input_file.name} has no higher TOLINTEG level to go to "
                  f"(TOLINTEG {old or 'unreadable'})")
            return None
        out_path = self._output_path(calc, input_file)
        kept = opt_restart.keep_output(out_path, opt_restart.LOOP_TAG)
        if kept:
            print(f"Kept the looping output as {kept.name}")
        backups = set(input_file.parent.glob(input_file.name + '.orig*'))
        if self._fresh_opt_from_best(input_file, d12_text, out_path) != 'fresh':
            # The deck's own geometry, without RESTART: the tighter TOLINTEG
            # is the change that matters.
            input_file.write_text(opt_restart.remove_optgeom_restart(d12_text)[0])
            print(f"{input_file.name}: fresh optimization from its own geometry")
        if set(input_file.parent.glob(input_file.name + '.orig*')) == backups:
            kept_deck = opt_restart.backup_deck(input_file, text=d12_text)
            print(f"Kept the deck as it was in {kept_deck.name}")
        new_text, old, raised = opt_restart.raise_tolinteg(input_file.read_text(errors='ignore'))
        input_file.write_text(new_text)
        print(f"{input_file.name}: TOLINTEG {old or '6 6 6 6 12 (CRYSTAL default)'} -> {raised} "
              f"(FINALRUN loop); every other setting kept")
        return (input_file, _resolve_job_script(calc))

    def cleanup_handler(self, calc: Dict, config: Dict) -> Optional[Path]:
        """Handler for disk space errors - cleans up scratch space."""
        log(f"Applying cleanup fix for {calc['calc_id']}")
        
        # Clean up scratch space if enabled
        if config.get('cleanup_scratch', True):
            try:
                for file_path in self.cleanup_candidates(calc):
                    file_path.unlink()
                    print(f"Removed large file: {file_path}")
            except Exception as e:
                print(f"Error during cleanup: {e}")

        # Input is unchanged; cleanup only frees scratch space.
        return (Path(calc['input_file']), None)

    @staticmethod
    def cleanup_candidates(calc: Dict) -> List[Path]:
        """The files cleanup_handler removes: temporary files over 100 MB in
        the work folder. NEVER wavefunction files (.f9 / fort.9 / .f98 /
        fort.98) — they are the restart data SP/BAND/DOSS need; the old
        '*.f*'/'fort.*' patterns destroyed them."""
        if not calc.get('work_dir'):
            return []
        work_dir = Path(calc['work_dir'])
        if not work_dir.exists():
            return []
        protected = {'.f9', '.f98'}
        protected_names = {'fort.9', 'fort.98', 'fort.20', 'fort.34'}
        found = []
        for pattern in ['*.tmp', '*.scratch', 'fort.*']:
            for file_path in work_dir.glob(pattern):
                if (file_path.suffix.lower() in protected
                        or file_path.name.lower() in protected_names):
                    continue
                if file_path.is_file() and file_path.stat().st_size > 100 * 1024 * 1024:  # > 100MB
                    found.append(file_path)
        return found
        
    def create_recovery_calculation(self, original_calc: Dict, fixed_input_file: Path,
                                  recovery_config: Dict, fixed_job_script: Optional[Path] = None) -> str:
        """
        Create a new calculation record for the recovery attempt.

        Args:
            original_calc: Original failed calculation
            fixed_input_file: Path to fixed input file
            recovery_config: Recovery configuration used
            fixed_job_script: Path to a bumped SLURM script (resource handlers),
                recorded so a later resubmission can honor the new resources.

        Returns:
            New calculation ID
        """
        material_id = original_calc['material_id']
        calc_type = original_calc['calc_type']

        # Generate new calculation ID (create_calculation takes `settings`,
        # a dict — the old settings_json= kwarg raised TypeError and killed
        # every recovery that produced a fixed input)
        from mace.recovery.resubmit import _settings
        kept = {'run_mode': 'submitted'} if _settings(original_calc).get('run_mode') == 'submitted' else {}
        recovery_calc_id = self.db.create_calculation(
            material_id=material_id,
            calc_type=calc_type,
            input_file=str(fixed_input_file),
            work_dir=original_calc.get('work_dir'),
            priority=original_calc.get('priority', 0) + 1,  # Higher priority for recovery
            settings={
                'is_recovery_attempt': True,
                'parent_calc_id': original_calc['calc_id'],
                'recovery_strategy': recovery_config.get('handler'),
                'recovery_timestamp': datetime.now().isoformat(),
                'recovery_job_script': str(fixed_job_script) if fixed_job_script else None,
                **kept,     # a recorded-only job's recovery stays recorded only (C3-819)
            }
        )
        # the parent its deck's record names, now: an attempt killed again never reaches the build's lineage step
        from mace.codes.next import store_deck_lineage
        store_deck_lineage(self.db, recovery_calc_id, fixed_input_file)
        
        print(f"Created recovery calculation {recovery_calc_id} for {original_calc['calc_id']} "
              "(prepared, not submitted)")
        return recovery_calc_id
        
    def get_recovery_statistics(self) -> Dict:
        """Get statistics on recovery attempts and success rates."""
        stats = {
            'total_failed_calculations': 0,
            'failed_by_error_type': {},
            'recovery_attempts': 0,
            'successful_recoveries': 0,
            'recovery_breakdown': {},
            'recovery_success_rate': 0.0,
            'total_completed': 0,
            'total_running': 0,
            'total_submitted': 0
        }
        
        # First, get breakdown of ALL failed calculations by error type
        failed_calcs = self.db.get_calculations_by_status('failed')
        stats['total_failed_calculations'] = len(failed_calcs)
        
        for calc in failed_calcs:
            error_type = calc.get('error_type', 'unknown')
            if error_type not in stats['failed_by_error_type']:
                stats['failed_by_error_type'][error_type] = 0
            stats['failed_by_error_type'][error_type] += 1
        
        # Get other status counts (calculation runs, not machine-learned pre-screens)
        from mace.core.screen_rows import runs
        stats['total_completed'] = len(runs(self.db.get_calculations_by_status('completed')))
        stats['total_running'] = len(runs(self.db.get_calculations_by_status('running')))
        stats['total_submitted'] = len(runs(self.db.get_calculations_by_status('submitted')))
        
        # Now analyze recovery attempts
        all_calcs = runs(self.db.get_calculations_by_status())
        
        for calc in all_calcs:
            # `or '{}'` not a dict-default: the column is usually NULL, and
            # .get('settings_json', '{}') returns None for NULL, crashing
            # json.loads
            settings = json.loads(calc.get('settings_json') or '{}')
            if settings.get('is_recovery_attempt'):
                stats['recovery_attempts'] += 1
                if calc['status'] == 'completed':
                    stats['successful_recoveries'] += 1
                    
                # Track recovery success by error type
                parent_calc = self.db.get_calculation(settings.get('parent_calc_id'))
                if parent_calc:
                    error_type = parent_calc.get('error_type', 'unknown')
                    if error_type not in stats['recovery_breakdown']:
                        stats['recovery_breakdown'][error_type] = {'attempts': 0, 'successes': 0}
                    stats['recovery_breakdown'][error_type]['attempts'] += 1
                    if calc['status'] == 'completed':
                        stats['recovery_breakdown'][error_type]['successes'] += 1
                        
        # Calculate success rate
        if stats['recovery_attempts'] > 0:
            stats['recovery_success_rate'] = stats['successful_recoveries'] / stats['recovery_attempts']
            
        return stats


def main():
    """CLI interface for error recovery engine."""
    import argparse
    from mace.utils import helpfmt

    parser = helpfmt.parser("recover", "Recover failed calculations")
    parser.add_argument("--action", choices=['recover', 'stats', 'config'], 
                       default='recover', help="Action to perform")
    parser.add_argument("--config", default=None,
                       help="Path to recovery configuration file (default: recovery_config.yaml "
                            "here, else the one shipped in mace/config)")
    parser.add_argument("--db", default=None,
                       help="Path to materials database (default: materials.db and the workflow "
                            "databases .mace_context_*/materials.db here, or with --dir in that folder)")
    parser.add_argument("--db-path", dest="db", help=argparse.SUPPRESS)   # the spelling of mace database
    parser.add_argument("--max-recoveries", type=int, default=10,
                       help="Maximum number of calculations to resubmit in one run")
    parser.add_argument("--create-config", action="store_true",
                       help="Create default configuration file")
    # `mace recover` (action recover): fix and resubmit
    parser.add_argument("--calc-id", action="append", default=[],
                       help="Only this calculation (repeat or comma-separate for several)")
    parser.add_argument("--dir", default=None,
                       help="Only calculations whose work folder is inside this folder")
    parser.add_argument("--errors", default=None,
                       help="Only these error classes or types, comma-separated (oom, scf, "
                            "time_limit, shrink, disk, opt_unconverged, ... or memory_error, ...)")
    parser.add_argument("--dry-run", action="store_true",
                       help="Show the files each fix would change (as diffs) and the sbatch "
                            "command; change and submit nothing")
    parser.add_argument("--yes", "-y", action="store_true",
                       help="Apply the fixes and resubmit without asking")
    parser.add_argument("--include-stale", action="store_true",
                       help="With --yes: also resubmit jobs that ended more than "
                            "MACE_RECOVER_MAX_AGE_DAYS (default 3) days ago")
    parser.add_argument("--overwrite-sh", action="store_true",
                       help="Write the job script again from the template when the fix leaves "
                            "it alone (default: reuse the existing <job>.sh)")
    parser.add_argument("--max-recovery-attempts", type=int, default=3,
                       help="Recoveries allowed per calculation lineage, all errors together "
                            "(default: 3, as the queue manager)")
    parser.add_argument("--max-jobs", type=int, default=None,
                       help="Keep at most N - reserve jobs queued, as mace manager "
                            "(default: your queue budget, see mace queue status)")
    parser.add_argument("--reserve", type=int, default=None,
                       help="With --max-jobs: slots kept free (default: 0)")
    parser.add_argument("--json", action="store_true",
                       help="Print the plan (and results) as JSON")
    parser.add_argument("--prepare-only", action="store_true",
                       help="Only write the fixed inputs and job scripts and print the commands "
                            "that submit them (the 1.1.5 behavior)")

    args = parser.parse_args()

    if args.action == 'recover' and not args.create_config and not args.prepare_only:
        from mace.recovery.resubmit import run_recover
        sys.exit(run_recover(args))

    # Initialize recovery engine; --action stats only reads, so it creates no database (S-21)
    db_path = args.db or "materials.db"
    stats_only = args.action == 'stats' and not args.create_config
    try:
        recovery_engine = ErrorRecoveryEngine(db_path, args.config, existing=stats_only)
    except FileNotFoundError:
        if not stats_only or Path(db_path).is_file():
            raise
        print(f"mace recover: no {os.path.basename(db_path)} in {os.path.dirname(db_path) or 'this folder'}",
              file=sys.stderr)
        sys.exit(2)

    if args.create_config or args.action == 'config':
        recovery_engine.save_default_config()
        return
        
    elif args.action == 'stats':
        stats = recovery_engine.get_recovery_statistics()
        print("\n=== Calculation Status Overview ===")
        print(f"Completed: {stats['total_completed']}")
        print(f"Running: {stats['total_running']}")
        print(f"Submitted: {stats['total_submitted']}")
        print(f"Failed: {stats['total_failed_calculations']}")
        
        # Show failed calculations by error type, in readable words (a row not classified yet included)
        from mace.recovery.failure_text import sentence
        from mace.utils import ui

        def in_words(counts):
            out = {}
            for error_type, n in counts.items():
                words = sentence(error_type)
                key = words[:1].upper() + words[1:]
                out[key] = out.get(key, 0) + n
            return out

        if stats['failed_by_error_type']:
            print("\n=== Failed Calculations by Error Type ===")
            for display_type, count in sorted(in_words(stats['failed_by_error_type']).items(),
                                              key=lambda x: (-x[1], x[0])):
                print(ui.wrap(f"  {display_type}: {count}"))
        else:
            print("\nNo failed calculations found.")
        
        # Show recovery statistics if any
        if stats['recovery_attempts'] > 0:
            print(f"\n=== Recovery Statistics ===")
            print(f"Total recovery attempts: {stats['recovery_attempts']}")
            print(f"Successful recoveries: {stats['successful_recoveries']}")
            print(f"Overall success rate: {stats['recovery_success_rate']:.1%}")
            
            if stats['recovery_breakdown']:
                print("\nRecovery success by error type:")
                merged = {}
                for error_type, data in stats['recovery_breakdown'].items():
                    words = sentence(error_type)
                    m = merged.setdefault(words[:1].upper() + words[1:], {'attempts': 0, 'successes': 0})
                    m['attempts'] += data['attempts']
                    m['successes'] += data['successes']
                for display_type, data in sorted(merged.items()):
                    success_rate = data['successes'] / data['attempts'] if data['attempts'] > 0 else 0
                    print(ui.wrap(f"  {display_type}: {data['successes']}/{data['attempts']} ({success_rate:.1%})"))
        else:
            print("\n=== Recovery Statistics ===")
            print("No recovery attempts yet.")
            
        # Add helpful hints
        print("\n=== Available Actions ===")
        print("Run 'mace recover' to fix failed calculations and resubmit them "
              "('mace recover --dry-run' shows the changes first)")
        print("Run 'mace recover --create-config' to create customizable recovery config")
                
    elif args.action == 'recover':
        print("Preparing fixed inputs for failed calculations...")
        from mace.recovery.resubmit import COMMAND_SKIPS      # the hand-run command takes a `mace run` row
        recovered = recovery_engine.detect_and_recover_errors(args.max_recoveries, skip=COMMAND_SKIPS)
        print(f"Prepared recovery for {recovered} calculation(s)")
        print_next_steps(recovery_engine.prepared)


NOTHING_SUBMITTED = ("mace recover --prepare-only prepares fixed inputs and job scripts; it submits nothing. "
                     "Submit them with mace submit (sbatch for a bumped job script), or let the queue "
                     "manager resubmit tracked runs.")
# the same sentence on PBS and MACE's local queue (F456-47 N2: recover's texts follow the site's scheduler)
NOTHING_SUBMITTED_ON = {"pbs": NOTHING_SUBMITTED.replace("(sbatch for", "(qsub for"),
                        "none": NOTHING_SUBMITTED.replace("(sbatch for a bumped job script)",
                                                          "(mace recover queues a bumped job script)")}


def print_next_steps(prepared: List[Dict]) -> None:
    """What to run after `mace recover --action recover`: one exact command
    per prepared recovery."""
    from mace.recovery.resubmit import scheduler_key
    print(NOTHING_SUBMITTED_ON.get(scheduler_key(), NOTHING_SUBMITTED))
    commands = [c for c in (ErrorRecoveryEngine.next_command(e) for e in prepared) if c]
    if commands:
        print("Next, submit the prepared recovery files:")
        for c in commands:
            print(f"  {c}")


if __name__ == "__main__":
    main()