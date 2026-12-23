#!/usr/bin/env python3
"""
Material Monitor - CLI Tools for CRYSTAL Material Tracking System
----------------------------------------------------------------
Provides command-line tools for monitoring material status, database health,
and workflow progress in the CRYSTAL material tracking system.

Key Features:
- Real-time status monitoring
- Database health checks
- Progress reporting and statistics
- Interactive CLI dashboard
- Alert system for critical issues

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group
"""

import os
import sys
import time
import json
import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import threading
import subprocess
from collections import defaultdict, Counter
import signal

# Import MACE components
try:
    from mace.database.materials import MaterialDatabase
    from mace.database.materials_contextual import ContextualMaterialDatabase
    from mace.workflow.context import get_current_context, WorkflowContext
    from mace.utils.file_manager import CrystalFileManager
    try:
        from mace.recovery.detector import CrystalErrorDetector
        HAS_ERROR_DETECTOR = True
    except ImportError:
        HAS_ERROR_DETECTOR = False
        print("Warning: error_detector module not available. Error analysis will be limited.")
except ImportError as e:
    print(f"Error importing required modules: {e}")
    print(f"Make sure all required Python files are in the same directory as {__file__}")
    sys.exit(1)

# MACE visual layer facade (optional; never break a call site on missing rich)
try:
    from mace.utils import ui
    UI_AVAILABLE = True
except Exception:
    UI_AVAILABLE = False

# the dashboard's title (mace monitor, --action status and report)
DASHBOARD_TITLE = "MACE: materials and jobs"


class MaterialMonitor:
    """
    CLI monitoring tools for the CRYSTAL material tracking system.
    
    Provides various monitoring capabilities including real-time status,
    database health, workflow progress, and alert systems.
    """
    
    def __init__(self, base_dir: str = ".", db_path: str = "materials.db", use_context: bool = True):
        self.base_dir = Path(base_dir).resolve()
        self.running = False
        self.refresh_interval = 30  # seconds
        
        # Check for active workflow context
        self.context = None
        if use_context:
            self.context = get_current_context()
            
        # Initialize components with context awareness
        if self.context:
            # Use contextual database which automatically uses workflow-specific paths
            self.db = ContextualMaterialDatabase()
            self.db_path = str(self.context.get_database_path())
            actual_base_dir = self.context.get_storage_path()
            
            # For workflow context, also track workflow output directory
            self.workflow_output_dir = self.base_dir / "workflow_outputs" / self.context.workflow_id
            
            print(f"Using workflow context: {self.context.workflow_id}")
            print(f"Database: {self.db_path}")
            print(f"Workflow outputs: {self.workflow_output_dir}")
        else:
            # Fall back to traditional paths
            self.db_path = db_path
            self.db = MaterialDatabase(db_path)
            actual_base_dir = self.base_dir
            self.workflow_output_dir = None
            
        self.file_manager = CrystalFileManager(str(actual_base_dir), self.db_path)
        if HAS_ERROR_DETECTOR:
            self.error_detector = CrystalErrorDetector(str(actual_base_dir), self.db_path)
        else:
            self.error_detector = None
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully."""
        print("\nShutdown signal received. Stopping monitor...")
        self.running = False
        
    def get_system_status(self) -> Dict[str, any]:
        """Get comprehensive system status."""
        status = {
            'timestamp': datetime.now().isoformat(),
            'database': self._check_database_health(),
            'queue': self._check_queue_status(),
            'files': self._check_file_system_health(),
            'errors': self._check_recent_errors(),
            'performance': self._check_performance_metrics()
        }
        
        return status
        
    def _check_database_health(self) -> Dict[str, any]:
        """Check database health and connectivity."""
        health = {
            'status': 'unknown',
            'accessible': False,
            'size_mb': 0,
            'last_backup': None,
            'stats': {},
            'issues': []
        }
        
        try:
            # Test database connectivity
            stats = self.db.get_database_stats()
            health['accessible'] = True
            health['stats'] = stats
            health['size_mb'] = stats.get('db_size_mb', 0)
            
            # Check for potential issues
            if stats.get('total_materials', 0) == 0:
                # In workflow mode, materials are created when calculations complete
                if self.context:
                    health['issues'].append('No materials yet - will be created as calculations complete')
                else:
                    health['issues'].append('No materials in database')
            
            if health['size_mb'] > 1000:  # Larger than 1GB
                health['issues'].append('Large database size - consider cleanup')
                
            # Check database file age — staleness only matters while work is
            # supposedly ACTIVE. A finished workflow's DB is legitimately quiet
            # (flagging it made every completed run show WARN forever); but
            # records still claiming pending/running with a silent DB indicate
            # a real tracking inconsistency worth surfacing.
            db_file = Path(self.db_path)
            if db_file.exists():
                mod_time = datetime.fromtimestamp(db_file.stat().st_mtime)
                age = datetime.now() - mod_time
                by_status = stats.get('calculations_by_status', {}) or {}
                active = sum(by_status.get(s, 0) for s in
                             ('pending', 'submitted', 'running', 'resubmitted'))
                if age > timedelta(hours=24) and active > 0:
                    health['issues'].append(
                        f'{active} calculation(s) marked active but database '
                        f'not updated in 24+ hours')
                    
            health['status'] = 'healthy' if not health['issues'] else 'warning'
            
        except Exception as e:
            health['status'] = 'error'
            health['issues'].append(f"Database connection failed: {e}")
            
        return health
        
    def _check_queue_status(self) -> Dict[str, any]:
        """Check SLURM queue status and job distribution."""
        queue = {
            'status': 'unknown',
            'total_jobs': 0,
            'by_status': {},
            'by_user': {},
            'recent_submissions': 0,
            'issues': []
        }
        
        try:
            other = _other_queue()
            if other is not None:
                # another job scheduler than SLURM (MACE's local queue, PBS): its own list of the user's jobs
                rows = other[1]
                if rows is None:
                    queue['status'] = 'warning'
                    queue['issues'].append(f'Cannot access the {other[0].label} job queue')
                    return queue
                status_counts = Counter(str(r.get('state', '')) for r in rows)
                queue['total_jobs'] = len(rows)
                queue['by_status'] = dict(status_counts)
                queue['sentinel'] = next((r.get('id') for r in rows if r.get('name') == 'mace-drain'), None)
                if status_counts.get('PENDING', 0) > len(rows) * 0.5:
                    queue['issues'].append(f"High number of pending jobs: {status_counts.get('PENDING', 0)}")
                queue['status'] = 'healthy' if not queue['issues'] else 'warning'
                return queue
            # The jobs the queue budget counts (mace queue status: every partition,
            # each array task), so the Queue row's "N of <budget> in use" is the budget's
            from mace.queue import budget
            from mace.queue.slurm_ids import Truncated, expand_queue_id, slurm_env
            snap = budget.squeue_snapshot(slurm_env())

            if snap is not None:
                status_counts = Counter()
                sentinel = None
                for jid, state, name in snap.rows:
                    if name == 'mace-drain':
                        sentinel = jid
                    ids = expand_queue_id(jid)
                    status_counts[state] += 1 if isinstance(ids, Truncated) else max(len(ids), 1)
                queue['total_jobs'] = snap.count()
                            
                queue['by_status'] = dict(status_counts)
                queue['sentinel'] = sentinel
                
                # Check for potential issues
                pending_jobs = status_counts.get('PENDING', 0)
                if pending_jobs > queue['total_jobs'] * 0.5:
                    queue['issues'].append(f'High number of pending jobs: {pending_jobs}')
                    
                failed_jobs = status_counts.get('FAILED', 0)
                if failed_jobs > 5:
                    queue['issues'].append(f'Multiple failed jobs: {failed_jobs}')
                    
                queue['status'] = 'healthy' if not queue['issues'] else 'warning'
                
            else:
                # Not being able to SEE the queue is degraded observability,
                # not a system failure — 'error' here forced overall:CRITICAL
                # on healthy, finished runs (e.g. squeue transiently failing
                # or monitoring from a machine without SLURM).
                queue['status'] = 'warning'
                queue['issues'].append('Cannot access SLURM queue')

        except subprocess.TimeoutExpired:
            queue['status'] = 'warning'
            queue['issues'].append('SLURM queue check timed out')
        except Exception as e:
            queue['status'] = 'warning'
            queue['issues'].append(f'Queue check unavailable: {e}')
        # the user-wide queue budget and the jobs held under it (mace queue status)
        try:
            from mace.queue import budget
            cfg = budget.resolve(quiet=True)
            queue['budget'] = {'budget': cfg.budget, 'limit': cfg.limit, 'reserve': cfg.reserve,
                               'source': cfg.source}
            queue['held'] = budget.held_summary(self.db_path)
            from mace.queue import trust
            if not trust.trusted(self.db_path):
                queue['trust'] = trust.line(self.db_path)
        except Exception:
            queue.setdefault('held', {})
        return queue
        
    def _check_file_system_health(self) -> Dict[str, any]:
        """Check file system health and organization."""
        files = {
            'status': 'unknown',
            'total_materials': 0,
            'total_files': 0,
            'total_size_mb': 0,
            'organization_score': 0,
            'orphaned_files': 0,
            'issues': []
        }
        
        try:
            if self.context and self.workflow_output_dir and self.workflow_output_dir.exists():
                # For workflow context, count files in workflow outputs
                total_files = 0
                total_size = 0
                material_dirs = set()
                
                # Walk through workflow output directory
                for step_dir in self.workflow_output_dir.glob("step_*"):
                    if step_dir.is_dir():
                        for mat_dir in step_dir.iterdir():
                            if mat_dir.is_dir() and not mat_dir.name.startswith('.'):
                                material_dirs.add(mat_dir.name)
                                for file_path in mat_dir.rglob("*"):
                                    if file_path.is_file():
                                        total_files += 1
                                        total_size += file_path.stat().st_size
                
                files['total_materials'] = len(material_dirs)
                files['total_files'] = total_files
                files['total_size_mb'] = total_size / (1024 * 1024)
                files['organization_score'] = 100.0  # Workflow outputs are always organized
                
                # Input .d12 files sitting in the base directory are the
                # user's own inputs — informational, NOT a warning condition.
                d12_files = list(self.base_dir.glob("*.d12"))
                if d12_files:
                    files.setdefault('notes', []).append(
                        f'{len(d12_files)} input D12 file(s) in base directory')
                    
            else:
                # Traditional file report
                report = self.file_manager.generate_file_report()
                
                files['total_materials'] = report['summary']['total_materials']
                files['total_files'] = report['summary']['total_files']
                files['total_size_mb'] = report['summary']['total_size_mb']
                
                # Calculate organization score (percentage of files in organized structure)
                organized_materials = len([m for m in report['materials'].values() 
                                         if m['total_files'] > 0])
                if files['total_materials'] > 0:
                    files['organization_score'] = (organized_materials / files['total_materials']) * 100
                    
                # Check for issues
                integrity_issues = report['summary']['integrity_issues']
                if integrity_issues > 0:
                    files['issues'].append(f'File integrity issues: {integrity_issues}')
                
            if files['total_size_mb'] > 100000:  # More than 100GB
                files['issues'].append('Large total file size - consider cleanup')
                
            # Only check organization if there are actually files to organize
            if files['total_files'] > 0 and files['organization_score'] < 80:
                files['issues'].append('Poor file organization - consider reorganizing')
                
            files['status'] = 'healthy' if not files['issues'] else 'warning'
            
        except Exception as e:
            files['status'] = 'error'
            files['issues'].append(f'File system check failed: {e}')
            
        return files
        
    def _failed_since(self, cutoff: datetime) -> int:
        """Calculations recorded as failed since ``cutoff`` (their end, else their start)."""
        n = 0
        try:
            for calc in self.db.get_calculations_by_status('failed'):
                when = calc.get('completed_at') or calc.get('started_at') or calc.get('created_at')
                try:
                    if when and datetime.fromisoformat(str(when)) >= cutoff:
                        n += 1
                except ValueError:
                    continue
        except Exception:  # boundary: an unreadable database counts none here; its own row says so
            return 0
        return n

    def _check_recent_errors(self) -> Dict[str, any]:
        """Check for recent errors and trends."""
        errors = {
            'status': 'unknown',
            'recent_count': 0,
            'error_rate': 0,
            'trending_up': [],
            'critical_errors': 0,
            'issues': []
        }
        
        try:
            # Generate error report for last 24 hours
            if self.error_detector:
                report = self.error_detector.generate_error_report(days_back=1)
            else:
                report = {'error_summary': {}, 'trending_errors': {}, 'total_files_analyzed': 0}
            
            errors['recent_count'] = sum(report['error_summary'].values())
            
            if report['total_files_analyzed'] > 0:
                errors['error_rate'] = (errors['recent_count'] / report['total_files_analyzed']) * 100
                
            # Check for trending errors
            for error_type, trend in report['trending_errors'].items():
                if trend['direction'] == 'increasing':
                    errors['trending_up'].append(error_type)
                    
            # Count critical errors
            critical_types = ['memory_error', 'system_error', 'basis_error']
            errors['critical_errors'] = sum(report['error_summary'].get(et, 0) for et in critical_types)
            
            # Check for issues
            if errors['error_rate'] > 25:
                errors['issues'].append(f'High error rate: {errors["error_rate"]:.1f}%')
                
            if errors['critical_errors'] > 3:
                errors['issues'].append(f'Multiple critical errors: {errors["critical_errors"]}')
                
            if errors['trending_up']:
                errors['issues'].append(f'Increasing error types: {", ".join(errors["trending_up"])}')

            errors['status'] = 'healthy' if not errors['issues'] else 'warning'
            # the runs this database recorded as failed in the last 24 h (the dashboard's "Last 24 h")
            errors['failed_24h'] = self._failed_since(datetime.now() - timedelta(hours=24))
            
        except Exception as e:
            errors['status'] = 'error'
            errors['issues'].append(f'Error check failed: {e}')
            
        return errors
        
    def _check_performance_metrics(self) -> Dict[str, any]:
        """Check system performance metrics."""
        performance = {
            'status': 'unknown',
            'avg_job_time': 0,
            'queue_throughput': 0,
            'success_rate': 0,
            'resource_efficiency': 0,
            'issues': []
        }
        
        try:
            # Get recent calculations from database
            recent_calcs = []
            for status in ['completed', 'failed']:
                calcs = self.db.get_calculations_by_status(status)
                # Filter to recent calculations (last 7 days)
                cutoff = datetime.now() - timedelta(days=7)
                for calc in calcs:
                    if calc.get('completed_at'):
                        completed_time = datetime.fromisoformat(calc['completed_at'])
                        if completed_time > cutoff:
                            recent_calcs.append(calc)
                            
            if recent_calcs:
                # Calculate success rate
                completed = len([c for c in recent_calcs if c['status'] == 'completed'])
                performance['success_rate'] = (completed / len(recent_calcs)) * 100
                
                # Calculate average job time (for completed jobs)
                completed_calcs = [c for c in recent_calcs if c['status'] == 'completed']
                if completed_calcs:
                    total_time = 0
                    valid_times = 0
                    
                    for calc in completed_calcs:
                        if calc.get('started_at') and calc.get('completed_at'):
                            start = datetime.fromisoformat(calc['started_at'])
                            end = datetime.fromisoformat(calc['completed_at'])
                            duration = (end - start).total_seconds() / 3600  # hours
                            total_time += duration
                            valid_times += 1
                            
                    if valid_times > 0:
                        performance['avg_job_time'] = total_time / valid_times
                        
                # Throughput: per STEP (each calc is one workflow step) and per
                # MATERIAL — steps/day alone scales with workload size (100
                # materials vs 2 read drastically differently), so report both.
                performance['queue_throughput'] = len(recent_calcs) / 7
                performance['materials_per_day'] = len(
                    {c.get('material_id') for c in recent_calcs if c.get('material_id')}) / 7

            # Check for performance issues
            if performance['success_rate'] < 75:
                performance['issues'].append(f'Low success rate: {performance["success_rate"]:.1f}%')

            if performance['avg_job_time'] > 24:
                performance['issues'].append(f'Long average job time: {performance["avg_job_time"]:.1f} hours')

            # Low throughput is only a problem while work is supposedly active;
            # an idle/finished queue is not a performance issue.
            try:
                by_status = self.db.get_database_stats().get('calculations_by_status', {}) or {}
                active_now = sum(by_status.get(s, 0) for s in
                                 ('pending', 'submitted', 'running', 'resubmitted'))
            except Exception:
                active_now = 0
            if performance['queue_throughput'] < 1 and active_now > 0:
                performance['issues'].append('Low queue throughput')
                
            performance['status'] = 'healthy' if not performance['issues'] else 'warning'
            
        except Exception as e:
            performance['status'] = 'error'
            performance['issues'].append(f'Performance check failed: {e}')
            
        return performance
        
    def _state_for(self, status: str) -> str:
        """Map a subsystem status string to a ui badge state.

        Mirrors the thresholds of :meth:`_get_status_color`:
        ``healthy`` (green) -> OK, ``warning`` (yellow) -> WARN,
        ``error`` (red) -> ERROR; anything else (e.g. ``unknown``) -> IDLE.
        """
        if status == 'healthy':
            return 'OK'
        elif status == 'warning':
            return 'WARN'
        elif status == 'error':
            return 'ERROR'
        else:
            return 'IDLE'

    def _dashboard_rows(self, status: Dict[str, any]):
        """Build (rows, overall, subtitle) for the ui status dashboard.

        Five rows in a user's words (Runs, Queue, Files, Last 24 h, Performance),
        each with its issues; the badge state follows the thresholds of
        :meth:`_get_status_color`, and the Last 24 h row warns when a run failed.
        The overall state is the worst row's. A sparse status dict is fine.
        """
        def with_issues(text, part):
            extra = list(part.get('issues') or []) + list(part.get('notes') or [])
            return " · ".join([text] + extra) if text else " · ".join(extra)

        rows = []

        # Runs: the database's calculations by state
        db = status.get('database', {})
        by = (db.get('stats', {}) or {}).get('calculations_by_status', {}) or {}
        if db.get('accessible'):
            queued = sum(by.get(s, 0) for s in ('submitted', 'pending', 'queued', 'resubmitted'))
            runs = ([f"{by['completed']} completed"] if by.get('completed') else []) + \
                [f"{by.get('failed', 0)} failed", f"{by.get('running', 0)} running", f"{queued} queued"]
            runs_detail = with_issues(" · ".join(runs), db)
        else:
            runs_detail = with_issues("the database cannot be read", db)
        rows.append(ui.StatusRow("Runs", self._state_for(db.get('status', 'unknown')), runs_detail))

        # Queue: your queued jobs against the queue budget, the held ones, the drain job
        queue = status.get('queue', {})
        used = queue.get('total_jobs', 0)
        queue_detail = (f"{used} of {queue['budget']['budget']} in use" if queue.get('budget')
                        else f"{used} in use")
        if queue.get('held'):
            queue_detail += f" · {sum(queue['held'].values())} held"
        if queue.get('trust'):
            queue.setdefault('notes', []).append("not continued (mace queue trust)")
        if queue.get('sentinel'):
            queue_detail += f" · mace-drain job {queue['sentinel']}"
        rows.append(ui.StatusRow("Queue", self._state_for(queue.get('status', 'unknown')),
                                 with_issues(queue_detail, queue)))

        # Files
        files = status.get('files', {})
        n_files = files.get('total_files', 0)
        files_detail = f"{n_files} file{'' if n_files == 1 else 's'}, {files.get('total_size_mb', 0):.1f} MB"
        rows.append(ui.StatusRow("Files", self._state_for(files.get('status', 'unknown')),
                                 with_issues(files_detail, files)))

        # Last 24 h: the runs that failed (mace recover fixes and resubmits them)
        errors = status.get('errors', {})
        failed = errors.get('failed_24h', 0) or 0
        last = f"{failed} failed (mace recover)" if failed else "no failed runs"
        if errors.get('critical_errors'):
            last += f" · {errors['critical_errors']} critical errors"
        state = self._state_for(errors.get('status', 'unknown'))
        if failed and state == 'OK':
            state = 'WARN'
        rows.append(ui.StatusRow("Last 24 h", state, with_issues(last, errors)))

        # Performance: the runs that ended in the last 7 days (its issues restate these numbers; the badge
        # warns, and the report gives each issue with its advice)
        perf = status.get('performance', {})
        perf_detail = f"{perf.get('success_rate', 0):.0f}% succeeded · {perf.get('queue_throughput', 0):.1f} steps a day"
        if perf.get('avg_job_time'):
            perf_detail += f" · {perf['avg_job_time']:.1f} h per step"
        rows.append(ui.StatusRow("Performance", self._state_for(perf.get('status', 'unknown')), perf_detail))

        states = {r.state for r in rows}
        overall = 'CRITICAL' if 'ERROR' in states else 'WARNING' if 'WARN' in states else 'HEALTHY'

        stamp = status.get('timestamp')
        try:
            stamp = datetime.fromisoformat(stamp).strftime('%H:%M:%S')
        except (TypeError, ValueError):
            stamp = stamp or 'unknown'
        subtitle = f"Updated {stamp}"

        return rows, overall, subtitle

    def print_status_dashboard(self, status: Dict[str, any]):
        """Print a formatted status dashboard to console (never clears screen)."""
        if UI_AVAILABLE:
            rows, overall, subtitle = self._dashboard_rows(status)
            ui.status_dashboard(
                DASHBOARD_TITLE,
                rows,
                overall=overall,
                subtitle=subtitle,
            )
        else:
            self._print_status_dashboard_legacy(status)

    def _print_status_dashboard_legacy(self, status: Dict[str, any]):
        """Legacy plain/ANSI dashboard. Reachable only if the ui facade failed to
        import. The screen-clear has been removed."""
        print("=" * 60)
        print("MACE - CRYSTAL MATERIAL TRACKING SYSTEM")
        print("STATUS DASHBOARD")
        print("=" * 60)
        print(f"Last Updated: {status['timestamp']}")
        print()

        # Database Status
        db = status['database']
        db_status_color = self._get_status_color(db['status'])
        print(f"DATABASE: {db_status_color}{db['status'].upper()}\033[0m")
        if db['accessible']:
            print(f"  Materials: {db['stats'].get('total_materials', 0)}")
            print(f"  Size: {db['size_mb']:.1f} MB")
            print(f"  Calculations by status: {db['stats'].get('calculations_by_status', {})}")
        if db['issues']:
            for issue in db['issues']:
                print(f"  ⚠️  {issue}")
        print()

        # Queue Status
        queue = status['queue']
        queue_status_color = self._get_status_color(queue['status'])
        print(f"QUEUE: {queue_status_color}{queue['status'].upper()}\033[0m")
        print(f"  Total jobs: {queue['total_jobs']}")
        print(f"  By status: {queue['by_status']}")
        if queue.get('budget'):
            print(f"  Queue budget: {queue['budget']['budget']}")
        if queue.get('held'):
            print(f"  Held: {sum(queue['held'].values())} {queue['held']}")
        if queue.get('trust'):
            print(f"  {queue['trust']}")
        if queue.get('sentinel'):
            print(f"  mace-drain job: {queue['sentinel']}")
        if queue['issues']:
            for issue in queue['issues']:
                print(f"  ⚠️  {issue}")
        print()

        # File System Status
        files = status['files']
        files_status_color = self._get_status_color(files['status'])
        print(f"FILES: {files_status_color}{files['status'].upper()}\033[0m")
        print(f"  Materials: {files['total_materials']}")
        print(f"  Total files: {files['total_files']}")
        print(f"  Total size: {files['total_size_mb']:.1f} MB")
        print(f"  Organization: {files['organization_score']:.1f}%")
        if files['issues']:
            for issue in files['issues']:
                print(f"  ⚠️  {issue}")
        print()

        # Error Status
        errors = status['errors']
        errors_status_color = self._get_status_color(errors['status'])
        print(f"ERRORS: {errors_status_color}{errors['status'].upper()}\033[0m")
        print(f"  Recent errors (24h): {errors['recent_count']}")
        print(f"  Error rate: {errors['error_rate']:.1f}%")
        print(f"  Critical errors: {errors['critical_errors']}")
        if errors['trending_up']:
            print(f"  Trending up: {', '.join(errors['trending_up'])}")
        if errors['issues']:
            for issue in errors['issues']:
                print(f"  ⚠️  {issue}")
        print()

        # Performance Status
        perf = status['performance']
        perf_status_color = self._get_status_color(perf['status'])
        print(f"PERFORMANCE: {perf_status_color}{perf['status'].upper()}\033[0m")
        print(f"  Success rate: {perf['success_rate']:.1f}%")
        print(f"  Avg job time: {perf['avg_job_time']:.1f} hours")
        print(f"  Throughput: {perf['queue_throughput']:.1f} jobs/day")
        if perf['issues']:
            for issue in perf['issues']:
                print(f"  ⚠️  {issue}")
        print()

        # Overall system health
        all_statuses = [
            status['database']['status'],
            status['queue']['status'],
            status['files']['status'],
            status['errors']['status'],
            status['performance']['status']
        ]

        if 'error' in all_statuses:
            overall = 'CRITICAL'
            color = '\033[91m'  # Red
        elif 'warning' in all_statuses:
            overall = 'WARNING'
            color = '\033[93m'  # Yellow
        else:
            overall = 'HEALTHY'
            color = '\033[92m'  # Green

        print("=" * 60)
        print(f"OVERALL SYSTEM STATUS: {color}{overall}\033[0m")
        print("=" * 60)
        print(f"Press Ctrl+C to stop monitoring")

    def _get_status_color(self, status: str) -> str:
        """Get ANSI color code for status."""
        if status == 'healthy':
            return '\033[92m'  # Green
        elif status == 'warning':
            return '\033[93m'  # Yellow
        elif status == 'error':
            return '\033[91m'  # Red
        else:
            return '\033[0m'   # Default
            
    def run_continuous_monitoring(self, interval: int = 30):
        """Run continuous monitoring with dashboard updates (in-place, no clear)."""
        self.refresh_interval = interval
        self.running = True

        print(f"Starting continuous monitoring (refresh every {interval} seconds)...")
        print("Press Ctrl+C to stop")

        # Store last good status to prevent corruption on Ctrl+C
        self._last_good = None

        if UI_AVAILABLE:
            self._run_continuous_monitoring_ui(interval)
        else:
            self._run_continuous_monitoring_legacy(interval)

    def _run_continuous_monitoring_ui(self, interval: int):
        """Continuous monitoring rendered in place via ``ui.live_dashboard``."""
        def _render():
            # Gather fresh status using the same call the loop already uses,
            # preserving the last-good retry behavior.
            try:
                status = self.get_system_status()
                self._last_good = status
            except Exception:
                status = getattr(self, "_last_good", None)
                if status is None:
                    raise
            rows, overall, subtitle = self._dashboard_rows(status)
            return ui.build_status_dashboard(
                DASHBOARD_TITLE,
                rows,
                overall=overall,
                subtitle=subtitle,
            )

        try:
            # ``ui.live_dashboard`` renders eagerly on ``__enter__`` -- before the
            # loop's per-refresh guard below -- so seed a last-good status first,
            # using the same retry/backoff the loop uses. Without this, a transient
            # first-call failure would escape uncaught (the legacy loop retried it
            # because its first ``get_system_status()`` sat inside the loop's guard).
            while self.running and self._last_good is None:
                try:
                    self._last_good = self.get_system_status()
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    print(f"Error gathering status: {e}")
                    for _ in range(5):  # interruptible backoff before retry
                        if not self.running:
                            break
                        time.sleep(1)
            if not self.running or self._last_good is None:
                return

            with ui.live_dashboard(_render, refresh_per_second=2) as handle:
                while self.running:
                    try:
                        handle.refresh()
                    except KeyboardInterrupt:
                        raise
                    except Exception as e:
                        print(f"Error in monitoring loop: {e}")
                        time.sleep(5)  # Brief pause before retry
                        continue

                    # Sleep with interruption check
                    for _ in range(interval):
                        if not self.running:
                            break
                        time.sleep(1)
        except KeyboardInterrupt:
            if self._last_good:
                print("\n[MONITORING STOPPED BY USER - Final Status Shown Above]")
            else:
                print("\nMonitoring stopped by user (no status to display).")

    def _run_continuous_monitoring_legacy(self, interval: int):
        """Legacy continuous monitoring loop (ui facade unavailable).

        Same control flow as before, minus the screen-clear (which lived in the
        now-clearless legacy dashboard renderer)."""
        last_good_status = None

        try:
            while self.running:
                try:
                    status = self.get_system_status()
                    self.print_status_dashboard(status)
                    # Only update last_good_status if we successfully printed
                    last_good_status = status
                    self._last_good = status

                    # Sleep with interruption check
                    for _ in range(interval):
                        if not self.running:
                            break
                        time.sleep(1)

                except KeyboardInterrupt:
                    # Re-raise to be caught by outer try-except
                    raise
                except Exception as e:
                    print(f"Error in monitoring loop: {e}")
                    time.sleep(5)  # Brief pause before retry

        except KeyboardInterrupt:
            # Clear any partial output and display the last good status
            print("\n" * 3)  # Add some space
            if last_good_status:
                self.print_status_dashboard(last_good_status)
                print("\n[MONITORING STOPPED BY USER - Final Status Shown Above]")
            else:
                print("\nMonitoring stopped by user (no status to display).")
        
    def generate_detailed_report(self, output_file: str = None) -> Dict[str, any]:
        """Generate detailed system report."""
        print("Generating detailed system report...")
        
        report = {
            'generated_at': datetime.now().isoformat(),
            'system_status': self.get_system_status(),
            'material_details': {},
            'error_analysis': {},
            'recommendations': []
        }
        
        # Get detailed material information
        try:
            materials = self.db.get_materials_by_status('active')
            for material in materials:
                mat_id = material['material_id']
                
                # Get calculations for this material (its runs, not its machine-learned pre-screens)
                from mace.core.screen_rows import runs
                calcs = runs(self.db.get_calculations_by_status(material_id=mat_id))
                
                material_info = {
                    'formula': material['formula'],
                    'created_at': material['created_at'],
                    'total_calculations': len(calcs),
                    'by_status': Counter(c['status'] for c in calcs),
                    'by_type': Counter(c['calc_type'] for c in calcs),
                    'last_activity': max((c.get('completed_at', c.get('created_at', '')) 
                                        for c in calcs), default=None)
                }
                
                report['material_details'][mat_id] = material_info
                
        except Exception as e:
            report['material_details'] = {'error': str(e)}
            
        # Get detailed error analysis
        try:
            if self.error_detector:
                error_report = self.error_detector.generate_error_report(days_back=7)
                report['error_analysis'] = error_report
            else:
                report['error_analysis'] = {'error': 'Error detector not available'}
        except Exception as e:
            report['error_analysis'] = {'error': str(e)}
            
        # Generate recommendations
        report['recommendations'] = self._generate_recommendations(report)
        
        # Save report if output file specified
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            print(f"Detailed report saved to {output_file}")
            
        return report
        
    # (part of the status, words of the issue, the advice): an issue's first match gives its advice
    _ADVICE = (
        ('database', 'Large database size', "Consider running database cleanup to remove old failed calculations"),
        ('database', 'not updated', "Check if material tracking is running properly"),
        ('queue', 'pending jobs', "Check cluster resources and job scheduling policies"),
        ('queue', 'failed jobs', "Investigate common failure causes and implement error recovery"),
        ('files', 'integrity issues', "Run file integrity checks and repair corrupted files"),
        ('files', 'file size', "Implement automated file cleanup and archival"),
        ('files', 'organization', "Use file manager tools to reorganize calculation files"),
        ('errors', 'error rate', "Review and optimize default calculation settings"),
        ('errors', 'critical errors', "Address critical system errors immediately"),
        ('errors', 'Increasing error', "Monitor trending errors and implement proactive fixes"),
        ('performance', 'success rate', "Implement better error recovery and job retry mechanisms"),
        ('performance', 'job time', "Optimize calculation settings for better performance"),
        ('performance', 'throughput', "Consider increasing job submission rate or parallelization"),
    )

    def _generate_recommendations(self, report: Dict[str, any]) -> List[str]:
        """The advice for each issue the status found, with that issue in parentheses; none without one."""
        recommendations = []
        status = report['system_status']
        for part in ('database', 'queue', 'files', 'errors', 'performance'):
            sub = status.get(part) or {}
            if sub.get('status') == 'healthy':
                continue
            for issue in sub.get('issues') or []:
                advice = next((a for p, key, a in self._ADVICE if p == part and key in issue), None)
                if advice:
                    recommendations.append(f"{advice} ({issue})")
        return recommendations

    def report_lines(self, report: Dict[str, any]) -> List[str]:
        """The report as text: the dashboard's rows, the overall state, and the recommendations with their
        causes (only when there is one)."""
        rows, overall, subtitle = self._dashboard_rows(report['system_status'])
        width = max(len(r.subsystem) for r in rows)
        lines = [f"{DASHBOARD_TITLE} ({subtitle})"]
        lines += [f"  {r.subsystem:<{width}}  {r.detail}" for r in rows]
        lines.append(f"Overall: {overall}")
        if report.get('recommendations'):
            lines.append("Recommendations:")
            lines += [f"  - {rec}" for rec in report['recommendations']]
        return lines
        
    def check_database_connectivity(self) -> bool:
        """Quick database connectivity check."""
        try:
            stats = self.db.get_database_stats()
            return True
        except:
            return False
            
    def get_quick_stats(self) -> Dict[str, any]:
        """Get quick statistics for command-line display."""
        stats = {}
        
        try:
            db_stats = self.db.get_database_stats()
            stats['materials'] = db_stats.get('total_materials', 0)
            stats['calculations'] = sum(db_stats.get('calculations_by_status', {}).values())
            stats['db_size_mb'] = db_stats.get('db_size_mb', 0)
        except:
            stats['materials'] = 'N/A'
            stats['calculations'] = 'N/A' 
            stats['db_size_mb'] = 'N/A'
            
        try:
            other = _other_queue()
            if other is not None:
                # another job scheduler than SLURM (MACE's local queue, PBS): its own list of the user's jobs
                stats['queue_jobs'] = len(other[1]) if other[1] is not None else 'N/A'
                return stats
            # The jobs SLURM counts against the submit limit, as mace queue status
            # counts them (every partition, each array task)
            from mace.queue import budget
            from mace.queue.slurm_ids import slurm_env
            snap = budget.squeue_snapshot(slurm_env())
            stats['queue_jobs'] = snap.count() if snap is not None else 'N/A'
        except:
            stats['queue_jobs'] = 'N/A'
            
        return stats


def _other_queue():
    """(the site's job scheduler backend, the user's jobs or None when they cannot be read) when it is not SLURM,
    else None (mace.submission.scheduler; under slurm the squeue reads above run as before)."""
    from mace.submission import scheduler
    try:
        backend = scheduler.for_site()
    except scheduler.SchedulerUnavailable:
        return None
    if backend.name == "slurm":
        return None
    from mace.queue.slurm_ids import slurm_env
    try:
        res = subprocess.run(backend.own_jobs_argv(os.environ.get('USER', 'unknown'), '%i,%T,%S,%j'),
                             capture_output=True, text=True, timeout=30, env=slurm_env())
    except (OSError, subprocess.SubprocessError):
        return backend, None
    return backend, (backend.parse_own_jobs(res.stdout) if res.returncode == 0 else None)


def main():
    """Main CLI function."""
    from mace.utils import helpfmt
    parser = helpfmt.parser("monitor", "Monitor materials and jobs")
    parser.add_argument("--base-dir", default=".", help="Base directory for monitoring")
    parser.add_argument("--db", dest="db_path", metavar="PATH", default=None,       # None: none named
                        help="Path to materials database (default: materials.db)")
    parser.add_argument("--db-path", dest="db_path", help=argparse.SUPPRESS)   # the older spelling
    parser.add_argument("--action", choices=['dashboard', 'status', 'report', 'stats'], 
                       default='dashboard', help="Monitoring action to perform")
    parser.add_argument("--interval", type=int, default=30, 
                       help="Refresh interval for dashboard (seconds)")
    parser.add_argument("--output", help="Output file for reports")
    parser.add_argument("--no-context", action="store_true", 
                       help="Disable workflow context detection")
    parser.add_argument("--workflow-id", help="Specific workflow ID to monitor")
    
    args = parser.parse_args()
    # a database named here is the one read, never the folder's workflow database
    named = args.db_path is not None
    if named:
        from mace.workflow.context import named_database_note
        note = named_database_note(args.db_path)
        if note:
            print(note)
    else:
        args.db_path = "materials.db"

    # Try to detect or activate workflow context
    if not args.no_context and not named and not get_current_context():
        # Look for workflow contexts in current directory
        cwd = Path.cwd()
        context_dirs = list(cwd.glob(".mace_context_*"))
        
        if args.workflow_id:
            # Look for specific workflow
            target_dir = cwd / f".mace_context_{args.workflow_id}"
            if target_dir.exists():
                context_dirs = [target_dir]
            else:
                print(f"Error: Workflow context '{args.workflow_id}' not found")
                sys.exit(1)
        
        if len(context_dirs) == 1:
            # Single context found, activate it
            context_dir = context_dirs[0]
            workflow_id = context_dir.name.replace(".mace_context_", "")
            print(f"Found workflow context: {workflow_id}")
            
            # Activate the context
            ctx = WorkflowContext(workflow_id, base_dir=str(cwd))
            ctx.activate()
            
        elif len(context_dirs) > 1:
            # Multiple contexts found, ask user to choose
            print("Multiple workflow contexts found:")
            for i, ctx_dir in enumerate(context_dirs):
                wf_id = ctx_dir.name.replace(".mace_context_", "")
                print(f"  {i+1}. {wf_id}")
            
            choice = input("Select workflow to monitor (number): ").strip()
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(context_dirs):
                    context_dir = context_dirs[idx]
                    workflow_id = context_dir.name.replace(".mace_context_", "")
                    ctx = WorkflowContext(workflow_id, base_dir=str(cwd))
                    ctx.activate()
                else:
                    print("Invalid selection")
                    sys.exit(1)
            except ValueError:
                print("Invalid input")
                sys.exit(1)
    
    # Create monitor
    monitor = MaterialMonitor(args.base_dir, args.db_path, use_context=not (args.no_context or named))
    
    # Check database connectivity first
    if not monitor.check_database_connectivity():
        print("Warning: Cannot connect to database. Some features may not work.")
        
    if args.action == 'dashboard':
        monitor.run_continuous_monitoring(args.interval)
        
    elif args.action == 'status':
        status = monitor.get_system_status()
        monitor.print_status_dashboard(status)
        
    elif args.action == 'report':
        # a file only when one is named (--output FILE, JSON); the summary as text
        report = monitor.generate_detailed_report(args.output)
        for line in monitor.report_lines(report):
            print(ui.wrap(line, 4) if UI_AVAILABLE else line)

    elif args.action == 'stats':
        stats = monitor.get_quick_stats()
        size = stats['db_size_mb']
        print("Quick Statistics:")
        print(f"  Materials: {stats['materials']}")
        print(f"  Calculations: {stats['calculations']}")
        print(f"  Database size: {size:.1f} MB" if isinstance(size, (int, float)) else f"  Database size: {size}")
        print(f"  Queue jobs: {stats['queue_jobs']}")


if __name__ == "__main__":
    main()