#!/usr/bin/env python3
"""
Material Database System for CRYSTAL Workflow Tracking
------------------------------------------------------
SQLite-based database with ASE integration for comprehensive material tracking.
Designed to work with existing CRYSTAL workflow scripts.

Author: Based on implementation plan for material tracking system
"""

import sqlite3
import json
import os
import sys
import threading
import importlib.util
from datetime import datetime, timedelta
from pathlib import Path
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple, Any
import tempfile
import shutil

from . import dbsafety        # the SQLite journal/lock/backup policy (stdlib only)
from mace.utils import links
from mace.utils import property_keys  # the key registry and the old-name aliases (stdlib only)

# The status stored in the database for a canceled job. The value keeps its
# original spelling because existing databases already hold it.
STATUS_CANCELED_DB = "cancelled"  # british-ok: stored database value

# ASE integration for structure storage. ase.db (with ase.io and scipy, about
# 0.2 s) is imported when a database first uses its structure store; the
# availability check below imports only the light ase package.
try:
    if importlib.util.find_spec("ase.db") is None:
        raise ImportError("No module named 'ase.db'")
    from ase import Atoms
    HAS_ASE = True
except (ImportError, ValueError):
    HAS_ASE = False
    # a warning, so stderr: stdout may be a JSON stream (--progress-json, --dry-run --json)
    print("Warning: ASE not available. Structure storage will be limited.", file=sys.stderr)

# MaterialDatabase._ase_db before its first use: connect then
_ASE_PENDING = object()


def _ase_connect(path: str):
    """ase.db.connect(path), imported on first use. None, with the warning above (once), when
    ase.db cannot be imported although the availability check passed (a broken install)."""
    global HAS_ASE
    try:
        from ase.db import connect
    except ImportError:
        if HAS_ASE:
            HAS_ASE = False
            print("Warning: ASE not available. Structure storage will be limited.", file=sys.stderr)
        return None
    return connect(path)


def __getattr__(name):
    # ase_connect stays importable from this module for outside code, without
    # importing ase.db when the module is imported
    if name == "ase_connect" and HAS_ASE:
        from ase.db import connect
        return connect
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# seconds MaterialDatabase.resolve_material_id trusts that a database has no material_aliases table
ALIAS_RECHECK_S = 2.0


class MergeRefused(ValueError):
    """A merge the user named that cannot be done (``MaterialDatabase.merge_material``): one sentence, nothing
    written."""


# merge_material's refusals (``mace database --action merge-materials --from ID --into ID``)
MERGE_NO_MATERIAL = "there is no material {id} in this database"
MERGE_SAME = "--from and --into name one material ({id})"
MERGE_LOOP = "{into} already stands for {source} (an earlier merge): {source} cannot be merged into it"
MERGE_NO_CALC = "there is no calculation {calc} in this database"
MERGE_NOT_FROM = "calculation {calc} belongs to {owner}, not to {source}"
MERGE_CLASH = ("{source} and {into} both store {names} without a calculation: nothing was merged (export or "
               "delete one of them first)")
# metadata_json keys a material's structure gives it: not kept when merge_material sets its formula from other runs
MERGE_DERIVED_META = ("cell_formula", "formula_source", "symmetry", "periodicity")
# what to do about a material merge_material left without a formula (its runs store no structure)
MERGE_EXTRACT_AGAIN = "mace analyze --extract-properties on its outputs reads it again"

# PRAGMA user_version of the schema this MACE writes: 1 = the 1.1.6
# properties schema (unique (material, calculation, property) rows, an index
# on calc_id, the property_blobs side table)
SCHEMA_VERSION = 1

# The 1.1.7 additions (contracts/QE.md Q17, DB_ARRAYS.md §5), added by
# _migrate_117 to every database without changing user_version: the code of
# each run and its method, appended to calculations in this order (a row
# written earlier reads code 'crystal' through the default) ...
CALC_COLUMNS_117 = (
    ("code", "TEXT DEFAULT 'crystal'"),
    ("code_version", "TEXT"),
    ("method_json", "TEXT"),
    ("method_fingerprint", "TEXT"),
    ("geometry_source_calc_id", "TEXT"),
    ("flags_json", "TEXT"),
)
# ... and the table of stored arrays (empty until MACE writes arrays), one
# row per (material, calculation, property)
PROPERTY_ARRAYS_DDL = (
    "CREATE TABLE IF NOT EXISTS property_arrays ("
    "array_id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "material_id TEXT NOT NULL, calc_id TEXT, property_name TEXT NOT NULL, "
    "dtype TEXT, shape TEXT, codec TEXT, precision TEXT, bound TEXT, sha256 TEXT, data BLOB NOT NULL)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_property_arrays_key "
    "ON property_arrays (material_id, ifnull(calc_id, ''), property_name)",
)



#: the sentence for a file that is not a materials database: the GUI routes' words (``gui/db_routes._db`` and
#: the other routes that refuse such a file), the CLI's and MCP's (F456-96)
NOT_A_DATABASE = "{} is not a MACE materials database"


class NotAMaterialsDatabase(sqlite3.DatabaseError):
    """The file at a database path is not an SQLite file (F456-96): ``NOT_A_DATABASE`` with its name."""

    def __init__(self, path):
        super().__init__(NOT_A_DATABASE.format(Path(str(path)).name))

class MaterialDatabase:
    """
    Thread-safe database for tracking CRYSTAL calculations and materials.
    
    Combines SQLite for structured data with ASE database for atomic structures.
    Handles concurrent access from multiple queue manager instances.
    """
    
    def __init__(self, db_path: str = "materials.db", ase_db_path: str = "structures.db", auto_initialize: bool = True):
        self._given_path = str(db_path)     # the path as the caller wrote it, for the schema line
        self.db_path = links.in_folder(db_path)      # (a link there stays one: mace.queue.trust)
        self.ase_db_path = Path(ase_db_path).resolve()
        self.lock = threading.RLock()
        self._initialized = False
        
        # Only initialize if auto_initialize is True
        if auto_initialize:
            self._initialize_database()
            
            # Initialize ASE database if available
            if HAS_ASE:
                # a .db store connects on first use (ase_db); any other suffix now,
                # so that connect's ValueError for a bad path is raised here
                if os.path.splitext(str(self.ase_db_path))[1] == ".db":
                    self._ase_db = _ASE_PENDING
                else:
                    self._ase_db = _ase_connect(str(self.ase_db_path))
            else:
                self._ase_db = None
        else:
            self._ase_db = None

    @classmethod
    def open_existing(cls, path, ase_db_path=None) -> "MaterialDatabase":
        """The materials database at ``path``, which must exist: ``FileNotFoundError`` when ``path`` is not a file,
        and then neither file is created. ``ase_db_path`` None means the ``structures.db`` beside ``path`` (not in
        the working folder). An older schema is updated as on every open, with its one line."""
        if not Path(path).is_file():
            import errno
            raise FileNotFoundError(errno.ENOENT, "no materials database", str(path))
        if ase_db_path is None:
            ase_db_path = Path(path).resolve().parent / "structures.db"
        return cls(str(path), str(ase_db_path))

    @property
    def ase_db(self):
        """The ASE structure database (None without ase), connected on first use."""
        # connecting late gives the same object as at construction: ase_db_path is
        # absolute and only __init__ assigns it
        if self._ase_db is _ASE_PENDING:
            with self.lock:
                if self._ase_db is _ASE_PENDING:
                    self._ase_db = _ase_connect(str(self.ase_db_path))
        return self._ase_db

    @ase_db.setter
    def ase_db(self, value):
        self._ase_db = value
            
    def _ensure_initialized(self):
        """Ensure database is initialized before use."""
        if not self._initialized:
            self._initialize_database()
            if HAS_ASE and self._ase_db is None:
                if os.path.splitext(str(self.ase_db_path))[1] == ".db":
                    self._ase_db = _ASE_PENDING
                else:
                    self._ase_db = _ase_connect(str(self.ase_db_path))
            self._initialized = True
            
    def _initialize_database(self):
        """Create database tables if they don't exist."""
        self._initialized = True
        # a file this open creates gets the current schema and says nothing about columns (U-302)
        try:
            self._existed = self.db_path.stat().st_size > 0
        except OSError:
            self._existed = False
        from mace.queue import trust
        if not self._existed:
            trust.make(self.db_path)      # MACE continues the jobs of a database the user's own MACE made
        with self._get_connection() as conn:
            conn.executescript("""
                -- Materials table: Core material information
                CREATE TABLE IF NOT EXISTS materials (
                    material_id TEXT PRIMARY KEY,
                    formula TEXT NOT NULL,
                    space_group INTEGER,
                    dimensionality TEXT DEFAULT 'CRYSTAL',  -- CRYSTAL, SLAB, POLYMER, MOLECULE
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    source_type TEXT,  -- cif, d12, manual
                    source_file TEXT,
                    status TEXT DEFAULT 'active',  -- active, archived, error
                    metadata_json TEXT,  -- Flexible JSON storage for additional data
                    notes TEXT
                );
                
                -- Calculations table: Individual calculation tracking
                CREATE TABLE IF NOT EXISTS calculations (
                    calc_id TEXT PRIMARY KEY,
                    material_id TEXT NOT NULL,
                    calc_type TEXT NOT NULL,  -- OPT, SP, BAND, DOSS, FREQ, TRANSPORT
                    calc_subtype TEXT,  -- e.g., for different functionals
                    status TEXT DEFAULT 'pending',  -- pending, submitted, running, completed, failed, cancelled
                    priority INTEGER DEFAULT 0,
                    
                    -- SLURM integration
                    slurm_job_id TEXT UNIQUE,
                    slurm_state TEXT,  -- PENDING, RUNNING, COMPLETED, FAILED, CANCELLED, TIMEOUT
                    
                    -- Timing information
                    created_at TEXT NOT NULL,
                    submitted_at TEXT,
                    started_at TEXT,
                    completed_at TEXT,
                    
                    -- File tracking
                    input_file TEXT,
                    output_file TEXT,
                    job_script TEXT,
                    work_dir TEXT,
                    
                    -- Calculation settings
                    settings_json TEXT,  -- JSON blob for calculation parameters
                    
                    -- Results and errors
                    exit_code INTEGER,
                    error_type TEXT,
                    error_message TEXT,
                    recovery_attempts INTEGER DEFAULT 0,  -- Number of recovery attempts
                    completion_type TEXT DEFAULT 'first_try',  -- first_try, recovered, manual
                    
                    -- Dependencies
                    prerequisite_calc_id TEXT,  -- Which calculation this depends on
                    
                    FOREIGN KEY (material_id) REFERENCES materials (material_id),
                    FOREIGN KEY (prerequisite_calc_id) REFERENCES calculations (calc_id)
                );
                
                -- Properties table: Extracted material properties
                CREATE TABLE IF NOT EXISTS properties (
                    property_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    material_id TEXT NOT NULL,
                    calc_id TEXT,  -- Which calculation produced this property
                    property_category TEXT NOT NULL,  -- electronic, structural, thermodynamic
                    property_name TEXT NOT NULL,  -- band_gap, work_function, lattice_a, etc.
                    property_value REAL,
                    property_value_text TEXT,  -- For non-numeric properties
                    property_unit TEXT,
                    confidence REAL,  -- unused (always NULL); kept so MACE 1.1.5 and earlier can read the database
                    extracted_at TEXT NOT NULL,
                    extractor_script TEXT,  -- Which script extracted this property
                    
                    FOREIGN KEY (material_id) REFERENCES materials (material_id),
                    FOREIGN KEY (calc_id) REFERENCES calculations (calc_id)
                );
                
                -- Large JSON properties (neighbor tables, overlap populations,
                -- processed population analysis: property_keys.BLOB_KEYS), kept
                -- out of the properties table so its scans stay small (1.1.6)
                CREATE TABLE IF NOT EXISTS property_blobs (
                    blob_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    material_id TEXT NOT NULL,
                    calc_id TEXT,
                    property_category TEXT NOT NULL,
                    property_name TEXT NOT NULL,
                    property_value_text TEXT,
                    property_unit TEXT,
                    extracted_at TEXT NOT NULL,
                    extractor_script TEXT,

                    FOREIGN KEY (material_id) REFERENCES materials (material_id),
                    FOREIGN KEY (calc_id) REFERENCES calculations (calc_id)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_property_blobs_key
                    ON property_blobs (material_id, ifnull(calc_id, ''), property_name);
                CREATE INDEX IF NOT EXISTS idx_property_blobs_calc ON property_blobs (calc_id);
                
                -- Files table: Track all files associated with calculations
                CREATE TABLE IF NOT EXISTS files (
                    file_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    calc_id TEXT NOT NULL,
                    file_type TEXT NOT NULL,  -- input, output, log, property, plot
                    file_name TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_size INTEGER,
                    created_at TEXT NOT NULL,
                    checksum TEXT,  -- For integrity checking
                    
                    FOREIGN KEY (calc_id) REFERENCES calculations (calc_id)
                );
                
                -- Workflow templates for common calculation sequences
                CREATE TABLE IF NOT EXISTS workflow_templates (
                    template_id TEXT PRIMARY KEY,
                    template_name TEXT NOT NULL,
                    description TEXT,
                    workflow_steps_json TEXT NOT NULL,  -- JSON array of calculation types and settings
                    created_at TEXT NOT NULL
                );
                
                -- Workflow instances: Track progress through calculation sequences
                CREATE TABLE IF NOT EXISTS workflow_instances (
                    instance_id TEXT PRIMARY KEY,
                    material_id TEXT NOT NULL,
                    template_id TEXT,  -- Optional: NULL for runtime workflows
                    status TEXT DEFAULT 'active',  -- active, completed, failed, paused
                    current_step INTEGER DEFAULT 0,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    workflow_config_json TEXT,  -- Full workflow configuration JSON
                    workflow_scripts_json TEXT,  -- Generated SLURM scripts and metadata
                    
                    FOREIGN KEY (material_id) REFERENCES materials (material_id),
                    FOREIGN KEY (template_id) REFERENCES workflow_templates (template_id)
                );
                
                -- Workflow states: Independent workflow state tracking
                CREATE TABLE IF NOT EXISTS workflow_states (
                    workflow_id TEXT PRIMARY KEY,
                    material_id TEXT NOT NULL,
                    planned_sequence TEXT NOT NULL,  -- JSON array of planned steps
                    completed_steps TEXT NOT NULL,   -- JSON array of completed steps
                    failed_steps TEXT,               -- JSON array of failed steps
                    current_step INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'active',    -- active, completed, failed, paused
                    last_updated TEXT NOT NULL,
                    error_count INTEGER DEFAULT 0,
                    recovery_count INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    notes TEXT,
                    
                    FOREIGN KEY (material_id) REFERENCES materials (material_id)
                );
                
                -- Create indexes for performance
                CREATE INDEX IF NOT EXISTS idx_materials_formula ON materials (formula);
                CREATE INDEX IF NOT EXISTS idx_materials_status ON materials (status);
                CREATE INDEX IF NOT EXISTS idx_calculations_material ON calculations (material_id);
                CREATE INDEX IF NOT EXISTS idx_calculations_status ON calculations (status);
                CREATE INDEX IF NOT EXISTS idx_calculations_type ON calculations (calc_type);
                CREATE INDEX IF NOT EXISTS idx_calculations_slurm ON calculations (slurm_job_id);
                CREATE INDEX IF NOT EXISTS idx_properties_material ON properties (material_id);
                CREATE INDEX IF NOT EXISTS idx_properties_name ON properties (property_name);
                CREATE INDEX IF NOT EXISTS idx_files_calc ON files (calc_id);
                CREATE INDEX IF NOT EXISTS idx_workflow_states_material ON workflow_states (material_id);
                CREATE INDEX IF NOT EXISTS idx_workflow_states_status ON workflow_states (status);
            """)
            
            # Apply any necessary migrations
            self._apply_migrations()
            
    def _apply_migrations(self):
        """Apply database schema migrations for existing databases."""
        with self._get_connection() as conn:
            # Check if recovery_attempts column exists in calculations table
            cursor = conn.execute("PRAGMA table_info(calculations)")
            calc_columns = [row[1] for row in cursor.fetchall()]
            
            # one line for a schema change of a file that existed (U-303); a file this open created gets the
            # columns its creation schema lacks (input_settings_json) and says nothing
            changed = False
            if 'recovery_attempts' not in calc_columns:
                changed = True
                conn.execute("ALTER TABLE calculations ADD COLUMN recovery_attempts INTEGER DEFAULT 0")
                
            if 'completion_type' not in calc_columns:
                changed = True
                conn.execute("ALTER TABLE calculations ADD COLUMN completion_type TEXT DEFAULT 'first_try'")
            
            if 'input_settings_json' not in calc_columns:
                changed = True
                conn.execute("ALTER TABLE calculations ADD COLUMN input_settings_json TEXT")
            
            # Check if workflow config columns exist in workflow_instances table
            cursor = conn.execute("PRAGMA table_info(workflow_instances)")
            workflow_columns = [row[1] for row in cursor.fetchall()]
            
            if 'workflow_config_json' not in workflow_columns:
                changed = True
                conn.execute("ALTER TABLE workflow_instances ADD COLUMN workflow_config_json TEXT")
                
            if 'workflow_scripts_json' not in workflow_columns:
                changed = True
                conn.execute("ALTER TABLE workflow_instances ADD COLUMN workflow_scripts_json TEXT")

            version = conn.execute("PRAGMA user_version").fetchone()[0]
        self._schema_backup = None
        if version < SCHEMA_VERSION:
            changed = self._migrate_properties_116() or changed
        changed = self._migrate_117() or changed
        if changed and getattr(self, '_existed', True):
            backup = self._schema_backup
            print(f"{self._given_path}: updated to the current schema"
                  + (f"; a copy as it was is {backup}" if backup else ""), file=sys.stderr)
        from mace.queue import trust
        trust.mark(self.db_path)

    def _missing_117(self, conn) -> bool:
        """Whether any 1.1.7 column, the property_arrays table or its index is absent."""
        have = {row[1] for row in conn.execute("PRAGMA table_info(calculations)")}
        if any(name not in have for name, _ in CALC_COLUMNS_117):
            return True
        found = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE name IN ('property_arrays', 'idx_property_arrays_key')")}
        return len(found) < 2

    def _migrate_117(self) -> bool:
        """The 1.1.7 schema on any database: the six run columns of
        calculations (CALC_COLUMNS_117) and the empty property_arrays table
        with its unique index. Additive (no row is rewritten, so no backup),
        silent, and PRAGMA user_version stays SCHEMA_VERSION, so MACE 1.1.6
        still opens the file. An up-to-date file is only read; otherwise one
        transaction under the write lock looks the columns up again and adds
        what is missing, so two processes opening an old file add them once.
        A read-only file is read as it is (its rows read as CRYSTAL rows,
        core.run.code_of). Returns whether it changed the file."""
        with self._get_connection() as conn:
            if not self._missing_117(conn):
                return False
        try:
            with self.transaction() as conn:
                if not self._missing_117(conn):
                    return False  # another process did it meanwhile
                have = {row[1] for row in conn.execute("PRAGMA table_info(calculations)")}
                for name, decl in CALC_COLUMNS_117:
                    if name not in have:
                        conn.execute(f"ALTER TABLE calculations ADD COLUMN {name} {decl}")
                for statement in PROPERTY_ARRAYS_DDL:
                    conn.execute(statement)
        except sqlite3.OperationalError as e:
            if "readonly" not in str(e):
                raise
            return False
        return True

    def _migrate_properties_116(self) -> bool:
        """The 1.1.6 properties schema on a database an earlier MACE built:
        one row per (material, calculation, property) - duplicates removed,
        the newest row kept - enforced by a unique index, an index on
        calc_id, and the large JSON properties (property_keys.BLOB_KEYS)
        moved to the property_blobs table. A database with properties is
        first backed up beside itself (<name>_pre116_backup_<time>.db, never
        pruned); if the backup fails nothing is changed and MACE works on
        without the new indexes, trying again next time. Idempotent (PRAGMA
        user_version records it), and done in one transaction under the
        write lock, as every write is. Returns whether it ran."""
        blob_names = sorted(property_keys.BLOB_KEYS)
        marks = ','.join('?' * len(blob_names))
        with self._get_connection() as conn:
            if conn.execute("PRAGMA user_version").fetchone()[0] >= SCHEMA_VERSION:
                return False
        # the backup is taken inside the migration's write transaction: a
        # process opening the database at the same time waits for it here and
        # then finds it migrated, rather than writing a full backup of its own
        # (readers go on meanwhile; the database cannot change under the copy)
        with self.transaction() as conn:
            if conn.execute("PRAGMA user_version").fetchone()[0] >= SCHEMA_VERSION:
                return False  # another process did it meanwhile
            has_rows = conn.execute("SELECT EXISTS (SELECT 1 FROM properties)").fetchone()[0]
            if has_rows:
                try:
                    backup = dbsafety.snapshot_backup(self.db_path, self.db_path.parent,
                                                      f"{self.db_path.stem}_pre116_backup")
                except Exception as e:
                    print(f"{self.db_path.name}: not updated to the MACE 1.1.6 schema, as its backup "
                          f"failed ({e}); it is tried again the next time MACE opens it", file=sys.stderr)
                    return False
                print(f"{self.db_path.name}: updating to the MACE 1.1.6 schema; a copy of it as it was "
                      f"is {backup}", file=sys.stderr)
                self._schema_backup = backup
            # one row per (material, calculation, property): the newest
            # (extracted_at, then the higher row id) of a duplicate set. One
            # pass over the table: a correlated EXISTS was quadratic in the
            # rows of each property name (90 s for 215 k rows).
            dropped = conn.execute("""
                DELETE FROM properties WHERE property_id IN (
                    SELECT property_id FROM (
                        SELECT property_id, ROW_NUMBER() OVER (
                            PARTITION BY material_id, ifnull(calc_id, ''), property_name
                            ORDER BY ifnull(extracted_at, '') DESC, property_id DESC) AS rn
                        FROM properties)
                    WHERE rn > 1)""").rowcount
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_properties_key "
                         "ON properties (material_id, ifnull(calc_id, ''), property_name)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_properties_calc ON properties (calc_id)")
            moved = conn.execute(f"""
                INSERT OR REPLACE INTO property_blobs
                    (material_id, calc_id, property_category, property_name, property_value_text,
                     property_unit, extracted_at, extractor_script)
                SELECT material_id, calc_id, property_category, property_name, property_value_text,
                       property_unit, extracted_at, extractor_script
                FROM properties WHERE property_name IN ({marks})""", blob_names).rowcount
            conn.execute(f"DELETE FROM properties WHERE property_name IN ({marks})", blob_names)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        if has_rows:
            print(f"   {dropped} duplicate property rows removed, {moved} large JSON values moved to "
                  f"property_blobs", file=sys.stderr)
        return True
            
    def _open_connection(self) -> sqlite3.Connection:
        """A configured connection (the caller holds self.lock and the write guard)."""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,  # 30 second timeout for database locks
            check_same_thread=False
        )
        conn.row_factory = sqlite3.Row  # Enable column access by name

        # Journal mode by file system (dbsafety): WAL on a local disk as
        # before, the rollback journal on a network/cluster file system
        # (WAL is not safe across nodes); busy_timeout 30 s either way
        try:
            dbsafety.configure(conn, self.db_path)
            conn.execute("PRAGMA cache_size=-64000")  # 64MB cache
        except sqlite3.DatabaseError as e:
            conn.close()
            # a file that is not SQLite (F456-96): one sentence, never a traceback
            if "file is not a database" in str(e):
                raise NotAMaterialsDatabase(self.db_path) from e
            raise
        return conn

    def _shared_connection(self):
        """The connection of the transaction() this thread is inside, or None."""
        local = getattr(self, '_tx_local', None)
        return getattr(local, 'conn', None) if local is not None else None

    @contextmanager
    def transaction(self):
        """One connection and one transaction (BEGIN IMMEDIATE ... COMMIT)
        for a block of writes, e.g. all the property rows of one output.

        Every ``_get_connection()`` this thread opens inside the block uses
        the same connection, as a SAVEPOINT: what it wrote is undone alone
        when it raises, as its own connection's rollback did, and the block
        commits once, under the same lock, write guard and lock retries as
        ``_get_connection``. An error leaving the block rolls all of it back.
        A transaction() inside another one joins it."""
        if self._shared_connection() is not None:
            with self._get_connection() as conn:
                yield conn
            return
        self._ensure_initialized()
        if getattr(self, '_tx_local', None) is None:
            self._tx_local = threading.local()
        with self.lock, dbsafety.write_guard(self.db_path):
            conn = self._open_connection()
            try:
                # nothing is done yet, so taking the write lock may be retried
                dbsafety.retry_locked(lambda: conn.execute("BEGIN IMMEDIATE"))
                self._tx_local.conn = conn
                self._tx_local.depth = 0
                yield conn
                if conn.in_transaction:
                    dbsafety.retry_locked(conn.commit)
            except BaseException:
                conn.rollback()
                raise
            finally:
                self._tx_local.conn = None
                conn.close()

    @contextmanager
    def _get_connection(self):
        """Thread-safe database connection context manager with WAL mode for concurrency."""
        shared = self._shared_connection()
        if shared is not None:
            # inside transaction(): a savepoint on its connection
            self._tx_local.depth += 1
            name = f"mace_sp_{self._tx_local.depth}"
            shared.execute(f"SAVEPOINT {name}")
            try:
                yield shared
            except BaseException:
                if shared.in_transaction:
                    shared.execute(f"ROLLBACK TO {name}")
                    shared.execute(f"RELEASE {name}")
                raise
            else:
                if shared.in_transaction:      # an explicit commit() inside already ended it
                    shared.execute(f"RELEASE {name}")
            finally:
                self._tx_local.depth -= 1
            return

        # Ensure database is initialized before connecting
        self._ensure_initialized()

        with self.lock, dbsafety.write_guard(self.db_path):
            conn = self._open_connection()

            try:
                yield conn
                # a commit is idempotent (the transaction already holds its
                # lock): retried while another process holds the database
                dbsafety.retry_locked(conn.commit)
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
                
    def create_material(self, material_id: str, formula: str, space_group: int = None,
                       dimensionality: str = 'CRYSTAL', source_type: str = None,
                       source_file: str = None, metadata: Dict = None) -> str:
        """
        Create a new material record.
        
        Args:
            material_id: Unique identifier for the material
            formula: Chemical formula
            space_group: Crystallographic space group number
            dimensionality: CRYSTAL, SLAB, POLYMER, or MOLECULE
            source_type: How the material was created (cif, d12, manual)
            source_file: Original source file path
            metadata: Additional metadata as dictionary
            
        Returns:
            material_id of the created material
        """
        now = datetime.now().isoformat()
        metadata_json = json.dumps(metadata) if metadata else None
        
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO materials (
                    material_id, formula, space_group, dimensionality,
                    created_at, updated_at, source_type, source_file, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (material_id, formula, space_group, dimensionality,
                  now, now, source_type, source_file, metadata_json))
                  
        return material_id
        
    def create_calculation(self, material_id: str, calc_type: str, calc_subtype: str = None,
                          input_file: str = None, work_dir: str = None,
                          settings: Dict = None, prerequisite_calc_id: str = None,
                          priority: int = 0) -> str:
        """
        Create a new calculation record.
        
        Args:
            material_id: Material this calculation belongs to
            calc_type: Type of calculation (OPT, SP, BAND, DOSS, etc.)
            calc_subtype: Subtype for organization (e.g., functional name)
            input_file: Path to input file (.d12)
            work_dir: Working directory for calculation
            settings: Calculation settings as dictionary
            prerequisite_calc_id: Calculation this depends on
            priority: Priority for queue scheduling
            
        Returns:
            calc_id of the created calculation

        A material with no ``source_file`` takes this calculation's input when it is a ``.d12`` or ``.cif``:
        its source file is the input of its first calculation, in creation order, that has one (F456-95).
        """
        # Generate unique calculation ID with microsecond precision to avoid collisions
        calc_id = f"{material_id}_{calc_type}_{datetime.now().strftime('%Y%m%d_%H%M%S%f')[:-3]}"
        if calc_subtype:
            calc_id += f"_{calc_subtype}"
            
        now = datetime.now().isoformat()
        settings_json = json.dumps(settings) if settings else None

        # The timestamp in calc_id only has millisecond resolution ([:-3]
        # truncates %f), so two rapid same-type creations can collide on the
        # PRIMARY KEY — uniquify with a suffix instead of raising.
        base_calc_id = calc_id
        with self._get_connection() as conn:
            for suffix in range(2, 100):
                try:
                    conn.execute("""
                        INSERT INTO calculations (
                            calc_id, material_id, calc_type, calc_subtype, priority,
                            created_at, input_file, work_dir, settings_json, prerequisite_calc_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (calc_id, material_id, calc_type, calc_subtype, priority,
                          now, input_file, work_dir, settings_json, prerequisite_calc_id))
                    break
                except sqlite3.IntegrityError:
                    calc_id = f"{base_calc_id}_{suffix}"
            else:
                raise sqlite3.IntegrityError(
                    f"could not create a unique calc_id from {base_calc_id}")
            # The material's source_file is its first calculation's deck: a material first registered from a
            # properties run (a BAND .d3 sorts before FREQ/'s .d12) had none (F456-95). Rule: a material whose
            # source_file is empty takes the input of the first of its calculations, in the order they are
            # created, whose input is a .d12 or .cif; a set source_file never moves.
            if input_file and str(input_file).lower().endswith(('.d12', '.cif')):
                conn.execute("UPDATE materials SET source_file = ? WHERE material_id = ? AND "
                             "(source_file IS NULL OR source_file = '')", (str(input_file), material_id))

        return calc_id
        
    def update_calculation_status(self, calc_id: str, status: str, slurm_job_id: str = None,
                                 slurm_state: str = None, output_file: str = None,
                                 exit_code: int = None, error_type: str = None,
                                 error_message: str = None, only_from: Optional[Sequence[str]] = None):
        """
        Update calculation status and related information.
        
        Args:
            calc_id: Calculation to update
            status: New status (pending, submitted, running, completed, failed, or
                STATUS_CANCELED_DB for a canceled job)
            slurm_job_id: SLURM job ID
            slurm_state: SLURM job state
            output_file: Path to output file
            exit_code: Process exit code
            error_type: Type of error if failed
            error_message: Error message details
            only_from: When given, the row is updated only while its status is
                one of these (a caller that read the row earlier passes the
                status it read, so a status another process wrote meanwhile,
                e.g. a job array task's own 'completed', is not overwritten)

        Returns:
            With ``only_from``: whether the row was updated; else None.
        """
        now = datetime.now().isoformat()
        
        # Determine which timestamp to update based on status
        timestamp_updates = []
        if status == 'submitted' and slurm_job_id:
            timestamp_updates.append(('submitted_at', now))
        elif status == 'running':
            timestamp_updates.append(('started_at', now))
        elif status in ['completed', 'failed', STATUS_CANCELED_DB]:
            timestamp_updates.append(('completed_at', now))
            
        with self._get_connection() as conn:
            # Build dynamic update query
            update_fields = ['status = ?']
            update_values = [status]
            
            if slurm_job_id:
                # Only update slurm_job_id if it's not already set to avoid UNIQUE constraint violations
                cursor = conn.execute('SELECT slurm_job_id FROM calculations WHERE calc_id = ?', (calc_id,))
                current_row = cursor.fetchone()
                if current_row and not current_row[0]:  # Only if current slurm_job_id is NULL
                    update_fields.append('slurm_job_id = ?')
                    update_values.append(slurm_job_id)
                
            if slurm_state:
                update_fields.append('slurm_state = ?')
                update_values.append(slurm_state)
                
            if output_file:
                update_fields.append('output_file = ?')
                update_values.append(output_file)
                
            if exit_code is not None:
                update_fields.append('exit_code = ?')
                update_values.append(exit_code)
                
            if error_type:
                update_fields.append('error_type = ?')
                update_values.append(error_type)
                
            if error_message:
                update_fields.append('error_message = ?')
                update_values.append(error_message)
                
            # Add timestamp updates
            for field, value in timestamp_updates:
                update_fields.append(f'{field} = ?')
                update_values.append(value)
                
            update_values.append(calc_id)
            
            query = f"UPDATE calculations SET {', '.join(update_fields)} WHERE calc_id = ?"
            if only_from is not None:
                only_from = list(only_from)
                query += f" AND status IN ({', '.join('?' * len(only_from))})"
                update_values.extend(only_from)
            changed = conn.execute(query, update_values).rowcount
        return changed > 0 if only_from is not None else None
            
    def update_calculation_settings(self, calc_id: str, settings: Dict[str, Any], merge: bool = False):
        """Update calculation settings."""
        if merge:
            # Get existing settings and merge with new ones
            existing_calc = self.get_calculation(calc_id)
            if existing_calc and existing_calc.get('settings_json'):
                try:
                    existing_settings = json.loads(existing_calc['settings_json'])
                    merged_settings = existing_settings.copy()
                    merged_settings.update(settings)
                    settings = merged_settings
                except json.JSONDecodeError:
                    # If existing settings are invalid JSON, just use new settings
                    pass
        
        settings_json = json.dumps(settings)
        
        with self._get_connection() as conn:
            conn.execute(
                "UPDATE calculations SET settings_json = ? WHERE calc_id = ?",
                (settings_json, calc_id)
            )
            
    def update_array_rows(self, rows: List[Dict[str, Any]]):
        """Record the tasks of a job array submission, all rows in one
        transaction: slurm_job_id (A_T, only where none is set yet),
        job_script, settings.slurm_array, submitted_at, and status
        'submitted' unless the row has already moved on."""
        now = datetime.now().isoformat()
        with self._get_connection() as conn:
            for r in rows:
                cur = conn.execute(
                    "SELECT status, settings_json FROM calculations WHERE calc_id = ?",
                    (r['calc_id'],)).fetchone()
                if cur is None:
                    raise KeyError(f"no calculation {r['calc_id']}")
                try:
                    settings = json.loads(cur['settings_json'] or '{}')
                except (json.JSONDecodeError, TypeError):
                    settings = {}
                settings['slurm_array'] = r['slurm_array']
                status = cur['status'] if cur['status'] not in (None, '', 'pending') \
                    else 'submitted'
                conn.execute(
                    "UPDATE calculations SET status = ?, "
                    "slurm_job_id = COALESCE(slurm_job_id, ?), job_script = ?, "
                    "settings_json = ?, submitted_at = ?, "
                    "output_file = COALESCE(?, output_file) WHERE calc_id = ?",
                    (status, r['slurm_job_id'], r.get('job_script'), json.dumps(settings),
                     now, r.get('output_file'), r['calc_id']))

    def store_run_columns(self, calc_id: str, **columns) -> None:
        """Set some of the six 1.1.7 run columns (CALC_COLUMNS_117: code,
        code_version, method_json, method_fingerprint, geometry_source_calc_id,
        flags_json) of one calculations row. Any other name raises ValueError,
        an unknown calc_id KeyError; inside transaction() it joins the block."""
        names = [name for name, _ in CALC_COLUMNS_117]
        other = sorted(set(columns) - set(names))
        if other:
            raise ValueError(f"store_run_columns sets only {', '.join(names)}, not {', '.join(other)}")
        if not columns:
            return
        given = [name for name in names if name in columns]
        with self._get_connection() as conn:
            cursor = conn.execute(f"UPDATE calculations SET {', '.join(f'{n} = ?' for n in given)} "
                                  "WHERE calc_id = ?", [columns[n] for n in given] + [calc_id])
            if cursor.rowcount == 0:
                raise KeyError(f"no calculation {calc_id}")

    def get_calculation_by_slurm_id(self, slurm_job_id: str) -> Optional[Dict]:
        """Get calculation record by SLURM job ID."""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM calculations WHERE slurm_job_id = ?
            """, (slurm_job_id,))
            row = cursor.fetchone()
            return dict(row) if row else None
            
    def get_calculations_by_status(self, status: str = None, calc_type: str = None,
                                  material_id: str = None) -> List[Dict]:
        """Get calculations filtered by status, type, or material."""
        material_id = self.resolve_material_id(material_id)
        conditions = []
        params = []
        
        if status:
            conditions.append("status = ?")
            params.append(status)
            
        if calc_type:
            conditions.append("calc_type = ?")
            params.append(calc_type)
            
        if material_id:
            conditions.append("material_id = ?")
            params.append(material_id)
            
        where_clause = " WHERE " + " AND ".join(conditions) if conditions else ""
        
        with self._get_connection() as conn:
            cursor = conn.execute(f"""
                SELECT * FROM calculations{where_clause} ORDER BY created_at DESC
            """, params)
            return [dict(row) for row in cursor.fetchall()]
            
    def get_material(self, material_id: str) -> Optional[Dict]:
        """Get material record by ID."""
        material_id = self.resolve_material_id(material_id)
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM materials WHERE material_id = ?
            """, (material_id,))
            row = cursor.fetchone()
            if row:
                material = dict(row)
                # Parse metadata JSON
                if material['metadata_json']:
                    material['metadata'] = json.loads(material['metadata_json'])
                return material
            return None

    # The reader seam for a built material (BUILDER BK47, BK55, BK56): a save stores
    # metadata={"build": BuildRecord.to_dict(), "build_schema": 1} and, for a material
    # saved from a class, "material_class" beside it. Readers use these three methods and
    # never parse metadata_json themselves. Read-only: one SELECT each, no schema change.
    def get_build_record(self, material_id: str):
        """The ``BuildRecord`` the material was saved with, or None (no such material, or no
        ``build`` in its metadata). A build record schema other than 1 raises ValueError."""
        resolved = self.resolve_material_id(material_id)
        with self._get_connection() as conn:
            row = conn.execute("SELECT metadata_json FROM materials WHERE material_id = ?",
                               (resolved,)).fetchone()
        meta = json.loads(row[0]) if row is not None and row[0] else None
        if not isinstance(meta, dict) or meta.get("build") is None:
            return None
        schema = meta.get("build_schema", 1)
        if schema != 1:
            raise ValueError(f"material {material_id}: build record schema {schema} is newer "
                             f"than this MACE reads")
        from mace.core.structure import BuildRecord
        return BuildRecord.from_dict(meta["build"])

    def get_material_class(self, material_id: str) -> Optional[Dict[str, Any]]:
        """The class JSON of a material saved from a class (``material_class``), or None."""
        resolved = self.resolve_material_id(material_id)
        with self._get_connection() as conn:
            row = conn.execute("SELECT metadata_json FROM materials WHERE material_id = ?",
                               (resolved,)).fetchone()
        meta = json.loads(row[0]) if row is not None and row[0] else None
        return meta.get("material_class") if isinstance(meta, dict) else None

    def materials_with_class(self) -> List[Tuple[str, Dict[str, Any]]]:
        """(material_id, class JSON) of every material that carries a ``material_class``,
        ordered by material_id."""
        with self._get_connection() as conn:
            rows = conn.execute("SELECT material_id, metadata_json FROM materials "
                                "WHERE metadata_json IS NOT NULL ORDER BY material_id").fetchall()
        out = []
        for material_id, text in rows:
            meta = json.loads(text) if text else None
            if isinstance(meta, dict) and meta.get("material_class") is not None:
                out.append((material_id, meta["material_class"]))
        return out

    def resolve_material_id(self, material_id: str) -> str:
        """The material an alias stands for (``add_material_alias``), else
        ``material_id`` unchanged. The read getters call it first, so an old
        database is read by either id; writes never do. A database without the
        material_aliases table answers without a lookup: a found table is
        remembered, its absence for ALIAS_RECHECK_S seconds (another process
        may create it), so a build's many reads open no connection for it."""
        import time
        if not material_id:
            return material_id
        if not getattr(self, '_has_aliases', False) and time.monotonic() < getattr(self, '_no_aliases_until', 0.0):
            return material_id
        with self._get_connection() as conn:
            if not getattr(self, '_has_aliases', False):
                if not conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' "
                                    "AND name = 'material_aliases'").fetchone():
                    self._no_aliases_until = time.monotonic() + ALIAS_RECHECK_S
                    return material_id
                self._has_aliases = True
            try:
                row = conn.execute("SELECT material_id FROM material_aliases WHERE alias = ?",
                                   (material_id,)).fetchone()
            except sqlite3.OperationalError:     # the table's creation was rolled back
                self._has_aliases = False
                return material_id
        return row[0] if row else material_id

    def add_material_alias(self, alias: str, material_id: str, reason: str = None) -> None:
        """Record ``alias`` as another id of ``material_id``; idempotent (an
        alias already recorded keeps its first material). The material_aliases
        table is created with the first alias, so a database that never needs
        one never gets it, and PRAGMA user_version is not changed (1.1.6
        ignores the table). Joins the caller's transaction()."""
        with self._get_connection() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS material_aliases (alias TEXT PRIMARY KEY, "
                         "material_id TEXT NOT NULL REFERENCES materials(material_id), "
                         "created_at TEXT NOT NULL, reason TEXT)")
            conn.execute("INSERT OR IGNORE INTO material_aliases (alias, material_id, created_at, reason) "
                         "VALUES (?, ?, ?, ?)", (alias, material_id, datetime.now().isoformat(), reason))
        self._has_aliases = True

    def merge_materials(self, apply: bool = False) -> Dict[str, Any]:
        """The merges of materials that MACE's material-id rule now files under one material
        (``create_material_id_from_file``: a material's CPHF, ELASTIC, EOS, QHA and phonon runs, which
        earlier rules gave ids of their own, "diamond_cphf", "diamond_phonon"), and with ``apply`` the
        merges done, in one transaction: the calculations and every stored row move to the material,
        the material's row is created from the fragment's when it has none, and each old id is kept as
        an alias of it (reason "merge-materials"), so links and ``--material-id`` keep working.

        A material merges into ``to`` when every one of its calculations' files gives ``to``, its id is
        ``to`` followed only by those run words, and ``to`` holds the same structure (its formula and
        space group, where both are known). A SPOLBP chain's reference run (``<base>_spolbp_ref``) merges
        into the material the folder build files it under, its reference structure's
        (``populate_completed_jobs.spolbp_reference_material``). It is listed under ``skipped`` with the
        reason instead when rows without a calculation of both would collide, or when the files beside a
        reference run do not tell its reference structure. The property history and the material's
        versions move too (``property_history``, ``material_versions``, when the database has them); a
        version whose number ``to`` already has is renumbered after ``to``'s last one, never dropped
        (``renumbered``). Returns ``{"merges": [{"from", "to", "calculations", "rows", "creates"[,
        "renumbered": [{"from_version", "to_version"}]]}], "skipped": [{"from", "to", "reason"}],
        "applied"}``; never run by itself (``mace database --action merge-materials``)."""
        import re
        words = set(CALC_WORDS) | set(_MODULE_ID_SUFFIXES) | {"phonon"} | set(_PHONON_ID_TAILS) | set(_SPOLBP_ID_TAILS)

        def known(m, k):        # a value a build wrote (1 is its space group placeholder)
            v = m.get(k)
            return v not in (None, "", "Unknown") and not (k == "space_group" and v == 1)
        with self._get_connection() as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            mats = {r["material_id"]: dict(r) for r in conn.execute(
                "SELECT material_id, formula, space_group FROM materials")}
            files: Dict[str, List[str]] = {}
            from mace.core.screen_rows import runs_sql     # a machine-learned pre-screen's index names no material
            for r in conn.execute(f"SELECT material_id, output_file, input_file FROM calculations WHERE {runs_sql(conn)}"):
                files.setdefault(r["material_id"], []).append(r["output_file"] or r["input_file"] or "")
            row_tables = [t for t in ("properties", "property_blobs", "property_arrays") if t in tables]
            history = [t for t in ("property_history", "material_versions") if t in tables]
            versions: Dict[str, List[Tuple[int, int]]] = {}    # material -> [(version_id, version_number)]
            if "material_versions" in tables:
                for r in conn.execute("SELECT version_id, material_id, version_number FROM material_versions "
                                      "ORDER BY version_number, version_id"):
                    versions.setdefault(r["material_id"], []).append((r["version_id"], r["version_number"]))
            taken = {m: {n for _, n in vs} for m, vs in versions.items()}
            merges, skipped = [], []
            for old in sorted(files):
                targets = {create_material_id_from_file(Path(f).name) for f in files[old] if f}
                if len(targets) != 1:
                    continue
                to = targets.pop()
                tail = old[len(to) + 1:].split("_") if old.startswith(to + "_") else None
                if to == old or not tail:
                    continue
                low = [re.sub(r"\d+$", "", t.lower()) for t in tail]
                if low[-2:] == ["spolbp", "ref"] and all(t in words for t in low[:-1]):
                    # a SPOLBP chain's reference run belongs to its reference structure: the material the folder
                    # build files it under (populate_completed_jobs.spolbp_reference_material, R456-B-9), read
                    # from the files beside it; named, with the way to place it, when they cannot tell
                    from mace.database.populate_completed_jobs import spolbp_reference_material
                    refs = {spolbp_reference_material(self, self.resolve_path({"f": f}, "f")) for f in files[old] if f}
                    if len(refs) != 1 or None in refs or old in refs:
                        skipped.append({"from": old, "to": to, "reason": "a SPOLBP chain's reference run belongs to "
                                        "its reference structure, not to " + to + ": build the folder again (mace "
                                        "analyze --extract-properties FOLDER --register) to file it there"})
                        continue
                    to = refs.pop()
                elif not all(t in words for t in low):
                    continue
                a, b = mats.get(old) or {}, mats.get(to) or {}
                if b and any(known(a, k) and known(b, k) and a[k] != b[k] for k in ("formula", "space_group")):
                    skipped.append({"from": old, "to": to, "reason": f"{to} holds another structure "
                                    f"({b.get('formula')}, space group {b.get('space_group')})"})
                    continue
                clash = sorted({r[0] for t in row_tables for r in conn.execute(
                    f"SELECT property_name FROM {t} WHERE material_id = ? AND calc_id IS NULL "
                    f"INTERSECT SELECT property_name FROM {t} WHERE material_id = ? AND calc_id IS NULL",
                    (old, to))})
                if clash:
                    skipped.append({"from": old, "to": to, "reason": "rows without a calculation of both "
                                    "would collide: " + ", ".join(clash[:5]) + ("…" if len(clash) > 5 else "")})
                    continue
                n_rows = sum(conn.execute(f"SELECT count(*) FROM {t} WHERE material_id = ?", (old,)).fetchone()[0]
                             for t in row_tables + history)
                merge = {"from": old, "to": to, "calculations": len(files[old]), "rows": n_rows,
                         "creates": to not in mats}
                # a version number the material already has: the next one after its last (kept, never dropped)
                have = taken.setdefault(to, set())
                moves = []
                for version_id, number in versions.get(old, []):
                    new = number if number not in have else max(have) + 1
                    have.add(new)
                    moves.append((version_id, new))
                    if new != number:
                        merge.setdefault("renumbered", []).append({"from_version": number, "to_version": new})
                merge["_versions"] = moves
                merges.append(merge)
        moves = {m["from"]: m.pop("_versions") for m in merges}
        if not apply or not merges:
            return {"merges": merges, "skipped": skipped, "applied": bool(apply and merges)}
        with self.transaction() as conn:
            for m in merges:
                old, to = m["from"], m["to"]
                if not conn.execute("SELECT 1 FROM materials WHERE material_id = ?", (to,)).fetchone():
                    cols = [r[1] for r in conn.execute("PRAGMA table_info(materials)")]
                    rest = [c for c in cols if c != "material_id"]
                    conn.execute(f"INSERT INTO materials (material_id, {', '.join(rest)}) "
                                 f"SELECT ?, {', '.join(rest)} FROM materials WHERE material_id = ?", (to, old))
                for t in ["calculations"] + row_tables + [t for t in ("workflow_instances", "workflow_states",
                                                                       "property_history") if t in tables]:
                    conn.execute(f"UPDATE {t} SET material_id = ? WHERE material_id = ?", (to, old))
                for version_id, number in moves[old]:
                    conn.execute("UPDATE material_versions SET material_id = ?, version_number = ? "
                                 "WHERE version_id = ?", (to, number, version_id))
                if "material_aliases" in tables:
                    conn.execute("UPDATE material_aliases SET material_id = ? WHERE material_id = ?", (to, old))
                conn.execute("DELETE FROM materials WHERE material_id = ?", (old,))
                self.add_material_alias(old, to, "merge-materials")
                tables.add("material_aliases")
        return {"merges": merges, "skipped": skipped, "applied": True}

    def merge_material(self, source: str, into: str, calc_ids: Optional[List[str]] = None,
                       apply: bool = False) -> Dict[str, Any]:
        """The merge the user names (``mace database --action merge-materials --from ID --into ID``): every
        calculation and stored row of ``source`` moves to ``into`` (with ``calc_ids``: only those calculations
        and the rows of their calc_id), in one transaction with ``apply``. Either id may be an alias: it stands
        for its material. ``into`` is created from ``source``'s row when no material has its id (a rename).
        A whole merge deletes ``source``'s row, keeps ``source`` as an alias of ``into`` (reason
        "merge-materials") and appends ``source``'s source file and ``inputs`` to ``into``'s ``inputs`` when
        ``into`` existed. With ``calc_ids`` the moved runs' inputs are added to ``into``'s ``inputs``, each moved
        input's stem is recorded as an alias of ``into`` (where no material or alias has that id), a new
        ``into`` records ``split_from`` (the name the moved runs' files give), and ``source``'s source file
        moves on to its first remaining deck when it was a moved run's input. A created ``into``, and ``source``
        after a ``calc_ids`` move, take formula, space group and dimensionality from their own runs' stored rows
        (``from_runs``), never from the row they were copied from; a material whose runs give no formula is left at
        "Unknown" and listed in ``extract_again``. ``MergeRefused`` (one sentence,
        nothing written): an id or a calculation that does not exist, ``source`` = ``into``, a calculation of
        another material, rows without a calculation that both hold (a whole merge), a new ``into`` that the
        material id rule reads as another material. Returns ``{"from", "to", "calculations", "rows",
        "creates", "calc_ids", "aliases", "restate", "extract_again", "applied"}``; never run by itself."""
        from mace.core import names
        with self._get_connection() as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}

            def material(mid):
                row = conn.execute("SELECT * FROM materials WHERE material_id = ?", (mid,)).fetchone()
                return dict(row) if row else None

            def alias_of(mid):
                if "material_aliases" not in tables:
                    return None
                row = conn.execute("SELECT material_id FROM material_aliases WHERE alias = ?", (mid,)).fetchone()
                return row[0] if row else None
            old = alias_of(source) or source
            if material(old) is None:
                raise MergeRefused(MERGE_NO_MATERIAL.format(id=source))
            to = alias_of(into) or into
            if to == old:
                if into != to:
                    raise MergeRefused(MERGE_LOOP.format(into=into, source=source))
                raise MergeRefused(MERGE_SAME.format(id=into))
            creates = material(to) is None
            if creates:
                try:
                    names._check_given(to, True)
                except ValueError as exc:
                    raise MergeRefused(str(exc))
            calcs = [dict(r) for r in conn.execute("SELECT calc_id, material_id, input_file, created_at FROM "
                                                   "calculations WHERE material_id = ? ORDER BY created_at, calc_id",
                                                   (old,))]
            moved = calcs
            if calc_ids is not None:
                wanted = list(dict.fromkeys(calc_ids))
                for calc in wanted:
                    row = conn.execute("SELECT material_id FROM calculations WHERE calc_id = ?", (calc,)).fetchone()
                    if row is None:
                        raise MergeRefused(MERGE_NO_CALC.format(calc=calc))
                    if row[0] != old:
                        raise MergeRefused(MERGE_NOT_FROM.format(calc=calc, owner=row[0], source=source))
                moved = [c for c in calcs if c["calc_id"] in wanted]
            row_tables = [t for t in ("properties", "property_blobs", "property_arrays") if t in tables]

            def has_calc(t):
                return any(r[1] == "calc_id" for r in conn.execute(f"PRAGMA table_info({t})"))
            history = [t for t in ("property_history", "material_versions") if t in tables]
            if calc_ids is None:
                clash = sorted({r[0] for t in row_tables for r in conn.execute(
                    f"SELECT property_name FROM {t} WHERE material_id = ? AND calc_id IS NULL "
                    f"INTERSECT SELECT property_name FROM {t} WHERE material_id = ? AND calc_id IS NULL", (old, to))})
                if clash:
                    raise MergeRefused(MERGE_CLASH.format(source=source, into=into, names=", ".join(clash[:5])
                                                          + ("…" if len(clash) > 5 else "")))
                n_rows = sum(conn.execute(f"SELECT count(*) FROM {t} WHERE material_id = ?", (old,)).fetchone()[0]
                             for t in row_tables + history)
                calc_tables = []
            else:
                calc_tables = [t for t in row_tables + ["property_history"] if t in tables and has_calc(t)]
                ids = [c["calc_id"] for c in moved]
                marks = ",".join("?" * len(ids))
                n_rows = sum(conn.execute(f"SELECT count(*) FROM {t} WHERE material_id = ? AND calc_id IN ({marks})",
                                          [old] + ids).fetchone()[0] for t in calc_tables) if ids else 0
            aliases = []
            if calc_ids is not None:
                for c in moved:
                    stem = Path(str(c["input_file"])).stem if c.get("input_file") else None
                    if not stem or stem in (old, to) or stem in aliases or alias_of(stem) or material(stem):
                        continue
                    aliases.append(stem)
            src_row, to_row = material(old), material(to)

            def from_runs(runs, row):
                """The columns a material's structure gives it, from these runs' stored rows: the reduced formula
                of each run's input atoms (``initial_atomic_positions``, a whole cell: as many atoms as
                ``atoms_in_unit_cell``) and its ``space_group_number``, each when every run that stores it agrees;
                ``row``'s formula text where it reduces to the same formula, and ``row``'s dimensionality only when
                formula and space group are both ``row``'s. What the runs do not give: "Unknown" (the placeholder an
                extraction fills in) and None."""
                from mace.utils.formula import PAULING, count_symbols, parse_formula, reduced_formula
                formulas, groups = set(), set()
                ids = [c["calc_id"] for c in runs]
                cols = ({r[1] for r in conn.execute("PRAGMA table_info(properties)")} if "properties" in tables
                        else set())
                if ids and {"calc_id", "property_value_text"} <= cols:
                    got = {}
                    marks = ",".join("?" * len(ids))
                    for calc, name, num, text in conn.execute(
                            f"SELECT calc_id, property_name, property_value, property_value_text FROM properties "
                            f"WHERE calc_id IN ({marks}) AND property_name IN ('initial_atomic_positions', "
                            f"'atoms_in_unit_cell', 'space_group_number')", ids):
                        got.setdefault(calc, {})[name] = text if num is None else num
                    for p in got.values():
                        if p.get("initial_atomic_positions") is not None:
                            symbols, whole = [], False
                            try:
                                symbols = [str(a["element"]).capitalize()
                                           for a in json.loads(p["initial_atomic_positions"])]
                                n = p.get("atoms_in_unit_cell")
                                whole = (bool(symbols) and all(s in PAULING for s in symbols)
                                         and (n is None or int(float(n)) == len(symbols)))
                            except (TypeError, ValueError, KeyError):
                                pass
                            formulas.add(reduced_formula(count_symbols(symbols))[0] if whole else None)
                        if p.get("space_group_number") not in (None, ""):
                            try:
                                groups.add(int(float(p["space_group_number"])))
                            except (TypeError, ValueError):
                                groups.add(None)
                formula = formulas.pop() if len(formulas) == 1 else None
                group = groups.pop() if len(groups) == 1 else None
                counts = parse_formula(str(row.get("formula") or ""))
                if formula is not None and counts and reduced_formula(counts)[0] == formula:
                    formula = row["formula"]
                same = formula is not None and formula == row.get("formula") and group == row.get("space_group")
                return {"formula": formula or "Unknown", "space_group": group,
                        "dimensionality": row.get("dimensionality") if same else None, "runs": len(runs)}
            # a created --into, and --from after some of its runs left, take these columns from their own runs,
            # never from the row they were copied from
            restate = {}
            if creates:
                restate[to] = from_runs(moved, src_row)
            if calc_ids is not None:
                restate[old] = from_runs([c for c in calcs if c not in moved], src_row)
            plan = {"from": old, "to": to, "calculations": len(moved), "rows": n_rows, "creates": creates,
                    "calc_ids": [c["calc_id"] for c in moved] if calc_ids is not None else None,
                    "aliases": aliases, "restate": restate,
                    "extract_again": [m for m, v in restate.items() if v["formula"] == "Unknown" and v["runs"]],
                    "applied": False}
        if not apply:
            return plan

        def entry(path):
            p = self.resolve_path({"f": path}, "f")
            digest = None
            if p is not None and p.is_file():
                import hashlib
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
            return {"path": str(path), "sha256": digest}

        def meta_of(row):
            try:
                got = json.loads(row["metadata_json"]) if row and row.get("metadata_json") else {}
            except ValueError:
                return None                     # not ours to rewrite
            return got if isinstance(got, dict) else None

        def with_inputs(meta, row, paths):
            have = [dict(e) for e in (meta.get("inputs") or []) if isinstance(e, dict)]
            if not have and row and row.get("source_file") not in (None, "", "unknown"):
                have.append(entry(row["source_file"]))
            for path in paths:
                if path not in (None, "", "unknown") and all(e.get("path") != str(path) for e in have):
                    have.append(entry(path))
            return dict(meta, inputs=have)
        now = datetime.now().isoformat()
        with self.transaction() as conn:
            if creates:
                cols = [r[1] for r in conn.execute("PRAGMA table_info(materials)")]
                rest = [c for c in cols if c != "material_id"]
                conn.execute(f"INSERT INTO materials (material_id, {', '.join(rest)}) "
                             f"SELECT ?, {', '.join(rest)} FROM materials WHERE material_id = ?", (to, old))
            if calc_ids is None:
                for t in ["calculations"] + row_tables + [t for t in ("workflow_instances", "workflow_states",
                                                                       "property_history") if t in tables]:
                    conn.execute(f"UPDATE {t} SET material_id = ? WHERE material_id = ?", (to, old))
                if "material_versions" in tables:
                    have = [r[0] for r in conn.execute("SELECT version_number FROM material_versions "
                                                       "WHERE material_id = ?", (to,))]
                    for version_id, number in conn.execute("SELECT version_id, version_number FROM material_versions "
                                                           "WHERE material_id = ? ORDER BY version_number, version_id",
                                                           (old,)).fetchall():
                        new = number if number not in have else max(have) + 1
                        have.append(new)
                        conn.execute("UPDATE material_versions SET material_id = ?, version_number = ? "
                                     "WHERE version_id = ?", (to, new, version_id))
                if not creates:
                    meta = meta_of(to_row)
                    if meta is not None:
                        old_meta = meta_of(src_row) or {}
                        paths = [src_row.get("source_file")] + [e.get("path") for e in old_meta.get("inputs") or []
                                                                if isinstance(e, dict)]
                        conn.execute("UPDATE materials SET metadata_json = ?, updated_at = ? WHERE material_id = ?",
                                     (json.dumps(with_inputs(meta, to_row, paths)), now, to))
                if "material_aliases" in tables:
                    conn.execute("UPDATE material_aliases SET material_id = ? WHERE material_id = ?", (to, old))
                conn.execute("DELETE FROM materials WHERE material_id = ?", (old,))
                self.add_material_alias(old, to, "merge-materials")
            else:
                ids = plan["calc_ids"]
                marks = ",".join("?" * len(ids))
                if ids:
                    conn.execute(f"UPDATE calculations SET material_id = ? WHERE calc_id IN ({marks})", [to] + ids)
                    for t in calc_tables:
                        conn.execute(f"UPDATE {t} SET material_id = ? WHERE material_id = ? AND calc_id IN ({marks})",
                                     [to, old] + ids)
                inputs = [c["input_file"] for c in moved]
                decks = [p for p in inputs if p and str(p).lower().endswith((".d12", ".cif"))]
                if creates:
                    meta = {k: v for k, v in (meta_of(src_row) or {}).items() if k not in ("inputs", "split_from")}
                    meta = with_inputs(meta, None, inputs)
                    told = {create_material_id_from_file(str(p)) for p in inputs if p}
                    if len(told) == 1:
                        meta["split_from"] = told.pop()
                    conn.execute("UPDATE materials SET source_file = ?, metadata_json = ?, created_at = ?, "
                                 "updated_at = ? WHERE material_id = ?",
                                 (decks[0] if decks else None, json.dumps(meta), now, now, to))
                else:
                    meta = meta_of(to_row)
                    if meta is not None:
                        conn.execute("UPDATE materials SET metadata_json = ?, updated_at = ? WHERE material_id = ?",
                                     (json.dumps(with_inputs(meta, to_row, inputs)), now, to))
                left = [c["input_file"] for c in calcs if c not in moved and c.get("input_file")
                        and str(c["input_file"]).lower().endswith((".d12", ".cif"))]
                src = src_row.get("source_file")
                # the source file is a moved run's input (by its path, or by its name: a source recorded relative to
                # the folder a database was built in, an input absolute) and no remaining deck has its name
                if src and (src in inputs or (Path(str(src)).name in {Path(str(p)).name for p in inputs if p}
                                              and Path(str(src)).name not in {Path(str(p)).name for p in left})):
                    conn.execute("UPDATE materials SET source_file = ?, updated_at = ? WHERE material_id = ?",
                                 (left[0] if left else None, now, old))
                for stem in aliases:
                    self.add_material_alias(stem, to, "merge-materials")
            for mid, got in restate.items():
                formula, group, dim, raw = conn.execute("SELECT formula, space_group, dimensionality, metadata_json "
                                                        "FROM materials WHERE material_id = ?", (mid,)).fetchone()
                changed = (formula, group, dim) != (got["formula"], got["space_group"], got["dimensionality"])
                meta = meta_of({"metadata_json": raw})
                new_raw = raw
                if meta is not None:
                    new = {k: v for k, v in meta.items() if not (changed and k in MERGE_DERIVED_META)}
                    new.pop("extract_again", None)
                    if mid in plan["extract_again"]:
                        new["extract_again"] = "merge-materials"
                    if new != meta:
                        new_raw = json.dumps(new)
                if changed or new_raw != raw:
                    conn.execute("UPDATE materials SET formula = ?, space_group = ?, dimensionality = ?, "
                                 "metadata_json = ?, updated_at = ? WHERE material_id = ?",
                                 (got["formula"], got["space_group"], got["dimensionality"], new_raw, now, mid))
        return dict(plan, applied=True)

    def get_materials_by_status(self, status: str = 'active') -> List[Dict]:
        """Get all materials with given status."""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM materials WHERE status = ? ORDER BY created_at DESC
            """, (status,))
            materials = []
            for row in cursor.fetchall():
                material = dict(row)
                if material['metadata_json']:
                    material['metadata'] = json.loads(material['metadata_json'])
                materials.append(material)
            return materials
            
    def get_all_materials(self) -> List[Dict]:
        """Get all materials in the database."""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM materials ORDER BY created_at DESC
            """)
            materials = []
            for row in cursor.fetchall():
                material = dict(row)
                if material['metadata_json']:
                    material['metadata'] = json.loads(material['metadata_json'])
                materials.append(material)
            return materials
            
    def analyze_missing_data(self, material_ids: List[str] = None,
                           target_properties: List[str] = None) -> Dict[str, Any]:
        """
        Analyze missing properties across materials.
        
        Args:
            material_ids: List of materials to analyze (None = all)
            target_properties: Specific properties to check (None = all known)
            
        Returns:
            Analysis results with missing data summary and recommendations
        """
        material_ids = [self.resolve_material_id(m) for m in material_ids] if material_ids else material_ids
        from mace.database.analysis.missing_data import MissingDataAnalyzer
        analyzer = MissingDataAnalyzer(self)
        return analyzer.analyze_missing_data(material_ids, target_properties)
        
    def get_material_calculations(self, material_id: str) -> List[Dict]:
        """Get all calculations for a specific material."""
        material_id = self.resolve_material_id(material_id)
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM calculations 
                WHERE material_id = ? 
                ORDER BY created_at DESC
            """, (material_id,))
            
            calculations = []
            for row in cursor.fetchall():
                calc = dict(row)
                if calc.get('settings_json'):
                    calc['settings'] = json.loads(calc['settings_json'])
                calculations.append(calc)
            
            return calculations
            
    def get_all_calculations(self) -> List[Dict]:
        """Get all calculations in the database."""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM calculations ORDER BY created_at DESC
            """)
            return [dict(row) for row in cursor.fetchall()]
    
    def get_recent_calculations(self, limit: int = 20) -> List[Dict]:
        """Get recent calculations with detailed information."""
        from mace.core.screen_rows import runs_sql     # calculation runs, not machine-learned pre-screens
        with self._get_connection() as conn:
            cursor = conn.execute(f"""
                SELECT * FROM calculations WHERE {runs_sql(conn)} ORDER BY created_at DESC LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]
            
    def resolve_path(self, row: Optional[Dict], key: str) -> Optional[Path]:
        """The file a calculations row records under ``key`` (``output_file``, ``input_file``, ``work_dir``): a path
        relative to this database's folder (a folder build with ``--relative-paths``, the example database) joined
        to it, an absolute one as it is; None when the row records none. Opens no connection (a database built
        with ``auto_initialize=False`` resolves too): the one resolver of the Database explorer, the Properties
        tab, ``mace database`` and ``mace plotting --db``."""
        value = (row or {}).get(key)
        if not value:
            return None
        p = Path(str(value))
        return p if p.is_absolute() else self.db_path.parent / p

    def get_calculation(self, calc_id: str) -> Optional[Dict]:
        """Get calculation record by ID."""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM calculations WHERE calc_id = ?
            """, (calc_id,))
            row = cursor.fetchone()
            return dict(row) if row else None
            
    def get_calculations_by_material(self, material_id: str) -> List[Dict]:
        """Get all calculations for a specific material."""
        material_id = self.resolve_material_id(material_id)
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM calculations WHERE material_id = ? ORDER BY created_at DESC
            """, (material_id,))
            return [dict(row) for row in cursor.fetchall()]
            
    def add_file_record(self, calc_id: str, file_type: str, file_name: str,
                       file_path: str, checksum: str = None):
        """Add a file record associated with a calculation."""
        now = datetime.now().isoformat()
        file_size = None
        
        if os.path.exists(file_path):
            file_size = os.path.getsize(file_path)
            
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO files (calc_id, file_type, file_name, file_path,
                                 file_size, created_at, checksum)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (calc_id, file_type, file_name, file_path, file_size, now, checksum))
            
    def get_next_calculation_in_workflow(self, material_id: str) -> Optional[str]:
        """
        Determine the next calculation type needed for a material based on completed work.
        Returns the next calc_type or None if workflow is complete.
        """
        # Standard workflow: OPT -> SP -> (BAND + DOSS in parallel)
        completed_calcs = set()
        
        from mace.core.displaced_rows import steps     # no machine-learned pre-screen, no displaced supercell
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM calculations WHERE material_id = ? AND status = 'completed'", (material_id,))
            completed_calcs = {row['calc_type'] for row in steps(dict(r) for r in cursor.fetchall())}
            
        # Workflow logic
        if 'OPT' not in completed_calcs:
            return 'OPT'
        elif 'SP' not in completed_calcs:
            return 'SP'
        elif 'BAND' not in completed_calcs:
            return 'BAND'
        elif 'DOSS' not in completed_calcs:
            return 'DOSS'
        else:
            return None  # Workflow complete
            
    def cleanup_old_records(self, days_old: int = 30):
        """Clean up old failed/canceled calculations to prevent database bloat."""
        # Use timedelta, not replace(day=...): subtracting days_old from the
        # current day-of-month gives a non-positive day for most of the month
        # (e.g. the 13th - 30 = -17) and raised ValueError on nearly every call.
        cutoff_date = (datetime.now() - timedelta(days=days_old)).isoformat()
        
        with self._get_connection() as conn:
            # Remove old failed calculations
            conn.execute("""
                DELETE FROM calculations 
                WHERE status IN ('failed', ?) AND created_at < ?
            """, (STATUS_CANCELED_DB, cutoff_date))
            
            # Remove orphaned file records
            conn.execute("""
                DELETE FROM files WHERE calc_id NOT IN (
                    SELECT calc_id FROM calculations
                )
            """)
            
    # ============================================================================
    # Workflow Templates and Instances Management
    # ============================================================================
    
    def create_workflow_template(self, template_id: str, template_name: str, 
                                workflow_steps: List[Dict], description: str = None) -> str:
        """
        Create a new workflow template.
        
        Args:
            template_id: Unique identifier for the template
            template_name: Human-readable name
            workflow_steps: List of calculation steps (type, settings, dependencies)
            description: Optional description
            
        Returns:
            template_id of the created template
        """
        now = datetime.now().isoformat()
        workflow_steps_json = json.dumps(workflow_steps)
        
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO workflow_templates (
                    template_id, template_name, description, workflow_steps_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
            """, (template_id, template_name, description, workflow_steps_json, now))
            
        return template_id
    
    def get_workflow_template(self, template_id: str) -> Optional[Dict]:
        """Get a workflow template by ID."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM workflow_templates WHERE template_id = ?",
                (template_id,)
            )
            row = cursor.fetchone()
            if row:
                template = dict(row)
                template['workflow_steps'] = json.loads(template['workflow_steps_json'])
                return template
            return None
    
    def get_all_workflow_templates(self) -> List[Dict]:
        """Get all workflow templates."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT * FROM workflow_templates ORDER BY created_at DESC")
            templates = []
            for row in cursor.fetchall():
                template = dict(row)
                template['workflow_steps'] = json.loads(template['workflow_steps_json'])
                templates.append(template)
            return templates
    
    def create_workflow_instance(self, material_id: str, template_id: str = None, 
                                workflow_config: Dict = None, workflow_scripts: Dict = None) -> str:
        """
        Create a new workflow instance for a material.
        
        Args:
            material_id: Material to run workflow on
            template_id: Template to use (optional)
            workflow_config: Complete workflow configuration from workflow planner
            workflow_scripts: Generated SLURM scripts and metadata
            
        Returns:
            instance_id of the created instance
        """
        instance_id = f"{material_id}_workflow_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        now = datetime.now().isoformat()
        
        workflow_config_json = json.dumps(workflow_config) if workflow_config else None
        workflow_scripts_json = json.dumps(workflow_scripts) if workflow_scripts else None
        
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO workflow_instances (
                    instance_id, material_id, template_id, status, 
                    current_step, started_at, workflow_config_json, workflow_scripts_json
                ) VALUES (?, ?, ?, 'active', 0, ?, ?, ?)
            """, (instance_id, material_id, template_id, now, workflow_config_json, workflow_scripts_json))
            
        return instance_id
    
    def update_workflow_instance_status(self, instance_id: str, status: str, 
                                       current_step: int = None, completed_at: str = None,
                                       workflow_config: Dict = None, workflow_scripts: Dict = None):
        """Update workflow instance status, progress, and configuration data."""
        with self._get_connection() as conn:
            update_fields = ['status = ?']
            update_values = [status]
            
            if current_step is not None:
                update_fields.append('current_step = ?')
                update_values.append(current_step)
                
            if completed_at:
                update_fields.append('completed_at = ?')
                update_values.append(completed_at)
                
            if workflow_config:
                update_fields.append('workflow_config_json = ?')
                update_values.append(json.dumps(workflow_config))
                
            if workflow_scripts:
                update_fields.append('workflow_scripts_json = ?')
                update_values.append(json.dumps(workflow_scripts))
                
            update_values.append(instance_id)
            
            query = f"UPDATE workflow_instances SET {', '.join(update_fields)} WHERE instance_id = ?"
            conn.execute(query, update_values)
    
    def get_workflow_instance(self, instance_id: str) -> Optional[Dict]:
        """Get a workflow instance by ID with parsed JSON fields."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM workflow_instances WHERE instance_id = ?",
                (instance_id,)
            )
            row = cursor.fetchone()
            if row:
                instance = dict(row)
                # Parse JSON fields
                if instance.get('workflow_config_json'):
                    try:
                        instance['workflow_config'] = json.loads(instance['workflow_config_json'])
                    except json.JSONDecodeError:
                        instance['workflow_config'] = None
                        
                if instance.get('workflow_scripts_json'):
                    try:
                        instance['workflow_scripts'] = json.loads(instance['workflow_scripts_json'])
                    except json.JSONDecodeError:
                        instance['workflow_scripts'] = None
                        
                return instance
            return None
    
    def get_workflow_instances_by_material(self, material_id: str) -> List[Dict]:
        """Get all workflow instances for a material."""
        material_id = self.resolve_material_id(material_id)
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM workflow_instances WHERE material_id = ? ORDER BY started_at DESC",
                (material_id,)
            )
            return [dict(row) for row in cursor.fetchall()]
    
    def get_active_workflow_instances(self) -> List[Dict]:
        """Get all active workflow instances."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM workflow_instances WHERE status = 'active' ORDER BY started_at"
            )
            return [dict(row) for row in cursor.fetchall()]
    
    def get_all_workflow_instances(self) -> List[Dict]:
        """Get all workflow instances with parsed JSON fields."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT * FROM workflow_instances ORDER BY started_at DESC")
            instances = []
            for row in cursor.fetchall():
                instance = dict(row)
                # Parse JSON fields
                if instance.get('workflow_config_json'):
                    try:
                        instance['workflow_config'] = json.loads(instance['workflow_config_json'])
                    except json.JSONDecodeError:
                        instance['workflow_config'] = None
                        
                if instance.get('workflow_scripts_json'):
                    try:
                        instance['workflow_scripts'] = json.loads(instance['workflow_scripts_json'])
                    except json.JSONDecodeError:
                        instance['workflow_scripts'] = None
                        
                instances.append(instance)
            return instances
            
    def create_workflow_state(self, workflow_id: str, material_id: str, 
                            planned_sequence: List[str]) -> str:
        """
        Create a new workflow state record.
        
        Args:
            workflow_id: Unique workflow identifier
            material_id: Material this workflow is for
            planned_sequence: List of planned calculation steps
            
        Returns:
            workflow_id
        """
        now = datetime.now().isoformat()
        
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO workflow_states (
                    workflow_id, material_id, planned_sequence, completed_steps,
                    current_step, status, last_updated, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (workflow_id, material_id, json.dumps(planned_sequence), 
                  json.dumps([]), 0, 'active', now, now))
                  
        return workflow_id
        
    def update_workflow_state(self, workflow_id: str, completed_step: str = None,
                            failed_step: str = None, status: str = None):
        """Update workflow state after step completion or failure"""
        with self._get_connection() as conn:
            # Get current state
            cursor = conn.execute("""
                SELECT completed_steps, failed_steps, planned_sequence, current_step
                FROM workflow_states WHERE workflow_id = ?
            """, (workflow_id,))
            row = cursor.fetchone()
            
            if not row:
                return
                
            completed_steps = json.loads(row[0])
            failed_steps = json.loads(row[1]) if row[1] else []
            planned_sequence = json.loads(row[2])
            current_step = row[3]
            
            # Update lists
            if completed_step and completed_step not in completed_steps:
                completed_steps.append(completed_step)
                # Update current step index
                if completed_step in planned_sequence:
                    current_step = planned_sequence.index(completed_step) + 1
                    
            if failed_step and failed_step not in failed_steps:
                failed_steps.append(failed_step)
                
            # Determine status if not provided
            if not status:
                if len(completed_steps) == len(planned_sequence):
                    status = 'completed'
                elif failed_steps:
                    status = 'failed'
                else:
                    status = 'active'
                    
            # Update record
            now = datetime.now().isoformat()
            conn.execute("""
                UPDATE workflow_states SET
                    completed_steps = ?,
                    failed_steps = ?,
                    current_step = ?,
                    status = ?,
                    last_updated = ?,
                    error_count = error_count + ?
                WHERE workflow_id = ?
            """, (json.dumps(completed_steps), json.dumps(failed_steps),
                  current_step, status, now, 1 if failed_step else 0, workflow_id))
    
    def get_workflow_state(self, workflow_id: str) -> Optional[Dict]:
        """Get workflow state record"""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM workflow_states WHERE workflow_id = ?
            """, (workflow_id,))
            row = cursor.fetchone()
            
            if row:
                state = dict(row)
                # Parse JSON fields
                state['planned_sequence'] = json.loads(state['planned_sequence'])
                state['completed_steps'] = json.loads(state['completed_steps'])
                state['failed_steps'] = json.loads(state['failed_steps']) if state['failed_steps'] else []
                return state
                
            return None
    
    def capture_workflow_execution_data(self, workflow_id: str, workflow_configs_dir: str = "workflow_configs", 
                                       workflow_scripts_dir: str = "workflow_scripts") -> Optional[str]:
        """
        Capture workflow configuration and scripts from filesystem and store in database.
        
        Args:
            workflow_id: ID of the workflow (e.g., 'workflow_20250621_170313')
            workflow_configs_dir: Directory containing workflow config JSON files
            workflow_scripts_dir: Directory containing generated SLURM scripts
            
        Returns:
            instance_id if workflow data was captured successfully, None otherwise
        """
        from pathlib import Path
        
        # Look for workflow config file
        config_dir = Path(workflow_configs_dir)
        script_dir = Path(workflow_scripts_dir)
        
        workflow_config = None
        workflow_scripts = {}
        
        # Find and load workflow config JSON
        config_pattern = f"workflow_plan_{workflow_id.replace('workflow_', '')}.json"
        config_files = list(config_dir.glob(config_pattern))
        
        if config_files:
            config_file = config_files[0]
            try:
                with open(config_file, 'r') as f:
                    workflow_config = json.load(f)
                print(f"📋 Loaded workflow config: {config_file.name}")
            except Exception as e:
                print(f"❌ Error loading workflow config {config_file}: {e}")
                return None
        else:
            print(f"⚠️ No workflow config found for pattern: {config_pattern}")
            return None
        
        # Collect all workflow scripts
        if script_dir.exists():
            for script_file in script_dir.glob("*.sh"):
                try:
                    with open(script_file, 'r') as f:
                        script_content = f.read()
                    
                    workflow_scripts[script_file.name] = {
                        'file_path': str(script_file),
                        'content': script_content,
                        'size': script_file.stat().st_size,
                        'created': script_file.stat().st_mtime
                    }
                    print(f"📝 Captured script: {script_file.name}")
                except Exception as e:
                    print(f"❌ Error reading script {script_file}: {e}")
        
        # Extract material IDs from workflow config
        if workflow_config and 'input_files' in workflow_config:
            input_files = workflow_config['input_files']
            
            # Process materials from the workflow
            for file_type, file_list in input_files.items():
                for file_path in file_list:
                    material_id = create_material_id_from_file(file_path)
                    
                    # Create or update workflow instance for this material
                    instance_id = self.create_workflow_instance(
                        material_id=material_id,
                        template_id=None,  # No predefined template
                        workflow_config=workflow_config,
                        workflow_scripts=workflow_scripts
                    )
                    print(f"💾 Stored workflow data for material: {material_id} (instance: {instance_id})")
                    
            return instance_id
        else:
            print("❌ No input files found in workflow config")
            return None

    def get_material_calculation_summary(self, material_id: str = None) -> Dict:
        """
        Get calculation type tracking for materials.
        
        Args:
            material_id: Specific material ID, or None for all materials
            
        Returns:
            Dictionary with calculation type summaries per material
        """
        material_id = self.resolve_material_id(material_id)
        from mace.core.screen_rows import runs_sql     # calculation runs, not machine-learned pre-screens
        with self._get_connection() as conn:
            run_only = runs_sql(conn)
            if material_id:
                # Get calculation types for specific material
                cursor = conn.execute(f"""
                    SELECT calc_type, status, COUNT(*) as count 
                    FROM calculations 
                    WHERE material_id = ? AND {run_only}
                    GROUP BY calc_type, status
                    ORDER BY calc_type, status
                """, (material_id,))
                
                results = cursor.fetchall()
                summary = {
                    'material_id': material_id,
                    'calculation_types': {},
                    'total_calculations': 0
                }
                
                for calc_type, status, count in results:
                    if calc_type not in summary['calculation_types']:
                        summary['calculation_types'][calc_type] = {}
                    summary['calculation_types'][calc_type][status] = count
                    summary['total_calculations'] += count
                    
                # Add completed calculation types list
                completed_types = []
                for calc_type, statuses in summary['calculation_types'].items():
                    if statuses.get('completed', 0) > 0:
                        completed_types.append(calc_type)
                summary['completed_types'] = sorted(completed_types)
                
                return summary
            else:
                # Get calculation types for all materials
                cursor = conn.execute(f"""
                    SELECT material_id, calc_type, status, COUNT(*) as count 
                    FROM calculations 
                    WHERE {run_only}
                    GROUP BY material_id, calc_type, status
                    ORDER BY material_id, calc_type, status
                """)
                
                results = cursor.fetchall()
                summaries = {}
                
                for material_id, calc_type, status, count in results:
                    if material_id not in summaries:
                        summaries[material_id] = {
                            'material_id': material_id,
                            'calculation_types': {},
                            'total_calculations': 0,
                            'completed_types': []
                        }
                    
                    if calc_type not in summaries[material_id]['calculation_types']:
                        summaries[material_id]['calculation_types'][calc_type] = {}
                    
                    summaries[material_id]['calculation_types'][calc_type][status] = count
                    summaries[material_id]['total_calculations'] += count
                
                # Calculate completed types for each material
                for material_id, summary in summaries.items():
                    completed_types = []
                    for calc_type, statuses in summary['calculation_types'].items():
                        if statuses.get('completed', 0) > 0:
                            completed_types.append(calc_type)
                    summary['completed_types'] = sorted(completed_types)
                
                return summaries

    def get_database_stats(self) -> Dict:
        """Get statistics about the database contents."""
        from mace.core.screen_rows import runs_sql, screen_count     # calculation runs, not MLIP pre-screens
        with self._get_connection() as conn:
            stats = {}
            run_only = runs_sql(conn)
            
            # Material counts
            cursor = conn.execute("SELECT COUNT(*) FROM materials")
            stats['total_materials'] = cursor.fetchone()[0]
            
            # Calculation counts by status
            cursor = conn.execute(f"""
                SELECT status, COUNT(*) FROM calculations WHERE {run_only} GROUP BY status
            """)
            stats['calculations_by_status'] = dict(cursor.fetchall())
            
            # Calculation counts by type
            cursor = conn.execute(f"""
                SELECT calc_type, COUNT(*) FROM calculations WHERE {run_only} GROUP BY calc_type
            """)
            stats['calculations_by_type'] = dict(cursor.fetchall())
            
            # the machine-learned pre-screens left out above, named only when there are any
            screens = screen_count(conn)
            if screens:
                stats['screen_runs'] = screens
            
            # Database size
            stats['db_size_mb'] = os.path.getsize(self.db_path) / (1024 * 1024)
            
        return stats
        
    def store_material_property(self, material_id: str, property_name: str,
                               property_value: any, property_category: str = 'General',
                               calc_id: str = None, property_unit: str = None,
                               confidence: float = None, extractor_script: str = None,
                               blob: bool = False) -> int:
        """Store a material property in the database.

        Returns the autoincremented integer property_id. The ``property_id``
        column is ``INTEGER PRIMARY KEY AUTOINCREMENT``, so it must NOT be set
        explicitly (a string UUID raises a SQLite datatype mismatch).

        A dict or list value is stored as JSON text. ``blob=True`` (a large
        JSON value, such as a derived property's curve) puts the row in the
        property_blobs table instead, one row per (material, calculation,
        property) there too; the return value is then its blob_id.
        """
        if blob:
            return self._store_property_blob(material_id, property_name, property_value, property_category,
                                             calc_id, property_unit, extractor_script)
        with self._get_connection() as conn:
            # Handle both numeric and text values
            property_value_num = None
            property_value_text = None

            if isinstance(property_value, (dict, list, tuple)):
                property_value_text = json.dumps(property_value)
            else:
                try:
                    property_value_num = float(property_value)
                except (ValueError, TypeError):
                    property_value_text = str(property_value)

            # one row per (material, calculation, property) (the unique
            # index of the 1.1.6 schema): a stored one is replaced
            conn.execute(
                "DELETE FROM properties WHERE material_id = ? AND property_name = ? "
                "AND (calc_id = ? OR (calc_id IS NULL AND ? IS NULL))",
                (material_id, property_name, calc_id, calc_id))
            cursor = conn.execute("""
                INSERT INTO properties (
                    material_id, calc_id, property_category,
                    property_name, property_value, property_value_text,
                    property_unit, confidence, extractor_script,
                    extracted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                material_id, calc_id, property_category,
                property_name, property_value_num, property_value_text,
                property_unit, confidence, extractor_script,
                # isoformat string (matches every other timestamp in this module
                # and avoids the deprecated sqlite3 default datetime adapter on 3.12+)
                datetime.now().isoformat()
            ))

            if self._shared_connection() is None:
                # inside transaction() the block commits once, at its end
                conn.commit()
            return cursor.lastrowid

    def _store_property_blob(self, material_id: str, property_name: str, property_value, property_category,
                             calc_id, property_unit, extractor_script) -> int:
        """store_material_property(blob=True): the property_blobs row (a
        copy of the name in the properties table goes)."""
        text = property_value if isinstance(property_value, str) else json.dumps(property_value)
        key = (material_id, property_name, calc_id, calc_id)
        where = "material_id = ? AND property_name = ? AND (calc_id = ? OR (calc_id IS NULL AND ? IS NULL))"
        with self._get_connection() as conn:
            conn.execute(f"DELETE FROM properties WHERE {where}", key)
            conn.execute(f"DELETE FROM property_blobs WHERE {where}", key)
            cursor = conn.execute("""
                INSERT INTO property_blobs (material_id, calc_id, property_category, property_name,
                                            property_value_text, property_unit, extracted_at, extractor_script)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (material_id, calc_id, property_category, property_name, text, property_unit,
                  datetime.now().isoformat(), extractor_script))
            if self._shared_connection() is None:
                conn.commit()
            return cursor.lastrowid

    def get_material_properties(self, material_id: str, include_blobs: bool = True) -> List[Dict]:
        """Get all properties for a specific material: the large JSON values
        of the property_blobs table too, unless ``include_blobs`` is False
        (their property_id is None)."""
        material_id = self.resolve_material_id(material_id)
        with self._get_connection() as conn:
            blobs = ""
            if include_blobs and conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'property_blobs'").fetchone():
                blobs = """
                UNION ALL
                SELECT NULL, material_id, calc_id, property_category,
                       property_name, NULL, property_value_text,
                       property_unit, NULL, extractor_script,
                       extracted_at
                FROM property_blobs
                WHERE material_id = ?"""
            cursor = conn.execute(f"""
                SELECT property_id, material_id, calc_id, property_category,
                       property_name, property_value, property_value_text,
                       property_unit, confidence, extractor_script,
                       extracted_at
                FROM properties
                WHERE material_id = ?{blobs}
                ORDER BY property_category, property_name
            """, (material_id, material_id) if blobs else (material_id,))
            
            columns = [desc[0] for desc in cursor.description]
            # names renamed in 1.1.6 shown under their current names
            # (a database built earlier: property_keys.normalize_rows)
            results = property_keys.normalize_rows(dict(zip(columns, row)) for row in cursor.fetchall())
            for prop in results:
                # Use text value if numeric value is null
                if prop['property_value'] is None and prop['property_value_text']:
                    prop['property_value'] = prop['property_value_text']
                
            return results
            
    def get_all_properties(self) -> List[Dict]:
        """Get all properties from the database, without the large JSON
        values of the property_blobs table (get_material_properties has
        them)."""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT property_id, material_id, calc_id, property_category,
                       property_name, property_value, property_value_text,
                       property_unit, confidence, extractor_script,
                       extracted_at
                FROM properties
                ORDER BY material_id, property_category, property_name
            """)
            
            columns = [desc[0] for desc in cursor.description]
            # names renamed in 1.1.6 shown under their current names
            # (a database built earlier: property_keys.normalize_rows)
            results = property_keys.normalize_rows(dict(zip(columns, row)) for row in cursor.fetchall())
            for prop in results:
                # Use text value if numeric value is null
                if prop['property_value'] is None and prop['property_value_text']:
                    prop['property_value'] = prop['property_value_text']
                
            return results
            
    def get_properties_by_name(self, property_name: str) -> List[Dict]:
        """Get all values of a specific property across materials (a name
        renamed in 1.1.6 also finds the rows of its old names)."""
        names = property_keys.query_names(property_name)
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT m.material_id, m.formula, p.property_name, p.property_value,
                       p.property_value_text, p.property_unit, p.calc_id,
                       p.extracted_at
                FROM properties p
                JOIN materials m ON p.material_id = m.material_id
                WHERE p.property_name IN ({})
                ORDER BY p.property_value
            """.format(','.join('?' * len(names))), names)
            
            columns = [desc[0] for desc in cursor.description]
            # names renamed in 1.1.6 shown under their current names
            # (a database built earlier: property_keys.normalize_rows)
            results = property_keys.normalize_rows(dict(zip(columns, row)) for row in cursor.fetchall())
            for prop in results:
                # Use text value if numeric value is null
                if prop['property_value'] is None and prop['property_value_text']:
                    prop['property_value'] = prop['property_value_text']
                
            return results
        
    def backup_database(self, backup_dir: str = None):
        """Create a backup of the database."""
        if backup_dir is None:
            backup_dir = Path.cwd() / "backups"
            
        backup_dir = Path(backup_dir)
        backup_dir.mkdir(exist_ok=True)
        
        # A consistent copy through the SQLite backup API from a read-only
        # connection (dbsafety.snapshot_backup), for the ASE database too: it
        # is SQLite as well, and a plain file copy can tear while it is written
        self._ensure_initialized()
        backup_path = dbsafety.snapshot_backup(self.db_path, backup_dir, "materials_backup")
        if self.ase_db and os.path.exists(self.ase_db_path):
            dbsafety.snapshot_backup(self.ase_db_path, backup_dir, "structures_backup")
            
        return backup_path
    
    def filter_materials_by_properties(self, filter_strings: List[str], logic: str = 'AND') -> List[Dict]:
        """
        Filter materials by property value ranges.
        
        Args:
            filter_strings: List of filter strings like ["band_gap > 3.0", "total_energy < -1000"]
            logic: Logic to combine filters ('AND' or 'OR')
            
        Returns:
            List of materials that match the filters
        """
        from mace.database.query.filters import create_filter_from_strings
        
        # Get all materials and the values the filters read: one per material
        # and name, the one the Database view shows (query.filters.filter_rows)
        all_materials = self.get_all_materials()
        all_properties = self._filter_rows(filter_strings)
        
        # Create and apply filter
        filter_obj = create_filter_from_strings(filter_strings, logic)
        matching_material_ids = filter_obj.apply_to_materials(all_materials, all_properties)
        
        # Return full material records for matching IDs
        return [m for m in all_materials if m['material_id'] in matching_material_ids]
        
    def _filter_rows(self, filter_strings: List[str]) -> List[Dict]:
        """The rows of the names the filters use, one per material (query.filters.filter_rows; "gap": the Band gap
        column's value)."""
        from mace.database.query.filters import filter_rows
        with self._get_connection() as conn:
            return filter_rows(conn, filter_strings)

    def filter_materials_advanced(self, expression: str) -> List[Dict]:
        """
        Filter materials using advanced SQL-like syntax.
        
        Supports:
        - Parentheses: (band_gap > 3 AND space_group = 227) OR total_energy < -1000
        - LIKE operator: formula LIKE 'C%'
        - IN operator: space_group IN (225, 227, 229)
        - IS NULL/IS NOT NULL: transport_power_factor_max_avg IS NOT NULL
        
        Args:
            expression: Advanced filter expression
            
        Returns:
            List of materials that match the filter
        """
        from mace.database.query.advanced_filters import evaluate_advanced_filter
        
        # Get all materials and the values the expression reads (filter_rows)
        all_materials = self.get_all_materials()
        all_properties = self._filter_rows([expression])
        
        # Group properties by material
        props_by_material = {}
        for prop in all_properties:
            mat_id = prop['material_id']
            if mat_id not in props_by_material:
                props_by_material[mat_id] = []
            props_by_material[mat_id].append(prop)
            
        # Apply filter to each material
        matching_materials = []
        for material in all_materials:
            mat_id = material['material_id']
            mat_props = props_by_material.get(mat_id, [])
            
            try:
                if evaluate_advanced_filter(expression, material, mat_props):
                    matching_materials.append(material)
            except Exception as e:
                # Log error but continue filtering
                print(f"Warning: Error filtering material {mat_id}: {e}")
                
        return matching_materials
        
    def filter_properties(self, filter_strings: List[str], material_id: str = None) -> List[Dict]:
        """
        Filter properties by value ranges.
        
        Args:
            filter_strings: List of filter strings
            material_id: Optional material ID to filter by
            
        Returns:
            List of properties that match the filters
        """
        material_id = self.resolve_material_id(material_id)
        from mace.database.query.filters import create_filter_from_strings
        
        # Get properties
        if material_id:
            properties = self.get_material_properties(material_id)
        else:
            properties = self.get_all_properties()
            
        # Create and apply filter
        filter_obj = create_filter_from_strings(filter_strings, 'OR')  # OR logic for properties
        return filter_obj.apply_to_properties(properties)


# Convenience functions for common operations
# the run names create_material_id_from_file also strips after the older rules: the module runs' words (with an
# optional number, as opt2) and the second word of the two-word phonon runs
_MODULE_ID_SUFFIXES = ("cphf", "elastic", "eos", "qha")
from mace.core.naming import CALC_WORDS  # noqa: E402  (the one calc-type word table, F456-43)
_PHONON_ID_TAILS = ("band", "dos")
_SPOLBP_ID_TAILS = ("pol",)              # a SPOLBP chain's polar POLARI run (<run>_spolbp_pol); its _ref run is the
                                         # reference structure's (the folder build files it there), never merged here


def create_material_id_from_file(file_path: str) -> str:
    """
    Generate a consistent material ID from input file path using smart suffix removal.
    
    Handles complex CRYSTAL naming conventions by extracting the core material identifier
    before technical suffixes, preserving unique identifiers and special characters.
    
    Examples:
    - 'test1_opt_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_PBE-D3_POB-TZVP-REV2.d12' → 'test1'
    - 'test3-RCSR-ums_BULK_OPTGEOM_TZ_symm_CRYSTAL_OPT_symm_PBE-D3_POB-TZVP-REV2.d12' → 'test3-RCSR-ums'
    """
    import re
    file_path = Path(file_path)
    name = file_path.stem
    from mace.core.naming import parse_name     # a name in MACE's naming grammar: its material (CORE §13 N4)
    parts = parse_name(name)
    if parts is None and ".final" in name:
        # a run's final structure (<run>.final.cif, .final.extxyz) or a deck written from one (<run>.final_CRYSTAL_…):
        # MACE's .final mark is not the material's when the name without it is in the grammar
        parts = parse_name(re.sub(r"\.final(?=_|$)", "", name))
    if parts is not None:
        return parts.material
    
    # First, extract the core material identifier (before the first technical suffix)
    # Look for pattern like "materialname_opt_BULK_..." or "materialname_BULK_..."
    parts = name.split('_')
    
    # Find the first part that looks like a technical suffix
    core_parts = []
    for i, part in enumerate(parts):
        # Special case: if this is "opt" and we only have one core part so far,
        # and the core part ends with a number, this might be a calc type rather than material identifier
        if (part.upper() == 'OPT' and len(core_parts) == 1 and 
            core_parts[0] and core_parts[0][-1].isdigit()):
            # This looks like "test1_opt" - the opt is a calc type, not part of material name
            break
        # Check if this part matches a calculation type with optional number (opt, opt2, opt10, etc.)
        # transport/charge/potential/charge+potential/orbitals/coop are calc types too — without them,
        # simple-named TRANSPORT / CHARGE+POTENTIAL outputs registered as brand-new
        # (duplicate) materials, the exact bug the canonical-ID routing exists to fix.
        if re.match(r'^(charge\+potential|%s)\d*$' % '|'.join(CALC_WORDS), part.lower()):
            # This looks like opt, opt2, sp10, band3, transport2, etc. - stop here
            break
        # Check if this part is a technical suffix (removed OPT from this list since we handle it specially)
        elif part.upper() in ['SP', 'FREQ', 'BAND', 'DOSS', 'BULK', 'OPTGEOM',
                            'CRYSTAL', 'SLAB', 'POLYMER', 'MOLECULE', 'SYMM', 'TZ', 'DZ', 'SZ']:
            break
        # Check if this part is a DFT functional
        elif part.upper() in ['PBE', 'B3LYP', 'HSE06', 'PBE0', 'SCAN', 'BLYP', 'BP86']:
            break
        # Check if this part contains basis set info  
        elif 'POB' in part.upper() or 'TZVP' in part.upper() or 'DZVP' in part.upper():
            break
        # Check if this part is a dispersion correction
        elif 'D3' in part.upper():
            break
        # MACE's module and phonon run names (tried after the rules above): a material's CPHF, ELASTIC,
        # EOS and QHA runs and its phonon bands and DOS (x_phonon_band, x_phonon_dos) are runs of x
        elif _MODULE_ID_SUFFIXES and re.match(r'^(%s)\d*$' % '|'.join(_MODULE_ID_SUFFIXES), part.lower()):
            break
        elif part.lower() == 'phonon' and i + 1 < len(parts) and parts[i + 1].lower() in _PHONON_ID_TAILS:
            break
        else:
            core_parts.append(part)
    
    # If we found core parts, use them
    if core_parts:
        clean_name = '_'.join(core_parts)
    else:
        # Fallback: just use the first part
        clean_name = parts[0] if parts else name
        
    return clean_name


def find_material_by_similarity(db: 'MaterialDatabase', potential_material_id: str) -> Optional[str]:
    """
    Find existing material by similarity matching.
    
    Handles cases where file naming variations create slightly different material IDs
    for the same material (e.g., 'material_symm' vs 'material').
    
    Args:
        db: MaterialDatabase instance
        potential_material_id: The material ID we're trying to match
        
    Returns:
        Existing material ID if found, None otherwise
    """
    try:
        # Get all existing materials
        existing_materials = db.get_all_materials()
        
        # Direct match first
        for material in existing_materials:
            if material['material_id'] == potential_material_id:
                return potential_material_id
        
        # Similarity matching - check for base name matches
        potential_base = potential_material_id.replace('_symm', '').replace('_opt', '').replace('_sp', '')
        
        for material in existing_materials:
            existing_id = material['material_id']
            existing_base = existing_id.replace('_symm', '').replace('_opt', '').replace('_sp', '')
            
            # If base names match, use the existing material ID
            if potential_base == existing_base or existing_base == potential_base:
                return existing_id
                
            # Check if one is a prefix of the other (handle _symm variations)
            if (potential_base.startswith(existing_base) or 
                existing_base.startswith(potential_base)):
                return existing_id
                
    except Exception as e:
        print(f"Warning: Error in material similarity matching: {e}")
        
    return None


def extract_formula_from_d12(d12_file: str) -> str:
    """Extract chemical formula from a .d12 file.

    Delegates to mace.utils.formula_extractor, which maps atomic numbers to
    element symbols and builds an ordered formula (e.g. 'TiPbO3'). The previous
    local implementation joined the *count values* without ever converting
    atomic numbers to symbols, so it returned a meaningless digit string; the
    queue manager and workflow engine import this function, so every material
    they registered got a garbage formula.
    """
    from pathlib import Path
    try:
        from mace.utils.formula_extractor import extract_formula_from_d12 as _extract
    except ImportError:  # pragma: no cover - fallback when run without the package
        from formula_extractor import extract_formula_from_d12 as _extract
    try:
        formula = _extract(Path(d12_file))
    except Exception as e:
        print(f"Error extracting formula from {d12_file}: {e}")
        formula = None
    return formula or "Unknown"


if __name__ == "__main__":
    # Test the database functionality
    db = MaterialDatabase("test_materials.db")
    
    # Create a test material
    material_id = db.create_material(
        material_id="Al2O3_test",
        formula="Al2O3",
        space_group=167,
        dimensionality="CRYSTAL",
        source_type="cif",
        source_file="Al2O3.cif"
    )
    
    # Create a test calculation
    calc_id = db.create_calculation(
        material_id=material_id,
        calc_type="OPT",
        input_file="Al2O3_opt.d12",
        work_dir="/path/to/work"
    )
    
    # Update calculation status
    db.update_calculation_status(calc_id, "submitted", slurm_job_id="12345")
    db.update_calculation_status(calc_id, "completed")
    
    # Print statistics
    stats = db.get_database_stats()
    print("Database Statistics:", stats)
    
    print("Test completed successfully!")