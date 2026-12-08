#!/usr/bin/env python3
"""
Copy Workflow Dependencies
==========================
Standalone script to copy all required dependency scripts to a working directory.
This ensures all workflow components can find their dependencies locally.

Frozen; deprecated in 1.1.7, and will be removed in the MACE 1.2.0 full
release. The Crystal_d12 and Crystal_d3 scripts import the mace package (a
flat copy finds it through MACE_HOME).

Usage:
  python copy_dependencies.py [target_directory]
  
If no target directory is specified, uses current working directory. The
target directory must exist; the script exits 1 when it does not or when a
file is not copied.
"""

import os
import sys
import shutil
from pathlib import Path

DEPRECATION = ("copy_dependencies is deprecated and will be removed in the MACE 1.2.0 full release; "
               "generators import the mace package")


def copy_dependencies(target_dir: str = "."):
    """Copy all workflow dependency scripts to target directory.

    Returns (copied, missing), missing being the files not copied for any
    reason. Raises FileNotFoundError when the target directory does not exist.
    """
    print(DEPRECATION, file=sys.stderr)
    target_path = Path(target_dir).resolve()
    if not target_path.exists():
        raise FileNotFoundError(f"target folder {target_path} does not exist")
    print(f"Copying workflow dependencies to: {target_path}")
    
    # Get source directories
    script_dir = Path(__file__).parent
    base_dir = script_dir.parent
    
    # Define file groups and their source directories. Each name is the file's
    # current name (several were renamed when the scripts moved into the mace
    # package). recovery_config.yaml is not copied: the recovery engine reads
    # the shipped mace/config copy itself, and a copy in the job directory
    # would take precedence over it.
    repo_dir = base_dir.parent
    file_groups = {
        "Job Scripts": {
            "source_dir": base_dir,
            "files": [
                "enhanced_queue_manager.py",
                "run_workflow.py",
                "run_mace.py",  # run_workflow.py imports it by bare name
                "material_monitor.py",
            ]
        },
        "Database": {
            "source_dir": base_dir / "database",
            "files": [
                "materials.py",  # was material_database.py
                "populate_completed_jobs.py",
            ]
        },
        "Database utilities": {
            "source_dir": base_dir / "database" / "utils",
            "files": [
                "create_fresh_database.py",
                "database_status_report.py",
            ]
        },
        "Database queries": {
            "source_dir": base_dir / "database" / "query",
            "files": [
                "queries.py",  # was query_input_settings.py
            ]
        },
        "Queue": {
            "source_dir": base_dir / "queue",
            "files": [
                "queue_lock_manager.py",
            ]
        },
        "Workflow": {
            "source_dir": base_dir / "workflow",
            "files": [
                "engine.py",  # was workflow_engine.py
                "planner.py",  # was workflow_planner.py
                "executor.py",  # was workflow_executor.py
            ]
        },
        "Pre-optimization": {
            "source_dir": base_dir / "preopt",
            "files": [
                "deckscan.py",  # ion_charges reads its table of geometry edits
            ]
        },
        "CRYSTAL readers": {
            "source_dir": base_dir / "codes" / "crystal",
            "files": [
                # CRYSTAL's Fortran number tokens (ion_fragments, seekpath_interface);
                # renamed so the copy does not hide the standard library's numbers
                ("numbers.py", "crystal_numbers.py"),
            ]
        },
        "Recovery": {
            "source_dir": base_dir / "recovery",
            "files": [
                "recovery.py",  # was error_recovery.py
                "detector.py",  # was error_detector.py
            ]
        },
        "Utilities": {
            "source_dir": script_dir,
            "files": [
                "file_manager.py",  # was crystal_file_manager.py
                "settings_extractor.py",  # was input_settings_extractor.py
                "formula_extractor.py",
                "property_extractor.py",  # was crystal_property_extractor.py
                "advanced_electronic_analyzer.py",
                "dat_file_processor.py",
                "population_analysis_processor.py",
                "ion_fragments.py",
                "show_properties.py",
                "copy_dependencies.py"
            ]
        },
        "Crystal_d12": {
            "source_dir": repo_dir / "Crystal_d12",
            "files": [
                "NewCifToD12.py",
                "CRYSTALOptToD12.py",
                "d12_calc_basic.py",
                "d12_calc_freq.py",
                "d12_calc_elastic.py",  # ELASTIC/EOS/QHA/CPHF blocks (1.1.6)
                "d12_calc_phonopy.py",  # PHONOPY choice 8 (1.1.6)
                "d12_config.py",
                "d12_constants.py",
                "d12_interactive.py",
                "d12_parsers.py",
                "d12_deck_text.py",  # d12_parsers' module-level names (1.1.7 split)
                "d12_output_parser.py",  # CrystalOutputParser (1.1.7 split)
                "d12_input_parser.py",  # CrystalInputParser (1.1.7 split)
                "d12_writer.py",
                "menu_nav.py",
                "spglib_compat.py",
                "soc_ecp.py",
                "charge_records.py",
                "ion_charges.py",
                "basis_library.py",  # reads the bundled basis library files
                "basis_file_check.py",  # basis_library refuses unreadable records
                "_mace_path.py",  # the entry scripts find mace through MACE_HOME (1.1.7, decision 24)
            ]
        },
        "Crystal_d3": {
            "source_dir": repo_dir / "Crystal_d3",
            "files": [
                # Legacy scripts removed - use CRYSTALOptToD3.py instead
                # "alldos.py",  # Deprecated
                # "create_band_d3.py",  # Deprecated
                "CRYSTALOptToD3.py",
                "d3_interactive.py",
                "d3_config.py",
                "d3_bz.py",  # reciprocal cell for the TRANSPORT k mesh (1.1.6)
                "d3_kpoints.py",
                "seekpath_interface.py",
                "hpkot_static.py",
                "d3_band_path.py",           # the k-path editor (1.1.6)
                # _mace_path.py: the same file as Crystal_d12's, copied once with that group (a second
                # entry would copy it over itself and count it twice)
            ]
        }
    }

    copied_count = 0
    missing_count = 0
    
    for group_name, group_info in file_groups.items():
        print(f"\n{group_name}:")
        source_dir = group_info["source_dir"]
        
        for entry in group_info["files"]:
            # (source name, copied name) where the two differ
            source_name, filename = entry if isinstance(entry, tuple) else (entry, entry)
            source_file = source_dir / source_name
            dest_file = target_path / filename
            
            if source_file.exists():
                try:
                    shutil.copy2(source_file, dest_file)
                    print(f"  ✓ Copied: {filename}")
                    copied_count += 1
                    
                    # Make Python scripts executable
                    if filename.endswith('.py'):
                        dest_file.chmod(0o755)
                        
                except Exception as e:
                    print(f"  ✗ Error copying {filename}: {e}")
                    missing_count += 1
            else:
                print(f"  ✗ Missing: {filename}")
                missing_count += 1
    
    print(f"\nSummary:")
    print(f"  Copied: {copied_count} files")
    print(f"  Missing: {missing_count} files")
    
    if missing_count == 0:
        print(f"  ✓ All dependencies successfully copied to {target_path}")
        print(f"\nYou can now run workflow operations from {target_path}")
        print(f"  Example: python enhanced_queue_manager.py --callback-mode completion")
    else:
        print(f"  ⚠ {missing_count} files were not copied (missing from the source or failed to copy)")
    
    return copied_count, missing_count

if __name__ == "__main__":
    target_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    try:
        _copied, _missing = copy_dependencies(target_dir)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    sys.exit(1 if _missing else 0)
