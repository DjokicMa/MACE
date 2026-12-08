"""copy_dependencies.py copies every file it lists; none is missing.

Its list predated the move into the mace package, so it named files that no
longer exist and looked for Crystal_d12/Crystal_d3 under mace/, and copied
almost nothing. The copied Crystal scripts must also find every sibling module
they import, or they fail when run from the target directory.
"""
import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mace.utils.copy_dependencies import copy_dependencies

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "mace" / "utils" / "copy_dependencies.py"

# decision 42: deprecated in 1.1.7, removed in the MACE 1.2.0 full release (round 227); the one stderr line
DEPRECATION = ("copy_dependencies is deprecated and will be removed in the MACE 1.2.0 full release; "
               "generators import the mace package")
SUCCESS = "All dependencies successfully copied"

# frozen by decision 42; remove with copy_dependencies in 1.2.0
FROZEN = (
    "CRYSTALOptToD12.py", "CRYSTALOptToD3.py", "NewCifToD12.py", "_mace_path.py", "advanced_electronic_analyzer.py",
    "basis_file_check.py", "basis_library.py", "charge_records.py", "copy_dependencies.py",
    "create_fresh_database.py", "crystal_numbers.py", "d12_calc_basic.py", "d12_calc_elastic.py",
    "d12_calc_freq.py", "d12_calc_phonopy.py", "d12_config.py", "d12_constants.py", "d12_deck_text.py",
    "d12_input_parser.py", "d12_interactive.py", "d12_output_parser.py", "d12_parsers.py", "d12_writer.py",
    "d3_band_path.py", "d3_bz.py", "d3_config.py", "d3_interactive.py", "d3_kpoints.py", "dat_file_processor.py",
    "database_status_report.py", "deckscan.py", "detector.py", "engine.py", "enhanced_queue_manager.py",
    "executor.py", "file_manager.py", "formula_extractor.py", "hpkot_static.py", "ion_charges.py",
    "ion_fragments.py", "material_monitor.py", "materials.py", "menu_nav.py", "planner.py",
    "populate_completed_jobs.py", "population_analysis_processor.py", "property_extractor.py", "queries.py",
    "queue_lock_manager.py", "recovery.py", "run_mace.py", "run_workflow.py", "seekpath_interface.py",
    "settings_extractor.py", "show_properties.py", "soc_ecp.py", "spglib_compat.py",
)


def _script(target, cwd):
    """python mace/utils/copy_dependencies.py <target>, run from cwd with PYTHONPATH and MACE_HOME unset."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME")}
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run([sys.executable, str(SCRIPT), str(target)], cwd=str(cwd), env=env, capture_output=True,
                          text=True, encoding="utf-8", timeout=180)


def test_every_listed_file_is_copied(tmp_path, capsys):
    copied, missing = copy_dependencies(str(tmp_path))
    out = capsys.readouterr().out
    assert missing == 0, out
    assert copied == len(list(tmp_path.iterdir())) > 0
    assert not (tmp_path / "recovery_config.yaml").exists()


def test_copied_crystal_scripts_have_their_sibling_imports(tmp_path, capsys):
    copy_dependencies(str(tmp_path))
    capsys.readouterr()
    siblings = {p.stem for d in ("Crystal_d12", "Crystal_d3")
                for p in (REPO / d).glob("*.py")}
    copied = {p.stem for p in tmp_path.glob("*.py")}
    for name in sorted(copied & siblings):
        tree = ast.parse((tmp_path / f"{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module.split(".")[0]]
            else:
                continue
            for mod in mods:
                if mod in siblings:
                    assert mod in copied, f"{name}.py imports {mod}, which is not copied"


def test_prints_one_deprecation_line_and_still_copies(tmp_path, capsys):
    copied, missing = copy_dependencies(str(tmp_path))
    captured = capsys.readouterr()
    assert captured.err == DEPRECATION + "\n"
    assert missing == 0, captured.out
    assert copied == len(FROZEN)
    assert SUCCESS in captured.out


def test_missing_target_is_an_error(tmp_path, capsys):
    nope = tmp_path / "nope"
    with pytest.raises(FileNotFoundError, match="target folder .* does not exist"):
        copy_dependencies(str(nope))
    captured = capsys.readouterr()
    assert captured.err == DEPRECATION + "\n"
    assert captured.out == ""
    assert not nope.exists()
    r = _script(nope, tmp_path)
    assert r.returncode == 1, (r.stdout, r.stderr)
    assert SUCCESS not in r.stdout
    assert r.stderr == "%s\ntarget folder %s does not exist\n" % (DEPRECATION, nope.resolve())
    assert not nope.exists()


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0,
                    reason="root writes into a read-only folder")
def test_copy_error_is_not_a_success(tmp_path, capsys):
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o555)
    try:
        copied, missing = copy_dependencies(str(ro))
        out = capsys.readouterr().out
        assert (copied, missing) == (0, len(FROZEN)), out
        assert SUCCESS not in out
        assert "%d files were not copied" % len(FROZEN) in out
        r = _script(ro, tmp_path)
        assert r.returncode == 1, (r.stdout, r.stderr)
        assert SUCCESS not in r.stdout
        assert r.stderr == DEPRECATION + "\n"
    finally:
        ro.chmod(0o755)


def test_list_is_frozen(tmp_path, capsys):
    copy_dependencies(str(tmp_path))
    capsys.readouterr()
    assert tuple(sorted(p.name for p in tmp_path.iterdir())) == FROZEN
