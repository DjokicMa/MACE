"""UXR2-FIX6a row 2 (U6-EH-1): the workflow planner asks the first step's k-point mesh whenever at least one CIF of
the folder is periodic, as ``mace convert`` does; a folder of molecules only is asked none. Before, the planner asked
the rows of the first low-dimensional kind of the folder, so a crystal beside a molecule was asked no mesh.

The planner runs as ``tests/test_uxr2_DIM2_planner.py`` runs it (``mace workflow --interactive``, template 9 OPT, the
CIF conversion customized at level 2).
"""
import subprocess
import sys

from helpers import REPO_ROOT
from test_uxr2_DIM2_planner import K_MESH, _advanced, _env, _plan

PAIR = ["diamond_opt.cif", "EC_opt.cif"]


def test_a_crystal_and_a_molecule_are_asked_the_k_mesh_once_and_no_target_pressure(tmp_path):
    # fixed atoms, the k-point mesh, D3 form, gCP
    p, cfg = _plan(tmp_path, PAIR, _advanced(4))
    assert p.stdout.count(K_MESH) == 1 and "Target pressure (GPa" not in p.stdout, p.stdout[-3000:]
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert "  Dimensionality: detected per file (1 crystal, 1 molecule)" in p.stdout
    assert "  K-point mesh: auto (from the structure)" in p.stdout
    assert "k_points_for_all_files" not in cfg


def test_the_mesh_typed_for_a_crystal_and_a_molecule_reaches_the_crystal_deck_only(tmp_path):
    answers = _advanced(4)
    answers[7 + 7 + 1] = "8 16"                # the second row the kinds ask (after fixed atoms): the k-point mesh
    p, cfg = _plan(tmp_path, PAIR, answers)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert cfg.get("k_points_for_all_files") is not None, cfg
    assert "  K-point mesh: auto (from the structure)" not in p.stdout
    out = tmp_path / "step_001_OPT"
    q = subprocess.run([sys.executable, str(REPO_ROOT / "Crystal_d12" / "NewCifToD12.py"), "--batch",
                        "--options_file", str(tmp_path / "workflow_configs" / "cif_conversion_config.json"),
                        "--cif_dir", str(tmp_path), "--output_dir", str(out)],
                       capture_output=True, text=True, timeout=600, env=_env(tmp_path))
    assert q.returncode == 0, (q.stdout + q.stderr)[-3000:]
    decks = {d.name.split("_")[0]: d.read_text().splitlines() for d in out.glob("*.d12")}
    assert sorted(decks) == ["EC", "diamond"], sorted(decks)
    shrink = decks["diamond"].index("SHRINK")
    assert decks["diamond"][shrink + 1].split() == ["8", "16"], decks["diamond"][shrink:shrink + 2]
    assert "SHRINK" not in decks["EC"]
