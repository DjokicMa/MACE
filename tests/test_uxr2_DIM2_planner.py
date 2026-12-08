"""The workflow planner's CIF step detects each CIF's dimensionality, as mace convert does (S-39; rounds 67, 68: one
route, one rule).

Row 2: the plan holds no fixed word. The planner's CIF conversion settings left ``"dimensionality": "CRYSTAL"`` in
``cif_conversion_config.json``, so the launch's one ``mace convert --batch`` run (the executor's command) wrote a 3D
CRYSTAL deck for a slab, a chain and a molecule. Now the key is left out and that run detects each file's kind.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

from helpers import REPO_ROOT

SUITE = {"diamond_opt.cif": ("2-dense-3d", "diamond", "OPT"), "hBN.cif": ("3-slab-2d", "hBN", "structure"),
         "polyacetylene.cif": ("4-polymer-1d", "polyacetylene", "structure"),
         "EC_opt.cif": ("5-molecule-0d", "EC", "OPT")}

#: CIF files in this folder; template 9 (custom) OPT; the default CIF conversion; no resources changed; no advanced
#: options; not executed now
DEFAULTS = ["", "", "9", "OPT", "done", "", "", "", "n"]


def _env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME",
                                                            "PYTHONPATH")}
    env.update(MACE_NO_BANNER="1", MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", HOME=str(tmp_path / "home"))
    return env


def _plan(tmp_path, names, answers):
    """mace workflow --interactive in a folder holding the suite's CIFs ``names``: (process, the plan's CIF
    conversion settings or None)."""
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    for name in names:
        shutil.copyfile(REPO_ROOT.joinpath("examples", "suite", *SUITE[name], name), tmp_path / name)
    (tmp_path / "home").mkdir()
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "workflow", "--interactive"], cwd=str(tmp_path),
                       input="\n".join(answers) + "\n", capture_output=True, text=True, timeout=600,
                       env=_env(tmp_path))
    cfg = tmp_path / "workflow_configs" / "cif_conversion_config.json"
    return p, (json.loads(cfg.read_text()) if cfg.exists() else None)


def _launch_kinds(tmp_path):
    """The kind of each deck the launch writes: the executor's conversion command (executor.convert_cifs_with_config,
    one mace convert --batch run with the plan's settings) on the folder's CIFs."""
    out = tmp_path / "step_001_OPT"
    p = subprocess.run([sys.executable, str(REPO_ROOT / "Crystal_d12" / "NewCifToD12.py"), "--batch",
                        "--options_file", str(tmp_path / "workflow_configs" / "cif_conversion_config.json"),
                        "--cif_dir", str(tmp_path), "--output_dir", str(out)],
                       capture_output=True, text=True, timeout=600, env=_env(tmp_path))
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    kinds = {}
    for deck in sorted(out.glob("*.d12")):
        stem = next(n[:-4] for n in SUITE if deck.name.startswith(n[:-4] + "_"))
        kinds[stem] = deck.read_text().splitlines()[1].strip()
    return kinds


# --- row 2: the plan holds no fixed word ----------------------------------------------------------------------------

def test_the_plan_names_no_dimensionality_and_its_launch_converts_each_cif_as_detected(tmp_path):
    p, cfg = _plan(tmp_path, SUITE, DEFAULTS)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert cfg is not None and "dimensionality" not in cfg, cfg
    assert _launch_kinds(tmp_path) == {"diamond_opt": "CRYSTAL", "hBN": "SLAB", "polyacetylene": "POLYMER",
                                       "EC_opt": "MOLECULE"}


# --- row 3: the rows a kind decides read the detected kinds ----------------------------------------------------------

#: CIF files in this folder; template 9 (custom) OPT; the CIF conversion customized at level 2 (Advanced): Enter for the
#: method type, functional group, functional and its D3, the basis set, spin, optimization type and each row the
#: files' kinds ask; then no resources changed, no advanced options and not executed now (the "n"s)
def _advanced(rows):
    return ["", "", "9", "OPT", "done", "n", "2"] + [""] * (7 + rows) + ["n", "n", "n"]


K_MESH = "k-point mesh (SHRINK): auto"


def test_a_molecule_alone_is_asked_no_k_mesh_and_no_target_pressure(tmp_path):
    # fixed atoms, D3 form, gCP
    p, cfg = _plan(tmp_path, ["EC_opt.cif"], _advanced(3))
    assert K_MESH not in p.stdout and "Target pressure (GPa" not in p.stdout, p.stdout[-3000:]
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert "  Dimensionality: 0D (molecule) (detected): MOLECULE" in p.stdout
    assert "dimensionality" not in cfg


def test_a_slab_and_a_molecule_are_asked_the_k_mesh_once_and_no_target_pressure(tmp_path):
    # fixed atoms, the k-point mesh, D3 form, gCP
    p, cfg = _plan(tmp_path, ["EC_opt.cif", "hBN.cif"], _advanced(4))
    assert p.stdout.count(K_MESH) == 1 and "Target pressure (GPa" not in p.stdout, p.stdout[-3000:]
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert "  Dimensionality: detected per file (1 slab, 1 molecule)" in p.stdout


def test_a_crystal_alone_is_asked_every_row(tmp_path):
    # the target pressure, fixed atoms, the k-point mesh, D3 form, gCP
    p, _ = _plan(tmp_path, ["diamond_opt.cif"], _advanced(5))
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert p.stdout.count(K_MESH) == 1 and p.stdout.count("Target pressure (GPa") == 1
    assert "  Dimensionality: 3D (bulk) (detected): CRYSTAL" in p.stdout


def test_the_default_conversion_names_the_kinds_per_file(tmp_path):
    p, _ = _plan(tmp_path, SUITE, DEFAULTS)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert "  Dimensionality: detected per file (1 crystal, 1 slab, 1 chain, 1 molecule)" in p.stdout, p.stdout[-3000:]


def test_a_later_opt_step_on_a_molecule_is_asked_no_target_pressure(tmp_path):
    # template 9 OPT, OPT (OPT2); the default CIF conversion; no resources changed; OPT2 at level 1: Enter for its
    # optimization type, convergence and fixed atoms; no advanced options; not executed now
    answers = ["", "", "9", "OPT", "OPT", "done", "", "", "1", "", "", "", "n", "n", "n"]
    p, _ = _plan(tmp_path, ["EC_opt.cif"], answers)
    assert "Target pressure (GPa" not in p.stdout and "Keep some atoms fixed" in p.stdout, p.stdout[-3000:]
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
