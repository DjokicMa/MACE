"""Old data paths into Crystal_d12/ and Crystal_d3/ keep working after the move into mace/codes/crystal/ (P3M-A,
decision 46; REV-W16 finding 3).

A 1.1.6 user, script or settings file names the bundled example configurations and basis families by their old
paths ($MACE_HOME/Crystal_d12/example_configs/<file>, <checkout>/Crystal_d12/basis_sets/<family>/). Those folders
moved; each old path still reads the moved file. Every case runs in a child process through mace_cli or an
old-path script, with no PYTHONPATH and no MACE_HOME unless the case sets it, so it also passes on the layout
before the move (where the old folders were real).
"""
import json
import subprocess
import sys

import pytest

from helpers import REPO_ROOT, mace_env, new_isolated_dir, run_mace

OLD_D12_CONFIG = REPO_ROOT / "Crystal_d12" / "example_configs" / "standard_dft_opt.json"
OLD_D3_CONFIG = REPO_ROOT / "Crystal_d3" / "example_configs" / "doss_total_only.json"


def _child(code, tmp_path, **extra):
    cwd = new_isolated_dir(tmp_path, "cwd")
    r = subprocess.run([sys.executable, "-c", code, str(REPO_ROOT)], cwd=str(cwd), env=mace_env(tmp_path, **extra),
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_convert_reads_an_old_example_configs_path(tmp_path):
    pytest.importorskip("ase")   # mace convert refuses to start without ase (it reads CIF files)
    cif_dir = new_isolated_dir(tmp_path, "cif")
    r = run_mace("convert", "--batch", "--options_file", OLD_D12_CONFIG, "--cif_dir", cif_dir,
                 cwd=new_isolated_dir(tmp_path, "cwd"), env=mace_env(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"Loaded options from {OLD_D12_CONFIG}" in r.stdout
    # standard_dft_opt.json's own "calculation_type" (mace/codes/crystal/d12/example_configs/standard_dft_opt.json)
    assert "Calculation type: OPT" in r.stdout


def test_opt2d12_reads_an_old_example_configs_path(tmp_path):
    # the documented form: mace opt2d12 --config-file $MACE_HOME/Crystal_d12/example_configs/<file>
    import lzma
    import shutil
    suite = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT"
    work = new_isolated_dir(tmp_path, "work")
    with lzma.open(suite / "diamond_opt.out.xz") as src, open(work / "diamond_opt.out", "wb") as dst:
        shutil.copyfileobj(src, dst)
    shutil.copy(suite / "diamond_opt.d12", work)
    r = run_mace("opt2d12", "--out-file", "diamond_opt.out", "--d12-file", "diamond_opt.d12", "--config-file",
                 OLD_D12_CONFIG, "--output-dir", "out", "--yes", cwd=work, stdin=None,
                 env=mace_env(tmp_path, MACE_HOME=str(REPO_ROOT)))
    assert r.returncode == 0, r.stdout + r.stderr
    (deck,) = (work / "out").glob("*.d12")
    # standard_dft_opt.json's "optimization_type": "FULLOPTG" and "dft_grid": "XLGRID"
    lines = deck.read_text().split("\n")
    assert "FULLOPTG" in lines and "XLGRID" in lines


def test_load_d12_config_reads_an_old_example_configs_path(tmp_path):
    code = ("import json, sys\n"
            "sys.path[:0] = [sys.argv[1] + '/Crystal_d12', sys.argv[1]]\n"
            "import d12_config\n"
            "print(json.dumps(d12_config.load_d12_config(sys.argv[1] + '/Crystal_d12/example_configs/"
            "standard_dft_opt.json')))\n")
    new = REPO_ROOT / "mace" / "codes" / "crystal" / "d12" / "example_configs" / "standard_dft_opt.json"
    want = json.loads((new if new.is_file() else OLD_D12_CONFIG).read_text(encoding="utf-8"))
    assert _child(code, tmp_path) == want["configuration"]   # the file's {"version", "type", "configuration"}


def test_d12_from_config_shows_an_old_example_configs_path(tmp_path):
    r = subprocess.run([sys.executable, str(REPO_ROOT / "Crystal_d12" / "d12_from_config.py"), "--show-config",
                        str(OLD_D12_CONFIG)], cwd=str(new_isolated_dir(tmp_path, "cwd")), env=mace_env(tmp_path),
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "not found" not in r.stdout and "Error" not in r.stdout, r.stdout


def test_load_d3_config_reads_an_old_example_configs_path(tmp_path):
    code = ("import json, sys\n"
            "sys.path[:0] = [sys.argv[1] + '/Crystal_d3', sys.argv[1]]\n"
            "import d3_config\n"
            "print(json.dumps(d3_config.load_d3_config(sys.argv[1] + '/Crystal_d3/example_configs/"
            "doss_total_only.json')))\n")
    got = _child(code, tmp_path)
    assert got and got.get("calculation_type") == "DOSS", got   # doss_total_only.json is a DOSS configuration


@pytest.mark.parametrize("family", ["full.basis.triplezeta", "full.basis.doublezeta"])
@pytest.mark.parametrize("home", [False, True], ids=["checkout", "MACE_HOME"])
def test_an_old_bundled_basis_path_names_its_family(family, home, tmp_path):
    code = ("import json, os, sys\n"
            "sys.path[:0] = [sys.argv[1] + '/Crystal_d12', sys.argv[1]]\n"
            "import basis_library as lib\n"
            "root = os.environ.get('MACE_HOME') or sys.argv[1]\n"
            "path = os.path.join(root, 'Crystal_d12', 'basis_sets', sys.argv[2]) + '/'\n"
            "m = lib._match(path)\n"
            "print(json.dumps([m and m[0], m and os.path.isfile(m[1]), lib.portable_path(path)]))\n")
    extra = {"MACE_HOME": str(REPO_ROOT)} if home else {}
    cwd = new_isolated_dir(tmp_path, "cwd")
    r = subprocess.run([sys.executable, "-c", code, str(REPO_ROOT), family], cwd=str(cwd),
                       env=mace_env(tmp_path, **extra), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    # the family is the path's last folder; a settings file stores the bare family name (portable_path)
    assert json.loads(r.stdout.strip().splitlines()[-1]) == [family, True, family]
