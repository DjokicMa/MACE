"""`mace site set` / `mace site unset` of the keys a registered code other than CRYSTAL gives meaning to (its
``site_tables()``; FIX-BRF-W17 m20, PL-E): QE's ``[qe]`` and LAMMPS's ``[lammps]``, ``[modules] lammps`` and the
``[resources.<code>[.<KIND>]]`` levels, written into the user's site.toml as CRYSTAL's keys are, and checked by
the code that owns them (its ``runtime(site)``) before anything is written. Through `mace_cli` (the real path,
the tests/test_site_set.py pattern)."""
import tomllib

from test_site_jobscript import _env, _mace

from mace.submission import site_edit


def _path(tmp):
    return tmp / "xdg" / "mace" / "site.toml"


def _site(tmp, env, *args):
    return _mace(tmp, env, "site", *args)


def _data(tmp):
    return tomllib.loads(_path(tmp).read_text())


def test_qe_pseudo_dir_is_written_under_qe_and_shown(tmp_path):
    env = _env(tmp_path)
    r = _site(tmp_path, env, "set", "qe.pseudo_dir", "/opt/pseudo/pbe")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Set [qe] pseudo_dir = \"/opt/pseudo/pbe\" in" in r.stdout
    assert 'Now: "/opt/pseudo/pbe"  (site.toml)' in r.stdout
    assert _data(tmp_path)["qe"] == {"pseudo_dir": "/opt/pseudo/pbe"}
    r = _site(tmp_path, env, "set", "qe.pools", "auto")         # a bare word is text
    assert r.returncode == 0, r.stdout + r.stderr
    assert _data(tmp_path)["qe"] == {"pseudo_dir": "/opt/pseudo/pbe", "pools": "auto"}


def test_a_bad_code_value_is_refused_naming_the_key(tmp_path):
    """QE.md Q15: [qe] threads is a number from 1 to 256 (qe/runtime.py site_values); nothing is written."""
    env = _env(tmp_path)
    r = _site(tmp_path, env, "set", "qe.threads", "0")
    assert r.returncode == 2
    assert "[qe] threads is not a valid number (1 to 256): 0; nothing was written" in r.stderr
    assert not _path(tmp_path).exists()
    assert _site(tmp_path, env, "set", "qe.threads", "4").returncode == 0
    text = _path(tmp_path).read_text()
    r = _site(tmp_path, env, "set", "lammps.kokkos_cpu", "maybe")
    assert r.returncode == 2 and "[lammps] kokkos_cpu" in r.stderr and "nothing was written" in r.stderr
    assert _path(tmp_path).read_text() == text


def test_lammps_keys_are_typed_and_unset(tmp_path):
    env = _env(tmp_path)
    for args in (("lammps.gpu_device", "1"), ("lammps.kokkos_cpu", "true"),
                 ("modules.lammps", '["LAMMPS/29Aug2024-foss-2023b-kokkos"]')):
        r = _site(tmp_path, env, "set", *args)
        assert r.returncode == 0, r.stdout + r.stderr
    data = _data(tmp_path)
    assert data["lammps"] == {"gpu_device": 1, "kokkos_cpu": True}         # an int and a bool, not text
    assert data["modules"]["lammps"] == ["LAMMPS/29Aug2024-foss-2023b-kokkos"]
    r = _site(tmp_path, env, "unset", "lammps.gpu_device")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Removed [lammps] gpu_device in" in r.stdout
    assert _data(tmp_path)["lammps"] == {"kokkos_cpu": True}
    r = _site(tmp_path, env, "unset", "lammps.gpu_device")
    assert r.returncode == 1 and "is not set" in r.stderr


def test_code_resource_levels(tmp_path):
    """[resources.lammps.MD] and [resources.qe] tables; QE runs no MD, so resources.qe.MD is no setting; a
    QE level takes no gpus (QE's runtime has no GPU device). The LAMMPS MD built-ins (LK33 :438): 2G per CPU,
    1-00:00:00."""
    env = _env(tmp_path)
    r = _site(tmp_path, env, "set", "resources.lammps.MD.ntasks", "32")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Set [resources.lammps.MD] ntasks = 32 in" in r.stdout
    assert "Now: LAMMPS MD jobs --ntasks=32 -N 1 --cpus-per-task=1 --mem-per-cpu=2G -t 1-00:00:00" in r.stdout
    r = _site(tmp_path, env, "set", "resources.lammps.md.gpus", "2")      # a kind in any case
    assert r.returncode == 0, r.stdout + r.stderr
    assert "--gpus=2" in r.stdout
    r = _site(tmp_path, env, "set", "resources.qe.ntasks", "64")
    assert r.returncode == 0, r.stdout + r.stderr
    data = _data(tmp_path)
    assert data["resources"]["lammps"] == {"MD": {"ntasks": 32, "gpus": 2}}
    assert data["resources"]["qe"] == {"ntasks": 64}
    for bad in ("resources.qe.MD.ntasks", "resources.qe.gpus", "resources.lammps.FREQ.ntasks",
                "resources.lammps.MD.nothing"):
        r = _site(tmp_path, env, "set", bad, "4")
        assert r.returncode == 2 and f"{bad!r} is not a site setting" in r.stderr, (bad, r.stderr)
    r = _site(tmp_path, env, "set", "resources.lammps.gpus", "65")   # gpus 0 to 64 (brief PL-E §1.3 (a))
    assert r.returncode == 2 and "gpus is not a valid number (0 to 64): 65" in r.stderr


def test_valid_keys_list_the_code_keys():
    keys = site_edit.valid_keys()
    for k in ("lammps.gpu_device", "lammps.kokkos_cpu", "modules.lammps", "modules.lammps_gpu", "qe.pseudo_dir",
              "qe.pools", "modules.qe", "resources.lammps.gpus", "resources.qe.ntasks", "slurm.account",
              "resources.ntasks"):
        assert k in keys, k
    assert "resources.qe.gpus" not in keys
    assert "resources.lammps.<MD|OPT|SP>.<ntasks|nodes|cpus_per_task|mem|mem_per_cpu|walltime|auto|gpus>" in keys


def test_crystal_keys_still_behave_as_before(tmp_path):
    env = _env(tmp_path)
    r = _site(tmp_path, env, "set", "resources.ntasks", "16")
    assert r.returncode == 0, r.stdout + r.stderr
    # CRYSTAL's built-in 5G per CPU and 7 days, as tests/test_site_set.py:42 pins them (submitcrystal23.sh's #SBATCH lines)
    assert "Now: CRYSTAL jobs --ntasks=16 -N 1 --cpus-per-task=1 --mem-per-cpu=5G -t 7-00:00:00" in r.stdout
    r = _site(tmp_path, env, "set", "slurm.nothing", "x")
    assert r.returncode == 2 and "'slurm.nothing' is not a site setting" in r.stderr


def test_a_crystal_level_set_imports_no_code_backend(tmp_path):
    """REV-W18 finding 41 (third item): `mace site set resources.OPT.ntasks` on a site file of CRYSTAL keys imports
    no QE or LAMMPS module and no numpy (site_edit._owner answers from site.KNOWN before it asks the codes); a
    site file that names a code's table loads that code, as `mace site show` does (site.code_site_tables)."""
    import subprocess
    import sys

    from test_site_jobscript import MACE_CLI
    from test_startup_imports import parse_importtime
    env = _env(tmp_path)
    r = subprocess.run([sys.executable, "-X", "importtime", str(MACE_CLI), "--no-banner", "site", "set",
                        "resources.OPT.ntasks", "8"], cwd=tmp_path, env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _data(tmp_path)["resources"]["OPT"] == {"ntasks": 8}
    names = {name for name, _ in parse_importtime(r.stderr)}
    assert not {n for n in names if n.startswith(("mace.codes.qe", "mace.codes.lammps"))}, sorted(names)
    assert "numpy" not in names and "mace.codes.crystal.capabilities" not in names
