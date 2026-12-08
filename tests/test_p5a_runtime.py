"""P5-A: one CRYSTAL runtime owner, ``mace/codes/crystal/runtime.py``, and ``CrystalBackend.runtime``.

1. The probe moved without a change: in each constructed machine ``runtime.crystal_root()`` and
   ``preflight._module_probe()`` give what ``local_run.crystal_root()`` and the probe gave at
   a5c55bbe (the literals of ``BASE``).
2. ``CrystalBackend().runtime(site)``: the ``Runtime`` record of each machine.
3. ``local_run``'s and ``preflight``'s old names are aliases, and ``import mace.submission.local_run``
   (what ``mace --help`` loads) imports nothing new.
4. The listed change ``P5-preflight``: its cases, through ``tests/listed_p5_preflight.py``.

The machines are the fake ``module`` commands of ``listed_p5_preflight.make_world`` (a login
profile's function) and ``fake_modules.FakeModules`` (a Spack-style module that only sets PATH).
"""
import json
import os
import re
import subprocess
import sys

import pytest

import listed_p5_preflight as lp
from conftest import REPO_ROOT
from fake_modules import FakeModules

PIN = REPO_ROOT / "tests" / "data" / "listed_changes" / "P5-preflight.json"

# name: the make_world spec, or "fake:path" for FakeModules' Spack-style module
WORLDS = {
    "module-root": {"module": "present"},
    "purge-false": {"module": "present", "prgenv": True, "purge": False},
    "purge-true": {"module": "present", "prgenv": True},
    "no-module-loaded": {"module": "absent", "loaded": "crysCray"},
    "no-module-nothing": {"module": "absent"},
    "load-fails": {"module": "fails", "loaded": "crysCray"},
    "bin-dir": {"module": "present", "bin_dir": "crysGnu"},
    "scf-name": {"module": "present", "scf": "Pcrystal_test"},
    "root-from-path": "fake:path",
}
FOSS = "<T>/fm/mods/CRYSTAL_23-foss"

# local_run.crystal_root() and preflight._module_probe() at a5c55bbe, <T> = the machine's folder
BASE = {
    "module-root": (["module", "<T>/crysGnu"], "<T>/crysGnu"),
    "purge-false": (["module", "<T>/crysCray"], "<T>/crysCray"),
    "purge-true": (["module", "<T>/crysGnu"], "<T>/crysGnu"),
    "no-module-loaded": (["environment", "<T>/crysCray"], None),
    "no-module-nothing": (["environment", None], None),
    "load-fails": (["module", None], None),
    "bin-dir": (["site", "<T>/crysGnu/bin"], None),
    "scf-name": (["module", "<T>/crysGnu"], "<T>/crysGnu"),
    "root-from-path": (["module", FOSS], FOSS),
}


def _bins(where, scf="Pcrystal"):
    names = {"scf": scf, "prop": "Pproperties", "serial": "crystal"}
    return {k: f"{where}/{v}" if where else v for k, v in names.items()}


# CrystalBackend().runtime(None): modules, binaries, env
RECORDS = {
    "module-root": (["CRYSTAL/23"], _bins("<T>/crysGnu/bin"), {"EBROOTCRYSTAL": "<T>/crysGnu"}),
    "purge-false": (["CRYSTAL/23"], _bins("<T>/crysCray/bin"), {"EBROOTCRYSTAL": "<T>/crysCray"}),
    "purge-true": (["CRYSTAL/23"], _bins("<T>/crysGnu/bin"), {"EBROOTCRYSTAL": "<T>/crysGnu"}),
    "no-module-loaded": (["CRYSTAL/23"], _bins("<T>/crysCray/bin"), {}),
    "no-module-nothing": (["CRYSTAL/23"], _bins(None), {}),
    "load-fails": (["CRYSTAL/23"], _bins(None), {}),
    "bin-dir": ([], _bins("<T>/crysGnu/bin"), {"EBROOTCRYSTAL": "<T>/crysGnu"}),
    "scf-name": (["CRYSTAL/23"], _bins("<T>/crysGnu/bin", "Pcrystal_test"), {"EBROOTCRYSTAL": "<T>/crysGnu"}),
    "root-from-path": (["CRYSTAL/23-foss"], _bins(FOSS + "/bin"), {"EBROOTCRYSTAL": FOSS}),
}

_PROBE = """import dataclasses, json, sys
sys.path.insert(0, %r)
from mace.submission import local_run, preflight
out = {"local_run": list(local_run.crystal_root()), "probe": preflight._module_probe()}
try:
    from mace.codes.crystal import runtime
except ImportError:
    runtime = None
if runtime is not None:
    out["runtime"] = list(runtime.crystal_root())
    from mace.codes.base import Runtime
    from mace.codes.crystal.backend import CrystalBackend
    from mace.submission import site
    try:
        rt = CrystalBackend().runtime(None)
    except NotImplementedError as exc:
        out["record"] = str(exc)
    else:
        try:
            rt.code = "x"
            frozen = False
        except dataclasses.FrozenInstanceError:
            frozen = True
        try:
            rt.binaries["scf"] = "x"
            frozen_map = False
        except TypeError:
            frozen_map = True
        again = CrystalBackend().runtime(site.safe_load())
        out["record"] = {"is_runtime": isinstance(rt, Runtime), "code": rt.code, "modules": list(rt.modules),
                         "binaries": dict(rt.binaries), "env": dict(rt.env), "version": rt.version,
                         "version_source": rt.version_source, "gpu_device": rt.gpu_device,
                         "purge_before_callback": rt.purge_before_callback, "frozen": frozen,
                         "frozen_map": frozen_map, "same_with_site": again == rt}
print(json.dumps(out))
"""


def _env_for(tmp, spec):
    if spec == "fake:path":
        fm = FakeModules(tmp / "fm", {"CRYSTAL/23-foss": {"path": True}})
        (tmp / "home").mkdir(exist_ok=True)
        base = {k: v for k, v in os.environ.items()
                if not k.startswith(("SLURM_", "MACE_", "LMOD", "XDG_"))
                and k not in ("PYTHONPATH", "EBROOTCRYSTAL", "MODULESHOME", "LOADEDMODULES")}
        base.update(HOME=str(tmp / "home"), PATH="/usr/bin:/bin", XDG_CONFIG_HOME=str(tmp / "xdg"),
                    XDG_CACHE_HOME=str(tmp / "cache"), MACE_NO_BANNER="1", MACE_MODULES_NO_PROFILE="1",
                    MACE_SITE_GROUP_CONFIG="none", MACE_SITE_CONFIG=str(tmp / "site.toml"))
        (tmp / "site.toml").write_text("")
        return fm.env(base)
    return lp.make_world(tmp, spec)


def _norm(value, tmp):
    return json.loads(json.dumps(value).replace(str(tmp), "<T>"))


@pytest.fixture(scope="module")
def probed(tmp_path_factory):
    """Each machine probed once in a fresh interpreter: {name: (result, module calls logged?)}."""
    out = {}
    for name, spec in WORLDS.items():
        tmp = tmp_path_factory.mktemp(name).resolve()
        env = _env_for(tmp, spec)
        r = subprocess.run([sys.executable, "-c", _PROBE % str(REPO_ROOT)], env=env, cwd=str(tmp),
                           capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, (name, r.stderr[-2000:])
        out[name] = (_norm(json.loads(r.stdout.strip().splitlines()[-1]), tmp),
                     (tmp / "module_calls.log").exists())
    return out


# ------------------------------------------------------------------ 1. the move

@pytest.mark.parametrize("name", sorted(WORLDS))
def test_local_run_probe_as_at_base(probed, name):
    got, _ = probed[name]
    assert (got["local_run"], got["probe"]) == BASE[name]


@pytest.mark.parametrize("name", sorted(WORLDS))
def test_runtime_crystal_root_equals_base(probed, name):
    got, _ = probed[name]
    assert "runtime" in got, "mace.codes.crystal.runtime does not import"
    assert got["runtime"] == BASE[name][0]


def test_bin_dir_spawns_no_login_shell(probed):
    assert probed["bin-dir"][1] is False
    assert probed["module-root"][1] is True


# ------------------------------------------------------------------ 2. the record

@pytest.mark.parametrize("name", sorted(WORLDS))
def test_runtime_record(probed, name):
    got, _ = probed[name]
    rec = got.get("record")
    assert isinstance(rec, dict), rec
    modules, binaries, env = RECORDS[name]
    assert rec == {"is_runtime": True, "code": "crystal", "modules": modules, "binaries": binaries, "env": env,
                   "version": None, "version_source": None, "gpu_device": None,
                   "purge_before_callback": False, "frozen": True, "frozen_map": True, "same_with_site": True}


# ------------------------------------------------------------------ 3. aliases

def test_aliases():
    from mace.codes.crystal import runtime
    from mace.submission import local_run, preflight, site
    from mace.submission.local_run import SCRATCH_SUBDIR
    assert local_run.GENERATORS == site.TEMPLATES == runtime.generators()
    assert SCRATCH_SUBDIR == local_run.SCRATCH_SUBDIR == {"scf": "crys23", "prop": "crys23/prop"}
    assert local_run.CRYSTAL_MODULE == preflight.CRYSTAL_MODULE == site.DEFAULTS["crystal"][0]
    assert local_run.BINARIES == {"scf": "Pcrystal", "prop": "Pproperties"}
    with pytest.raises(AttributeError):
        local_run.NO_SUCH_NAME
    with pytest.raises(AttributeError):
        preflight.NO_SUCH_NAME


def test_local_run_import_loads_nothing_new():
    code = ("import sys; sys.path.insert(0, %r)\n"
            "import mace.submission.local_run\n"
            "print(sorted(m for m in sys.modules if m.startswith('mace.codes') or m == 'mace.submission.site'))"
            % str(REPO_ROOT))
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "[]"


def test_runtime_names_no_site():
    text = (REPO_ROOT / "mace" / "codes" / "crystal" / "runtime.py").read_text(encoding="utf-8")
    assert "CRYSTAL/23" not in text
    assert not re.search("mendoza", text, re.I)


# ------------------------------------------------------------------ 4. the listed change

def _pin_cases():
    return json.loads(PIN.read_text(encoding="utf-8"))["cases"]


def test_pin_cases_are_a_to_h():
    assert [c["id"][0] for c in _pin_cases()] == list("abcdefgh")


@pytest.mark.parametrize("case", _pin_cases(), ids=lambda c: c["id"])
def test_pin_case(case):
    assert lp.which_crystal(case["text"]) == case["expect"]
