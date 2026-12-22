"""The ML-environment installer (mace/preopt/mlip_install.py) behind `mace mlip
install` and the GUI's Set up ML environment, with a fake base Python whose
venv's pip only logs what it was asked (no network, nothing installed)."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import preopt_fixtures as F
from preopt_fixtures import preopt_sandbox  # noqa: E402,F401  (autouse: temp root, XDG dirs)

@pytest.fixture
def fake(tmp_path, monkeypatch):
    base, fenv = F.make_fake_base_python(tmp_path / "fakepy", tmp_path / "pip.log")
    log = tmp_path / "pip.log"
    for k, v in fenv.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("PYTHONPATH", "/opt/module/site-packages")   # the module's: must never reach pip
    from mace.preopt import mlip_install as MI
    real = MI.gpu_present
    monkeypatch.setattr(MI, "gpu_present", lambda: False)
    return {"python": str(base), "log": log, "MI": MI, "gpu_present": real}


def pip_calls(log):
    return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []


def test_plan_names_the_default_place_pins_licenses_and_size(fake, tmp_path):
    from mace.preopt import detect
    MI = fake["MI"]
    plan = MI.make_plan(backends=["mace-torch", "chgnet"], python=fake["python"])
    assert plan["dir"] == str(tmp_path / "data" / "mace-tool" / "mlip" / "venv") == str(detect.default_env_dir())
    assert plan["state"] == "new" and plan["problems"] == [] and plan["torch"] == "cpu"
    assert plan["pins"] == ["mace-torch==0.3.16", "chgnet==0.4.2"]
    assert [x["license"] for x in plan["licenses"]] == ["MIT", "BSD-3-Clause-LBNL"]
    assert plan["estimate_files"] > 40000 and plan["python_version"] == "3.12.2" and plan["python_why"] == "chosen"
    cmds = plan["commands"]
    assert cmds[0] == "unset PYTHONPATH" and "--upgrade pip" in cmds[2] and MI.CPU_INDEX in cmds[3]
    assert cmds[-1] == f"mace mlip setup --python {plan['dir']}/bin/python"
    with pytest.raises(MI.InstallError):
        MI.make_plan(backends=["evil-package"], python=fake["python"])


def test_every_installable_package_pins_torch_and_the_commands_name_it(fake):
    """torch 2.16.0 removed torch.jit.script, which mace-torch 0.3.16 uses: a plain `pip install torch` takes the
    newest torch, so the versions are written in the registry (fairchem-core 2.24.0 itself asks for torch~=2.13.0)."""
    from mace.preopt import registry
    MI = fake["MI"]
    pins = {m["id"]: m["code"].get("torch") for m in registry.load(scope=None, include_academic=True)}
    uma = {"meta-uma-s-1p1", "meta-uma-s-1p2"}
    assert len(pins) == 12 and pins == {k: "torch==2.13.0" if k in uma else "torch==2.14.1" for k in pins}
    for package in MI.packages():
        plan = MI.make_plan(backends=[package], python=fake["python"])
        want = "torch==2.13.0" if package == "fairchem-core" else "torch==2.14.1"
        assert plan["torch_spec"] == want and f"-m pip install '{want}' --index-url" in plan["commands"][3]
    steps = subprocess.run([sys.executable, str(F.REPO / "mace_cli"), "--no-banner", "mlip", "setup"],
                           capture_output=True, text=True, timeout=120).stdout
    line = "DIR/bin/pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cpu"
    assert line in steps and line in (F.REPO / "docs" / "preopt.md").read_text(encoding="utf-8")


WHEELS = "https://download.pytorch.org/whl/"
PYPI = ["--extra-index-url", "https://pypi.org/simple"]
CU126 = "sm_50 sm_60 sm_70 sm_75 sm_80 sm_86 sm_90"
CU130 = "sm_75 sm_80 sm_86 sm_90 sm_100 sm_120"


@pytest.fixture
def smi(fake, tmp_path, monkeypatch):
    """A stand-in nvidia-smi on PATH: ``smi(rows, listed, code)``, rows None for one that hangs."""
    MI, b = fake["MI"], tmp_path / "smi"
    monkeypatch.setattr(MI, "gpu_present", fake["gpu_present"])
    monkeypatch.setattr(MI, "SMI_TIMEOUT", 1.0)
    b.mkdir()
    monkeypatch.setenv("PATH", f"{b}:/usr/bin:/bin")

    def make(rows, listed=True, code=0):
        body = "sleep 30" if rows is None else "cat <<'E'\n" + "\n".join(rows) + f"\nE\nexit {code}"
        (b / "nvidia-smi").write_text(f"#!/bin/sh\nif [ \"$1\" = -L ]; then {'echo GPU 0: a card' if listed else 'exit 9'}; exit 0; fi\n"
                                      + body + "\n")
        (b / "nvidia-smi").chmod(0o755)
    return make


V100, A100, RTX5090 = "7.0, Tesla V100S-PCIE-32GB", "8.0, NVIDIA A100-SXM4-80GB", "12.0, NVIDIA GeForce RTX 5090"


@pytest.mark.parametrize("rows, listed, code, build, warning", (
    ([V100], True, 0, "cu126", ""),
    ([A100], True, 0, "cu126", ""),
    ([RTX5090], True, 0, "cu130", ""),
    ([A100, RTX5090], True, 0, "cu130", ""),                          # cu130 serves both
    ([V100, RTX5090], True, 0, "cu130", "this build (cu130) does not run on the Tesla V100S-PCIE-32GB here"),
    (["No devices were found"], False, 6, "cpu", "a GPU build of torch was asked for, but no NVIDIA GPU answers here"),
    (['Field "compute_cap" is not a valid field to query.'], True, 2, "pypi", "nvidia-smi does not say which GPU this is"),
    (["[N/A], a card", "%%%"], True, 0, "pypi", "nvidia-smi does not say which GPU this is"),
    (None, False, 0, "cpu", "a GPU build of torch was asked for, but no NVIDIA GPU answers here"),
    (None, True, 0, "pypi", "nvidia-smi does not say which GPU this is"),
))
def test_gpu_takes_the_build_with_kernels_for_the_cards_here(fake, smi, rows, listed, code, build, warning):
    MI = fake["MI"]
    smi(rows, listed, code)
    plan = MI.make_plan(backends=["mace-torch"], gpu=True, python=fake["python"])
    index = ["--index-url", WHEELS + build] + (PYPI if build != "cpu" else []) if build != "pypi" else []
    assert plan["torch"] == ("cpu" if build == "cpu" else "gpu") and plan["torch_build"] == build
    assert MI.torch_steps(plan) == [["install", "torch==2.14.1"] + index]
    said = [w for w in plan["warnings"] if "build" in w]
    assert len(said) == bool(warning) and all(w.startswith(warning) for w in said)
    assert all("not for a V100 or older" in w for w in said if build == "pypi")


def test_gpu_asked_without_a_gpu_installs_the_cpu_build(fake, monkeypatch):
    MI = fake["MI"]
    monkeypatch.setattr(MI.shutil, "which", lambda name: None)
    plan = MI.make_plan(backends=["mace-torch"], gpu=True, python=fake["python"])
    assert plan["torch"] == "cpu" and any("no NVIDIA GPU" in w for w in plan["warnings"])
    assert any("run the same command on a node with a GPU" in w for w in plan["warnings"])


@pytest.mark.parametrize("rows, build, index", (("", "cpu", "cpu"), ([V100], "cu126", "cu126"),
                                                ([RTX5090], "cu130", "cu130"), (["[N/A], a card"], "pypi", None)))
def test_torchvision_comes_from_torchs_own_index(fake, smi, rows, build, index):
    """pip took PyPI's torchvision 0.29.2 (CUDA 13) beside torch 2.14.1+cu126 when it could see both indexes, and
    beside a CPU torch it does not load ("operator torchvision::nms does not exist"); 2026-12-21."""
    MI = fake["MI"]
    if rows:
        smi(rows)
    plan = MI.make_plan(backends=["mattersim"], gpu=bool(rows), python=fake["python"])
    MI.install(plan, log=lambda s: None)
    calls = [c["argv"] for c in pip_calls(fake["log"])]
    assert plan["torch_build"] == build and calls[1][:2] == ["install", "torch==2.14.1"]
    assert calls[2] == ["install", "torch==2.14.1", "torchvision", "torchaudio"] + (["--index-url", WHEELS + index] if index else [])
    assert calls[3] == ["install", "mattersim==1.2.5"]
    assert plan["commands"][3:6] == [f"{plan['dir']}/bin/python -m pip " + " ".join(c).replace("torch==2.14.1", "'torch==2.14.1'")
                                     for c in calls[1:4]]


@pytest.mark.parametrize("after, ok", (("torch-2.14.1+cu126", True), ("torch-2.16.0", False)))
def test_a_package_install_that_replaces_torch_fails(fake, monkeypatch, after, ok):
    MI = fake["MI"]
    plan = MI.make_plan(backends=["chgnet"], python=fake["python"])
    site = Path(plan["dir"]) / "lib" / "python3.12" / "site-packages"
    real = MI.run_step

    def step(argv, *a, **k):
        if "torch==2.14.1" in argv:
            (site / "torch-2.14.1+cu126.dist-info").mkdir(parents=True)
        if "chgnet==0.4.2" in argv:
            (site / "torch-2.14.1+cu126.dist-info").rename(site / f"{after}.dist-info")
        return real(argv, *a, **k)
    monkeypatch.setattr(MI, "run_step", step)
    if ok:
        assert MI.install(plan, log=lambda s: None)["ok"]
        return
    with pytest.raises(MI.InstallError, match=r"replaced torch-2\.14\.1\+cu126 by torch-2\.16\.0"):
        MI.install(plan, log=lambda s: None)


GONE = ["uninstall", "-y", "torch", "torchvision", "torchaudio"]


@pytest.mark.parametrize("look, flags, rc, rows, backends, first, note", (
    # without --gpu: a working torch stays, CPU or CUDA
    (["2.15.0+cu132", "13.2", False], CU130, 0, None, "chgnet", [], "the environment's torch 2.15.0+cu132 (CUDA build) works and stays"),
    (["2.14.1+cpu", None, False], "", 0, None, "chgnet", [], "the environment's torch 2.14.1+cpu (CPU build) works and stays"),
    # one that is too new, too old for the package, or does not import goes
    (["2.16.0+cu132", "13.2", False], CU130, 0, None, "mace-torch", ["cpu"], "replaces the environment's torch 2.16.0+cu132 (CUDA build)"),
    (["2.5.1+cu124", "12.4", False], CU126, 0, None, "orb-models", ["cpu"], "replaces the environment's torch 2.5.1+cu124 (CUDA build)"),
    (["2.14.1+cpu", None, False], "", 1, None, "chgnet", ["cpu"], "replaces the environment's torch 2.14.1+cpu (CPU build)"),
    # with --gpu: a CPU torch goes; a CUDA one stays when it has kernels for the card, or no card is seen
    (["2.14.1+cpu", None, False], "", 0, [V100], "chgnet", ["cu126"], "replaces the environment's torch 2.14.1+cpu (CPU build)"),
    (["2.14.1+cu130", "13.0", False], CU130, 0, [V100], "chgnet", ["cu126"], "replaces the environment's torch 2.14.1+cu130 (CUDA build)"),
    (["2.14.1+cu126", "12.6", False], CU126, 0, [V100], "chgnet", [], "the environment's torch 2.14.1+cu126 (CUDA build) works and stays"),
    (["2.14.1+cu126", "12.6", False], CU126, 0, ["none"], "chgnet", [], "the environment's torch 2.14.1+cu126 (CUDA build) works and stays"),
    (["2.15.0+cu132", "13.2", False], CU130, 0, [V100, RTX5090], "chgnet", [], "the environment's torch 2.15.0+cu132 (CUDA build) works and stays"),
))
def test_an_environments_torch_stays_when_it_works(fake, smi, monkeypatch, look, flags, rc, rows, backends, first, note):
    MI = fake["MI"]
    smi(rows or [V100])
    MI.install(MI.make_plan(backends=["chgnet"], python=fake["python"]), log=lambda s: None)
    monkeypatch.setenv("FAKE_TORCH", json.dumps([look, flags, rc, 0]))
    plan = MI.make_plan(backends=[backends], gpu=rows is not None, python=fake["python"])
    want = [GONE, ["install", "torch==2.14.1", "--index-url", WHEELS + first[0]] + (PYPI if first[0] != "cpu" else [])] if first else []
    assert MI.torch_steps(plan) == want and plan["torch_note"] == note
    assert plan["torch"] == ("cpu" if (first or [look[0]])[0].endswith("cpu") else "gpu")
    assert not any("newer cards" in w for w in plan["warnings"])


def test_gpu_asked_without_a_gpu_leaves_a_working_torch(fake, smi, monkeypatch):
    MI = fake["MI"]
    smi(["No devices were found"], False, 6)
    MI.install(MI.make_plan(backends=["chgnet"], python=fake["python"]), log=lambda s: None)
    monkeypatch.setenv("FAKE_TORCH", json.dumps([["2.14.1+cu126", "12.6", False], CU126, 0, 0]))
    plan = MI.make_plan(backends=["chgnet"], gpu=True, python=fake["python"])
    said = " ".join(plan["warnings"])
    assert plan["torch_keeps"] and MI.torch_steps(plan) == [] and plan["torch"] == "gpu"
    assert "the installed torch stays" in said and "installing the CPU build" not in said


def test_a_kept_or_replaced_torch_keeps_its_torchvision_with_it(fake, smi, monkeypatch):
    MI = fake["MI"]
    smi([V100])
    MI.install(MI.make_plan(backends=["chgnet"], python=fake["python"]), log=lambda s: None)
    monkeypatch.setenv("FAKE_TORCH", json.dumps([["2.15.0+cu132", "13.2", False], CU130, 0, 0]))
    plan = MI.make_plan(backends=["mattersim"], python=fake["python"])
    assert MI.torch_steps(plan) == [["install", "torch==2.15.0", "torchvision", "torchaudio", "--index-url", WHEELS + "cu132"]]
    monkeypatch.setenv("FAKE_TORCH", json.dumps([["2.14.1+cpu", None, True], "", 0, 0]))
    plan = MI.make_plan(backends=["mace-torch"], gpu=True, python=fake["python"])      # MatterSim is in there too
    assert [s[0] for s in MI.torch_steps(plan)] == ["uninstall", "install", "install"]
    assert MI.torch_steps(plan)[2] == ["install", "torch==2.14.1", "torchvision", "torchaudio", "--index-url", WHEELS + "cu126"]


def test_a_torch_that_is_slow_to_import_stays(fake, smi, monkeypatch):
    from mace.preopt import detect
    MI = fake["MI"]
    smi([V100])
    MI.install(MI.make_plan(backends=["chgnet"], python=fake["python"]), log=lambda s: None)
    monkeypatch.setenv("FAKE_TORCH", json.dumps([["2.14.1+cu126", "12.6", False], CU126, 0, 30]))
    monkeypatch.setattr(detect, "PROBE_TIMEOUT_CLI", 2.0)
    for gpu in (False, True):
        plan = MI.make_plan(backends=["chgnet"], gpu=gpu, python=fake["python"])
        assert plan["torch_keeps"] and MI.torch_steps(plan) == []


@pytest.mark.parametrize("status, kept", (("timeout", True), ("failed", False)))
def test_an_environment_that_is_only_slow_is_kept(fake, monkeypatch, tmp_path, status, kept):
    """A real mattersim environment did not answer in 60 s once (2026-12-21): it was finished, not broken."""
    from mace.preopt import detect
    MI, limits, d = fake["MI"], [], tmp_path / "env"

    def probe(py, timeout, recheck):
        limits.append(timeout)
        return {"status": status, "reason": "a stand-in"}
    monkeypatch.setattr(detect, "probe", probe)
    plan = MI.make_plan(str(d), ["chgnet"], python=fake["python"])
    with pytest.raises(MI.InstallError) as exc:
        MI.install(plan, log=lambda s: None)
    assert limits == [300.0] and d.exists() is kept and not detect.config_path().exists()
    assert (f"{d} was kept. Check and record it with: mace mlip setup --python {d}/bin/python" in str(exc.value)) is kept


def test_install_runs_the_steps_without_pythonpath_and_records(fake):
    from mace.preopt import detect
    MI = fake["MI"]
    plan = MI.make_plan(backends=["chgnet"], python=fake["python"])
    lines = []
    res = MI.install(plan, log=lines.append)
    calls = pip_calls(fake["log"])
    assert [c["argv"][:2] for c in calls] == [["install", "--upgrade"], ["install", "torch==2.14.1"], ["install", "chgnet==0.4.2"],
                                              ["check"]]
    assert calls[1]["argv"] == ["install", "torch==2.14.1", "--index-url", MI.CPU_INDEX]
    assert not any(c["pythonpath"] for c in calls)
    py = str(Path(plan["dir"]) / "bin" / "python")
    assert res["ok"] and res["python"] == py and detect.python_source() == (py, f"recorded in {detect.config_path()}")
    assert any("Collecting things (fake pip)" in x for x in lines) and any(x.startswith("== ") for x in lines)
    # a second run repairs in place: no new venv, the same pip steps
    plan2 = MI.make_plan(backends=["chgnet"], python=fake["python"])
    assert plan2["state"] == "existing"
    MI.install(plan2, log=lambda s: None)
    assert len(pip_calls(fake["log"])) == 8


def test_a_failed_install_removes_only_the_folder_it_created(fake, monkeypatch):
    from mace.preopt import detect
    MI = fake["MI"]
    monkeypatch.setenv("FAKE_PIP_FAIL", "torch")
    plan = MI.make_plan(backends=["chgnet"], python=fake["python"])
    lines = []
    with pytest.raises(MI.InstallError) as exc:
        MI.install(plan, log=lines.append)
    assert "the torch install failed" in str(exc.value) and "removed" in str(exc.value)
    assert not Path(plan["dir"]).exists() and detect.python_source() == (None, "")
    assert any(x.startswith("Removed ") for x in lines)
    # an environment that was there before stays, whatever fails
    monkeypatch.delenv("FAKE_PIP_FAIL")
    MI.install(MI.make_plan(backends=["chgnet"], python=fake["python"]), log=lambda s: None)
    monkeypatch.setenv("FAKE_PIP_FAIL", "chgnet")
    with pytest.raises(MI.InstallError):
        MI.install(MI.make_plan(backends=["chgnet"], python=fake["python"]), log=lambda s: None)
    assert (Path(plan["dir"]) / "bin" / "python").is_file()


def test_an_empty_folder_is_used_and_emptied_again_on_failure(fake, tmp_path, monkeypatch):
    MI = fake["MI"]
    d = tmp_path / "mine"
    d.mkdir()
    monkeypatch.setenv("FAKE_PIP_FAIL", "check")       # pip check failing is only a warning
    plan = MI.make_plan(str(d), backends=["chgnet"], python=fake["python"])
    assert plan["state"] == "empty"
    MI.install(plan, log=lambda s: None)
    monkeypatch.setenv("FAKE_PIP_FAIL", "upgrade")
    (d2 := tmp_path / "mine2").mkdir()
    with pytest.raises(MI.InstallError):
        MI.install(MI.make_plan(str(d2), backends=["chgnet"], python=fake["python"]), log=lambda s: None)
    assert d2.is_dir() and not any(d2.iterdir())


def test_a_folder_that_is_not_an_environment_is_refused(fake, tmp_path):
    MI = fake["MI"]
    d = tmp_path / "busy"
    d.mkdir()
    (d / "thesis.tex").write_text("x")
    plan = MI.make_plan(str(d), backends=["chgnet"], python=fake["python"])
    assert plan["problems"] and "not a Python environment" in plan["problems"][0]
    with pytest.raises(MI.InstallError):
        MI.install(plan, log=lambda s: None)
    assert (d / "thesis.tex").read_text() == "x"


def test_cancel_stops_the_child_and_rolls_back(fake, monkeypatch):
    MI = fake["MI"]
    monkeypatch.setenv("FAKE_PIP_SLEEP", "chgnet:60")
    plan = MI.make_plan(backends=["chgnet"], python=fake["python"])
    flag = threading.Event()
    threading.Timer(1.5, flag.set).start()
    t0 = time.monotonic()
    with pytest.raises(MI.InstallCanceled):
        MI.install(plan, log=lambda s: None, canceled=flag.is_set)
    assert time.monotonic() - t0 < 20 and not Path(plan["dir"]).exists()


QUOTA = """Disk quotas for user someone (uid 1000):
     Filesystem  blocks   quota   limit   grace   files   quota   limit   grace
hpcc-ib.vast.example.edu:/home 58022588  104857600 131072000          971543  1000000 1000000
/dev/sdb1  10*  20  30  7days  1  2  3
"""


def test_quota_rows_and_the_ninety_percent_warning(fake, monkeypatch, tmp_path):
    MI = fake["MI"]
    rows = MI.parse_quota(QUOTA)
    assert rows[0]["files"] == 971543 and rows[0]["files_quota"] == 1000000 and rows[1]["used_kb"] == 10
    monkeypatch.setattr(MI, "_mount_source", lambda p: "hpcc-dmz.vast.example.edu:/home")   # same export, other name
    q = MI.quota_check(tmp_path, 1500, 46000, runner=lambda: QUOTA)
    assert q["available"] and q["files_quota"] == 1000000
    assert len(q["warnings"]) == 1 and "file quota" in q["warnings"][0] and "102 %" in q["warnings"][0]
    plan = MI.make_plan(backends=["chgnet"], python=fake["python"], quota_runner=lambda: QUOTA)
    assert any("file quota" in w for w in plan["warnings"])
    assert MI.quota_check(tmp_path, 1, 1, runner=lambda: None) == {"available": False, "warnings": []}


def test_no_python_310_is_a_problem_not_a_crash(fake, monkeypatch, tmp_path):
    MI = fake["MI"]
    old = tmp_path / "py39"
    old.write_text("#!/bin/sh\necho 3 9 18\n")
    old.chmod(0o755)
    plan = MI.make_plan(backends=["chgnet"], python=str(old))
    assert plan["problems"] and "3.10 or newer" in plan["problems"][0] and plan["commands"] == []


def mace(*args, env=None, stdin=subprocess.DEVNULL):
    e = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    e.update(env or {})
    r = subprocess.run([sys.executable, str(F.REPO / "mace_cli"), "--no-banner", "mlip", *args], env=e,
                       cwd=os.environ["TMPDIR"], stdin=stdin, capture_output=True, text=True, timeout=300)
    return r.returncode, r.stdout + r.stderr


def test_cli_install_dry_run_refusal_and_a_real_run(fake, tmp_path):
    d = tmp_path / "env"
    rc, out = mace("install", "--dir", str(d), "--python", fake["python"], "--backend", "chgnet", "--dry-run")
    assert rc == 0 and "chgnet==0.4.2" in out and "code BSD-3-Clause-LBNL" in out and "The same steps by hand" in out
    assert not d.exists()
    rc, out = mace("install", "--dir", str(d), "--python", fake["python"], "--backend", "chgnet", "--no-fetch")
    assert rc == 2 and "pass --yes" in out and not d.exists()
    rc, out = mace("install", "--dir", str(d), "--python", fake["python"], "--backend", "chgnet", "--no-fetch", "--yes")
    assert rc == 0, out
    assert "The ML environment is ready" in out and "Upgrading pip" in out
    rec = json.loads((tmp_path / "config" / "mace" / "mlip.json").read_text())
    assert rec["python"] == str(d / "bin" / "python")
    rc, out = mace("install", "--backend", "nonsense", "--python", fake["python"], "--yes")
    assert rc == 2 and "unknown package" in out
    rc, out = mace("setup")
    assert "`mace mlip install` makes the ML environment for you" in out


def test_named_environments_are_found_recorded_and_kept_apart(tmp_path, monkeypatch):
    """A model whose pins conflict with mace-torch's runs in its own venv
    (registry ``env``): venv-<env> in the default place, envs.<env> in mlip.json,
    MACE_MLIP_PYTHON_<ENV>; the default environment is unaffected."""
    from mace.preopt import detect
    assert detect.default_env_dir("fairchem") == tmp_path / "data" / "mace-tool" / "mlip" / "venv-fairchem"
    fake = F.make_fake_python(detect.default_env_dir("fairchem"))
    assert detect.python_source("fairchem") == (str(fake), "the default location")
    assert detect.python_source() == (None, "")
    assert detect.configured_python({"id": "x", "env": "fairchem"}) == str(fake)
    other = F.make_fake_python(tmp_path / "elsewhere")
    detect.save_python(str(other), "fairchem")
    rec = json.loads(detect.config_path().read_text())
    assert rec == {"envs": {"fairchem": str(other)}}
    assert detect.python_source("fairchem")[0] == str(other) and detect.python_source() == (None, "")
    monkeypatch.setenv("MACE_MLIP_PYTHON_FAIRCHEM", str(fake))
    assert detect.python_source("fairchem") == (str(fake), "MACE_MLIP_PYTHON_FAIRCHEM")
