"""The Python packages installer (``mace.setup.pyextras``) and ``mace setup install python``, through the real
``mace_cli`` in a subprocess wherever the command line is the subject.

Nothing is installed and nothing reaches an index. The child's pip is a fake (MACE_TEST_HOOKS=1 and
MACE_TEST_SETUP_PIP, ``fake_pip``): it logs every argument list MACE gives it, answers the dry run with the report a
test sets (its distributions are small wheels the test writes with ``zipfile``, so the plan counts their files with
the formula), "installs" by writing a package folder into the test's own folder and keeps what it "installed" for
``pip list``. The child sees the Python it runs as a test sets it (``sitecustomize`` on its PYTHONPATH, the form of
tests/test_bld_optional_deps.py): ``sysconfig``'s purelib (a writable folder, or one that does not exist: a Python
this account cannot change), the Builder's conda check, and the packages the fake installed (only those: the item's
module is found in the test's folder or nowhere). Every child runs in a home of its own (``setup_env``).

Sources of the expected values: the allow-list is requirements-optional.txt minus requirements.txt (read here with
``status.python_items``, S1a's parser); the plan's line is the fake's own log of what ran; the file counts are the
brief's formula worked by hand for the wheels written here (each derivation beside its number); the sentences are
section 8's, typed once here.
"""
import json
import os
import shlex
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path

import pytest

from test_uxr2_SETUP_status import DROP, by_id, listed, mace, setup_env

NOT_LISTED = "is not an optional package MACE lists (mace setup list --page python)"
CONDA_WORDS = ("conda-forge's build: run it in a terminal; MACE does not run conda, because a conda install cannot be "
               "undone from here.")
NO_TTY = "stdin is not a terminal: pass --yes to go ahead."
BAD_NAMES = ["./x", "https://x/y.whl", "pymatgen<2027", "pymatgen;touch x", "--index-url=x", "-e .", "notapackage"]
SECRET = "s3cr3t-SENTINEL-91be"

FAKE = r'''#!{python}
"""Test-only fake pip: logs its arguments, answers from {conf}."""
import json, os, shutil, sys, time
CONF = {conf!r}
conf = json.load(open(CONF))
argv = sys.argv[1:]
with open(conf["log"], "a") as fh:
    fh.write(json.dumps(argv) + "\n")
args = argv[3:] if argv[1:3] == ["-m", "pip"] else argv[1:]


def save():
    with open(CONF, "w") as fh:
        json.dump(conf, fh)


def folder(name):
    mod = conf["modules"].get(name)
    return os.path.join(conf["site"], mod) if mod else None


if args[:1] == ["list"]:
    print(json.dumps([{{"name": k, "version": v}} for k, v in conf["installed"].items()]))
    sys.exit(0)
if args[:1] == ["uninstall"]:
    for n in args[1:]:
        if not n.startswith("-"):
            conf["installed"].pop(n, None)
            if folder(n) and os.path.isdir(folder(n)):
                shutil.rmtree(folder(n))
    save()
    sys.exit(0)
if args[:1] == ["install"]:
    for line in conf.get("say", []):
        print(line, flush=True)
    if "--dry-run" in args:
        if conf.get("no_index"):
            print("ERROR: No matching distribution found for bsym<3", file=sys.stderr)
            sys.exit(1)
        print(json.dumps({{"version": "1", "install": [
            {{"metadata": {{"name": e["name"], "version": e["version"]}}, "download_info": {{"url": e["url"]}},
             "requested": e.get("requested", False)}} for e in conf["report"]]}}, indent=2))
        sys.exit(0)
    for i, e in enumerate(conf["report"]):
        if conf.get("fail_after") is not None and i >= conf["fail_after"]:
            print("ERROR: a build failed", file=sys.stderr)
            sys.exit(1)
        name = e["name"].lower()
        conf["installed"][name] = e["version"]
        if folder(name):
            os.makedirs(folder(name), exist_ok=True)
            with open(os.path.join(folder(name), "__init__.py"), "w") as fh:
                fh.write("raise ImportError('a broken build')\n" if name in conf.get("broken", []) else "")
        save()
    time.sleep(conf.get("sleep", 0))
    # "hold": the install runs until that file is gone (at most "hold_max" s); each whole line written into it is
    # printed as it comes, so a capture can show a running install's latest line
    hold, said, end = conf.get("hold"), 0, time.time() + conf.get("hold_max", 600)
    while hold and os.path.exists(hold) and time.time() < end:
        with open(hold) as fh:
            text = fh.read()
        new = text[:text.rfind("\n") + 1].splitlines()[said:]
        for line in new:
            print(line, flush=True)
        said += len(new)
        time.sleep(0.05)
    sys.exit(0)
sys.exit(3)
'''

SITECUSTOMIZE = '''"""Test-only: the Python a child of the Python packages tests runs, as the test sets it.

FAKE_PURELIB is sysconfig's purelib; FAKE_CONDA ("1" or "0") is the Builder's conda check; a package named in
FAKE_ONLY is found in FAKE_SITE only (what the fake pip installed), else nowhere."""
import importlib.machinery
import importlib.util
import os
import sys
import sysconfig

_HERE = os.path.dirname(os.path.abspath(__file__))
_SITE = os.environ.get("FAKE_SITE", "")
_ONLY = frozenset(n for n in os.environ.get("FAKE_ONLY", "").split(",") if n)
_PURE = os.environ.get("FAKE_PURELIB")
_CONDA = os.environ.get("FAKE_CONDA")


class _Fake:
    def find_spec(self, fullname, path=None, target=None):
        if path is None and fullname.partition(".")[0] in _ONLY:
            spec = importlib.machinery.PathFinder.find_spec(fullname, [_SITE])
            if spec is None:
                raise ModuleNotFoundError("No module named %r" % fullname, name=fullname)
            return spec
        if fullname == "mace.builder.deps" and _CONDA is not None:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            run = spec.loader.exec_module

            def exec_module(module, run=run):
                run(module)
                module._conda_env = lambda: _CONDA == "1"
            spec.loader.exec_module = exec_module
            return spec
        return None


sys.meta_path.insert(0, _Fake())
if _PURE:
    _paths = sysconfig.get_paths
    sysconfig.get_paths = lambda *a, **k: dict(_paths(*a, **k), purelib=_PURE)
_rest = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]
_spec = importlib.machinery.PathFinder.find_spec("sitecustomize", _rest)
if _spec is not None and _spec.loader is not None:
    _spec.loader.exec_module(importlib.util.module_from_spec(_spec))
'''


def wheel(folder, name, version, modules, scripts=()):
    """A small wheel ``<name>-<version>-py3-none-any.whl`` with ``modules`` (paths in the wheel) and a RECORD that
    lists every member and itself; ``scripts`` are console entry points."""
    folder.mkdir(parents=True, exist_ok=True)
    info = f"{name}-{version}.dist-info"
    members = {m: "" for m in modules}
    members[f"{info}/METADATA"] = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    members[f"{info}/WHEEL"] = "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    if scripts:
        members[f"{info}/entry_points.txt"] = "[console_scripts]\n" + "".join(f"{s} = {name}:main\n" for s in scripts)
    record = "".join(f"{m},,\n" for m in members) + f"{info}/RECORD,,\n"
    path = folder / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as z:
        for m, body in members.items():
            z.writestr(m, body)
        z.writestr(f"{info}/RECORD", record)
    return path


#: bsym's wheel: 5 RECORD lines (2 .py, METADATA, WHEEL, RECORD) + INSTALLER + REQUESTED = 7 files, 2 .pyc,
#: 2 folders (bsym, the dist-info), 1 __pycache__ -> 12
BSYM_FILES = 12
#: depdist's wheel (a dependency, not requested): 4 RECORD lines (1 .py, METADATA, WHEEL, RECORD) + INSTALLER = 5
#: files, 1 .pyc, 2 folders, 1 __pycache__ -> 9
DEP_FILES = 9


class Fake:
    """The fake pip, its configuration, its site folder and the child's environment."""

    def __init__(self, tmp_path, *, conda="0", purelib=True):
        self.tmp = Path(tmp_path)
        self.site = self.tmp / "fakesite"
        self.site.mkdir(exist_ok=True)
        idx = self.tmp / "index"
        bsym = wheel(idx, "bsym", "2.2.0", ["bsym/__init__.py", "bsym/core.py"])
        dep = wheel(idx, "depdist", "1.0", ["depdist/__init__.py"])
        self.log = self.tmp / "pip-log.jsonl"
        self.conf_path = self.tmp / "fake.json"
        self.conf = {"log": str(self.log), "site": str(self.site), "installed": {"seedpkg": "1.0"},
                     "modules": {"bsym": "bsym", "depdist": "depdist", "icet": "icet"},
                     "report": [{"name": "bsym", "version": "2.2.0", "url": bsym.as_uri(), "requested": True},
                                {"name": "depdist", "version": "1.0", "url": dep.as_uri()}]}
        self.save()
        self.pip = self.tmp / "fakepip"
        self.pip.write_text(FAKE.format(python=sys.executable, conf=str(self.conf_path)))
        self.pip.chmod(0o755)
        sc = self.tmp / "fakesc"
        sc.mkdir(exist_ok=True)
        (sc / "sitecustomize.py").write_text(SITECUSTOMIZE)
        self.purelib = self.tmp / ("purelib" if purelib else "no-such-folder")
        if purelib:
            self.purelib.mkdir(exist_ok=True)
        self.env = setup_env(self.tmp, PYTHONPATH=str(sc), MACE_TEST_HOOKS="1", MACE_TEST_SETUP_PIP=str(self.pip),
                             FAKE_SITE=str(self.site), FAKE_ONLY="bsym,depdist,icet", FAKE_PURELIB=str(self.purelib),
                             FAKE_CONDA=conda, PYTHONNOUSERSITE="1")

    def save(self):
        self.conf_path.write_text(json.dumps(self.conf))

    def load(self):
        return json.loads(self.conf_path.read_text())

    def calls(self):
        return [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []

    def run(self, *args, **kw):
        return mace(self.tmp, "setup", "install", "python", *args, env=self.env, **kw)


def runs_line(stdout):
    lines = [x for x in stdout.splitlines() if x.startswith("MACE runs: ")]
    assert len(lines) == 1, stdout
    return shlex.split(lines[0][len("MACE runs: "):])


DRY = ["--dry-run", "--report", "-", "--quiet"]


# ---------------------------------------------------------------- B2: one list
def test_the_plan_line_the_dry_run_and_the_install_are_one_list(tmp_path):
    f = Fake(tmp_path)
    r = f.run("bsym", "--yes")
    assert r.returncode == 0, r.stdout + r.stderr
    shown = runs_line(r.stdout)
    installs = [c[1:] for c in f.calls() if c[1:4] == ["-m", "pip", "install"]]
    dry = [c for c in installs if "--dry-run" in c]
    real = [c for c in installs if "--dry-run" not in c]
    assert len(dry) == 2 and len(real) == 1, f.calls()     # the plan, the plan again at the start, the install
    assert all(c[-4:] == DRY for c in dry)
    exe = f.calls()[0][0]
    assert shown == [exe] + real[0] == [exe] + dry[0][:-4] == [exe] + dry[1][:-4]
    assert shown == [exe, "-m", "pip", "install", "bsym<3"]


# ---------------------------------------------------------------- the plan, printed
def test_dry_run_prints_the_plan_and_runs_nothing(tmp_path):
    f = Fake(tmp_path)
    r = f.run("bsym", "--dry-run")
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert "MACE runs: " in out and "bsym<3" in out
    total = BSYM_FILES + DEP_FILES
    size = [x for x in out.splitlines() if x.startswith("About ")]
    assert len(size) == 1 and size[0].endswith(f"MB and about {total} files once installed."), out
    quota = [x for x in out.splitlines() if x.startswith(("Your quota on ", "No quota could be read for "))]
    assert len(quota) == 1 and quota[0].endswith(f" and {total} files."), out
    assert "GB free" in out or "TB free" in out
    assert [c for c in f.calls() if "--dry-run" not in c] == [], f.calls()


def _home_plan(monkeypatch, tmp_path, report, *, conda=False, writable=True, which=True):
    """In this process: the purelib, the conda check and the compiler as a test sets them; pip's dry run answers
    ``report``."""
    from mace.builder import deps
    purelib = tmp_path / ("purelib" if writable else "no-such-folder")
    if writable:
        purelib.mkdir(exist_ok=True)
    real = sysconfig.get_paths
    monkeypatch.setattr(sysconfig, "get_paths", lambda *a, **k: dict(real(*a, **k), purelib=str(purelib)))
    monkeypatch.setattr(deps, "_conda_env", lambda: conda)
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    monkeypatch.setattr(deps.site, "ENABLE_USER_SITE", False)
    if not which:
        import mace.setup.pyextras as px
        monkeypatch.setattr(px.shutil, "which", lambda *a, **k: None)
    seen = []

    def runner(argv):
        seen.append(list(argv))
        return 0, "WARNING: a warning before the report\n" + json.dumps({"version": "1", "install": [
            {"metadata": {"name": n, "version": v}, "download_info": {"url": u}, "requested": q}
            for n, v, u, q in report]}, indent=2)
    return runner, seen


def test_a_distribution_the_formula_cannot_count_makes_it_at_least(monkeypatch, tmp_path):
    from mace.setup import pyextras
    whl = wheel(tmp_path / "idx", "bsym", "2.2.0", ["bsym/__init__.py", "bsym/core.py"])
    runner, _ = _home_plan(monkeypatch, tmp_path, [("bsym", "2.2.0", whl.as_uri(), True),
                                                   ("nowhere-dist", "0.1", "https://idx.example/nowhere-0.1.tar.gz",
                                                    False)])
    plan = pyextras.make_plan(["bsym"], index_runner=runner, quota_runner=lambda: None)
    assert plan["files"] == BSYM_FILES + pyextras.MIN_FILES and not plan["files_exact"]
    assert "and at least %d files once installed." % plan["files"] in plan["size"], plan["size"]


def _table(path, used_kb, quota_kb, files, files_quota):
    from mace.preopt import mlip_install as mi
    src = mi._mount_source(Path(path))
    assert src, "no mount source for the test folder"
    return ("Disk quotas for user someone (uid 1000):\n"
            "     Filesystem  blocks   quota   limit   grace   files   quota   limit   grace\n"
            f"{src} {used_kb} {quota_kb} {quota_kb} {files} {files_quota} {files_quota}\n")


def test_the_quota_line_carries_the_file_count_in_both_its_forms(monkeypatch, tmp_path):
    from mace.setup import pyextras
    whl = wheel(tmp_path / "idx", "bsym", "2.2.0", ["bsym/__init__.py", "bsym/core.py"])
    runner, _ = _home_plan(monkeypatch, tmp_path, [("bsym", "2.2.0", whl.as_uri(), True)])
    none = pyextras.make_plan(["bsym"], index_runner=runner, quota_runner=lambda: None)
    assert len(none["quota"]) == 1 and none["quota"][0].startswith("No quota could be read for ")
    assert none["quota"][0].endswith(f" and {BSYM_FILES} files."), none["quota"]
    table = _table(tmp_path / "purelib", 12_300_000, 50_000_000, 1_000_000, 1_048_576)
    near = pyextras.make_plan(["bsym"], index_runner=runner, quota_runner=lambda: table)
    assert near["quota"][0].startswith("Your quota on ") and near["quota"][0].endswith(f" and {BSYM_FILES} files.")
    assert any(x.startswith("Warning: the file quota on ") for x in near["quota"][1:]), near["quota"]
    assert near["files"] == BSYM_FILES and near["space_factor"] == 3.0


def test_a_build_from_source_without_a_compiler_is_a_problem(monkeypatch, tmp_path):
    from mace.setup import pyextras
    runner, _ = _home_plan(monkeypatch, tmp_path, [("icet", "4.0", "https://idx.example/icet-4.0.tar.gz", True)],
                           which=False)
    plan = pyextras.make_plan(["icet"], index_runner=runner, quota_runner=lambda: None)
    assert "icet is built from its source here, which needs a C++ compiler; none was found on the PATH." \
        in plan["problems"], plan["problems"]


def test_changing_a_distribution_mace_needs_is_a_problem_and_another_a_warning(monkeypatch, tmp_path):
    from mace.setup import pyextras
    have = pyextras._installed()
    need = pyextras._required()
    oname = next(n for n in sorted(have) if n not in need and n != "bsym")
    runner, _ = _home_plan(monkeypatch, tmp_path, [("bsym", "2.2.0", "https://idx.example/bsym-2.2.0-py3-none-any.whl",
                                                    True), ("numpy", "0.0.1", "https://idx.example/numpy.whl", False),
                                                   (oname, "0.0.1", "https://idx.example/other.whl", False)])
    plan = pyextras.make_plan(["bsym"], index_runner=runner, quota_runner=lambda: None)
    assert f"Would change numpy {have['numpy']} -> 0.0.1." in plan["problems"], plan["problems"]
    assert f"Would change {oname} {have[oname]} -> 0.0.1." in plan["warnings"], plan["warnings"]


def test_a_python_this_account_cannot_change_installs_nothing(tmp_path):
    from mace.builder import deps
    f = Fake(tmp_path, purelib=False)
    row = by_id(listed(tmp_path, "--page", "python", env=f.env), "python")["bsym"]
    assert row["state"] == "not_here" and row["action"]["kind"] == "none" and row["action"]["where"] == deps.WHERE_NONE
    r = f.run("bsym", "--yes")
    assert r.returncode == 2, r.stdout + r.stderr
    assert "cannot install: " + deps.WHERE_NONE in " ".join(r.stdout.split()), r.stdout
    assert f.calls() == []


# ---------------------------------------------------------------- B6: conda-forge's builds are copied, never run
def test_in_a_conda_environment_a_conda_forge_item_is_a_copy_row_not_in_the_argv(tmp_path):
    f = Fake(tmp_path, conda="1")
    r = f.run("icet", "bsym", "--dry-run")
    assert r.returncode == 0, r.stdout + r.stderr
    flat = " ".join(r.stdout.split())
    assert CONDA_WORDS in flat and "conda install -p " in flat, r.stdout
    assert "icet" not in runs_line(r.stdout)
    assert f.calls() and not any("icet" in a for c in f.calls() for a in c)
    assert not any(os.path.basename(c[0]) == "conda" or "conda" in c[:2] for c in f.calls())
    alone = f.run("icet", "--yes")
    assert alone.returncode == 2 and CONDA_WORDS in " ".join(alone.stdout.split()), alone.stdout
    assert len(f.calls()) == 1                                # only the first plan's dry run, never conda


# ---------------------------------------------------------------- B3: a closed allow-list
@pytest.mark.parametrize("name", BAD_NAMES)
def test_a_name_off_the_list_is_refused_by_name_and_nothing_runs(tmp_path, name):
    f = Fake(tmp_path)
    r = f.run(*name.split(" "), "--yes")
    assert r.returncode == 2, r.stdout + r.stderr
    for part in name.split(" "):
        assert f"{part} {NOT_LISTED}" in r.stderr, r.stderr
    assert f.calls() == [] and not r.stdout.strip()


def test_the_allow_list_is_the_optional_only_lines_and_none_is_opt_in():
    from mace.builder import licenses
    from mace.setup import pyextras, status
    ids = [it["id"] for it in status.python_items()]
    assert list(pyextras.ITEMS) == ids and len(ids) == 16
    for i in ids:
        lic = licenses.COMPONENTS.get(pyextras._component({"id": i}) or "")
        assert lic is None or lic.verdict == "default", i
    with pytest.raises(ValueError, match="bsym<3 is not an optional package"):
        pyextras.check(["bsym<3"])


def test_an_item_whose_license_is_not_default_is_never_planned(monkeypatch, tmp_path):
    import mace.setup.pyextras as px
    runner, seen = _home_plan(monkeypatch, tmp_path, [("bsym", "2.2.0", "https://idx.example/b.whl", True)])
    monkeypatch.setattr(px, "_license", lambda item: ("academic use only", "opt-in"))
    plan = px.make_plan(["bsym"], index_runner=runner, quota_runner=lambda: None)
    assert plan["argv"] == [] and seen == []
    assert "bsym is not a default component (opt-in): MACE does not install it" in plan["problems"]


# ---------------------------------------------------------------- asking, installing, failing
def test_no_terminal_and_no_yes_is_refused_after_the_plan(tmp_path):
    f = Fake(tmp_path)
    r = f.run("bsym")
    assert r.returncode == 2 and NO_TTY in r.stderr, r.stdout + r.stderr
    assert "MACE runs: " in r.stdout
    assert [c for c in f.calls() if "--dry-run" not in c] == []


def test_yes_installs_the_row_turns_found_and_the_attempt_is_done(tmp_path):
    f = Fake(tmp_path)
    before = by_id(listed(tmp_path, "--page", "python", env=f.env), "python")["bsym"]
    assert before["state"] == "missing" and before["action"]["command"] == "mace setup install python bsym"
    r = f.run("bsym", "--yes")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Installed: bsym, depdist." in r.stdout
    after = by_id(listed(tmp_path, "--page", "python", env=f.env), "python")["bsym"]
    assert after["state"] == "found", after
    rec = json.loads((tmp_path / "xdg" / "mace" / "setup" / "attempts.json").read_text())
    assert rec["bsym"]["state"] == "done"


def test_a_failing_pip_removes_only_what_this_run_added(tmp_path):
    f = Fake(tmp_path)
    f.conf.update(fail_after=1)
    f.save()
    r = f.run("bsym", "--yes")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "The install failed: pip install stopped with exit code 1. MACE removed what this run had added: bsym. " \
           "The log shows each step." in " ".join(r.stderr.split()), r.stderr
    removed = [c[1:] for c in f.calls() if c[1:4] == ["-m", "pip", "uninstall"]]
    assert removed == [["-m", "pip", "uninstall", "-y", "bsym"]], f.calls()
    assert f.load()["installed"] == {"seedpkg": "1.0"}
    row = by_id(listed(tmp_path, "--page", "python", env=f.env), "python")["bsym"]
    assert row["state"] == "failed" and row["reason"].startswith("The install failed: "), row


def test_a_package_that_does_not_import_after_the_install_exits_3(tmp_path):
    f = Fake(tmp_path)
    f.conf.update(broken=["bsym"])
    f.save()
    r = f.run("bsym", "--yes")
    assert r.returncode == 3, r.stdout + r.stderr
    assert "bsym is installed but does not import: ImportError: a broken build." in r.stdout
    row = by_id(listed(tmp_path, "--page", "python", env=f.env), "python")["bsym"]
    assert row["state"] == "failed" and "does not import" in row["reason"]


def test_a_secret_in_an_index_url_is_redacted_in_the_log_and_the_record(tmp_path):
    f = Fake(tmp_path)
    f.conf.update(say=[f"Looking in indexes: https://someone:{SECRET}@idx.example/simple"], fail_after=0)
    f.save()
    r = f.run("bsym", "--yes")
    assert r.returncode == 1
    log = (tmp_path / "xdg" / "mace" / "setup" / "install-python.log").read_text()
    rec = (tmp_path / "xdg" / "mace" / "setup" / "attempts.json").read_text()
    assert "https://***@idx.example/simple" in log
    assert SECRET not in log + rec + r.stdout + r.stderr


def test_no_index_is_a_problem_in_words_and_nothing_starts(tmp_path):
    f = Fake(tmp_path)
    f.conf.update(no_index=True)
    f.save()
    r = f.run("bsym", "--yes")
    assert r.returncode == 2
    assert ("No package index answers from this machine (ERROR: No matching distribution found for bsym<3): on a "
            "compute node without the internet, run it on a node that has it (a dev node).") in " ".join(r.stdout.split())
    assert [c for c in f.calls() if "--dry-run" not in c] == []


# ---------------------------------------------------------------- in this process: the plan is the install's
def _never(monkeypatch):
    import mace.setup.pyextras as px
    ran = []
    monkeypatch.setattr(px, "_run", lambda argv, *a, **k: ran.append(argv) or 0)
    return ran


def test_a_plan_that_changed_since_it_was_shown_is_refused(monkeypatch, tmp_path):
    from mace.setup import pyextras
    runner, _ = _home_plan(monkeypatch, tmp_path, [("bsym", "2.2.0", "https://idx.example/b.whl", True)])
    plan = pyextras.make_plan(["bsym"], index_runner=runner, quota_runner=lambda: None)
    newer, _ = _home_plan(monkeypatch, tmp_path, [("bsym", "2.3.0", "https://idx.example/b.whl", True)])
    ran = _never(monkeypatch)
    with pytest.raises(pyextras.PlanChanged, match=r"^The plan changed since it was shown \(.*bsym 2\.3\.0.*\): "
                                                   r"look at it again\.$"):
        pyextras.install(plan, plan["digest"], index_runner=newer, quota_runner=lambda: None, log=lambda s: None)
    assert ran == []


def test_a_plan_with_a_problem_never_starts(monkeypatch, tmp_path):
    from mace.setup import pyextras
    runner, _ = _home_plan(monkeypatch, tmp_path, [])
    ran = _never(monkeypatch)
    plan = pyextras.make_plan(["bsym"], index_runner=lambda a: (1, "ERROR: offline"), quota_runner=lambda: None)
    assert plan["problems"] and plan["problems"][0].startswith("No package index answers from this machine")
    with pytest.raises(pyextras.PlanRefused):
        pyextras.install(plan, plan["digest"], index_runner=lambda a: (1, "ERROR: offline"),
                         quota_runner=lambda: None, log=lambda s: None)
    assert ran == []


@pytest.mark.parametrize("argv", [["--user"], ["conda"]], ids=["user-folder", "conda"])
def test_the_button_never_runs_a_user_folder_or_a_conda_line(monkeypatch, tmp_path, argv):
    import mace.setup.pyextras as px
    runner, _ = _home_plan(monkeypatch, tmp_path, [("bsym", "2.2.0", "https://idx.example/b.whl", True)])
    line = ([sys.executable, "-m", "pip", "install", "--user", "bsym<3"] if argv == ["--user"] else
            ["conda", "install", "-p", sys.prefix, "-c", "conda-forge", "bsym<3"])
    monkeypatch.setattr(px, "command", lambda items: [line])
    plan = px.make_plan(["bsym"], index_runner=runner, quota_runner=lambda: None)
    ran = _never(monkeypatch)
    with pytest.raises(px.PlanRefused, match="MACE runs only "):
        px.install(plan, plan["digest"], index_runner=runner, quota_runner=lambda: None, log=lambda s: None)
    assert ran == []


def test_openmm_without_a_gpu_says_it_runs_on_the_cpu(monkeypatch, tmp_path):
    from mace.preopt import mlip_install
    from mace.setup import pyextras
    runner, _ = _home_plan(monkeypatch, tmp_path, [("OpenMM", "8.6.1", "https://idx.example/o.whl", True)])
    monkeypatch.setattr(mlip_install, "gpu_present", lambda: False)
    plan = pyextras.make_plan(["openmm"], index_runner=runner, quota_runner=lambda: None)
    assert "OpenMM runs on the CPU here; its CUDA platform needs an NVIDIA GPU and its CUDA build." in plan["warnings"]


def test_the_builder_copy_lines_are_unchanged_and_a_specifier_is_quoted(monkeypatch, tmp_path):
    from mace.builder import deps
    _home_plan(monkeypatch, tmp_path, [])
    line, where = deps._pip(["pymatgen", "PeptideBuilder"])
    assert line == f"{shlex.quote(sys.executable)} -m pip install pymatgen PeptideBuilder"
    line, where, argvs = deps._pip(["pymatgen"], {"pymatgen": "<2027"}, argv=True)
    assert argvs == [[sys.executable, "-m", "pip", "install", "pymatgen<2027"]]
    assert line == shlex.join(argvs[0]) and line.endswith(" 'pymatgen<2027'")


def test_the_formula_counts_a_wheels_record_as_the_installed_one():
    from mace.setup import pyextras
    wheel_rec = ["pkg/__init__.py", "pkg/sub/a.py", "pkg/data.json", "pkg-1.0.data/scripts/tool",
                 "pkg-1.0.dist-info/METADATA", "pkg-1.0.dist-info/RECORD", "pkg-1.0.dist-info/INSTALLER"]
    installed = ["pkg/__init__.py", "pkg/__pycache__/__init__.cpython-312.pyc", "pkg/sub/a.py",
                 "pkg/sub/__pycache__/a.cpython-312.pyc", "pkg/data.json", "../../../bin/tool",
                 "pkg-1.0.dist-info/METADATA", "pkg-1.0.dist-info/RECORD", "pkg-1.0.dist-info/INSTALLER"]
    # 7 files (2 .py, data.json, the script, 3 dist-info) + 2 .pyc + folders pkg, pkg/sub, the dist-info, the
    # script's bin = 4 + 2 __pycache__ -> 15
    assert pyextras.files_of(wheel_rec) == 15
    assert pyextras.files_of(installed) == 15
