"""scripts/install-mace.sh (personal and --shared installs) and `mace update` on a shared install.

Everything runs against a local file:// origin with throwaway tags, an install folder under tmp_path and fakes
on PATH (module, python3, uname): no network, no real pip, no group folder."""
import ast
import functools
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from mace import update as U

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "install-mace.sh"
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(not (shutil.which("git") and BASH), reason="needs git and bash")

MODULE_FN = 'module() { echo "module $*" >> "$FAKE_LOG"; [ -z "${FAKE_MODULE_FAIL:-}" ]; }\n'
FAKE_PYTHON = """#!/bin/sh
if [ "$1" = "-I" ]; then                     # the site settings read (-I -B -c CODE CHECKOUT): a real python3
    echo "python3 $1 $2 $3 <site code> $5" >> "$FAKE_LOG"
    exec "$REAL_PYTHON" "$@"
fi
echo "python3 $*" >> "$FAKE_LOG"
if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
    echo "pip sees PYTHONNOUSERSITE=${PYTHONNOUSERSITE:-} PYTHONPATH=${PYTHONPATH:-}" >> "$FAKE_LOG"
fi
if [ "$1" = "-m" ] && [ "$2" = "pip" ] && [ -z "$FAKE_PIP_FAILS" ]; then touch "$FAKE_LOG.pip"; fi
if [ "$1" = "-m" ] && [ "$2" = "compileall" ] && [ -n "$FAKE_COMPILE_FAILS" ]; then exit 1; fi
if [ "$1" = "setup_mace.py" ] && [ -n "$FAKE_SETUP_FAILS" ]; then exit 1; fi
case "$1" in */mace/queue/manager.py) [ -z "$FAKE_RUN_MANAGER" ] || exec "$REAL_PYTHON" "$@" ;; esac
if [ "$1" = "-c" ] && [ ! -e "$FAKE_LOG.pip" ]; then
    for m in $FAKE_MISSING; do
        [ "$2" = "import $m" ] && exit 1
    done
fi
exit 0
"""
FAKE_UNAME = '#!/bin/sh\necho "${FAKE_UNAME:-Linux}"\n'


def git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.edu", "-c",
                           "init.defaultBranch=main", "-c", "advice.detachedHead=false", *args], cwd=cwd,
                          check=True, capture_output=True, text=True).stdout.strip()


@functools.lru_cache(maxsize=None)
def site_files():
    """This checkout's files that `import mace.submission.site` loads (its own mace/__init__.py aside): each
    throwaway tag carries them, so install-mace.sh reads the real site settings and built-in module names."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import mace.submission.site; "
            "print(chr(10).join(m.__file__ for m in list(sys.modules.values()) if getattr(m, '__file__', None)))")
    out = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(REPO)], check=True, capture_output=True,
                         text=True).stdout
    rels = {Path(p).resolve().relative_to(REPO).as_posix() for p in out.splitlines()
            if Path(p).resolve().is_relative_to(REPO)}
    rels.discard("mace/__init__.py")
    assert "mace/submission/site.py" in rels, rels
    return tuple(sorted(rels))


def make_origin(tmp_path, name="origin", manager="print('ok')\n", site=None):
    """A bare origin with tags v9.9.0, v9.9.1-preview and v9.9.1; site: the files of site_files() it carries."""
    work = tmp_path / ("work" if name == "origin" else f"work-{name}")
    (work / "mace" / "queue").mkdir(parents=True)
    for rel in (site_files() if site is None else site):
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, work / rel)
    git(work, "init", "-q")
    for ver, tag in (("9.9.0", "v9.9.0"), ("9.9.1", "v9.9.1-preview"), ("9.9.1", "v9.9.1")):
        (work / "tag.txt").write_text(tag)
        (work / "mace" / "__init__.py").write_text(f'__version__ = "{ver}"\n')
        (work / "mace" / "queue" / "manager.py").write_text(manager)
        (work / "mace_cli").write_text("#!/usr/bin/env python3\nprint('MACE')\n")
        (work / "setup_mace.py").write_text("")
        (work / "requirements.txt").write_text("# core\nnumpy>=1.21\nseekpath>=2.1,<3   # k-paths\npyyaml>=6.0\n")
        git(work, "add", "-A")
        git(work, "commit", "-q", "-m", tag)
        git(work, "tag", tag)
    bare = tmp_path / f"{name}.git"
    git(tmp_path, "clone", "-q", "--bare", str(work), str(bare))
    return f"file://{bare}"


@pytest.fixture
def origin(tmp_path):
    return make_origin(tmp_path)


class Env:
    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.fake = tmp_path / "bin"
        self.fake.mkdir()
        for name, text in (("python3", FAKE_PYTHON), ("uname", FAKE_UNAME)):
            (self.fake / name).write_text(text)
            (self.fake / name).chmod(0o755)
        (tmp_path / "module.sh").write_text(MODULE_FN)
        self.log = tmp_path / "fake.log"
        self.home = tmp_path / "home"
        self.home.mkdir()

    def run(self, *args, **extra):
        env = {"PATH": f"{self.fake}:/usr/bin:/bin", "HOME": str(self.home), "USER": "maint", "FAKE_LOG": str(self.log),
               "FAKE_MISSING": "", "FAKE_PIP_FAILS": "", "FAKE_COMPILE_FAILS": "", "FAKE_SETUP_FAILS": "",
               "FAKE_RUN_MANAGER": "", "REAL_PYTHON": sys.executable, "MACE_SITE_GROUP_CONFIG": "none",
               "GIT_CONFIG_GLOBAL": "/dev/null", "BASH_ENV": str(self.tmp / "module.sh")}
        env.update(extra)
        return subprocess.run([BASH, str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=120,
                              stdin=subprocess.DEVNULL, cwd=str(self.tmp))

    def calls(self):
        return self.log.read_text().splitlines() if self.log.exists() else []


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def head_tag(path):
    return git(path, "describe", "--tags", "--exact-match")


# ---- refusals

def test_refuses_git_bash_on_windows(env, origin):
    r = env.run("--repo", origin, "--dir", str(env.tmp / "m"), FAKE_UNAME="MINGW64_NT-10.0")
    assert r.returncode == 2 and "not on Windows" in r.stderr
    assert not (env.tmp / "m").exists()


def test_refuses_without_module_command(env, origin):
    r = env.run("--repo", origin, "--dir", str(env.tmp / "m"), BASH_ENV="/dev/null")
    assert r.returncode == 2 and "serves no software modules" in r.stderr


def test_refuses_when_the_module_load_fails(env, origin):
    # --modules: loaded before anything is cloned
    r = env.run("--repo", origin, "--dir", str(env.tmp / "m"), "--modules", "Py/1", FAKE_MODULE_FAIL="1")
    assert r.returncode == 2 and "serves no software modules" in r.stderr and not (env.tmp / "m").exists()
    # the site settings' modules: read from the clone, which the refusal then names for removal
    d = (env.tmp / "n").resolve()
    r = env.run("--repo", origin, "--dir", str(d), FAKE_MODULE_FAIL="1")
    assert r.returncode == 2 and "serves no software modules" in r.stderr, r.stdout + r.stderr
    assert f"chmod -R u+w {d} && rm -rf {d}" in r.stderr and d.is_dir()
    assert r.stderr.count("is half made") == 1, r.stderr


def test_refuses_a_bad_tag(env, origin):
    for bad in ("main", "v1.2", "v1.2.3-rc1", "1.2.3"):
        r = env.run("--repo", origin, "--tag", bad)
        assert r.returncode == 2 and "not a MACE release tag" in r.stderr, bad


def test_refuses_a_non_empty_dir(env, origin):
    (env.tmp / "m").mkdir()
    (env.tmp / "m" / "x").write_text("x")
    r = env.run("--repo", origin, "--dir", str(env.tmp / "m"))
    assert r.returncode == 2 and "not empty" in r.stderr
    assert (env.tmp / "m" / "x").read_text() == "x"


def test_a_repo_that_looks_like_an_option_stays_a_repository(env, origin):
    # "--" before the repository in git ls-remote and git clone: never a git option
    bad = f"--upload-pack=touch {env.tmp / 'ran'}"
    for extra in ((), ("--tag", "v9.9.1")):
        r = env.run("--repo", bad, "--dir", str(env.tmp / "m"), "--yes", "--modules", "Py/1", *extra)
        assert r.returncode != 0 and not (env.tmp / "ran").exists(), r.stdout + r.stderr
    r = env.run("--repo", bad, "--shared", str(env.tmp), "--tag", "v9.9.1", "--yes", "--modules", "Py/1")
    assert r.returncode != 0 and not (env.tmp / "ran").exists(), r.stdout + r.stderr


@pytest.mark.parametrize("opt, value", [("--contact", "Dr. M\nload(\"evil\")"), ("--contact", "a ]] b"),
                                        ("--contact", "tab\there"), ("--modules", "Py/1]] Bundle/2")])
def test_refuses_text_that_would_break_the_marker_or_the_modulefile(env, origin, opt, value):
    root = env.tmp / "root"
    root.mkdir()
    r = env.run("--repo", origin, "--shared", str(root), "--yes", "--modules", "Py/1", opt, value)
    assert r.returncode == 2 and "without control characters or ]]" in r.stderr, r.stdout + r.stderr
    assert not (root / "mace").exists() and not env.calls()


def test_refuses_an_existing_shared_version(env, origin):
    root = env.tmp / "root"
    (root / "mace" / "9.9.1").mkdir(parents=True)
    r = env.run("--repo", origin, "--shared", str(root), "--yes")
    assert r.returncode == 2 and "never changed in place" in r.stderr


def test_shared_root_without_setgid_needs_yes(env, origin):
    root = env.tmp / "root"
    root.mkdir()
    root.chmod(0o755)
    r = env.run("--repo", origin, "--shared", str(root))
    assert r.returncode == 2 and "not setgid" in r.stderr and "--yes" in r.stderr
    assert not (root / "mace").exists()


# ---- which tag

def test_tag_choice(env, origin):
    r = env.run("--repo", origin, "--dir", str(env.tmp / "a"), "--yes")
    assert r.returncode == 0, r.stderr
    assert head_tag(env.tmp / "a") == "v9.9.1" and "Newest tag: v9.9.1" in r.stdout
    # the final is newer than its own preview; without --preview no preview is considered at all
    r = env.run("--repo", origin, "--dir", str(env.tmp / "b"), "--preview", "--yes")
    assert head_tag(env.tmp / "b") == "v9.9.1"
    r = env.run("--repo", origin, "--dir", str(env.tmp / "c"), "--tag", "v9.9.1-preview", "--yes")
    assert head_tag(env.tmp / "c") == "v9.9.1-preview"
    r = env.run("--repo", origin, "--dir", str(env.tmp / "d"), "--tag", "v9.9.0", "--yes")
    assert head_tag(env.tmp / "d") == "v9.9.0"


def test_a_preview_only_origin_needs_the_preview_flag(env, tmp_path, origin):
    work = tmp_path / "work"
    git(work, "tag", "-d", "v9.9.1", "v9.9.0")
    bare = tmp_path / "p.git"
    git(tmp_path, "clone", "-q", "--bare", str(work), str(bare))
    r = env.run("--repo", f"file://{bare}", "--dir", str(env.tmp / "a"), "--yes")
    assert r.returncode == 2 and "no release tag" in r.stderr
    r = env.run("--repo", f"file://{bare}", "--dir", str(env.tmp / "a"), "--preview", "--yes")
    assert r.returncode == 0 and head_tag(env.tmp / "a") == "v9.9.1-preview"


# ---- which modules: --modules, else the site settings of the clone (no second copy of the names here)

def builtin_python_modules():
    from mace.submission import site as S
    return " ".join(S.DEFAULTS["python"])


def test_the_script_names_no_module():
    text = SCRIPT.read_text()
    for name in builtin_python_modules().split():
        assert name not in text and name.split("/")[0] + "/" not in text, name


def test_modules_default_to_the_built_in_python_modules(env, origin):
    r = env.run("--repo", origin, "--dir", str(env.tmp / "m"), "--yes")
    assert r.returncode == 0, r.stdout + r.stderr
    calls = env.calls()
    assert calls[0] == f"python3 -I -B -c <site code> {env.tmp / 'm'}", calls
    assert calls[1] == f"module load {builtin_python_modules()}"
    assert f"Python modules (MACE's site settings): {builtin_python_modules()}" in r.stdout
    assert not list((env.tmp / "m").rglob("__pycache__"))                  # -B: no bytecode of that python3


@pytest.mark.skipif(sys.version_info < (3, 11), reason="the site loader reads site.toml with tomllib (3.11)")
def test_modules_follow_the_user_and_group_site_toml(env, origin):
    group = env.tmp / "group" / "site.toml"
    group.parent.mkdir()
    group.write_text('[modules]\npython = ["Group/1", "GroupBundle/2"]\n')
    r = env.run("--repo", origin, "--dir", str(env.tmp / "a"), "--yes", MACE_SITE_GROUP_CONFIG=str(group))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "module load Group/1 GroupBundle/2" in env.calls()
    user = env.home / ".config" / "mace" / "site.toml"
    user.parent.mkdir(parents=True)
    user.write_text('[modules]\npython = ["Mine/3"]\n')
    user.chmod(0o644)
    r = env.run("--repo", origin, "--dir", str(env.tmp / "b"), "--yes", MACE_SITE_GROUP_CONFIG=str(group))
    assert r.returncode == 0, r.stdout + r.stderr
    assert [c for c in env.calls() if c.startswith("module load")][-1] == "module load Mine/3"   # yours wins
    # a site.toml the loader refuses: no guess, the maintainer passes --modules
    user.write_text('[modules]\npython = ["not a module name!"]\n')
    d = (env.tmp / "c").resolve()
    r = env.run("--repo", origin, "--dir", str(d), "--yes")
    assert r.returncode == 2 and "pass --modules" in r.stderr and "module name" in r.stderr, r.stderr
    assert f"chmod -R u+w {d} && rm -rf {d}" in r.stderr


def test_a_python3_without_the_site_loader_reads_the_built_in_names(env, tmp_path):
    # site.py without the modules it imports stands for a python3 the loader cannot run on (3.6)
    origin = make_origin(tmp_path, "bare-site", site=("mace/submission/site.py",))
    r = env.run("--repo", origin, "--dir", str(env.tmp / "m"), "--yes")
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"module load {builtin_python_modules()}" in env.calls()
    assert "cannot run the site loader" in r.stderr and "no site.toml [modules] python is read" in r.stderr


def test_no_site_settings_in_the_tag_needs_modules(env, tmp_path):
    origin = make_origin(tmp_path, "no-site", site=())
    r = env.run("--repo", origin, "--dir", str(env.tmp / "m"), "--yes")
    assert r.returncode == 2 and "pass --modules" in r.stderr and "no built-in Python modules" in r.stderr
    assert not any(c.startswith("module load") for c in env.calls())
    r = env.run("--repo", origin, "--dir", str(env.tmp / "n"), "--yes", "--modules", "Py/1")
    assert r.returncode == 0, r.stdout + r.stderr


# ---- personal install

def test_personal_install(env, origin):
    d = env.tmp / "m"
    r = env.run("--repo", origin, "--dir", str(d), "--yes", "--modules", "Py/1 Bundle/2", FAKE_MISSING="seekpath yaml")
    assert r.returncode == 0, r.stdout + r.stderr
    assert head_tag(d) == "v9.9.1" and (d / ".git").is_dir()          # a full clone: mace update keeps working
    calls = env.calls()
    assert calls[0] == "module load Py/1 Bundle/2"
    # only what the module Python lacks reaches pip, with its full requirement
    assert "python3 -m pip install --user seekpath>=2.1,<3 pyyaml>=6.0" in calls
    assert not any("numpy" in c and "-m pip" in c for c in calls)
    assert any(c.startswith("python3 setup_mace.py --add-to-path") for c in calls)    # bash sets SHELL
    assert any("manager.py --callback-mode status_check --db-path " in c for c in calls)
    assert "mace gui connect" in r.stdout and "module load Py/1 Bundle/2" in r.stdout.splitlines()[-1]


def test_personal_install_without_missing_packages_runs_no_pip(env, origin):
    r = env.run("--repo", origin, "--dir", str(env.tmp / "m"), "--yes")
    assert r.returncode == 0, r.stderr
    assert not any("-m pip" in c for c in env.calls())


def test_the_personal_status_check_imports_the_new_checkout(env, tmp_path):
    origin = make_origin(tmp_path, "imports", manager="import mace\nprint('ok', mace.__version__)\n")
    r = env.run("--repo", origin, "--dir", str(env.tmp / "m"), "--yes", FAKE_RUN_MANAGER="1")
    assert r.returncode == 0 and "ok 9.9.1" in r.stdout, r.stdout + r.stderr


def test_setup_is_told_the_shell_and_a_failed_setup_names_the_folder_once(env, origin):
    # setup_mace.py asks which rc file to change unless --shell says it (no question under --yes)
    r = env.run("--repo", origin, "--dir", str(env.tmp / "m"), "--yes", SHELL="/usr/bin/zsh")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "python3 setup_mace.py --add-to-path --shell zsh" in env.calls()
    d = (env.tmp / "n").resolve()
    r = env.run("--repo", origin, "--dir", str(d), "--yes", SHELL="/bin/bash", FAKE_SETUP_FAILS="1")
    assert r.returncode != 0 and "python3 setup_mace.py --add-to-path --shell bash" in env.calls()
    assert r.stderr.count(f"chmod -R u+w {d} && rm -rf {d}") == 1, r.stderr       # the subshell prints none


def test_personal_install_reports_a_package_still_missing(env, origin):
    r = env.run("--repo", origin, "--dir", str(env.tmp / "m"), "--yes", FAKE_MISSING="seekpath",
                FAKE_PIP_FAILS="1")
    assert r.returncode == 2 and "Still missing" in r.stderr


def test_pip_needs_a_yes_without_a_terminal(env, origin):
    r = env.run("--repo", origin, "--dir", str(env.tmp / "m"), FAKE_MISSING="seekpath")
    assert r.returncode == 2 and "--yes" in r.stderr
    assert not any("-m pip" in c for c in env.calls())


def test_dry_run_creates_nothing(env, origin):
    d = env.tmp / "m"
    r = env.run("--repo", origin, "--dir", str(d), "--dry-run", BASH_ENV="/dev/null")
    assert r.returncode == 0, r.stderr
    assert not d.exists() and not env.calls()
    assert "+ git -c advice.detachedHead=false clone" in r.stdout and "+ module load" in r.stdout
    root = env.tmp / "root"
    root.mkdir()
    r = env.run("--repo", origin, "--shared", str(root), "--dry-run", "--yes", BASH_ENV="/dev/null")
    assert r.returncode == 0, r.stderr
    assert not (root / "mace" / "9.9.1").exists() and not env.calls()


# ---- shared install

def shared_install(env, origin, *extra, **kw):
    root = env.tmp / "root"
    root.mkdir(exist_ok=True)
    root = root.resolve()                                       # the script records ROOT as pwd -P
    r = env.run("--repo", origin, "--shared", str(root), "--yes", "--modules", "Py/1 Bundle/2", *extra, **kw)
    return root, r


def test_shared_install_layout(env, origin):
    root, r = shared_install(env, origin, "--contact", "Dr. M (m@example.edu)", FAKE_MISSING="seekpath",
                             PYTHONPATH="/maint/dev-checkout", PYTHONNOUSERSITE="")
    try:
        assert r.returncode == 0, r.stdout + r.stderr
        v = root / "mace" / "9.9.1"
        assert (v / "mace_cli").is_file() and (v / "site-packages").is_dir() and (v / "bin" / "mace").is_symlink()
        marker = json.loads((v / ".mace-install.json").read_text())
        assert marker["schema"] == "mace.install/1" and marker["kind"] == "shared"
        assert marker["version"] == "9.9.1" and marker["tag"] == "v9.9.1" and marker["maintainer"] == "maint"
        assert marker["contact"] == "Dr. M (m@example.edu)" and marker["root"] == str(root)
        assert marker["commit"] == git(v, "rev-parse", "HEAD") and marker["installed_utc"].endswith("Z")
        lua = (root / "modulefiles" / "mace" / "9.9.1.lua").read_text()
        assert 'load("Py/1")' in lua and 'load("Bundle/2")' in lua and f'setenv("MACE_HOME", "{v}")' in lua
        assert f'prepend_path("PATH", "{v}")' in lua and f'prepend_path("PYTHONPATH", "{v}/site-packages")' in lua
        assert f'prepend_path("PYTHONPATH", "{v}")' in lua
        assert "Dr. M (m@example.edu)" in lua
        # the first install makes itself the default
        assert os.readlink(root / "modulefiles" / "mace" / "default") == "9.9.1.lua"
        calls = env.calls()
        assert f"python3 -m pip install --target {v}/site-packages seekpath>=2.1,<3" in calls
        # neither the maintainer's ~/.local nor PYTHONPATH counts: students have neither
        assert "pip sees PYTHONNOUSERSITE=1 PYTHONPATH=" in calls
        assert f"python3 -m compileall -q {v}" in calls
        # the marker is checked with the module Python's json before the folder is made read-only
        assert f"python3 -c import json,sys; json.load(open(sys.argv[1])) {v}/.mace-install.json" in calls
        assert "umask is now 002" in r.stdout and "module use" in r.stdout
        assert not os.access(str(v / "mace_cli"), os.W_OK) or os.geteuid() == 0     # root ignores a-w
        assert not (v.stat().st_mode & 0o222)
    finally:
        subprocess.run(["chmod", "-R", "u+w", str(root)])


def test_a_setgid_root_installs_without_a_question(env, origin):
    root = env.tmp / "root"
    root.mkdir()
    root = root.resolve()
    root.chmod(0o2775)
    if not root.stat().st_mode & stat.S_ISGID:
        pytest.skip("this file system does not keep the setgid bit")
    r = env.run("--repo", origin, "--shared", str(root), "--modules", "Py/1")         # no --yes, no terminal
    try:
        assert r.returncode == 0, r.stdout + r.stderr
        assert "not setgid" not in r.stdout + r.stderr and (root / "mace" / "9.9.1" / ".mace-install.json").is_file()
    finally:
        subprocess.run(["chmod", "-R", "u+w", str(root)])


def test_shared_default_moves_only_with_make_default(env, origin):
    root, r = shared_install(env, origin, "--tag", "v9.9.0")
    try:
        assert r.returncode == 0, r.stderr
        default = root / "modulefiles" / "mace" / "default"
        assert os.readlink(default) == "9.9.0.lua"
        r = env.run("--repo", origin, "--shared", str(root), "--yes")
        assert r.returncode == 0, r.stderr
        assert os.readlink(default) == "9.9.0.lua"
        assert (root / "mace" / "9.9.1").is_dir()
        assert git(root / "mace" / "9.9.1", "describe", "--tags") == "v9.9.1"
        subprocess.run(["chmod", "-R", "u+w", str(root / "mace" / "9.9.1")])
        shutil.rmtree(root / "mace" / "9.9.1")
        r = env.run("--repo", origin, "--shared", str(root), "--yes", "--make-default")
        assert r.returncode == 0, r.stderr
        assert os.readlink(default) == "9.9.1.lua"
    finally:
        subprocess.run(["chmod", "-R", "u+w", str(root)])


def test_a_failed_shared_install_prints_the_cleanup_line_and_runs_none(env, origin):
    root, r = shared_install(env, origin, FAKE_COMPILE_FAILS="1")
    v = root / "mace" / "9.9.1"
    try:
        assert r.returncode != 0 and v.is_dir(), r.stdout + r.stderr          # left for the maintainer
        assert f"{v} is half made" in r.stderr and f"chmod -R u+w {v} && rm -rf {v}" in r.stderr
        assert r.stderr.count("is half made") == 1, r.stderr                 # once, not per subshell
        assert not (root / "modulefiles" / "mace" / "9.9.1.lua").exists()
    finally:
        subprocess.run(["chmod", "-R", "u+w", str(root)])


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes into a read-only folder")
def test_the_status_check_runs_on_the_read_only_folder(env, tmp_path):
    # a check that writes into the version folder fails at install time, not later for a student
    writer = "import pathlib\npathlib.Path(__file__).with_name('state.json').write_text('x')\n"
    origin = make_origin(tmp_path, "writer", manager=writer)
    root, r = shared_install(env, origin, FAKE_RUN_MANAGER="1")
    try:
        v = root / "mace" / "9.9.1"
        assert r.returncode == 2 and "status check failed" in r.stderr, r.stdout + r.stderr
        assert "PermissionError" in r.stderr and not (v / "mace" / "queue" / "state.json").exists()
        assert "half made" not in r.stderr                                   # the version itself is complete
        assert (root / "modulefiles" / "mace" / "9.9.1.lua").is_file()
        assert not os.path.lexists(root / "modulefiles" / "mace" / "default")   # never the default
    finally:
        subprocess.run(["chmod", "-R", "u+w", str(root)])


# a manager that writes where it runs, as the real one does with its default --db-path materials.db
# (its .queue_locks/ beside the database, mace/queue/manager.py): it says where it ran and what it was told
CWD_WRITER = ("import json, os, pathlib, sys\n"
              "cwd = pathlib.Path.cwd()\n"
              "(cwd / 'materials.db').write_text('x')\n"
              "(cwd / '.queue_locks').mkdir()\n"
              "(cwd / '.queue_locks' / 'x').write_text('x')\n"
              "print('CHECK ' + json.dumps({'cwd': str(cwd), 'argv': sys.argv[1:],"
              " 'state': os.environ.get('MACE_QUEUE_STATE_DIR')}))\n")


@pytest.mark.parametrize("kind", ["personal", "shared"])
def test_the_status_check_writes_nothing_where_the_installer_runs(env, tmp_path, kind):
    origin = make_origin(tmp_path, "cwdwriter", manager=CWD_WRITER)
    tmpdir = tmp_path / "t"
    tmpdir.mkdir()
    before = sorted(p.name for p in env.tmp.iterdir())
    if kind == "personal":
        root = None
        r = env.run("--repo", origin, "--dir", str(env.tmp / "m"), "--yes", FAKE_RUN_MANAGER="1", TMPDIR=str(tmpdir))
    else:
        root, r = shared_install(env, origin, FAKE_RUN_MANAGER="1", TMPDIR=str(tmpdir))
    try:
        assert r.returncode == 0, r.stdout + r.stderr
        line = next(ln for ln in r.stdout.splitlines() if ln.startswith("CHECK "))
        seen = json.loads(line[len("CHECK "):])
        chk = Path(seen["cwd"])
        # it ran in a private folder under TMPDIR, told to keep its database and queue state there
        assert chk.parent == tmpdir.resolve()
        assert seen["argv"][:3] == ["--callback-mode", "status_check", "--db-path"] and len(seen["argv"]) == 4
        assert Path(seen["argv"][3]).resolve() == chk / "materials.db"
        assert Path(seen["state"]).resolve() == chk / "state"
        assert any("manager.py --callback-mode status_check --db-path " in c for c in env.calls())
        # the installer's folder gains only what the install itself makes; the private folder is removed
        made = {"m"} if kind == "personal" else {"root"}
        after = sorted(p.name for p in env.tmp.iterdir())
        assert set(after) - set(before) <= made | {"fake.log"}, after
        assert not (env.tmp / "materials.db").exists() and not (env.tmp / ".queue_locks").exists()
        assert list(tmpdir.iterdir()) == []
    finally:
        if root is not None:
            subprocess.run(["chmod", "-R", "u+w", str(root)])


def test_a_refused_pip_question_in_a_shared_install_prints_the_cleanup_line(env, origin):
    root = env.tmp / "root"
    root.mkdir()
    root = root.resolve()
    root.chmod(0o2775)
    if not root.stat().st_mode & stat.S_ISGID:
        pytest.skip("this file system does not keep the setgid bit")
    r = env.run("--repo", origin, "--shared", str(root), "--modules", "Py/1", FAKE_MISSING="seekpath")
    v = root / "mace" / "9.9.1"
    assert r.returncode == 2 and "pass --yes" in r.stderr, r.stdout + r.stderr
    assert f"chmod -R u+w {v} && rm -rf {v}" in r.stderr and v.is_dir()
    assert "not setgid" not in r.stderr                                  # a setgid ROOT needs no question


# ---- mace update on a shared or read-only install

def shared_home(origin, tmp_path, **marker):
    home = tmp_path / "shared"
    git(tmp_path, "clone", "-q", "--branch", "v9.9.0", origin, str(home))
    info = {"schema": "mace.install/1", "kind": "shared", "version": "9.9.0", "tag": "v9.9.0", "maintainer": "maint",
            "contact": "maint@example.edu"}
    info.update(marker)
    (home / ".mace-install.json").write_text(json.dumps(info))
    return home


def run_update(home, *args):
    return subprocess.run([sys.executable, "-c", "import sys; from mace.update import main; sys.exit(main())",
                           "--home", str(home), *args], cwd=str(REPO), capture_output=True, text=True,
                          stdin=subprocess.DEVNULL, timeout=120)


def test_update_refuses_a_shared_install_even_when_writable(origin, tmp_path):
    home = shared_home(origin, tmp_path)
    assert U.writable(U.Git(home))                                   # the point: permissions cannot tell
    r = run_update(home, "--yes")
    assert r.returncode == 2, r.stdout + r.stderr
    assert "shared MACE install (MACE 9.9.0, kept by maint; contact maint@example.edu)" in r.stdout
    assert "Ask the maintainer" in r.stdout and "never changes it" in r.stdout
    assert git(home, "describe", "--tags") == "v9.9.0" and not (home / ".git" / "FETCH_HEAD").exists()


def test_update_check_on_a_shared_install_notes_and_exits_0(origin, tmp_path):
    home = shared_home(origin, tmp_path)
    r = run_update(home, "--check")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Note: shared install: ask the maintainer (maint@example.edu)" in r.stdout
    assert any(ln.startswith("  release  v9.9.1") for ln in r.stdout.splitlines()), r.stdout
    assert not (home / ".git" / "FETCH_HEAD").exists()               # nothing fetched, nothing written


def test_plan_and_the_remote_path_refuse_a_shared_install(origin, tmp_path, monkeypatch, capsys):
    home = shared_home(origin, tmp_path)
    with pytest.raises(U.Refused, match=r"is a shared MACE install \(MACE 9\.9\.0, kept by maint"):
        U.plan(U.Git(home), "release")
    # mace update --remote sends this file, which finds the checkout (here from $MACE_HOME, which the
    # modulefile sets) and runs the same plan()
    monkeypatch.setenv("MACE_HOME", str(home))
    assert U.main(["--find-home", "", "--channel", "release", "--yes", "--no-pip"]) == 2
    out = capsys.readouterr().out
    assert f"mace update: {home} is a shared MACE install" in out and "Ask the maintainer" in out
    assert git(home, "describe", "--tags") == "v9.9.0" and not (home / ".git" / "FETCH_HEAD").exists()


def test_update_through_mace_cli(origin, tmp_path):
    home = shared_home(origin, tmp_path)
    r = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "update", "--home", str(home), "--yes"],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120,
                       env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    assert r.returncode == 2 and "shared MACE install" in r.stdout + r.stderr, r.stdout + r.stderr


def test_update_without_a_marker_is_unchanged(origin, tmp_path):
    home = shared_home(origin, tmp_path)
    (home / ".mace-install.json").unlink()
    r = run_update(home, "--check")
    assert r.returncode == 0 and "shared install" not in r.stdout and "understands" not in r.stdout
    assert (home / ".git" / "FETCH_HEAD").exists()                   # a writable checkout fetches


@pytest.mark.parametrize("text, note", [
    ("{not json", "is not a marker this mace update understands"),
    ('{"schema": "other/9", "kind": "shared"}', "is not a marker this mace update understands"),
    ('["a"]', "is not a marker this mace update understands"),
    ('{"schema": "mace.install/1", "kind": "personal"}', "is not a shared-install marker;")])
def test_update_with_an_invalid_marker_is_unchanged_plus_a_note(origin, tmp_path, text, note):
    home = shared_home(origin, tmp_path)
    (home / ".mace-install.json").write_text(text)
    r = run_update(home, "--check")
    assert r.returncode == 0, r.stdout + r.stderr
    assert note in r.stdout and "Note: shared install" not in r.stdout
    assert sum("Note:" in ln and ".mace-install.json" in ln for ln in r.stdout.splitlines()) == 1, r.stdout
    assert (home / ".git" / "FETCH_HEAD").exists()


def test_read_only_text_names_the_maintainer(tmp_path):
    text = U.not_writable(tmp_path)
    assert "not writable by you" in text and "Ask the maintainer (whoever installed it)" in text


def test_update_py_is_python_36_grammar():
    src = (REPO / "mace" / "update.py").read_text()
    try:
        ast.parse(src, feature_version=(3, 6))
    except TypeError:
        pytest.skip("this Python's ast has no feature_version")


# ---- the script itself

def test_script_hygiene():
    raw = SCRIPT.read_bytes()
    assert b"\r" not in raw and raw.startswith(b"#!/usr/bin/env bash\n")
    text = raw.decode()
    assert not re.search(r"\beval\b", text)
    # it removes only the status check's own mktemp -d folder, by its exact path
    assert re.findall(r"^\s*rm\b.*$", text, re.M) == ['    rm -rf -- "$chk"']
    assert text.count("chk=$(mktemp -d)") == 1
    ls = subprocess.run(["git", "-C", str(REPO), "ls-files", "-s", "scripts/install-mace.sh"], capture_output=True,
                        text=True)
    if ls.returncode == 0 and ls.stdout:
        assert ls.stdout.startswith("100755"), ls.stdout
    else:
        assert SCRIPT.stat().st_mode & stat.S_IXUSR
    r = subprocess.run([BASH, "-n", str(SCRIPT)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_script_passes_shellcheck():
    sc = shutil.which("shellcheck")
    if not sc:
        pytest.skip("shellcheck is not installed")
    r = subprocess.run([sc, str(SCRIPT)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_checksums_list_the_install_script():
    import hashlib
    sums = dict(reversed(ln.split()) for ln in (REPO / "scripts" / "SHA256SUMS").read_text().splitlines() if ln)
    assert sums["install-mace.sh"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
