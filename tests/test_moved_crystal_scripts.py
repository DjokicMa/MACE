"""P3M-A: Crystal_d12/ and Crystal_d3/ moved into mace/codes/crystal/{d12,d3}/ (decision 46); the old paths are
stand-ins until after MACE 1.2.0 (phases/P3.md row P3M-A: every old path resolves to the new object, every entry
stand-in runs --help).

  (a) every moved module is one object under its bare name, its dotted Crystal_d1x name and its package name;
  (b) every entry stand-in prints the same --help bytes and exit status as `python -m` of the package module, and
      the six PS-A entries still print the W14 base's bytes; every stand-in keeps its module's #! line and mode,
      and the two executable ones run from PATH;
  (c) soc_ecp reads its spin-orbit ECPs from mace/codes/crystal/d12/basis_sets/sopseud/ (moved out of
      Crystal_d3/Archived/ before Archived/ was removed);
  (d) Crystal_d3/Archived/ is gone, and with it mace_config's three template folders and get_template_path;
  (e) mace_config's data folders lie under mace/codes/crystal/;
  (f) importing a package module adds only the package chain (stdlib-only __init__ files) to what its own
      imports add;
  (h) mace.workflow.executor._basis_path_exists still finds a bundled family when the bare import fails.
The module and entry lists are read from git, never typed. Skips only where git is missing.
"""
import ast
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

from helpers import REPO_ROOT, new_isolated_dir

FOLDERS = {"Crystal_d12": "d12", "Crystal_d3": "d3"}
PACKAGE = REPO_ROOT / "mace" / "codes" / "crystal"
SOPSEUD = PACKAGE / "d12" / "basis_sets" / "sopseud"

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _ls_files(*paths):
    r = subprocess.run(["git", "ls-files", "-z", "--", *paths], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return [p for p in r.stdout.split("\0") if p]


def _top_level_py(folder):
    prefix = folder.rstrip("/") + "/"
    return sorted(p[len(prefix):-3] for p in _ls_files(prefix) if p.endswith(".py") and "/" not in p[len(prefix):])


def _old_modules():
    """(folder, stem) of every module of the old folders that moved (_mace_path.py stays at both old paths)."""
    return [(folder, stem) for folder in FOLDERS for stem in _top_level_py(folder) if stem != "_mace_path"]


def _has_main_guard(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            names = [n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)]
            consts = [n.value for n in ast.walk(node.test) if isinstance(n, ast.Constant)]
            if names == ["__name__"] and consts == ["__main__"]:
                return True
    return False


def _entries():
    return [(folder, stem) for folder, stem in _old_modules() if _has_main_guard(REPO_ROOT / folder / f"{stem}.py")]


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM")}
    env["COLUMNS"] = "80"
    env.update(extra)
    return env


def _python(argv, cwd, **extra):
    return subprocess.run([sys.executable, *map(str, argv)], cwd=str(cwd), env=_env(**extra), capture_output=True,
                          timeout=300)


# --- (a) one module object under three names --------------------------------------------------------------------

@needs_git
def test_a_the_package_holds_every_moved_module():
    moved = sorted((FOLDERS[folder], stem) for folder, stem in _old_modules())
    package = sorted((d, stem) for d in FOLDERS.values() for stem in _top_level_py(f"mace/codes/crystal/{d}")
                     if stem != "__init__")
    assert package == moved
    for d in FOLDERS.values():
        assert (PACKAGE / d / "__init__.py").read_bytes() == b""


@needs_git
def test_a_bare_dotted_and_package_names_are_one_module():
    # sys.path as tests/conftest.py sets it: the old folders first, then the repository root
    pairs = [(folder, FOLDERS[folder], stem) for folder, stem in _old_modules()]
    probe = ("import importlib, json, sys\n"
             "sys.path[:0] = [sys.argv[1] + '/Crystal_d3', sys.argv[1] + '/Crystal_d12', sys.argv[1]]\n"
             "def load(name):\n"
             "    try:\n"
             "        return importlib.import_module(name)\n"
             "    except Exception as exc:   # an optional dependency missing in this interpreter\n"
             "        return type(exc).__name__\n"
             "bad = []\n"
             "for folder, d, stem in json.loads(sys.argv[2]):\n"
             "    got = [load(stem), load(folder + '.' + stem), load('mace.codes.crystal.%s.%s' % (d, stem))]\n"
             "    if isinstance(got[2], str):   # the package module cannot load here: each name fails alike\n"
             "        ok = got[0] == got[1] == got[2]\n"
             "    else:\n"
             "        ok = got[0] is got[1] is got[2]\n"
             "    if not ok:\n"
             "        bad.append([stem, [g if isinstance(g, str) else g.__name__ for g in got]])\n"
             "print(json.dumps(bad))\n")
    r = _python(["-c", probe, REPO_ROOT, json.dumps(pairs)], REPO_ROOT)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    assert json.loads(r.stdout.decode().strip().splitlines()[-1]) == []


# --- (b) every entry stand-in runs --help as the package module does --------------------------------------------

def _help_layout_measured():
    if sys.version_info[:2] not in ((3, 11), (3, 12)):
        pytest.skip("argparse's help layout was measured on 3.11 and 3.12")


@needs_git
def test_b_eight_entry_scripts():
    # 8: inventory G1's "entry" modules (P3M_INVENTORY.md G1, the dry run at 33c60392: the modules with a
    # top-level `if __name__ == "__main__":`)
    assert len(_entries()) == 8, _entries()


@needs_git
@pytest.mark.parametrize("folder,stem", [pytest.param(f, s, id=f"{f}/{s}") for f, s in _entries()])
def test_b_entry_stand_in_prints_what_the_package_module_prints(folder, stem, tmp_path):
    _help_layout_measured()
    old_cwd, new_cwd = new_isolated_dir(tmp_path, "old"), new_isolated_dir(tmp_path, "new")
    old = _python([REPO_ROOT / folder / f"{stem}.py", "--help"], old_cwd)
    new = _python(["-m", f"mace.codes.crystal.{FOLDERS[folder]}.{stem}", "--help"], new_cwd,
                  PYTHONPATH=str(REPO_ROOT))
    assert (old.returncode, old.stdout) == (new.returncode, new.stdout), old.stderr.decode(errors="replace")
    assert sorted(p.name for p in old_cwd.iterdir()) == sorted(p.name for p in new_cwd.iterdir())
    from test_ps_bootstrap import HELP_SHA256   # PS-A's capture at the W14 base (refactor oracle)
    key = f"{folder}/{stem}.py"
    if key in HELP_SHA256:
        assert old.returncode == 0
        assert hashlib.sha256(old.stdout).hexdigest() == HELP_SHA256[key]


def _mode_and_shebang(rel):
    r = subprocess.run(["git", "ls-files", "-s", "--", rel], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout, (rel, r.stderr)
    first = (REPO_ROOT / rel).read_bytes().split(b"\n", 1)[0]
    return r.stdout.split()[0], first if first.startswith(b"#!") else None


@needs_git
def test_b_stand_ins_keep_the_package_modules_shebang_and_mode():
    # 2026-11-04 (FIX-W16b, REV-W16 finding 2): setup_mace.py and activate_mace.sh put both old folders on PATH,
    # so a stand-in keeps its module's #! line and executable bit (the package modules kept the base's)
    got = {f"{folder}/{stem}.py": _mode_and_shebang(f"{folder}/{stem}.py") for folder, stem in _old_modules()}
    want = {f"{folder}/{stem}.py": _mode_and_shebang(f"mace/codes/crystal/{FOLDERS[folder]}/{stem}.py")
            for folder, stem in _old_modules()}
    assert got == want


def _executable_stand_ins():
    return [(folder, stem) for folder, stem in _old_modules()
            if _mode_and_shebang(f"{folder}/{stem}.py")[0] == "100755"]


@needs_git
def test_b_two_executable_stand_ins():
    # 2: the old-path .py files with mode 100755 at the W16 base (`git ls-tree -r 33c60392 -- Crystal_d12
    # Crystal_d3`; the 27 others were data files under Crystal_d3/Archived/, which P3M-A removed)
    assert _executable_stand_ins() == [("Crystal_d12", "check_geometry_mismatch"), ("Crystal_d3", "CRYSTALOptToD3")]


@needs_git
@pytest.mark.skipif(os.name == "nt", reason="a #! line and an executable bit run a script on POSIX only")
@pytest.mark.parametrize("folder,stem", [pytest.param(f, s, id=f"{f}/{s}") for f, s in _executable_stand_ins()])
def test_b_executable_stand_in_runs_from_path(folder, stem, tmp_path):
    # PATH holds only the old folder and this interpreter's folder (for `#!/usr/bin/env python3`); no MACE_HOME
    path = os.pathsep.join([str(REPO_ROOT / folder), os.path.dirname(sys.executable)])
    if shutil.which("python3", path=path) is None:
        pytest.skip("this interpreter's folder has no python3 for the #! line")
    cwd = new_isolated_dir(tmp_path, "cwd")
    r = subprocess.run([f"{stem}.py", "--help"], cwd=str(cwd), env=_env(PATH=path), capture_output=True, timeout=300)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    direct = _python([REPO_ROOT / folder / f"{stem}.py", "--help"], new_isolated_dir(tmp_path, "direct"))
    assert (direct.returncode, r.stdout) == (0, direct.stdout)


# --- (c) the spin-orbit ECPs ------------------------------------------------------------------------------------

@needs_git
def test_c_soc_ecp_reads_the_moved_sopseud_folder():
    from mace.codes.crystal.d12 import soc_ecp
    assert os.path.realpath(soc_ecp.SOPSEUD_DIR) == os.path.realpath(SOPSEUD)
    tracked = [p.rsplit("/", 1)[1] for p in _ls_files("mace/codes/crystal/d12/basis_sets/sopseud/")]
    # 82 tracked files: `git ls-files Crystal_d3/Archived/basis/sopseud` at the W16 base 33c60392 (inventory H2),
    # 81 named 2NN.mol (the Stuttgart spin-orbit ECPs, Z = NN) and an empty __init__.py (ls at the base)
    assert len(tracked) == 82
    mol = sorted(n for n in tracked if re.fullmatch(r"2\d\d\.mol", n))
    assert len(mol) == 81 and sorted(set(tracked) - set(mol)) == ["__init__.py"]
    # hand calculation from the file names: 2NN.mol holds element Z = 2NN - 200
    assert soc_ecp.available_so_ecps() == sorted(int(n[:3]) - 200 for n in mol)
    assert soc_ecp.load_so_ecp(83) is not None   # 283.mol, bismuth (tests/test_soc_ecp.py reads the same file)


def pin_sopseud(text):
    """Listed pin P3M-move: [the folder soc_ecp reads, relative to the repository; sha256 of its files]."""
    from mace.codes.crystal.d12 import soc_ecp
    folder = os.path.realpath(soc_ecp.SOPSEUD_DIR)
    digest = hashlib.sha256()
    for name in sorted(os.listdir(folder)):
        with open(os.path.join(folder, name), "rb") as fh:
            digest.update(name.encode() + b"\0" + fh.read() + b"\0")
    return [os.path.relpath(folder, os.path.realpath(REPO_ROOT)).replace(os.sep, "/"), digest.hexdigest()]


def pin_has_name(text, module):
    """Listed pin P3M-move: whether `module` (imported fresh in a child) defines the name `text`."""
    code = "import sys; sys.path.insert(0, sys.argv[1]); import %s as m; print(hasattr(m, sys.argv[2]))" % module
    r = subprocess.run([sys.executable, "-c", code, str(REPO_ROOT), text], cwd=str(REPO_ROOT), env=_env(),
                       capture_output=True, text=True, timeout=120)
    return r.stdout.strip() == "True"


# --- (d) Archived/ removed --------------------------------------------------------------------------------------

@needs_git
def test_d_archived_is_removed_and_mace_config_names_none_of_it():
    assert _ls_files("Crystal_d3/Archived") == []
    for name in ("BAND_PLOT_DIR", "D3_INPUT_DIR", "PARAMETERS_DIR", "get_template_path"):
        assert not pin_has_name(name, "mace_config"), name


# --- (e) mace_config's data folders -----------------------------------------------------------------------------

def test_e_mace_config_data_folders_lie_in_the_package():
    import mace_config
    for name in ("BASIS_SETS_DIR", "RCSR_DIR", "EXAMPLE_CONFIGS_DIR"):
        path = getattr(mace_config, name)
        assert path.is_dir(), (name, path)
        assert os.path.realpath(path).startswith(os.path.realpath(PACKAGE) + os.sep), (name, path)


# --- (f) the package chain adds nothing but stdlib ----------------------------------------------------------------

def _added(code, cwd):
    probe = "import sys\nbefore = set(sys.modules)\n" + code + "\nprint(sorted(set(sys.modules) - before))\n"
    r = _python(["-c", probe, REPO_ROOT], cwd)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    return set(ast.literal_eval(r.stdout.decode().strip().splitlines()[-1]))


def test_f_a_package_import_adds_only_the_package_chain(tmp_path):
    cwd = new_isolated_dir(tmp_path, "cwd")
    chain = {"mace", "mace.codes", "mace.codes.crystal", "mace.codes.crystal.d12"}
    pkg = _added("sys.path.insert(0, sys.argv[1])\nimport mace.codes.crystal.d12.d12_constants", cwd)
    bare = _added("sys.path[:0] = [sys.argv[1] + '/Crystal_d12', sys.argv[1]]\nimport d12_constants", cwd)
    assert chain | {"mace.codes.crystal.d12.d12_constants"} <= pkg
    # the bare name through its stand-in loads exactly the package module's footprint plus the alias itself
    assert pkg == bare - {"d12_constants"}
    # outside the chain and the moved siblings it imports, only standard library modules
    stdlib = set(sys.stdlib_module_names)
    rest = {m for m in pkg - chain if not m.startswith("mace.codes.crystal.d12.")}
    assert {m for m in rest if m.split(".")[0] not in stdlib} == set()


# --- (h) the by-path fallback of _basis_path_exists ---------------------------------------------------------------

def test_h_basis_path_exists_falls_back_to_the_package_library(monkeypatch, tmp_path):
    import mace_config
    from mace.workflow import executor
    monkeypatch.setitem(sys.modules, "basis_library", None)   # the bare import fails, as in a bare job folder
    # a bundled family is a .lib record set (mace_config.py: BASIS_TRIPLEZETA_DIR = BASIS_SETS_DIR / ...), so its
    # directory path does not exist on disk; only basis_library knows it
    assert not mace_config.BASIS_TRIPLEZETA_DIR.exists()
    assert executor._basis_path_exists(mace_config.DEFAULT_TZ_PATH) is True
    assert executor._basis_path_exists(str(tmp_path / "no_such_basis") + "/") is False
