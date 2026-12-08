"""P3M-0: the codemod tests/tools/move_crystal_scripts.py that P3M-A (W16) runs to move Crystal_d12/ and Crystal_d3/
into mace/codes/crystal/{d12,d3}/ (decision 46).

  (a) the dry run on this checkout writes no tracked file (sha256 of every tracked file under both folders and
      mace/, and `git status`, before and after);
  (b) it leaves no grep hit unclassified, and its module list is `git ls-tree` of both folders;
  (c) since the move (P3M-A), --apply on a copy of the moved package modules with their stand-ins (plus a minimal
      mace/) changes nothing, and the moved modules all compile and import no sibling by bare or Crystal_d1x. name;
  (d) a CRLF module stays CRLF; (e) applying twice equals applying once; (f) a deck-text string and a dictionary
      key naming a module are untouched; (g) --apply without --i-am-p3m-a refuses; (h) the dotted forms
      `from Crystal_d3.d3_x import a` and `from Crystal_d3 import d3_x` become package imports;
  plus the stand-in design (brief §1.3): the old bare name, the old dotted name and the package name are one
  module object, and an entry script prints the same through its stand-in.
Every expectation is structural (file sets, byte equality); no numbers.
"""
import ast
import hashlib
import json
import os
import subprocess
import sys

import pytest

from helpers import REPO_ROOT, new_isolated_dir

TOOL = REPO_ROOT / "tests" / "tools" / "move_crystal_scripts.py"
FOLDERS = ("Crystal_d12", "Crystal_d3")


def _tool(*args, cwd=None):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run([sys.executable, str(TOOL), *map(str, args)], cwd=str(cwd or REPO_ROOT), env=env,
                          capture_output=True, text=True, timeout=300)


def _tool_new():
    """The tool's NEW list (tests/tools/move_crystal_scripts.py: modules first written in a target after the move)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("move_crystal_scripts", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return tuple(mod.NEW)


def _git(root, *args):
    r = subprocess.run(["git", *args], cwd=str(root), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def _is_checkout():
    r = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=str(REPO_ROOT), capture_output=True, text=True)
    return r.returncode == 0 and os.path.realpath(r.stdout.strip()) == os.path.realpath(str(REPO_ROOT))


def _digests(paths):
    return {p: hashlib.sha256((REPO_ROOT / p).read_bytes()).hexdigest() for p in paths if (REPO_ROOT / p).is_file()}


def _new_repo(root, files, executable=()):
    """A git repository at root holding files ({relpath: str or bytes}, the paths in `executable` mode 755),
    committed."""
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        if rel in executable:
            p.chmod(0o755)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", "commit", "-q", "-m", "a")


def _minimal_mace():
    # _mace_path.py tells MACE apart by mace/queue/manager.py
    return {"mace/__init__.py": "", "mace/codes/__init__.py": "", "mace/codes/crystal/__init__.py": "",
            "mace/queue/__init__.py": "", "mace/queue/manager.py": ""}


def _bare_or_dotted(text, stems):
    out = []
    for node in ast.walk(ast.parse(text)):
        names = ([node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else
                 [a.name for a in node.names] if isinstance(node, ast.Import) else [])
        out += [n for n in names if n.split(".")[0] in stems or n.split(".")[0] in FOLDERS]
    return out


FIXTURE = {
    "Crystal_d12/d12_aa.py": ('VALUE = 7\n'
                              'DECK = "d12_aa OPTGEOM\\nEND\\n"  # deck text naming a module\n'
                              'KEYS = {"d12_aa": "a key, not an import"}\n'),
    "Crystal_d12/d12_entry.py": ("import _mace_path  # noqa: F401\n"
                                 "import sys\n"
                                 "from pathlib import Path\n\n"
                                 "# Add Crystal_d3 to path for imports\n"
                                 "sys.path.insert(0, str(Path(__file__).parent.parent / \"Crystal_d3\"))\n"
                                 "from d12_aa import VALUE\n"
                                 "from d3_cc import other\n\n\n"
                                 "def main():\n"
                                 "    print('entry', VALUE, other(), sys.argv[1:])\n\n\n"
                                 "if __name__ == '__main__':\n"
                                 "    main()\n"),
    "Crystal_d12/d12_crlf.py": b"import d12_aa\r\nX = d12_aa.VALUE\r\n",
    "Crystal_d12/d12_ff.py": "from Crystal_d3.d3_dd import Y\n",
    "Crystal_d12/example_configs/x.json": "{}\n",
    "Crystal_d3/d3_cc.py": ("from Crystal_d3.d3_dd import Y\n"
                            "from Crystal_d3 import d3_dd\n\n\n"
                            "def other():\n"
                            "    return Y + d3_dd.Y\n"),
    "Crystal_d3/d3_dd.py": "Y = 2\n",
    "Crystal_d3/d3_ee.py": "from d12_aa import VALUE\nimport d12_aa as A\n",
    "Crystal_d3/Archived/old.txt": "the removal group\n",
}


@pytest.fixture
def fixture_repo(tmp_path):
    root = new_isolated_dir(tmp_path, "repo")
    files = dict(FIXTURE, **_minimal_mace())
    bootstrap = (REPO_ROOT / "Crystal_d12" / "_mace_path.py").read_text(encoding="utf-8")
    files["Crystal_d12/_mace_path.py"] = files["Crystal_d3/_mace_path.py"] = bootstrap
    _new_repo(root, files)
    return root


def _run_entry(root, cwd):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME")}
    return subprocess.run([sys.executable, str(root / "Crystal_d12" / "d12_entry.py"), "a", "b"], cwd=str(cwd),
                          env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.skipif(not _is_checkout(), reason="needs this checkout's git work tree")
def test_a_b_dry_run_writes_nothing_and_classifies_every_hit(tmp_path):
    tracked = [p for p in _git(REPO_ROOT, "ls-files", "-z", "--", *FOLDERS, "mace").split("\0") if p]
    before, status = _digests(tracked), _git(REPO_ROOT, "status", "--porcelain")
    out = new_isolated_dir(tmp_path, "dry")
    r = _tool("--dry-run", "--out", out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _digests(tracked) == before
    assert _git(REPO_ROOT, "status", "--porcelain") == status
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    assert plan["unclassified"] == [] and plan["mismatch"] == []
    ls_tree = sorted(p for p in _git(REPO_ROOT, "ls-tree", "--name-only", "HEAD", "Crystal_d12/", "Crystal_d3/")
                     .split("\n") if p.endswith(".py"))
    assert plan["module_list"] == ls_tree
    assert {m["path"] for m in plan["modules"] if m["state"] in ("pending", "moved")} | \
        {m["path"] for m in plan["modules"] if m["kind"] == "keep"} == set(ls_tree)
    # the tree is moved (P3M-A): nothing is left to move, remove or decide
    assert [m["path"] for m in plan["modules"] if m["state"] == "pending"] == []
    assert plan["blockers"] == [] and plan["removals"] == [] and plan["moves"] == []
    # each rewritten module compiles and keeps no bare sibling import (checked on the planned text)
    assert all(c["compiles"] and not c["bare_imports_left"] for c in plan["rewrite_checks"])
    assert {"report.txt", "inventory.md"} <= {p.name for p in out.iterdir()}


def test_c_apply_on_a_copy_of_the_moved_modules_changes_nothing(tmp_path):
    root = new_isolated_dir(tmp_path, "repo")
    files, executable = _minimal_mace(), set()
    targets = (("Crystal_d12", "mace/codes/crystal/d12"), ("Crystal_d3", "mace/codes/crystal/d3"))
    for folder, target in targets:
        for d in (folder, target):
            for p in sorted((REPO_ROOT / d).glob("*.py")):
                files["%s/%s" % (d, p.name)] = p.read_bytes()
                if os.access(p, os.X_OK):   # the modes too (2026-11-04, FIX-W16b: the stand-ins keep the bit)
                    executable.add("%s/%s" % (d, p.name))
    _new_repo(root, files, executable)
    head = _git(root, "rev-parse", "HEAD^{tree}")
    r = _tool("--apply", "--i-am-p3m-a", "--root", root)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _git(root, "status", "--porcelain") == ""
    _git(root, "add", "-A")
    assert _git(root, "write-tree") == head
    stems = {name.rsplit("/", 1)[1][:-3] for name in files if name.startswith(FOLDERS)}
    new = _tool_new()
    for folder, target in targets:
        assert (root / target / "__init__.py").read_bytes() == b""
        # a module first written in the target after the move (the tool's NEW) had no old path: none at the old
        # folder (the moved modules' stand-ins are the record of it), and the apply writes none
        for name in (n.rsplit("/", 1)[1] for n in new if n.startswith(target + "/")):
            assert (root / target / name).is_file() and "%s/%s" % (folder, name) not in files, name
            assert not (root / folder / name).exists(), name
        moved = sorted(p.name for p in (root / target).glob("*.py") if p.name != "__init__.py"
                       and "%s/%s" % (target, p.name) not in new)
        assert moved == sorted(n.rsplit("/", 1)[1] for n in files if n.startswith(folder + "/")
                               and not n.endswith("_mace_path.py"))
        for name in moved:
            text = (root / target / name).read_text(encoding="utf-8")
            compile(text, name, "exec")
            assert _bare_or_dotted(text, stems) == [], name
            stand_in = (root / folder / name).read_text(encoding="utf-8")
            compile(stand_in, name, "exec")
            assert "mace.codes.crystal.%s.%s" % (target.rsplit("/", 1)[1], name[:-3]) in stand_in
        assert (root / folder / "_mace_path.py").is_file() and not (root / target / "_mace_path.py").exists()


def test_d_e_f_h_fixture_crlf_idempotent_text_and_dotted(fixture_repo):
    root = fixture_repo
    r = _tool("--apply", "--i-am-p3m-a", "--root", root)
    assert r.returncode == 0, r.stdout + r.stderr
    d12, d3 = root / "mace/codes/crystal/d12", root / "mace/codes/crystal/d3"
    # (d) CRLF kept, and the import is rewritten
    crlf = (d12 / "d12_crlf.py").read_bytes()
    assert crlf == b"from . import d12_aa\r\nX = d12_aa.VALUE\r\n"
    # (f) deck text and a dictionary key naming a module are untouched (the module moves byte for byte)
    assert (d12 / "d12_aa.py").read_text(encoding="utf-8") == FIXTURE["Crystal_d12/d12_aa.py"]
    # (h) the dotted forms, in the same folder and across folders; bare cross-folder imports
    assert (d3 / "d3_cc.py").read_text(encoding="utf-8").startswith(
        "from .d3_dd import Y\nfrom . import d3_dd\n")
    assert (d12 / "d12_ff.py").read_text(encoding="utf-8") == "from mace.codes.crystal.d3.d3_dd import Y\n"
    assert (d3 / "d3_ee.py").read_text(encoding="utf-8") == (
        "from mace.codes.crystal.d12.d12_aa import VALUE\nfrom mace.codes.crystal.d12 import d12_aa as A\n")
    # `import _mace_path` is dropped inside the package (its line kept empty), kept in the stand-in
    entry = (d12 / "d12_entry.py").read_text(encoding="utf-8")
    assert entry.split("\n")[0] == "" and "_mace_path" not in entry and "Crystal_d3" not in entry
    assert len(entry.split("\n")) == len(FIXTURE["Crystal_d12/d12_entry.py"].split("\n"))  # line numbers kept
    assert "import _mace_path" in (root / "Crystal_d12/d12_entry.py").read_text(encoding="utf-8")
    # data moves, the removal group goes, nothing else is left behind
    assert (d12 / "example_configs/x.json").is_file() and not (root / "Crystal_d3/Archived").exists()
    # (e) applying twice equals applying once
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "moved")
    head = _git(root, "rev-parse", "HEAD^{tree}")
    r = _tool("--apply", "--i-am-p3m-a", "--root", root)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _git(root, "status", "--porcelain") == ""
    _git(root, "add", "-A")
    assert _git(root, "write-tree") == head


def test_g_apply_refuses_without_the_guard_or_on_a_changed_tree(fixture_repo):
    root = fixture_repo
    r = _tool("--apply", "--root", root)
    assert r.returncode == 2 and "--i-am-p3m-a" in r.stderr
    assert _git(root, "status", "--porcelain") == ""
    (root / "Crystal_d3/d3_dd.py").write_text("Y = 3\n", encoding="utf-8")
    r = _tool("--apply", "--i-am-p3m-a", "--root", root)
    assert r.returncode == 2 and "tracked changes" in r.stderr
    assert not (root / "mace/codes/crystal/d12").exists()


def test_stand_ins_keep_the_old_names_one_module(fixture_repo, tmp_path):
    root = fixture_repo
    cwd = new_isolated_dir(tmp_path, "cwd")
    before = _run_entry(root, cwd)
    assert before.returncode == 0, before.stderr
    r = _tool("--apply", "--i-am-p3m-a", "--root", root)
    assert r.returncode == 0, r.stdout + r.stderr
    after = _run_entry(root, cwd)
    assert (after.returncode, after.stdout) == (0, before.stdout), after.stderr
    probe = ("import sys\n"
             "sys.path[:0] = [sys.argv[1] + '/Crystal_d12', sys.argv[1] + '/Crystal_d3', sys.argv[1]]\n"
             "import d12_aa, d3_dd\n"
             "import Crystal_d12.d12_aa\n"
             "from Crystal_d3 import d3_dd as dotted\n"
             "import mace.codes.crystal.d12.d12_aa as pkg12, mace.codes.crystal.d3.d3_dd as pkg3\n"
             "assert d12_aa is Crystal_d12.d12_aa is pkg12 is sys.modules['Crystal_d12.d12_aa']\n"
             "assert d3_dd is dotted is pkg3\n"
             "print('one module')\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    p = subprocess.run([sys.executable, "-c", probe, str(root)], cwd=str(cwd), env=env, capture_output=True,
                       text=True, timeout=60)
    assert (p.returncode, p.stdout) == (0, "one module\n"), p.stderr
