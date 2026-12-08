"""One reader of the rejoin setting on every route (FIX-P456g, F456-68; decision 58).

``core.whole.rejoin_setting`` takes the folder file's layer only from its caller (CORE C1: mace/core reads no
utils module), and ``mace.utils.folder_settings.rejoin_setting`` is the caller that passes it. A product file that
calls the core reader itself would ignore the user's ``[setup] rejoin`` with no message, so the scan below (``ast``
over the product files, as ``tests/test_no_cross_contamination.py``) allows that import and call nowhere outside
``mace/utils/folder_settings.py`` and ``mace/core``: the allow-list is empty.

The routes themselves, in fresh subprocesses: ``mace convert --code qe|lammps`` and CRYSTAL's ``mace convert``
(``tests/test_rejoin_routes.py``: the folder value written, the default without it) and the hand-off of another
code's chain through ``mace next --code crystal`` (below: the same folder file is read, a value that is not allowed
refused with the reader's text naming it, nothing set gives the deck the variable's touching gives)."""
import ast
import os
import shutil
from pathlib import Path

import pytest

from helpers import REPO_ROOT

ALLOWED = (REPO_ROOT / "mace" / "utils" / "folder_settings.py", REPO_ROOT / "mace" / "core")
SKIP = ("mace/gui/static/vendor/",)


def _product_files():
    for root in (REPO_ROOT / "mace", REPO_ROOT / "Crystal_d12", REPO_ROOT / "Crystal_d3"):
        for p in sorted(root.rglob("*.py")) if root.is_dir() else ():
            rel = p.relative_to(REPO_ROOT).as_posix()
            if not any(rel.startswith(s) for s in SKIP):
                yield p
    yield REPO_ROOT / "mace_cli"


def _core_reader_uses(path):
    """(line, text) of each import of ``rejoin_setting`` from ``mace.core.whole`` and each ``whole.rejoin_setting``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "mace.core.whole" and \
                any(a.name == "rejoin_setting" for a in node.names):
            out.append((node.lineno, "from mace.core.whole import rejoin_setting"))
        if isinstance(node, ast.ImportFrom) and node.module == "mace.core" and any(a.name == "whole" for a in node.names):
            out.append((node.lineno, "from mace.core import whole"))
        if isinstance(node, ast.Attribute) and node.attr == "rejoin_setting" and isinstance(node.value, ast.Attribute) \
                and node.value.attr == "whole":
            out.append((node.lineno, "whole.rejoin_setting"))
    return out


def test_no_product_file_calls_the_core_reader_past_the_folder_layer():
    found = {}
    for p in _product_files():
        if any(p == a or a in p.parents for a in ALLOWED):
            continue
        uses = _core_reader_uses(p)
        if uses:
            found[p.relative_to(REPO_ROOT).as_posix()] = uses
    assert not found, ("call mace.utils.folder_settings.rejoin_setting (the reader with the folder file's layer): "
                       "%r" % found)


def test_the_scan_sees_a_direct_call():
    """The scan itself: a file importing the core reader is found (so an empty answer above means none)."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.py"
        p.write_text("def f():\n    from mace.core.whole import rejoin_setting\n    return rejoin_setting()\n")
        assert _core_reader_uses(p) == [(2, "from mace.core.whole import rejoin_setting")]


# ---------------------------------------------------------------- the hand-off route in a fresh subprocess
def _chain_parent(tmp_path):
    pytest.importorskip("ase", reason="the QE writer and the parent's structure need ASE")
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    import route_parity
    return route_parity.parent_run("qe", "default", "OPT", 1, tmp_path / "parent").out


def _next(tmp_path, name, out, folder=None, **env):
    from test_cli_code_qe import child_env, mace
    work = tmp_path / name
    work.mkdir()
    if folder is not None:
        (work / "mace-folder.toml").write_text("[setup]\n" + "".join('%s = "%s"\n' % kv for kv in folder.items()))
    e = child_env(tmp_path)
    for key in ("MACE_REJOIN", "MACE_REJOIN_MARGIN", "MACE_FOLDER_SETTINGS"):
        e.pop(key, None)
    e.update(env)
    p = mace(e, "next", "--batch", "--code", "crystal", "--calc-type", "SP", str(out), cwd=work)
    decks = sorted(work.glob("*.d12"))
    return p, (decks[0].read_text() if len(decks) == 1 else None)


def test_mace_next_to_crystal_reads_the_folder_file(tmp_path):
    out = _chain_parent(tmp_path)
    p, bad = _next(tmp_path, "bad", out, folder={"rejoin": "sometimes"})
    assert bad is None and p.returncode != 0, p.stdout[-2000:] + p.stderr[-2000:]
    want = "setup.rejoin in %s must be touching, nearest or off, got 'sometimes'" % (tmp_path / "bad" / "mace-folder.toml")
    assert want in p.stdout + p.stderr, p.stdout[-2000:] + p.stderr[-2000:]
    p, default = _next(tmp_path, "default", out)
    q, env = _next(tmp_path, "env", out, MACE_REJOIN="touching")
    r, folder = _next(tmp_path, "folder", out, folder={"rejoin": "touching"})
    assert default is not None and default == env == folder, (p.stderr[-2000:], q.stderr[-2000:], r.stderr[-2000:])
