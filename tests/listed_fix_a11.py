"""Adapters for the FIX-A11 listed pins (tests/data/listed_changes/{CI-fixes,P1-D,PF-5,monitor-workflow,
pore-offset}.json): the merged changes Marcus approved under A11, pinned after the fact.

Each takes the case text, as tests/test_listed_changes.py calls it. Test-only; nothing in the product
imports this module.

    volume_bar_fallbacks  the literal colors after `css("--...") ||` in volume.js drawBar (the volume
                          color bar), distinct, in first-seen order
    module_skips          whether a test module skips at import without a package
                          (a top-level pytest.importorskip("<name>") statement)
    pore_grid_offset      pores.js: GRID_OFF's value (None without one) and how many Math.floor calls
                          of coarsen's bin key add it
    pore_face_bins        text = JSON {"h", "x"}: the number of distinct bins the x values fall in under
                          the key expression of pores.js coarsen, Math.floor(x / h + GRID_OFF), with
                          GRID_OFF read from pores.js (0 without one)
    broken_ase            text = "no_scipy" (ase imports, scipy is blocked, so ase.db does not) or
                          "db_raises" (a stub ase whose ase.db raises RuntimeError): a child process
                          imports mace.database.materials and then uses a structure store;
                          {"import_ok", "has_ase_at_import", "warned_at" ("import" | "first use" | None)}
    monitor_command       mace/workflow/monitor_workflow.command_for of the text split as a shell line

`pore_face_bins` and `broken_ase` take `repo` (default: this checkout), so the
`before` values can be re-derived from a parent commit's tree (`git archive <commit> mace | tar -x`).
"""
import ast
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PORES_JS = Path("mace") / "gui" / "static" / "js" / "viewport" / "pores.js"
WARNING = "Warning: ASE not available. Structure storage will be limited."
TIMEOUT = 120

_COLOR = r'"(#[0-9A-Fa-f]{3,8}|rgba?\([^")]*\))"'


def volume_bar_fallbacks(text):
    start = text.index("function drawBar(")
    nxt = re.compile(r"\n\s*function \w+\(").search(text, start + 1)
    body = text[start:nxt.start() if nxt else len(text)]
    seen = []
    for color in re.findall(r'css\("--[\w-]+"\)\s*\|\|\s*' + _COLOR, body):
        if color not in seen:
            seen.append(color)
    return seen


def module_skips(text, name):
    for node in ast.parse(text).body:
        call = node.value if isinstance(node, ast.Expr) else None
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "importorskip" and call.args
                and isinstance(call.args[0], ast.Constant) and call.args[0].value == name):
            return True
    return False


def _pores_js(repo):
    return (Path(repo or REPO_ROOT) / PORES_JS).read_text(encoding="utf-8")


def _grid_off(js):
    m = re.search(r"^const GRID_OFF = ([-+0-9.eE]+);", js, re.M)
    return float(m.group(1)) if m else None


def pore_grid_offset(text):
    return {"GRID_OFF": _grid_off(text),
            "offset_floors": len(re.findall(r"Math\.floor\(\w+ / h \+ GRID_OFF\)", text))}


def pore_face_bins(text, repo=None):
    case = json.loads(text)
    off = _grid_off(_pores_js(repo)) or 0.0
    h = case["h"]
    return len({math.floor(x / h + off) for x in case["x"]})


_ASE_STUB = "class Atoms:\n    pass\n"
_ASE_DB_STUB = "raise RuntimeError('a broken ase.db')\n"
_SCIPY_BLOCK = ("import sys\n"
                "class _Block:\n"
                "    def find_spec(self, name, path=None, target=None):\n"
                "        if name == 'scipy' or name.startswith('scipy.'):\n"
                "            raise ImportError('blocked: ' + name, name=name)\n"
                "sys.meta_path.insert(0, _Block())\n")
_CHILD = ("import json, sys\n"
          "print('@mark import', file=sys.stderr, flush=True)\n"
          "try:\n"
          "    import mace.database.materials as m\n"
          "except Exception:\n"
          "    print('@result ' + json.dumps([False, None]))\n"
          "    sys.exit(0)\n"
          "print('@result ' + json.dumps([True, m.HAS_ASE]))\n"
          "print('@mark use', file=sys.stderr, flush=True)\n"
          "try:\n"
          "    db = m.MaterialDatabase(sys.argv[1], ase_db_path=sys.argv[2])\n"
          "    db.ase_db\n"
          "except Exception:\n"
          "    pass\n")


def broken_ase(text, repo=None):
    if text == "no_scipy":
        pytest.importorskip("ase")  # the real ase, with scipy blocked
    elif text != "db_raises":
        raise ValueError(f"unknown broken install {text!r}")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        head = ""
        if text == "db_raises":
            (tmp / "stub" / "ase" / "db").mkdir(parents=True)
            (tmp / "stub" / "ase" / "__init__.py").write_text(_ASE_STUB)
            (tmp / "stub" / "ase" / "db" / "__init__.py").write_text(_ASE_DB_STUB)
            head = "sys.path.insert(0, %r)\n" % str(tmp / "stub")
        code = (_SCIPY_BLOCK if text == "no_scipy" else "import sys\n") \
            + "sys.path.insert(0, %r)\n" % str(Path(repo or REPO_ROOT)) + head + _CHILD
        (tmp / "home").mkdir()
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.update({"HOME": str(tmp / "home"), "MACE_SITE_GROUP_CONFIG": "none",
                    "MACE_GUI_UPDATE_CHECK": "0", "MACE_QUEUE_STATE_DIR": str(tmp / "q")})
        run = subprocess.run([sys.executable, "-c", code, str(tmp / "m.db"), str(tmp / "s.db")],
                             cwd=str(tmp), env=env, capture_output=True, text=True, timeout=TIMEOUT,
                             stdin=subprocess.DEVNULL)
    result = [ln[len("@result "):] for ln in run.stdout.splitlines() if ln.startswith("@result ")]
    if run.returncode != 0 or len(result) != 1:
        raise OSError(f"the child failed ({run.returncode}): {run.stderr[-500:]}")
    import_ok, has_ase = json.loads(result[0])
    warned_at, phase = None, None
    for line in run.stderr.splitlines():
        if line == "@mark import":
            phase = "import"
        elif line == "@mark use":
            phase = "first use"
        elif line == WARNING and warned_at is None:
            warned_at = phase
    return {"import_ok": import_ok, "has_ase_at_import": has_ase, "warned_at": warned_at}


def monitor_command(text):
    from mace.workflow.monitor_workflow import command_for
    return command_for(shlex.split(text))
