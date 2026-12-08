"""Adapter for the PS-C listed pins (PS-C-deprecation, PS-C-missing-target): copy_dependencies run on a target
folder, as a script or as a function.

run(text, how, target) copies into the folder <tmp>/<text> and returns what a user sees (temporary folders read
"<tmp>"):
  how "script"     `python mace/utils/copy_dependencies.py <tmp>/<text>` with PYTHONPATH and MACE_HOME unset, from
                   an empty folder: {"exit", "stderr", "success_line", "summary"}
  how "function"   copy_dependencies("<tmp>/<text>") in this process: {"returned" or "raised", "stderr",
                   "success_line", "summary"}
target:
  "empty"          the folder exists and is empty
  "absent"         the folder does not exist
  "broken-file"    the folder exists, and the copy of copy_dependencies.py is a link into a folder that does not
                   exist, so that one copy fails (also as root, which a read-only folder would not stop)
"stderr" is the list of non-blank stderr lines, "success_line" whether the "All dependencies successfully copied"
line printed, "summary" the stdout lines after "Summary:".
"""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "mace" / "utils" / "copy_dependencies.py"
TARGETS = ("empty", "absent", "broken-file")


def _prepare(tmp, text, target):
    folder = tmp / text
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}")
    if target != "absent":
        folder.mkdir()
    if target == "broken-file":
        (folder / "copy_dependencies.py").symlink_to(tmp / "absent" / "copy_dependencies.py")
    return folder


def _seen(out, err, tmp):
    out, err = out.replace(str(tmp), "<tmp>"), err.replace(str(tmp), "<tmp>")
    lines = out.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip() == "Summary:"), None)
    return {"stderr": [ln for ln in err.splitlines() if ln.strip()],
            "success_line": "All dependencies successfully copied" in out,
            "summary": [] if start is None else [ln for ln in lines[start + 1:] if ln.strip()]}


def run(text, how, target):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp).resolve()
        folder = _prepare(tmp, text, target)
        if how == "script":
            cwd = tmp / "cwd"
            cwd.mkdir()
            env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM")}
            env["PYTHONIOENCODING"] = "utf-8"
            r = subprocess.run([sys.executable, str(SCRIPT), str(folder)], cwd=str(cwd), env=env,
                               capture_output=True, text=True, encoding="utf-8", timeout=180)
            return {"exit": r.returncode, **_seen(r.stdout, r.stderr, tmp)}
        if how == "function":
            from mace.utils.copy_dependencies import copy_dependencies
            out, err = io.StringIO(), io.StringIO()
            result = {}
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    result["returned"] = list(copy_dependencies(str(folder)))
                except OSError as exc:
                    result["raised"] = f"{type(exc).__name__}: {exc}".replace(str(tmp), "<tmp>")
            return {**result, **_seen(out.getvalue(), err.getvalue(), tmp)}
        raise ValueError(f"unknown how {how!r}")
