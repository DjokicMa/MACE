"""An unknown Builder kind (U-249, the Builder half): the registry's sentence names at most the three nearest kind
ids, never the whole catalog; ``mace build run`` adds where the list is and refuses with status 2; the GUI's route
and MCP get the short sentence.

Sources of the expected values: the nearest ids by ``difflib.get_close_matches`` (cutoff 0.6, at most 3) over the
registry's listed ids, computed here; the status of a refusal is 2 (``mace build`` refusals)."""
import difflib
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MACE_CLI = REPO / "mace_cli"


def _run(*args, cwd):
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR")}
    env.update(PYTHONDONTWRITEBYTECODE="1", COLUMNS="80")
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=300)


def _ids():
    from mace.builder import default_registry
    return [k.id for k in default_registry().kinds()]


def test_run_names_the_nearest_kinds_and_where_the_list_is(tmp_path):
    near = difflib.get_close_matches("nano.tubes", _ids(), n=3, cutoff=0.6)
    assert near, "a misspelled id has a near kind"
    p = _run("build", "run", "nano.tubes", cwd=tmp_path)
    assert p.returncode == 2, p
    assert p.stdout == ""
    assert p.stderr == (f"mace build run: unknown kind 'nano.tubes'. Nearest: {', '.join(near)}. "
                        "mace build list shows all.\n")
    assert len(p.stderr) < 200


def test_run_without_a_near_kind_says_where_the_list_is(tmp_path):
    assert not difflib.get_close_matches("zzzz", _ids(), n=3, cutoff=0.6)
    p = _run("build", "run", "zzzz", cwd=tmp_path)
    assert p.returncode == 2, p
    assert p.stderr == "mace build run: unknown kind 'zzzz'. mace build list shows all.\n"


def test_the_registry_sentence_is_short_for_the_gui_and_mcp():
    from mace.builder import default_registry
    from mace.builder.base import UnknownKind
    reg = default_registry()
    try:
        reg.get("zzzz")
    except UnknownKind as exc:
        assert str(exc) == "unknown kind 'zzzz'."
    else:
        raise AssertionError("no refusal")
    try:
        reg.get("nano.tubes")
    except UnknownKind as exc:
        text = str(exc)
    assert text.startswith("unknown kind 'nano.tubes'. Nearest: ") and text.endswith(".")
    assert "mace build list" not in text and "known:" not in text
