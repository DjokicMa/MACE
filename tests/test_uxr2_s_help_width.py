"""U-245, U-246: mace_cli's own help pages fit in 79 columns (UXR2-s row 15).

Every page of ``COMMAND_HELP`` (the database page since package t1) is wrapped at 79 columns: no line of
``mace <command> --help`` printed from it is longer, and neither is a line of the texts ``show_command_help``
puts into the submit page (the MSU HPCC options and note, the --array lines of SLURM or of the local queue),
each of which still matches the page it is replaced in. The printed pages are read from ``mace_cli`` as a
subprocess.
"""
import importlib.machinery
import importlib.util
import os
import subprocess
import sys

from helpers import MACE_CLI, mace_env

WIDTH = 79
# every page is wrapped now (the database pages by UXR2-t1, row 10)
EXCEPTED = set()
REPLACED = ("_MSU_SUBMIT_HELP", "_MSU_SUBMIT_NOTE", "_SLURM_ARRAY_CANCEL")


def _module():
    loader = importlib.machinery.SourceFileLoader("mace_cli_width_mod", str(MACE_CLI))
    spec = importlib.util.spec_from_loader("mace_cli_width_mod", loader)
    mod = importlib.util.module_from_spec(spec)
    # mace_cli pins MACE_HOME when it is imported: for its own children, not for this test process
    home = os.environ.get("MACE_HOME")
    try:
        loader.exec_module(mod)
    finally:
        if home is None:
            os.environ.pop("MACE_HOME", None)
        else:
            os.environ["MACE_HOME"] = home
    return mod


def _long(text):
    return [f"[{len(line)}] {line}" for line in text.split("\n") if len(line) > WIDTH]


def test_every_printed_page_fits_79_columns(tmp_path):
    pages = sorted(set(_module().COMMAND_HELP) - EXCEPTED)
    assert "submit" in pages and "plotting" in pages and len(pages) > 20, pages
    env = mace_env(tmp_path, MACE_SITE_CONFIG="none", USER="tester", COLUMNS="80")
    over = {}
    # the action pages of recover and workflow (UXR2-t1, by grant)
    actions = [["recover", "--action", a, "--help"] for a in ("recover", "stats", "config")] + [
        ["workflow", "--action", "status", "--help"]]
    for argv in [[name, "--help"] for name in pages] + [["help", "submit"], ["help", "plotting"]] + actions:
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *argv], cwd=str(tmp_path), env=env,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, (argv, p.stderr[-1500:])
        if _long(p.stdout + p.stderr):
            over[" ".join(argv)] = _long(p.stdout + p.stderr)
    assert not over, "\n".join(f"mace {k}:\n  " + "\n  ".join(v) for k, v in over.items())


def test_every_page_and_replacement_text_fits_79_columns():
    mod = _module()
    over = {name: _long(text) for name, text in mod.COMMAND_HELP.items() if name not in EXCEPTED and _long(text)}
    over.update({name: _long(getattr(mod, name)) for name in REPLACED + ("_LOCAL_ARRAY_CANCEL",)
                 if _long(getattr(mod, name))})
    assert not over, over


def test_the_submit_page_replacements_still_match():
    mod = _module()
    page = mod.COMMAND_HELP["submit"]
    for name in REPLACED:
        assert getattr(mod, name) in page, name
    local = page.replace(mod._SLURM_ARRAY_CANCEL, mod._LOCAL_ARRAY_CANCEL)
    assert mod._LOCAL_ARRAY_CANCEL in local and not _long(local)
    other = page.replace(mod._MSU_SUBMIT_HELP, "").replace(mod._MSU_SUBMIT_NOTE, "")
    assert "--exclude-amd20" not in other and not _long(other)
