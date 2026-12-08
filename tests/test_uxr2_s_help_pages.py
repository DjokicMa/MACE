"""U-237, U-238, U-242, U-149: the words of mace_cli's own help pages (UXR2-s rows 7, 8, 9, 16).

- Help speaks to the user: no note on a flag the page does not list, no "do NOT pass", no "(Global flag; ...)",
  no "There is no ...", no "(single-sourced ...)", no script or module path.
- ``mace analyze --help``: "--extract-properties DIR" without "(required)"; ``symmetry FILE`` in the usage
  lines and in the structure analysis list; the option columns of analyze, submit and plotting line up; the
  preopt page has no broken line.
- ``mace plotting --help`` names no "figures of MACE 1.1.5" (S-31): ``--no-band-dos`` is how the bands alone
  are drawn.

Every page is read from ``mace_cli`` as a subprocess.
"""
import re
import subprocess
import sys

import pytest

from helpers import MACE_CLI, mace_env


def _help(tmp_path, *argv):
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *argv], cwd=str(tmp_path),
                       env=mace_env(tmp_path, MACE_SITE_CONFIG="none", USER="tester", COLUMNS="80"),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr
    return p.stdout


def _flat(text):
    return " ".join(text.split())


def test_monitor_help_says_the_dashboard_is_the_default(tmp_path):
    page = _help(tmp_path, "monitor", "--help")
    assert "The dashboard is the default; --status prints once and exits." in _flat(page), page
    assert "--material-id" not in page and "do not pass" not in page.lower() and "DEFAULT" not in page
    action = _help(tmp_path, "monitor", "--action", "dashboard", "--help")
    assert "do not pass" not in action.lower() and "--dashboard" not in action, action


def test_monitor_report_help_says_what_it_prints(tmp_path):
    page = _help(tmp_path, "monitor", "--action", "report", "--help")
    assert ("Print a system report (the dashboard's rows and the recommendations with their causes); "
            "--output FILE also writes it as JSON.") in _flat(page), page


def test_engine_help_speaks_to_the_user(tmp_path):
    page = _help(tmp_path, "engine", "--help")
    assert "There is no" not in page and "--dry-run" not in page and "Global flag" not in page, page
    first = [ln for ln in page[page.index("Examples:"):].splitlines()[1:] if ln.strip()][0]
    assert first.split("#")[0].strip() == "mace engine" and "summary" in first, first
    process = _help(tmp_path, "engine", "--action", "process", "--help")
    assert "Global flag" not in process and "--material-id" not in process, process


def test_version_status_submit_and_manager_pages(tmp_path):
    assert "single-sourced" not in _help(tmp_path, "version", "--help")
    assert "mace status is the same as mace monitor --status." in _flat(_help(tmp_path, "status", "--help"))
    submit = _flat(_help(tmp_path, "submit", "--help"))
    assert "the job script template of the input's code and scheduler" in submit, submit
    assert "submitcrystal23.sh for D12 files" not in submit
    manager = _help(tmp_path, "manager", "--help")
    assert "queue/manager.py" not in manager and "requires SLURM" not in manager, manager


def test_analyze_help_names_extract_properties_and_symmetry(tmp_path):
    page = _help(tmp_path, "analyze", "--help")
    assert re.search(r"^  --extract-properties DIR +Extract the outputs of DIR into materials\.db$", page, re.M), page
    assert "(required)" not in page
    usage = page[:page.index("\n\n")]
    assert "mace analyze symmetry FILE" in usage, usage
    listed = page[page.index("Structure analysis"):]
    assert re.search(r"^  mace analyze symmetry FILE +\S", listed, re.M), listed


def _option_columns(page, section):
    """The columns where the help text of each option of ``section`` starts (one per one-line option row)."""
    start = page.index(section)
    end = page.find("\n\n", start)
    cols = set()
    for line in page[start:end].splitlines()[1:]:
        m = re.match(r"^  (-\S+(?:, -\S+)?(?: [A-Z][A-Z_|]*)?) {2,}(\S)", line)
        if m:
            cols.add(m.start(2))
    return cols


@pytest.mark.parametrize("command, section", [
    ("analyze", "Options:"), ("submit", "Options:"), ("plotting", "Modes:"), ("plotting", "Common Options:"),
])
def test_option_columns_line_up(tmp_path, command, section):
    cols = _option_columns(_help(tmp_path, command, "--help"), section)
    assert len(cols) == 1, (command, section, sorted(cols))


def test_the_preopt_page_has_no_broken_line(tmp_path):
    page = _help(tmp_path, "preopt", "--help")
    assert "--relax-cell moves only the periodic directions" in page, page


def test_plotting_help_names_no_figures_of_an_old_release(tmp_path):
    page = _help(tmp_path, "plotting", "--help")
    assert "figures of MACE 1.1.5" not in page, page
    assert re.search(r"^  --backend NAME +plotly \(default: the GUI's figure, when plotly and\s+kaleido\s+"
                     r"can export\) or matplotlib$", page, re.M), page
    assert re.search(r"^  mace plotting --band --no-band-dos +# the bands alone, as MACE 1\.1\.5 drew them$",
                     page, re.M), page
