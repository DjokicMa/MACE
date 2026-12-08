"""U-410, U-411 and U-249's examples half: ``mace examples list``, its help, the suite's README and ``mace
examples hydrate --force`` on a copy (UXR2-ad rows 6, 7 and 10).

- The listing's header names the four parts ("CRYSTAL, Quantum ESPRESSO, LAMMPS, Builder recipes", from the
  manifest); a system is a column of a code's table only when that code has a cell for it, and a calculation type
  a row only when one has a cell; the legend is one short line per word, printed once; the recipes are two
  aligned columns (id, title); on a terminal the header, the legend and the titles are wrapped.
- ``mace examples --help``: "Example inputs and outputs: CRYSTAL, Quantum ESPRESSO, LAMMPS and Builder recipes".
- The README written by ``examples/gui/build_suite.py``: the same rule for its tables, the legend one line per
  word.
- ``mace examples hydrate --force`` on a copy made by ``mace examples copy`` (no .xz): one line, exit status 0.

Every command runs ``mace_cli`` as a subprocess.
"""
import importlib.util
import json
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env
from test_uxr2_ad_listings import _on_a_terminal

SUITE = REPO_ROOT / "examples" / "suite"
LEGEND = ["output  a real output is included",
          "failed  its run stopped early (the manifest note says why)",
          "deck    the input deck only; its output is added when it has been run",
          "n/a     not run for this system (the manifest says why)",
          "-       no example"]


def _mace(tmp_path, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(tmp_path),
                          env=mace_env(tmp_path, MACE_SITE_CONFIG="none", USER="tester"),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)


@pytest.fixture(scope="module")
def listing(tmp_path_factory):
    p = _mace(tmp_path_factory.mktemp("list"), "examples", "list")
    assert p.returncode == 0, p.stderr
    return p.stdout.split("\n")


def _block(lines, title):
    """The table under ``title``: its lines up to the next blank line."""
    i = lines.index(title) + 2
    j = lines.index("", i)
    return lines[i:j]


def test_the_header_names_the_four_parts(listing):
    assert listing[0] == "MACE example suite: CRYSTAL, Quantum ESPRESSO, LAMMPS, Builder recipes"


def test_a_system_with_no_cell_is_no_column_and_a_type_with_none_no_row(listing):
    crystal = _block(listing, "CRYSTAL")
    assert "NiO" not in crystal[1].split() and "diamond" in crystal[1].split()
    assert "KNbO3" in crystal[1].split()                       # one SPOLBP output: a column
    qe = _block(listing, "Quantum ESPRESSO (qe/)")
    kinds = [ln[:21].strip() for ln in qe[2:]]
    assert kinds == ["SP", "OPT atoms only"], qe


def test_the_legend_is_one_line_per_word_printed_once(listing):
    for line in ("output  a real output is included", "-       no example"):
        assert listing.count(line) == 1, line
    assert not [ln for ln in listing if " = " in ln]           # no legend of the old form
    assert [ln for ln in listing if ln in LEGEND] == [ln for ln in LEGEND if ln in listing]


def test_the_recipes_are_two_aligned_columns(listing):
    recs = listing[listing.index("Builder recipes (builder/)") + 2:]
    recs = [ln for ln in recs if ln.strip()]
    assert len(recs) == 23
    starts = {len(ln) - len(ln[2:].split(None, 1)[1]) for ln in recs}
    assert len(starts) == 1, recs                              # every title starts in one column


def test_on_a_terminal_the_text_lines_fit(tmp_path):
    shown = _on_a_terminal(tmp_path, 80, "examples", "list").split("\n")
    start = shown.index("Builder recipes (builder/)")
    words = [ln for ln in shown if ln.startswith(("output  ", "failed  ", "deck    ", "n/a     ", "-       "))]
    for ln in shown[:2] + words + shown[start:]:
        assert len(ln) <= 80, ln


def test_help_names_the_four_parts(tmp_path):
    p = _mace(tmp_path, "examples", "--help")
    assert p.returncode == 0, p.stderr
    assert "Example inputs and outputs: CRYSTAL, Quantum ESPRESSO, LAMMPS and Builder recipes" in \
        " ".join(p.stdout.split())


def _build_suite():
    sys.path.insert(0, str(REPO_ROOT / "examples" / "gui"))
    spec = importlib.util.spec_from_file_location("build_suite", REPO_ROOT / "examples" / "gui" / "build_suite.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_readme_tables_follow_the_same_rule():
    man = json.loads((SUITE / "MANIFEST.json").read_text(encoding="utf-8"))
    text = _build_suite().readme(man)
    assert "| Dense 3D crystal | NiO |" not in text.split("## Quantum ESPRESSO")[0]
    qe = text.split("## Quantum ESPRESSO")[1].split("##")[0]
    assert "| Archetype | System | SP | OPT (atoms only) |" in qe
    assert "- `output`: a real CRYSTAL23 output is included" in text
    assert "output = a real" not in text


def test_hydrate_force_on_a_copy_says_there_is_nothing_to_rewrite(tmp_path):
    c = _mace(tmp_path, "examples", "copy", str(tmp_path / "cp"))
    assert c.returncode == 0, c.stderr
    p = _mace(tmp_path, "examples", "hydrate", str(tmp_path / "cp"), "--force")
    assert p.stdout.strip() == ("mace examples: this copy holds no .xz files to unpack (it was made by mace "
                                "examples copy); nothing to rewrite."), p.stdout
    assert p.returncode == 0
