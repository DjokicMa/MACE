"""FIX2-P456c row 5, RF456-R2-8: docs sentences that say what the code does.

``docs/gui.md`` called GUI Setup's **Starting spins** "``--atomspin``, cif2d12 only", while a follow-up (opt2d12)
shows the rows too since F456-128 (``mace.gui.setup.CHARGE_ROW_MODES``); ``docs/cli.md`` said "``--exclude-nodes``
writes ``#SBATCH --exclude=`` as given", while since N5 (question 24 "b", round 209 item 13) MSU names are
compacted, a name MACE does not recognize is passed on with a warning and a name with a space, a quote, ``;`` or a
control character is refused. (The release the QE and LAMMPS docs quote: ``tests/test_not_yet_release.py``.)
"""
import re

from conftest import REPO_ROOT


def _paragraph(text, needle):
    """The blank-line-separated paragraph of ``text`` that holds ``needle``."""
    (para,) = [p for p in re.split(r"\n\s*\n", text) if needle in p]
    return " ".join(para.split())


def test_starting_spins_names_every_mode_that_shows_it():
    from mace.gui.setup import CHARGE_ROW_MODES
    para = _paragraph((REPO_ROOT / "docs" / "gui.md").read_text(), "**Starting spins**")
    m = re.search(r"\*\*Starting spins\*\* \(([^)]*)\)", para)
    assert m, para
    for mode in CHARGE_ROW_MODES["atomspin"]:
        assert mode in m.group(1), (mode, m.group(1))


def test_exclude_nodes_sentence_says_what_mace_submit_does():
    para = _paragraph((REPO_ROOT / "docs" / "cli.md").read_text(), "`--exclude-nodes` writes")
    assert "as given" not in para.split("`--exclude-nodes` writes", 1)[1].split(".")[0], para
    for words in ("compacted", "passed on", "warning", "refused", "a space, a quote, `;` or a control character"):
        assert words in para, (words, para)
