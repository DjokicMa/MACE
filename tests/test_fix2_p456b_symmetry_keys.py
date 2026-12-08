"""RF456-R2-5: the help group of ``mace next`` and the docs row of ``--options-file`` count the converter's symmetry
keys that a CRYSTAL deck from another code's run takes (``mace.codes.crystal.handoff_in.SYMMETRY_KEYS``, the one
list both routes read), and the docs rows above that row are those keys' flags."""
import os
import re
import subprocess
import sys

from helpers import REPO_ROOT

WORDS = {"three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}


def _keys():
    from mace.codes.crystal.handoff_in import SYMMETRY_KEYS
    return SYMMETRY_KEYS


def test_the_help_group_counts_the_symmetry_keys():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env["COLUMNS"] = "400"
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "next", "--help"],
                       cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    text = " ".join(r.stdout.split())
    m = re.search(r"mace convert's options with these (\w+) keys among them", text)
    assert m, text
    assert WORDS.get(m.group(1)) == len(_keys()), (m.group(1), _keys())
    from mace.codes.next import SYMMETRY_FLAGS
    assert [key for _, key, _, _ in SYMMETRY_FLAGS] == list(_keys())
    for flag, _, _, _ in SYMMETRY_FLAGS:
        assert flag in text, flag


def test_the_docs_row_counts_the_rows_above_it():
    lines = (REPO_ROOT / "docs" / "cli.md").read_text(encoding="utf-8").splitlines()
    row = [i for i, line in enumerate(lines) if line.startswith("| `--options-file FILE` | With `--code crystal`")]
    assert len(row) == 1
    m = re.search(r"\(the (\w+) settings above among them\)", lines[row[0]])
    assert m, lines[row[0]]
    assert WORDS.get(m.group(1)) == len(_keys()), (m.group(1), _keys())
    above = []
    for line in reversed(lines[:row[0]]):
        flag = re.match(r"\| `--([a-z-]+)[ `]", line)
        if not flag or flag.group(1).replace("-", "_") not in _keys():
            break
        above.append(flag.group(1).replace("-", "_"))
    assert sorted(above) == sorted(_keys())
