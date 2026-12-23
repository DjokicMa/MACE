"""No help sentence of the Quantum ESPRESSO options is a sentence of INPUT_PW, which is GPL-2 text; MACE is MIT.

``tests/data/qe_input_pw_runs.bin`` holds, for every run of six words in ``INPUT_PW.def@qe-7.4.1``, the first 8 bytes
of its sha256 (``tests/tools/qe_keys.py --runs``): the text itself is not in the repository. A run that is only key
names and numbers is not in the file.
"""
import os
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from mace.codes.qe import keys, schema, write
from mace.codes.qe.key_help import KEY_HELP

sys.path.insert(0, str(REPO_ROOT / "tests" / "tools"))
import qe_keys as tool  # noqa: E402

RUNS = REPO_ROOT / "tests" / "data" / "qe_input_pw_runs.bin"
SOURCE = os.environ.get("MACE_QE_INPUT_PW_DEF")


@pytest.fixture(scope="module")
def source_runs():
    data = RUNS.read_bytes()
    runs = {data[i:i + 8] for i in range(0, len(data), 8)}
    assert len(data) % 8 == 0 and len(runs) == len(data) // 8 > 15000      # the .def has 20097 words (wc -w)
    return runs


def test_no_sentence_shares_six_words_in_a_row_with_input_pw(source_runs):
    texts = {"ROWS " + r[0]: r[5] for r in keys.ROWS}
    texts.update({"default " + r[0]: r[3] or "" for r in keys.ROWS})
    texts.update({"help " + s.key: s.help or "" for s in schema.SPECS + schema.KEY_SPECS})
    texts["LOCK_STARTING"] = write.LOCK_STARTING
    assert len(texts) > 2 * 119 + 51
    assert [name for name, text in texts.items() if tool.run_hashes(text) & source_runs] == []


def test_the_check_finds_a_copied_run(source_runs):
    # the title of the paper INPUT_PW cites for the scheme (a citation, docs/citations.md:69 has it too)
    title = "Periodic boundary conditions in ab initio calculations"
    assert tool.run_hashes(title) & source_runs
    assert not tool.run_hashes(title.replace("boundary", "edge")) & source_runs


def test_every_settable_key_has_a_short_sentence_and_a_refused_one_none():
    assert {r[0]: r[5] for r in keys.ROWS if r[7] == "O"} == KEY_HELP
    assert {r[5] for r in keys.ROWS if r[7] == "L"} == {""}
    for key, text in KEY_HELP.items():
        assert 4 < len(text.split()) <= 20 and not text.endswith((".", "...")), key


def test_the_generator_stops_at_a_missing_or_unknown_key():
    known = list(KEY_HELP)
    assert tool.sentences(known) is KEY_HELP
    with pytest.raises(SystemExit, match="no sentence for new_key"):
        tool.sentences(known + ["new_key"])
    with pytest.raises(SystemExit, match="title is not an O row"):
        tool.sentences(known[1:])


@pytest.mark.skipif(not SOURCE, reason="MACE_QE_INPUT_PW_DEF names no INPUT_PW.def (qe-7.4.1)")
def test_the_runs_are_those_of_the_source():
    text = Path(SOURCE).read_text(encoding="utf-8")
    assert b"".join(sorted(tool.source_hashes(text, *tool.parse(text)))) == RUNS.read_bytes()
