"""UXR2-FIXW2 row 1: Setup's answer driver records a question's prompt whole.

The CRYSTAL converters' save question names the options file twice ("Save these options to <path>? Later --batch
runs with --options-file <path> use them. [Y/n] ") and is handed to input() as one string. The driver kept only its
last 300 characters, so where the recorded prompt began depended on the length of the folder it ran in: golden
item 09 recorded "Save these options to ..." under run.py and "ns to ..." under pytest's longer basetemp. The same
question in two folders of different length is recorded whole in both.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

DRIVER = REPO_ROOT / "mace" / "gui" / "answer_driver.py"

# a stand-in for mace_cli: asks the converters' save question about a file in its own folder
CLI = '''import os
target = os.path.join(os.getcwd(), "answers.json")
reply = input(f"Save these options to {target}? Later --batch runs with --options-file {target} use them. [Y/n] ")
print("answered", repr(reply))
'''


def _record(folder):
    folder.mkdir(parents=True)
    (folder / "cli.py").write_text(CLI)
    (folder / "rules.json").write_text(json.dumps({"rules": [{"match": r"Save these options to .+\? Later --batch runs .+ use them\.", "answer": "n"}]}))
    r = subprocess.run([sys.executable, str(DRIVER), "rules.json", "transcript.json", "cli.py"], cwd=folder,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, (r.stdout, r.stderr)
    return json.loads((folder / "transcript.json").read_text())["questions"]


@pytest.mark.parametrize("depth", [1, 12])
def test_the_save_question_is_recorded_whole_whatever_the_folders_length(tmp_path, depth):
    folder = tmp_path.joinpath(*(["a_folder_with_a_long_name"] * depth))
    target = str(folder / "answers.json")
    whole = f"Save these options to {target}? Later --batch runs with --options-file {target} use them. [Y/n] "
    questions = _record(folder)
    assert len(questions) == 1, questions
    assert questions[0]["prompt"] == whole, (len(whole), questions[0]["prompt"])
    assert questions[0]["answer"] == "n"
    if depth == 12:
        assert len(whole) > 300          # longer than the 300 characters the driver kept before
