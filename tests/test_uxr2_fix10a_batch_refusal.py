"""Batch Setup's refusal of a choice the file's form grays, through the real `mace gui` (no browser): a choice
grayed with no reason of its own ("Post-HF": "not available yet") says so once ("Method type: Post-HF is not
available yet."), a choice grayed for a reason keeps "is not available here: <reason>"."""
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "gui"))
import submit_util as SU  # noqa: E402

pytest.importorskip("ase")          # mace convert reads the CIFs with ase


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp("batch-refusal"))
    d = s.root / "cifs"
    d.mkdir()
    for n in ("MgO", "NaCl"):
        shutil.copy2(SU.H.EXAMPLES / "structures" / f"{n}.cif", d)
    yield s
    s.stop()


def _refusal(s, template):
    st, r = s.task_result(s.req("api/batch/plan", {"folder": "cifs", "files": ["cifs/MgO.cif", "cifs/NaCl.cif"],
                                                     "calc": "OPT", "template_answers": template, "overrides": {},
                                                     "wait": 1}), timeout=900)
    text = json.dumps(r)
    assert st != 200, text[:600]
    return text


def test_a_choice_grayed_for_later_says_not_available_yet_once(srv):
    text = _refusal(srv, {"method": "Post-HF"})
    assert "Method type: Post-HF is not available yet." in text, text[:800]
    assert "is not available here: not available yet" not in text, text[:800]


def test_a_choice_grayed_for_a_reason_keeps_the_reason(srv):
    text = _refusal(srv, {"dispersion_form": "D2"})
    assert "D3 form: D2 is not available here: CRYSTAL23 does not run D2 with HSE06" in text, text[:800]
