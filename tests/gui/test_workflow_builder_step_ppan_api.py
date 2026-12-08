"""A later workflow step's PPAN row follows the step it is built from and can be set per step (1.1.7, REV-W14 1).

Marcus, round 20: "PPAN a" (the "Enable PPAN?" answer is honored, default yes). Calculation Setup's PPAN row
was locked on a later step, and every later deck wrote PPAN even after the first step's row said No. Now a
later SCF step's row shows its structure parent step's PPAN (Yes unless that step said No), and changes it
for that step and the steps built from it: the spec gets scf_modifications {"PPAN": ...}, and the engine's
deck (the projection) and the step form's own deck follow it.
"""
import json

import pytest

import submit_util as SU
from test_workflow_builder_api import CIF, _cifs, _draft, _preview, _task

pytestmark = pytest.mark.skipif(not CIF.exists(), reason="test/ data corpus not present")


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp("wfppan"), MACE_SITE_CONFIG="none")
    yield s
    s.stop()


def _ppan(deck):
    return "PPAN" in [line.strip() for line in deck.splitlines()]


def test_a_later_steps_ppan_row_is_editable_and_yes_by_default(srv):
    _cifs(srv, "p1")
    draft = _draft("p1", template=None, sequence=["OPT", "SP"], steps={})
    st, r = _task(srv, "workflow/step-form", {"draft": draft, "step": "SP_2"})
    assert st == 200, r
    assert "ppan" in r["editable"]
    row = {f["id"]: f for f in r["form"]}["ppan"]
    assert row["value"] == "Yes" and row["default"] == "Yes" and not row.get("answered") and not row["changed"]
    assert "inherited from the step it is built from" in row["hint"]
    assert _ppan(r["deck"])
    st, prev = _preview(srv, draft)
    assert st == 200 and prev["code"] == 0, (prev.get("refused"), (prev.get("cli_log") or "")[-1500:])
    sp = json.loads(prev["spec"]["text"]).get("steps", {}).get("SP_2") or {}
    assert "scf_modifications" not in (sp.get("overrides") or {})


def test_first_step_no_reaches_the_steps_built_from_it(srv):
    _cifs(srv, "p2")
    steps = {"OPT_1": {"answers": {"ppan": "No"}}}
    draft = _draft("p2", template=None, sequence=["OPT", "SP", "FREQ"], steps=steps)
    st, form = _task(srv, "workflow/step-form", {"draft": draft, "step": "SP_2"})
    assert st == 200, form
    assert "ppan" in form["editable"]
    row = {f["id"]: f for f in form["form"]}["ppan"]
    assert row["value"] == "No" and row["default"] == "No" and not row.get("answered") and not row["changed"]
    assert not _ppan(form["deck"])
    st, prev = _preview(srv, draft)
    assert st == 200 and prev["code"] == 0, (prev.get("refused"), (prev.get("cli_log") or "")[-1500:])
    spec = json.loads(prev["spec"]["text"])["steps"]
    assert spec["SP_2"]["overrides"] == {"scf_modifications": {"PPAN": False}}
    assert spec["FREQ_3"]["overrides"] == {"scf_modifications": {"PPAN": False}}
    assert not _ppan(prev["first_step"][0]["deck_text"])
    proj = {p["step"]: p["deck_text"] for p in prev["projected"]}
    assert not _ppan(proj["SP_2"]) and not _ppan(proj["FREQ_3"])


def test_a_later_step_turns_it_back_on(srv):
    _cifs(srv, "p3")
    steps = {"OPT_1": {"answers": {"ppan": "No"}}, "SP_2": {"answers": {"ppan": "Yes"}}}
    draft = _draft("p3", template=None, sequence=["OPT", "SP", "FREQ"], steps=steps)
    st, form = _task(srv, "workflow/step-form", {"draft": draft, "step": "SP_2", "answers": steps["SP_2"]["answers"]})
    assert st == 200, form
    row = {f["id"]: f for f in form["form"]}["ppan"]
    assert row["value"] == "Yes" and row["default"] == "No" and row["answered"] and row["changed"]
    assert _ppan(form["deck"])
    st, prev = _preview(srv, draft)
    assert st == 200 and prev["code"] == 0, (prev.get("refused"), (prev.get("cli_log") or "")[-1500:])
    spec = json.loads(prev["spec"]["text"])["steps"]
    assert spec["SP_2"]["overrides"] == {"scf_modifications": {"PPAN": True}}
    # FREQ is built from OPT (CALC_TYPES depends_on), whose deck has no PPAN
    assert spec["FREQ_3"]["overrides"] == {"scf_modifications": {"PPAN": False}}
    proj = {p["step"]: p["deck_text"] for p in prev["projected"]}
    assert _ppan(proj["SP_2"]) and not _ppan(proj["FREQ_3"])
