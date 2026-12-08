"""UXR2-f: what the Workflows view's server side sends (``mace.gui.workflow.status_view``, the route
``/api/workflow/status``), and the view's source rules. No browser: the view itself is
``tests/gui/test_uxr2_f_view_e2e.py``.

- U-056: a canceled workflow's help says what Resume does ("Resume starts it again."), not "stopped for good".
- U-059: ``database_kind`` says which database the view shows: the workflow's own, the copy archived or exported
  with it, or the folder's shared file of a 1.1.4 or 1.1.5 plan.
- U-057 (c): a failed step carries its cause in words (``error_text``, ``mace.recovery.failure_text.sentence``)
  beside its class; a failed step not classified yet says so.
- U-440: a TRANSPORT frame waiting for the DOSS MACE added for it is labeled "Waiting for the added DOSS".
- U-439: the view draws no static inline style; colors only through the theme's tokens.
"""
import re
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import test_status_codes as T  # noqa: E402

STATIC = HERE.parent.parent / "mace" / "gui" / "static"


def _view(root, folder="wf", wid=T.WID):
    from mace.gui import workflow as G
    return G.status_view(root, folder, wid, None, eta=False)


def _set(db, calc_id, **cols):
    with sqlite3.connect(str(db)) as conn:
        conn.execute(f"UPDATE calculations SET {', '.join(f'{k} = ?' for k in cols)} WHERE calc_id = ?",
                     (*cols.values(), calc_id))


def test_a_canceled_workflow_says_resume_starts_it_again():
    from mace.gui import workflow as G
    assert G.OVERALL["canceled"] == ("Canceled", "Resume starts it again.")


def test_the_view_says_which_database_it_shows(tmp_path):
    root = tmp_path / "proj"
    folder = root / "wf"
    folder.mkdir(parents=True)
    T.plan(folder, ["OPT", "SP"], version=None)
    T.database(folder, [T.row("o", "OPT")])
    st = _view(root)
    assert (st["database_kind"], st["database_rel"]) == ("own", f"wf/.mace_context_{T.WID}/materials.db")
    # archived with the workflow: read-only
    own = folder / f".mace_context_{T.WID}" / "materials.db"
    arc = folder / "archived_workflows" / f"{T.WID}_20261114" / "materials.db"
    arc.parent.mkdir(parents=True)
    own.rename(arc)
    st = _view(root)
    assert (st["database_kind"], st["archived"]) == ("archived", True)
    # a 1.1.4 or 1.1.5 plan on the folder's shared materials.db
    arc.rename(folder / "materials.db")
    st = _view(root)
    assert (st["database_kind"], st["database_rel"]) == ("shared", "wf/materials.db")


def test_a_failed_step_carries_its_cause_in_words(tmp_path):
    from mace.recovery import failure_text
    root = tmp_path / "proj"
    folder = root / "wf"
    folder.mkdir(parents=True)
    T.plan(folder, ["OPT", "SP"], version=None)
    db = T.database(folder, [T.row("o", "OPT", status="failed")])
    n = _view(root)["materials"][0]["nodes"][0]
    assert (n["state"], n["error_type"], n["error_text"]) == ("failed", None, failure_text.NOT_CLASSIFIED)
    _set(db, "o", error_type="memory_error")
    n = _view(root)["materials"][0]["nodes"][0]
    assert (n["error_type"], n["error_text"]) == ("memory_error", "out of memory")
    # a step that did not fail has no cause
    assert "error_text" not in _view(root)["materials"][0]["nodes"][1]


def test_a_branch_transport_frame_waiting_for_its_doss_is_labeled_so(tmp_path):
    from mace.gui import workflow as G
    root = tmp_path / "proj"
    folder = root / "wf"
    folder.mkdir(parents=True)
    T.plan(folder, ["MD", "SP", "TRANSPORT"], {
        "MD": {"code": "lammps", "calculation_type": "MD"},
        "SP": {"calculation_type": "SP", "frame_branches": True, "handoff": {"frame": "sample:3"}},
        "TRANSPORT": {"calculation_type": "TRANSPORT", "frame_branches": True}})
    rws = [T.row("md", "MD", code="lammps", workflow_calc_type="MD", workflow_step=1, **T.md_settings())]
    rws += [T.edge("md", "SP", 2, frame=i, sampled="sample:3", branch=i, code="crystal") for i in T.FRAMES]
    rws += [T.row(f"doss_f{i}", "DOSS", status="submitted", inserted_for="TRANSPORT", frame_branch=i,
                  parent_calc_id=f"sp_md_f{i}") for i in T.FRAMES[:1]]
    T.database(folder, rws)
    st = _view(root)
    nodes = st["materials"][0]["nodes"]
    assert [n["step"] for n in nodes] == ["MD_1", "SP_2", "TRANSPORT_3", "DOSS (added for TRANSPORT)"]
    f40 = nodes[2]["frames"][0]
    assert (f40["state"], f40["label"], f40["reason"]) == ("waiting", G.WAITING_FOR_DOSS,
                                                         "waiting for the added DOSS (doss_f40)")
    assert [(f["step"], f["label"]) for f in nodes[3]["frames"]] == [("DOSS (added for TRANSPORT)#f40", "Queued")]


# --- the view's source ------------------------------------------------------------------------------------------------

def test_the_view_draws_no_static_inline_style():
    """U-439: a sampled step's cell, its frames and the hand-off list are styled by css/workflow.css; the progress
    bar's computed width is the one inline style left."""
    js = (STATIC / "js" / "docs" / "workflow.js").read_text(encoding="utf-8")
    assert re.findall(r'style="([^"]*)"', js) == ["width:${pct}%"]
    css = (STATIC / "css" / "workflow.css").read_text(encoding="utf-8")
    for rule in (".wfv-cell-frames", ".wfv-frames", ".wfv-handoff"):
        assert re.search(re.escape(rule) + r"[ ,{]", css), rule


COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(|(?<![-\w])(?:red|green|blue|white|black|gr[ae]y|orange|"
                   r"yellow|purple|pink|brown)(?![-\w])")


def test_no_color_literal_in_the_view():
    """Colors only through css/tokens.css, in the two files this package draws the view with (no exception: the
    view has no color data of its own)."""
    for p in ("js/docs/workflow.js", "css/workflow.css"):
        text = (STATIC / p).read_text(encoding="utf-8")
        assert not COLOR.search(text), (p, COLOR.search(text))
