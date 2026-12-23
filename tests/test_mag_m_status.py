"""``mace workflow --status`` of a workflow with several magnetic orderings (MAG-SPEC §12.3 "Reusing
``frame_branch``"): a material the plan runs with several orderings is branched from its first step, one sub-node per
ordering (``SP_1#AFM-2``, with ``"ordering": "AFM-2"`` beside ``"frame"``), and the text says "orderings", never
"frames"; the plan's structures are listed before any row exists. ``mace_cli workflow --status`` as a subprocess, text
and ``--json``, on the databases of ``tests/test_mag_m_branches.py``'s CRYSTAL workflows. A workflow of sampled frames
reads as before: ``tests/test_status_codes.py`` and one comparison with what the base wrote for the database of
``tests/test_engine_branch_crystal.py`` (``tests/data/mag_golden/workflow/sampled_status.json``).
"""
import json
import re
from datetime import datetime

import pytest

from conftest import REPO_ROOT
from mag_callback import CRYSTAL_NIO, Workflow
from test_engine_branch_crystal import _crystal_sp_done, _to_crystal_sp2  # noqa: F401
from test_engine_codes import WID, env, rows  # noqa: F401
from test_mag_m_branches import IDS, crystal, finish_crystal_sps

pytest.importorskip("ase", reason="the CIF conversion reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")

SAMPLED = REPO_ROOT / "tests" / "data" / "mag_golden" / "workflow" / "sampled_status.json"


def _status(w):
    text = w.status().stdout
    doc = json.loads(w.mace("workflow", "--status", w.wid, "--json").stdout)
    return text, doc


def _material(doc, mid):
    return next(m for m in doc["materials"] if m["material_id"] == mid)


def test_the_orderings_are_the_sub_nodes_and_the_text_says_orderings(tmp_path):
    w = crystal(tmp_path)
    finish_crystal_sps(w)
    text, doc = _status(w)
    sp, sp2 = _material(doc, "NiO")["nodes"]
    assert sp["state"] == "completed" and sp["group"]["done"] == sp["group"]["total"] == 3
    assert [f["step"] for f in sp["frames"]] == [f"SP_1#{o}" for o in IDS]
    assert [f["ordering"] for f in sp["frames"]] == IDS and [f["frame"] for f in sp["frames"]] == [1, 2, 3]
    assert [f["step"] for f in sp2["frames"]] == [f"SP2_2#{o}" for o in IDS]
    assert [f["parent"] for f in sp2["frames"]] == [f"SP_1#{o}" for o in IDS]
    cells = re.findall(r"^  NiO\s+(.*)$", text, re.M)
    assert cells and cells[0].startswith("completed 3/3 orderings"), text
    assert "orderings" in text and "frames" not in text and " frame " not in text and "#f" not in text, text


def test_a_spec_of_studies_alone_lists_its_structure_before_any_row(tmp_path):
    w = Workflow(tmp_path)
    w.file("made/NiO/magnetic_orderings.json", (CRYSTAL_NIO / "NiO" / "magnetic_orderings.json").read_text())
    for o in IDS:
        w.file(f"made/NiO/{o}/NiO.mcif", (CRYSTAL_NIO / "NiO" / o / "NiO.mcif").read_text())
    w.file("made/NiO.cif", (CRYSTAL_NIO / "NiO.cif").read_text())
    w.plan({"version": 2, "inputs": {"type": "cif", "magnetic": {"studies": ["made/NiO/magnetic_orderings.json"]}},
            "sequence": ["SP", "BAND"], "steps": {"SP_1": {"magnetic_choice": {"rule": "all"}}}})
    text, doc = _status(w)
    assert [m["material_id"] for m in doc["materials"]] == ["NiO"]
    assert [n["state"] for n in doc["materials"][0]["nodes"]] == ["planned", "planned"], doc
    assert re.search(r"^  NiO\s+planned", text, re.M), text


def _shape(nodes):
    """A material's nodes without what names its own run (calc ids, jobs, times) or a version 2 plan's own keys."""
    return [{k: n.get(k) for k in ("step", "calc_type", "state", "attempts", "parent")} for n in nodes]


def test_a_structure_beside_the_orderings_reads_as_it_does_alone(tmp_path):
    from test_mag_m_fanout import DIAMOND_CIF

    def both(w):
        w.file("NiO.cif", (CRYSTAL_NIO / "NiO.cif").read_text())
        w.file("diamond.cif", DIAMOND_CIF)
    w = crystal(tmp_path / "both", files=["NiO.cif", "diamond.cif"], prepare=both)
    alone = crystal(tmp_path / "alone", files=["diamond.cif"], prepare=lambda a: a.file("diamond.cif", DIAMOND_CIF),
                    magnetic=False)
    _, doc = _status(w)
    _, doc_alone = _status(alone)
    assert _shape(_material(doc, "diamond")["nodes"]) == _shape(_material(doc_alone, "diamond")["nodes"])
    assert not any(n.get("frames") for n in _material(doc, "diamond")["nodes"])


# --- a workflow of sampled frames reads as at the base ---------------------------------------------------------------

def sampled_status(root):
    """The status (text and document) of ``tests/test_engine_branch_crystal.py``'s branches up to their CRYSTAL SP2
    rows, one of them completed, read at a fixed time with no queue; the calc ids, the folder and the times named."""
    from mace.workflow import status
    st = status.workflow_status(root, WID, squeue=[], use_squeue=False, now=datetime(2026, 12, 4, 12, 0, 0))
    assert st.pop("trust", None) in (None, {"trusted": True})  # (added after the base's status was recorded)
    text = status.format_status(st)
    doc = json.dumps(st, sort_keys=True, indent=1, default=str)
    for k, r in enumerate(sorted(rows(root), key=lambda r: (str(r["created_at"]), r["calc_id"]))):
        text, doc = text.replace(r["calc_id"], f"CALC{k}"), doc.replace(r["calc_id"], f"CALC{k}")
    for r in rows(root):
        for col in ("created_at", "submitted_at", "completed_at", "started_at"):
            if r.get(col):
                text, doc = text.replace(str(r[col]), "TIME"), doc.replace(str(r[col]), "TIME")
    text, doc = text.replace(str(root), "ROOT"), doc.replace(str(root), "ROOT")
    return {"text": text, "doc": json.loads(doc)}


def test_a_sampled_frame_workflow_reads_as_at_the_base(env):
    root, fake, eng, md, sps, sp2 = _to_crystal_sp2(env)
    _crystal_sp_done(root, sp2[0])
    got = sampled_status(root)
    assert "#f" in json.dumps(got["doc"])                       # the sampled steps' sub-nodes are frames
    assert got == json.loads(SAMPLED.read_text())
