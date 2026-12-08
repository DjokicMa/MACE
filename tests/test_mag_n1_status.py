"""The workflow's status of a structure whose orderings are chosen among (MAG-SPEC §12.4, "The status reaches
completed"): ``mace_cli workflow --status ID --json`` as a subprocess on the gate's workflows
(``tests/test_mag_n1_gate.py``). A later step is one node waiting for the choice until it is made, then the chosen
ordering alone; a held structure's later step is one node held with the decision's reason; the screening runs the
choice left out keep their nodes and do not count in the workflow's state, which reads "running" while the choice
waits and "completed" when the chosen ordering's chain has completed."""
import json

import pytest

from test_mag_n1_gate import IDS, STUB_DECIDE, complete, end_qe, qe, second

pytest.importorskip("ase", reason="the CIF conversion reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")


def status(w):
    return json.loads(w.status("--json").stdout)


def nodes(st):
    (m,) = [m for m in st["materials"] if m["material_id"] == "NiO"]
    return {n["step"]: n for n in m["nodes"]}


def test_the_status_waits_then_shows_the_chosen_ordering_and_completes(tmp_path):
    w = qe(tmp_path, archive=False)
    end_qe(w, "FM")
    end_qe(w, "AFM-1")
    st = status(w)
    later = nodes(st)["OPT_2"]
    assert (later["state"], later["reason"], later["frames"]) == ("waiting",
                                                                  "waits for the choice among the orderings", [])
    assert st["state"] == "running"
    end_qe(w, "AFM-2")
    st = status(w)
    later = nodes(st)["OPT_2"]
    assert [f["ordering"] for f in later["frames"]] == ["AFM-2"] and later["group"]["total"] == 1
    assert [f["ordering"] for f in nodes(st)["SP_1"]["frames"]] == IDS       # the screening nodes stay
    assert st["state"] == "running"
    (opt,) = second(w, "OPT")
    from test_mag_m_branches import qe_opt
    _, pwo, xml = qe_opt("AFM-2")
    complete(w, opt["calc_id"], pwo, files=((".xml", xml),))
    st = status(w)
    assert st["state"] == "completed", json.dumps(nodes(st), default=str)[:3000]


def test_a_held_structure_is_one_node_with_the_reason(tmp_path):
    w = qe(tmp_path, archive=False)
    end_qe(w, "FM")
    end_qe(w, "AFM-1")
    change = {"state": "held", "chosen": [], "chosen_branches": [], "starts": {}, "reason": "a stub holds it"}
    end_qe(w, "AFM-2", patch=f"CHANGE = {change!r}\n" + STUB_DECIDE)
    later = nodes(status(w))["OPT_2"]
    assert (later["state"], later["reason"], later["frames"]) == ("held", "a stub holds it", [])
