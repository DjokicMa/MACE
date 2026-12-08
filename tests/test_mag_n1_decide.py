"""The decision among a structure's screening orderings (MAG-SPEC §12.4's table and schema): ``choice.decide`` on
branch runs built here by hand (the one test of this package that builds rows by hand: ``decide`` is pure), the file
it is kept in (``choice.write``, ``choice.load``), and the one rule it shares with "Continue With... lowest": on the
databases of real runs the selection's tests build, and on the same runs given to both by hand (a tie, a run that
reached another listed ordering's pattern whose own run did not keep it), the chosen ordering is the one
``mace.properties.rows.select_orderings`` selects from the same runs.

The cells: FM one formula cell with one Ni and one O (signs ``[1, 0]``); AFM-1 and AFM-2 two-formula cells
(``[1, -1, 0, 0]`` and ``[1, 0, -1, 0]``: two patterns of one cell size, told apart by the atom order); a run that
changed is given the reached signs and the state it ended in, as the stored details hold them. Energies are eV per
formula unit.
"""
import json
import sqlite3

import pytest

from test_mag_h_select import dbs  # noqa: F401  (the selection's databases of real runs, doctored)

E0 = -5014.930571                         # AFM-2's QE energy per NiO (eV), the lowest of the three below
CELL = {"FM": (1, [1, 0]), "AFM-1": (2, [1, -1, 0, 0]), "AFM-2": (2, [1, 0, -1, 0]), "NM": (1, None)}


def run(oid, branch, mev, *, status="completed", kept=True, state=None, reached=None, multiple=None, intended=None,
        error_type=None, kdensity=40.0, elements=("Ni",), method="m1", default_nm=False):
    mult, want = CELL.get(oid, (2, [1, -1, 0, 0]))
    intended = want if intended is None else intended
    if state is None:
        state = {"FM": "ferromagnetic", "NM": "nonmagnetic"}.get(oid, "antiferromagnetic")
    if reached is None and kept is True and intended is not None:
        reached = list(intended)
    return {"branch": branch, "id": oid, "calc_id": f"NiO_sp_{branch}", "status": status, "error_type": error_type,
            "energy_ev_per_fu": None if mev is None else E0 + mev / 1000.0, "kmesh": [8, 8, 8],
            "kdensity": kdensity, "order": {"FM": "ferromagnetic", "NM": "nonmagnetic"}.get(oid, "antiferromagnetic"),
            "state": state if status == "completed" else None, "kept": kept if status == "completed" else None,
            "intended": intended, "reached": reached, "multiple": multiple or mult, "fingerprint": f"fp-{oid}",
            "elements": list(elements), "code": "c", "method": method, "settings": [["ecutwfc", 98]],
            "default_nm": default_nm}


def three(fm=265.3, afm1=305.6, afm2=0.0, **kw):
    return [run("FM", 1, fm), run("AFM-1", 2, afm1), run("AFM-2", 3, afm2)]


def decide(rows, **kw):
    from mace.magnetic import choice
    kw.setdefault("now", "2026-12-04T23:00:00")
    return choice.decide(rows, **kw)


def this(doc):
    return {e["id"]: e["this"] for e in doc["table"]}


def test_three_kept_the_lowest_continues():
    from mace.magnetic import choice
    d = decide(three(), workflow_id="wf", material="NiO", step="SP_1")
    assert d["schema"] == choice.SCHEMA == "mace.magnetic-choice/1"
    assert (d["state"], d["chosen"], d["chosen_branches"], d["starts"]) == ("chosen", ["AFM-2"], [3], {"3": None})
    assert this(d) == {"FM": "not chosen", "AFM-1": "not chosen", "AFM-2": "chosen"}
    assert (d["workflow_id"], d["material"], d["step"], d["rule"], d["by"]) == ("wf", "NiO", "SP_1", "lowest", "engine")
    assert d["near"] == [] and d["warning"] is None and d["kmesh_warning"] is None and d["late"] == []
    assert [round(e["delta_mev"], 1) for e in d["table"]] == [265.3, 305.6, 0.0]
    assert set(d) == {"schema", "workflow_id", "material", "step", "rule", "within_mev", "near_mev",
                      "if_lowest_changed", "state", "decided", "by", "chosen", "chosen_branches", "near", "without",
                      "starts", "table", "warning", "kmesh_warning", "reason", "late"}


def card(runs):
    """The orderings answer of ``runs`` as ``rows.orderings`` builds it for one group (ranked by
    ``rows.ordering_rank``, each run's ``counts_as`` among them), for ``rows.select_orderings``."""
    from mace.magnetic import states
    from mace.properties import rows
    done = [r for r in runs if r["status"] == "completed"]
    low = min(r["energy_ev_per_fu"] for r in done)
    for r in done:
        r["_de"] = (r["energy_ev_per_fu"] - low) * 1000.0
    done.sort(key=lambda r: rows.ordering_rank(r["_de"], r["id"], r["calc_id"]))
    cand = [{"id": r["id"], "order": r["order"], "status": "completed", "kept": r["kept"], "state": r["state"],
             "intended": r["intended"], "reached": r["reached"], "multiple": r["multiple"],
             "fingerprint": r["fingerprint"]} for r in done]
    return {"material_id": "NiO", "ended": [], "groups": [{"caption": "c", "rows": [
        {"calc_id": r["calc_id"], "ordering": r["id"], "label": r["id"], "de_mev": r["_de"],
         "counts_as": states.counts_as(c, cand), "reached": r["reached"], "elements": r["elements"]}
        for r, c in zip(done, cand)]}]}


def selected(runs, rule="lowest"):
    from mace.properties import rows
    return [s["ordering"] for s in rows.select_orderings(card([dict(r) for r in runs]), rule)["selected"]]


def test_a_tie_to_the_stored_precision_takes_the_first_by_ordering_id_as_the_selection_does():
    rows = [run("FM", 1, 0.0), run("AFM-1", 2, 0.0000001), run("AFM-2", 3, 12.0)]
    assert decide(rows)["chosen"] == selected(rows) == ["AFM-1"]
    rows = [run("AFM-2", 3, 0.0), run("AFM-1", 2, 0.0)]
    assert decide(rows)["chosen"] == selected(rows) == ["AFM-1"]
    rows = [run("FM", 1, 0.0), run("NM", 4, 0.0, intended=None)]
    assert decide(rows)["chosen"] == selected(rows) == ["FM"]


def test_a_run_that_reached_another_branchs_pattern_is_its_duplicate():
    fm = run("FM", 1, -50.0, kept=False, multiple=2, intended=[1, 1, 0, 0], reached=[1, -1, 0, 0],
             state="antiferromagnetic")
    d = decide([fm, run("AFM-1", 2, 10.0), run("AFM-2", 3, 0.0)])
    assert this(d)["FM"] == "duplicate of AFM-1" and d["chosen"] == ["AFM-2"]
    assert next(e for e in d["table"] if e["id"] == "FM")["counts_as"] == "AFM-1"


def test_when_that_branch_changed_too_the_run_is_not_selected_as_the_selection_does_not():
    """The ruling on MAG-SPEC §11.4's gap (one rule with "Continue With..."): a run that reached another listed
    ordering's pattern whose own run did not keep it is not selected; when it is the lowest, the decision says so
    and goes on with the lowest candidate (``hold``: held)."""
    fm = run("FM", 1, -50.0, kept=False, multiple=2, intended=[1, 1, 0, 0], reached=[1, -1, 0, 0],
             state="antiferromagnetic")
    afm1 = run("AFM-1", 2, 10.0, kept=False, reached=[1, 1, -1, 0], state="ferrimagnetic")
    rows = [fm, afm1, run("AFM-2", 3, 0.0)]
    d = decide(rows)
    assert d["chosen"] == selected(rows) == ["AFM-2"] and d["starts"] == {"3": None}
    assert this(d) == {"FM": "changed", "AFM-1": "changed", "AFM-2": "chosen"}
    assert next(e for e in d["table"] if e["id"] == "FM")["counts_as"] == "AFM-1"
    assert d["warning"] == ("the lowest run is FM, reached AFM-1's pattern, 50 meV per formula unit below AFM-2, and "
                            "it is not compared; continued with AFM-2")
    d = decide(rows, if_lowest_changed="hold")
    assert (d["state"], d["chosen"]) == ("held", [])
    # not the lowest: not selected either, and nothing to warn
    fm = dict(fm, energy_ev_per_fu=E0 + 0.040)
    rows = [fm, afm1, run("AFM-2", 3, 0.0)]
    d = decide(rows)
    assert d["chosen"] == selected(rows) == ["AFM-2"] and d["warning"] is None
    # with nothing else to choose: blocked, as the selection selects nothing
    rows = [fm, afm1]
    d = decide(rows)
    assert (d["state"], d["chosen"], selected(rows)) == ("blocked", [], [])


def test_a_run_that_ended_ferromagnetic_is_the_fm_branchs_duplicate_or_stands_for_it():
    afm1 = run("AFM-1", 2, -40.0, kept=False, reached=[1, 1, 0, 0], state="ferromagnetic")
    d = decide([run("FM", 1, 265.3), afm1, run("AFM-2", 3, 0.0)])
    assert this(d)["AFM-1"] == "duplicate of FM" and d["chosen"] == ["AFM-2"]
    d = decide([afm1, run("AFM-2", 3, 0.0)])
    assert d["chosen"] == ["AFM-1"] and d["starts"] == {"2": {"Ni": 1}}
    assert next(e for e in d["table"] if e["id"] == "AFM-1")["counts_as"] == "FM"


def _all_nm(with_nm):
    rows = [run(o, b, mev, kept=False, reached=[0] * len(CELL[o][1]), state="nonmagnetic")
            for o, b, mev in (("FM", 1, 2.0), ("AFM-1", 2, 1.0), ("AFM-2", 3, 3.0))]
    if with_nm:
        rows.append(run("NM", 4, 0.5, intended=None, default_nm=True))
    return rows


def test_every_ordering_ended_nonmagnetic(monkeypatch):
    from mace.magnetic import states
    d = decide(_all_nm(True))
    assert d["chosen"] == ["NM"] and d["warning"] == "every ordering ended nonmagnetic"
    assert this(d) == {"FM": "duplicate of NM", "AFM-1": "duplicate of NM", "AFM-2": "duplicate of NM", "NM": "chosen"}
    d = decide(_all_nm(False))
    assert d["chosen"] == ["AFM-1"] and d["starts"] == {"2": "none"}
    assert d["warning"] == "every ordering ended nonmagnetic; continued with AFM-1's run"
    monkeypatch.setattr(states, "ALL_ORDERINGS_LOSE", "stop")
    for with_nm in (True, False):
        d = decide(_all_nm(with_nm))
        assert (d["state"], d["chosen"], d["reason"]) == ("blocked", [], "every ordering ended nonmagnetic")


def test_an_ordered_pattern_nobody_set_that_is_lowest():
    x = run("AFM-1", 2, -20.0, kept=False, reached=[1, 1, -1, 0], state="ferrimagnetic")
    d = decide([run("FM", 1, 265.3), x, run("AFM-2", 3, 0.0)])
    assert d["state"] == "chosen" and d["chosen"] == ["AFM-2"] and this(d)["AFM-1"] == "changed"
    assert d["warning"] == ("the lowest run is AFM-1, ended ferrimagnetic in a pattern that was not set, 20 meV per "
                            "formula unit below AFM-2, and it is not compared; continued with AFM-2")
    d = decide([run("FM", 1, 265.3), x, run("AFM-2", 3, 0.0)], if_lowest_changed="hold")
    assert (d["state"], d["chosen"]) == ("held", [])
    assert d["reason"] == ("the lowest run is AFM-1, ended ferrimagnetic in a pattern that was not set, 20 meV per "
                           "formula unit below AFM-2, and it is not compared")


def test_a_run_that_failed_is_not_compared_and_is_named():
    rows = [run("FM", 1, None, status="failed", error_type="SCF_NOT_CONVERGED"), run("AFM-1", 2, 305.6),
            run("AFM-2", 3, None, status="failed", error_type="timeout_error")]
    d = decide(rows)
    assert d["state"] == "chosen" and d["chosen"] == ["AFM-1"]
    assert this(d) == {"FM": "failed", "AFM-1": "chosen", "AFM-2": "failed"}
    assert d["warning"] == ("FM failed (the SCF did not converge): the choice was made without it; AFM-2 failed "
                            "(stopped at the time limit): the choice was made without it")
    # the statuses no code sets today (C3M-25) read the same way here
    d = decide([run("FM", 1, None, status="timeout"), run("AFM-1", 2, None, status="error"), run("AFM-2", 3, 0.0)])
    assert d["chosen"] == ["AFM-2"] and "FM failed (stopped at the time limit)" in d["warning"]
    assert "AFM-1 failed (error)" in d["warning"]


def test_every_branch_failed_is_blocked():
    d = decide([run(o, b, None, status="failed", error_type="SCF_NOT_CONVERGED")
                for o, b in (("FM", 1), ("AFM-1", 2), ("AFM-2", 3))])
    assert (d["state"], d["chosen"]) == ("blocked", [])
    assert d["reason"] == ("no run kept its ordering or ended ferromagnetic or nonmagnetic (FM failed; AFM-1 failed; "
                           "AFM-2 failed)")


def test_runs_that_are_not_comparable_are_held():
    rows = three()
    rows[1]["method"] = "m2"
    d = decide(rows)
    assert (d["state"], d["chosen"]) == ("held", [])
    assert d["reason"] == "the runs do not share the method: they are not compared"


def test_within_and_near():
    rows = [run("FM", 1, 265.3), run("AFM-1", 2, 3.1), run("AFM-2", 3, 0.0)]
    d = decide(rows, within_mev=5)
    assert d["chosen"] == ["AFM-1", "AFM-2"] or d["chosen"] == ["AFM-2", "AFM-1"]
    assert sorted(d["chosen_branches"]) == [2, 3] and d["near"] == []
    d = decide(rows)
    assert d["chosen"] == ["AFM-2"] and d["near"] == ["AFM-1"]


def test_meshes_of_different_density_are_warned():
    rows = three()
    rows[0]["kdensity"] = 48.0                       # 20 % denser than the others
    d = decide(rows)
    assert d["kmesh_warning"] == ("Warning: Energies are compared per formula unit between cells of different size "
                                  "and symmetry; differences of a few meV can come from the k-point meshes. AFM-1 "
                                  "and FM differ in k-point density by 20 %.")
    assert decide(three())["kmesh_warning"] is None


def test_left_out_by_you():
    d = decide(three(), without=["AFM-2"], by="you")
    assert d["chosen"] == ["FM"] and this(d)["AFM-2"] == "left out by you"
    assert (d["without"], d["by"]) == (["AFM-2"], "you")
    with pytest.raises(ValueError, match="AFM-3: not an ordering of this structure"):
        decide(three(), without=["AFM-3"])


def test_the_file_is_written_whole_and_read_back(tmp_path):
    from mace.magnetic import choice
    d = decide(three(), material="NiO")
    p = choice.write(tmp_path, d)
    assert p == tmp_path / "magnetic_choice.json" and [x.name for x in tmp_path.iterdir()] == ["magnetic_choice.json"]
    text = p.read_text(encoding="utf-8")
    assert text.endswith("\n") and json.loads(text) == json.loads(json.dumps(d))
    assert text == json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    assert choice.load(tmp_path) == json.loads(text)
    assert choice.load(tmp_path / "none") is None
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "magnetic_choice.json").write_text('{"schema": "other"}')
    assert choice.load(tmp_path / "x") is None
    with pytest.raises(ValueError):
        choice.write(tmp_path, {"schema": "other"})


def _branch_runs(conn, g):
    """The branch runs ``decide`` reads, from the rows of one orderings group of a database (branches in the
    order FM, AFM-1, AFM-2, NM)."""
    from mace.properties import registry, units
    runs = []
    order = ["FM", "AFM-1", "AFM-2", "NM"]
    for b, r in enumerate(sorted(g["rows"], key=lambda x: order.index(x["ordering"])), 1):
        p = registry.stored_values(conn, r["calc_id"])
        d = p.get("magnetic_order_details") or {}
        e = p.get("total_energy_corrected_ev", p.get("total_energy_ev"))
        runs.append({"branch": b, "id": r["ordering"], "calc_id": r["calc_id"], "status": "completed",
                     "energy_ev_per_fu": e / units.counts(p)["formula_units"], "kdensity": r["kpoint_density"],
                     "order": p.get("magnetic_order_intended"), "state": p.get("magnetic_state_reached"),
                     "kept": p.get("magnetic_order_kept"), "intended": d.get("intended"),
                     "reached": d.get("reached"), "multiple": d.get("multiple"), "fingerprint": d.get("fingerprint"),
                     "elements": r["elements"], "code": g["code"], "method": g["method"], "settings": g["settings"],
                     "default_nm": r["ordering"] == "NM"})
    return runs


def test_the_choice_is_the_selection_of_the_same_runs(tmp_path):
    """The example suite's Quantum ESPRESSO NiO runs alone in a database (the suite's own folder build): the
    ordering ``decide`` chooses from the branch runs read from it is the one ``rows.select_orderings`` selects."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    import test_mag_h_rows as R
    from mace.properties import rows
    root = R._copy_studies(tmp_path / "q", ("qe/2-dense-3d/NiO/MAGNETIC",))
    db = R.build(root, tmp_path)
    with sqlite3.connect(str(db)) as conn:
        doc = rows.orderings(conn, "NiO")
        (g,) = doc["groups"]
        runs = _branch_runs(conn, g)
        assert [x["id"] for x in runs] == ["FM", "AFM-1", "AFM-2", "NM"]
        picked = [s["ordering"] for s in rows.select_orderings(doc, "lowest")["selected"]]
    got = decide(runs)
    assert got["chosen"] == picked == ["AFM-2"]
    assert got["kmesh_warning"] == next(x for x in g["lines"] if x.startswith("Warning:"))


@pytest.mark.parametrize("name", ["qe", "near", "dup", "dup_low", "nm", "fm_lost"])
def test_one_rule_with_continue_with_lowest_on_the_selections_databases(dbs, name):
    """The databases the selection's own tests build from real runs, doctored (a near-degenerate neighbor, a
    duplicate above and below its ordering's own run, a run that ended nonmagnetic, an ordering whose own run
    changed): ``decide`` on the branch runs read from each chooses what ``rows.select_orderings`` selects ("lowest"
    and "within:5")."""
    from mace.properties import rows
    with sqlite3.connect(str(dbs[name])) as conn:
        doc = rows.orderings(conn, "NiO")
        (g,) = doc["groups"]
        runs = _branch_runs(conn, g)
    for rule, kw in (("lowest", {}), ("within:5", {"within_mev": 5})):
        picked = [s["ordering"] for s in rows.select_orderings(doc, rule)["selected"]]
        got = decide(runs, **kw)
        assert sorted(got["chosen"]) == sorted(picked), (name, rule, got["table"], picked)
        assert got["chosen"] == picked[:len(got["chosen"])] or rule != "lowest"
