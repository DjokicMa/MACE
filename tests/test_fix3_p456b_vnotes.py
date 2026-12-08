"""F-PVH-V1-02 (FIX3-P456b row 2; ruling B12, "a feature with no check on that version is offered with a 'not
validated' note"; ORCH-DECISIONS D2 (ii), D10): every value QE offers on a version-checked axis that no check ran
gets a generated row, so it carries the "untested" note on an older QE.

The version checks read five axes (``base.CHECKS``: calculation type, method, dimensionality, ensemble, spin mode).
QE offers 20 functionals (``capabilities.offered_functionals()``) and two spin modes (the backend's ``spin_modes``);
the feature checks on 7.2, 7.3 and 7.3.1 ran PBE and HSE06 (with and without D3BJ) and the collinear spin mode only
(``tests/data/qe/versions/VERDICTS.json``, each row's ``axes``), and the libxc functionals have rows of their own. So
11 functionals and the closed spin mode had no row and no note: "SP on QE 7.2 is checked" was all a vdW-DF2 SP was
told. Each gets a row from ``tests/tools/gen_version_tables.py`` (status untested, validated from the reference
7.4.1, the evidence naming the offered list), never a hand edit: a functional added to the list gets its row.

Expected sets are formed here from the product's lists and the verdict file, and checked against the 11 names
V1-PV-HQE listed (``briefs/P5A/V1-PV-HQE.md``, Check 2)."""
import dataclasses
import json

import pytest

from conftest import REPO_ROOT

QE_VERDICTS = REPO_ROOT / "tests" / "data" / "qe" / "versions" / "VERDICTS.json"
#: V1-PV-HQE's list of the offered functionals with no case and no row (independent of this file's derivation)
V1_LIST = ("PBESOL", "PBE0", "B3LYP", "BLYP", "PWGGA", "SOGGA", "vdW-DF", "vdW-DF2", "vdW-DF-cx", "optB88-vdW", "rVV10")
DOC = REPO_ROOT / "docs" / "versions.md"


def _committed():
    return json.loads((REPO_ROOT / "mace" / "codes" / "qe" / "versions.json").read_text(encoding="utf-8"))


def _ran():
    """{axis: values} the QE verdict rows ran, a method without its dispersion suffix (``PBE-D3BJ`` ran PBE)."""
    from mace import codes
    dispersion = codes.get("qe").capabilities.dispersion
    out = {}
    for r in json.loads(QE_VERDICTS.read_text(encoding="utf-8"))["rows"]:
        if r["verdict"] not in ("supported", "difference"):
            continue
        for a in r.get("axes") or ():
            axis, _, value = a.partition(":")
            head, _, tail = value.rpartition("-")
            out.setdefault(axis, set()).add(head if axis == "method" and head and tail in dispersion else value)
    return out


def _missing():
    """The (axis, value) pairs QE offers on a version-checked axis with no verdict case and no other row."""
    from mace import codes
    from mace.codes.qe import capabilities
    rows = {f for f, r in _committed()["features"].items() if not any(e.startswith("offered:") for e in r["evidence"])}
    ran = _ran()
    offered = [("method", v) for v in capabilities.offered_functionals()] + \
              [("spin_mode", v) for v in sorted(codes.get("qe").capabilities.spin_modes)]
    return [(a, v) for a, v in offered if "%s:%s" % (a, v) not in rows and v not in ran.get(a, ())]


def test_the_missing_values_are_v1s_list_and_closed_spin():
    assert _ran()["method"] == {"PBE", "HSE06"} and _ran()["spin_mode"] == {"collinear"}
    assert sorted(_missing()) == sorted([("method", n) for n in V1_LIST] + [("spin_mode", "closed")])


def _notes(monkeypatch, installed, method="PBE", spin_mode=None, kind="SP"):
    from mace import codes
    from mace.codes import base, versions
    from mace.core.selection import OfferContext, PartialSelection
    backend = codes.get("qe")
    monkeypatch.setattr(backend, "_capabilities", dataclasses.replace(backend.capabilities,
                                                                      versions=versions.load_table("qe")))
    sel = PartialSelection(code="qe", calc_type=kind, method=method, dimensionality=3)
    ctx = OfferContext(versions={"qe": installed}, spin_mode=spin_mode)
    refusals, notes, _ = base.evaluate(sel, ctx)
    assert refusals == [], refusals
    return [n for n in notes if "MACE validates it on" in n]


@pytest.mark.parametrize("name", V1_LIST)
def test_each_functional_with_no_check_carries_the_untested_note(monkeypatch, name):
    from mace.codes.base import NOTE_UNVALIDATED
    for installed in ("7.2", "7.3", "7.3.1"):
        notes = _notes(monkeypatch, installed, method=name)
        assert notes == [NOTE_UNVALIDATED.format(what="SP", code="QE", installed=installed, status="checked",
                                                 reference="7.4.1"),
                         NOTE_UNVALIDATED.format(what=name, code="QE", installed=installed, status="untested",
                                                 reference="7.4.1")], (name, installed)
    assert _notes(monkeypatch, "7.4.1", method=name) == []


def test_the_closed_spin_mode_carries_the_untested_note(monkeypatch):
    from mace.codes.base import NOTE_UNVALIDATED
    notes = _notes(monkeypatch, "7.2", spin_mode="closed")
    assert notes[-1] == NOTE_UNVALIDATED.format(what="the closed spin mode", code="QE", installed="7.2",
                                                status="untested", reference="7.4.1"), notes
    assert not [n for n in _notes(monkeypatch, "7.2", spin_mode="collinear") if "spin mode" in n]
    assert _notes(monkeypatch, "7.4.1", spin_mode="closed") == []


def test_the_new_rows_are_validated_from_the_reference_on(monkeypatch):
    """D10: the rows have the verdict rows' form, so a QE newer than the reference (7.5) gets no note for them, as for
    ``calc_type:SP``; a libxc row (``status_at`` empty) still reads untested there."""
    from mace.codes.base import NOTE_UNVALIDATED
    feats = _committed()["features"]
    for axis, value in [("method", n) for n in V1_LIST] + [("spin_mode", "closed")]:
        row = feats["%s:%s" % (axis, value)]
        assert (row["status"], row["status_at"], row["min_version"], row["requires"], row["note"]) == \
            ("untested", {"7.4.1": "validated"}, None, [], ""), (axis, value)
        assert row["evidence"] == ["offered:%s" % ("functionals" if axis == "method" else "spin_modes")]
    assert _notes(monkeypatch, "7.5", method="vdW-DF2", spin_mode="closed") == []
    # the libxc rows too (U-334): validated from the reference on, untested below it
    assert _notes(monkeypatch, "7.5", method="SCAN") == []
    assert NOTE_UNVALIDATED.format(what="SCAN", code="QE", installed="7.3", status="untested",
                                   reference="7.4.1") in _notes(monkeypatch, "7.3", method="SCAN")


def test_the_coverage_bullet_says_what_has_a_row():
    text = " ".join(DOC.read_text(encoding="utf-8").split())
    assert "features without a row carry no note" not in text
    assert ("every functional and spin mode QE offers that no check ran has a row, untested before 7.4.1"
            in text)
    assert "QE's optimization types and charged cells have no version axis, so they carry no note" in text
