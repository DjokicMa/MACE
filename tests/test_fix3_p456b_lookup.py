"""F-PVH-V1-01 (FIX3-P456b row 1; ORCH-DECISIONS D1, option A): a ``checked`` pair of a version table holds for the
build it names and that build's patch builds only, never up to the next pair.

QE's generated table holds point checks (``calc_type:SP`` and ``OPT``: 7.2, 7.3 and 7.3.1 checked, 7.4.1 validated),
and the lookup read a pair "from that version on", so a QE 7.4 (no run on it) read "SP on QE 7.4 is checked". Now a
``checked`` pair covers the installed versions whose ``version_key`` tuple starts with the pair's tuple
(``dotted_version_key``: 7.3 covers 7.3.2, never 7.30); every other version falls to the row's ``status``; a
``validated`` pair is still a step from its version on (a QE newer than the reference has no note, as before).

CRYSTAL's and LAMMPS's notes do not move (D1): CRYSTAL's only checked pair is "17", which covers every CRYSTAL17
build ("17 v1.0.2"), and LAMMPS has no checked pair. The guard puts every row of their committed tables, one at a
time, under ``calc_type:SP`` and compares the note at each version a row names plus builds between and around them
with the note the earlier rule gives (``_before``, the base's lookup written out here)."""
import dataclasses
import json
from pathlib import Path

import pytest

from conftest import REPO_ROOT

#: CRYSTAL's and LAMMPS's versions besides those a row names: below, between (CRYSTAL 17 v1.0.2 lies between the
#: pairs "17" and "23"; no CRYSTAL release lies between 17 and 23 otherwise), the reference, a build after it
AROUND = {"crystal": ("14", "17 v1.0.2", "23", "23 v1.0.0", "23 v1.0.1", "24"),
          "lammps": ("1Jan2020", "4May2022", "15Jun2023", "2Aug2023", "2Aug2023_update2", "29Aug2024")}
SEL = {"crystal": dict(method="B3LYP", extra={}), "lammps": dict(method="UFF4MOF", extra={"include_hidden": True})}
#: a CRYSTAL17 output of the read-only corpus (``test/``) and the committed CRYSTAL17 suite run
CORPUS_17 = REPO_ROOT / "test" / "OPT" / "1_dia_opt_BULK_OPTGEOM.out"


def _committed(code):
    return json.loads((REPO_ROOT / "mace" / "codes" / code / "versions.json").read_text(encoding="utf-8"))


def _before(backend, f, installed, reference):
    """The note the earlier lookup gives ``f`` on ``installed``: the ``status_at`` pair with the greatest version
    not above the install, else ``status``; none on the reference or for "validated"; None for a refusal."""
    from mace.codes.base import NOTE_UNVALIDATED
    key = lambda v: tuple(backend.version_key(v))
    ki = key(installed)
    if f.min_version is not None and ki < key(f.min_version):
        return None
    if ki == key(reference):
        return []
    at = [(key(v), s) for v, s in f.status_at if key(v) <= ki]
    status = max(at)[1] if at else f.status
    return [] if status == "validated" else [NOTE_UNVALIDATED.format(what="SP", code=backend.label,
                                                                     installed=installed, status=status,
                                                                     reference=reference)]


def _notes(backend, code, f, installed, monkeypatch):
    """(version refusals, version notes) of an SP selection with ``f`` as the table's ``calc_type:SP`` row."""
    from mace.codes import base
    from mace.core.selection import OfferContext, PartialSelection
    t = backend.capabilities.versions
    one = base.VersionTable(t.reference, floor=None, pending=False, features={"calc_type:SP": f})
    monkeypatch.setattr(backend, "_capabilities", dataclasses.replace(backend.capabilities, versions=one))
    sel = PartialSelection(code=code, calc_type="SP", method=SEL[code]["method"], dimensionality=3)
    refusals, notes, _ = base.evaluate(sel, OfferContext(versions={code: installed}, **SEL[code]["extra"]))
    return ([r for c, r in refusals if c.id.startswith("version.")],
            [n for n in notes if "MACE validates it on" in n])


@pytest.mark.parametrize("code", ["crystal", "lammps"])
def test_no_crystal_or_lammps_note_moves(code, monkeypatch):
    from mace import codes
    from mace.codes import versions
    backend = codes.get(code)
    table = versions.load_table(code)
    assert set(table.features) == set(_committed(code)["features"])
    checked = 0
    for fid, f in sorted(table.features.items()):
        named = {v for v, _ in f.status_at} | ({f.min_version} if f.min_version else set())
        for installed in sorted(named | set(AROUND[code]), key=lambda v: tuple(backend.version_key(v))):
            want = _before(backend, f, installed, table.reference)
            refusals, notes = _notes(backend, code, f, installed, monkeypatch)
            if want is None:
                assert len(refusals) == 1 and notes == [], (fid, installed, refusals, notes)
            else:
                assert (refusals, notes) == ([], want), (fid, installed)
            checked += 1
    assert checked >= 3 * len(table.features)


@pytest.mark.parametrize("source", ["corpus", "committed"])
def test_a_crystal17_build_string_keeps_its_note(source, monkeypatch):
    """The CRYSTAL17 build a real output's banner names (``test/OPT/1_dia_opt_BULK_OPTGEOM.out`` in the corpus;
    ``tests/data/crystal17``'s SP output, CRYSTAL 17 v1.0.2) reads "checked" for SP, as before."""
    from mace import codes
    from mace.codes import base, versions
    from mace.core.selection import OfferContext, PartialSelection
    backend = codes.get("crystal")
    if source == "corpus":
        if not CORPUS_17.is_file():
            pytest.skip("the read-only corpus is not bound at test/")
        path = CORPUS_17
    else:
        rows = json.loads((REPO_ROOT / "tests" / "data" / "crystal17" / "VERDICTS.json").read_text(encoding="utf-8"))
        row = next(r for r in rows["rows"] if r["feature"] == "SP" and r.get("output"))
        path = REPO_ROOT / "tests" / "data" / "crystal17" / row["output"]
        if not path.exists():                          # committed packed (``gen_version_tables._text``'s rule)
            path = path.with_name(path.name + ".xz")
    installed = versions._parent_version("crystal", path)
    assert installed == "17 v1.0.2", (path, installed)
    monkeypatch.setattr(backend, "_capabilities", dataclasses.replace(backend.capabilities,
                                                                      versions=versions.load_table("crystal")))
    sel = PartialSelection(code="crystal", calc_type="SP", method="B3LYP", dimensionality=3)
    notes = base.evaluate(sel, OfferContext(versions={"crystal": installed}))[1]
    assert [n for n in notes if "MACE validates it on" in n] == [
        "SP on CRYSTAL 17 v1.0.2 is checked (MACE validates it on CRYSTAL 23 v1.0.1)"]


@pytest.mark.parametrize("installed, status", [("7.4", "untested"), ("7.3.2", "checked"), ("7.2.1", "checked"),
                                               ("7.1", "untested"), ("7.4.1", None), ("7.5", None), ("7.30", None)])
def test_a_qe_check_holds_for_its_build_and_its_patch_builds(installed, status, monkeypatch):
    """QE's SP and OPT rows: 7.4 untested (no check ran on it), 7.3.2 and 7.2.1 checked (patch builds of a checked
    build), 7.4.1, 7.5 and 7.30 no note (validated from the reference on)."""
    from mace import codes
    from mace.codes import base, versions
    from mace.codes.base import NOTE_UNVALIDATED
    from mace.core.selection import OfferContext, PartialSelection
    backend = codes.get("qe")
    monkeypatch.setattr(backend, "_capabilities", dataclasses.replace(backend.capabilities,
                                                                      versions=versions.load_table("qe")))
    for kind in ("SP", "OPT"):
        sel = PartialSelection(code="qe", calc_type=kind, method="PBE", dimensionality=3)
        notes = [n for n in base.evaluate(sel, OfferContext(versions={"qe": installed}))[1]
                 if "MACE validates it on" in n]
        want = [] if status is None else [NOTE_UNVALIDATED.format(what=kind, code="QE", installed=installed,
                                                                  status=status, reference="7.4.1")]
        assert notes == want, (kind, installed)


def test_a_check_covers_a_build_by_its_version_tuple_not_its_text(monkeypatch):
    """A row checked on 7.3 and validated from 8: 7.3 and 7.3.9 read "checked", 7.30 (a later minor release, whose
    text starts with "7.3") and 7.4 read the row's "untested"."""
    from mace import codes
    from mace.codes import base
    from mace.codes.base import NOTE_UNVALIDATED
    from mace.core.selection import OfferContext, PartialSelection
    backend = codes.get("qe")
    f = base.FeatureSupport(status="untested", status_at=(("7.3", "checked"), ("8", "validated")))
    t = base.VersionTable("8", floor=None, pending=False, features={"calc_type:SP": f})
    monkeypatch.setattr(backend, "_capabilities", dataclasses.replace(backend.capabilities, versions=t))
    sel = PartialSelection(code="qe", calc_type="SP", method="PBE", dimensionality=3)
    for installed, status in (("7.3", "checked"), ("7.3.9", "checked"), ("7.30", "untested"), ("7.4", "untested"),
                              ("8.1", None)):
        notes = [n for n in base.evaluate(sel, OfferContext(versions={"qe": installed}))[1]
                 if "MACE validates it on" in n]
        assert notes == ([] if status is None else [NOTE_UNVALIDATED.format(
            what="SP", code="QE", installed=installed, status=status, reference="8")]), installed
