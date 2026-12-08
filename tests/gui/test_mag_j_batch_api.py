"""Batch Setup with a magnetic order rule (MAG-SPEC §11.2) through the real `mace gui` API, on the six files of the
SPEC's sample (MAG-b's folder: Fe3O4, NiO, NiO_afm.mcif, NiO_prim, big, diamond).

* Preview: one plan of the folder under the rule (``mace.magnetic.cli.plan_folder``): each file's Magnetic, Writes
  and Symmetry left cells and the closing line equal ``tests/data/mag_golden/folder_summary.txt`` field by field;
  12 inputs; an override to Ferromagnetic on one file changes that file's row only; with no rule a file has no
  magnetic cells and the answer no summary.
* Write: the studies in the layout of SPEC §5.2 (``decks/<name>/<ID>/``), 12 inputs; diamond's deck is the deck of
  the same batch without the rule, byte for byte; commands.sh carries the rule's flags after ``--batch``, each
  settings file and template.json the rule's saved keys, batch.json the rule; a batch without a rule passes
  ``--magnetic-order not-set``.
"""
import json
import shutil

import pytest

import submit_util as SU
from test_mag_b_cli_block import folder  # noqa: F401  (the six files of SPEC §11.2's sample)

GOLD = SU.REPO / "tests" / "data" / "mag_golden" / "folder_summary.txt"
RULE = {"magnetic.order": "antiferromagnetic", "magnetic.cell": "2x", "magnetic.pick": "first:2",
        "magnetic.with_fm": True}
FLAGS = ["--magnetic-order", "antiferromagnetic", "--magnetic-cell", "2x", "--magnetic-pick", "first:2",
         "--magnetic-with-fm"]


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the orderings are searched with spglib")


@pytest.fixture(scope="module")
def srv(tmp_path_factory, folder):  # noqa: F811
    s = SU.Served(tmp_path_factory.mktemp("magj_batch"))
    d, files = folder
    (s.root / "six").mkdir()
    for f in files:
        shutil.copyfile(f, s.root / "six" / f.name)
    yield s
    s.stop()


def _files(s):
    return sorted(f"six/{p.name}" for p in (s.root / "six").iterdir() if p.is_file())


def _plan(s, answers, **kw):
    st, r = s.task_result(s.req("api/batch/plan", {"folder": "six", "files": _files(s), "calc": "OPT",
                                                    "template_answers": answers, "overrides": {}, "wait": 1, **kw}),
                          timeout=1800)
    assert st == 200, r
    return r


def _write(s, bid, name):
    st, out = s.task_result(s.req("api/batch/write", {"batch_id": bid, "wait": 1, "name": name}), timeout=1800)
    assert st == 200 and out["code"] == 0, out
    return s.root / out["folder_rel"], out


def _line(f):
    m = f["magnetic"]
    start = "  %-16s %-9s " % (f["rel"].split("/")[-1], m["elements"])
    return (start + ("%-35s %s" % (m["writes"], m["symmetry"]) if m["symmetry"] else m["writes"])).rstrip()


@pytest.fixture(scope="module")
def ruled(srv):
    return _plan(srv, RULE)


def test_the_preview_is_the_specs_table(ruled):
    gold = GOLD.read_text(encoding="utf-8").rstrip("\n").split("\n")
    assert [f["status"] for f in ruled["files"]] == ["ok"] * 6, ruled["files"]
    assert [_line(f) for f in ruled["files"]] == gold[2:-1]
    nio = next(f for f in ruled["files"] if f["rel"] == "six/NiO.cif")["magnetic"]
    assert (nio["elements"], nio["writes"], nio["symmetry"]) == ("Ni", "FM, AFM-1, AFM-2",
                                                                  "Fm-3m (225), P4/mmm (123), R-3m (166)")
    assert ruled["magnetic"]["header"] == gold[0] and ruled["magnetic"]["closing"] == gold[-1]
    assert ruled["magnetic"]["inputs"] == 12 and ruled["magnetic"]["needs_pick"] == []


def test_an_override_changes_its_own_row_only(srv, ruled):
    r = _plan(srv, RULE, overrides={"six/NiO.cif": {"magnetic.order": "ferromagnetic"}})
    by = {f["rel"]: f for f in r["files"]}
    was = {f["rel"]: f for f in ruled["files"]}
    assert by["six/NiO.cif"]["override"] is True and by["six/NiO.cif"]["magnetic"]["writes"] == "FM"
    for rel, f in by.items():
        if rel != "six/NiO.cif":
            assert f["magnetic"] == was[rel]["magnetic"], rel
    assert r["magnetic"]["inputs"] == 10


def test_without_a_rule_there_are_no_magnetic_cells(srv):
    r = _plan(srv, {})
    assert "magnetic" not in r and not any("magnetic" in f for f in r["files"]), r


def test_write_makes_the_studies_and_diamond_as_without_the_rule(srv, ruled):
    B, out = _write(srv, ruled["batch_id"], "ruled")
    decks = sorted(p.relative_to(B / "decks").as_posix() for p in (B / "decks").rglob("*.d12"))
    assert len(decks) == 12, decks
    for stem, ids in (("Fe3O4", ("FM", "AFM-1", "AFM-2")), ("NiO", ("FM", "AFM-1", "AFM-2")),
                      ("NiO_prim", ("FM", "AFM-1", "AFM-2")), ("big", ("FM",))):
        assert (B / "decks" / stem / "magnetic_orderings.json").is_file(), stem
        got = sorted(d.split("/")[1] for d in decks if d.startswith(stem + "/"))
        assert got == sorted(ids), (stem, got)
        assert all(d.split("/")[2].startswith(stem + "_") for d in decks if d.startswith(stem + "/"))
    flat = [d for d in decks if "/" not in d]
    assert sorted(d.split("_")[0] for d in flat) == ["NiO", "diamond"], flat
    cmds = [ln for ln in (B / "commands.sh").read_text().splitlines() if ln.startswith("mace convert")]
    assert cmds and all(ln.split()[2:3 + len(FLAGS)] == ["--batch", *FLAGS] for ln in cmds), cmds
    rec = json.loads((B / "batch.json").read_text())
    assert rec["magnetic"]["rule"] == {**RULE} and rec["magnetic"]["files"] == {}
    saved = {k: v for k, v in json.loads((B / "options" / "template.json").read_text()).items()
             if k.startswith("magnetic_")}
    assert saved == {"magnetic_order": "antiferromagnetic", "magnetic_cell": "2x", "magnetic_with_fm": True,
                     "magnetic_with_nm": False, "magnetic_symprec": 1e-05, "magnetic_pick": "first:2"}
    plain, _ = _write(srv, _plan(srv, {})["batch_id"], "plain")
    dia = [d for d in flat if d.startswith("diamond")]
    assert dia and (B / "decks" / dia[0]).read_bytes() == (plain / "decks" / dia[0]).read_bytes()
    pcmds = [ln for ln in (plain / "commands.sh").read_text().splitlines() if ln.startswith("mace convert")]
    assert pcmds and all(ln.split()[2:5] == ["--batch", "--magnetic-order", "not-set"] for ln in pcmds), pcmds
    assert "magnetic" not in json.loads((plain / "batch.json").read_text())
