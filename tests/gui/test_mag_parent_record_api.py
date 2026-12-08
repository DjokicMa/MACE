"""Write decks now and the parent record of the decks of a magnetic study, through the real ``mace gui`` server's
API (no browser).

A deck written from a finished run of one of a study's orderings (the follow-up, opt2d12) is written beside that run,
in the ordering's folder, and keeps its parent's record there (``<deck stem>.handoff/handoff.json``, naming the run's
output from the deck's folder) as a plain deck does; written again over the same deck, its record still names that
run. A study written from a structure (mace convert with a magnetic order) has no parent run: none of its decks has a
record, as a plain deck written from a structure has none, and no private folder is left behind.

Inputs: the example suite's CRYSTAL NiO study (``examples/suite/2-dense-3d/NiO/MAGNETIC/NiO``: the study file and,
per ordering, its magnetic CIF, deck and finished single point) and the NiO cell of the Magnetic order form's tests.
"""
import hashlib
import json
import lzma
import os
import shutil
from pathlib import Path

import pytest

import guiharness as H
import submit_util as SU

pytestmark = H.needs_ase
pytest.importorskip("spglib")

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDY = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "NiO" / "MAGNETIC" / "NiO"
STEM = "NiO_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP"
RECORD = "handoff.json"
NIO_CIF = """data_NiO
_cell_length_a 4.17
_cell_length_b 4.17
_cell_length_c 4.17
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F m -3 m'
_symmetry_Int_Tables_number 225
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ni1 Ni 0 0 0
O1 O 0.5 0.5 0.5
"""
AFM = {"magnetic.order": "antiferromagnetic", "magnetic.cell": "2x", "magnetic.pick": ["AFM-1", "AFM-2"]}


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mag_records")
    s = SU.Served(tmp, MACE_SITE_CONFIG="none")
    try:
        shutil.copytree(STUDY, s.root / "NiO")
        for xz in sorted((s.root / "NiO").rglob("*.xz")):
            xz.with_suffix("").write_bytes(lzma.decompress(xz.read_bytes()))
            xz.unlink()
        (s.root / "NiO.cif").write_text(NIO_CIF)
        yield s
    finally:
        s.stop()


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(srv, rel, calc, answers=None, **save):
    body = {"source": {"path": rel}, "calc_type": calc, "wait": 300}
    if answers is not None:
        body.update(answers=answers, host="setup")
    st, _, r = srv.req("api/setup/run", body)
    assert st == 200 and r.get("json_text") and not r.get("save_blocked"), r
    st, s = srv.task_result(srv.req("api/setup/save", {"source": {"path": rel}, "calc_type": calc,
                                                       "json_text": r["json_text"], "write_decks": True, "wait": 1,
                                                       **save}), timeout=600)
    assert st == 200 and s["code"] == 0, s
    return s


def _stages(folder: Path) -> list:
    return [p for p in Path(folder).rglob("*") if p.name.startswith(".mace-decks-")]


def test_a_follow_up_of_an_orderings_run_keeps_its_record_beside_it(srv):
    folder = srv.root / "NiO" / "AFM-1"
    out = folder / (STEM + ".out")
    assert out.is_file() and (folder / (STEM + ".d12")).is_file(), sorted(p.name for p in folder.iterdir())
    for k in range(2):                              # written, then written again over the same deck
        s = _write(srv, f"NiO/AFM-1/{STEM}.out", "SP", overwrite=bool(k))
        decks = [srv.root / w for w in s["written"] if w.endswith(".d12")]
        assert len(decks) == 1 and decks[0].parent == folder, s["written"]
        rec = decks[0].parent / (decks[0].stem + ".handoff") / RECORD
        assert rec.is_file(), sorted(p.name for p in folder.iterdir())
        parent = json.loads(rec.read_text(encoding="utf-8"))["parent"]
        assert parent["path"] == out.name and parent["sha256"] == _sha(out), parent
        assert os.path.realpath(str(folder / parent["path"])) == os.path.realpath(str(out))
        assert not _stages(srv.root / "NiO"), _stages(srv.root / "NiO")


def test_a_follow_up_of_an_orderings_run_names_its_study_and_parent_from_its_folder(srv):
    """The ordering's pointer beside the follow-up names the study file and the parent deck from the deck's own
    folder (the private folder the CLI wrote in is one level deeper): both paths resolve to those files."""
    folder = srv.root / "NiO" / "AFM-2"
    s = _write(srv, f"NiO/AFM-2/{STEM}.out", "SP")
    decks = [srv.root / w for w in s["written"] if w.endswith(".d12")]
    assert len(decks) == 1 and decks[0].parent == folder, s["written"]
    entry = json.loads((folder / "magnetic_ordering.json").read_text(encoding="utf-8"))["inputs"][decks[0].name]
    assert entry["id"] == "AFM-2", entry
    assert os.path.realpath(str(folder / entry["study_file"])) == os.path.realpath(
        str(srv.root / "NiO" / "magnetic_orderings.json")), entry
    assert os.path.realpath(str(folder / entry["carried_from"])) == os.path.realpath(str(folder / (STEM + ".d12"))), entry


def test_a_study_written_from_a_structure_has_no_record(srv):
    s = _write(srv, "NiO.cif", "OPT", answers=dict(AFM), layout="own")
    assert "--magnetic-order antiferromagnetic" in s["command"], s["command"]
    decks = [srv.root / w for w in s["written"] if w.endswith(".d12")]
    assert len(decks) >= 2, s["written"]
    top = Path(os.path.commonpath([str(d) for d in decks])).parent
    assert not [p for p in top.rglob("*") if p.name.endswith(".handoff")], sorted(str(p) for p in top.rglob("*"))
    assert not _stages(top), _stages(top)
