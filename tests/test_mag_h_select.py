"""The selection of magnetic orderings and the copy that goes on with them (MAG-SPEC §11.4; round 234):
``mace.properties.rows.select_orderings`` (the one rule) and ``mace database --action orderings --select RULE
--copy-to DIR [--sequence S]`` (``mace.magnetic.select``), run as ``mace_cli`` subprocesses on the example suite's
Quantum ESPRESSO studies (NiO, the CrI3 monolayer) built with the suite's own folder build, with the doctored copies
of tests/test_mag_h_rows.py (its docstring says how each run is made) and these:

(d) ``NiO/AFM-1b/`` as (a) (AFM-1 re-run that ended ferromagnetic) with its final energy set: below FM's own run
    (``dup``), or below every run (``dup_low``);
(e) ``NiO/AFM-2-nm/``: AFM-2 copied with every site moment 0 and its energy below every run: "AFM-2, ended
    nonmagnetic";
(f) on the rule function and the copy, not the suite: a run that ended in an ordered pattern nobody set needs a cell
    of more than two intended sites (on two, a run can only keep its order, flip it, reach FM or lose its moments);
(g) ``NiO/FM-nm/``: FM copied with every moment 0 (FM's own run lost its moment), beside (d) below every run.

An ordering ranks at its own run's energy; a duplicate (a run that reached another listed ordering) is named on its
line and never selected (MAG-SPEC §11.4, as ruled). The case MAG-SPEC §11.4 leaves open (a run reached another
listed ordering's pattern in its cell and that ordering's own run did not keep it) is not selected (the ruling on
that gap), tested on the rule function with runs as ``mace.magnetic.states.counts_as`` reads them.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
import test_mag_h_rows as R

MACE_CLI = REPO_ROOT / "mace_cli"
QE = ("qe/2-dense-3d/NiO/MAGNETIC", "qe/3-slab-2d/CrI3/MAGNETIC")
NIO = REPO_ROOT / "examples" / "suite" / R.QE_NIO
CRI3 = REPO_ROOT / "examples" / "suite" / "qe/3-slab-2d/CrI3/MAGNETIC/CrI3"


def _moments(nio: Path, src: str, folder: str, values, total: str, energy_ry=None):
    """A copy of the QE NiO run ``src`` in ``folder`` with its last moments, total and (optionally) energy set."""
    d = R._copy_run(nio, src, folder)
    out = d / (R.STEM.format(src) + ".pwo")
    text = R._last_block(out.read_text(encoding="utf-8"), values)
    import re
    text = re.sub(r"total magnetization       = +-?[0-9.]+ Bohr mag/cell",
                  f"total magnetization       = {total:>8} Bohr mag/cell", text)
    if energy_ry is not None:
        text = R._final_energy(text, energy_ry)
    out.write_text(text, encoding="utf-8")
    R._point(nio, d, src)


@pytest.fixture(scope="module")
def dbs(tmp_path_factory):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    from mace.core.units import RY_TO_EV
    tmp = tmp_path_factory.mktemp("magh_sel")
    out = {}

    def make(name, doctor=None, studies=QE):
        root = R._copy_studies(tmp / name, studies)
        if doctor:
            doctor(root / R.QE_NIO, R._ry_per_fu(root, "AFM-2", 2))
        out[name] = R.build(root, tmp)
    make("qe")
    make("near", lambda nio, low: R._doctor_c(nio, low + 0.003 / RY_TO_EV))
    # AFM-1 (2 NiO per cell) at +100 meV per NiO: below FM's own +265
    make("dup", lambda nio, low: R._doctor_a(nio, 2 * (low + 0.100 / RY_TO_EV)))
    make("dup_low", lambda nio, low: R._doctor_a(nio, 2 * (low - 0.050 / RY_TO_EV)))
    make("nm", lambda nio, low: _moments(nio, "AFM-2", "AFM-2-nm", [0.0, 0.0, 0.0, 0.0], "0.00",
                                         2 * (low - 0.050 / RY_TO_EV)))

    def fm_lost(nio, low):
        _moments(nio, "FM", "FM-nm", [0.0, 0.0], "0.00")
        R._doctor_a(nio, 2 * (low - 0.050 / RY_TO_EV))
    make("fm_lost", fm_lost)
    make("mixed", studies=R.STUDIES)
    return out


def _sel(db, tmp_path, *args, check=True):
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "database", "--action", "orderings",
                        "--db-path", str(db), *args], cwd=str(tmp_path), env=R._env(tmp_path), capture_output=True,
                       text=True, stdin=subprocess.DEVNULL, timeout=600)
    if check:
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


def test_lowest_copies_each_materials_lowest_and_a_spec(dbs, tmp_path):
    """``--select lowest --sequence OPT,SP``: NiO's AFM-2 and CrI3's FM magnetic CIFs byte for byte, the pointer that
    makes D/NiO.mcif a run of AFM-2, and a spec that MACE's own validator reads and that lists the two files."""
    from mace.magnetic import study
    from mace.workflow import spec
    d = tmp_path / "D"
    p = _sel(dbs["qe"], tmp_path, "--select", "lowest", "--copy-to", str(d), "--sequence", "OPT,SP")
    assert (d / "NiO.mcif").read_bytes() == (NIO / "AFM-2" / "NiO.mcif").read_bytes()
    assert (d / "CrI3.mcif").read_bytes() == (CRI3 / "FM" / "CrI3.mcif").read_bytes()
    assert study.find(d / "NiO.mcif")[1]["id"] == "AFM-2" and study.find(d / "CrI3.mcif")[1]["id"] == "FM"
    raw = json.loads((d / "workflow_spec.json").read_text(encoding="utf-8"))
    assert raw["version"] == 2 and raw["inputs"]["files"] == ["CrI3.mcif", "NiO.mcif"] and raw["sequence"] == ["OPT", "SP"]
    spec.validate_spec(raw, d)
    assert f"Selected 2 orderings of 2 materials into {d}." in p.stdout
    assert f"Next: mace workflow --spec {d / 'workflow_spec.json'}" in p.stdout
    assert (d / "README.txt").is_file()


def test_a_near_degenerate_neighbor_is_a_warning_and_lowest_still_takes_one(dbs, tmp_path):
    d = tmp_path / "D"
    p = _sel(dbs["near"], tmp_path, "--select", "lowest", "--copy-to", str(d))
    assert ("Warning: NiO: FM is within 5 meV per formula unit of the lowest (AFM-2); --select within:5 keeps both"
            in p.stdout + p.stderr)
    assert (d / "NiO.mcif").read_bytes() == (NIO / "AFM-2" / "NiO.mcif").read_bytes()
    assert not (d / "NiO").exists()
    assert "Give --sequence to also write a workflow spec." in p.stdout


def test_within_keeps_both_in_the_study_layout_and_the_spec_names_the_study(dbs, tmp_path):
    """``within:5``: D/NiO/<ID>/NiO.mcif for both and D/NiO/magnetic_orderings.json with those two entries; the spec
    names the study (``inputs.magnetic.studies``, the rule "all" on the first step), lists CrI3's file alone and is
    read by MACE's own validator; no spec ever lists two files of one stem."""
    from mace.workflow import spec
    d = tmp_path / "D"
    p = _sel(dbs["near"], tmp_path, "--select", "within:5", "--copy-to", str(d), "--sequence", "OPT,SP")
    for oid in ("AFM-2", "FM"):
        assert (d / "NiO" / oid / "NiO.mcif").read_bytes() == (NIO / oid / "NiO.mcif").read_bytes()
    st = json.loads((d / "NiO" / "magnetic_orderings.json").read_text(encoding="utf-8"))
    assert sorted(o["id"] for o in st["orderings"]) == ["AFM-2", "FM"]
    raw = json.loads((d / "workflow_spec.json").read_text(encoding="utf-8"))
    assert raw["version"] == 2 and raw["sequence"] == ["OPT", "SP"]
    assert raw["inputs"]["magnetic"]["studies"] == ["NiO/magnetic_orderings.json"]
    assert raw["steps"]["OPT_1"]["magnetic_choice"] == {"rule": "all"}
    assert raw["inputs"]["files"] == ["CrI3.mcif"]
    assert len({Path(f).stem for f in raw["inputs"]["files"]}) == len(raw["inputs"]["files"])
    spec.validate_spec(raw, d)
    assert f"Selected 3 orderings of 2 materials into {d}." in p.stdout
    assert f"Next: mace workflow --spec {d / 'workflow_spec.json'}" in p.stdout
    assert "run each folder as its own workflow" not in p.stdout


def test_with_the_study_form_the_spec_names_the_study(dbs, tmp_path, monkeypatch):
    """With ``spec.MAGNETIC_INPUTS`` true (a MACE whose spec reads studies), the same selection writes a spec with
    ``inputs.magnetic.studies``, the rule "all" on the first step and no NiO file in ``inputs.files``; it is handed
    to ``validate_spec`` before it is written (recorded here: this version's validator does not read the study
    form)."""
    import sqlite3
    from mace.magnetic import select
    from mace.workflow import spec
    seen = []
    monkeypatch.setattr(spec, "MAGNETIC_INPUTS", True, raising=False)
    monkeypatch.setattr(spec, "validate_spec", lambda raw, base: seen.append((raw, Path(base))) or raw)
    d = tmp_path / "D"
    with sqlite3.connect(str(dbs["near"])) as conn:
        got = select.copy(conn, ["CrI3", "NiO"], "within:5", d, sequence=["OPT", "SP"])
    raw = json.loads((d / "workflow_spec.json").read_text(encoding="utf-8"))
    assert seen and seen[0][0] == raw and seen[0][1] == d
    assert raw["inputs"]["magnetic"]["studies"] == ["NiO/magnetic_orderings.json"]
    assert raw["steps"]["OPT_1"]["magnetic_choice"] == {"rule": "all"}
    assert raw["inputs"]["files"] == ["CrI3.mcif"]
    assert len({Path(f).stem for f in raw["inputs"]["files"]}) == len(raw["inputs"]["files"])
    assert got["spec"] == str(d / "workflow_spec.json")


def test_a_duplicate_ranks_nowhere_and_says_so(dbs, tmp_path):
    """(d): AFM-1 ended ferromagnetic at +100 meV, below FM's own run (+265): a duplicate of FM, named with both
    energies, never selected; FM ranks at its own energy and ``lowest`` takes AFM-2."""
    d = tmp_path / "D"
    p = _sel(dbs["dup"], tmp_path, "--select", "lowest", "--copy-to", str(d))
    assert "NiO: AFM-1 reached the state of FM from another start at +100 meV per formula unit, below FM's own run " \
           "at +265.3 meV per formula unit: look at both; FM stands with its own run" in p.stdout
    assert (d / "NiO.mcif").read_bytes() == (NIO / "AFM-2" / "NiO.mcif").read_bytes()
    all_ = _sel(dbs["dup"], tmp_path, "--select", "all", "--copy-to", str(tmp_path / "A"))
    picked = json.loads((tmp_path / "A" / "NiO" / "magnetic_orderings.json").read_text(encoding="utf-8"))
    # the nonmagnetic calculation is selected and has no magnetic CIF: said, not copied
    assert sorted(o["id"] for o in picked["orderings"]) == ["AFM-2", "FM"], all_.stdout
    assert "NiO: NM is the nonmagnetic calculation: it has no magnetic CIF to copy" in all_.stdout


def test_a_duplicate_that_is_the_lowest_is_left_out_with_a_line(dbs, tmp_path):
    d = tmp_path / "D"
    p = _sel(dbs["dup_low"], tmp_path, "--select", "lowest", "--copy-to", str(d))
    assert "NiO: the lowest energy is AFM-1, ended ferromagnetic; not selected. Next: AFM-2." in p.stdout
    assert (d / "NiO.mcif").read_bytes() == (NIO / "AFM-2" / "NiO.mcif").read_bytes()


def test_a_run_that_ended_nonmagnetic_counts_as_the_nm_state(dbs, tmp_path, monkeypatch):
    """(e): "AFM-2, ended nonmagnetic" with the study's NM run present is a duplicate of NM (NM ranks at its own
    energy); with ``states.ALL_ORDERINGS_LOSE`` "stop" it is a changed run: not selected either; in both the next
    candidate is taken (FM)."""
    import sqlite3
    from mace.magnetic import states
    from mace.properties import rows
    d = tmp_path / "D"
    p = _sel(dbs["nm"], tmp_path, "--select", "lowest", "--copy-to", str(d))
    assert "NiO: the lowest energy is AFM-2, ended nonmagnetic; not selected. Next: FM." in p.stdout
    assert (d / "NiO.mcif").read_bytes() == (NIO / "FM" / "NiO.mcif").read_bytes()
    with sqlite3.connect(str(dbs["nm"])) as conn:
        doc = rows.orderings(conn, "NiO")
    afm2 = next(r for r in doc["groups"][0]["rows"] if r["ordering"] == "AFM-2")
    assert afm2["counts_as"] == {"kind": "duplicate", "as": "NM", "label": "AFM-2, ended nonmagnetic"}
    monkeypatch.setattr(states, "ALL_ORDERINGS_LOSE", "stop")
    with sqlite3.connect(str(dbs["nm"])) as conn:
        doc = rows.orderings(conn, "NiO")
    got = rows.select_orderings(doc, "lowest")
    assert [x["ordering"] for x in got["selected"]] == ["FM"]
    assert any("AFM-2, ended nonmagnetic in a pattern that was not set; not selected" in x for x in got["lines"]), got


def test_an_unlisted_pattern_is_not_selected_unless_asked(tmp_path, monkeypatch):
    """(f): on a cell of four intended sites, AFM-1 (up, down, up, down) ended three up and one down, a pattern no
    ordering of the study set (ferrimagnetic): the lowest run, not selected, its line, the next one taken; with
    ``include_changed`` it is selected with the signs it reached, and ``mace.magnetic.select.copy`` writes its
    magnetic CIF with those signs. Runs as ``counts_as`` reads them."""
    import sqlite3
    from mace.magnetic import select, states
    from mace.properties import rows
    from mace.utils import mcif

    def run(oid, intended, moments, de):
        got = states.reached(moments, intended)
        return {"id": oid, "order": "antiferromagnetic", "status": "completed", "kept": got["kept"],
                "state": got["state"], "intended": intended, "reached": got["signs"], "multiple": 1,
                "fingerprint": oid, "de": de}
    runs = [run("AFM-1", [1, -1, 1, -1], [3.0, 3.0, 3.0, -3.0], 0.0),
            run("AFM-2", [1, 1, -1, -1], [3.0, 3.0, -3.0, -3.0], 20.0),
            run("FM", [1, 1, 1, 1], [3.0, 3.0, 3.0, 3.0], 50.0)]
    for r in runs:
        r["counts_as"] = states.counts_as(r, runs)
    assert runs[0]["counts_as"] == {"kind": "changed", "as": None,
                                    "label": "AFM-1, ended ferrimagnetic in a pattern that was not set"}
    doc = {"material_id": "X", "ended": [], "groups": [{"caption": "c", "rows": [
        {"calc_id": r["id"] + "_c", "ordering": r["id"], "label": r["id"], "de_mev": r["de"],
         "counts_as": r["counts_as"], "reached": r["reached"]} for r in runs]}]}
    got = rows.select_orderings(doc, "lowest")
    assert [x["ordering"] for x in got["selected"]] == ["AFM-2"]
    assert ("X: the lowest energy is AFM-1, ended ferrimagnetic in a pattern that was not set; not selected. "
            "Next: AFM-2.") in got["lines"]
    got = rows.select_orderings(doc, "lowest", include_changed=True)
    assert [(x["ordering"], x["kind"], x["signs"]) for x in got["selected"]] == [("AFM-1", "changed", [1, 1, 1, -1])]
    # the copy: a study of the four orderings' magnetic CIFs (four Fe sites of one cell)
    study = tmp_path / "study"
    cellpar, symbols = (4.0, 4.0, 8.0, 90.0, 90.0, 90.0), ["Fe"] * 4
    fractions = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.0, 0.0, 0.5), (0.5, 0.5, 0.5)]
    for r in runs:
        (study / r["id"]).mkdir(parents=True)
        mcif.write_mcif(study / r["id"] / "X.mcif", cellpar, symbols, fractions, ["Fe1", "Fe2", "Fe3", "Fe4"],
                        [3.0 * s for s in r["intended"]])
    (study / "magnetic_orderings.json").write_text(json.dumps({"study": "X-study", "orderings": [
        {"id": r["id"], "class": r["order"], "structure": f"{r['id']}/X.mcif", "fingerprint": r["id"],
         "multiple": 1} for r in runs]}), encoding="utf-8")
    monkeypatch.setattr(rows, "orderings", lambda conn, mid: doc)
    monkeypatch.setattr(select, "_input_of", lambda conn, calc_id: study / calc_id[:-2] / "X.d12")
    monkeypatch.setattr(select, "_study_file", lambda inp: study / "magnetic_orderings.json")
    with sqlite3.connect(":memory:") as conn:
        select.copy(conn, ["X"], "lowest", tmp_path / "D")
        select.copy(conn, ["X"], "lowest", tmp_path / "E", include_changed=True)
    assert (tmp_path / "D" / "X.mcif").read_bytes() == (study / "AFM-2" / "X.mcif").read_bytes()
    cell = mcif.read_mcif(tmp_path / "E" / "X.mcif")
    assert [(m > 0) - (m < 0) for m in cell.moments] == [1, 1, 1, -1], cell.moments
    pointer = json.loads((tmp_path / "E" / "magnetic_ordering.json").read_text(encoding="utf-8"))
    assert pointer["inputs"]["X.mcif"]["id"] == "AFM-1" and pointer["inputs"]["X.mcif"]["reached"] == [1, 1, 1, -1]


def test_an_ordering_whose_own_run_changed_is_reached_from_another_start(dbs, tmp_path):
    """(g): FM's own run lost its moment (a duplicate of NM); AFM-1 ended ferromagnetic below every run. MAG-SPEC
    §11.4: a run that ended ferromagnetic counts as the FM state, "a duplicate of the study's FM or NM run when
    there is one, else selectable under the label of what it reached ... its magnetic CIF being the ordering's
    own": "AFM-1, ended ferromagnetic" is selected and AFM-1's own magnetic CIF is written."""
    d = tmp_path / "D"
    p = _sel(dbs["fm_lost"], tmp_path, "--select", "lowest", "--copy-to", str(d))
    assert (d / "NiO.mcif").read_bytes() == (NIO / "AFM-1" / "NiO.mcif").read_bytes(), p.stdout
    assert "Selected 1 ordering of 1 material" not in p.stdout          # CrI3 is selected too
    assert "Selected 2 orderings of 2 materials" in p.stdout


def test_the_gap_case_is_not_selected_and_said(monkeypatch):
    """The ruling on the gap of MAG-SPEC §11.4: a run that reached another listed ordering's pattern in its cell
    (not FM or NM) while that ordering's own run did not keep it is not selected, its line says so; when it is the
    lowest, the line naming what is taken says a lower run was left out and why. Runs as ``counts_as`` reads them
    (one cell: four atoms, a 2x multiple)."""
    from mace.magnetic import states
    from mace.properties import rows

    def run(oid, intended, reached, kept, state, de):
        return {"id": oid, "order": "antiferromagnetic", "status": "completed", "kept": kept, "state": state,
                "intended": intended, "reached": reached, "multiple": 2, "fingerprint": oid, "de": de}
    runs = [run("AFM-1", [0, 0, 1, -1], [0, 0, 1, 1], False, "antiferromagnetic", 0.0),     # reached AFM-3's
            run("AFM-2", [1, -1, 0, 0], [1, -1, 0, 0], True, "antiferromagnetic", 10.0),
            run("AFM-3", [0, 0, 1, 1], [0, 0, 1, -1], False, "antiferromagnetic", 40.0)]      # reached AFM-1's
    for r in runs:
        r["counts_as"] = states.counts_as(r, runs)
    assert runs[0]["counts_as"] == {"kind": "end_state", "as": "AFM-3", "label": "AFM-1, reached AFM-3's pattern"}
    doc = {"material_id": "X", "ended": [], "groups": [{"caption": "c", "rows": [
        {"calc_id": r["id"] + "_c", "ordering": r["id"], "label": r["id"], "de_mev": r["de"],
         "counts_as": r["counts_as"], "reached": r["reached"]} for r in runs]}]}
    got = rows.select_orderings(doc, "lowest")
    assert [x["ordering"] for x in got["selected"]] == ["AFM-2"]
    assert "X: AFM-1, reached AFM-3's pattern, and AFM-3's own run did not keep it: not selected" in got["lines"]
    assert "X: the lowest energy is AFM-1, reached AFM-3's pattern; not selected. Next: AFM-2." in got["lines"]
    assert runs[2]["counts_as"]["kind"] == "end_state" and runs[2]["counts_as"]["as"] == "AFM-1"
    assert [x["ordering"] for x in rows.select_orderings(doc, "all")["selected"]] == ["AFM-2"]


def test_mixed_codes_are_not_compared_and_a_full_folder_is_refused(dbs, tmp_path):
    d = tmp_path / "D"
    p = _sel(dbs["mixed"], tmp_path, "--select", "lowest", "--copy-to", str(d))
    assert "NiO: 3 runs at CRYSTAL · HSESOL3C · SP and 4 at Quantum ESPRESSO · PBE · PseudoDojo NC SR PBE v0.4.1 · SP: " \
           "not compared" in p.stdout
    assert "CrI3: 2 runs at CRYSTAL · PBESOL03C · SP and 2 at Quantum ESPRESSO · PBE · PseudoDojo NC SR PBE v0.4.1 · " \
           "SP: not compared" in p.stdout
    assert not (d / "NiO.mcif").exists() and not (d / "CrI3.mcif").exists()
    full = tmp_path / "full"
    full.mkdir()
    (full / "x.txt").write_text("x", encoding="utf-8")
    p = _sel(dbs["qe"], tmp_path, "--select", "lowest", "--copy-to", str(full), check=False)
    assert p.returncode == 2 and f"mace database: {full} is not empty: give an empty or new folder" in p.stderr
    assert sorted(x.name for x in full.iterdir()) == ["x.txt"]


def test_the_spec_plans_each_material_and_the_deck_carries_the_ordering(dbs, tmp_path):
    """``mace workflow --spec D/workflow_spec.json --write-plan`` plans the sequence for both copied files; the first
    step's deck, written from D/NiO.mcif by the converter the workflow runs (CRYSTAL, the suite's options), carries
    the ordering's starting spins: ATOMSPIN with the two Ni opposite (AFM-2)."""
    import shutil
    d = tmp_path / "D"
    _sel(dbs["qe"], tmp_path, "--select", "lowest", "--copy-to", str(d), "--sequence", "OPT,SP")
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--spec", str(d / "workflow_spec.json"),
                        "--write-plan", "--json", "--work-dir", str(tmp_path / "work")], cwd=str(tmp_path),
                       env=R._env(tmp_path), capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    plan = json.loads(Path(json.loads(p.stdout)["plan_file"]).read_text(encoding="utf-8"))
    assert plan["workflow_sequence"] == ["OPT", "SP"]
    text = json.dumps(plan)
    assert "NiO.mcif" in text and "CrI3.mcif" in text
    e = tmp_path / "E"
    e.mkdir()
    shutil.copy2(d / "NiO.mcif", e / "NiO.mcif")
    shutil.copy2(REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "NiO" / "MAGNETIC" / "cif2d12_options.json",
                 e / "cif2d12_options.json")
    q = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--batch"], cwd=str(e),
                       env=R._env(tmp_path), capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600)
    assert q.returncode == 0, q.stdout[-3000:] + q.stderr[-3000:]
    deck = next(e.rglob("*.d12")).read_text(encoding="utf-8").splitlines()
    at = deck.index("ATOMSPIN")
    n = int(deck[at + 1].split()[0])
    pairs = " ".join(deck[at + 1:at + 2 + n]).split()[1:]
    spins = [int(x) for x in pairs[1::2]][:n]
    assert sorted(set(spins)) == [-1, 1], deck[at:at + 2 + n]
