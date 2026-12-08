"""Batch Setup's names through the real `mace gui` API (round 246 answer 5; PLAN-NAMES N-31, N-33).

* A structure batch (cif2d12, another code's CIFs) names each deck by its material: files that share a name
  get their folder after it (``NiO-slab``, ``NiO_A``), and each deck reads back as its run name, so `mace submit
  --track` records six materials, never ``slab``, ``bulk`` or ``pbe``.
* A follow-up batch keeps the parent's file name as the key: ``NiO_opt.out`` and ``NiO_sp.out`` of one folder keep
  their decks' names; ``A/NiO.out`` and ``B/NiO.out`` are written as ``NiO_A`` and ``NiO_B`` and recorded under the
  materials of their parents.
* A batch without a repeated name writes what `mace convert` writes for the same files.
* Overwrite into a batch folder an earlier MACE wrote (its batch.json has no ``names``) is refused, nothing written.
* A name typed in the Preview is checked by the same rule (``batch/plan`` with ``runs_as`` alone).
* A workflow plan grays only the output of its own deck (by path), never another file of that stem.

The follow-up cases copy real outputs from the read-only corpus (test/) at run time and skip without it."""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import submit_util as SU
from conftest import TEST_DATA

pytest.importorskip("ase")          # mace convert and the follow-ups read structures with ase

sys.path.insert(0, str(SU.REPO))
from mace.database.materials import create_material_id_from_file  # noqa: E402

EX = SU.H.EXAMPLES / "structures"
SIX = {"slab/NiO": "NaCl", "bulk/NiO": "LiF", "pbe/NiO": "MgO", "hse/NiO": "diamond", "pbe/MgO": "Si", "hse/MgO": "MgO"}
RUNS_AS = {"t1/hse/MgO.cif": "MgO-hse", "t1/pbe/MgO.cif": "MgO-pbe", "t1/bulk/NiO.cif": "NiO-bulk",
           "t1/hse/NiO.cif": "NiO-hse", "t1/pbe/NiO.cif": "NiO-pbe", "t1/slab/NiO.cif": "NiO-slab"}
OLD = Path(__file__).resolve().parents[1] / "data" / "names" / "batch_old"
EARLIER = "this batch folder was written by an earlier MACE; write the new batch into a new folder"
PARENT = "OPT/1_dia_opt_rev1"


def _corpus():
    if not (TEST_DATA / "OPT").is_dir():
        pytest.skip("test/ data corpus not present")


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp("names_batch"))
    for k, v in SIX.items():
        (s.root / "t1" / k).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(EX / f"{v}.cif", s.root / "t1" / f"{k}.cif")
    yield s
    s.stop()


def _plan(s, folder, files, calc, **kw):
    st, r = s.task_result(s.req("api/batch/plan", {"folder": folder, "files": files, "calc": calc, "template_answers": {},
                                                    "overrides": {}, "wait": 1, **kw}), timeout=900)
    assert st == 200, r
    return r


def _write(s, bid, name, overwrite=False):
    r = s.req("api/batch/write", {"batch_id": bid, "wait": 1, "name": name, "overwrite": overwrite})
    if r[0] in (400, 403, 409):
        return r[0], r[2]
    return s.task_result(r, timeout=900)


def _submit(s, cwd, target):
    """`mace submit TARGET --track` typed in ``cwd`` (the fake SLURM first on PATH); the tracked database there."""
    env = {k: v for k, v in os.environ.items() if k not in ("MACE_HOME", "PYTHONPATH", "COLORTERM", "TERM", "NO_COLOR")}
    env.update(SU.fake_env(s.fake, s.tmp))
    p = subprocess.run([sys.executable, str(SU.MACE_CLI), "--no-banner", "submit", target, "--track"], cwd=str(cwd),
                       env=env, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    con = sqlite3.connect(str(Path(cwd) / "materials.db"))
    try:
        return {Path(i).name: m for m, i in con.execute("SELECT material_id, input_file FROM calculations")}
    finally:
        con.close()


def _record(folder, parents):
    """The parents recorded as finished OPT runs of the given materials in ``folder``'s materials.db."""
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(folder / "materials.db"))
    for out, material in parents:
        if not db.get_material(material):
            db.create_material(material_id=material, formula="C2", source_type="d12", source_file=str(out.with_suffix(".d12")))
        c = db.create_calculation(material_id=material, calc_type="OPT", input_file=str(out.with_suffix(".d12")),
                                  work_dir=str(out.parent))
        db.update_calculation_status(c, "completed", output_file=str(out))


def _parents(folder, names):
    _corpus()
    for n in names:
        (folder / n).parent.mkdir(parents=True, exist_ok=True)
        for ext in (".out", ".d12", ".f9"):
            shutil.copy2(TEST_DATA / f"{PARENT}{ext}", (folder / n).with_suffix(ext))


def test_six_cifs_run_as_their_folders_and_are_six_materials(srv):
    r = _plan(srv, "t1", sorted(RUNS_AS), "OPT")
    by = {f["rel"]: f for f in r["files"]}
    assert {k: f.get("runs_as") for k, f in by.items()} == RUNS_AS, r["files"]
    assert by["t1/slab/NiO.cif"]["why"] == "4 files are named NiO: each gets its folder"
    assert by["t1/pbe/MgO.cif"]["why"] == "2 files are named MgO: each gets its folder"
    st, out = _write(srv, r["batch_id"], "batch_six")
    assert st == 200 and out["code"] == 0, out
    B = srv.root / out["folder_rel"]
    decks = sorted(p.name for p in (B / "decks").glob("*.d12"))
    assert sorted(create_material_id_from_file(d) for d in decks) == sorted(RUNS_AS.values()), decks
    for rel, deck in out["parents"].items():
        assert Path(deck).name.startswith(RUNS_AS[rel] + "_"), (rel, deck)
        assert Path(deck).name == by[rel]["deck_as"]
    assert sorted(p.name for p in (B / "inputs" / "g1").iterdir()) == sorted(f"{v}.cif" for v in RUNS_AS.values())
    names = {x["file"]: x["runs_as"] for x in json.loads((B / "batch.json").read_text())["names"]}
    assert names == RUNS_AS
    assert sorted(set(_submit(srv, B, "decks").values())) == sorted(RUNS_AS.values())


def test_two_cifs_named_alike_but_for_case(srv):
    for sub, v in (("a", "MgO"), ("b", "NaCl")):
        (srv.root / "t2" / sub).mkdir(parents=True)
    shutil.copy2(EX / "MgO.cif", srv.root / "t2" / "a" / "nio.cif")
    shutil.copy2(EX / "NaCl.cif", srv.root / "t2" / "b" / "NiO.cif")
    r = _plan(srv, "t2", ["t2/a/nio.cif", "t2/b/NiO.cif"], "OPT")
    runs = [f["runs_as"] for f in r["files"]]
    assert len({x.casefold() for x in runs}) == 2, runs
    st, out = _write(srv, r["batch_id"], "batch_case")
    assert st == 200 and out["code"] == 0, out
    decks = [Path(d).name for d in out["parents"].values()]
    assert len({d.casefold() for d in decks}) == 2, decks


def test_followups_of_one_folder_keep_their_names_and_are_one_material(srv):
    d = srv.root / "t3"
    _parents(d, ["NiO_opt", "NiO_sp"])
    _record(d, [(d / "NiO_opt.out", "NiO"), (d / "NiO_sp.out", "NiO")])
    r = _plan(srv, "t3", ["t3/NiO_opt.out", "t3/NiO_sp.out"], "SP")
    assert all("runs_as" not in f for f in r["files"]), r["files"]
    st, out = _write(srv, r["batch_id"], "batch_t3")
    assert st == 200 and out["code"] == 0, out
    assert sorted(Path(x).name for x in out["written"]) == ["NiO_opt_sp_B3LYP-D3_optimized.d12",
                                                           "NiO_sp_sp_B3LYP-D3_optimized.d12"]
    assert not [c for c in out["commands"] if c.startswith("mv ")]
    assert set(_submit(srv, d, "batch_t3/decks").values()) == {"NiO"}


def test_followups_in_two_folders_join_their_parents_materials(srv):
    d = srv.root / "t4"
    _parents(d, ["A/NiO", "B/NiO"])
    _record(d, [(d / "A" / "NiO.out", "NiO"), (d / "B" / "NiO.out", "NiO_B")])
    r = _plan(srv, "t4", ["t4/A/NiO.out", "t4/B/NiO.out"], "SP")
    assert {f["rel"]: f["runs_as"] for f in r["files"]} == {"t4/A/NiO.out": "NiO_A", "t4/B/NiO.out": "NiO_B"}
    st, out = _write(srv, r["batch_id"], "batch_fu")
    assert st == 200 and out["code"] == 0, out
    decks = sorted(Path(x).name for x in out["written"] if x.endswith(".d12"))
    assert decks == ["NiO_A_sp_B3LYP-D3_optimized.d12", "NiO_B_sp_B3LYP-D3_optimized.d12"], out["written"]
    got = _submit(srv, d, "batch_fu/decks")
    assert {k: v for k, v in got.items() if k in decks} == {decks[0]: "NiO", decks[1]: "NiO_B"}, got


def test_two_same_named_cifs_of_another_code_write_two_inputs(srv):
    for sub, v in (("A", "MgO"), ("B", "NaCl")):
        (srv.root / "t5" / sub).mkdir(parents=True)
        shutil.copy2(EX / f"{v}.cif", srv.root / "t5" / sub / "NiO.cif")
    r = _plan(srv, "t5", ["t5/A/NiO.cif", "t5/B/NiO.cif"], "SP", code="qe", selection={}, values={})
    assert all(f["status"] == "ok" for f in r["files"]), r["files"]
    assert {f["rel"]: f["runs_as"] for f in r["files"]} == {"t5/A/NiO.cif": "NiO_A", "t5/B/NiO.cif": "NiO_B"}
    st, out = _write(srv, r["batch_id"], "batch_qe")
    assert st == 200 and out["code"] == 0, out
    assert sorted(Path(x).name.split("_dft_")[0] for x in out["inputs"]) == ["NiO_A", "NiO_B"], out["inputs"]
    assert len(out["commands"]) == 1


def test_a_batch_without_repeated_names_writes_what_mace_convert_writes(srv, tmp_path):
    d = srv.root / "t6"
    d.mkdir()
    for v in ("MgO", "NaCl"):
        shutil.copy2(EX / f"{v}.cif", d)
    r = _plan(srv, "t6", ["t6/MgO.cif", "t6/NaCl.cif"], "OPT")
    assert all("runs_as" not in f for f in r["files"]), r["files"]
    st, out = _write(srv, r["batch_id"], "batch_plain")
    assert st == 200 and out["code"] == 0, out
    B = srv.root / out["folder_rel"]
    assert sorted(p.name for p in (B / "inputs" / "g1").iterdir()) == ["MgO.cif", "NaCl.cif"]
    m = tmp_path / "manual"
    shutil.copytree(d, m / "cifs", ignore=shutil.ignore_patterns("batch_*"))
    p = subprocess.run([sys.executable, str(SU.MACE_CLI), "--no-banner", "convert", "--batch", "--options_file",
                        str(B / "options" / "g1_options.json"), "--cif_dir", "cifs", "--output_dir", "o"], cwd=m,
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-2000:]
    made = {x.name: x.read_bytes() for x in (B / "decks").glob("*.d12")}
    assert made == {x.name: x.read_bytes() for x in (m / "o").glob("*.d12")}


def test_overwrite_into_a_batch_folder_of_an_earlier_mace_is_refused(srv):
    d = srv.root / "t7"
    d.mkdir()
    shutil.copy2(EX / "MgO.cif", d)
    shutil.copytree(OLD, d / "batch_old")
    before = {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}
    r = _plan(srv, "t7", ["t7/MgO.cif"], "OPT")
    st, res = _write(srv, r["batch_id"], "batch_old", overwrite=True)
    assert st != 200 and EARLIER in json.dumps(res), res
    assert {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()} == before
    st, out = _write(srv, r["batch_id"], "batch_new")
    assert st == 200 and out["code"] == 0, out
    st, out = _write(srv, r["batch_id"], "batch_new", overwrite=True)     # a folder this MACE wrote: replaced
    assert st == 200 and out["backups"], out


def test_a_name_typed_in_the_preview_is_checked(srv):
    r = _plan(srv, "t1", sorted(RUNS_AS), "OPT")
    bid = r["batch_id"]
    st, _, res = srv.req("api/batch/plan", {"batch_id": bid, "runs_as": {"t1/slab/NiO.cif": "NiO_slab"}})
    assert st == 200, res
    by = {f["rel"]: f for f in res["files"]}
    assert by["t1/slab/NiO.cif"]["refused"] == 'the name "NiO_slab" would be read as the material "NiO"; choose another'
    st, res = _write(srv, bid, "batch_typed_bad")
    assert st != 200 and "NiO_slab" in json.dumps(res), res
    assert not (srv.root / "t1" / "batch_typed_bad").exists()
    st, _, res = srv.req("api/batch/plan", {"batch_id": bid, "runs_as": {"t1/slab/NiO.cif": "NiO-film"}})
    by = {f["rel"]: f for f in res["files"]}
    assert st == 200 and by["t1/slab/NiO.cif"]["runs_as"] == "NiO-film" and not by["t1/slab/NiO.cif"].get("refused"), res
    assert by["t1/slab/NiO.cif"]["why"] == "named by you"
    st, out = _write(srv, bid, "batch_typed")
    assert st == 200 and out["code"] == 0, out
    assert Path(out["parents"]["t1/slab/NiO.cif"]).name.startswith("NiO-film_")


def test_a_workflow_plan_grays_only_its_own_deck(srv):
    d = srv.root / "t8"
    _parents(d, ["runs/NiO", "other/NiO"])
    (d / "workflow_configs").mkdir()
    (d / "workflow_configs" / "workflow_plan_20260101_000000_abcd.json").write_text(json.dumps({
        "workflow_id": "workflow_20260101_000000_abcd", "workflow_sequence": ["OPT", "SP"], "input_type": "d12",
        "input_directory": str(d / "other"), "input_files": {"d12": [str(d / "other" / "NiO.d12")], "cif": []}}))
    st, r = srv.task_result(srv.req("api/batch/scan", {"folder": "t8", "filter": "followup", "followup_type": "SP",
                                                       "recursive": True, "wait": 60}))
    assert st == 200, r
    rows = {x["rel"]: x for x in r["rows"]}
    assert rows["t8/runs/NiO.out"]["eligible"], rows["t8/runs/NiO.out"]
    assert rows["t8/other/NiO.out"]["why_not"] == "Workflow workflow_20260101_000000_abcd will run SP next"


def test_two_parents_of_one_stem_in_one_folder_are_named_apart(tmp_path):
    from mace.gui import batch
    n = batch.Names(tmp_path, "opt2d12", ["x.out", "x.log"])
    assert {r: n.rename(r, "x_sp.d12") for r in ("x.out", "x.log")} == {"x.out": "x_out_sp.d12", "x.log": "x_log_sp.d12"}
