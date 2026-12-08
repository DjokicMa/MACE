"""The workflow engine's CRYSTAL steps record the parent run each deck is written from: ``<deck stem>.handoff/
handoff.json`` beside the step's deck names the source row's output from the step folder (its sha256, the source's
calc id), and the step's row stores that parent as its edge when it is made.

The engine runs as ``tests/test_guessp_engine_chain.py`` drives it (the opt2d12 run in its isolated folder stood in
by the deck it writes, the job script and SLURM stubbed), on a real ``materials.db`` whose parent rows are the
example suite's hBN outputs registered by a folder build through ``mace_cli``. HOME and the XDG folders are inside
each test's own folder.
"""
import json
import lzma
import os
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_uxr2_LINB_record as R  # noqa: E402

WF_ID = "workflow_20261204_040000"
HBN = "3-slab-2d/hBN"
SPOLBP = R.REPO_ROOT / "examples" / "suite" / HBN / "SPOLBP"


def _suite(root: Path) -> Path:
    R.cli(root, "examples", "copy", "suite")
    return root / "suite" / HBN


def _put(folder: Path, src: Path, *names) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        shutil.copy2(src / n, folder / n)


def _engine(root: Path, db: Path, monkeypatch):
    """A workflow engine on ``db`` (its plan in ``root/w``), the job script and the submission stubbed."""
    from mace.database.materials import MaterialDatabase
    from mace.workflow.engine import WorkflowEngine
    for k, v in R._env(root).items():
        if k in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME"):
            monkeypatch.setenv(k, v)
    base = root / "w"
    cfg = base / "workflow_configs"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / f"workflow_plan_{WF_ID.replace('workflow_', '')}.json").write_text(json.dumps(
        {"workflow_id": WF_ID, "workflow_sequence": ["OPT", "SP", "FREQ", "BAND"], "step_configurations": {}}))
    eng = WorkflowEngine(db_path=str(db), base_work_dir=str(base), auto_submit=False)
    eng.db = MaterialDatabase(str(db))
    eng._create_slurm_script_for_calculation = lambda d, name, *a, **k: Path(d) / f"{name}.sh"
    jobs = iter(range(4242, 4342))
    eng._submit_calculation_to_slurm = lambda *a, **k: str(next(jobs))
    return eng


def _fake_opt2d12(eng, deck_text: str, stem: str = "hBN"):
    """CRYSTALOptToD12 in the engine's isolated folder, stood in by the deck it writes."""
    def run(script_path, work_dir, args=None, input_data=None):
        cfg = next((a for a in (args or []) if a.endswith("_temp_config.json")), None)
        kind = json.loads(Path(cfg).read_text())["calculation_type"].lower() if cfg else "sp"
        (Path(work_dir) / f"{stem}_{kind}_generated.d12").write_text(deck_text)
        return True, "", ""
    eng.run_script_in_isolated_directory = run


def _row(db: Path, calc_id: str) -> dict:
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return dict(conn.execute("SELECT * FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone())


def _of(db: Path, name: str) -> str:
    return R._of_output(db, name)["calc_id"]


def _recorded(db: Path, child: str, parent_out: Path, parent_id: str, column: str) -> Path:
    """The step's deck has the record naming ``parent_out`` from its folder, and its row stores that parent."""
    row = _row(db, child)
    deck = Path(row["input_file"])
    rec = R._record(deck)
    assert rec["parent"] == {"path": Path(os.path.relpath(parent_out, deck.parent)).as_posix(),
                             "sha256": R._sha(parent_out), "calc_id": parent_id}, rec
    assert rec["geometry_source_calc_id"] == parent_id
    assert row[column] == parent_id, (column, row[column])
    assert json.loads(row["settings_json"] or "{}").get("parent", {}).get("calc_id") == parent_id
    assert "lineage" not in json.loads(row["flags_json"] or "{}")
    return deck


def test_the_engine_s_sp_freq_and_band_steps_record_their_parents(tmp_path, monkeypatch):
    """T6: OPT -> SP and FREQ (the numbered generator), SP from OPT (its own generator), BAND (the D3 step): each
    deck's record names its source's output and the row's edge is that source (a BAND's: its prerequisite)."""
    src = _suite(tmp_path)
    _put(tmp_path / "runs" / "opt", src / "OPT", "hBN_opt.d12", "hBN_opt.out")
    _put(tmp_path / "runs" / "sp", src / "SP", "hBN_sp.d12", "hBN_sp.out")
    db = tmp_path / "materials.db"
    R._build(tmp_path, "runs", "materials.db")
    opt, sp = _of(db, "hBN_opt.out"), _of(db, "hBN_sp.out")
    eng = _engine(tmp_path, db, monkeypatch)
    opt_out = tmp_path / "runs" / "opt" / "hBN_opt.out"
    for kind in ("SP", "FREQ"):
        _fake_opt2d12(eng, (src / kind / f"hBN_{kind.lower()}.d12").read_text())
        child = eng.generate_numbered_calculation(opt, kind)
        assert child, kind
        _recorded(db, child, opt_out, opt, "geometry_source_calc_id")
    _fake_opt2d12(eng, (src / "SP" / "hBN_sp.d12").read_text())
    child = eng.generate_sp_from_opt(opt)
    assert child
    _recorded(db, child, opt_out, opt, "geometry_source_calc_id")
    step = tmp_path / "w" / "band"
    step.mkdir()
    shutil.copy2(src / "BAND" / "hBN_band.d3", step / "hBN_band.d3")
    child = eng._create_and_submit_d3_calculation(_row(db, sp)["material_id"], "BAND", step / "hBN_band.d3", step, sp)
    assert child
    deck = _recorded(db, child, tmp_path / "runs" / "sp" / "hBN_sp.out", sp, "prerequisite_calc_id")
    assert _row(db, child)["geometry_source_calc_id"] is None
    assert sorted(p.name for p in deck.parent.iterdir()) == ["hBN_band.d3", "hBN_band.handoff"]
    R._no_db_above(tmp_path)


def test_the_engine_s_spolbp_parts_record_their_own_parents(tmp_path, monkeypatch):
    """T6: SPOLBP's two POLARI decks: the "ref" part's record names the reference structure's SP, the "pol" part's
    the structure's own SP (the parent each row is stored with)."""
    runs = tmp_path / "runs"
    runs.mkdir()
    for name in ("hBN_disp_sp", "hBN_ref_sp"):
        (runs / f"{name}.out").write_bytes(lzma.decompress((SPOLBP / f"{name}.out.xz").read_bytes()))
        shutil.copy2(SPOLBP / f"{name}.d12", runs / f"{name}.d12")
    db = tmp_path / "materials.db"
    R._build(tmp_path, "runs", "materials.db")
    disp, ref = _of(db, "hBN_disp_sp.out"), _of(db, "hBN_ref_sp.out")
    eng = _engine(tmp_path, db, monkeypatch)
    eng._restart = lambda *a: True
    decks = tmp_path / "iso"
    decks.mkdir()
    for part in ("", "_ref", "_pol"):
        shutil.copy2(SPOLBP / f"hBN_disp_spolbp{part}.d3", decks / f"hBN_disp_spolbp{part}.d3")
        (decks / f"hBN_disp_spolbp{part}.f9").write_text("wavefunction")
    step = tmp_path / "w" / "spolbp"
    first = eng._submit_spolbp_parts(_row(db, disp)["material_id"], "SPOLBP", decks / "hBN_disp_spolbp.d3",
                                     step / "hBN_disp_spolbp.d3", step, disp, reference=runs / "hBN_ref_sp.out")
    assert first
    rows = {Path(r["input_file"]).name: r["calc_id"] for r in R._rows(db) if r["input_file"]}
    _recorded(db, rows["hBN_disp_spolbp_ref.d3"], runs / "hBN_ref_sp.out", ref, "prerequisite_calc_id")
    _recorded(db, rows["hBN_disp_spolbp_pol.d3"], runs / "hBN_disp_sp.out", disp, "prerequisite_calc_id")
    R._no_db_above(tmp_path)


def test_an_engine_chain_built_into_a_new_database_names_only_its_rows(tmp_path, monkeypatch):
    """T23e: the step folders of an engine chain (its decks' records hold the first database's calc ids), with the
    step's output beside its deck, built into a new materials.db: the SP's parent is the OPT row of the new
    database, recorded (not inferred); no edge names a row the new database does not hold."""
    src = _suite(tmp_path)
    _put(tmp_path / "runs" / "opt", src / "OPT", "hBN_opt.d12", "hBN_opt.out")
    first = tmp_path / "materials.db"
    R._build(tmp_path, "runs", "materials.db")
    opt = _of(first, "hBN_opt.out")
    eng = _engine(tmp_path, first, monkeypatch)
    _fake_opt2d12(eng, (src / "SP" / "hBN_sp.d12").read_text())
    child = eng.generate_numbered_calculation(opt, "SP")
    deck = Path(_row(first, child)["input_file"])
    assert R._record(deck)["parent"]["calc_id"] == opt
    shutil.copy2(src / "SP" / "hBN_sp.out", deck.with_suffix(".out"))
    tree = tmp_path / "tree"          # the same layout one folder down: the records' paths still meet
    tree.mkdir()
    shutil.copytree(tmp_path / "runs", tree / "runs")
    shutil.copytree(tmp_path / "w" / "workflow_outputs", tree / "w" / "workflow_outputs")
    R._build(tmp_path, "tree", "tree/materials.db")
    new = tmp_path / "tree" / "materials.db"
    rows = R._rows(new)
    ids = {r["calc_id"] for r in rows}
    for r in rows:
        for col in ("geometry_source_calc_id", "prerequisite_calc_id"):
            assert r[col] is None or r[col] in ids, (r["calc_id"], col, r[col])
    sp = R._of_output(new, deck.with_suffix(".out").name)
    assert sp["geometry_source_calc_id"] != opt and opt not in ids
    assert R._parent(new, sp) == ("hBN_opt.out", None), R._parent(new, sp)
    R._no_db_above(tmp_path)
