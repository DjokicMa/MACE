"""`mace workflow --status` of mixed-code and sampled-frame plans (the mixed-code workflow contract: §2.5, §5 rows
`status.py` and "bottom tab run header", §7 "status node").

A plan with ``plan_version`` gives each node its step's ``code``, where its geometry came from (``geometry_source``,
``geometry``), its ``flags``, the ``refused`` entry its parent stored when the step could not follow it, the run's
hand-off record (``handoff``, the lines ``handoff_lines`` makes) and, for a sampled step, one sub-node per frame
(``frames``, step ``<KEY>#f<i>``). A row belongs to the step its ``settings_json.workflow_calc_type`` names when the
plan's sequence has that name (another code's ``calc_type`` column holds its base kind, so a QE OPT2 row says OPT),
else to the step its ``calc_type`` names; ``workflow_step`` is never read (the CRYSTAL generators record the
parent's step + 1 or ``True`` there). A plan without ``plan_version`` gives the JSON it gave before, key for key.

How the cases run: in process (``status.workflow_status`` and ``format_status``) on a plan written to
``workflow_configs/`` and hand-written rows in the workflow's own database (``.mace_context_<id>/materials.db``,
made by ``MaterialDatabase`` so it has the 1.1.7 columns). Each row copies exactly the columns the engine writes:
the ``calc_type`` column (another code's base kind, ``queue/manager.py`` ``register_run``); the run columns ``code``,
``geometry_source_calc_id`` and ``flags_json`` (``from_trajectory_frame {rule, index}``, ``frame_fallback``,
``nonstationary``); and in ``settings_json`` ``workflow_id``, ``workflow_calc_type``, ``workflow_step``,
``step_number``, ``parent_calc_id``, ``generated_from``, ``frame_branch``, ``geometry_frame``, ``handoff`` (``answers``,
``substitutions``, ``not_carried``, ``notes``, ``frame``, ``kmesh``) and, on a parent, ``handoff_refused`` (a list of
``{step, reason, fix}``) (``engine.py`` ``_store_edge``, ``_store_refusal``, ``_crystal_child_row``). A LAMMPS MD
row's settings are its sidecar's run record without the run columns, as ``register_run`` stores them
(``tests/data/lammps/golden_inputs/diamond-md/job.mace.json``).

The JSON of plans without ``plan_version`` is compared with ``tests/data/status_codes/base_status.json``, written by
this file's ``--freeze`` from the code before mixed-code status existed (the 26 folders of
``tests/test_workflow_116_resume.py`` and two CRYSTAL-only plans):

    python tests/test_status_codes.py --freeze tests/data/status_codes/base_status.json
"""
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE):                   # the checkout (run as a script, --freeze) and the tests' helpers
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mace.workflow import status as S  # noqa: E402

WID = "workflow_20261114_120000_c0de"
NOW = datetime(2026, 11, 14, 12, 0, 0)
DONE = "2026-11-14T11:00:00"
BASE_JSON = HERE / "data" / "status_codes" / "base_status.json"
MD_SIDECAR = HERE / "data" / "lammps" / "golden_inputs" / "diamond-md" / "job.mace.json"
RUN_COLUMNS = ("code", "code_version", "method_json", "method_fingerprint", "geometry_source_calc_id", "flags_json")


# --- the fixtures ----------------------------------------------------------------------------------------------------

def plan(folder, sequence, steps=None, version=2, wid=WID):
    """``workflow_configs/workflow_plan_<id>.json``; ``steps`` maps a sequence entry to its step configuration."""
    steps = steps or {}
    cfgs = {f"{t}_{i + 1}": dict(steps.get(t) or {"calculation_type": t.rstrip("0123456789")})
            for i, t in enumerate(sequence)}
    doc = {"workflow_id": wid, "created": "2026-11-14T10:00:00", "mode": "manual_progress", "input_type": "d12",
           "workflow_sequence": list(sequence), "input_files": {"d12": [], "cif": []},
           "step_configurations": cfgs, "execution_settings": {"auto_progression": True}}
    if version is not None:
        doc["plan_version"] = version
    (folder / "workflow_configs").mkdir(parents=True, exist_ok=True)
    (folder / "workflow_configs" / f"workflow_plan_{wid[len('workflow_'):]}.json").write_text(json.dumps(doc))
    return doc


def row(cid, ctype, status="completed", *, code=None, source=None, flags=None, created=None, **settings):
    return {"calc_id": cid, "calc_type": ctype, "status": status, "code": code, "source": source, "flags": flags,
            "created": created, "settings": settings}


def database(folder, rows, material="dia", wid=WID):
    """The workflow's own database with ``rows`` (in order; created one minute apart)."""
    from mace.database.materials import MaterialDatabase
    path = folder / f".mace_context_{wid}" / "materials.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    MaterialDatabase(str(path))
    with sqlite3.connect(path) as conn:
        for i, r in enumerate(rows):
            settings = dict({"workflow_id": wid}, **r["settings"])
            conn.execute(
                "INSERT INTO calculations (calc_id, material_id, calc_type, status, created_at, completed_at, "
                "settings_json, code, geometry_source_calc_id, flags_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (r["calc_id"], material, r["calc_type"], r["status"], r["created"] or f"2026-11-14T10:{i:02d}:00",
                 DONE if r["status"] == "completed" else None, json.dumps(settings), r["code"] or "crystal",
                 r["source"], json.dumps(r["flags"], sort_keys=True) if r["flags"] else None))
    return path


def status_of(folder, wid=WID):
    return S.workflow_status(folder, wid, use_squeue=False, now=NOW)


def nodes_of(st, material="dia"):
    return next(m for m in st["materials"] if m["material_id"] == material)["nodes"]


def node(st, step, material="dia"):
    for n in nodes_of(st, material):
        if n["step"] == step:
            return n
        for f in n.get("frames") or []:
            if f["step"] == step:
                return f
    raise KeyError(step)


def md_settings():
    """A LAMMPS MD row's settings as ``register_run`` stores them: the sidecar's run record without the columns."""
    run = json.loads(MD_SIDECAR.read_text())["run"]
    return {k: v for k, v in run.items() if k not in RUN_COLUMNS}


def md_ensemble():
    """The fixture's thermostat ensemble, read from the MD input's run record (not from MACE)."""
    return json.loads(MD_SIDECAR.read_text())["run"]["md"]["ensemble"].upper()


def label(code):
    from mace import codes
    return codes.entry(code).label


def edge(parent, step, position, *, frame=None, sampled=None, branch=None, foreign=True, record=None, ctype=None,
         code="qe", status="completed", flags=None, **extra):
    """A row the engine's generic path made for the plan step ``step`` from ``parent`` (``_store_edge``): a sampled
    branch's ``frame_branch``; on an edge from another code or an MD frame (``foreign``, ``frame``) the geometry source
    column, ``flags_json`` and ``geometry_frame``."""
    s = {"workflow_calc_type": step, "workflow_step": position, "step_number": position,
         "parent_calc_id": parent, "generated_from": parent, **extra}
    if branch is not None:
        s["frame_branch"] = branch
    f = dict(flags or {})
    if frame is not None:
        s["geometry_frame"] = frame
        f["from_trajectory_frame"] = {"rule": sampled or str(frame), "index": frame}
    if record is not None:
        s["handoff"] = record
    cid = f"{step.lower()}_{parent}" + (f"_f{branch}" if branch is not None else "")
    return row(cid, ctype or step.rstrip("0123456789"), status, code=code,
               source=parent if foreign or frame is not None else None, flags=f or None, **s)


# --- (1) a QE OPT2 is its own step, not a second OPT attempt -----------------------------------------------------------

def _qe_chain(tmp_path):
    plan(tmp_path, ["OPT", "OPT2", "SP"], {"OPT": {"code": "qe", "calculation_type": "OPT"},
                                            "OPT2": {"code": "qe", "calculation_type": "OPT"},
                                            "SP": {"code": "qe", "calculation_type": "SP"}})
    database(tmp_path, [
        row("q1", "OPT", code="qe", workflow_calc_type="OPT", workflow_step=1, step_number=1),
        row("q2", "OPT", code="qe", workflow_calc_type="OPT2", workflow_step=2, step_number=2,
            parent_calc_id="q1", generated_from="q1", handoff={"notes": ["kept the parent's method"]}),
        row("q3", "SP", code="qe", workflow_calc_type="SP", workflow_step=3, step_number=3,
            parent_calc_id="q2", generated_from="q2")])
    return status_of(tmp_path)


def test_a_qe_opt2_is_its_own_step(tmp_path):
    st = _qe_chain(tmp_path)
    got = [(n["step"], n["state"], n["attempts"], n["calc_id"]) for n in nodes_of(st)]
    assert got == [("OPT_1", "completed", 1, "q1"), ("OPT2_2", "completed", 1, "q2"), ("SP_3", "completed", 1, "q3")]
    assert st["state"] == "completed" and st["counts"] == {"completed": 3}
    assert [n["code"] for n in nodes_of(st)] == ["qe", "qe", "qe"]
    text = S.format_status(st)
    assert "completedx2" not in text and "blocked" not in text


# --- (2) a 1.1.6 workflow folder's status is the JSON it was ---------------------------------------------------------

def _normalized(st, roots):
    text = json.dumps(st)
    for r in sorted({str(p) for p in roots}, key=len, reverse=True):
        text = text.replace(r, "@ROOT@")
    return text


def _status_116(name, base):
    from test_workflow_116_resume import ARCHIVE, _unpack, load_index
    entry = next(f for f in load_index()["fixtures"] if f["name"] == name)
    _unpack(ARCHIVE.read_bytes(), entry, base)
    wf = Path(base) / "wf"
    st = S.workflow_status(wf / entry["plan_dir"], entry["workflow_id"], use_squeue=False, now=NOW)
    assert st.pop("trust", None) == {"trusted": True}         # (added after these were recorded)
    return _normalized(st, (wf, wf.resolve()))


def _names_116():
    from test_workflow_116_resume import fixture_names
    return fixture_names()


@pytest.fixture(scope="module")
def base_status():
    return json.loads(BASE_JSON.read_text())


@pytest.mark.parametrize("name", _names_116())
def test_a_1_1_6_folder_gives_the_status_it_gave(name, isolated_dir, base_status):
    assert _status_116(name, isolated_dir) == json.dumps(base_status["116/" + name])


# --- (3) CRYSTAL-only plans without plan_version; the generators' workflow_step is never read -------------------------

#: the CRYSTAL generators' rows: ``workflow_step`` = the parent's step + 1 or ``True`` (engine.py's opt2d12/opt2d3
#: paths), no ``workflow_calc_type``
CRYSTAL_ROWS = {
    "opt_sp_band_doss": (["OPT", "SP", "BAND", "DOSS"], [
        row("c1", "OPT", workflow_step=1), row("c2", "SP", workflow_step=2),
        row("c3", "BAND", workflow_step=3), row("c4", "DOSS", workflow_step=3)]),
    "opt_sp_freq": (["OPT", "SP", "FREQ"], [
        row("c1", "OPT", workflow_step=1), row("c2", "SP", workflow_step=True),
        row("c3", "FREQ", "running", workflow_step=2)]),
}


def _crystal_only(name, folder):
    sequence, rows = CRYSTAL_ROWS[name]
    plan(folder, sequence, version=None)
    database(folder, json.loads(json.dumps(rows)))
    return status_of(folder)


@pytest.mark.parametrize("name", sorted(CRYSTAL_ROWS))
def test_a_crystal_only_plan_gives_the_status_it_gave(name, tmp_path, base_status):
    st = _crystal_only(name, tmp_path)
    assert st.pop("trust") == {"trusted": True}               # (added after these were recorded)
    assert _normalized(st, (tmp_path, tmp_path.resolve())) == json.dumps(base_status["v1/" + name])
    # each row on its own node: DOSS on DOSS (it records BAND's position), FREQ on FREQ (it records SP's)
    sequence, rows = CRYSTAL_ROWS[name]
    assert [n["calc_id"] for n in nodes_of(st)] == [r["calc_id"] for r in rows]
    assert [n["attempts"] for n in nodes_of(st)] == [1] * len(rows)


def test_a_v2_plan_matches_generic_rows_by_their_step_and_crystal_rows_by_type(tmp_path):
    """QE OPT -> QE OPT2 -> CRYSTAL SP -> BAND -> DOSS: the generic path's rows record ``workflow_calc_type`` (the
    CRYSTAL SP made from the QE OPT2 too); BAND and DOSS are the CRYSTAL generators' rows (DOSS records 4 = BAND's
    position, BAND records ``True``)."""
    plan(tmp_path, ["OPT", "OPT2", "SP", "BAND", "DOSS"],
         {"OPT": {"code": "qe", "calculation_type": "OPT"}, "OPT2": {"code": "qe", "calculation_type": "OPT"}})
    database(tmp_path, [
        row("q1", "OPT", code="qe", workflow_calc_type="OPT", workflow_step=1),
        edge("q1", "OPT2", 2, ctype="OPT", foreign=False),
        edge("opt2_q1", "SP", 3, code="crystal", generation_method="handoff"),
        row("c4", "BAND", workflow_step=True), row("c5", "DOSS", workflow_step=4)])
    st = status_of(tmp_path)
    got = [(n["step"], n["state"], n["attempts"], n["calc_id"], n["code"]) for n in nodes_of(st)]
    assert got == [("OPT_1", "completed", 1, "q1", "qe"), ("OPT2_2", "completed", 1, "opt2_q1", "qe"),
                   ("SP_3", "completed", 1, "sp_opt2_q1", "crystal"), ("BAND_4", "completed", 1, "c4", "crystal"),
                   ("DOSS_5", "completed", 1, "c5", "crystal")]


# --- (4) LAMMPS MD -> sample:3 -> QE SP: one sub-node per frame ---------------------------------------------------------

FRAMES = (40, 70, 100)


def _sampled(tmp_path, sp2=True):
    """LAMMPS MD (NVT) -> QE SP (``sample:3``, ``frame_branches``) -> QE SP2: three SP branches; the f40 branch's SP2
    completed, the f70 branch's SP2 running, the f100 branch's SP failed (its SP2 is blocked)."""
    sequence = ["MD", "SP", "SP2"] if sp2 else ["MD", "SP"]
    plan(tmp_path, sequence, {"MD": {"code": "lammps", "calculation_type": "MD"},
                              "SP": {"code": "qe", "calculation_type": "SP", "frame_branches": True,
                                     "handoff": {"frame": "sample:3", "md_supercell": "use"}},
                              "SP2": {"code": "qe", "calculation_type": "SP", "frame_branches": True}})
    rec = {"answers": {"md_supercell": "use"}, "not_carried": ["magnetic moments"]}
    rows = [row("md", "MD", code="lammps", workflow_calc_type="MD", workflow_step=1, step_number=1,
                **md_settings())]
    for i in FRAMES:
        rows.append(edge("md", "SP", 2, frame=i, sampled="sample:3", branch=i, record=dict(rec, frame={"indices": [i]}),
                         status="failed" if i == 100 else "completed"))
    if sp2:
        rows.append(edge("sp_md_f40", "SP2", 3, branch=40, foreign=False, record={"notes": ["kept the parent's method"]}))
        rows.append(edge("sp_md_f70", "SP2", 3, branch=70, foreign=False, status="running"))
    database(tmp_path, rows)
    return status_of(tmp_path)


def test_a_sampled_step_has_one_sub_node_per_frame(tmp_path):
    st = _sampled(tmp_path)
    sp = node(st, "SP_2")
    assert [f["step"] for f in sp["frames"]] == [f"SP_2#f{i}" for i in FRAMES]
    assert [f["state"] for f in sp["frames"]] == ["completed", "completed", "failed"]
    assert [f["attempts"] for f in sp["frames"]] == [1, 1, 1]
    assert [f["parent"] for f in sp["frames"]] == ["MD_1"] * 3
    assert [f["calc_id"] for f in sp["frames"]] == [f"sp_md_f{i}" for i in FRAMES]
    assert sp["group"]["done"] == 2 and sp["group"]["total"] == 3 and sp["group"]["failed"] == 1
    # the step after it: one sub-node per branch, built from the same branch's SP
    sp2 = node(st, "SP2_3")
    assert [(f["step"], f["state"], f["parent"]) for f in sp2["frames"]] == [
        ("SP2_3#f40", "completed", "SP_2#f40"), ("SP2_3#f70", "running", "SP_2#f70"),
        ("SP2_3#f100", "blocked", "SP_2#f100")]
    assert sp2["frames"][2]["reason"] == "SP (step 2), frame 100 failed"
    # the K rows of one step are never retries; every sub-node counts once
    assert st["counts"] == {"completed": 4, "failed": 1, "running": 1, "blocked": 1}
    assert node(st, "SP_2#f70")["geometry_source"] == {"calc_id": "md", "step": "MD_1", "code": "lammps",
                                                        "frame": 70}


def test_all_frames_completed_read_3_of_3(tmp_path):
    plan(tmp_path, ["MD", "SP"], {"MD": {"code": "lammps", "calculation_type": "MD"},
                                  "SP": {"code": "qe", "calculation_type": "SP", "frame_branches": True,
                                         "handoff": {"frame": "sample:3", "md_supercell": "use"}}})
    database(tmp_path, [row("md", "MD", code="lammps", workflow_calc_type="MD", workflow_step=1, **md_settings())]
             + [edge("md", "SP", 2, frame=i, sampled="sample:3", branch=i) for i in FRAMES])
    st = status_of(tmp_path)
    sp = node(st, "SP_2")
    assert sp["state"] == "completed" and (sp["group"]["done"], sp["group"]["total"]) == (3, 3)
    assert st["state"] == "completed"
    table = S.format_status(st).splitlines()
    assert any(line.split()[:1] == ["dia"] and "completed 3/3" in line for line in table), table
    for i in FRAMES:
        assert f"dia SP_2#f{i}: geometry from {label('lammps')} {md_ensemble()}, frame {i}" in S.format_status(st)


# --- (5) a refused edge: blocked, with the reason and fix the parent row stores -----------------------------------------

def test_a_refused_edge_is_blocked_with_its_reason_and_fix(tmp_path):
    from mace.codes.handoff import RESTART_NEEDS_SAME_CODE
    reason = RESTART_NEEDS_SAME_CODE.format(kind="BAND", child=label("crystal"), parent=label("qe"))
    plan(tmp_path, ["OPT", "BAND"], {"OPT": {"code": "qe", "calculation_type": "OPT"}})
    database(tmp_path, [row("q1", "OPT", code="qe", workflow_calc_type="OPT", workflow_step=1, step_number=1,
                            workflow_processed=True,
                            handoff_refused=[{"step": "BAND_2", "reason": reason, "fix": "SP@crystal"}])])
    st = status_of(tmp_path)
    band = node(st, "BAND_2")
    assert band["state"] == "blocked" and band["reason"] == reason
    assert band["refused"] == {"step": "BAND_2", "reason": reason, "fix": "SP@crystal"}
    assert st["state"] == "attention"
    assert f"    dia BAND_2: not started: {reason}. Fix: add SP@crystal before BAND_2" in S.format_status(st)


# --- (6) "geometry from LAMMPS NVT, frame 100" and "geometry from QE OPT" ----------------------------------------------

def test_geometry_from_an_md_frame_and_from_another_code(tmp_path):
    plan(tmp_path, ["MD", "OPT", "SP"], {"MD": {"code": "lammps", "calculation_type": "MD"},
                                         "OPT": {"code": "qe", "calculation_type": "OPT",
                                                 "handoff": {"frame": "100", "md_supercell": "use"}}})
    database(tmp_path, [
        row("md", "MD", code="lammps", workflow_calc_type="MD", workflow_step=1, **md_settings()),
        edge("md", "OPT", 2, frame=100, record={"answers": {"md_supercell": "use"}}),
        edge("opt_md", "SP", 3, code="crystal", generation_method="handoff",
             record={"substitutions": [{"part": "functional", "source": "PBE", "target": "PBE", "step": "exact",
                                        "reason": "PBE is used as it is", "warning": False}]})])
    st = status_of(tmp_path)
    opt, sp = node(st, "OPT_2"), node(st, "SP_3")
    assert opt["geometry"] == f"geometry from {label('lammps')} {md_ensemble()}, frame 100"
    assert opt["geometry"] == "geometry from LAMMPS NVT, frame 100"              # the contract's own example
    assert sp["geometry"] == f"geometry from {label('qe')} OPT"
    assert sp["geometry_source"] == {"calc_id": "opt_md", "step": "OPT_2", "code": "qe", "frame": None}
    text = S.format_status(st)
    assert f"    dia OPT_2: {opt['geometry']}" in text and f"    dia SP_3: {sp['geometry']}" in text
    # several codes: each column says its code
    assert f"OPT ({label('qe')})" in text and f"MD ({label('lammps')})" in text and f"SP ({label('crystal')})" in text


def test_an_md_parent_with_no_ensemble_reads_md(tmp_path):
    plan(tmp_path, ["MD", "SP"], {"MD": {"code": "lammps", "calculation_type": "MD"},
                                  "SP": {"code": "qe", "calculation_type": "SP", "handoff": {"frame": "last"}}})
    database(tmp_path, [row("md", "MD", code="lammps", workflow_calc_type="MD", workflow_step=1),
                        edge("md", "SP", 2, frame=7, sampled="last")])
    assert node(status_of(tmp_path), "SP_2")["geometry"] == f"geometry from {label('lammps')} MD, frame 7"


# --- (7) a direct FREQ after a QE OPT is nonstationary ------------------------------------------------------------------

def test_a_direct_freq_is_flagged_nonstationary(tmp_path):
    from mace.codes.handoff import FREQ_DIRECT
    plan(tmp_path, ["OPT", "FREQ"], {"OPT": {"code": "qe", "calculation_type": "OPT"},
                                     "FREQ": {"calculation_type": "FREQ", "handoff": {"freq_geometry": "direct"}}})
    database(tmp_path, [
        row("q1", "OPT", code="qe", workflow_calc_type="OPT", workflow_step=1),
        edge("q1", "FREQ", 2, code="crystal", flags={"nonstationary": True}, generation_method="handoff",
             record={"answers": {"freq_geometry": "direct"}, "notes": [FREQ_DIRECT]})])
    st = status_of(tmp_path)
    freq = node(st, "FREQ_2")
    assert freq["flags"] == {"nonstationary": True, "frame_fallback": False}
    block = S.format_status(st).split("  Hand-offs:\n", 1)[1]
    assert "dia FREQ_2: geometry from QE OPT" in block and "nonstationary" in block


# --- (8) one formatter for the status and the Properties tab's run strip -----------------------------------------------

HANDOFF = {"answers": {"md_supercell": "use"},
           "substitutions": [{"part": "functional", "source": "HSEsol", "target": "HSE06", "step": "nearest_rung",
                              "reason": "QE has no HSEsol functional: HSE06 is used instead", "warning": True}],
           "not_carried": ["magnetic moments", "pseudopotentials"], "notes": ["the frame is a supercell of 8 copies"],
           "frame": {"rule": {"kind": "index", "index": 100}, "indices": [100], "discarded": 20,
                     "method": "mser5", "stats": {}, "notes": []},
           "kmesh": {"grid": [4, 4, 4], "shift": [0, 0, 0], "cell": None, "pbc": [True, True, True], "spacing": None,
                     "gilat": None, "rule": "mapped"}}
FLAGS = {"from_trajectory_frame": {"rule": "sample:3", "index": 100}, "frame_fallback": True}


class _St:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()


def _stored_run(tmp_path, code):
    """A row whose output is ``run.out`` with the record above, read back through the Properties tab's lookup."""
    from mace.database.materials import MaterialDatabase
    from mace.gui import properties_routes as P
    db = tmp_path / "materials.db"
    MaterialDatabase(str(db))
    out = tmp_path / "run.out"
    out.write_text("")
    settings = {"workflow_id": WID, "workflow_calc_type": "OPT", "handoff": HANDOFF}
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO calculations (calc_id, material_id, calc_type, status, created_at, output_file, "
                     "settings_json, code, flags_json) VALUES ('r1', 'dia', 'OPT', 'completed', ?, ?, ?, ?, ?)",
                     (DONE, str(out), json.dumps(settings), code, json.dumps(FLAGS)))
    with sqlite3.connect(db) as conn:
        calc = P._calc_of(conn, out, db, settings=True)
    return settings, out, calc


@pytest.mark.parametrize("code", ["qe", "crystal"])
def test_the_status_and_the_run_strip_share_one_formatter(tmp_path, code):
    from mace.gui import properties_routes as P
    lines = S.handoff_lines({"handoff": HANDOFF}, FLAGS)
    assert len(lines) >= 6 and all(isinstance(x, str) and x for x in lines)
    assert any("100" in x and "sample:3" in x for x in lines)
    # the run strip: read from the row (settings_json and flags_json), formatted by the same function
    settings, out, calc = _stored_run(tmp_path, code)
    strip = P._run_strip(_St(tmp_path), out, code if code != "crystal" else None, calc)
    assert strip["handoff"] == lines
    assert "_run" not in calc
    # the status of a node with that row: the same lines, in the JSON and in the text
    wf = tmp_path / "wf"
    plan(wf, ["MD", "OPT"], {"MD": {"code": "lammps", "calculation_type": "MD"},
                             "OPT": {"code": code, "calculation_type": "OPT"}})
    database(wf, [row("md", "MD", code="lammps", workflow_calc_type="MD", workflow_step=1, **md_settings()),
                  row("r1", "OPT", code=code, source="md", flags=FLAGS, **settings)])
    st = status_of(wf)
    assert node(st, "OPT_2")["handoff"] == lines
    text = S.format_status(st)
    for x in lines:
        assert f"      {x}\n" in text + "\n"


def test_a_crystal_row_without_a_record_has_no_strip(tmp_path):
    from mace.gui import properties_routes as P
    assert S.handoff_lines({}, None) == []
    assert P._run_strip(_St(tmp_path), tmp_path / "x.out", None, {"calc_type": "SP", "_run": {}}) is None


def test_a_v1_plan_has_no_new_keys(tmp_path):
    st = _crystal_only("opt_sp_band_doss", tmp_path)
    new = {"code", "geometry_source", "geometry", "flags", "refused", "handoff", "frames"}
    assert not new & {k for n in nodes_of(st) for k in n}
    assert "codes" not in st and "plan_version" not in st


# --- the base record ---------------------------------------------------------------------------------------------------

def freeze(path):
    """Write the status JSON of every plan without ``plan_version`` this file compares (run on the base code)."""
    import tempfile
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in _names_116():
            base = Path(tmp) / "116" / name / "work"
            base.mkdir(parents=True)
            out["116/" + name] = json.loads(_status_116(name, base))
        for name in sorted(CRYSTAL_ROWS):
            folder = Path(tmp) / "v1" / name
            folder.mkdir(parents=True)
            out["v1/" + name] = json.loads(_normalized(_crystal_only(name, folder), (folder, folder.resolve())))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=1, sort_keys=False) + "\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--freeze":
        freeze(sys.argv[2])
    else:
        sys.exit("usage: python tests/test_status_codes.py --freeze <path>")
