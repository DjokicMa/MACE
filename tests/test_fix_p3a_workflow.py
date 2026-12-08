"""FIX-P3a: the workflow engine's sampled-frame branches, their status and the spec check (FIX-P3 ledger rows F3-01,
F3-03, F3-04 spec half, F3-05, F3-10, F3-17; REV-P3-A F-A1 to F-A5 and PX-G's deviation (3)).

1. F3-05: while the DOSS the engine adds for a branch's TRANSPORT runs, that TRANSPORT's frame reads the unbranched
   path's words ("waiting for the added DOSS (<calc id>)"), never "stale"; once the DOSS ends, the frame is the
   TRANSPORT row's (the engine run of ``tests/test_engine_branch_crystal.py`` case 15).
2. F3-10: the ``--status`` table of a sampled plan: every cell starts under its header; a version 1 plan keeps its
   11-character columns.
3. F3-17: the GUI's ``status_view`` decorates each frame entry as it decorates a node (label, help, deck_rel, out_rel,
   script_rel).
4. F3-03: a TAU step inside a sampled-frame branch is refused when the spec is checked (``mace workflow --spec``,
   exit 2) and by ``edge_verdicts`` (the GUI builder's verdicts), with the engine's own text.
5. F3-04: a step's ``dispersion_form`` that CRYSTAL23 refuses with the step's functional (the table
   ``d12_constants.dispersion_form_refusals``, the one the GUI and the prompts gray with) is refused by the spec check
   with the table's reason.
"""
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env
from test_engine_branch_crystal import (WID, _crystal_sp_done, _doss_done, _of_step, _periodic,  # noqa: F401
                                        env, row_of, rows, settings_of)
import test_status_codes as T

CIF = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"


# --- 1: F3-05 ---------------------------------------------------------------------------------------------------------

def _frames(st, step):
    (m,) = st["materials"]
    return {f["frame"]: f for n in m["nodes"] if n["step"] == step for f in n.get("frames") or []}


def test_a_branch_transport_frame_shows_its_added_doss(env, monkeypatch):
    from mace.workflow import status as S
    root, fake, eng, md, sps, sp2 = _periodic(
        env, monkeypatch, ["MD", "SP", "SP2", "TRANSPORT"],
        {"TRANSPORT": {"calculation_type": "TRANSPORT", "frame_branches": True}})
    material = row_of(root, md)["material_id"]
    first = sp2[0]
    b = settings_of(first)["frame_branch"]
    _crystal_sp_done(root, first)
    con = sqlite3.connect(str(root / "materials.db"))
    con.execute("UPDATE calculations SET completed_at = ? WHERE calc_id = ?",       # as the callback records it
                (datetime.now().isoformat(), first["calc_id"]))
    con.commit()
    con.close()
    eng.execute_workflow_step(material, first["calc_id"])
    (doss,) = [r for r in rows(root) if r["calc_type"] == "DOSS"]
    # two days on, the DOSS still queued: the frame waits for it, in the unbranched path's words (status.py's `ins`)
    later = datetime.now() + timedelta(days=2)
    st = S.workflow_status(root, WID, use_squeue=False, now=later)
    f = _frames(st, "TRANSPORT_4")[b]
    assert (f["state"], f.get("reason")) == ("waiting", f"waiting for the added DOSS ({doss['calc_id']})"), f
    assert "stale" not in st["counts"]
    assert "stale" not in S.format_status(st)
    # the DOSS ends and the engine starts the TRANSPORT: the frame is that row's
    _doss_done(root, row_of(root, doss["calc_id"]))
    eng.execute_workflow_step(material, doss["calc_id"])
    (tr,) = _of_step(root, "TRANSPORT")
    f = _frames(S.workflow_status(root, WID, use_squeue=False, now=later), "TRANSPORT_4")[b]
    assert f["calc_id"] == tr["calc_id"] and f["state"] != "stale"


# --- 2: F3-10 ---------------------------------------------------------------------------------------------------------

def _table(text):
    """(header line, cell lines) of format_status's table: the line starting "  Material" and the material rows."""
    lines = text.splitlines()
    i = next(j for j, ln in enumerate(lines) if ln.startswith("  Material"))
    out = []
    for ln in lines[i + 1:]:
        if not ln.strip():
            break
        out.append(ln)
    return lines[i], out


def _starts(line):
    """The start column of every field of a table line (fields are separated by two or more spaces)."""
    import re
    return [m.start() for m in re.finditer(r"(?<=  )\S", line)]


def test_every_cell_of_a_sampled_plan_starts_under_its_header(tmp_path):
    from mace.workflow import status as S
    T.plan(tmp_path, ["MD", "SP", "SP2"], {
        "MD": {"code": "lammps", "calculation_type": "MD"},
        "SP": {"code": "qe", "calculation_type": "SP", "frame_branches": True,
               "handoff": {"frame": "sample:3", "md_supercell": "use"}},
        "SP2": {"code": "qe", "calculation_type": "SP", "frame_branches": True}})
    rws = [T.row("md", "MD", code="lammps", workflow_calc_type="MD", workflow_step=1, **T.md_settings())]
    rws += [T.edge("md", "SP", 2, frame=i, sampled="sample:3", branch=i) for i in T.FRAMES]
    rws += [T.edge(f"sp_md_f{i}", "SP2", 3, branch=i, foreign=False, status="submitted") for i in T.FRAMES[:2]]
    T.database(tmp_path, rws)
    head, cells = _table(S.format_status(T.status_of(tmp_path)))
    (line,) = cells
    assert "completed 3/3" in line                                  # 13 characters under an 11-character header
    assert _starts(line) == _starts(head), "\n" + head + "\n" + line


def test_a_version_1_plan_keeps_its_11_character_columns(tmp_path):
    from mace.workflow import status as S
    T.plan(tmp_path, ["OPT", "SP", "BAND"], version=None)
    T.database(tmp_path, [T.row("o", "OPT"), T.row("s", "SP", status="running")])
    head, (line,) = _table(S.format_status(T.status_of(tmp_path)))
    width = max(len("Material"), len("dia"))
    assert head == "  " + "Material".ljust(width) + "  " + "  ".join(s.ljust(11) for s in ("OPT", "SP", "BAND"))
    assert line.startswith("  " + "dia".ljust(width) + "  " + "completed".ljust(11) + "  " + "running".ljust(11))


# --- 3: F3-17 ---------------------------------------------------------------------------------------------------------

def test_status_view_gives_every_frame_its_files(tmp_path):
    """PX-G's sampled fixture with each SP frame's deck, output and job script on disk: every frame entry carries
    the served-folder paths and the plain-language state, as a node does; a frame with no files has none."""
    from mace.gui import workflow as G
    root = tmp_path / "proj"
    folder = root / "wf"
    folder.mkdir(parents=True)
    T._sampled(folder)
    db = folder / f".mace_context_{T.WID}" / "materials.db"
    run = folder / "runs"
    run.mkdir()
    with sqlite3.connect(str(db)) as conn:
        for i in T.FRAMES[:2]:                                    # f40, f70 completed; f100 failed, no files
            stem = run / f"sp_md_f{i}"
            for ext in (".pwi", ".pwo", ".sh"):
                stem.with_suffix(ext).write_text("x\n")
            conn.execute("UPDATE calculations SET input_file = ?, output_file = ? WHERE calc_id = ?",
                         (str(stem.with_suffix(".pwi")), str(stem.with_suffix(".pwo")), f"sp_md_f{i}"))
    st = G.status_view(root, "wf", T.WID, None, eta=False)
    frames = {f["step"]: f for m in st["materials"] for n in m["nodes"] for f in n.get("frames") or []}
    for i in T.FRAMES[:2]:
        f = frames[f"SP_2#f{i}"]
        assert (f["deck_rel"], f["out_rel"], f["script_rel"]) == (
            f"wf/runs/sp_md_f{i}.pwi", f"wf/runs/sp_md_f{i}.pwo", f"wf/runs/sp_md_f{i}.sh")
        assert (f["label"], f["help"]) == G.STATES["completed"]
    f = frames["SP_2#f100"]
    assert (f["deck_rel"], f["out_rel"]) == (None, None) and (f["label"], f["help"]) == G.STATES["failed"]


# --- 4: F3-03 ---------------------------------------------------------------------------------------------------------

def _spec(folder, sequence, steps, version=2):
    (folder / "in").mkdir(parents=True, exist_ok=True)
    (folder / "in" / CIF.name).write_bytes(CIF.read_bytes())
    body = {"version": version, "inputs": {"type": "cif", "files": [f"in/{CIF.name}"]}, "sequence": sequence,
            "steps": steps}
    (folder / "spec.json").write_text(json.dumps(body))
    return folder / "spec.json"


def _check(folder, *flags):
    env = {k: v for k, v in mace_env(folder, MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none").items()
           if k != "PYTHONPATH"}
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--spec", "spec.json", *flags],
                          cwd=str(folder), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=300)


def test_a_tau_step_in_a_branch_is_refused_when_the_spec_is_checked(tmp_path):
    pytest.importorskip("ase", reason="the CIF route needs ASE")
    from mace.workflow.engine import BRANCH_TAU_NOT_RUN                # the engine's run-time text
    _spec(tmp_path, ["MD", "SP", "TAU", "TRANSPORT"], {"MD_1": {"code": "lammps"}})
    p = _check(tmp_path, "--frame", "sample:3", "--md-supercell", "use")
    assert p.returncode == 2, p.stdout + p.stderr
    assert f"steps.TAU_3: {BRANCH_TAU_NOT_RUN}" in p.stdout + p.stderr
    assert not (tmp_path / "workflow_configs").exists()
    # without the sampled frame the same plan has no branch: no refusal
    q = _check(tmp_path, "--frame", "last", "--md-supercell", "use")
    assert q.returncode == 0 and BRANCH_TAU_NOT_RUN not in q.stdout + q.stderr, q.stdout + q.stderr


def test_edge_verdicts_refuse_a_tau_step_in_a_branch(tmp_path):
    pytest.importorskip("ase", reason="the CIF route needs ASE")
    from mace.workflow import engine
    from mace.workflow import spec as S
    path = _spec(tmp_path, ["MD", "SP", "TAU", "TRANSPORT"],
                 {"MD_1": {"code": "lammps"}, "SP_2": {"handoff": {"frame": "sample:3", "md_supercell": "use"}}})
    edges = S.edge_verdicts(S.load_spec(path))
    assert "TAU_3" in edges, sorted(edges)
    v = edges["TAU_3"]["verdict"]
    assert v.status == "refused" and v.refusals[0].reason == engine.BRANCH_TAU_NOT_RUN
    assert edges["TAU_3"]["parent"] == "SP_2"
    assert S.BRANCH_TAU_NOT_RUN is engine.BRANCH_TAU_NOT_RUN            # one constant, imported by the engine
    assert "TRANSPORT_4" not in edges or edges["TRANSPORT_4"]["verdict"].status != "refused"


# --- 5: F3-04 ---------------------------------------------------------------------------------------------------------

def _reason(functional, form):
    from mace.codes.crystal.d12 import d12_constants as C
    return C.dispersion_form_refusals({"functional": functional, "dispersion": True})[form]


def test_a_dispersion_form_crystal_refuses_with_the_plan_functional_is_refused(tmp_path):
    """MACE's default plan method is HSE06 with D3 (``spec._crystal_method``); CRYSTAL23 does not run D2 with HSE06."""
    pytest.importorskip("ase", reason="the CIF route needs ASE")
    _spec(tmp_path, ["OPT", "SP"], {"SP_2": {"overrides": {"dispersion_form": "D2"}}}, version=1)
    p = _check(tmp_path)
    assert p.returncode == 2, p.stdout + p.stderr
    assert f"steps.SP_2.overrides.dispersion_form: {_reason('HSE06', 'D2')}" in p.stdout + p.stderr


def test_a_dispersion_form_is_checked_with_the_step_own_functional(tmp_path):
    pytest.importorskip("ase", reason="the CIF route needs ASE")
    # the step's own functional: B3LYP runs D2 (no refusal in the table), mPW1PW91 does not run D3(zero)
    _spec(tmp_path, ["OPT", "SP"], {"SP_2": {"overrides": {
        "method_modifications": {"new_functional": "B3LYP", "use_dispersion": True}, "dispersion_form": "D2"}}},
        version=1)
    p = _check(tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    _spec(tmp_path, ["OPT", "SP"], {"SP_2": {"overrides": {
        "method_modifications": {"new_functional": "mPW1PW91", "use_dispersion": True}, "dispersion_form": "D3ZERO"}}},
        version=1)
    p = _check(tmp_path)
    assert p.returncode == 2 and f"steps.SP_2.overrides.dispersion_form: {_reason('mPW1PW91', 'D3ZERO')}" in \
        p.stdout + p.stderr, p.stdout + p.stderr
    # a form the table lets HSE06 run (D3(zero)) passes on the default method
    _spec(tmp_path, ["OPT", "SP"], {"SP_2": {"overrides": {"dispersion_form": "D3ZERO"}}}, version=1)
    p = _check(tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
