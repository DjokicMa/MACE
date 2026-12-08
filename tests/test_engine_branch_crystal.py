"""A CRYSTAL step inside a sampled-frame branch (round 38 Q1 (2), Marcus 2026-11-05: "2a": each sampled frame of an
MD run starts its own branch through the rest of the workflow).

10. Shape (i): a step of another code inside a branch -> a CRYSTAL step: one CRYSTAL row per branch, each in its own
    branch (``frame_branch`` = the sampled index, names ending ``_f<i>``, ``workflow_calc_type`` set). The first
    sampled edge, MD -> CRYSTAL SP, fans out as before (a regression line).
11. Shape (ii): a CRYSTAL row inside a branch -> a CRYSTAL step (CRYSTAL's own generators): each child's parent is
    the row of its own branch (a properties step records ``prerequisite_calc_id``, an SCF step
    ``settings_json.parent_calc_id``), and every child records ``frame_branch``, ``workflow_calc_type`` and
    ``workflow_step``.
12. A completed branch row starts no child in another branch; the same completion again makes no second child.
13. Outside a branch the generators write exactly what they wrote before: the same names and the same settings keys.
14. Recovery of a CRYSTAL row of a branch keeps ``frame_branch`` (the queue's lineage tuple).

How the cases run: as ``tests/test_engine_codes.py``'s fan-out case, in process (an engine on a database in
``tmp_path``, a hand-written version 2 plan, the fake SLURM first on ``PATH``): the EC MD run ``h5-EC-md-whole`` (the
unthinned trajectory) is the MD step, ``h2-EC-sp``'s log (and final frame) the replayed LAMMPS single point, and the
example suite's CRYSTAL single point of EC (``examples/suite/5-molecule-0d/EC/SP/EC_sp.out``, the same molecule) the
replayed CRYSTAL single point of every branch, with a stand-in wavefunction (the engine checks only that one exists).
EC is a molecule (0D), so the properties step is CHARGE+POTENTIAL (the example suite's 0D properties run).
"""
import lzma
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from test_engine_codes import (LMP, STANDIN_F9, WID, _ase, _complete_with, children, engine, env,  # noqa: F401
                               lammps_parent, plan, row_of, rows, settings_of)

EC_SP = REPO_ROOT / "examples" / "suite" / "5-molecule-0d" / "EC" / "SP" / "EC_sp.out.xz"
SEQ = ["MD", "SP", "SP2", "CHARGE+POTENTIAL"]


def _sampled_indices(root, eng, md):
    """The frames sample:3 picks on the MD row's trajectory, read here from the LAMMPS run itself (the reader and
    select_frames, not the engine's fan-out)."""
    from mace import codes
    from mace.core.trajectory import FrameRule, select_frames
    lmp = codes.get("lammps")
    handle = eng._run_handle(row_of(root, md))
    return tuple(select_frames(lmp.trajectory_of(handle), lmp.thermo_series(handle),
                               FrameRule("sample", count=3)).indices)


def _branches(env, sequence=SEQ, extra=None):
    """LAMMPS MD (EC) -> sample:3 -> LAMMPS SP -> CRYSTAL SP2 -> ..., the MD run completed: (root, fake, eng, md)."""
    _ase()
    root, fake = env
    steps = {"MD": {"code": "lammps", "calculation_type": "MD"},
             "SP": {"code": "lammps", "calculation_type": "SP", "handoff": {"frame": "sample:3", "md_supercell": "use"},
                    "frame_branches": True},
             "SP2": {"calculation_type": "SP", "frame_branches": True}}
    steps.update(extra or {})
    plan(root, sequence, steps)
    eng = engine(root)
    md = lammps_parent(eng, root, golden="EC-md", rid="h5-EC-md-whole", stem="ec_md")
    return root, fake, eng, md


def _lammps_sp_done(root, row):
    """A LAMMPS single point of the branch ends: h2-EC-sp's log and final frame under the run's name."""
    final = Path(row["input_file"]).parent / (Path(row["input_file"]).stem + "_final.lammpstrj")
    final.write_bytes((LMP / "h2-EC-sp" / "job_final.lammpstrj").read_bytes())
    _complete_with(root, row, LMP / "h2-EC-sp" / "job.log")


def _crystal_sp_done(root, row):
    """A CRYSTAL single point of the branch ends: the example suite's EC SP output and a stand-in wavefunction."""
    out = Path(row["input_file"]).with_suffix(".out")
    out.write_bytes(lzma.decompress(EC_SP.read_bytes()))
    out.with_suffix(".f9").write_bytes(STANDIN_F9)
    con = sqlite3.connect(str(root / "materials.db"))
    con.execute("UPDATE calculations SET status = 'completed', output_file = ? "
                "WHERE calc_id = ?", (str(out), row["calc_id"]))
    con.commit()
    con.close()


def _of_step(root, step):
    return sorted((r for r in rows(root) if settings_of(r).get("workflow_calc_type") == step),
                  key=lambda r: settings_of(r)["frame_branch"])


def _to_crystal_sp2(env, **kw):
    """The branches up to their CRYSTAL SP2 rows (each LAMMPS SP completed): (root, fake, eng, md, sp rows, sp2 rows)."""
    root, fake, eng, md = _branches(env, **kw)
    material = row_of(root, md)["material_id"]
    eng.execute_workflow_step(material, md)
    sps = _of_step(root, "SP")
    for r in sps:
        _lammps_sp_done(root, r)
        eng.execute_workflow_step(material, r["calc_id"])
    return root, fake, eng, md, sps, _of_step(root, "SP2")


# --- 10 --------------------------------------------------------------------------------------------------------------

def test_shape_i_a_crystal_step_after_another_codes_branch_row(env):
    root, fake, eng, md, sps, sp2 = _to_crystal_sp2(env)
    want = _sampled_indices(root, eng, md)
    assert len(want) == 3 and len(set(want)) == 3                       # K = 3 frames, one branch each
    assert [settings_of(r)["frame_branch"] for r in sps] == sorted(want)
    assert len(sp2) == 3                                                # one CRYSTAL SP2 per branch
    for sp, r in zip(sps, sp2):
        s = settings_of(r)
        b = s["frame_branch"]
        assert b == settings_of(sp)["frame_branch"]
        assert (r["code"], r["calc_type"], s["workflow_calc_type"], s["workflow_step"]) == ("crystal", "SP2", "SP2", 3)
        assert s["parent_calc_id"] == sp["calc_id"] and r["geometry_source_calc_id"] == sp["calc_id"]
        assert Path(r["input_file"]).stem.endswith(f"_f{b}") and Path(r["input_file"]).parent.name.endswith(f"_f{b}")
        assert "handoff_refused" not in settings_of(row_of(root, sp["calc_id"]))
    assert len({Path(r["input_file"]).parent for r in sp2}) == 3


def test_md_into_a_crystal_sp_still_fans_out(env):
    """The regression line: LAMMPS MD -> sample:3 -> CRYSTAL SP, three rows named _f<i>, as before."""
    _ase()
    root, _ = env
    plan(root, ["MD", "SP"], {"MD": {"code": "lammps", "calculation_type": "MD"},
                              "SP": {"calculation_type": "SP", "handoff": {"frame": "sample:3", "md_supercell": "use"},
                                     "frame_branches": True}})
    eng = engine(root)
    md = lammps_parent(eng, root, golden="EC-md", rid="h5-EC-md-whole", stem="ec_md")
    made = eng.execute_workflow_step(row_of(root, md)["material_id"], md)
    sps = children(root, md)
    assert len(made) == len(sps) == 3
    assert sorted(settings_of(r)["frame_branch"] for r in sps) == sorted(_sampled_indices(root, eng, md))
    for r in sps:
        b = settings_of(r)["frame_branch"]
        assert r["code"] == "crystal" and Path(r["input_file"]).stem.endswith(f"_f{b}")


# --- 11, 12 ----------------------------------------------------------------------------------------------------------

def test_shape_ii_a_properties_step_after_a_crystal_branch_row(env):
    root, fake, eng, md, sps, sp2 = _to_crystal_sp2(env)
    material = row_of(root, md)["material_id"]
    first, second = sp2[0], sp2[1]
    b = settings_of(first)["frame_branch"]
    _crystal_sp_done(root, first)
    made = eng.execute_workflow_step(material, first["calc_id"])
    eng.execute_workflow_step(material, first["calc_id"])               # the same completion again (12)
    cp = _of_step(root, "CHARGE+POTENTIAL")
    assert len(made) == 1 and [r["calc_id"] for r in cp] == made        # one child, in branch b only (12)
    (row,) = cp
    s = settings_of(row)
    assert (row["calc_type"], s["frame_branch"], s["workflow_calc_type"], s["workflow_step"]) == \
        ("CHARGE+POTENTIAL", b, "CHARGE+POTENTIAL", 4)
    assert row["prerequisite_calc_id"] == first["calc_id"]              # the SP of its own branch (the d3 path)
    deck = Path(row["input_file"])
    assert deck.stem.endswith(f"_f{b}") and deck.parent.name.endswith(f"_f{b}") and deck.is_file()
    assert deck.with_suffix(".f9").is_file()                            # the job's <stem>.f9 beside its deck
    assert "handoff_refused" not in settings_of(row_of(root, first["calc_id"]))
    # the second branch's SP completes: its own child, from its own SP, in another folder
    _crystal_sp_done(root, second)
    eng.execute_workflow_step(material, second["calc_id"])
    cp = _of_step(root, "CHARGE+POTENTIAL")
    assert len(cp) == 2
    other = next(r for r in cp if settings_of(r)["frame_branch"] != b)
    assert settings_of(other)["frame_branch"] == settings_of(second)["frame_branch"]
    assert other["prerequisite_calc_id"] == second["calc_id"]
    assert Path(other["input_file"]).parent != deck.parent
    # the third branch's SP never completed: nothing in its branch
    third = settings_of(sp2[2])["frame_branch"]
    assert not [r for r in cp if settings_of(r)["frame_branch"] == third]
    # the run as `mace workflow --status` shows it, and its folders, kept for reading (the per-frame status nodes
    # are drawn by the status view's own work)
    env_ = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    st = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "workflow", "--status", WID],
                        cwd=str(root), env=env_, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    paths = sorted(str(p.relative_to(root)) for p in (root / "workflow_outputs").rglob("*"))
    (root / "transcripts").mkdir(exist_ok=True)
    (root / "transcripts" / "branch_status.txt").write_text(
        f"$ mace workflow --status {WID}\n{st.stdout}{st.stderr}[exit {st.returncode}]\n\n$ find workflow_outputs\n"
        + "\n".join(paths) + "\n", encoding="utf-8")
    assert st.returncode == 0, st.stdout + st.stderr


def test_shape_ii_an_scf_step_after_a_crystal_branch_row(env):
    """... -> CRYSTAL SP2 -> CRYSTAL OPT inside the branch (CRYSTALOptToD12 from the branch's own SP output)."""
    root, fake, eng, md, sps, sp2 = _to_crystal_sp2(
        env, sequence=["MD", "SP", "SP2", "OPT"], extra={"OPT": {"calculation_type": "OPT", "frame_branches": True}})
    material = row_of(root, md)["material_id"]
    first = sp2[0]
    b = settings_of(first)["frame_branch"]
    _crystal_sp_done(root, first)
    made = eng.execute_workflow_step(material, first["calc_id"])
    opts = _of_step(root, "OPT")
    assert len(made) == 1 and [r["calc_id"] for r in opts] == made
    (row,) = opts
    s = settings_of(row)
    assert (row["calc_type"], s["frame_branch"], s["workflow_step"]) == ("OPT", b, 4)
    assert s["parent_calc_id"] == first["calc_id"] and s["generated_from"] == first["calc_id"]
    deck = Path(row["input_file"])
    assert deck.stem.endswith(f"_f{b}") and deck.parent.name.endswith(f"_f{b}") and deck.is_file()
    assert deck.with_suffix(".sh").is_file() and f"_f{b}" in deck.with_suffix(".sh").read_text()


def test_a_tau_step_inside_a_branch_is_refused_with_its_reason(env):
    from mace.workflow.engine import BRANCH_TAU_NOT_RUN
    root, fake, eng, md, sps, sp2 = _to_crystal_sp2(
        env, sequence=["MD", "SP", "SP2", "TAU"], extra={"TAU": {"calculation_type": "TAU", "frame_branches": True}})
    first = sp2[0]
    _crystal_sp_done(root, first)
    assert eng.execute_workflow_step(row_of(root, md)["material_id"], first["calc_id"]) == []
    assert settings_of(row_of(root, first["calc_id"]))["handoff_refused"] == [
        {"step": "TAU_4", "reason": BRANCH_TAU_NOT_RUN, "fix": None}]


# --- 13 --------------------------------------------------------------------------------------------------------------

def test_outside_a_branch_the_generators_write_what_they_wrote(env):
    """A CRYSTAL-only plan (no plan_version): SP -> CHARGE+POTENTIAL and SP -> OPT2 through the same generators. The
    names and the settings keys are the ones the generators wrote before the branch records existed
    (``_create_and_submit_d3_calculation``: workflow_id and step_number; ``generate_numbered_calculation``:
    workflow_id, step_number, generated_from, generation_method, parent_calc_id, workflow_step)."""
    from test_engine_codes import _put
    root, _ = env
    plan(root, ["SP", "CHARGE+POTENTIAL", "OPT2"], {}, version=None)
    eng = engine(root)
    d12 = REPO_ROOT / "examples" / "suite" / "5-molecule-0d" / "EC" / "SP" / "EC_sp.d12"
    sp = _put(eng, root, "step_001_SP", "EC_sp", {".d12": d12, ".out": lzma.decompress(EC_SP.read_bytes()),
                                                  ".f9": STANDIN_F9}, "SP", "EC_sp", workflow_step=1)
    cp = eng._write("property", sp, "CHARGE+POTENTIAL")
    opt = eng._write("numbered", sp, "OPT2")
    assert cp and opt
    cp_row, opt_row = row_of(root, cp), row_of(root, opt)
    assert set(settings_of(cp_row)) == {"workflow_id", "step_number", "parent"}
    assert Path(cp_row["input_file"]).name == "EC_sp_charge+potential.d3"
    assert Path(cp_row["input_file"]).parent.name == "EC_charge+potential"
    assert (Path(cp_row["input_file"]).parent / "EC_sp_charge+potential.f9").is_file()
    assert set(settings_of(opt_row)) == {"workflow_id", "step_number", "generated_from", "generation_method",
                                         "parent_calc_id", "workflow_step", "parent"}
    assert Path(opt_row["input_file"]).name == "EC_opt2.d12"


# --- 14 --------------------------------------------------------------------------------------------------------------

def test_a_recovered_crystal_branch_row_stays_in_its_branch(env, monkeypatch):
    from mace.queue.manager import EnhancedCrystalQueueManager
    root, fake, eng, md, sps, sp2 = _to_crystal_sp2(env)
    first = sp2[0]
    b = settings_of(first)["frame_branch"]
    mgr = EnhancedCrystalQueueManager(d12_dir=str(root), db_path=str(root / "materials.db"), enable_tracking=True,
                                      organize_outputs=False)
    mgr.db.update_calculation_status(first["calc_id"], "failed")
    successor = mgr.db.create_calculation(material_id=first["material_id"], calc_type="SP",
                                          input_file=first["input_file"], work_dir=first["work_dir"])
    monkeypatch.setattr(mgr, "submit_calculation", lambda *a, **k: successor)
    assert mgr.resubmit_fixed_calculation(mgr.db.get_calculation(first["calc_id"])) is True
    s = settings_of(mgr.db.get_calculation(successor))
    assert (s["frame_branch"], s["workflow_calc_type"], s["workflow_step"]) == (b, "SP2", 3)


# --- 15 --------------------------------------------------------------------------------------------------------------
# A periodic branch (FIX-P3 F3-01, REV-P3-A F-A1): the example suite's diamond SP as every branch's CRYSTAL SP2 (a 3D
# single point whose SCF prints CRYSTAL's -1.0 placeholder: no trustworthy E_F, so a TRANSPORT after it gets a DOSS
# added first), the suite's diamond DOSS run as that DOSS's output (its DOSS.DAT gives the Fermi energy).

DIA = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"


def _periodic(env, monkeypatch, sequence, extra):
    import test_engine_branch_crystal as T
    monkeypatch.setattr(T, "EC_SP", DIA / "SP" / "diamond_sp.out.xz")
    return _to_crystal_sp2(env, sequence=sequence, extra=extra)


def _doss_done(root, row):
    """The added DOSS's job ends: the suite's diamond DOSS output and its DOSS.DAT under the job's own stem."""
    out = Path(row["input_file"]).with_suffix(".out")
    out.write_bytes(lzma.decompress((DIA / "DOSS" / "diamond_doss.out.xz").read_bytes()))
    Path(f"{out.with_suffix('')}.DOSS.DAT").write_bytes(
        lzma.decompress((DIA / "DOSS" / "diamond_doss.DOSS.DAT.xz").read_bytes()))
    con = sqlite3.connect(str(root / "materials.db"))
    con.execute("UPDATE calculations SET status = 'completed', output_file = ? WHERE calc_id = ?",
                (str(out), row["calc_id"]))
    con.commit()
    con.close()


def test_a_transport_step_in_a_branch_runs_after_the_doss_added_for_it(env, monkeypatch, capsys):
    root, fake, eng, md, sps, sp2 = _periodic(
        env, monkeypatch, ["MD", "SP", "SP2", "TRANSPORT"],
        {"TRANSPORT": {"calculation_type": "TRANSPORT", "frame_branches": True}})
    material = row_of(root, md)["material_id"]
    first = sp2[0]
    b = settings_of(first)["frame_branch"]
    _crystal_sp_done(root, first)
    assert eng.execute_workflow_step(material, first["calc_id"]) == []
    assert "a DOSS step is added first; TRANSPORT follows it" in capsys.readouterr().out
    (doss,) = [r for r in rows(root) if r["calc_type"] == "DOSS"]
    s = settings_of(doss)
    assert (s["frame_branch"], s["inserted_for"], doss["prerequisite_calc_id"]) == (b, "TRANSPORT", first["calc_id"])
    assert not _of_step(root, "TRANSPORT")
    # the DOSS ends: the TRANSPORT of its branch starts, from the branch's SP2, in the branch (as the unbranched path's
    # "Triggering pending TRANSPORT calculation..." writes it)
    _doss_done(root, row_of(root, doss["calc_id"]))
    made = eng.execute_workflow_step(material, doss["calc_id"])
    tr = _of_step(root, "TRANSPORT")
    assert len(made) == 1 and [r["calc_id"] for r in tr] == made, capsys.readouterr().out[-3000:]
    (row,) = tr
    s = settings_of(row)
    assert (row["calc_type"], s["frame_branch"], s["workflow_calc_type"], s["workflow_step"]) == \
        ("TRANSPORT", b, "TRANSPORT", 4)
    assert row["prerequisite_calc_id"] == first["calc_id"]              # the SP2 of its own branch
    deck = Path(row["input_file"])
    assert deck.stem.endswith(f"_f{b}") and deck.parent.name.endswith(f"_f{b}") and deck.is_file()
    assert "handoff_refused" not in settings_of(row_of(root, first["calc_id"]))
    # the same completion again makes no second TRANSPORT; no other branch got one
    assert eng.execute_workflow_step(material, doss["calc_id"]) == []
    assert [r["calc_id"] for r in _of_step(root, "TRANSPORT")] == made


# A DOSS the plan itself names (REVIEW-FIX-P3-ab A1). The expected rows are read from the plan's own text: a TRANSPORT
# is built from the branch's single point (SP2, the step that makes the wavefunction), its position is its place in
# the plan, and it runs once the plan's DOSS has given the Fermi energy.
STEPS_BDT = {"BAND": {"calculation_type": "BAND", "frame_branches": True},
             "DOSS": {"calculation_type": "DOSS", "frame_branches": True},
             "TRANSPORT": {"calculation_type": "TRANSPORT", "frame_branches": True}}


def _band_done(root, row):
    """A BAND job of the branch ends: the suite's diamond BAND output and its BAND.DAT under the job's own stem."""
    out = Path(row["input_file"]).with_suffix(".out")
    out.write_bytes(lzma.decompress((DIA / "BAND" / "diamond_band.out.xz").read_bytes()))
    Path(f"{out.with_suffix('')}.BAND.DAT").write_bytes(
        lzma.decompress((DIA / "BAND" / "diamond_band.BAND.DAT.xz").read_bytes()))
    con = sqlite3.connect(str(root / "materials.db"))
    con.execute("UPDATE calculations SET status = 'completed', output_file = ? WHERE calc_id = ?",
                (str(out), row["calc_id"]))
    con.commit()
    con.close()


def _transport_checks(root, tr, made, first, b, position):
    assert len(made) == len(tr) == 1 and [r["calc_id"] for r in tr] == made
    (row,) = tr
    s = settings_of(row)
    assert (row["calc_type"], s["frame_branch"], s["workflow_calc_type"], s["workflow_step"]) == \
        ("TRANSPORT", b, row["calc_type"], position)
    assert row["prerequisite_calc_id"] == first["calc_id"]              # the SP2 of its own branch
    deck = Path(row["input_file"])
    assert deck.stem.endswith(f"_f{b}") and deck.parent.name.endswith(f"_f{b}") and deck.is_file()


@pytest.mark.parametrize("sequence", [["MD", "SP", "SP2", "DOSS", "TRANSPORT"],
                                      ["MD", "SP", "SP2", "BAND", "DOSS", "TRANSPORT"],
                                      ["MD", "SP", "SP2", "TRANSPORT", "DOSS"]],
                         ids=["doss-transport", "band-doss-transport", "transport-doss"])
def test_a_transport_step_in_a_branch_runs_after_the_doss_the_plan_names(env, monkeypatch, capsys, sequence):
    root, fake, eng, md, sps, sp2 = _periodic(env, monkeypatch, sequence, STEPS_BDT)
    material = row_of(root, md)["material_id"]
    first = sp2[0]
    b = settings_of(first)["frame_branch"]
    _crystal_sp_done(root, first)
    eng.execute_workflow_step(material, first["calc_id"])
    assert "TRANSPORT waits for DOSS" in capsys.readouterr().out
    (doss,) = [r for r in rows(root) if r["calc_type"] == "DOSS"]
    s = settings_of(doss)
    assert (s["frame_branch"], s["workflow_step"]) == (b, sequence.index("DOSS") + 1) and "inserted_for" not in s
    assert not _of_step(root, "TRANSPORT")
    # the plan's DOSS ends: the TRANSPORT of its branch starts, from the branch's SP2, at its own plan position
    _doss_done(root, row_of(root, doss["calc_id"]))
    made = eng.execute_workflow_step(material, doss["calc_id"])
    out = capsys.readouterr().out
    assert len(made) == 1, out[-3000:]
    _transport_checks(root, _of_step(root, "TRANSPORT"), made, first, b, sequence.index("TRANSPORT") + 1)
    assert "handoff_refused" not in settings_of(row_of(root, first["calc_id"]))
    # the same completion again makes no second TRANSPORT; no other branch got one; no second DOSS was added
    assert eng.execute_workflow_step(material, doss["calc_id"]) == []
    assert [r["calc_id"] for r in _of_step(root, "TRANSPORT")] == made
    assert len([r for r in rows(root) if r["calc_type"] == "DOSS"]) == 1


def test_the_spec_route_takes_a_transport_step_before_the_doss(tmp_path):
    """The third plan above is one a user can write: `mace workflow --spec` accepts a TRANSPORT step placed before
    the DOSS step (exit 0, both steps listed), so the engine has to run it."""
    pytest.importorskip("ase", reason="the CIF route needs ASE")
    from test_fix_p3a_workflow import _check, _spec
    _spec(tmp_path, ["MD", "SP", "SP2", "TRANSPORT", "DOSS"], {"MD_1": {"code": "lammps"}})
    p = _check(tmp_path, "--frame", "sample:3", "--md-supercell", "use")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "TRANSPORT_4 (CRYSTAL):" in p.stdout and "DOSS_5 (CRYSTAL):" in p.stdout, p.stdout


def _tree(root):
    return sorted(str(p.relative_to(root)) for p in (root / "workflow_outputs").rglob("*"))


def test_a_completed_band_starts_nothing_while_the_doss_runs(env, monkeypatch, capsys):
    """Only a completed DOSS starts the step that waits for it (guard): a BAND of the branch that ends while the
    plan's DOSS still runs writes nothing, removes nothing and does not ask the TRANSPORT to wait a second time."""
    sequence = ["MD", "SP", "SP2", "BAND", "DOSS", "TRANSPORT"]
    root, fake, eng, md, sps, sp2 = _periodic(env, monkeypatch, sequence, STEPS_BDT)
    material = row_of(root, md)["material_id"]
    first = sp2[0]
    _crystal_sp_done(root, first)
    eng.execute_workflow_step(material, first["calc_id"])
    (band,) = _of_step(root, "BAND")
    capsys.readouterr()
    before = (_tree(root), [r["calc_id"] for r in rows(root)])
    _band_done(root, row_of(root, band["calc_id"]))
    assert eng.execute_workflow_step(material, band["calc_id"]) == []
    out = capsys.readouterr().out
    assert "TRANSPORT" not in out and "Triggering pending" not in out, out[-2000:]
    produced = {str(Path(band["input_file"]).with_suffix(s).relative_to(root)) for s in (".out", ".BAND.DAT")}
    assert (sorted(set(_tree(root)) - produced), [r["calc_id"] for r in rows(root)]) == before


def test_two_completions_arriving_together_start_the_transport_once(env, monkeypatch, capsys):
    """The BAND and the DOSS of one branch end at the same moment: the BAND's completion is processed while the
    DOSS's is about to write the TRANSPORT (before its row exists), and again afterwards. One TRANSPORT row."""
    sequence = ["MD", "SP", "SP2", "BAND", "DOSS", "TRANSPORT"]
    root, fake, eng, md, sps, sp2 = _periodic(env, monkeypatch, sequence, STEPS_BDT)
    material = row_of(root, md)["material_id"]
    first = sp2[0]
    b = settings_of(first)["frame_branch"]
    _crystal_sp_done(root, first)
    eng.execute_workflow_step(material, first["calc_id"])
    (band,), (doss,) = _of_step(root, "BAND"), _of_step(root, "DOSS")
    _band_done(root, row_of(root, band["calc_id"]))
    _doss_done(root, row_of(root, doss["calc_id"]))
    other, real, seen = engine(root), type(eng)._write_edge, []

    def write_edge(self, source, target, *a, **k):
        if self is eng and target == "TRANSPORT" and not seen:
            assert not _of_step(root, "TRANSPORT")                      # the row does not exist yet
            seen.append(other.execute_workflow_step(material, band["calc_id"]))
        return real(self, source, target, *a, **k)

    monkeypatch.setattr(type(eng), "_write_edge", write_edge)
    made = eng.execute_workflow_step(material, doss["calc_id"])
    assert seen == [[]], capsys.readouterr().out[-3000:]
    _transport_checks(root, _of_step(root, "TRANSPORT"), made, first, b, 6)
    assert other.execute_workflow_step(material, band["calc_id"]) == []
    assert other.execute_workflow_step(material, doss["calc_id"]) == []
    assert [r["calc_id"] for r in _of_step(root, "TRANSPORT")] == made


def test_band_and_doss_steps_in_a_periodic_branch(env, monkeypatch):
    """A periodic branch's BAND and DOSS plan steps (guard: green at M_P3): one row each, in the branch, from its SP2."""
    root, fake, eng, md, sps, sp2 = _periodic(
        env, monkeypatch, ["MD", "SP", "SP2", "BAND", "DOSS"],
        {"BAND": {"calculation_type": "BAND", "frame_branches": True},
         "DOSS": {"calculation_type": "DOSS", "frame_branches": True}})
    material = row_of(root, md)["material_id"]
    first = sp2[0]
    b = settings_of(first)["frame_branch"]
    _crystal_sp_done(root, first)
    made = eng.execute_workflow_step(material, first["calc_id"])
    band, doss = _of_step(root, "BAND"), _of_step(root, "DOSS")
    assert sorted(made) == sorted(r["calc_id"] for r in band + doss) and len(band) == len(doss) == 1
    for r, pos in ((band[0], 4), (doss[0], 5)):
        s = settings_of(r)
        assert (s["frame_branch"], s["workflow_step"], r["prerequisite_calc_id"]) == (b, pos, first["calc_id"])
        assert "inserted_for" not in s and Path(r["input_file"]).stem.endswith(f"_f{b}")
