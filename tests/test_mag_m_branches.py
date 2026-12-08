"""Several magnetic orderings in one workflow: every ordering through every step (MAG-SPEC §12.3 items 6 and 7,
§12.5), with the rule "all". A workflow file runs through ``mace_cli`` with the logging fake SLURM, and every job ends
through the completion step a job script runs (``tests/mag_callback.py``): real NiO outputs of the example suite
(Quantum ESPRESSO at PBE, CRYSTAL at the suite's method) and three Quantum ESPRESSO optimizations run for this file
(``tests/data/mag_golden/workflow/qe_opt/``). No row's status is set by hand.

Each ordering's second step is made from its own first step, in its own folder, with the ordering's starting spins
and the pointer to its ordering (``carried_from`` set); the output scan adds no row and no material; the workflow ends
when every ordering has. A follow-up deck written without the ordering's spins is a stored refusal, never a job.
Inputs a user wrote, and a workflow without orderings, never reach the engine's magnetic code.

The CRYSTAL chains are ``SP, SP2`` (the SP2 deck has the SP's geometry and method, so the SP's output is a true
output for it): a workflow file refuses ``SP2`` without an OPT before it, so the plan written from ``SP, OPT`` is
edited to ``SP, SP2`` as ``tests/test_engine_codes.py`` edits plans.
"""
import json
import lzma
import shutil
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from mag_callback import (CRYSTAL_NIO, QE_NIO, STANDIN_F9, Workflow, complete, crystal_sp, engine_imports,
                          output_path, qe_sp)

pytest.importorskip("ase", reason="the CIF conversion reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")

RULE = {"order": "antiferromagnetic", "cell": "2x", "pick": "first:3", "with_fm": True}
IDS = ["FM", "AFM-1", "AFM-2"]
QE_OPT = REPO_ROOT / "tests" / "data" / "mag_golden" / "workflow" / "qe_opt"
#: the site moments' signs each CRYSTAL deck starts from (ATOMSPIN: FM every Ni up; AFM-2 one up, one down)
ATOMSPIN = {"FM": [1], "AFM-1": [-1, 1], "AFM-2": [-1, 1]}


def _plan_edit(w, **keys):
    plan = json.loads(Path(w.plan_file).read_text())
    plan.update(keys)
    Path(w.plan_file).write_text(json.dumps(plan, indent=1))
    return plan


def crystal(tmp, *, sequence=("SP", "SP2"), files=None, prepare=None, magnetic=True, execution=None, archive=True,
            steps=None):
    """A CRYSTAL workflow of the suite's NiO at the suite's method (its options file), the rule of the sample (FM,
    AFM-1, AFM-2), executed: the ``Workflow``. ``files``/``prepare(workflow)``: other inputs, written first."""
    w = Workflow(tmp)
    w.file("cif2d12_options.json", (CRYSTAL_NIO / "cif2d12_options.json").read_text())
    if prepare is not None:
        prepare(w)
    if files is None:
        w.file("NiO.cif", (CRYSTAL_NIO / "NiO.cif").read_text())
        files = ["NiO.cif"]
    seq = list(sequence)
    given = ["OPT" if t == "SP2" else t for t in seq]
    spec = {"version": 2, "inputs": {"type": "cif", "files": files}, "sequence": given,
            "steps": {"SP_1": {"settings_file": "cif2d12_options.json"}, **(steps or {})}}
    if magnetic:
        spec["inputs"]["magnetic"] = RULE
        spec["steps"]["SP_1"]["magnetic_choice"] = {"rule": "all"}
    if execution:
        spec["execution"] = execution
    w.plan(spec)
    plan = json.loads(Path(w.plan_file).read_text())
    cfgs = plan["step_configurations"]
    for i, (t, g) in enumerate(zip(seq, given)):
        if t != g:
            cfgs[f"{t}_{i + 1}"] = {"calculation_type": "SP"}
            cfgs.pop(f"{g}_{i + 1}")
    _plan_edit(w, workflow_sequence=seq, step_configurations=cfgs,
               **({"post_completion_action": "archive"} if archive else {}))
    w.execute()
    return w


def qe(tmp, *, files=None, magnetic=True, archive=True):
    """A Quantum ESPRESSO workflow ``SP, OPT`` of the suite's NiO at PBE, the rule of the sample, executed."""
    w = Workflow(tmp)
    if files is None:
        w.file("NiO.cif", (QE_NIO / "NiO.cif").read_text())
        files = ["NiO.cif"]
    spec = {"version": 2, "inputs": {"type": "cif", "files": files}, "sequence": ["SP", "OPT"],
            "steps": {"SP_1": {"code": "qe", "options": {"method.functional": "PBE", "method.dispersion": "none"}},
                      "OPT_2": {"code": "qe"}}}
    if magnetic:
        spec["inputs"]["magnetic"] = RULE
        spec["steps"]["SP_1"]["magnetic_choice"] = {"rule": "all"}
    w.plan(spec)
    if archive:
        _plan_edit(w, post_completion_action="archive")
    w.execute()
    return w


def of_step(w, step, material="NiO"):
    rows = [r for r in w.rows() if r["material_id"] == material
            and (r["settings"].get("workflow_calc_type") or r["calc_type"]) == step]
    return sorted(rows, key=lambda r: r["settings"].get("frame_branch") or 0)


def ordering(r):
    return IDS[r["settings"]["frame_branch"] - 1]


def finish_crystal_sps(w, *, wrong=None, traced=False):
    """Every CRYSTAL SP of NiO ends with its ordering's real output (``wrong``: {ordering: the ordering whose output
    it gets instead}); the completion steps' texts."""
    texts = []
    for r in of_step(w, "SP"):
        o = (wrong or {}).get(ordering(r), ordering(r))
        texts.append(complete(w, r["calc_id"], crystal_sp(o)[1], files=((".f9", STANDIN_F9),), traced=traced))
    return texts


def finish_qe_sps(w):
    for r in of_step(w, "SP"):
        _, pwo, xml = qe_sp(ordering(r))
        complete(w, r["calc_id"], pwo, files=((".xml", xml),))


def _read(path):
    path = Path(path)
    return path.read_bytes() if path.is_file() else lzma.decompress(path.with_name(path.name + ".xz").read_bytes())


def qe_opt(o):
    """The optimization of ordering ``o`` run for this file: (input text, output bytes, XML bytes)."""
    i = IDS.index(o) + 1
    stem = QE_OPT / o / f"NiO_dft_qe_opt_PBE_pdnc04_f{i}"
    return stem.with_suffix(".pwi").read_text(), _read(stem.with_suffix(".pwo")), _read(stem.with_suffix(".xml"))


def atomspin(deck_text):
    """The signs of a deck's ATOMSPIN record, in its order, or None."""
    lines = [x.split("#", 1)[0].strip() for x in deck_text.splitlines()]
    if "ATOMSPIN" not in [x.upper() for x in lines]:
        return None
    i = [x.upper() for x in lines].index("ATOMSPIN")
    n = int(lines[i + 1].split()[0])
    nums = " ".join(lines[i + 1:i + 1 + n + 1]).split()[1:1 + 2 * n]
    return [int(s) for s in nums[1::2]]


def body(deck_text):
    """A deck without its title line (the job's name)."""
    return deck_text.split("\n", 1)[1]


def counts(w):
    return len(w.rows()), w.materials()


def stored(w, calc_id):
    import sqlite3
    from mace.properties import registry
    con = sqlite3.connect(str(w.db))
    try:
        return registry.stored_values(con, calc_id)
    finally:
        con.close()


def test_a_material_with_several_orderings_is_branched_from_its_first_step():
    """The pending sweep leaves every step of such a material to its branches (the plan read alone)."""
    from mace.workflow.engine import WorkflowEngine
    plan = {"plan_version": 2, "step_configurations": {"SP_1": {}, "SP2_2": {}},
            "magnetic": {"request": None, "structures": {"NiO": {"branches": {"1": "FM", "2": "AFM-1"}},
                                                         "MnO": {"branches": {"1": "FM"}}}}}
    seq = ["SP", "SP2"]
    assert WorkflowEngine._first_branch_index(plan, seq, "NiO") == 0
    assert WorkflowEngine._first_branch_index(plan, seq, "MnO") is None          # one ordering: unbranched
    assert WorkflowEngine._first_branch_index(plan, seq, "diamond") is None
    assert WorkflowEngine._first_branch_index(plan, seq) is None
    sampled = {"plan_version": 2, "step_configurations": {"MD_1": {}, "SP_2": {"frame_branches": True}}}
    assert WorkflowEngine._first_branch_index(sampled, ["MD", "SP"], "NiO") == 1


# --- CRYSTAL: SP, SP2 ---------------------------------------------------------------------------------------------

def test_crystal_every_ordering_goes_on_in_its_own_branch(tmp_path):
    from mace.codes.crystal.classify import categorize_output_file
    from mace.magnetic import study
    w = crystal(tmp_path)
    sps = of_step(w, "SP")
    assert [ordering(r) for r in sps] == IDS
    for r in sps:                                   # each deck is the suite's, so its output is a true output
        deck, out = crystal_sp(ordering(r))
        assert body(Path(r["input_file"]).read_text()) == body(deck)            # all but the title line
        probe = tmp_path / f"{ordering(r)}.out"
        probe.write_bytes(out)
        assert categorize_output_file(probe)[0].startswith("complete")         # "completesp": a finished SP
    before = counts(w)
    finish_crystal_sps(w)
    sp2 = of_step(w, "SP2")
    assert [ordering(r) for r in sp2] == IDS
    by_branch = {r["settings"]["frame_branch"]: r for r in sps}
    for r in sp2:
        b, o = r["settings"]["frame_branch"], ordering(r)
        inp = Path(r["input_file"])
        assert inp.parent == w.outputs / "step_002_SP2" / f"NiO_sp2_f{b}" and inp.name == f"NiO_sp2_f{b}.d12"
        assert r["settings"]["parent_calc_id"] == by_branch[b]["calc_id"]          # made from its own first step
        assert atomspin(inp.read_text()) == [s for s in ATOMSPIN[o] for _ in range(1)] or \
            sorted(set(atomspin(inp.read_text()))) == sorted(set(ATOMSPIN[o]))
        assert atomspin(inp.read_text()) == atomspin(Path(by_branch[b]["input_file"]).read_text())
        assert (inp.parent / study.POINTER_FILE).is_file()
        found = study.find(inp)
        assert found is not None and found[1]["id"] == o and found[1]["carried_from"], found
        assert found[1]["carried_from"].endswith(f"NiO_sp_f{b}/NiO_sp_f{b}.d12")
    for r in sps:                                   # the ordering's results are stored for each first-step row
        s = stored(w, r["calc_id"])
        assert s.get("magnetic_ordering_id") == ordering(r) and s.get("magnetic_order_kept") is True, s
    assert counts(w) == (before[0] + 3, ["NiO"])    # the three SP2 rows and the material, nothing else


def test_crystal_the_workflow_ends_when_every_ordering_has(tmp_path):
    w = crystal(tmp_path)
    finish_crystal_sps(w)
    sp2 = of_step(w, "SP2")
    n = counts(w)
    for k, r in enumerate(sp2):
        assert w.db.is_file(), f"archived before the last ordering ended ({k} of 3 ended)"
        complete(w, r["calc_id"], crystal_sp(ordering(r))[1], files=((".f9", STANDIN_F9),))
        if k < 2:
            assert counts(w) == n                   # the output scan added no row and no material
    assert not w.db.parent.is_dir()                 # post_completion_action "archive", once every ordering ended
    archived = w.root / "archived_workflows"
    assert archived.is_dir() and any(archived.iterdir())


def test_crystal_a_restart_from_the_density_stays_in_its_branch(tmp_path):
    w = crystal(tmp_path, execution={"guessp_restart": True})
    finish_crystal_sps(w)
    sps = {r["settings"]["frame_branch"]: r for r in of_step(w, "SP")}
    for r in of_step(w, "SP2"):
        b = r["settings"]["frame_branch"]
        assert r["settings"].get("guessp_from") == sps[b]["calc_id"]               # its own parent's density
        text = Path(r["input_file"]).read_text()
        assert "GUESSP" in [x.strip().upper() for x in text.splitlines()] and atomspin(text) is None
        f20 = Path(r["input_file"]).with_suffix(".f20")
        assert f20.read_bytes() == STANDIN_F9                                       # its own parent's file
        assert not handoff_refused(w, sps[b])


def handoff_refused(w, row):
    return w.row(row["calc_id"])["settings"].get("handoff_refused") or []


def test_crystal_a_deck_without_the_orderings_spins_is_refused(tmp_path):
    """AFM-2's first step ends with the FM run's output (two atoms, Fm-3m): the deck written from it does not list the
    parent deck's atoms, so the converter does not carry AFM-2's ATOMSPIN record, and the step is refused with the
    converter's reason (``_store_refusal``): no row, no job, nothing of the step kept; the other orderings go on.

    The entry the refusal stores on the parent row is written over on this route by the stamp the completion pass
    writes from its snapshot (MAG-SPEC §12.4, C3M-23: the write-back becomes a merge with the choice); so the refusal
    is read here from the completion step's text."""
    w = crystal(tmp_path)
    jobs = w.sbatch()
    texts = finish_crystal_sps(w, wrong={"AFM-2": "FM"})
    sp2 = of_step(w, "SP2")
    assert [ordering(r) for r in sp2] == ["FM", "AFM-1"], texts[-1][-4000:]
    (sp3,) = [r for r in of_step(w, "SP") if ordering(r) == "AFM-2"]
    said = (f"SP2_2: not started from {sp3['calc_id']}: the ordering's starting spins were not carried: its atoms "
            "differ from the parent's, so the parent's atom labels do not fit them")
    assert said in texts[-1], texts[-1][-6000:]
    assert w.sbatch() == jobs + 2
    deck = w.outputs / "step_002_SP2" / "NiO_sp2_f3" / "NiO_sp2_f3.d12"
    assert not deck.exists() and not deck.with_suffix(".sh").exists()            # nothing of the step is kept
    assert not any(r["input_file"] == str(deck) for r in w.rows())


def test_crystal_a_property_step_carries_the_ordering(tmp_path):
    """``SP, TRANSPORT`` with a given relaxation time: the property step each ordering's SP starts (and the DOSS the
    engine adds first when the SP gives no trustworthy Fermi energy, ``inserted_for``) has its ordering's pointer."""
    from mace.magnetic import study
    w = crystal(tmp_path, sequence=("SP", "TRANSPORT"), steps={"TRANSPORT_2": {"overrides": {"relaxation_time": 10}}})
    finish_crystal_sps(w)
    sps = {r["calc_id"]: r for r in of_step(w, "SP")}
    made = [r for r in w.rows() if r.get("prerequisite_calc_id") in sps or r["settings"].get("inserted_for")]
    assert sorted(ordering(r) for r in made) == sorted(IDS), [(r["calc_type"], r["settings"]) for r in w.rows()]
    for r in made:
        assert sps[r["prerequisite_calc_id"]]["settings"]["frame_branch"] == r["settings"]["frame_branch"]
        found = study.find(r["input_file"])
        assert found is not None and found[1]["id"] == ordering(r) and found[1]["carried_from"], found


# --- Quantum ESPRESSO: SP, OPT ----------------------------------------------------------------------------------

def test_qe_every_ordering_goes_on_to_its_own_optimization(tmp_path):
    from mace import codes
    from mace.magnetic import study
    w = qe(tmp_path)
    sps = of_step(w, "SP")
    for r in sps:
        pwi, pwo, _ = qe_sp(ordering(r))
        assert Path(r["input_file"]).read_text() == pwi
        probe = tmp_path / f"{ordering(r)}.pwo"
        probe.write_bytes(pwo)
        assert codes.get("qe").classify(probe) == ("completed", "COMPLETED")
    before = counts(w)
    finish_qe_sps(w)
    opts = of_step(w, "OPT")
    assert [ordering(r) for r in opts] == IDS
    by_branch = {r["settings"]["frame_branch"]: r for r in sps}
    for r in opts:
        b, o = r["settings"]["frame_branch"], ordering(r)
        inp = Path(r["input_file"])
        assert inp.parent == w.outputs / "step_002_OPT" / f"NiO_opt_f{b}" and inp.name == \
            f"NiO_dft_qe_opt_PBE_pdnc04_f{b}.pwi"
        assert r["settings"]["parent_calc_id"] == by_branch[b]["calc_id"]
        assert r["geometry_source_calc_id"] == by_branch[b]["calc_id"]             # its own parent's geometry
        assert inp.read_text() == qe_opt(o)[0]      # the input the optimization below was run from
        found = study.find(inp)
        assert found is not None and found[1]["id"] == o and found[1]["carried_from"].endswith(
            f"NiO_dft_qe_sp_PBE_pdnc04_f{b}.pwi"), found
    for r in sps:
        s = stored(w, r["calc_id"])
        assert s.get("magnetic_ordering_id") == ordering(r) and s.get("magnetic_order_kept") is True, s
    assert counts(w) == (before[0] + 3, ["NiO"])
    for k, r in enumerate(opts):
        assert w.db.is_file()
        _, pwo, xml = qe_opt(ordering(r))
        probe = tmp_path / f"opt{k}.pwo"
        probe.write_bytes(pwo)
        assert codes.get("qe").classify(probe) == ("completed", "OPT_CONVERGED")  # never one cut by its step count
        n = counts(w)
        complete(w, r["calc_id"], pwo, files=((".xml", xml),))
        if k < 2:
            assert counts(w) == n
            s = stored(w, r["calc_id"])
            assert s.get("magnetic_ordering_id") == ordering(r), s
    assert not w.db.parent.is_dir() and (w.root / "archived_workflows").is_dir()


def test_qe_one_ordering_started_from_a_file_keeps_its_link(tmp_path):
    """``D/NiO.mcif`` with ``D/magnetic_ordering.json`` (``study.point``: AFM-2, the layout ``--copy-to`` writes), no
    ``inputs.magnetic``: its SP and its OPT input are AFM-2's."""
    from mace.magnetic import study
    w = Workflow(tmp_path)
    data = json.loads((QE_NIO / "NiO" / "magnetic_orderings.json").read_text())
    shutil.copytree(QE_NIO / "NiO", w.root / "made")
    d = w.root / "D"
    d.mkdir()
    shutil.copyfile(QE_NIO / "NiO" / "AFM-2" / "NiO.mcif", d / "NiO.mcif")
    o = next(x for x in data["orderings"] if x["id"] == "AFM-2")
    study.point(d, data, o, inputs=["NiO.mcif"], study_file="../made/magnetic_orderings.json")
    w.plan({"version": 2, "inputs": {"type": "cif", "files": ["D/NiO.mcif"]}, "sequence": ["SP", "OPT"],
            "steps": {"SP_1": {"code": "qe", "options": {"method.functional": "PBE", "method.dispersion": "none"}},
                      "OPT_2": {"code": "qe"}}})
    assert "magnetic" not in json.loads(Path(w.plan_file).read_text())
    w.execute()
    (sp,) = of_step(w, "SP")
    assert "frame_branch" not in sp["settings"]
    assert study.find(sp["input_file"])[1]["id"] == "AFM-2"
    pwi, pwo, xml = qe_sp("AFM-2")
    assert Path(sp["input_file"]).read_text() == pwi
    complete(w, sp["calc_id"], pwo, files=((".xml", xml),))
    (opt,) = of_step(w, "OPT")
    found = study.find(opt["input_file"])
    assert found is not None and found[1]["id"] == "AFM-2" and found[1]["carried_from"], found


# --- what no study lists never reaches the engine's magnetic code (round 253) ---------------------------------------

def test_two_magnetic_cifs_a_user_wrote_are_two_plain_chains(tmp_path):
    """Two magnetic CIFs of NiO a user wrote, in no study (the suite's FM and AFM-2 cells under names of their own):
    two plain chains, no pointer, and the engine imports nothing of ``mace.magnetic`` in their completion steps."""
    def mine(w):
        w.file("mine/NiO_fm.mcif", (CRYSTAL_NIO / "NiO" / "FM" / "NiO.mcif").read_text())
        w.file("mine/NiO_afm2.mcif", (CRYSTAL_NIO / "NiO" / "AFM-2" / "NiO.mcif").read_text())
    w = crystal(tmp_path, sequence=("SP", "OPT"), files=["mine/NiO_fm.mcif", "mine/NiO_afm2.mcif"], prepare=mine,
                magnetic=False, archive=False)
    assert "magnetic" not in json.loads(Path(w.plan_file).read_text())
    rows = sorted(w.rows(), key=lambda r: r["material_id"])
    assert [r["material_id"] for r in rows] == ["NiO_afm2", "NiO_fm"]
    assert all("frame_branch" not in r["settings"] for r in rows)
    texts = []
    for r, o in zip(rows, ("AFM-2", "FM")):
        assert not (Path(r["input_file"]).parent / "magnetic_ordering.json").exists()
        texts.append(complete(w, r["calc_id"], crystal_sp(o)[1], files=((".f9", STANDIN_F9),), traced=True))
    assert [engine_imports(t) for t in texts] == ["none", "none"]
    for mid in ("NiO_afm2", "NiO_fm"):
        assert len(of_step(w, "OPT", mid)) == 1, "\n".join(texts)[-6000:]
        (r,) = of_step(w, "OPT", mid)
        assert not (Path(r["input_file"]).parent / "magnetic_ordering.json").exists()


def test_a_workflow_without_orderings_never_reaches_the_engines_magnetic_code(tmp_path):
    w = crystal(tmp_path, sequence=("SP", "OPT"), magnetic=False, archive=False)
    (sp,) = of_step(w, "SP")
    text = complete(w, sp["calc_id"], crystal_sp("FM")[1], files=((".f9", STANDIN_F9),), traced=True)
    assert engine_imports(text) == "none"
    assert len(of_step(w, "OPT")) == 1, text[-6000:]
    (opt,) = of_step(w, "OPT")
    assert not (Path(opt["input_file"]).parent / "magnetic_ordering.json").exists()
