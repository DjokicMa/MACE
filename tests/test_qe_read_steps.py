"""Every geometry step of a Quantum ESPRESSO optimization and every frame of a LAMMPS dump, read by each code's own
reader (``qe.read`` ``stdout_steps``, ``lammps.read`` ``dump_frames_of``), for the frame player and Animate.

V2 sources: the steps are the starting geometry (the input's, as CRYSTAL's steps start at "initial") and then the
``ATOMIC_POSITIONS`` blocks of each ``.pwo``, counted by hand (their line numbers are quoted); the start's energy is
the first "!" line (the SCF before the first block), each block's the "!" line pw.x printed after it (the SCF at
that geometry), else the "Final energy" line before it, in Ry, times ``RY_TO_EV`` (``HARTREE_TO_EV / 2``,
``mace.constants``: CODATA 2018, 27.211386245988 eV per hartree); a vc-relax step's volume is the "new unit-cell
volume" line pw.x printed with its ``CELL_PARAMETERS`` (5 decimals, Å³), the start's the input cell's (hand-computed). The LAMMPS frame counts are the ``ITEM: TIMESTEP`` blocks
of each ``job.lammpstrj`` and the energies the log's ``pe`` column at those steps (file:line quoted, the gunzipped
text); the element names come from the run record's ``type_map`` (``job.mace.json``).
"""
import builtins
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from mace.codes.lammps import read as lmp
from mace.codes.qe import read as qe
from mace.constants import HARTREE_TO_EV

QE = REPO_ROOT / "tests" / "data" / "qe"
RY = HARTREE_TO_EV / 2


def _pwo(fid: str) -> Path:
    return QE / fid / (fid + ".pwo")


# --- (1) the QE steps --------------------------------------------------------------------------------------------
#: (ATOMIC_POSITIONS line, energy in Ry as printed or None) per step, from each output's own lines; line None: the
#: starting geometry, whose energy is the first "!" line
STEPS = {
    # F04_diamond_relax.pwo: "!" :158 (start), :237 :317 :405 :484; the last block (:528, "Begin final coordinates")
    # has no "!" after it: "Final energy = -24.0758130570 Ry" (:523)
    "F04_diamond_relax": [(None, -24.07526795), (203, -24.07566257), (283, -24.07581306), (366, -24.07581306),
                          (441, -24.07581306), (528, -24.0758130570)],
    # F05_diamond_vcrelax.pwo: "!" :229 (start), :317 :405 :498 :583, and the final scf's :828 after the last block
    "F05_diamond_vcrelax": [(None, -24.07524137), (282, -24.07505434), (371, -24.07583959), (459, -24.07583970),
                            (541, -24.07583971), (635, -24.07583790)],
    # F08a_hbn_relax_2d.pwo: "!" :235 (start), :316 :399 :727; the last block (:773) after "Final energy" (:768)
    "F08a_hbn_relax_2d": [(None, -26.82670565), (281, -26.82784158), (364, -26.82805244), (447, -26.82805333),
                          (773, -26.8280533275)],
    # F08b_hbn_vcrelax_2dxy.pwo: "!" :236 (start), :326 :417 :508 :597 :685 :1181
    "F08b_hbn_vcrelax_2dxy": [(None, -26.82738646), (290, -26.82772573), (381, -26.82796845), (472, -26.82807511),
                              (563, -26.82807512), (641, -26.82807512), (738, -26.82807291)],
    # F13b_relax_nstep2.pwo (nstep = 2, cut off; no input beside it: the start is the header's, :102-104):
    # "!" :174 (start), :401 after the first block; nothing after the second (:449)
    "F13b_relax_nstep2": [(None, -24.06557425), (219, -24.06594392), (449, None)],
}
#: the "new unit-cell volume" lines (Å³) printed with each step's CELL_PARAMETERS; the start: the input cell's volume
#: (F05_diamond_vcrelax.pwi rows (0, 1.8, 1.8) ...: 2 x 1.8³ = 11.664; F08b_hbn_vcrelax_2dxy.pwi:
#: 2.53 x 2.19104427157463 x 20 = 110.86684, the header's "unit-cell volume = 748.1665 (a.u.)^3" :47)
VOLUMES = {
    "F05_diamond_vcrelax": [11.664, 11.10293, 11.40063, 11.39719, 11.39719, 11.39719],       # :274 :363 :451 :533 :627
    "F08b_hbn_vcrelax_2dxy": [110.86684, 110.30002, 109.67819, 108.91060, 108.92134, 108.92134, 108.92134],  # :282 :730
}


def _det(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


@pytest.mark.parametrize("fid", sorted(STEPS))
def test_every_atomic_positions_block_is_a_step_with_its_printed_energy(fid):
    run = qe._Run(_pwo(fid))
    steps = run.stdout_steps()
    want = STEPS[fid]
    assert [s["line"] for s in steps] == [line for line, _ in want]
    assert [s["source"] for s in steps] == ["header" if fid == "F13b_relax_nstep2" else "input"] + ["output"] * (len(want) - 1)
    for s, (_, ry) in zip(steps, want):
        if ry is None:
            assert s["energy_ev"] is None
        else:
            assert s["energy_ev"] == pytest.approx(ry * RY, rel=1e-12)
        assert len(s["labels"]) == len(s["positions"]) and len(s["cell"]) == 3
    # the final structure is the last step: one code path (stdout_geometry)
    labels, pos, cell = run.stdout_geometry()
    last = steps[-1]
    assert labels == last["labels"] and cell == last["cell"]
    assert all(abs(a - b) <= 1e-8 for p, q in zip(pos, last["positions"]) for a, b in zip(p, q))


@pytest.mark.parametrize("fid", sorted(VOLUMES))
def test_a_vc_relax_step_has_the_cell_it_printed(fid):
    steps = qe._Run(_pwo(fid)).stdout_steps()
    assert [round(abs(_det(s["cell"])), 5) for s in steps] == pytest.approx(VOLUMES[fid], abs=2e-5)


def test_a_relax_keeps_the_input_cell_and_a_2d_run_its_vacuum_axis():
    # F04_diamond_relax.pwi and F08a_hbn_relax_2d.pwi: the CELL_PARAMETERS of the input (no cell step in a relax)
    for fid in ("F04_diamond_relax", "F08a_hbn_relax_2d"):
        run = qe._Run(_pwo(fid))
        cells = {json.dumps(s["cell"]) for s in run.stdout_steps()}
        assert cells == {json.dumps([list(r) for r in run.inp.cell_A])}, fid
    assert qe._Run(_pwo("F08a_hbn_relax_2d")).pbc() == (True, True, False)


def test_the_first_step_is_the_input_geometry():
    # F04_diamond_relax.pwi's ATOMIC_POSITIONS and CELL_PARAMETERS, read by the input reader (Å)
    run = qe._Run(_pwo("F04_diamond_relax"))
    first = run.stdout_steps()[0]
    assert first["labels"] == list(run.inp.labels) and first["positions"] == [list(p) for p in run.inp.positions_A]
    # without an input: the stdout header's (F13b_relax_nstep2.pwo:102-104 "tau(   1) = (...)"), and its note is not
    # added to the run's notes (the final structure is the last block's, not the header's)
    run = qe._Run(_pwo("F13b_relax_nstep2"))
    head = run.header_geometry()
    run.notes.clear()
    assert run.stdout_steps()[0]["positions"] == head[1] and run.notes == []


def test_a_single_point_has_no_step():
    # F03_diamond_pbe_scf.pwo prints no ATOMIC_POSITIONS block (an scf): its structure is the header's
    run = qe._Run(_pwo("F03_diamond_pbe_scf"))
    assert run.stdout_steps() == []
    assert run.stdout_geometry() == run.header_geometry()


#: sha256 over every tests/data/qe/F*/*.pwo (sorted by path) of ``name + repr(stdout_geometry())``, computed at
#: 50ac057f4 (before the step reader) and again with it: the final structure's stdout path is unchanged
GEOMETRY_DIGEST = ("bbce657ee71a2e40e2cd47eca0e9fc01e72176c3da76cc77ed98d6aab6265a21", 46)


def test_stdout_geometry_is_unchanged_on_every_qe_output():
    h, n = hashlib.sha256(), 0
    for p in sorted(QE.glob("F*/*.pwo")):
        h.update((p.name + repr(qe._Run(p).stdout_geometry())).encode())
        n += 1
    assert (h.hexdigest(), n) == GEOMETRY_DIGEST


# --- (2) the LAMMPS dumps -----------------------------------------------------------------------------------------
@pytest.fixture
def runs(tmp_path):
    from test_codes_lammps_read import assemble
    return lambda rid: assemble(rid, tmp_path / rid)


def _timesteps(dump: Path):
    lines = dump.read_text().splitlines()
    return [int(lines[i + 1]) for i, line in enumerate(lines) if line.strip() == "ITEM: TIMESTEP"]


#: rid -> (dump frames, the elements of the record's type_map)
DUMPS = {"h3-hBN-opt": (2, {"B", "N"}), "h3-polyacetylene-opt": (2, {"C", "H"}), "h3-EC-opt": (5, {"C", "O", "H"}),
         "h3-SOD-opt": (2, {"O", "Si"}), "h5-diamond-md": (2, {"C"})}


@pytest.mark.parametrize("rid", sorted(DUMPS))
def test_every_dump_frame_with_its_element_names(runs, rid):
    from mace.utils.formula import ELEMENTS
    log = runs(rid)
    dump = log.with_name("job.lammpstrj")
    n, elements = DUMPS[rid]
    frames, structures = lmp.dump_frames_of(dump)
    steps = _timesteps(dump)
    assert len(frames) == len(structures) == len(steps) == n
    assert [f["timestep"] for f in frames] == steps and [f["index"] for f in frames] == list(range(n))
    assert {f["count"] for f in frames} == {n}
    record = json.loads(log.with_name("job.mace.json").read_text())
    assert {t["element"] for t in record["lammps"]["type_map"]} == elements
    for s in structures:
        assert {ELEMENTS[z - 1] for z in s.numbers} == elements
    # the same structures as the existing reader's, frame by frame (dump_frames + frame_structure)
    run = lmp.Run(log)
    for f, s in zip(lmp.dump_frames(dump.read_text()), structures):
        ref = lmp.frame_structure(run, f)
        assert ref.numbers == s.numbers and ref.positions == s.positions and ref.lattice == s.lattice
    assert {f["kind"] for f in frames} == {"MD" if rid.endswith("-md") else "OPT"}


def test_the_energies_are_the_logs_pe_at_each_frames_step(runs):
    # h3-EC-opt/job.log :101-106, the minimize block "step pe ...": 0 1.31018881534069, 10 1.0169055043637,
    # 20 0.99245194708965, 30 0.989347148742172, 34 0.989255417548601 (units metal: eV, the simulated cell)
    frames, _ = lmp.dump_frames_of(runs("h3-EC-opt").with_name("job.lammpstrj"))
    assert [f["timestep"] for f in frames] == [0, 10, 20, 30, 34]
    assert [f["energy_ev"] for f in frames] == [1.31018881534069, 1.0169055043637, 0.99245194708965,
                                                0.989347148742172, 0.989255417548601]
    # h5-EC-md/job.log :106-116 (thermo every 100 steps, as the dump): pe at 0 and 1000; job.lmp "timestep 0.001" (ps)
    frames, _ = lmp.dump_frames_of(runs("h5-EC-md").with_name("job.lammpstrj"))
    assert frames[0]["energy_ev"] == 1.31018881534069 and frames[-1]["energy_ev"] == 1.17962442770977
    assert [f["time_ps"] for f in frames] == pytest.approx([k * 100 * 0.001 for k in range(11)], abs=1e-12)


def test_every_nth_frame_is_kept_while_the_file_is_read_once(runs, monkeypatch):
    dump = runs("h3-EC-opt").with_name("job.lammpstrj")
    opened = []

    def counting(file, *a, **kw):
        if str(file).endswith(".lammpstrj"):
            opened.append(str(file))
        return builtins.open(file, *a, **kw)
    monkeypatch.setattr(lmp, "open", counting, raising=False)
    frames, structures = lmp.dump_frames_of(dump, every=2)
    assert opened == [str(dump)]
    assert [f["index"] for f in frames] == [0, 2, 4] and [f["timestep"] for f in frames] == [0, 20, 34]
    assert {f["count"] for f in frames} == {5} and len(structures) == 3


def test_a_run_without_an_opt_dump_has_one_final_frame(runs):
    # h3-diamond-opt holds job_final.lammpstrj and job.log only (no OPT dump; tests/data/lammps/MANIFEST.json)
    log = runs("h3-diamond-opt")
    assert not log.with_name("job.lammpstrj").exists()
    frames, structures = lmp.dump_frames_of(log.with_name("job_final.lammpstrj"))
    assert len(frames) == 1 and frames[0]["count"] == 1 and len(structures) == 1
    from mace.gui import animexport
    with pytest.raises(animexport.AnimError, match="job_final.lammpstrj holds one structure: nothing to animate"):
        animexport.frames_from_path(log.with_name("job_final.lammpstrj"))


def test_a_dump_without_its_run_record_is_refused_not_guessed(runs, tmp_path):
    log = runs("h3-EC-opt")
    lone = tmp_path / "lone"
    lone.mkdir()
    # a dump with an element column opens alone (p3 row 10, U-200); the same dump without that column is refused
    import re
    (lone / "job.lammpstrj").write_text(re.sub(r"(?m)^(ITEM: ATOMS id type) element|^(\d+ \d+) [A-Z][a-z]? ",
        lambda m: m.group(1) or f"{m.group(2)} ", log.with_name("job.lammpstrj").read_text()))
    with pytest.raises(ValueError, match="job.mace.json"):
        lmp.dump_frames_of(lone / "job.lammpstrj")
    from mace.gui import animexport
    with pytest.raises(animexport.AnimError, match="job.mace.json"):
        animexport.frames_from_path(lone / "job.lammpstrj")
