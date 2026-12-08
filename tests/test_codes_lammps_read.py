"""PL-C (W19): the LAMMPS reader over PL-HP1's real outputs (LAMMPS.md L10 LK26-LK29, L4 LK10, L6 LK16-LK17).

Every case reads committed fixtures: a run folder is assembled per test from a ``tests/data/lammps/MANIFEST.json``
row (the row's kept files, gunzipped, plus the golden's ``job.lmp``, ``job.data`` and ``job.mace.json`` by the
row's golden id; a row's own file always wins), so product code never reads ``.gz``. Expected numbers cite the
fixture line LAMMPS printed (file:line, the gunzipped text) or a hand calculation (V2).
"""
import gzip
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT, minimal_env
from mace import codes
from mace.codes.lammps import read
from mace.core.dynamics import MDIntent
from mace.core.run import RunHandle
from mace.core.structure import PROVENANCE_KEYS, Structure
from mace.core.units import series_unit

DATA = REPO_ROOT / "tests" / "data" / "lammps"
GOLDEN = DATA / "golden_inputs"
MANIFEST = json.loads((DATA / "MANIFEST.json").read_text(encoding="utf-8"))
ROWS = {r["id"]: r for r in MANIFEST["runs"]}
TRAILER = "MACE: 7 files in /scratch/user/m117/job\n"       # PL-E's trailer, submitlammps.sh (the copy-back line)


# --- the assembly rule (brief §M) --------------------------------------------------------------------------------

def _put(src: Path, dest: Path) -> None:
    name = src.name[:-3] if src.name.endswith(".gz") else src.name
    data = gzip.decompress(src.read_bytes()) if src.name.endswith(".gz") else src.read_bytes()
    (dest / name).write_bytes(data)


def _file(folder: Path, name: str) -> Path:
    p = folder / name
    return p if p.exists() else folder / (name + ".gz")


def golden_id(row) -> str:
    """``golden:EC-sp``, ``golden:EC-sp, pair_style edited``, ``golden:EC-sp + h5-EC-md/job_final.data`` -> EC-sp."""
    return row["golden"][len("golden:"):].replace(",", " ").split()[0]


def assemble(rid: str, dest: Path) -> Path:
    """The run folder of MANIFEST row ``rid`` in ``dest``; returns ``dest/job.log`` (it may not exist)."""
    row = ROWS[rid]
    dest.mkdir(parents=True, exist_ok=True)
    g = row["golden"]
    if g.startswith("golden:"):
        for f in sorted((GOLDEN / golden_id(row)).iterdir()):
            _put(f, dest)
        if "+" in g:
            other, name = g.split("+", 1)[1].strip().split("/")
            _put(_file(DATA / other, name), dest)
    else:                                   # variant:<id>: its own files, plus the files of the row it varies
        vid = g[len("variant:"):]
        for other in (x for x in ROWS if x.lower() == vid and x != rid):
            for f in ROWS[other]["files"]:
                _put(DATA / other / f["name"], dest)
    for f in row["files"]:
        _put(DATA / rid / f["name"], dest)
    return dest / "job.log"


def handle(folder: Path) -> RunHandle:
    return RunHandle(material_id="m", code="lammps", work_dir=str(folder), job_name="job")


def sidecar(folder: Path):
    return json.loads((folder / "job.mace.json").read_text(encoding="utf-8"))


WITH_LOG = [r for r in ROWS if any(f["name"].startswith("job.log") for f in ROWS[r]["files"])]
COMPLETE = [r for r in WITH_LOG if ROWS[r]["observed_class"] in ("COMPLETED", "MIN_CONVERGED", "MIN_MAXITER")]
DUMP_ONLY = [r for r in ROWS if r not in WITH_LOG]


@pytest.fixture
def lammps():
    return codes.get("lammps")


# --- (1) every row parses ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("rid", COMPLETE)
def test_every_finished_row_parses(tmp_path, rid):
    out = assemble(rid, tmp_path / rid)
    f = read.facts(out)
    run = read.Run(out)
    side = sidecar(out.parent)
    M = side["lammps"]["multiplicity"]
    final = run.final_block()
    assert final is not None and final["ended"]
    kind = run.kind
    styles = {"SP": 1, "OPT": 2, "MD": 2}[kind]
    assert len(run.styles) == styles
    if kind == "OPT":
        assert run.blocks(0), rid
    if kind == "MD":
        assert run.run_block() is not None and run.run_block()["rows"]
    pe = final["rows"][-1][list(final["columns"]).index("pe")]
    assert f.energy_ev == pe / M
    assert f.raw["multiplicity"] == M
    terms = f.raw["per_term_ev"]
    assert set(terms) == {"bond", "angle", "torsion", "inversion", "vdw"}
    scale = sum(abs(v) for v in terms.values()) + abs(f.energy_ev)
    assert abs(sum(terms.values()) - f.energy_ev) <= 1e-13 * max(scale, 1.0), (rid, terms, f.energy_ev)
    assert f.raw["version"] == "2Aug2023_update2"
    assert f.raw["wall_time_s"] is not None and f.raw["ranks"] == ROWS[rid]["ranks"]


def test_energy_per_cell_on_named_fixture_lines(tmp_path):
    # h2-diamond-sp/job.log:73: pe 58.2194295757589 (250 atoms); M = 125 (LC3, the sidecar's supercell 5 5 5)
    f = read.facts(assemble("h2-diamond-sp", tmp_path / "d"))
    assert f.energy_ev == 58.2194295757589 / 125
    assert f.raw["energy_per_atom_ev"] == 58.2194295757589 / (125 * 2)
    # h3-hBN-opt/job.log:135: final pe 5.40398705929259; M = 5 x 5 x 1 = 25 (sidecar supercell)
    f = read.facts(assemble("h3-hBN-opt", tmp_path / "h"))
    assert f.energy_ev == 5.40398705929259 / 25
    assert f.calc_kind == "OPT"
    # h3-hBN-opt/job.log: "  Stopping criterion = force tolerance"; "Iterations, force evaluations = 1 2"
    # (PL_HP1_REPORT.md §2 H3)
    assert f.raw["stop_criterion"] == "force tolerance"
    assert (f.raw["iterations"], f.raw["force_evaluations"]) == (1, 2)


def test_the_template_trailer_changes_nothing(tmp_path):
    """A copied-back log ends with PL-E's ``MACE: <n> files in <dir>`` (submitlammps.sh, the copy-back line); an
    in-place ``--scratch here`` log has none: both read the same."""
    plain = read.facts(assemble("h3-EC-opt", tmp_path / "a"))
    out = assemble("h3-EC-opt", tmp_path / "b")
    with open(out, "a", encoding="utf-8") as fh:
        fh.write(TRAILER)
    tail = read.facts(out)
    assert tail.energy_ev == plain.energy_ev and tail.raw["iterations"] == plain.raw["iterations"]
    assert (tail.outcome, tail.error_class) == (plain.outcome, plain.error_class)


# --- (2) forces --------------------------------------------------------------------------------------------------

def test_forces_rotated_back_and_averaged_over_copies(tmp_path):
    out = assemble("h3-diamond-opt", tmp_path / "d")
    run = read.Run(out)
    R = run.frame.R
    assert R != [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]        # the FCC cell is rotated (LK10)
    frames = read.dump_frames((out.parent / "job_final.lammpstrj").read_text())
    atom = frames[-1]["atoms"][1]
    f_l = [float(atom[c]) for c in ("fx", "fy", "fz")]
    f_c = run.final_forces()[0]
    # Rᵀ · f_L by hand, and the norm kept
    want = [sum(R[j][k] * f_l[j] for j in range(3)) for k in range(3)]
    assert f_c == pytest.approx(want, abs=1e-15)
    assert math.isclose(math.sqrt(sum(x * x for x in f_c)), math.sqrt(sum(x * x for x in f_l)), abs_tol=1e-15)
    facts = read.facts(out)
    mean, spread = facts.raw["forces_ev_per_a"], facts.raw["copy_force_spread_ev_per_a"]
    assert len(mean) == 2 and spread is not None
    # every copy equal within the printed precision: forces of order 1e-12 eV/Å (symmetric start, report §2 H3)
    assert spread <= 1e-11
    assert facts.raw["fmax_atom_ev_per_a"] <= 1e-11


# --- (3) the fold rule -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("rid", [r for r in COMPLETE if "-md" not in r or r.endswith("-finalsp")])
def test_sp_and_opt_finals_fold(tmp_path, rid):
    out = assemble(rid, tmp_path / rid)
    s = read.final_structure(out)
    if s is None:
        pytest.skip("%s kept no final structure file (MANIFEST)" % rid)
    side = sidecar(out.parent)
    assert len(s.numbers) == side["lammps"]["n_input_atoms"]
    assert all(k != "supercell_copies" for k, _ in s.provenance)
    assert s.pbc == tuple(i < side["periodicity"] for i in range(3))
    f = read.facts(out)
    assert f.raw["fold_deviation_a"] <= read.FOLD_TOL
    assert "supercell_not_folded" not in f.raw["flags"]


def test_a_moved_copy_atom_returns_the_supercell(tmp_path):
    """Documented edit: h3-hBN-opt/job_final.data, atom 3 (copy 1 of input atom 0, id c·N + i + 1 = 1·2 + 0 + 1)
    moved by +0.01 Å along x: above FOLD_TOL = 1e-3 Å, so the supercell comes back (LK17)."""
    out = assemble("h3-hBN-opt", tmp_path / "h")
    data = out.parent / "job_final.data"
    lines = data.read_text().splitlines()
    start = lines.index("Atoms # full") + 2
    for k in range(start, len(lines)):
        t = lines[k].split()
        if t and t[0] == "3":
            t[4] = repr(float(t[4]) + 0.01)
            lines[k] = " ".join(t)
            break
    data.write_text("\n".join(lines) + "\n")
    s = read.final_structure(out)
    assert len(s.numbers) == 50                                # 25 copies x 2 atoms
    assert dict(s.provenance)["supercell_copies"] == "5 5 1"
    f = read.facts(out)
    assert f.raw["flags"]["supercell_not_folded"] is True
    assert 0.0099 < f.raw["fold_deviation_a"] < 0.0101


@pytest.mark.parametrize("edit", ["no supercell", "no lammps key", "more atoms", "fewer atoms"])
def test_a_record_that_disagrees_raises_value_error(tmp_path, edit):
    """REV-W19 finding 11: h3-hBN-opt's record (golden hBN-opt/job.mace.json, ``supercell`` 5 5 1, 2 input atoms:
    50 atoms, as its job_final.data and job_final.lammpstrj) edited: the ``supercell`` key removed, ``lammps``
    emptied, or ``n_input_atoms`` 3 or 1 (75 or 25 atoms, not the files' 50). ``final_structure`` and ``facts``
    raise one ``ValueError`` (what the queue callback catches), never a KeyError, an IndexError or a wrong cell."""
    out = assemble("h3-hBN-opt", tmp_path / "h")
    side = out.parent / "job.mace.json"
    record = json.loads(side.read_text(encoding="utf-8"))
    if edit == "no supercell":
        del record["lammps"]["supercell"]
    elif edit == "no lammps key":
        record["lammps"] = {"n_input_atoms": 2}
    else:
        record["lammps"]["n_input_atoms"] = 3 if edit == "more atoms" else 1
    side.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="job"):
        read.final_structure(out)
    with pytest.raises(ValueError, match="job"):
        read.facts(out)


def test_supercell_copies_is_a_known_provenance_key():
    assert "supercell_copies" in PROVENANCE_KEYS
    s = Structure(numbers=(6,), positions=((0.0, 0.0, 0.0),), lattice=(None, None, None),
                  provenance=(("supercell_copies", "1 1 1"),))
    assert dict(s.provenance) == {"supercell_copies": "1 1 1"}


# --- (4) frames keep pbc ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("rid,pbc,copies", [("h5-EC-md", (False, False, False), "1 1 1"),
                                            ("h5-hBN-md", (True, True, False), "5 5 1"),
                                            ("h5-polyacetylene-md", (True, False, False), "4 1 1"),
                                            ("h5-diamond-md", (True, True, True), "5 5 5"),
                                            ("h5-SOD-md", (True, True, True), "2 2 2")])
def test_frame_keeps_pbc_and_carries_the_copy_count(tmp_path, rid, pbc, copies):
    # copies: the sidecar's lammps.supercell of each golden (polyacetylene M = 4, SOD M = 8: PL_HP1_REPORT.md §3)
    out = assemble(rid, tmp_path / rid)
    ref = read.trajectory_of(handle(out.parent))
    for i in (0, -1):
        s = read.frame(handle(out.parent), i)
        assert s.pbc == pbc == ref.pbc
        keys = [k for k, _ in s.provenance]
        for key in ("supercell_copies", "frame", "trajectory_sha256", "code"):
            assert keys.count(key) == 1, (key, s.provenance)
        prov = dict(s.provenance)
        assert prov["supercell_copies"] == copies and prov["code"] == "lammps"
        assert prov["frame"] == str(i % ref.n_frames) and prov["trajectory_sha256"] == ref.sha256
        n = [int(x) for x in copies.split()]
        assert len(s.numbers) == n[0] * n[1] * n[2] * sidecar(out.parent)["lammps"]["n_input_atoms"]


def test_frame_lattice_is_n_times_the_input_cell(tmp_path):
    out = assemble("h5-hBN-md", tmp_path / "h")
    s = read.frame(handle(out.parent), 0)
    inp = read.input_structure(out.parent / "job.lmp")
    for i in range(2):
        assert s.lattice[i] == pytest.approx(tuple(5 * x for x in inp.lattice[i]), abs=1e-10)
    assert s.lattice[2] is None


# --- (5) the trajectory reference --------------------------------------------------------------------------------

#: the dump's own frame spacing: TIMESTEP 0 … 1000 in the dump (10 equal gaps of 100 steps for the 11-frame dumps,
#: one of 1000 for the 2-frame ones) x dt 0.001 ps (EC-md/job.lmp:38) x 1000 fs/ps; the input's dump line says every
#: 10 steps, but PL-HP1 thinned these dumps (REV-P1-A 25)
@pytest.mark.parametrize("rid,frames,stride_fs", [("h5-EC-md", 11, 100.0), ("h5-hBN-md", 11, 100.0),
                                                  ("h5-polyacetylene-md", 11, 100.0), ("h5-diamond-md", 2, 1000.0),
                                                  ("h5-SOD-md", 2, 1000.0)])
def test_trajectory_ref(tmp_path, rid, frames, stride_fs):
    # frames: PL-HP1 kept 11 dump frames (EC, hBN, polyacetylene) or 2 (diamond, SOD) (PL_HP1_REPORT.md §6)
    out = assemble(rid, tmp_path / rid)
    ref = read.trajectory_of(handle(out.parent))
    assert ref.fmt == "lammps-dump" and ref.code == "lammps" and ref.variable_cell is False
    assert ref.n_frames == frames
    # timesteps 0 and 1000 (the dump's first and last ITEM: TIMESTEP) x timestep 0.001 ps (EC-md/job.lmp:38)
    assert ref.time_ps == (0.0, 1.0)
    assert ref.stride_fs == pytest.approx(stride_fs)
    assert Path(ref.path).name == "job.lammpstrj"


@pytest.mark.parametrize("rid", ["h2-EC-sp", "h3-hBN-opt"])
def test_sp_and_opt_have_no_trajectory(tmp_path, rid):
    out = assemble(rid, tmp_path / rid)
    assert read.trajectory_of(handle(out.parent)) is None


# --- (6) the thermo series ---------------------------------------------------------------------------------------

def test_thermo_series_3d(tmp_path):
    out = assemble("h5-diamond-md", tmp_path / "d")
    t = read.thermo_series(handle(out.parent))
    assert set(t.series) == {"potential_energy_ev", "kinetic_energy_ev", "energy_ev", "temperature_k",
                             "pressure_gpa", "volume_a3", "density_g_cm3"}
    for key in t.series:
        series_unit(key)
    # h5-diamond-md/job.log:91 (step 1000): time 1, temp 305.883327482898, pe 67.8802098607522,
    # press 260881.26426724 bar -> 26.088126426724 GPa (/ 1e4), the whole supercell (no division by M)
    assert t.time_ps[0] == 0.0 and t.time_ps[-1] == 1.0
    assert t.series["potential_energy_ev"][-1] == 67.8802098607522
    assert t.series["temperature_k"][-1] == 305.883327482898
    assert t.series["pressure_gpa"][-1] == pytest.approx(26.088126426724, rel=1e-15)
    assert len(t.time_ps) == 11                       # the trimmed block keeps 11 rows (job.log:79)


@pytest.mark.parametrize("rid", ["h5-EC-md", "h5-hBN-md", "h5-polyacetylene-md"])
def test_thermo_series_low_dimensions_have_no_pressure(tmp_path, rid):
    out = assemble(rid, tmp_path / rid)
    t = read.thermo_series(handle(out.parent))
    assert set(t.series) == {"potential_energy_ev", "kinetic_energy_ev", "energy_ev", "temperature_k"}


def test_thermo_series_of_the_whole_md_block(tmp_path):
    """The untrimmed h5-EC-md run block (PL-C's cut): 1000 steps at stride 10 = 101 rows and frames, the last
    step equal to the script's ``run 1000`` (EC-md/job.lmp:49)."""
    out = assemble("h5-EC-md-whole", tmp_path / "w")
    t = read.thermo_series(handle(out.parent))
    assert len(t.time_ps) == 101
    assert t.time_ps[-1] == 1.0
    ref = read.trajectory_of(handle(out.parent))
    assert ref.n_frames == 101 and ref.time_ps == (0.0, 1.0)
    assert read.last_value(read.Run(out).run_block(), "step") == 1000


# --- (7) the MD intent ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("gid,thermostat,friction", [("EC-md", "langevin", 0.01), ("EC-md-nh", "nose-hoover", None)])
def test_md_intent_equals_the_writers(tmp_path, gid, thermostat, friction):
    # friction 1 / (0.1 ps x 1000) = 0.01 / fs (EC-md/job.lmp:42 "fix mace_tstat all langevin 298.15 298.15 0.1
    # 778"); Nosé-Hoover's 0.1 is Tdamp, no friction (EC-md-nh/job.lmp:40)
    folder = tmp_path / gid
    folder.mkdir()
    for f in (GOLDEN / gid).iterdir():
        _put(f, folder)
    got = read.md_intent_from_input(folder / "job.lmp")
    want = MDIntent.from_dict(sidecar(folder)["run"]["md"])     # the writer's _md_intent, recorded
    assert got == want
    assert got.thermostat == thermostat and got.friction_per_fs == friction and got.seed == 777


# --- (8) the input structure round trip --------------------------------------------------------------------------

def _golden_cases():
    from test_codes_lammps_write import CASES
    return [(gid, sid) for gid, sid, *_ in CASES]


@pytest.mark.parametrize("gid,sid", _golden_cases())
def test_input_structure_round_trip(tmp_path, gid, sid):
    pytest.importorskip("ase", reason="the factory structures are built with ASE (tests/test_codes_lammps_write.py)")
    from test_codes_lammps_write import STRUCTURES
    want = STRUCTURES[sid]()
    folder = tmp_path / gid
    folder.mkdir()
    for f in (GOLDEN / gid).iterdir():
        _put(f, folder)
    got = read.input_structure(folder / "job.lmp")
    assert got.numbers == want.numbers and got.pbc == want.pbc
    worst = max(abs(a - b) for p, q in zip(got.positions, want.positions) for a, b in zip(p, q))
    assert worst <= 1e-10, (gid, worst)
    for u, v in zip(got.lattice, want.lattice):
        assert (u is None) == (v is None)
        if u is not None:
            assert max(abs(a - b) for a, b in zip(u, v)) <= 1e-10, (gid, u, v)


# --- (9) the default-name fallback (U1) --------------------------------------------------------------------------

def test_default_header_names_fall_back(tmp_path):
    """Documented edit: h2-EC-sp/job.log's final header (``step pe evdwl ...``, as colname prints it) replaced
    by LAMMPS's default names (src/thermo.cpp Thermo::parse_fields: Step PotEng E_vdwl E_bond E_angle E_dihed
    E_impro Press Pxx Pyy Pzz Pxy Pxz Pyz Volume); no PL-HP1 log shows them (every input sets colname)."""
    plain = read.facts(assemble("h2-EC-sp", tmp_path / "a"))
    out = assemble("h2-EC-sp", tmp_path / "b")
    lines = out.read_text().splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.split()[:2] == ["step", "pe"])
    lines[k] = ("Step PotEng E_vdwl E_bond E_angle E_dihed E_impro Press Pxx Pyy Pzz Pxy Pxz Pyz Volume")
    out.write_text("\n".join(lines) + "\n")
    run = read.Run(out)
    assert run.final_block()["names"] == "default"
    assert read.facts(out).energy_ev == plain.energy_ev


# --- (10) the version --------------------------------------------------------------------------------------------

def test_detect_version(lammps, tmp_path):
    # line 1 of every PL-HP1 log: "LAMMPS (2 Aug 2023 - Update 2)" (PL_HP1_REPORT.md §4 L1); the module name of
    # PL.md:23
    out = assemble("h2-EC-sp", tmp_path / "e")
    assert lammps.detect_version(out.read_text()[:65536]) == "2Aug2023_update2"
    assert lammps.detect_version("module load LAMMPS/2Aug2023_update2-foss-2023a-kokkos") == "2Aug2023_update2"
    assert lammps.detect_version("LAMMPS (29 Aug 2024)") == "29Aug2024"
    assert lammps.detect_version("no banner") is None


# --- (11) the extxyz writer --------------------------------------------------------------------------------------

def _flat(rows):
    return [float(x) for row in rows for x in row]


def test_extxyz_md_and_opt_read_back_by_ase(tmp_path):
    ase_io = pytest.importorskip("ase.io", reason="the read-back check uses ASE's extxyz reader")
    md = assemble("h5-hBN-md", tmp_path / "md")
    h = handle(md.parent)
    ref = read.trajectory_of(h)
    frames = [read.frame(h, i) for i in range(ref.n_frames)]
    t = read.thermo_series(h)
    info = [{"step": 100 * i, "time_ps": t.time_ps[i], "energy": t.series["potential_energy_ev"][i],
             "temperature_k": t.series["temperature_k"][i]} for i in range(len(frames))]
    path = read.write_extxyz(frames, tmp_path / "job_traj.extxyz", info_per_frame=info)
    back = ase_io.read(str(path), index=":")
    assert len(back) == len(frames)
    for s, a in zip(frames, back):
        assert tuple(bool(x) for x in a.pbc) == s.pbc
        assert _flat(a.get_positions().tolist()) == pytest.approx(_flat(s.positions), abs=1e-12)
        for i in range(2):
            assert list(a.cell[i]) == pytest.approx(list(s.lattice[i]), abs=1e-12)
        assert "forces" not in a.arrays
    opt = assemble("h3-hBN-opt", tmp_path / "opt")
    run = read.Run(opt)
    s, *_ = read.final_structure_of(run)
    forces = read.facts(opt).raw["forces_ev_per_a"]
    path = read.write_extxyz([s], tmp_path / "job.final.extxyz", info_per_frame=[{"forces": forces}])
    a = ase_io.read(str(path), index=":")[0]
    assert _flat(a.get_positions().tolist()) == pytest.approx(_flat(s.positions), abs=1e-12)
    got = a.arrays.get("forces") if "forces" in a.arrays else a.get_forces()
    assert _flat(got.tolist()) == pytest.approx(_flat(forces), abs=1e-12)


# --- (12) the 2D stress per area ---------------------------------------------------------------------------------

def test_2d_stress_per_area(tmp_path):
    # h3-hBN-opt/job.log:135: pxx 13002.3709798788 bar, vol 3936.74502514781 Å³; the final box 12.52 x
    # 10.8426380553812 (job_final.data:14-15), so L_z = vol / (lx ly) = 29.0 Å (the hBN box zlo..zhi -14.5..14.5)
    f = read.facts(assemble("h3-hBN-opt", tmp_path / "h"))
    lz = 3936.74502514781 / (12.52 * 10.8426380553812)
    assert lz == pytest.approx(29.0, abs=1e-9)
    assert f.raw["stress_2d_gpa_a"][0][0] == pytest.approx(13002.3709798788 / 1e4 * lz, rel=1e-14)
    assert f.raw["pressure_gpa"] is None and f.raw["stress_gpa"] is None


def test_2d_stress_is_rotated_into_maces_frame(tmp_path):
    """REV-W19 nit 23. Documented edits of h3-hBN-opt: job.log:135's pxy -1.8242395697103e-11 -> 5000 bar (hBN's
    in-plane stress is isotropic, so a rotation alone would change nothing), and the record's ``rotation`` the
    identity -> R = [[c, -s, 0], [s, c, 0], [0, 0, 1]], c = cos 30°, s = sin 30° (a 2D cell whose a is not along
    x). The in-plane block of Rᵀ · P_L · R by hand: xx = c² pxx + 2cs pxy + s² pyy, yy = s² pxx - 2cs pxy + c² pyy,
    xy = cs (pyy - pxx) + (c² - s²) pxy."""
    out = assemble("h3-hBN-opt", tmp_path / "h")
    pxx, pyy, pxy = 13002.3709798788, 13002.3709798753, 5000.0
    text = out.read_text()
    assert text.count(" -1.8242395697103e-11 ") == 1
    out.write_text(text.replace(" -1.8242395697103e-11 ", " 5000 "))
    side = out.parent / "job.mace.json"
    record = json.loads(side.read_text(encoding="utf-8"))
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    record["lammps"]["rotation"] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    side.write_text(json.dumps(record), encoding="utf-8")
    got = read.facts(out).raw["stress_2d_gpa_a"]
    lz = 3936.74502514781 / (12.52 * 10.8426380553812)
    want = [[c * c * pxx + 2 * c * s * pxy + s * s * pyy, c * s * (pyy - pxx) + (c * c - s * s) * pxy],
            [c * s * (pyy - pxx) + (c * c - s * s) * pxy, s * s * pxx - 2 * c * s * pxy + c * c * pyy]]
    for i in range(2):
        for j in range(2):
            assert got[i][j] == pytest.approx(want[i][j] / 1e4 * lz, rel=1e-12)
    assert got[0][1] != pytest.approx(pxy / 1e4 * lz, rel=1e-3)          # not the LAMMPS-frame value


def test_extxyz_quotes_a_text_value(tmp_path):
    """REV-W19 nit 24: an info value with a space is quoted, so the extxyz header still parses."""
    s, *_ = read.final_structure_of(read.Run(assemble("h3-hBN-opt", tmp_path / "h")))
    path = read.write_extxyz([s], tmp_path / "job.final.extxyz", info_per_frame=[{"note": "two words", "step": 3}])
    assert path.read_text().splitlines()[1].endswith(' note="two words" step=3')
    ase_io = pytest.importorskip("ase.io", reason="the read-back check uses ASE's extxyz reader")
    a = ase_io.read(str(path))
    assert a.info["note"] == "two words" and a.info["step"] == 3


def test_3d_pressure_and_stress(tmp_path):
    # h2-diamond-sp/job.log:73: press 256040.400203689 bar -> 25.6040400203689 GPa; pxx 256040.400203691
    f = read.facts(assemble("h2-diamond-sp", tmp_path / "d"))
    assert f.raw["pressure_gpa"] == pytest.approx(25.6040400203689, rel=1e-15)
    trace = sum(f.raw["stress_gpa"][i][i] for i in range(3)) / 3        # the trace is rotation-invariant
    assert trace == pytest.approx(25.6040400203689, rel=1e-12)


# --- (13) imports and the backend's members ----------------------------------------------------------------------

def test_reader_and_classifier_import_no_heavy_module(tmp_path):
    out = assemble("h3-hBN-opt", tmp_path / "h")
    code = ("import sys\nfrom pathlib import Path\nfrom mace.codes.lammps import read, classify\n"
            "p = Path(sys.argv[1])\nread.facts(p)\nclassify.classify(p)\nread.final_structure(p)\n"
            "print(' '.join(sorted(sys.modules)))\n")
    proc = subprocess.run([sys.executable, "-c", code, str(out)], cwd=str(REPO_ROOT), env=minimal_env(),
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = set(proc.stdout.split())
    heavy = sorted(m for m in loaded if m in ("numpy", "ase") or m.startswith(("numpy.", "ase.")))
    assert heavy == []


def test_backend_members_are_real(lammps, tmp_path):
    """The PL-C members of LammpsBackend delegate to read/classify (no NotImplementedError)."""
    assert lammps.classify(tmp_path / "x.log") == ("unknown", None)
    out = assemble("h5-EC-md", tmp_path / "md")
    h = handle(out.parent)
    assert lammps.thermo_series(h).time_ps[-1] == 1.0
    assert lammps.trajectory_of(h).n_frames == 11
    assert lammps.frame(h, 0).pbc == (False, False, False)
    assert lammps.md_intent_from_input(out.parent / "job.lmp").thermostat == "langevin"
    assert lammps.facts(out).energy_ev == 1.17962442770977        # h5-EC-md/job.log:157, M = 1
    assert lammps.final_structure(out).pbc == (False, False, False)
    assert len(lammps.input_structure(out.parent / "job.lmp").numbers) == 10


@pytest.mark.parametrize("rid", DUMP_ONLY)
def test_dump_only_rows_read_their_final_structure(tmp_path, rid):
    """Rows that kept only ``job_final.lammpstrj`` (MANIFEST): the reader takes the final dump."""
    out = assemble(rid, tmp_path / rid)
    s = read.final_structure(out)
    side = sidecar(out.parent)
    assert s is not None and s.pbc == tuple(i < side["periodicity"] for i in range(3))


def test_missing_record_raises_rf1(tmp_path):
    out = assemble("h2-EC-sp", tmp_path / "e")
    (out.parent / "job.mace.json").unlink()
    with pytest.raises(ValueError, match="not written by MACE"):
        read.facts(out)


def test_the_representative_frame_of_a_thinned_dump(tmp_path):
    """REV-P1-A 25: h5-EC-md's dump keeps 11 frames at TIMESTEP 0, 100, … 1000 (its ITEM: TIMESTEP lines), one per
    thermo row of its 11-row run block; with the dump's own spacing every frame has its row, so the representative
    rule selects one (the last: the series is too short to cut, fallback_last) instead of failing on frame 1."""
    from mace.core.trajectory import FrameRule, select_frames
    out = assemble("h5-EC-md", tmp_path / "ec")
    h = handle(out.parent)
    ref = read.trajectory_of(h)
    choice = select_frames(ref, read.thermo_series(h), FrameRule("representative"))
    assert choice.indices == (10,) and choice.method == "fallback_last"
