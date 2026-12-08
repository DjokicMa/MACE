"""Quantum ESPRESSO and LAMMPS readers, flags and stores, and two engine and lookup edges:

- a LAMMPS MD run's trajectory file is built from one read of its dump, with the frames, times and energies the
  per-frame reads gave (a 10 ps run took minutes after LAMMPS ended);
- a LAMMPS row records its run type as ``calc_subtype`` (the LAMMPS contract, LK34: ``run0``, ``minimize``,
  ``minimize+box_relax``, ``nvt-langevin``, ``nvt-nose-hoover``);
- ``mace convert --code lammps --explain-defaults`` names the default force field;
- ``--qe-vacuum`` applies to a 2D or 1D structure without ``--qe-periodicity`` (the CLI and the GUI's QE pane);
- a CIF given after a three-value flag (``--k-grid 4 4 4 diamond.cif``) is read as the source;
- a follow-up's parent lookup never opens a ``materials.db`` above ``$HOME`` or across a filesystem boundary;
- the Properties tab's Extract of a LAMMPS log stores LAMMPS keys only;
- an OPT3 after ``OPT@qe -> OPT2@crystal`` reads no QE input as its "original OPT" deck.

Fixtures (all committed): LAMMPS run folders assembled from ``tests/data/lammps/MANIFEST.json`` rows by
``tests/test_codes_lammps_read.py``'s rule (h2-diamond-sp, h3-diamond-opt, h7-diamond-opt-boxrelax-uff,
h5-diamond-md, h6-EC-md-nh) and a synthetic 1001-frame dump of 4 atoms written here; the example suite's CIFs
(``examples/suite``: diamond, hBN, polyacetylene); QE's F04 relax run and CRYSTAL's ``dia_opt`` for the engine case.
V2: 25 Å is the vacuum typed; a flat h-BN monolayer has zero thickness, so its written c is the vacuum alone; the
4 4 4 grid is the one typed; UFF4MOF is LAMMPS's first listed model (the LAMMPS contract: the first model is the
default).
"""
import gzip
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from helpers import REPO_ROOT, mace_env
from test_engine_codes import env  # noqa: F401 (a fixture: the engine's isolated folder)

SUITE = REPO_ROOT / "examples" / "suite"
DIAMOND_CIF = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
HBN_CIF = SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"
PA_CIF = SUITE / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif"
TIMEOUT = 300


def _ase():
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")


def _env(tmp):
    env = mace_env(tmp, USER="tester", MACE_FOLDER_SETTINGS="none")
    for k in ("PYTHONPATH", "MACE_DEV_FAKE_CODES"):
        env.pop(k, None)
    site = tmp / "site.toml"
    if not site.exists():
        from test_cli_code_qe import user_site
        from test_submitqe_template import FIXTURE_SITE
        site.write_text(FIXTURE_SITE + user_site(tmp), encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    env["MACE_QE_PSEUDO_ROOT"] = os.environ["MACE_QE_PSEUDO_ROOT"]
    return env


def _mace(tmp, cwd, *argv):
    cwd.mkdir(parents=True, exist_ok=True)
    return subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", *map(str, argv)],
                          cwd=str(cwd), env=_env(tmp), capture_output=True, text=True, timeout=TIMEOUT,
                          stdin=subprocess.DEVNULL)


def _cell(pwi: Path):
    """The three CELL_PARAMETERS rows (Å) of a written .pwi."""
    lines = pwi.read_text().splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("CELL_PARAMETERS"))
    assert "angstrom" in lines[i]
    return [[float(x) for x in lines[i + j].split()] for j in (1, 2, 3)]


# --- the LAMMPS MD trajectory file from one read of the dump ------------------------------------------------------

def _old_frames(out: Path, facts):
    """The trajectory file the per-frame loop wrote (the loop ``write_final_files`` had, kept here as the oracle)."""
    from mace.codes.lammps import extract, read
    handle = extract._handle(out, None)
    ref = read.trajectory_of(handle)
    steps = read.dump_timesteps(read.read_text(Path(ref.path)) or "")
    dt = read.timestep_ps(read.read_text(out.with_suffix(".lmp")))
    try:
        summary = read.thermo_series(handle)
    except ValueError:
        summary = None
    frames, infos = [], []
    for i in range(ref.n_frames):
        frames.append(read.frame(handle, i))
        t = steps[i] * dt
        info = {"step": steps[i], "time_ps": t}
        if summary is not None:
            row = next((k for k, x in enumerate(summary.time_ps) if abs(x - t) <= extract._TIME_TOL_PS), None)
            if row is not None:
                for key, series in (("energy", "potential_energy_ev"), ("temperature_k", "temperature_k")):
                    if series in summary.series:
                        info[key] = summary.series[series][row]
        infos.append(info)
    target = out.with_name("oracle_traj.extxyz")
    read.write_extxyz(frames, target, info_per_frame=infos)
    return target


def _synthetic_md(dest: Path) -> Path:
    """The h5-diamond-md run with its dump replaced by 1001 frames of a 4-atom cell (supercell 2 1 1 of the
    2-atom record): every step 0-1000, two atoms moving by 0.001 Å steps."""
    from test_codes_lammps_read import assemble
    out = assemble("h5-diamond-md", dest)
    side = json.loads((dest / "job.mace.json").read_text())
    lk = side["lammps"]
    lk.update(supercell=[2, 1, 1], multiplicity=2, wrap=[[0, 0, 0]] * 4)
    lk["rule"]["supercell"] = [2, 1, 1]
    (dest / "job.mace.json").write_text(json.dumps(side))
    b = lk["box"]
    xhi, yhi, zhi = 2 * b["xhi"] / 5, b["yhi"] / 5, b["zhi"] / 5
    xy, xz, yz = b["xy"] / 5, b["xz"] / 5, b["yz"] / 5
    a = b["xhi"] / 5
    lines = []
    for step in range(1001):
        d = 0.001 * (step % 7)
        lines += ["ITEM: TIMESTEP", str(step), "ITEM: NUMBER OF ATOMS", "4", "ITEM: BOX BOUNDS xy xz yz pp pp pp",
                  "%r %r %r" % (min(0.0, xy, xz, xy + xz), xhi + max(0.0, xy, xz, xy + xz), xy),
                  "%r %r %r" % (min(0.0, yz), yhi + max(0.0, yz), xz), "%r %r %r" % (0.0, zhi, yz),
                  "ITEM: ATOMS id type x y z"]
        for i, (x, y, z) in enumerate([(0.0, 0.0, 0.0), (0.89 + d, 0.51, 0.36), (a, 0.0, 0.0),
                                       (a + 0.89, 0.51 + d, 0.36)], 1):
            lines.append("%d 1 %.6f %.6f %.6f" % (i, x, y, z))
    (dest / "job.lammpstrj").write_text("\n".join(lines) + "\n")
    return out


@pytest.mark.parametrize("case", ["synthetic-1001", "diamond-md"])
def test_the_md_trajectory_file_reads_the_dump_once(case, tmp_path, monkeypatch):
    from mace.codes.lammps import extract, read
    if case == "diamond-md":
        from test_codes_lammps_read import assemble
        out = assemble("h5-diamond-md", tmp_path / "run")
    else:
        out = _synthetic_md(tmp_path / "run")
    facts = SimpleNamespace(calc_kind="MD", raw={})
    oracle = _old_frames(out, facts)
    calls = {"dump_frames_of": 0, "frame": 0}
    real_of, real_frame = read.dump_frames_of, read.frame

    def dump_frames_of(*a, **k):
        calls["dump_frames_of"] += 1
        return real_of(*a, **k)

    def frame(*a, **k):
        calls["frame"] += 1
        return real_frame(*a, **k)

    monkeypatch.setattr(read, "dump_frames_of", dump_frames_of)
    monkeypatch.setattr(read, "frame", frame)
    written, notes = extract.write_final_files(out, {}, facts)
    assert calls == {"dump_frames_of": 1, "frame": 0}
    assert written == [str(out.with_name("job_traj.extxyz"))] and notes == []
    text = Path(written[0]).read_text()
    assert text == oracle.read_text()
    assert text.count("Lattice=") == (1001 if case == "synthetic-1001" else
                                      read.trajectory_of(extract._handle(out, None)).n_frames)


# --- calc_subtype of a LAMMPS row (LK34) ----------------------------------------------------------------------------

@pytest.mark.parametrize("rid, subtype", [("h2-diamond-sp", "run0"), ("h3-diamond-opt", "minimize"),
                                          ("h7-diamond-opt-boxrelax-uff", "minimize+box_relax"),
                                          ("h5-diamond-md", "nvt-langevin"), ("h6-EC-md-nh", "nvt-nose-hoover")])
def test_a_lammps_row_records_its_run_type(rid, subtype, tmp_path):
    from test_codes_lammps_extract import stored
    from test_codes_lammps_read import assemble
    out = assemble(rid, tmp_path / "run")
    db, cid, _ = stored(tmp_path, out)
    with sqlite3.connect(str(tmp_path / "materials.db")) as conn:
        assert conn.execute("SELECT calc_subtype FROM calculations WHERE calc_id = ?", (cid,)).fetchone()[0] == \
            subtype


# --- --explain-defaults names LAMMPS's default force field -----------------------------------------------------------

def test_explain_defaults_names_the_default_force_field(tmp_path):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copyfile(DIAMOND_CIF, work / DIAMOND_CIF.name)
    p = _mace(tmp_path, work, "convert", "--code", "lammps", DIAMOND_CIF.name, "--calc-type", "MD",
              "--explain-defaults")
    assert p.returncode == 0, p.stderr[-2000:]
    assert "  Force field: UFF4MOF (MACE's default)" in p.stdout.splitlines(), p.stdout[:2000]
    typed = _mace(tmp_path, work, "convert", "--code", "lammps", DIAMOND_CIF.name, "--calc-type", "MD",
                  "--explain-defaults", "--method-forcefield", "UFF")
    assert "  Force field: UFF (yours)" in typed.stdout.splitlines(), typed.stdout[:2000]


# --- --qe-vacuum without --qe-periodicity (2D and 1D) ----------------------------------------------------------------

@pytest.mark.parametrize("cif, d", [(HBN_CIF, 2), (PA_CIF, 1)])
def test_qe_vacuum_applies_to_a_2d_or_1d_structure(cif, d, tmp_path):
    _ase()
    src = tmp_path / "src"
    src.mkdir()
    shutil.copyfile(cif, src / cif.name)
    alone = _mace(tmp_path, tmp_path / "alone", "convert", "--code", "qe", "--batch", "--calc-type", "SP",
                  "--qe-ecutwfc", "82", "--qe-vacuum", "25", src / cif.name)
    assert alone.returncode == 0, alone.stderr[-2000:]
    named = _mace(tmp_path, tmp_path / "named", "convert", "--code", "qe", "--batch", "--calc-type", "SP",
                  "--qe-ecutwfc", "82", "--qe-vacuum", "25", "--qe-periodicity", str(d), src / cif.name)
    assert named.returncode == 0, named.stderr[-2000:]
    (pwi,) = (tmp_path / "alone").glob("*.pwi")
    (ref,) = (tmp_path / "named").glob("*.pwi")
    assert pwi.read_text() == ref.read_text()
    side = json.loads(pwi.with_suffix(".mace.json").read_text())["run"]["options"]
    assert (side["qe.vacuum"]["value"], side["qe.vacuum"]["origin"]) == (25.0, "user")
    assert (side["qe.periodicity"]["value"], side["qe.periodicity"]["origin"]) == (d, "policy")
    if d == 2:                                   # a flat monolayer: c is the vacuum alone
        assert abs(sum(x * x for x in _cell(pwi)[2]) ** 0.5 - 25.0) < 1e-6


def test_the_gui_qe_pane_route_takes_the_vacuum_of_a_2d_cif(tmp_path):
    """The GUI's QE pane posts the vacuum for h-BN: no refusal, and its command (no periodicity flag) writes the
    input the CLI writes."""
    _ase()
    from mace.gui import code_setup
    from test_code_follow import St
    root = tmp_path / "proj"
    root.mkdir()
    shutil.copyfile(HBN_CIF, root / HBN_CIF.name)
    ans = code_setup._checked(St(root), {"selection": {"code": "qe", "calc_type": "SP"},
                                         "values": {"qe.vacuum": 25, "qe.ecutwfc": 82}, "path": HBN_CIF.name})
    assert not isinstance(ans, str), ans
    argv = code_setup.command(St(root), ans)["argv"]
    assert "--qe-vacuum" in argv and "--qe-periodicity" not in argv, argv
    gui = _mace(tmp_path, root, *argv)
    assert gui.returncode == 0, gui.stderr[-2000:]
    (pwi,) = root.glob("*.pwi")
    assert abs(sum(x * x for x in _cell(pwi)[2]) ** 0.5 - 25.0) < 1e-6


# --- a CIF after a three-value flag ----------------------------------------------------------------------------------

def test_a_cif_after_k_grid_is_the_source(tmp_path):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copyfile(DIAMOND_CIF, work / "diamond.cif")
    p = _mace(tmp_path, work, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--qe-ecutwfc", "82",
              "--k-grid", "4", "4", "4", "diamond.cif")
    assert p.returncode == 0, p.stderr[-2000:]
    (pwi,) = work.glob("*.pwi")
    text = pwi.read_text().splitlines()
    i = next(k for k, ln in enumerate(text) if ln.startswith("K_POINTS"))
    assert text[i + 1].split()[:3] == ["4", "4", "4"]


# --- the parent lookup stays below $HOME and on one filesystem -------------------------------------------------------

def _known_db(folder: Path, output: Path):
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(folder / "materials.db"), str(folder / "structures.db"))
    db.create_material("m", "C")
    cid = db.create_calculation("m", "SP", input_file=str(output.with_suffix(".lmp")), work_dir=str(output.parent))
    db.update_calculation_status(cid, "completed", output_file=str(output))
    return folder / "materials.db", cid


def test_the_parent_lookup_stops_at_home_and_at_a_filesystem_boundary(tmp_path, monkeypatch):
    import sqlite3 as sq
    from mace.codes import parent_run
    home = tmp_path / "home"
    run = home / "proj" / "run"
    run.mkdir(parents=True)
    out = run / "job.log"
    out.write_text("LAMMPS\n")
    above, _ = _known_db(tmp_path, out)
    monkeypatch.setenv("HOME", str(home))
    opened = []
    real = sq.connect

    def connect(target, *a, **k):
        opened.append(str(target))
        return real(target, *a, **k)

    monkeypatch.setattr(sq, "connect", connect)
    assert parent_run._queued_calc_id(out) is None
    assert not any(str(above.resolve()) in t for t in opened), opened
    # a database at $HOME itself is read
    _, cid = _known_db(home, out)
    assert parent_run._queued_calc_id(out) == cid
    # a folder on another filesystem (another st_dev) ends the walk before $HOME
    real_dev = parent_run._device
    monkeypatch.setattr(parent_run, "_device", lambda p: -1 if Path(p) == home.resolve() else real_dev(p))
    opened.clear()
    assert parent_run._queued_calc_id(out) is None
    assert not any(str((home / "materials.db").resolve()) in t for t in opened), opened


# --- the Properties tab's Extract of a LAMMPS log ----------------------------------------------------------------------

def test_the_extract_route_on_a_lammps_log_stores_lammps_keys_only(tmp_path):
    """The route (``mace analyze --extract-properties --output-file <log> --register --register-output-only``, the
    GUI's argv) stores on a LAMMPS row the keys LAMMPS's own extractor gives for the run, and nothing of the CRYSTAL
    extractor's (its spin and magnetism keys, its provenance)."""
    from mace.codes.lammps import extract
    from mace.gui import properties_routes as PR
    from test_codes_lammps_read import assemble
    out = assemble("h2-diamond-sp", tmp_path / "runs")
    own = {k for k, v in extract.extract(out, "m", "c").items() if v is not None}
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME",
                                                             "PYTHONPATH")}
    env.update(OMP_NUM_THREADS="1", MACE_SITE_CONFIG=str(tmp_path / "site.toml"), HOME=str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    (tmp_path / "site.toml").write_text("", encoding="utf-8")
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner",
                        *PR.extract_argv("runs/job.log", "runs/materials.db")], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    with sqlite3.connect(str(tmp_path / "runs" / "materials.db")) as conn:
        (code,) = conn.execute("SELECT code FROM calculations").fetchone()
        names = {r[0]: r[1] for r in conn.execute("SELECT property_name, extractor_script FROM properties")}
        prov = conn.execute("SELECT property_value_text FROM properties WHERE property_name = "
                            "'extraction_provenance'").fetchone()
    assert code == "lammps"
    assert names and not {"spin_polarized", "magnetic_classification"} & set(names), sorted(names)
    assert set(names) <= own, sorted(set(names) - own)
    assert set(names.values()) == {extract.EXTRACTOR_SCRIPT}
    assert prov is None or json.loads(prov[0]).get("extractor") == extract.EXTRACTOR_SCRIPT


# --- OPT3 after OPT@qe -> OPT2@crystal reads no QE input as its first OPT deck --------------------------------------

def test_opt3_after_a_qe_opt_reads_only_crystal_decks(env, monkeypatch):
    from test_engine_codes import DATA, _put, engine, plan
    tmp_path, _ = env
    plan(tmp_path, ["OPT", "OPT2", "OPT3"], {"OPT": {"code": "qe", "calculation_type": "OPT"},
                                             "OPT2": {"calculation_type": "OPT"},
                                             "OPT3": {"calculation_type": "OPT"}})
    eng = engine(tmp_path)
    f04 = DATA / "qe" / "F04_diamond_relax" / "F04_diamond_relax"
    _put(eng, tmp_path, "step_001_OPT", "dia_qe", {".pwi": f04.with_suffix(".pwi"), ".pwo": f04.with_suffix(".pwo")},
         "OPT", "dia", code="qe", workflow_step=1)
    base = DATA / "existing_calcs" / "dia_opt"
    opt2 = _put(eng, tmp_path, "step_002_OPT2", "dia_opt2", {".d12": base.with_suffix(".d12"),
                                                            ".out": base.with_suffix(".out")},
                "OPT", "dia", workflow_step=2, workflow_calc_type="OPT2")
    seen = []

    class Stop(Exception):
        pass

    def isolated(material_id, name, files):
        seen.append([Path(f) for f in files])
        raise Stop

    monkeypatch.setattr(eng, "create_isolated_calculation_directory", isolated)
    from test_engine_codes import WID
    eng._step_wid = WID                  # the workflow execute_workflow_step works in (the plan's codes apply)
    with pytest.raises(Stop):
        eng.generate_numbered_calculation(opt2, "OPT3")
    (files,) = seen
    deck = Path(eng.db.get_calculation(opt2)["input_file"])
    assert [f.suffix for f in files] == [".out", ".d12"] and files[1] == deck, files
