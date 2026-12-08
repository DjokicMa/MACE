"""A CRYSTAL OPT feeds the development fake MD and MC codes, and an MD frame feeds a CRYSTAL SP, end to end
(P8-J2; CODES §6 G5, Q9, the facets and the domain-D note; CORE §3 ``FrameRule``, ``select_frames``).

The legs, as in ``tests/test_fake_code_e2e.py`` (P8-J1), whose leg A and helpers this file reuses:

* leg A, the CRYSTAL OPT: the suite's diamond deck through ``mace_cli submit --track`` with fake SLURM,
  the suite output placed, the real completion callback (once for the module; each test copies the
  database);
* leg B', the fake child: ``tests/fake_chain_md.py`` (P8-J1's ``tests/fake_chain.py`` and its job
  fragment, unchanged) runs fake_md NVT at 300 K or fake_mc GCMC (``muvt``, one reservoir) and stores
  what it gives through the existing tables only: the trajectory as a ``files`` row, its thermo series
  and the MC loading series as ``property_blobs`` rows, the averages and the isotherm point as
  ``properties`` rows;
* leg C, the CRYSTAL SP of an MD frame: the frame a ``FrameRule`` picks (``last``, then
  ``representative``) written as a CIF with ``ase.io.write``, turned into a deck by
  ``mace_cli convert --batch`` with ``tests/data/fake_code/cif2d12_options.json``, submitted by
  ``mace_cli submit --track`` with fake SLURM, the suite's diamond SP output placed and the real
  completion callback run. ``mace_cli submit`` takes no parent, so the driver links the SP row to the MD
  row (``prerequisite_calc_id``) and records the frame under the test-only settings key
  ``e2e_geometry_frame`` (the real field is PQ-G's ``RunRecord.geometry_frame``).

Refusal texts are never copied here: each is compared with what MACE gives in this process at run
time. ``MACE_DEV_FAKE_CODES`` is never set.
"""
import hashlib
import json
import lzma
import math
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from array_helpers import callback, rows
from conftest import REPO_ROOT
from fake_code import dev_fakes  # noqa: F401 (a fixture)
from fake_slurm import FakeSlurm
from mace.codes import base
from mace.codes import handoff as codes_handoff
from mace.core.calculation import CalculationSpec, intent_of
from mace.core.dynamics import MDIntent, Reservoir
from mace.core.methods import MethodDescriptor
from mace.core.run import RunHandle
from mace.core.structure import Structure
from mace.core.trajectory import FrameRule, select_frames
from mace.methods import descriptor
from test_fake_code_e2e import (DIAMOND_OPT, DIAMOND_SP, LEG_B_FIRST_ID, _assert_clean, _env, _ok, _suite_id,
                                copy_db, leg_a, leg_b_env, parent_of, properties_of, schema_of)
from test_fake_code_e2e import _children_before  # noqa: F401 (an autouse fixture)

pytestmark = pytest.mark.xdist_group("fake_e2e")

MACE_CLI = REPO_ROOT / "mace_cli"
DRIVER = REPO_ROOT / "tests" / "fake_chain_md.py"
OPTIONS = REPO_ROOT / "tests" / "data" / "fake_code" / "cif2d12_options.json"
# leg C's fake SLURM numbers its jobs away from leg A's (5000) and leg B's (7000): slurm_job_id is UNIQUE
LEG_C_FIRST_ID = {"last": 8000, "representative": 8100}
TIMEOUT = 600
UFF = MethodDescriptor("forcefield", "UFF")
# NVT at 300 K, 1000 steps of 1 fs, every step kept: fake_md writes steps // stride + 1 frames
# (mace/codes/devfakes/fake_md.py, _md_output), so the last frame's index is 1000. Its series decay as
# exp(-k/10) per frame k and stop changing once 0.5 e^(-k/10) eV and 150 e^(-k/10) K drop below half an
# ulp of 2 eV and of 300 K (k > 354 and k > 362), inside the first half, so MSER-5 finds a
# cut and the representative rule picks a frame before the last (with 201 frames it falls back to the last)
MD =MDIntent(ensemble="nvt", temperature_k=300.0, steps=1000, stride=1)
MUVT = MDIntent(ensemble="muvt", reservoirs=(Reservoir("CO2", mu_ev=-0.3),))
# the symmetry tolerance of the CIF route: NewCifToD12's spglib symprec when the options file names none
# (Crystal_d12/NewCifToD12.py:2574, options.get("symmetry_tolerance", 1e-5)); cif2d12_options.json names none
SYMPREC = 1e-5
# Printed precision of the two writers between the frame and the SP deck:
# * the CIF (ase.io.write): cell parameters as f'{name:20} {value}' (ase 3.25.0 ase/io/cif.py:671; 3.29.0
#   :672) and fractional coordinates as '{}' (3.25.0 :852; 3.29.0 :853), Python's shortest repr, which
#   reads back to the same float: no rounding;
# * the d12 (NewCifToD12): cell lengths '%.8f' and angles '%.6f' (Crystal_d12/d12_constants.py:3026), so
#   |da| <= 5e-9 Å and |dangle| <= 5e-7° = 8.7e-9 rad; fractional coordinates '%.10f'
#   (Crystal_d12/NewCifToD12.py:2224), so |df| <= 5e-11.
# With every |a_i| < 3 Å (asserted), a lattice vector moves at most 5e-9 + 3 Å x 2 x 8.7e-9 = 5.7e-8 Å
# and an atom at most sum_i(|df| |a_i| + |f_i| |da_i|) <= 3 x (1.5e-10 + 5.7e-8) = 1.7e-7 Å.
# The comparison allows 1e-6 Å (that bound plus room for spglib's float arithmetic).
MAX_CELL = 3.0
GEOMETRY_TOL = 1e-6


# --- the driver -----------------------------------------------------------------------------------

def drive(tmp_path, env, request, tag):
    """Run ``tests/fake_chain_md.py`` on ``request``; its one JSON summary line."""
    path = tmp_path / (tag + ".json")
    path.write_text(json.dumps(request))
    p = _ok(subprocess.run([sys.executable, "-I", str(DRIVER), str(path)], cwd=str(tmp_path), env=env,
                           capture_output=True, text=True, timeout=TIMEOUT))
    lines = p.stdout.strip().splitlines()
    assert len(lines) == 1, p.stdout[-3000:]
    return json.loads(lines[0])


def md_child(md=MD, method=UFF):
    return {"code": "fake_md", "calc_type": "MD", "method": method.to_dict(), "md": md.to_dict(), "settings": {}}


def mc_child(md=MUVT):
    return {"code": "fake_mc", "calc_type": "MC", "method": UFF.to_dict(), "md": md.to_dict(), "settings": {}}


def leg_b(diamond, tmp_path, action, kid, db=None, job_name="dia_md"):
    """Leg B': the fake child through the driver, with leg B's fake SLURM."""
    fake_b, env = leg_b_env(tmp_path)
    req = {"action": action, "parent": parent_of(diamond["row"]), "child": kid, "work_dir": str(tmp_path / job_name),
           "job_name": job_name, "db": None if db is None else str(db)}
    return fake_b, env, drive(tmp_path, env, req, tag=job_name)


def leg_c(tmp_path, md_run, rule):
    """Leg C: the frame ``rule`` picks, as a CIF, through ``mace convert --batch`` and ``mace submit
    --track`` (the database is ``tmp_path/materials.db``), the suite's diamond SP output placed, the real
    completion callback, then the driver's link to the MD row."""
    root = tmp_path / ("sp_" + rule)
    cifs = root / "cif"
    cifs.mkdir(parents=True)
    fake = FakeSlurm(root / "fs_c", state={"next_id": LEG_C_FIRST_ID[rule]})
    env = _env(tmp_path, fake)
    frame = drive(tmp_path, env, {"action": "frame", "parent": md_run, "frame": rule,
                                  "cif": str(cifs / "diamond.cif")}, tag="frame_" + rule)
    _ok(subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--batch", "--options_file",
                        str(OPTIONS), "--cif_dir", str(cifs)], cwd=str(cifs), env=env, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=TIMEOUT))
    (deck,) = sorted(cifs.glob("*.d12"))
    db = tmp_path / "materials.db"
    before = rows(db)
    _ok(subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "submit", "--track", str(deck)],
                       cwd=str(tmp_path), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       timeout=TIMEOUT))
    (sb,) = fake.calls("sbatch")
    m = re.search(r'^export MACE_DB_PATH="([^"]+)"$', sb["script_text"], re.M)
    assert m and Path(m.group(1)) == db.resolve(), sb["script_text"][-3000:]
    (calc_id,) = set(rows(db)) - set(before)
    row = rows(db)[calc_id]
    assert row["status"] == "submitted", row
    out = Path(row["input_file"]).with_suffix(".out")
    out.write_bytes(lzma.decompress((DIAMOND_SP / "diamond_sp.out.xz").read_bytes()))
    job = row["slurm_job_id"]
    fake.remove_record(job)
    fake.update(sacct={job: [[job, "COMPLETED", "2026-11-02T12:00:00"]]})
    cb = callback(env, out.parent, db, mode="completion", extra_env={"MACE_DB_PATH": str(db)})
    assert cb.returncode == 0, cb.stdout[-4000:] + cb.stderr[-2000:]
    link = drive(tmp_path, env, {"action": "link", "db": str(db), "calc_id": calc_id,
                                 "parent_calc_id": md_run["calc_id"], "rule": rule, "index": frame["index"]},
                 tag="link_" + rule)
    return {"frame": frame, "deck": deck, "row": rows(db)[calc_id], "fake": fake, "link": link}


# --- the database ---------------------------------------------------------------------------------

def blobs_of(db, calc_id):
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return {r["property_name"]: dict(r) for r in conn.execute(
            "SELECT * FROM property_blobs WHERE calc_id = ?", (calc_id,))}


def files_of(db, calc_id):
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM files WHERE calc_id = ?", (calc_id,))]


def material_ids(db):
    with sqlite3.connect(str(db)) as conn:
        return sorted(r[0] for r in conn.execute("SELECT material_id FROM materials"))


# --- the frame's geometry -------------------------------------------------------------------------

def standard_cell(structure):
    """``structure`` reduced to spglib's standard primitive cell at the CIF route's tolerance: the same
    reduction for the frame and the deck, whatever cell and orientation the d12 writer chose."""
    np = pytest.importorskip("numpy")
    spglib = pytest.importorskip("spglib")
    lattice = np.array(structure.lattice, dtype=float)
    frac = np.linalg.solve(lattice.T, np.array(structure.positions, dtype=float).T).T % 1.0
    got = spglib.standardize_cell((lattice, frac, list(structure.numbers)), to_primitive=True,
                                  no_idealize=False, symprec=SYMPREC)
    assert got is not None, structure
    return got


def cell_distance(a, b):
    """The largest difference (Å) between two standard cells: lattice vectors, then each atom's
    periodic distance to the nearest atom of the same element in the other cell."""
    import numpy as np
    (la, pa, na), (lb, pb, nb) = standard_cell(a), standard_cell(b)
    if sorted(na) != sorted(nb) or la.shape != lb.shape:
        return math.inf
    worst = float(np.abs(la - lb).max())
    for x, z in zip(pa, na):
        d = [np.linalg.norm(((x - y + 0.5) % 1.0 - 0.5) @ la) for y, zb in zip(pb, nb) if zb == z]
        worst = max(worst, min(d))
    return worst


# --- leg A, once for the module ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def diamond(tmp_path_factory):
    return leg_a(tmp_path_factory.mktemp("diamond_a"), DIAMOND_OPT, "diamond_opt")


# --- 1. CRYSTAL OPT -> fake_md NVT -> CRYSTAL SP of a frame ------------------------------------------

def test_opt_md_sp_chain(diamond, tmp_path, dev_fakes):
    opt = diamond["row"]
    mid = opt["material_id"]
    assert mid == _suite_id(DIAMOND_OPT / "diamond_opt.d12")
    assert len(diamond["fake"].calls("sbatch")) == 1                     # leg A: one sbatch
    db = copy_db(diamond["db"], tmp_path / "materials.db")
    before = schema_of(db)
    fake_b, env, s = leg_b(diamond, tmp_path, "md", md_child(), db=db)
    assert s["verdict"]["status"] in ("ok", "geometry_only"), s["verdict"]
    assert s["job_id"] == str(LEG_B_FIRST_ID) and s["job_rc"] == 0, s.get("job_stderr")
    assert s["classify"] == ["completed", None]
    (sb,) = fake_b.calls("sbatch")                                       # leg B': one sbatch
    assert sb["script"] == s["script"]
    assert s["facet_calls"] and set(s["facet_calls"].values()) == {0}, s["facet_calls"]

    # the MD row under the OPT, and the trajectory only as files + property_blobs + properties rows
    md_id = s["calc_id"]
    md_row = rows(db)[md_id]
    assert (md_row["calc_type"], md_row["status"], md_row["material_id"], md_row["prerequisite_calc_id"]) == (
        "MD", "completed", mid, opt["calc_id"])
    traj = Path(s["trajectory"]["path"])
    (f,) = files_of(db, md_id)
    assert (f["file_type"], f["file_path"], f["file_name"]) == ("trajectory", str(traj), traj.name)
    assert f["checksum"] == hashlib.sha256(traj.read_bytes()).hexdigest() and f["file_size"] == traj.stat().st_size
    thermo = s["output"]["thermo"]
    blobs = blobs_of(db, md_id)
    assert set(blobs) == {"md_thermo_series"}
    assert json.loads(blobs["md_thermo_series"]["property_value_text"]) == thermo
    props = properties_of(db, md_id)
    cut = s["kept_from"]
    want = {"energy_ev": thermo["series"]["potential_energy_ev"][-1]}  # fake_md's energy: the last potential
    for name, values in thermo["series"].items():
        kept = values[cut:]
        want["md_average_" + name] = math.fsum(kept) / len(kept)
    assert {k: v["property_value"] for k, v in props.items()} == want
    assert all(v["property_value_text"] is None for v in props.values())     # no series in properties
    assert len(thermo["time_ps"]) == s["trajectory"]["n_frames"] == MD.steps // MD.stride + 1

    # leg C, once per frame rule (mace convert reads the CIF with ase, which requirements-test.txt, the
    # set CI's main job installs, does not hold)
    pytest.importorskip("ase")
    md_run = s["md_run"]
    backend = dev_fakes["fake_md"]
    run = RunHandle.from_dict(md_run)
    ref, summary = backend.trajectory_of(run), backend.thermo_series(run)
    assert s["kept_from"] == select_frames(ref, summary, FrameRule("representative")).discarded > 0
    opt_structure = Structure.from_dict(s["parent_structure"])
    legs = {}
    for rule in ("last", "representative"):
        c = legs[rule] = leg_c(tmp_path, md_run, rule)
        i = c["frame"]["index"]
        assert i == select_frames(ref, summary, FrameRule(rule)).indices[0]
        assert c["frame"]["provenance"]["frame"] == str(i)
        assert c["frame"]["provenance"]["trajectory_sha256"] == f["checksum"]
        frame = Structure.from_dict(c["frame"]["structure"])
        assert frame.lattice == backend.frame(run, i).lattice and frame.positions == backend.frame(run, i).positions
        assert len(c["fake"].calls("sbatch")) == 1                       # leg C: one sbatch
        sp = c["row"]
        assert (sp["calc_type"], sp["status"], sp["material_id"], sp["prerequisite_calc_id"]) == (
            "SP", "completed", sp["material_id"], md_id), sp
        # S-58: a frame CIF converted and submitted by hand (no lineage record) is its own material, <name>_<folder>
        assert sp["material_id"] != mid and sp["material_id"].startswith(mid + "_"), sp
        assert sp["input_file"] == str(c["deck"]) and c["deck"].name.startswith("diamond_CRYSTAL_SP_")
        assert json.loads(sp["settings_json"])["e2e_geometry_frame"] == {"parent_calc_id": md_id, "rule": rule,
                                                                         "index": i}
        # the SP deck holds the chosen frame (V2: the tolerance's sources are at GEOMETRY_TOL)
        deck = backend_crystal_structure(c["deck"])
        assert all(sum(x * x for x in v) ** 0.5 < MAX_CELL for v in deck.lattice), deck.lattice
        assert cell_distance(deck, frame) <= GEOMETRY_TOL
        assert cell_distance(deck, opt_structure) > 100 * GEOMETRY_TOL   # not the OPT's own geometry
        print("frame rule %s: index %d of %d (%s)" % (rule, i, ref.n_frames, c["frame"]["choice"]["method"]))
    assert legs["last"]["frame"]["index"] == MD.steps // MD.stride
    assert legs["representative"]["frame"]["index"] != legs["last"]["frame"]["index"]
    assert cell_distance(backend_crystal_structure(legs["last"]["deck"]),
                         Structure.from_dict(legs["representative"]["frame"]["structure"])) > 100 * GEOMETRY_TOL

    # S-58: each leg C SP is a material of its own (its frame CIF, converted and submitted by hand, has no lineage
    # record): the OPT's material and the two frames' materials
    ids = material_ids(db)
    assert ids == sorted({mid} | {leg["row"]["material_id"] for leg in legs.values()}) and len(ids) == 3, ids
    assert {r["calc_type"] for r in rows(db).values()} == {"OPT", "MD", "SP"} and len(rows(db)) == 4
    assert schema_of(db) == before
    _assert_clean(tmp_path, s)


def backend_crystal_structure(deck):
    """The structure of a CRYSTAL deck as MACE reads it (``CrystalRead.input_structure``; needs ase)."""
    pytest.importorskip("ase")
    from mace import codes
    got = codes.get("crystal").input_structure(Path(deck))
    assert got is not None, deck
    return got


# --- 2. the MD step never calls an electronic facet --------------------------------------------------

def test_md_never_calls_electronic_facet(diamond, tmp_path, dev_fakes):
    fake_b, env, s = leg_b(diamond, tmp_path, "md", md_child())
    assert s["classify"] == ["completed", None] and s["job_rc"] == 0, s.get("job_stderr")
    # the driver counted every call of fermi/kmesh_of on the MD backend (and CRYSTAL's fermi): none
    assert {"fake_md.fermi", "fake_md.kmesh_of"} <= set(s["facet_calls"]), s["facet_calls"]
    assert set(s["facet_calls"].values()) == {0}, s["facet_calls"]
    md = dev_fakes["fake_md"]
    assert not base.has_facet(md, "electronic")
    with pytest.raises(base.FacetError, match="FAKEMD has no electronic facet: fermi"):
        md.fermi(Path(s["out"]))
    with pytest.raises(base.FacetError, match="FAKEMD has no electronic facet: kmesh_of"):
        md.kmesh_of(Path(s["deck"]))
    _assert_clean(tmp_path, s)


# --- 3. offer() refuses a DFT method on fake_md ---------------------------------------------------------

def test_md_refuses_dft_method(diamond, tmp_path, dev_fakes):
    db = copy_db(diamond["db"], tmp_path / "materials.db")
    before = rows(db)
    kid = md_child(method=descriptor("PBE"))
    fake_b, env, s = leg_b(diamond, tmp_path, "md", kid, db=db, job_name="dia_md_pbe")
    v = s["verdict"]
    assert v["status"] == "refused", v
    parent = RunHandle.from_dict(parent_of(diamond["row"]))
    spec = CalculationSpec(method=descriptor("PBE"), calc_type="MD", code="fake_md", md=MD)
    want = base.offer("fake_md", "MD", codes_handoff.parent_structure(parent)[0], intent_of(spec))
    assert isinstance(want, base.Refusal), want
    assert [(r["reason"], r["axis"]) for r in v["refusals"]] == [(want.reason, want.axis)]
    assert want.axis == "method"
    print("refusal fake_md MD PBE: %s" % want.reason)
    assert not (tmp_path / "dia_md_pbe").exists()
    assert fake_b.calls("sbatch") == [] and fake_b.calls() == []
    assert rows(db) == before
    _assert_clean(tmp_path, s)


# --- 4. CRYSTAL OPT -> fake_mc GCMC -------------------------------------------------------------------

def test_opt_gcmc_chain(diamond, tmp_path):
    from mace.database.materials import MaterialDatabase
    opt = diamond["row"]
    mid = opt["material_id"]
    db = copy_db(diamond["db"], tmp_path / "materials.db")
    before = schema_of(db)
    fake_b, env, s = leg_b(diamond, tmp_path, "mc", mc_child(), db=db, job_name="dia_gcmc")
    assert s["verdict"]["status"] in ("ok", "geometry_only"), s["verdict"]
    assert s["job_rc"] == 0 and s["classify"] == ["completed", None], s.get("job_stderr")
    assert len(fake_b.calls("sbatch")) == 1
    mc_id = s["calc_id"]
    row = rows(db)[mc_id]
    assert (row["calc_type"], row["status"], row["material_id"], row["prerequisite_calc_id"]) == (
        "MC", "completed", mid, opt["calc_id"])
    out = s["output"]
    assert out["reservoir"] == MUVT.reservoirs[0].to_dict()
    # the loading series round-trips through the read API (blobs come back as JSON text)
    got = {(p["calc_id"], p["property_name"]): p
           for p in MaterialDatabase(str(db)).get_material_properties(mid, include_blobs=True)}
    series = got[(mc_id, "mc_loading_series")]
    assert series["property_id"] is None                                  # a property_blobs row
    assert json.loads(series["property_value_text"]) == out["loading_count"]
    assert set(blobs_of(db, mc_id)) == {"mc_loading_series"}
    props = properties_of(db, mc_id)
    assert set(props) == {"mc_average_loading_count", "mc_isotherm_point"}
    assert props["mc_average_loading_count"]["property_value"] == out["average_loading_count"]
    assert json.loads(props["mc_isotherm_point"]["property_value_text"]) == {
        "reservoir": out["reservoir"], "average_loading_count": out["average_loading_count"]}
    assert files_of(db, mc_id) == []
    assert material_ids(db) == [mid]
    assert schema_of(db) == before
    _assert_clean(tmp_path, s)


# --- 5. fake_mc refuses its settings at write time ------------------------------------------------------

@pytest.mark.parametrize("md", [MDIntent(), MDIntent(ensemble="muvt", reservoirs=(
    Reservoir("CO2", mu_ev=-0.3), Reservoir("N2", mu_ev=-0.2)))], ids=["nvt", "two_reservoirs"])
def test_mc_refuses_settings(diamond, tmp_path, dev_fakes, md):
    db = copy_db(diamond["db"], tmp_path / "materials.db")
    before = rows(db)
    fake_b, env, s = leg_b(diamond, tmp_path, "mc", mc_child(md), db=db, job_name="dia_mc_refused")
    spec = CalculationSpec(method=UFF, calc_type="MC", code="fake_mc", md=md)
    want = dev_fakes["fake_mc"]._setting_refusals(spec)
    assert want, md
    assert [(r["reason"], r["axis"]) for r in s["write_refusals"]] == [(r.reason, r.axis) for r in want]
    for r in want:
        print("refusal fake_mc MC %s: %s" % (md.ensemble, r.reason))
    work = tmp_path / "dia_mc_refused"
    assert not work.exists() or list(work.iterdir()) == []
    assert fake_b.calls("sbatch") == [] and fake_b.calls() == []
    assert rows(db) == before
    _assert_clean(tmp_path, s)


# --- 6. nothing is left behind --------------------------------------------------------------------------

def test_cleanup(diamond, tmp_path):
    fake_b, env, s = leg_b(diamond, tmp_path, "md", md_child(), job_name="dia_md_clean")
    assert s["job_rc"] == 0
    for call in fake_b.calls():
        assert call["cwd"].startswith(str(tmp_path) + os.sep), call
    (sb,) = fake_b.calls("sbatch")
    assert sb["script"].startswith(str(tmp_path) + os.sep)
    traj = Path(s["trajectory"]["path"])
    assert str(traj).startswith(str(tmp_path) + os.sep) and traj.parent == Path(s["deck"]).parent
    a_root = str(diamond["root"]) + os.sep
    assert str(diamond["db"]).startswith(a_root) and all(c["cwd"].startswith(a_root) for c in diamond["fake"].calls())
    _assert_clean(tmp_path, s)
