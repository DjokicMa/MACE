"""The 2D potential map (POTM) as POTENTIAL's third type, and 2D maps stored in the database and drawn by
``mace plotting --map``.

CRYSTAL23 manual, POTM (p. 353): ``IDER ITOL`` (IDER 0 the potential, 1 also its first derivatives; ITOL
the penetration tolerance, "suggested value: 5"), then the MAPNET records of the plane (p. 344: NPY, the
unit, COORDINA, the points A, B, C, END). The runs in tests/data/cry_prop/ are CRYSTAL23 runs of decks of
that layout from the example suite's SP wavefunctions (MANIFEST.json): POTM ran on diamond, hBN,
polyacetylene and EC (the manual names molecules, slabs and crystals for the potential, POTC p. 352, and
the polymer ran too); IDER 1 writes five MAPN blocks, the potential (equal to IDER 0's), its three first
derivatives and the field's modulus.
"""
import json
import lzma
import shutil
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
SUITE = REPO_ROOT / "examples" / "suite"
DATA = REPO_ROOT / "tests" / "data" / "cry_prop"
PARENTS = {"diamond": "2-dense-3d/diamond", "hBN": "3-slab-2d/hBN", "polyacetylene": "4-polymer-1d/polyacetylene",
           "EC": "5-molecule-0d/EC"}
# the plane of the diamond run of tests/data/cry_prop/diamond_potential.d3 (Angstrom, MAPNET's default unit)
DIAMOND_PLANE = ("0.0 0.0 0.0", "3.5448 3.5448 0.0", "3.5448 3.5448 3.5448")


def _parent(tmp_path, mat="diamond"):
    src = SUITE / PARENTS[mat] / "SP"
    out = tmp_path / f"{mat}_sp.out"
    out.write_bytes(lzma.decompress((src / f"{mat}_sp.out.xz").read_bytes()))
    shutil.copyfile(src / f"{mat}_sp.d12", tmp_path / f"{mat}_sp.d12")
    (tmp_path / f"{mat}_sp.f9").write_bytes(b"x")
    return out


def _opt2d3(cwd, calc, stdin, mat="diamond", *extra):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "opt2d3", "-i", f"{mat}_sp.out", "-t", calc,
                           *extra], cwd=cwd, input=stdin, capture_output=True, text=True, timeout=170)


def _potm_answers(ider="0", itol="5", npy="50", plane=DIAMOND_PLANE):
    # type 3, IDER, ITOL, NPY, then the plane (Cartesian, Angstrom)
    return "\n".join(["3", ider, itol, npy, "C", *plane]) + "\n"


def _run_files(tmp_path, name):
    """The CRYSTAL23 run of tests/data/cry_prop: <name>.out, .d3 and the fort.25 as <name>.f25."""
    for suffix in (".out", ".d3"):
        shutil.copyfile(DATA / f"{name}{suffix}", tmp_path / f"{name}{suffix}")
    (tmp_path / f"{name}.f25").write_bytes(lzma.decompress((DATA / f"{name}.f25.xz").read_bytes()))
    return tmp_path / f"{name}.out"


# ------------------------------------------------------------------ 1. the deck
def test_potential_three_writes_the_manuals_potm_records(tmp_path):
    _parent(tmp_path)
    r = _opt2d3(tmp_path, "POTENTIAL", _potm_answers())
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "3: POTM - 2D potential map" in r.stdout and "Select type (1-3) [1]:" in r.stdout
    # POTM / IDER ITOL (p. 353) / NPY, COORDINA, A, B, C, END (MAPNET, p. 344) / END: the deck CRYSTAL23 ran
    deck = (tmp_path / "diamond_potential.d3").read_text()
    assert deck.split("\n") == ["POTM", "0 5", "50", "COORDINA", *DIAMOND_PLANE, "END", "END"]
    assert deck.rstrip("\n") == (DATA / "diamond_potential.d3").read_text().rstrip("\n")


@pytest.mark.parametrize("answers, deck", [
    ("1\n100\n5\n1\n3\n", "POT3\n100\n5\nEND"),            # 1.1.6's POT3 answers, unchanged
    ("2\n0\n1\ny\n", "POTC\n0 0 0\nEND"),                    # 1.1.6's POTC at all atoms, unchanged
])
def test_the_answers_one_and_two_keep_todays_decks(tmp_path, answers, deck):
    _parent(tmp_path)
    r = _opt2d3(tmp_path, "POTENTIAL", answers)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert (tmp_path / "diamond_potential.d3").read_text() == deck


def test_an_answer_outside_the_three_types_is_refused(tmp_path):
    _parent(tmp_path)
    r = _opt2d3(tmp_path, "POTENTIAL", "4\n")
    assert r.returncode != 0 and not (tmp_path / "diamond_potential.d3").exists()
    assert "1 (POT3), 2 (POTC) or 3 (POTM), not '4'" in r.stderr


# ------------------------------------------------------------------ 2. each setting, a saved config
@pytest.mark.parametrize("ider, itol, npy, record", [("1", "5", "50", (1, "1 5")), ("0", "7", "50", (1, "0 7")),
                                                     ("0", "5", "80", (2, "80"))])
def test_each_setting_changes_its_record_only(tmp_path, ider, itol, npy, record):
    _parent(tmp_path)
    assert _opt2d3(tmp_path, "POTENTIAL", _potm_answers()).returncode == 0
    base = (tmp_path / "diamond_potential.d3").read_text().split("\n")
    (tmp_path / "diamond_potential.d3").unlink()
    r = _opt2d3(tmp_path, "POTENTIAL", _potm_answers(ider, itol, npy))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    got = (tmp_path / "diamond_potential.d3").read_text().split("\n")
    want = list(base)
    want[record[0]] = record[1]
    assert got == want


def test_a_saved_config_reloads_to_the_same_deck(tmp_path):
    _parent(tmp_path)
    conf = {"version": "1.0", "type": "d3_configuration", "calculation_type": "POTENTIAL",
            "configuration": {"calculation_type": "POTENTIAL", "type": "POTM", "derivative_order": 1, "itol": 5,
                              "n_points": 50, "map_coord_type": "C",
                              "map_points": [[float(x) for x in p.split()] for p in DIAMOND_PLANE]}}
    (tmp_path / "potm.json").write_text(json.dumps(conf))
    r = _opt2d3(tmp_path, "POTENTIAL", None, "diamond", "--config-file", "potm.json")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    deck = (tmp_path / "diamond_potential.d3").read_text()
    assert deck.rstrip("\n") == (DATA / "diamond_potential_ider1.d3").read_text().rstrip("\n")
    # batch without a plane is refused with POTM's page, as ECHG's is with its own
    del conf["configuration"]["map_points"]
    (tmp_path / "potm.json").write_text(json.dumps(conf))
    (tmp_path / "diamond_potential.d3").unlink()
    r = _opt2d3(tmp_path, "POTENTIAL", None, "diamond", "--config-file", "potm.json", "--non-interactive")
    assert not (tmp_path / "diamond_potential.d3").exists()
    assert "POTM needs the MAPNET map plane (manual p. 353" in r.stdout + r.stderr


# ------------------------------------------------------------------ 3. ECHG's decks do not change
def test_an_echg_deck_is_written_by_the_shared_plane_records(tmp_path):
    """The ECHG answers 1.1.6 took write the deck 1.1.6 wrote (the MAPNET records are one helper now)."""
    _parent(tmp_path)
    r = _opt2d3(tmp_path, "CHARGE", "2\n0\n50\nF\n0 0 0\n1 0 0\n1 1 0\n")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    # ECHG / IDER / NPY, FRACTION, COORDINA, A, B, C, END / END (manual pp. 324, 344): the 1.1.6 deck
    assert (tmp_path / "diamond_charge.d3").read_text() == \
        "ECHG\n0\n50\nFRACTION\nCOORDINA\n0.0 0.0 0.0\n1.0 0.0 0.0\n1.0 1.0 0.0\nEND\nEND"
    conf = {"version": "1.0", "type": "d3_configuration", "calculation_type": "CHARGE",
            "configuration": {"calculation_type": "CHARGE", "type": "ECHG", "derivative_order": 0, "n_points": 50}}
    (tmp_path / "echg.json").write_text(json.dumps(conf))
    (tmp_path / "diamond_charge.d3").unlink()
    r = _opt2d3(tmp_path, "CHARGE", None, "diamond", "--config-file", "echg.json", "--non-interactive")
    assert "ECHG needs the MAPNET map plane (manual p. 324" in r.stdout + r.stderr


# ------------------------------------------------------------------ 4. the maps: reader, database, mace plotting
def test_the_reader_names_each_potm_block(tmp_path):
    from mace.gui import maps
    one = maps.map_payload(_run_files(tmp_path, "diamond_potential").with_suffix(".f25"))
    assert [m["label"] for m in one["maps"]] == ["Electrostatic potential"] and one["maps"][0]["potential"]
    five = maps.map_payload(_run_files(tmp_path, "diamond_potential_ider1").with_suffix(".f25"))
    assert [m["label"] for m in five["maps"]] == ["Electrostatic potential", "∂V/∂x", "∂V/∂y", "∂V/∂z",
                                                  "Field modulus |∇V|"]
    # IDER 1's first block is IDER 0's map (the same run otherwise)
    assert five["maps"][0]["values"] == one["maps"][0]["values"]
    # the plane as CRYSTAL echoes it (fort.25 header, Angstrom) and the grid: 50 points along AB, 36 along BC
    m = one["maps"][0]
    assert (m["nrow"], m["ncol"]) == (50, 36) and m["B"] == [3.5448, 3.5448, 0.0]


def _extracted(tmp_path, name):
    run = tmp_path / "runs"
    run.mkdir(exist_ok=True)
    _run_files(run, name)
    db = tmp_path / "materials.db"
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "analyze", "--extract-properties", str(run),
                        "--db-path", str(db)], cwd=tmp_path, capture_output=True, text=True, timeout=170)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return run, db


def test_the_maps_are_stored_and_read_back_bit_for_bit(tmp_path):
    from mace.database import arrays
    from mace.gui import maps
    run, db = _extracted(tmp_path, "diamond_potential_ider1")
    path = run / "diamond_potential_ider1.f25"
    before = maps.map_payload(path)
    with sqlite3.connect(db) as conn:
        names = sorted(r[0] for r in conn.execute("SELECT property_name FROM property_arrays WHERE bound = 'map'"))
    assert names == ["map_values", "map_values.1", "map_values.2", "map_values.3", "map_values.4"]
    assert arrays.array_class("map_values.4") == "map" and "map" in arrays.CLASSES
    path.unlink()
    (run / "diamond_potential_ider1.out").rename(run / "elsewhere.txt")   # the names come from the database
    after = maps.map_payload(path, db=str(db))
    assert after.pop("source") == "database" and before.pop("source") == "file"
    assert after == before
    with pytest.raises(FileNotFoundError):
        maps.map_payload(path, db="none")


def test_the_map_rows_give_each_extreme_and_where(tmp_path):
    from mace.constants import HARTREE_TO_EV
    run, db = _extracted(tmp_path, "diamond_potential")
    with sqlite3.connect(db) as conn:
        rows = dict(conn.execute("SELECT property_name, property_value FROM properties WHERE property_name LIKE "
                                 "'map_potential_%'"))
    # the extremes of the map's values in the fort.25 (a.u.), in V
    vals = [float(x) for line in lzma.decompress((DATA / "diamond_potential.f25.xz").read_bytes()).decode()
            .splitlines()[3:3 + 300] for x in (line[k:k + 12] for k in range(0, 72, 12)) if x.strip()][:1800]
    assert rows["map_potential_min"] == pytest.approx(min(vals) * HARTREE_TO_EV, rel=1e-9)
    assert rows["map_potential_max"] == pytest.approx(max(vals) * HARTREE_TO_EV, rel=1e-9)


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_mace_plotting_map_draws_the_file_and_the_stored_maps(tmp_path, backend):
    run, db = _extracted(tmp_path, "diamond_potential")
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", "--map", "runs/diamond_potential.f25",
                        "--backend", backend, "--format", "png"], cwd=tmp_path, capture_output=True, text=True,
                       timeout=170)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    made = tmp_path / "diamond_potential.MAP.png"
    assert made.is_file() and made.stat().st_size > 10_000
    made.unlink()
    (run / "diamond_potential.f25").unlink()
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", "--map", "runs/diamond_potential.f25",
                        "--backend", backend, "--format", "png", "--db", str(db)], cwd=tmp_path, capture_output=True,
                       text=True, timeout=170)
    assert r.returncode == 0 and "(from materials.db)" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    assert made.is_file()


# ------------------------------------------------------------------ 5. detection, limits
@pytest.mark.parametrize("mat", ["diamond", "hBN", "polyacetylene", "EC"])
def test_a_potm_deck_and_output_classify_as_charge_potential(tmp_path, mat):
    from mace.utils.calc_detection import d3_calc_type, deck_records
    from mace.completion_checker import determine_completed_subtype
    out = _run_files(tmp_path, f"{mat}_potential")
    assert d3_calc_type(deck_records((tmp_path / f"{mat}_potential.d3").read_text(), is_d3=True)) == "CHARGE+POTENTIAL"
    (tmp_path / f"{mat}_potential.d3").unlink()                 # the output's own lines decide without the deck
    assert determine_completed_subtype(out, out.read_text(errors="replace").splitlines(True)) == "CHARGE+POTENTIAL"


def test_a_two_component_parent_is_refused_with_the_manuals_reason(tmp_path, monkeypatch, capsys):
    sys.path.insert(0, str(REPO_ROOT))
    from mace.codes.crystal.d3 import CRYSTALOptToD3 as G
    out = _parent(tmp_path)
    gen = G.D3Generator(str(out), "POTENTIAL", str(tmp_path))
    monkeypatch.setattr(gen, "parent_is_two_component", lambda: True)
    assert gen.generate_d3({"calculation_type": "POTENTIAL", "type": "POTM", "n_points": 50}) is None
    err = capsys.readouterr()
    assert "POT3/POTC/POTM is not among the properties CRYSTAL23 supports from a 2c-SCF (manual sec. 6.4, p. 183" \
        in err.out + err.err
    assert not (tmp_path / "diamond_potential.d3").exists()


# ------------------------------------------------------------------ D-1: a 1.1.6 answer key still chooses the type
def _setup(tmp_path, calc, answers):
    """GUI Setup's run (mace.gui.setup.run_setup) of ``answers``: its configuration, or the refusal's text."""
    import itertools
    import pickle
    from mace.gui import setup as S
    n = next(_RUNS)
    d = tmp_path / f"p{n}"
    d.mkdir()
    out = _parent(d)
    cache = {}
    try:
        r = S.run_setup(S.Request({"answers": answers, "preview": False}), "opt2d3", calc, d / "w", out, out.name,
                        ("t", calc, n), lambda k: cache.get(pickle.dumps(k)),
                        lambda k, v, n_: cache.__setitem__(pickle.dumps(k), v))
    except S.SetupError as e:
        return str(e)
    return json.loads(r["json_text"])["configuration"]


_RUNS = __import__("itertools").count()


@pytest.mark.parametrize("calc, draft, config", [
    # a 1.1.6 workflow builder draft (builder_draft.json "steps": {...: {"answers": ...}}) or batch record
    # (batch.json "template_answers"): CHARGE+POTENTIAL asked "Select type (1-2) [1]:" in both blocks, so the
    # potential block's row was "#2" (tests/gui/test_workflow_builder_e2e.py of MACE 1.1.6)
    ("CHARGE+POTENTIAL", {"q:Select type (1-2) [1]:#2": "POTC"}, ("potential_config", "POTC")),
    ("CHARGE+POTENTIAL", {"q:Select type (1-2) [1]:#1": "ECHG", "q:Select type (1-2) [1]:#2": "POT3",
                          "q:Coordinate type (F)ractional or (C)artesian [F]:": "F", "q:Point A (x y z):": "0 0 0",
                          "q:Point B (x y z):": "1 0 0", "q:Point C (x y z):": "1 1 0"}, ("charge_config", "ECHG")),
    # POTENTIAL asked it once: its row had no "#". POTC at the atoms needs no point count (F456-71), so Setup
    # writes it (1.1.6's Setup refused it for the missing n_points); its configuration at the atoms shows the
    # answer reached the question
    ("POTENTIAL", {"q:Select type (1-2) [1]:": "POTC"}, ("at_atoms", True)),
])
def test_a_116_answer_key_still_chooses_the_type(tmp_path, calc, draft, config):
    from mace.gui import setup as S
    got = _setup(tmp_path, calc, draft)
    renamed = S.retired_question_answers("opt2d3", calc, draft)
    assert not any(k.startswith("q:Select type (1-2) [1]:#") for k in renamed) and renamed != draft
    # the same answers under today's keys give the same result
    assert _setup(tmp_path, calc, renamed) == got
    if config[0] == "at_atoms":
        assert got["calculation_type"] == "POTENTIAL" and got["at_atoms"] is True, got
        assert _setup(tmp_path, calc, {}) != got                  # the default (POT3) is written
    else:
        assert got[config[0]]["type"] == config[1]


def test_the_calculation_page_draws_the_stored_map_when_the_file_is_gone(tmp_path):
    """The GUI's Database Calculation page (db/x/plot, kind "map") gives the map payload of the run's fort.25 from
    the file, and from the map arrays once the file is gone: the same maps."""
    from mace.gui import db_routes
    served = SimpleNamespace(root=tmp_path.resolve())       # the folder the GUI has open
    run, db = _extracted(tmp_path, "diamond_potential")
    with sqlite3.connect(db) as conn:
        (calc_id,) = conn.execute("SELECT calc_id FROM calculations").fetchone()
    there = db_routes.plot_doc(served, db, calc_id, "map")
    assert there["source"] == "file" and there["file"] == "diamond_potential.f25"
    (run / "diamond_potential.f25").unlink()
    gone = db_routes.plot_doc(served, db, calc_id, "map")
    assert gone.pop("source") == "database" and there.pop("source") == "file"
    assert gone == there and [m["label"] for m in gone["maps"]] == ["Electrostatic potential"]
