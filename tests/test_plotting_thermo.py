"""The Thermo view of an MD run (PL-I; contracts/LAMMPS.md, the PL-I row and LC4): one view model
(mace/plotting/thermo.py) for the GUI's Properties tab and ``mace plotting --thermo``, drawn from what materials.db
holds and nothing else.

V2 sources: every drawn number is read from a temporary materials.db filled by PL-G's store path
(``mace.codes.lammps.extract.store``) on PL-HP1's committed fixtures, each run folder assembled by PL-C's rule
(``tests/test_codes_lammps_read.py`` ``assemble``); the diamond curves' first and last rows are the thermo lines of
``tests/data/lammps/h5-diamond-md/job.log.gz`` (rows 80-91: 11 rows, steps 0 ... 1000, time 0 ... 1 ps, temp
298.15 ... 305.883327482898, press 263297.653208817 bar ... 260881.26426724 bar, 1 bar = 1e-4 GPa); each run's
periodicity is its run record's (``tests/data/lammps/golden_inputs/<id>/job.mace.json`` ``"periodicity"``: EC 0,
polyacetylene 1, hBN 2, diamond and SOD 3); the 0D/1D note is LC4's text (contracts/LAMMPS.md: "not meaningful for
a {d}D structure").
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, mace_env
from test_codes_lammps_read import assemble

from mace import codes
from mace.properties import registry

# periodicity of each run (its job.mace.json "periodicity", golden_inputs)
RUNS = {"h5-EC-md": 0, "h5-diamond-md": 3, "h5-hBN-md": 2, "h5-polyacetylene-md": 1, "h5-SOD-md": 3}
# contracts/LAMMPS.md LC4, read here as a literal
LC4 = "not meaningful for a {d}D structure"


def _store(tmp_path, rid, dimensionality="CRYSTAL"):
    """``rid`` assembled in ``tmp_path/rid`` and stored by PL-G's store path into ``tmp_path/rid/materials.db``
    (the material's dimensionality column as a new material gets it: CRYSTAL, the column's default):
    (log, db path, calc_id)."""
    from mace.codes.lammps import extract, read
    from mace.database.materials import MaterialDatabase
    folder = tmp_path / rid
    out = assemble(rid, folder / "run")
    mid = json.loads(out.with_suffix(".mace.json").read_text(encoding="utf-8"))["material_id"]
    db = MaterialDatabase(str(folder / "materials.db"), str(folder / "structures.db"))
    db.create_material(mid, "X", dimensionality=dimensionality)
    cid = db.create_calculation(mid, read.Run(out).kind, input_file=str(out.with_suffix(".lmp")),
                                work_dir=str(out.parent))
    extract.store(db, out, calc_id=cid)
    return out, folder / "materials.db", cid


def _stored(db, cid):
    """{name: row} of the run through the database's own reader (get_material_properties)."""
    from mace.database.materials import MaterialDatabase
    m = MaterialDatabase(str(db), str(Path(db).with_name("structures.db")))
    mid = m.get_calculation(cid)["material_id"]
    return {r["property_name"]: r for r in m.get_material_properties(mid)}


@pytest.fixture(scope="module")
def stored_runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("thermo")
    return {rid: _store(base, rid) for rid in RUNS}


# --- (1) the view model against the stored rows -------------------------------------------------------------------
@pytest.mark.parametrize("rid", list(RUNS))
def test_view_model_draws_the_stored_values(stored_runs, rid):
    from mace.plotting import thermo
    out, db, cid = stored_runs[rid]
    m = thermo.view_model(db, cid)
    rows = _stored(db, cid)
    blob = json.loads(rows["md_thermo_series"]["property_value_text"])
    assert m["calc_id"] == cid and m["stored"] is True and m["message"] is None
    assert m["time_ps"] == blob["time_ps"]
    for c in m["curves"]:
        assert c["y"] == blob["series"][c["key"]], c["key"]
    keys = [c["key"] for c in m["curves"]]
    d = RUNS[rid]
    assert m["dimensionality"] == d
    if d == 3:
        assert keys == ["temperature_k", "potential_energy_ev", "energy_ev", "pressure_gpa"] and m["note"] is None
    else:
        assert keys == ["temperature_k", "potential_energy_ev", "energy_ev"]
        # 2D: the stored in-plane stress (ff_stress_2d_gpa_a, extract.py) is pointed to; 0D/1D: LC4
        assert m["note"] == (thermo.NOTE_2D_STRESS if d == 2 else LC4.format(d=d))
        if d == 2:
            assert "ff_stress_2d_gpa_a" in rows
    # the units of the series keys (mace/core/units.SERIES_UNITS: _k K, _ev eV, _gpa GPa)
    assert [c["unit"] for c in m["curves"]] == ["K", "eV", "eV", "GPa"][:len(keys)]
    # whole-cell energies say so beside the per-atom averages (LK16)
    assert [c["label"] for c in m["curves"]][:3] == ["T", "E<sub>pot</sub>, simulated cell", "E<sub>tot</sub>, simulated cell"]
    # every average is its stored row, in the thermo definition's order
    names = [o.name for o in registry.get("thermo").outputs]
    want = [n for n in names if n in rows]
    assert [s["key"] for s in m["scalars"]] == want and len(want) >= 8
    for s in m["scalars"]:
        r = rows[s["key"]]
        if isinstance(s["value"], str):                         # a text row (the drift's note): its stored text
            assert s["value"] == (r.get("property_value_text") or r["property_value"]), s["key"]
        else:
            assert float(s["value"]) == float(r["property_value"]), s["key"]
        assert s["unit"] == r["property_unit"]
    # no fixture equilibrated by MSER (md_equilibration_found stored false): no cut
    assert rows["md_equilibration_found"]["property_value"] == 0
    assert m["cut_time_ps"] is None and m["cut_label"] is None
    assert m["trajectory"] == "job_traj.extxyz"
    if rid == "h5-diamond-md":
        # job.log.gz rows 80-91: 11 rows; temp 298.15 first, 305.883327482898 last; press in bar x 1e-4 GPa
        assert len(m["time_ps"]) == 11 and m["time_ps"][0] == 0 and m["time_ps"][-1] == 1
        t = m["curves"][0]["y"]
        assert t[0] == 298.15 and t[-1] == 305.883327482898
        p = m["curves"][3]["y"]
        assert math.isclose(p[0], 263297.653208817e-4, rel_tol=1e-12)
        assert math.isclose(p[-1], 260881.26426724e-4, rel_tol=1e-12)
        assert "5 × 5 × 5 input cells" in m["series_note"]


def test_the_cut_marker_is_the_stored_row_index(stored_runs):
    """md_equilibration_found true with 3 discarded rows (values given by hand): the cut is the 4th row's time,
    0.3 ps (job.log.gz row 83: step 300, time 0.3)."""
    from mace.plotting import thermo
    _, db, cid = stored_runs["h5-diamond-md"]
    values, _, _ = thermo.stored_values(db, cid)
    m = thermo.view_model(None, None, rows={**values, "md_equilibration_found": True,
                                            "md_equilibration_discarded_count": 3})
    assert m["cut_time_ps"] == 0.3 and m["cut_label"] == "equilibrated from here" and m["stored"] is False


def test_dimensionality_without_the_run_record(tmp_path):
    """The sidecar gone: the material's MOLECULE says 0D; with CRYSTAL (the column's default) nothing says it."""
    from mace.plotting import thermo
    out, db, cid = _store(tmp_path / "a", "h5-EC-md", dimensionality="MOLECULE")
    out.with_suffix(".mace.json").unlink()
    assert thermo.view_model(db, cid)["note"] == LC4.format(d=0)
    out, db, cid = _store(tmp_path / "b", "h5-EC-md")
    out.with_suffix(".mace.json").unlink()
    m = thermo.view_model(db, cid)
    assert m["dimensionality"] is None and m["note"] == thermo.NOTE_UNKNOWN and len(m["curves"]) == 3


def test_a_run_without_md_rows_shows_its_series_and_no_averages():
    """A dev fake's blob ({time_ps, series} only, tests/gui/test_result_views_e2e.py): curves, no averages."""
    from mace.plotting import thermo
    blob = {"time_ps": [0.0, 0.01, 0.02], "series": {"potential_energy_ev": [-2.0, -2.2, -2.3],
                                                     "temperature_k": [150.0, 220.0, 280.0]}}
    m = thermo.view_model(None, None, rows={"md_thermo_series": blob, "energy_ev": -2.35})
    assert [c["key"] for c in m["curves"]] == ["temperature_k", "potential_energy_ev"] and m["scalars"] == []
    m = thermo.view_model(None, None, rows={"ff_total_energy_ev": 1.0})
    assert m["curves"] == [] and m["message"] == "No thermo series is stored for this run."


# --- (2) the GUI and mace plotting choose through the same views ------------------------------------------------
def test_lammps_runs_choose_the_thermo_view():
    from mace.plotting import handlers  # noqa: F401 (registration)
    from mace.plotting import registry as P
    kinds = codes.get("lammps").capabilities.property_kinds
    assert registry.views_for(kinds) == ["properties", "series", "thermo"]
    assert P.plot_kinds_for(registry.views_for(kinds)) == [P.PlotKind.THERMO]
    assert registry.views_for(codes.get("crystal").capabilities.property_kinds) is None
    e = P.get(P.PlotKind.THERMO)
    assert e.flag == "thermo" and e.patterns is None and e.sniff is None


# --- (3) mace plotting --thermo, the real invocation path -------------------------------------------------------
def _cli(tmp_path, *args):
    env = mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MPLBACKEND="Agg")
    env.pop("PYTHONPATH", None)
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", *map(str, args)],
                          cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=300)


def test_cli_json_is_the_view_model(stored_runs, tmp_path):
    from mace.plotting import thermo
    out, db, cid = stored_runs["h5-diamond-md"]
    dest = tmp_path / "thermo.json"
    p = _cli(tmp_path, "--thermo", out, "--db", db, "--format", "json", "-o", dest)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert json.loads(dest.read_text(encoding="utf-8")) == thermo.view_model(db, cid)
    # the trajectory file names the same run (rule iii)
    dest2 = tmp_path / "traj.json"
    p = _cli(tmp_path, "--thermo", out.with_name("job_traj.extxyz"), "-d", db.parent, "--format", "json", "-o", dest2)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert json.loads(dest2.read_text(encoding="utf-8")) == thermo.view_model(db, cid)


def test_cli_html_names_the_curves(stored_runs, tmp_path):
    pytest.importorskip("plotly")
    out, db, _ = stored_runs["h5-diamond-md"]
    dest = tmp_path / "thermo.html"
    p = _cli(tmp_path, "--thermo", out, "--db", db, "-o", dest)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    text = dest.read_text(encoding="utf-8")
    for label in ("Temperature", "Potential energy (simulated cell)", "Total energy (simulated cell)", "Pressure"):
        assert label in text, label
    assert sorted(x.name for x in tmp_path.iterdir() if x.suffix == ".html") == ["thermo.html"]


def test_cli_png_beside_the_run(stored_runs, tmp_path):
    pytest.importorskip("matplotlib")
    out, db, _ = stored_runs["h5-EC-md"]
    p = _cli(tmp_path, "--thermo", out, "--format", "png")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    png = out.with_name("job.THERMO.png")
    assert png.is_file() and png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "Pressure: not meaningful for a 0D structure" in p.stdout
    png.unlink()


def test_cli_refuses_a_run_in_no_database(tmp_path):
    out = assemble("h5-EC-md", tmp_path / "run")
    p = _cli(tmp_path, "--thermo", out, "--format", "json")
    assert p.returncode == 2, p.stdout[-3000:] + p.stderr[-3000:]
    assert "job.log is not in a materials.db" in p.stderr and "--db PATH" in p.stderr
    assert not list(out.parent.glob("*.THERMO.*"))
    # json stays --legend's elsewhere
    p = _cli(tmp_path, "--band", "--format", "json")
    assert p.returncode == 2 and "--format json is for --legend only" in p.stderr


# --- (4) startup: no plotly at mace --help or mace plotting --help ----------------------------------------------
@pytest.mark.parametrize("args", [["--help"], ["plotting", "--help"]])
def test_help_imports_no_plotly(tmp_path, args):
    from test_startup_imports import make_env, parse_importtime
    env = make_env(tmp_path)
    p = subprocess.run([sys.executable, "-X", "importtime", str(MACE_CLI), "--no-banner", *args], cwd=str(tmp_path),
                       env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-3000:]
    names = {n for n, _ in parse_importtime(p.stderr)}
    assert names and not any(n == "plotly" or n.startswith("plotly.") for n in names)
    assert "mace.plotting.thermo" not in names


# --- (5) FIX-P1: the footer's sub/superscripts, the refusal texts, the run's own periodicity, the html table -------
def test_the_image_footer_writes_real_subscripts(stored_runs, tmp_path):
    """REVIEW-P1-A finding 18 (the law: real sub/superscripts in plot text): the averages footer of the png/svg/pdf
    figure writes each label's markup as mathtext (``plot_labels.mathtext``: σ<sub>T</sub> -> σ$_{\\mathregular{T}}$),
    never the plain-text fallback ``σ_T``; the figure draws (matplotlib parses every line)."""
    pytest.importorskip("matplotlib")
    from mace.plotting import thermo
    from mace.utils import plot_labels as L
    out, db, cid = stored_runs["h5-diamond-md"]
    m = thermo.view_model(db, cid)
    lines = "\n".join(thermo.footer_lines(m))
    for s in m["scalars"]:
        if "<sub>" in s["label"] or "<sup>" in s["label"]:
            assert L.mathtext(s["label"]) in lines, s["label"]
            assert L.plain(s["label"]) not in lines, s["label"]
    assert "σ$_{\\mathregular{T}}$" in lines                 # the std of T: σ<sub>T</sub> (mace/properties/defs)
    for fmt in ("png", "svg"):
        dest = thermo.render_image(m, tmp_path / f"t.{fmt}", fmt, "diamond")
        assert Path(dest).stat().st_size > 0


def test_a_run_in_no_database_and_a_file_of_no_run_say_why_on_both_surfaces(tmp_path):
    """REVIEW-P1-A finding 19: one text for "not in a materials.db" and one for "not a file of a run" (the CLI's),
    used by ``mace plotting --thermo`` and the GUI's route (tests/gui/test_results_thermo.py reads them)."""
    from mace.plotting import thermo
    out = assemble("h5-EC-md", tmp_path / "run")
    p = _cli(tmp_path, "--thermo", out, "--format", "json")
    assert thermo.NOT_IN_DB.format(name="job.log") in p.stderr, p.stderr
    (tmp_path / "notes.txt").write_text("not a run\n")
    p = _cli(tmp_path, "--thermo", tmp_path / "notes.txt", "--format", "json")
    assert thermo.NOT_A_RUN.format(name="notes.txt") in p.stderr, p.stderr
    assert thermo.NOT_A_RUN.format(name="x").endswith("is not a file of a run MACE reads (an MD run's output, input or "
                                                      "_traj.extxyz)")


def test_the_runs_own_record_wins_over_the_material_column(tmp_path):
    """REVIEW-P1-A finding 20: the EC run's record says 0D (its job.mace.json); a material saved as a SLAB says 2D;
    the run's own record wins, so LC4's 0D note stands (DB-4 later stores the periodicity itself)."""
    from mace.plotting import thermo
    out, db, cid = _store(tmp_path, "h5-EC-md", dimensionality="SLAB")
    m = thermo.view_model(db, cid)
    assert m["dimensionality"] == 0 and m["note"] == LC4.format(d=0)


def test_a_3d_run_without_a_pressure_series_says_so_and_the_html_table_has_the_guis_header(tmp_path):
    """REVIEW-P1-A nit 30: a 3D run (its record) whose series holds no pressure gets NOTE_UNKNOWN, not nothing; the
    html averages table has the GUI's header (Property, Value, Unit)."""
    import sqlite3
    from mace.plotting import thermo
    out, db, cid = _store(tmp_path, "h5-diamond-md")
    con = sqlite3.connect(str(db))
    (text,) = con.execute("SELECT property_value_text FROM property_blobs WHERE calc_id = ? AND property_name = ?",
                          (cid, "md_thermo_series")).fetchone()
    blob = json.loads(text)
    blob["series"].pop("pressure_gpa")
    con.execute("UPDATE property_blobs SET property_value_text = ? WHERE calc_id = ? AND property_name = ?",
                (json.dumps(blob), cid, "md_thermo_series"))
    con.commit()
    con.close()
    m = thermo.view_model(db, cid)
    assert m["dimensionality"] == 3 and m["note"] == thermo.NOTE_UNKNOWN, (m["dimensionality"], m["note"])
    assert not hasattr(thermo, "COMPUTED")
    pytest.importorskip("plotly")
    html = Path(thermo.render_html(m, tmp_path / "t.html", "diamond")).read_text(encoding="utf-8")
    assert "<thead><tr><th>Property</th><th>Value</th><th>Unit</th></tr></thead>" in html
    s = m["scalars"][0]
    assert f"<td>{s['display']}</td><td>{s['unit_text']}</td>" in html
