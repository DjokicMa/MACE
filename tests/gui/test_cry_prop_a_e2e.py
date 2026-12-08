"""Bonding populations (COOP/COHP) and the charge Density in a browser:

14. Calculation Setup lists COOP as the eighth properties type; chosen on a finished run, its deck is the one
    ``mace opt2d3 -t COOP`` writes with Enter at every question, and its rows (Quantity, Interactions; the range,
    points and NPOL under Advanced) are the CLI's questions; CHARGE has the Density row under Advanced;
17. the Database explorer's Calculation page draws a COOP run's curves under "Bonding populations (COOP/COHP)",
    from the run's fort.25 and, with the file deleted, from the arrays the database stored; the Properties tab's
    table lists the bond integrals;
D-8. the Volume document's Difference… starts from SCF − PATO when the open cube belongs to a difference density's
    pair (either cube), and keeps its preselection for any other cube.

The runs: examples/gui/outputs/Si_sp.out (Setup) and the CRYSTAL23 COOP run of diamond in tests/data/cry_prop
(stored by `mace analyze --extract-properties`, the real build). Firefox, and Chromium with
MACE_GUI_BROWSER=chromium.
"""
import lzma
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
import setup_routes as R

pytestmark = [pytest.mark.gui, pytest.mark.guismoke]
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
DATA = H.REPO_ROOT / "tests" / "data" / "cry_prop"
DB = "materials.db"


def _cli(cwd, *args):
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(MACE_SITE_CONFIG=str(cwd / "site.toml"), MACE_FOLDER_SETTINGS="none", XDG_DATA_HOME=str(cwd / "xdg-data"))
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *map(str, args)],
                       capture_output=True, text=True, env=e, cwd=str(cwd), timeout=600)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return p


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cryprop_e2e")
    root = R.served_root(tmp)
    run = root / "coop"
    run.mkdir()
    for name in ("diamond_coop.out", "diamond_coop.d3"):
        shutil.copyfile(DATA / name, run / name)
    (run / "diamond_coop.f25").write_bytes(lzma.decompress((DATA / "diamond_coop.f25.xz").read_bytes()))
    _cli(root, "analyze", "--extract-properties", run, "--db-path", root / DB, "--register")
    # the difference density's pair (and a third cube that sorts before both), and two cubes that are no pair
    cube = {n: lzma.decompress((DATA / f"{n}_DENS.CUBE.xz").read_bytes()) for n in ("diamond_charge", "diamond_charge_pato")}
    for folder, names in (("pair", {"diamond_charge": "diamond_charge", "diamond_charge_pato": "diamond_charge_pato",
                                    "aaa": "diamond_charge"}), ("plain", {"one": "diamond_charge", "two": "diamond_charge_pato"})):
        (root / folder).mkdir()
        for name, src in names.items():
            (root / folder / f"{name}_DENS.CUBE").write_bytes(cube[src])
    with sqlite3.connect(str(root / DB)) as conn:
        calc_id, mid = conn.execute("SELECT calc_id, material_id FROM calculations WHERE output_file LIKE "
                                    "'%diamond_coop.out'").fetchone()
    a = U.start_app(tmp, width=1280, height=800, root=root)
    try:
        yield a, {"calc_id": calc_id, "material_id": mid, "run": run}
    finally:
        U.stop_app(a)


def _open_setup(drv, path):
    U.reset(drv, 1280, 800)
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    U.open_doc(drv, path)
    drv.execute_script("window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 30)


def _choose(drv, calc):
    H.wait(drv, "return !!document.querySelector(`#inspector .su-calc [data-calc='${arguments[0]}']`)", 120, calc)
    drv.execute_script("document.querySelector(`#inspector .su-calc [data-calc='${arguments[0]}']`).click()", calc)
    H.wait(drv, "const s = window.__mace.setup.state(); return s.calc === arguments[0] && s.result && !s.busy", 120, calc)
    return drv.execute_script("""const s = window.__mace.setup.state();
        return {deck: s.result.deck, name: s.result.deck_name, form: s.result.form.map((f) => [f.id, f.section, f.label])}""")


# --- 14 --------------------------------------------------------------------------------------------------------------
def test_setup_offers_coop_and_writes_the_clis_deck(app, tmp_path):
    (drv, base, root), _ = app[0][:3], app[1]
    _open_setup(drv, "outputs/Si_sp.out")
    st = _choose(drv, "COOP")
    assert st["name"] == "Si_coop.d3"
    lines = st["deck"].splitlines()
    assert lines[0] == "NEWK" and "COOP" in lines and "COHP" in lines and lines[-1] == "END"
    # the type sits on the properties row of ORBITALS and XFAC (SPOLBP's is the last), whole
    rows = drv.execute_script("return [...document.querySelectorAll('#inspector .su-calc-row')].map((r) => [...r.children].map((b) => [b.textContent, b.scrollWidth <= b.clientWidth]))")
    assert [t for t, _ in rows[-2]] == ["ORBITALS", "COOP", "XFAC"] and all(fits for _, fits in rows[-2]), rows
    ids = {i: (sec, label) for i, sec, label in st["form"]}
    assert ids["coop_quantity"] == ("COOP", "Quantity") and ids["coop_interactions"] == ("COOP", "Interactions")
    assert {"coop_range", "coop_points", "coop_npol"} <= set(ids)
    # Basic shows the quantity and the interactions; the range, the points and NPOL are Advanced rows
    adv = drv.execute_script("return [...document.querySelectorAll('#inspector .sf-field[data-sf-tier=advanced]')].map((r) => r.dataset.key)")
    assert {"coop_range", "coop_points", "coop_npol"} <= set(adv) and "coop_quantity" not in adv, adv
    # the manual route: Enter at every question
    d = tmp_path / "m"
    shutil.copytree(Path(root) / "outputs", d / "in")
    R.run_cli_manual(["opt2d3", "-i", "in/Si_sp.out", "-t", "COOP", "--save-config", "--options-file", "Jm.json",
                      "--output-dir", "out"], R.ENTER, d)
    assert next((d / "out").glob("*.d3")).read_text() == st["deck"]
    U.shot(drv, "cry_prop_setup_coop")


def test_setup_charge_has_the_density_row_under_advanced(app):
    drv = app[0][0]
    _open_setup(drv, "outputs/Si_sp.out")
    st = _choose(drv, "CHARGE")
    ids = {i: (sec, label) for i, sec, label in st["form"]}
    assert ids["charge_density"] == ("CHARGE/POTENTIAL", "Density")
    row = drv.execute_script("""const r = document.querySelector('#inspector .sf-field[data-key=charge_density]');
        return r ? {adv: r.dataset.sfTier === 'advanced' ? '1' : null, text: r.textContent} : null""")
    assert row and row["adv"] == "1" and "Total (the SCF density)" in row["text"], row
    assert st["deck"].splitlines()[0] == "ECH3"                 # Total: today's one deck
    U.shot(drv, "cry_prop_setup_charge_density")


# --- the document route ------------------------------------------------------------------------------------------------
def test_a_coop_file_opens_as_a_figure_with_its_curves(app):
    """A COOP fort.25 opened from the Explorer: one curve per interaction and spin, the payload's values, on a
    two-sided axis with the range of mace plotting --coop (1.08 x the largest value in the energy window); the
    inspector's Projections list names the interactions."""
    drv = app[0][0]
    U.reset(drv, 1280, 800)
    drv.execute_script("window.__mace.run('view.inspectorTab')")
    U.open_doc(drv, "coop/diamond_coop.f25", wait_atoms=False)
    H.wait(drv, "const g = document.querySelector('#plot-host .js-plotly-plot, .js-plotly-plot'); return !!(g && g.data && g.data.length)", 90)
    got = drv.execute_async_script("""const cb = arguments[arguments.length - 1];
        const g = document.querySelector('#plot-host .js-plotly-plot, .js-plotly-plot');
        const curves = g.data.filter((t) => (t.x || []).length > 1);
        window.MACE.api('dos?path=coop%2Fdiamond_coop.f25').then((d) => cb({
            names: curves.map((t) => t.name), x: curves.map((t) => Array.from(t.x)), y: curves.map((t) => Array.from(t.y)),
            range: g.layout.xaxis.range, title: g.layout.xaxis.title.text,
            checked: [...document.querySelectorAll('#inspector [data-proj]')].map((c) => [c.dataset.proj, c.checked]),
            payload: {energy: d.energy, labels: d.projections.map((p) => p.label), up: d.projections.map((p) => p.up),
                      down: d.projections.map((p) => p.down), coop: d.coop, polarized: d.spin_polarized}}),
            (e) => cb({error: e.message}))""")
    assert "error" not in got, got
    pay = got["payload"]
    assert pay["labels"] == ["C1-C2", "C1(s)-C2(p)"] and pay["coop"] == "COOP" and pay["polarized"]
    assert pay["up"] == pay["down"]                                   # diamond's COOP: α = β (non-magnetic)
    assert len(got["names"]) == 2, got["names"]                      # two interactions; α = β: one set (U-130)
    assert got["x"] == pay["up"]
    assert all(y == pay["energy"] for y in got["y"])
    top = max(abs(v) for vals in pay["up"] + pay["down"] for v, e in zip(vals, pay["energy"]) if -6 <= e <= 6)
    assert got["range"] == [pytest.approx(-1.08 * top, rel=1e-9), pytest.approx(1.08 * top, rel=1e-9)]
    assert got["title"] == "COOP (1/eV)"
    assert got["checked"] == [["C1-C2", True], ["C1(s)-C2(p)", True]]
    U.shot(drv, "cry_prop_coop_document")
    U.no_errors(drv)


# --- 17 --------------------------------------------------------------------------------------------------------------
def _calc_plots(drv, mid, calc_id):
    U.reset(drv, 1280, 800)
    U.open_doc(drv, DB, wait_atoms=False)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0", 60)
    drv.execute_script(f"document.querySelector('#tab-db .dbv-tr[data-id=\"{mid}\"]').dispatchEvent("
                       "new MouseEvent('dblclick', {bubbles: true}))")
    H.wait(drv, f"return !!document.querySelector('#tab-db .dbm-view [data-calc=\"{calc_id}\"]')", 30)
    drv.execute_script(f"document.querySelector('#tab-db .dbm-view [data-calc=\"{calc_id}\"]').click()")
    H.wait(drv, "return !!document.querySelector('#tab-db .dbc [data-tab=Plots]')", 30)
    drv.execute_script("document.querySelector('#tab-db .dbc [data-tab=Plots]').click()")
    # the drawn state the page sets once every figure is drawn (dataset.traces), or the message it writes instead of
    # the figures; the Quantity row and captions it writes while it still reads and draws are neither (read then, on
    # a loaded node: traces None, names [], text "Quantity BothCOOP−COHP"; F2-COOP-GSM)
    H.wait(drv, "const f = document.querySelector('#tab-db .dbc-plot[data-hook=coop] .dbc-fig'); "
                "return f && (f.dataset.traces || (f.textContent.length > 0 && !f.querySelector('.dbc-coop-q, .dbc-coop')))", 60)
    return drv.execute_script("""const s = document.querySelector('#tab-db .dbc-plot[data-hook=coop]'), f = s.querySelector('.dbc-fig');
        return {title: s.querySelector('h4').textContent, traces: f.dataset.traces || null, source: f.dataset.source || null,
                text: f.textContent.slice(0, 400), names: [...f.querySelectorAll('.legendtext')].map((t) => t.textContent)}""")


def test_the_calculation_page_draws_the_curves_from_the_file_then_from_the_database(app):
    drv, info = app[0][0], app[1]
    got = _calc_plots(drv, info["material_id"], info["calc_id"])
    assert got["title"] == "Bonding populations (COOP/COHP)"
    # two interactions, named by the deck; the run is spin-polarized with α = β, so each is drawn once (no β key)
    assert got["traces"] == "2" and got["source"] == "file", got
    assert "C1-C2" in got["names"] and "C1(s)-C2(p)" in got["names"] and not any("(β)" in n for n in got["names"]), got
    assert "COOP > 0: bonding" in got["text"] and "from the output's fort.25" in got["text"]
    U.shot(drv, "cry_prop_db_calc_coop")
    # what is drawn is the file route's payload (the DOS route of the run's fort.25)
    FIG = """const cb = arguments[arguments.length - 1];
        const g = document.querySelector('#tab-db .dbc-plot[data-hook=coop] .js-plotly-plot');
        const drawn = {x: Array.from(g.data[0].x), y: g.data.map((t) => Array.from(t.y)), names: g.data.map((t) => t.name),
                       ytitle: g.layout.yaxis.title.text};
        window.MACE.api(arguments[0]).then((d) => cb({drawn, payload: {energy: d.energy, source: d.source || null,
            y: d.projections.map((p) => p.up), axis: d.axis_title}}), (e) => cb({error: e.message}))"""
    before = drv.execute_async_script(FIG, "dos?path=coop%2Fdiamond_coop.f25")
    assert "error" not in before, before
    assert before["drawn"]["x"] == before["payload"]["energy"] and before["drawn"]["y"] == before["payload"]["y"]
    near = lambda a, b: a == pytest.approx(b, rel=1e-12, abs=1e-14)          # noqa: E731
    assert before["drawn"]["ytitle"] == before["payload"]["axis"] == "COOP (1/eV)"
    # the Results tab lists the bond integrals (the derived rows of the run)
    drv.execute_script("document.querySelector('#tab-db .dbc [data-tab=Results]').click()")
    H.wait(drv, "return /Largest ICOOP/.test(document.querySelector('#tab-db .dbc-body').textContent)", 60)
    body = drv.execute_script("return document.querySelector('#tab-db .dbc-body').textContent")
    assert "Most negative ICOHP" in body and "Bonding populations" in body
    U.shot(drv, "cry_prop_db_calc_results")
    # the fort.25 deleted: the same four curves, from the database
    (info["run"] / "diamond_coop.f25").unlink()
    (info["run"] / "diamond_coop.d3").unlink()
    again = _calc_plots(drv, info["material_id"], info["calc_id"])
    assert again["traces"] == "2" and again["source"] == "database" and again["names"] == got["names"], again
    assert "from the database" in again["text"]
    # the curves drawn now are the database's (db/x/plot), equal to the file's before the deletion, value for value
    after = drv.execute_async_script(FIG, f"db/x/plot?path=materials.db&calc={info['calc_id']}&kind=dos")
    assert "error" not in after and after["payload"]["source"] == "database", after
    assert after["drawn"] == before["drawn"] and after["payload"]["y"] == before["payload"]["y"]
    from mace.database import arrays
    stored = arrays.stored_coop(info["run"] / "diamond_coop.f25", str(Path(app[0][2]) / DB))
    q = stored["quantities"]["COOP"]
    # against the stored arrays (the browser hands numbers over with 16 digits; the route's own values are
    # compared exactly in tests/test_cry_prop_coop.py::test_the_plot_route_gives_each_run_its_own_curves)
    assert near(after["drawn"]["x"], stored["energy_ev"])
    for drawn, kept in zip(after["drawn"]["y"], q["alpha"]):
        assert near(drawn, kept)
    U.shot(drv, "cry_prop_db_calc_coop_from_db")


# --- D-8 -------------------------------------------------------------------------------------------------------------
def _difference_dialog(drv, path, shot):
    """Open ``path`` as a volume, press Difference…: the dialog's (volume, coefficient) rows and its volume list."""
    U.open_doc(drv, path)
    H.wait(drv, "const s = window.__mace.volumeView && window.__mace.volumeView.state(); "
                "return s && s.path === arguments[0] && s.surfaces > 0", 120, path)
    drv.execute_script("""[...document.querySelectorAll('#volume-host [data-act="diff"]')].find((b) => b.offsetParent).click()""")
    H.wait(drv, "const d = document.querySelector('#vdiff-dialog'); return !!(d && d.open && d.querySelector('#vdiff-ok'))", 20)
    got = drv.execute_script("""const rows = [...document.querySelectorAll('#vdiff-dialog .vd-row')];
        return {rows: rows.map((r) => [r.querySelector('.vd-path').value, Number(r.querySelector('.vd-coef').value)]),
                list: [...rows[0].querySelectorAll('.vd-path option')].map((o) => o.value).filter(Boolean),
                note: (document.querySelector('#vo-pair') || {}).textContent || '',
                shown: !!(document.querySelector('#vo-pair') || {}).offsetParent}""")
    U.shot(drv, shot)
    return got


def _close_dialog(drv):
    drv.execute_script("document.querySelector('#vdiff-dialog .dlg-foot [data-close]').click()")
    H.wait(drv, "return !document.querySelector('#vdiff-dialog').open", 20)


def test_difference_starts_from_the_pato_pair_and_is_unchanged_for_other_cubes(app):
    drv = app[0][0]
    U.reset(drv, 1280, 800)
    drv.execute_script("window.__mace.run('view.inspectorTab')")       # the earlier cases left Setup's tab in front
    scf, pato = "pair/diamond_charge_DENS.CUBE", "pair/diamond_charge_pato_DENS.CUBE"
    want = [[scf, 1], [pato, -1], ["", -1]]
    # the PATO cube open: SCF − PATO, not PATO − (the folder's first other cube)
    got = _difference_dialog(drv, pato, "cry_prop_volume_pair_from_pato")
    assert got["rows"] == want, got["rows"]
    assert "The superposition of atomic densities (PATO)" in got["note"] and "diamond_charge_DENS.CUBE" in got["note"]
    assert got["shown"]                                     # the inspector's line is on screen
    _close_dialog(drv)
    # the SCF cube open: the same pair, though another cube of the folder comes first in the list
    got = _difference_dialog(drv, scf, "cry_prop_volume_pair_from_scf")
    assert got["rows"] == want, got["rows"]
    assert got["list"].index("pair/aaa_DENS.CUBE") < got["list"].index(pato)
    assert "The SCF density" in got["note"] and "diamond_charge_pato_DENS.CUBE" in got["note"]
    # Compute: the difference density, drawn as a signed volume
    drv.execute_script("document.querySelector('#vdiff-ok').click()")
    H.wait(drv, "const s = window.__mace.volumeView.state(); return s && s.combo && s.surfaces > 0", 120)
    meta = drv.execute_script("const s = window.__mace.volumeView.state(); return {type: s.type, paths: s.combined.paths, "
                              "coefficients: s.combined.coefficients, signed: s.signed}")
    assert meta["type"] == "density_difference" and meta["signed"] and meta["coefficients"] == [1, -1]
    assert [p.rsplit("/", 2)[-2:] for p in meta["paths"]] == [scf.split("/"), pato.split("/")]
    U.shot(drv, "cry_prop_volume_pair_difference")
    # a cube of no pair, with several other volumes open: the open cube and none other (never the folder's first
    # other cube, U-453)
    for path in ("plain/two_DENS.CUBE", "pair/aaa_DENS.CUBE"):
        got = _difference_dialog(drv, path, "cry_prop_volume_no_pair_" + path.split("/")[1].split("_")[0])
        assert got["rows"] == [[path, 1], ["", -1], ["", -1]], got["rows"]
        assert got["note"] == ""
        _close_dialog(drv)
    U.no_errors(drv)
