"""X-ray structure factors (XFAC), the 2D potential map (POTM) and stored maps in a browser:

* Calculation Setup lists XFAC as the ninth properties type; chosen on a finished run, its deck is the one
  ``mace opt2d3 -t XFAC`` writes with Enter at every question, and its rows are the CLI's questions (the
  reflections and the wavelength Basic; the cell, B, the density and XRDSPEC Advanced);
* POTENTIAL's type row offers POTM as its third type;
* a POTM run's fort.25 opens as the map plot, named by its output; the Database explorer's Calculation page draws
  the run's stored maps under "2D maps", from the file and, with the file deleted, from the database;
* the PXRD route takes an XFAC run's computed factors and gives the atomic pattern beside them.

The runs: examples/gui/outputs/Si_sp.out (Setup) and the CRYSTAL23 POTM and XFAC runs of diamond in
tests/data/cry_prop (stored by `mace analyze --extract-properties`). Firefox, and Chromium with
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
    tmp = tmp_path_factory.mktemp("cryprop_b_e2e")
    root = R.served_root(tmp)
    run = root / "potm"
    run.mkdir()
    for name in ("diamond_potential.out", "diamond_potential.d3"):
        shutil.copyfile(DATA / name, run / name)
    (run / "diamond_potential.f25").write_bytes(lzma.decompress((DATA / "diamond_potential.f25.xz").read_bytes()))
    xf = root / "xfac"
    xf.mkdir()
    for name in ("diamond_xfac.out", "diamond_xfac.d3"):
        shutil.copyfile(DATA / name, xf / name)
    sp = root / "spolbp"                     # SPOLBP's pair (tests/data/cry_prop): KNbO3, the manual's example
    sp.mkdir()
    for lam in ("l0", "l1"):
        (sp / f"KNbO3_{lam}_sp.out").write_bytes(lzma.decompress((DATA / f"KNbO3_{lam}_sp.out.xz").read_bytes()))
        shutil.copyfile(DATA / f"KNbO3_{lam}_sp.d12", sp / f"KNbO3_{lam}_sp.d12")
        (sp / f"KNbO3_{lam}_sp.f9").write_text(f"stand-in wavefunction {lam}")
    _cli(root, "analyze", "--extract-properties", run, "--db-path", root / DB, "--register")
    with sqlite3.connect(str(root / DB)) as conn:
        calc_id, mid = conn.execute("SELECT calc_id, material_id FROM calculations WHERE output_file LIKE "
                                    "'%diamond_potential.out'").fetchone()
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
        return {deck: s.result.deck, name: s.result.deck_name,
                form: s.result.form.map((f) => [f.id, f.section, f.label, (f.options || []).map((o) => o.head)])}""")


def test_setup_offers_xfac_and_writes_the_clis_deck(app, tmp_path):
    (drv, base, root), _ = app[0][:3], app[1]
    _open_setup(drv, "outputs/Si_sp.out")
    st = _choose(drv, "XFAC")
    assert st["name"] == "Si_xfac.d3"
    lines = st["deck"].splitlines()
    assert lines[0] == "XFAC" and lines[1].endswith(" 1") and lines[-2:] == ["END", "END"]
    rows = drv.execute_script("return [...document.querySelectorAll('#inspector .su-calc-row')].map((r) => [...r.children].map((b) => [b.textContent, b.scrollWidth <= b.clientWidth]))")
    assert [t for t, _ in rows[-2]] == ["ORBITALS", "COOP", "XFAC"] and all(fits for _, fits in rows[-2]), rows
    ids = {i: (sec, label) for i, sec, label, _ in st["form"]}
    assert ids["xfac_reflections"] == ("XFAC", "Reflections") and ids["xfac_wavelength"] == ("XFAC", "Wavelength")
    adv = drv.execute_script("return [...document.querySelectorAll('#inspector .sf-field[data-sf-tier=advanced]')].map((r) => r.dataset.key)")
    assert {"xfac_cell", "xfac_b", "xfac_density", "xfac_xrdspec"} <= set(adv) and "xfac_reflections" not in adv, adv
    d = tmp_path / "m"
    shutil.copytree(Path(root) / "outputs", d / "in")
    R.run_cli_manual(["opt2d3", "-i", "in/Si_sp.out", "-t", "XFAC", "--save-config", "--options-file", "Jm.json",
                      "--output-dir", "out"], R.ENTER, d)
    assert next((d / "out").glob("*.d3")).read_text() == st["deck"]
    U.shot(drv, "cry_prop_b_setup_xfac")


def test_setup_potential_offers_potm(app):
    drv = app[0][0]
    _open_setup(drv, "outputs/Si_sp.out")
    st = _choose(drv, "POTENTIAL")
    row = next(f for f in st["form"] if f[0] == "potential_type")
    assert [o.split(" - ")[0] for o in row[3]] == ["POT3", "POTC", "POTM"], row
    U.shot(drv, "cry_prop_b_setup_potential")


def test_a_potm_file_opens_as_the_map_plot(app):
    drv = app[0][0]
    U.reset(drv, 1280, 800)
    U.open_doc(drv, "potm/diamond_potential.f25", wait_atoms=False)
    H.wait(drv, "const g = document.querySelector('.js-plotly-plot'); return !!(g && g.data && g.data.length)", 90)
    got = drv.execute_script("""const g = document.querySelector('.js-plotly-plot');
        return {type: g.data[0].type, title: g.data[0].colorbar.title.text}""")
    assert got["type"] == "contour" and "Electrostatic potential" in got["title"], got
    U.shot(drv, "cry_prop_b_potm_map")
    U.no_errors(drv)


def _calc_maps(drv, mid, calc_id):
    U.reset(drv, 1280, 800)
    U.open_doc(drv, DB, wait_atoms=False)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0", 60)
    drv.execute_script(f"document.querySelector('#tab-db .dbv-tr[data-id=\"{mid}\"]').dispatchEvent("
                       "new MouseEvent('dblclick', {bubbles: true}))")
    H.wait(drv, f"return !!document.querySelector('#tab-db .dbm-view [data-calc=\"{calc_id}\"]')", 30)
    drv.execute_script(f"document.querySelector('#tab-db .dbm-view [data-calc=\"{calc_id}\"]').click()")
    H.wait(drv, "return !!document.querySelector('#tab-db .dbc [data-tab=Plots]')", 30)
    drv.execute_script("document.querySelector('#tab-db .dbc [data-tab=Plots]').click()")
    H.wait(drv, "const f = document.querySelector('#tab-db .dbc-plot[data-hook=map] .dbc-fig'); "
                "return f && (f.dataset.maps || f.textContent.length > 0)", 60)
    return drv.execute_script("""const s = document.querySelector('#tab-db .dbc-plot[data-hook=map]'), f = s.querySelector('.dbc-fig');
        return {title: s.querySelector('h4').textContent, maps: f.dataset.maps || null, source: f.dataset.source || null,
                text: f.textContent.slice(0, 300)}""")


def test_the_calculation_page_draws_the_maps_from_the_file_then_from_the_database(app):
    drv, info = app[0][0], app[1]
    got = _calc_maps(drv, info["material_id"], info["calc_id"])
    assert got["title"] == "2D maps" and got["maps"] == "1" and got["source"] == "file", got
    assert "Electrostatic potential" in got["text"]
    U.shot(drv, "cry_prop_b_db_calc_map")
    (info["run"] / "diamond_potential.f25").unlink()
    got = _calc_maps(drv, info["material_id"], info["calc_id"])
    assert got["maps"] == "1" and got["source"] == "database" and "from the database" in got["text"], got
    U.shot(drv, "cry_prop_b_db_calc_map_from_db")
    U.no_errors(drv)


def test_the_pxrd_route_takes_the_computed_factors(app):
    drv = app[0][0]
    U.reset(drv, 1280, 800)
    got = drv.execute_async_script("""const cb = arguments[arguments.length - 1];
        window.MACE.api('analysis/run', {body: {tool: 'pxrd', wait: 60,
            params: {factors: 'both', xfac: 'xfac/diamond_xfac.out'}}}).then(cb, (e) => cb({error: e.message}))""")
    assert "error" not in got, got
    res = got.get("result") or {}
    assert res.get("factors") == "computed" and res.get("atomic") and res["intensity"] != res["atomic"]["intensity"]


def test_spolbp_takes_its_reference_in_a_row_and_refuses_without_one(app):
    (drv, base, root), _ = app[0][:3], app[1]
    from selenium.common.exceptions import StaleElementReferenceException
    from selenium.webdriver.common.keys import Keys
    _open_setup(drv, "spolbp/KNbO3_l1_sp.out")
    H.wait(drv, "return !!document.querySelector(`#inspector .su-calc [data-calc='SPOLBP']`)", 120)
    drv.execute_script("document.querySelector(`#inspector .su-calc [data-calc='SPOLBP']`).click()")
    H.wait(drv, "const s = window.__mace.setup.state(); return s.calc === 'SPOLBP' && s.result && !s.busy", 120)
    st = drv.execute_script("const s = window.__mace.setup.state(); return {refused: s.result.refused, decks: "
                            "s.result.decks, ids: s.result.form.map((f) => [f.id, f.section, f.label])}")
    assert not st["decks"] and "SPOLBP needs a reference" in st["refused"], st
    # F456-103: the refusal names the row Setup takes the reference in, not the CLI's flag (spolbp.GUI_HOW)
    assert "choose it in the Reference structure row" in " ".join(st["refused"].split()), st
    assert "--reference" not in st["refused"], st
    assert ["spolbp_reference", "SPOLBP", "Reference structure"] in st["ids"], st["ids"]
    ref = '#inspector .sf-field[data-key="spolbp_reference"] .sf-ctl input'
    # Setup draws its form again when an answer comes in (on a slow runner setup/codes can answer after the run),
    # keeping the focus and the caret: the field is found again then. A stale field refuses the command before
    # any key is sent, so nothing is typed twice; a click or a focus alone draws nothing, so this ends.
    for attempt in range(5):
        try:
            inp = drv.find_element("css selector", ref)
            drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", inp)
            inp.click()
            inp.send_keys("KNbO3_l0_sp.out", Keys.ENTER)         # beside the structure
            break
        except StaleElementReferenceException:
            H.wait(drv, f"return !!document.querySelector('{ref}')", 30)
    else:
        raise AssertionError("the Reference structure field was drawn again at each of 5 tries")
    H.wait(drv, "const s = window.__mace.setup.state(); return s.result && !s.busy && (s.result.decks || []).length === 3",
           180)
    names = drv.execute_script("return window.__mace.setup.state().result.decks.map((d) => d.name)")
    assert sorted(names) == ["KNbO3_l1_spolbp.d3", "KNbO3_l1_spolbp_pol.d3", "KNbO3_l1_spolbp_ref.d3"], names
    assert not H.errors(drv), H.errors(drv)
