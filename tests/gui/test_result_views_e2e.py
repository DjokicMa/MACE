"""Results views by property kind in headless Firefox (SPEC §5.8): a CRYSTAL output's Properties tab is
drawn as before (no view strip; its rows are the database's); with the development fake codes on in the
server, a fake_md run shows the Series and Thermo chips and draws its thermo series, a fake_mc run also shows
Isotherm point (its single-value rows). The fake runs and their rows live in a temporary database only.

MACE_TEST_RESULT_VIEWS_DOM=<file>: the CRYSTAL tab's text (rows, chips, the derived list; the calc id
masked) is written there when the file does not exist, else compared with it (the comparison with the
W12 base runs this file at both trees)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = [pytest.mark.gui, pytest.mark.guismoke]
pytest.importorskip("selenium.webdriver")

THERMO = {"time_ps": [0.0, 0.01, 0.02, 0.03], "series": {"potential_energy_ev": [-2.0, -2.2, -2.3, -2.35],
                                                         "temperature_k": [150.0, 220.0, 280.0, 300.0]}}
LOADING = [2.0, 2.4, 2.7, 2.9, 3.0, 3.05]
PANE = ".bottom-pane.properties"


def _cli(cwd, *args):
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *args], capture_output=True,
                       text=True, env=e, cwd=str(cwd), timeout=900)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]


def _tab(drv):
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=properties]').click()")
    H.wait(drv, f"return document.querySelector('{PANE}').classList.contains('active')", 5)


def _start(tmp, root, **env):
    a = U.start_app(tmp, width=1400, height=900, root=root, **env)
    a[0].execute_script("window.__mace.settings.set('reduceMotion', 'on')")
    a[0].execute_script("document.querySelector('.shell').style.setProperty('--h-bottom', '420px')")
    return a


# --- 7: a CRYSTAL output, as before -------------------------------------------------------------------
@pytest.fixture
def crystal_app(tmp_path):
    from mace import examples_suite as ES
    root = tmp_path / "root"
    ES.copy_suite(root / "suite")
    out = next((root / "suite").rglob("diamond_sp.out"))
    _cli(root, "analyze", "--extract-properties", "--output-file", str(out), "--db-path", "suite/materials.db",
         "--register", "--register-output-only")
    a = _start(tmp_path, root)
    try:
        yield a, out.relative_to(root).as_posix()
    finally:
        U.stop_app(a)


def _capture(drv):
    return drv.execute_script(f"""const host = document.querySelector('{PANE}');
      const t = (el) => (el ? el.textContent : '').replace(/\\s+/g, ' ').trim();
      return {{chips: [...host.querySelectorAll('button[role=tab]')].map(t), views: !!host.querySelector('.prp-views'),
        where: t(host.querySelector('.prp-where')), banner: t(host.querySelector('.prp-banner')),
        groups: [...host.querySelectorAll('.prp-gh th')].map(t),
        rows: [...host.querySelectorAll('.prp-table tr[data-name]')].map((r) => [r.dataset.name,
          ...[...r.querySelectorAll('td')].map(t)]),
        derived: [...host.querySelectorAll('.prp-derived li')].map(t), cli: t(host.querySelector('.prp-foot .anr-cli'))}};""")


def test_a_crystal_output_shows_the_tab_as_before(crystal_app):
    (drv, _, root, *_), run = crystal_app
    U.open_doc(drv, run, wait_atoms=False)
    _tab(drv)
    H.wait(drv, f"return document.querySelectorAll('{PANE} .prp-table tr[data-name]').length > 0", 60)
    from mace.utils import db_build
    conn = db_build.open_ro(root / "suite" / "materials.db")
    try:
        cid = db_build.calc_for_output(conn, (root / run).resolve())
        names = sorted(r[0] for r in conn.execute("SELECT property_name FROM properties WHERE calc_id = ? UNION ALL "
                                                  "SELECT property_name FROM property_blobs WHERE calc_id = ?", (cid, cid)))
    finally:
        conn.close()
    got = json.loads(json.dumps(_capture(drv)).replace(cid, "<calc>"))
    shown = drv.execute_script(f"return [...document.querySelectorAll('{PANE} .prp-table tr[data-name]')]"
                               ".flatMap((r) => [r.dataset.name, ...(r.dataset.also ? r.dataset.also.split(' ') : [])])")
    assert sorted(shown) == names
    assert got["views"] is False and got["chips"][0] == "This run" and len(got["chips"]) <= 2, got["chips"]
    assert not drv.find_elements("css selector", f"{PANE} [data-pview], {PANE} .prp-ser")
    target = os.environ.get("MACE_TEST_RESULT_VIEWS_DOM")
    if target:
        p = Path(target)
        if p.exists():
            assert got == json.loads(p.read_text()), "the CRYSTAL Properties tab differs from the capture"
        else:
            p.write_text(json.dumps(got, indent=1, sort_keys=True))
    U.no_errors(drv)


# --- 8: fake runs (the dev switch in the server only) -------------------------------------------------
def _fake_run(folder, code):
    doc = {"mace_fake_output": code, "status": "completed", "calc": {"calc_type": "MD" if code == "fake_md" else "MC"}}
    if code == "fake_md":
        doc.update(thermo=THERMO, energy_ev=-2.35)
    else:
        doc.update(loading_count=LOADING, average_loading_count=2.95)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{code}_run.out.json"
    path.write_text(json.dumps(doc, sort_keys=True))
    return path


def _fake_db(db, runs):
    """A temporary materials database with each fake run and its rows (the series in property_blobs)."""
    from mace.database.materials import MaterialDatabase
    m = MaterialDatabase(str(db), ase_db_path=str(db.with_name("structures.db")))
    for path, code in runs:
        mid = f"{code}_run"
        m.create_material(mid, "C2")
        cid = m.create_calculation(mid, "MD" if code == "fake_md" else "MC")
        m.update_calculation_status(cid, "completed", output_file=str(path.resolve()))
        if code == "fake_md":
            m.store_material_property(mid, "md_thermo_series", THERMO, "energy", calc_id=cid, blob=True)
            m.store_material_property(mid, "energy_ev", -2.35, "energy", calc_id=cid, property_unit="eV")
        else:
            m.store_material_property(mid, "mc_loading_series", LOADING, "energy", calc_id=cid, blob=True)
            m.store_material_property(mid, "mc_average_loading_count", 2.95, "energy", calc_id=cid)


@pytest.fixture
def fake_app(tmp_path):
    root = tmp_path / "root"
    md, mc = _fake_run(root / "md", "fake_md"), _fake_run(root / "mc", "fake_mc")
    _fake_db(root / "materials.db", [(md, "fake_md"), (mc, "fake_mc")])
    # the test process never has the switch (tests/conftest.py): the server it starts gets it explicitly
    a = _start(tmp_path, root, MACE_DEV_FAKE_CODES="1")
    try:
        yield a
    finally:
        U.stop_app(a)


def _chips(drv):
    return drv.execute_script(f"return [...document.querySelectorAll('{PANE} [data-pview]')].map((b) => b.textContent)")


def _view(drv, k):
    drv.execute_script(f"document.querySelector('{PANE} [data-pview={k}]').click()")
    H.wait(drv, f"return document.querySelector('{PANE} [data-pview={k}]')?.getAttribute('aria-selected') === 'true'", 5)


def _plots(drv, n):
    """The Series view's plots once all ``n`` are drawn: [{key, y, x title, y title}]."""
    H.wait(drv, f"return [...document.querySelectorAll('{PANE} .prp-ser-chart')].filter((c) => c.data && c.querySelector('.main-svg')).length === {n}", 60)
    return drv.execute_script(f"""return [...document.querySelectorAll('{PANE} .prp-ser-chart')].map((c) => ({{key: c.dataset.key,
        y: [...c.data[0].y], x: c.layout.xaxis.title.text, yt: c.layout.yaxis.title.text,
        acts: !!c.parentElement.querySelector('.pk-acts .pk-export')}}))""")


def test_fake_runs_show_their_views(fake_app):
    drv = fake_app[0]
    U.open_doc(drv, "md/fake_md_run.out.json", wait_atoms=False)
    _tab(drv)
    H.wait(drv, f"return document.querySelectorAll('{PANE} [data-pview]').length > 0", 30)
    assert _chips(drv) == ["Properties", "Thermo"]     # fake_md declares thermo_series (PL-I), the Thermo view draws it
    H.wait(drv, f"return document.querySelectorAll('{PANE} .prp-table tr[data-name]').length === 2", 10)
    # no CRYSTAL definition is listed for a fake run, and nothing offers to extract it (the extractor reads CRYSTAL)
    assert not drv.find_elements("css selector", f"{PANE} .prp-derived li")
    assert not drv.find_elements("css selector", f"{PANE} [data-a=extract]")

    U.open_doc(drv, "mc/fake_mc_run.out.json", wait_atoms=False)
    # the MC run's own chips (the MD run's three are still there until the tab draws the new document)
    H.wait(drv, f"return [...document.querySelectorAll('{PANE} [data-pview]')].map((b) => b.textContent).join('|')"
                " === 'Properties|Series|Isotherm point'", 30)
    assert _chips(drv) == ["Properties", "Series", "Isotherm point"]
    _view(drv, "series")
    plots = _plots(drv, 1)
    assert plots[0]["key"] == "mc_loading_series" and plots[0]["y"] == LOADING and plots[0]["x"] == "Step"
    _view(drv, "isotherm")
    H.wait(drv, f"return document.querySelectorAll('{PANE} .prp-table tr[data-name]').length === 1", 10)
    assert drv.execute_script(f"return [...document.querySelectorAll('{PANE} .prp-table tr[data-name]')].map((r) => r.dataset.name)") \
        == ["mc_average_loading_count"]
    _view(drv, "properties")
    H.wait(drv, f"return document.querySelectorAll('{PANE} .prp-table tr[data-name]').length === 2", 10)
    U.no_errors(drv)
