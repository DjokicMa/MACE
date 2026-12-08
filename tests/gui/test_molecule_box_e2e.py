"""The Properties tab in headless Firefox marks the carrier values of a molecule in a periodic box
"molecule in a periodic box: not meaningful" (Marcus, round 27 item 14 "c"; mace/properties/molecule_box),
keeps every value, keeps the mark when the unit preset converts the row, and marks nothing on a 3D crystal.
The runs: the example suite's diamond DOSS and the same run with only its printed lattice replaced by a 30 Å
box (tests/test_molecule_box_carriers.py builds the same pair), put in a database by the CLI."""
import lzma
import os
import re
import sqlite3
import subprocess
import sys

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

NOTE = "molecule in a periodic box: not meaningful"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mbox_e2e")
    root = tmp / "root"
    runs = root / "runs"
    runs.mkdir(parents=True)
    src = next((H.REPO_ROOT / "examples" / "suite").glob("*/diamond/DOSS"))
    for f in src.iterdir():
        data = lzma.decompress(f.read_bytes()) if f.suffix == ".xz" else f.read_bytes()
        name = f.stem if f.suffix == ".xz" else f.name
        (runs / name).write_bytes(data)
        if name.endswith(".out"):       # the boxed copy: only the printed lattice replaced by a 30 Å box
            box = " DIRECT LATTICE VECTOR COMPONENTS (ANGSTROM)\n" + "".join(
                "   " + "  ".join(f"{30.0 if i == j else 0.0:9.5f}" for j in range(3)) + "\n" for i in range(3))
            text, n = re.subn(r" DIRECT LATTICE VECTOR COMPONENTS \(ANGSTROM\)\n(?:.*\n){3}", box, data.decode())
            assert n == 1
            (runs / "boxed_doss.out").write_text(text)
        else:
            (runs / ("boxed_doss" + name[len("diamond_doss"):])).write_bytes(data)
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                        "runs", "--db-path", "runs/materials.db"], capture_output=True, text=True, env=e, cwd=str(root),
                       timeout=600)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    a = U.start_app(tmp, width=1400, height=900, root=root)
    a[0].execute_script("window.__mace.settings.set('reduceMotion', 'on')")
    a[0].execute_script("document.querySelector('.shell').style.setProperty('--h-bottom', '360px')")
    try:
        yield a
    finally:
        U.stop_app(a)


def _carrier_names(root, run):
    conn = sqlite3.connect(str(root / "runs" / "materials.db"))
    try:
        cid = conn.execute("SELECT calc_id FROM calculations WHERE output_file LIKE ?", (f"%{run}",)).fetchone()[0]
        names = [r[0] for r in conn.execute("SELECT property_name FROM properties WHERE calc_id = ? UNION ALL "
                                            "SELECT property_name FROM property_blobs WHERE calc_id = ?", (cid, cid))]
    finally:
        conn.close()
    return sorted(n for n in names if n.startswith(("carrier_concentration_", "intrinsic_")))


def _open(drv, rel):
    U.open_doc(drv, rel, wait_atoms=False)
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=properties]').click()")
    H.wait(drv, "return document.querySelector('.bottom-pane.properties').classList.contains('active')", 5)
    H.wait(drv, "return document.querySelectorAll('.bottom-pane.properties .prp-table tr[data-name]').length > 0", 30)


def _noted(drv):
    return drv.execute_script(
        "return [...document.querySelectorAll('.bottom-pane.properties tr[data-name]')]"
        ".filter((r) => r.querySelector('.prp-note')).map((r) => [r.dataset.name, r.querySelector('.prp-note').textContent,"
        " r.querySelector('.prp-val').textContent])")


def test_the_boxed_molecules_carrier_rows_are_marked_and_kept(app):
    drv, root = app[0], app[2]
    _open(drv, "runs/boxed_doss.out")
    carriers = _carrier_names(root, "boxed_doss.out")
    assert carriers
    rows = _noted(drv)
    assert sorted(r[0] for r in rows) == carriers
    assert all(r[1] == f"({NOTE})" and r[2].strip() != f"({NOTE})" for r in rows)     # the value is still shown
    # a row's Unit cell rewrites its value in place (updateRow): the value changes, the mark stays
    got = drv.execute_script("""
        const tr = [...document.querySelectorAll('.bottom-pane.properties tr[data-name]')]
          .find((r) => r.querySelector('.prp-note') && r.querySelector('select.prp-usel'));
        if (!tr) return null;
        const s = tr.querySelector('select.prp-usel'), before = tr.querySelector('.prp-v').textContent;
        const other = [...s.options].find((o) => o.value !== s.value);
        s.value = other.value; s.dispatchEvent(new Event('change', {bubbles: true}));
        return [tr.dataset.name, before];""")
    assert got, "no marked row with a unit picker"
    H.wait(drv, "const tr = document.querySelector('.bottom-pane.properties tr[data-name=%s]');"
                "return tr.querySelector('.prp-v').textContent !== '%s'" % (got[0], got[1]), 5)
    assert sorted(r[0] for r in _noted(drv)) == carriers
    U.no_errors(drv)


def test_a_3d_crystal_has_no_mark(app):
    drv, root = app[0], app[2]
    _open(drv, "runs/diamond_doss.out")
    assert _carrier_names(root, "diamond_doss.out")
    assert _noted(drv) == []
    U.no_errors(drv)
