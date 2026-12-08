"""Calculation › Calculators… in headless Firefox: the panel opens from its
command on a structure, lists the backends with the ML potentials labeled by
package (MACE-MP from mace-torch), hides the device row for a
force field, runs a UFF4MOF single point and an EQeq charge job with their
readouts, opens an optimized structure as a new document, and shows the
setup commands of an uninstalled backend. No JS errors."""
import sys
import time
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preopt"))
import preopt_fixtures as F  # noqa: E402


def _moved_mgo(root):
    """structures/MgO_moved.cif: MgO.cif's conventional cell in P 1 with one Mg 0.15 A and 0.05 A off its site."""
    fcc = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
    sites = [("Mg", (x, y, z)) for x, y, z in fcc] + [("O", ((x + .5) % 1, y, z)) for x, y, z in fcc]
    sites[0] = ("Mg", (0.0356, 0.0119, 0.0))                     # a = 4.212 A
    (root / "structures" / "MgO_moved.cif").write_text(
        "data_MgO_moved\n_cell_length_a 4.2120\n_cell_length_b 4.2120\n_cell_length_c 4.2120\n"
        "_cell_angle_alpha 90.00\n_cell_angle_beta 90.00\n_cell_angle_gamma 90.00\n"
        "_symmetry_space_group_name_H-M 'P 1'\n_symmetry_Int_Tables_number 1\n\nloop_\n_atom_site_label\n"
        "_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
        + "".join("%s%d %s %.4f %.4f %.4f\n" % (e, i + 1, e, *f) for i, (e, f) in enumerate(sites)))


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("calc_e2e")
    root = H.examples_copy(tmp)
    _moved_mgo(root)
    py = F.make_fake_python(tmp / "venv")
    a = U.start_app(tmp, root=root, MACE_GUI_NO_WARMUP="1", MACE_MLIP_PYTHON=str(py), PATH="/usr/bin:/bin",
                    XDG_DATA_HOME=str(tmp / "data"))
    try:
        yield a
    finally:
        U.stop_app(a)


def q(drv, k, prop="value"):
    return drv.execute_script(f"const e = document.querySelector('#calc-panel [data-k=\"{k}\"]'); return e ? e.{prop} : null")


def set_field(drv, k, value):
    drv.execute_script(f"""const e = document.querySelector('#calc-panel [data-k="{k}"]');
        e.value = arguments[0]; e.dispatchEvent(new Event('input', {{bubbles: true}})); e.dispatchEvent(new Event('change', {{bubbles: true}}));""", value)


def open_panel(drv, path):
    U.open_doc(drv, path)
    drv.execute_script("window.__mace.run('calc.calculators')")
    H.wait(drv, "return !!document.querySelector('#calc-panel[open]')", 10)
    H.wait(drv, "const c = document.querySelector('#calc-panel [data-k=\"checking\"]'); return c && c.hidden", 60)


def run_and_wait(drv, timeout=120):
    drv.execute_script("document.querySelector('#calc-panel [data-k=\"run\"]').click()")
    H.wait(drv, "const r = document.querySelector('#calc-panel [data-k=\"summary\"]'); return r && r.textContent.length > 0", timeout)
    return q(drv, "result", "textContent")


def test_panel_uff_eqeq_and_hints(app):
    drv = app[0]
    U.reset(drv)
    open_panel(drv, "structures/MgO.cif")
    labels = drv.execute_script("return [...document.querySelectorAll('#calc-panel [data-k=\"backend\"] option')].map((o) => o.textContent)")
    assert any("UFF" in x for x in labels) and any("mace-torch" in x for x in labels)
    set_field(drv, "backend", "uff")
    assert drv.execute_script("return document.querySelector('#calc-panel [data-k=\"device-row\"]').hidden")
    set_field(drv, "task", "sp")
    text = run_and_wait(drv)
    assert "Single point" in text and "Energy" in text
    set_field(drv, "backend", "eqeq")
    set_field(drv, "task", "charges")
    text = run_and_wait(drv)
    assert "Charges by element" in text and "Mg" in text
    # an uninstalled backend: its setup commands are listed
    assert "conda install" in q(drv, "unavailable", "textContent")
    U.no_errors(drv)


def test_panel_opt_opens_new_document(app):
    drv = app[0]
    U.reset(drv)
    open_panel(drv, "structures/NaCl.cif")
    n0 = drv.execute_script("return window.__mace.docs ? window.__mace.docs().length : document.querySelectorAll('.tab').length")
    set_field(drv, "backend", "uff")
    set_field(drv, "task", "opt")
    set_field(drv, "steps", "20")
    text = run_and_wait(drv)
    assert "Geometry optimization" in text and "CRYSTAL OPT" in text
    end = time.time() + 20
    while time.time() < end:
        n1 = drv.execute_script("return window.__mace.docs ? window.__mace.docs().length : document.querySelectorAll('.tab').length")
        if n1 > n0:
            break
        time.sleep(0.2)
    assert n1 > n0
    U.no_errors(drv)


def test_panel_charge_spin_and_task_head_for_the_models_that_take_them(app):
    drv = app[0]
    U.reset(drv)
    open_panel(drv, "structures/MgO.cif")
    set_field(drv, "backend", "mlip")
    set_field(drv, "method", "orbmol-v2")
    assert not q(drv, "mult-row", "hidden") and not q(drv, "charge-row", "hidden") and not q(drv, "cs-note", "hidden")
    assert q(drv, "charge") == "" and q(drv, "head-row", "hidden")
    set_field(drv, "method", "meta-uma-s-1p1")
    assert not q(drv, "head-row", "hidden")
    heads = drv.execute_script("return [...document.querySelectorAll('#calc-panel [data-k=\"task_head\"] option')].map((o) => o.value)")
    assert heads == ["", "omat", "omol", "oc20", "odac", "omc"]
    set_field(drv, "method", "acesuit-mace-mpa-0-medium")
    assert q(drv, "mult-row", "hidden") and q(drv, "head-row", "hidden") and q(drv, "charge-row", "hidden")
    set_field(drv, "backend", "xtb")
    assert q(drv, "charge") == "0" and q(drv, "mult-row", "hidden")
    U.no_errors(drv)


def test_panel_freq_zpe_row_carries_the_not_at_a_minimum_note(app):
    """The Frequencies readout of a structure that is not at a minimum of the potential (UFF on MgO.cif with
    one Mg moved 0.15 A, max force above 0.05 eV/A): the ZPE and F vib rows carry the run's own note, the sentence
    mace calc prints (``report.thermo_note``), once, not only a warning line further down."""
    drv = app[0]
    U.reset(drv)
    open_panel(drv, "structures/MgO_moved.cif")
    set_field(drv, "backend", "uff")
    set_field(drv, "task", "freq")
    text = run_and_wait(drv, timeout=300)
    assert "ZPE" in text
    rows = drv.execute_script("""return [...document.querySelectorAll('#calc-panel .calc-table tr')].map((r) =>
        [r.dataset.k || '', r.textContent.trim()])""")
    names = [t for k, t in rows]
    at = next(i for i, t in enumerate(names) if t.startswith("ZPE"))
    notes = [(i, t) for i, (k, t) in enumerate(rows) if k == "thermo-note"]
    assert len(notes) == 1 and notes[0][0] > at, rows
    assert "not at a minimum" in notes[0][1] and "optimize it first" in notes[0][1]
    assert text.count("not at a minimum") == 1, text
    U.no_errors(drv)
