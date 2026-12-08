"""Build › Generate in the browser (round 67 parity with the CLI's ``--pyxtal-species Na=4 --pyxtal-species Cl=4``):
an element map with no structure open is typed as Element=value pairs (``setup/schema_form.js``), so
``generate.pyxtal`` can be filled and created from the GUI; with a structure open the field is the per-element table it
was (``test_ux_form_controls``'s pinned outline and its element-map case cover that markup).

Both browsers: ``MACE_GUI_BROWSER=chromium`` runs the file in Chromium (p4util). The real dialog case needs PyXtal in
the server's interpreter (the kind is grayed without it).
"""
import importlib.util

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

SF = "const SF = await import(document.querySelector('script[src*=\"/js/shell.js\"]').src.replace('shell.js', 'setup/schema_form.js'));"
HOST = "#bld-gen-host"
DRAW = "const done = arguments[arguments.length - 1]; (async () => {" + SF + """
    let host = document.querySelector('#bld-gen-host');
    if (window.__genForm) { window.__genForm.destroy(); window.__genForm = null; }
    if (!host) { host = document.createElement('div'); host.id = 'bld-gen-host'; host.className = 'setup su-form';
      Object.assign(host.style, {position: 'fixed', top: '60px', right: '0px', width: '420px', zIndex: 50,
        background: 'var(--surface)'}); document.body.appendChild(host); }
    window.__gen = {values: null};
    window.__genForm = SF.render(host, arguments[0], arguments[2] || {}, (v) => { window.__gen.values = v; },
                                 arguments[1] || {});
    return true; })().then(done, (e) => done('error: ' + e.message));"""


def _form():
    """A one-field Builder form with an element map (the shape ``schema.to_form_json`` sends)."""
    f = {"key": "pyxtal.species", "type": "element_map", "label": "Composition", "section": "", "scope": "builder",
         "units": "", "help": "The atoms of each element in the cell (Na=4, Cl=4)", "required": True, "advanced": False,
         "default": {"value": None, "origin": "none", "note": "", "display": "", "line": "Not set"},
         "choices": None, "constraints": {"min": 1}, "visible_when": None, "depends_on": [], "refresh_on": [],
         "cli_flag": "--pyxtal-species", "dynamic": False}
    return {"schema": "mace.optionform/1", "code": None, "host": "builder", "sections": [], "fields": [f],
            "refusals": [], "merged": [], "values_display": {}}


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("bld_generate"))
    try:
        yield a
    finally:
        U.stop_app(a)


@pytest.fixture
def drv(app):
    d = app[0]
    U.reset(d)
    yield d
    d.execute_script("if (window.__genForm) { window.__genForm.destroy(); window.__genForm = null; }"
                     " const h = document.querySelector('#bld-gen-host'); if (h) h.remove();")


def draw(drv, opts=None, values=None):
    got = drv.execute_async_script(DRAW, _form(), opts or {}, values or {})
    assert got is True, got


def js(drv, script, *args):
    return drv.execute_script(f"const host = document.querySelector('{HOST}'); " + script, *args)


def typed(drv, text):
    js(drv, "const i = host.querySelector('input[data-free]'); i.value = arguments[0];"
            " i.dispatchEvent(new Event('change', {bubbles: true}))", text)
    return drv.execute_script("return window.__gen.values")


def test_without_a_structure_the_element_map_takes_element_value_pairs(drv):
    draw(drv)
    got = js(drv, "const i = host.querySelector('input[data-free]'); return i && [i.type, i.placeholder,"
                  " i.getAttribute('aria-label'), host.querySelectorAll('.sf-emap').length,"
                  " host.textContent.includes('Open a structure')]")
    assert got == ["text", "Element=value pairs: Na=4, Cl=4", "Composition", 0, False]
    assert typed(drv, "Na=4, Cl=4")["pyxtal.species"] == {"Na": 4, "Cl": 4}
    assert typed(drv, "Si=8")["pyxtal.species"] == {"Si": 8}
    assert typed(drv, "Na=4 Cl")["pyxtal.species"] == "Na=4 Cl"      # not pairs: posted as typed, the server says why
    assert "pyxtal.species" not in typed(drv, "")
    U.no_errors(drv)


def test_a_redraw_shows_the_values_as_pairs(drv):
    draw(drv, values={"pyxtal.species": {"Na": 4, "Cl": 4}})
    shown = js(drv, "return host.querySelector('input[data-free]').value")
    assert sorted(shown.split(", ")) == ["Cl=4", "Na=4"], shown
    U.no_errors(drv)


def test_with_a_structure_the_field_is_the_per_element_table(drv):
    draw(drv, {"species": ["Na", "Cl"]})
    rows = js(drv, "return [host.querySelectorAll('input[data-free]').length,"
                   " [...host.querySelectorAll('.sf-emap tr')].map((r) => r.querySelector('th').textContent)]")
    assert rows == [0, ["Na", "Cl"]]
    U.no_errors(drv)


DLG = "document.getElementById('builder-generate.pyxtal')"


@pytest.mark.skipif(importlib.util.find_spec("pyxtal") is None,
                    reason="PyXtal is not installed in the server's interpreter (generate.pyxtal is grayed)")
def test_the_pyxtal_dialog_takes_a_typed_composition(drv):
    drv.execute_script("window.__mace.run('build.generate.pyxtal')")
    H.wait(drv, f"const d = {DLG}; return !!(d && d.open && d.querySelector('.sf-field[data-key=\"pyxtal.species\"] "
                "input[data-free]'))", 30)
    for key, value in (("pyxtal.group", "225"), ("pyxtal.species", "Na=4, Cl=4")):
        drv.execute_script(f"""const d = {DLG}; const i = d.querySelector(`.sf-field[data-key="${{arguments[0]}}"] input`);
            i.value = arguments[1]; i.dispatchEvent(new Event('input', {{bubbles: true}}));
            i.dispatchEvent(new Event('change', {{bubbles: true}}));""", key, value)
    # the form's answer for the typed values: the composition is taken (no "Enter composition" and no refusal naming
    # it); the generic dialog then asks only for its job folder, which PB-E4's panel adds
    H.wait(drv, f"const d = {DLG}; return !/Enter composition|Composition needs a value/.test(d.textContent)", 60)
    text = drv.execute_script(f"return {DLG}.textContent")
    assert "takes one value per element" not in text and "Open a structure" not in text, text[:600]
    assert drv.execute_script(f"return {DLG}.querySelector('.sf-field[data-key=\"pyxtal.species\"] input').value") \
        == "Na=4, Cl=4"
    U.no_errors(drv)
