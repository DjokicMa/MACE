"""The QE and LAMMPS Setup panes' Options file (JSON) section and Settings › Calculation defaults' QE and LAMMPS rows,
in a browser (Firefox; Chromium with MACE_GUI_BROWSER=chromium): the section is closed until opened, shows the file
``mace convert --code <code> --save-options`` writes for the form (the server's ``setup/code/options`` view), Save
writes it in the CIF's folder, Load fills the form from a file with each value's line "· from <file>"; with Settings'
Functional (QE) or Force field (LAMMPS) set, the pane's method is the setting's, its line says "· from your settings",
and the command writes the method flag; the Settings dialog lists both rows under the codes' product names, numbered
with MACE's default first.

Expected texts are read at test time (V2): the file from the route and from ``mace.codes.cli.options_text``, the
labels from ``setup/form``'s layout, the method lists from ``code_setup.method_list``. The structure is the suite's
diamond_opt.cif (3D; 8 C atoms at a = 3.544811 Å)."""
import json
import os
import shutil

import pytest

import guiharness as H
import p4util as U
from test_setup_code_switch import CMD, DIAMOND, changed, code_pane, form

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

#: the section, its JSON view and its status line
SECTION = "#inspector .su-code-opts"
JSON_TEXT = "const p = document.querySelector('#su-code-json pre'); return p && p.textContent.startsWith('{') ? p.textContent : null"
STATUS = "const s = document.getElementById('su-code-optstate'); return s && s.textContent"
ORIGIN = "const n = document.getElementById('su-code-origin'); return n && n.textContent"
#: code -> (Settings key, the value set, the method flag)
SETTING = {"qe": ("qeFunctional", "PBESOL", "--method-functional"), "lammps": ("lammpsForceField", "UFF",
                                                                              "--method-forcefield")}


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("code_options")
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    a = U.start_app(tmp, width=1400, height=1000, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    shutil.copyfile(DIAMOND, a[2] / DIAMOND.name)
    try:
        H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, DIAMOND.name)
        yield a
    finally:
        U.stop_app(a)
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


def _open_section(drv):
    assert drv.execute_script(f"return !!document.querySelector('{SECTION}.collapsed')"), "closed until opened"
    drv.execute_script(f"document.querySelector('{SECTION} .su-sec-h').click()")
    H.wait(drv, f"return !!document.querySelector('{SECTION}:not(.collapsed)')", 30)
    return H.wait(drv, JSON_TEXT, 120)


def _click(drv, act):
    drv.execute_script("document.getElementById('su-code-optstate').textContent = ''")
    drv.execute_script(f"document.querySelector('{SECTION} [data-cso=\"{act}\"]').click()")
    return H.wait(drv, STATUS, 120)


def _name(drv, name):
    drv.execute_script("""const i = document.getElementById('su-code-optname'); i.value = arguments[0];
        i.dispatchEvent(new Event('input', {bubbles: true}));""", name)


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_the_options_file_section_views_saves_and_loads(app, code):
    drv, base, root, *_ = app
    U.reset(drv)
    f = code_pane(drv, DIAMOND.name, code, "SP")
    typed = {}
    if code == "qe":                                          # a typed value, so the file has one
        cycles = next(x for x in f["fields"] if x["key"] == "scf.max_cycles")["default"]["value"]
        typed = {"scf.max_cycles": cycles + 10}
        f = changed(drv, "scf.max_cycles", str(cycles + 10))
    text = _open_section(drv)
    data = json.loads(text)
    assert data["schema"] == "mace.convert-options/1" and data["code"] == code and data["calc_type"] == "SP", data
    assert data["values"] == typed, data
    # Save writes the shown text in the CIF's folder
    name = "e2e_%s.json" % code
    _name(drv, name)
    status = _click(drv, "save")
    assert status == "Saved %s" % name, status
    assert (root / name).read_text(encoding="utf-8") == text
    # the form moves away from the file, then Load brings it back with each value's origin
    if code == "qe":
        changed(drv, "scf.max_cycles", str(cycles + 20))
        assert H.wait(drv, JSON_TEXT, 120) != text
    status = _click(drv, "load")
    assert status == "Loaded %s" % name, status
    form(drv)
    values = drv.execute_script("return window.__mace.setup.state().code.values")
    for key, value in data["values"].items():
        assert values.get(key) == value, (key, values)
    assert H.wait(drv, JSON_TEXT, 120) == text
    if data["values"]:
        origin = H.wait(drv, ORIGIN, 30)
        assert "· from %s" % name in origin, origin
    U.no_errors(drv)


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_the_settings_method_is_the_pane_s_and_the_command_s(app, code):
    drv, base, root, *_ = app
    key, value, flag = SETTING[code]
    U.reset(drv)
    drv.execute_script("window.__mace.settings.set(arguments[0], arguments[1])", key, value)
    try:
        f = code_pane(drv, DIAMOND.name, code, "SP")
        setting = f["layout"]["setting"]
        origin = H.wait(drv, ORIGIN, 30)
        assert "%s: %s · from your settings (Settings › Calculation defaults)" % (setting["label"], setting["display"]) \
            in origin, origin
        argv = H.wait(drv, CMD, 120)["argv"]
        assert argv[argv.index(flag) + 1] == value, argv
    finally:
        drv.execute_script("window.__mace.settings.set(arguments[0], '')", key)
    U.no_errors(drv)


def test_settings_lists_the_qe_and_lammps_rows(app):
    from mace import codes
    from mace.gui import code_setup
    drv, base, *_ = app
    U.reset(drv)
    drv.execute_script("window.__mace.run('file.settings')")
    H.wait(drv, "return !!document.querySelector('dialog#settings[open]')", 10)
    drv.execute_script("const t = [...document.querySelectorAll('dialog#settings [role=tab], dialog#settings button')]"
                       ".find((b) => b.textContent.trim() === 'Calculation defaults'); if (t) t.click();")
    for code, (key, _, _) in SETTING.items():
        listed = code_setup.method_list(code)
        default = next(c["label"] for c in listed["choices"] if c["value"] == listed["default"])
        first = H.wait(drv, "const s = document.querySelector(`dialog#settings select[data-key=\"${arguments[0]}\"]`);"
                            " return s && s.options.length > 1 ? [...s.options].map((o) => [o.value, o.textContent]) : null",
                       30, key)
        assert first[0] == ["", "1 - %s (default)" % default], first
        assert [o[0] for o in first[1:]] == [c["value"] for c in listed["choices"] if c["value"] != listed["default"]]
        assert all(t.startswith("%d - " % (i + 2)) for i, (_, t) in enumerate(first[1:])), first
        heading = drv.execute_script("const s = document.querySelector(`dialog#settings select[data-key=\"${arguments[0]}\"]`);"
                                     " let h = s.closest('.set-row'); while (h && !h.matches('h4.set-sub')) h = h.previousElementSibling;"
                                     " return h && h.textContent", key)
        assert heading == codes.entry(code).display_name, heading
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    U.no_errors(drv)
