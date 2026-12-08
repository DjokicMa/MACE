"""The Settings dialog's copy pass and regrouping change no setting (UXR2-q's guard, Firefox and Chromium).

Every key of the Settings rows as they were before the pass (``SCHEMA``, ``SITE_ROWS`` and ``CODE_KEYS`` of
``mace/gui/static/js/lazy/settings_schema.js``; ``BEFORE`` below, read from the page) is still a row, with the same
default value (``settings.js`` ``DEFAULTS``) and every choice it offered; the dialog draws every row in its section
with the value the settings hold, except the three rows that do nothing yet (Bond coloring, Length unit, Heartbeat):
they stay in the schema, hidden, and their stored values are kept. The UI scale is the one list that gains choices.

The other UXR2-q files import this one's helpers (``start``, ``stop``, ``open_settings``, ``section``, ``dump``)."""
import json
from types import SimpleNamespace

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")                 # the server reads the structures with it

BROWSERS = ("firefox", "chromium")
HIDDEN = {"bondColoring", "lengthUnit", "heartbeatSeconds"}

# What the page's schema holds: rows [key, section, control, default, choices or null, hidden, group, help, stored, label],
# site rows [key, section, help, stored, label], code keys [code, key, help, stored, label]
DUMP = """const done = arguments[arguments.length - 1];
import(document.querySelector('script[src*="/js/shell.js"]').src.replace('shell.js', 'lazy/settings_schema.js')).then((m) => {
  const D = window.__mace.settings.defaults();
  done({schema: m.SCHEMA.map((r) => [r.key, r.section, r.control, D[r.key] === undefined ? null : D[r.key],
          Array.isArray(r.options) ? r.options.map((o) => String(o[0])) : null, !!r.hidden, r.group || null, r.help || "", r.stored || "", r.label]),
        site: m.SITE_ROWS.map((r) => [r.key, r.section, r.help || "", r.stored || "", r.label]),
        code: Object.entries(m.CODE_KEYS).flatMap(([c, ks]) => ks.map((k) => k.length > 2 ? [c, k[0], k[2], k[3] || "", k[1]] : [c, k[0], k[1], "", ""])),
        sections: m.SECTIONS.map((s) => s[0])});
}).catch((e) => done({error: String(e && e.stack || e)}));"""

# Each drawn row's value as the dialog shows it, beside the value the settings hold: the rows that differ
READ = """const keys = arguments[0], out = {}, bad = [];
const S = window.__mace.settings;
for (const row of document.querySelectorAll('#settings .set-pane [data-row]')) out[row.dataset.row] = row;
for (const [k, control] of keys) {
  const row = out[k];
  if (!row) { bad.push([k, 'not drawn']); continue; }
  const v = S.get(k);
  let shown = null, want = null;
  if (control === 'segmented' || control === 'themes') {
    const on = row.querySelector('[role=radio][aria-checked="true"]'); shown = on ? on.dataset.val : null; want = String(v);
  } else if (control === 'select' || control === 'cli') {
    shown = row.querySelector('select').value; want = String(v);
  } else if (control === 'check') {
    shown = row.querySelector('input[type=checkbox]').checked; want = !!v;
  } else if (control === 'range' || control === 'number') {
    shown = Number(row.querySelector('input[data-key]').value); want = Number(v);
    if (Math.abs(shown - want) < 1e-9) shown = want;
  } else if (control === 'triple' || control === 'pair') {
    shown = row.querySelector('input[data-key]').value; want = (v || []).join(', ');
  } else if (control === 'list') {
    shown = row.querySelector('textarea').value; want = (v || []).join('\\n');
  } else if (control === 'color') {
    if (!/^#[0-9a-f]{6}$/i.test(v || '')) continue;
    shown = row.querySelector('input[type=color]').value.toLowerCase(); want = v.toLowerCase();
  } else if (control === 'saved') {
    shown = !!row.querySelector('output.set-saved'); want = true;
  } else {
    shown = row.querySelector('input[data-key]').value; want = String(v);
  }
  if (shown !== want) bad.push([k, shown, want]);
}
return {bad, drawn: Object.keys(out)};"""


def start(tmp, browser, width=1280, height=800, site_text="", **env):
    """The real `mace gui` on a demo copy with its own site file, HOME and XDG folders (nothing of the real home), in
    ``browser``."""
    root = H.examples_copy(tmp)
    site, home = tmp / "site.toml", tmp / "home"
    site.write_text(site_text)
    home.mkdir()
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1", MACE_SITE_CONFIG=str(site), HOME=str(home), **env)
    try:
        drv = H.browser(browser, width=width, height=height)
        drv.set_script_timeout(120)
        H.load(drv, base)
    except BaseException:
        proc.terminate()
        proc.wait(timeout=15)
        raise
    return SimpleNamespace(drv=drv, proc=proc, base=base, root=root, site=site, home=home, xdg=tmp / "xdg", tmp=tmp,
                           browser=browser)


def stop(a):
    try:
        a.drv.quit()
    finally:
        a.proc.terminate()
        a.proc.wait(timeout=15)


def open_settings(drv, sec=None):
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.run('file.settings')")
    H.wait(drv, "return !!document.querySelector('dialog#settings[open]')", 20)
    if sec:
        section(drv, sec)


def section(drv, sec):
    drv.execute_script("document.querySelector(`#settings .set-nav-item[data-sec='${arguments[0]}']`).click()", sec)
    H.wait(drv, "return document.querySelector(`#settings .set-nav-item[data-sec='${arguments[0]}']`).classList.contains('active')", 10, sec)


def dump(drv):
    d = drv.execute_async_script(DUMP)
    assert "error" not in d, d
    return d


# The rows before the copy pass (read with DUMP at the package's base, e76f50aeb): key -> [section, control, default,
# choices or None]; the site rows' and the code keys' keys
BEFORE = json.loads(r"""{"schema": {
  "theme": ["appearance", "themes", "system", ["system", "light", "dark", "sepia", "black", "hc-light", "hc-dark", "cvd", "catppuccin-mocha", "catppuccin-latte", "dracula", "gruvbox-dark", "nord", "one-dark", "solarized-dark", "solarized-light", "tokyo-night", "tokyo-night-storm"]],
  "plots.surface": ["appearance", "segmented", "theme", ["theme", "light", "dark"]],
  "plots.style": ["appearance", "select", "default", ["default", "publication", "presentation", "grayscale", "colorblind", "vesta"]],
  "plots.style.band": ["appearance", "select", "same", ["same", "default", "publication", "presentation", "grayscale", "colorblind"]],
  "plots.style.spectra": ["appearance", "select", "same", ["same", "default", "publication", "presentation", "grayscale", "colorblind"]],
  "plots.style.maps": ["appearance", "select", "same", ["same", "default", "publication", "vesta", "presentation", "grayscale", "colorblind"]],
  "plots.style.scf": ["appearance", "select", "same", ["same", "default", "publication", "presentation", "grayscale", "colorblind"]],
  "density": ["appearance", "segmented", "comfortable", ["compact", "comfortable"]],
  "uiScale": ["appearance", "segmented", 100, ["90", "100", "110", "120", "130"]],
  "reduceMotion": ["appearance", "segmented", "system", ["system", "on", "off"]],
  "inspector.detail": ["appearance", "segmented", "remember", ["remember", "basic", "advanced"]],
  "colorScheme": ["viewport", "select", "vesta", null],
  "radiusSet": ["viewport", "select", "atomic", ["atomic", "covalent", "ionic", "vdw"]],
  "atomScale": ["viewport", "range", 0.4, null],
  "bondRadius": ["viewport", "range", 0.12, null],
  "bondTolerance": ["viewport", "range", 1.15, null],
  "bondMin": ["viewport", "number", 0.1, null],
  "bondMetalMetal": ["viewport", "check", false, null],
  "bondColoring": ["viewport", "segmented", "split", ["split", "uniform"]],
  "background": ["viewport", "select", "theme", ["theme", "white", "black", "custom"]],
  "backgroundColor": ["viewport", "color", "", null],
  "labels": ["viewport", "select", "off", ["off", "element", "index", "both", "wyckoff"]],
  "labelSize": ["viewport", "number", 12, null],
  "projection": ["viewport", "segmented", "orthographic", ["orthographic", "perspective"]],
  "viewport.defaultView": ["viewport", "segmented", "standard", ["standard", "a", "c"]],
  "quality": ["viewport", "select", "auto", ["auto", "low", "medium", "high"]],
  "antialias": ["viewport", "check", true, null],
  "viewport.rotation": ["viewport", "segmented", "free", ["free", "axes"]],
  "viewport.angleSnap": ["viewport", "segmented", "off", ["off", "15", "30", "45", "90", "custom"]],
  "viewport.snapStep": ["viewport", "number", 15, null],
  "viewport.rotatePivot": ["viewport", "select", "centroid", ["centroid", "com", "cell", "origin"]],
  "viewport.zoomToward": ["viewport", "segmented", "center", ["center", "pointer"]],
  "invertWheelZoom": ["viewport", "check", false, null],
  "showAxes": ["viewport", "check", true, null],
  "showCell": ["viewport", "check", true, null],
  "showBoundary": ["viewport", "check", true, null],
  "showPolyhedra": ["viewport", "check", false, null],
  "polyCenters": ["viewport", "text", "auto", null],
  "polyOpacity": ["viewport", "range", 0.5, null],
  "polyEdges": ["viewport", "check", true, null],
  "polyCenterAtom": ["viewport", "segmented", "small", ["small", "hidden", "full"]],
  "displayLo": ["viewport", "triple", [0, 0, 0], null],
  "displayHi": ["viewport", "triple", [1, 1, 1], null],
  "bondedOutside": ["viewport", "select", "off", ["off", "neighbors", "molecules"]],
  "depthCue": ["viewport", "range", 0.15, null],
  "renderPreset": ["viewport", "select", "default", ["default", "flat", "publication", "presentation", "glossy", "custom"]],
  "renderCustom": ["viewport", "saved", null, null],
  "stylePreset": ["viewport", "select", "default", ["default", "vesta", "spacefill", "wireframe", "grayscale", "polyhedral", "magnetic", "cartoon", "custom"]],
  "styleCustom": ["viewport", "saved", null, null],
  "atomDraw": ["viewport", "select", "auto", ["auto", "ballstick", "spacefill", "sticks", "cartoon"]],
  "atomColor": ["viewport", "select", "scheme", ["scheme", "vesta", "gray", "spin", "chain", "residue", "ss", "position", "bfactor", "custom"]],
  "cartoon.shape": ["viewport", "segmented", "ribbon", ["ribbon", "tube", "trace"]],
  "cartoon.width": ["viewport", "number", 1.3, null],
  "cartoon.coilRadius": ["viewport", "number", 0.3, null],
  "cartoon.arrows": ["viewport", "check", true, null],
  "cartoon.opacity": ["viewport", "range", 1, null],
  "cartoon.quality": ["viewport", "segmented", "medium", ["low", "medium", "high"]],
  "atomRadii": ["viewport", "select", "auto", ["auto", "atomic", "vdw"]],
  "styleOutline": ["viewport", "check", false, null],
  "lightStrength": ["viewport", "range", 1, null],
  "lightDirection": ["viewport", "segmented", "front", ["front", "upper-left", "top"]],
  "ambient": ["viewport", "range", 0, null],
  "shininess": ["viewport", "range", 0, null],
  "ambientOcclusion": ["viewport", "range", 0, null],
  "outline": ["viewport", "check", false, null],
  "outlineWidth": ["viewport", "range", 0.1, null],
  "outlineColor": ["viewport", "color", "", null],
  "cellColor": ["viewport", "color", "", null],
  "viewport.vacuumMode": ["viewport", "select", "bbox", ["bbox", "open", "cell", "crystal", "gap"]],
  "viewport.vacuumGap": ["viewport", "number", 10, null],
  "viewport.printPatterns": ["viewport", "segmented", "off", ["off", "auto", "all"]],
  "coordMode": ["units", "segmented", "frac", ["frac", "cart"]],
  "lengthUnit": ["units", "segmented", "Å", ["Å", "bohr"]],
  "energyUnit": ["units", "select", "eV", ["eV", "meV", "Ha", "kJ/mol", "kcal/mol"]],
  "decimals.coord": ["units", "number", 5, null],
  "decimals.length": ["units", "number", 4, null],
  "decimals.angle": ["units", "number", 3, null],
  "plots.relTo": ["plots", "select", "final", ["first", "final", "minimum", "absolute"]],
  "plots.segments": ["plots", "segmented", "continuous", ["continuous", "separate"]],
  "plots.logDeltaE": ["plots", "check", false, null],
  "plots.per": ["plots", "segmented", "cell", ["cell", "atom", "fu"]],
  "plots.dosColors": ["plots", "select", "auto", ["auto", "total", "element", "orbital", "element-orbital"]],
  "plots.dosTotal": ["plots", "check", true, null],
  "plots.spinDos": ["plots", "segmented", "auto", ["auto", "mirrored", "overlaid"]],
  "plots.spinColors": ["plots", "select", "auto", ["auto", "mace", "blue-red", "black-vermilion", "custom"]],
  "plots.spinUp": ["plots", "color", "", null],
  "plots.spinDown": ["plots", "color", "", null],
  "plots.bandStyle": ["plots", "select", "auto", ["auto", "single", "overlay", "ink"]],
  "plots.bandColor": ["plots", "color", "", null],
  "plots.spinDownDash": ["plots", "segmented", "dash", ["dash", "dot", "dashdot", "solid"]],
  "plots.dosSmooth": ["plots", "number", 0, null],
  "plots.background": ["plots", "select", "theme", ["theme", "white", "black", "custom"]],
  "plots.backgroundColor": ["plots", "color", "", null],
  "plots.lineWidth": ["plots", "number", 1.5, null],
  "plots.exportScale": ["plots", "number", 2, null],
  "plots.energyWindow": ["plots", "pair", [-6, 6], null],
  "plots.fermiShift": ["plots", "number", 0, null],
  "analysis.imagNoiseCm": ["plots", "number", 20, null],
  "defects.minImageDistance": ["editor", "number", 10, null],
  "symmetryModeDefault": ["editor", "segmented", "sym", ["sym", "p1"]],
  "symprec": ["editor", "number", 0.001, null],
  "defaultElement": ["editor", "element", "C", null],
  "nudgeStepFrac": ["editor", "number", 0.01, null],
  "nudgeStepCart": ["editor", "number", 0.05, null],
  "wrapIntoCell": ["editor", "check", true, null],
  "confirmOverwrite": ["editor", "check", true, null],
  "keepBackup": ["editor", "check", true, null],
  "autosaveDrafts": ["editor", "number", 10, null],
  "undoLimit": ["editor", "number", 200, null],
  "explorerExclude": ["files", "list", ["*.bak", "__pycache__", "*.tmp"], null],
  "defaultDb": ["files", "text", "", null],
  "recentLimit": ["files", "number", 15, null],
  "database.columns": ["files", "list", ["material_id", "formula", "space_group", "dimensionality", "n_calcs", "n_completed", "status", "updated_at"], null],
  "database.refreshSeconds": ["files", "select", 30, ["0", "15", "30", "60"]],
  "files.liveMinutes": ["files", "number", 10, null],
  "files.historyKeep": ["files", "number", 20, null],
  "files.historyDays": ["files", "number", 30, null],
  "files.historyMaxMB": ["files", "number", 500, null],
  "files.historyOutputsMaxMB": ["files", "number", 1000, null],
  "files.trashDir": ["files", "text", "", null],
  "files.trashRetention": ["files", "select", "", null],
  "files.trashDays": ["files", "number", 7, null],
  "files.openFreqAs": ["files", "segmented", "modes", ["modes", "structure"]],
  "freq.amplitudeScale": ["files", "segmented", "physical", ["physical", "normalized"]],
  "notifications.infoSeconds": ["appearance", "number", 6, null],
  "mesh.quality": ["viewport", "segmented", "standard", ["draft", "standard", "high", "publication"]],
  "volume.quality": ["viewport", "segmented", "medium", ["low", "medium", "high"]],
  "volume.mepColors": ["viewport", "segmented", "chemistry", ["chemistry", "physics"]],
  "pores.accessible": ["viewport", "check", true, null],
  "pores.inaccessible": ["viewport", "check", true, null],
  "pores.opacity": ["viewport", "range", 0.5, null],
  "pores.style": ["viewport", "segmented", "solid", ["solid", "wireframe", "edges", "points"]],
  "pores.shading": ["viewport", "segmented", "smooth", ["smooth", "flat"]],
  "pores.sides": ["viewport", "segmented", "auto", ["auto", "single", "double"]],
  "pores.quality": ["viewport", "segmented", "preview", ["preview", "draft", "standard", "high", "publication"]],
  "pores.dropNearWhileDragging": ["viewport", "check", false, null],
  "pores.colorPockets": ["viewport", "check", false, null],
  "spectra.lineShape": ["files", "segmented", "lorentzian", ["lorentzian", "gaussian"]],
  "structure.vacuumGap": ["editor", "number", 8, null],
  "structure.dimVacuum": ["editor", "number", 5, null],
  "export.dpi": ["files", "number", 150, null],
  "export.units": ["files", "segmented", "in", ["in", "cm"]],
  "export.vectorShading": ["files", "segmented", "flat", ["flat", "shaded"]],
  "saveFormat": ["files", "segmented", "cif", ["cif", "poscar", "xyz"]],
  "functional": ["mace", "cli", "", null],
  "basisSet": ["mace", "cli", "", null],
  "qeFunctional": ["mace", "select", "", null],
  "lammpsForceField": ["mace", "select", "", null],
  "exampleConfig": ["mace", "cli", "", null],
  "optionsFileName": ["mace", "text", "gui_options.json", null],
  "setupAutoPreview": ["mace", "check", true, null],
  "runPreflightOnPreview": ["mace", "check", false, null],
  "session.idleHours": ["server", "segmented", 12, ["1", "4", "12", "24", "72", "0"]],
  "session.maxDays": ["server", "number", 7, null],
  "server.idleStopHours": ["server", "number", 0, null],
  "update.check": ["server", "check", true, null],
  "update.channel": ["server", "segmented", "release", ["release", "preview", "latest"]],
  "update.intervalHours": ["server", "number", 6, null],
  "cluster.pollSeconds": ["cluster", "number", 60, null],
  "cluster.showView": ["cluster", "segmented", "auto", ["auto", "on", "off"]],
  "cluster.notify": ["cluster", "check", false, null],
  "submit.rememberLast": ["mace", "check", true, null],
  "rejoin": ["mace", "select", "", ["", "touching", "nearest", "off"]],
  "rejoinMargin": ["mace", "number", "", null],
  "heartbeatSeconds": ["advanced", "number", 10, null],
  "devShowCommandIds": ["advanced", "check", false, null],
  "max_workers": ["advanced", "number", 0, null],
  "analysis.batchJobs": ["advanced", "number", 2, null],
  "cache_mb": ["advanced", "number", 512, null],
  "gpu_device": ["advanced", "select", "0", ["none", "0", "1", "2", "3"]]},
 "site": ["properties.dos_temperature_k"],
 "code": ["qe.pseudo_root", "qe.pseudo_dir", "qe.default_pseudo_family"]}""")


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    a = start(tmp_path_factory.mktemp(f"uxr2q_guard_{request.param}"), request.param)
    try:
        yield a
    finally:
        stop(a)


def test_every_setting_keeps_its_key_default_and_choices(app):
    d = dump(app.drv)
    now = {r[0]: r for r in d["schema"]}
    for key, (sec, control, default, choices) in BEFORE["schema"].items():
        assert key in now, key
        assert json.dumps(now[key][3], sort_keys=True) == json.dumps(default, sort_keys=True), (key, now[key][3], default)
        if choices is not None and now[key][4] is not None:
            assert set(choices) <= set(now[key][4]), (key, choices, now[key][4])
    # the hidden rows are the three that do nothing yet, and only they
    assert {r[0] for r in d["schema"] if r[5]} <= HIDDEN
    assert {r[0] for r in d["site"]} >= set(BEFORE["site"])
    assert {f"{r[0]}.{r[1]}" for r in d["code"]} >= set(BEFORE["code"])


def test_a_choice_that_became_a_list_of_its_own_still_shows_each_stored_value(app):
    """A row whose choices the dialog now builds (Atoms across a cell boundary): each value it offered before, stored,
    is drawn selected."""
    drv = app.drv
    d = dump(drv)
    now = {r[0]: r for r in d["schema"]}
    moved = [(k, c) for k, (_, _, _, c) in BEFORE["schema"].items() if c is not None and now[k][4] is None]
    try:
        for key, choices in moved:
            sec = now[key][1]
            for v in choices:
                drv.execute_script("window.__mace.settings.set(arguments[0], arguments[1])", key, v)
                open_settings(drv, sec)
                got = drv.execute_script("const s = document.querySelector(`#settings [data-row='${arguments[0]}'] select`); return s && s.value", key)
                assert got == v, (key, v, got)
    finally:
        for key, _ in moved:
            drv.execute_script("window.__mace.settings.reset(arguments[0])", key)
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


def test_every_row_is_drawn_with_the_value_the_settings_hold(app):
    drv = app.drv
    d = dump(drv)
    rows = [r for r in d["schema"]]
    open_settings(drv)
    drawn = set()
    for sec in d["sections"]:
        if sec in ("keyboard", "mlip", "folder"):
            continue
        section(drv, sec)
        keys = [[r[0], r[2]] for r in rows if r[1] == sec and not r[5]]
        if sec == "mace":       # the code rows draw once setup/codes answers; the site keys once site/settings does
            H.wait(drv, "return !!document.querySelector('#settings [data-row^=\"site:qe.\"]') && "
                        "![...document.querySelectorAll('#settings [data-row^=\"site:qe.\"] output')].some((o) => o.textContent === '…')", 60)
        if any(r[1] == sec for r in d["site"]):
            H.wait(drv, "return [...document.querySelectorAll('#settings [data-row^=\"site:\"] input')].length > 0 && "
                        "![...document.querySelectorAll('#settings [data-row^=\"site:\"] .set-help')].some((h) => h.textContent.startsWith('…'))", 60)
        got = drv.execute_script(READ, keys)
        assert got["bad"] == [], (sec, got["bad"])
        drawn |= set(got["drawn"])
    hidden = {r[0] for r in rows if r[5]}
    for key in BEFORE["schema"]:
        assert (key in drawn) == (key not in hidden), key
    for key in BEFORE["site"]:
        assert f"site:{key}" in drawn, key
    for key in BEFORE["code"]:
        assert f"site:{key}" in drawn, key
    # the hidden rows keep a stored value
    drv.execute_script("window.__mace.settings.set('bondColoring', 'uniform'); window.__mace.settings.set('heartbeatSeconds', 30)")
    try:
        assert drv.execute_script("return [window.__mace.settings.get('bondColoring'), window.__mace.settings.get('heartbeatSeconds')]") == ["uniform", 30]
    finally:
        drv.execute_script("window.__mace.settings.reset('bondColoring'); window.__mace.settings.reset('heartbeatSeconds');"
                           "document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    assert not H.errors(drv), H.errors(drv)
