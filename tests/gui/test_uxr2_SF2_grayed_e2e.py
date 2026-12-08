"""A field the code does not run here (``"grayed": "<reason>"`` in the form document) is drawn grayed by the Setup
renderer (schema_form.js), in Firefox and Chromium (UXR2-SF2, A.1 (g); MAG-d's LAMMPS Magnetic order row).

``mace/codes/schema.py`` ``to_form_json`` writes ``grayed`` for a spec with a ``grayed_reason`` (LAMMPS's
``magnetic.order``: its potentials carry no spin), and CRYSTAL's Setup document writes it for a row CRYSTAL does not
run (``setup.py`` ``_row_field``: Target pressure outside 3D). Such a row's control is disabled, its reason is the
title of the control's box (a list keeps its entry's text as its own title, as every list: test_uxr2_d_pane_e2e.py)
and the help line under it that the control's ``aria-describedby`` names, it has no default line
("Not set: ..." would describe a value nobody can set) and no Reset, and nothing is posted for it, also when the
values handed to the form hold one. The LAMMPS form is the server's own answer (``api/setup/form``) for the suite's
MgO; nothing of 1.1.6 changes (a GUI drawing, no listed change)."""
import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

BROWSERS = ("firefox", "chromium")
SF = "const SF = await import(document.querySelector('script[src*=\"/js/shell.js\"]').src.replace('shell.js', 'setup/schema_form.js'));"

# draw arguments[0] (a form document) with the values arguments[1], change the first other enabled control, and read
# the grayed rows and what the form posted
DRAW = """const done = arguments[arguments.length - 1]; (async () => {""" + SF + """
  const spec = arguments[0], values = arguments[1], host = document.createElement('div');
  document.body.appendChild(host);
  const posted = [];
  const form = SF.render(host, spec, values, (v) => posted.push(v), {tiers: true, numbers: true, unitsAfter: true, defaultLine: 'all'});
  const rows = spec.fields.filter((f) => typeof f.grayed === 'string').map((f) => {
    const r = host.querySelector(`.sf-field[data-key="${CSS.escape(f.key)}"]`);
    const c = r && r.querySelector('.sf-ctl [data-part]');
    const ids = c ? (c.getAttribute('aria-describedby') || '').split(/\\s+/).filter(Boolean) : [];
    const help = ids.map((i) => host.querySelector('#' + CSS.escape(i))).filter((x) => x && x.classList.contains('sf-grayed'));
    return {key: f.key, reason: f.grayed, drawn: !!r, disabled: !!(c && c.disabled), title: c ? c.closest('.sf-ctl').getAttribute('title') : null,
      help: help.map((x) => x.textContent), meta: r ? [...r.querySelectorAll(':scope > .sf-meta')].map((x) => x.textContent) : [],
      reset: !!(r && r.querySelector('.sf-reset'))};
  });
  const other = [...host.querySelectorAll('.sf-field:not(.sf-off) .sf-ctl input[data-part][type=text]:not([disabled])')][0];
  if (other) { other.value = '7'; other.dispatchEvent(new Event('change', {bubbles: true})); }
  const out = {rows, posted, changed: !!other};
  form.destroy(); host.remove();
  return out; })().then(done, (e) => done({error: e.message}));"""


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"sf2_grayed_{request.param}")
    root = H.examples_copy(tmp)
    proc, base, _ = H.start_server(root, tmp / "xdg")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(60)
        H.load(drv, base)
        yield drv, base
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def lammps_form(base):
    """The LAMMPS Setup form for the suite's MgO, as the pane asks it (a calculation and an ensemble taken first)."""
    sel = {"code": "lammps", "calc_type": None, "method": None, "ensemble": None, "dimensionality": None}
    body = {"selection": sel, "values": {}, "host": "setup", "path": "structures/MgO.cif"}
    for _ in range(3):
        st, _, r = U.post(base, "api/setup/form", body)
        assert st == 200, (st, r)
        axes, again = (r.get("subject") or {}).get("axes") or {}, False
        for key in ("calc_type", "ensemble"):
            first = next((x["value"] for x in axes.get(key) or [] if x.get("offered")), None)
            if sel[key] is None and first is not None:
                sel[key], again = first, True
        if not again:
            return r
    return r


def check(got):
    assert "error" not in got, got
    assert got["rows"], "the form has no grayed field"
    for r in got["rows"]:
        assert r["drawn"] and r["disabled"], r
        assert r["title"] == r["reason"] and r["help"] == [r["reason"]], r
        assert r["meta"] == [] and not r["reset"], r
    for v in got["posted"]:
        assert not set(v) & {r["key"] for r in got["rows"]}, v


def test_lammps_magnetic_order_is_drawn_grayed_and_never_posted(app):
    drv, base = app
    form = lammps_form(base)
    gray = [f for f in form["fields"] if isinstance(f.get("grayed"), str)]
    assert [f["key"] for f in gray] == ["magnetic.order"], [f["key"] for f in gray]
    # a value carried from another code (a Code switch keeps the values typed so far) is not posted either
    got = drv.execute_async_script(DRAW, form, {"magnetic.order": "afm"})
    check(got)
    assert got["changed"] and got["posted"], got
    U.no_errors(drv)


def test_a_grayed_text_and_switch_are_disabled_with_their_reason(app):
    drv = app[0]
    reason = "CRYSTAL23 runs EXTPRESS only for 3D structures"
    fields = [
        {"key": "pressure", "type": "str", "label": "Target pressure", "section": "opt", "units": "GPa", "grayed": reason,
         "default": {"value": None, "display": None, "line": "Not set: no pressure", "initial": "Not set: no pressure"}},
        {"key": "flag", "type": "bool", "label": "A switch", "section": "opt", "grayed": "Not for this calculation.",
         "default": {"value": False, "display": "No", "line": "Default No · MACE", "initial": "No"}},
        {"key": "maxcycle", "type": "str", "label": "Max cycles", "section": "opt",
         "default": {"value": "800", "display": "800", "line": "Default 800 · MACE", "initial": "800"}},
    ]
    spec = {"schema": "mace.optionform/1", "host": "setup", "subject": {"code": "crystal", "calc_type": "OPT"},
            "selection": {}, "sections": [{"id": "opt", "label": "Optimization"}], "fields": fields, "refusals": [],
            "substitutions": [], "values": {f["key"]: f["default"]["value"] for f in fields}}
    got = drv.execute_async_script(DRAW, spec, {"pressure": "5"})
    check(got)
    assert [r["key"] for r in got["rows"]] == ["pressure", "flag"], got
    assert got["changed"] and got["posted"] == [{"maxcycle": "7"}], got
    U.no_errors(drv)
