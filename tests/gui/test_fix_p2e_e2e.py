"""CRYSTAL Setup and Settings in a real browser (MACE_GUI_BROWSER=firefox or chromium): a kept CVOLOPT's follow-up
has no Target pressure row and names the parent deck; Direct SCF's default line names CRYSTAL's default, and its No is
grayed with the manual's reason while spin-orbit coupling is on; Settings › Properties shows the DOS carrier
temperature with where it comes from, sets the site file's [properties] dos_temperature_k through `mace site set` and
shows the site's own refusal of a bad value."""
import shutil
import subprocess
import sys

import pytest

import guiharness as H
import p4util as U
import setup_dom as D
import setup_routes as R

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

from test_setup_e2e import open_setup, state, wait_ready  # noqa: E402

PARENT = H.REPO_ROOT / "tests" / "data" / "existing_calcs"
SOC_SCFDIR_ONLY = "a two-component (SOC) SCF takes SCFDIR only (CRYSTAL23 manual ch. 6, p. 166)"
DOS_ROW = '#settings [data-row="site:properties.dos_temperature_k"]'


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fixp2e")
    root = R.served_root(tmp)
    # the committed diamond OPT with CVOLOPT kept on its FULLOPTG (the deck beside its .out)
    (root / "cv").mkdir()
    shutil.copy(PARENT / "dia_opt.out", root / "cv" / "dia_opt.out")
    lines = (PARENT / "dia_opt.d12").read_text().splitlines()
    i = lines.index("FULLOPTG")
    (root / "cv" / "dia_opt.d12").write_text("\n".join(lines[:i + 1] + ["CVOLOPT"] + lines[i + 1:]) + "\n")
    site = tmp / "site.toml"
    site.write_text("")
    a = U.start_app(tmp, root=root, MACE_SITE_CONFIG=str(site))
    try:
        yield a + (site,)
    finally:
        U.stop_app(a)


@pytest.fixture
def fresh(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("""document.querySelectorAll('dialog[open]').forEach((d) => d.close());
        try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    if drv.execute_script("return window.__mace.ctx().setupOpen"):
        drv.execute_script("window.__mace.run('calc.setup')")
    return app


def _row(drv, fid):
    return drv.execute_script("""const r = document.querySelector(`#inspector .sf-field[data-key="${arguments[0]}"]`); if (!r) return null;
        const t = (s) => { const e = r.querySelector(s); return e ? e.textContent.replace(/\\s+/g, ' ').trim() : null; };
        const sel = r.querySelector('.sf-ctl select'), doc = window.__mace.setup.state().result.optionform;
        const f = doc.fields.find((x) => x.key === arguments[0]), opts = sel ? [...sel.options].filter((o) => o.value !== '') : [];
        return {badge: t(':scope > .sf-meta'), help: [...r.querySelectorAll(':scope > .sf-grayed, :scope > .sf-fnote')].map((e) => e.textContent).join(' · '),
                options: sel ? opts.map((o) => o.textContent) : null, off: sel ? opts.filter((o) => o.disabled).map((o) => o.textContent) : null,
                value: sel && sel.value !== '' ? f.choices[Number(sel.value)].value : null}""", fid)


def _advanced(drv, sec):
    drv.execute_script("""const b = document.querySelector(`#inspector [data-su-tier-sec="${arguments[0]}"] [data-su-tier="advanced"]`);
        if (b && b.getAttribute('aria-checked') !== 'true') b.click();""", sec)


def _pick_calc(drv, calc):
    drv.execute_script("document.querySelector(`#inspector [data-calc='${arguments[0]}']`).click()", calc)
    H.wait(drv, "const s = window.__mace.setup.state(); return s.calc === arguments[0] && s.result && !s.busy && !s.pendingRun",
           180, calc)


def test_a_kept_cvolopt_follow_up(fresh):
    drv = fresh[0]
    open_setup(drv, "cv/dia_opt.out", keys=False)
    _pick_calc(drv, "OPT")
    wait_ready(drv)
    _advanced(drv, "opt")
    assert "target_pressure" not in state(drv)["form"]
    assert drv.execute_script("""return !document.querySelector('#inspector .sf-field[data-key="target_pressure"]')""")
    for fid in ("opt_type", "functional", "tolerance"):
        assert _row(drv, fid)["badge"].endswith("· parent deck"), (fid, _row(drv, fid))
    U.no_errors(drv)


def test_direct_scf_default_and_its_no_with_soc(fresh):
    drv = fresh[0]
    open_setup(drv, "structures/diamond.cif", keys=False)
    _pick_calc(drv, "SP")
    wait_ready(drv)
    _advanced(drv, "kscf")
    H.wait(drv, """return !!document.querySelector('#inspector .sf-field[data-key="scf_direct"] > .sf-meta')""", 30)
    assert _row(drv, "scf_direct")["badge"] == "Default Yes · CRYSTAL default"
    drv.execute_script("const s = document.querySelector(arguments[0]); s.checked = true; s.dispatchEvent(new Event('change', {bubbles: true}));", D.control("soc"))
    H.wait(drv, "const s = window.__mace.setup.state(); return s.patches && s.patches.soc === true && s.result && !s.busy && !s.pendingRun", 180)
    wait_ready(drv)
    _advanced(drv, "kscf")
    H.wait(drv, """return !!document.querySelector('#inspector .sf-field[data-key="scf_direct"] .sf-ctl select')""", 30)
    r = _row(drv, "scf_direct")
    assert r["options"] == ["1 - Yes", "2 - No (not available)"] and r["off"] == ["2 - No (not available)"], r
    assert r["value"] == "Yes" and f"Grayed: {SOC_SCFDIR_ONLY}" in r["help"], r
    drv.execute_script("const s = document.querySelector(arguments[0]); s.checked = false; s.dispatchEvent(new Event('change', {bubbles: true}));", D.control("soc"))
    H.wait(drv, "const s = window.__mace.setup.state(); return !(s.patches && s.patches.soc) && s.result && !s.busy && !s.pendingRun", 180)
    U.no_errors(drv)


def _settings_properties(drv):
    drv.execute_script("window.__mace.run('file.settings')")
    H.wait(drv, "return !!document.querySelector('dialog#settings[open]')", 20)
    drv.execute_script("document.querySelector('#settings .set-nav-item[data-sec=\"files\"]').click()")   # its row is in Files and data
    H.wait(drv, f"""const r = document.querySelector('{DOS_ROW}'); return !!r && !!r.querySelector('input') &&
        /^Default: |·/.test(r.querySelector('.set-help').textContent)""", 60)


def _dos(drv):
    return drv.execute_script(f"""const r = document.querySelector('{DOS_ROW}'); if (!r) return null;
        const t = (s) => {{ const e = r.querySelector(s); return e ? e.textContent.replace(/\\s+/g, ' ').trim() : null; }};
        return {{label: t('label'), value: r.querySelector('input').value, unit: t('.unit'), help: t('.set-help'),
                 err: t('.set-err'), busy: r.querySelector('input').disabled}}""")


def _type(drv, value):
    el = drv.find_element("css selector", f"{DOS_ROW} input")
    el.clear()
    el.send_keys(value)
    from selenium.webdriver.common.keys import Keys
    el.send_keys(Keys.ENTER)


def _site_show(site):
    import os
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_SITE_CONFIG=str(site), NO_COLOR="1")
    out = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", "site", "show"],
                         cwd=str(site.parent), env=env, capture_output=True, text=True, timeout=300).stdout
    return [ln.strip() for ln in out.splitlines() if "dos_temperature_k" in ln]


def test_settings_dos_carrier_temperature(fresh):
    drv, site = fresh[0], fresh[-1]
    site.write_text("")
    _settings_properties(drv)
    d = _dos(drv)
    assert (d["label"], d["value"], d["unit"]) == ("DOS carrier temperature", "298.15", "K"), d
    assert d["help"].startswith("Default: 298.15 K."), d
    # set: `mace site set properties.dos_temperature_k 310`, as a shell would
    _type(drv, "310")
    H.wait(drv, f"""const r = document.querySelector('{DOS_ROW}'); return !!r && /^310 K · site\\.toml/.test(r.querySelector('.set-help').textContent.trim())""", 120)
    assert '[properties]\ndos_temperature_k = "310"' in site.read_text()
    assert _site_show(site) == [f'[properties]  dos_temperature_k = "310"  (site.toml: {site})']
    assert _dos(drv)["value"] == "310"
    # refused with the site's own words; nothing is written
    _type(drv, "0")
    H.wait(drv, f"""const e = document.querySelector('{DOS_ROW} .set-err'); return !!e && /must be a positive number of kelvin/.test(e.textContent)""", 120)
    assert "[properties] dos_temperature_k must be a positive number of kelvin, not '0'" in _dos(drv)["err"]
    assert 'dos_temperature_k = "310"' in site.read_text()
    # Reset: `mace site unset properties.dos_temperature_k`, back to 298.15 K
    drv.execute_script(f"document.querySelector('{DOS_ROW} .set-reset').click()")
    H.wait(drv, f"""const r = document.querySelector('{DOS_ROW}'); return !!r && /^Default: 298\\.15 K\\./.test(r.querySelector('.set-help').textContent.trim())""", 120)
    assert "dos_temperature_k" not in site.read_text()
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    U.no_errors(drv)
