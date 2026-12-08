"""FIX-W20 group E: the QE/LAMMPS Setup pane and the shared form renderer, in headless Firefox.

What the pane draws for the suite's diamond_opt.cif (3D) and hBN.cif (2D), each expected text read from the form,
the registry or the code's own tables (V2): the visibility gates on resolved values (U5: Vacuum hidden on a 3D cell
and shown on a 2D one, the smearing rows hidden while Smearing is off); QE's Spin-orbit coupling section drawn
grayed with its note (U1); the default lines of the Dimensionality, Method type and Ensemble rows (b30, U25); a
nonlocal-vdW functional graying every dispersion correction with its caption in the text (b15, b32); one number
style (b46); CRYSTAL's segment width and row hairlines (b47); the overwrite switch and the Add key row on the
form's grid (b31, c4b4b); the command wrapping between flags, a list's title, and the footer's idle status (c4c1,
c4c3); and Preview in a read-only folder (b42)."""
import os
import shutil

import pytest

import guiharness as H
import p4util as U
import submit_util as SU
from test_setup_code_switch import CMD, DIAMOND, HBN, app, changed, code_pane, open_setup  # noqa: F401 (app: fixture)

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

ROWS = """const out = {};
    for (const r of document.querySelectorAll('#inspector .sf-field[data-key]')) out[r.dataset.key] = {hidden: r.hidden,
      shown: r.offsetParent !== null, line: [...r.querySelectorAll(':scope > .sf-meta')].map((m) => m.textContent)};
    return out"""
LEFT = "const e = document.querySelector(arguments[0]); return e ? Math.round(e.getBoundingClientRect().left) : null"


def rows(drv):
    return drv.execute_script(ROWS)


def left(drv, css):
    return drv.execute_script(LEFT, css)


def _field(f, key):
    return next(x for x in f["fields"] if x["key"] == key)


def test_qe_diamond_opt_pane(app):
    from mace.codes.qe import schema as qe_schema
    drv = app[0]
    U.reset(drv, 1280, 800)
    f = code_pane(drv, "diamond_opt.cif", "qe", "OPT")
    r = rows(drv)
    # U5: the gates read the resolved values, as the CLI asks: no Vacuum on a 3D cell, no smearing rows while off
    assert f["values"].get("qe.periodicity") == 3, f["values"].get("qe.periodicity")
    assert r["qe.vacuum"]["hidden"], r["qe.vacuum"]
    assert f["values"].get("scf.smearing") is False, f["values"].get("scf.smearing")
    for k in ("qe.smearing", "qe.smearing_temperature"):
        assert r[k]["hidden"], (k, r[k])
    # U1: Spin-orbit coupling in its place (after Charged system), grayed with SECTION_NOTES' text, no rows
    secs = drv.execute_script("""return [...document.querySelectorAll('#inspector .sf-layout > .sf-sec')].map((s) =>
        [s.dataset.sec, s.getAttribute('aria-disabled'), (s.querySelector(':scope > .sf-note') || {}).textContent || null,
         s.querySelectorAll('.sf-field').length])""")
    ids = [s[0] for s in secs]
    assert "soc" in ids and ids.index("soc") == ids.index("charge") + 1, ids
    assert secs[ids.index("soc")] == ["soc", "true", qe_schema.SECTION_NOTES["soc"], 0], secs
    # b30: the Dimensionality and Method type default lines with their source
    dim = drv.execute_script("const p = document.querySelector('.su-code-dim .su-code-meta'); return p && p.textContent")
    assert dim == "3D (bulk) · detected from the structure", dim
    mt = drv.execute_script("const r = document.querySelector('#inspector .sf-axis[data-axis^=\"display:\"] > .sf-meta'); return r && r.textContent")
    assert mt and mt.startswith("Default ") and mt.endswith(" · MACE"), mt
    # b32 (ruling 2): an axis row's unavailable entry says "(not available)", its reason in the title and once in the
    # row's "Grayed:" line, so a narrow list cuts nothing (Method type's Hartree-Fock)
    off = drv.execute_script("""return [...document.querySelectorAll('#inspector .sf-axis[data-axis^="display:"] option')].filter((o) => o.disabled)
        .map((o) => [o.textContent, o.title])""")
    assert off and all(t.endswith(" (not available)") and title for t, title in off), off
    gl = drv.execute_script("""return [...document.querySelectorAll('#inspector .sf-axis[data-axis^="display:"] > .sf-grayed')].map((p) => p.textContent)""")
    assert gl == ["Grayed: " + r for r in dict.fromkeys(title for _, title in off)], (gl, off)
    # b46: no number input with spinners anywhere in the form
    assert drv.execute_script("return document.querySelectorAll('#inspector .su-form input[type=number]').length") == 0
    # c4c1: a list's title is its selected entry's text; the command wraps between flags, its text unchanged
    sel = drv.execute_script("""const s = document.querySelector('#inspector .sf-field[data-key="method.functional"] select');
        return [s.title, s.options[s.selectedIndex].text]""")
    assert sel[0] == sel[1], sel
    c = drv.execute_script(CMD)
    cmd = drv.execute_script("const e = document.getElementById('su-code-cmd'); return [e.textContent, [...e.querySelectorAll('.su-code-u')].map((u) => u.textContent)]")
    assert cmd[0] == c["command"] and "--calc-type OPT" in cmd[1], cmd
    assert drv.execute_script("const u = document.querySelector('#su-code-cmd .su-code-u'); return getComputedStyle(u).whiteSpace") == "nowrap"
    # c4c3: the footer's idle status
    assert drv.execute_script("return document.getElementById('su-code-status').textContent") == "Input matches these settings"
    # b31, c4b4b: the overwrite switch and the Add key input sit in the form's control column
    col = left(drv, "#su-code-dimensionality")
    assert abs(left(drv, ".su-code-ow .su-switch") - col) <= 2, (left(drv, ".su-code-ow .su-switch"), col)
    drv.execute_script("const t = document.querySelector('#inspector .sf-sec[data-sec=\"pw_keys\"] [data-su-tier=\"advanced\"]'); if (t) t.click()")
    H.wait(drv, "const i = document.querySelector('#inspector .sf-kadd input'); return !!i && i.offsetParent !== null", 30)
    assert abs(left(drv, "#inspector .sf-kadd input") - col) <= 2, (left(drv, "#inspector .sf-kadd input"), col)
    assert drv.execute_script("return document.querySelector('#inspector .sf-kadd [data-sf-add]').classList.contains('tb-btn-text')")
    drv.execute_script("const t = document.querySelector('#inspector .sf-sec[data-sec=\"pw_keys\"] [data-su-tier=\"basic\"]'); if (t) t.click()")
    # b47: CRYSTAL's row hairline between two shown rows
    assert drv.execute_script("""const r = [...document.querySelectorAll('#inspector .sf-sec[data-sec="method"] > .sf-field')].filter((x) => x.offsetParent !== null)[1];
        return getComputedStyle(r).borderTopStyle""") == "dashed"
    # U5 the other way: Smearing on shows its type
    f = changed(drv, "scf.smearing", True)
    r = rows(drv)
    assert not r["qe.smearing"]["hidden"] and not r["qe.smearing_temperature"]["hidden"], (r["qe.smearing"], r["qe.smearing_temperature"])
    changed(drv, "scf.smearing", False)
    U.no_errors(drv)


def test_qe_vdw_df_grays_every_dispersion_correction(app):
    """b15: a nonlocal-vdW functional picked in the form: each dispersion correction drawn grayed with its caption in
    the text and the full reason (qe.capabilities.NONLOCAL) as its title; None stays offered."""
    from mace.codes.qe import capabilities as caps
    drv = app[0]
    U.reset(drv, 1280, 800)
    f = code_pane(drv, "diamond_opt.cif", "qe", "OPT")
    fn = _field(f, "method.functional")
    at = [c["value"] for c in fn["choices"]].index("vdW-DF")
    f = changed(drv, "method.functional", str(at))
    assert f["selection"].get("axis:method") in (None, "vdW-DF") and _field(f, "method.functional")["default"]["value"] is not None
    opts = drv.execute_script("""const s = document.querySelector('#inspector .sf-field[data-key="method.dispersion"] select');
        return [...s.options].filter((o) => o.value !== '').map((o) => [o.textContent, o.disabled, o.title])""")
    want = caps.NONLOCAL.format(name="vdW-DF")
    off = [o for o in opts if o[1]]
    assert off and all(t.endswith(" (not available)") and title == want for t, _, title in off), opts
    assert any(not d and t.endswith("None") for t, d, _ in opts), opts
    # the reason is on the row, not only in the tooltip (the CLI prints it): one "Grayed:" line per distinct reason
    gl = drv.execute_script("""return [...document.querySelectorAll('#inspector .sf-field[data-key="method.dispersion"] > .sf-grayed')].map((p) => p.textContent)""")
    assert gl == ["Grayed: " + want], gl
    why =drv.execute_script("const p = document.querySelector('#inspector .sf-field[data-key=\"method.dispersion\"] .sf-why'); return p && p.textContent")
    print("dispersion row with vdW-DF:", opts, "why:", why)
    U.no_errors(drv)


def test_lammps_and_qe_on_hbn(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    code_pane(drv, "hBN.cif", "lammps", "MD")
    dim = drv.execute_script("const p = document.querySelector('.su-code-dim .su-code-meta'); return p && p.textContent")
    assert dim == "2D (slab) · detected from the structure", dim
    ens = drv.execute_script("const p = document.querySelector('.su-code-ens .su-code-meta'); return p && p.textContent")
    assert ens and ens.startswith("Default ") and ens.endswith(" · MACE"), ens
    assert drv.execute_script("return document.querySelectorAll('#inspector .su-form input[type=number]').length") == 0
    # U5: a 2D cell asks its vacuum (QE)
    code_pane(drv, "hBN.cif", "qe", "SP")
    assert not rows(drv)["qe.vacuum"]["hidden"]
    U.no_errors(drv)


def test_merged_questions_sit_where_the_cli_asks_them(app):
    """U7: each merged question drawn at its first Basic key's place in the layout's order, as ``_layout_steps``
    asks it on the CLI: QE's Functional before its Wavefunction cutoff, the other Basic rows around it in order."""
    drv = app[0]
    U.reset(drv, 1280, 800)
    f = code_pane(drv, "diamond_opt.cif", "qe", "OPT")
    L = f["layout"]
    have = {x["key"] for x in f["fields"]}
    merged_of = {k: q["id"] for q in L["merged"] for k in q["keys"]}
    drawn = drv.execute_script("""const out = {};
        for (const s of document.querySelectorAll('#inspector .sf-layout > section.sf-sec')) out[s.dataset.sec] =
          [...s.children].filter((x) => x.matches('.sf-merged, .sf-field[data-key]:not([data-sf-tier])'))
            .map((x) => x.dataset.merged ? 'merged:' + x.dataset.merged : x.dataset.key);
        return out""")
    checked = 0
    for sec in L["sections"]:
        if not any(q["section"] == sec["id"] for q in L["merged"]):
            continue
        want = []
        for k in L["order"]:
            if (L["key_section"].get(k) or "") != sec["id"] or L["advanced"].get(k) or (k not in have and k not in merged_of):
                continue
            row = "merged:" + merged_of[k] if k in merged_of else k
            if row not in want:
                want.append(row)
        assert drawn.get(sec["id"]) == want, (sec["id"], drawn.get(sec["id"]), want)
        checked += 1
    assert checked >= 3, drawn
    method = drawn["method"]
    assert method.index("method.functional") < method.index("merged:basis.cutoff"), method
    U.no_errors(drv)


def test_an_unset_toggle_is_drawn_at_what_the_code_uses(app):
    """U6 (group B's report): an unset toggle is never drawn No while its line says the code uses Yes. With the
    layout's ``unset_toggles`` the switch shows that value, as the CLI's [Y/n]; without it, a not-set state."""
    from mace.codes import labels
    drv = app[0]
    U.reset(drv, 1280, 800)
    f = code_pane(drv, "diamond_opt.cif", "qe", "OPT")
    uses = f["layout"].get("unset_toggles") or {}
    if hasattr(labels, "unset_toggle"):
        assert uses.get("qe.scf_must_converge") is True and uses.get("qe.x_gamma_extrapolation") is True, uses
    for sec in ("kpoints_scf", "method"):
        drv.execute_script(f"const t = document.querySelector('#inspector .sf-sec[data-sec=\"{sec}\"] [data-su-tier=\"advanced\"]'); if (t) t.click()")
    unset = [x for x in f["fields"] if x["type"] == "bool" and x["default"]["value"] is None and f["values"].get(x["key"]) is None]
    assert any(x["key"] == "qe.scf_must_converge" for x in unset), [x["key"] for x in unset]
    for x in unset:
        got = drv.execute_script("""const r = document.querySelector(`#inspector .sf-field[data-key="${arguments[0]}"]`);
            const i = r && r.querySelector('input[role=switch]'); return i && [i.checked, i.getAttribute('aria-checked'),
            r.querySelector('.sf-yn').textContent]""", x["key"])
        if got is None:
            continue
        if x["key"] in uses:
            want = uses[x["key"]]
            assert got == [want, str(want).lower(), "Yes" if want else "No"], (x["key"], got)
        else:
            assert got == [False, "mixed", "Not set"], (x["key"], got)
    for sec in ("kpoints_scf", "method"):                # the tiers back to Basic: the profile keeps them per section
        drv.execute_script(f"const t = document.querySelector('#inspector .sf-sec[data-sec=\"{sec}\"] [data-su-tier=\"basic\"]'); if (t) t.click()")
    U.no_errors(drv)


def test_the_segment_matches_crystal_s(app):
    """b47: the Basic / Advanced segment is as wide on another code's section as on CRYSTAL's."""
    drv = app[0]
    U.reset(drv, 1280, 800)
    open_setup(drv, "diamond_opt.cif")
    W = """return [...document.querySelectorAll(arguments[0])].filter((e) => e.offsetParent !== null).map((e) => Math.round(e.getBoundingClientRect().width))"""
    cry = drv.execute_script(W, "#inspector .sf-sec-h .su-tier")
    code_pane(drv, "diamond_opt.cif", "qe", "OPT")
    qe = drv.execute_script(W, "#inspector .sf-sec-h .su-tier")
    assert cry and qe and max(abs(a - cry[0]) for a in qe) <= 1, (cry, qe)


@pytest.fixture
def served(tmp_path):
    site = tmp_path / "site.toml"
    site.write_text("")
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    s = SU.Served(tmp_path, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    ro = s.root / "ro"
    ro.mkdir()
    shutil.copyfile(DIAMOND, ro / DIAMOND.name)
    os.chmod(ro, 0o555)
    try:
        yield s
    finally:
        os.chmod(ro, 0o755)
        s.stop()
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


def test_preview_in_a_read_only_folder(served):
    """b42: Preview stages in the system's temporary folder: a read-only folder previews, and Write still refuses."""
    if os.geteuid() == 0:
        pytest.skip("root writes into a read-only folder")
    body = {"selection": {"code": "qe", "calc_type": "SP"}, "values": {}, "path": "ro/diamond_opt.cif", "wait": 120}
    before = sorted(p.name for p in (served.root / "ro").iterdir())
    st, r = served.task_result(served.req("api/setup/code/write", {**body, "preview": True}), timeout=300)
    assert st == 200 and r["code"] == 0 and isinstance(r["preview"], str) and "&CONTROL" in r["preview"].upper(), r
    assert sorted(p.name for p in (served.root / "ro").iterdir()) == before
    st, _, w = served.req("api/setup/code/write", body)
    assert st in (400, 403), (st, w)
