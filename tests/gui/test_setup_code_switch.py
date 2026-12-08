"""Calculation Setup for another code in headless Firefox (PQ-I; QE.md Q18 and :761, QE_PARITY.md §3.3-§3.5,
LAMMPS.md "GUI Setup"): the CRYSTAL pane is the base's; with QE picked the pane is the code's prompt layout
(each section's basic fields, then its Expert fold, closed), every field with its default and where it comes
from, one "what to optimize" control with the layout's labels, the "pw.x keys" table (an O key added and
written, an L, P or G key refused inline with the code's own text), the net charge as --net-charge, and the
launch row (Write Input, Run on This Node…, Submit…, Copy) with a refused form's reason inline. No TUI gate is
drawn; every new control has a label and a focus ring.

Every expected text is read at test time (V2): the labels and sections from ``prompt_layout`` and the form,
the refusals from ``mace.codes.qe.schema.key_refusal`` and ``mace.codes.schema._key_table_refusal``, the key
names from ``mace/codes/qe/keys.py``, the gate texts from ``mace.codes.schema``/``mace.codes.cli``, a refused
command's reason from the server's own ``setup/code/command`` answer. The CRYSTAL pane is compared with the
base capture when MACE_TEST_SETUP_PANE names one (``test_setup_renderer._compare_with_capture``).

The structures are the suite's diamond_opt.cif (3D; 8 C atoms at a = 3.544811 Å) and hBN.cif (2D)."""
import json
import os
import shutil

import pytest

import guiharness as H
import p4util as U
from test_code_setup_api import _sel
from test_setup_renderer import READY, _compare_with_capture, pane, pick, settle

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
from selenium.webdriver.common.keys import Keys  # noqa: E402

SUITE = H.REPO_ROOT / "examples" / "suite"
DIAMOND = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
HBN = SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"
STATE = "return window.__mace.setup.state()"
CODE = "const s = window.__mace.setup.state(); return s && s.code"
# the code's last command answer for the form on screen, and the form itself (null while one is asked)
CMD = """const s = window.__mace.setup.state(), c = s && s.code; if (!c || !c.form || !c.cmd || c.cmd.form !== c.form) return null;
    return {command: c.cmd.command || null, argv: c.cmd.argv || null, error: c.cmd.error || null}"""
# the form on screen once it answers the pane's own picks (its selection's calculation and method are the pane's)
FORM = """const s = window.__mace.setup.state(), c = s && s.code; return c && c.form && !document.querySelector('#inspector .su-form .su-note')
    && document.querySelector('#inspector .sf-layout') && c.form.selection['axis:calc_type'] === c.calc_type
    && (c.form.selection['axis:method'] ?? null) === (c.method ?? null) ? c.form : null"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("code_switch")
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    a = U.start_app(tmp, width=1400, height=1000, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    for src in (DIAMOND, HBN):
        shutil.copyfile(src, a[2] / src.name)
    # the copies reach the page by the folder's change (files-changed): a test that opens one before it is listed
    # opens nothing (the first test of a worker under -n 3 timed out in open_setup)
    try:
        for src in (DIAMOND, HBN):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, src.name)
        yield a
    finally:
        U.stop_app(a)
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


def open_setup(drv, path):
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    U.open_doc(drv, path)
    drv.execute_script("if (!document.querySelector('#inspector .setup')) window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 30)
    H.wait(drv, READY, 120)
    settle(drv)


def form(drv, timeout=120):
    """The form on screen once it answers the pane's picks, and once its command answer is in too."""
    H.wait(drv, FORM, timeout)
    H.wait(drv, CMD, timeout)
    return H.wait(drv, FORM, timeout)


def code_pane(drv, path, code="qe", calc_type=None):
    open_setup(drv, path)
    pick(drv, "#su-code-name", code)
    f = form(drv)
    if calc_type and f["subject"]["calc_type"] != calc_type:
        calc(drv, calc_type)
        f = form(drv)
    assert f["subject"]["calc_type"] == (calc_type or f["subject"]["calc_type"]), f["subject"]
    return f


def calc(drv, calc_type):
    """Pick ``calc_type`` in 2 Settings' calculation grid (UX-4b §1.1) and wait for the next form."""
    drv.execute_script("window.__suOld = window.__mace.setup.state().code.form")
    assert drv.execute_script("const b = document.querySelector(`#inspector [data-cs-calc=\"${arguments[0]}\"]`);"
                              " if (b) b.click(); return !!b", calc_type), calc_type
    H.wait(drv, "const s = window.__mace.setup.state(); return s.code.form !== window.__suOld", 60)


def changed(drv, key, value):
    """Type ``value`` into the form's control for ``key`` and wait for the next form and command."""
    drv.execute_script("window.__suOld = window.__mace.setup.state().code.form")
    drv.execute_script("""const i = document.querySelector(`#inspector .sf-field[data-key="${arguments[0]}"] [data-part]`);
        if (i.type === 'checkbox') i.checked = !!arguments[1]; else i.value = arguments[1];
        i.dispatchEvent(new Event('input', {bubbles: true})); i.dispatchEvent(new Event('change', {bubbles: true}));""", key, value)
    H.wait(drv, "const s = window.__mace.setup.state(); return s.code.form !== window.__suOld", 60)
    return form(drv)


def _expected_sections(f):
    """Per layout section with something to draw: (id, basic keys, advanced keys, merged ids), as the layout says."""
    L = f["layout"]
    have = {x["key"] for x in f["fields"]}
    merged = {k for q in L["merged"] for k in q["keys"]}
    order = [k for k in L["order"] if k in have]
    out = []
    for sec in L["sections"]:
        keys = [k for k in order if (L["key_section"].get(k) or "") == sec["id"] and k not in merged]
        qs = [q["id"] for q in L["merged"] if (q["section"] or "") == sec["id"]]
        if keys or qs:
            out.append((sec, [k for k in keys if not L["advanced"].get(k)], [k for k in keys if L["advanced"].get(k)], qs))
    return out


DOM = """const out = [];
    for (const s of document.querySelectorAll('#inspector .sf-layout > section.sf-sec')) {
      const rows = [...s.children].filter((x) => x.matches('.sf-field[data-key]'));
      out.push({id: s.dataset.sec, heading: (s.querySelector(':scope > .sf-sec-h > h4') || {}).textContent || '',
        tier: s.dataset.suTier || null, rows: rows.map((x) => x.dataset.key),
        basic: rows.filter((x) => !x.dataset.sfTier).map((x) => x.dataset.key),
        advanced: rows.filter((x) => x.dataset.sfTier === 'advanced').map((x) => x.dataset.key),
        shown: rows.filter((x) => x.offsetParent !== null).map((x) => x.dataset.key),
        when: rows.filter((x) => x.hidden).map((x) => x.dataset.key),
        merged: [...s.children].filter((x) => x.matches('.sf-merged')).map((x) => x.dataset.merged),
        table: !!s.querySelector(':scope > .sf-ktable')});
    }
    const metas = [...document.querySelectorAll('#inspector .sf-layout .sf-field[data-key]')].map((x) => {
      const m = x.querySelector(':scope > .sf-meta'); return [x.dataset.key, m ? m.textContent : null]; });
    return {sections: out, metas: metas}"""


# ------------------------------------------------------------------ (1) the CRYSTAL pane byte-identical
@pytest.mark.guismoke
def test_crystal_pane_is_the_base_s(app):
    drv = app[0]
    U.reset(drv)
    open_setup(drv, "structures/MgO.cif")
    first = pane(drv, True)            # the Code row left out: the rest is CRYSTAL's pane
    # CRYSTAL's rows are drawn by the form renderer since UXR2-SF2 (its own host, su-cry-form); its own footer
    assert 'class="su-form su-cry-form' in first and "su-code-launch" not in first
    _compare_with_capture(first)
    pick(drv, "#su-code-name", "qe")
    form(drv)
    pick(drv, "#su-code-name", "crystal")
    H.wait(drv, "return !!document.querySelector('#inspector .su-step[aria-label=Structure]')", 30)
    H.wait(drv, READY, 120)
    settle(drv)
    assert pane(drv, True) == first
    U.no_errors(drv)


SWITCH = """const b = document.querySelector(`#inspector .sf-layout > section.sf-sec[data-sec="${arguments[0]}"] > .sf-sec-h .su-tier [data-su-tier="${arguments[1]}"]`);
    if (b) b.click(); return !!b"""


# ------------------------------------------------------------------ (2) the sections, their Basic / Advanced switch and default lines
@pytest.mark.guismoke
def test_qe_pane_draws_the_layout_s_sections(app):
    drv = app[0]
    U.reset(drv)
    f = code_pane(drv, "diamond_opt.cif", calc_type="OPT")
    want = _expected_sections(f)
    got = drv.execute_script(DOM)
    assert [s["id"] for s in got["sections"]] == [sec["id"] for sec, *_ in want]
    for (sec, basic, adv, qs), dom in zip(want, got["sections"]):
        assert dom["heading"] == sec["label"]
        assert dom["merged"] == qs
        if dom["table"]:                                    # the "pw.x keys" table: no basic field
            assert not basic and not dom["basic"]
        else:
            assert dom["basic"] == basic and dom["advanced"] == adv, sec["id"]
            assert dom["rows"] == basic + adv, sec["id"]                  # every Basic row before the Advanced ones
            assert dom["tier"] == ("basic" if adv else None), sec["id"]   # Basic until switched (UX-4a §1.5)
            assert dom["shown"] == [k for k in basic if k not in dom["when"]], sec["id"]   # Advanced rows hidden in Basic
    assert got["metas"] and all(m and (m.startswith("Default ") or m.startswith("Not set: ")) for _, m in got["metas"]), \
        [k for k, m in got["metas"] if not (m and (m.startswith("Default ") or m.startswith("Not set: ")))]
    # a section switched to Advanced stays so when a change brings the next form
    sec, basic, adv = next((sec, basic, adv) for sec, basic, adv, _ in want if basic and adv)
    assert drv.execute_script(SWITCH, sec["id"], "advanced")
    key = next(k for k in basic if next(x for x in f["fields"] if x["key"] == k)["type"] in ("int", "float"))
    changed(drv, key, "7")
    dom = next(s for s in drv.execute_script(DOM)["sections"] if s["id"] == sec["id"])
    assert dom["tier"] == "advanced" and dom["shown"] == [k for k in basic + adv if k not in dom["when"]], dom
    assert drv.execute_script(SWITCH, sec["id"], "basic")
    U.no_errors(drv)


# ------------------------------------------------------------------ (3) the merged "what to optimize" control
@pytest.mark.parametrize("code, path, dim", [("qe", "diamond_opt.cif", 3), ("qe", "hBN.cif", 2),
                                             ("lammps", "diamond_opt.cif", 3)])
def test_the_merged_control_shows_the_layout_s_labels(app, code, path, dim):
    from mace import codes
    drv = app[0]
    U.reset(drv)
    f = code_pane(drv, path, code=code, calc_type="OPT")
    sel = _sel(f)
    assert sel.dimensionality == dim == f["subject"]["detected_dimensionality"]
    lay = codes.get(code).prompt_layout(sel)
    assert lay.merged
    from mace.codes import schema
    for q in lay.merged:
        # each choice numbered from the question's start, as the CLI numbers it (a tier list from 0, UX-2 G1)
        # the options for the form's resolved values (QE's default HSE06 grays the cell choices of What to optimize)
        opts = schema.merged_options(q, dim, f["values"]) if hasattr(schema, "merged_options") else None
        # a choice not offered reads "<label> (not available)", its reason in the title and the row's Grayed: line
        labels = ([o.label if getattr(o, "offered", True) else
                   f"{o.label} (not available)" for o in opts]
                  if opts is not None else [label for label, _ in q.choices(dim)])
        start = getattr(q, "start", 1)
        sid = "sf-m-" + "".join(c if c.isalnum() or c in "_-" else "_" for c in q.id)
        shown = drv.execute_script("""const s = document.getElementById(arguments[0]); const r = s.closest('.sf-merged');
            return {label: r.querySelector('label').textContent, options: [...s.options].map((o) => o.textContent)};""", sid)
        assert shown == {"label": q.text, "options": [f"{i} - {label}" for i, label in enumerate(labels, start)]}   # README rule 10
        # a pick writes the member keys' values (the layout's own); the next command carries them
        pick_label, values = (opts[0].label, opts[0].values) if opts is not None else q.choices(dim)[0]
        drv.execute_script("window.__suOld = window.__mace.setup.state().code.form")
        pick(drv, "#" + sid, "0")
        H.wait(drv, "const s = window.__mace.setup.state(); return s.code.form !== window.__suOld", 60)
        f2 = form(drv)
        mine = drv.execute_script("return window.__mace.setup.state().code.values")
        assert {k: mine[k] for k in q.keys if k in mine} == {k: v for k, v in dict(values).items()}
        m2 = next(x for x in f2["layout"]["merged"] if x["id"] == q.id)
        assert m2["default"] == pick_label
    U.no_errors(drv)


# ------------------------------------------------------------------ (4) the "pw.x keys" table
def _key_names():
    """(an O key SP takes, an L key, a P key, a G key no form field holds): from mace/codes/qe/keys.py and the
    QE key table, never typed."""
    from mace.codes.qe import keys
    from mace.codes.qe import schema as qs
    o = next(r[0] for r in keys.ROWS if r[7] == "O" and r[2] == "LOGICAL" and "SP" in r[6])
    lk = next(r[0] for r in keys.ROWS if r[7] == "L" and r[8] == "OBSOLETE")
    p = next(r.key for r in qs.KEY_TABLE if r.tag == "P" and r.value is None)
    return o, lk, p, qs


def test_the_pw_keys_table_takes_an_o_row_and_refuses_l_p_and_g(app):
    from mace import codes
    from mace.codes import schema
    drv = app[0]
    U.reset(drv)
    f = code_pane(drv, "diamond_opt.cif", calc_type="SP")
    o, lk, p, qs = _key_names()
    fields = {x["key"]: x for x in f["fields"]}
    g = next(r.key for r in qs.KEY_TABLE if r.tag == "G" and r.spec and r.value is None and "qe." + r.key not in fields)
    specs = {s.key: s for s in schema.specs_for(_sel(f))}
    flag = fields["qe." + o]["cli_flag"]
    assert flag and "qe." + o in f["layout"]["key_groups"]
    tsec = drv.execute_script("return document.querySelector('#inspector .sf-ktable').closest('.sf-sec').dataset.sec")
    drv.execute_script(SWITCH, tsec, "advanced")

    def add(name):
        drv.execute_script("window.__suOld = window.__mace.setup.state().code.form")
        drv.execute_script("""const t = document.querySelector('#inspector .sf-ktable'), i = t.querySelector('.sf-addkey');
            i.value = arguments[0]; i.dispatchEvent(new Event('input', {bubbles: true}));
            t.querySelector('[data-sf-add]').click();""", name)

    # an O row: a row of the table, its value set there is in the command
    add(o)
    H.wait(drv, f"return !!document.querySelector('#inspector .sf-ktable .sf-field[data-key=\"qe.{o}\"]')", 10)
    assert flag not in (form(drv) and drv.execute_script(CMD)["argv"])
    f = changed(drv, "qe." + o, True)
    assert flag in drv.execute_script(CMD)["argv"]
    assert drv.execute_script("return !!document.querySelector('#inspector .sf-ktable .sf-field[data-key=\"qe.%s\"]')" % o)
    # an L, a P and a G name: refused inline with the code's own text, never a row
    for name, text in ((lk, qs.key_refusal(lk)), (p, qs.key_refusal(p)),
                       (g, schema._key_table_refusal(codes.get("qe"), "qe", "qe." + g, None, specs))):
        assert text, name
        add(name)
        H.wait(drv, "const s = window.__mace.setup.state(); return s.code.form !== window.__suOld", 60)
        form(drv)
        why = H.wait(drv, f"const r = document.querySelector('#inspector .sf-krefused[data-refused=\"qe.{name}\"]');"
                          " return r && r.textContent", 30)
        assert why.startswith(f"{name}: {text}"), (name, why)
        assert not drv.execute_script(f"return !!document.querySelector('#inspector .sf-field[data-key=\"qe.{name}\"]')")
        assert drv.execute_script(CMD)["error"]                    # a refused key: no command
        drv.execute_script("window.__suOld = window.__mace.setup.state().code.form")
        drv.execute_script(f"document.querySelector('#inspector [data-sf-remove=\"qe.{name}\"]').click()")
        H.wait(drv, "const s = window.__mace.setup.state(); return s.code.form !== window.__suOld", 60)
        assert not form(drv)["refusals"]
    # a G name a field of the form holds (its own option): that field, focused, in place of a row
    owned = next(r.key for r in qs.KEY_TABLE if r.tag == "G" and r.spec and r.value is None and "qe." + r.key in fields
                 and fields["qe." + r.key]["section"] != "expert")
    add(owned)
    H.wait(drv, f"const a = document.activeElement; return !!a && !!a.closest('.sf-field[data-key=\"qe.{owned}\"]')", 10)
    assert not drv.execute_script(f"return !!document.querySelector('#inspector .sf-ktable .sf-field[data-key=\"qe.{owned}\"]')")
    drv.execute_script(SWITCH, tsec, "basic")
    U.no_errors(drv)


# ------------------------------------------------------------------ (5)/(6) net charge, the launch row
def _sidecar(root, written):
    side = [w for w in written if w.endswith(".mace.json")]
    assert len(side) == 1, written
    return json.loads((root / side[0]).read_text())


def test_net_charge_and_the_launch_row(app):
    drv, base, root = app[0], app[1], app[2]
    U.reset(drv)
    f = code_pane(drv, "diamond_opt.cif", calc_type="SP")
    charge_flag = next(x for x in f["fields"] if x["key"] == "qe.tot_charge")["cli_flag"]
    assert charge_flag == "--net-charge"
    # a charged cell is written with the input cell (FIX-W18d: qe/write.py refuses a charged cell otherwise); the
    # select's options are indexes into the field's choices (schema_form.js)
    cell = next(x for x in f["fields"] if x["key"] == "qe.cell")
    changed(drv, "qe.cell", str([ch["value"] for ch in cell["choices"]].index("input")))
    changed(drv, "qe.tot_charge", "1")
    c = drv.execute_script(CMD)
    argv = c["argv"]
    assert argv[argv.index(charge_flag) + 1] == "1", argv
    assert drv.execute_script("return document.getElementById('su-code-cmd').textContent") == c["command"]
    # Copy copies the command shown
    drv.execute_script("window.__maceLastCopy = null; document.querySelector('#inspector [data-cs=copy]').click()")
    assert H.wait(drv, "return window.__maceLastCopy", 10) == c["command"]
    # before a write, Run on This Node… and Submit… are offered: each writes the input first, then opens its dialog
    # (LIV D3, as CRYSTAL's do)
    assert drv.execute_script("return ['runHere', 'submit'].map((a) => document.querySelector(`#inspector [data-cs=${a}]`).disabled)") == [False, False]
    drv.execute_script("document.querySelector('#inspector [data-cs=overwrite]').click()")
    drv.execute_script("document.querySelector('#inspector [data-cs=write]').click()")
    # any answer but the running line ends the wait: a refusal fails at once
    status = H.wait(drv, "const s = document.getElementById('su-code-status'); return s && !s.textContent.startsWith('Running ') && s.textContent", 300)
    assert status.startswith("Wrote "), status
    written = status[len("Wrote "):].split(" (kept ")[0].split(", ")
    assert all((root / w).is_file() for w in written), written
    side = _sidecar(root, written)
    assert side["run"]["options"]["qe.tot_charge"]["value"] == 1 and side["run"]["charge"] == 1
    inp = next(w for w in written if w.endswith(".pwi"))
    st, _, caps = U.req(base, "api/submit/capabilities")
    assert st == 200
    # the dialog's own titles (submit_dialog.js); without sbatch on this machine Submit… opens it on this node
    for act, title in (("runHere", "Run on This Node"), ("submit", "Submit to SLURM" if caps.get("sbatch") else "Run on This Node")):
        assert not drv.execute_script(f"return document.querySelector('#inspector [data-cs={act}]').disabled")
        drv.execute_script(f"document.querySelector('#inspector [data-cs={act}]').click()")
        got = H.wait(drv, "const d = document.querySelector('#submit-dialog[open]'); return d && d.querySelector('#submit-title').textContent", 30)
        assert got == title, (act, got)
        H.wait(drv, "const d = document.querySelector('#submit-dialog[open]'); return d && d.textContent.includes(arguments[0])",
               60, inp.rsplit("/", 1)[-1])
        drv.execute_script("document.querySelector('#submit-dialog [data-act=cancel]').click()")
        H.wait(drv, "return !document.querySelector('#submit-dialog[open]')", 30)
    U.no_errors(drv)


def test_a_refused_form_disables_the_launch_with_its_reason(app):
    drv, base = app[0], app[1]
    U.reset(drv)
    f = code_pane(drv, "hBN.cif", calc_type="SP")
    assert f["subject"]["detected_dimensionality"] == 2
    f = changed(drv, "qe.tot_charge", "1")           # a charged 2D cell (PQ-CHG's per-dimension refusal)
    c = drv.execute_script(CMD)
    st, _, server = U.req(base, "api/setup/code/command", {"selection": f["selection"],
                                                            "values": drv.execute_script("return window.__mace.setup.state().code.values"),
                                                            "path": "hBN.cif"})
    assert st == 400 and c["error"] == server["error"] and server["error"], (st, server, c)
    assert server["error"] in [r["reason"] for r in f["refusals"]]
    why = drv.execute_script("return document.getElementById('su-code-why').textContent")
    assert why == server["error"]
    off = drv.execute_script("""return ['write', 'runHere', 'submit'].map((a) => { const b = document.querySelector(`#inspector [data-cs=${a}]`);
        return [b.disabled, b.title]; })""")
    assert off[0] == [True, server["error"]] and all(b[0] for b in off), off
    U.no_errors(drv)


LAUNCH = """return ['write', 'runHere', 'submit'].map((a) => { const b = document.querySelector(`#inspector [data-cs=${a}]`);
    return [b.disabled, b.title]; })"""
# CRYSTAL's sentences for the two buttons (setup/code_switch.js, LIV D3): both write the input first
RUN_TIP = ("Write this input, then open Run on This Node on it (mace run, previewed first): you confirm there before "
           "anything runs")
SUB_TIP = "Write this input, then open Submit on it: you confirm there before anything is submitted"
INPUT_ARGV = "const s = window.__mace.setup.state(); return s && s.code && s.code.inputArgv"
# the written input's argv is the command's (code_switch.js sameArgv): Run and Submit use it as it is
SAME_ARGV = ("const s = window.__mace.setup.state(), c = s && s.code, m = c && c.cmd; return !!(c && m && !m.error && "
             "Array.isArray(c.inputArgv) && Array.isArray(m.argv) && c.inputArgv.length === m.argv.length && "
             "c.inputArgv.every((x, i) => x === m.argv[i]))")
# the preview's input, opened as a text document beside Setup (LIV D4: as CRYSTAL's preview)
PREVIEW = ("const d = window.__mace.doc(), b = document.getElementById('text-body'); "
           "return d && d.kind === 'text' && b && b.offsetParent !== null && b.textContent")


def test_run_and_submit_launch_only_the_input_the_pane_describes(app):
    """REV-W19 findings 1 and 3: the pane's first method is the one mace convert writes without a method flag
    (setup/form's subject.default_method), so the command carries no method flag; after a write, a changed value
    or calculation type leaves the input on disk another command's (its recorded argv differs from the command's),
    so Run on This Node… and Submit… write it again before their dialog (LIV D3); back at the written value the
    input on disk is the command's again (the two argvs are equal)."""
    drv, root = app[0], app[2]
    U.reset(drv)
    f = code_pane(drv, "diamond_opt.cif", calc_type="SP")
    c = drv.execute_script(CODE)
    # UX-4b §1.1: no method axis is sent that you did not set; the Functional row resolves the CLI's default
    assert f["subject"]["default_method"] and c["method"] is None, (c["method"], f["subject"])
    fn = next(x for x in f["fields"] if x["key"] == "method.functional")
    assert f["values"]["method.functional"] == f["subject"]["default_method"], f["values"]
    flag = fn["cli_flag"]
    assert flag and flag not in drv.execute_script(CMD)["argv"]
    drv.execute_script("document.querySelector('#inspector [data-cs=overwrite]').click()")
    drv.execute_script("document.querySelector('#inspector [data-cs=write]').click()")
    status = H.wait(drv, "const s = document.getElementById('su-code-status'); return s && !s.textContent.startsWith('Running ') && s.textContent", 300)
    assert status.startswith("Wrote "), status
    H.wait(drv, "return !document.querySelector('#inspector [data-cs=runHere]').disabled", 30)
    assert [b[0] for b in drv.execute_script(LAUNCH)] == [False, False, False]
    # a changed value: the command differs from the written input's
    v = f["values"]["scf.max_cycles"]
    changed(drv, "scf.max_cycles", str(v + 10))
    c = drv.execute_script(CMD)
    assert not c["error"] and str(v + 10) in c["argv"], c
    off = drv.execute_script(LAUNCH)
    assert off[0][0] is False and off[1] == [False, RUN_TIP] and off[2] == [False, SUB_TIP], off
    # the input on disk is no longer this command's: the two buttons write it again before their dialog
    assert drv.execute_script(INPUT_ARGV) != c["argv"]
    # back to the written value: the input on disk is the command's again
    changed(drv, "scf.max_cycles", str(v))
    H.wait(drv, SAME_ARGV, 30)
    # another calculation type: off again
    calc(drv, "OPT")
    form(drv)
    assert not drv.execute_script(CMD)["error"]
    off = drv.execute_script(LAUNCH)
    assert off[1] == [False, RUN_TIP] and off[2] == [False, SUB_TIP], off
    assert drv.execute_script(INPUT_ARGV) != drv.execute_script(CMD)["argv"]
    U.no_errors(drv)


def _switch(drv, code):
    """Pick ``code`` in the Code row; the settled form of the new code."""
    drv.execute_script("window.__suOld = window.__mace.setup.state().code.form")
    pick(drv, "#su-code-name", code)
    H.wait(drv, "const s = window.__mace.setup.state(); return !!s.code && s.code.name === arguments[0] && !!s.code.form"
                " && s.code.form !== window.__suOld", 60, code)
    return form(drv)


def test_a_code_switch_takes_the_new_code_s_default_method(app):
    """Marcus, round 52 (FIX-W19a): a Code pick drops a method the new code does not offer and takes the new code's
    default (setup/form's subject.default_method, the one mace convert --code <code> writes), never the previous
    code's method with a refusal: LAMMPS (UFF4MOF) → QE and QE (PBE) → LAMMPS. A calculation both run stays."""
    from mace import codes
    from mace.codes import cli

    def cli_default(code):              # the method mace convert --code <code> writes with no method flag
        b = codes.get(code)
        return cli._resolve_run(b, code, "SP", cli._method_class(b), 3, {}, None, None)[-1].name
    drv = app[0]
    U.reset(drv)
    f = code_pane(drv, "diamond_opt.cif", code="lammps", calc_type="SP")
    lmp = f["subject"]["default_method"]
    assert lmp == cli_default("lammps")
    # UX-4b §1.1: no header Method select; the force-field row of the Method section shows the CLI's default
    assert not drv.execute_script("return !!document.getElementById('su-code-method')")
    assert drv.execute_script("const s = document.querySelector('#inspector .sf-axis[data-axis=method] select');"
                              " return s && s.options[s.selectedIndex].textContent").endswith(" - " + lmp)
    f = _switch(drv, "qe")
    c = drv.execute_script(CODE)
    assert c["method"] is None and f["subject"]["default_method"] == cli_default("qe") != lmp, (c["method"], f["subject"])
    assert f["values"]["method.functional"] == cli_default("qe")
    assert c["calc_type"] == "SP" and not f["refusals"], f["refusals"]
    # QE with PBE picked in the Functional row (QE offers it), then LAMMPS (which does not run it), then QE again
    fn = next(x for x in f["fields"] if x["key"] == "method.functional")
    f = changed(drv, "method.functional", str([ch["value"] for ch in fn["choices"]].index("PBE")))
    assert f["values"]["method.functional"] == "PBE" and "PBE" in drv.execute_script(CMD)["argv"]
    f = _switch(drv, "lammps")
    c = drv.execute_script(CODE)
    assert c["method"] is None and f["subject"]["default_method"] == lmp, (c["method"], f["subject"])
    assert c["calc_type"] == "SP" and not f["refusals"], f["refusals"]
    assert not drv.execute_script(CMD)["error"]
    f = _switch(drv, "qe")
    assert not f["refusals"] and not drv.execute_script(CMD)["error"], f["refusals"]
    U.no_errors(drv)


def test_an_unsaved_edit_is_never_written_from_the_file(app):
    """REV-W19 finding 2: the pane reads the CIF on disk only while the structure is unedited (Setup's own rule,
    model.js modeOf); after an unsaved edit the server's own note is the launch row's reason and Write Input is off,
    never an input of the file's structure. The note is code_setup.NO_CIF, the server's text."""
    from mace.gui import code_setup
    drv, root = app[0], app[2]
    U.reset(drv)
    shutil.copyfile(DIAMOND, root / "diamond_edit.cif")         # this test's own document (it is left edited)
    H.wait(drv, "return !!window.MACE.fileByPath('diamond_edit.cif')", 30)    # the folder change reaches the page
    code_pane(drv, "diamond_edit.cif", calc_type="SP")
    assert drv.execute_script(LAUNCH)[0][0] is False
    # the edit, its dirty state, and an observer of the pane that records Write Input's live [disabled, title] at
    # each change after it, all in one script (no render comes between); the pane rebuilds its launch row each time
    # it renders, so a node created enabled and disabled within one task was never clickable and is not recorded
    assert drv.execute_script("""window.__mace.editor.select([0], 'replace'); window.__mace.run('edit.delete');
        if (!window.__mace.doc().dirty) return false;
        const seen = window.__suWriteSeen = [];
        window.__suWriteObs = new MutationObserver(() => {
            const b = document.querySelector('#inspector [data-cs=write]');
            if (b) seen.push([b.disabled, b.title]); });
        window.__suWriteObs.observe(document.getElementById('inspector'),
            {subtree: true, childList: true, attributes: true, attributeFilter: ['disabled', 'title']});
        return true""")
    why = H.wait(drv, "const w = document.getElementById('su-code-why'); return w && w.textContent", 60)
    assert why == code_setup.NO_CIF, why
    # the pane may build its command again after the reason first shows (a new form for the edited document):
    # the row is read once it reads the server's note, never mid-rebuild
    off = H.wait(drv, LAUNCH.replace("return ", "const r = ", 1) + "; return r[0][0] === true && r[0][1] === arguments[0] ? r : null",
                 30, code_setup.NO_CIF)
    assert off[0] == [True, code_setup.NO_CIF], off
    # never: no state of the launch row after the edit had Write Input on (a click would write the file's structure)
    seen = drv.execute_script("window.__suWriteObs.disconnect(); return window.__suWriteSeen")
    assert seen and all(b[0] is True for b in seen), seen
    U.no_errors(drv)


# ------------------------------------------------------------------ (7) no TUI gate in the GUI
def test_no_gate_is_drawn(app):
    from mace import codes
    from mace.codes import cli, schema
    drv = app[0]
    U.reset(drv)
    f = code_pane(drv, "diamond_opt.cif", calc_type="OPT")
    label = codes.entry("qe").label
    lay = codes.get("qe").prompt_layout(_sel(f))
    texts = [schema._defaults_prompt(label), cli._save_prompt(label)]
    texts += [schema._defaults_prompt(label, w) for w in lay.default_gates.values()]
    texts += [schema._section_gate_prompt(label, s) for _, s in lay.sections]
    shown = drv.execute_script("return document.querySelector('#inspector .setup').textContent")
    for t in texts:
        assert t.strip() not in shown and t.split("?")[0].strip().lower() not in shown.lower(), t
    assert "[y/N]" not in shown and "[Y/n]" not in shown


# ------------------------------------------------------------------ (8) labels and the focus ring
RING = """const a = arguments[0]; a.focus(); const look = () => { const cs = getComputedStyle(a); return [cs.outlineStyle,
    cs.outlineWidth, cs.outlineColor, cs.boxShadow, cs.backgroundColor, cs.borderColor, cs.color].join('|'); };
    const on = look(); a.blur(); const off = look(); return document.activeElement !== a && on !== off;"""
LOOK = """const cs = getComputedStyle(arguments[0]); return [cs.outlineStyle, cs.outlineWidth, cs.outlineColor, cs.boxShadow,
    cs.backgroundColor, cs.borderColor, cs.color].join('|');"""


def _page_has_focus(drv):
    """The page holds the focus before a ring is measured (a headless browser may start without it: no control then
    matches :focus and every ring reads flat): window.focus(), then at most 5 s for document.hasFocus()."""
    drv.execute_script("window.focus()")
    try:
        H.wait(drv, "return document.hasFocus()", 5)
    except AssertionError:
        return False
    return True


def _has_ring(drv, x, by_key):
    """Whether ``x`` draws a focus ring: focused by element.focus() (RING), or, when the page never got the focus,
    reached by a Tab key press from the control before it (its :focus-visible look), then blurred."""
    if not by_key:
        return drv.execute_script(RING, x)
    drv.execute_script("arguments[0].focus()", x)
    U.keys(drv, Keys.SHIFT, Keys.TAB)
    U.keys(drv, Keys.TAB)
    if not drv.execute_script("return document.activeElement === arguments[0]", x):
        return False
    on = drv.execute_script(LOOK, x)
    drv.execute_script("arguments[0].blur()", x)
    return drv.execute_script("return document.activeElement !== arguments[0]", x) and on != drv.execute_script(LOOK, x)


@pytest.mark.guismoke
def test_every_new_control_has_a_label_and_a_focus_ring(app):
    drv = app[0]
    U.reset(drv)
    code_pane(drv, "diamond_opt.cif", calc_type="OPT")
    drv.execute_script("document.querySelectorAll('#inspector .sf-layout .su-tier [data-su-tier=advanced]').forEach((b) => b.click())")
    H.wait(drv, "return [...document.querySelectorAll('#inspector .sf-layout .sf-sec[data-su-tier]')].every((s) => s.dataset.suTier === 'advanced')", 5)
    scope = "#inspector .su-code-dim, #inspector .sf-layout, #inspector .su-code-launch, #inspector .su-code-foot"
    unlabeled = drv.execute_script(f"""return [...document.querySelectorAll('{scope}')].flatMap((s) => [...s.querySelectorAll('input, select, textarea')])
        .filter((i) => !(i.labels && i.labels.length) && !i.getAttribute('aria-label') && !i.getAttribute('aria-labelledby'))
        .map((i) => i.outerHTML.slice(0, 120))""")
    assert not unlabeled, unlabeled
    controls = drv.execute_script(f"""return [...document.querySelectorAll('{scope}')].flatMap((s) => [...s.querySelectorAll(
        'select, input, button, summary, textarea')]).filter((x) => x.offsetParent !== null && !x.disabled && x.tabIndex >= 0
        && !(x.type === 'radio' && !x.checked))""")
    kinds = {drv.execute_script("return arguments[0].tagName + (arguments[0].type ? ':' + arguments[0].type : '')", x) for x in controls}
    assert {"SELECT:select-one", "BUTTON:button", "INPUT:text", "INPUT:checkbox"} <= kinds, kinds
    by_key = not _page_has_focus(drv)
    flat = [x for x in controls if not _has_ring(drv, x, by_key)]
    assert not flat, [drv.execute_script("return arguments[0].outerHTML.slice(0, 120)", x) for x in flat]
    # Tab walks the launch row in order: Copy, the place (Own folder / In place: one stop), the overwrite switch,
    # Preview, Write Input
    drv.execute_script("document.querySelector('#inspector [data-cs=copy]').focus()")
    seen = []
    for _ in range(4):
        U.keys(drv, Keys.TAB)
        seen.append(drv.execute_script("const a = document.activeElement; return a.dataset.cs || a.tagName"))
    assert seen == ["layout", "overwrite", "preview", "write"], seen
    U.keys(drv, Keys.SHIFT, Keys.TAB)
    U.keys(drv, Keys.SHIFT, Keys.TAB)
    assert drv.execute_script("return document.activeElement.dataset.cs") == "overwrite"
    drv.execute_script("document.querySelectorAll('#inspector .sf-layout .su-tier [data-su-tier=basic]').forEach((b) => b.click())")
    U.no_errors(drv)


# ------------------------------------------------------------------ (9) UX-4b: the frame, Preview, the Method type change
def test_the_frame_has_no_header_method_and_a_numbered_calculation_grid(app):
    """UX-4b §1.1: the Code row holds one select; 1 Structure, 2 Settings, 3 Save; the grid draws the kinds QE runs
    and those it runs later (grayed), never one it does not run (brief §1.1: QE 1 SP, 2 OPT, 3 FREQ grayed;
    Properties 1 BAND, 2 DOSS grayed)."""
    drv = app[0]
    U.reset(drv)
    code_pane(drv, "diamond_opt.cif", calc_type="SP")
    got = drv.execute_script("""const r = document.querySelector('#inspector .su-code .su-code-row');
        return {selects: [...r.querySelectorAll('select')].map((s) => s.id),
          steps: [...document.querySelectorAll('#inspector .su-step > h3')].map((h) => h.textContent),
          grid: [...document.querySelectorAll('#inspector .su-code-calc .su-calc-cap, #inspector .su-code-calc [data-cs-calc]')].map((b) =>
            b.dataset.csCalc ? [b.dataset.n, b.dataset.csCalc, b.getAttribute('aria-disabled') === 'true'] : b.textContent)}""")
    assert got["selects"] == ["su-code-name"], got
    assert got["steps"] == ["1Structure", "2Settings", "3Save"], got
    assert got["grid"] == ["Regular Calculations", ["1", "SP", False], ["2", "OPT", False], ["3", "FREQ", True],
                           "Properties Calculations", ["1", "BAND", True], ["2", "DOSS", True]], got
    U.no_errors(drv)


def test_a_grouped_list_keeps_each_group_s_order(app):
    """UX-2 §1 method.functional: inside each group the CLI's order and numbers (mace/codes/schema.py lists a group's
    values in their order; the renderer listed them in the choices' order): GGA 1 - BLYP ... 11 - rVV10, Hybrid
    1 - B3LYP, 2 - PBE0, 3 - PBESOL0, 4 - HSE06, 5 - HSEsol."""
    drv = app[0]
    U.reset(drv)
    f = code_pane(drv, "diamond_opt.cif", calc_type="SP")
    fn = next(x for x in f["fields"] if x["key"] == "method.functional")
    if not any(g["label"] == "Hybrid Functionals (including range-separated)" for g in fn.get("groups") or []):
        pytest.skip("needs UX-2's functional groups (merged locally for acceptance)")
    got = drv.execute_script("""const s = document.querySelector('#inspector .sf-field[data-key="method.functional"] select');
        const out = {}; for (const g of s.querySelectorAll('optgroup')) out[g.label] = [...g.querySelectorAll('option')].map((o) => o.textContent);
        return out""")
    # UX-2 §1 (the five fixed groups of README rule 3, orchestrator decision 6)
    assert got["1 - LDA/LSD Functionals"] == ["1 - SVWN"], got
    assert got["2 - GGA Functionals"] == ["1 - BLYP", "2 - PBE", "3 - PBESOL", "4 - PWGGA", "5 - SOGGA", "6 - WCGGA",
                                          "7 - vdW-DF (nonlocal vdW)", "8 - vdW-DF2 (nonlocal vdW)",
                                          "9 - vdW-DF-cx (nonlocal vdW)", "10 - optB88-vdW (nonlocal vdW)",
                                          "11 - rVV10 (nonlocal vdW)"], got
    assert got["3 - meta-GGA Functionals"] == ["1 - SCAN", "2 - r2SCAN", "3 - SCAN0"], got
    assert got["4 - Hybrid Functionals (including range-separated)"] == ["1 - B3LYP", "2 - PBE0", "3 - PBESOL0",
                                                                         "4 - HSE06", "5 - HSEsol"], got
    U.no_errors(drv)


def test_the_ensemble_row_has_its_default_line(app):
    """UX-4b §1.1 / UX-1 §1.10: the Ensemble list under the grid names its default as the CLI asks it
    (`Select LAMMPS ensemble (1-6) [NVT (canonical)]`; the second of UX-1's six labels, the only one offered)."""
    drv = app[0]
    U.reset(drv)
    code_pane(drv, "hBN.cif", code="lammps", calc_type="MD")
    got = drv.execute_script("""const s = document.getElementById('su-code-ensemble'); if (!s) return null;
        const m = s.closest('.su-code-row').querySelector('.su-code-meta');
        return {selected: s.options[s.selectedIndex].textContent, line: m && m.textContent}""")
    assert got == {"selected": "2 - NVT (canonical)", "line": "Default 2 - NVT (canonical) · MACE"}, got
    U.no_errors(drv)


def test_a_code_s_sections_fold_as_crystal_s_do(app):
    """UX-4b §1.1: each section of 2 Settings has CRYSTAL's header control (the chevron and title as one button that
    opens or shuts it, remembered in ui.setupCollapsed) beside its Basic / Advanced switch; the Structure section in
    1 Structure has the step's title and keeps its switch on the step header."""
    drv = app[0]
    U.reset(drv)
    code_pane(drv, "diamond_opt.cif", calc_type="SP")
    SEC = """const s = document.querySelector('#inspector .su-code-s2 .sf-sec[data-sec="method"]'), b = s.querySelector('.su-fold');
        const rows = [...s.children].filter((x) => x.matches('.sf-field'));
        return {title: b && b.textContent, expanded: b && b.getAttribute('aria-expanded'), folded: s.classList.contains('su-folded'),
          shown: rows.filter((x) => x.offsetParent !== null).length}"""
    got = drv.execute_script(SEC)
    assert got["title"] == "Method" and got["expanded"] == "true" and not got["folded"] and got["shown"] > 0, got
    drv.execute_script("document.querySelector('#inspector .su-code-s2 .sf-sec[data-sec=\"method\"] .su-fold').click()")
    got = drv.execute_script(SEC)
    assert got["expanded"] == "false" and got["folded"] and got["shown"] == 0, got
    # a new form (another calculation) keeps the section shut
    calc(drv, "OPT")
    form(drv)
    got = drv.execute_script(SEC)
    assert got["expanded"] == "false" and got["folded"] and got["shown"] == 0, got
    drv.execute_script("document.querySelector('#inspector .su-code-s2 .sf-sec[data-sec=\"method\"] .su-fold').click()")
    got = drv.execute_script(SEC)
    assert got["expanded"] == "true" and not got["folded"] and got["shown"] > 0, got
    # 1 Structure: no fold, the switch on the step header's line
    s1 = drv.execute_script("""const h = document.getElementById('su-s1').getBoundingClientRect();
        const t = document.querySelector('#inspector .su-form-structure .sf-sec[data-sec="structure"] .su-tier');
        if (!t) return null; const r = t.getBoundingClientRect();
        return {fold: !!document.querySelector('#inspector .su-form-structure .su-fold'), sameLine: r.top < h.bottom && r.bottom > h.top}""")
    assert s1 == {"fold": False, "sameLine": True}, s1
    U.no_errors(drv)


def test_a_hybrid_opt_grays_the_cell_choices_of_what_to_optimize(app):
    """Orchestrator grant (schema_form.js mergedHtml): a merged choice the code does not offer is grayed with its
    caption, its full reason as the title. UX-2 §1 "What to optimize": with a hybrid functional the default is
    1 - Atoms only and 2-4 are grayed with the caption "hybrid stresses in QE do not match the energy" (the
    writer's policy, qe/write.py _hybrid: QE's hybrid stress does not match the energy)."""
    drv = app[0]
    U.reset(drv)
    f = code_pane(drv, "diamond_opt.cif", calc_type="OPT")
    # QE's default functional is HSE06 (code_setup.default_method: what mace convert --code qe writes with no flag)
    assert f["values"]["method.functional"] == f["subject"]["default_method"] == "HSE06", f["values"]
    what = """const s = document.getElementById('sf-m-opt_what');
        return [...s.options].map((o) => [o.textContent, o.disabled, o.title, o.selected]);"""
    got = drv.execute_script(what)
    cap = " (not available)"
    # the title is capabilities.R21, NOT_RUN's text: "QE does not run cell relaxation with hybrid functionals (it runs: atoms only)"
    why = "Quantum ESPRESSO does not run cell relaxation with hybrid functionals (it runs: atoms only)"
    assert got == [["1 - Atoms only", False, "", True], ["2 - Cell and atoms" + cap, True, why, False],
                   ["3 - Cell only" + cap, True, why, False],
                   ["4 - Cell shape and atoms (constant volume)" + cap, True, why, False]], got
    assert drv.execute_script("return [...document.querySelector('#sf-m-opt_what').closest('.sf-merged').querySelectorAll(':scope > .sf-grayed')].map((p) => p.textContent)") == ["Grayed: " + why]
    line = drv.execute_script("const m = document.querySelector('#sf-m-opt_what').closest('.sf-merged').querySelector('.sf-meta');"
                              " return m && m.textContent")
    assert line == "Default 1 - Atoms only · hybrid stresses in Quantum ESPRESSO do not match the energy", line   # UX-2 §1
    # PBE (not a hybrid): every choice offered, the default 2 - Cell and atoms (UX-2 §1, 3D)
    fn = next(x for x in f["fields"] if x["key"] == "method.functional")
    changed(drv, "method.functional", str([ch["value"] for ch in fn["choices"]].index("PBE")))
    assert drv.execute_script(what) == [["1 - Atoms only", False, "", False], ["2 - Cell and atoms", False, "", True],
                                        ["3 - Cell only", False, "", False],
                                        ["4 - Cell shape and atoms (constant volume)", False, "", False]]
    U.no_errors(drv)


def test_what_to_optimize_names_mace_s_choice_on_its_default_line(app):
    """UX-2 §1 (CRT-UX m11): with a functional that is not a hybrid, "Default 2 - Cell and atoms · MACE (pw.x: no
    default)" (V2: qe/defaults.py opt.cell_relax True, "INPUT_PW has no default between relax and vc-relax"). The
    origin stays manual (no run record moves); the line reads MANUAL_RULES' rule (FIX-W20 c4b1, schema.merged_line)."""
    drv = app[0]
    U.reset(drv)
    f = code_pane(drv, "diamond_opt.cif", calc_type="OPT")
    fn = next(x for x in f["fields"] if x["key"] == "method.functional")
    changed(drv, "method.functional", str([ch["value"] for ch in fn["choices"]].index("PBE")))
    line = drv.execute_script("const m = document.querySelector('#sf-m-opt_what').closest('.sf-merged').querySelector('.sf-meta');"
                              " return m && m.textContent")
    assert line == "Default 2 - Cell and atoms · MACE (pw.x: no default)", line


def _custom(drv, qid, text):
    """Pick the merged question ``qid``'s choice whose text is ``text`` (a Custom… entry) and wait for its rows."""
    sid = "#sf-m-" + "".join(c if c.isalnum() or c in "_-" else "_" for c in qid)
    i = drv.execute_script("const s = document.querySelector(arguments[0]);"
                           " return s ? [...s.options].findIndex((o) => o.textContent.endsWith(' - ' + arguments[1])) : -2", sid, text)
    assert i >= 0, (qid, text, i)
    pick(drv, sid, str(i))
    H.wait(drv, "return !!document.querySelector(`#inspector .sf-merged[data-merged=\"${arguments[0]}\"] .sf-custom .sf-field`)", 30, qid)


def _type_custom(drv, key, parts):
    """Type ``parts`` into the Custom… row of ``key`` (a triple takes three) and wait for the next form."""
    drv.execute_script("window.__suOld = window.__mace.setup.state().code.form")
    n = drv.execute_script("""const ps = [...document.querySelectorAll(`#inspector .sf-custom .sf-field[data-key="${arguments[0]}"] [data-part]`)];
        if (ps.length !== arguments[1].length) return [ps.length, [...document.querySelectorAll('#inspector .sf-custom')].map((x) => x.outerHTML)];
        arguments[1].forEach((v, i) => { ps[i].value = v; }); const l = ps[ps.length - 1];
        l.dispatchEvent(new Event('input', {bubbles: true})); l.dispatchEvent(new Event('change', {bubbles: true})); return ps.length""",
                           key, parts)
    assert n == len(parts), (key, n)
    H.wait(drv, "const s = window.__mace.setup.state(); return s.code.form !== window.__suOld", 60)
    return form(drv)


def _pw_num(text, key):
    import re
    m = re.search(r"^\s*%s\s*=\s*([-+0-9.eEdD]+)" % re.escape(key), text, re.M)
    assert m, (key, text)
    return float(m.group(1).replace("d", "e").replace("D", "e"))


def test_the_merged_questions_custom_rows_write_their_keys(app):
    """Orchestrator (from UX-2's second stop; round 67 CLI <-> GUI parity): every key a merged question sets is set
    through the form: Wavefunction cutoff Custom… (qe.ecutwfc), k-point mesh Custom mesh… (kmesh.grid), SCF
    tolerances Custom… (scf.energy_tol), Convergence Custom… (opt.grad_rms_tol, opt.energy_tol). The command carries
    each key's flag and the pw.x input Preview shows holds each typed value."""
    import math
    import re
    drv = app[0]
    U.reset(drv)
    f = code_pane(drv, "diamond_opt.cif", calc_type="OPT")
    fields = {x["key"]: x for x in f["fields"]}
    # the units the rows are typed in (UX-2 §1: cutoff and energies in Ry, forces in Ry/bohr)
    assert (fields["qe.ecutwfc"]["units"], fields["scf.energy_tol"]["units"], fields["opt.grad_rms_tol"]["units"],
            fields["opt.energy_tol"]["units"]) == ("Ry", "Ry", "Ry/bohr", "Ry"), [fields[k]["units"] for k in (
                "qe.ecutwfc", "scf.energy_tol", "opt.grad_rms_tol", "opt.energy_tol")]
    _custom(drv, "basis.cutoff", "Custom…")
    _type_custom(drv, "qe.ecutwfc", ["55"])
    # kmesh.spacing through "From a k spacing…"; "Custom mesh…" (kmesh.grid) is the next test (schema_form.js keeps
    # the first Custom choice of a question with two)
    _custom(drv, "kmesh", "From a k spacing…")
    _type_custom(drv, "kmesh.spacing", ["0.5"])
    _custom(drv, "scf.tolerances", "Custom…")
    _type_custom(drv, "scf.energy_tol", ["1e-7"])
    _custom(drv, "opt.convergence", "Custom…")
    _type_custom(drv, "opt.grad_rms_tol", ["5e-4"])
    f = _type_custom(drv, "opt.energy_tol", ["2e-5"])
    assert not f["refusals"], f["refusals"]
    argv = drv.execute_script(CMD)["argv"]
    for k in ("qe.ecutwfc", "kmesh.spacing", "scf.energy_tol", "opt.grad_rms_tol", "opt.energy_tol"):
        assert fields[k]["cli_flag"] in argv, (k, argv)
    drv.execute_script("document.querySelector('#inspector [data-cs=preview]').click()")
    status = H.wait(drv, "const s = document.getElementById('su-code-status'); return s && !s.textContent.startsWith('Running ') && s.textContent", 300)
    assert status.startswith("Preview of "), status
    text = H.wait(drv, PREVIEW, 30)
    close = lambda a, b: math.isclose(a, b, rel_tol=1e-9)
    # INPUT_PW 7.5, https://www.quantum-espresso.org/Doc/INPUT_PW.html#ecutwfc (Ry): the typed 55 Ry
    assert close(_pw_num(text, "ecutwfc"), 55.0), text
    # https://www.quantum-espresso.org/Doc/INPUT_PW.html#conv_thr (Ry): the typed 1e-7 Ry
    assert close(_pw_num(text, "conv_thr"), 1e-7), text
    # https://www.quantum-espresso.org/Doc/INPUT_PW.html#forc_conv_thr (Ry/Bohr): the typed 5e-4 Ry/bohr
    assert close(_pw_num(text, "forc_conv_thr"), 5e-4), text
    # https://www.quantum-espresso.org/Doc/INPUT_PW.html#etot_conv_thr (Ry): the typed 2e-5 Ry
    assert close(_pw_num(text, "etot_conv_thr"), 2e-5), text
    # https://www.quantum-espresso.org/Doc/INPUT_PW.html#K_POINTS automatic: nk1 nk2 nk3 sk1 sk2 sk3. Hand count for
    # 0.5 Å⁻¹ (2π included): diamond's primitive (fcc) reciprocal vectors are 2π·√3/a = 2π·1.7320508/3.544811 Å
    # = 3.0700 Å⁻¹ long, ceil(3.0700 / 0.5) = ceil(6.14) = 7 on each axis
    m = re.search(r"^K_POINTS\s*\{?automatic\}?\s*\n\s*(\d+)\s+(\d+)\s+(\d+)", text, re.M | re.I)
    assert m and m.groups() == ("7", "7", "7"), text
    U.no_errors(drv)


def test_the_custom_mesh_row_writes_its_grid(app):
    """Orchestrator (from UX-2's second stop): kmesh.grid through k-point mesh's "Custom mesh…" row; the typed 5 5 5
    is the K_POINTS automatic line (https://www.quantum-espresso.org/Doc/INPUT_PW.html#K_POINTS)."""
    import re
    drv = app[0]
    U.reset(drv)
    code_pane(drv, "diamond_opt.cif", calc_type="OPT")
    _custom(drv, "kmesh", "Custom mesh…")
    _type_custom(drv, "kmesh.grid", ["5", "5", "5"])
    drv.execute_script("document.querySelector('#inspector [data-cs=preview]').click()")
    H.wait(drv, "const s = document.getElementById('su-code-status'); return s && s.textContent.startsWith('Preview of ')", 300)
    text = H.wait(drv, PREVIEW, 30)
    m = re.search(r"^K_POINTS\s*\{?automatic\}?\s*\n\s*(\d+)\s+(\d+)\s+(\d+)", text, re.M | re.I)
    assert m and m.groups() == ("5", "5", "5"), text


def test_preview_shows_the_input_and_writes_nothing(app):
    """UX-4b §1.4 (CRT-UX B3): Preview answers the input the command writes, the folder listing is unchanged, and
    Write Input then writes those bytes."""
    drv, root = app[0], app[2]
    U.reset(drv)
    code_pane(drv, "diamond_opt.cif", calc_type="SP")
    before = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
    drv.execute_script("document.querySelector('#inspector [data-cs=preview]').click()")
    status = H.wait(drv, "const s = document.getElementById('su-code-status'); return s && !s.textContent.startsWith('Running ') && s.textContent", 300)
    assert status.startswith("Preview of "), status
    text = H.wait(drv, PREVIEW, 30)
    assert text and "&control" in text.lower(), text
    assert sorted(str(p.relative_to(root)) for p in root.rglob("*")) == before
    drv.execute_script("window.__maceLastCopy = null; document.querySelector('#tab-text [data-text=copy]').click()")
    assert H.wait(drv, "return window.__maceLastCopy", 10) == text
    drv.execute_script("const o = document.querySelector('#inspector [data-cs=overwrite]'); if (!o.checked) o.click()")
    drv.execute_script("document.querySelector('#inspector [data-cs=write]').click()")
    status = H.wait(drv, "const s = document.getElementById('su-code-status'); return s && s.textContent.startsWith('Wrote ') && s.textContent", 300)
    inp = next(w for w in status[len("Wrote "):].split(" (kept ")[0].split(", ") if w.endswith(".pwi"))
    assert (root / inp).read_text(encoding="utf-8") == text
    U.no_errors(drv)


def _crystal_has_method_types():
    from mace.gui import setup
    return hasattr(setup, "POSTHF_METHOD_LABEL")


UX_CRY = H.REPO_ROOT / "tests" / "data" / "ux_cry"
CRY_CIF = H.REPO_ROOT / "tests" / "data" / "1_dia_opt_BULK_OPTGEOM_symm.cif"
FN = """const s = window.__mace.setup.state(), f = s && s.result && !s.busy && s.result.form.find((x) => x.id === 'functional');
    if (!f || f.value !== arguments[0]) return null;
    const sel = document.querySelector('#inspector .sf-field[data-key=functional] .sf-ctl select');
    return {groups: [...sel.querySelectorAll('optgroup')].map((g) => g.label), deck: s.result.deck}"""


def _method(drv, word):
    """Pick the Method type option whose text names ``word`` in CRYSTAL's pane."""
    assert drv.execute_script("""const s = document.querySelector('#inspector .sf-field[data-key=method] .sf-ctl select');
        const o = [...s.options].find((x) => x.textContent.includes(arguments[0]) && !x.disabled); if (!o) return false;
        s.value = o.value; s.dispatchEvent(new Event('change', {bubbles: true})); return true;""", word), word


def test_a_method_type_change_drops_the_functional(app):
    """CRT-UX M8 (UX-4b §1.3, UX-CRY §1 GUI): DFT → HF shows UHF (round 74, H1: spin on, the default) with the
    groups Hartree-Fock Methods and Composite (3c); back to DFT shows HSE06 with five DFT groups, Composite (3c)
    last. Each deck equals UX-CRY's CLI deck of
    the same route (tests/data/ux_cry/). Post-HF is listed and cannot be picked; Dimensionality reads its wording."""
    if not _crystal_has_method_types():
        pytest.skip("needs UX-CRY's Method type row (merged locally for acceptance)")
    drv, root = app[0], app[2]
    shutil.copyfile(CRY_CIF, root / CRY_CIF.name)
    H.wait(drv, "return !!window.MACE.fileByPath(arguments[0])", 30, CRY_CIF.name)
    U.reset(drv)
    open_setup(drv, CRY_CIF.name)
    post = drv.execute_script("""const o = [...document.querySelectorAll('#inspector .sf-field[data-key=method] .sf-ctl option')]
        .find((x) => x.textContent.includes('Post-HF')); return o && [o.textContent, o.disabled]""")
    assert post == ["3 - Post-HF (not available)", True], post               # UX-CRY §1; the reason: title and Grayed line
    dim = drv.execute_script("""const s = document.querySelector('#inspector .sf-field[data-key=dimensionality] .sf-ctl select');
        return s && s.options[s.selectedIndex].textContent""")
    assert dim == "1 - 3D (bulk) (detected): CRYSTAL", dim                    # UX-CRY §1.1, round 58 Q-UX2
    dft = H.wait(drv, FN, 120, "HSE06")
    _method(drv, "Hartree-Fock")
    hf = H.wait(drv, FN, 120, "UHF")
    assert hf["groups"] == ["1 - Hartree-Fock Methods", "2 - Composite (3c)"], hf["groups"]      # round 59, numbered
    assert hf["deck"] == (UX_CRY / "uhf.d12").read_text(encoding="utf-8")
    _method(drv, "Density Functional")
    back = H.wait(drv, FN, 120, "HSE06")
    assert len(back["groups"]) == 5 and back["groups"][-1].endswith("Composite (3c)"), back["groups"]   # README rule 3
    assert back["groups"] == dft["groups"]
    assert back["deck"] == (UX_CRY / "hse06.d12").read_text(encoding="utf-8")
    U.no_errors(drv)
