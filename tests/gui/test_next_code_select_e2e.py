"""GUI Setup's listing of what can follow a finished run (decision 40; rounds 58, 67, 68): ``setup/codes`` with a run as
its path lists ``mace next``'s offers (``mace.codes.next.offers``), the Code select draws them (the parent's code first,
a code with nothing to run grayed with the CLI's reason), each code's calculation grid grays the kinds ``mace next``
refuses with that reason as text, the handoff questions of a cross-code follow-up (the MD frame, the MD supercell, the
FREQ geometry) are rows of the form with the CLI's default, and the written input is ``mace next``'s, byte for byte.

In process: ``setup/codes``, ``setup/form`` and ``setup/code/command`` (tests 1, 3, 5). In the browser (Firefox, and
Chromium under ``MACE_GUI_BROWSER=chromium``): GUI Setup on a QE run (test 2). Every expected text is read from the
product at run time (``offers``, ``codes.handoff``'s constants), never retyped.

Parents: F04_diamond_relax.pwo (tests/data/qe, pw.x 7.4 relax of diamond) with the record its single setup writes
(``route_parity.parent_run``), PL-HP1's h5-hBN-md LAMMPS run (``test_codes_lammps_read.assemble``: an MD of a 2D hBN
supercell, its trajectory beside it) and the suite's CRYSTAL23 OPT of diamond
(examples/suite/2-dense-3d/diamond/OPT/diamond_opt.{d12,out.xz})."""
import json
import lzma
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
from test_code_setup_api import Handler, St

sys.path.insert(0, str(H.REPO_ROOT / "tests"))
import route_parity as R  # noqa: E402

pytestmark = pytest.mark.gui
pytest.importorskip("ase", reason="the QE writer and the LAMMPS parents need ASE")

QE_RUN = "qe/F04_diamond_relax.pwo"
MD_RUN = "md/job.log"
CRY_RUN = "cry/diamond_opt.out"
CIF = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
#: the fields of an offers row a setup/codes kind row carries as they are
KIND_KEYS = ("kind", "offered", "reason", "short", "route", "default", "asks")
#: the keys a CIF's setup/codes row had before the listing (the base's rows: test 5)
CIF_ROW_KEYS = {"name", "label", "offered", "reason", "schema", "product_name", "category", "category_label", "scope"}


def _env(tmp):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM", "NO_COLOR")}
    site = tmp / "site.toml"
    if not site.exists():
        site.write_text("", encoding="utf-8")
    env.update(MACE_SITE_CONFIG=str(site), MPLBACKEND="Agg", MACE_DEV_FAKE_CODES="0")
    return env


def _mace(env, folder, *args):
    folder.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *map(str, args)],
                       cwd=str(folder), env=env, capture_output=True, text=True, timeout=600)
    return p


def _inputs(folder):
    return {f.name: f.read_bytes() for f in sorted(Path(folder).iterdir()) if f.is_file()}


def _populate(root, tmp):
    """The three runs in ``root``: a QE OPT, a LAMMPS MD and a CRYSTAL SCF."""
    from test_codes_lammps_read import assemble
    qe = R.parent_run("qe", "set", "OPT", 3, tmp / "parents" / "qe")
    shutil.copytree(qe.out.parent, root / "qe", ignore=shutil.ignore_patterns("parent-writer"))
    assemble("h5-hBN-md", root / "md")
    (root / "cry").mkdir()
    (root / CRY_RUN).write_bytes(lzma.decompress((CIF.parent / "diamond_opt.out.xz").read_bytes()))
    shutil.copyfile(CIF.parent / "diamond_opt.d12", root / "cry" / "diamond_opt.d12")
    shutil.copyfile(CIF, root / CIF.name)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("next_rows")
    root = tmp / "proj"
    root.mkdir()
    _populate(root, tmp)
    return root.resolve(), tmp


# ------------------------------------------------------------------------------------------- 1. setup/codes = offers

@pytest.mark.parametrize("rel, parent", [(QE_RUN, "qe"), (MD_RUN, "lammps"), (CRY_RUN, "crystal")])
def test_setup_codes_on_a_run_are_mace_next_s_offers(folder, rel, parent):
    """Each code's row carries ``offers``' rows of that code (offered, reason, short, route, default, asks), the
    parent's code first; a code is offered when one of its kinds is; an offered kind's command is ``mace next``'s."""
    from mace.codes import next as code_next
    from mace.gui import server
    root, _ = folder
    got = json.loads(json.dumps(server._setup_codes(St(root), rel)))
    want = json.loads(json.dumps(code_next.offers(root / rel)))
    order = list(dict.fromkeys(r["code"] for r in want))
    assert [c["name"] for c in got["codes"]] == order
    assert got["parent"] == parent == order[0] and got["codes"][0]["parent"]
    assert got["run"] == Path(rel).name and got["parent_tag"] == code_next.PARENT_TAG
    assert not any(c["parent"] for c in got["codes"][1:])
    for c in got["codes"]:
        mine = [r for r in want if r["code"] == c["name"] and r["kind"] is not None]
        assert [{k: x[k] for k in KIND_KEYS} for x in c["kinds"]] == [{k: r[k] for k in KIND_KEYS} for r in mine]
        assert c["offered"] == any(r["offered"] for r in mine), c
        for x in c["kinds"]:
            want_cmd = "mace " + " ".join(shlex.quote(a) for a in (
                "next", "--code", c["name"], "--calc-type", x["kind"], "--batch", rel)) if x["offered"] else None
            assert x.get("command") == want_cmd, x


def test_crystal_band_after_a_qe_run_carries_the_cli_s_reason(folder):
    from mace.codes import handoff
    from mace.gui import server
    root, _ = folder
    rows = server._setup_codes(St(root), QE_RUN)["codes"]
    cry = next(c for c in rows if c["name"] == "crystal")
    band = next(x for x in cry["kinds"] if x["kind"] == "BAND")
    assert not band["offered"]
    assert band["reason"] == handoff.RESTART_NEEDS_SAME_CODE.format(kind="BAND", child="CRYSTAL", parent="QE")
    assert cry["offered"] and {x["kind"] for x in cry["kinds"] if x["offered"]} == {"SP", "OPT", "FREQ"}


# ------------------------------------------------------------------------------------------- 5. a CIF is unchanged

def test_a_cif_source_keeps_its_rows(folder):
    """A CIF (no run): the rows the base listed, the dimensionality check only (no ``kinds``, no ``parent``)."""
    from mace.gui import server
    root, _ = folder
    got = json.loads(json.dumps(server._setup_codes(St(root), CIF.name)))
    assert set(got) == {"codes", "default"}
    from mace import codes
    default = codes.code_or_default(None)
    names = [default] + [n for n in codes.names() if n != default]

    def row(n):
        e = codes.entry(n)
        return {"name": n, "label": e.label, "offered": True, "reason": "",
                "schema": None if n == default else codes.get(n).capabilities.schema, "product_name": e.display_name,
                "category": e.category, "category_label": codes.category_label(e.category), "scope": list(e.scope)}
    # diamond is a 3D crystal every code sets up: each row offered, as the base listed it
    assert got["codes"] == [row(n) for n in names]
    assert all(set(c) == CIF_ROW_KEYS for c in got["codes"])


# ------------------------------------------------------------------------------------------- 3. the handoff asks

def _form(root, selection, values=None, path=MD_RUN):
    from mace.gui import server
    h = Handler(St(root))
    server._setup_form_route(h, {"selection": selection, "values": values or {}, "path": path})
    return h.out


def _command(root, selection, values=None, path=MD_RUN):
    from mace.gui import code_setup
    h = Handler(St(root))
    code_setup.command_route(h, {"selection": selection, "values": values or {}, "path": path})
    return h.out


def test_a_lammps_md_run_s_asks_are_rows_with_the_cli_s_default(folder):
    """QE SP after the LAMMPS MD: the MD frame and the MD supercell question are choice rows of the Structure section
    with the CLI's default marked (``--frame`` representative, ``check_handoff``'s ask default); the answers become
    the flags ``mace next`` takes (``--frame``, ``--md-supercell``), only the ones that differ from the default."""
    from mace.codes import next as code_next
    from mace.codes.handoff import HANDOFF_ANSWERS
    root, _ = folder
    st, f = _form(root, {"code": "qe", "calc_type": "SP"})
    assert st == 200, f
    by = {x["key"]: x for x in f["fields"]}
    frame, cell = by.get("frame"), by.get("md_supercell")
    assert frame is not None and cell is not None, sorted(by)
    flags = {key: flag for flag, key, _ in code_next.HANDOFF_FLAGS}
    assert frame["cli_flag"] == flags["frame"] and cell["cli_flag"] == flags["md_supercell"]
    assert frame["default"]["value"] == "representative" and frame["default"]["origin"] == "policy"
    assert [c["value"] for c in cell["choices"]] == list(HANDOFF_ANSWERS["md_supercell"])
    from mace import codes
    from mace.core.selection import PartialSelection
    read = code_next.foreign_read(root / MD_RUN, codes.get("lammps"), "QE")
    found = code_next.foreign_values(read, codes.get("qe"), PartialSelection(code="qe", calc_type="SP"))
    ask = next(a for a in found.asks if a.id == "md_supercell")
    assert cell["default"]["value"] == ask.default and cell["help"] == ask.question
    n = list(ask.choices).index(ask.default) + 1
    assert cell["default"]["line"] == "Default %d - %s · MACE" % (n, ask.default)
    lay = f["layout"]
    section = next((s["id"] for s in lay["sections"] if s["id"] == "structure" or s["label"] == "Structure"), "")
    assert lay["key_section"]["frame"] == section and lay["key_section"]["md_supercell"] == section
    assert lay["order"].index("frame") < lay["order"].index("md_supercell")
    st, c = _command(root, {"code": "qe", "calc_type": "SP"})
    assert st == 200 and "--frame" not in c["argv"] and "--md-supercell" not in c["argv"], c
    st, c = _command(root, {"code": "qe", "calc_type": "SP"}, {"frame": "last", "md_supercell": "use"})
    assert st == 200, c
    assert c["argv"][-4:] == ["--frame", "last", "--md-supercell", "use"], c["argv"]


def test_the_written_input_with_the_asks_answered_is_mace_next_s(folder, tmp_path):
    """The command the pane's Write Input runs (``setup/code/command``), without the folder Write Input gives it, writes
    what ``mace next`` writes with the same answers, byte for byte."""
    root, tmp = folder
    env = _env(tmp)
    st, c = _command(root, {"code": "qe", "calc_type": "SP"}, {"frame": "last", "md_supercell": "use"})
    assert st == 200, c
    argv = list(c["argv"])
    if "--output-dir" in argv:
        del argv[argv.index("--output-dir"):argv.index("--output-dir") + 2]
    argv[argv.index("--batch") + 1] = str(root / MD_RUN)
    nxt = ("next", "--batch", "--code", "qe", "--calc-type", "SP", "--frame", "last", "--md-supercell", "use",
           root / MD_RUN)
    # the first QE write of a session unpacks the pseudopotential family and says so in the record: once, first
    assert _mace(env, tmp_path / "warm", *nxt).returncode == 0
    gui = _mace(env, tmp_path / "gui", *argv)
    assert gui.returncode == 0, gui.stderr[-3000:]
    nxt = _mace(env, tmp_path / "next", *nxt)
    assert nxt.returncode == 0, nxt.stderr[-3000:]
    assert _inputs(tmp_path / "gui") == _inputs(tmp_path / "next")
    assert any(n.endswith(".pwi") for n in _inputs(tmp_path / "gui"))


def test_a_crystal_run_is_another_code_s_source(folder):
    """QE after a CRYSTAL run: the form takes the run (a cross-code follow-up, its banner as the parent's line), and
    the command is ``mace convert --code qe --batch <out>``, the one ``mace next --code qe`` runs."""
    root, _ = folder
    st, f = _form(root, {"code": "qe", "calc_type": "SP"}, path=CRY_RUN)
    assert st == 200, f
    fol = f["layout"]["follow"]
    assert fol["run"] == "diamond_opt.out" and not fol["refusal"] and fol["banner"], fol
    # the unknown-version sentence is the Code row's, not the Structure note's (R456-F-8)
    assert not f["subject"].get("note"), f["subject"]
    assert f["subject"].get("code_note") == ("The installed Quantum ESPRESSO version is unknown; MACE assumes "
                                             "Quantum ESPRESSO 7.4.1, the reference."), f["subject"]
    st, c = _command(root, {"code": "qe", "calc_type": "SP"}, path=CRY_RUN)
    assert st == 200 and c["argv"][:5] == ["convert", "--code", "qe", "--batch", CRY_RUN], c


# ------------------------------------------------------------------------------------------- 2. in the browser

READY = "const s = window.__mace.setup.state(); return s && s.code && s.code.name === arguments[0]"
CMD = """const s = window.__mace.setup.state(), c = s && s.code; if (!c || !c.form || !c.cmd || c.cmd.form !== c.form) return null;
    return {command: c.cmd.command || null, argv: c.cmd.argv || null, error: c.cmd.error || null}"""
FORM = """const s = window.__mace.setup.state(), c = s && s.code; return c && c.form && document.querySelector('#inspector .sf-layout')
    && c.form.selection['axis:calc_type'] === c.calc_type ? c.form : null"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    pytest.importorskip("selenium.webdriver")
    import p4util as U
    tmp = tmp_path_factory.mktemp("next_select")
    site = tmp / "site.toml"
    site.write_text("")
    a = U.start_app(tmp, width=1400, height=1000, MACE_SITE_CONFIG=str(site))
    root = a[2]
    try:
        _populate(root, tmp)
        for p in (QE_RUN, MD_RUN, CRY_RUN):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 60, p)
        a[0].execute_script("try { sessionStorage.removeItem('mace.gui.details'); } catch (e) {}"
                            "window.MACE.state.detailsAsked = false; window.MACE.loadFiles()")
        H.wait(a[0], "const d = window.MACE.state.details; return !!(d && d[arguments[0]] && d[arguments[0]].code)",
               120, MD_RUN)
        yield a, tmp
    finally:
        U.stop_app(a)


def _setup(drv, path, code):
    drv.execute_script("try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.'))"
                       ".forEach((k) => localStorage.removeItem(k)); } catch (e) {}")
    drv.execute_script("window.__mace.run('explorer.setup', {path: arguments[0]})", path)
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 60)
    H.wait(drv, READY, 60, code)
    H.wait(drv, "const s = document.querySelector('#su-code-name'); return !!s && s.options.length > 1", 120)
    # the listing has come in: the Code select's first entry is the parent's code
    H.wait(drv, "const o = document.querySelector('#su-code-name option'); return !!o && o.value === arguments[0]"
                " && o.textContent.includes(arguments[1])", 120, code, "(the parent")


def _pick(drv, code):
    drv.execute_script("const s = document.querySelector('#su-code-name'); s.value = arguments[0];"
                       "s.dispatchEvent(new Event('change', {bubbles: true}))", code)


def test_gui_setup_on_a_qe_run_lists_what_can_follow_it(app):
    """The Code select lists QE (the parent's code) first, then CRYSTAL and LAMMPS; CRYSTAL's pane grays BAND with the
    CLI's reason as text and names the command; LAMMPS MD on the QE OPT writes what ``mace next --code lammps
    --calc-type MD --batch`` writes."""
    import p4util as U
    from mace.codes import next as code_next
    (drv, base, root, *_), tmp = app
    U.reset(drv, 1400, 1000)
    _setup(drv, QE_RUN, "qe")
    opts = drv.execute_script("return [...document.querySelectorAll('#su-code-name option')].map((o) => "
                              "({value: o.value, text: o.textContent, disabled: o.disabled}))")
    assert [o["value"] for o in opts][0] == "qe" and code_next.PARENT_TAG.strip() in opts[0]["text"], opts
    assert {o["value"] for o in opts if not o["disabled"]} >= {"qe", "crystal", "lammps"}, opts
    rows = code_next.offers(root / QE_RUN)
    band = next(r for r in rows if r["code"] == "crystal" and r["kind"] == "BAND")
    # CRYSTAL after a QE run: its kinds, BAND grayed with its group's line under the grid, the command mace next runs
    _pick(drv, "crystal")
    H.wait(drv, "return !!document.querySelector('#inspector .su-next-pane [data-cs-calc=\"BAND\"]')", 60)
    H.wait(drv, "return document.querySelectorAll('#inspector .su-next-pane .su-code-grayed').length > 0", 120)
    got = drv.execute_script("""const b = document.querySelector('#inspector .su-next-pane [data-cs-calc="BAND"]');
        return {disabled: b.getAttribute('aria-disabled'), grayed: [...document.querySelectorAll('#inspector .su-next-pane .su-code-grayed')].map((x) => x.textContent),
                cmd: (document.querySelector('#inspector .su-next-pane .su-code-cmd') || {}).textContent || ''}""")
    assert got["disabled"] == "true", got
    # one line per group under the grid (U-034 a): BAND in its group's line
    assert any(x.startswith(band["group"] + ": ") and "BAND" in x[len(band["group"]) + 2:].split(", ")
               for x in got["grayed"]), got
    first = next(r for r in rows if r["code"] == "crystal" and r["offered"])
    assert got["cmd"] == "mace next --code crystal --calc-type %s --batch %s" % (first["kind"], QE_RUN), got
    # LAMMPS MD: the bytes mace next writes
    _pick(drv, "lammps")
    H.wait(drv, READY, 60, "lammps")
    H.wait(drv, FORM, 180)
    drv.execute_script("const b = document.querySelector('#inspector [data-cs-calc=\"MD\"]'); if (b) b.click()")
    H.wait(drv, "const s = window.__mace.setup.state(), c = s && s.code; return c && c.form && c.form.subject.calc_type === 'MD'", 120)
    # the MD seed (drawn when unset) as both sides' value: its row is an Advanced one, there but hidden in Basic
    assert drv.execute_script("""const i = document.querySelector('#inspector .sf-field[data-key="md.seed"] [data-part]');
        if (!i) return false; i.value = '4242'; i.dispatchEvent(new Event('input', {bubbles: true}));
        i.dispatchEvent(new Event('change', {bubbles: true})); return true""")
    H.wait(drv, "const s = window.__mace.setup.state(), c = s && s.code; return !!(c && c.form && c.cmd && c.cmd.argv"
                " && c.cmd.form === c.form && c.cmd.argv.includes('--md-seed'))", 180)
    c = H.wait(drv, CMD, 60)
    assert c["argv"][:5] == ["convert", "--code", "lammps", "--batch", QE_RUN] and not c["error"], c
    drv.execute_script("document.querySelector('#inspector [data-cs=write]').click()")
    status = H.wait(drv, "const s = document.getElementById('su-code-status'); return s && !s.textContent.startsWith('Running ') && s.textContent", 300)
    assert status.startswith("Wrote "), status
    written = status[len("Wrote "):].split(" (kept ")[0].split(", ")
    env = _env(tmp)
    nxt = _mace(env, tmp / "cli-next", "next", "--code", "lammps", "--calc-type", "MD", "--batch", "--md-seed", "4242",
                root / QE_RUN)
    assert nxt.returncode == 0, nxt.stderr[-3000:]
    want = {k: v for k, v in _inputs(tmp / "cli-next").items() if not k.endswith(".mace.json")}
    got = {Path(w).name: (root / w).read_bytes() for w in written if Path(w).name in want}
    assert got == want, sorted(got)
    U.no_errors(drv)


def test_gui_setup_on_a_lammps_md_run_asks_the_handoff_questions(app):
    """QE after the LAMMPS MD: the banner of the cross-code follow-up, the Frame and MD supercell rows with the CLI's
    default lines; answering "use" puts ``--md-supercell use`` in the command, and Write Input writes what ``mace next``
    writes with that answer."""
    import p4util as U
    from mace import codes
    from mace.codes import next as code_next
    from mace.core.selection import PartialSelection
    (drv, base, root, *_), tmp = app
    U.reset(drv, 1400, 1000)
    _setup(drv, MD_RUN, "lammps")
    _pick(drv, "qe")
    H.wait(drv, READY, 60, "qe")
    f = H.wait(drv, FORM, 180)
    kind = f["subject"]["calc_type"]
    read = code_next.foreign_read(root / MD_RUN, codes.get("lammps"), "QE")
    found = code_next.foreign_values(read, codes.get("qe"), PartialSelection(code="qe", calc_type=kind))
    ask = next(a for a in found.asks if a.id == "md_supercell")
    rows = drv.execute_script("""return ['frame', 'md_supercell'].map((k) => {
        const r = document.querySelector(`#inspector .sf-field[data-key="${k}"]`);
        return r ? {text: r.textContent, shown: r.offsetParent !== null} : null; })""")
    assert all(r and r["shown"] for r in rows), rows
    assert "Default representative · MACE" in rows[0]["text"], rows
    n = list(ask.choices).index(ask.default) + 1
    assert "Default %d - %s · MACE" % (n, ask.default) in rows[1]["text"], rows
    banner = drv.execute_script("const p = document.querySelector('#inspector .su-code-follow'); return p && p.textContent")
    assert banner and banner.startswith(found.banner[0]), banner
    # answer "use" (the list's option values are the choices' indexes)
    drv.execute_script("""const s = document.querySelector('#inspector .sf-field[data-key="md_supercell"] select');
        s.value = String(arguments[0]); s.dispatchEvent(new Event('change', {bubbles: true}))""",
                       list(ask.choices).index("use"))
    H.wait(drv, "const s = window.__mace.setup.state(), c = s && s.code; return !!(c && c.cmd && c.cmd.argv && "
                "c.cmd.form === c.form && c.cmd.argv.join(' ').includes('--md-supercell use'))", 180)
    drv.execute_script("document.querySelector('#inspector [data-cs=write]').click()")
    status = H.wait(drv, "const s = document.getElementById('su-code-status'); return s && !s.textContent.startsWith('Running ') && s.textContent", 300)
    assert status.startswith("Wrote "), status
    written = status[len("Wrote "):].split(" (kept ")[0].split(", ")
    env = _env(tmp)
    nxt = _mace(env, tmp / "cli-md-next", "next", "--code", "qe", "--calc-type", kind, "--batch", "--md-supercell",
                "use", root / MD_RUN)
    assert nxt.returncode == 0, nxt.stderr[-3000:]
    want = {k: v for k, v in _inputs(tmp / "cli-md-next").items() if not k.endswith(".mace.json")}
    got = {Path(w).name: (root / w).read_bytes() for w in written if Path(w).name in want}
    assert got == want and any(k.endswith(".pwi") for k in want), sorted(got)
    U.no_errors(drv)
