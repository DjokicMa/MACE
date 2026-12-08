"""Build › Transform Cell… › Setting or origin and the Inspector's setting row (PB-SYM-b1, case 17), through the
real ``mace gui`` child process: first the routes without a browser (/api/build/standardize with kind
``setting`` for a preview and a new tab, the in-place editor op, MCP ``structure_standardize`` and
``mace analyze symmetry``: the same cell and the same refusal text on each), then the dialog and the Inspector
in Firefox and, when a chromedriver is found, in Chromium.

Sources of the expected values (V2): the CaTiO3 file's cell (5.3812, 5.4405, 7.6436 Å) permuted by hand into
P n m a (a' = b, b' = c, c' = a: 5.4405, 7.6436, 5.3812; tests/test_bld_cell_setting.py writes the reasoning
out); No. 62's six settings (International Tables, Vol. A, Table 4.3.2.1); the texts from their modules
(mace.utils.setting, mace.builder.cell)."""
import os
import shutil
import subprocess
import sys
import warnings

import pytest

import guiharness as H
import p4util as U

np = pytest.importorskip("numpy")
pytest.importorskip("ase")
pytest.importorskip("spglib")

pytestmark = pytest.mark.gui

DATA = H.REPO_ROOT / "tests" / "data" / "sym_settings"
PNMA = [5.4405, 7.6436, 5.3812]
DLG = "document.querySelector('dialog.builder-dialog[data-builder=\"transform\"][open]')"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("settingtool")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    for name in ("pbnm_ops.cif", "p21n_ops.cif", "spinel_o1_ops.cif", "calcite_R_ops.cif", "n3_supercell.cif"):
        shutil.copy(DATA / name, root / "structures" / name)
    import ase.io
    from ase import Atoms
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        slab = ase.io.read(str(DATA / "lowdim" / "l11_shift.cif"))
        ase.io.write(str(root / "structures" / "l11_shift.xyz"),
                     Atoms(numbers=slab.numbers, positions=slab.positions, cell=slab.cell, pbc=(True, True, False)),
                     format="extxyz")
        ase.io.write(str(root / "structures" / "methane.xyz"),
                     Atoms("CH4", positions=[[5, 5, 5], [5.629, 5.629, 5.629], [4.371, 4.371, 5.629],
                                             [5.629, 4.371, 4.371], [4.371, 5.629, 4.371]], cell=[10, 10, 10],
                                 pbc=False), format="extxyz")
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_SITE_CONFIG=str(tmp / "site.toml"))
    yield {"base": base, "root": root, "tmp": tmp}
    proc.terminate()
    proc.wait(timeout=15)


def build(base, params, source, preview=False, open_as=None):
    body = {"source": source, "params": params}
    if preview:
        body["preview"] = True
    if open_as:
        body["open_as"] = open_as
    return U.post(base, "api/build/standardize", body)


def lengths(cell):
    return np.linalg.norm(np.asarray(cell, float), axis=1)


# ---------------------------------------------------------------- the routes (no browser)
def test_route_preview_new_tab_and_in_place_agree(served):
    base = served["base"]
    src = {"path": "structures/pbnm_ops.cif"}
    params = {"kind": "setting", "setting": "standard", "symprec": 1e-3}
    st, _, r = build(base, params, src, preview=True)
    assert st == 200, r
    assert r["n"] == 20 and np.allclose(lengths(r["cell"]), PNMA, atol=1e-4), r.get("cell")
    st, _, r = build(base, params, src, open_as={"name": "pbnm_pnma"})
    assert st == 200, r
    sess = r["session"]
    assert len(sess["numbers"]) == 20 and np.allclose(lengths(sess["cell"]), PNMA, atol=1e-4)
    assert sess["symmetry"]["setting"]["label"] == "standard"
    # the in-place op on a session of the same file: the same cell
    st, _, s = U.post(base, "api/edit/open", {"path": "structures/pbnm_ops.cif"})
    assert st == 200, s
    st, _, e = U.post(base, "api/edit/op", {"session": s["session"], "base_rev": s["rev"], "op": "transform",
                                            "args": {"kind": "setting", "setting": "standard"},
                                            "label": "Transform to P n m a"})
    assert st == 200, e
    assert np.allclose(lengths(e["cell"]), PNMA, atol=1e-4) and len(e["numbers"]) == 20
    assert [h["label"] for h in e["history"]][-1] == "Transform to P n m a" and len(e["history"]) == 2


def _mcp(root, tmp, args):
    sys.path.insert(0, str(H.REPO_ROOT / "tests"))
    from test_mcp_server import Client
    from helpers import mace_env
    c = Client(root, "--transport", "builtin", env=mace_env(tmp, MACE_CONFIG_DIR=str(tmp / "mcpcfg")))
    c.initialize()
    try:
        return c.call("structure_standardize", args)
    finally:
        assert c.close() == 0


def test_mcp_gui_and_cli_agree_and_refuse_alike(served):
    """The grant of 2026-11-20: MCP structure_standardize, the GUI route and `mace analyze symmetry` agree on one
    case, and an unknown setting is refused with the same text on all three."""
    from mace.utils import setting
    root, tmp, base = served["root"], served["tmp"], served["base"]
    res = _mcp(root, tmp, {"path": "structures/pbnm_ops.cif", "kind": "setting", "standardize_setting": "standard",
                           "output": "structures/pnma_mcp.cif"})
    assert not res.get("isError"), res
    out = res["structuredContent"]
    assert out["n_atoms"] == 20 and np.allclose([out["lattice"][k] for k in "abc"], PNMA, atol=1e-4)
    from helpers import MACE_CLI, mace_env
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "analyze", "symmetry",
                        str(root / "structures" / "pnma_mcp.cif"), "--json"], capture_output=True, text=True,
                       env=mace_env(tmp, MACE_CONFIG_DIR=str(tmp / "clicfg")), timeout=600, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    import json
    assert json.loads(r.stdout)["setting"]["label"] == "standard"
    st, _, g = build(base, {"kind": "setting", "setting": "standard"}, {"path": "structures/pnma_mcp.cif"},
                     preview=True)
    assert st == 200 and np.allclose(lengths(g["cell"]), PNMA, atol=1e-4)
    want = "'standardize.setting' must be one of standard, ba-c, cab, -cba, bca, a-cb"
    bad = _mcp(root, tmp, {"path": "structures/pbnm_ops.cif", "kind": "setting", "standardize_setting": "xyz"})
    assert bad.get("isError") and want in bad["content"][0]["text"], bad
    st, _, g = build(base, {"kind": "setting", "setting": "xyz"}, {"path": "structures/pbnm_ops.cif"}, preview=True)
    assert st == 400 and want in str(g), (st, g)
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "run", "cell.standardize", "--input",
                        str(root / "structures" / "pbnm_ops.cif"), "--standardize-kind", "setting",
                        "--standardize-setting", "xyz", "--no-input", "--out", str(tmp / "bad.cif")],
                       capture_output=True, text=True, env=mace_env(tmp, MACE_CONFIG_DIR=str(tmp / "clicfg")),
                       timeout=600, stdin=subprocess.DEVNULL, cwd=str(tmp))
    assert r.returncode == 2 and want in r.stderr, r.stderr
    assert setting.target_hall(62, "cab") == 294


# ---------------------------------------------------------------- the browser
def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    pytest.importorskip("selenium.webdriver")
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


@pytest.fixture
def page(browser):
    drv = browser
    drv.execute_script("window.__mace.closeAll && window.__mace.closeAll()")
    drv.execute_script("Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.'))"
                       ".forEach((k) => localStorage.removeItem(k))")
    U.reset(drv)
    yield drv
    drv.execute_script(f"const d = {DLG}; if (d) d.querySelector('[data-act=cancel]').click()")


def js(drv, src, *a):
    return drv.execute_script(src, *a)


def inspector_sym(drv):
    H.wait(drv, "return !!document.querySelector('#inspector .ins-sym')", 20)
    return js(drv, "return document.querySelector('#inspector .ins-sym').textContent")


def open_transform(drv):
    js(drv, "window.__mace.run('build.transform')")
    H.wait(drv, f"return !!{DLG}", 20)


def choose_setting_kind(drv):
    js(drv, f"{DLG}.querySelector('button[data-k=\"setting\"]').click()")
    H.wait(drv, f"return !!{DLG}.querySelector('select.tr-setting')", 10)


def test_the_inspector_shows_the_setting(page):
    U.open_doc(page, "structures/pbnm_ops.cif")
    text = inspector_sym(page)
    assert "P b n m (cab)" in text and "No. 62, P n m a" in text, text
    assert "CRYSTAL reads No. 62 as P n m a" in text, text
    U.shot(page, "setting_inspector_pbnm")
    U.no_errors(page)


def test_setting_or_origin_lists_six_rows_and_applies_in_one_step(page):
    from mace.builder.cell import SETTING_HINT, SETTING_HELP
    U.open_doc(page, "structures/pbnm_ops.cif")
    H.wait(page, "const e = window.__mace.editor && window.__mace.editor.doc(); return !!e", 20)
    open_transform(page)
    choose_setting_kind(page)
    rows = js(page, f"return [...{DLG}.querySelectorAll('select.tr-setting option')].map((o) => o.textContent)")
    assert len(rows) == 6 and rows[0] == "P n m a (standard)" and "P b n m (cab)" in rows[2], rows
    note = js(page, f"return {DLG}.querySelector('[data-k=\"note\"]').textContent")
    assert SETTING_HELP in note and SETTING_HINT in note, note
    js(page, f"const s = {DLG}.querySelector('select.tr-setting'); s.value = 'standard'; s.dispatchEvent(new Event('change'))")
    H.wait(page, "return /Now: P b n m \\(No\\. 62\\)\\. CRYSTAL reads No\\. 62 as P n m a\\./.test(window.__mace.builderFrame().readout)", 30)
    U.shot(page, "setting_dialog_pbnm")
    H.wait(page, f"return !{DLG}.querySelector('.bld-go').disabled", 60)
    js(page, f"{DLG}.querySelector('.bld-go').click()")
    U.wait_idle(page, 60)
    st = U.ed_state(page)
    assert st["n"] == 20 and st["rows"][-1] == "Transform to P n m a" and len(st["rows"]) == 2, st
    cell = js(page, "const L = window.__mace.editor.doc().structure.lattice; return [L.a, L.b, L.c]")
    assert np.allclose(cell, PNMA, atol=1e-4), cell
    js(page, "document.activeElement.blur(); window.__mace.run('edit.undo')")
    U.wait_idle(page, 30)
    cell = js(page, "const L = window.__mace.editor.doc().structure.lattice; return [L.a, L.b, L.c]")
    assert np.allclose(cell, [5.3812, 5.4405, 7.6436], atol=1e-4), cell
    U.no_errors(page)


def test_the_command_search_finds_it_by_origin(page):
    hits = js(page, "return window.__mace.palette.results('origin').map((r) => r.id)")
    assert "build.transform" in hits, hits
    actions = (H.REPO_ROOT / "mace" / "gui" / "static" / "js" / "actions.js").read_text()
    assert 'desc: "Primitive, conventional or Niggli-reduced cell; another setting or origin"' in actions


def test_a_slab_shows_only_the_fourth_row(page):
    U.open_doc(page, "structures/l11_shift.xyz")
    H.wait(page, "const e = window.__mace.editor && window.__mace.editor.doc(); return !!e", 20)
    open_transform(page)
    H.wait(page, f"return !!{DLG}.querySelector('select.tr-setting')", 20)
    shown = js(page, f"return [...{DLG}.querySelectorAll('button[data-k]')].filter((b) => !b.hidden).map((b) => b.dataset.k)")
    assert shown == ["setting"], shown
    rows = js(page, f"return [...{DLG}.querySelectorAll('select.tr-setting option')].map((o) => o.textContent)")
    assert rows == ["Standard setting and origin of the layer group"], rows
    U.shot(page, "setting_dialog_slab")
    U.no_errors(page)


def test_a_molecule_shows_what_mace_writes(page):
    U.open_doc(page, "structures/methane.xyz")
    text = inspector_sym(page)
    assert "Point group 44 (T_d)" in text, text
    U.shot(page, "setting_inspector_molecule")
    U.no_errors(page)
