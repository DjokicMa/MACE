"""The Builder's panels as a user reads them (UI/UX rows U-060, U-061, U-063, U-064), through the real `mace gui` child
process in Firefox and Chromium at 1280x800:

- U-060: no label of the generic panel is cut (a long one wraps); the pane's prompts follow one rule ("Enter <label>"
  for a typed field, "Choose a/an <label>" for a list, an element or a file); the pre-screen's Force threshold and
  Steps name the model tier's value once a model is chosen, and "Show academic-license models" sits under Model;
- U-061: Build Crystal's refusals name their field ("a must be at least 0.5 Å", one line per field), the pane says
  "Not built: fix the fields in red" while Create is off for a refusal, a, b and c share one line with room after
  each "Å", and the subgroup list leaves out the group itself;
- U-063: the Screen panel prints a force or volume change below 1e-6 as 0, counts a pre-screen run as its summary
  does, offers no Rank… on a ranked result; the Build tab shows a parent's fingerprint by its first 12 characters
  with the whole value in its tooltip;
- U-064: Reduce Symmetry's rows on the NiO magnetic CIF wrap their cell change; nothing is cut.

Sources of the expected values (V2): the tier's values from mace.preopt.core.TIER_DEFAULTS and the model labels from
the manifest the server answers; the limits from the refusal the run route answers (its key's label and unit are the
form's); the group itself is its own subgroup list's first row; the fake screen run is tests/test_bld_funnel.py's,
with its first line's force and volume change set here to an MLIP's zeros (2.13423e-17 eV/Å, -3.95438e-14 %, the UI/UX
audit's numbers); the counts from its index; the candidate is the example suite's committed substitution job and its
parent from that job's record."""
import json
import os
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

import test_bld_funnel as F  # noqa: E402  (tests/ is on sys.path: the fake screen run)

REPO = H.REPO_ROOT
SUITE_JOB = REPO / "examples" / "suite" / "builder" / "enumerate" / "silicon-in-diamond"
DLG = "document.querySelector('dialog.builder-dialog[open]')"
CLEAR = "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.')).forEach((k) => localStorage.removeItem(k))"
ZERO_F, ZERO_DV = 2.13423e-17, -3.95438e-14


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("uxr2g")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    shutil.copy(REPO / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif", root / "NiO_afm_R-3m.mcif")
    job = F.make_job(root, 3, "job3")
    index = Path(F.fake_mlip(job))
    lines = [json.loads(x) for x in index.read_text(encoding="utf-8").splitlines() if x]
    lines[0].update(mlip_max_force=ZERO_F, mlip_volume_change=ZERO_DV)
    index.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    shutil.copytree(SUITE_JOB, root / "sid")
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_SITE_CONFIG=str(tmp / "site.toml"))
    st, _, manifest = U.req(base, "api/builder/manifest")
    assert st == 200, manifest
    yield {"base": base, "root": root, "manifest": manifest, "index": index.relative_to(root).as_posix(), "lines": lines}
    proc.terminate()
    proc.wait(timeout=15)


def _chromium_or_skip():
    if not ((os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver"))
            and (os.environ.get("MACE_GUI_CHROME") or any(shutil.which(n) for n in H.CHROME_NAMES))):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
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
    drv.execute_script(CLEAR)
    U.reset(drv)
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.ribbon')", 60)
    yield drv
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


def js(drv, src, *a):
    return drv.execute_script(src, *a)


def run(drv, cid, sel=".sf-field", timeout=40):
    H.wait(drv, "return window.__mace.menuReason(arguments[0]) === ''", 20, cid)
    js(drv, "document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.run(arguments[0])", cid)
    H.wait(drv, f"const d = {DLG}; return !!(d && d.querySelector(arguments[0]))", timeout, sel)


def hint(drv):
    return js(drv, f"const h = {DLG}.querySelector('.bp-hint'); return h && !h.hidden ? h.textContent : null")


def set_input(drv, sel, value):
    js(drv, f"""const i = {DLG}.querySelector(arguments[0]); i.value = arguments[1];
        i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}))""",
       sel, str(value))


# ---------------------------------------------------------------- U-060

CUT = """return [...document.querySelectorAll('dialog.builder-dialog[open] .sf-field > label')].filter((l) => l.offsetParent)
  .filter((l) => l.scrollWidth > l.clientWidth + 1).map((l) => [l.textContent.trim(), l.clientWidth, l.scrollWidth])"""


def test_r1_no_label_is_cut(page):
    seen = 0
    for cid in ("build.nano.ribbon", "build.nano.tube", "build.nano.wulff", "build.screen.mlip"):
        run(page, cid)
        js(page, f"{DLG}.querySelectorAll('[data-su-more]').forEach((b) => b.click())")
        labels = js(page, f"return [...{DLG}.querySelectorAll('.sf-field > label')].filter((l) => l.offsetParent).length")
        seen += labels
        assert js(page, CUT) == [], cid
    assert seen > 10


def test_r1_prompts_follow_one_rule(page):
    run(page, "build.nano.wulff")
    H.wait(page, f"const h = {DLG}.querySelector('.bp-hint'); return h && !h.hidden", 10)
    assert hint(page) == "Choose an element to see the particle"
    run(page, "build.fetch.cod")
    H.wait(page, f"const h = {DLG}.querySelector('.bp-hint'); return h && !h.hidden", 10)
    assert hint(page) == "Enter COD ID"
    run(page, "build.crystal.build", ".bc-sg option")
    js(page, f"const s = {DLG}.querySelector('.bc-sg'); s.value = '225'; s.dispatchEvent(new Event('change'))")
    H.wait(page, f"return {DLG}.__builder.state.rep && {DLG}.__builder.state.group === 225", 30)
    H.wait(page, f"const h = {DLG}.querySelector('.bp-hint'); return h && h.textContent === 'Enter a'", 10)


PLACEHOLDERS = """return JSON.stringify(['screen.fmax', 'screen.steps'].map((k) =>
  document.querySelector(`dialog.builder-dialog[open] .sf-field[data-key='${k}'] input`).placeholder))"""


def test_r1_tier_values_and_the_academic_switch(page, served):
    from mace.preopt.core import TIER_DEFAULTS
    tier = TIER_DEFAULTS["mlip"]
    (kind,) = [k for k in served["manifest"]["kinds"] if k["id"] == "screen.mlip"]
    (model,) = [f for f in kind["form"]["fields"] if f["key"] == "screen.model"]
    run(page, "build.screen.mlip")
    js(page, f"{DLG}.querySelectorAll('[data-su-more]').forEach((b) => b.click())")
    H.wait(page, "return !!document.querySelector(\"dialog.builder-dialog[open] .sf-field[data-key='screen.fmax'] input\")", 10)
    assert json.loads(js(page, PLACEHOLDERS)) == ["Default: set by the model"] * 2
    after = js(page, f"const a = {DLG}.querySelector('.bsc-acad'); return a && a.previousElementSibling && a.previousElementSibling.dataset.key")
    assert after == "screen.model"
    first = model["choices"][0]
    js(page, f"""const r = {DLG}.querySelector(".sf-field[data-key='screen.model']"), s = r.querySelector('select');
        if (s) {{ s.value = arguments[0]; s.dispatchEvent(new Event('change', {{bubbles: true}})); }}
        else r.querySelector('[data-seg-i="0"]').click();""", first["value"])
    want = [f"Default for {first['label']}: {tier['fmax']} eV/Å", f"Default for {first['label']}: {tier['steps']}"]
    try:
        H.wait(page, f"return ({PLACEHOLDERS[len('return '):]}) === arguments[0]", 15, json.dumps(want, ensure_ascii=False))
    except AssertionError:
        pass                                            # the assertion below says what the page shows
    assert json.loads(js(page, PLACEHOLDERS)) == want


def test_r1_an_atom_without_element_is_chosen(page):
    run(page, "build.crystal.build", ".bc-sg option")
    js(page, f"const s = {DLG}.querySelector('.bc-sg'); s.value = '225'; s.dispatchEvent(new Event('change'))")
    H.wait(page, f"return {DLG}.__builder.state.rep && {DLG}.__builder.state.group === 225", 30)
    set_input(page, ".bc-lat input[data-k='crystal.a']", "5")
    js(page, f"{DLG}.querySelector('.bc-add').click()")
    H.wait(page, "return !!document.querySelector('.ptable')", 15)
    js(page, "document.querySelector('.ptable .pt-search').dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}))")
    H.wait(page, "return !document.querySelector('.ptable')", 10)
    H.wait(page, f"const h = {DLG}.querySelector('.bp-hint'); return h && h.textContent === 'Choose an element for atom 1'", 10)


# ---------------------------------------------------------------- U-061

def crystal(drv, a="5"):
    run(drv, "build.crystal.build", ".bc-sg option")
    js(drv, f"const s = {DLG}.querySelector('.bc-sg'); s.value = '225'; s.dispatchEvent(new Event('change'))")
    H.wait(drv, f"return {DLG}.__builder.state.rep && {DLG}.__builder.state.group === 225", 30)
    set_input(drv, ".bc-lat input[data-k='crystal.a']", a)
    js(drv, f"{DLG}.querySelector('.bc-add').click()")
    H.wait(drv, "return !!document.querySelector('.ptable .pt-search')", 15)
    js(drv, """const s = document.querySelector('.ptable .pt-search'); s.value = 'Mg'; s.dispatchEvent(new Event('input'));
        s.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true}))""")
    H.wait(drv, "return !document.querySelector('.ptable')", 10)


def refusals_in(drv, sel):
    H.wait(drv, f"const p = {DLG}.querySelector(arguments[0]); return !!p && p.querySelectorAll('.bld-field-refusal').length > 0",
           60, sel)
    return js(drv, f"return [...{DLG}.querySelector(arguments[0]).querySelectorAll('.bld-field-refusal')].map((p) => p.textContent)", sel)


def test_r2_refusals_name_their_field_and_the_pane_says_so(page):
    crystal(page)
    H.wait(page, f"const v = {DLG}.querySelector('.bp-view'); return v && v.dataset.state === 'fresh'", 120)
    js(page, f"{DLG}.querySelector('.bc-adv').open = true")
    set_input(page, ".bc-symprec", "0.9")
    assert refusals_in(page, ".bc-adv") == ["Merge distance must be at most 0.5 Å"]
    H.wait(page, f"""const h = {DLG}.querySelector('.bp-hint');
        return !!h && !h.hidden && h.textContent === 'Not built: fix the fields in red'""", 15)
    assert js(page, f"return [{DLG}.querySelector('.bp-view').classList.contains('bp-dim'), {DLG}.querySelector('.bld-go').disabled]") \
        == [True, True]
    set_input(page, ".bc-symprec", "")
    set_input(page, ".bc-lat input[data-k='crystal.a']", "-3")
    assert refusals_in(page, ".bc-lat [data-key='crystal.a']") == ["a must be at least 0.5 Å"]


def test_r2_a_b_c_share_a_line(page):
    crystal(page)
    got = js(page, f"""return [...{DLG}.querySelectorAll('.bc-lf')].slice(0, 3).map((l) => {{
        const n = l.querySelector('.bc-ln').getBoundingClientRect(), u = l.querySelector('.unit-in > span').getBoundingClientRect();
        return [n.bottom, u.right, n.left]; }})""")
    assert max(g[0] for g in got) - min(g[0] for g in got) < 0.5, got
    for (_, right, _), (_, _, nxt) in zip(got, got[1:]):
        assert nxt - right >= 8 - 0.5, got


def test_r2_the_subgroups_leave_out_the_group(page):
    crystal(page)
    js(page, f"{DLG}.querySelector('.bc-sub-btn').click()")
    H.wait(page, f"return {DLG}.querySelectorAll('.bc-sub-list li').length > 10", 30)
    groups = js(page, f"return [...{DLG}.querySelectorAll('.bc-sub-list li')].map((x) => Number(x.dataset.g))")
    assert 225 not in groups and 216 in groups, groups[:5]


# ---------------------------------------------------------------- U-063

def screen_table(drv, rel):
    run(drv, "build.screen.mlip")
    js(drv, f"{DLG}.__screen.show(arguments[0])", rel)
    H.wait(drv, f"return {DLG}.dataset.view === arguments[0] && {DLG}.querySelectorAll('.bsc-table tbody tr').length > 0", 60, rel)


def test_r4_zero_and_one_count(page, served):
    screen_table(page, served["index"])
    first = served["lines"][0]["token"]
    heads, cells = js(page, f"""const r = {DLG}.querySelector(`.bsc-table tbody tr[data-token='${{arguments[0]}}']`);
        return [[...{DLG}.querySelectorAll('.bsc-table thead th')].map((h) => h.textContent.trim()),
                [...r.cells].map((c) => c.textContent.trim())]""", first)
    assert cells[heads.index("ΔVMLIP (%)")] == "0" and cells[heads.index("Fmax, MLIP (eV/Å)")] == "0", (heads, cells)
    n = len(served["lines"])
    assert js(page, f"return {DLG}.querySelector('.bsc-counts').textContent") == f"{n} candidates screened"


def test_r4_a_ranked_result_offers_no_rank(page, served):
    screen_table(page, served["index"])
    js(page, f"{DLG}.querySelector('[data-view=rank]').click()")
    rank = "document.getElementById('builder-screen.rank')"
    H.wait(page, f"const d = {rank}; return !!(d && d.open && d.querySelector('.sf-field'))", 30)
    H.wait(page, f"return !{rank}.querySelector('[data-act=run]').disabled", 30)
    js(page, f"{rank}.querySelector('[data-act=run]').click()")
    H.wait(page, f"return {rank}.querySelectorAll('.bsc-table tbody tr').length > 0 && {rank}.dataset.view !== arguments[0]", 120,
           served["index"])
    acts = js(page, f"return [...{rank}.querySelectorAll('.bsc-acts button')].map((b) => b.textContent)")
    assert "Rank…" not in acts and "Send to Workflow" in acts, acts


def test_r4_parent_is_short_with_its_whole_value(page, served):
    from mace.builder import jobs
    cand = sorted((served["root"] / "sid" / "substitute" / "candidates").glob("*.cif"))[0]
    parent = jobs.candidate_record(cand).parent
    assert len(parent) == 64
    U.open_doc(page, cand.relative_to(served["root"]).as_posix())
    js(page, "document.querySelector('.bottom-tab[data-bottom=\"build\"]').click()")
    H.wait(page, "return !!document.querySelector('.bt-rows tr[data-label=Parent] td')", 60)
    got = js(page, "const td = document.querySelector('.bt-rows tr[data-label=Parent] td'), b = td.querySelector('button');"
                   " return [td.textContent.trim(), (b || td).title]")
    assert got[0] == parent[:12] + "…" and parent in got[1], got


# ---------------------------------------------------------------- U-064

def test_r5_reduce_rows_are_whole(page):
    U.open_doc(page, "NiO_afm_R-3m.mcif")
    H.wait(page, "return window.__mace.menuReason('build.crystal.reduce') === ''", 20)
    js(page, "window.__mace.run('build.crystal.reduce')")
    # the rows drawn whole: each cell change with its atoms ("12 → 6 atoms · a′ = …"), once the preview answered
    H.wait(page, """const d = document.querySelector('dialog.br-dialog[open]'); return !!d && d.querySelectorAll('.br-list .br-cell').length > 5
        && [...d.querySelectorAll('.br-list .br-cell')].every((c) => c.textContent.includes('→'))""", 120)
    cut = js(page, """return [...document.querySelectorAll('dialog.br-dialog[open] .br-list li[data-n], dialog.br-dialog[open] .br-list li[data-n] *')]
        .filter((e) => e.clientWidth > 0 && e.scrollWidth > e.clientWidth + 1)
        .map((e) => [String(e.className), e.textContent.trim().slice(0, 80), e.clientWidth, e.scrollWidth])""")
    assert cut == [], cut
