"""Batch Setup's Preview shows the names (PLAN-NAMES N-31), in a real browser (MACE_GUI_BROWSER picks it).

* Six CIFs of two names in four folders: "Runs as" (editable) and "Why" beside each file, each deck under its
  run name; a batch without a repeated name has the columns it always had.
* A typed name is checked by the rule: ``NiO_slab`` is refused under its cell and Write is grayed with that
  sentence as its tooltip and accessible description; ``NiO-film`` is taken and its decks are written on it.
* At 1280x800 with the Inspector open every row's Diff, Deck and Override buttons lie inside the pane, and an
  unchanged deck reads "same as the default deck".
* Themes: axe and the contrast sweep on the Preview in Light and Dark; no color literal in the batch pane's script."""
import re
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

B = "#batch-host "
SIX = {"slab/NiO": "NaCl", "bulk/NiO": "LiF", "pbe/NiO": "MgO", "hse/NiO": "diamond", "pbe/MgO": "Si", "hse/MgO": "MgO"}
RUNS_AS = {"six/hse/MgO.cif": "MgO-hse", "six/pbe/MgO.cif": "MgO-pbe", "six/bulk/NiO.cif": "NiO-bulk",
           "six/hse/NiO.cif": "NiO-hse", "six/pbe/NiO.cif": "NiO-pbe", "six/slab/NiO.cif": "NiO-slab"}
REFUSED = 'the name "NiO_slab" would be read as the material "NiO"; choose another'


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("names_e1")
    root = H.examples_copy(tmp)
    for k, v in SIX.items():
        (root / "six" / k).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(H.EXAMPLES / "structures" / f"{v}.cif", root / "six" / f"{k}.cif")
    (root / "plain").mkdir()
    for v in ("MgO", "NaCl"):
        shutil.copy2(H.EXAMPLES / "structures" / f"{v}.cif", root / "plain")
    a = U.start_app(tmp, root=root)
    try:
        yield a, root
    finally:
        U.stop_app(a)


def fresh(app, width=1280, height=800):
    """A newly loaded page (no Batch Setup tab left from another case) at the given size."""
    drv = app[0][0]
    H.load(drv, app[0][1])
    U.reset(drv, width, height)
    return drv


def js(drv, code, *a):
    return drv.execute_script(code, *a)


def preview(drv, folder, n):
    """Batch Setup on ``folder``'s CIFs and its subfolders', through to the Preview of ``n`` files."""
    js(drv, f"window.__mace.run('explorer.batch', {{dir: '{folder}'}})")
    H.wait(drv, f"return !!document.querySelector('{B}[data-act=scan]') && !window.__mace.doc().batch.scanning", 120)
    js(drv, f"const s = window.__mace.doc().batch; s.filter = 'cif'; s.recursive = true; document.querySelector('{B}[data-act=scan]').click()")
    H.wait(drv, f"return document.querySelectorAll('{B}[data-part=rows] tbody tr').length === {n} && !window.__mace.doc().batch.scanning", 120)
    js(drv, f"document.querySelector('{B}[data-go=\"settings\"]').click()")
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=cry-form] .sf-field')", 300)
    js(drv, f"document.querySelector('{B}[data-go=\"preview\"]').click()")
    H.wait(drv, f"return document.querySelectorAll('{B}[data-part=plan] tbody tr').length === {n} && !window.__mace.doc().batch.planning", 900)


def heads(drv):
    return js(drv, f"return [...document.querySelectorAll('{B}[data-part=plan] thead th')].map((t) => t.textContent)")


def cells(drv):
    return js(drv, f"""return [...document.querySelectorAll('{B}[data-part=plan] tbody tr')].map((r) => [...r.children].map((c) => {{
        const i = c.querySelector('input'); return i ? i.value : c.textContent.trim().replace(/\\s+/g, ' '); }}))""")


def type_name(drv, rel, value):
    """A name typed in the Runs as cell and the cell left (its change event)."""
    js(drv, f"""const i = document.querySelector('{B}[data-part=plan] input[data-runs-as="{rel}"]'); i.focus(); i.value = arguments[0];
        i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}))""", value)


def test_the_preview_shows_runs_as_and_why(app):
    drv = fresh(app)
    preview(drv, "six", 6)
    assert heads(drv) == ["File", "Runs as", "Why", "Deck", "Status", "Changes vs default", ""]
    rows = {c[0]: c for c in cells(drv)}
    assert {k: c[1] for k, c in rows.items()} == RUNS_AS
    assert rows["six/slab/NiO.cif"][2] == "4 files are named NiO: each gets its folder"
    assert rows["six/hse/MgO.cif"][2] == "2 files are named MgO: each gets its folder"
    assert all(c[3].startswith(c[1] + "_") for c in rows.values()), rows


def test_a_batch_without_repeated_names_has_the_columns_it_had(app):
    drv = fresh(app)
    preview(drv, "plain", 2)
    assert heads(drv) == ["File", "Deck", "Status", "Changes vs default", ""]
    assert not js(drv, f"return document.querySelectorAll('{B}[data-runs-as]').length")


def test_a_typed_name_is_checked_and_the_decks_are_written_on_it(app):
    drv, root = fresh(app), app[1]
    preview(drv, "six", 6)
    type_name(drv, "six/slab/NiO.cif", "NiO_slab")
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=plan] input[aria-invalid=true]')", 60)
    said = js(drv, f"""const i = document.querySelector('{B}[data-part=plan] input[data-runs-as="six/slab/NiO.cif"]');
        return document.getElementById(i.getAttribute('aria-describedby')).textContent""")
    assert said == REFUSED
    nxt = js(drv, f"""const b = document.querySelector('{B}.bat-step [data-go="write"]');
        return [b.disabled, b.title, document.getElementById(b.getAttribute('aria-describedby')).textContent]""")
    assert nxt == [True, REFUSED, REFUSED], nxt
    type_name(drv, "six/slab/NiO.cif", "NiO-film")
    H.wait(drv, f"return !document.querySelector('{B}[data-part=plan] input[aria-invalid=true]') && !document.querySelector('{B}.bat-step [data-go=\"write\"]').disabled", 60)
    row = {c[0]: c for c in cells(drv)}["six/slab/NiO.cif"]
    assert row[1:3] == ["NiO-film", "named by you"] and row[3].startswith("NiO-film_"), row
    js(drv, f"document.querySelector('{B}.bat-step [data-go=\"write\"]').click()")
    el = drv.find_element("css selector", f"{B}[data-b=name]")
    el.clear()
    el.send_keys("batch_film")
    js(drv, f"document.querySelector('{B}[data-act=write]').click()")
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=commands]')", 600)
    decks = sorted(p.name for p in (root / "six" / "batch_film" / "decks").glob("*.d12"))
    assert len(decks) == 6 and any(d.startswith("NiO-film_") for d in decks), decks


def test_row_buttons_inside_the_pane_with_the_inspector_open(app):
    drv = fresh(app, 1280, 800)
    if not js(drv, "const i = document.querySelector('.inspector'); return !!i && i.getBoundingClientRect().width > 0"):
        js(drv, "window.__mace.run('view.inspector')")
    assert js(drv, "return document.querySelector('.inspector').getBoundingClientRect().width") > 0
    preview(drv, "six", 6)
    box = js(drv, f"""const host = document.querySelector('{B.strip()}'), r = host.getBoundingClientRect();
        return {{pane: [r.left, r.right], wide: host.scrollWidth > host.clientWidth + 1,
                 buttons: [...host.querySelectorAll('[data-part=plan] tbody button')].map((b) => {{ const q = b.getBoundingClientRect(); return [q.left, q.right]; }})}}""")
    assert len(box["buttons"]) == 18 and not box["wide"], box
    assert all(box["pane"][0] <= x0 and x1 <= box["pane"][1] for x0, x1 in box["buttons"]), box
    assert {c[5] for c in cells(drv)} == {"same as the default deck"}


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_preview_passes_axe_and_the_contrast_sweep(app, theme):
    from test_a11y_e2e import _axe
    from test_uxr2_SF3a_batch_e2e import CONTRAST
    drv = fresh(app)
    js(drv, "window.__mace.settings.set('theme', arguments[0])", theme)
    preview(drv, "six", 6)
    type_name(drv, "six/slab/NiO.cif", "NiO_slab")
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=plan] input[aria-invalid=true]')", 60)
    assert js(drv, CONTRAST, "#batch-host") == []
    assert _axe(drv, f"names-batch-{theme}", [["#batch-host"]]) == []


def test_no_color_literal_in_the_batch_pane():
    text = (H.REPO_ROOT / "mace" / "gui" / "static" / "js" / "batch" / "panel.js").read_text()
    found = re.findall(r"#[0-9a-fA-F]{3,8}\b(?![\w-])|\brgba?\(|\bhsla?\(", text)
    assert found == [], found
