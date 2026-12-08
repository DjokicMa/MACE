"""U-207 (UXR-G3 G3-34): Settings › Viewport's rows sit under sub-headings, in Firefox and Chromium: Atoms and bonds,
Labels, Camera and mouse, Polyhedra, Range, Lighting, Style, Cartoon, Volumes, Pores, in this order; Cartoon, Volumes
and Pores start folded; each group keeps its rows in the schema's order; a group folded or unfolded by hand stays so
when Settings opens again (in this browser, not a setting); a search unfolds every group that holds a match."""
import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

HEADINGS = ["Atoms and bonds", "Labels", "Camera and mouse", "Polyhedra", "Range", "Lighting", "Style", "Cartoon", "Volumes", "Pores"]
GROUPS = """return [...document.querySelectorAll('#settings .set-pane details.set-group')].map((d) => [d.querySelector('summary h4.set-sub').textContent,
  d.open, [...d.querySelectorAll('[data-row]')].map((r) => r.dataset.row)])"""


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2q_groups_{request.param}"), request.param)
    try:
        yield a
    finally:
        G.stop(a)


def test_viewport_rows_under_their_headings_in_schema_order(app):
    drv = app.drv
    drv.execute_script("try { localStorage.removeItem('mace.gui.settings.groups'); } catch (e) {}")
    d = G.dump(drv)
    G.open_settings(drv, "viewport")
    groups = drv.execute_script(GROUPS)
    assert [g[0] for g in groups] == HEADINGS, groups
    assert [g[1] for g in groups] == [True] * 7 + [False] * 3, groups
    viewport = [r for r in d["schema"] if r[1] == "viewport" and not r[5]]
    assert all(r[6] for r in viewport), [r[0] for r in viewport if not r[6]]
    drawn = [k for g in groups for k in g[2]]
    assert sorted(drawn) == sorted(r[0] for r in viewport), drawn
    order = [r[0] for r in viewport]
    for _, _, keys in groups:
        assert keys == sorted(keys, key=order.index), keys
    # a folded group's rows are there, out of sight
    # (a closed details element hides its content without taking its boxes away: checkVisibility says what is seen)
    seen = drv.execute_script("return document.querySelector(\"#settings [data-row='cartoon.shape']\").checkVisibility()")
    assert seen is False, seen
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


def test_a_group_folded_by_hand_stays_folded(app):
    drv = app.drv
    drv.execute_script("try { localStorage.removeItem('mace.gui.settings.groups'); } catch (e) {}")
    G.open_settings(drv, "viewport")
    drv.find_element("css selector", "#settings details[data-group=atoms] > summary").click()
    drv.find_element("css selector", "#settings details[data-group=pores] > summary").click()
    H.wait(drv, "return !document.querySelector('#settings details[data-group=atoms]').open && document.querySelector('#settings details[data-group=pores]').open", 5)
    G.open_settings(drv, "viewport")
    opened = {g[0]: g[1] for g in drv.execute_script(GROUPS)}
    assert opened["Atoms and bonds"] is False and opened["Pores"] is True and opened["Cartoon"] is False, opened
    drv.execute_script("try { localStorage.removeItem('mace.gui.settings.groups'); } catch (e) {}"
                       "document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


def test_a_search_unfolds_the_groups_with_a_match(app):
    drv = app.drv
    drv.execute_script("try { localStorage.removeItem('mace.gui.settings.groups'); } catch (e) {}")
    G.open_settings(drv)
    drv.find_element("id", "set-search").send_keys("cartoon")
    H.wait(drv, "return !!document.querySelector(\"#settings [data-row='cartoon.shape']\")", 10)
    groups = drv.execute_script(GROUPS)
    assert groups and all(g[1] for g in groups), groups
    assert "Cartoon" in [g[0] for g in groups], groups
    seen = drv.execute_script("return document.querySelector(\"#settings [data-row='cartoon.shape']\").checkVisibility()")
    assert seen is True, seen
    # the search's unfolding is not kept
    drv.find_element("id", "set-search").clear()
    drv.execute_script("document.querySelector('#set-search').dispatchEvent(new Event('input'))")
    G.open_settings(drv, "viewport")
    opened = {g[0]: g[1] for g in drv.execute_script(GROUPS)}
    assert opened["Cartoon"] is False, opened
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    assert not H.errors(drv), H.errors(drv)
