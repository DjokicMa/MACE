"""The bottom panel at 1280x800 with the Explorer and the Inspector open (FIX-P1, the 1280 layout): opening Jobs
from the Welcome page brings its tab into the strip's view, a mouse wheel over the strip scrolls it sideways, and
the Jobs table (a running and a held SLURM job) fits the center's width with every column and action in sight.

Sources of the expected values (V2): the jobs are fake SLURM records (``tests/fake_slurm.py``: a RUNNING job and a
PENDING one held by its user, ``JobHeldUser``), the 1280x800 window is the size the layout contract names; the
columns are the Jobs table's own header cells.
"""
import os

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
ROWS = "return document.querySelectorAll('.bottom-pane.jobs tr[data-id]').length"


@pytest.fixture
def jobs_app(tmp_path):
    pytest.importorskip("selenium.webdriver")
    from fake_slurm import FakeSlurm
    root = tmp_path / "proj"
    (root / "jobs").mkdir(parents=True)
    fake = FakeSlurm(tmp_path / "fs")
    user = os.environ.get("USER") or "wsuser"
    fake.add_record(id="5001", name="diamond_opt", state="RUNNING", user=user, workdir=str(root / "jobs"))
    fake.add_record(id="5002", name="graphene_sp", state="PENDING", reason="JobHeldUser", user=user,
                    workdir=str(root / "jobs"))
    env = {"PATH": os.pathsep.join([str(fake.bindir), os.environ.get("PATH", "")]), "MACE_GUI_NO_WARMUP": "1",
           "MACE_SITE_CONFIG": str(tmp_path / "site.toml"), "MACE_GUI_TEST_HOOKS": "1",
           **{k: fake.env[k] for k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG")}}
    proc, base, _ = H.start_server(root, tmp_path / "xdg", **env)
    drv = None
    try:
        drv = H.firefox(1280, 800)
        H.load(drv, base)
        yield drv
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=30)


def _rect(drv, sel):
    return drv.execute_script("const b = document.querySelector(arguments[0]).getBoundingClientRect();"
                              "return [b.left, b.right];", sel)


def test_jobs_at_1280_shows_its_tab_and_every_column(jobs_app):
    drv = jobs_app
    drv.execute_script("window.__mace.run('view.jobs')")
    H.wait(drv, ROWS + " >= 2", 40)
    assert drv.execute_script("return !!document.querySelector('#inspector') && "
                              "document.querySelector('#inspector').getBoundingClientRect().width > 0")
    H.wait(drv, """const s = document.getElementById('bottom-tabs').getBoundingClientRect(),
        a = document.querySelector('.bottom-tab.active').getBoundingClientRect();
        return a.left >= s.left - 1 && a.right <= s.right + 1""", 10)
    body = drv.execute_script("const b = document.getElementById('bottom-body'); return [b.scrollWidth, b.clientWidth]")
    assert body[0] <= body[1], f"the Jobs pane scrolls sideways at 1280: {body}"
    heads = drv.execute_script("return [...document.querySelectorAll('.bottom-pane.jobs .jobs-table thead th')]"
                               ".map((x) => x.textContent)")
    assert "Elapsed / Limit" in heads and "Reason or Node" in heads and "Tracked" in heads, heads
    # no column sits under the pinned action column, and the held badge is whole
    act = drv.execute_script("return document.querySelector('.bottom-pane.jobs tr[data-id] td:last-child')"
                             ".getBoundingClientRect().left")
    prev = drv.execute_script("const c = document.querySelector('.bottom-pane.jobs tr[data-id] td:last-child')"
                              ".previousElementSibling; return c.getBoundingClientRect().right")
    assert prev <= act + 1, (prev, act)
    held = drv.execute_script("const r = [...document.querySelectorAll('.bottom-pane.jobs tr[data-id]')].find("
                              "(x) => x.textContent.includes('graphene_sp')); const c = [...r.cells].find("
                              "(x) => x.textContent.includes('PENDING')); return [c.scrollWidth, c.clientWidth]")
    assert held[0] <= held[1], held


def test_the_wheel_scrolls_the_tab_strip_when_it_overflows(jobs_app):
    drv = jobs_app
    drv.execute_script("window.__mace.run('view.jobs')")
    H.wait(drv, ROWS + " >= 2", 40)
    s = drv.execute_script("const s = document.getElementById('bottom-tabs'); return [s.scrollWidth, s.clientWidth]")
    if s[0] <= s[1]:
        pytest.skip(f"the strip fits at this width: {s}")
    drv.execute_script("const s = document.getElementById('bottom-tabs'); s.scrollLeft = 0;"
                       "s.dispatchEvent(new WheelEvent('wheel', {deltaY: 120, bubbles: true, cancelable: true}))")
    H.wait(drv, "return document.getElementById('bottom-tabs').scrollLeft > 0", 10)


def test_a_tab_chosen_from_all_tabs_comes_into_view(jobs_app):
    """U-171: the strip's "⋯" (All tabs) lists every tab; one the strip had scrolled out of view, chosen there, is shown
    and its button is inside the strip's visible box."""
    drv = jobs_app
    drv.execute_script("window.__mace.run('view.jobs')")
    H.wait(drv, ROWS + " >= 2", 40)
    drv.execute_script("const s = document.getElementById('bottom-tabs'); s.scrollLeft = 0;"
                       "document.querySelector('.bottom-tab[data-bottom=\"atoms\"]').click()")
    hidden = drv.execute_script("const s = document.getElementById('bottom-tabs').getBoundingClientRect();"
                                "return [...document.querySelectorAll('.bottom-tab')].filter((t) => !t.hidden && t.getBoundingClientRect().right > s.right + 1)"
                                ".map((t) => [t.dataset.bottom, t.textContent.trim()])")
    if not hidden:
        pytest.skip("every tab is in view at this width")
    key, name = hidden[-1]
    H.wait(drv, "const b = document.querySelector('#bottom .bottom-more'); return !!b && b.offsetParent !== null", 10)
    drv.execute_script("document.querySelector('#bottom .bottom-more').click()")
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"All tabs\"]')", 10)
    drv.execute_script("[...document.querySelectorAll('.menu[aria-label=\"All tabs\"] .menu-item')]"
                       ".find((b) => b.textContent.trim() === arguments[0]).click()", name)
    H.wait(drv, f"return document.querySelector('.bottom-tab[data-bottom=\"{key}\"]').classList.contains('active')", 10)
    H.wait(drv, f"const t = document.querySelector('.bottom-tab[data-bottom=\"{key}\"]').getBoundingClientRect(),"
                " s = document.getElementById('bottom-tabs').getBoundingClientRect(); return t.left >= s.left - 1 && t.right <= s.right + 1", 10)
