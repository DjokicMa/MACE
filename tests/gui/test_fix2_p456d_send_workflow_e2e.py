"""F456-123 in Firefox and Chromium: the Builder's Send to Workflow on a screen of 2D candidates. The funnel writes
``<base>/inputs/*.cif`` and ``<base>/workflow_spec.json`` whose first step carries the structures' dimensionality as
its one override (``steps.OPT_1.overrides.dimensionality`` = SLAB, PB-D2; ``mace.builder.funnel`` module doc). New
Workflow opens on the written spec, so the draft it sends to the server keeps that override, and it runs where New
Workflow on those CIFs runs today: the structures' folder ``<base>/inputs`` (``workflow_build.Inputs.folder``).

Expected values: the spec file the funnel wrote (read here) and the fake screen run of ``tests/test_bld_funnel.py``."""
import json
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

import test_bld_funnel as F  # noqa: E402
from test_bld_screen_e2e import CLEAR, DLG, _chromium_or_skip, _extra, js, opened, set_field  # noqa: E402


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bldsend")
    root, xdg = tmp / "proj", tmp / "xdg"
    root.mkdir()
    job = F.make_job(root, 2, "slab2")
    mlip = F.fake_mlip(job)
    proc, base, _ = H.start_server(root, xdg, **_extra())
    yield {"base": base, "root": root, "mlip": mlip.relative_to(root).as_posix()}
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def drv(request, served):
    d = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    d.__name = request.param
    try:
        H.load(d, served["base"])
        d.execute_script(CLEAR)
        U.reset(d)
        H.wait(d, "return window.__mace.commands.some((c) => c.id === 'build.screen.rank')", 60)
        yield d
    finally:
        d.quit()


def test_send_to_workflow_keeps_the_override_and_the_folder(drv, served):
    drv.execute_script("window.__mace.run('build.screen.rank')")
    opened(drv, "screen.rank")
    set_field(drv, "screen.rank", "rank.screen", served["mlip"])
    set_field(drv, "screen.rank", "rank.top_k", 3)
    js(drv, "screen.rank", "d.querySelector('[data-act=run]').click()")
    H.wait(drv, f"const d = {DLG}; return d && /^Result/.test((d.querySelector('.bsc-h') || {{}}).textContent || '')", 90,
           "builder-screen.rank")
    js(drv, "screen.rank", "d.querySelector('[data-view=send]').click()")
    sent = H.wait(drv, f"const d = {DLG}; return d && d.dataset.sent", 90, "builder-screen.rank")
    spec = json.loads((served["root"] / sent / "workflow_spec.json").read_text())
    want = spec["steps"]["OPT_1"]["overrides"]["dimensionality"]
    assert want == "SLAB", spec
    H.wait(drv, "const d = document.getElementById('wfb-dialog'); return !!(d && d.open)", 60)
    H.wait(drv, "const b = window.__maceWfBuilder; return b && b.state().inputs && b.state().targets.length === 3", 120)
    st = drv.execute_script("const s = window.__maceWfBuilder.state(); return {targets: s.targets, folder: s.inputs.folder_rel}")
    cifs = sorted(p.relative_to(served["root"]).as_posix() for p in (served["root"] / sent / "inputs").glob("*.cif"))
    assert sorted(st["targets"]) == cifs and st["folder"] == f"{sent}/inputs", st
    draft = drv.execute_script("return window.__maceWfBuilder.draft()")
    first = ((draft.get("steps") or {}).get("OPT_1") or {})
    assert ((first.get("kept") or {}).get("entry") or {}).get("overrides") == {"dimensionality": want}, draft
    U.shot(drv, f"send_workflow_slab_{drv.__name}")
    drv.execute_script("document.getElementById('wfb-dialog').querySelector('[data-close]').click()")
    U.no_errors(drv)
