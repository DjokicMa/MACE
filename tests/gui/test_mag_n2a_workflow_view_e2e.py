"""The Workflows view of a workflow that runs several magnetic orderings of a structure (MAG-SPEC §11.6, §12.3
"Reusing ``frame_branch``"), in headless Firefox (and one case in Chromium) at 1280x800.

The status names each ordering's entry ``SP_1#AFM-2`` with ``"ordering": "AFM-2"`` beside ``"frame"``; the view names
it by its ordering: "SP (step 1), ordering AFM-2", the badge "AFM-2", "Orderings completed", "one entry per ordering",
the detail's row "Orderings" and "Select an ordering for its job and files", and never "frame". The workflow is the
CRYSTAL workflow of NiO with the rule "all" of ``tests/test_mag_m_branches.py``, run through ``mace_cli`` with the
fake SLURM and its single points ended through the job's completion step.

A sampled-frame workflow (``tests/test_status_codes.py``'s plan: MD -> SP with ``sample:3`` -> SP2) and a workflow
without branches read as before orderings were named: ``tests/data/ux/mag_n2a_workflow_dom.json`` holds the view's
detail and list entries as the page built them then, per browser (``MACE_UX_DOM_WRITE=1`` writes it into
``MACE_GUI_TABLE_OUT``).

MACE_MAG_N2A_SHOTS=<dir>: ``test_captures`` saves the orderings workflow's screens there at 1280x800 and 1920x1200 in
Light and Dark (``MACE_MAG_N2A_SHOTS_BROWSER``, Firefox by default).
"""
import json
import os
import re
import sys
from pathlib import Path

import pytest

import guiharness as H

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import test_status_codes as T  # noqa: E402

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

DOM = H.REPO_ROOT / "tests" / "data" / "ux" / "mag_n2a_workflow_dom.json"
WRITE = os.environ.get("MACE_UX_DOM_WRITE") == "1"
WID_PLAIN = "workflow_20261114_130000_beef"
IDS = ["FM", "AFM-1", "AFM-2"]
#: every text, title and accessible name in the view's detail
WORDS = """const r = document.querySelector('#workflow-host .wfv-detail'); if (!r) return null;
  const out = [r.innerText];
  for (const e of r.querySelectorAll('[title], [aria-label]'))
    out.push(e.getAttribute('title') || '', e.getAttribute('aria-label') || '');
  return out.join('\\n')"""


# --- the served folders -----------------------------------------------------------------------------------------------

def _no_queue(tmp_path):
    """No SLURM tools and no queue (as on a workstation, whatever machine runs the test): the view's notes are the
    same everywhere."""
    (tmp_path / "site.toml").write_text('[scheduler]\nbackend = "none"\n')
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "sh").symlink_to("/bin/sh")
    return {"PATH": str(tmp_path / "bin"), "MACE_LOCAL_QUEUE_DIR": "/dev/null/mace-local-queue",
            "MACE_SITE_CONFIG": str(tmp_path / "site.toml"), "MACE_HOSTNAME": "ws1.example.org",
            "MACE_SLURM_CONF_PATHS": "", "MACE_GUI_TEST_HOOKS": "1", "MACE_GUI_NO_WARMUP": "1"}


def _seed_without_orderings(root):
    """frames: MD -> SP (sample:3, the f100 frame failed) -> SP2 (f40 and f70 completed, f100 blocked); plain: OPT ->
    SP -> BAND of one structure, its SP failed. Nothing runs, so nothing in the view depends on the clock."""
    fr = root / "frames"
    fr.mkdir(parents=True)
    T.plan(fr, ["MD", "SP", "SP2"], {"MD": {"code": "lammps", "calculation_type": "MD"},
                                     "SP": {"code": "qe", "calculation_type": "SP", "frame_branches": True,
                                            "handoff": {"frame": "sample:3", "md_supercell": "use"}},
                                     "SP2": {"code": "qe", "calculation_type": "SP", "frame_branches": True}})
    rec = {"answers": {"md_supercell": "use"}, "not_carried": ["magnetic moments"]}
    rows = [T.row("md", "MD", code="lammps", workflow_calc_type="MD", workflow_step=1, step_number=1,
                  **T.md_settings())]
    rows += [T.edge("md", "SP", 2, frame=i, sampled="sample:3", branch=i, record=dict(rec, frame={"indices": [i]}),
                    status="failed" if i == 100 else "completed") for i in T.FRAMES]
    rows += [T.edge("sp_md_f40", "SP2", 3, branch=40, foreign=False),
             T.edge("sp_md_f70", "SP2", 3, branch=70, foreign=False)]
    T.database(fr, rows)
    pl = root / "plain"
    pl.mkdir()
    T.plan(pl, ["OPT", "SP", "BAND"], version=None, wid=WID_PLAIN)
    T.database(pl, [T.row("o1", "OPT", workflow_step=1, step_number=1),
                    T.row("s1", "SP", "failed", workflow_step=2, step_number=2, parent_calc_id="o1",
                          generated_from="o1")],
               wid=WID_PLAIN)


def _serve(tmp_path, root, browser, w=1280, h=800):
    proc, base, _ = H.start_server(root, tmp_path / "xdg", **_no_queue(tmp_path))
    drv = H.firefox(w, h) if browser == "firefox" else H.chromium(w, h)
    H.load(drv, base)
    return {"drv": drv, "proc": proc, "root": root, "browser": browser}


def _stop(app):
    try:
        app["drv"].quit()
    finally:
        app["proc"].terminate()
        app["proc"].wait(timeout=15)


def _orderings(tmp_path, browser, w=1280, h=800):
    """The CRYSTAL workflow of NiO with the rule "all", its three single points ended, served with its status."""
    pytest.importorskip("ase", reason="the CIF conversion reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the orderings are searched with spglib")
    from test_mag_m_branches import crystal, finish_crystal_sps
    from mace.workflow import status
    root = tmp_path / "m"
    wf = crystal(root)
    finish_crystal_sps(wf)
    st = status.workflow_status(wf.root, wf.wid, use_squeue=False)
    app = _serve(tmp_path, root, browser, w, h)
    app.update(key=f"wf::{wf.wid}", status=st)
    return app


@pytest.fixture(params=["firefox", "chromium"])
def orderings(request, tmp_path):
    a = _orderings(tmp_path, request.param)
    try:
        yield a
    except BaseException:
        H.save_failure(a["drv"], f"mag-n2a-{a['browser']}")
        raise
    finally:
        _stop(a)


@pytest.fixture
def orderings_ff(tmp_path):
    a = _orderings(tmp_path, "firefox")
    try:
        yield a
    except BaseException:
        H.save_failure(a["drv"], "mag-n2a-firefox")
        raise
    finally:
        _stop(a)


@pytest.fixture
def without(tmp_path):
    root = tmp_path / "proj"
    _seed_without_orderings(root)
    a = _serve(tmp_path, root, "firefox")
    try:
        yield a
    except BaseException:
        H.save_failure(a["drv"], "mag-n2a-firefox-dom")
        raise
    finally:
        _stop(a)


# --- helpers ----------------------------------------------------------------------------------------------------------

def _text(drv, css):
    return drv.execute_script(f"const e = document.querySelector({css!r}); "
                              "return e ? e.innerText.replace(/\\s+/g, ' ').trim() : null")


def _click(drv, css, timeout=30):
    el = H.wait(drv, f"const e = document.querySelector({css!r}); return e && !e.disabled ? e : null", timeout)
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", el)
    el.click()
    return el


def _open(drv, key, count):
    drv.execute_script("window.__mace.run('view.workflows')")
    H.wait(drv, f"return document.querySelectorAll('#workflow-host .wfv-item').length >= {count}", 60)
    _click(drv, f".wfv-item[data-key={key!r}]")
    H.wait(drv, f"const t = document.querySelector('.wfv-meta'); return t && t.innerText.includes({key.split('::')[1]!r})"
                " && document.querySelector('.wfv-grid .wfv-node')", 60)


def _select(drv, mid, step, heading=None):
    """Select an entry; wait for its detail (with ``heading``: for that heading)."""
    _click(drv, f".wfv-node[data-mid='{mid}'][data-step='{step}']")
    H.wait(drv, "const h = document.querySelector('.wfv-node-detail h3');"
                "return h && (arguments[0] === null || h.textContent === arguments[0])", 30, heading)


def _row(drv, label):
    """The step detail's value for ``label`` (its <th>), as text, or None."""
    return drv.execute_script("const th = [...document.querySelectorAll('.wfv-node-detail .wfv-kv th')]"
                              ".find((x) => x.textContent === arguments[0]);"
                              "return th ? th.nextElementSibling.innerText.replace(/\\s+/g, ' ').trim() : null", label)


def _theme(drv, t):
    drv.execute_script("window.__mace.settings.set('theme', arguments[0])", t)
    H.wait(drv, "return document.documentElement.dataset.theme === arguments[0]", 10, t)


def _sub(st, step):
    for n in next(m for m in st["materials"] if m["material_id"] == "NiO")["nodes"]:
        for f in n.get("frames") or []:
            if f["step"] == step:
                return f
    raise KeyError(step)


# --- a workflow of several orderings ----------------------------------------------------------------------------------

def test_the_orderings_are_named_as_orderings_never_frames(orderings):
    drv = orderings["drv"]
    _open(drv, orderings["key"], 1)
    # one entry per ordering under each step, its badge the ordering's id
    for step, name in (("SP_1", "SP (step 1)"), ("SP2_2", "SP2 (step 2)")):
        cell = f".wfv-cell-frames[data-step='{step}']"
        assert drv.execute_script(f"return [...document.querySelectorAll(\"{cell} .wfv-frames .wfv-node\")]"
                                  ".map((b) => b.dataset.step)") == [f"{step}#{o}" for o in IDS]
        assert drv.execute_script(f"return [...document.querySelectorAll(\"{cell} .wfv-frames .wfv-att\")]"
                                  ".map((b) => b.textContent)") == IDS
        label = drv.execute_script(f"return document.querySelector(\"{cell} .wfv-frames\").getAttribute('aria-label')")
        assert label == f"NiO, {name}: one entry per ordering", label
    assert drv.execute_script("return document.querySelector(\".wfv-cell-frames[data-step='SP_1'] > .wfv-node "
                              ".wfv-att\").title") == "Orderings completed"
    assert drv.execute_script("return document.querySelector(\".wfv-node[data-step='SP_1#AFM-2']\")"
                              ".getAttribute('aria-label')").startswith("NiO, SP (step 1), ordering AFM-2: ")
    words = [drv.execute_script(WORDS)]
    # the step's own entry: its count and the hint
    _select(drv, "NiO", "SP_1", "NiO · SP (step 1)")
    assert _row(drv, "Orderings") == "3 of 3 completed"
    assert _row(drv, "Frames") is None
    assert "Select an ordering for its job and files." in _text(drv, ".wfv-node-detail")
    words.append(drv.execute_script(WORDS))
    # a later step's ordering: built from the same ordering's first step
    _select(drv, "NiO", "SP2_2#AFM-2", "NiO · SP2 (step 2), ordering AFM-2")
    assert _row(drv, "Built from") == "SP (step 1), ordering AFM-2"
    words.append(drv.execute_script(WORDS))
    _select(drv, "NiO", "SP_1#AFM-1", "NiO · SP (step 1), ordering AFM-1")
    words.append(drv.execute_script(WORDS))
    text = "\n".join(words)
    assert "ordering" in text
    assert not re.search(r"frame", text, re.I), [line for line in text.splitlines() if re.search("frame", line, re.I)]
    assert H.errors(drv) == []


def test_an_ordering_shows_its_job_and_files_and_nothing_is_cut(orderings_ff):
    drv, root, st = orderings_ff["drv"], orderings_ff["root"], orderings_ff["status"]
    _open(drv, orderings_ff["key"], 1)
    _select(drv, "NiO", "SP_1#AFM-2", "NiO · SP (step 1), ordering AFM-2")
    sub = _sub(st, "SP_1#AFM-2")
    assert sub["ordering"] == "AFM-2" and sub["job_id"]
    assert _row(drv, "SLURM job").startswith(sub["job_id"])
    assert _row(drv, "Calculation") == sub["calc_id"]
    opens = drv.execute_script("return [...document.querySelectorAll('.wfv-node-detail [data-open]')]"
                               ".map((b) => [b.dataset.kind, b.dataset.open])")
    rel = lambda p: Path(p).relative_to(root).as_posix()  # noqa: E731
    assert opens[:2] == [["out", rel(sub["output_file"])], ["deck", rel(sub["input_file"])]], opens
    # nothing is cut at 1280x800: every entry's text fits its button, every badge its entry, the grid its frame
    cut = drv.execute_script("""const out = [];
      for (const b of document.querySelectorAll('.wfv-grid .wfv-node')) {
        const r = b.getBoundingClientRect();
        if (b.scrollWidth > b.clientWidth + 1) out.push(['node', b.dataset.step, b.scrollWidth, b.clientWidth]);
        for (const s of b.querySelectorAll('.wfv-att, .wfv-node-state > span')) {
          const q = s.getBoundingClientRect();
          if (q.right > r.right + 0.5 || q.left < r.left - 0.5 || s.scrollWidth > s.clientWidth + 1)
            out.push(['part', b.dataset.step, s.textContent]);
        }
      }
      const g = document.querySelector('.wfv-grid-wrap');
      if (g.scrollWidth > g.clientWidth + 1) out.push(['grid', g.scrollWidth, g.clientWidth]);
      return out""")
    assert cut == [], cut
    assert H.errors(drv) == []


# --- workflows without orderings read as before -----------------------------------------------------------------------

#: per workflow: the entries selected in turn (None: none), each the step detail's heading
SEEN = {
    "frames": (f"frames::{T.WID}", [None, ("dia", "SP_2", "dia · SP (step 2)"),
                                    ("dia", "SP_2#f70", "dia · SP (step 2), frame 70"),
                                    ("dia", "SP2_3#f100", "dia · SP2 (step 3), frame 100")]),
    "plain": (f"plain::{WID_PLAIN}", [None, ("dia", "SP_2", "dia · SP (step 2)")]),
}


def _norm(html, root=None):
    """The view as the comparison holds it: the static files' version in their paths (it changes with any static
    file) and the run's own folder left out."""
    html = re.sub(r"static/v-[0-9A-Za-z]+/", "static/v-X/", html or "")
    return html.replace(str(root), "ROOT") if root else html


def _dom(drv, root, name):
    key, picks = SEEN[name]
    _open(drv, key, 2)
    got = {"item": drv.execute_script(f"return document.querySelector(\".wfv-item[data-key='{key}']\").outerHTML")}
    for pick in picks:
        if pick is not None:
            _select(drv, *pick)
        got[pick[1] if pick else "detail"] = drv.execute_script(
            "return document.querySelector('#workflow-host .wfv-detail').outerHTML")
    return {k: _norm(v, root) for k, v in got.items()}


def _same(got, want, key):
    if got == want:
        return
    i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
    raise AssertionError(f"{key} differs at {i}: {got[max(0, i - 150):i + 150]!r} != {want[max(0, i - 150):i + 150]!r}")


def _check(app, name):
    got = _dom(app["drv"], app["root"], name)
    if WRITE:
        out = Path(os.environ["MACE_GUI_TABLE_OUT"]) / DOM.name
        old = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        old.setdefault(app["browser"], {})[name] = got
        out.write_text(json.dumps(old, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        return
    want = json.loads(DOM.read_text(encoding="utf-8"))[app["browser"]][name]
    assert sorted(got) == sorted(want)
    for k in want:
        _same(got[k], _norm(want[k]), f"{name} {k}")
    assert H.errors(app["drv"]) == []


def test_a_sampled_frame_workflow_reads_as_before(without):
    _check(without, "frames")


def test_a_workflow_without_branches_reads_as_before(without):
    _check(without, "plain")


# --- captures ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("size", [(1280, 800), (1920, 1200)])
def test_captures(tmp_path, size):
    out = os.environ.get("MACE_MAG_N2A_SHOTS")
    if not out:
        pytest.skip("MACE_MAG_N2A_SHOTS not set")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    browser = os.environ.get("MACE_MAG_N2A_SHOTS_BROWSER", "firefox")
    a = _orderings(tmp_path, browser, *size)
    try:
        drv = a["drv"]
        for theme in ("light", "dark"):
            _theme(drv, theme)
            _open(drv, a["key"], 1)
            for name, pick in (("grid", None), ("step", ("NiO", "SP_1")), ("ordering", ("NiO", "SP_1#AFM-2"))):
                if pick is not None:
                    _select(drv, *pick)
                    drv.execute_script("document.querySelector('.wfv-node-detail').scrollIntoView({block: 'start'})")
                drv.save_screenshot(str(out / f"{name}-{size[0]}x{size[1]}-{theme}-{browser}.png"))
    finally:
        _stop(a)
