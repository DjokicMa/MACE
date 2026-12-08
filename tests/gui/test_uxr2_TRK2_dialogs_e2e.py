"""Submit and Run on This Node record by default (Marcus, round 227 item 1; round 247 item 7: two boxes), through the
real `mace gui` with the fake SLURM (tests/fake_slurm.py) in Firefox, and in Chromium with MACE_GUI_BROWSER=chromium.

* Both dialogs have "Record in materials.db", ticked (cleared: --no-track); Submit also has "Let the queue manager
  resubmit failed jobs", cleared (ticked: --track), with its tooltip and accessible description.
* A remembered `track` (the one box before) is read no more and never written again.
* The command the preview lists for each box state; a workflow ticks and grays the second box; the scratch choices
  are disabled only with the second box.
* The contrast sweep and axe on both dialogs in Light and Dark; no color literal in the dialog's script.
"""
import re

import pytest

import guiharness as H
import p4util as U
import submit_util as SU

pytestmark = pytest.mark.gui

MANAGED_TIP = ("The queue manager writes the job script and resubmits a failed job. Scratch choices are not "
               "available with it.")
WORKFLOW_QUEUED = "A workflow runs its steps through the queue manager."
MANAGED_RECORDS = "The queue manager records every job it submits."


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    pytest.importorskip("selenium.webdriver")
    tmp = tmp_path_factory.mktemp("trk2e2e")
    root = tmp / "proj"
    for folder, name, text in (("decks", "a", SU.SP_D12), ("wf", "o", SU.OPT_D12)):
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / f"{name}.d12").write_text(text)
    fake = SU.FakeSlurm(tmp / "fs", {"sacct": {}})
    env = SU.fake_env(fake, tmp)
    env.pop("XDG_CACHE_HOME")
    env.update(MACE_SITE_CONFIG=str(tmp / "site.toml"), MACE_VERSION_PROBE="0")
    a = U.start_app(tmp, root=root, **env)
    try:
        yield a, fake
    finally:
        U.stop_app(a)


@pytest.fixture
def drv(app):
    (a, fake) = app
    d = a[0]
    U.reset(d)
    d.execute_script("window.__mace.settings.set('theme', 'light')")
    d.execute_script("window.__mace.profile.remember('submitLast', {})")
    fake.log_file.write_text("")
    yield d
    d.execute_script("const x = document.getElementById('submit-dialog'); if (x && x.open) x.close()")
    assert not [c for c in fake.calls() if c["tool"] == "sbatch"]          # nothing was ever submitted


READY = ("const d = document.querySelector('#submit-dialog[open]'); return !!d && !!d.querySelector('[data-part=command]')"
         " && !d.querySelector('[data-part=previewing]')")


def _open(drv, target):
    drv.execute_script("document.getElementById('submit-dialog')?.remove()")
    drv.execute_script("window.__mace.run('calc.submit', {paths: [arguments[0]]})", target)
    H.wait(drv, READY, 120)


def _to(drv, where):
    drv.execute_script(f"document.querySelector('#submit-dialog input[name=sub-where][value={where}]').click()")
    H.wait(drv, READY, 120)


def _command(drv, want, timeout=60):
    """Wait until the preview's command is ``want`` (a string, or a compiled pattern), and return it."""
    pat = want.pattern if isinstance(want, re.Pattern) else re.escape(want)
    return H.wait(drv, "const d = document.querySelector('#submit-dialog[open]'); const c = d && d.querySelector('[data-part=command]');"
                       " if (!c || d.querySelector('[data-part=previewing]')) return null;"
                       " return new RegExp('^(?:' + arguments[0] + ')$').test(c.textContent) ? c.textContent : null", timeout, pat)


def _click(drv, key):
    drv.execute_script(f"document.querySelector('#submit-dialog [data-o={key}]').click()")


BOXES = """const d = document.querySelector('#submit-dialog'), body = d.querySelector('.dlg-body').getBoundingClientRect();
  const one = (k) => { const i = d.querySelector(`[data-o=${k}]`); if (!i) return null; const l = i.closest('label');
    const id = i.getAttribute('aria-describedby'), r = l.getBoundingClientRect();
    return {checked: i.checked, disabled: i.disabled, value: i.value, label: l.textContent.replace(/\\s+/g, ' ').trim(),
            title: l.title || i.title, described: id && document.getElementById(id) ? document.getElementById(id).textContent : null,
            cut: l.scrollWidth > l.clientWidth + 1 || r.right > body.right + 1 || r.left < body.left - 1}; };
  return {record: one('record'), managed: one('managed'), scratch: one('scratch'), no_scratch: one('no_scratch'),
          text: d.querySelector('.dlg-body').innerText}"""


def _boxes(drv):
    return drv.execute_script(BOXES)


def test_both_dialogs_show_the_boxes_as_designed(drv):
    _open(drv, "decks/a.d12")
    _command(drv, "cd decks && mace submit a.d12")
    b = _boxes(drv)
    # base: one box "Track in materials.db (enables mace status)", cleared
    assert b["record"] and b["record"]["label"] == "Record in materials.db", b
    assert b["record"]["checked"] and not b["record"]["disabled"] and not b["record"]["cut"], b
    assert b["managed"]["label"] == "Let the queue manager resubmit failed jobs", b
    assert not b["managed"]["checked"] and not b["managed"]["disabled"] and not b["managed"]["cut"], b
    assert b["managed"]["title"] == MANAGED_TIP and b["managed"]["described"] == MANAGED_TIP, b
    assert "Track in materials.db" not in b["text"]
    _to(drv, "local")
    _command(drv, re.compile(r"cd decks && mace run -n \d+ a\.d12"))
    b = _boxes(drv)
    assert b["record"]["label"] == "Record in materials.db" and b["record"]["checked"], b
    assert not b["record"]["disabled"] and not b["record"]["cut"], b
    assert b["managed"] is None and "Track in materials.db" not in b["text"], b


def test_a_remembered_track_is_read_no_more(drv):
    drv.execute_script("window.__mace.profile.remember('submitLast', {slurm: {track: false, walltime: '0:30:00'},"
                       " local: {track: false}})")
    _open(drv, "decks/a.d12")
    # the other remembered options stay; a cleared old box does not clear Record
    _command(drv, "cd decks && mace submit --walltime 0:30:00 a.d12")
    b = _boxes(drv)
    assert b["record"]["checked"] and not b["managed"]["checked"], b
    _to(drv, "local")
    _command(drv, re.compile(r"cd decks && mace run -n \d+ a\.d12"))
    assert _boxes(drv)["record"]["checked"]
    # a ticked old box is not the queue manager's resubmission
    drv.execute_script("window.__mace.profile.remember('submitLast', {slurm: {track: true}, local: {track: true}})")
    _open(drv, "decks/a.d12")
    _command(drv, "cd decks && mace submit a.d12")
    b = _boxes(drv)
    assert b["record"]["checked"] and not b["managed"]["checked"], b
    # and is never written again, for either route
    drv.execute_script("const w = document.querySelector('#submit-dialog [data-o=walltime]'); w.value = '1:00:00';"
                       " w.dispatchEvent(new Event('input', {bubbles: true}))")
    _command(drv, "cd decks && mace submit --walltime 1:00:00 a.d12")
    last = drv.execute_script("return window.__mace.profile.memory('submitLast')")
    assert "track" not in last["slurm"] and "track" not in last.get("local", {}), last
    assert last["slurm"]["record"] is True and last["slurm"]["managed"] is False, last


def test_the_commands_of_each_box_state(drv):
    _open(drv, "decks/a.d12")
    _command(drv, "cd decks && mace submit a.d12")                       # Record ticked: the default route
    _click(drv, "record")
    _command(drv, "cd decks && mace submit --no-track a.d12")            # cleared
    _click(drv, "record")
    _command(drv, "cd decks && mace submit a.d12")
    _click(drv, "managed")
    _command(drv, "cd decks && mace submit --track a.d12")               # the second box
    b = _boxes(drv)
    # the queue manager records every job: Record stays ticked, grayed, with its reason
    assert b["record"]["checked"] and b["record"]["disabled"], b
    assert b["record"]["title"] == MANAGED_RECORDS and b["record"]["described"] == MANAGED_RECORDS, b
    _click(drv, "managed")
    _command(drv, "cd decks && mace submit a.d12")
    _to(drv, "local")
    _command(drv, re.compile(r"cd decks && mace run -n \d+ a\.d12"))
    _click(drv, "record")
    _command(drv, re.compile(r"cd decks && mace run -n \d+ --no-track a\.d12"))


def test_a_workflow_ticks_and_grays_the_second_box(drv):
    _open(drv, "wf/o.d12")
    _command(drv, "cd wf && mace submit o.d12")
    drv.execute_script("const s = document.querySelector('#submit-dialog [data-o=progress]'); s.value = 'opt_sp';"
                       " s.dispatchEvent(new Event('change', {bubbles: true}))")
    _command(drv, "cd wf && mace submit --progress opt_sp o.d12")
    b = _boxes(drv)
    assert b["managed"]["checked"] and b["managed"]["disabled"], b
    assert b["managed"]["title"] == WORKFLOW_QUEUED and b["managed"]["described"] == WORKFLOW_QUEUED, b
    assert b["record"]["checked"] and b["record"]["disabled"], b
    assert b["scratch"]["disabled"] and b["no_scratch"]["disabled"], b
    drv.execute_script("const s = document.querySelector('#submit-dialog [data-o=progress]'); s.value = '';"
                       " s.dispatchEvent(new Event('change', {bubbles: true}))")
    _command(drv, "cd wf && mace submit o.d12")
    b = _boxes(drv)
    assert not b["managed"]["checked"] and not b["managed"]["disabled"] and b["managed"]["title"] == MANAGED_TIP, b


def test_the_scratch_choices_are_disabled_only_with_the_second_box(drv):
    _open(drv, "decks/a.d12")
    _command(drv, "cd decks && mace submit a.d12")
    b = _boxes(drv)
    assert not b["scratch"]["disabled"] and not b["no_scratch"]["disabled"], b
    drv.execute_script("const f = document.querySelector('#submit-dialog [data-o=scratch]'); f.value = '.mace_scratch';"
                       " f.dispatchEvent(new Event('input', {bubbles: true}))")
    _command(drv, "cd decks && mace submit --scratch .mace_scratch a.d12")
    _click(drv, "record")
    _command(drv, "cd decks && mace submit --no-track --scratch .mace_scratch a.d12")    # Record alone: enabled
    b = _boxes(drv)
    assert not b["scratch"]["disabled"] and not b["no_scratch"]["disabled"], b
    _click(drv, "record")
    _click(drv, "managed")
    # base: the CLI's refusal ("not applied to tracked submissions") and no Submit
    _command(drv, "cd decks && mace submit --track a.d12")
    b = _boxes(drv)
    assert b["scratch"]["disabled"] and b["scratch"]["value"] == "" and b["no_scratch"]["disabled"], b
    assert not b["no_scratch"]["checked"], b
    assert "not applied to tracked submissions" not in b["text"]
    H.wait(drv, "return !document.querySelector('#submit-dialog [data-act=submit]').disabled", 30)
    _click(drv, "managed")                                               # the typed directory comes back
    _command(drv, "cd decks && mace submit --scratch .mace_scratch a.d12")
    assert _boxes(drv)["scratch"]["value"] == ".mace_scratch"
    _to(drv, "local")
    _command(drv, re.compile(r"cd decks && mace run -n \d+ a\.d12"))
    b = _boxes(drv)
    assert not b["scratch"]["disabled"] and not b["no_scratch"]["disabled"], b


# the contrast sweep of the UI/UX audit, over the dialog (its form in tests/gui/test_uxr2_SF3a_batch_e2e.py)
CONTRAST = """const host = document.querySelector(arguments[0]); const out = [];
  const c = document.createElement('canvas'); c.width = c.height = 1; const g = c.getContext('2d', {willReadFrequently: true});
  const rgba = (css) => { g.clearRect(0, 0, 1, 1); g.fillStyle = '#000'; g.fillStyle = css; g.fillRect(0, 0, 1, 1); return [...g.getImageData(0, 0, 1, 1).data]; };
  const lum = (p) => { const f = (x) => { x /= 255; return x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(p[0]) + 0.7152 * f(p[1]) + 0.0722 * f(p[2]); };
  for (const e of host.querySelectorAll('*')) {
    if (!e.offsetParent || e.closest('[disabled], [aria-disabled=true], option')) continue;
    const own = [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim()); if (!own) continue;
    let b = e, bg = null;
    while (b) { const v = getComputedStyle(b).backgroundColor; const px = rgba(v); if (px[3] === 255 && v !== 'transparent') { bg = px; break; } b = b.parentElement; }
    bg = bg || [255, 255, 255, 255];
    const st = getComputedStyle(e), fg = rgba(st.color), a = lum(fg), z = lum(bg), r = (Math.max(a, z) + 0.05) / (Math.min(a, z) + 0.05);
    const large = parseFloat(st.fontSize) >= 24 || (parseFloat(st.fontSize) >= 18.66 && Number(st.fontWeight) >= 700);
    if (r < (large ? 3 : 4.5)) out.push([e.tagName, e.className, e.textContent.trim().slice(0, 40), Math.round(r * 100) / 100]);
  }
  return out"""


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_both_dialogs_pass_the_contrast_sweep_and_axe(drv, theme):
    from test_a11y_e2e import _axe
    drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
    _open(drv, "decks/a.d12")
    _command(drv, "cd decks && mace submit a.d12")
    _click(drv, "managed")                         # both reasons drawn: the second box's and Record's
    _command(drv, "cd decks && mace submit --track a.d12")
    assert drv.execute_script(CONTRAST, "#submit-dialog") == []
    assert _axe(drv, f"trk2-submit-{theme}", [["#submit-dialog"]]) == []
    _to(drv, "local")
    _command(drv, re.compile(r"cd decks && mace run -n \d+ a\.d12"))
    assert drv.execute_script(CONTRAST, "#submit-dialog") == []
    assert _axe(drv, f"trk2-local-{theme}", [["#submit-dialog"]]) == []


def test_no_color_literal_in_the_dialog_script():
    text = (H.REPO_ROOT / "mace" / "gui" / "static" / "js" / "lazy" / "submit_dialog.js").read_text()
    found = re.findall(r"#[0-9a-fA-F]{3,8}\b(?![\w-])|\brgba?\(|\bhsla?\(", text)
    assert found == [], found
