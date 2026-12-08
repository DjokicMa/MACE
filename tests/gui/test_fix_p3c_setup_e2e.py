"""Quantum ESPRESSO setup in the browser (REVIEW-P3-C C-9, C-19; CODE-BATCH's two open items), through the real
`mace gui` with the fake SLURM on its PATH; Firefox, and Chromium when ``MACE_GUI_BROWSER`` names it.

- A ``.mcif`` has one kind mark, "MCIF" in the CIF chip's color, in its tab, Open Editors, Recent and Setup's
  STRUCTURE row (shell.js ``KIND_LABEL``, as a ``.cif`` has "CIF").
- A spin lock with site moments: Preview and Write Input are refused with INPUT_PW's NOTE 2, the CLI's text.
- Batch Setup of another code: once the code is known the tab and the window title read "Batch: <folder> ·
  Quantum ESPRESSO"; Submit… on the written inputs records the job ids in the batch's ``batch.json`` (``job_ids``, as
  a CRYSTAL batch's), so the folder's earlier-batch rows read "submitted: <id>"."""
import json
import os
import shutil

import pytest

import guiharness as H
import p4util as U
import submit_util as SU

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

REPO = H.REPO_ROOT
MCIF = REPO / "tests" / "data" / "mcif"
SUITE = REPO / "examples" / "suite"
NOTE_2 = "if you fix the magnetization with tot_magnetization, do not specify starting_magnetization"
B = "#batch-host "


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from test_submitqe_template import FIXTURE_SITE
    tmp = tmp_path_factory.mktemp("fix_p3c")
    site = tmp / "site.toml"
    site.write_text(FIXTURE_SITE, encoding="utf-8")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    fake = SU.FakeSlurm(tmp / "fs", {"sacct": {}})
    env = SU.fake_env(fake, tmp)
    env.pop("XDG_CACHE_HOME")
    env.update(MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo), MACE_VERSION_PROBE="0")
    a = U.start_app(tmp, width=1400, height=1000, **env)
    (a[2] / "mcifs").mkdir()
    for name in ("NiO_afm.cif", "NiO_afm_R-3m.mcif"):
        shutil.copyfile(MCIF / name, a[2] / name)
        shutil.copyfile(MCIF / name, a[2] / "mcifs" / name)
    (a[2] / "bcifs").mkdir()
    for p in (SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif",
              SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"):
        shutil.copyfile(p, a[2] / "bcifs" / p.name)
    try:
        for name in ("NiO_afm.cif", "NiO_afm_R-3m.mcif", "bcifs/diamond_opt.cif", "bcifs/hBN.cif"):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, name)
        yield a, fake
    finally:
        U.stop_app(a)
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


CHIP_COLOR = """const probe = document.createElement('span'); probe.className = 'kb cif'; document.body.appendChild(probe);
    const c = getComputedStyle(probe).backgroundColor; probe.remove(); return c;"""


def _chips(drv, css):
    return drv.execute_script("""return [...document.querySelectorAll(arguments[0])].map((k) =>
        [k.textContent.trim(), k.className, getComputedStyle(k).backgroundColor])""", css)


def test_an_mcif_has_the_mcif_chip_in_its_tab_open_editors_recent_and_setup(app):
    (drv, base, root, *_), fake = app
    U.reset(drv, 1400, 1000)
    U.open_doc(drv, "NiO_afm_R-3m.mcif")
    cif = drv.execute_script(CHIP_COLOR)
    want = ["MCIF", "kb mcif", cif]
    tab = _chips(drv, "#doc-tabs .doc-tab.active .kb")
    assert tab == [want], tab
    H.wait(drv, "return [...document.querySelectorAll('#editors-rows .file.active .kb')].length === 1", 15)
    assert _chips(drv, "#editors-rows .file.active .kb") == [want]
    H.wait(drv, "return !!document.querySelector('.recent-row[data-recent=\"NiO_afm_R-3m.mcif\"] .kb')", 30)
    recent = _chips(drv, '.recent-row[data-recent="NiO_afm_R-3m.mcif"] .kb')     # the Explorer's and the welcome's
    assert recent and all(r == want for r in recent), recent
    from test_setup_code_switch import code_pane
    code_pane(drv, "NiO_afm_R-3m.mcif", calc_type="SP")
    src = _chips(drv, "#inspector .su-src .kb")
    assert src and src[0] == want, src
    U.no_errors(drv)


def _write(base, values, path, preview):
    st, _, r = U.req(base, "api/setup/code/write", {"selection": {"code": "qe", "calc_type": "SP"}, "values": values,
                                                    "path": path, "wait": 120, "layout": "beside", "overwrite": True,
                                                    "preview": preview}, timeout=300)
    if st == 202:
        got = H._poll(lambda: (lambda s: (s[0], s[2]) if s[0] != 409 else None)(
            U.req(base, "api/tasks/%s/result" % r["task"]["id"])), 300)
        assert got, "the task did not end"
        st, r = got
    return st, r


@pytest.mark.parametrize("preview", [True, False])
def test_a_spin_lock_with_site_moments_is_refused_on_preview_and_write(app, preview):
    (drv, base, root, *_), fake = app
    before = sorted(p.name for p in root.iterdir())
    st, r = _write(base, {"spin.lock": 0, "qe.starting_magnetization": {"Ni1": 0.6, "Ni2": -0.6}}, "NiO_afm.cif",
                   preview)
    assert st == 200 and r["code"] == 2, r
    assert NOTE_2 in r["refused"] and "drop one" in r["refused"], r["refused"]
    assert sorted(p.name for p in root.iterdir()) == before


def _batch_of_qe(drv):
    from test_setup_code_switch import code_pane
    code_pane(drv, "bcifs/diamond_opt.cif", calc_type="SP")
    drv.find_element("css selector", "#inspector .su-code-foot [data-cs=batch]").click()
    H.wait(drv, f"return document.querySelectorAll('{B}[data-part=rows] tbody tr').length === 2", 120)


def test_the_batch_tab_and_window_title_name_the_code_once_it_is_chosen(app):
    (drv, base, root, *_), fake = app
    U.reset(drv, 1400, 1000)
    _batch_of_qe(drv)
    want = "Batch: bcifs · Quantum ESPRESSO"
    got = drv.execute_script("""const d = document.querySelector('#doc-tabs .doc-tab.active');
        const row = document.querySelector('#editors-rows .file.active');
        return [d.querySelector('.t').textContent, document.title, document.querySelector('#win-title').textContent,
                row ? row.getAttribute('title') + ' | ' + row.textContent.replace(row.querySelector('.kb').textContent, '') : '']""")
    assert got[0] == want and got[1].startswith(want + " — ") and got[2].startswith(want + "  ·  "), got
    assert want in got[3], got                                      # Open Editors names the code with the tab
    U.no_errors(drv)


@pytest.mark.parametrize("code,listed", [("qe", ["mcifs/NiO_afm.cif", "mcifs/NiO_afm_R-3m.mcif"]),
                                         (None, ["mcifs/NiO_afm.cif", "mcifs/NiO_afm_R-3m.mcif"])])
def test_another_codes_batch_lists_magnetic_cifs(app, code, listed):
    """Batch Setup's CIF list of another code takes ``.mcif`` as its ``mace convert --code --cif-dir`` does; a
    CRYSTAL batch's list takes it too."""
    (drv, base, root, *_), fake = app
    body = {"folder": "mcifs", "filter": "cif", "wait": 60, **({"code": code} if code else {})}
    st, _, r = U.req(base, "api/batch/scan", body, timeout=120)
    if st == 202:
        got = H._poll(lambda: (lambda s: s[2] if s[0] == 200 else None)(
            U.req(base, "api/tasks/%s/result" % r["task"]["id"])), 120)
        assert got, "the scan did not end"
        r = got
    assert [row["rel"] for row in r["rows"]] == listed, r["rows"]


def test_a_qe_batch_submit_records_its_job_ids(app):
    (drv, base, root, *_), fake = app
    U.reset(drv, 1400, 1000)
    fake.log_file.write_text("")
    _batch_of_qe(drv)
    drv.find_element("css selector", f'{B}[data-go="settings"]').click()
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=code-form] .sf-layout')", 180)
    drv.find_element("css selector", f'{B}[data-go="preview"]').click()
    H.wait(drv, f"return document.querySelectorAll('{B}[data-part=plan] tbody tr').length === 2", 300)
    drv.find_element("css selector", f'{B}[data-go="write"]').click()
    H.wait(drv, f"return !!document.querySelector('{B}[data-act=write]') && !document.querySelector('{B}[data-act=write]').disabled", 30)
    drv.find_element("css selector", f"{B}[data-act=write]").click()
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=commands]')", 300)
    cmd = drv.execute_script(f"return document.querySelector('{B}[data-part=commands]').textContent")
    folder = root / "bcifs" / cmd.split("--output-dir ")[1].split()[0]
    assert json.loads((folder / "batch.json").read_text())["job_ids"] == {}
    drv.find_element("css selector", f"{B}[data-act=submit]").click()
    H.wait(drv, "return !!document.querySelector('#submit-dialog[open]')", 15)
    H.wait(drv, "const d = document.querySelector('#submit-dialog'); return d && d.querySelector('[data-part=command]') && !d.querySelector('[data-part=previewing]')", 120)
    H.wait(drv, "return !document.querySelector('#submit-dialog [data-act=submit]').disabled", 30)
    drv.find_element("css selector", '#submit-dialog [data-act="submit"]').click()
    H.wait(drv, "return !document.querySelector('#submit-dialog[open]')", 60)
    H.wait(drv, "return [...document.querySelectorAll('#toasts > *')].some((t) => t.textContent.includes('Submitted'))", 60)
    sb = [c for c in fake.calls("sbatch") if "--test-only" not in c["argv"]]
    assert sb, fake.calls("sbatch")
    data = H._poll(lambda: (lambda d: d if d["job_ids"] else None)(json.loads((folder / "batch.json").read_text())), 30)
    assert data, "batch.json names no job id"
    inputs = sorted(data["parents"].values())
    assert sorted(data["job_ids"]) == inputs and all(data["job_ids"][i] for i in inputs), data["job_ids"]
    from mace.gui import batch
    rows = batch.earlier_batches(root / "bcifs", root)
    assert {r["deck_rel"]: r["state"] for rs in rows.values() for r in rs} == \
        {i: "submitted: %s" % data["job_ids"][i] for i in inputs}
    U.no_errors(drv)
    shutil.rmtree(folder)


def test_the_qe_preview_shows_the_records_notes_under_the_text(app, tmp_path):
    """Preview in the QE pane shows the written run record's notes under the input (granted: the pane keeps the
    preview's log), the lines ``mace convert`` prints after its Wrote lines for the pane's own command (run first, so
    both see the pseudopotentials already unpacked)."""
    (drv, base, root, *_), fake = app
    import subprocess
    import sys
    from test_setup_code_switch import code_pane
    U.reset(drv, 1400, 1000)
    code_pane(drv, "NiO_afm.cif", calc_type="SP")
    argv = drv.execute_script("const s = window.__mace.setup.state(); return s.code.cmd && s.code.cmd.argv")
    twin = tmp_path / "twin"
    twin.mkdir()
    shutil.copyfile(root / "NiO_afm.cif", twin / "NiO_afm.cif")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(MACE_SITE_CONFIG=str(root.parent / "site.toml"), MACE_NO_BANNER="1",
               MACE_QE_PSEUDO_ROOT=str(root.parent / "pseudo"))
    p = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", *argv], cwd=str(twin), env=env,
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    p = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", *argv, "--overwrite"], cwd=str(twin),
                       env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    (rec,) = twin.glob("*.mace.json")
    notes = list(dict.fromkeys(json.loads(rec.read_text(encoding="utf-8"))["run"]["qe"]["notes"]))
    drv.execute_script("document.querySelector('#inspector [data-cs=preview]').click()")
    status = H.wait(drv, "const s = document.getElementById('su-code-status'); return s && !s.textContent.startsWith('Running ') && s.textContent", 300)
    assert status.startswith("Preview of "), status
    # the notes under the preview's text document (LIV D4)
    shown = H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'text' && "
                        "[...document.querySelectorAll('#text-notes p')].map((p) => p.textContent)", 30)
    assert notes and shown == notes, (shown, notes)
    U.no_errors(drv)
