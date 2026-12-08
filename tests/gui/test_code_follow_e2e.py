"""Calculation Setup on a finished Quantum ESPRESSO or LAMMPS run in headless Firefox: the Explorer's Calculation
Setup… (enabled for a .pwo, .pwi, .lmp and a .log the file details name as a run) opens the run's own code pane
with the parent's values as the defaults ("· from the parent"), the source line names the run, and Write Input
writes what ``mace convert --code <code> --batch <run>`` writes; a CRYSTAL output named .log still opens CRYSTAL's
opt2d12 follow-up; a scheduler log stays grayed with the action's reason.

Parents: F04_diamond_relax.pwo (tests/data/qe, pw.x 7.4 relax of diamond) with the record its single setup writes
(route_parity.parent_run, Tight tiers), PL-HP1's h3-diamond-opt LAMMPS run with its own record, and
examples/gui/outputs/Si_sp.out (a CRYSTAL23 SCF) copied as Si_sp.log."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
from test_setup_code_switch import CMD, FORM

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
sys.path.insert(0, str(H.REPO_ROOT / "tests"))
import route_parity as R  # noqa: E402

REASON = "return window.__mace.menuReason(arguments[0], arguments[1])"
DETAILS = "const d = window.MACE.state.details; return !!(d && d[arguments[0]] && d[arguments[0]].code)"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("code_follow")
    site = tmp / "site.toml"
    site.write_text("")
    parents = tmp / "parents"
    qe = R.parent_run("qe", "set", "OPT", 3, parents / "qe")
    lmp = R.parent_run("lammps", "default", "OPT", 3, parents / "lmp")
    a = U.start_app(tmp, width=1400, height=1000, MACE_SITE_CONFIG=str(site))
    root = a[2]
    for name, parent in (("qe", qe), ("lmp", lmp)):
        shutil.copytree(parent.out.parent, root / name, ignore=shutil.ignore_patterns("parent-writer"))
    out = H.REPO_ROOT / "examples" / "gui" / "outputs" / "Si_sp.out"
    (root / "cry").mkdir()
    shutil.copyfile(out, root / "cry" / "Si_sp.log")
    shutil.copyfile(out.with_suffix(".d12"), root / "cry" / "Si_sp.d12")
    (root / "cry" / "slurm-17.log").write_text("SLURM_JOB_ID=17\nnode dev-amd20\nfinished\n", encoding="utf-8")
    try:
        for p in ("qe/F04_diamond_relax.pwo", "lmp/job.log", "cry/Si_sp.log", "cry/slurm-17.log"):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 60, p)
        # the Explorer reads the file details once per page (app.js loadFiles): again, now that the runs are here
        a[0].execute_script("try { sessionStorage.removeItem('mace.gui.details'); } catch (e) {}"
                            "window.MACE.state.detailsAsked = false; window.MACE.loadFiles()")
        H.wait(a[0], DETAILS, 120, "lmp/job.log")
        yield a, {"qe": qe, "lammps": lmp}, tmp
    finally:
        U.stop_app(a)


def _setup(drv, path):
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    assert drv.execute_script(REASON, "explorer.setup", {"path": path}) == ""
    drv.execute_script("window.__mace.run('explorer.setup', {path: arguments[0]})", path)
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 60)


def _cli(tmp, code, run, folder):
    folder.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"}
    env["MACE_SITE_CONFIG"] = str(tmp / "site.toml")
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", "convert", "--code", code,
                        "--batch", "--calc-type", "SP", str(run)], cwd=str(folder), env=env, capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return {f.name: f.read_bytes() for f in folder.iterdir() if f.suffix in (".pwi", ".lmp", ".data")}


@pytest.mark.parametrize("code, path", [("qe", "qe/F04_diamond_relax.pwo"), ("lammps", "lmp/job.log")])
def test_set_up_on_a_finished_run_is_its_code_s_follow_up(app, code, path):
    (drv, base, root, *_), parents, tmp = app
    U.reset(drv)
    _setup(drv, path)
    H.wait(drv, "const s = window.__mace.setup.state(); return s && s.code && s.code.name === arguments[0]", 60, code)
    f = H.wait(drv, FORM, 180)
    assert f["layout"]["follow"]["run"] == Path(path).name and not f["subject"].get("note")
    src = H.wait(drv, "const p = document.querySelector('#inspector .su-code-follow'); return p && p.textContent", 30)
    assert src == ("Geometry and settings from the parent run %s (mace convert --code %s); fields marked “from the "
                   "parent” keep its values." % (Path(path).name, code)), src
    # the parent's values are the defaults, each line naming its source
    metas = drv.execute_script("return [...document.querySelectorAll('#inspector .sf-field .sf-meta')].map((x) => x.textContent)")
    assert any(m.endswith("· from the parent") for m in metas), metas
    # 2 Settings: an SP child (the calculation grid), its command names the run
    drv.execute_script("const b = document.querySelector('#inspector [data-cs-calc=\"SP\"]'); if (b) b.click()")
    H.wait(drv, "const s = window.__mace.setup.state(), c = s && s.code; return c && c.form && c.form.subject.calc_type === 'SP'", 120)
    c = H.wait(drv, CMD, 180)
    assert c["argv"][:5] == ["convert", "--code", code, "--batch", path], c
    assert not c["error"], c
    drv.execute_script("document.querySelector('#inspector [data-cs=write]').click()")
    status = H.wait(drv, "const s = document.getElementById('su-code-status'); return s && !s.textContent.startsWith('Running ') && s.textContent", 300)
    assert status.startswith("Wrote "), status
    written = status[len("Wrote "):].split(" (kept ")[0].split(", ")
    want = _cli(tmp, code, parents[code].out, tmp / ("cli-" + code))
    got = {Path(w).name: (root / w).read_bytes() for w in written if Path(w).name in want}
    assert got == want, sorted(got)
    side = json.loads(next((root / w) for w in written if w.endswith(".mace.json")).read_text(encoding="utf-8"))
    assert side["run"]["parent"]["path"] == Path(path).name
    U.no_errors(drv)


def test_a_crystal_log_keeps_crystal_s_follow_up_and_a_job_log_is_grayed(app):
    (drv, base, root, *_), parents, tmp = app
    U.reset(drv)
    why = drv.execute_script(REASON, "explorer.setup", {"path": "cry/slurm-17.log"})
    assert why == "Needs a CIF, a finished run or an input", why
    H.wait(drv, "const d = window.MACE.state.details; return !!(d && d['cry/Si_sp.log'] && d['cry/Si_sp.log'].refined)", 120)
    _setup(drv, "cry/Si_sp.log")
    st = H.wait(drv, "const s = window.__mace.setup.state(); return s && s.mode ? {mode: s.mode, code: s.code} : null", 60)
    assert st["mode"] == "opt2d12" and not st["code"], st
    U.no_errors(drv)



PANE = ".bottom-pane.properties"


def test_a_lammps_log_opens_as_its_run_and_its_chip_names_the_code(app):
    """A LAMMPS ``job.log`` is LAMMPS's output, never a job log: it opens without the job-log header ("No calculation
    found for this log"), the Properties tab shows its run, and Calculation Setup's source chip reads "LAMMPS log"
    (the code's label, not the role "JOBLOG"); a .pwo keeps its kind's chip."""
    (drv, base, root, *_), parents, tmp = app
    U.reset(drv)
    assert drv.execute_script("return window.MACE.state.details['lmp/job.log'].role") != "joblog"
    U.open_doc(drv, "lmp/job.log", wait_atoms=False)
    got = drv.execute_script("const d = window.__mace.doc(); const h = document.getElementById('text-job');"
                             "return {kind: d && d.fileKind, jobLog: !!(d && d.jobLog), header: !!h && !h.hidden}")
    assert got == {"kind": "log", "jobLog": False, "header": False}, got
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=properties]').click()")
    H.wait(drv, f"return document.querySelector('{PANE}').classList.contains('active')", 5)
    banner = H.wait(drv, f"const b = document.querySelector('{PANE} .prp-banner'); "
                         "return b && !b.classList.contains('busy') && b.textContent", 60)
    assert not banner.startswith("No run found") and "job.log" in banner, banner
    _setup(drv, "lmp/job.log")
    chip = H.wait(drv, "const k = document.querySelector('#inspector .su-src .kb'); return k && k.textContent", 60)
    assert chip == "LAMMPS log", chip
    _setup(drv, "qe/F04_diamond_relax.pwo")
    H.wait(drv, "const s = window.__mace.setup.state(); return s && s.code && s.code.name === 'qe'", 60)
    chip = H.wait(drv, "const k = document.querySelector('#inspector .su-src .kb'); return k && k.textContent", 60)
    assert chip == "PWO", chip
    U.no_errors(drv)


def test_a_run_written_after_the_page_loaded_gets_its_details_without_a_reload(app):
    """A .pwo copied into the served folder while the page is open: the next listing (the folder watcher's
    ``loadFiles``) asks the file details again, so Calculation Setup follows it with no page reload."""
    (drv, base, root, *_), parents, tmp = app
    U.reset(drv)
    shutil.copytree(root / "qe", root / "qe-later")
    drv.execute_async_script("const d = arguments[0]; window.MACE.loadFiles().then(() => d(true))")
    H.wait(drv, DETAILS, 60, "qe-later/F04_diamond_relax.pwo")
    assert drv.execute_script(REASON, "explorer.setup", {"path": "qe-later/F04_diamond_relax.pwo"}) == ""
    U.no_errors(drv)
