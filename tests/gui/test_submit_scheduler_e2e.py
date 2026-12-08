"""The Submit dialog and the Jobs panel name the site's own scheduler (1.1.7 review fixes; Firefox, and Chromium
with MACE_GUI_BROWSER=chromium).

* Under an explicit ``[scheduler] backend = "none"`` the dialog offers MACE's local queue (as ``mace submit`` uses
  it), its Site row reads the local queue's own facts (the core limit ``mace submit`` prints after a submit) and
  shows no SLURM account, no node exclusion and no ``sbatch --test-only`` check; the submit lands in the queue.
* A Quantum ESPRESSO input's Site row names that code's modules (``[modules] qe``), not CRYSTAL's, under the local
  queue and under SLURM; a CRYSTAL deck under SLURM keeps every SLURM row.
* On PBS the Jobs panel's Cancel and Release confirmations name the ids as PBS takes them (``qrls 4103[5]``,
  ``mace.submission.scheduler.pbs.pbs_id``); SLURM's stay as they were.

The local queue opts in as ``tests/test_scheduler_local.py`` does (its ``_env``); the fake SLURM and fake PBS are
``tests/fake_slurm.py`` and ``tests/fake_pbs.py``; QE's input is the committed pw.x fixture F03.
"""
import gzip
import json
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
import submit_util as SU
from test_scheduler_local import _env, _stop, _system_bin  # noqa: F401  (its autouse fixture: a PATH without schedulers)
from test_submit_codes_e2e import _dialog, _texts

pytestmark = pytest.mark.gui

QE_MODULE = "QuantumESPRESSO/7.4-foss-2024a"
QE_SITE = f'[modules]\nqe = ["{QE_MODULE}"]\n'
NONE_SITE = '[scheduler]\nbackend = "none"\n[scheduler.none]\ncores = 1\n' + QE_SITE


def _root(tmp):
    root = tmp / "proj"
    (root / "decks").mkdir(parents=True)
    (root / "decks" / "mat1_sp.d12").write_text(SU.SP_D12)
    q = root / "qe"
    q.mkdir()
    for f in (H.REPO_ROOT / "tests" / "data" / "qe" / "F03_diamond_pbe_scf").iterdir():
        if f.suffix == ".gz":
            (q / f.name[:-3]).write_bytes(gzip.decompress(f.read_bytes()))
        else:
            shutil.copyfile(f, q / f.name)
    return root


def _site(drv):
    return drv.execute_script("const s = document.querySelector('#submit-dialog [data-part=site]');"
                              "return s ? s.innerText : null")


def _slurm_parts(drv):
    return drv.execute_script("""const d = document.querySelector('#submit-dialog');
        const site = d.querySelector('[data-part=site]');
        return {account: !!site && /\\bAccount\\b/.test(site.innerText), exclude: !!d.querySelector('fieldset.sub-ex'),
                testOnly: d.querySelector('.dlg-body').innerText.includes('sbatch --test-only')}""")


def _to_queue(drv):
    drv.execute_script("document.querySelector('#submit-dialog input[name=sub-where][value=slurm]').click()")
    H.wait(drv, "const d = document.querySelector('#submit-dialog'); return d.querySelector('[data-part=command]')"
                " && !d.querySelector('[data-part=previewing]') && !!d.querySelector('[data-part=site]')", 120)


@pytest.fixture
def none_app(tmp_path):
    pytest.importorskip("selenium.webdriver")
    env = _env(tmp_path, site_text=NONE_SITE)
    root = _root(tmp_path)
    a = U.start_app(tmp_path, root=root, **env)
    try:
        yield a, env
    finally:
        U.stop_app(a)
        _stop(env["MACE_LOCAL_QUEUE_DIR"])


def test_the_dialog_under_the_local_queue_shows_its_facts_and_no_slurm_rows(none_app):
    (drv, base, root, *_), env = none_app
    _dialog(drv, "decks/mat1_sp.d12")
    t = _texts(drv)
    # base: the choice is grayed ("the site sets [scheduler] backend = none, and the preview cannot stand in ...")
    assert t["slurm"] == "This machine's queue (MACE's local queue)" and t["slurmDisabled"] is False, t
    _to_queue(drv)
    assert _texts(drv)["title"] == "Submit to MACE's local queue"
    site = _site(drv)
    assert "No scheduler on this machine: jobs run in MACE's local queue, at most 1 core at once." in site, site
    assert _slurm_parts(drv) == {"account": False, "exclude": False, "testOnly": False}, site
    H.wait(drv, "return !document.querySelector('#submit-dialog [data-act=submit]').disabled", 30)
    drv.execute_script("document.querySelector('#submit-dialog [data-act=submit]').click()")
    H.wait(drv, "return !document.querySelector('#submit-dialog[open]')", 120)
    q = Path(env["MACE_LOCAL_QUEUE_DIR"]) / "queue.json"
    H._poll(lambda: q.is_file(), 30)
    assert [j["name"] for j in json.loads(q.read_text())["jobs"]] == ["mat1_sp"]
    # a QE input: QE's modules, never CRYSTAL's
    _dialog(drv, "qe")
    _to_queue(drv)
    site = _site(drv)
    assert QE_MODULE in site and "CRYSTAL/" not in site, site
    U.no_errors(drv)


def test_the_dialog_under_slurm_keeps_its_rows_and_names_a_qe_inputs_modules(tmp_path):
    pytest.importorskip("selenium.webdriver")
    root = _root(tmp_path)
    fake = SU.FakeSlurm(tmp_path / "fs", {"sacct": {}})
    env = SU.fake_env(fake, tmp_path)
    env.pop("XDG_CACHE_HOME")
    (tmp_path / "site.toml").write_text(QE_SITE)
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_VERSION_PROBE="0")
    a = U.start_app(tmp_path, root=root, **env)
    try:
        drv = a[0]
        _dialog(drv, "decks/mat1_sp.d12")
        H.wait(drv, "return !!document.querySelector('#submit-dialog [data-part=site]')", 60)
        assert _texts(drv)["title"] == "Submit to SLURM"
        assert _slurm_parts(drv) == {"account": True, "exclude": True, "testOnly": True}, _site(drv)
        _dialog(drv, "qe")
        H.wait(drv, "return !!document.querySelector('#submit-dialog [data-part=site]')", 60)
        site = _site(drv)
        # base: "CRYSTAL/23-intel-2023a" (CRYSTAL's module for every input)
        assert QE_MODULE in site and "CRYSTAL/" not in site, site
        U.no_errors(drv)
    finally:
        U.stop_app(a)


def test_the_pbs_confirmations_name_the_ids_as_pbs_takes_them(tmp_path):
    pytest.importorskip("selenium.webdriver")
    from fake_pbs import FakePbs
    from test_scheduler_pbs import _env as pbs_env
    root = tmp_path / "proj"
    root.mkdir()
    fake = FakePbs(tmp_path / "fp")
    w = {"PBS_O_WORKDIR": str(root.resolve())}
    fake.set_job(4103, Job_Name="arr", Job_Owner="tester@h", job_state="H", Hold_Types="u", array=True, indices=[5],
                 subjobs={"5": {"job_state": "H", "Hold_Types": "u"}}, Variable_List=w)
    env = pbs_env(tmp_path, fake)
    for k in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        env.pop(k)
    a = U.start_app(tmp_path, root=root, **env)
    try:
        drv = a[0]
        drv.execute_script("window.__mace.run('view.jobs')")
        H.wait(drv, "return !!document.querySelector('.bottom-pane.jobs [data-act=release][data-id=\"4103_5\"]')", 60)
        texts = {}
        for act in ("release", "cancel"):
            drv.execute_script(f"document.querySelector('.bottom-pane.jobs [data-act={act}][data-id=\"4103_5\"]').click()")
            H.wait(drv, "return !!document.querySelector('#setup-confirm[open]')", 30)
            texts[act] = drv.execute_script("return document.querySelector('#setup-confirm').innerText")
            drv.execute_script("document.querySelector('#setup-confirm [data-r=no]').click()")
            H.wait(drv, "return !document.querySelector('#setup-confirm[open]')", 30)
        # base: "This runs: qrls 4103_5" (the command the backend runs is qrls 4103[5])
        assert "This runs: qrls 4103[5]" in texts["release"], texts
        assert "This runs: qdel 4103[5]" in texts["cancel"], texts
        assert fake.calls("qrls") == [] and fake.calls("qdel") == []
        U.no_errors(drv)
    finally:
        U.stop_app(a)
