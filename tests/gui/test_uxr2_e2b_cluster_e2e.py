"""The Cluster view and the Job view in the browser (real `mace gui`, real page; Firefox, or Chromium with
MACE_GUI_BROWSER=chromium):

* a PBS site and a site with ``[scheduler] backend = "none"`` show only the Storage tab and say once what the view
  covers; no "sinfo not found" sentence anywhere on the page;
* Storage heads the home quota row of an NFS home (``server:/home`` from ``quota -s -w``) "Home", not "Other";
* the Job view's Resources line has real plurals ("1 core on 1 node"); its Reason line leaves out SLURM's
  "None" and "(null)";
* a queued job's output that is in the served folder but not written yet reads "Not written yet", not "Outside
  the folders this GUI may open" (the sentence stays for a file outside every allowed folder)."""
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "cluster"))
from cluster_fixtures import QUOTA_SW, fake  # noqa: E402
from fake_pbs import FakePbs  # noqa: E402
from test_scheduler_pbs import _env as pbs_env  # noqa: E402

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

PBS_SCOPE = "PBS site: MACE reads the queue for your jobs and the storage quotas. Node and limit views need SLURM."
NONE_SCOPE = "No scheduler on this machine: MACE's local queue runs your jobs. Storage is shown."
OUTSIDE = "Outside the folders this GUI may open"


def _shown_tabs(drv):
    return drv.execute_script("return [...document.querySelectorAll('#cluster-host [role=tab]')]"
                              ".filter((b) => !b.hidden && b.offsetParent !== null).map((b) => b.textContent)")


def _open_cluster(drv, tab=None):
    drv.execute_script("window.__mace.openCluster(arguments[0])", tab)
    H.wait(drv, "const p = document.querySelector('#cluster-host .clv-pane');"
                "return !!(p && p.offsetParent && (p.querySelector('.clv-space') || /storage information/.test(p.innerText)))", 30)


def _scope_case(tmp_path, env, sentence):
    root = tmp_path / "proj"
    root.mkdir()
    env = {k: v for k, v in env.items() if k not in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME")}
    a = U.start_app(tmp_path, root=root, MACE_GUI_NO_WARMUP="1", **env)
    try:
        drv = a[0]
        for asked in (None, "limits", "overview"):          # a tab the site cannot fill opens Storage
            _open_cluster(drv, asked)
            assert _shown_tabs(drv) == ["Storage"], (asked, _shown_tabs(drv))
            sel = drv.execute_script("return document.querySelector('#cluster-host [role=tab][aria-selected=true]')"
                                     ".dataset.tab")
            assert sel == "storage", (asked, sel)
            scope = drv.execute_script("const s = document.querySelector('#cluster-host .clv-scope');"
                                       " return s && !s.hidden && s.offsetParent ? s.textContent : null")
            assert scope == sentence, scope
            page = drv.execute_script("return document.body.innerText")
            assert "sinfo not found" not in page and page.count(sentence) == 1, page[-2000:]
        U.shot(drv, "uxr2-e2b-scope")
        U.no_errors(drv)
    finally:
        U.stop_app(a)


def test_pbs_site_shows_storage_and_says_what_it_covers(tmp_path):
    fp = FakePbs(tmp_path / "fp")
    _scope_case(tmp_path, pbs_env(tmp_path / "site", fp), PBS_SCOPE)


def test_no_scheduler_shows_storage_and_says_what_it_covers(tmp_path):
    env = pbs_env(tmp_path / "site", None, site_text='[scheduler]\nbackend = "none"\n',
                  MACE_LOCAL_QUEUE_DIR=str(tmp_path / "q"))
    _scope_case(tmp_path, env, NONE_SCOPE)


@pytest.fixture(scope="module")
def slurm_app(tmp_path_factory):
    """Fake SLURM, and a `quota` tool on PATH that prints the NFS home form of `quota -s -w`."""
    tmp = tmp_path_factory.mktemp("e2bslurm")
    root = tmp / "proj"
    (root / "runs" / "q1").mkdir(parents=True)
    home = tmp / "home"
    home.mkdir()
    far = tmp / "far" / "f1"                                # outside every folder this GUI may open
    far.mkdir(parents=True)
    tools = tmp / "qbin"
    tools.mkdir()
    q = tools / "quota"
    q.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write({QUOTA_SW!r})\n")
    q.chmod(0o755)
    fs = fake(tmp)
    jobs = {"6001": ("None", 1, 1), "6002": ("(null)", 1, 1), "6003": ("Priority", 4, 2), "6004": ("", 2, 1)}
    text = {}
    for jid, (reason, cpus, nodes) in jobs.items():
        d = root / "runs" / "q1"
        fs.add_record(id=jid, state="PENDING", reason=reason, name=f"q{jid}", workdir=str(d), cpus=cpus,
                      time_limit="1:00:00")
        text[jid] = (f"JobId={jid} JobName=q{jid} UserId=user1(1001) JobState=PENDING Reason={reason} "
                     f"RunTime=00:00:00 TimeLimit=01:00:00 Partition=general-long NodeList=(null) NumNodes={nodes} "
                     f"NumCPUs={cpus} WorkDir={d} Account=acct1 QOS=normal StartTime=Unknown")
    fs.add_record(id="6100", state="PENDING", reason="Priority", name="f1", workdir=str(far), cpus=1,
                  time_limit="1:00:00")
    text["6100"] = (f"JobId=6100 JobName=f1 UserId=user1(1001) JobState=PENDING Reason=Priority RunTime=00:00:00 "
                    f"TimeLimit=01:00:00 Partition=general-long NodeList=(null) NumNodes=1 NumCPUs=1 WorkDir={far} "
                    "Account=acct1 QOS=normal StartTime=Unknown")
    fs.update(job_text=text)
    env = {k: v for k, v in fs.env.items() if k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG",
                                                    "USER", "LOGNAME")}
    env.update(PATH=f"{tools}:{fs.env['PATH']}", HOME=str(home), MACE_GUI_NO_WARMUP="1", MACE_SITE_CONFIG="none")
    a = U.start_app(tmp, root=root, **env)
    try:
        yield {"drv": a[0], "root": root, "home": home}
    finally:
        U.stop_app(a)


def test_storage_heads_the_nfs_home_row_home(slurm_app):
    drv = slurm_app["drv"]
    _open_cluster(drv, "storage")
    H.wait(drv, "return [...document.querySelectorAll('#cluster-host .clv-space b')]"
                ".some((b) => b.textContent === 'nfs-server.example:/home')", 30)
    heads = drv.execute_script("""const out = []; let h = null;
        for (const e of document.querySelectorAll('#cluster-host .clv-pane > h3, #cluster-host .clv-pane > .clv-space')) {
          if (e.tagName === 'H3') h = e.textContent; else out.push([h, e.querySelector('b').textContent]); }
        return out;""")
    assert ["Home", "nfs-server.example:/home"] in heads, heads
    assert drv.execute_script("return document.querySelector('#cluster-host .clv-tabs [data-tab=overview]').hidden") \
        is False
    assert drv.execute_script("const s = document.querySelector('#cluster-host .clv-scope'); return !!s && s.hidden")
    U.shot(drv, "uxr2-e2b-storage")
    U.no_errors(drv)


def _job(drv, jid):
    drv.execute_script("window.__mace.openJob(arguments[0])", jid)
    H.wait(drv, f"const h = document.querySelector('#job-host h2'); return h && h.offsetParent &&"
                f" h.textContent.startsWith('Job {jid}') && !!document.querySelector('#job-host .jbv-eff')", 30)
    return drv.execute_script("return document.querySelector('#job-host .jbv-body').innerText")


@pytest.mark.parametrize("jid, resources, reason", [
    ("6001", "1 core on 1 node,", None), ("6002", "1 core on 1 node,", None),
    ("6003", "4 cores on 2 nodes,", "Reason: Priority"), ("6004", "2 cores on 1 node,", None)])
def test_job_view_plurals_and_reason(slurm_app, jid, resources, reason):
    drv = slurm_app["drv"]
    text = _job(drv, jid)
    assert resources in text, text
    assert "node(s)" not in text and "1 cores" not in text, text
    lines = [ln.split(" · ")[0] for ln in text.splitlines() if ln.startswith("Reason:")]
    assert lines == ([reason] if reason else []), lines
    U.no_errors(drv)


def test_queued_output_in_the_folder_is_not_outside(slurm_app):
    drv = slurm_app["drv"]
    text = _job(drv, "6001")
    row = drv.execute_script("const r = [...document.querySelectorAll('#job-host .jbv-body tr')]"
                             ".find((tr) => tr.cells[0] && tr.cells[0].textContent === 'Output (live)');"
                             " return r ? r.innerText : null")
    assert row is not None and "Not written yet" in row and OUTSIDE not in row, row
    assert OUTSIDE not in text, text
    U.shot(drv, "uxr2-e2b-job-queued")
    text = _job(drv, "6100")                                 # a folder outside every allowed one keeps the sentence
    assert OUTSIDE in text, text
    U.no_errors(drv)
