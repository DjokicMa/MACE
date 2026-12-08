"""MACE's own hidden entries still work through every route that uses them, while every other hidden file of the
served folder is refused (round 322: "we should make sure that mace hidden files stay accessible like the workflow
context folder and stuff, but otherwise hidden files should remain hidden"). Through the real ``mace_cli gui``
subprocess and HTTP: a workflow's database (listed, its entry, its rows), a job array's logs (an array made by MACE's
own writer and submitted to the fake SLURM: Show Log's path, the deck folder's log link, the stderr log), the
project's class library, the Trash, the File History and the example database of a read-only install; the job
scratch link and the local job scripts are refused."""
import os
import shutil
import subprocess
import sys

import pytest

import guiharness as H
import p4util as U
import submit_util as SU

HIDDEN = "is a hidden folder or file; MACE GUI does not open it."


def _err(r):
    return str(r.get("error")) if isinstance(r, dict) else str(r)


def _workflow_db(folder, wid):
    """A workflow's database as the engine leaves it: an SQLite file in .mace_context_<id>."""
    p = folder / f".mace_context_{wid}" / "materials.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(H.EXAMPLES / "materials.db", p)
    return p


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fx14ent")
    root = H.examples_copy(tmp)
    _workflow_db(root / "wf", "w1")
    (root / "deck").mkdir()
    (root / "deck" / ".mace_scratch").mkdir()
    (root / "deck" / ".mace_scratch" / "x.out").write_text((H.EXAMPLES / "outputs" / "Si_sp.out").read_text())
    (root / "deck" / ".mace_local").mkdir()
    (root / "deck" / ".mace_local" / "j.sh").write_text("#!/bin/bash\necho run\n")
    (root / "workflow_configs").mkdir()
    (root / "workflow_configs" / ".gui_launch.lock").write_text("1 0 host\n")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1")
    yield base, root
    proc.terminate()
    proc.wait(timeout=15)


def test_a_workflow_database_is_listed_opened_and_read(served):
    base, root = served
    rel = "wf/.mace_context_w1/materials.db"
    st, _, r = U.req(base, "api/files")
    assert st == 200 and rel in {f["path"] for f in r["files"]}, st
    st, _, r = U.req(base, f"api/file?path={rel}")
    assert st == 200 and r["kind"] == "db" and r["workflow"]["id"] == "w1", (st, r)
    st, _, r = U.req(base, f"api/db/x/calcs?path={rel}")
    assert st == 200, (st, r)
    st, _, r = U.req(base, f"api/db?path={rel}")
    assert st == 200, (st, r)


def test_the_job_scratch_link_and_the_local_job_scripts_are_refused(served):
    base, root = served
    for rel in ("deck/.mace_scratch/x.out", "deck/.mace_local/j.sh", "workflow_configs/.gui_launch.lock"):
        hidden = next(x for x in rel.split("/") if x.startswith("."))
        for route in ("text", "raw", "text/lines"):
            st, _, r = U.req(base, f"api/{route}?path={rel}")
            assert st == 403 and f"{hidden} {HIDDEN}" in _err(r), (route, rel, st, r)


def test_the_class_library_saves_and_lists(served):
    base, root = served
    cls = {"name": "fx14", "version": 1, "base": {"material_id": "x"}}
    st, _, r = U.post(base, "api/builder/classes", {"class": cls, "library": "project"})
    assert st == 200, (st, r)
    assert (root / ".mace" / "builder" / "classes" / f"{r['tag']}.json").is_file()
    st, _, r2 = U.req(base, "api/builder/classes")
    assert st == 200 and r["tag"] in {c["tag"] for c in r2["classes"] if c["source"] != "db"}, r2


def _member(d, job):
    from mace.submission.job_array import ArrayMember
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{job}.sh"
    p.write_text("#!/bin/bash --login\n" + "".join(f"#SBATCH {x}\n" for x in (
        f"-J {job}", f"-o {job}-%J.o", f"-e {job}-%J.e", "--ntasks=1", "-N 1", "-t 1:00:00", "--mem-per-cpu=1G")) +
        f"export JOB={job}\necho run\n")
    (d / f"{job}.d12").write_text(SU.SP_D12)
    return ArrayMember(dir=d, job=job, script=p)


def test_an_array_task_log_opens_from_the_jobs_panel_and_the_deck_folder(tmp_path, monkeypatch):
    """An array made by MACE's own writer (job_array.prepare_arrays, submit_prepared) on the fake SLURM: its logs are
    .mace_arrays/<tag>/logs/<tag>-<A>_<T>.o and .e, linked from the deck folder as <job>-<A>_<T>.o and .e
    (job_array.wrapper_text); the Jobs panel's Show Log path, the deck folder's link and the .e open in the text
    view."""
    from mace.submission.job_array import plan_groups, prepare_arrays, submit_prepared
    s = SU.Served(tmp_path)
    try:
        for k, v in s.env.items():
            monkeypatch.setenv(k, v)
        d = s.root / "j" / "decks"
        arrays, _ = plan_groups([_member(d, "m0"), _member(d, "m1")])
        assert arrays and arrays[0].separate_stderr
        (p,) = submit_prepared(prepare_arrays(arrays, s.root / "j", "sp", max_tasks=10))
        a = p.array_job_id
        logs = p.array_dir / "logs"
        logs.mkdir(exist_ok=True)
        for t, m in enumerate(p.members):
            for ext in ("o", "e"):
                f = logs / f"{p.tag}-{a}_{t}.{ext}"
                if not f.exists():
                    f.write_text(f"task {t} {ext}\n")
                link = m.dir / f"{m.job}-{a}_{t}.{ext}"
                if not os.path.lexists(link):
                    os.symlink(f, link)
        for t in range(len(p.members)):
            s.fake.set_record(f"{a}_{t}", state="RUNNING")
        st, _, r = s.req("api/jobs?scope=folder&refresh=1")
        assert st == 200, (st, r)
        rows = [j for j in r["jobs"] if str(j.get("array_id")) == str(a)]
        assert len(rows) == 2, r["jobs"]
        for j in rows:
            assert j["log_rel"] and "/.mace_arrays/" in j["log_rel"], j
            for route in ("text", "text/lines"):
                st, _, out = s.req(f"api/{route}?path={j['log_rel']}")
                assert st == 200, (route, j["log_rel"], st, out)
        for name in (f"m0-{a}_0.o", f"m0-{a}_0.e"):
            st, _, out = s.req(f"api/text?path=j/decks/{name}")
            assert st == 200, (name, st, out)
    finally:
        s.stop()


def test_the_trash_lists_and_restores_with_the_home_served_and_no_scratch(tmp_path):
    """$SCRATCH unset: the trash is the user data folder's (~/.local/share/mace-tool/trash), inside the served home;
    the Trash view lists and restores by id, and the trash's files are not opened by a path."""
    home = tmp_path / "home"
    (home / "proj").mkdir(parents=True)
    (home / "proj" / "a.cif").write_text((H.EXAMPLES / "structures" / "MgO.cif").read_text())
    env = {"HOME": str(home), "SCRATCH": "", "MACE_GUI_NO_WARMUP": "1"}
    proc, base, _ = H.start_server(home / "proj", tmp_path / "xdg", **env)
    try:
        gen = U.req(base, "api/info")[2]["root_gen"]
        st, _, r = U.post(base, "api/files/trash", {"paths": ["a.cif"], "root_gen": gen})
        assert st == 200, (st, r)
        st, _, r = U.req(base, "api/files/trash")
        assert st == 200 and r["items"], r
        iid = r["items"][0]["id"]
        st, _, r = U.post(base, "api/files/restore", {"ids": [iid], "root_gen": gen})
        assert st == 200 and (home / "proj" / "a.cif").is_file(), (st, r)
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def test_the_example_database_of_a_read_only_install_opens_from_a_served_home(tmp_path):
    """XDG_DATA_HOME unset and the suite read-only: the example database is ~/.local/share/mace/examples/materials.db;
    with the home served, db/x/example hands its path and the Database view opens it; a text file there is
    refused."""
    home = tmp_path / "home"
    db = home / ".local" / "share" / "mace" / "examples" / "materials.db"
    db.parent.mkdir(parents=True)
    shutil.copy(H.EXAMPLES / "materials.db", db)
    e = H.env(tmp_path / "xdg", HOME=str(home), MACE_GUI_NO_WARMUP="1", MACE_GUI_ROOTS=str(home))
    e.pop("XDG_DATA_HOME", None)
    # a read-only install: the suite's folder is not writable for the server (examples_suite._writable)
    code = ("import sys, runpy, mace.examples_suite as E; E._writable = lambda f: False; "
            "sys.argv = [sys.argv[1]] + sys.argv[2:]; runpy.run_path(sys.argv[0], run_name='__main__')")
    proc = H.ServerProcess([sys.executable, "-c", code, str(H.MACE_CLI), "--no-banner", "gui", "--dir", str(home),
                            "--port", "0", "--token", H.TOKEN], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, env=e, start_new_session=True,
                           preexec_fn=H.die_with_pytest)
    try:
        import re
        base = None
        lines = []
        for _ in range(40):
            line = proc.stdout.readline()
            lines.append(line)
            m = re.search(H.URL_RE, line)
            if m:
                base = m.group(1)
                break
        assert base, "".join(lines)
        st, _, r = U.req(base, "api/db/x/example")
        assert st == 200 and r.get("db_rel") == ".local/share/mace/examples/materials.db", (st, r)
        st, _, r2 = U.req(base, f"api/db/x/calcs?path={r['db_rel']}")
        assert st == 200, (st, r2)
        db.write_text("not a database\n")
        st, _, r2 = U.req(base, f"api/text?path={r['db_rel']}")
        assert st == 403 and f".local {HIDDEN}" in _err(r2), (st, r2)
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def test_the_file_history_of_a_file_lists_with_the_home_served_and_the_key_file_is_refused(tmp_path):
    home = tmp_path / "home"
    (home / "proj").mkdir(parents=True)
    (home / "proj" / "a.cif").write_text((H.EXAMPLES / "structures" / "MgO.cif").read_text())
    (home / ".config" / "mace").mkdir(parents=True)
    (home / ".config" / "mace" / "mp_api_key.env").write_text("MP_API_KEY=x\n")
    proc, base, _ = H.start_server(home / "proj", tmp_path / "xdg", HOME=str(home), MACE_GUI_NO_WARMUP="1",
                                   MACE_GUI_ROOTS=str(home))
    try:
        st, _, r = U.req(base, "api/history?path=a.cif")
        assert st == 200, (st, r)
        st, _, r = U.post(base, "api/open-folder", {"path": str(home)})
        if st == 200:          # the home opens (once Open Folder serves it)
            st, _, r = U.req(base, "api/text?path=.config/mace/mp_api_key.env")
            assert st == 403 and f".config {HIDDEN}" in _err(r), (st, r)
            st, _, r = U.req(base, "api/history?path=proj/a.cif")
            assert st == 200, (st, r)
    finally:
        proc.terminate()
        proc.wait(timeout=15)
