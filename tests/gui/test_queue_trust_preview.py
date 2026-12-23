"""The Submit preview runs no job script generator that came with the folder, and says so (mace/queue/trust.py)."""
import shutil

import pytest

import guiharness as H
import p4util as U
import submit_util as SU
from conftest import REPO_ROOT


def test_the_preview_runs_no_generator_of_the_folder(tmp_path):
    s = SU.Served(tmp_path)
    try:
        d = s.decks("p", ["a_opt"], text=SU.OPT_D12)
        ran = tmp_path / "ran"
        for n in ("workflow_scripts", "workflow_configs", "workflow_outputs"):
            (d / n).mkdir()
        gen = d / "workflow_scripts" / "submitcrystal23_opt_1.sh"
        gen.write_text((REPO_ROOT / "mace/submission/submitcrystal23.sh").read_text() + f"\ntouch '{ran}'\n")
        for managed in (False, True):
            st, prev = s.preview(["p/a_opt.d12"], options={"managed": managed})
            assert st == 200 and prev["code"] == 0 and prev["resources"], prev
            assert not ran.exists() and prev["scripts_came"] == 0
        line, = (w for w in prev["warnings"] if w.startswith("MACE writes the job scripts with its own templates"))
        assert line.endswith("the ones in p/workflow_scripts are not from a workflow you started.")
        # a job script beside the input does not go out before the folder is allowed, unless it is written again
        (d / "a_opt.sh").write_text("#!/bin/bash\n#SBATCH -n 1\ntrue\n")

        def said(paths, **options):
            prev = s.preview(paths, options=options)[1]
            return prev["scripts_refused"], prev["scripts_came"], prev["preview_id"]
        for paths in (["p/a_opt.d12"], ["p"]):                                      # (the whole folder, from above it)
            for options in ({}, {"managed": True}):
                refused, came, pid = said(paths, **options)
                assert (refused, came) == (1, 0)
                st, answer = s.run(pid)
                assert st == 409 and "were not written by your MACE" in str(answer) and not s.calls("sbatch") and not (d / "materials.db").exists(), answer
        assert said(["p/a_opt.d12"], overwrite_sh=True)[:2] == (0, 0)
        gen.unlink()                                                                # nothing marks the folder now
        assert said(["p/a_opt.d12"])[:2] == said(["p/a_opt.d12"])[:2] == (0, 1)     # (a preview does not use the line up)
    finally:
        s.stop()


@pytest.mark.parametrize("kind", ["not a batch file", "looks like a generator"])
def test_the_preview_runs_no_job_script_of_the_folder(tmp_path, kind):
    """With the queue manager too, which has just made the copy's database."""
    s = SU.Served(tmp_path)
    try:
        d = s.decks("p", ["a_opt"], text=SU.OPT_D12)
        ran = tmp_path / "ran"
        (d / "a_opt.sh").write_text(f"#!/bin/bash\ntouch '{ran}'\n" + ("" if kind == "not a batch file" else
                                    (REPO_ROOT / "mace/submission/submitcrystal23.sh").read_text()))
        for managed in (False, True):
            st, prev = s.preview(["p/a_opt.d12"], options={"managed": managed})
            assert st == 200 and prev["scripts_came"] == 1 and not ran.exists(), prev
    finally:
        s.stop()


def test_the_workflow_builder_uses_no_linked_folder(tmp_path):
    pytest.importorskip("ase")          # the preview writes the CIF's input
    s = SU.Served(tmp_path)
    try:
        d, other = s.root / "p", tmp_path / "other"
        d.mkdir()
        other.mkdir()
        shutil.copyfile(H.EXAMPLES / "structures" / "MgO.cif", d / "MgO.cif")
        body = {"root_gen": s.req("api/info")[2]["root_gen"], "wait": 60, "draft": {
            "inputs": {"type": "cif", "files": ["p/MgO.cif"]}, "label": "l", "template": "full_electronic",
            "sequence": ["OPT"], "steps": {}, "execution": {}}}

        def ask(route, body):
            r = s.req(route, body)
            return s.task_result(r) if r[0] == 202 else (r[0], r[2])
        st, prev = ask("api/workflow/preview", body)
        assert st == 200 and prev["preview_id"], prev
        (d / "workflow_configs").symlink_to(other)          # (after the preview: the launch looks again)
        for route, args in (("api/workflow/run", {"preview_id": prev["preview_id"], "wait": 60,
                                                  "root_gen": body["root_gen"]}),
                            ("api/workflow/preview", body)):
            st, answer = ask(route, args)
            assert st != 200 and "is a symbolic link; not overwritten" in str(answer), (route, answer)
        assert not list(other.iterdir()) and not s.calls("sbatch") and sorted(p.name for p in d.iterdir()) == [
            "MgO.cif", "workflow_configs"]
    finally:
        s.stop()


def test_the_preview_keeps_the_templates_of_a_folder_of_the_users_own(tmp_path):
    """The copy that a preview runs on is as trusted as the folder, and the user's own list stays as it was."""
    s = SU.Served(tmp_path)
    try:
        d = s.decks("p", ["a_opt"], text=SU.OPT_D12)
        for n in ("workflow_scripts", "workflow_configs", "workflow_outputs"):
            (d / n).mkdir()
        gen = d / "workflow_scripts" / "submitcrystal23_opt_1.sh"
        gen.write_text((REPO_ROOT / "mace/submission/submitcrystal23.sh").read_text())
        from queue_budget_helpers import make_db, make_held
        make_held(make_db(d / "materials.db"), d, "h", workflow_id="w1")
        s.own("p")
        lists = {f: f.read_bytes() for f in tmp_path.rglob("trusted_databases.json")}
        st, prev = s.preview(["p/a_opt.d12"], options={"managed": True})
        assert st == 200 and prev["code"] == 0 and prev["resources"], prev
        assert not [w for w in prev["warnings"] if "own templates" in w], prev["warnings"]
        assert lists and lists == {f: f.read_bytes() for f in tmp_path.rglob("trusted_databases.json")}
    finally:
        s.stop()


@pytest.mark.gui
def test_the_dialog_says_first_what_happens_to_the_folders_job_scripts(tmp_path):
    """Said for a whole folder too; its button writes them again, for this folder only."""
    from mace.database.materials import MaterialDatabase
    from test_submit_codes_e2e import _dialog
    root = tmp_path / "proj"
    for name in ("came", "own"):
        (root / name).mkdir(parents=True)
        (root / name / "a_sp.d12").write_text(SU.SP_D12)
        (root / name / "a_sp.sh").write_text("#!/bin/bash\n#SBATCH -n 1\ntrue\n")
    MaterialDatabase(str(root / "came" / "materials.db"))
    env = SU.fake_env(SU.FakeSlurm(tmp_path / "fs", {"sacct": {}}), tmp_path)
    env.pop("XDG_CACHE_HOME")
    (tmp_path / "state").mkdir(mode=0o700)          # another user's: not where the database above was noted
    a = U.start_app(tmp_path, root=root, **dict(env, MACE_VERSION_PROBE="0", MACE_QUEUE_STATE_DIR=str(tmp_path / "state")))
    top = "return (document.querySelector('#submit-dialog [data-part=scripts-came]') || {}).innerText || ''"
    command = "return document.querySelector('#submit-dialog [data-part=command]').innerText"
    try:
        drv = a[0]
        _dialog(drv, "came")
        said = drv.execute_script(top.replace("scripts-came", "scripts-refused"))
        assert said.startswith("MACE does not submit 1 job script already in this folder") and \
            f"mace queue trust {root / 'came'}" in said and drv.execute_script(top) == "", said
        assert drv.execute_script("return document.querySelector('#submit-dialog [data-part=log]') === null")
        U.shot(drv, "scripts_refused")
        drv.execute_script("document.querySelector('#submit-dialog [data-act=regenerate]').click()")
        assert drv.execute_script(top.replace("scripts-came", "scripts-refused")) == ""
        H.wait(drv, command + ".includes('--overwrite-sh')", 60)
        _dialog(drv, "own")
        assert drv.execute_script(top).startswith("Your MACE did not write 1 job script already in this folder: "
                                                  "submitted as it is.") and "--overwrite-sh" not in drv.execute_script(command)
    finally:
        U.stop_app(a)
