"""Every way File > Open Folder stops answers with its reason, and the server's log names it too (a refusal is one
line, as the success is; an unexpected failure is its traceback): no folder given, outside the allowed folders, a
hidden folder, not a folder, a folder that cannot be read, running tasks (with their titles), a failure of the
switch itself (a home folder opens: test_uxr2_FIX14_open_home_api.py). Through the real ``mace_cli gui``
subprocess and HTTP."""
import os
import re

import guiharness as H
from test_open_folder_api import Srv, home  # noqa: F401  (the fake home fixture)

R8 = re.compile(r"^Not opened: 1 task is still running \((.+)\)\. Cancel it in Tasks, or wait for it to end, "
                r"then Open again\.$")
R8N = re.compile(r"^Not opened: 3 tasks are still running \((.+), (.+), (.+)\)\. Cancel them in Tasks, or wait for "
                 r"them to end, then Open again\.$")


def _logged(s, text, timeout=5.0):
    return H._poll(lambda: any(f"mace gui: Open Folder refused: {text}" in line for line in list(s.lines)), timeout)


def test_each_refusal_says_why_and_is_logged(tmp_path, home):
    base = home / "projA"
    (base / "file.cif").write_text("data_x\n")
    (base / ".hid").mkdir()
    s = Srv(tmp_path, base)
    try:
        cases = [("", 404), (str(tmp_path / "elsewhere"), 403), (str(base / ".hid"), 403),
                 (str(base / "file.cif"), 404)]
        locked = base / "locked"
        locked.mkdir()
        os.chmod(locked, 0)
        if os.access(locked, os.R_OK):               # run as root: a mode-000 folder still reads
            locked = None
        else:
            cases.append((str(locked), 403))
        for path, want in cases:
            st, body = s.req("api/open-folder", {"path": path})
            assert st == want and body.get("error"), (path, st, body)
            assert _logged(s, body["error"]), (path, body["error"], s.lines[-5:])
    finally:
        if locked is not None:
            os.chmod(locked, 0o755)
        s.stop()


def test_running_tasks_are_named_and_the_only_409_is_theirs(tmp_path, home):
    s = Srv(tmp_path, home / "projA", MACE_GUI_TEST_HOOKS="1")
    try:
        st, body = s.req("api/open-folder", {"path": str(home / "projB"), "root_gen": -7})
        assert st == 200, body                       # open-folder is root-free: a stale page gets no 409
        st, body = s.req("api/open-folder", {"path": str(home / "projA")})
        assert st == 200, body
        assert s.req("api/test/task", {"seconds": 8, "job": "sleep", "wait": 0})[0] == 202
        st, body = s.req("api/open-folder", {"path": str(home / "projB")})
        assert st == 409 and R8.match(body["error"]), body
        assert _logged(s, body["error"])
        for _ in range(2):
            assert s.req("api/test/task", {"seconds": 8, "job": "sleep", "wait": 0})[0] == 202
        st, body = s.req("api/open-folder", {"path": str(home / "projB")})
        assert st == 409 and R8N.match(body["error"]), body
    finally:
        s.stop()


def test_a_failure_of_the_switch_is_a_500_with_its_traceback_in_the_log(tmp_path, home):
    s = Srv(tmp_path, home / "projA", MACE_GUI_TEST_HOOKS="1", MACE_GUI_TEST_OPEN_FAIL="1")
    try:
        st, body = s.req("api/open-folder", {"path": str(home / "projB")})
        assert st == 500, (st, body)
        H._poll(lambda: any("RuntimeError: the test hook failed Open Folder" in x for x in list(s.lines)), 5)
        text = "".join(s.lines)
        assert "mace gui: Open Folder failed:" in text and "Traceback (most recent call last)" in text, text[-2000:]
        assert "RuntimeError: the test hook failed Open Folder" in text
    finally:
        s.stop()
