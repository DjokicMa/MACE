"""F456-205 (rest): ``GET /api/files?details=1`` keeps every file's details of a folder, so the next listing reads no
file again. At 1.1.7's tip the details shared the parse cache (``cache.MAX_ENTRIES`` = 64 entries): of the suite's 287
files 223 were dropped after one listing and read again by the next (the hand-off's measurement: warm = cold work).

``server._file_details`` with the state's real parse cache and a stand-in task pool that records the paths it is asked
to read: 150 files (more than the parse cache holds) listed twice; the second listing asks for none, and a file
written again (a new mtime and size: its ``file_key``) is read again, alone."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


class _Task:
    def __init__(self, paths):
        self.id, self.state = id(self), "done"
        self.result = {p: {"formula": Path(p).stem, "natoms": 1} for p in paths}


class _Tasks:
    def __init__(self):
        self.asked = []

    def submit(self, kind, title, fn, args, client=None, quiet=False):
        assert (kind, fn) == ("details", "builders.file_details")
        self.asked.extend(args["paths"])
        return _Task(args["paths"])

    def wait(self, t, timeout):
        return t

    def remove(self, tid):
        pass


class _Ledger:
    def enforce(self):
        pass


class _St:
    def __init__(self, root):
        from mace.gui import cache as gui_cache
        self.root, self.parse_cache, self.tasks, self.ledger = root, gui_cache.ParseCache(), _Tasks(), _Ledger()


def test_a_second_listing_reads_no_file_again(tmp_path):
    from mace.gui import cache as gui_cache
    from mace.gui import server
    n = 150
    assert n > gui_cache.MAX_ENTRIES
    files = []
    for i in range(n):
        (tmp_path / f"s{i:03d}.cif").write_text(f"data_s{i}\n")
        files.append({"path": f"s{i:03d}.cif", "kind": "cif"})
    st = _St(tmp_path)
    first = server._file_details(st, files)
    assert len(first) == n and len(st.tasks.asked) == n
    st.tasks.asked.clear()
    second = server._file_details(st, files)
    assert st.tasks.asked == [], "%d of %d files read again" % (len(st.tasks.asked), n)
    assert second == first
    # a file written again is read again, alone (file_key: path, mtime, size)
    p = tmp_path / "s007.cif"
    p.write_text("data_s7_edited\n")
    os.utime(p, ns=(p.stat().st_atime_ns, p.stat().st_mtime_ns + 10**9))
    third = server._file_details(st, files)
    assert st.tasks.asked == [str(p)] and len(third) == n
