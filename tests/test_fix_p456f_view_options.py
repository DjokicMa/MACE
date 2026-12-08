"""F456-78 (2): the server's per-document view options (``mace/gui/docprefs.py``) go with a renamed or moved
file through the Explorer's routes (``file_routes.handle``: files/rename, files/move), in process. The browser
half (the page's copy, a fresh page) is ``tests/gui/test_fix_p456f_editor_e2e.py``. Values are the test's own."""
import pytest


@pytest.fixture
def st(tmp_path, monkeypatch):
    for k in ("SCRATCH", "WORK", "PSCRATCH", "MACE_GUI_HISTORY_DIR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg" / "state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    from mace.gui import server
    root = tmp_path / "root"
    for rel in ("a/x.cif", "a/sub/y.cif", "a/sub2/z.cif", "b/.keep"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("data_x\n")
    s = server.GuiState(root, "t")
    try:
        yield s
    finally:
        s.close()


class Handler:
    def __init__(self, st):
        self.state, self.headers = st, {}

    def _json(self, obj, status=200):
        return status, obj

    def _error(self, status, msg):
        return status, {"error": msg}


def call(st, route, body):
    from mace.gui import file_routes
    return file_routes.handle(Handler(st), "POST", route, {**body, "root_gen": st.root_gen})


def test_rename_and_move_carry_the_view_options(st):
    from mace.gui import docprefs
    h = st.dir_hash
    docprefs.put("display", h, "a/x.cif", {"atomScale": 0.37})
    docprefs.put("plot", h, "a/x.cif", {"ymin": -3})
    docprefs.put("display", h, "a/sub/y.cif", {"atomScale": 0.5})
    docprefs.put("display", h, "a/sub2/z.cif", {"atomScale": 0.6})
    docprefs.put("display", "otherfolder", "a/x.cif", {"atomScale": 0.9})
    s, r = call(st, "files/rename", {"path": "a/x.cif", "name": "x2.cif"})
    assert s == 200 and r["moved"] == {"a/x.cif": "a/x2.cif"}, r
    assert docprefs.get("display", h, "a/x2.cif") == {"atomScale": 0.37}
    assert docprefs.get("plot", h, "a/x2.cif") == {"ymin": -3}
    assert docprefs.get("display", h, "a/x.cif") == {} and docprefs.get("plot", h, "a/x.cif") == {}
    # another served folder's entry of the same name stays
    assert docprefs.get("display", "otherfolder", "a/x.cif") == {"atomScale": 0.9}
    # a folder moved: the documents inside it go with it; a folder whose name only starts the same stays
    s, r = call(st, "files/move", {"paths": ["a/sub"], "to": "b"})
    assert s == 200 and r["moved"] == {"a/sub": "b/sub"}, r
    assert docprefs.get("display", h, "b/sub/y.cif") == {"atomScale": 0.5}
    assert docprefs.get("display", h, "a/sub/y.cif") == {}
    assert docprefs.get("display", h, "a/sub2/z.cif") == {"atomScale": 0.6}
