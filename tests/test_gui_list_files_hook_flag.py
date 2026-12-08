"""GuiState.list_files on a state object built without the test-hooks flag (as callers that borrow the method on a
small stand-in do): the listing is made, and the listing-failure hook stays off, as when the flag is False."""
from pathlib import Path

from mace.gui.server import GuiState


class _Bare:
    """The attributes list_files reads, without ``test_hooks``."""
    note_names = GuiState.note_names
    list_files = GuiState.list_files

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.names_seen = set()


def _tree(tmp_path):
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "a.cif").write_text("data_a\n")
    (root / "b.out").write_text("x\n")
    return root


def test_a_state_without_the_flag_lists_its_files(tmp_path):
    res = _Bare(_tree(tmp_path)).list_files()
    assert sorted(f["path"] for f in res["files"]) == ["b.out", "sub/a.cif"], res["files"]
    assert res["truncated"] is False


def test_the_listing_failure_hook_is_off_without_the_flag(tmp_path, monkeypatch):
    flag = tmp_path / "fail-now"
    flag.write_text("")
    monkeypatch.setenv("MACE_GUI_TEST_LIST_FAIL", str(flag))
    res = _Bare(_tree(tmp_path)).list_files()
    assert len(res["files"]) == 2, res["files"]
