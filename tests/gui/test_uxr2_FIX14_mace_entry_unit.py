"""The one table of MACE's own hidden entries a page reads by a path (roots.mace_entry) and the read rule built on it
(roots.hidden_read, GuiState.resolve): each row, its kind, exactly one hidden component, exact letter case, links
and ``..`` on both the asked and the resolved side, and the credential check first."""
import os
import shutil
from pathlib import Path

import pytest

import guiharness as H
from mace.gui import roots
from mace.gui.server import GuiState

DB = (H.EXAMPLES / "materials.db").read_bytes()


class _St:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def note_names(self, *names):
        pass


def _put(root, rel, data=b"text\n"):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def _entry(root, rel):
    return roots.mace_entry(root, Path(rel).parts)


def test_t1_a_workflow_database_by_name_and_sqlite_header(tmp_path):
    _put(tmp_path, "a/.mace_context_w1/materials.db", DB)
    _put(tmp_path, ".mace_context_w2/materials.db", b"plain text\n")
    _put(tmp_path, "a/.mace_context_/materials.db", DB)
    _put(tmp_path, "a/.Mace_context_w1/materials.db", DB)
    _put(tmp_path, "a/.mace_context_w1/other.db", DB)
    assert _entry(tmp_path, "a/.mace_context_w1/materials.db")
    assert not _entry(tmp_path, ".mace_context_w2/materials.db")          # rule 3: not SQLite
    assert not _entry(tmp_path, ".mace_context_w3/materials.db")          # missing
    assert not _entry(tmp_path, "a/.mace_context_/materials.db")
    assert not _entry(tmp_path, "a/.Mace_context_w1/materials.db")        # letter case
    assert not _entry(tmp_path, "a/.mace_context_w1/other.db")
    assert not _entry(tmp_path, "a/.mace_context_w1/sub/materials.db")


def test_t2_a_job_array_task_log_by_its_name(tmp_path):
    tag = "arr_20261203_000000_0"
    for rel in (f".mace_arrays/{tag}/logs/{tag}-123_4.o", f"d/.mace_arrays/{tag}/logs/{tag}-123_4.e"):
        assert _entry(tmp_path, rel), rel
    for rel in (f".mace_arrays/{tag}/logs/{tag}-123_4.txt", f".mace_arrays/{tag}/logs/other-123_4.o",
                f".mace_arrays/{tag}/logs/{tag}-123.o", f".mace_arrays/{tag}/submitted.json",
                f".MACE_ARRAYS/{tag}/logs/{tag}-123_4.o", f".mace_arrays/{tag}/logs/x/{tag}-123_4.o",
                f".mace_arrays/.{tag}/logs/.{tag}-1_1.o"):
        assert not _entry(tmp_path, rel), rel


def test_t3_the_project_class_library(tmp_path):
    assert _entry(tmp_path, ".mace/builder/classes")                       # not made yet
    (tmp_path / ".mace" / "builder" / "classes").mkdir(parents=True)
    assert _entry(tmp_path, ".mace/builder/classes")
    assert _entry(tmp_path, ".mace/builder/classes/x@1.json")
    for rel in (".mace/builder/classes/x.txt", ".mace/notes.cif", ".mace/builder", "p/.mace/builder/classes",
                ".mace/builder/classes/sub/x@1.json", ".Mace/builder/classes"):
        assert not _entry(tmp_path, rel), rel
    shutil.rmtree(tmp_path / ".mace")
    _put(tmp_path, ".mace/builder/classes")                                 # a file in the folder's place
    assert not _entry(tmp_path, ".mace/builder/classes")


def test_t4_the_example_database_of_a_read_only_install(tmp_path, monkeypatch):
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    rel = ".local/share/mace/examples/materials.db"
    _put(tmp_path, rel, DB)
    assert _entry(tmp_path, rel)
    _put(tmp_path, rel, b"text\n")
    assert not _entry(tmp_path, rel)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / ".xdg"))
    _put(tmp_path, ".xdg/mace/examples/materials.db", DB)
    assert _entry(tmp_path, ".xdg/mace/examples/materials.db")
    assert not _entry(tmp_path, ".xdg/mace/examples/other.db")


def test_exactly_one_hidden_component(tmp_path):
    _put(tmp_path, ".mace_context_w/.ssh/x")
    assert not _entry(tmp_path, ".mace_context_w/.ssh/x")
    assert not _entry(tmp_path, ".mace_x/id_rsa")
    assert roots.hidden_read(tmp_path, ("proj", "a.cif")) is None
    assert roots.hidden_read(tmp_path, ("proj", ".hidden", "b.cif")) == ".hidden"


def test_resolve_folds_dots_on_the_asked_side_and_checks_links_on_the_resolved_side(tmp_path):
    root = tmp_path / "r"
    _put(root, "proj/a.cif")
    _put(root, "proj/.hidden/x")
    _put(root, "proj/.hidden/deep/y")
    os.symlink(".hidden/deep", root / "proj" / "lnk")
    _put(root, ".hidden/c.db", DB)
    (root / ".mace_context_v").mkdir()
    os.symlink("../.hidden/c.db", root / ".mace_context_v" / "materials.db")
    st = _St(root)
    assert GuiState.resolve(st, "proj/a.cif") == (root / "proj" / "a.cif").resolve()
    for rel, found in (("proj/lnk/../x", ".hidden"), ("proj/lnk/y", ".hidden"), (".mace_context_v/materials.db", ".hidden"),
                       ("proj/.hidden/../.hidden/x", ".hidden")):
        with pytest.raises(PermissionError) as e:
            GuiState.resolve(st, rel)
        assert str(e.value) == f"{found} is a hidden folder or file; MACE GUI does not open it.", rel


def test_the_credential_check_comes_first(tmp_path):
    root = tmp_path / "r"
    _put(root, ".mace_context_w/id_rsa")
    with pytest.raises(PermissionError) as e:
        GuiState.resolve(_St(root), ".mace_context_w/id_rsa")
    assert str(e.value) == roots.secret_refusal("id_rsa")
