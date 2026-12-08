"""p1's seen (U-059's neighbor): the Create or Update Database dialog of a folder without materials.db proposes a new
<folder>/materials.db, never a workflow's own database (its .mace_context_* folder), which the build refuses. The
real `mace gui`, the dialog's own info route."""
import shutil

import pytest

import guiharness as H
import p4util as U


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p3db")
    root = tmp / "demo"
    ctx = root / "wf" / ".mace_context_ab12"
    ctx.mkdir(parents=True)
    shutil.copy(H.EXAMPLES / "materials.db", ctx / "materials.db")
    (root / "plain").mkdir()
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1")
    yield base
    proc.terminate()
    proc.wait(timeout=15)


@pytest.mark.parametrize("folder", ["wf", "plain"])
def test_a_folder_without_a_database_gets_a_new_one_proposed(served, folder):
    st, _, r = U.req(served, f"api/db/build/info?folder={folder}")
    assert st == 200, r
    assert (r["db"], r["source"], r["exists"]) == (f"{folder}/materials.db", "new", False), r
