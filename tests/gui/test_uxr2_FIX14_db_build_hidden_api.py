"""The Create or Update Database dialog counts and builds the outputs of visible folders only: its "Include hidden
folders" choice (cleared by default, never set by the GUI itself) puts --include-hidden into the command it shows
and runs. Through the real ``mace_cli gui`` subprocess and HTTP."""
import shutil

import pytest

import guiharness as H
import p4util as U

SI_SP = H.EXAMPLES / "outputs" / "Si_sp.out"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fx14db")
    root = tmp / "tree"
    for rel in ("a/x.out", ".old/y.out", ".mace_context_w/calculation_storage/z.out", "a/.x.out"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SI_SP, root / rel)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1")
    yield base, root
    proc.terminate()
    proc.wait(timeout=15)


def test_the_dialog_counts_visible_outputs_and_offers_the_hidden_ones(served):
    base, root = served
    st, _, r = U.req(base, "api/db/build/info?folder=.")
    assert st == 200, r
    assert r["outputs"] == 1 and "--include-hidden" not in r["command"], r
    st, _, r = U.req(base, "api/db/build/info?folder=.&hidden=1")
    assert st == 200, r
    assert r["outputs"] == 4 and "--include-hidden" in r["command"], r
