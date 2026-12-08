"""A molecule CIF in a folder whose mace-folder.toml sets the rejoin rule: Setup's preview is the deck Save's printed
command writes (R267's rejoin gap, placed with UXR2-SF2; UXR2-R267.handoff.md, "For p3 (wave 6): grant 2").

The printed command runs in the GUI's folder, where the CIF folder's file is not read, so the folder's rule travels in
the settings file Save writes: at the detected start (the kind not answered) and with MOLECULE chosen. No browser."""
import shutil

import pytest

import guiharness as H
import p4util as U
from test_builder_decks import wait_task

pytest.importorskip("ase")
PAIR = H.REPO_ROOT / "tests" / "data" / "whole" / "pair_far.cif"


@pytest.mark.parametrize("answers", [{}, {"dimensionality": "MOLECULE"}], ids=["start", "chosen"])
def test_a_molecule_in_a_folder_with_a_rejoin_rule_previews_the_deck_save_writes(tmp_path, answers):
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    shutil.copyfile(PAIR, root / "sub" / "pair_far.cif")
    (root / "sub" / "mace-folder.toml").write_text('[setup]\nrejoin = "nearest"\n')
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
    try:
        body = {"source": {"path": "sub/pair_far.cif"}, "calc_type": "OPT"}
        st, _, r = U.post(base, "api/setup/run", {**body, "answers": answers, "patches": {}, "preview": True,
                                                  "wait": 300}, timeout=400)
        assert st == 200 and r.get("deck"), r
        st, _, s = U.post(base, "api/setup/save", {**body, "json_text": r["json_text"], "layout": "own",
                                                   "overwrite": True, "write_decks": True}, timeout=400)
        if st == 202:
            st, _, s = wait_task(base, s, timeout=300)
        assert st == 200 and s.get("code") == 0, s
        decks = [x for x in s["written"] if x.endswith(".d12")]
        assert len(decks) == 1, s["written"]
        assert (root / decks[0]).read_text() == r["deck"]
    finally:
        proc.terminate()
        proc.wait(timeout=15)
