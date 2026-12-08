"""Each app a GUI test starts has a user data folder of its own (``guiharness.env``): two apps of one run, in two
workers at the same moment, never share the Trash or anything else MACE keeps in ``$XDG_DATA_HOME``."""
from pathlib import Path

import guiharness as H


def test_each_app_has_its_own_user_data_folder(tmp_path):
    from mace.gui import trash
    a, b = H.env(tmp_path / "a"), H.env(tmp_path / "b")
    assert a["XDG_DATA_HOME"] != b["XDG_DATA_HOME"]
    for xdg, e in ((tmp_path / "a", a), (tmp_path / "b", b)):
        assert Path(e["XDG_DATA_HOME"]).is_relative_to(xdg), e["XDG_DATA_HOME"]
    # the Trash of a node without $SCRATCH: one per app, inside the app's own folder
    ta, tb = (trash.default_dir({**e, "SCRATCH": ""}) for e in (a, b))
    assert ta != tb and ta.is_relative_to(tmp_path / "a") and tb.is_relative_to(tmp_path / "b")


def test_a_test_still_names_its_own_data_folder(tmp_path):
    own = tmp_path / "own"
    assert H.env(tmp_path / "a", XDG_DATA_HOME=str(own))["XDG_DATA_HOME"] == str(own)
