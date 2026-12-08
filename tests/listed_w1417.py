"""Adapters of the listed changes of waves 14 to 17: the Magnetic order flags Calculation Setup's CRYSTAL command and
MCP's CRYSTAL deck tools carry (MAG-e-not-set), the decks `mace manager` names before it submits them for the first
time (NAMES-C2B-manager-decks), and the files a tracked run of a folder of several decks records as its own
(NAMES-C2B-own-output). Selection in a trajectory's view (TRJ-2-select-in-trajectories) uses ``listed_uxr2_w2:source``."""
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

#: Calculation Setup's command for a CIF (``server._setup_save_route``'s form, its own paths)
SETUP_ARGS = ["convert", "--batch", "--options_file", "opts.json", "--cif_dir", "cif", "--output_dir", "out"]


def setup_command(text):
    """The command Calculation Setup prints and saves for the mode ``text`` with the Magnetic order row unset:
    ``setup.with_magnetic`` of ``SETUP_ARGS`` and ``setup.magnetic_args`` (no value set)."""
    from mace.gui import setup as gui_setup
    flags, _ = gui_setup.magnetic_args(SimpleNamespace(magnetic={}), text, Path("x.cif"))
    return gui_setup.with_magnetic(SETUP_ARGS, flags)


def mcp_deck_flags(text):
    """The Magnetic order flags MCP's ``setup_d12_preview`` and ``setup_d12_write`` add to their command for the
    mode ``text`` with no ``magnetic`` argument."""
    from mace.mcp_server.tools import setup as mcp_setup
    return mcp_setup._magnetic_args({}, text)


def first_time_lines(text):
    """What ``mace manager`` prints before its first job for the decks ``text`` (comma-separated, in pass order) of
    an empty database: the decks 1.1.6's pass skipped (``_skipped_before``) as T-N15 names them."""
    from mace.database.materials import MaterialDatabase
    from mace.queue.manager import _first_time_lines, _skipped_before
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            decks = [Path(x) for x in text.split(",")]
            for deck in decks:
                deck.parent.mkdir(parents=True, exist_ok=True)
                deck.write_text("NiO\nCRYSTAL\nEND\n")
            db = MaterialDatabase(str(Path(tmp) / "materials.db"))
            skipped = _skipped_before(db, decks)
            return _first_time_lines(skipped) if skipped else []
        finally:
            os.chdir(cwd)


def own_files(text, files):
    """The files of a folder holding ``files`` that the tracked run of the deck ``text`` records as its own
    (``manager._own_files``; every file of the folder when it holds at most one deck)."""
    from mace.queue.manager import _own_files
    with tempfile.TemporaryDirectory() as tmp:
        for name in files:
            (Path(tmp) / name).write_text("x\n")
        own = _own_files(tmp, str(Path(tmp) / text))
        return sorted(name for name in files if own is None or own(name))
