"""j's row 18 note (CA-95): a request whose file or record is missing answers 404 with its own sentence, without the
server's "not found:" prefix and without a KeyError's quotes: the Brillouin zone of a lone band file (GET) and a task
that does not exist (GET and POST). The real `mace gui` on a folder with fe_band.BAND.DAT alone."""
import os
import shutil
import time
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

DATA = Path(__file__).resolve().parents[1] / "data" / "spin_fe"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p3nf")
    root = tmp / "demo"
    root.mkdir()
    shutil.copy(DATA / "fe_band.BAND.DAT", root / "fe_band.BAND.DAT")
    old = time.time() - 3600                      # a finished file, not one still being written
    os.utime(root / "fe_band.BAND.DAT", (old, old))
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1")
    yield base
    proc.terminate()
    proc.wait(timeout=15)


def _error(r):
    return r.get("error") if isinstance(r, dict) else r


def test_the_brillouin_zone_of_a_lone_band_file(served):
    st, _, r = U.req(served, "api/bz?path=fe_band.BAND.DAT")
    assert st == 404 and _error(r) == "no CRYSTAL output beside fe_band.BAND.DAT to read the cell from", r


def test_a_task_that_does_not_exist(served):
    st, _, r = U.req(served, "api/tasks/t0-000000/result")
    assert st == 404 and _error(r) == "task t0-000000", r
    st, _, r = U.post(served, "api/tasks/t0-000000/cancel", {})
    assert st == 404 and _error(r) == "task t0-000000", r
