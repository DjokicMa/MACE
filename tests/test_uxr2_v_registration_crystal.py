"""A CRYSTAL run that fails stores the formula and dimensionality a folder build of its output stores (U-297).

`mace run --track` and the queue route of `mace submit --track` register a CRYSTAL deck's material before the
run has an output, and a failed run is not rewritten: they now read the deck as the folder build reads it (the
deck expanded by its group, the formula reduced; a slab, chain or molecule by its dimensionality). Example-suite
decks: SOD (its asymmetric unit SiO, its formula SiO2), hBN (a slab) and polyacetylene (a chain, C2H2 in the
cell, CH reduced); each run fails (the stub prints the suite's output cut before its end)."""
import importlib.util
import lzma
import os
import shutil
import sqlite3
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from test_uxr2_v_track_not_recorded import RunBox, pytestmark  # noqa: F401 (the stub-only skip)

SUITE = REPO_ROOT / "examples" / "suite"
CASES = {"SOD": ("1-porous/SOD/SP/SOD_sp", "SiO2", "CRYSTAL"),
         "hBN": ("3-slab-2d/hBN/SP/hBN_sp", "BN", "SLAB"),
         "polyacetylene": ("4-polymer-1d/polyacetylene/SP/polyacetylene_sp", "CH", "POLYMER")}


def _failed_output(stem: str, dst: Path) -> Path:
    lines = lzma.decompress((SUITE / f"{stem}.out.xz").read_bytes()).decode(errors="replace").splitlines()
    cut = next(i for i, ln in enumerate(lines) if "CYC   0" in ln)
    dst.write_text("\n".join(lines[:cut + 5]) + "\n")
    return dst


def _material(db):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        return conn.execute("SELECT formula, dimensionality FROM materials").fetchall()


@pytest.fixture
def rbox(tmp_path):
    return RunBox(tmp_path)


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.skipif(importlib.util.find_spec("ase") is None,
                    reason="the deck is expanded by its group with ASE (the folder build's reader needs it too)")
def test_the_routes_agree_for_a_failed_run(rbox, tmp_path, monkeypatch, name):
    stem, formula, dim = CASES[name]
    deck = SUITE / f"{stem}.d12"
    failed = _failed_output(stem, tmp_path / "failed.out")
    # mace run --track
    shutil.copyfile(deck, rbox.work / deck.name)
    rc, out, err = rbox.run("--track", "-n", "1", "--timeout", "2m", deck.name, STUB_OUT=str(failed))
    assert rc == 1, out + err
    assert _material(rbox.work / "materials.db") == [(formula, dim)]
    # the queue route of mace submit --track (sbatch faked), the job failing
    sub = tmp_path / "submit"
    sub.mkdir()
    shutil.copyfile(deck, sub / deck.name)
    monkeypatch.chdir(sub)
    from mace.queue.manager import EnhancedCrystalQueueManager
    m = EnhancedCrystalQueueManager(d12_dir=str(sub), db_path=str(sub / "materials.db"), enable_tracking=True,
                                    organize_outputs=False, enable_error_recovery=False)
    m.is_workflow_context = False
    m.submit_to_slurm = lambda input_file, work_dir, calc_type, submit_script_override=None: "9100001"
    cid = m.submit_calculation(sub / deck.name)
    shutil.copyfile(failed, sub / f"{deck.stem}.out")
    m.db.update_calculation_status(cid, "running")
    m.handle_failed_calculation(cid, "FAILED")
    assert _material(sub / "materials.db") == [(formula, dim)]
    # a folder build of the failed output (a recorded failure)
    build = tmp_path / "build"
    build.mkdir()
    shutil.copyfile(deck, build / deck.name)
    shutil.copyfile(failed, build / f"{deck.stem}.out")
    os.utime(build / f"{deck.stem}.out", (1e9, 1e9))
    rbox.work = build
    rbox.build()
    assert _material(build / "materials.db") == [(formula, dim)]
