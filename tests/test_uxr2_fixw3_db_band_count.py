"""A band figure whose BAND.DAT is gone counts its occupied bands as the file's figure does (U3-V1-1).

The band payload (``mace.gui.results.band_data``, the GUI's and ``mace plotting``'s) carries ``n_occupied``, the
occupied bands per spin among the bands sent, from the run's electron count (``mace.transport.mass``): the plots
decide a metal by it. A BAND.DAT that is gone is served from the arrays materials.db stored at extraction; that
payload must be the file's, ``n_occupied`` included, or the figure falls back on the old 10 meV rule (hBN's band 6
tops 75 meV above E_F at K: drawn as a metal). The database is built here by ``mace analyze --extract-properties``
on a copy of the suite's run, and the run's .out stays where it was (it is how the database finds the run).
"""
import json
import lzma
import os
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT

SUITE = REPO_ROOT / "examples" / "suite"


def _unpack(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.name.endswith(".xz"):
            (dst / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        elif p.is_file():
            (dst / p.name).write_bytes(p.read_bytes())
    return dst


def _payload(path, **kw):
    from mace.gui import results
    return json.loads(json.dumps(results.band_data(path, **kw)))


@pytest.mark.parametrize("folder,stem,count", [("3-slab-2d/hBN/BAND", "hBN_band", [4]),
                                               ("2-dense-3d/diamond/BAND", "diamond_band", [4])])
def test_a_band_payload_from_the_database_counts_its_occupied_bands(tmp_path, folder, stem, count):
    run = _unpack(SUITE / folder, tmp_path / "suite" / folder)
    db = tmp_path / "suite" / "materials.db"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_FOLDER_SETTINGS="none", NO_COLOR="1",
               MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                        str(tmp_path / "suite"), "--db-path", str(db)], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=1200, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    dat = run / f"{stem}.BAND.DAT"
    want = {"gui": _payload(dat, db=str(db)), "window": _payload(dat, window=(-4.0, 4.0), db=str(db))}
    assert want["gui"]["n_occupied"] == count, want["gui"].get("n_occupied")
    dat.rename(dat.with_name(dat.name + ".gone"))
    got = {"gui": _payload(dat, db=str(db)), "window": _payload(dat, window=(-4.0, 4.0), db=str(db))}
    for k in want:
        assert got[k].pop("source") == "database", k
        assert got[k].get("n_occupied") == want[k]["n_occupied"], (k, got[k].get("n_occupied"))
        assert got[k] == want[k], k
