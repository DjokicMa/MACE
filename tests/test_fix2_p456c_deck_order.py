"""FIX2-P456c row 8, F2-DECK-ORDER: ``mace submit <folder>`` submits its decks in name order on every file system.

The cause of the golden ``submit_dir_mixed``'s ``b_sp`` first (FIX-P456h2 could not reproduce it): the golden was
captured at ``506f45286`` (2026-10-04), when ``mace/submission/crystal.py`` took ``os.listdir``'s order unsorted
(``d12_files = [f for f in data_files if f.endswith(".d12")]``) on a file system that listed ``b_sp.d12`` before
``a_opt.d12``. ``8511a8644`` (2026-11-01) sorted the decks, but the two regenerations after it (``03c2f9583``,
``3ffa28f1f``) kept the calls' committed order on purpose ("The calls, rows and plans the tests compare sorted keep
their committed order"; the test compares the calls sorted), so the recorded order outlived its cause until
INT-P456's regeneration ``a356505b4`` recorded a, b, c. Nothing in today's code gives b first: with ``os.listdir``,
``os.scandir``, ``glob.glob``, ``Path.glob`` and ``Path.iterdir`` all listing in reverse name order, the decks still
go to sbatch as a, b, c (probe ``hpcc:~/mace117/handoff/fix2-p456/c/order_probe.py``).

These cases pin the order the product gives (they are guards: green at the base) and the golden's record of it.
"""
import json
from pathlib import Path

import test_array_default_path_golden as G

REVERSED_EVERYTHING = '''
import glob, os, pathlib
_l, _g, _gg, _it, _sd = os.listdir, pathlib.Path.glob, glob.glob, pathlib.Path.iterdir, os.scandir
os.listdir = lambda *a, **k: sorted(_l(*a, **k), reverse=True)
pathlib.Path.glob = lambda self, *a, **k: iter(sorted(_g(self, *a, **k), reverse=True))
pathlib.Path.iterdir = lambda self: iter(sorted(_it(self), reverse=True))
glob.glob = lambda *a, **k: sorted(_gg(*a, **k), reverse=True)
class _Listing:
    def __init__(self, it): self._e = sorted(it, key=lambda e: e.name, reverse=True)
    def __iter__(self): return iter(self._e)
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def close(self): pass
os.scandir = lambda *a, **k: _Listing(_sd(*a, **k))
'''


def test_a_folder_goes_in_in_name_order_whatever_the_listing(tmp_path):
    from fake_slurm import FakeSlurm
    fake = FakeSlurm(tmp_path / "fs")
    env = G._env(tmp_path, fake)
    shim = tmp_path / "fs_shim"
    shim.mkdir()
    (shim / "sitecustomize.py").write_text(REVERSED_EVERYTHING)
    env["PYTHONPATH"] = str(shim)
    G._decks(tmp_path / "decks", ["a_opt.d12", "b_sp.d12", "c_band.d3"])     # the golden's submit_dir_mixed
    r = G._mace(tmp_path, env, "submit", "decks", stdin="3\n")              # 3: both kinds
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    names = [Path(c["argv"][-1]).name for c in fake.calls("sbatch")]
    assert names == ["a_opt.sh", "b_sp.sh", "c_band.sh"], names


def test_the_golden_records_the_name_order():
    """The committed golden holds the order the product gives (its calls are compared sorted, so the test of the
    golden itself never read it)."""
    for name in ("submit_dir_mixed", "submit_track_dir"):
        golden = json.loads((G.GOLDEN_DIR / f"{name}.json").read_text())
        order = [Path(c["argv"][-1]).name for c in golden["calls"] if c["tool"] == "sbatch"]
        assert order == ["a_opt.sh", "b_sp.sh", "c_band.sh"], (name, order)
