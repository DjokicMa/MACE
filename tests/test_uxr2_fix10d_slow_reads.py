"""A slow first read of a file does not use up the time MACE gives to comparing two structures (U9-V1-10).

``names_join`` once gave the comparisons of one question 2 s each and 10 s in all; it now counts their work and
reads no clock (``GIVEN_MAX``, ``FULL_MAX``, ...). Reading a deck is not a comparison: the first read in a
``mace`` process imports the reader (ase, scipy, spglib), which took 8.5 s on a loaded login node before the pair
of one structure was even compared, and past 10 s the pair was refused ("... MACE cannot show they hold one
structure: neither is started"). The comparison itself takes about 0.05 s.

No time decides anything: neither the time inside a comparison nor the work a process makes once before one
(``_ready``: spglib's first import, the lattice matrices).

The command runs as ``python <tmp>/slow_reads.py <repo> <mace arguments>``: that file installs the same clock and
runs ``mace_cli`` as ``__main__``; nothing else differs from ``python mace_cli <mace arguments>``.
"""
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from fake_slurm import FakeSlurm
from test_array_default_path_golden import _env

REPO = Path(__file__).resolve().parent.parent
OPT = (REPO / "tests" / "data" / "existing_calcs" / "fresh_opt.d12").read_text()
needs_ase = pytest.mark.skipif(importlib.util.find_spec("ase") is None or importlib.util.find_spec("spglib") is None,
                               reason="two decks are compared by the structures ASE reads and spglib reduces")
pytestmark = needs_ase


def _sp(text=OPT):
    """The deck as a single point: its OPTGEOM ... ENDOPT block taken out."""
    lines = text.splitlines(keepends=True)
    start, end = lines.index("OPTGEOM\n"), lines.index("ENDOPT\n")
    return "".join(lines[:start] + lines[end + 1:])


PAIR = {"NiO_opt.d12": OPT, "NiO_sp.d12": _sp()}
REFUSED = "are two steps of the material NiO, but MACE cannot show they hold one structure"

SLOW_READS = '''
import runpy
import sys
import time
from pathlib import Path

repo = Path(sys.argv[1])
sys.argv = [str(repo / "mace_cli")] + sys.argv[2:]
sys.path.insert(0, str(repo))
from mace.database import names_join as J

ahead = [0.0]


class _Time:
    def __getattr__(self, name):
        return getattr(time, name)

    def monotonic(self):
        return time.monotonic() + ahead[0]


J.time = _Time()
_read = J._read


def slow_read(*args, **kwargs):
    got = _read(*args, **kwargs)
    ahead[0] += 1000.0
    return got


J._read = slow_read
runpy.run_path(sys.argv[0], run_name="__main__")
'''


def _folder(tmp_path, decks):
    fake = FakeSlurm(tmp_path)
    env = _env(tmp_path, fake)
    env["XDG_CACHE_HOME"] = str(tmp_path / "cache")
    env["MACE_SITE_CONFIG"] = "none"
    root = tmp_path / "decks"
    root.mkdir()
    for name, text in decks.items():
        (root / name).write_text(text)
    (tmp_path / "slow_reads.py").write_text(SLOW_READS)
    return fake, env, root


def _said(p):
    return " ".join((p.stdout + " " + p.stderr).split())


def _ok(p):
    assert p.returncode == 0, _said(p)[-3000:]
    return p


def _first_step(root, wid):
    out = root / "workflow_outputs" / wid / "step_001_OPT"
    return sorted(x.name for x in out.iterdir() if x.is_dir()) if out.is_dir() else []


# --- no time decides: neither the time inside a comparison nor the work before it ----------------------------------

def _timed(monkeypatch, *, compare=0.0, ready=0.0):
    """A clock on names_join (it reads none) moved forward by ``compare`` s inside each comparison and ``ready`` s by
    the work made once before it (spglib's first import, the lattice matrices); returns the comparisons made."""
    from mace.database import names_join as J
    ahead = [0.0]
    made = []

    class _Time:
        def __getattr__(self, name):
            return getattr(time, name)

        def monotonic(self):
            return time.monotonic() + ahead[0]
    ready_, same = J._ready, J.same_structure

    def slow_ready(a, b):
        ahead[0] += ready
        return ready_(a, b)

    def slow_same(a, b, **kwargs):
        made.append(kwargs)
        ahead[0] += compare
        return same(a, b, **kwargs)
    monkeypatch.setattr(J, "time", _Time(), raising=False)
    monkeypatch.setattr(J, "_ready", slow_ready)
    monkeypatch.setattr(J, "same_structure", slow_same)
    return made


def _geom():
    from mace.database.names_join import Geom
    return Geom((6, 6), ((0.0, 0.0, 0.0), (0.89, 0.89, 0.89)), ((0.0, 1.78, 1.78), (1.78, 0.0, 1.78),
                                                                 (1.78, 1.78, 0.0)))


def test_the_time_inside_a_comparison_decides_nothing(monkeypatch):
    from mace.database import names_join as J
    made = _timed(monkeypatch, compare=1000.0)
    clock = J._Clock()
    g = _geom()
    assert [clock.same(g, g) for _ in range(3)] == [True, True, True]
    assert len(made) == 3 and not clock.timed_out


def test_the_work_a_process_makes_once_before_a_comparison_decides_nothing(monkeypatch):
    from mace.database import names_join as J
    made = _timed(monkeypatch, ready=1000.0)
    clock = J._Clock()
    g = _geom()
    assert clock.same(g, g) is True and clock.same(g, g) is True
    assert len(made) == 2 and not clock.timed_out
