"""Shared helpers for new MACE tests (stdlib + pytest only; no module-level ``conftest`` import).

* ``run_mace``: runs ``mace_cli`` as a subprocess (the real invocation path). ``env`` is required:
  ``mace_env(tmp)`` for anything that may read config or state, ``minimal_env()`` only for
  ``--version``/``--help`` (it keeps the real HOME, so ~/.config/mace would be read).
* ``require_corpus`` / ``corpus_file``: locate the read-only ``test/`` corpus, skipping without it.
* ``crystal_out``: small synthetic CRYSTAL output (marker lines only). Synthetic outputs are used only
  alongside checks on real ``test/`` outputs (project policy, ``tests/conftest.py:1-8``);
  ``MARKER_SOURCES`` names the real line each marker copies and the regex it must match. It is a third
  builder beside ``tests/synth_out.py`` (``opt_output``, full OPT outputs) and ``tests/crystal_out_text.py``
  (k-path layouts): those two belong to their existing tests, and ``crystal_out`` is the small marker-line
  builder whose formats are checked against the corpus; a test needing a full OPT output uses
  ``synth_out.opt_output``.
* ``new_isolated_dir``: backs the ``isolated_dir`` fixture of ``tests/conftest.py``.

``mace_env`` is not the golden harness's child environment (that one is an allowlist built elsewhere).
"""
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MACE_CLI = REPO_ROOT / "mace_cli"
CORPUS = REPO_ROOT / "test"

_DROP_NAMES = ("MACE_HOME", "PYTHONPATH", "BASH_ENV", "LOADEDMODULES", "NO_COLOR")
_DROP_PREFIXES = ("MACE_SLURM_", "MACE_CRYSTAL", "MACE_SITE", "MODULE", "LMOD", "SLURM_")


def minimal_env(**extra) -> Dict[str, str]:
    """os.environ without PYTHONPATH; COLORTERM defaulted, banner off; ``extra`` wins."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.setdefault("COLORTERM", "truecolor")
    env["MACE_NO_BANNER"] = "1"
    env.update(extra)
    return env


def mace_env(tmp: Path, **extra) -> Dict[str, str]:
    """Environment for a subprocess that may read config or state: HOME and the XDG folders live under
    ``tmp``, site/module/SLURM settings of the machine are dropped. USER and PATH are not changed
    (pass ``USER="tester"`` when the output must not name the user). ``extra`` wins."""
    tmp = Path(tmp)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(_DROP_PREFIXES) and k not in _DROP_NAMES}
    (tmp / "home").mkdir(parents=True, exist_ok=True)
    env.update({
        "HOME": str(tmp / "home"), "XDG_CONFIG_HOME": str(tmp / "xdg"),
        "XDG_CACHE_HOME": str(tmp / "cache"), "XDG_STATE_HOME": str(tmp / "state"),
        "MACE_SITE_GROUP_CONFIG": "none", "MACE_NO_BANNER": "1", "MACE_MODULES_NO_PROFILE": "1",
        "MACE_GUI_UPDATE_CHECK": "0", "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1",
    })
    env.setdefault("COLORTERM", "truecolor")
    env.update(extra)
    return env


def run_mace(*args, cwd: Path, env: Dict[str, str], stdin: Optional[str] = "",
             timeout: float = 600, banner: bool = False) -> subprocess.CompletedProcess:
    """Run ``mace_cli`` with ``args`` in ``cwd``. ``env`` is required: ``mace_env(tmp)`` for anything that
    may read config or state, ``minimal_env()`` only for ``--version``/``--help``. ``stdin`` None means
    DEVNULL. Never asserts; the caller checks ``returncode``."""
    cmd = [sys.executable, str(MACE_CLI)] + ([] if banner else ["--no-banner"]) + [str(a) for a in args]
    return subprocess.run(cmd, cwd=str(cwd), env=env, text=True, capture_output=True, timeout=timeout,
                          stdin=subprocess.DEVNULL if stdin is None else None,
                          input=None if stdin is None else stdin)


def require_corpus() -> Path:
    """The ``test/`` corpus folder, or ``pytest.skip`` when it is absent."""
    import conftest
    conftest.corpus_guard("*")
    if not CORPUS.is_dir():
        pytest.skip("test/ data corpus not present (gitignored, ~12GB)")
    return CORPUS


def corpus_file(pattern: str, must_contain: Optional[str] = None) -> Path:
    """First ``test/`` file matching ``pattern`` (see ``conftest.find_data``), else skip."""
    import conftest
    return conftest.find_data(pattern, must_contain)


def new_isolated_dir(base: Path, name: str = "work") -> Path:
    """``base/name``, created fresh (FileExistsError if it exists)."""
    d = Path(base) / name
    d.mkdir()
    return d


_OPT = "OPT/1_dia_opt_BULK_OPTGEOM.out"
MARKER_SOURCES: Dict[str, Tuple[str, str]] = {
    "scf_ended": (_OPT, r"^ == SCF ENDED - CONVERGENCE ON ENERGY +E\(AU\) +\S+ CYCLES +\d+$"),
    "opt_end": (_OPT, r"^ \* OPT END - CONVERGED \* E\(AU\): +\S+ +POINTS +\d+ \*$"),
    "termination": (_OPT, r"^ EEEEEEEEEE TERMINATION  DATE \d\d \d\d \d{4} TIME [\d:.]+$"),
}


def crystal_out(*, scf_energy_au: float = -76.194112686625, scf_cycles: int = 6,
                opt_energy_au: Optional[float] = None, opt_points: int = 3, terminated: bool = True) -> str:
    """Header plus the marker lines of ``MARKER_SOURCES`` (column widths copied from the corpus file)."""
    lines = [" CRYSTAL23 synthetic test output",
             f" == SCF ENDED - CONVERGENCE ON ENERGY      E(AU) {scf_energy_au:.13E} CYCLES {scf_cycles:3d}"]
    if opt_energy_au is not None:
        lines.append(f" * OPT END - CONVERGED * E(AU):  {opt_energy_au:.12E}  POINTS {opt_points:4d} *")
    if terminated:
        lines.append(" EEEEEEEEEE TERMINATION  DATE 21 12 2023 TIME 15:02:22.0")
    return "\n".join(lines) + "\n"


def copy_database(src, dst):
    """A copy of the SQLite database ``src`` as ``dst`` by SQLite's own backup: with what its write-ahead log holds, and
    also over a database that a server has open (a file copy over one leaves its old log beside the new file, and the
    next connection finds a "malformed" image)."""
    import sqlite3
    with sqlite3.connect(src, timeout=60) as a, sqlite3.connect(dst, timeout=60) as b:
        a.backup(b)
    a.close()
    b.close()
