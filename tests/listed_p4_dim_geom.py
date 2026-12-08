"""Adapters for the P4-C1b listed-change pins (tests/data/listed_changes/P4-dim-gui.json,
P4-dim-threshold.json): each takes the case text and returns the value the pin compares. The CIF
readers need ase, which CI's base test set does not install: without it the pin's cases are skipped."""
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _atoms(text):
    import pytest
    pytest.importorskip("ase")
    from ase.io import read
    atoms = read(io.StringIO(text), format="cif")
    return atoms[-1] if isinstance(atoms, list) else atoms


def _hint(text):
    from mace.gui.structures import dimensionality_hint
    atoms = _atoms(text)
    return dimensionality_hint(atoms.cell.array, atoms.positions, tuple(bool(p) for p in atoms.pbc),
                               numbers=atoms.numbers)


def hint_of_cif(text):
    """The GUI hint's ``[dim, vacuum_axes]`` for a CIF's text."""
    h = _hint(text)
    return [h["dim"], h["vacuum_axes"]]


def hint_gaps_of_cif(text):
    """The GUI hint's ``vacuum`` numbers (Å per axis) for a CIF's text."""
    return _hint(text)["vacuum"]


def setup_accepts(text, dim):
    """True when Setup (``gui.structures.standardize_for_dim``) sets the CIF up as ``dim``, False when it
    refuses the cell (``OrientError``)."""
    from mace.gui import structures as S
    atoms = _atoms(text)
    try:
        S.standardize_for_dim(atoms.numbers, atoms.positions, atoms.cell.array,
                              [bool(p) for p in atoms.pbc], dim)
    except S.OrientError:
        return False
    return True


def _cli(args, cif_text):
    """Run ``mace_cli`` on the CIF text in a fresh folder; ``(exit code, stderr's last line, JSON on stdout
    or None)``."""
    with tempfile.TemporaryDirectory(prefix="p4dim-") as d:
        p = Path(d) / "s.cif"
        p.write_text(cif_text)
        env = {k: v for k, v in os.environ.items()
               if k not in ("PYTHONPATH", "MACE_XTB", "MACE_DFTB", "MACE_MLIP_PYTHON")}
        for k in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME"):
            env[k] = str(Path(d) / k.lower())
        argv = [a.replace("{cif}", str(p)) for a in args]
        r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", *argv], cwd=d, env=env,
                           capture_output=True, text=True, timeout=300)
        try:
            out = json.loads(r.stdout) if r.stdout.strip().startswith("{") else None
        except ValueError:
            out = None
        last = (r.stderr.strip().splitlines() or [""])[-1]
        return r.returncode, last, out


def cli_refusal(text, *args):
    """``[exit code, stderr's last line]`` of ``mace_cli *args`` (``{cif}`` is the CIF ``text`` written to a
    temporary file)."""
    _atoms(text)
    code, last, _ = _cli(args, text)
    return [code, last]


def calc_report_vacuum(text, *args):
    """``settings.dimensionality_vacuum_A`` of a ``mace calc sp -b uff --json`` report on the CIF ``text``
    (``args``: extra flags)."""
    _atoms(text)
    code, last, out = _cli(["calc", "sp", "{cif}", "-b", "uff", "--json", *args], text)
    assert code == 0, last
    return out["provenance"]["settings"]["dimensionality_vacuum_A"]


def preopt_report_vacuum(text, *args):
    """``dimensionality_vacuum_A`` of a ``mace preopt --json`` report on the CIF ``text``."""
    _atoms(text)
    code, last, out = _cli(["preopt", "{cif}", "--json", *args], text)
    assert code == 0, last
    return out["dimensionality_vacuum_A"]
