"""RF456-R2-6: one rule for an opt2d12 configuration file's ``dispersion_form`` on every
route that reads the file. F456-177's rule (``CRYSTALOptToD12.config_dispersion_form``): a file that names a D3
form beside a functional written without D3, and has no ``dispersion`` key, turns D3 on with that form; a form with
``"dispersion": false`` is refused. Routes: ``mace next`` after a CRYSTAL run and ``mace next --code crystal`` after a
Quantum ESPRESSO run (``--config-file``, through ``mace_cli``), and a workflow's CRYSTAL step after a QE step
(``settings_file``, the chain ``tests/test_fix_p456n_overrides.py`` runs).

The deck's records are the manual's: PBE0 (p. 135) and ``DFTD3 / VERSION / 3 / END``, "(3) D3 with
zero-damping" (p. 152); the reference deck is the same route's for the functional named ``PBE0-D3`` with the same
form (the file every route already turned into a D3ZERO deck)."""
import json
import lzma
import os
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT
from test_fix_p456n_overrides import _refused, _water, pseudo  # noqa: F401  (pseudo is a fixture)
from test_mixed_code_e2e import SMOKE, SMOKE_QE, _ase

DIAMOND = REPO_ROOT / "tests" / "data" / "crystal17" / "2-dense-3d" / "diamond" / "OPT"
FORM = {"functional": "PBE0", "dispersion_form": "D3ZERO"}
NAMED = {"functional": "PBE0-D3", "dispersion_form": "D3ZERO"}
OFF = {"functional": "PBE0", "dispersion": False, "dispersion_form": "D3ZERO"}
D3ZERO = ["DFTD3", "VERSION", "3", "END"]


def _off_sentence():
    from mace.codes.crystal.d12.CRYSTALOptToD12 import DISPERSION_FORM_OFF
    return DISPERSION_FORM_OFF.format(form="D3ZERO")


def _next(tmp_path, parent, cfg):
    """``mace next <parent output> --calc-type SP --batch --config-file cfg.json``: (exit code, output, deck lines)."""
    tmp_path.mkdir(parents=True)
    if parent == "crystal":
        (tmp_path / "diamond_opt.out").write_bytes(lzma.decompress((DIAMOND / "diamond_opt.out.xz").read_bytes()))
        shutil.copy(DIAMOND / "diamond_opt.d12", tmp_path / "diamond_opt.d12")
        args, given = ["diamond_opt.out"], {"diamond_opt.d12"}
    else:
        given = set()
        for f in SMOKE.glob(SMOKE_QE + ".*"):
            shutil.copy(f, tmp_path / f.name)
            given.add(f.name)
        shutil.copy(SMOKE / "water.cif", tmp_path / "water.cif")
        args = [SMOKE_QE + ".pwo", "--code", "crystal"]
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    (tmp_path / "site.toml").write_text("")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(HOME=str(tmp_path), MACE_SITE_CONFIG=str(tmp_path / "site.toml"))
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "next", *args, "--calc-type", "SP",
                        "--batch", "--config-file", "cfg.json"], cwd=str(tmp_path), env=env, capture_output=True,
                       text=True, timeout=600)
    decks = [d for d in sorted(tmp_path.glob("*.d12")) if d.name not in given]
    lines = [ln.strip() for ln in decks[0].read_text().splitlines()] if len(decks) == 1 else None
    return p.returncode, p.stdout + p.stderr, lines


def _blocks(lines):
    """The DFT block (DFT to ENDDFT) and the DFTD3 block (DFTD3 to its END), or None for a block not written."""
    dft = lines[lines.index("DFT"):lines.index("ENDDFT") + 1] if "DFT" in lines else None
    d3 = lines[lines.index("DFTD3"):lines.index("END", lines.index("DFTD3")) + 1] if "DFTD3" in lines else None
    return dft, d3


@pytest.mark.parametrize("parent", ["crystal", "qe"])
def test_mace_next_turns_d3_on_with_the_named_form(tmp_path, parent):
    _ase()
    rc, out, lines = _next(tmp_path / "form", parent, FORM)
    assert rc == 0 and lines, out[-3000:]
    ref_rc, ref_out, ref = _next(tmp_path / "named", parent, NAMED)
    assert ref_rc == 0 and ref, ref_out[-3000:]
    dft, d3 = _blocks(lines)
    assert "PBE0" in dft and d3 == D3ZERO, (dft, d3)
    assert (dft, d3) == _blocks(ref)


@pytest.mark.parametrize("parent", ["crystal", "qe"])
def test_mace_next_refuses_the_form_with_dispersion_false(tmp_path, parent):
    _ase()
    rc, out, lines = _next(tmp_path / "off", parent, OFF)
    assert rc != 0 and lines is None, out[-3000:]
    assert _off_sentence() in " ".join(out.split()), out[-3000:]


def test_a_workflow_steps_settings_file_turns_d3_on(tmp_path, pseudo):  # noqa: F811
    (tmp_path / "form").mkdir()
    (tmp_path / "named").mkdir()
    _, deck = _water(tmp_path / "form", "SP_3", {}, settings=FORM)
    _, ref = _water(tmp_path / "named", "SP_3", {}, settings=NAMED)
    dft, d3 = _blocks(deck)
    assert "PBE0" in dft and d3 == D3ZERO, (dft, d3)
    assert (dft, d3) == _blocks(ref)


def test_a_workflow_steps_settings_file_refuses_the_form_with_dispersion_false(tmp_path):
    err = _refused(tmp_path, {}, settings=OFF)
    assert err == "steps.SP_3.settings_file.dispersion_form: " + _off_sentence()
