"""A follow-up of a parent whose deck has ATOMSPIN keeps the parent's starting spins (listed change
FP3-atomspin-follow-up; 1.1.6 dropped them, so the child started ferromagnetic).

Every case runs ``mace_cli opt2d12`` as a subprocess. The parent is ``tests/data/crystal_mag/``'s antiferromagnetic
NiO deck (``ATOMSPIN`` / ``2`` / ``1 1 2 -1``, the record CRYSTAL23 ran: that folder's README), or the hand-off's NiO
deck with the start of its CRYSTAL23 output (``tests/data/handoff_structures/``). CRYSTAL23 manual p. 99: ATOMSPIN
gives "atom labels and spin (1, 0, -1)" and "does not work with GUESSP".

1. ``--non-interactive --calc-type OPT``: the child's ATOMSPIN lines are the parent's, before the child's last END.
2. ``--config-file '{"calculation_type": "OPT", "atomspin": "none"}'``: no ATOMSPIN, and one line says why.
3. ``guessp_restart`` (the restart from the parent's density matrix) on the config route: GUESSP is kept, no
   ATOMSPIN is written, one line says why, and the restart is not refused.
4. A parent without ATOMSPIN: the child M_P3 wrote, byte for byte.
"""
import json
import shutil
import subprocess
import sys

import pytest

from helpers import REPO_ROOT
from test_fix_p3b_whole import BASE, MACE_CLI, TIMEOUT, _env

AFM = REPO_ROOT / "tests" / "data" / "crystal_mag" / "m117qm_cry_nio_afm_CRYSTAL_SP_symm_HSE06-D3_POB-TZVP-REV2.d12"
HANDOFF = REPO_ROOT / "tests" / "data" / "handoff_structures"
DIAMOND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.d12"
NOT_WRITTEN = "ATOMSPIN: the parent's starting spins are not written: "


def opt2d12(tmp_path, parent, *flags, config=None, files=(), name="w"):
    """``mace opt2d12 --d12-file parent.d12 <flags>`` in a folder of its own: (process, {child name: text})."""
    work = tmp_path / name
    work.mkdir()
    shutil.copyfile(parent, work / "parent.d12")
    for src, dst in files:
        if isinstance(src, bytes):
            (work / dst).write_bytes(src)
        else:
            shutil.copyfile(src, work / dst)
    args = list(flags)
    if config is not None:
        (work / "cfg.json").write_text(json.dumps(config))
        args += ["--config-file", "cfg.json"]
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "opt2d12", "--d12-file", "parent.d12", *args],
                       cwd=str(work), env=_env(tmp_path), capture_output=True, text=True, timeout=TIMEOUT)
    return p, {d.name: d.read_text() for d in sorted(work.glob("*.d12")) if d.name != "parent.d12"}


def atomspin_block(text):
    lines = text.splitlines()
    if "ATOMSPIN" not in lines:
        return None
    i = lines.index("ATOMSPIN")
    return lines[i:i + 3]


def test_a_follow_up_keeps_the_parents_starting_spins(tmp_path):
    parent = atomspin_block(AFM.read_text())
    assert parent == ["ATOMSPIN", "2", "1 1 2 -1"]
    p, children = opt2d12(tmp_path, AFM, "--non-interactive", "--calc-type", "OPT")
    assert p.returncode == 0 and len(children) == 1, p.stdout + p.stderr
    (child,) = children.values()
    assert atomspin_block(child) == parent, child
    lines = child.splitlines()
    assert lines.index("ATOMSPIN") < max(i for i, x in enumerate(lines) if x == "END") and "SPIN" in lines
    assert lines[-1] == "END"


def test_atomspin_none_on_the_config_route_drops_them(tmp_path):
    p, children = opt2d12(tmp_path, AFM, config={"calculation_type": "OPT", "atomspin": "none"})
    assert p.returncode == 0 and len(children) == 1, p.stdout + p.stderr
    (child,) = children.values()
    assert atomspin_block(child) is None, child
    assert NOT_WRITTEN + "atomspin none was chosen" in p.stdout + p.stderr, p.stdout + p.stderr


def test_a_guessp_restart_keeps_guessp_and_writes_no_atomspin(tmp_path):
    out = HANDOFF / "nio_afm_scf_start.out"
    p, children = opt2d12(tmp_path, HANDOFF / "nio_afm.d12", "--out-file", "parent.out",
                          config={"calculation_type": "SP", "guessp_restart": True},
                          files=[(out, "parent.out"), (b"\0" * 64, "parent.f9")])
    assert p.returncode == 0 and len(children) == 1, p.stdout + p.stderr
    (child,) = children.values()
    keys = [x.strip() for x in child.splitlines()]
    assert "GUESSP" in keys and atomspin_block(child) is None, child
    assert "GUESSP restart not used" not in p.stdout + p.stderr, p.stdout + p.stderr
    assert (NOT_WRITTEN + "the deck restarts from the parent's density matrix (GUESSP), and ATOMSPIN does not "
            "work with GUESSP (CRYSTAL23 manual p. 99)") in p.stdout + p.stderr, p.stdout + p.stderr


def test_a_parent_without_atomspin_writes_the_child_it_wrote_before(tmp_path):
    p, children = opt2d12(tmp_path, DIAMOND, "--non-interactive", "--calc-type", "SP")
    assert p.returncode == 0 and len(children) == 1, p.stdout + p.stderr
    (name, child), = children.items()
    assert child == (BASE / ("diamond_opt_followup_" + name)).read_text()
    assert "ATOMSPIN" not in p.stdout + p.stderr
