"""MAG-c row 4b: a CRYSTAL follow-up of a deck a magnetic study lists stays a run of its ordering (MAG-SPEC §5.3,
§11.3, C2M-25), ``mace_cli opt2d12`` as a subprocess on a run of the study's AFM-2 folder.

The parent: the hand-off's antiferromagnetic NiO deck (``nio_afm.d12``, ATOMSPIN) and the start of its real
CRYSTAL23 output, as ``NiO/AFM-2/nio.d12`` of a study written by ``mace.magnetic.study`` and listed there. The
follow-up SP carries the parent's ATOMSPIN and gets ``magnetic_ordering.json`` beside it: ``study.find`` names
AFM-2 with ``carried_from``; its deck equals the one written for the same run outside any study (the call adds a
file, never a deck line). Outside a study, or with spin switched off, no pointer is written; outside a study
``mace.magnetic`` is not imported."""
import json
import subprocess
import sys

import pytest

from helpers import mace_env
from test_fix_p456b_atomspin import MACE_CLI, TIMEOUT, _parent, atomspin_block, opt2d12

PROBE = ("import atexit, os, runpy, sys\n"
         "atexit.register(lambda: print('MAGNETIC_MODULES', sorted(m for m in sys.modules if m.startswith("
         "'mace.magnetic')), file=sys.stderr))\n"
         "sys.argv = sys.argv[1:]\n"
         "sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))\n"
         "runpy.run_path(sys.argv[0], run_name='__main__')\n")


pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")


def _study(root):
    """``root/NiO/`` with the study of NiO.cif's AFM-2 and the hand-off deck and output in ``AFM-2/``, listed."""
    from mace.magnetic import study
    from test_mag_b_study import nio_file, read
    root.mkdir(parents=True)
    src = nio_file(root)
    st = study.plan(read(src), study.Request(order="antiferromagnetic", cell="2x", pick=("AFM-2",)),
                    code="crystal", source=src)
    study.write(st, study.pick(st), root, name="NiO")
    work = _parent(root / "NiO" / "AFM-2")
    study.add_inputs(root / "NiO", "AFM-2", [work / "nio.d12"])
    return work


def test_the_follow_up_of_a_study_deck_gets_the_pointer(tmp_path):
    from mace.magnetic import study
    work = _study(tmp_path / "s")
    p, text, decks = opt2d12(work)
    assert p.returncode == 0, text[-3000:]
    assert len(decks) == 1, decks
    child = work / next(iter(decks))
    assert atomspin_block(decks[child.name]) is not None
    pointer = json.loads((work / "magnetic_ordering.json").read_text(encoding="utf-8"))
    assert child.name in pointer["inputs"]
    found = study.find(child)
    assert found is not None and found[1]["id"] == "AFM-2" and found[1]["carried_from"] == "nio.d12"
    plain = _parent(tmp_path / "plain")
    q, _, theirs = opt2d12(plain)
    assert q.returncode == 0
    assert theirs == decks and not (plain / "magnetic_ordering.json").exists()


def test_a_follow_up_in_no_study_writes_nothing_and_imports_nothing(tmp_path):
    work = _parent(tmp_path / "w")
    p = subprocess.run([sys.executable, "-c", PROBE, str(MACE_CLI), "--no-banner", "opt2d12", "--d12-file", "nio.d12",
                        "--out-file", "nio.out", "--non-interactive", "--calc-type", "SP"], cwd=str(work),
                       env=mace_env(work.parent), capture_output=True, text=True, timeout=TIMEOUT)
    assert p.returncode == 0, p.stderr[-3000:]
    assert "MAGNETIC_MODULES []" in p.stderr, p.stderr[-500:]
    assert not (work / "magnetic_ordering.json").exists()


def test_a_follow_up_with_spin_off_gets_no_pointer(tmp_path):
    work = _study(tmp_path / "s")
    p, text, decks = opt2d12(work, config={"calculation_type": "SP", "spin_polarized": False,
                                           "is_spin_polarized": False})
    assert p.returncode == 0, text[-3000:]
    assert decks and all(atomspin_block(t) is None for t in decks.values())
    assert not (work / "magnetic_ordering.json").exists()
