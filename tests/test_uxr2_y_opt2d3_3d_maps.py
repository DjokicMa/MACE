"""`mace opt2d3` CHARGE and POTENTIAL do not ask a 3D parent for its non-periodic directions (U-347; Upgrading
sentence S-25).

Before: for the example suite's diamond (a 3D crystal) the ECH3 and POT3 questions went on with "For
slabs/polymers/molecules, define non-periodic directions" (SCALE or RANGE) and "Scale factor for non-periodic
directions [3.0]", once per map, though a 3D grid has no such direction. Now a 3D parent is not asked: piped answers
are two lines shorter per map, and the deck is the one the questions' defaults wrote (--non-interactive's). A slab
parent (the suite's hBN) is still asked.

Every run is `mace_cli opt2d3` as a subprocess on the suite's outputs, with a placeholder wavefunction beside them.
"""
import lzma
import shutil

import pytest

from helpers import REPO_ROOT, mace_env, run_mace

SUITE = REPO_ROOT / "examples" / "suite"
DIAMOND_SP = SUITE / "2-dense-3d" / "diamond" / "SP"
HBN_SP = SUITE / "3-slab-2d" / "hBN" / "SP"
ASKED = "For slabs/polymers/molecules, define non-periodic directions:"


def staged(tmp_path, name, folder, stem):
    work = tmp_path / name
    work.mkdir()
    with lzma.open(folder / f"{stem}.out.xz") as fh:
        (work / f"{stem}.out").write_bytes(fh.read())
    shutil.copy(folder / f"{stem}.d12", work / f"{stem}.d12")
    (work / f"{stem}.f9").write_text("fort9 placeholder\n")
    return work


def decks(work):
    return {p.name: p.read_text() for p in sorted((work / "out").glob("*.d3"))}


@pytest.mark.parametrize("kind", ["CHARGE", "POTENTIAL", "CHARGE+POTENTIAL"])
def test_a_3d_parent_is_not_asked_for_non_periodic_directions(tmp_path, kind):
    env = mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none")
    work = staged(tmp_path, "ask", DIAMOND_SP, "diamond_sp")
    proc = run_mace("opt2d3", "-i", "diamond_sp.out", "-t", kind, "-o", "out", cwd=work, env=env, stdin="\n" * 60)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0 and decks(work), out
    assert ASKED not in out and "Scale factor for non-periodic directions" not in out
    unattended = staged(tmp_path, "batch", DIAMOND_SP, "diamond_sp")
    batch = run_mace("opt2d3", "-i", "diamond_sp.out", "-t", kind, "-o", "out", "--non-interactive",
                     cwd=unattended, env=env, stdin=None)
    assert batch.returncode == 0, batch.stdout + batch.stderr
    assert decks(work) == decks(unattended)


def test_a_slab_parent_is_still_asked(tmp_path):
    env = mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none")
    work = staged(tmp_path, "slab", HBN_SP, "hBN_sp")
    proc = run_mace("opt2d3", "-i", "hBN_sp.out", "-t", "CHARGE", "-o", "out", cwd=work, env=env, stdin="\n" * 60)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0 and decks(work), out
    assert out.count(ASKED) == 1
