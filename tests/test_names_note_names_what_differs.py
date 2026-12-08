"""T-N6 names a fact that differs: when a run is not the structure of the material of its name and the two have
the same formula and atom count, the note says what differs (the periodic directions, else the cell) instead of
"(C, 2 atoms; here C, 2 atoms)".

Through `mace analyze --extract-properties --register` as a subprocess, a build of one folder and then a build
with a second folder added (an incremental build). Sources of the expected values (V2): the example suite's
outputs (examples/suite): diamond is a 3D crystal of 2 C atoms, graphene a 2D slab of 2 C atoms
(their decks' CRYSTAL and SLAB keywords); hBN (BN, 2 atoms) keeps today's note."""
import lzma
import shutil
from pathlib import Path

import pytest

from test_value_parity_routes import cli

REPO = Path(__file__).resolve().parent.parent
SUITE = REPO / "examples" / "suite"
SRC = {"A": "2-dense-3d/diamond/OPT/diamond_opt", "B": "3-slab-2d/graphene/OPT/graphene_opt",
       "C": "3-slab-2d/hBN/OPT/hBN_opt"}


@pytest.fixture(autouse=True)
def _readers():
    pytest.importorskip("ase", reason="the build reads a deck's structure with ase")
    pytest.importorskip("spglib", reason="the build compares two structures with spglib")


def put(tree, folder):
    d = tree / folder
    d.mkdir(parents=True)
    (d / "NiO_opt.out").write_bytes(lzma.decompress((SUITE / f"{SRC[folder]}.out.xz").read_bytes()))
    shutil.copyfile(SUITE / f"{SRC[folder]}.d12", d / "NiO_opt.d12")


def notes(p):
    return [ln.strip() for ln in (p.stdout + p.stderr).splitlines() if "is not the structure of the material" in ln]


def test_the_note_names_what_differs_when_formula_and_count_agree(tmp_path):
    tree = tmp_path / "proj"
    put(tree, "A")
    db = tmp_path / "materials.db"
    cli(tmp_path, "analyze", "--extract-properties", tree, "--register", "--db-path", db)
    put(tree, "B")
    put(tree, "C")
    got = notes(cli(tmp_path, "analyze", "--extract-properties", tree, "--register", "--db-path", db))
    graphene = [ln for ln in got if "/B/" in ln]
    hbn = [ln for ln in got if "/C/" in ln]
    assert len(graphene) == 1 and "the material NiO (C, 2 atoms, 3D; here 2D): recorded as NiO_B" in graphene[0], got
    assert len(hbn) == 1 and "the material NiO (C, 2 atoms; here BN, 2 atoms): recorded as NiO_C" in hbn[0], got
