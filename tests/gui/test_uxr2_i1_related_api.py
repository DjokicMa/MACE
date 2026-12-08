"""/api/related for a cube whose material has several SCF runs (U-107, EXT2-20; API, no browser).

The example suite's hBN CHARGE+POTENTIAL density cube: its own name finds no SCF output (``hBN_charge+potential.out``
is a properties output), the material's SCF runs a folder up are several, and the properties run that wrote the cube
is one: the answer is that run, without a question, the SCF runs kept as candidates. A cube with no properties output
beside it keeps the question.
"""
import lzma
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("numpy")
pytestmark = pytest.mark.gui

SUITE_HBN = Path(__file__).resolve().parents[2] / "examples" / "suite" / "3-slab-2d" / "hBN"
CUBE = "hBN_charge+potential_DENS.CUBE"


def _unpacked(src: Path, dst: Path):
    for p in src.rglob("*"):
        if p.is_file() and p.suffix in (".xz", ".out", ".d12", ".d3"):
            out = dst / p.relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            if p.suffix == ".xz":
                out = out.with_suffix("")
                out.write_bytes(lzma.decompress(p.read_bytes()))
            else:
                shutil.copyfile(p, out)


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("related_i1")
    root = tmp / "root"
    _unpacked(SUITE_HBN, root / "hBN")
    lone = root / "lone"                      # the cube without the run that wrote it, beside the SCF runs
    (lone / "CHARGE+POTENTIAL").mkdir(parents=True)
    for t in ("SP", "OPT"):
        shutil.copytree(root / "hBN" / t, lone / t)
    shutil.copyfile(root / "hBN" / "CHARGE+POTENTIAL" / CUBE, lone / "CHARGE+POTENTIAL" / CUBE)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1",
                                   MACE_GUI_MAX_WORKERS="2")
    yield root, base
    proc.terminate()
    proc.wait(timeout=15)


def _related(base, path):
    st, _, r = U.req(base, f"api/related?path={path}")
    assert st == 200, (st, r)
    return r


@H.needs_ase
def test_the_run_that_wrote_the_cube_settles_it(served):
    root, base = served
    r = _related(base, f"hBN/CHARGE%2BPOTENTIAL/{CUBE.replace('+', '%2B')}")
    assert r["state"] == "found", r
    assert r["source"] == "hBN/CHARGE+POTENTIAL/hBN_charge+potential.out", r["source"]
    assert r["via"] == "the properties run that wrote it", r["via"]
    assert len(r["candidates"]) > 1 and r["structure"]["symbols"], r["candidates"]


@H.needs_ase
def test_a_cube_with_no_properties_run_keeps_the_question(served):
    root, base = served
    r = _related(base, f"lone/CHARGE%2BPOTENTIAL/{CUBE.replace('+', '%2B')}")
    assert r["state"] == "ambiguous" and r["structure"] is None, r
