"""MAG-d row 4: ``mace convert --code qe --cif-dir`` with an order set (MAG-SPEC §11.2), ``mace_cli`` as a subprocess.

The six files of SPEC §11.2's sample (MAG-b's folder) under one rule: the summary of ``folder_summary.txt`` with
Quantum ESPRESSO's symmetry column, 12 inputs; diamond and the magnetic CIF with its own moments are written exactly
as a run without the rule writes them; without a pick rule nothing is written and the exit status is 2.
"""
import shutil

import pytest

from helpers import REPO_ROOT
from mace.magnetic import texts
from test_cli_code_qe import child_env, mace
from test_mag_b_cli_block import folder  # noqa: F401  (the six files of SPEC §11.2's sample)

GOLD = REPO_ROOT / "tests" / "data" / "mag_golden"
RULE = ("--magnetic-order", "antiferromagnetic", "--magnetic-cell", "2x", "--magnetic-with-fm")


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the orderings are searched with spglib")


def _copy(folder, dest):
    d, files = folder
    dest.mkdir()
    for f in files:
        shutil.copyfile(f, dest / f.name)
    return dest


def _inputs(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*.pwi"))


@pytest.fixture(scope="module")
def ruled(folder, tmp_path_factory):  # noqa: F811
    tmp = tmp_path_factory.mktemp("ruled")
    src = _copy(folder, tmp / "cifs")
    out = tmp / "out"
    p = mace(child_env(tmp), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--cif-dir", str(src),
             "--output-dir", str(out), *RULE, "--magnetic-pick", "first:2", cwd=tmp)
    return tmp, src, out, p


def test_the_summary_and_twelve_inputs(ruled):
    _, _, out, p = ruled
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    summary = (GOLD / "folder_summary.txt").read_text(encoding="utf-8").rstrip("\n").split("\n")
    rows = [ln for ln in p.stdout.splitlines() if ln.startswith("  ") and ln[2:3] != " "]
    for want in summary[1:-1]:                  # the columns and one row per file, at 80 columns
        assert any(ln[:60] == want[:60] for ln in rows), want
    flat = " ".join(p.stdout.split())
    assert " ".join(summary[0].split()) in flat and " ".join(summary[-1].split()) in flat
    inputs = _inputs(out)
    assert len(inputs) == 12, inputs
    for stem, ids in (("Fe3O4", ("FM", "AFM-1", "AFM-2")), ("NiO", ("FM", "AFM-1", "AFM-2")),
                      ("NiO_prim", ("FM", "AFM-1", "AFM-2")), ("big", ("FM",))):
        for oid in ids:
            assert any(i.startswith("%s/%s/" % (stem, oid)) and i.endswith("_%s.pwi" % oid) for i in inputs), (stem,
                                                                                                             oid)


@pytest.mark.parametrize("name", ["diamond.cif", "NiO_afm.mcif"])
def test_a_file_written_as_usual_is_byte_identical(ruled, tmp_path, name):
    tmp, src, out, _ = ruled
    alone = tmp_path / "alone"
    alone.mkdir()
    shutil.copyfile(src / name, alone / name)
    q = mace(child_env(tmp), "convert", "--code", "qe", "--batch", "--calc-type", "SP", name, cwd=alone)
    assert q.returncode == 0, q.stderr[-2000:]
    mine = sorted(p.name for p in alone.iterdir() if p.name != name)
    assert mine and all((out / n).read_bytes() == (alone / n).read_bytes() for n in mine), mine


def test_without_a_pick_rule_nothing_is_written(folder, tmp_path):  # noqa: F811
    src = _copy(folder, tmp_path / "cifs")
    out = tmp_path / "out"
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--cif-dir", str(src),
             "--output-dir", str(out), *RULE, cwd=tmp_path)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert p.stderr.strip() == texts.T33["need_pick"]
    assert not out.exists() or not any(out.rglob("*.pwi"))
