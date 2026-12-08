"""docs/QE.md's defaults table says when an OPT relaxes the cell, as `mace convert --explain-defaults` does.

With the default functional (HSE06, a hybrid) an OPT relaxes the atoms only and writes no stress tolerance; with a
functional that is not a hybrid (PBE) it relaxes the cell, to 0.5 kbar. The table's OPT column gives the value with
its note, and `tests/test_code_docs.py` compares the value before the note with the resolved default.
"""
import pytest

from helpers import REPO_ROOT, mace_env, run_mace

CIF = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
DOC = (REPO_ROOT / "docs" / "QE.md").read_text(encoding="utf-8")


def _explained(tmp_path, *flags):
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    env = mace_env(tmp_path, USER="tester", COLUMNS="1000", MACE_SITE_CONFIG="none")
    r = run_mace("convert", "--code", "qe", "--explain-defaults", CIF, "--calc-type", "OPT", *flags,
                 cwd=tmp_path, env=env, stdin=None, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    return {line.split(":", 1)[0].strip(): line.split(":", 1)[1].strip()
            for line in r.stdout.splitlines() if line.startswith("  ") and ":" in line}


def test_the_hybrid_default_relaxes_the_atoms_only_and_a_gga_the_cell(tmp_path):
    hybrid = _explained(tmp_path / "hse")
    gga = _explained(tmp_path / "pbe", "--method-functional", "PBE")
    assert hybrid["Functional"].startswith("HSE06 ") and gga["Functional"].startswith("PBE ")
    assert hybrid["Relax the cell"].startswith("No ") and gga["Relax the cell"].startswith("Yes ")
    assert hybrid["Stress tolerance"].startswith("- ") and gga["Stress tolerance"].startswith("0.5 kbar ")


def test_the_table_gives_both():
    assert "| Relax the cell | `--opt-cell-relax` | - | Yes (No with a hybrid functional, the default) |" in DOC
    assert "| Stress tolerance | `--qe-press-conv-thr` | - | 0.5 kbar (when the cell is relaxed) |" in DOC
