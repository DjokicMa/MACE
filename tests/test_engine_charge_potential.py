"""CHARGE and POTENTIAL plan steps run (opt2d3's own properties types): the engine writes each deck with opt2d3 and
renders its job script from submit_prop.sh, as it does for CHARGE+POTENTIAL (route parity: a plan offers what opt2d3
and GUI Setup offer).

The parent is the diamond CRYSTAL OPT of ``tests/data/existing_calcs/dia_opt`` with a stand-in wavefunction (the
engine checks only that it exists and is not empty); each deck is compared with the one ``mace opt2d3 --calc-type
<type>`` writes from the same run when every question is answered with Enter (opt2d3's defaults).
"""
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from test_engine_codes import DATA, WID, crystal_parent, engine, env, plan, row_of, rows, settings_of  # noqa: F401

spec = pytest.importorskip("mace.workflow.spec")
pytestmark = pytest.mark.skipif(not hasattr(spec, "PLAN_D3_TYPES"),
                                reason="needs the plan's properties types (spec.PLAN_D3_TYPES, with CHARGE and "
                                       "POTENTIAL)")


def _opt2d3_deck(tmp_path, out, kind):
    """``mace opt2d3 --calc-type <kind>`` on ``out`` with Enter at every question; the deck it wrote."""
    work = tmp_path / ("opt2d3_" + kind.lower())
    work.mkdir()
    for suffix in (".out", ".d12", ".f9"):
        src = out.with_suffix(suffix)
        if src.is_file():
            (work / src.name).write_bytes(src.read_bytes())
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "opt2d3", "--calc-type", kind,
                           "--input", str(work / out.name), "--output-dir", str(work)], cwd=str(work),
                          input="\n" * 60, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-3000:]
    (deck,) = list(work.glob("*.d3"))
    return deck.read_text()


@pytest.mark.parametrize("kind", ["CHARGE", "POTENTIAL"])
def test_a_charge_or_potential_step_runs_on_submit_prop(env, kind, capsys):
    root, fake = env
    plan(root, ["OPT", kind], {}, version=None)
    eng = engine(root)
    parent_id = crystal_parent(eng, root, "3D")
    out = Path(row_of(root, parent_id)["output_file"])
    out.with_suffix(".f9").write_bytes(b"MACE test stand-in wavefunction\n")
    capsys.readouterr()
    eng.execute_workflow_step("dia_opt", parent_id)
    said = capsys.readouterr().out
    (row,) = [r for r in rows(root) if r["calc_type"] == kind]
    deck = Path(row["input_file"])
    assert deck.suffix == ".d3" and row["status"] == "submitted"
    # the job script is rendered from the properties template (no workflow_scripts/ here: the generator of that name)
    assert "generating with mace submit generator: submit_prop.sh" in said, said[-3000:]
    assert "submitcrystal23.sh" not in said
    assert deck.read_text() == _opt2d3_deck(root, out, kind)
