"""UXR2-FIX6a row 7 (U6-V1-3, U6-EH-2, U6-EH-5): three texts made true.

1. MCP ``job_submit`` (over stdio, each scheduler's text): its description and its ``progress`` argument say again
   that ``progress`` implies ``track`` (the tool records the jobs whenever ``progress`` is given); the tool list
   stays under the ceiling of ``tests/test_uxr2_MB_tools_size.py``.
2. ``mace.builder.funnel``'s docstring no longer says the workflow's CIF start converts every CIF as a 3D crystal
   (the ``"dimensionality": "CRYSTAL"`` of ``run_mace.create_quick_workflow_plan`` is gone; each CIF is detected).
3. The refusal of a SLAB, POLYMER or MOLECULE deck the reader cannot expand says why now that every layer, rod and
   point group of CRYSTAL's tables is read: the group is outside the tables (layer group 0 or 81) or not checked
   against CRYSTAL, or its atoms or cell cannot be read; never "only in group 1".
"""
import shutil
from pathlib import Path

import pytest

from test_uxr2_MB_descriptions import _env
from test_uxr2_MB_tools_size import CEILING, M, _listed

LOW = Path(__file__).parent / "data" / "low_dim_groups"


@pytest.mark.parametrize("kind", ["slurm", "pbs", "local"])
def test_job_submit_says_progress_implies_track(kind, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    env = _env(kind, tmp_path)
    env.pop("MACE_MCP_PLUGINS", None)
    tools, err, _ = _listed(env, root)
    if "not loaded" in err:
        pytest.skip(f"a tool was left out here: {err.strip()[:600]}")
    (submit,) = [t for t in tools if t["name"] == "job_submit"]
    assert "progress plans the next steps (and implies track)" in submit["description"], submit["description"]
    assert submit["inputSchema"]["properties"]["progress"]["description"] == \
        "workflow template for the next steps (implies track)"
    assert M(tools) <= CEILING, M(tools)


def test_the_funnel_docstring_names_no_fixed_dimensionality():
    from mace.builder import funnel
    doc = " ".join(funnel.__doc__.split())
    assert '"dimensionality": "CRYSTAL"' not in doc and "as a 3D crystal unless told" not in doc
    assert "detects each CIF's dimensionality as ``mace convert --batch`` does" in doc


def _slab(tmp_path, group):
    lines = (LOW / "graphene_lg47.d12").read_text().splitlines()
    assert lines[1] == "SLAB" and lines[2] == "47"
    lines[2] = str(group)
    path = tmp_path / f"graphene_lg{group}.d12"
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.parametrize("group", [0, 81])
def test_a_slab_deck_outside_crystals_layer_groups_is_refused_with_the_reason(tmp_path, group):
    pytest.importorskip("ase")
    from mace.preopt.structure_util import d12_atoms
    with pytest.raises(ValueError) as err:
        d12_atoms(_slab(tmp_path, group))
    assert str(err.value) == (
        f"graphene_lg{group}.d12 is a SLAB deck in layer group {group}: MACE reads a SLAB deck only in one of "
        "CRYSTAL's layer groups 1 to 80 that it has checked against CRYSTAL, and only when its atoms and cell can be "
        "read. Use the .out of its run instead (CRYSTAL prints every atom there)")


def test_a_slab_deck_whose_cell_cannot_be_read_is_refused_with_the_reason(tmp_path):
    pytest.importorskip("ase")
    from mace.preopt.structure_util import d12_atoms
    path = _slab(tmp_path, 47)
    path.write_text(path.read_text().replace("2.46120000 4.26292264", "2.46120000 0.0"))
    shutil.copyfile(LOW / "graphene_lg47.out", path.with_suffix(".out"))
    with pytest.raises(ValueError) as err:
        d12_atoms(path)
    assert str(err.value).startswith("graphene_lg47.d12 is a SLAB deck in layer group 47: MACE reads a SLAB deck only "
                                     "in one of CRYSTAL's layer groups 1 to 80 that it has checked against CRYSTAL, "
                                     "and only when its atoms and cell can be read. graphene_lg47.out, the output of "
                                     "its run, has the structure"), str(err.value)
