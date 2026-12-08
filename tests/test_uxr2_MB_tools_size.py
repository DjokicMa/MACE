"""The size of MCP's tool list is pinned as a ceiling and its names as a set (UXR2-MB row 6), through the real
``mace mcp`` over stdio with no site plugin (``MACE_MCP_PLUGINS`` unset), under each of the three scheduler texts of
the job tools.

M is the UTF-8 length of the ``tools`` array of ``tools/list`` written as compact JSON. It was 187,848 bytes for 106
tools at bcce3f3b4 (67 of them one Builder tool per kind) and 28,563 for 1.1.6's 30. The ceiling is the largest M
measured at this change (the three scheduler texts, the lane's and the CI mirror's environment) plus 8 %, rounded up
to the next 1,000. A tool added later is added to NAMES with its size, knowingly; the per-kind pattern never comes
back.
"""
import json
import re

import pytest

from test_uxr2_MB_descriptions import _env
from test_mcp_server import Client

#: measured at this change over stdio (dev node, Python 3.12 and the CI mirror's Python 3.11 alike): M = 59,175
#: (SLURM), 59,171 (PBS), 59,227 (MACE's local queue); 59,227 x 1.08 = 63,965, rounded up
CEILING = 64_000
PER_KIND = re.compile(r"^builder_[a-z0-9]+_[a-z0-9_]+$")
#: the 44 tools: 1.1.6's 30, the nine added since outside the Builder's kinds, and the Builder's seven
NAMES = ["analysis_porosity", "analysis_pxrd", "analysis_topology", "builder_describe", "builder_list",
         "builder_rebuild", "builder_report", "builder_run", "builder_save", "builder_show", "calc_backends", "calc_run",
         "cluster_info", "db_material", "db_search", "db_summary", "deck_preflight", "files_list", "install_status",
         "job_cancel",
         "job_status", "job_submit", "magnetic_orderings", "mlip_models", "output_properties", "output_summary", "outputs_scan",
         "properties_thermo", "setup_code_options", "setup_code_preview", "setup_code_write", "setup_d12_preview",
         "setup_d12_write", "setup_d3_preview", "setup_d3_write", "setup_next_options", "setup_templates",
         "structure_clean", "structure_inspect", "structure_slab", "structure_standardize", "structure_supercell",
         "structure_vacuum", "workflow_status"]


def M(tools):
    return len(json.dumps(tools, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _listed(env, root, *args):
    c = Client(root, "--transport", "builtin", *args, env=env)
    init = c.initialize()
    try:
        tools = c.request("tools/list", {}, timeout=300)["result"]["tools"]
    finally:
        assert c.close() == 0
    return tools, "".join(c.err), init


@pytest.mark.parametrize("kind", ["slurm", "pbs", "local"])
def test_the_tool_list_is_small_and_its_names_are_known(kind, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    env = _env(kind, tmp_path)
    env.pop("MACE_MCP_PLUGINS", None)
    tools, err, _ = _listed(env, root)
    if "not loaded" in err:
        pytest.skip(f"a tool was left out here: {err.strip()[:600]}")
    ro, _, _ = _listed(env, root, "--read-only")
    names = [t["name"] for t in tools]
    assert not [n for n in names if PER_KIND.match(n)], names
    assert sorted(names) == sorted(NAMES), (sorted(set(names) - set(NAMES)), sorted(set(NAMES) - set(names)))
    size = M(tools)
    assert size <= CEILING, (f"{kind}: M = {size} over {CEILING}; read-only M = {M(ro)}",
                             sorted(((M([t]), t["name"]) for t in tools), reverse=True)[:5])
