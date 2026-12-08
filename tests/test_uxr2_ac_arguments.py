"""U-397 (UXR-CLI-133): every argument of the tools MACE's own ``mace/mcp_server/tools/*.py`` register carries a
description, as ``tools/list`` answers over the real ``mace mcp`` stdio server; the 42 arguments that had none get
one sentence each of at most 90 characters, and ``db_search``'s ``after`` gets its type. The Builder's per-kind tools
(``mace/builder/mcp.py``) and site plugins are left out. Source of the 42: the audit's list, measured again at the
package's base (``p0b.py``: 42 arguments without a description)."""
import pytest

import test_mcp_server as M

ADDED = {
    "files_list": ("recursive", "limit"),
    "structure_standardize": ("kind",),
    "structure_slab": ("hkl", "layers", "termination", "symmetric", "terminations_only"),
    "structure_clean": ("relax_cell", "keep_symmetry", "charge", "steps", "threads"),
    "setup_templates": ("kind",),
    "setup_d12_write": ("output_dir",),
    "setup_d3_write": ("output_dir",),
    "deck_preflight": ("paths", "static_only", "recursive"),
    "job_submit": ("paths", "track", "max_running"),
    "job_cancel": ("job_ids",),
    "workflow_status": ("workflow_id",),
    "cluster_info": ("view",),
    "outputs_scan": ("directory", "recursive"),
    "output_properties": ("path", "names", "full"),
    "db_search": ("query", "dimensionality", "calc_type", "calc_status", "sg_min", "sg_max", "property", "sort",
                  "direction", "limit"),
    "db_material": ("material_id", "max_properties"),
}


def _own_tools():
    """The names of the tools ``mace/mcp_server/tools/*.py`` register (``register_all`` and the wrappers' plugin
    lines of ``plugins.py``)."""
    from mace.mcp_server import plugins
    from mace.mcp_server.registry import Registry, load_plugins
    from mace.mcp_server.tools import register_all
    reg = Registry()
    register_all(reg)
    load_plugins(reg, [s for s in plugins.PLUGINS if s.target.startswith("mace.mcp_server.tools.")])
    return set(reg.names())


@pytest.fixture(scope="module")
def listed(tmp_path_factory):
    root = tmp_path_factory.mktemp("acargs")
    c = M.Client(root, "--transport", "builtin")
    c.initialize()
    tools = {t["name"]: t for t in c.request("tools/list")["result"]["tools"]}
    assert c.close() == 0
    return tools


def test_every_argument_of_maces_own_tools_has_a_description(listed):
    own = _own_tools()
    assert sum(len(v) for v in ADDED.values()) == 42 and set(ADDED) <= own
    bare = [f"{name}.{arg}" for name in sorted(own) for arg, prop in
            listed[name]["inputSchema"]["properties"].items() if not (prop.get("description") or "").strip()]
    assert bare == []


def test_the_new_descriptions_are_one_short_sentence(listed):
    for name, args in ADDED.items():
        for arg in args:
            text = listed[name]["inputSchema"]["properties"][arg]["description"]
            assert len(text) <= 90, (name, arg, len(text))
            assert text.strip() == text and ". " not in text and not text.endswith("."), (name, arg, text)


def test_db_search_after_has_a_type(listed):
    after = listed["db_search"]["inputSchema"]["properties"]["after"]
    assert "type" in after and "string" in after["type"], after
