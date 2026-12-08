"""FIX-P456e (e2), F456-30's guard: no MCP tool can acknowledge a license for the user.

An academic-only or non-commercial component is acknowledged only by the user's own act: ``mace build setup <tool>
--accept-academic-license`` or the GUI's dialog (``licenses.ACK_HOW``). The code paths that record one are
``licenses.acknowledge`` and the Builder's setup hooks that call it. This scan (the source, by ``ast``) fails if a
module of ``mace/mcp_server`` or ``mace/builder/mcp.py`` names any of them, so an agent can never acknowledge for the
user. Sources (V2): the hooks are the registry's own (``mace.builder.setup_hooks()``).
"""
import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _scan(path):
    """(names used, modules imported) of a source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names, mods = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            mods.add(("." * node.level) + (node.module or ""))
            for a in node.names:
                names.add(a.name)
                mods.add((node.module or "") + "." + a.name)
        elif isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and ":" in node.value:
            mod, _, fn = node.value.rpartition(":")      # a "module:function" reference
            mods.add(mod)
            names.add(fn)
    return names, mods


def _imports(mods, module):
    short = module.rsplit(".", 1)[-1]
    return any(m == module or m.endswith("." + short) or m == "." + short for m in mods)


def test_no_mcp_module_reaches_an_acknowledgment():
    from mace import builder
    hooks = [fn.rsplit(":", 1) for fn in builder.setup_hooks().values()]
    gates = hooks + [["mace.builder.licenses", "acknowledge"], ["mace.utils.license_ack", "record"]]
    files = sorted((REPO / "mace" / "mcp_server").rglob("*.py")) + [REPO / "mace" / "builder" / "mcp.py"]
    hits = {}
    for f in files:
        names, mods = _scan(f)
        found = sorted(f"{m}:{fn}" for m, fn in gates if fn in names and _imports(mods, m))
        if found:
            hits[str(f.relative_to(REPO))] = found
    assert hooks and not hits, hits


def test_the_scan_sees_a_call_it_must_refuse(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("from mace.builder import licenses\nlicenses.acknowledge('epinet', 'mcp')\n", encoding="utf-8")
    names, mods = _scan(bad)
    assert "acknowledge" in names and _imports(mods, "mace.builder.licenses")
