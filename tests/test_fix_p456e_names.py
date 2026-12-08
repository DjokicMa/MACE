"""FIX-P456e (e2), F456-121: the MCP run tool and class apply keep a result's chain, residue and atom names.

``mace build run`` writes a named result (a biomolecule: both ``labels`` and ``groups``, BK110) as extended XYZ with
both arrays (``store._structure_bytes``, BK36's one writer); the MCP run tool wrote the same structure with element
numbers only (``mcp_server.tools.structure.write_structure``), and applying a material class read a file back
without its names. ``bio.nucleic`` (no optional package: fiber models shipped with MACE) builds a named helix.

Sources (V2): the names are the kind's own result (built here in-process); the file the CLI writes is the
comparison for the MCP one (the same writer).
"""
import json

import pytest


def _helix():
    from mace import builder
    return builder.run(builder.get("bio.nucleic"), values={"nucleic.sequence": "ACGT"})


def test_the_mcp_run_tool_writes_the_names(tmp_path):
    pytest.importorskip("ase")
    from mace import builder
    from mace.builder import cli
    from mace.gui import history
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.server import Dispatcher
    want = _helix().structure
    assert want.labels and want.groups
    kind = builder.get("bio.nucleic").id
    before = history.root()
    history.configure(None)
    try:
        res = Dispatcher(ServerConfig(root=tmp_path)).call_tool("builder_run", {
            "kind": kind, "settings": {"nucleic_sequence": "ACGT"}, "output": "h.extxyz"})
    finally:
        history.configure(before)
    assert not res.get("isError"), json.dumps(res)[:2000]
    got = cli.read_structure(tmp_path / "h.extxyz")
    assert (got.labels, got.groups) == (want.labels, want.groups)
    assert got.numbers == want.numbers


def test_class_apply_reads_the_names_back(tmp_path):
    pytest.importorskip("ase")
    from mace.builder import classes, store
    want = _helix().structure
    data, ext, _ = store._structure_bytes(want)
    path = tmp_path / ("h" + ext)
    path.write_bytes(data)
    got = classes._read_structure(path, "test", path.name)
    assert (got.labels, got.groups) == (want.labels, want.groups)
