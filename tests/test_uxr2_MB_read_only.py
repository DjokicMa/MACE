"""A read-only server offers the Builder's report kinds (U-067; UXR2-MB row 4), through the real ``mace mcp
--read-only`` over stdio: it lists builder_list, builder_describe and builder_report beside the fixed tools that write
nothing, not builder_run or builder_save; builder_report answers every report kind; the served folder is the same,
file by file, before and after; builder_run is an unknown tool there, as every hidden tool is; and ``write_file``
refuses on a read-only server (a second net).

The report kinds are the ones a run over stdio showed to leave no file in the served folder and to fetch nothing:
special positions, secondary structure, 2D depiction and the three topology identifications (the screens and the
funnel write a run folder beside their input; the search fetches over the network)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import test_mcp_server as M

REPO = Path(__file__).resolve().parents[1]
ETHANOL = ("9\nethanol\nC -0.0014 -0.0041 0.0020\nC 1.5133 0.0023 -0.0122\nO 1.9613 1.3456 0.0080\n"
           "H -0.3824 1.0187 0.0151\nH -0.3767 -0.5203 -0.8862\nH -0.3858 -0.5100 0.8965\n"
           "H 1.8823 -0.5186 0.8743\nH 1.8920 -0.5072 -0.8994\nH 2.9286 1.3191 -0.0046\n")
#: (kind, settings, the shared arguments): each report kind once
REPORTS = [("crystal.positions", {"crystal_group": 194}, {}),
           ("bio.secondary", {}, {"path": "1P9I.pdb"}),
           ("molecule.depict", {}, {"path": "ethanol.xyz"}),
           ("topology.identify", {"topology_mode": "atoms"}, {"path": "SOD.cif"}),
           ("topology.crystalnets", {}, {"path": "SOD.cif"}),
           ("topology.epinet", {}, {"path": "SOD.cif"})]


def _listing(root: Path):
    return sorted((p.relative_to(root).as_posix(), p.stat().st_size) for p in root.rglob("*"))


@pytest.fixture
def served(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    shutil.copyfile(REPO / "tests" / "data" / "builder_bio" / "1P9I.pdb", root / "1P9I.pdb")
    shutil.copyfile(REPO / "examples" / "suite" / "1-porous" / "SOD" / "structure" / "SOD.cif", root / "SOD.cif")
    (root / "ethanol.xyz").write_text(ETHANOL)
    return root


def test_the_read_only_list_names_the_report_tools(tmp_path):
    p = subprocess.run([sys.executable, str(M.MACE_CLI), "mcp", "--read-only", "--list-tools", "--json", "--root",
                        str(tmp_path)], cwd=tmp_path, env=M._env(), capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    names = {t["name"] for t in json.loads(p.stdout)["tools"]}
    assert {"builder_list", "builder_describe", "builder_report", "builder_show", "builder_rebuild"} <= names
    assert not {"builder_run", "builder_save"} & names
    p = subprocess.run([sys.executable, str(M.MACE_CLI), "mcp", "--read-only", "--list-tools", "--root",
                        str(tmp_path)], cwd=tmp_path, env=M._env(), capture_output=True, text=True, timeout=300)
    assert p.returncode == 0 and "  builder_report" in p.stdout and "  builder_run" not in p.stdout, p.stdout


def test_builder_report_answers_every_report_kind_and_writes_nothing(served):
    before = _listing(served)
    c = M.Client(served, "--transport", "builtin", "--read-only")
    c.initialize()
    try:
        for kind, settings, shared in REPORTS:
            res = c.call("builder_report", {"kind": kind, "settings": settings, **shared}, timeout=600)
            text = res["content"][0]["text"]
            assert not text.startswith(("Unknown tool", "Invalid arguments")), (kind, text[:600])
            assert "writes" not in text.split("\n")[0], (kind, text[:600])
            if not res.get("isError"):
                assert set(res["structuredContent"]) == {"report", "summary", "record"}, kind
        assert _listing(served) == before
        described = c.call("builder_describe", {"kind": "topology.identify"})
        assert described["structuredContent"]["run_with"] == "builder_report"
        r = c.request("tools/call", {"name": "builder_run", "arguments": {"kind": "nano.tube"}})
        assert r["error"]["message"] == "Unknown tool: builder_run (the server runs with --read-only)", r
        assert _listing(served) == before
    finally:
        assert c.close() == 0


def test_write_file_refuses_on_a_read_only_server(tmp_path):
    from mace.mcp_server.context import ServerConfig, ToolContext, ToolError
    ctx = ToolContext(ServerConfig(root=tmp_path, read_only=True), confirmed=True)
    with pytest.raises(ToolError) as exc:
        ctx.write_file(tmp_path / "x.cif", b"data_x\n")
    assert str(exc.value) == "the server runs with --read-only" and not (tmp_path / "x.cif").exists()
