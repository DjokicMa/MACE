"""U-404 (UXR-CLI-141): one convention in the argument descriptions of MACE's own MCP tools, read from ``tools/list``
of the real ``mace mcp`` over stdio: a length says "Å" (never "Angstrom" or "A"), every file or folder argument's
description starts "Path of" ("Paths of" for a list), and ``db`` reads "Path of the database (default: materials.db
in the root)" where it defaults to that. No argument is renamed."""
import re

import pytest

import test_mcp_server as M
from test_uxr2_ac_arguments import _own_tools

PATH_ARGS = ("path", "paths", "output", "output_dir", "output_file", "reference", "structure", "run", "directory",
             "db", "scratch")
LETTER_A = re.compile(r"(?<![A-Za-z'])A(?![A-Za-z])")


@pytest.fixture(scope="module")
def own(tmp_path_factory):
    root = tmp_path_factory.mktemp("acunits")
    c = M.Client(root, "--transport", "builtin")
    c.initialize()
    tools = {t["name"]: t for t in c.request("tools/list")["result"]["tools"]}
    assert c.close() == 0
    names = _own_tools()
    return {n: t["inputSchema"]["properties"] for n, t in tools.items() if n in names}


def test_a_length_says_angstrom_sign(own):
    bad = [(n, a, p["description"]) for n, props in own.items() for a, p in props.items()
           if "Angstrom" in p.get("description", "") or LETTER_A.search(p.get("description", ""))]
    assert bad == []


def test_every_file_argument_starts_path_of(own):
    bad = [(n, a, p.get("description")) for n, props in own.items() for a, p in props.items()
           if a in PATH_ARGS and not re.match(r"Paths? of ", p.get("description") or "")]
    assert bad == []


def test_the_database_argument(own):
    dbs = {n: props["db"]["description"] for n, props in own.items()
           if "db" in props and props["db"].get("default") == "materials.db"}
    assert set(dbs) >= {"db_summary", "db_search", "db_material"}
    assert set(dbs.values()) == {"Path of the database (default: materials.db in the root)"}
