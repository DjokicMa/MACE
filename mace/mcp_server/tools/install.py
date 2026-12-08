"""``install_status``: Settings > Install and set up as data (``mace setup list --json``), read-only.

The tool runs ``mace setup list --json`` in a child process and returns its rows: what MACE can use on this machine
and what is missing, each with the command a person runs to install or set it up. It installs, downloads and
acknowledges nothing, and has no argument that could ask it to (its schema is closed). Standard library only: this
module is imported at every ``mace mcp`` start.
"""
from __future__ import annotations

import json
from typing import Any, Dict

PAGES = ("mlip", "builder", "python", "programs", "access")


def register(reg) -> None:
    reg.tool("install_status", (
        "Settings > Install and set up (mace setup list): what MACE can use on this machine and what is missing (ML "
        "potentials, Builder tools, Python packages, programs and codes, data access and licenses), each with the "
        "command a person runs to install or set it up. Academic-only models only with academic. It installs, "
        "downloads and acknowledges nothing."),
        {"properties": {
            "page": {"type": "string", "enum": list(PAGES), "description": "only this page (default: all five)"},
            "recheck": {"type": "boolean", "description": "look for everything again (skip the caches)"},
            "academic": {"type": "boolean", "description": "also list the academic-only models (opt-in)"}}},
        title="Install and set up", group="setup")(install_status)


def install_status(ctx, args) -> Dict[str, Any]:
    argv = ["setup", "list", "--json"]
    if args.get("page"):
        argv += ["--page", str(args["page"])]
    if args.get("recheck"):
        argv.append("--recheck")
    if args.get("academic"):
        argv.append("--academic")
    r = ctx.run_cli(argv, timeout=120)
    if r["code"] != 0:
        raise ValueError((r["stderr"] or r["stdout"]).strip()[-2000:] or "mace setup list failed")
    return json.loads(r["stdout"])
