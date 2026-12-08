#!/usr/bin/env python3
"""
Workflow Monitoring Helper
=========================
Kept for 1.1.6 users: `python mace/workflow/monitor_workflow.py [--action A]` now runs the
matching `mace` command, which is the command to use:

    --action status        mace monitor --status (the default)
    --action calculations  mace monitor --status --detailed
    --action stats         mace monitor --action stats
    --action materials     mace database --action query

Any other argument (for example --workflow-id ID) is passed on to that command; in 1.1.6 an
extra argument was an error. The command's output is printed as it is; one line on stderr says
which command ran. quick_status() and database_query() remain as thin calls of main().

Standard library only: run by path, this file imports nothing from mace.
"""

import argparse
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ACTIONS = ("status", "materials", "calculations", "stats")
COMMANDS = {
    "status": ["monitor", "--status"],
    "calculations": ["monitor", "--status", "--detailed"],
    "stats": ["monitor", "--action", "stats"],
    "materials": ["database", "--action", "query"],
}


def build_parser():
    parser = argparse.ArgumentParser(
        description="Workflow monitoring helper (runs the matching mace command)")
    parser.add_argument("--action", choices=ACTIONS, default="status",
                        help="Action to perform (default: status)")
    return parser


def command_for(argv=None):
    """The mace arguments for this script's arguments: the action's command, then the rest."""
    args, extra = build_parser().parse_known_args(argv)
    return COMMANDS[args.action] + list(extra)


def _mace():
    """How to start mace: this checkout's mace_cli, else the mace on PATH, else None."""
    cli = Path(__file__).resolve().parents[2] / "mace_cli"
    if cli.is_file():
        return [sys.executable, str(cli)]
    found = shutil.which("mace")
    return [found] if found else None


def main(argv=None):
    command = command_for(argv)
    mace = _mace()
    if mace is None:
        print("Error: mace was not found (no mace_cli beside this package and no mace on PATH).",
              file=sys.stderr)
        return 1
    print(f"monitor_workflow.py runs: mace {shlex.join(command)}", file=sys.stderr, flush=True)
    return subprocess.call(mace + command)


def quick_status():
    """Show the quick status overview: mace monitor --status."""
    return main(["--action", "status"])


def database_query(query_type="materials"):
    """Run a common database view: materials, calculations or stats. Returns the exit status of
    the mace command (1.1.6 always gave 0); any other query_type stops with argparse's usage
    error, exit status 2 (1.1.6 printed nothing)."""
    return main(["--action", query_type])


if __name__ == "__main__":
    sys.exit(main())
