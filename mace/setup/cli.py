"""``mace setup {list,install python,acknowledgments}``: the command line of Settings > Install and set up.

``list`` prints the rows of ``mace.setup.status.rows`` page by page (``--json``: the same rows MCP ``install_status``
returns); ``install python`` installs the Python packages page's items after printing their plan
(``mace.setup.pyextras``); ``acknowledgments`` lists the dated academic acknowledgments and takes one back with
``--withdraw ID``.
Standard library only at import; ``mace.setup.status`` asks the owners inside its functions.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import status

DESCRIPTION = "What MACE can use on this machine, and how to install the rest: list, install python, acknowledgments."
NO_TTY = "stdin is not a terminal: pass --yes to go ahead."


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mace setup", description=DESCRIPTION, allow_abbrev=False)
    sub = p.add_subparsers(dest="cmd")
    ls = sub.add_parser("list", allow_abbrev=False, help="Everything MACE can use here, page by page, with what to do "
                                                         "about what is missing (--json for scripts)")
    ls.add_argument("--page", action="append", choices=status.PAGES, metavar="PAGE",
                    help="only this page (repeatable): " + ", ".join(status.PAGES))
    ls.add_argument("--json", action="store_true", help="print the rows as JSON")
    ls.add_argument("--recheck", action="store_true", help="look for everything again (skip the caches)")
    ls.add_argument("--academic", action="store_true", help="also list the academic-only models (opt-in)")
    ins = sub.add_parser("install", allow_abbrev=False, help="Install optional Python packages into the Python that "
                                                             "runs MACE, after showing the plan")
    what = ins.add_subparsers(dest="what")
    py = what.add_parser("python", allow_abbrev=False, help="Install optional Python packages into the Python that "
                                                            "runs MACE, after showing the plan")
    py.add_argument("items", nargs="*", metavar="ITEM",
                    help="row ids of mace setup list --page python (default: every one not found)")
    py.add_argument("--yes", action="store_true", help="go ahead without the question (stdin is not a terminal)")
    py.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    py.add_argument("--timeout", type=float, metavar="SECONDS", help="each step's limit in seconds")
    ak = sub.add_parser("acknowledgments", allow_abbrev=False,
                        help="The academic acknowledgments you gave, with their dates; --withdraw ID takes one back")
    ak.add_argument("--json", action="store_true", help="print them as JSON")
    ak.add_argument("--withdraw", metavar="ID", help="take back the acknowledgment of ID")
    ak.add_argument("--yes", action="store_true", help="withdraw without the question (stdin is not a terminal)")
    return p


def _say(line: str = "", indent: int = 0) -> None:
    from mace.utils import ui
    print(ui.wrap(line, indent=indent) if line else "")


def _print_rows(rows, notes=()) -> None:
    """Page by page, group by group: each item with its status word, and under one that is not found its reason,
    the line to run ("next: ...") and where it applies. The notes (the academic count line) close the ML potentials
    page."""
    page = group = None
    for r in rows:
        if r["page"] != page:
            if page is not None:
                _close(page, notes)
                print()
            page, group = r["page"], None
            _say(status.PAGE_LABELS[page])
        if r["group"] != group:
            group = r["group"]
            _say("  " + status.GROUPS.get((page, group), group or status.PAGE_LABELS[page]))
        version = f" {r['version']}" if r.get("version") else ""
        _say(f"    {r['label']}: {status.STATE_WORDS[r['state']]}{version}", indent=6)
        if r["state"] == "found":
            if r["where"]:
                _say(f"      {r['where']}", indent=6)
            continue
        if r["reason"]:
            _say(f"      {r['reason']}", indent=6)
        lines = [c for c in (r["action"].get("command") or "").splitlines() if c.strip()]
        for i, c in enumerate(lines):
            _say(("      next: " if i == 0 else "            ") + c, indent=12)
        if r["action"].get("where") and r["action"]["where"] != r["reason"]:
            _say(f"      {r['action']['where']}", indent=6)
        link = r["action"].get("link") or ""
        if link:
            if not link.startswith(("http://", "https://")):
                link = "Settings > Install and set up > " + status.PAGE_LABELS.get(link.split(":", 1)[0], link)
            _say(f"      see: {link}", indent=6)
    if page is not None:
        _close(page, notes)


def _close(page, notes) -> None:
    if page == "mlip":
        for note in notes:
            _say("  " + note, indent=2)


def cmd_list(args) -> int:
    pages = args.page or None
    data = status.listing(pages, recheck=args.recheck, academic=args.academic)
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    _print_rows(data["rows"], data["notes"])
    return 0


def _ack_rows():
    return [r for r in status.rows(["access"]) if r["group"] == "acknowledgments"]


def cmd_acknowledgments(args) -> int:
    if args.withdraw:
        return _withdraw(args.withdraw, args.yes)
    rows = _ack_rows()
    if args.json:
        print(json.dumps({"schema": "mace.setup.acknowledgments/1", "rows": rows}, indent=2))
        return 0
    given = [r for r in rows if r["state"] == "found"]
    asked = [r for r in rows if r["state"] != "found"]
    if not given:
        _say("No academic acknowledgment is recorded here.")
    for r in given:
        _say(f"  {r['label']} ({r['license']}): {r['where']}", indent=4)
        _say(f"    withdraw: {r['action']['command']}", indent=4)
    if asked:
        print()
        _say("Not acknowledged (a Builder kind here needs it):")
        for r in asked:
            _say(f"  {r['label']} ({r['license']}): {r['reason']}", indent=4)
            if r["action"].get("command"):
                _say(f"    next: {r['action']['command']}", indent=4)
    return 0


def _withdraw(item: str, yes: bool) -> int:
    try:
        info = status.withdraw_info(item)
    except ValueError as exc:
        print(f"mace setup: {exc}.", file=sys.stderr)
        return 2
    _say(info["text"])
    if not yes:
        if not sys.stdin.isatty():
            print(f"mace setup: {NO_TTY}", file=sys.stderr)
            return 2
        try:
            answer = input("Withdraw? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            _say("Nothing was withdrawn.")
            return 0
    done = status.withdraw(item)
    _say(done["done"])
    return 0


def _print_plan(plan) -> None:
    """The whole plan, as the Python packages page shows it: what goes where with its license, the lines MACE does
    not run, the line it runs, the size and files against the quota, then the warnings and problems."""
    free = f"; {plan['free']}" if plan["free"] else ""
    _say(f"Install into the Python that runs MACE: {plan['python']} ({plan['target']}{free})")
    for r in plan["rows"]:
        if r["route"] == "install":
            _say(f"  {r['dist']}{r['spec']} ({r['license']})", indent=4)
    copy = [r for r in plan["rows"] if r["route"] != "install"]
    if copy:
        _say("Not run by MACE:")
        for r in copy:
            _say(f"  {r['dist']} ({r['license']}): {r['where']}", indent=4)
            if r["command"]:
                _say(f"    {r['command']}", indent=6)
    for line in plan["lines"]:
        print(line)
    if plan["dists"]:
        _say("Would install: " + ", ".join(
            f"{d['name']} {d['version']}" + (" (from source)" if d["sdist"] else "") for d in plan["dists"]),
            indent=2)
    if plan["size"]:
        _say(plan["size"])
    for line in plan["quota"]:
        _say(line)
    for w in plan["warnings"]:
        _say(f"warning: {w}", indent=2)
    for pr in plan["problems"]:
        _say(f"cannot install: {pr}", indent=2)


def cmd_install(args, extra: List[str]) -> int:
    from . import pyextras
    if args.what != "python":
        print("mace setup: install what? mace setup install python [ITEM ...] (mace setup --help)", file=sys.stderr)
        return 2
    items = list(args.items) + list(extra)
    bad = pyextras.refused(items)
    if bad:
        for sentence in bad:
            print(f"mace setup: {sentence}.", file=sys.stderr)
        return 2
    if not items:
        items = [r["id"] for r in status.rows(["python"]) if r["state"] == "missing"]
        if not items:
            _say("Every optional Python package MACE lists is found here (mace setup list --page python).")
            return 0
    plan = pyextras.make_plan(items, timeout=args.timeout)
    _print_plan(plan)
    if plan["problems"]:
        return 2
    if args.dry_run:
        return 0
    if not args.yes:
        if not sys.stdin.isatty():
            print(f"mace setup: {NO_TTY}", file=sys.stderr)
            return 2
        try:
            answer = input("Install? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            _say("Nothing was installed.")
            return 2
    print()
    from mace.preopt import mlip_install
    try:
        res = pyextras.install(plan, plan["digest"], log=lambda s: print(s, flush=True), timeout=args.timeout)
    except (pyextras.PlanChanged, pyextras.PlanRefused) as exc:
        print(f"mace setup: {exc}", file=sys.stderr)
        return 2
    except mlip_install.InstallCanceled as exc:
        print(f"mace setup: {exc}", file=sys.stderr)
        return 1
    except mlip_install.InstallError as exc:
        print(f"mace setup: {exc}", file=sys.stderr)
        return 1
    return 3 if res["failed_imports"] else 0


def main(argv: Optional[List[str]] = None) -> int:
    p = _parser()
    args, extra = p.parse_known_args(argv)
    if extra and args.cmd != "install":
        p.parse_args(argv)                    # argparse's own message and exit 2 for an unknown option
    if not args.cmd:
        p.print_help()
        return 2
    if args.cmd == "install":
        return cmd_install(args, extra)
    return {"list": cmd_list, "acknowledgments": cmd_acknowledgments}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
