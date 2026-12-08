"""Adapters for FIX-W20E's listed-change pin (tests/data/listed_changes/FIX-W20E-phonopy-auto-supercell.json).

    generate_tail   text = the JSON body of POST phonopy/generate (its parent named "parent.out", staged empty
                    in a temporary folder); returns the argv mace.gui.phonopy_routes.generate_argv builds after
                    "--non-interactive" (the supercell and the flags), or "refused: <reason>".
    supercell_form  text = mace/gui/static/js/setup/modules.js; returns what the Setup pane's Phonopy form
                    starts with: {"prefilled": the boxes' typed value or None, "default_line": the line under
                    the row or None, "dim_always_sent": whether the request always carries a dim}.
"""
import json
import re
import tempfile
from pathlib import Path


class _St:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def resolve(self, rel, must_exist=True):
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise PermissionError("outside the served directory")
        return p

    def out_dir(self, p):
        return Path(p)


def generate_tail(text):
    from mace.gui import phonopy_routes as R
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "parent.out").write_text("")
        try:
            argv, _, _ = R.generate_argv(_St(d), json.loads(text))
        except R.PhonopyRouteError as exc:
            return "refused: %s" % exc
    return argv[argv.index("--non-interactive") + 1:]


def supercell_form(text):
    start = text.index("function phonopyForm(")
    body = text[start:text.index("\nfunction ", start + 1) if "\nfunction " in text[start + 1:] else len(text)]
    value = re.search(r'value="([^"]*)" data-dim=', body)
    line = re.search(r'<span class="su-badge">(Default [^<]*)</span>', body)
    return {"prefilled": value.group(1) if value else None, "default_line": line.group(1) if line else None,
            "dim_always_sent": bool(re.search(r"\n\s*b\.dim = ", body))}
