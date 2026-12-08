"""Calls of FIX-P1b's listed-change pin (tests/data/listed_changes/FIX-P1-builder-fetch-manual.json).

``preview_start(kind_id)``: how the Builder dialog's preview starts for a kind: ``[auto_update, update_button]``.
The kind's group is the registry manifest's; the groups previewed on request only are the GUI's own list
(``MANUAL_GROUPS`` of mace/gui/static/js/lazy/builder_preview.js, read from the file, the one place it is defined),
and the button's two words are that file's too.
"""
import re
from pathlib import Path

JS = Path(__file__).resolve().parents[1] / "mace" / "gui" / "static" / "js" / "lazy" / "builder_preview.js"


def _manual_groups():
    m = re.search(r"export const MANUAL_GROUPS = \[([^\]]*)\]", JS.read_text(encoding="utf-8"))
    return re.findall(r'"([^"]+)"', m.group(1)) if m else []


def preview_start(kind_id):
    import mace.builder as B
    group = next(k["group"] for k in B.manifest(include_hidden=True)["kinds"] if k["id"] == kind_id.strip())
    manual = group in _manual_groups()
    return [not manual, "Fetch" if manual else "Update preview"]
