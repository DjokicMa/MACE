"""The Cluster view's lines of UXR2-e2b (the site scope sentence, the shown tabs, the Job view's Reason and
Resources lines, "Not written yet") take their colors from the theme's tokens only (css/tokens.css, whose
legibility in every theme tests/gui/test_tokens_contrast.py pins): no ``#rgb``, ``rgb(``, ``hsl(`` or color name
in them. The lines are found by their content (the files have other lines elsewhere)."""
import re
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "mace" / "gui" / "static"
LITERAL = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|\b(?:white|black|red|green|blue|gray|grey|orange|yellow)\b")  # british-ok: a CSS color name


def _between(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i + len(start)) + len(end)]


def regions():
    js = (STATIC / "js" / "docs" / "cluster.js").read_text(encoding="utf-8")
    css = (STATIC / "css" / "cluster.css").read_text(encoding="utf-8")
    return {
        "cluster.js scope texts and helpers": _between(js, "const SITE_SCOPE = {", "const plural = "),
        "cluster.js scope element": next(ln for ln in js.splitlines() if 'class="clv-scope' in ln),
        "cluster.js shown tabs": _between(js, "const views = Array.isArray(caps.views)", "setTab(tab);"),
        "cluster.js reason line": next(ln for ln in js.splitlines() if "realReason(j.reason) ?" in ln),
        "cluster.js resources line": next(ln for ln in js.splitlines() if 'plural(esc(j.ncpus' in ln),
        "cluster.js not written yet": next(ln for ln in js.splitlines() if "Not written yet" in ln),
        "cluster.css .clv-scope": next(ln for ln in css.splitlines() if ln.startswith(".clv-scope")),
    }


def test_the_rows_lines_name_no_color_literal():
    for name, text in regions().items():
        assert text.strip(), name
        hit = LITERAL.search(text)
        assert not hit, (name, hit.group(0), text[max(0, hit.start() - 80):hit.end() + 40])
