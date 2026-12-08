"""UXR2-FIXW7 row 2 (U4-V1-8), the server's half: /api/spins says ``closed`` for an output without the ALPHA-BETA
Mulliken block only when the run is RESTRICTED CLOSED SHELL (Si from the suite's orbital data), not for a spin-polarized
run without the block (bcc Fe, UNRESTRICTED OPEN SHELL, no PPAN) nor for the demo's Si excerpt, which does not say.
And the lines this package added to JavaScript hold no color literal (the theme's tokens only)."""
import re
from pathlib import Path

from mace.gui import related

ROOT = Path(__file__).resolve().parents[2]
SCF = ROOT / "tests" / "data" / "orbitals" / "scf"


def ask(p):
    return related.spins(p, inside=lambda f: f.name)


def test_a_spin_polarized_run_without_the_block_is_not_called_closed_shell():
    r = ask(SCF / "fe.out")
    assert r["state"] == "none" and not r.get("closed") and "ALPHA-BETA" in r["reason"], r
    assert " is a closed-shell run" not in r["reason"], r


def test_an_excerpt_that_does_not_say_is_not_called_closed_shell():
    r = ask(ROOT / "examples" / "gui" / "outputs" / "Si_sp.out")
    assert r["state"] == "none" and not r.get("closed"), r


def test_a_restricted_closed_shell_run_is_closed():
    r = ask(SCF / "si.out")
    assert r == {"state": "none", "source": "si.out", "closed": True, "reason": "si.out is a closed-shell run: it has no spin moments"}, r


# the lines added by this package, found by their content
ADDED = {
    "mace/gui/static/js/lazy/export_image.js": ("let triadByHand", "fmt = q(\"format\").value;\n  });"),
    "mace/gui/static/js/viewport/display_panel.js": ("// only a run known to be closed-shell", "every spin moment is zero.\";"),
}
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|\b(?:red|blue|green|white|black|gray|grey|orange|yellow)\b")  # british-ok: a CSS color name


def test_the_added_lines_hold_no_color_literal():
    for rel, (start, end) in ADDED.items():
        text = (ROOT / rel).read_text(encoding="utf-8")
        i = text.index(start)
        block = text[i:text.index(end, i) + len(end)]
        assert not COLOR.findall(block), (rel, COLOR.findall(block))
    # the mutation: a literal in such a block is found
    assert COLOR.findall('q("triad").style.color = "#ff0000";')
