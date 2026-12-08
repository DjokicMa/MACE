"""UXR2 common §5: the five files of UXR2-n2b (the command registry, the menus, the command search and the context
menus) name no color literal (#rgb, rgb(, hsl(, a color name); colors come through the theme's tokens. The files are
read whole: they had none before this package either."""
import re

from conftest import REPO_ROOT

STATIC = REPO_ROOT / "mace" / "gui" / "static"

COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(red|green|blue|white|black|gray|orange|yellow|purple)(?![-\w])")
# words that are not colors, in lines this package did not write ("black and white" print, the "black" theme alias)
NOT_COLORS = ('"black and white"', '"black", "oled"')


def test_no_color_literal_in_the_files_of_this_package():
    bad = []
    for name in ("actions.js", "commands.js", "menus.js", "palette.js", "context.js"):
        for n, ln in enumerate((STATIC / "js" / name).read_text(encoding="utf-8").splitlines(), 1):
            code = ln.split("//")[0]
            if COLOR.search(code) and not any(w in code for w in NOT_COLORS):
                bad.append(f"{name}:{n}: {ln.strip()[:120]}")
    assert not bad, bad
