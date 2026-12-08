"""``mace next``'s calculation-type question lists the kinds another code's run cannot reach by group (U-321).

After a QE run, CRYSTAL offers OPT, SP and FREQ: the question numbers those, then prints one line per group, the
lines ``mace next --list`` prints ("After an SP in CRYSTAL: BAND, DOSS, ..."); a grouped kind typed by name still
gets its own reason. ``mace_cli`` as a subprocess."""
import re

from mace.codes import next as code_next

from test_cli_code_qe import child_env, mace
from test_cli_next import _qe_parent


def test_the_menu_groups_what_cannot_follow(tmp_path):
    out = _qe_parent(tmp_path)
    p = mace(child_env(tmp_path), "next", "--code", "crystal", str(out), cwd=tmp_path, stdin="BAND\n" * 3)
    text = p.stdout
    after = code_next.GROUP_AFTER_SP.format(child="CRYSTAL")
    assert re.search(r"\n  %s: BAND, " % re.escape(after), text), text[-4000:]
    assert "BAND (not available" not in text
    menu = text.split("Select next calculation type", 1)[0]
    numbered = re.findall(r"\n  (\d+): ", menu.rsplit("Select next", 1)[-1])
    prompt = re.search(r"Select next calculation type \(1-(\d+)\)", text)
    assert prompt and int(prompt.group(1)) == int(numbered[-1]), text[-3000:]
    assert "BAND is not available: " in text, text[-3000:]
