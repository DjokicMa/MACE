"""The Wulff builder's hint and its refusal are one sentence from one source (UXR2-FIXW4).

The page's hint for the facet energies (none of them required alone) comes from the kind's entry in the
Builder manifest (``one_of``), which is the builder's own refusal ``mace.builder.nano.R_NANO_3``; the
dialog module holds no copy of it. The CLI prints the same sentence when no energy is given.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIALOG = ROOT / "mace" / "gui" / "static" / "js" / "lazy" / "builder_dialog.js"
ENERGIES = ["wulff.e100", "wulff.e110", "wulff.e111"]


def _wulff():
    import mace.builder as b
    return next(k for k in b.manifest()["kinds"] if k["id"] == "nano.wulff")


def test_the_page_hint_is_the_builder_refusal():
    from mace.builder import nano
    from mace.core.refusal import RefusedError
    import mace.builder as b
    groups = _wulff().get("one_of")
    assert groups == [{"keys": ENERGIES, "hint": nano.R_NANO_3}], groups
    try:
        b.run(b.get("nano.wulff"), values={"wulff.element": ["Cu"]}, source=None)
    except RefusedError as e:
        reasons = [r.reason for r in e.refusals]
    else:
        reasons = []
    assert groups[0]["hint"] in reasons, reasons         # beside "needs ase" where ase is not installed
    assert nano.R_NANO_3 == "Enter at least one surface energy"


#: an entry's keys in order as before the group was added; every other kind's entry keeps exactly these
ENTRY_KEYS = ["id", "title", "group", "alias", "accepts", "produces", "enumerates", "seeded", "gpu", "pool", "replay",
              "panel", "placement", "action_ids", "available", "refusals", "components", "license", "setup", "form"]


def test_only_the_wulff_entry_names_a_group():
    import mace.builder as b
    kinds = b.manifest(include_hidden=True)["kinds"]
    assert [k["id"] for k in kinds if "one_of" in k] == ["nano.wulff"]
    assert [k["id"] for k in kinds if list(k) != ENTRY_KEYS] == ["nano.wulff"]
    wulff = list(_wulff())
    assert wulff[:-1] == ENTRY_KEYS[:-1] + ["one_of"] and wulff[-1] == "form", wulff


def test_the_dialog_holds_no_copy_of_the_sentence():
    from mace.builder import nano
    js = DIALOG.read_text(encoding="utf-8")
    assert nano.R_NANO_3 not in js
    assert "surface energy" not in js
    assert "kind.one_of" in js
    # the lines this row adds carry no color literal (colors only through the theme's tokens)
    lines = [ln for ln in js.splitlines() if "one_of" in ln]
    assert not [ln for ln in lines if re.search(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(", ln)], lines


def test_the_cli_refuses_with_the_same_sentence(tmp_path):
    from mace.builder import nano
    p = subprocess.run([sys.executable, str(ROOT / "mace_cli"), "build", "run", "nano.wulff", "--wulff-element", "Cu",
                        "--no-input"], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert p.returncode == 2, (p.returncode, p.stdout, p.stderr)
    assert p.stderr.strip().splitlines()[-1] == f"mace build run: {nano.R_NANO_3}", p.stderr
    assert list(tmp_path.iterdir()) == []
