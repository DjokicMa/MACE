"""CRYSTAL23 Setup's method section and dimensionality wording (UX-CRY; rounds 52, 53 Q-M1, 58 Q-UX2, 59).

The CLI asks the method type first (Hartree-Fock, DFT, Post-HF shown for later), lists the DFT categories in
Jacob's-ladder order with the 3c composites last (``Composite (3c)``), and groups the Hartree-Fock methods into
Hartree-Fock Methods and Composite (3c). Every expected text below is copied from the UX-CRY brief's §1, never
from the program's output; the menu members and descriptions are CRYSTAL's own table
(``mace/codes/crystal/d12/d12_constants.py:784-928`` FUNCTIONAL_CATEGORIES, unchanged). Decks are byte-equal to the
ones the base (UX-1's tip ``643f05b9``) wrote for the same choice under the old numbers (``tests/data/ux_cry/``).
"""
import json
import lzma
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

from mace.codes.crystal.d12 import d12_interactive as I  # noqa: E402
from mace.codes.crystal.d12 import menu_nav  # noqa: E402

MACE_CLI = REPO_ROOT / "mace_cli"
DRIVER = REPO_ROOT / "mace" / "gui" / "answer_driver.py"
DATA = Path(__file__).parent / "data" / "ux_cry"
CIF = Path(__file__).parent / "data" / "1_dia_opt_BULK_OPTGEOM_symm.cif"
SUITE = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt"

# UX-CRY §1, copied
METHOD_LINES = ["Select method type:", "1. Hartree-Fock (HF)", "2. Density Functional Theory (DFT)",
                "3. Post-HF (not available: later)",
                "(or type a functional's name, e.g. PBE0: its method and family follow)"]
HF_CATEGORY_LINES = ["Available Hartree-Fock categories:", "1. Hartree-Fock Methods",
                     "   Wave function based methods (no DFT)", "2. Composite (3c)",
                     "   HF composite methods with semi-classical corrections (require specific basis sets)",
                     "(or type a method's name, e.g. UHF or HF3C)"]
# the five category lines in their new order (descriptions: d12_constants.py:784-928, unchanged)
DFT_CATEGORY_NAMES = ["1. LDA/LSD Functionals", "2. GGA Functionals", "3. meta-GGA Functionals",
                      "4. Hybrid Functionals (including range-separated)", "5. Composite (3c)"]
DIMENSIONALITY_LINES = ["1. 3D (bulk): CRYSTAL", "2. 2D (slab): SLAB", "3. 1D (polymer): POLYMER",
                        "4. 0D (molecule): MOLECULE"]
SUMMARY_LINE = "Dimensionality: 3D (bulk): CRYSTAL"


def _answers(monkeypatch, typed):
    it = iter(typed)
    asked = []

    def fake(prompt=""):
        asked.append(prompt)
        print(prompt)
        try:
            return next(it)
        except StopIteration:
            raise AssertionError(f"asked again: {prompt!r}")

    monkeypatch.setattr("builtins.input", fake)
    monkeypatch.setattr(menu_nav, "_REAL_INPUT", fake)
    return asked


def _method(monkeypatch, capsys, typed, parent=None):
    asked = _answers(monkeypatch, typed)
    opts = I.configure_method(dict(parent or {}), from_parent=parent is not None)
    return opts, asked, capsys.readouterr().out.splitlines()


def _block(lines, first, n):
    k = lines.index(first)
    return lines[k:k + n]


# --- the method-type question --------------------------------------------------------------------------------------

@pytest.mark.parametrize("parent, default", [
    (None, "2"),                                                   # a CIF
    ({"functional": "UHF", "method": "HF"}, "1"),                  # an HF parent
    ({"functional": "HF3C", "method": "HF"}, "1"),                 # an HF3C parent
    ({"functional": "PBE0", "method": "DFT", "dispersion": False}, "2"),   # a hybrid parent
])
def test_the_method_type_lines_and_their_default(monkeypatch, capsys, parent, default):
    _, asked, lines = _method(monkeypatch, capsys, ["", "", "", "n"], parent)
    assert _block(lines, "Select method type:", 5) == METHOD_LINES
    assert asked[0] == f"Select method type (default: {default}): "


def test_post_hf_is_listed_and_asks_again(monkeypatch, capsys):
    opts, asked, lines = _method(monkeypatch, capsys, ["3", "2", "4", "", ""])
    from mace.codes import labels
    # the caption is UX-1's (labels.SHORT_REASONS), the line CRYSTAL's own CLI format
    assert f"Post-HF is not available: {labels.SHORT_REASONS[('crystal', 'method_type', 'POSTHF')]}" in lines
    assert asked[:2] == ["Select method type (default: 2): "] * 2
    assert opts["method_type"] == "DFT" and opts["functional"] == "HSE06-D3"


def test_piped_post_hf_answers_stop_as_any_menu_does(monkeypatch, capsys):
    _answers(monkeypatch, ["3"] * 20)
    with pytest.raises(SystemExit, match="Select method type"):
        I.configure_method({}, from_parent=False)


# --- Hartree-Fock: its category question ---------------------------------------------------------------------------

@pytest.mark.parametrize("parent, group_default, members, method_default", [
    # from a CIF (spin asked later, on by default) Enter is UHF (round 74, H1: WF-METHOD-hf-uhf-default)
    (None, "1", ["1: RHF - Restricted Hartree-Fock (closed shell)", "2: UHF - Unrestricted Hartree-Fock (open shell)"], "2"),
    ({"functional": "UHF", "method": "HF"}, "1", None, "2"),
    ({"functional": "HF3C", "method": "HF"}, "2",
     ["1: HF3C - Minimal basis HF with D3, gCP, and SRB corrections", "2: HFSOL3C - HF3C revised for inorganic solids"], "1"),
    ({"functional": "HFSOL3C", "method": "HF"}, "2", None, "2"),
])
def test_the_hartree_fock_category_lines(monkeypatch, capsys, parent, group_default, members, method_default):
    opts, asked, lines = _method(monkeypatch, capsys, ["1", "", ""], parent)
    assert _block(lines, "Available Hartree-Fock categories:", 6) == HF_CATEGORY_LINES
    assert asked[1] == f"Select Hartree-Fock category (default: {group_default}): "
    head = "Available Hartree-Fock Methods:" if group_default == "1" else "Available Composite (3c):"
    if members:
        assert _block(lines, head, 3) == [head] + members
    assert asked[2] == f"Select Hartree-Fock method (default: {method_default}): "
    assert opts["method_type"] == "HF" and opts["method"] == "HF"


@pytest.mark.parametrize("typed, name", [(["1", "2", "1"], "HF3C"), (["1", "2", "2"], "HFSOL3C"),
                                         (["1", "1", "2"], "UHF"), (["1", "1", "1"], "RHF")])
def test_hartree_fock_numbers(monkeypatch, capsys, typed, name):
    opts, asked, _ = _method(monkeypatch, capsys, typed)
    assert opts["functional"] == name and opts["hf_method"] == name and opts["method_type"] == "HF"
    assert len(asked) == 3


@pytest.mark.parametrize("typed, name", [(["UHF"], "UHF"), (["HF3C"], "HF3C"), (["1", "HF3C"], "HF3C"),
                                         (["1", "uhf"], "UHF"), (["1", "HFSOL3C"], "HFSOL3C")])
def test_a_hartree_fock_name_at_the_method_or_category_prompt(monkeypatch, capsys, typed, name):
    opts, asked, lines = _method(monkeypatch, capsys, typed)
    assert opts["functional"] == name and opts["method_type"] == "HF" and len(asked) == len(typed)
    if len(typed) == 1:
        assert f"Hartree-Fock method: {name}" in lines             # today's echo, unchanged


# --- DFT: the categories in ladder order ---------------------------------------------------------------------------

def test_the_dft_category_lines_and_order(monkeypatch, capsys):
    _, asked, lines = _method(monkeypatch, capsys, ["2", "", "", ""])
    k = lines.index("Available functional categories:")
    assert [x for x in lines[k + 1:k + 16] if x[:1].isdigit()] == DFT_CATEGORY_NAMES
    assert "   Examples: B3LYP, PBE0, HSE06, LC-wPBE" in lines and "   Examples: PBEH3C, HSE3C, B973C" in lines
    assert asked[1] == "Select functional category (default: 4): "
    assert I.DFT_ORDER == ("LDA", "GGA", "MGGA", "HYBRID", "3C")


def test_the_composite_list_and_its_prompt(monkeypatch, capsys):
    opts, asked, lines = _method(monkeypatch, capsys, ["2", "5", "1"])
    assert _block(lines, "Available Composite (3c):", 2) == ["Available Composite (3c):",
                                                             "1: PBEH3C - Modified PBE hybrid (42% HF) with D3 and gCP"]
    assert asked[2] == "Select 3c functional (default: 5): "        # Enter takes HSESOL3C (S-41)
    assert opts["functional"] == "PBEH3C" and opts["method_type"] == "DFT"


@pytest.mark.parametrize("typed, name", [(["2", "3", "1", "n"], "SCAN"), (["2", "4", "7", "y"], "HSE06-D3"),
                                         (["2", "2", "2", "n"], "PBE"), (["2", "5", "2"], "HSE3C")])
def test_dft_numbers(monkeypatch, capsys, typed, name):
    opts, _, _ = _method(monkeypatch, capsys, typed)
    assert opts["functional"] == name and opts["method_type"] == "DFT"


@pytest.mark.parametrize("typed, name, echo", [
    (["PBE0", "n"], "PBE0", "Functional: PBE0 (Hybrid Functionals (including range-separated))"),
    (["HSE3C"], "HSE3C", "Functional: HSE3C (Composite (3c))"),
    (["2", "HSE3C"], "HSE3C", None),
])
def test_a_dft_name_at_the_method_or_category_prompt(monkeypatch, capsys, typed, name, echo):
    opts, asked, lines = _method(monkeypatch, capsys, typed)
    assert opts["functional"] == name and opts["method_type"] == "DFT" and len(asked) == len(typed)
    if echo:
        assert echo in lines


def test_the_keep_the_parent_entry_stays_six(monkeypatch, capsys):
    opts, asked, lines = _method(monkeypatch, capsys, ["2", ""], {"functional": "SOGGA11", "method": "DFT"})
    assert "6. Keep the parent's functional (SOGGA11)" in lines
    assert asked[1] == "Select functional category (default: 6): " and opts["functional"] == "SOGGA11"


# --- the decks: byte-equal to the base's under the old numbers -----------------------------------------------------

BEFORE = ["n"] + [""] * 6          # defaults n, then Enter up to the method question (symmetry .. MAXTRADIUS)
# route: (the answers now, the base's deck; the base's answers in the comment)
ROUTES = {
    "pbeh3c": (["2", "5", "1"], "pbeh3c"),              # base 2, 5, 1
    "hse06": (["2", "4", ""], "hse06"),                 # base 2, 3, <Enter>: HSE06-D3 for a CIF
    "scan": (["2", "3", "1"], "scan"),                  # base 2, 4, 1
    "hf3c": (["1", "2", "1"], "hf3c"),                  # base 1, 3
    "hfsol3c": (["1", "2", "2"], "hfsol3c"),            # base 1, 4
    "uhf": (["1", "1", "2"], "uhf"),                    # base 1, 2
    "rhf": (["1", "1", "1"], "rhf"),                    # base 1, 1
    "hf_enter": (["1", "", ""], "uhf"),                 # base 1, <Enter>: UHF for a CIF, spin on (round 74, H1)
    "typed_pbe0": (["PBE0"], "typed_pbe0"),             # base PBE0
    "typed_hse3c": (["HSE3C"], "typed_hse3c"),          # base HSE3C
    "cat_hse3c": (["2", "HSE3C"], "typed_hse3c"),       # base 2, HSE3C
    "typed_uhf": (["UHF"], "uhf"),                      # base UHF
    "typed_hf3c": (["HF3C"], "hf3c"),                   # base HF3C
}
# Post-HF is listed but not available: piped, choosing it stops the run (UXR2-Q1 Rule B; at a terminal it is asked
# again, then the HSE06 route): test_post_hf_piped_is_refused_and_writes_nothing


def _env(d):
    import os
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_DEV_FAKE_CODES")}
    env.update(HOME=str(d / "home"), XDG_CONFIG_HOME=str(d / "xdg"))
    (d / "home").mkdir(parents=True, exist_ok=True)
    site = d / "site.toml"
    site.write_text("")
    env["MACE_SITE_CONFIG"] = str(site)
    return env


def convert(tmp_path, answers, cif=CIF, status=0):
    pytest.importorskip("ase", reason="CIF parsing needs ase (absent in CI)")
    (tmp_path / "cif").mkdir()
    shutil.copy(cif, tmp_path / "cif" / cif.name)
    stdin = "\n".join(answers + [""] * 80) + "\n"
    p = subprocess.run([sys.executable, str(MACE_CLI), "convert", "--no-banner", "--cif_dir", "cif",
                        "--output_dir", "out"], cwd=str(tmp_path), env=_env(tmp_path), input=stdin,
                       capture_output=True, text=True, timeout=300)
    log = p.stdout + p.stderr
    assert p.returncode == status, log[-3000:]
    decks = sorted((tmp_path / "out").glob("*.d12"))
    if status:
        assert not decks, log[-3000:]     # UXR2-Q1 Rule B: nothing written after a refused piped answer
        return None, log
    assert len(decks) == 1, log[-3000:]
    return decks[0].read_bytes(), log


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_each_route_writes_the_bases_deck(tmp_path, route):
    answers, base = ROUTES[route]
    # CRY-KW1: one Enter at "Target pressure (GPa, 0 = none) [0]" (FULLOPTG, a 3D cell) and one at "Keep some
    # atoms fixed (FRAGMENT)? [y/N]" (FULLOPTG), the deck unchanged
    deck, log = convert(tmp_path, BEFORE + ["", ""] + answers)
    assert deck == (DATA / f"{base}.d12").read_bytes(), log[-3000:]


def test_post_hf_piped_is_refused_and_writes_nothing(tmp_path):
    # was ROUTES["posthf"] (["3", "2", "4", ""], the HSE06 deck after Post-HF was asked again)
    _, log = convert(tmp_path, BEFORE + ["", ""] + ["3", "2", "4", ""], status=2)
    assert '"3" was refused at "Select method type (default: 2):"' in log, log[-3000:]


def test_the_convert_transcript_shows_the_new_lines(tmp_path):
    # the HSE06 route's answers after CRY-KW1's two Enters (Target pressure, FRAGMENT): no answer is refused
    _, log = convert(tmp_path, BEFORE + ["", ""] + ROUTES["hse06"][0])
    lines = log.splitlines()
    assert SUMMARY_LINE in lines                                    # the defaults summary
    assert _block(lines, "Select system dimensionality:", 5)[1:] == DIMENSIONALITY_LINES
    assert _block(lines, "Select method type:", 5) == METHOD_LINES
    k = lines.index("Available functional categories:")
    assert [x for x in lines[k + 1:k + 16] if x[:1].isdigit()] == DFT_CATEGORY_NAMES


def test_a_slab_still_writes_slab(tmp_path):
    # "2" at the dimensionality question, the P1 sheet of tests/data/ux_cry/slab.cif (BN in 20 Å of vacuum)
    deck, log = convert(tmp_path, ["n", "", "2"], cif=DATA / "slab.cif")
    assert deck.decode().splitlines()[1] == "SLAB", log[-2000:]
    assert deck == (DATA / "slab.d12").read_bytes()


def _opt2d12(tmp_path, parent_deck):
    (tmp_path / "parent.out").write_bytes(lzma.decompress(SUITE.with_suffix(".out.xz").read_bytes()))
    shutil.copy(parent_deck, tmp_path / "parent.d12")
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps({"rules": [{"match": r"Use these exact settings for the new calculation", "answer": "n"}],
                                 "known": [r"[\s\S]"], "max_prompts": 400}))
    tr = tmp_path / "transcript.json"
    p = subprocess.run([sys.executable, str(DRIVER), str(rules), str(tr), str(MACE_CLI), "--no-banner", "opt2d12",
                        "--out-file", "parent.out", "--d12-file", "parent.d12"], cwd=str(tmp_path),
                       env=_env(tmp_path), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    decks = [k for k in tmp_path.glob("*.d12") if k.name != "parent.d12"]
    assert len(decks) == 1, (p.stdout + p.stderr)[-3000:]
    return decks[0].read_bytes(), p.stdout


@pytest.mark.parametrize("parent, base, group", [
    (SUITE.with_suffix(".d12"), "opt2d12_dft_parent", None),
    (DATA / "hf3c.d12", "opt2d12_hf3c_parent", "2"),
    (DATA / "uhf.d12", "opt2d12_uhf_parent", "1"),
])
def test_a_follow_up_keeps_the_parents_method_with_enter(tmp_path, parent, base, group):
    deck, out = _opt2d12(tmp_path, parent)
    assert deck == (DATA / f"{base}.d12").read_bytes(), out[-3000:]
    lines = out.splitlines()
    assert "Dimensionality: 3D (bulk): CRYSTAL" in lines            # the extracted settings' line (:167)
    if group:
        assert f"Select Hartree-Fock category (default: {group}): " in out


def test_the_tables_name_crystals_members():
    from mace.codes.crystal.d12.d12_constants import FUNCTIONAL_CATEGORIES as F
    # the two Hartree-Fock groups are exactly CRYSTAL's HF list, the 3c composites the names ending in 3C
    assert [m for g in I.HF_GROUPS for m in g[2]] == F["HF"]["functionals"]
    assert set(I.HF_GROUPS[1][2]) == {m for m in F["HF"]["functionals"] if m.upper().endswith("3C")}
    assert sorted(I.DFT_ORDER) == sorted(k for k in F if k != "HF")
    assert {k for k in F if any(f.upper().endswith("3C") for f in F[k]["functionals"])} == {"3C", "HF"}
    assert I.DIMENSIONALITY_SHOWN == {"CRYSTAL": "3D (bulk): CRYSTAL", "SLAB": "2D (slab): SLAB",
                                      "POLYMER": "1D (polymer): POLYMER", "MOLECULE": "0D (molecule): MOLECULE"}


def test_the_gui_tables_equal_the_clis():
    """gui/setup.py's literals (it imports no d12 module for them) equal d12_interactive's."""
    from mace.gui import setup as S
    assert S.DFT_ORDER == I.DFT_ORDER and S.GROUP_DISPLAY == I.GROUP_DISPLAY
    assert S.DIMENSIONALITY_SHOWN == I.DIMENSIONALITY_SHOWN
    assert S.COMPOSITE_GROUP_LABEL == I.HF_GROUPS[1][0] == I.GROUP_DISPLAY["3C"]
    assert (S.HF_METHOD_LABEL, S.DFT_METHOD_LABEL, S.POSTHF_METHOD_LABEL) == tuple(t for _, t in I.METHOD_TYPE_OPTIONS)


@pytest.mark.parametrize("name, want", [
    ("HF3C", [("Select method type", "Hartree-Fock (HF)"), ("Select Hartree-Fock category", "Composite (3c)"),
              ("Select Hartree-Fock method", "HF3C")]),
    ("UHF", [("Select method type", "Hartree-Fock (HF)"), ("Select Hartree-Fock category", "Hartree-Fock Methods"),
             ("Select Hartree-Fock method", "UHF")]),
    ("PBEH3C", [("Select method type", "Density Functional Theory (DFT)"),
                ("Select functional category", "Composite (3c)"), (None, "PBEH3C")]),
    ("SCAN", [("Select method type", "Density Functional Theory (DFT)"),
              ("Select functional category", "meta-GGA Functionals"), (None, "SCAN")]),
])
def test_the_gui_rules_for_a_functional(name, want):
    from mace.gui import setup as S
    rules = S.FIELD["functional"].rules("cif2d12", name)
    assert [(r["match"] if r["match"] != S.FIELD["functional"].match else None, r["choose"]) for r in rules] == want


def test_the_method_type_rule_comes_before_the_functionals():
    from mace.gui import setup as S
    rules = S.answer_rules("cif2d12", {"functional": "PBE0", "method": "HF"})
    first = next(r for r in rules if r["match"] == S.METHOD_Q)
    assert first["choose"] == "HF"
    dim = [r for r in S.answer_rules("cif2d12", {"dimensionality": "CRYSTAL"}) if "dimensionality" in r["match"]]
    assert dim == [{"match": r"Select system dimensionality", "choose": "3D (bulk): CRYSTAL"}]


def test_the_known_questions_name_the_category_prompt():
    from mace.gui import setup as S
    for mode in ("cif2d12", "opt2d12"):
        assert r"Select Hartree-Fock category" in S.known_questions(mode)
    assert S._FUNCTIONAL_STEPS.search("Select Hartree-Fock category (default: 1): ")
    assert "method" not in S.DERIVED_ROWS
    f = S.FIELD["method"]
    assert f.label == "Method type"
    assert S.FIELD["dimensionality"].hint == ("3D (bulk), 2D (slab, vacuum along z), 1D (polymer, chain along x) "
                                              "or 0D (molecule)")
