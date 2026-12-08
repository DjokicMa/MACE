"""CRYSTAL's command-line menus print each option once (CRY-MENU; Q10a, MARCUS_RULINGS.md round 70: "10a").

The optimization type, basis set type, external and internal basis sets, DFT integration grid and the CIF
space-group choice printed their options twice: the caller's described lines ("1: EXTERNAL - Full-core and
ECP basis sets (recommended)"), then get_user_input's bare list ("1: EXTERNAL"). With ``listed=True``
get_user_input prints only its heading ("Select basis set type (default: 2):") and then reads
"Enter your choice: " as before; the described lines are the menu. Prompts, answers and decks are unchanged.
The one changed line is the external menu's 4th, which now reads as the library's name
(``basis_library.FAMILY_LABELS``): "4: TZVP-REV2 (2022 update) - Rb-I, La-Lu" (was "4: TZVP-REV2 (2022
update: Rb-I, La-Lu)"), so the GUI's rule for "TZVP-REV2 (2022 update)" still finds its line.

Every expected line, head, deck hash and saved option below was printed (or written) by ``mace_cli convert``
or ``mace_cli opt2d12`` at 29249609 (the base, before this change) for the same answers, unless a comment
says otherwise; never by the code under test.
"""
import builtins
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from conftest import REPO_ROOT

from mace.codes.crystal.d12 import d12_constants, menu_nav  # noqa: E402

MACE_CLI = REPO_ROOT / "mace_cli"
DRIVER = REPO_ROOT / "mace" / "gui" / "answer_driver.py"
CIF = Path(__file__).parent / "data" / "1_dia_opt_BULK_OPTGEOM_symm.cif"
OUTPUTS = REPO_ROOT / "examples" / "gui" / "outputs"            # Si_sp.out / Si_sp.d12 (corpus-free)
READ = "Enter your choice: "

# ---- the described lines, printed at 29249609 (mace_cli convert on the diamond CIF) -------------------------
OPT_LINES = ["Optimization types:", "1. FULLOPTG - cell and atoms", "2. CELLONLY - cell only (fixed atoms)",
             "3. ATOMONLY - atoms only (fixed cell)",
             "4. ITATOCEL - cell and atoms, alternating (atoms-cell-atoms-cell)",
             "5. CVOLOPT - cell and atoms at constant volume",
             "6. INTREDUN - cell and atoms, in redundant internal coordinates"]
TYPE_LINES = ["Basis set type:", "1: EXTERNAL - Full-core and ECP basis sets (recommended)",
              "   - DZVP-REV2 / TZVP-REV2", "   - Consistent quality across periodic table",
              "   - ECPs for elements 37-99", "2: INTERNAL - CRYSTAL built-in basis sets",
              "   - Various options with different coverage", "   - Some limitations for heavy elements"]
# lines 1-3 and the two indented lines under 4 as printed at the base; line 4 is the one changed line
# (its name is basis_library.FAMILY_LABELS["full.basis.triplezeta.rev2022"], after it the base's "Rb-I, La-Lu")
EXTERNAL_LINES = ["External basis set:", "1: DZVP-REV2 - Double-zeta + polarization",
                  "   - Good balance of speed and accuracy", "2: TZVP-REV2 - Triple-zeta + polarization",
                  "   - Higher accuracy, more expensive", "3: Custom path - Specify your own basis set directory",
                  "4: TZVP-REV2 (2022 update) - Rb-I, La-Lu",
                  "   - Opt-in: X_POB_TZVP_rev2 for Rb-I, X_pob_TZVP_rev2 for La-Lu;",
                  "     La uses a 46-electron ECP core (basis_sets/PROVENANCE.md)"]
BASE_EXTERNAL_LINE_4 = "4: TZVP-REV2 (2022 update: Rb-I, La-Lu)"
INTERNAL_NAMES = ["STO-3G", "STO-6G", "POB-DZVP", "POB-DZVPP", "POB-TZVP", "POB-DZVP-REV2", "POB-TZVP-REV2",
                  "MINIS", "6-31G*", "def2-SV(P)", "def2-SVP", "def-TZVP", "def2-TZVP"]
INTERNAL_LINES = ["--- STANDARD BASIS SETS ---",
                  "1: STO-3G - Pople's standard minimal basis set (3 Gaussian function contractions)",
                  "7: POB-TZVP-REV2 - POB-REV2 Triple-ζ + polarization basis set",
                  "--- ADDITIONAL BASIS SETS ---",
                  "13: def2-TZVP - Enhanced triple-zeta valence with polarization"]
GRID_LINES = ["Available grids:", "1: OLDGRID - Old default grid from CRYSTAL09, pruned (55,434)",
              "2: DEFAULT - Default grid in CRYSTAL23", "3: LGRID - Large grid, pruned (75,434)",
              "4: XLGRID - Extra large grid (default)", "5: XXLGRID - Extra extra large grid, pruned (99,1454)",
              "6: XXXLGRID - Ultra extra extra large grid, pruned (150,1454)",
              "7: HUGEGRID - Ultra extra extra large grid for SCAN, pruned (300,1454)"]

# menu: (its first line, its heading, the option numbers it shows); the heading and default as printed at
# the base ("Select basis set type (default: 2):")
MENUS = {
    "optimization type": ("Optimization types:", "Select optimization type (default: 1):", 6),
    "basis set type": ("Basis set type:", "Select basis set type (default: {d}):", 2),
    "external basis set": ("External basis set:", "Select external basis set (default: 2):", 4),
    "internal basis set": ("--- STANDARD BASIS SETS ---", "Select internal basis set (default: 7):", 13),
    "integration grid": ("Available grids:", "Select integration grid (default: {g}):", 7),
}

# the heads Setup's parser (gui/setup.py question_options, not edited) read at the base: the GUI's options
BASE_HEADS = {
    "optimization type": ["FULLOPTG", "CELLONLY", "ATOMONLY", "ITATOCEL", "CVOLOPT", "INTREDUN"],
    "basis set type": ["EXTERNAL", "INTERNAL"],
    "external basis set": ["DZVP-REV2", "TZVP-REV2", "Custom path", "TZVP-REV2 (2022 update)"],
    "internal basis set": INTERNAL_NAMES,
    "integration grid": ["OLDGRID", "DEFAULT", "LGRID", "XLGRID", "XXLGRID", "XXXLGRID", "HUGEGRID"],
}

# sha256 of the decks written at the base for the same answers (convert: the diamond CIF; opt2d12: Si_sp)
BASE_DECKS = {
    ("convert", "internal"): "6affbe4b8152f2af99372f32590e9df5468c29d00b84dda9753f556311fbdb64",
    ("convert", "external"): "b38f54b5c27e1349846518afc4b5ae59245ba98bfdbd67f739ea3a7a2b787538",
    ("opt2d12", "external"): "cbb06129be53ed3ebdf316cc4ae5ab982a0829b541142f442290a792606b09a5",
    ("opt2d12", "internal"): "8edb19d15f49eef5f91f4ae595ea64dc661077aacdbb073eada586a2713814fa",
}
# the answers mace_cli convert saved (cif2d12_options.json) at the base, for the two walks
_SAVED = {"symmetry_handling": "CIF", "write_full_cell": False, "validate_symmetry": False, "trigonal_axes": "AUTO",
          "dimensionality": "CRYSTAL", "calculation_type": "OPT",
          "optimization_type": "FULLOPTG",
          "optimization_settings": {"type": "FULLOPTG", "convergence": "Standard", "toldeg": 0.0003,
                                    "toldex": 0.0012, "toldee": 7, "maxcycle": 800, "maxtradius": None},
          "method": "DFT", "method_type": "DFT", "functional": "HSE06-D3", "dft_functional": "HSE06",
          "dispersion": True, "use_dispersion": True, "dft_grid": "XLGRID",
          "tolerances": {"TOLINTEG": "7 7 7 7 14", "TOLDEE": 7}, "spin_polarized": True,
          "is_spin_polarized": True, "spinlock": 0, "smearing": None, "use_smearing": False,
          "smearing_width": 0.0,
          "scf_settings": {"method": "DIIS", "maxcycle": 800, "fmixing": 30, "ppan": True,
                           "biposize": 110000000, "exchsize": 110000000},
          "scf_method": "DIIS", "scf_maxcycle": 800, "fmixing": 30}
BASE_SAVED = {
    "internal": dict(_SAVED, basis_set_type="INTERNAL", basis_set="POB-TZVP-REV2"),
    "external": dict(_SAVED, basis_set_type="EXTERNAL", basis_set="full.basis.triplezeta",
                     basis_set_path="full.basis.triplezeta"),
}
# the walk at the base: "n" to the defaults, Enter up to the basis set type (the 12th question), then its
# answer, then Enter (test_ux_cry_method.BEFORE's first seven, then the method and D3 questions); CRY-KW1
# asks the target pressure and fixed atoms after MAXTRADIUS (Enter keeps the base's deck), so the basis set
# type is the 14th question
WALKS = {"internal": ["n"] + [""] * 12 + ["2"], "external": ["n"] + [""] * 12 + ["1"]}

_NUM = re.compile(r"(?m)^\s*(\d+)\s*[:.]\s")


def _env(d):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_DEV_FAKE_CODES")}
    env.update(HOME=str(d / "home"), XDG_CONFIG_HOME=str(d / "xdg"), MACE_FOLDER_SETTINGS="none")
    (d / "home").mkdir(parents=True, exist_ok=True)
    site = d / "site.toml"
    site.write_text("")
    env["MACE_SITE_CONFIG"] = str(site)
    return env


def _segment(out, name, **fmt):
    """The text of one menu: from its first line to its read prompt."""
    first, heading, _ = MENUS[name]
    head_at = out.index(heading.format(**fmt))
    start = out.rindex(first, 0, head_at)           # its last first line before the heading (not a summary's)
    return out[start:out.index(READ, head_at)]


def _once(out, name, **fmt):
    """Each option number is shown once, and the heading is followed by the read prompt."""
    seg = _segment(out, name, **fmt)
    counts = Counter(_NUM.findall(seg))
    n = MENUS[name][2]
    assert counts == Counter({str(i): 1 for i in range(1, n + 1)}), (name, counts, seg[-1500:])
    assert MENUS[name][1].format(**fmt) + "\n" + READ in out, (name, seg[-600:])
    return seg.splitlines()


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _convert(tmp_path, answers, *extra):
    (tmp_path / "cif").mkdir(parents=True, exist_ok=True)
    shutil.copy(CIF, tmp_path / "cif" / CIF.name)
    stdin = "\n".join(answers + [""] * 80) + "\n" if answers is not None else None
    p = subprocess.run([sys.executable, str(MACE_CLI), "convert", "--no-banner", "--cif_dir", "cif",
                        "--output_dir", "out", *extra], cwd=str(tmp_path), env=_env(tmp_path), input=stdin,
                       stdin=subprocess.DEVNULL if stdin is None else None,
                       capture_output=True, text=True, timeout=300)
    return p, p.stdout + p.stderr


# ------------------------------------------------------------------ 1. a real mace convert walk
@pytest.mark.parametrize("route", ["internal", "external"])
def test_each_menu_once_in_a_real_walk(tmp_path, route):
    pytest.importorskip("ase", reason="CIF parsing needs ase (absent in CI)")
    p, out = _convert(tmp_path / "walk", WALKS[route])
    assert p.returncode == 0, out[-3000:]
    lines = _once(out, "optimization type")
    assert [x for x in lines if x.strip()][:7] == OPT_LINES
    lines = _once(out, "basis set type", d=2)
    assert [x for x in lines if x.strip()][:8] == TYPE_LINES
    if route == "external":
        lines = _once(out, "external basis set")
        assert [x for x in lines if x.strip()][:9] == EXTERNAL_LINES
        assert BASE_EXTERNAL_LINE_4 not in out
        assert "- /" not in "\n".join(lines)            # the bare list's "<name> - <path>" lines are gone
    else:
        lines = _once(out, "internal basis set")
        assert all(x in lines for x in INTERNAL_LINES), lines
    lines = _once(out, "integration grid", g=4)
    assert [x for x in lines if x.strip()][:8] == GRID_LINES
    # the deck and the saved answers are the base's
    decks = sorted((tmp_path / "walk" / "out").glob("*.d12"))
    assert len(decks) == 1 and _sha(decks[0]) == BASE_DECKS[("convert", route)], out[-3000:]
    deck = decks[0].read_bytes()
    saved = tmp_path / "walk" / "cif2d12_options.json"
    assert json.loads(saved.read_text()) == BASE_SAVED[route]
    # and the same deck from the saved answers (--batch --options_file), which asks no menu
    shutil.rmtree(tmp_path / "walk" / "out")
    p2, out2 = _convert(tmp_path / "walk", None, "--batch", "--options_file", "cif2d12_options.json")
    assert p2.returncode == 0, out2[-3000:]
    again = sorted((tmp_path / "walk" / "out").glob("*.d12"))
    assert len(again) == 1 and again[0].read_bytes() == deck


# ------------------------------------------------------------------ 2. a real mace opt2d12 follow-up
def _opt2d12(tmp_path, basis_type):
    d = tmp_path / "w"
    d.mkdir()
    for p in OUTPUTS.glob("Si_sp.*"):
        shutil.copy(p, d / p.name)
    rules = d / "rules.json"
    rules.write_text(json.dumps({"rules": [
        {"match": r"Use these exact settings for the new calculation", "answer": "n"},
        {"match": r"Keep the basis set from the original D12\?", "answer": "n"},
        {"match": r"Select basis set type", "answer": basis_type}],
        "known": [r"[\s\S]"], "max_prompts": 400}))
    tr = d / "transcript.json"
    p = subprocess.run([sys.executable, str(DRIVER), str(rules), str(tr), str(MACE_CLI), "--no-banner", "opt2d12",
                        "--out-file", "Si_sp.out", "--d12-file", "Si_sp.d12"], cwd=str(d), env=_env(d),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    decks = [k for k in d.glob("*.d12") if k.name != "Si_sp.d12"]
    assert len(decks) == 1, (p.stdout + p.stderr)[-3000:]
    return decks[0], p.stdout, json.loads(tr.read_text())["questions"]


@pytest.mark.parametrize("route, answer", [("external", "1"), ("internal", "2")])
def test_opt2d12_basis_menus_once(tmp_path, route, answer):
    """The parent's basis not kept: the basis set type and the basis menu once; Setup's parser reads the
    described lines with the base's heads."""
    from mace.gui import setup as S
    deck, out, qs = _opt2d12(tmp_path, answer)
    # Si_sp.d12's basis is external: the type's default is 1 (printed at the base)
    _once(out, "basis set type", d=1)
    _once(out, f"{route} basis set")
    # the grid's default is the parent's, DEFAULT (2), as printed at the base
    _once(out, "integration grid", g=2)
    # the base's deck without its PPAN line: Si_sp.d12 has no PPAN, and a follow-up now keeps the parent's
    # (pin FIX-P1-ppan-follows-parent); with PPAN put back before the final END it is the base's byte for byte
    text = deck.read_text()
    assert "PPAN" not in text.split()
    end = text.rstrip("\n").rfind("\nEND") + 1
    assert hashlib.sha256((text[:end] + "PPAN\n" + text[end:]).encode()).hexdigest() == BASE_DECKS[("opt2d12", route)]
    by = {}
    for q in qs:
        for name, pat in (("basis set type", "Select basis set type"), (f"{route} basis set", f"Select {route} basis set"),
                          ("integration grid", "Select integration grid")):
            if pat in q["question"]:
                by[name] = S.Question(q)
    assert set(by) == {"basis set type", f"{route} basis set", "integration grid"}
    for name, q in by.items():
        assert q.last == "Enter your choice:"                       # the read prompt, as at the base
        assert q.default == {"basis set type": "1", "integration grid": "2"}.get(name, {"external": "2"}.get(route, "7"))
        if name == "internal basis set":
            continue                                                # its form row: below
        assert [o["head"] for o in q.options] == BASE_HEADS[name], (name, q.options)
        if name != "basis set type":
            assert all(" - " in o["text"] for o in q.options), q.options      # the described lines
    # the Basis set row offers what it offered at the base: every internal set, then the bundled libraries
    row = S._basis_row("opt2d12", list(by.values()), [], None, None, {}, S.schema())
    assert [o["head"] for o in row["options"]] == [S.KEEP_BASIS] + INTERNAL_NAMES + \
        ["DZVP-REV2", "TZVP-REV2", S.CUSTOM_BASIS, "TZVP-REV2 (2022 update)"]
    if route == "internal":
        # numbered as the CLI numbers them. The driver keeps a question's last 1500 characters: at the base
        # those held the bare lines of STO-3G, STO-6G and POB-DZVP only, now STO-3G's and STO-6G's described
        # lines are cut; the row has them from the CLI's table, by name as at the base
        assert [o.get("num") for o in row["options"][1:14]] == [str(i) for i in range(1, 14)]
        assert [o["text"] for o in row["options"][1:3]] == ["STO-3G", "STO-6G"]
        assert row["options"][3]["text"] == "POB-DZVP - POB Double-ζ + polarization basis set"
        assert row["options"][7]["text"] == "POB-TZVP-REV2 - POB-REV2 Triple-ζ + polarization basis set"


def test_a_renumbered_internal_menu_is_not_filled():
    """The Basis set row fills a menu's cut first lines from the CLI's table only when every line it does
    see sits at its table position (a full menu); a menu filtered for the elements is shown as read."""
    from mace.gui import setup as S
    lines = ["3: POB-TZVP - POB Triple-ζ + polarization basis set", "   Elements: H-Br, In, Bi",
             "4: def2-SVP - Split-valence with polarization; widely used", "   Elements: H-Rn"]
    q = S.Question(_question(lines, "Select internal basis set (default: 3):"))
    row = S._basis_row("cif2d12", [q], [], None, None, {}, S.schema())
    internal = [(o["num"], o["head"]) for o in row["options"] if o["group"].startswith("Internal")]
    assert internal == [("3", "POB-TZVP"), ("4", "def2-SVP")]


# ------------------------------------------------------------------ 3. get_user_input(..., listed=True)
def _reads(monkeypatch, typed):
    answers = iter(typed)
    asked = []

    def read(prompt=""):
        asked.append(prompt)
        return next(answers)
    monkeypatch.setattr(builtins, "input", read)
    monkeypatch.setattr(menu_nav, "_REAL_INPUT", read)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    return asked


def test_listed_flag(monkeypatch, capsys):
    options = {"1": "FULLOPTG", "2": "CELLONLY"}
    asked = _reads(monkeypatch, [""])
    assert d12_constants.get_user_input("Select optimization type", options, "1", listed=True) == "1"
    out = capsys.readouterr().out
    assert out == "\nSelect optimization type (default: 1):\n" and asked == [READ]
    assert not re.search(r"(?m)^\s*\d+:", out)
    # an invalid answer is asked again with the same heading and the same message
    asked = _reads(monkeypatch, ["9", "2"])
    assert d12_constants.get_user_input("Select optimization type", options, "1", listed=True) == "2"
    out = capsys.readouterr().out
    assert out.count("\nSelect optimization type (default: 1):\n") == 2 and asked == [READ, READ]
    assert "Invalid input. Please choose from 1, 2" in out and not re.search(r"(?m)^\s*\d+:", out)
    # piped: the third invalid answer stops the run (stop_if_out_of_step)
    _reads(monkeypatch, ["9", "9", "9"])
    with pytest.raises(SystemExit) as e:
        d12_constants.get_user_input("Select optimization type", options, "1", listed=True)
    assert '3 answers in a row to "Select optimization type" were not one of 1, 2' in str(e.value)
    capsys.readouterr()
    # without the keyword the bare list is still printed (other callers: none of the nine)
    _reads(monkeypatch, [""])
    assert d12_constants.get_user_input("Pick", {"1": "one", "2": "two"}, "1") == "1"
    assert capsys.readouterr().out == "\nPick (default: 1):\n1: one\n2: two\n"


def test_the_space_group_menu_once(monkeypatch, capsys):
    """The CIF/spglib space-group mismatch menu (NewCifToD12.verify_and_reduce_to_asymmetric_unit):
    rock salt in its primitive rhombohedral cell given as P1 (tests/test_cif_spglib_group_choice.py)."""
    pytest.importorskip("spglib")
    pytest.importorskip("ase", reason="NewCifToD12 imports ase")
    import numpy as np
    from mace.codes.crystal.d12 import NewCifToD12
    a = 5.64 / np.sqrt(2)
    cif = {"a": a, "b": a, "c": a, "alpha": 60.0, "beta": 60.0, "gamma": 60.0, "spacegroup": 1,
           "symbols": ["Na", "Cl"], "atomic_numbers": [11, 17], "positions": [[0, 0, 0], [0.5, 0.5, 0.5]],
           "name": "prim"}
    asked = _reads(monkeypatch, [""])
    result = NewCifToD12.verify_and_reduce_to_asymmetric_unit(cif, 1e-5, interactive=True)
    out = capsys.readouterr().out
    assert result["spacegroup"] == 1 and asked == [READ]         # Enter: the CIF's group (3, the default)
    seg = out[out.index("Options:"):]
    assert Counter(_NUM.findall(seg)) == Counter({"1": 1, "2": 1, "3": 1}), seg
    # the described lines as printed at the base, then the heading alone
    assert "  1: Try different tolerance values\n  2: Proceed with spglib space group 225\n" in seg
    assert "\nSelect option (default: 3):\n" in seg and "1: tolerance" not in seg


# ------------------------------------------------------------------ 4. Setup reads the described menu
def _question(lines, heading):
    """A question as answer_driver records it: what was printed since the last answer, then the prompt."""
    return {"question": "\n" + "\n".join(lines) + "\n\n" + heading + "\n" + READ, "prompt": READ}


def test_setup_reads_the_described_menu():
    from mace.gui import setup as S
    from mace.gui.answer_driver import pick
    from mace.codes.crystal.d12 import basis_library as BL
    # gui/setup.py question_options (not edited) on the transcripts as printed now: the base's heads
    texts = {"optimization type": (OPT_LINES, "Select optimization type (default: 1):"),
             "basis set type": (TYPE_LINES, "Select basis set type (default: 2):"),
             "external basis set": (EXTERNAL_LINES, "Select external basis set (default: 2):"),
             "integration grid": (GRID_LINES, "Select integration grid (default: 4):")}
    qs = {}
    for name, (lines, heading) in texts.items():
        q = S.Question(_question(lines, heading))
        qs[name] = q
        assert [o["head"] for o in q.options] == BASE_HEADS[name], name
        assert q.default == heading.split("default: ")[1].rstrip("):") and q.last == "Enter your choice:"
    # the described grid line keeps the "(default)" marker (test_grid_menu_default_label.py)
    assert qs["integration grid"].options[3]["text"] == "XLGRID - Extra large grid (default)"
    # a basis directory the JSON names reads as its family's name; another directory as its short path
    f, q = S.FIELD["basis_set"], qs["external basis set"]
    sets = REPO_ROOT / "mace" / "codes" / "crystal" / "d12" / "basis_sets"
    for path, label in ((str(sets / "full.basis.triplezeta") + "/", "TZVP-REV2"),
                        (str(sets / "full.basis.doublezeta") + "/", "DZVP-REV2"),
                        (str(sets / "full.basis.triplezeta.rev2022") + "/", "TZVP-REV2 (2022 update)"),
                        ("full.basis.triplezeta.rev2022", "TZVP-REV2 (2022 update)"),
                        ("full.basis.doublezeta", "DZVP-REV2"),
                        ("/x/my_basis/", "/x/my_basis/")):
        assert S._value_label(f, q, {"basis_set": path}) == (path, label), path
    # the labels are the library's own names (gui/setup.py _basis_row reads the same table)
    assert [BL.FAMILY_LABELS[k] for k in ("full.basis.doublezeta", "full.basis.triplezeta",
                                          "full.basis.triplezeta.rev2022")] == \
        ["DZVP-REV2", "TZVP-REV2", "TZVP-REV2 (2022 update)"]
    # answer_driver.pick (BasisField.rules' "choose") finds each external line on the new text
    text = "\n".join(EXTERNAL_LINES)
    assert [pick(text, x) for x in ("TZVP-REV2 (2022 update)", "TZVP-REV2", "Custom path", "DZVP-REV2")] == \
        ["4", "2", "3", "1"]
    assert pick("\n".join(EXTERNAL_LINES[:6] + [BASE_EXTERNAL_LINE_4]), "TZVP-REV2 (2022 update)") is None


def test_the_prompt_catalog_renders_a_listed_call():
    """tests/gui/cli_prompts.py renders a listed=True call as the CLI prints it: the heading, then the read."""
    sys.path.insert(0, str(Path(__file__).parent / "gui"))
    import cli_prompts as CP
    rows = [p for p in CP.prompts("Crystal_d12/d12_constants.py") if p.func == "get_user_input"]
    by = {p.prompt.strip().splitlines()[0]: p for p in rows}
    for heading in ("Select basis set type (default: X):", "Select external basis set (default: X):",
                    "Select internal basis set (default: X):", "Select integration grid (default: X):"):
        assert by[heading].prompt == "\n" + heading + "\n" + READ, by[heading].prompt
    # the SCF mixing scheme prints a heading only: its call keeps the bare list
    assert by["Select SCF mixing scheme (default: X):"].prompt.endswith("\n1: X\n" + READ)


# ------------------------------------------------------------------ 5. known_questions without duplicates
def test_known_questions_unique():
    from mace.gui import setup as S
    for mode in S.MODES:
        k = S.known_questions(mode)
        assert len(set(k)) == len(k), (mode, [x for x, n in Counter(k).items() if n > 1])
        # the base's order (gates, default rules, fields, KNOWN_QUESTIONS) with later duplicates dropped
        raw = [g["match"] for g in S.GATES[mode].values()] + [r["match"] for r in S.DEFAULT_RULES[mode]]
        raw += [f.match for f in S.FIELDS if mode in f.modes and not getattr(f, "no_default", False)]
        raw += S.KNOWN_QUESTIONS[mode]
        raw += [q for q in (S.magnetic_order_question(mode),) if q]     # then the Magnetic order question (FIX7)
        assert k == list(dict.fromkeys(raw)), mode
