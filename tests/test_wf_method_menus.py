"""WF-METHOD: the workflow planner's method menus are mace convert's.

Rounds 53 (Q-M1 "A"), 58 (Q3 "yes") and 59: the method type first (Hartree-Fock, DFT, Post-HF for later),
then the DFT functional's group (LDA ... Composite (3c)) or the Hartree-Fock group (Hartree-Fock Methods,
Composite (3c)), then the method; round 67: the workflow route offers "the same options, defaults and
result" as the single setup. The planner's advanced first step and a later step's "7: Custom functional"
call d12_interactive.configure_method, mace convert's own menus (one code path). Round 70 (10a): the
template menu is printed once. Round 74 (H1 a): plain Hartree-Fock defaults to UHF with spin on and to
RHF with it off, in every route.

Independent sources (V2): BASE_ENTER_THROUGH and BASE_CONVERT_DFT were captured at 29249609, the
planner's Enter-through first step and mace convert's method menus for Enter (configure_method with
patched input); the member lists and numbers are d12_constants.FUNCTIONAL_CATEGORIES; the 3c basis sets
are the manual's (sec. 5.3-5.4, pp. 158-162: HF3C MINIX, HFSOL3C SOLMINIX, HSE3C def2-mSVP).
"""
import itertools
import sys

import pytest

import listed_wf_method as W

# the planner's first step, every question answered Enter, at 29249609
BASE_ENTER_THROUGH = {
    "basis_set": "POB-TZVP-REV2", "basis_set_type": "INTERNAL", "calculation_type": "OPT",
    "dft_functional": "HSE06", "dft_grid": "XLGRID", "fmixing": 30,   # no "dimensionality" (S-39, DIM2)
    "is_spin_polarized": True, "method": "DFT",
    # mace convert's spelling of the optimization defaults (its options file), the route-parity defect D-5
    "optimization_settings": {"type": "FULLOPTG", "convergence": "Standard", "maxcycle": 800, "toldee": 7,
                              "toldeg": 0.0003, "toldex": 0.0012},
    "optimization_type": "FULLOPTG", "scf_maxcycle": 800, "scf_method": "DIIS", "symmetry_handling": "CIF",
    "tolerances": {"TOLDEE": 7, "TOLINTEG": "7 7 7 7 14"}, "use_dispersion": True, "use_smearing": False,
    "write_only_unique": True,
}

# mace convert's method-type and DFT-group menus, at 29249609 (configure_method, Enter)
BASE_CONVERT_DFT = [
    "Select method type:",
    "1. Hartree-Fock (HF)",
    "2. Density Functional Theory (DFT)",
    "3. Post-HF (not available: later)",
    "(or type a functional's name, e.g. PBE0: its method and family follow)",
    "Select method type (default: 2): ",
    "",
    "Available functional categories:",
    "1. LDA/LSD Functionals",
    "   Local (Spin) Density Approximation functionals",
    "   Examples: SVWN, VBH",
    "2. GGA Functionals",
    "   Generalized Gradient Approximation functionals",
    "   Examples: BLYP, PBE, PBESOL, PWGGA",
    "3. meta-GGA Functionals",
    "   Include kinetic energy density",
    "   Examples: SCAN, r2SCAN, SCAN0, r2SCANh",
    "4. Hybrid Functionals (including range-separated)",
    "   Global and range-separated hybrid functionals",
    "   Examples: B3LYP, PBE0, HSE06, LC-wPBE",
    "5. Composite (3c)",
    "   DFT composite methods with semi-classical corrections (require specific basis sets)",
    "   Examples: PBEH3C, HSE3C, B973C",
    "(or type a functional's name, e.g. PBE0)",
    "Select functional category (default: 4): ",
]

# one path per group (tests/gui/test_setup_prompts.py:175-177 picks VBH, PBE, r2SCAN, HSE06, HSE3C), and the
# four Hartree-Fock methods: the answers to the method menus, then what the first step stores. The numbers
# are the members' places in FUNCTIONAL_CATEGORIES (LDA: SVWN, VBH; GGA: BLYP, PBE, ...; meta-GGA: SCAN,
# r2SCAN, ...; Hybrid: ..., HSE06 7th; 3c: PBEH3C, HSE3C, ...); a [D3✓] functional's D3 question
# takes its Enter (yes). RHF and UHF answer the spin question (UHF is the spin-polarized Hartree-Fock,
# manual p. 131); HF-3c and HFsol-3c ask it as DFT does (spin on: UHF before the block, FIX10).
PATHS = [
    # id, menu answers, method, functional (dft_functional or hf_method), D3, basis, spin
    ("lda-vbh", "2\n1\n2", "DFT", "VBH", False, "POB-TZVP-REV2", True),
    ("gga-pbe", "2\n2\n2\n", "DFT", "PBE", True, "POB-TZVP-REV2", True),
    ("mgga-r2scan", "2\n3\n2", "DFT", "r2SCAN", False, "POB-TZVP-REV2", True),
    ("hybrid-hse06", "2\n4\n7\n", "DFT", "HSE06", True, "POB-TZVP-REV2", True),
    ("3c-hse3c", "2\n5\n2", "DFT", "HSE3C", False, "def2-mSVP", True),
    ("hf-rhf", "1\n1\n1", "HF", "RHF", False, "POB-TZVP-REV2", False),
    ("hf-uhf", "1\n1\n2", "HF", "UHF", False, "POB-TZVP-REV2", True),
    ("hf-hf3c", "1\n2\n1", "HF", "HF3C", False, "MINIX", True),
    ("hf-hfsol3c", "1\n2\n2", "HF", "HFSOL3C", False, "SOLMINIX", True),
]


def _keys(cfg):
    """The method a configuration names: method, functional, D3."""
    hf = cfg["method"] == "HF"
    return {"method": cfg["method"], "functional": cfg.get("hf_method") if hf else cfg.get("dft_functional"),
            "d3": bool(cfg.get("use_dispersion"))}


def _menus(lines):
    """configure_method's printed block: from "Select method type:" to its last line."""
    k = lines.index("Select method type:")
    return [ln for ln in lines[k:]]


# ---------------------------------------------------------------- 1. Enter-through
def test_enter_through_plan_unchanged():
    cfg, lines = W.planner_first_step("")
    assert cfg == BASE_ENTER_THROUGH
    # the method menus are mace convert's: the method type (default DFT), the groups (default Hybrid)
    k = lines.index("Select method type:")
    assert lines[k:k + len(BASE_CONVERT_DFT)] == BASE_CONVERT_DFT
    assert "Select Hybrid functional (default: 7): " in lines
    assert "Add D3 dispersion correction to HSE06? [Y/n] " in lines


# ---------------------------------------------------------------- 2. the same menus and result
@pytest.mark.parametrize("pid,text", [(p[0], p[1]) for p in PATHS] + [("enter", "")])
def test_menus_equal_the_single_setup(pid, text):
    cfg, planner_lines = W.planner_first_step(text)
    opts, convert_lines = W.convert_method(text)
    convert_block = _menus(convert_lines)
    k = planner_lines.index("Select method type:")
    assert planner_lines[k:k + len(convert_block)] == convert_block
    assert _keys(cfg) == _keys(opts)


@pytest.mark.parametrize("pid,keyed", [
    ("enter", {}),
    ("hf-uhf-enter", {r"^Select method type": "1"}),
    ("hf-hf3c", {r"^Select method type": "1", r"^Select Hartree-Fock category": "2"}),
])
def test_convert_and_planner_write_the_same_block(monkeypatch, tmp_path, pid, keyed):
    """mace convert (in process, its saved options file and its deck) and the planner's plan for the same
    menu answers: the same method keys, and NewCifToD12 writes the same method lines from both."""
    monkeypatch.setenv("MACE_FOLDER_SETTINGS", "none")
    site = tmp_path / "site.toml"
    site.write_text("")
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site))
    options, deck, _ = W.convert_options(dict(keyed, **{r"^Do you want to use these default settings": "n"}))
    text = "\n".join([keyed.get(r"^Select method type", ""), keyed.get(r"^Select Hartree-Fock category", "")])
    cfg, _ = W.planner_first_step(text)
    assert _keys(cfg) == _keys(options)
    assert deck is not None
    assert W.method_lines(W.write_deck(cfg)) == W.method_lines(deck)


# ---------------------------------------------------------------- 3. each group
@pytest.mark.parametrize("pid,text,method,functional,d3,basis,spin", PATHS, ids=[p[0] for p in PATHS])
def test_each_group_reaches_its_functional(pid, text, method, functional, d3, basis, spin):
    cfg, lines = W.planner_first_step(text)
    assert cfg["method"] == method
    if method == "HF":
        assert cfg["hf_method"] == functional and "dft_functional" not in cfg
    else:
        assert cfg["dft_functional"] == functional and "hf_method" not in cfg
    assert cfg["use_dispersion"] is d3
    assert cfg["basis_set"] == basis and cfg["basis_set_type"] == "INTERNAL"
    assert cfg["is_spin_polarized"] is spin
    # plain RHF/UHF answer the spin question: it is not asked after them
    assert any(ln.startswith("Use spin polarization?") for ln in lines) is (functional not in ("RHF", "UHF"))
    # a 3c method's basis is its own (no basis menu)
    assert any(ln.startswith("Basis set [1]") for ln in lines) is (basis == "POB-TZVP-REV2")


def test_planner_offers_every_functional_the_cli_offers():
    """Round 68's "same options": every group lists FUNCTIONAL_CATEGORIES' members, numbered as the CLI
    numbers them (the planner's subsets end; PZ and PWLDA, which CRYSTAL23 does not take as functional
    keywords, are not offered)."""
    from mace.codes.crystal.d12.d12_constants import FUNCTIONAL_CATEGORIES as F
    for n, cat in enumerate(("LDA", "GGA", "MGGA", "HYBRID", "3C"), 1):
        _, lines = W.planner_first_step(f"2\n{n}")
        asked = next(i for i, ln in enumerate(lines) if ln.startswith("Select functional category"))
        k = next(i for i, ln in enumerate(lines) if ln.startswith("Available ") and i > asked)
        listed = [ln.split(" - ")[0] for ln in itertools.takewhile(lambda ln: ln[:1].isdigit() and ": " in ln,
                                                                   lines[k + 1:])]
        assert listed == [f"{i}: {name}" for i, name in enumerate(F[cat]["functionals"], 1)], cat
    joined = "\n".join(W.planner_first_step("2\n1")[1])
    assert "PZ" not in joined and "PWLDA" not in joined


# ---------------------------------------------------------------- 4. Post-HF
def test_post_hf_listed_not_offered(monkeypatch):
    cfg, lines = W.planner_first_step("3\n2")
    assert "Post-HF is not available: later" in lines
    assert cfg["method"] == "DFT" and cfg["dft_functional"] == "HSE06"
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit, match="the piped answers are out of step with the questions"):
        W.planner_first_step("3\n3\n3\n3")


# ---------------------------------------------------------------- 5. a later step's custom functional
@pytest.mark.parametrize("text,functional", [
    ("7\n1", "UHF"),                 # HF, Enter, Enter: UHF (the planner's spin default)
    ("7\n1\n1\n1", "RHF"),
    ("7\n1\n2\n1", "HF3C"),
    ("7", "HSE06-D3"),               # DFT, Hybrid, HSE06, D3 at their Enter
    ("7\n2\n4\n7\nn", "HSE06"),
    ("7\n2\n5\n5", "HSESOL3C"),
])
def test_custom_step_functional(text, functional):
    mods, lines = W.custom_step(text)
    assert mods == {"custom_functional": functional}
    _, convert_lines = W.convert_method("\n".join(text.split("\n")[1:]))
    lines = [ln[6:] if ln.startswith("      ") else ln for ln in lines]    # a later step's indent, then mace convert's text
    k = lines.index("Select method type:")
    block = _menus(convert_lines)
    assert lines[k:k + len(block)] == block


def test_custom_step_keeps_its_quick_list():
    for text, mods in (("", {"inherit_functional": True}), ("4", {"new_functional": "HSE06",
                                                                  "use_dispersion": True})):
        assert W.custom_step(text)[0] == mods


# ---------------------------------------------------------------- 6. HF plans, the template menu
@pytest.mark.parametrize("text,lines", [
    ("1", ["UHF"]),                  # plain HF, spin on: UHF, no DFT block
    ("1\n2\n1", ["UHF", "HF3C"]),
    ("1\n2\n2", ["UHF", "HFSOL3C"]),
])
def test_hf_plan_writes_hf_decks(text, lines):
    pytest.importorskip("ase", reason="NewCifToD12 reads the CIF with ase (absent in CI)")
    cfg, _ = W.planner_first_step(text)
    deck = W.write_deck(cfg)
    body = [ln.strip() for ln in deck.splitlines()]
    assert "DFT" not in body and "ENDDFT" not in body
    assert [ln for ln in body if ln in ("UHF", "HF3C", "HFSOL3C")] == lines


@pytest.mark.parametrize("functional,record", [("UHF", "UHF"), ("HF3C", "HF3C"), ("HFSOL3C", "HFSOL3C")])
def test_hf_custom_step_writes_an_hf_deck_through_the_engine(tmp_path, functional, record):
    """A later SP step whose "Custom functional" chose a Hartree-Fock method (engine.py's
    method_modifications custom_functional) gets an HF deck from the real script."""
    import test_plan_step_settings_reach_deck as R
    mods, _ = W.custom_step({"UHF": "7\n1", "HF3C": "7\n1\n2\n1", "HFSOL3C": "7\n1\n2\n2"}[functional])
    step = {"calculation_type": "SP", "inherit_settings": False, "method_modifications": mods,
            "basis_modifications": {"inherit_basis": True}}
    name, body = R._real(tmp_path, {"SP_2": step}, "SP")
    assert "DFT" not in body and record in [ln.strip() for ln in body]


def test_template_menu_once():
    # the described list once ("1: Basic Opt - OPT"), then the prompt; Enter takes the default (3)
    for text in ("", "1"):
        got = W.template_menu(text)
        assert got["listed"] == 1, got
    assert W.template_menu("")["selected"] == W.template_menu("3")["selected"]


# ---------------------------------------------------------------- H1: the Hartree-Fock default
@pytest.mark.parametrize("text,spin,hf,line", [
    ("1", None, "UHF", "Default: UHF (spin-polarized default)"),       # mace convert: spin asked later
    ("1", True, "UHF", "Default: UHF (spin-polarized default)"),       # opt2d12, a spin-polarized parent
    ("1", False, "RHF", None),                                         # opt2d12, a closed-shell parent
    ("1\n1\n1", None, "RHF", "Default: UHF (spin-polarized default)"),  # the user's RHF, kept
    ("1\n2", None, "HF3C", None),                                      # the composites keep entry 1
])
def test_hf_default_follows_spin(text, spin, hf, line):
    assert W.hf_default(text, spin) == {"hf_method": hf, "default_line": line}


def test_hf_parent_method_is_the_default():
    from mace.codes.crystal.d12 import d12_interactive as I
    for parent in ("RHF", "UHF"):
        with W.answers(["1"]):
            got = I.configure_method({"method": "HF", "functional": parent, "spin_polarized": True})
        assert got["hf_method"] == parent


@pytest.mark.parametrize("keyed,hf,uhf_line", [
    ({}, "UHF", True),                                                 # Enter, spin at its default (on)
    ({r"^Use these default advanced settings": "n", r"^Use spin-polarized": "n"}, "RHF", False),
    ({r"^Use these default advanced settings": "n", r"^Use spin-polarized": "n",
      r"^Select Hartree-Fock method": "2"}, "UHF", True),              # a typed UHF is the user's
    ({r"^Select Hartree-Fock method": "1"}, "RHF", False),             # a typed RHF with spin on is kept
])
def test_convert_resolves_the_hf_default_once_spin_is_known(monkeypatch, tmp_path, keyed, hf, uhf_line):
    monkeypatch.setenv("MACE_FOLDER_SETTINGS", "none")
    site = tmp_path / "site.toml"
    site.write_text("")
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site))
    options, deck, lines = W.convert_options(dict(keyed, **{r"^Do you want to use these default settings": "n",
                                                            r"^Select method type": "1"}))
    assert options["hf_method"] == hf and options["functional"] == hf
    assert ("UHF" in [ln.strip() for ln in deck.splitlines()]) is uhf_line
    assert not any(k.startswith("hf_default") for k in options)
    assert f"Method: Hartree-Fock ({hf})" in lines
