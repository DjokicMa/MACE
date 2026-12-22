"""Setup answers only the questions it knows (answer_driver.py).

Calculation Setup runs the real CLI (cif2d12 / opt2d12 / opt2d3) and
answers its questions by rule. A question no rule names used to get Enter,
the CLI's default, silently: a reworded prompt then turned a GUI answer into
a default without notice. Now such a question gets Enter only when it is on
Setup's list of questions where Enter is the intended answer
(setup.known_questions); any other question stops the run and names it.

The flows test runs every Setup route through the driver (each mode and
calculation type: the defaults, the survey of every question, and answers
that open further questions) and asserts each question was matched by a
rule or by the list: a changed prompt in the CLI fails here first.
"""
import importlib.util
import json
import lzma
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import cli_prompts as CP
import guiharness as H
import prompt_coverage as PC

pytest.importorskip("numpy")

sys.path.insert(0, str(H.REPO_ROOT))
from mace.gui import clirun  # noqa: E402
from mace.gui import setup as S  # noqa: E402

DRIVER = H.REPO_ROOT / "mace" / "gui" / "answer_driver.py"

FAKE_CLI = """
import sys
from pathlib import Path
a = input("Use the usual thing? [Y/n] ")
b = input("A question nobody has seen before? [y/N] ")
Path(sys.argv[1]).write_text(repr((a, b)))
"""


def _drive(tmp_path, spec):
    cli = tmp_path / "fake_cli.py"
    cli.write_text(FAKE_CLI)
    rules, tr, done = tmp_path / "rules.json", tmp_path / "tr.json", tmp_path / "done.txt"
    rules.write_text(json.dumps(spec))
    p = subprocess.run([sys.executable, str(DRIVER), str(rules), str(tr), str(cli), str(done)],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    return p, json.loads(tr.read_text()), done


def test_an_unknown_question_stops_the_run_and_is_named(tmp_path):
    p, tr, done = _drive(tmp_path, {"rules": [], "known": [r"Use the usual thing\?"]})
    assert p.returncode == 3, (p.returncode, p.stdout, p.stderr)
    assert not done.exists(), "the unknown question was answered"
    assert "A question nobody has seen before?" in (tr["error"] or "")
    first, second = tr["questions"]
    assert first["answer"] == "" and first["known"] == 0 and first["rule"] is None
    assert second["answer"] is None


def test_known_and_ruled_questions_run_through(tmp_path):
    p, tr, done = _drive(tmp_path, {"rules": [{"match": r"nobody has seen", "answer": "y"}],
                                    "known": [r"Use the usual thing\?"]})
    assert p.returncode == 0, (p.stdout, p.stderr)
    assert done.read_text() == repr(("", "y"))
    assert tr["error"] is None


def test_no_list_means_every_question_needs_a_rule(tmp_path):
    p, tr, done = _drive(tmp_path, {"rules": []})
    assert p.returncode == 3 and not done.exists()
    assert "Use the usual thing?" in tr["error"]


def test_setup_reports_an_unknown_question(tmp_path, monkeypatch):
    """run_setup turns the driver's stop into a SetupError naming the question."""
    src = tmp_path / "src"
    shutil.copytree(H.EXAMPLES / "outputs", src)
    real = S.known_questions
    monkeypatch.setattr(S, "known_questions", lambda mode: [k for k in real(mode) if "MAXCYCLE" not in k])
    req = S.Request({"answers": {}, "patches": {}, "preview": False})
    with pytest.raises(S.SetupError, match=r"mace opt2d12 did not ask what Setup expected: "
                                           r"a question Setup does not know \(not answered\): .*MAXCYCLE \[60\]"):
        S.run_setup(req, "opt2d12", "SP", tmp_path / "w", src / "Si_sp.out", "Si_sp.out",
                    S.source_key("opt2d12", src / "Si_sp.out"), lambda k: None, lambda k, v, n: None, None)


# ------------------------------------------------------------ every question in the CLI sources (no CLI run)
# cli_prompts reads every prompt call in the sources of the CLIs Setup runs; each must match a
# Setup regex or be listed, with its reason, in prompt_coverage.UNANSWERED. A new or reworded
# question fails here even on a route the sweeps below do not run.
MIN_PROMPTS = {"cif2d12": 200, "opt2d12": 200, "opt2d3": 70}


def _setup_regexes(mode):
    pats = list(S.known_questions(mode))
    for f in S.FIELDS:
        if mode in f.modes:
            pats += [r["match"] for r in f.rules(mode, "PBE0" if f.id == "functional" else "x")]
    return [re.compile(p, re.I | re.S) for p in pats]


def _unanswered_prompts():
    """(mode, prompt) for each prompt no Setup regex matches."""
    out = []
    for mode in CP.MODE_FILES:
        regs = _setup_regexes(mode)
        for p in CP.all_prompts(mode):
            if p.prompt is not None and any(r.search(p.text) or r.search(p.prompt) for r in regs):
                continue
            out.append((mode, p))
    return out


def _entry_for(p):
    name = Path(p.file).name
    return next((k for k in PC.UNANSWERED if k[0] == name and k[1] in p.text), None)


def test_the_extractor_finds_the_questions():
    for mode, files in CP.MODE_FILES.items():
        ps = CP.all_prompts(mode)
        assert len(ps) >= MIN_PROMPTS[mode], (mode, len(ps))
        for rel in files:
            if not rel.endswith("d12_constants.py") or mode != "opt2d3":
                assert any(p.file == rel for p in ps), f"no question found in {rel}"


def test_every_cli_question_is_answered_or_listed():
    missing = [f"{mode}: {p.file}:{p.line} {p.text.strip()[-160:]!r}"
               for mode, p in _unanswered_prompts() if _entry_for(p) is None]
    assert not missing, ("questions no Setup regex matches and prompt_coverage.UNANSWERED does not list "
                         "(add a pattern to setup.KNOWN_QUESTIONS if Setup can reach it and Enter keeps "
                         "a sensible default, else list it with its reason):\n" + "\n".join(missing))


def test_every_listed_question_still_exists_unanswered():
    used = {_entry_for(p) for _, p in _unanswered_prompts()}
    stale = [k for k in PC.UNANSWERED if k not in used]
    assert not stale, f"listed but no longer an unanswered question in the sources: {stale}"
    assert {v[0] for v in PC.UNANSWERED.values()} <= {PC.NOT_REACHABLE, PC.NO_DEFAULT, PC.AFTER_A_STOP}


# ------------------------------------------------------------ every Setup route, every question matched
def _flows():
    out = []
    for mode in S.MODES:
        for calc in S.CALC_TYPES[mode]:
            out.append((mode, calc, "defaults", None))
            out.append((mode, calc, "survey", None))
    # the calculation type is cif2d12's own question (run_setup answers it)
    for calc in ("SP", "FREQ"):
        out.append(("cif2d12", calc, "answers", {"calc_type": calc}))
    # answers that open further questions
    more = [
        ("cif2d12", "OPT", {"functional": "PBE0"}), ("cif2d12", "OPT", {"basis_set": "POB-DZVP-REV2"}),
        ("cif2d12", "OPT", {"basis_type": "EXTERNAL"}), ("cif2d12", "OPT", {"spin": False}),
        ("cif2d12", "OPT", {"smearing": True, "smear_width": "0.005", "fmixing": "30"}),
        ("cif2d12", "OPT", {"method": "HF"}), ("cif2d12", "OPT", {"dimensionality": "SLAB"}),
        ("cif2d12", "OPT", {"dimensionality": "MOLECULE"}), ("cif2d12", "FREQ", {"calc_type": "FREQ", "ir": True}),
        ("opt2d12", "OPT", {"functional": "HSE06"}), ("opt2d12", "SP", {"fmixing": "40"}),
        ("opt2d12", "SP", {"spin": False}), ("opt2d12", "FREQ", {"numderiv": "Two displacements per atom"}),
        ("opt2d3", "BAND", {"band_format": "K-point vectors"}), ("opt2d3", "BAND", {"band_path": "Template selection"}),
        ("opt2d3", "BAND", {"band_range": "Around Fermi level"}),
        ("opt2d3", "BAND", {"band_range": "Custom range"}),
        ("opt2d3", "DOSS", {"doss_projection": "Total DOS only"}), ("opt2d3", "DOSS", {"doss_range": "Energy window around Fermi level"}),
        ("opt2d3", "DOSS", {"doss_projection": "Projected DOS on specific atoms"}),
        ("opt2d3", "DOSS", {"doss_resolution": "Step"}), ("opt2d3", "DOSS", {"doss_resolution": "Points"}),
        ("cif2d12", "OPT", {"opt_convergence": "Custom"}), ("cif2d12", "OPT", {"tolerance": "Custom"}),
        ("opt2d12", "SP", {"basis_keep": False}),
        # one functional of each category (VBH: the LDA question, "Select LDA/LSD functional")
        ("cif2d12", "OPT", {"functional": "VBH"}), ("cif2d12", "OPT", {"functional": "PBE"}),
        ("cif2d12", "OPT", {"functional": "r2SCAN"}), ("cif2d12", "OPT", {"functional": "HSE3C"}),
        # the Hartree-Fock category question (UX-CRY): each group, a 3c DFT name, the Method type with a functional
        ("cif2d12", "OPT", {"functional": "UHF"}), ("cif2d12", "OPT", {"functional": "HF3C"}),
        ("cif2d12", "OPT", {"functional": "PBEH3C"}), ("cif2d12", "OPT", {"method": "HF", "functional": "HFSOL3C"}),
        ("cif2d12", "OPT", {"dimensionality": "CRYSTAL"}), ("opt2d12", "SP", {"functional": "HF3C"}),
        ("opt2d12", "SP", {"functional": "VBH"}),
        # CRY-KW1: a k-point mesh typed for a new deck (SHRINK), a target pressure for an optimization (EXTPRESS)
        ("cif2d12", "OPT", {"k_mesh": "8 8 8"}), ("cif2d12", "OPT", {"target_pressure": "5"}),
        ("opt2d12", "OPT", {"target_pressure": "2"}),
        # CRY-KW1 part b: the dispersion form, one flow per form other than D3(BJ) (HSE06, MACE's default; D2 on
        # PBE: CRYSTAL23 refuses it with HSE06, d12_constants.DISPERSION_FORM_REFUSED)
        ("cif2d12", "SP", {"dispersion_form": "D3(BJ) + three-body"}), ("cif2d12", "SP", {"dispersion_form": "D3(zero)"}),
        ("cif2d12", "SP", {"dispersion_form": "D3(zero) + three-body"}),
        ("cif2d12", "SP", {"functional": "PBE", "dispersion_form": "D2"}),
        # CRY-KW1 part b: fixed atoms (FRAGMENT) on an optimization
        ("cif2d12", "OPT", {"fixed_atoms": "1"}),
        # CRY-KW1 part b: the gCP correction on a basis set CRYSTAL23's gCP table lists (POB-TZVP, HSE06)
        ("cif2d12", "SP", {"basis_set": "POB-TZVP", "gcp": "gCP (automatic, GCPAUTO)"}),
    ]
    # every FREQ template opens its own questions
    for t in ("IR spectrum", "Raman spectrum", "IR + Raman spectra", "Thermodynamic properties",
              "Phonon band structure", "Phonon density of states", "Custom settings"):
        more.append(("cif2d12", "FREQ", {"calc_type": "FREQ", "freq_template": t}))
    more.append(("opt2d12", "FREQ", {"freq_template": "Custom settings"}))
    # FREQ answers in "Other questions" that open each template's own customizations
    fq = {"calc_type": "FREQ"}
    more += [
        ("cif2d12", "FREQ", {**fq, "freq_template": "IR spectrum", "q:Customize spectral range?": "y"}),
        ("cif2d12", "FREQ", {**fq, "freq_template": "Thermodynamic properties", "q:Customize temperature range?": "y"}),
        # the band path's crystal system and template ("Select template (0-3)" is not the FREQ template menu)
        ("cif2d12", "FREQ", {**fq, "freq_template": "Phonon band structure", "q:Customize supercell size?": "y",
                             "q:Select method (1-4) [1]": "2"}),
        ("cif2d12", "FREQ", {**fq, "freq_template": "Phonon band structure", "q:Select format (1-4) [1]": "2",
                             "q:Customize k-point density?": "y"}),
        ("cif2d12", "FREQ", {**fq, "freq_template": "Phonon density of states",
                             "q:2: INS - Inelastic neutron scattering spectrum": "2", "q:Customize supercell size?": "y"}),
        # custom settings: IR by CPHF (its iterations and tolerance) or Wannier (RELOCAL), Raman,
        # thermodynamics, restart
        ("opt2d12", "FREQ", {"freq_template": "Custom settings", "ir": True, "q:Calculate Raman intensities?": "y",
                             "q:Calculate thermodynamic properties?": "y", "q:Configure restart capability?": "y"}),
        ("opt2d12", "FREQ", {"freq_template": "Custom settings", "ir": True, "q:Select method (1-3) [3]": "2"}),
        # custom settings: IR and Raman spectra (IRSPEC/RAMSPEC) and their settings, RAMANEXP
        ("opt2d12", "FREQ", {"freq_template": "Custom settings", "ir": True, "q:Calculate Raman intensities?": "y",
                             "q:Customize spectral range?": "y", "q:Select broadening (1-2)": "2",
                             "q:Use RAMANEXP for experimental conditions?": "y"}),
        ("cif2d12", "FREQ", {**fq, "freq_template": "Custom settings", "ir": True}),
        # custom settings: phonon dispersion (supercell, INTERPHESS, bands from a template, DOS, INS)
        ("opt2d12", "FREQ", {"freq_template": "Custom settings", "q:Select mode (1-2)": "2",
                             "q:Select supercell method (1-3)": "2", "q:Select path method (1-4)": "2",
                             "q:Calculate INS (Inelastic Neutron Scattering) spectrum?": "y"}),
        ("opt2d12", "FREQ", {"freq_template": "Custom settings", "q:Select mode (1-2)": "2",
                             "q:High-symmetry points only (quick check)": "2"}),
    ]
    out += [(m, c, "answers", a) for m, c, a in more]
    return out


FLOWS = _flows()
SRC = {"cif2d12": "structures/MgO.cif", "opt2d12": "outputs/Si_sp.out", "opt2d3": "outputs/Si_sp.out"}


@pytest.fixture(scope="module")
def staged(tmp_path_factory):
    """One staged input per mode and calculation type (the CLI only reads it)."""
    tmp = tmp_path_factory.mktemp("prompts")
    cache = {}

    def get(mode, calc):
        if (mode, calc) not in cache:
            d = tmp / f"src_{mode}_{calc}".replace("+", "_")
            shutil.copytree(H.EXAMPLES / Path(SRC[mode]).parent, d)
            if mode == "opt2d3":
                (d / "Si_sp.f9").write_text("wavefunction placeholder\n")
            work = tmp / f"w_{mode}_{calc}".replace("+", "_")
            st = S.stage(mode, calc, work, d / Path(SRC[mode]).name, Path(SRC[mode]).name, None, None)
            cache[(mode, calc)] = (st, work)
        return cache[(mode, calc)]
    return get


@pytest.mark.parametrize("mode, calc, kind, answers", FLOWS,
                         ids=[f"{m}-{c}-{k}" + (("-" + "-".join(f"{a}={v}" for a, v in x.items())) if x else "")
                              for m, c, k, x in FLOWS])
def test_every_question_of_every_setup_route_is_matched(staged, mode, calc, kind, answers):
    if mode == "cif2d12":
        pytest.importorskip("ase")
    st, work = staged(mode, calc)
    rules = {"defaults": lambda: list(S.DEFAULT_RULES[mode]), "survey": lambda: S.survey_rules(mode),
             "answers": lambda: S.answer_rules(mode, answers)}[kind]()
    tag = kind + "_" + "_".join(sorted(answers or {})) + str(abs(hash(json.dumps(answers, sort_keys=True))) % 10**6)
    r = S.ask(st, work, rules, tag)
    if (mode, calc) == ("opt2d3", "TRANSPORT"):
        # Si_sp.out prints no Fermi energy and has no BAND or DOSS run beside it: TRANSPORT's chemical
        # potentials cannot be relative to E_F, so the CLI asks for absolute ones, which have no default
        # (never a guessed -2..+2 eV). Unanswered, the run stops there; Setup asks both rows, and with
        # two values the CLI writes the deck (equal to the piped CLI's: tests/test_fix_w12.py). With a
        # Fermi energy: test_transport_on_an_output_with_a_fermi_energy_asks_relative_to_it
        assert r["error"] and "Minimum μ (eV, absolute)" in r["error"], r["error"]
        assert S.absolute_mu_unanswered(mode, calc, r)
        r = S.ask(st, work, rules + S.answer_rules(mode, {"transport_mu_min": "-7", "transport_mu_max": "-3"}),
                  tag + "_mu")
        assert r["error"] is None, r["error"]
        # the typed answers, the step at the prompt's own default "μ step (eV) [0.01]"
        lines = (r["deck"] or "").splitlines()
        assert lines[lines.index("MURANGE") + 1] == "-7.0 -3.0 0.01", r["deck"]
    assert r["error"] is None, r["error"]
    assert r["questions"], r["log"][-2000:]
    unmatched = [S.Question(q).last for q in r["questions"] if q.get("rule") is None and q.get("known") is None]
    assert not unmatched, f"answered with a bare Enter: {unmatched}"
    if kind == "defaults" and calc == "SPOLBP":
        # SPOLBP has no default reference: Enter at its question is refused with the reason (Setup's row asks it)
        assert r["deck"] is None and "SPOLBP needs a reference" in S.refusal(r["log"]), r["log"][-2000:]
    elif kind == "defaults" and calc == "COOP" and importlib.util.find_spec("ase") is None:
        # without ASE (CI's pytest job: requirements-test.txt; requirements.txt installs it) the default bonded pairs
        # cannot be found: opt2d3's named refusal (d3_coop.default_interactions), rc 1, and the Interactions
        # question's own list (choice 3) is the way on
        assert r["deck"] is None and r["code"] == 1, r["log"][-2000:]
        assert "the bonded pairs need the structure of the output, which is read with ASE" in r["log"], r["log"][-2000:]
        assert "give the interactions instead" in r["log"] and "3: Your own list" in r["log"], r["log"][-2000:]
    elif kind == "defaults":
        assert r["deck"] is not None, r["log"][-2000:]
    if "functional" in (answers or {}):
        # a Hartree-Fock method's question is "Select Hartree-Fock method" (UX-CRY: after its category question)
        fre = (re.compile(r"Select Hartree-Fock method") if answers["functional"] in S.hf_methods()
               else S.FIELD["functional"].re)
        fq = [q for q in r["questions"] if fre.search(q["question"])]
        assert fq and all(q.get("rule") is not None for q in fq), "the functional's question was not answered"


# ------------------------------------------------------------ other inputs: other questions
# The CLI asks more on some inputs: a CIF spglib cannot reduce (P1, a slab or molecule in a
# box) no longer asks "Use the 'reduced' structure anyway?" (U-339); an output with a Fermi energy asks
# TRANSPORT's chemical potential relative to it. Each runs through every Setup route.
_CIF_HEAD = ("data_{name}\n_cell_length_a {a}\n_cell_length_b {b}\n_cell_length_c {c}\n"
             "_cell_angle_alpha {al}\n_cell_angle_beta {be}\n_cell_angle_gamma {ga}\n"
             "_symmetry_space_group_name_H-M 'P 1'\n_symmetry_Int_Tables_number 1\n\n"
             "loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n"
             "_atom_site_fract_z\n_atom_site_occupancy\n")
CIFS = {
    # no symmetry at all: spglib's asymmetric unit is every atom
    "p1.cif": (dict(a=4.91, b=5.37, c=6.02, al=83.0, be=97.0, ga=101.0),
               [("Si", .02, .11, .07), ("O", .31, .19, .42), ("O", .58, .73, .26), ("Mg", .77, .44, .81)]),
    # a buckled BN sheet in 20 Å of vacuum
    "slab.cif": (dict(a=2.51, b=2.51, c=20.0, al=90.0, be=90.0, ga=120.0),
                 [("B", 1 / 3, 2 / 3, .50), ("N", 2 / 3, 1 / 3, .51)]),
    # a water molecule in a box
    "molecule.cif": (dict(a=12.0, b=12.0, c=12.0, al=90.0, be=90.0, ga=90.0),
                     [("O", .50, .50, .50), ("H", .5797, .50, .5497), ("H", .4203, .50, .5497)]),
}


def _cif_text(name):
    cell, atoms = CIFS[name]
    rows = "".join(f"{el}{i + 1} {el} {x:.6f} {y:.6f} {z:.6f} 1.0\n" for i, (el, x, y, z) in enumerate(atoms))
    return _CIF_HEAD.format(name=name[:-4], **cell) + rows


def _other_flows():
    out = []
    for cif in CIFS:
        for calc in S.CALC_TYPES["cif2d12"]:
            out += [("cif2d12", calc, k, cif) for k in ("defaults", "survey")]
    # graphene_slab_sp.out: a slab with a Fermi energy (a conducting state)
    for mode in ("opt2d12", "opt2d3"):
        for calc in S.CALC_TYPES[mode]:
            out += [(mode, calc, k, "outputs/graphene_slab_sp.out") for k in ("defaults", "survey")]
    # corpus outputs (skipped without the test/ corpus): spin-polarized, a molecule
    for pat in ("SP/1_dia_opt_rev1_sp_B3LYP-D3-D3_optimized.out",
                "SP/EC_MOLECULE_OPT_symm_HSESOL3C_SOLDEF2MSVP_opt_HSESOL3C_optimized_sp_HSESOL3C_optimized.out"):
        for mode in ("opt2d12", "opt2d3"):
            for calc in S.CALC_TYPES[mode]:
                out += [(mode, calc, k, "corpus:" + pat) for k in ("defaults", "survey")]
    return out


OTHER = _other_flows()


def _stage_other(tmp, mode, calc, src):
    d = tmp / "src"
    d.mkdir()
    if src in CIFS:
        p = d / src
        p.write_text(_cif_text(src))
    else:
        if src.startswith("corpus:"):
            from conftest import find_data
            real = find_data(src[len("corpus:"):])
        else:
            real = H.EXAMPLES / src
        p = d / real.name
        shutil.copy2(real, p)
        d12 = real.with_suffix(".d12")
        if d12.exists():
            shutil.copy2(d12, d / d12.name)
        if mode == "opt2d3":
            (d / (p.stem + ".f9")).write_text("wavefunction placeholder\n")
    work = tmp / "work"
    return S.stage(mode, calc, work, p, p.name, None, None), work


@pytest.mark.parametrize("mode, calc, kind, src", OTHER, ids=[f"{m}-{c}-{k}-{Path(s).name[:24]}" for m, c, k, s in OTHER])
def test_every_question_on_other_inputs_is_matched(tmp_path, mode, calc, kind, src):
    if mode == "cif2d12":
        pytest.importorskip("ase")
        pytest.importorskip("spglib")
    st, work = _stage_other(tmp_path, mode, calc, src)
    rules = list(S.DEFAULT_RULES[mode]) if kind == "defaults" else S.survey_rules(mode)
    r = S.ask(st, work, rules, kind)
    assert r["error"] is None, r["error"]
    if "MOLECULE" in src and calc in ("BAND", "DOSS", "TRANSPORT", "COOP", "XFAC"):
        # opt2d3 refuses these for a molecule before asking anything; Setup shows its words
        assert r["deck"] is None and "requires a periodic structure" in S.refusal(r["log"]), r["log"][-2000:]
        return
    if "MOLECULE" in src and calc == "ORBITALS":
        # a molecule's ORBITALS deck has nothing to choose (no k mesh): no question, one deck
        assert not r["questions"] and r["deck"] is not None, r["log"][-2000:]
        return
    assert r["questions"], r["log"][-2000:]
    unmatched = [S.Question(q).last for q in r["questions"] if q.get("rule") is None and q.get("known") is None]
    assert not unmatched, f"answered with a bare Enter: {unmatched}"
    if kind == "defaults" and calc == "SPOLBP":
        # SPOLBP has no default reference: Enter at its question is refused with the reason (Setup's row asks it)
        assert r["deck"] is None and "SPOLBP needs a reference" in S.refusal(r["log"]), r["log"][-2000:]
    elif kind == "defaults" and calc == "COOP" and importlib.util.find_spec("ase") is None:
        # without ASE (CI's pytest job: requirements-test.txt; requirements.txt installs it) the default bonded pairs
        # cannot be found: opt2d3's named refusal (d3_coop.default_interactions), rc 1, and the Interactions
        # question's own list (choice 3) is the way on
        assert r["deck"] is None and r["code"] == 1, r["log"][-2000:]
        assert "the bonded pairs need the structure of the output, which is read with ASE" in r["log"], r["log"][-2000:]
        assert "give the interactions instead" in r["log"] and "3: Your own list" in r["log"], r["log"][-2000:]
    elif kind == "defaults":
        assert r["deck"] is not None, r["log"][-2000:]


def test_the_p1_cif_is_not_asked_the_reduced_structure_question(tmp_path):
    """The P1 case above: every atom is its own orbit, so the CLI has nothing to ask (U-339)."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    st, work = _stage_other(tmp_path, "cif2d12", "SP", "p1.cif")
    r = S.ask(st, work, list(S.DEFAULT_RULES["cif2d12"]), "p1")
    assert not any("'reduced' structure anyway" in q["question"] for q in r["questions"]), r["log"][-2000:]


def test_transport_on_an_output_with_a_fermi_energy_asks_relative_to_it(tmp_path):
    st, work = _stage_other(tmp_path, "opt2d3", "TRANSPORT", "outputs/graphene_slab_sp.out")
    r = S.ask(st, work, [], "fermi")
    assert any("μ (eV below Fermi)" in q["question"] for q in r["questions"]), r["log"][-2000:]


def test_a_question_with_nothing_to_keep_stops_the_run(staged):
    """opt2d3's custom band labels ask "Path:" with no default: Enter would answer nothing, so
    Setup stops there and names the question (it used to send Enter)."""
    st, work = staged("opt2d3", "BAND")
    r = S.ask(st, work, S.answer_rules("opt2d3", {"band_path": "Custom labels"}), "custom_labels")
    assert r["error"] and "Path:" in r["error"], r["error"]
    assert r["questions"][-1]["answer"] is None


def test_potc_points_keep_their_count_and_stop_at_the_coordinates(staged):
    """POTENTIAL as POTC at custom points: "Number of points:" keeps its default (1); the point
    itself has none, so Setup stops at "Point 1 (x y z)" and names it."""
    st, work = staged("opt2d3", "POTENTIAL")
    r = S.ask(st, work, S.answer_rules("opt2d3", {"q:2: POTC - Potential at specific points": "2",
                                                    "q:Select option (1-3) [1]": "2"}), "potc_points")
    asked = [S.Question(q).last for q in r["questions"]]
    assert any(a.startswith("Number of points:") for a in asked), asked
    assert r["error"] and "Point 1 (x y z)" in r["error"], r["error"]


def test_a_parent_functional_mace_cannot_name_is_asked_again(tmp_path):
    """opt2d12 on a parent whose functional MACE cannot identify (B2PLYP): with any setting
    answered, the CLI asks for another functional; Enter takes its default, HSE06."""
    d = tmp_path / "src"
    shutil.copytree(H.EXAMPLES / "outputs", d)
    deck = d / "Si_sp.d12"
    deck.write_text("\n".join("B2PLYP" if ln.strip() == "PBE0" else ln for ln in deck.read_text().splitlines()) + "\n")
    st = S.stage("opt2d12", "SP", tmp_path / "w", d / "Si_sp.out", "Si_sp.out", None, None)
    r = S.ask(st, tmp_path / "w", S.answer_rules("opt2d12", {"spin": False}), "b2plyp")
    assert r["error"] is None, r["error"]
    asked = [q for q in r["questions"] if "Enter another functional" in q["question"]]
    assert asked and asked[0]["known"] is not None, [S.Question(q).last for q in r["questions"]]
    assert "HSE06" in r["deck"]


def test_a_cif_the_basis_set_lacks_an_element_for_is_refused_by_the_cli(tmp_path):
    """POB-TZVP-REV2 has no La: convert refuses the deck without asking (CRYSTAL
    rejects a deck with no basis for an element) and Setup shows the CLI's refusal."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    d = tmp_path / "src"
    d.mkdir()
    cif = d / "lao.cif"
    cif.write_text(_CIF_HEAD.format(name="lao", a=5.1, b=5.1, c=5.1, al=90.0, be=90.0, ga=90.0)
                   + "La1 La 0.000000 0.000000 0.000000 1.0\nO1 O 0.500000 0.500000 0.500000 1.0\n")
    st = S.stage("cif2d12", "SP", tmp_path / "w", cif, cif.name, None, None)
    r = S.ask(st, tmp_path / "w", list(S.DEFAULT_RULES["cif2d12"]), "lao")
    assert r["error"] is None, r["error"]
    assert not [q for q in r["questions"] if "Continue anyway" in q["question"]], r["log"][-2000:]
    assert "has no basis for La (Z=57)" in r["log"], r["log"][-2000:]
    assert r["deck"] is None


# ------------------------------------------------------------ PPAN: a Setup row (D58-ppan, REV-W13 finding 9)
def _p6d():
    tests = str(H.REPO_ROOT / "tests")
    if tests not in sys.path:
        sys.path.insert(0, tests)
    import listed_p6d
    return listed_p6d


def _cli_deck(P, d, answers):
    """opt2d12 --calc-type SP on diamond's suite OPT run, its questions answered by substring from
    ``answers`` and Enter for the rest (the CLI piped): the new deck's lines."""
    name = P.suite_parent("diamond", d)
    run = P.answered(d, ["opt2d12", "--out-file", f"{name}.out", "--d12-file", f"{name}.d12", "--calc-type", "SP"],
                     answers)
    decks = [p for p in d.glob("*.d12") if p.name != f"{name}.d12"]
    assert run.returncode == 0 and len(decks) == 1, (run.stdout + run.stderr)[-3000:]
    return decks[0].read_text().splitlines()


def test_setup_ppan_no_writes_the_clis_piped_no_deck(tmp_path):
    """Setup's PPAN row answered No: the deck the CLI writes when "Enable PPAN" is answered n."""
    P = _p6d()
    setup_no = P.setup_ppan_deck(tmp_path / "s", False)
    cli_no = _cli_deck(P, tmp_path / "c", {"exact settings": "n", "Enable PPAN": "n"})
    assert setup_no is not None and "PPAN" not in setup_no
    assert setup_no == cli_no


def test_setup_ppan_default_is_the_clis_enter(tmp_path):
    """The row left at its default writes the CLI's Enter deck (PPAN on); answering Yes is the same deck,
    and No removes only the PPAN line."""
    P = _p6d()
    setup_default = P.setup_ppan_deck(tmp_path / "s", None)
    cli_enter = _cli_deck(P, tmp_path / "c", {"exact settings": "n"})
    assert setup_default is not None and "PPAN" in setup_default
    assert setup_default == cli_enter
    assert P.setup_ppan_deck(tmp_path / "y", True) == setup_default
    assert P.setup_ppan_deck(tmp_path / "n", False) == [ln for ln in setup_default if ln != "PPAN"]


def test_setup_ppan_is_a_row_in_both_d12_modes(staged):
    """The PPAN question is a form row in cif2d12 and opt2d12 modes (no longer on Setup's Enter-only
    list); with no answer its value is the CLI's default: the parent deck's, and Si_sp.d12 has no PPAN, so No
    (a parent with PPAN, or none, gives Yes)."""
    assert not any(re.search(k, "Enable PPAN (Mulliken population analysis)? [Y/n] ") for k in S._D12_COMMON)
    f = S.FIELD["ppan"]
    assert f.kind == "yesno" and set(f.modes) == {"cif2d12", "opt2d12"} and f.keys == ("scf_settings.ppan",)
    rules = S.answer_rules("cif2d12", {"ppan": False})
    assert {"match": f.match, "answer": "n"} in rules
    assert S.GATES["cif2d12"]["N"] in rules and S.GATES["cif2d12"]["ADV"] in rules
    st, work = staged("opt2d12", "SP")
    r = S.ask(st, work, S.survey_rules("opt2d12"), "ppan_survey")
    q = next(S.Question(x) for x in r["questions"] if f.re.search(x["question"]))
    assert S._value_label(f, q, None) == (False, "No")


# ------------------------------------------------------------ the phonon band path's template
@pytest.mark.parametrize("mode", ["cif2d12", "opt2d12"])
def test_the_phonon_template_rows(staged, mode):
    """Silicon (face-centered): the two rows left alone are the automatic path; another lattice's template keeps
    its path and is a warning in Setup's Problems, once."""
    pytest.importorskip("ase")
    st, work = staged(mode, "FREQ")
    base = {"freq_template": "Phonon band structure", "phonon_band_path": "Template selection"}
    if mode == "cif2d12":
        base["calc_type"] = "FREQ"

    def run(**more):
        answers = {**base, **more}
        r = S.ask(st, work, S.answer_rules(mode, answers), "ptpl_" + mode + str(len(more)) + str("Simple" in str(more)))
        assert r["error"] is None and r["deck"], r["error"] or r["log"][-2000:]
        lines = r["deck"].splitlines()
        said = [p["message"] for p in S.problems_from(r["log"]) if "phonon band path is the template" in p["message"]]
        return lines[lines.index("BANDS"):lines.index("ENDFREQ")], said, r

    fcc = ["BANDS", "16 100", "4", "8 0 8 0 0 0", "0 0 0 8 8 8", "8 8 8 8 4 12", "8 4 12 0 0 0"]
    records, said, r = run()
    assert (records, said) == (fcc, [])
    rows = {x["id"]: x for x in S.build_form(mode, "FREQ", r["questions"], r["questions"],
                                             S.loads_ordered(r["json_text"]), S.loads_ordered(r["json_text"]),
                                             base, {}, S.schema())}
    row = rows["phonon_crystal_system"]
    assert [o["num"] for o in row["options"]] == list("0123456")
    assert row["options"][0]["head"].startswith("Automatic path") and row["options"][6]["head"] == "Triclinic"
    records, said, r = run(phonon_crystal_system="Cubic")
    assert (records, said) == (fcc, [])
    records, said, r = run(phonon_crystal_system="Cubic", phonon_path_template="Face-centered cubic (fcc)")
    assert (records, said) == (fcc, [])
    records, said, r = run(phonon_crystal_system="Cubic", phonon_path_template="Simple cubic (sc)")
    assert records[3:] == ["8 8 0 0 0 0", "0 0 0 8 8 8", "8 8 8 0 8 0", "0 8 0 0 0 0"]
    assert len(said) == 1 and "this structure's lattice is face-centered cubic (fcc) (space group " in said[0]


def test_the_path_template_row_is_not_the_frequency_template_menu(tmp_path):
    """After a frequency run the menu reads "Select template (0-8) [0]" too: that is the Template row's question. The
    Path template row belongs to the band path's question only, with every number of templates it can offer."""
    from mace.codes.crystal.d12.d12_calc_freq import BAND_TEMPLATES
    counts = {len(rows) for _system, rows in BAND_TEMPLATES if len(rows) > 1}       # one template: not asked
    asks = S.FIELD["phonon_path_template"].re.search
    assert counts and all(asks(f"Select template (0-{n}) [0]: ") for n in counts)
    assert not any(asks(f"Select template ({a}-{n}) [{a}]: ") for a in (0, 1) for n in range(1, 10)
                   if (a, n) not in {(0, c) for c in counts})
    src = H.REPO_ROOT / "tests" / "data" / "crystal17" / "2-dense-3d" / "diamond" / "FREQ"
    (tmp_path / "src").mkdir()
    out = tmp_path / "src" / "diamond_freq.out"
    out.write_bytes(lzma.decompress((src / "diamond_freq.out.xz").read_bytes()))
    shutil.copy2(src / "diamond_freq.d12", out.parent)
    st = S.stage("opt2d12", "FREQ", tmp_path / "work", out, out.name, None, None)
    survey = S.ask(st, tmp_path / "work", S.survey_rules("opt2d12"), "kept_survey")["questions"]
    assert any("Select template (0-8) [0]" in q["question"] for q in survey)
    for answers in ({}, {"phonon_path_template": "Face-centered cubic (fcc)"}):
        r = S.ask(st, tmp_path / "work", S.answer_rules("opt2d12", answers), "kept" + str(len(answers)))
        assert r["error"] is None, r["error"]
        obj = S.loads_ordered(r["json_text"])
        rows = {x["id"] for x in S.build_form("opt2d12", "FREQ", survey, r["questions"], obj, obj, answers, {},
                                              S.schema())}
        assert "freq_template" in rows and "phonon_path_template" not in rows


# ------------------------------------------------------------ UX-CRY: the Method type row and the Functional groups
# texts copied from briefs/UX/UX-CRY.md §1 (GUI); the groups' members are d12_constants.py:784-928's lists
DFT_GROUPS = ["LDA/LSD Functionals", "GGA Functionals", "meta-GGA Functionals",
              "Hybrid Functionals (including range-separated)", "Composite (3c)"]


def _form(staged, answers):
    pytest.importorskip("ase")
    st, work = staged("cif2d12", "OPT")
    tag = "uxcry_" + "_".join(sorted(answers)) + str(abs(hash(json.dumps(answers, sort_keys=True))) % 10**6)
    d = S.ask(st, work, list(S.DEFAULT_RULES["cif2d12"]), tag + "_d")
    sv = S.ask(st, work, S.survey_rules("cif2d12"), tag + "_s")
    r = S.ask(st, work, S.answer_rules("cif2d12", answers), tag)
    assert r["error"] is None, r["error"]
    rows = S.build_form("cif2d12", "OPT", sv["questions"], r["questions"], S.loads_ordered(r["json_text"]),
                        S.loads_ordered(d["json_text"]), answers, {}, S.schema())
    return {x["id"]: x for x in rows}, r


def _groups(row):
    out = []
    for o in row["options"]:
        if not out or out[-1][0] != o["group"]:
            out.append((o["group"], []))
        out[-1][1].append((o["num"], o["head"]))
    return out


def test_the_d3_form_row_grays_what_crystal23_refuses(staged):
    from mace.codes.crystal.d12 import d12_constants as C
    rows, _ = _form(staged, {})
    m = rows["dispersion_form"]
    assert [(o["num"], o["head"], bool(o.get("disabled"))) for o in m["options"]] == [
        ("1", "D3(BJ)", False), ("2", "D3(BJ) + three-body", False), ("3", "D3(zero)", False),
        ("4", "D3(zero) + three-body", False), ("5", "D2", True)]
    assert m["options"][4]["text"] == C.DISPERSION_FORM_REFUSED[("D2", "HSE06")]     # its tooltip


def test_the_method_type_row_and_the_dft_groups(staged):
    rows, _ = _form(staged, {})
    m = rows["method"]
    assert m["label"] == "Method type" and m["value"] == "Density Functional Theory (DFT)"
    assert [(o["num"], o["head"], bool(o.get("disabled"))) for o in m["options"]] == [
        ("1", "Hartree-Fock (HF)", False), ("2", "Density Functional Theory (DFT)", False), ("3", "Post-HF", True)]
    assert m["options"][2]["text"] == "later"                       # its tooltip
    f = rows["functional"]
    groups = _groups(f)
    assert [g for g, _ in groups] == DFT_GROUPS
    assert all([n for n, _ in fns] == [str(i) for i in range(1, len(fns) + 1)] for _, fns in groups)
    assert groups[3][1][6] == ("7", "HSE06") and groups[4][1][0] == ("1", "PBEH3C")
    assert f["hint"] == "the functionals of the method type above"
    dim = rows["dimensionality"]
    assert [(o["head"], o["text"]) for o in dim["options"]] == [
        ("CRYSTAL", "3D (bulk): CRYSTAL"), ("SLAB", "2D (slab): SLAB"), ("POLYMER", "1D (polymer): POLYMER"),
        ("MOLECULE", "0D (molecule): MOLECULE")]
    assert dim["value"] == "CRYSTAL" and dim["default"] == "CRYSTAL"
    # the basis list in the CLI's numbers' order (audit issue 43)
    nums = [int(o["num"]) for o in rows["basis_set"]["options"] if o.get("group", "").startswith("Internal")]
    assert nums == sorted(nums) and nums[0] == 1


def test_an_hf_method_type_reaches_uhf_with_enter(staged):
    # Enter at the Hartree-Fock list is UHF with spin on, the default (round 74, H1: WF-METHOD-hf-uhf-default)
    rows, r = _form(staged, {"method": "HF"})
    assert rows["method"]["value"] == "Hartree-Fock (HF)" and rows["functional"]["value"] == "UHF"
    assert _groups(rows["functional"]) == [("Hartree-Fock Methods", [("1", "RHF"), ("2", "UHF")]),
                                           ("Composite (3c)", [("1", "HF3C"), ("2", "HFSOL3C")])]
    cat = [q for q in r["questions"] if "Select Hartree-Fock category" in q["question"]]
    assert cat and cat[0].get("known") is not None and cat[0]["answer"] == ""
    _, by_name = _form(staged, {"functional": "UHF"})
    assert r["deck"] is not None and r["deck"] == by_name["deck"]


def test_an_hf3c_answer_takes_the_composite_group(staged):
    rows, r = _form(staged, {"functional": "HF3C"})
    assert rows["functional"]["value"] == "HF3C" and rows["method"]["value"] == "Hartree-Fock (HF)"
    cat = next(q for q in r["questions"] if "Select Hartree-Fock category" in q["question"])
    assert cat["answer"] == "2"
