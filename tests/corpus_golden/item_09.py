"""Golden item 9: the prompt catalog of Calculation Setup (every question
Setup, the batch prepare and the workflow builder ask the CLI through
mace/gui/answer_driver.py, with the answers, the saved settings and the
decks), and the known-question check.

Case kinds:

    route      setup.stage + setup.ask on the inputs of tests/gui/
               test_setup_prompts.py's _flows() (the defaults, the survey of
               every question, answers that open more), minus the opt2d3
               survey entries (GATES["opt2d3"] is empty: its survey asks
               exactly its defaults' rules)
    other      the same on _other_flows()' inputs (three synthetic CIFs,
               graphene_slab_sp.out, two corpus outputs)
    special    deck as parent, charge switches, --static-kpath, the GUI
               defaults' environment, an n-th ask ("q:...#n") and the five
               dedicated scenarios of test_setup_prompts.py
    batch      batch.plan on a small folder: every cache entry it made
    builder    workflow_build.step_form for every step of each workflow
               template (CIF and deck start) and five custom sequences
               (ELASTIC/EOS/QHA/CPHF, TAU): per step, the result's
               allowlisted keys and the cache entries the step made
    exclusive  static: every prompt tests/gui/cli_prompts.py finds, with the
               Setup regexes (as text) and field ids that match it and its
               prompt_coverage.UNANSWERED entry

Canonical forms: a question is {last, prompt, answer, rule, known} with the
rule's and the known entry's regex text (never an index); the question texts
go once per case into questions.txt (paths tokenized here; a question the
driver may cut at 1500 characters: every question over QTEXT_KEEP characters
keeps its last QTEXT_KEEP from a line start, so the cut does not move with
the work folder's path length).
A cache entry never records the source key (path, mtime), the CLI hash, a
deck's sha, a log or an elapsed time; calls.json holds the call order and
reuse counts only.
"""
import copy
import json
import os
import re
import shutil
import sys
import types
from pathlib import Path

from corpus_golden.run import Case, case_id_from_path

ITEM = 9
TITLE = "Setup prompt catalog: routes, other inputs, batch prepare, workflow builder, known questions"
MASKS = ()
ENV = {"MACE_FOLDER_SETTINGS": "none", "MACE_HOSTNAME": "workstation.example.org", "PYTHONWARNINGS": "ignore"}
TIMEOUT = 900
CORPUS = True

QTEXT_KEEP = 1000           # of a question in questions.txt, after path tokens (see the docstring)
DRIVER_CUT = 1500           # answer_driver.py: question[-1500:]

# ---------------------------------------------------------------- literal copies (no product import)
# mace/gui/setup.py:55-58
MODES = ("cif2d12", "opt2d12", "opt2d3")
CALC_TYPES = {"cif2d12": ("OPT", "SP", "FREQ"), "opt2d12": ("SP", "OPT", "FREQ"),
              "opt2d3": ("BAND", "DOSS", "TRANSPORT", "CHARGE", "POTENTIAL", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC",
                         "SPOLBP")}
DEFAULT_CALC = {"cif2d12": "OPT", "opt2d12": "SP", "opt2d3": "BAND"}
# mace/workflow/common/constants.py WORKFLOW_TEMPLATES and MODULE_STEP_TYPES
WORKFLOW_TEMPLATES = {
    "basic_opt": ["OPT"],
    "opt_sp": ["OPT", "SP"],
    "opt_sp_freq": ["OPT", "SP", "FREQ"],
    "full_electronic": ["OPT", "SP", "BAND", "DOSS"],
    "double_opt": ["OPT", "OPT2", "SP"],
    "complete": ["OPT", "SP", "BAND", "DOSS", "FREQ"],
    "transport_analysis": ["OPT", "SP", "TRANSPORT"],
    "charge_analysis": ["OPT", "SP", "CHARGE+POTENTIAL"],
    "combined_analysis": ["OPT", "SP", "BAND", "DOSS", "TRANSPORT"],
}
MODULE_STEP_TYPES = ("ELASTIC", "EOS", "QHA", "CPHF")
# sequences no template holds: module_form (MODULE_STEP_TYPES) and tau_form
CUSTOM_SEQUENCES = (["OPT", "ELASTIC"], ["OPT", "EOS"], ["OPT", "QHA"], ["OPT", "CPHF"],
                    ["OPT", "SP", "TAU", "TRANSPORT"])
S = types.SimpleNamespace(MODES=MODES, CALC_TYPES=CALC_TYPES)    # what _flows/_other_flows read

# tests/gui/test_setup_prompts.py:149-217 (verbatim; test_item_09 compares it with the test's)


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
        # the band path's crystal system and template ("Select template (1-3)" is not the FREQ template menu)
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


# tests/gui/test_setup_prompts.py:274-296 (verbatim)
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


# tests/gui/test_setup_prompts.py:298-315 (verbatim)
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


# tests/gui/test_setup_prompts.py:420-421 (the La CIF of the refusal scenario)
LAO_CIF = (_CIF_HEAD.format(name="lao", a=5.1, b=5.1, c=5.1, al=90.0, be=90.0, ga=90.0)
           + "La1 La 0.000000 0.000000 0.000000 1.0\nO1 O 0.500000 0.500000 0.500000 1.0\n")

# the special routes (each one setup.ask in one CLI child); "variants" are the id variants
SPECIAL = {
    "deck-parent": ("defaults", "survey"),
    "charge-cif2d12": ("ask",), "charge-opt2d12": ("ask",), "static-kpath": ("ask",),
    "gui-defaults-cif2d12": ("ask",), "gui-defaults-opt2d12": ("ask",), "nth-ask": ("ask",),
    "b2plyp-parent": ("ask",), "custom-labels": ("ask",), "potc-points": ("ask",),
    "transport-fermi": ("ask",), "la-refusal": ("ask",),
}
SPECIAL_ASE = ("charge-cif2d12", "gui-defaults-cif2d12", "la-refusal")
GUI_DEFAULTS = {"functional": "PBE0", "basis_set": "POB-DZVP-REV2"}
# the potential block's type row of CHARGE+POTENTIAL in the workflow builder (test_workflow_builder_e2e.py): "#2" of
# "Select type (1-2) [1]:" until POTENTIAL gained POTM (type 3), now a question of its own text, asked once
NTH_KEY = "q:Select type (1-3) [1]:"

BATCHES = {
    "cif": {"mode": "cif2d12", "calc": "OPT", "files": ["MgO.cif", "slab.cif"], "template": {"functional": "PBE0"},
            "overrides": {"slab.cif": {"spin": False}}},
    "out": {"mode": "opt2d12", "calc": "SP", "files": ["Si_sp.out", "graphene_slab_sp.out"],
            "template": {"fmixing": "40"}, "overrides": {}},
}
BUILDER_START = {"cif": "MgO.cif", "d12": "Si_sp.d12"}
LONE_DECK = "builder__basic_opt__d12"           # the one chain that runs no CLI (a deck start's OPT alone)

STRUCTURES = Path("examples") / "gui" / "structures"
OUTPUTS = Path("examples") / "gui" / "outputs"
F9_PLACEHOLDER = "wavefunction placeholder\n"


def _answers_variant(answers):
    return "a-" + "-".join(f"{k}={v}" for k, v in answers.items())


def _pairs(d):
    return [[k, v] for k, v in (d or {}).items()]     # case.json sorts keys: answers keep their order as pairs


def _needs(mode, calc):
    """cif2d12 reads the CIF with ASE; opt2d3's COOP takes the bonded pairs of the output's structure, read with
    ASE, as its default interactions (d3_coop.bonded_pairs)."""
    return ("ase",) if mode == "cif2d12" or (mode == "opt2d3" and calc == "COOP") else ()


def cases(ctx):
    out = []
    for mode, calc, kind, answers in _flows():
        if mode == "opt2d3" and kind == "survey":
            continue                # survey_rules("opt2d3") == DEFAULT_RULES["opt2d3"] (test_item_09)
        variant = kind if kind != "answers" else _answers_variant(answers)
        out.append(Case(case_id_from_path(f"{mode}-{calc}", variant), "repo",
                        {"kind": "route", "mode": mode, "calc": calc, "rules": kind, "answers": _pairs(answers)},
                        _needs(mode, calc)))
    for mode, calc, kind, src in _other_flows():
        if mode == "opt2d3" and kind == "survey":
            continue
        corpus = src.startswith("corpus:")
        if corpus and (ctx.corpus is None or not (Path(ctx.corpus) / src[len("corpus:"):]).is_file()):
            continue
        out.append(Case(case_id_from_path(f"other/{Path(src).name}/{mode}-{calc}", kind),
                        "corpus" if corpus else "repo",
                        {"kind": "other", "mode": mode, "calc": calc, "rules": kind, "src": src},
                        _needs(mode, calc)))
    for name, variants in SPECIAL.items():
        for v in variants:
            out.append(Case(case_id_from_path(f"special/{name}", v), "repo", {"kind": "special", "name": name,
                                                                               "variant": v},
                            ("ase",) if name in SPECIAL_ASE else ()))
    for key, spec in BATCHES.items():
        out.append(Case(case_id_from_path("batch", key), "repo", {"kind": "batch", "batch": key},
                        ("ase",) if spec["mode"] == "cif2d12" else ()))
    # "@" is not in the job-path alphabet (mace.submission.local_run.PATH_OK): scan_inputs refuses a
    # structure whose path has one, and the case's folder is named by its id, so builder ids use "__"
    for t, seq in WORKFLOW_TEMPLATES.items():
        for k in BUILDER_START:
            out.append(Case(case_id_from_path(f"builder/{t}/{k}"), "repo",
                            {"kind": "builder", "template": t, "sequence": list(seq), "start": k},
                            ("ase",) if k == "cif" else ()))
    for seq in CUSTOM_SEQUENCES:
        out.append(Case(case_id_from_path(f"builder-custom/{'-'.join(seq)}/d12"), "repo",
                        {"kind": "builder", "template": None, "sequence": list(seq), "start": "d12"}))
    for mode in MODES:
        out.append(Case(case_id_from_path(f"known/{mode}", "exclusive"), "repo", {"kind": "exclusive", "mode": mode}))
    ids = [c.id for c in out]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError(f"duplicate case ids: {dup}")
    return out


# ---------------------------------------------------------------- the child
def produce(case, ctx):
    kind = case.params["kind"]
    if kind == "exclusive":
        return _exclusive(case, ctx)
    if kind == "batch":
        return _batch(case, ctx)
    if kind == "builder":
        return _builder(case, ctx)
    return _route(case, ctx)


def _G():
    from mace.gui import setup as G
    return G


class _Text:
    """Path tokens as the harness writes them (normalize.path_table), applied here so a question
    the driver cut can be cut again at a line start independent of the work folder's path."""

    def __init__(self, ctx):
        from corpus_golden import normalize as N
        self._n = N
        self._table = N.path_table(corpus=ctx.corpus, workdir=ctx.workdir, repo=ctx.repo,
                                   python=os.path.abspath(sys.executable), home=ctx.home,
                                   mplconfig=os.environ.get("MPLCONFIGDIR"), prefixes=(sys.prefix, sys.base_prefix))

    def question(self, q):
        t = self._n.normalize_text(q.get("question") or "", self._table)
        if len(t) > QTEXT_KEEP:
            # every long question alike: one near DRIVER_CUT may be cut in one folder and not another
            t = t[-QTEXT_KEEP:]
            nl = t.find("\n")
            t = "[cut]\n" + (t[nl + 1:] if nl >= 0 else t)
        return t


def _questions(qs, rules, mode, texts, sink):
    G = _G()
    known = G.known_questions(mode)
    out = []
    for q in qs:
        out.append({"last": G.Question(q).last, "prompt": q.get("prompt"), "answer": q.get("answer"),
                    "rule": rules[q["rule"]]["match"] if q.get("rule") is not None else None,
                    "known": known[q["known"]] if q.get("known") is not None else None})
        sink.append(texts.question(q))
    return out


def _decks(folder):
    if not folder.is_dir():
        return []
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".d12", ".d3")),
                  key=lambda p: p.name)


def _src_dir(ctx, n=0):
    d = ctx.workdir / f"src_{n}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _stage_outputs(ctx, with_f9):
    """The whole examples/gui/outputs folder (the test's `staged` fixture), Si_sp.out the input."""
    d = ctx.workdir / "src_0"
    shutil.copytree(ctx.repo / OUTPUTS, d)
    if with_f9:
        (d / "Si_sp.f9").write_text(F9_PLACEHOLDER)
    return d / "Si_sp.out"


def _stage_mgo(ctx):
    d = _src_dir(ctx)
    shutil.copy2(ctx.repo / STRUCTURES / "MgO.cif", d / "MgO.cif")
    return d / "MgO.cif"


def _stage_other(ctx, mode, src):
    """test_setup_prompts._stage_other: the input, its .d12, a placeholder .f9 for opt2d3."""
    d = _src_dir(ctx)
    if src in CIFS:
        p = d / src
        p.write_text(_cif_text(src))
        return p
    real = Path(ctx.corpus) / src[len("corpus:"):] if src.startswith("corpus:") else ctx.repo / "examples" / "gui" / src
    p = d / real.name
    shutil.copy2(real, p)
    d12 = real.with_suffix(".d12")
    if d12.exists():
        shutil.copy2(d12, d / d12.name)
    if mode == "opt2d3":
        (d / (p.stem + ".f9")).write_text(F9_PLACEHOLDER)
    return p


def _route_spec(case, ctx):
    """(mode, calc, input path, rules, extra args, env) of a route, other or special case."""
    G = _G()
    p = case.params
    kind = p["kind"]
    if kind in ("route", "other"):
        mode, calc = p["mode"], p["calc"]
        if kind == "route":
            src = _stage_mgo(ctx) if mode == "cif2d12" else _stage_outputs(ctx, mode == "opt2d3")
        else:
            src = _stage_other(ctx, mode, p["src"])
        answers = dict(p.get("answers") or [])
        rules = {"defaults": lambda: list(G.DEFAULT_RULES[mode]), "survey": lambda: G.survey_rules(mode),
                 "answers": lambda: G.answer_rules(mode, answers)}[p["rules"]]()
        return mode, calc, src, rules, [], {}
    name, variant = p["name"], p["variant"]
    if name == "deck-parent":
        d = _src_dir(ctx)
        shutil.copy2(ctx.repo / OUTPUTS / "Si_sp.d12", d / "Si_sp.d12")
        rules = list(G.DEFAULT_RULES["opt2d12"]) if variant == "defaults" else G.survey_rules("opt2d12")
        return "opt2d12", "SP", d / "Si_sp.d12", rules, [], {}
    if name == "charge-cif2d12":
        extra = G.flag_args(G.Request({"flags": {"net_charge": 0, "chemod": "yes"}}).flags, "cif2d12")
        return "cif2d12", "OPT", _stage_mgo(ctx), list(G.DEFAULT_RULES["cif2d12"]), extra, {}
    if name == "charge-opt2d12":
        extra = G.flag_args(G.Request({"flags": {"net_charge": 0, "chemod": "no"}}).flags, "opt2d12")
        return "opt2d12", "SP", _stage_outputs(ctx, False), list(G.DEFAULT_RULES["opt2d12"]), extra, {}
    if name == "static-kpath":
        return "opt2d3", "BAND", _stage_outputs(ctx, True), list(G.DEFAULT_RULES["opt2d3"]), \
            [G.STATIC_KPATH_SWITCH], {}
    if name == "gui-defaults-cif2d12":
        return "cif2d12", "OPT", _stage_mgo(ctx), list(G.DEFAULT_RULES["cif2d12"]), [], G.setup_env(GUI_DEFAULTS)
    if name == "gui-defaults-opt2d12":
        return "opt2d12", "SP", _stage_outputs(ctx, False), list(G.DEFAULT_RULES["opt2d12"]), [], \
            G.setup_env(GUI_DEFAULTS)
    if name == "nth-ask":
        return "opt2d3", "CHARGE+POTENTIAL", _stage_outputs(ctx, True), \
            G.answer_rules("opt2d3", {NTH_KEY: "POTC"}), [], {}
    if name == "b2plyp-parent":
        src = _stage_outputs(ctx, False)
        deck = src.with_suffix(".d12")
        deck.write_text("\n".join("B2PLYP" if ln.strip() == "PBE0" else ln
                                  for ln in deck.read_text().splitlines()) + "\n")
        return "opt2d12", "SP", src, G.answer_rules("opt2d12", {"spin": False}), [], {}
    if name == "custom-labels":
        return "opt2d3", "BAND", _stage_outputs(ctx, True), \
            G.answer_rules("opt2d3", {"band_path": "Custom labels"}), [], {}
    if name == "potc-points":
        return "opt2d3", "POTENTIAL", _stage_outputs(ctx, True), \
            G.answer_rules("opt2d3", {"q:2: POTC - Potential at specific points": "2",
                                      "q:Select option (1-3) [1]": "2"}), [], {}
    if name == "transport-fermi":
        return "opt2d3", "TRANSPORT", _stage_other(ctx, "opt2d3", "outputs/graphene_slab_sp.out"), [], [], {}
    if name == "la-refusal":
        d = _src_dir(ctx)
        (d / "lao.cif").write_text(LAO_CIF)
        return "cif2d12", "SP", d / "lao.cif", list(G.DEFAULT_RULES["cif2d12"]), [], {}
    raise ValueError(f"unknown special case {name!r}")


def _route(case, ctx):
    G = _G()
    mode, calc, src, rules, extra, env = _route_spec(case, ctx)
    texts, qtexts = _Text(ctx), []
    work = ctx.workdir / "w"
    st = G.stage(mode, calc, work, src, src.name, None, None)
    if env:
        st.env = env                # after stage, as run_setup sets it
    r = G.ask(st, work, rules, "r", None, list(extra))
    decks = _decks(work / "ask_r" / "out")
    result = {"mode": mode, "calc": calc, "input": src.name, "extra": list(extra), "env": sorted(st.env.items()),
              "code": r["code"], "error": r["error"], "deck_name": r["deck_name"],
              "decks": [p.name for p in decks]}
    if not decks:
        result["refusal"] = G.refusal(r["log"])
        result["soc_refusal"] = G.soc_refusal(r["log"])
    arts = {"rules.json": rules, "result.json": result,
            "questions.json": _questions(r["questions"], rules, mode, texts, qtexts)}
    arts["questions.txt"] = "\n----\n".join(qtexts) + "\n"
    if r["json_text"] is not None:
        arts["answers.json"] = r["json_text"]
    for n, p in enumerate(decks, 1):
        arts[f"deck_{n:02d}{p.suffix.lower()}"] = p.read_text(errors="replace")
    _guard(arts)
    return arts


# ---------------------------------------------------------------- batch and builder: every cache entry
class _Cache:
    """A dict-backed cache_get/cache_put pair recording each entry in call order (never a source
    key, CLI hash, sha, log or elapsed time); a hit counts as a reuse of its entry."""

    KINDS = ("setup-ask", "setup-preview", "setup-p1", "setup-soc", "wf-cifbase", "wf-module")

    def __init__(self, texts):
        self.store, self.entries, self.reused, self.calls = {}, [], [], []
        self.texts, self.qtexts = texts, []

    def get(self, key):
        k = repr(key)
        if k not in self.store:
            return None
        i, value = self.store[k]
        self.reused[i] += 1
        return value

    def put(self, key, value, size=0):
        if key[0] not in self.KINDS:
            raise ValueError(f"a cache kind item 9 does not know: {key[0]!r}")
        value = copy.deepcopy(value)
        self.store[repr(key)] = (len(self.entries), value)
        entry, call = self._entry(key, value)
        self.entries.append(entry)
        self.reused.append(0)
        self.calls.append(call)

    def _entry(self, key, hit):
        G = _G()
        kind = key[0]
        if kind.startswith("setup-"):
            base = key[1]
            mode, calc, env = base[1], base[2], [list(x) for x in base[4]]
            head = {"kind": kind, "mode": mode, "calc": calc, "env": env}
            if kind == "setup-ask":
                rules = json.loads(key[2])
                res = {"code": hit.get("code"), "json_text": hit.get("json_text"), "deck": hit.get("deck"),
                       "deck_name": hit.get("deck_name"), "error": hit.get("error"),
                       "questions": _questions(hit.get("questions") or [], rules, mode, self.texts, self.qtexts)}
                if hit.get("deck") is None:
                    res["refusal"] = G.refusal(hit.get("log") or "")
                    res["soc_refusal"] = G.soc_refusal(hit.get("log") or "")
                entry = {**head, "rules": rules, "extra": list(key[3]), "result": res}
            elif kind == "setup-preview":
                res = {"code": hit.get("code"), "args": hit.get("args"), "decks": hit.get("decks")}
                if not hit.get("decks"):
                    res["refusal"] = G.refusal(hit.get("log") or "")
                    res["soc_refusal"] = G.soc_refusal(hit.get("log") or "")
                entry = {**head, "charge": list(key[3]), "result": res}
            elif kind == "setup-p1":
                entry = {**head, "note": hit}
            else:
                entry = {**head, "result": hit}
            return entry, [kind, mode, calc]
        if kind == "wf-cifbase":
            return {"kind": kind, "step": key[1], "settings": hit}, [kind, None, key[1]]
        return ({"kind": kind, "calc": key[2], "module": json.loads(key[3]), "deck": hit.get("deck"),
                 "refusal": hit.get("refusal")}, [kind, None, key[2]])

    def calls_json(self):
        return [[*c, n] for c, n in zip(self.calls, self.reused)]


class _Disk:
    """batch.plan's scratch: numbered folders (plan names them with a random token)."""

    def __init__(self, root):
        self.root, self.n, self.dirs = root, 0, {}

    def acquire(self, key):
        self.n += 1
        d = self.root / f"{self.n:02d}"
        d.mkdir(parents=True)
        self.dirs[key] = d
        return d

    def release(self, key, remove=True):
        d = self.dirs.pop(key, None)
        if remove and d is not None and d.exists():
            shutil.rmtree(d)


def _batch(case, ctx):
    from mace.gui import batch as B
    spec = BATCHES[case.params["batch"]]
    root = ctx.workdir / "batch"
    root.mkdir()
    for name in spec["files"]:
        if name in CIFS:
            (root / name).write_text(_cif_text(name))
        elif name.endswith(".cif"):
            shutil.copy2(ctx.repo / STRUCTURES / name, root / name)
        else:
            shutil.copy2(ctx.repo / OUTPUTS / name, root / name)
            shutil.copy2(ctx.repo / OUTPUTS / Path(name).with_suffix(".d12"), root / Path(name).with_suffix(".d12").name)
    files = sorted(root / n for n in spec["files"])
    cache = _Cache(_Text(ctx))
    b = B.Batch("golden", 0, root, files, spec["mode"], spec["calc"])
    res = B.plan(root, b, dict(spec["template"]), copy.deepcopy(spec["overrides"]), _Disk(ctx.workdir / "disk"),
                 (cache.get, cache.put), None)
    arts = {"plan.json": res, "cache.json": cache.entries, "calls.json": cache.calls_json(),
            "questions.txt": "\n----\n".join(cache.qtexts) + "\n"}
    _guard(arts)
    return arts


STEP_KEYS = ("mode", "step", "calc_type", "parent", "deck", "deck_name", "json_text", "refused", "refusal",
             "problems", "form", "editable", "overrides", "base_values",
             # a module (ELASTIC/EOS/QHA/CPHF) or TAU step's own settings
             "module", "describe", "options", "axes", "n_runs", "dimensionality")


def _step_view(res):
    out = {}
    for k in STEP_KEYS:
        if k not in res:
            continue
        v = res[k]
        if k == "problems":
            v = [[p.get("severity"), p.get("field"), p.get("message")] for p in v or []]
        elif k == "form":
            v = [[f.get("id"), f.get("value"), f.get("answered")] for f in v or []]
        out[k] = v
    if res.get("mode") == "deck":
        out.pop("deck", None)       # the input deck itself, the same in every chain
    return out


def _builder(case, ctx):
    from mace.gui import setup as G
    from mace.gui import workflow_build as WB
    p = case.params
    seq, start = list(p["sequence"]), p["start"]
    folder = (ctx.workdir / "in")
    folder.mkdir()
    name = BUILDER_START[start]
    shutil.copy2(ctx.repo / (STRUCTURES if start == "cif" else OUTPUTS) / name, folder / name)
    folder = folder.resolve()
    st = types.SimpleNamespace(root=folder, resolve=lambda t: (folder / str(t)).resolve(),
                               rel=lambda q: Path(q).resolve().relative_to(folder).as_posix())
    cache = _Cache(_Text(ctx))
    draft = {"sequence": list(seq)}
    if p["template"]:
        draft = {"template": p["template"], "sequence": list(seq)}
    arts = {}
    try:
        inp = WB.scan_inputs(st, [name], start)
    except WB.BuildError as e:
        arts["step1.json"] = {"result": {"error": type(e).__name__, "message": str(e)}, "cache": []}
        inp = None
    if inp is not None:
        for i in range(len(seq)):
            mark = len(cache.entries)
            stop = False
            try:
                res = _step_view(WB.step_form(st, inp, draft, seq, i, {}, ctx.workdir / "b", None,
                                              cache.get, cache.put))
            except (WB.BuildError, G.SetupError) as e:
                res, stop = {"error": type(e).__name__, "message": str(e)}, True
            arts[f"step{i + 1}.json"] = {"result": res, "cache": cache.entries[mark:]}
            if stop:
                break
    arts["calls.json"] = cache.calls_json()
    arts["questions.txt"] = "\n----\n".join(cache.qtexts) + "\n"
    if case.id != LONE_DECK and not any(c[0] in ("setup-ask", "setup-preview", "wf-module") for c in cache.calls):
        raise RuntimeError(f"{case.id}: the chain ran no CLI (no setup-ask, setup-preview or wf-module entry)")
    _guard(arts)
    return arts


def _guard(arts):
    for name, v in arts.items():
        text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        if "Add at least one step" in text:
            raise RuntimeError(f"{name}: a draft without its sequence reached the builder")


# ---------------------------------------------------------------- the known-question check (static)
def _exclusive(case, ctx):
    G = _G()
    mode = case.params["mode"]
    gui_tests = str(ctx.repo / "tests" / "gui")
    if gui_tests not in sys.path:
        sys.path.insert(0, gui_tests)
    import cli_prompts as CP
    import prompt_coverage as PC
    known = [(k, re.compile(k, re.I | re.S)) for k in G.known_questions(mode)]
    fields = []
    for f in G.FIELDS:
        if mode in f.modes:
            pats = [r["match"] for r in f.rules(mode, "PBE0" if f.id == "functional" else "x")]
            fields.append((f.id, [re.compile(x, re.I | re.S) for x in pats]))

    def hit(rx, p):
        return bool(rx.search(p.text) or (p.prompt is not None and rx.search(p.prompt)))

    rows = []
    for p in CP.all_prompts(mode):
        name = Path(p.file).name
        entry = next((k for k in PC.UNANSWERED if k[0] == name and k[1] in p.text), None)
        rows.append({"file": p.file, "func": p.func, "text": p.text, "prompt": p.prompt,
                     "known": [k for k, rx in known if hit(rx, p)],
                     "fields": [fid for fid, rxs in fields if any(hit(rx, p) for rx in rxs)],
                     "unanswered": [list(entry), list(PC.UNANSWERED[entry])] if entry else None})
    rows.sort(key=lambda r: (r["file"], r["text"], r["func"]))
    return {"prompts.json": rows, "known.json": G.known_questions(mode)}
