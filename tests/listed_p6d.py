"""Adapters for tests/data/listed_changes/{B2-B5,B4,D58-ppan}.json (P6-D, W13), and the two routes of
tests/test_p6d_listed_decks.py's B4 matrix.

Each adapter builds its files in a fresh temporary directory (from the example suite or the case's own
text) and removes it:
`deck_geometry` reads a deck as `mace ions` does (charge_records' atom count, ion_charges' atoms);
`opt2d12_origin` runs opt2d12 on diamond's suite OPT run with the case's origin records and returns the
child's; `opt2d12_basis` runs opt2d12 with a basis directory that holds only the case's records;
`planner_freq` and `opt2d12_freq` write one phonon FREQ deck, by the planner's Advanced answers through
the workflow engine and by opt2d12's matching template answers, and return its phonon records;
`basis_coverage` asks the basis check opt2d12 refuses a deck on; `scf_ppan` returns write_scf_section's
records with the case's keywords; `ppan_written` says whether a route's deck has PPAN, and `setup_ppan`
whether Calculation Setup's deck has it.
"""
import io
import json
import lzma
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SUITE = REPO / "examples" / "suite"
MACE_CLI = REPO / "mace_cli"
OPT = {
    "diamond": SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt",
    "hBN": SUITE / "3-slab-2d" / "hBN" / "OPT" / "hBN_opt",
    "polyacetylene": SUITE / "4-polymer-1d" / "polyacetylene" / "OPT" / "polyacetylene_opt",
}
#: the B4 matrix's parents: 3D, 2D (a slab) and 1D (a polymer)
DIMS = {"3d": "diamond", "2d": "hBN", "1d": "polyacetylene"}
#: a custom supercell along the periodic directions only (a slab's and a polymer's other factors are 1)
CUSTOM = {"3d": (3, 3, 3), "2d": (3, 3, 1), "1d": (3, 1, 1)}
#: the B4 matrix's planner answers: dispersion with bands, DOS or both (default or custom supercell),
#: and "3. High-symmetry points only"
KINDS = ("bands", "bands+custom", "dos", "dos+custom", "both", "both+custom", "high_symmetry")


def _crystal_d12():
    path = str(REPO / "Crystal_d12")
    if path not in sys.path:
        sys.path.insert(0, path)


def suite_parent(material, where: Path) -> str:
    """The suite OPT run of ``material`` (its .d12 and the decompressed .out) in ``where``; its stem."""
    src = OPT[material]
    where.mkdir(parents=True, exist_ok=True)
    (where / f"{src.name}.d12").write_bytes(src.with_suffix(".d12").read_bytes())
    (where / f"{src.name}.out").write_bytes(lzma.decompress(src.with_suffix(".out.xz").read_bytes()))
    return src.name


def _env():
    env = dict(os.environ)
    for k in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH"):
        env.pop(k, None)
    return env


def _opt2d12(cwd: Path, args):
    return subprocess.run([sys.executable, str(MACE_CLI), "opt2d12", *args], cwd=cwd,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300, env=_env())


def answered(cwd: Path, args, answers):
    """Run ``mace_cli <args>`` in ``cwd`` with its prompts answered by substring from ``answers`` (a
    list: one reply each time the prompt is asked, then Enter; Enter for any other prompt). Returns the
    CompletedProcess."""
    runner = cwd / "_answer.py"
    runner.write_text(textwrap.dedent(f"""
        import builtins, json, runpy, sys
        answers = json.loads({json.dumps(json.dumps(answers))})
        def fake_input(prompt=""):
            print(prompt)
            for sub, reply in answers.items():
                if sub in prompt:
                    if isinstance(reply, list):
                        return reply.pop(0) if reply else ""
                    return reply
            return ""
        builtins.input = fake_input
        # `python mace_cli` puts the checkout first on sys.path; runpy does not.
        sys.path.insert(0, {str(MACE_CLI.parent)!r})
        sys.argv = [{str(MACE_CLI)!r}] + {list(args)!r}
        runpy.run_path({str(MACE_CLI)!r}, run_name="__main__")
    """), encoding="utf-8")
    return subprocess.run([sys.executable, str(runner)], cwd=cwd, input="", capture_output=True,
                          text=True, timeout=300, env=_env())


# ------------------------------------------------------------------ B2-B5: B2/B3
def deck_geometry(text):
    """text: a whole .d12. What `mace ions` reads from it: charge_records' atom count and ion_charges'
    atoms (element and Cartesian position, 6 decimals)."""
    _crystal_d12()
    from mace.codes.crystal.d12 import charge_records as cr
    from mace.codes.crystal.d12 import ion_charges as ic
    geom = ic.read_deck_geometry(text)
    return {"atoms": cr._geometry_atom_count(text.splitlines()),
            "symbols": list(geom.symbols),
            "xyz": [[round(float(v), 6) for v in p] for p in geom.xyz]}


def opt2d12_origin(text):
    """text: the records that replace diamond's ``0 0 0`` / ``227`` (the IFLAG IFHR IFSO line, the space
    group and, for IFSO > 1, the origin shift). Runs `opt2d12 --calc-type SP --non-interactive` on the
    suite's diamond OPT run with that deck and returns the child's records from CRYSTAL up to the cell."""
    with tempfile.TemporaryDirectory(prefix="p6d-origin-") as tmp:
        root = Path(tmp)
        name = suite_parent("diamond", root)
        deck = root / f"{name}.d12"
        deck.write_text(deck.read_text().replace("CRYSTAL\n0 0 0\n227\n", f"CRYSTAL\n{text.strip()}\n", 1))
        run = _opt2d12(root, ["--out-file", f"{name}.out", "--d12-file", f"{name}.d12",
                              "--calc-type", "SP", "--non-interactive", "--output-dir", "o"])
        decks = sorted((root / "o").glob("*.d12")) if (root / "o").is_dir() else []
        if run.returncode != 0 or len(decks) != 1:
            return {"exit": run.returncode, "decks": len(decks)}
        lines = decks[0].read_text().splitlines()
        i = lines.index("CRYSTAL")
        flags = lines[i + 1].split()
        shifted = len(flags) == 3 and int(flags[2]) > 1
        return {"exit": 0, "records": lines[i:i + (4 if shifted else 3)]}


# ------------------------------------------------------------------ B2-B5: B5
def opt2d12_basis(text, material="diamond"):
    """text: the atomic numbers (one line, space separated) whose records a user's own EXTERNAL basis
    directory holds, copied from the bundled full.basis.triplezeta. Runs opt2d12 for an SP deck of the
    suite's ``material`` OPT run with a config naming that directory; returns the exit status, the decks
    written and the "has no basis for" reason. (diamond: the 3c methods of hBN and polyacetylene always
    write their own BASISSET, so their decks read no directory.)"""
    _crystal_d12()
    from mace.codes.crystal.d12 import basis_library
    with tempfile.TemporaryDirectory(prefix="p6d-basis-") as tmp:
        root = Path(tmp)
        name = suite_parent(material, root)
        mine = root / "mybasis"
        mine.mkdir()
        for z in text.split():
            (mine / z).write_text(basis_library.read_record("full.basis.triplezeta", int(z)))
        config = root / "sp.json"
        config.write_text(json.dumps({"calculation_type": "SP", "basis_set_type": "EXTERNAL",
                                      "basis_set": str(mine), "basis_set_path": str(mine)}))
        run = _opt2d12(root, ["--out-file", f"{name}.out", "--d12-file", f"{name}.d12",
                              "--config-file", str(config), "--output-dir", "o"])
        decks = sorted((root / "o").glob("*.d12")) if (root / "o").is_dir() else []
        log = (run.stdout + run.stderr).replace(str(mine), "<dir>")
        reason = next((ln.strip() for ln in log.splitlines() if "has no basis for" in ln), None)
        if reason and "Not writing " in reason:
            reason = reason.split(": ", 1)[1] if ": " in reason else reason
        return {"exit": run.returncode, "decks": len(decks), "reason": reason}


# ------------------------------------------------------------------ B4
def planner_answers(kind, dim):
    """The planner's Advanced FREQ -> phonon answers for one matrix entry (Enter for the rest)."""
    answers = {"customization level": "2", "Select mode [1]": "2"}
    if kind == "high_symmetry":
        answers["Select phonon type"] = "3"
        return answers
    output, _, supercell = kind.partition("+")
    answers["Select output type"] = {"bands": "1", "dos": "2", "both": "3"}[output]
    if supercell == "custom":
        nx, ny, nz = CUSTOM[dim]
        answers.update({"Select supercell [1]": "2", "Expansion in x": str(nx),
                        "Expansion in y": str(ny), "Expansion in z": str(nz)})
    return answers


def opt2d12_answers(kind, dim):
    """opt2d12's FREQ template answers that match the planner's (Enter for the rest)."""
    answers = {"exact settings": "n", "calculation type": "3"}
    if kind == "high_symmetry":
        # 8: Custom settings, phonon dispersion, the planner's no-INTERPHESS default (CRYSTAL23 has
        # not run INTERPHESS for a slab or a polymer), band structure "2: High-symmetry points only",
        # no phonon DOS (the planner's answer computes none). "Select type (1-2)" is asked twice:
        # FREQCALC (not ANHARM) first, then the band structure type.
        answers.update({"Select template": "8", "Select mode (1-2)": "2",
                        "Fourier interpolation (INTERPHESS)": "n", "Select type (1-2)": ["1", "2"],
                        "Calculate phonon density of states": "n"})
        return answers
    output, _, supercell = kind.partition("+")
    if output == "both":
        # 8: Custom settings in phonon dispersion mode with no INTERPHESS (the planner's default)
        answers.update({"Select template": "8", "Select mode (1-2)": "2",
                        "Fourier interpolation (INTERPHESS)": "n"})
        if supercell == "custom":
            nx, ny, nz = CUSTOM[dim]
            answers.update({"Select supercell method": "2", "Expansion in x": str(nx),
                            "Expansion in y": str(ny), "Expansion in z": str(nz)})
        return answers
    answers["Select template"] = {"bands": "6", "dos": "7"}[output]
    if supercell == "custom":
        nx, ny, nz = CUSTOM[dim]
        answers.update({"Customize supercell size": "y", "N₁ [2]": str(nx),
                        "N₂ [2]": str(ny), "N₃ [2]": str(nz)})
    return answers


def opt2d12_deck(cwd: Path, name, answers):
    """opt2d12 on ``cwd/<name>.out`` with ``answers``; (the new deck's lines or None, the log)."""
    run = answered(cwd, ["opt2d12", "--out-file", f"{name}.out", "--d12-file", f"{name}.d12"], answers)
    decks = [p for p in cwd.glob("*.d12") if p.name != f"{name}.d12"]
    log = run.stdout + run.stderr
    if run.returncode != 0 or len(decks) != 1:
        return None, log
    return decks[0].read_text().splitlines(), log


def planner_step(answers):
    """The planner's FREQ step (configure_frequency_step) for ``answers``, prompts answered by substring."""
    import builtins
    from mace.workflow.planner import WorkflowPlanner

    def reply(prompt=""):
        for sub, value in answers.items():
            if sub in prompt:
                return value
        return ""

    with tempfile.TemporaryDirectory(prefix="p6d-plan-") as tmp:
        planner = WorkflowPlanner(work_dir=Path(tmp) / "plan")
        real, builtins.input = builtins.input, reply
        try:
            return planner.configure_frequency_step("FREQ", 3)
        finally:
            builtins.input = real


def workflow_deck(where: Path, d12_text, out_text, step):
    """The engine's FREQ deck (generate_numbered_calculation, opt2d12 run for real) from a parent with
    ``step`` as its plan's FREQ_3; (the deck's lines or None, the log)."""
    tests = str(REPO / "tests")
    if tests not in sys.path:
        sys.path.insert(0, tests)
    import test_numbered_calc_keeps_parent_method as base
    where.mkdir(parents=True, exist_ok=True)
    eng = base._engine(where, d12_text, out_text, {"FREQ_3": step})
    seen = base._capture(eng, run_script=True)
    try:
        eng.generate_numbered_calculation("c1", "FREQ")
    except base._Stop:
        pass
    if not seen.get("ok") or len(seen.get("decks", {})) != 1:
        return None, seen.get("log", "")
    (deck,) = seen["decks"].values()
    return deck.rstrip("\n").split("\n"), seen["log"]


def phonon_records(lines):
    """A FREQ deck's phonon records: SCELPHONO (a geometry keyword) when written, through ENDFREQ."""
    start = lines.index("SCELPHONO") if "SCELPHONO" in lines else lines.index("FREQCALC")
    return lines[start:lines.index("ENDFREQ") + 1]


def planner_freq(text):
    """text: "<dim> <kind>" (dim 3d/2d/1d, kind one of KINDS). The phonon records of the FREQ deck the
    workflow engine writes from the suite parent for the planner's Advanced answers."""
    dim, kind = text.split()
    with tempfile.TemporaryDirectory(prefix="p6d-plan-") as tmp:
        root = Path(tmp)
        name = suite_parent(DIMS[dim], root / "parent")
        deck, log = workflow_deck(root / "wf", (root / "parent" / f"{name}.d12").read_text(),
                                  (root / "parent" / f"{name}.out").read_text(),
                                  planner_step(planner_answers(kind, dim)))
        return phonon_records(deck) if deck else {"failed": log[-300:]}


def opt2d12_freq(text):
    """text: "<dim> <kind>". The phonon records of the deck opt2d12 writes from the suite parent for the
    matching template answers."""
    dim, kind = text.split()
    with tempfile.TemporaryDirectory(prefix="p6d-opt2d12-") as tmp:
        root = Path(tmp)
        name = suite_parent(DIMS[dim], root)
        deck, log = opt2d12_deck(root, name, opt2d12_answers(kind, dim))
        return phonon_records(deck) if deck else {"failed": log[-300:]}


# ------------------------------------------------------------------ D58-ppan
def scf_ppan(text, **kwargs):
    """text: unused (a label). write_scf_section's diamond-like SCF block with ``kwargs`` added; returns
    its records."""
    _crystal_d12()
    from mace.codes.crystal.d12.d12_writer import write_scf_section
    buf = io.StringIO()
    write_scf_section(buf, {"TOLINTEG": "7 7 7 7 14", "TOLDEE": 7}, (8, 8, 8), "CRYSTAL", False, 0.0,
                      "DIIS", 800, 30, 2, 227, **kwargs)
    return buf.getvalue().splitlines()


def basis_coverage(text, basis="SOLDEF2MSVP", basis_type="INTERNAL"):
    """text: a deck's atom records (the first number of each line is the atom number; above 200 an ECP
    label, Z = n - 200). check_basis_set_compatibility's answer for ``basis``, the check opt2d12 makes
    before it writes a deck (and refuses it on, B5)."""
    _crystal_d12()
    from mace.codes.crystal.d12.d12_constants import check_basis_set_compatibility
    numbers = [int(line.split()[0]) for line in text.strip().splitlines()]
    ok, missing = check_basis_set_compatibility(basis, [z - 200 if z > 200 else z for z in numbers],
                                                basis_type)
    return {"compatible": ok, "missing": missing}


def _cif2d12(root: Path, answers=None, options=None):
    """cif2d12 (`mace convert`) on diamond's suite CIF: interactive with ``answers``, or --batch with the
    ``options`` file contents. The deck's lines, or None."""
    cifs = root / "cif"
    cifs.mkdir(parents=True)
    (cifs / "diamond_opt.cif").write_bytes((OPT["diamond"].with_suffix(".cif")).read_bytes())
    args = ["--no-banner", "convert", "--cif_dir", "cif", "--output_dir", "out"]
    if options is not None:
        (root / "opts.json").write_text(json.dumps(options))
        run = subprocess.run([sys.executable, str(MACE_CLI), *args[:2], "--batch", "--options_file",
                              "opts.json", *args[2:]], cwd=root, stdin=subprocess.DEVNULL,
                             capture_output=True, text=True, timeout=300, env=_env())
    else:
        run = answered(root, args, answers or {})
    decks = sorted((root / "out").glob("*.d12")) if (root / "out").is_dir() else []
    return decks[0].read_text().splitlines() if run.returncode == 0 and len(decks) == 1 else None


def ppan_route(route, root: Path):
    """The deck one route writes from the suite's diamond (``route`` as in ppan_written); its lines or
    None."""
    if route.startswith("cif2d12"):
        if route == "cif2d12-config-ppan-false":
            _crystal_d12()
            from mace.codes.crystal.d12.d12_config import get_default_d12_configs
            options = get_default_d12_configs()["high_accuracy_sp"]
            options["scf_settings"] = dict(options["scf_settings"], ppan=False)
            return _cif2d12(root, options=options)
        # "Do you want to use these default settings?" n reaches the questions, and "Use these default
        # advanced settings?" n the SCF ones; Enter for the rest
        answers = {"use these default settings": "n", "default advanced settings": "n"}
        if route == "cif2d12-answer-no":
            answers["Enable PPAN"] = "n"
        return _cif2d12(root, answers=answers)
    name = suite_parent("diamond", root)
    if route in ("opt2d12-enter", "opt2d12-answer-no"):
        answers = {"exact settings": "n"}
        if route == "opt2d12-answer-no":
            answers["Enable PPAN"] = "n"
        return opt2d12_deck(root, name, answers)[0]
    args = ["--out-file", f"{name}.out", "--d12-file", f"{name}.d12", "--output-dir", "o"]
    if route == "opt2d12-config-ppan-false":
        (root / "sp.json").write_text(json.dumps({"calculation_type": "SP", "scf_settings": {"ppan": False}}))
        args += ["--config-file", "sp.json"]
    elif route == "plan-step-ppan-false":
        # a workflow step's plan: the engine hands opt2d12 the step's scf_modifications (engine.py)
        (root / "sp.json").write_text(json.dumps({"calculation_type": "SP", "scf_modifications": {"PPAN": False}}))
        args += ["--config-file", "sp.json", "--non-interactive"]
    else:  # opt2d12-follow-up: the parent deck has PPAN
        args += ["--calc-type", "SP", "--non-interactive"]
    run = _opt2d12(root, args)
    decks = sorted((root / "o").glob("*.d12")) if (root / "o").is_dir() else []
    return decks[0].read_text().splitlines() if run.returncode == 0 and len(decks) == 1 else None


def ppan_written(text):
    """text: a route from diamond's suite files: opt2d12-enter (the SCF questions answered with Enter),
    opt2d12-answer-no ("Enable PPAN" n), opt2d12-config-ppan-false (a config's scf_settings ppan false),
    opt2d12-follow-up (--non-interactive from a parent deck with PPAN), plan-step-ppan-false (a workflow
    step's scf_modifications PPAN false), cif2d12-enter, cif2d12-answer-no, cif2d12-config-ppan-false
    (--batch). Whether its deck has a PPAN line."""
    with tempfile.TemporaryDirectory(prefix="p6d-ppan-") as tmp:
        deck = ppan_route(text.strip(), Path(tmp))
        return {"deck": deck is not None, "ppan": bool(deck) and "PPAN" in deck}


def builder_step_ppan(text):
    """text: the first step's PPAN answer in a CIF start's OPT -> SP builder draft ("No", "Yes", or "-" for
    none). The SP step's answers as the workflow builder hands them to the CLI and the spec
    (Builder.step_answers): a parent step without PPAN gives the SP {"ppan": "No"} (the follow-up rule).
    Before, the later step had no PPAN row (workflow_build.LATER_FIELDS) and its deck always had PPAN."""
    from mace.gui import workflow_build as WB
    steps = {} if text.strip() == "-" else {"OPT_1": {"answers": {"ppan": text.strip()}}}
    b = WB.Builder(None, WB.Inputs("cif", Path("."), [], []), {"sequence": ["OPT", "SP"], "steps": steps},
                   Path("."), None, None, None)
    return b.step_answers("SP_2")


def setup_ppan_deck(root: Path, answer=None):
    """Calculation Setup (mace/gui/setup.py, in process) on diamond's suite OPT run in opt2d12 mode: an SP
    with "use these exact settings?" n and the PPAN row answered ``answer`` (True, False, or None: Enter,
    the row left at its default). The printed command's deck (what "Write decks" writes), its lines or None."""
    from mace.gui import setup as S
    name = suite_parent("diamond", root / "src")
    if answer is None:
        rules = [S.GATES["opt2d12"]["N"]] + S.DEFAULT_RULES["opt2d12"]
    else:
        rules = S.answer_rules("opt2d12", {"ppan": answer})
    st = S.stage("opt2d12", "SP", root / "w", root / "src" / f"{name}.out", f"{name}.out")
    asked = S.ask(st, root / "w", rules, "ppan")
    if asked["error"] or not asked["json_text"]:
        return None
    printed = S.run_printed(st, asked["json_text"])
    return printed["decks"][0]["text"].splitlines() if printed["code"] == 0 and len(printed["decks"]) == 1 else None


def setup_ppan(text):
    """text: setup-enter (Setup's PPAN row left at its default) or setup-no (answered No). Whether
    Setup's deck has a PPAN line. Before, Setup answered "Enable PPAN" with Enter on every route (it
    had no PPAN row), so its decks always had PPAN."""
    with tempfile.TemporaryDirectory(prefix="p6d-setup-ppan-") as tmp:
        deck = setup_ppan_deck(Path(tmp), {"setup-enter": None, "setup-no": False}[text.strip()])
        return {"deck": deck is not None, "ppan": bool(deck) and "PPAN" in deck}
