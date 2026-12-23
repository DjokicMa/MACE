"""Calculation Setup: the CLI is the schema and the source of every default (plan B1-B3).

The GUI never writes calculation settings of its own. A deck is set up the
way a user sets it up at the prompt:

* ``mace convert`` (a CIF: cif2d12), ``mace opt2d12`` (a CRYSTAL .out, a
  follow-up SP/OPT/FREQ) or ``mace opt2d3`` (a .out, a properties run:
  BAND/DOSS/...) runs in a scratch folder with its "save the answers" switch;
* every field of the Setup form is one of the CLI's own questions (FIELDS):
  changing it re-runs the CLI with that question answered (answer_driver.py),
  so the settings the CLI works out from an answer (the grid, D3, the 3c
  basis, the FREQ block) are worked out by the CLI, never guessed here;
* the saved-answers JSON is the CLI's own file, kept as text on the server
  and handed to the browser verbatim (``json_text``): the browser never
  re-serializes it (0.0 stays 0.0, 1e-07 stays 1e-07);
* the deck preview runs the printed command itself (``--batch
  --options_file`` / ``--config-file --yes`` / ``--config-file``) on that
  file, in a mirror of the input's folder under the task's temp dir, so the
  preview is the deck the command writes (P == G).

A few settings no question sets (opt2d12's one-mesh-for-every-file key) are
written into the JSON by hand, as the CLI's documentation says: those are
``patch`` fields, applied in Python with the CLI's own JSON layout. The
cif2d12 k-point mesh is worked out from each cell by ``convert`` and is not
editable at all (a JSON ``k_points`` is ignored there).

Spike S6 (plan T0) classified each field by answering only its question on
the manual route: on cif2d12 and opt2d12 every question but the basis set
sits behind "use these default settings? / use the parent's settings?"
(answered No), and that route itself rewrites other keys (origin choice,
symmetry validation, the OPT block), so every asked field is derived by a
CLI run (``DERIVED_BY_CLI``); none is patched.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from . import clirun
from mace.core.calc_types import kinds as _kinds
from mace.workflow.common.constants import SETUP_CALC_GROUPS as _SETUP_CALC_GROUPS

REPO = clirun.REPO




MODES = ("cif2d12", "opt2d12", "opt2d3")
_SCF = tuple(k.name for k in _kinds(domains={"electronic"}) if k.stage == "scf")
_GROUP_TYPES = {g[0]: tuple(t[0] for t in g[3]) for g in _SETUP_CALC_GROUPS}
CALC_TYPES = {"cif2d12": _SCF, "opt2d12": tuple(t for t in _GROUP_TYPES["regular"] if t in _SCF),
              "opt2d3": _GROUP_TYPES["properties"]}
DEFAULT_CALC = {"cif2d12": "OPT", "opt2d12": "SP", "opt2d3": "BAND"}
D12_GLOB_MAX = 20 * 1024 * 1024      # the .d12 files staged for opt2d3 (small text files)
OUT_SUFFIXES = (".out", ".log", ".o")
DECK_SUFFIXES = (".d12",)             # a deck as its own parent: opt2d12 --d12-file (no .out)


class SetupError(ValueError):
    """Setup can't make a deck from this (shown to the user, with the CLI's words)."""


# ---------------------------------------------------------------- modes and names
def mode_for(path: str, calc_type: Optional[str] = None) -> str:
    low = (path or "").lower()
    if low.endswith((".cif", ".mcif")):                   # a magnetic CIF is a CIF to cif2d12 (its spins: ATOMSPIN)
        return "cif2d12"
    if low.endswith(OUT_SUFFIXES):
        return "opt2d3" if (calc_type or "").upper() in CALC_TYPES["opt2d3"] else "opt2d12"
    if low.endswith(DECK_SUFFIXES):
        if (calc_type or "").upper() in CALC_TYPES["opt2d3"]:
            raise SetupError(deck_properties_refusal(path, calc_type))
        return "opt2d12"
    raise SetupError("A deck needs a CIF (a new calculation), a CRYSTAL .out (a follow-up) or a .d12 deck")


def is_deck(path) -> bool:
    """A .d12 set up as its own parent (opt2d12 --d12-file), not an .out."""
    return str(path or "").lower().endswith(DECK_SUFFIXES)


def deck_properties_refusal(path: str, calc_type: Optional[str]) -> str:
    name = Path(str(path)).name
    return (f"{str(calc_type).upper()} reads the wavefunction (.f9) of a finished SCF run, which a deck does not have: "
            f"set it up from the run's output ({Path(name).stem}.out)")


def check_calc(mode: str, calc_type: Optional[str]) -> str:
    if mode not in MODES:
        raise SetupError(f"unknown mode {mode!r}")
    calc = (calc_type or DEFAULT_CALC[mode]).upper()
    if calc not in CALC_TYPES[mode]:
        raise SetupError(f"{mode} makes {', '.join(CALC_TYPES[mode])} decks, not {calc}")
    return calc


def d3_base(stem: str) -> str:
    """opt2d3's base name: the stem without one _opt/_sp/_OPT/_SP (CRYSTALOptToD3.D3Generator)."""
    for suffix in ("_opt", "_sp", "_OPT", "_SP", ".out", ".log"):
        if stem.endswith(suffix):
            return stem[:-len(suffix)]
    return stem


def json_name(mode: str, calc: str, stem: str) -> str:
    if mode == "cif2d12":
        return f"{stem}_options.json"
    if mode == "opt2d12":
        return f"{stem}_{calc}_options.json"
    return f"{stem}_{calc.replace('+', '_')}_d3.json"


# ---------------------------------------------------------------- the wavefunction (opt2d3)
def wavefunction_candidates(out_name: str, base: Optional[str] = None) -> List[str]:
    """The names opt2d3 looks for beside the .out, in its order
    (CRYSTALOptToD3.D3Generator._copy_wavefunction; mirrored here because the
    list is built inside that method, and a test checks it against the CLI).
    ``base``: the name opt2d3 gives the files (cli_base), d3_base by default."""
    stem = Path(out_name).stem
    if base is None:
        base = d3_base(stem)
    # the output's own wavefunction first, then as before
    names = [f"{stem}.f9", f"{stem}.f98", "fort.9", "fort.98", f"{base}.f9", f"{base}.f98"]
    for suffix in ("sp", "opt", "freq", "soc"):
        names += [f"{base}_{suffix}.f9", f"{base}_{suffix}.f98"]
        for i in range(2, 100):
            names += [f"{base}_{suffix}{i}.f9", f"{base}_{suffix}{i}.f98"]
    return names


class StillRunning(Exception):
    """409: the run is still going; its wavefunction is copied when it ends."""


JOB_STATE_PROVIDER = None        # PLAN_submit's jobs.py: (out_path) -> "RUNNING" | "PENDING" | ... | None


def _f9_live(out_path: Path, f9: Path, st) -> bool:
    """Whether the run that writes ``f9`` is still going (PLAN_analysis C18.7),
    first rule that applies: the paired job is known queued or running; the
    paired .out has no end marker and is live; the job's scratch folder
    (``.<job>.scratch``) holds a fort.9 larger than the copy here (the
    job-end copy is still running); only when none of these is known, the
    .f9 changed in the last 10 s (30 s on a network file system)."""
    from mace.utils import livefile
    if JOB_STATE_PROVIDER is not None:
        try:
            js = JOB_STATE_PROVIDER(out_path)
            if js:
                return str(js).upper() in ("RUNNING", "PENDING", "CONFIGURING", "COMPLETING")
        except Exception:
            pass
    try:
        if out_path.is_file():
            snap = livefile.snapshot(out_path)
            tail = livefile.tail_text(out_path, snap)
            if not livefile.has_terminal_marker(tail):
                if livefile.is_live(out_path, snap, tail):
                    return True
    except OSError:
        pass
    ptr = out_path.parent / f".{out_path.stem}.scratch"
    try:
        scratch = Path(ptr.read_text().strip())
        sf9 = scratch / "fort.9"
        if sf9.is_file() and sf9.stat().st_size > st.st_size:
            return True
        if sf9.is_file():
            return False
    except (OSError, ValueError):
        pass
    young = 10.0
    try:
        from .dbsafety_loader import dbsafety
        if dbsafety().is_network(dbsafety().mount_of(f9)):
            young = 30.0
    except Exception:
        pass
    return time.time() - st.st_mtime < young


def find_wavefunction(out_path: Path) -> Optional[Dict[str, Any]]:
    """The wavefunction the CLI would copy, found by name and os.stat only
    (never opened): {name, bytes, live}, or None. ``live``: the run that
    writes it is still going (``_f9_live``). A bare fort.9 or fort.98 only
    when no other output is beside it, as the CLI (d3_kpoints.other_outputs)."""
    folder = out_path.parent
    others = None
    for name in wavefunction_candidates(out_path.name, cli_base(out_path)):
        try:
            st = os.stat(folder / name)
        except OSError:
            continue
        if name in ("fort.9", "fort.98"):
            if others is None:
                from mace.codes.crystal.d3.d3_kpoints import other_outputs
                others = other_outputs(out_path)
            if others:
                continue
        return {"name": name, "bytes": int(st.st_size), "live": _f9_live(out_path, folder / name, st)}
    return None


def _anatase_siblings(out_path: Path) -> List[str]:
    """Sibling .out/.log names that have or make the same base name: they
    change opt2d3's output names (CRYSTALOptToD3.D3Generator.__init__)."""
    base = d3_base(out_path.stem)
    if base == out_path.stem:
        return []
    out = []
    for other in out_path.parent.glob(f"{glob.escape(base)}*"):
        if (other.suffix in (".out", ".log") and other.name != out_path.name
                and base in (other.stem, d3_base(other.stem))):
            out.append(other.name)
    return sorted(out)


def cli_base(out_path: Path) -> str:
    """The name opt2d3 gives the files of ``out_path``: d3_base, or the whole
    stem when another output beside it has or makes that name."""
    return out_path.stem if _anatase_siblings(out_path) else d3_base(out_path.stem)


def _d12_globs(out_path: Path) -> List[Path]:
    """The .d12 files opt2d3 reads beside the .out: the output's own decks, by the command's own rule
    (d3_kpoints.own_decks; with more than one the command stops, and so does its preview)."""
    from mace.codes.crystal.d3.d3_kpoints import own_decks
    return own_decks(out_path)


# ---------------------------------------------------------------- staging
class Staged:
    """A mirror, under ``tree``, of the files the printed command reads, at
    the same relative paths as in --dir; the command runs there unchanged."""

    def __init__(self, mode: str, calc: str, tree: Path, input_rel: str, json_rel: str, out_rel: str,
                 f9: Optional[Dict[str, Any]] = None, notes: Optional[List[str]] = None):
        self.mode, self.calc, self.tree = mode, calc, tree
        self.input_rel, self.json_rel, self.out_rel = input_rel, json_rel, out_rel
        self.f9 = f9
        self.notes = notes or []
        self.env: Dict[str, str] = {}          # added to the CLI's environment (setup_env)


#: the most a staged BAND/DOSS run (for a spin-locked SCF's E_F) may be, data and output together
STAGE_FERMI_MAX = 64 * 2**20


def stage(mode: str, calc: str, work: Path, source_path: Optional[Path], rel: Optional[str],
          cif_bytes: Optional[bytes] = None, cif_name: Optional[str] = None) -> Staged:
    """Copy what the CLI reads into ``work/tree`` (plan B2):

    * cif2d12: the CIF alone, in its own folder setup/<stem>/ (the
      "Own folder" layout: ``convert`` reads a whole directory);
    * opt2d12: the .out and the .d12 of the same name (pair_out_files);
    * opt2d3: the .out, every .d12 the CLI globs for, zero-byte stand-ins
      for the sibling outputs whose names change its file names, and one
      zero-byte stand-in named as the wavefunction the CLI would copy:
      the deck never reads it, and opt2d3 copies the f9 even through a
      symlink (spike S10), so a preview of a 2 GB f9 costs nothing.
    Nothing outside ``work`` is written, and no symlink is made."""
    tree = work / "tree"
    tree.mkdir(parents=True, exist_ok=True)
    if mode == "cif2d12":
        name = cif_name or (source_path.name if source_path else "structure.cif")
        stem = Path(name).stem
        folder = f"setup/{stem}"
        (tree / folder).mkdir(parents=True, exist_ok=True)
        if cif_bytes is not None:
            (tree / folder / name).write_bytes(cif_bytes)
        else:
            shutil.copyfile(source_path, tree / folder / name)
        return Staged(mode, calc, tree, f"{folder}/{name}", f"{folder}/{json_name(mode, calc, stem)}", folder)
    if source_path is None or rel is None:
        raise SetupError("a follow-up needs the CRYSTAL .out on disk")
    rel_dir = str(Path(rel).parent).replace("\\", "/")
    rel_dir = "" if rel_dir == "." else rel_dir
    dst = tree / rel_dir
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_path, dst / source_path.name)
    stem = source_path.stem
    jrel = (f"{rel_dir}/" if rel_dir else "") + json_name(mode, calc, stem)
    if mode == "opt2d12":
        d12 = source_path.with_suffix(".d12")
        if d12.is_file() and not is_deck(source_path):        # an .out's parent deck (a deck is copied above)
            shutil.copyfile(d12, dst / d12.name)
        f9 = source_path.with_suffix(".f9")
        if not is_deck(source_path) and f9.is_file():
            # a SOC restart ("soc_guess") checks that <parent>.f9 is there and not empty, then
            # copies it as <deck>.f20: a one-byte stand-in (an empty one for an empty .f9), never the
            # real bytes; "Write decks" runs the command on the real files
            (dst / f9.name).write_bytes(b"\0" if f9.stat().st_size else b"")
        return Staged(mode, calc, tree, rel, jrel, rel_dir or ".")
    # opt2d3: name mirroring
    total = 0
    for p in _d12_globs(source_path):
        total += p.stat().st_size
        if total > D12_GLOB_MAX:
            raise SetupError(f"the .d12 files beside {source_path.name} are over {D12_GLOB_MAX // 2**20} MB")
        shutil.copyfile(p, dst / p.name)
    notes = []
    for sib in _anatase_siblings(source_path):
        (dst / sib).touch()
        notes.append(f"{sib} is beside {source_path.name}: the CLI names the files {stem}_*")
    f9 = find_wavefunction(source_path)
    if f9 is not None:
        (dst / f9["name"]).touch()          # an empty stand-in, never the real bytes
    if calc in ("DOSS", "TRANSPORT"):
        # E_F-relative ranges: a spin-locked SCF's E_F comes from a BAND or DOSS run of it
        # (mace.utils.fermi_level.scf_fermi), so the one it would use is staged beside it
        from mace.utils.fermi_level import sibling_property_runs
        for dat in sibling_property_runs(source_path)[:1]:
            out = dat.with_name(dat.name.rsplit(".", 2)[0] + ".out")
            if dat.stat().st_size + out.stat().st_size < STAGE_FERMI_MAX:
                for f in (dat, out):
                    if not (dst / f.name).exists():
                        shutil.copyfile(f, dst / f.name)
    return Staged(mode, calc, tree, rel, jrel, rel_dir or ".", f9, notes)


# ---------------------------------------------------------------- the commands
def batch_args(st: Staged) -> List[str]:
    """The printed command's arguments (paths relative to --dir)."""
    if st.mode == "cif2d12":
        return ["convert", "--batch", "--options_file", st.json_rel, "--cif_dir", st.out_rel,
                "--output_dir", st.out_rel]
    if st.mode == "opt2d12":
        return ["opt2d12", source_flag(st.input_rel), st.input_rel, "--config-file", st.json_rel, "--yes"]
    return ["opt2d3", "-i", st.input_rel, "-t", st.calc, "--config-file", st.json_rel]


def source_flag(input_rel: str) -> str:
    """opt2d12's switch for its parent: --out-file for a run, --d12-file for a deck on its own."""
    return "--d12-file" if is_deck(input_rel) else "--out-file"


def command_line(args: List[str]) -> str:
    import shlex
    return "mace " + " ".join(shlex.quote(a) for a in args)


def ask_args(st: Staged, json_out: Path, out_dir: Path) -> List[str]:
    """The interactive command with its "save the answers" switch."""
    if st.mode == "cif2d12":
        return ["convert", "--cif_dir", st.out_rel, "--output_dir", str(out_dir), "--save_options",
                "--options_file", str(json_out)]
    if st.mode == "opt2d12":
        return ["opt2d12", source_flag(st.input_rel), st.input_rel, "--calc-type", st.calc, "--save-options",
                "--options-file", str(json_out), "--output-dir", str(out_dir)]
    args = ["opt2d3", "-i", st.input_rel, "-t", st.calc, "--save-config", "--options-file", str(json_out),
            "--output-dir", str(out_dir)]
    if st.calc in DENSITY_CALCS:
        # the charge block's Density question, which opt2d3 asks piped answers only with this switch
        args.append("--density-question")
    return args


# ---------------------------------------------------------------- the form: the CLI's questions
# The gates in front of the questions (answered No to reach them) and each field's question.
GATES = {
    "cif2d12": {"N": {"match": r"use these default settings\?", "answer": "n"},
                "ADV": {"match": r"use these default advanced settings\?", "answer": "n"},
                "SYM": {"match": r"use these default symmetry settings\?", "answer": "n"}},
    "opt2d12": {"N": {"match": r"use these exact settings for the new calculation", "answer": "n"}},
    "opt2d3": {},
}
# The answers a user gives to reach the defaults: opt2d12's follow-up keeps the parent's
# settings ("use these exact settings?" is [y/N]: the manual route answers y, spike S2).
DEFAULT_RULES = {
    "cif2d12": [],
    "opt2d12": [{"match": r"use these exact settings for the new calculation", "answer": "y"}],
    "opt2d3": [],
}


# The questions Setup leaves at the CLI's default (Enter) on purpose, beyond the gates and the
# fields' own questions: the CLI's other questions on the Setup routes (spike S6 transcripts).
# answer_driver answers Enter only to a question a rule or this list names; any other question
# stops the run and is named, so a reworded prompt never becomes a silent default
# (tests/gui/test_setup_prompts.py runs every route and fails on a question not matched).
_D12_COMMON = [
    # the Functional row's menus (category, then the functional): answered by that row
    r"Select functional category", r"Select Hartree-Fock category", r"Select Hartree-Fock method",
]
# Every other question mace convert and opt2d12 share is a form row (FIELDS, CLI_ROWS): SPINLOCK, level shifting, the SCF
# mixing method, HISTDIIS, the memory sizes, the custom SCF and optimization thresholds, MAXTRADIUS and each frequency
# question (CRY-SET1a). Its pattern stays a known question through the row (known_questions).
KNOWN_QUESTIONS = {
    "cif2d12": _D12_COMMON + [r"Save these options to .+\? Later --batch runs .+ use them\.",
                              # a slab off its layer group's origin: Enter writes it in layer group 1
                              r"Write it in layer group 1 \(every atom\)\?",
                              # the CIF's space group and spglib's differ: keep the CIF's (the batch default)
                              r"Use original CIF space group.*Select option \(default",
                              # spglib finds no smaller asymmetric unit (a P1 CIF, a slab or molecule
                              # in a box): Enter keeps the CLI's default, the full set either way
                              r"Use the 'reduced' structure anyway\?",
                              # "Use original CIF space group" answered 1 (try other tolerances): Enter
                              # takes a tolerance that matches, else keeps the CIF's group
                              r"Match found with tolerance.*Use tolerance \S+\?", r"Final choice \(default"],
    # the parent's basis set not kept: the basis questions cif2d12 asks
    "opt2d12": _D12_COMMON + [r"Select basis set type", r"Select (internal|external) basis set",
                              # a parent functional MACE cannot identify (e.g. B2PLYP), the method
                              # asked again: Enter uses HSE06, as the CLI says
                              r"Enter another functional, 'm' to choose from the menu, or press Enter to use"],
    "opt2d3": [
        # BAND: the template route, a band window; DOSS
        r"Select crystal system:", r"Available templates:.*Select template \(", r"Use mixed label/coordinate segments\?",
        r"Segment format:.*Select format \(1-2\)", r"Number of bands (below|above) Fermi", r"First band \[", r"Last band \[",
        r"Print eigenvalues to output\?", r"Atom selection:.*Select \(1-2\)", r"(Lower|Upper) energy limit \(eV (below|above) Fermi\)",
        r"Output format:.*Select format \(1-2\)", r"Print integrated DOS to output\?",
        # TRANSPORT's ranges and CHARGE/POTENTIAL's type, grid, SCALE/RANGE, ITOL, ICA and derivative order are rows
        # (CLI_ROWS); CHARGE+POTENTIAL answers them per block ("Other questions"), through the rows' patterns.
        # CHARGE's Density (asked with --density-question, which ask_args passes) is a row (CLI_ROWS);
        # CHARGE+POTENTIAL answers it in its charge block, through the row's pattern.
        # Behind a non-default answer: a 2D charge map (ECHG), potential at points (POTC)
        r"Coordinate type \(F\)ractional or \(C\)artesian",
        r"Number of points along the B-A segment",
        r"Define points:.*Select option \(1-3\)", r"Calculate at all atoms\?", r"Z (minimum|maximum) \(bohr\)",
        r"Number of planes \[", r"Half thickness of the volume",
        # POTC at custom points or from POTC.INP: how many (the points themselves have no default)
        r"(^|\n)Number of points( in file)?: ",
        # no wavefunction next to the output: Enter is No, and the CLI's refusal is shown
        r"will fail without the wavefunction file.*Continue anyway\?",
        # BAND: Setup has the k-path editor for it (Enter is No, the CLI's default)
        r"Edit the band k-path \(reorder, reverse, remove or add points\)\?",
    ],
}
# Not on the list: questions with no default to keep (opt2d3's "Path:", "Number of path segments:",
# "Enter projection specification:", "Point A (x y z):", ANHARM's H atom); Enter there answers
# nothing, so the run stops and names them. TRANSPORT's absolute μ (no trustworthy E_F) has no
# default either but is a form row: unanswered, Setup asks for both energies (AbsoluteMuField).
# tests/gui/prompt_coverage.py lists every CLI question
# not on the list, and why (test_setup_prompts.py checks the CLI sources against both).


def magnetic_order_question(mode: str) -> Optional[str]:
    """The Magnetic order question ``mace convert`` asks for a structure with an element that can carry a moment
    (MAG-SPEC §6.2), as a pattern of its prompt read from ``mace.magnetic`` (the code's own texts); None on the
    other modes, which do not ask it. Setup answers it with Enter, the question's default "Not set", the one
    ``--batch`` takes: Setup has no Magnetic order row yet, and its Starting spins row (``--atomspin``) sets the
    spins itself, beside which an order is refused. So the deck is the one the same answers write at the command
    line, and the question is never an "Other questions" row."""
    if mode != "cif2d12":
        return None
    from mace.magnetic import crystal as magnetic_crystal, texts as magnetic_texts
    return re.escape(magnetic_texts.for_code(magnetic_crystal.CODE)["PROMPTS"]["order"].strip())


class Field:
    def __init__(self, id: str, label: str, section: str, kind: str, match: str, keys=(), gates=(),
                 modes=("cif2d12", "opt2d12"), calcs=None, unit: str = "", hint: str = ""):
        self.id, self.label, self.section, self.kind, self.match = id, label, section, kind, match
        self.keys, self.gates, self.modes, self.calcs, self.unit, self.hint = tuple(keys), tuple(gates), modes, calcs, unit, hint
        self.re = re.compile(match, re.I | re.S)

    def gates_for(self, mode: str, value: Any) -> Tuple[str, ...]:
        return self.gates

    def rules(self, mode: str, value: Any) -> List[Dict[str, Any]]:
        if self.kind == "menu":
            r = {"match": self.match, "choose": str(value)}
        elif self.kind == "yesno":
            r = {"match": self.match, "answer": "y" if value in (True, "y", "yes", "Yes", "true") else "n"}
        else:
            r = {"match": self.match, "answer": str(value)}
        return [r]


METHOD_Q = r"Select method type"
HF_METHOD_LABEL = "Hartree-Fock (HF)"
DFT_METHOD_LABEL = "Density Functional Theory (DFT)"
POSTHF_METHOD_LABEL = "Post-HF"
# the Functional row of a Hartree-Fock method type: its choices are methods (CB-122)
HF_FUNCTIONAL_LABEL = "Method"
COMPOSITE_GROUP_LABEL = "Composite (3c)"
# the CLI's category order and shown names (d12_interactive DFT_ORDER, GROUP_DISPLAY; rounds 52, 59): Jacob's
# ladder, the 3c composites last, under round 59's group name
GROUP_DISPLAY = {"3C": "Composite (3c)"}
DFT_ORDER = ("LDA", "GGA", "MGGA", "HYBRID", "3C")
# the dimensionality menu's lines (round 58 Q-UX2: "3D (bulk): CRYSTAL"): a keyword answer chooses its line
DIMENSIONALITY_SHOWN = {"CRYSTAL": "3D (bulk): CRYSTAL", "SLAB": "2D (slab): SLAB", "POLYMER": "1D (polymer): POLYMER",
                        "MOLECULE": "0D (molecule): MOLECULE"}
KEEP_BASIS = "Keep the parent's basis set"
# the DFT grid choice that writes no grid keyword, as the GUI names it (audit P12; the CLI's menu reads DEFAULT)
DFT_GRID_DEFAULT_SHOWN = "CRYSTAL's choice"
# NUMDERIV's menu lines, shortened to fit the box (the detail is the row's help line); the answer stays the number
NUMDERIV_SHOWN = {"0": "CRYSTAL's (molecule in a group: 2)", "1": "One displacement per atom", "2": "Two displacements per atom"}
# the Method type's default line names the type by its short name, so the line fits the row ("Default DFT · MACE ...")
METHOD_SHORT = {HF_METHOD_LABEL: "HF", DFT_METHOD_LABEL: "DFT", POSTHF_METHOD_LABEL: "Post-HF"}
# the k-point mesh as a numbered list (round 49, as QE's "Automatic from the cell" / "Custom mesh…"): 1 the mesh the CLI
# computes from the structure (the answer auto), 2 a mesh typed in the field under it (the CLI's own forms)
K_MESH_AUTO = "From the structure"
K_MESH_CUSTOM = "Custom…"
# CRYSTAL23 refuses EXTPRESS outside 3D ("ERROR **** EXTPRESS **** ONLY POSSIBLE IN 3 DIMENSIONS" on a slab): the row is
# shown grayed with this reason
EXTPRESS_3D_ONLY = "CRYSTAL23 runs EXTPRESS only for 3D structures"
# an empty Fixed atoms row, as QE's reads (qe/defaults.py: "every atom moves")
FIXED_ATOMS_UNSET = "every atom moves"
# Q5 (a): the external menu's 3, your own basis folder, chosen in the GUI from the served folder's folders
CUSTOM_BASIS = "Your own basis folder…"
CUSTOM_BASIS_HINT = "a folder inside the served folder; elsewhere: copy it here or use mace convert"
# readable titles for the "Other questions" rows of the questions Setup answers with Enter (KNOWN_QUESTIONS): (the
# question, its label, the section it is drawn in (None: Other questions), its hint); the row's key stays its question
OTHER_TITLES = ((re.compile(r"Use the 'reduced' structure anyway\?"), "Reduced structure", None, ""),
                # a slab off its layer group's origin, on the custom path (mace convert asks it after the symmetry)
                (re.compile(r"Write it in layer group 1 \(every atom\)\?"), "Layer group", "Structure",
                 "the atoms are off the slab's layer group origin as CRYSTAL reads it: Yes writes layer group 1 with "
                 "every atom of the cell; No writes no deck · CRYSTAL: the SLAB record's group"))
# a menu whose prompt says nothing ("Enter your choice:") titled by the question above it (U-029): the CIF's space group
# and spglib's disagree (CIF/spglib check of mace convert; any dimensionality, so it has no 3D row to borrow from)
OTHER_TEXT_TITLES = ((re.compile(r"Use original CIF space group"), "Space group (CIF and spglib differ)", None,
                      "the CIF's space group and the one spglib finds differ: try other tolerances, take spglib's "
                      "group, or keep the CIF's own group and atom records"),)


def hf_methods() -> List[str]:
    """The Hartree-Fock variants of the CLI's own table (RHF, UHF, HF3C, HFSOL3C)."""
    try:
        from mace.codes.crystal.d12 import d12_constants as C
        return list(C.FUNCTIONAL_CATEGORIES["HF"]["functionals"])
    except (ImportError, KeyError):
        return []


class FunctionalField(Field):
    """The functional. The CLI asks for the method type (Hartree-Fock or DFT), then for the functional's
    category (or the Hartree-Fock category), then for the functional (or the Hartree-Fock method); the
    functional alone says all three, so its rules answer them all (the Method type row, asked first, wins)."""

    def rules(self, mode: str, value: Any) -> List[Dict[str, Any]]:
        name = str(value)
        # the 3c composites are the names ending in 3C (HF3C, HFSOL3C; PBEH3C ... HSESOL3C: tests/gui/test_setup_prompts.py)
        composite = name.upper().endswith("3C")
        if name in hf_methods():
            return [{"match": METHOD_Q, "choose": HF_METHOD_LABEL},
                    {"match": r"Select Hartree-Fock category",
                     "choose": COMPOSITE_GROUP_LABEL if composite else functional_category(name)},
                    {"match": r"Select Hartree-Fock method", "choose": name}]
        cat = functional_category(name)
        out = [{"match": METHOD_Q, "choose": DFT_METHOD_LABEL}]
        if cat:
            out.append({"match": r"Select functional category",
                        "choose": GROUP_DISPLAY["3C"] if composite else cat})
        out.append({"match": self.match, "choose": name})
        return out


class BasisField(Field):
    """The basis set. The CLI asks whether the parent's is kept (a follow-up), then for the type
    (internal or external), then for the set; the set alone says all three."""

    def gates_for(self, mode: str, value: Any) -> Tuple[str, ...]:
        # a follow-up reaches the basis questions only past "use these exact settings?" (No)
        return (N,) if mode == "opt2d12" else ()

    def rules(self, mode: str, value: Any) -> List[Dict[str, Any]]:
        name = str(value)
        keep = FIELD["basis_keep"].match
        if name == KEEP_BASIS:
            return [{"match": keep, "answer": "y"}] if mode == "opt2d12" else []
        out = [{"match": keep, "answer": "n"}] if mode == "opt2d12" else []
        external = name in external_basis_labels() or "/" in name or name.startswith("full.basis")
        out.append({"match": FIELD["basis_type"].match, "choose": "EXTERNAL" if external else "INTERNAL"})
        if os.path.isabs(name) and name.endswith("/"):
            # your own basis folder (Q5 (a); custom_basis_answers made it absolute): the external menu's 3, then the
            # folder, as the CLI asks them; the CLI checks its files (a folder with no numbered files: its warning,
            # then Yes, so its own reader says what is missing)
            return out + [{"match": r"Select external basis set", "choose": "Custom path"},
                          {"match": r"Basis set directory path", "answer": name},
                          {"match": r"Use this path anyway\?", "answer": "y"}]
        out.append({"match": r"Select external basis set" if external else r"Select internal basis set",
                    "choose": name})
        return out


def is_custom_basis(name: Any) -> bool:
    """A basis set answer that names a folder of your own (as the GUI posts it, "<folder>/" in the served folder): not
    an internal set, a bundled family's label or path, or the parent's."""
    text = str(name or "")
    if "/" not in text or text == KEEP_BASIS or text.startswith("full.basis") or text in external_basis_labels():
        return False
    try:
        from mace.codes.crystal.d12 import basis_library as BL
        return not BL.bundled_family_for(text)
    except ImportError:
        return True


def served_root(source_path: Optional[Path], rel: Optional[str]) -> Optional[Path]:
    """The served folder of a document at ``source_path`` whose path in it is ``rel``."""
    if source_path is None or not rel:
        return None
    return Path(source_path).parents[len(Path(rel).parts) - 1].resolve()


BASIS_FOLDERS_DEPTH, BASIS_FOLDERS_MAX = 4, 200


def basis_folders(root: Optional[Path]) -> List[str]:
    """The folders of the served folder a basis set of your own can be in (Q5 (a)): those holding a numbered file, as
    the CLI looks for them ("[0-9]*", one file per element), "<folder>/" relative to the served folder; nothing
    outside it (links are not followed), hidden folders skipped, at most BASIS_FOLDERS_MAX."""
    out: List[str] = []
    if root is None:
        return out

    def walk(d: Path, rel: str, depth: int) -> None:
        try:
            with os.scandir(d) as it:
                entries = sorted(it, key=lambda e: e.name.lower())
        except OSError:
            return
        if rel and any(e.name[:1].isdigit() and e.is_file(follow_symlinks=False) for e in entries):
            out.append(rel)
        for e in entries:
            if len(out) >= BASIS_FOLDERS_MAX:
                return
            if depth < BASIS_FOLDERS_DEPTH and not e.name.startswith(".") and e.is_dir(follow_symlinks=False):
                walk(Path(e.path), rel + e.name + "/", depth + 1)
    walk(root, "", 0)
    return out


def custom_basis_answers(answers: Dict[str, Any], source_path: Optional[Path], rel: Optional[str]) -> Dict[str, Any]:
    """``answers`` with a basis folder of your own as the CLI takes it: its absolute path. The folder must be inside
    the served folder (the GUI's confinement rule, Q5 (a)); outside it, or not a folder, is refused."""
    b = answers.get("basis_set")
    if not is_custom_basis(b) or os.path.isabs(str(b)):
        if is_custom_basis(b):
            raise SetupError(f"{b}: {CUSTOM_BASIS_HINT}")
        return answers
    root = served_root(source_path, rel)
    if root is None:
        raise SetupError(f"{b}: save the structure in the served folder first ({CUSTOM_BASIS_HINT})")
    # the GUI's rule for every file it reads (file_routes.source): no hidden folder, no credential or secret folder
    from . import roots as gui_roots
    parts = Path(str(b)).parts
    hidden = gui_roots.hidden_component(parts)
    if hidden:
        raise SetupError(f"{b}: {hidden} is a hidden folder, which MACE GUI does not read ({CUSTOM_BASIS_HINT})")
    found = gui_roots.credential_component(parts)
    if found:
        raise SetupError(f"{b}: {gui_roots.secret_refusal(found)}")
    folder = (root / str(b)).resolve()
    if folder != root and root not in folder.parents or not folder.is_dir():
        raise SetupError(f"{b}: {CUSTOM_BASIS_HINT}")
    return {**answers, "basis_set": folder.as_posix() + "/"}


SPOLBP_REFERENCE_HINT = "an SCF output inside the served folder, with its .f9 beside it"
# SPOLBP before its reference is chosen: what to do, not an error (U-027)
SPOLBP_CHOOSE = "Choose the reference structure's output to write the deck."


def reference_candidates(source_path: Optional[Path], rel: Optional[str]) -> List[str]:
    """The outputs the Reference structure row can name: the served folder's .out files whose wavefunction SPOLBP
    reads (<stem>.f9 or .f98 beside it, never a bare fort.9: properties.spolbp.wavefunction_of), relative to the
    served folder, the structure's own output left out; the walk of basis_folders (no hidden folder, links not
    followed, at most BASIS_FOLDERS_MAX)."""
    from mace.codes.crystal.properties.spolbp import wavefunction_of
    root = served_root(source_path, rel)
    out: List[str] = []
    if root is None:
        return out
    own = Path(source_path).resolve() if source_path else None

    def walk(d: Path, rel_d: str, depth: int) -> None:
        try:
            with os.scandir(d) as it:
                entries = sorted(it, key=lambda e: e.name.lower())
        except OSError:
            return
        names = {e.name for e in entries if e.is_file(follow_symlinks=False)}
        for e in entries:
            if len(out) >= BASIS_FOLDERS_MAX:
                return
            if e.name.startswith("."):
                continue
            if e.name in names and e.name.endswith(".out") and Path(e.path).resolve() != own \
                    and wavefunction_of(Path(e.path)) is not None:
                out.append(rel_d + e.name)
            elif depth < BASIS_FOLDERS_DEPTH and e.is_dir(follow_symlinks=False):
                walk(Path(e.path), rel_d + e.name + "/", depth + 1)
    walk(root, "", 0)
    return out


def spolbp_reference_answers(answers: Dict[str, Any], source_path: Optional[Path], rel: Optional[str]) -> Dict[str, Any]:
    """``answers`` with SPOLBP's reference structure as the CLI takes it: the absolute path of an output inside the
    served folder (the custom basis folder's confinement rule), named beside the structure's output or from the served
    folder's top; outside it, hidden or not a file, it is refused."""
    ref = answers.get("spolbp_reference")
    if not ref or os.path.isabs(str(ref)):
        if ref:
            raise SetupError(f"{ref}: {SPOLBP_REFERENCE_HINT}")
        return answers
    root = served_root(source_path, rel)
    if root is None:
        raise SetupError(f"{ref}: save the structure in the served folder first ({SPOLBP_REFERENCE_HINT})")
    from . import roots as gui_roots
    parts = Path(str(ref)).parts
    hidden = gui_roots.hidden_component(parts)
    if hidden:
        raise SetupError(f"{ref}: {hidden} is a hidden folder, which MACE GUI does not read ({SPOLBP_REFERENCE_HINT})")
    found = gui_roots.credential_component(parts)
    if found:
        raise SetupError(f"{ref}: {gui_roots.secret_refusal(found)}")
    # beside the structure's output first, then from the served folder's top
    here = [Path(source_path).parent / str(ref)] if source_path else []
    path = next((p.resolve() for p in here + [root / str(ref)] if p.resolve().is_file()
                 and root in p.resolve().parents), None)
    if path is None:
        raise SetupError(f"{ref}: {SPOLBP_REFERENCE_HINT}")
    return {**answers, "spolbp_reference": path.as_posix()}


def external_basis_labels() -> List[str]:
    """The names the CLI's external basis menu gives the bundled sets (DZVP-REV2, TZVP-REV2, ...)."""
    try:
        from mace.codes.crystal.d12 import basis_library as BL
        return [BL.FAMILY_LABELS[f] for f in ("full.basis.doublezeta", "full.basis.triplezeta",
                                              "full.basis.triplezeta.rev2022")]
    except (ImportError, KeyError):
        return []


class SupercellField(Field):
    """The high-symmetry phonon supercell: "auto", "1 1 1" or "n1 n2 n3" as the CLI takes it (a list
    from the JSON is typed as its numbers)."""

    def rules(self, mode: str, value: Any) -> List[Dict[str, Any]]:
        text = " ".join(str(v) for v in value) if isinstance(value, (list, tuple)) else str(value)
        return [{"match": self.match, "answer": text}]


class FixedAtomsField(Field):
    """Fixed atoms (CRY-KW1, QE's fixed_atoms): the CLI's y/N, then the deck's 1-based atom numbers ("1 3-5"; a
    list from the JSON is typed as its numbers); empty answers no."""

    def rules(self, mode: str, value: Any) -> List[Dict[str, Any]]:
        text = " ".join(str(v) for v in value) if isinstance(value, (list, tuple)) else str(value or "").strip()
        if not text or text.lower() in ("n", "no", "none", "false"):
            return [{"match": self.match, "answer": "n"}]
        return [{"match": self.match, "answer": "y"}, {"match": r"Fixed atoms \(", "answer": text}]


class SmearField(Field):
    """The smearing width: "Custom value" in the width menu, then the number."""

    def rules(self, mode: str, value: Any) -> List[Dict[str, Any]]:
        return [{"match": r"Smearing width options", "choose": "Custom value"},
                {"match": r"Enter smearing width in Hartree", "answer": str(value)}]


class AbsoluteMuField(Field):
    """TRANSPORT's chemical potentials as absolute energies. opt2d3 asks them, with no default,
    only when the output has no trustworthy E_F (its one reader decides: d3_interactive's
    trusted_fermi_au), so the row is there only when the CLI asks it. Enter keeps nothing: the
    question is not a known one (known_questions), and unanswered the run stops and Setup asks
    for both energies, never a guessed -2..+2 eV. The JSON holds them in mu_range (min max step).
    The answer is typed once: a value the CLI does not take as a number is asked again, and that
    ask stops the run the same way."""
    no_default = True

    def __init__(self, *args, index: int = 0, **kw):
        super().__init__(*args, **kw)
        self.index = index

    def rules(self, mode: str, value: Any) -> List[Dict[str, Any]]:
        return [{**r, "once": True} for r in super().rules(mode, value)]


def _extpress_types() -> Tuple[str, ...]:
    """The optimization types the CLI asks the external pressure for (d12_constants.EXTPRESS_OPT_TYPES)."""
    try:
        from mace.codes.crystal.d12.d12_constants import EXTPRESS_OPT_TYPES
        return tuple(EXTPRESS_OPT_TYPES)
    except ImportError:
        return ()


ABSOLUTE_MU_FIELDS = ("transport_mu_min", "transport_mu_max")
ABSOLUTE_MU_REFUSAL = ("This output has no trustworthy Fermi energy, so mace opt2d3 asks for the chemical potentials "
                       "as absolute energies, which have no default: give both energies, Minimum μ and Maximum μ "
                       "(eV, absolute), as numbers")


def absolute_mu_unanswered(mode: str, calc: str, run: Dict[str, Any]) -> bool:
    """The run stopped at TRANSPORT's absolute μ (a question no answer was given for)."""
    qs = run.get("questions") or []
    if mode != "opt2d3" or calc != "TRANSPORT" or not run.get("error") or not qs or qs[-1].get("answer") is not None:
        return False
    q = Question(qs[-1])
    return any(_matches(FIELD[f], q) for f in ABSOLUTE_MU_FIELDS)


N, ADV, SYM = "N", "ADV", "SYM"
# id, label, section, kind, the question (regex on its text), JSON keys (display), gates, modes, calc types
FIELDS: List[Field] = [
    # cif2d12's calculation type is a question too (the other modes take it as --calc-type / -t)
    # the deck's dimensionality (plan E10): CRYSTAL, SLAB, POLYMER or MOLECULE; a molecule, slab or polymer is
    # oriented first (structures.standardize_for_dim), so the CLI's coordinate writer gets the cell it handles
    Field("dimensionality", "Dimensionality", "Structure", "menu", r"Select system dimensionality", ["dimensionality"], [N],
          ("cif2d12",), hint="3D (bulk), 2D (slab, vacuum along z), 1D (polymer, chain along x) or 0D (molecule)"),
    Field("calc_type", "Calculation", "Calculation", "menu", r"Select calculation type", ["calculation_type"], [N], ("cif2d12",)),
    Field("symmetry", "Symmetry handling", "Structure", "menu", r"Select symmetry handling", ["symmetry_handling"], [N, SYM],
          ("cif2d12",), hint="CIF keeps the file's space group; SPGLIB finds it; P1 writes every atom"),
    Field("opt_type", "Optimization type", "Optimization", "menu", r"Select optimization type", ["optimization_type", "optimization_settings.type"], [N],
          calcs=("OPT",)),
    Field("opt_convergence", "Convergence", "Optimization", "menu", r"Select convergence level", ["optimization_settings.convergence"], [N],
          calcs=("OPT",)),
    # EXTPRESS (CRY-KW1), QE's Target pressure: one value in GPa, 0 = none (the CLI's question, asked for the types
    # that move the cell); a follow-up's default is the parent's pressure
    Field("target_pressure", "Target pressure", "Optimization", "value", r"Target pressure \(GPa, 0 = none\) \[",
          ["optimization_settings.external_pressure.pressure"], [N], calcs=("OPT",), unit="GPa",
          hint="0 = none; written as hartree/bohr³ (EXTPRESS)"),
    # FRAGMENT (CRY-KW1, round 74 K1), QE's Fixed atoms: the deck's 1-based atoms, asked for ATOMONLY and FULLOPTG
    FixedAtomsField("fixed_atoms", "Fixed atoms", "Optimization", "value", r"Keep some atoms fixed \(FRAGMENT\)\?",
                    ["optimization_settings.fixed_atoms"], [N], calcs=("OPT",),
                    hint="the deck's atom numbers, e.g. 1 3-5; fixing an atom fixes its symmetry copies · CRYSTAL: FRAGMENT"),
    Field("freq_template", "Template", "Frequencies", "menu", r"Select template \([01]-8\)", ["freq_settings.template"], [N],
          calcs=("FREQ",)),
    Field("numderiv", "Numerical derivatives", "Frequencies", "menu", r"Numerical derivative method|Select method \(0-2\) \[", ["freq_settings.numderiv"], [N],
          calcs=("FREQ",), hint="1: forward difference (faster); 2: central difference (more accurate); the default writes no keyword, "
               "or 2 for a molecule written in its point group · CRYSTAL: NUMDERIV"),
    Field("ir", "IR intensities", "Frequencies", "yesno", r"Calculate IR intensities\?", ["freq_settings.intensities"], [N], calcs=("FREQ",)),
    # "High-symmetry points only" phonons: the supercell (rounds 27, 28; decision 58)
    SupercellField("phonon_supercell", "Phonon supercell", "Frequencies", "value", r"Supercell \[auto: the smallest",
                   ["freq_settings.scelphono"], [N], calcs=("FREQ",),
                   hint="auto: the smallest that makes the path's points exact; 1 1 1: Γ only · CRYSTAL: SCELPHONO"),
    Field("method", "Method type", "Method", "menu", r"Select method type", ["method", "method_type"], [N]),
    FunctionalField("functional", "Functional", "Method", "menu", r"Select [\w/ -]*functional \(default", ["dft_functional", "functional"], [N]),
    Field("dispersion", "Dispersion correction", "Method", "yesno", r"Add D3 dispersion correction", ["dispersion", "use_dispersion"], [N]),
    # the D3 form (CRY-KW1): QE's five D3/D2 names and labels, asked past the advanced gate when D3 is on
    Field("dispersion_form", "D3 form", "Method", "menu", r"Select dispersion form", ["dispersion_form"], [N, ADV],
          hint="D3(BJ) is the -D3 keyword; the others a DFTD3 block (VERSION 3: zero damping, 2: D2; ABC: three-body)"),
    # the gCP correction (CRY-KW1, K3 (a)): None or GCPAUTO, the second grayed with the reason where CRYSTAL23 has no parameters
    Field("gcp", "gCP correction", "Method", "menu", r"Select gCP correction", ["gcp"], [N, ADV],
          hint="GCPAUTO: CRYSTAL's basis-set superposition correction, for the basis sets its table lists (manual p. 155)"),
    Field("basis_keep", "Parent's basis set", "Method", "yesno", r"Keep the basis set from the original D12\?", ["use_original_external_basis"], [N],
          ("opt2d12",)),
    Field("basis_type", "Basis set type", "Method", "menu", r"Select basis set type", ["basis_set_type"], [], ("cif2d12",)),
    BasisField("basis_set", "Basis set", "Method", "menu", r"Select (internal|external) basis set", ["basis_set"], [],
               ("cif2d12", "opt2d12"), hint="internal or external follows from the set; a follow-up keeps its parent's"),
    Field("spin", "Spin polarized", "Method", "yesno", r"Use spin-polarized calculation\?", ["spin_polarized", "is_spin_polarized"], [N, ADV]),
    Field("dft_grid", "DFT grid", "k-points and SCF", "menu", r"Select integration grid", ["dft_grid"], [N],
          hint="CRYSTAL's choice writes no grid keyword: XLGRID; XXXLGRID for mGGA, HUGEGRID for SCAN"),
    Field("tolerance", "SCF tolerances", "k-points and SCF", "menu", r"Select (tolerance level|SCF convergence level)", ["tolerances.TOLINTEG"], [N]),
    # mace convert's k-point mesh (CRY-KW1), periodic systems only: auto (MACE's mesh from the cell) or a mesh, the key
    # opt2d12's k-point mesh row writes (k_points_for_all_files)
    Field("k_mesh", "k-point mesh", "k-points and SCF", "value", r"k-point mesh \(SHRINK\): auto", ["k_points_for_all_files"],
          [N], ("cif2d12",), hint="Custom: IS ISP (8 16), IS1 IS2 IS3 per axis or n · CRYSTAL: SHRINK (required input)"),
    Field("maxcycle", "SCF max cycles", "k-points and SCF", "value", r"(^|\n)MAXCYCLE \[", ["maxcycle", "scf_maxcycle"], [N, ADV]),
    Field("fmixing", "Fock mixing", "k-points and SCF", "value", r"(^|\n)FMIXING \[", ["fmixing"], [N, ADV], unit="%",
          hint="share of the previous cycle's Fock matrix mixed into the next · CRYSTAL: FMIXING"),
    Field("smearing", "Fermi smearing", "k-points and SCF", "yesno", r"Use Fermi smearing\?", ["use_smearing"], [N, ADV]),
    SmearField("smear_width", "Smearing width", "k-points and SCF", "value", r"Smearing width options|Enter smearing width",
               ["smearing_width"], [N, ADV], unit="Ha"),
    # the other SCF records, asked by both (FIX-W20 T4, audit P1): opt2d12's "modify settings" questions, and mace
    # convert's past "use these default advanced settings?" (No): the mixing method, LEVSHIFT, SPINLOCK
    Field("scf_method", "SCF mixing", "k-points and SCF", "menu", r"SCF method:\s.*Select method \(1-2\)",
          ["scf_settings.method", "scf_method"], [N, ADV], ("cif2d12", "opt2d12"), hint="DIIS, or Broyden for a difficult SCF"),
    Field("levshift", "Level shifting", "k-points and SCF", "yesno", r"Use level shifting",
          ["scf_settings.levshift"], [N, ADV], ("cif2d12", "opt2d12"),
          hint="raises the empty levels for a difficult SCF · CRYSTAL: LEVSHIFT"),
    Field("levshift_values", "Level shift and lock", "k-points and SCF", "value", r"LEVSHIFT ISHIFT ILOCK \[",
          ["scf_settings.levshift"], [N, ADV], ("cif2d12", "opt2d12"),
          hint="the shift in 0.1 Ha, then 1 to lock it (0: release) · CRYSTAL: LEVSHIFT ISHIFT ILOCK"),
    Field("spinlock", "Locked spin (nα-nβ)", "k-points and SCF", "value", r"SPINLOCK value",
          ["spinlock"], [N, ADV], ("cif2d12", "opt2d12"), hint="0: the spin state is optimized; a number holds nα-nβ · CRYSTAL: SPINLOCK"),
    # PPAN, written as answered by cif2d12 and opt2d12 (D58-ppan); the CLI's default (Enter) is Yes for a new deck and
    # the parent deck's for a follow-up (a parent deck without PPAN: No)
    Field("ppan", "Mulliken populations", "k-points and SCF", "yesno", r"Enable PPAN",
          ["scf_settings.ppan"], [N, ADV], hint="population analysis in the output; No leaves it out · CRYSTAL: PPAN"),
    # direct SCF (D58-S4): asked after HISTDIIS by both; No writes NODIRECT (CRYSTAL23's direct SCF is on by default)
    Field("scf_direct", "Direct SCF", "k-points and SCF", "yesno", r"Direct SCF \(SCFDIR\)\?",
          ["scf_settings.scf_direct"], [N, ADV],
          hint="the integrals computed at each SCF cycle; No writes NODIRECT · CRYSTAL: SCFDIR"),
    # opt2d12's restart from the parent's density matrix (CRY-KW1): asked when the parent left a .f9 and the spin
    # treatment stays; Yes copies the .f9 beside the deck as <deck>.f20
    Field("guessp_restart", "Restart from parent density (GUESSP)", "k-points and SCF", "yesno",
          r"Restart from parent density \(GUESSP\)\?", ["guessp_restart"], [N], ("opt2d12",),
          hint="the parent's .f9, copied beside the deck as .f20 · CRYSTAL: GUESSP"),
    # opt2d3
    Field("band_path", "Band path", "BAND", "menu", r"Band path definition", ["path_method"], [], ("opt2d3",), ("BAND",)),
    Field("band_format", "Path format", "BAND", "menu", r"Band path format", ["path_method"], [], ("opt2d3",), ("BAND",)),
    Field("n_points", "k-points along the path", "BAND", "value", r"Total number of k-points along path", ["n_points"], [],
          ("opt2d3",), ("BAND",), hint="the total over every segment of the path · CRYSTAL: NSUB"),
    Field("band_range", "Bands", "BAND", "menu", r"Band range selection", ["bands"], [], ("opt2d3",), ("BAND",)),
    Field("doss_projection", "Projections", "DOSS", "menu", r"DOS projection type", ["projection_type"], [], ("opt2d3",), ("DOSS",)),
    Field("doss_range", "Energy range", "DOSS", "menu", r"Energy/band range", ["energy_range"], [], ("opt2d3",), ("DOSS",)),
    Field("doss_resolution", "Resolution", "DOSS", "menu", r"Select energy resolution", ["energy_resolution"], [],
          ("opt2d3",), ("DOSS",), hint="the energy step of the DOS grid; each choice shows its points and step"),
    Field("doss_step", "Energy step", "DOSS", "value", r"DOS energy step \(eV\)", ["energy_step_ev"], [], ("opt2d3",), ("DOSS",),
          unit="eV"),
    Field("doss_points", "Energy points", "DOSS", "value", r"Number of energy points", ["n_points"], [], ("opt2d3",), ("DOSS",),
          hint="written as given, however coarse (a screening run)"),
    # offered when a step over every band needs more than 5000 points (and E_F is known): the one-click window
    Field("doss_window", "Window around the Fermi energy", "DOSS", "yesno", r"Use a window around E_F", ["energy_window"],
          [], ("opt2d3",), ("DOSS",),
          hint="above 5000 points: only the energies around the Fermi energy; No keeps every band"),
    Field("doss_window_lo", "Window below the Fermi energy", "DOSS", "value", r"Window below E_F \(eV\)", [], [], ("opt2d3",),
          ("DOSS",), unit="eV"),
    Field("doss_window_hi", "Window above the Fermi energy", "DOSS", "value", r"Window above E_F \(eV\)", [], [], ("opt2d3",),
          ("DOSS",), unit="eV"),
    # a 1D material's default instead of the window: its bands by index (CRYSTAL needs a window's bounds in gaps)
    Field("doss_band_index", "Bands by index", "DOSS", "yesno", r"by index instead\?", [], [],
          ("opt2d3",), ("DOSS",), hint="1D, above 5000 points: the bands near the Fermi energy by index; No keeps every band"),
    Field("doss_conduction_bands", "Conduction bands", "DOSS", "value",
          r"Conduction bands above the highest occupied band", ["conduction_bands"], [], ("opt2d3",), ("DOSS",),
          hint="how far the 1D bands by index reach above the highest occupied band"),
    Field("npol", "Polynomial order", "DOSS", "value", r"NPOL value", ["npol"], [], ("opt2d3",), ("DOSS",),
          hint="Legendre expansion order of the projected DOS (10-18) · CRYSTAL: NPOL"),
    Field("transport_k", "k-point mesh", "TRANSPORT", "menu", r"Select k-point mesh", ["k_resolution"], [], ("opt2d3",),
          ("TRANSPORT",), hint="by k spacing; never coarser than the parent SCF's mesh · CRYSTAL: NEWK"),
    Field("transport_k_spacing", "k spacing", "TRANSPORT", "value", r"k-point spacing \(1/Å\)", ["k_spacing"], [],
          ("opt2d3",), ("TRANSPORT",), unit="1/Å"),
    Field("transport_is", "Shrinking factor", "TRANSPORT", "value", r"NEWK shrinking factor IS", ["newk_is"], [], ("opt2d3",),
          ("TRANSPORT",), hint="the mesh's divisions of each reciprocal vector · CRYSTAL: NEWK IS"),
    # asked only for an output with no trustworthy E_F, with no default (AbsoluteMuField)
    AbsoluteMuField("transport_mu_min", "Minimum μ (eV, absolute)", "TRANSPORT", "value", r"Minimum μ \(eV, absolute\)",
                    ["mu_range"], [], ("opt2d3",), ("TRANSPORT",), index=0,
                    hint="no trustworthy Fermi energy in this output: an absolute energy (eV), e.g. near a BAND run's VBM"),
    AbsoluteMuField("transport_mu_max", "Maximum μ (eV, absolute)", "TRANSPORT", "value", r"Maximum μ \(eV, absolute\)",
                    ["mu_range"], [], ("opt2d3",), ("TRANSPORT",), index=1,
                    hint="no trustworthy Fermi energy in this output: an absolute energy (eV)"),
    Field("orbitals_kmesh", "k points", "ORBITALS", "menu", r"Select k points \(1-4\)", ["kmesh"], [], ("opt2d3",),
          ("ORBITALS",), hint="every orbital at each k point of the mesh; complex k points (IS 3 and up): 1D only"),
    Field("orbitals_is", "Shrinking factor", "ORBITALS", "value", r"Shrinking factor IS \[", ["is"], [], ("opt2d3",),
          ("ORBITALS",), hint="the mesh's divisions of each reciprocal vector · CRYSTAL: NEWK IS"),
]


class AskedField(Field):
    """A row for one of the CLI's own questions that Setup used to answer with Enter (D58-UI1, CRY-SET1a): it
    answers the question by its prompt, as the CLI asks it, and shows the answer of the run (else the question's
    default). Its sub-questions (a Yes, a Custom choice) are rows of their own, shown once the run asks them."""
    from_answer = True


_D12 = ("cif2d12", "opt2d12")
_D3 = ("opt2d3",)
_FREQ = ("FREQ",)
_TRANSPORT = ("TRANSPORT",)
_CHARGE_POT = ("CHARGE", "POTENTIAL")
_COOP = ("COOP",)
_XFAC = ("XFAC",)
_SPOLBP = ("SPOLBP",)
# the types whose charge block asks Density (ask_args passes opt2d3's --density-question for them)
DENSITY_CALCS = ("CHARGE", "CHARGE+POTENTIAL")
_SCF_SEC, _OPT_SEC, _FREQ_SEC, _STRUCT_SEC = "k-points and SCF", "Optimization", "Frequencies", "Structure"
_CP_SEC = "CHARGE/POTENTIAL"
# CHARGE+POTENTIAL's two blocks, each drawn with the rows CHARGE and POTENTIAL have (U-025)
CHARGE_SEC, POTENTIAL_SEC = "Charge density", "Potential"
# (id, label, section, kind, the CLI's question, modes, calcs, gates, tier, default's source, help line). Tier: round
# 70's rule (a question the CLI asks on its main flow stays Basic; what it asks behind a gate or a non-default answer
# is Advanced; Symmetry handling's details Advanced, Q2) with AUD-CRY-TIERS §2's places. CHARGE+POTENTIAL keeps its
# per-block "Other questions" rows (the rows answer one block each: CHARGE, POTENTIAL).
CLI_ROWS = [
    # k-points and SCF: past the advanced gate (convert) or "modify settings" (opt2d12)
    ("histdiis", "SCF history", _SCF_SEC, "yesno", r"Use HISTDIIS", _D12, None, [N, ADV], "adv", "MACE",
     "DIIS keeps more cycles of history; No writes no record · CRYSTAL: HISTDIIS"),
    ("histdiis_size", "SCF history length", _SCF_SEC, "value", r"HISTDIIS size", _D12, None, [N, ADV], "adv", "MACE",
     "the SCF cycles DIIS keeps · CRYSTAL: HISTDIIS"),
    ("memory_sizes", "Integral buffer sizes", _SCF_SEC, "yesno", r"Modify memory settings", _D12, None, [N, ADV], "adv",
     "MACE", "No: 110000000 each above 5 atoms, none below · CRYSTAL: BIPOSIZE, EXCHSIZE"),
    ("biposize", "Coulomb buffer size", _SCF_SEC, "value", r"(^|\n)BIPOSIZE \[", _D12, None, [N, ADV], "adv", "MACE",
     "the bipolar expansion buffer · CRYSTAL: BIPOSIZE"),
    ("exchsize", "Exchange buffer size", _SCF_SEC, "value", r"(^|\n)EXCHSIZE \[", _D12, None, [N, ADV], "adv", "MACE",
     "the exchange integrals buffer · CRYSTAL: EXCHSIZE"),
    # the SCF tolerance's Custom choice (Basic, shown only after Custom, as QE's Custom…)
    ("tolinteg_custom", "Integral tolerances", _SCF_SEC, "value", r"Enter TOLINTEG values", _D12, None, [N], "basic",
     "MACE", "five whole numbers, larger is tighter · CRYSTAL: TOLINTEG"),
    ("toldee_custom", "SCF energy threshold", _SCF_SEC, "value", r"Enter TOLDEE value \(integer\)", _D12, None, [N],
     "basic", "MACE", "N for 10⁻ᴺ Ha between SCF cycles · CRYSTAL: TOLDEE"),
    # Optimization: Convergence 4 (Custom…) is Basic; MAXTRADIUS is asked past it
    ("opt_toldeg", "Gradient threshold", _OPT_SEC, "value", r"Custom convergence criteria:.*Enter TOLDEG", _D12, ("OPT",),
     [N], "basic", "MACE", "RMS of the gradient, hartree/bohr · CRYSTAL: TOLDEG"),
    ("opt_toldex", "Displacement threshold", _OPT_SEC, "value", r"Enter TOLDEX \(", _D12, ("OPT",), [N], "basic", "MACE",
     "RMS of the displacement, bohr · CRYSTAL: TOLDEX"),
    ("opt_toldee", "Energy threshold", _OPT_SEC, "value", r"Enter TOLDEE \(energy difference", _D12, ("OPT",), [N],
     "basic", "MACE", "N for 10⁻ᴺ Ha between steps · CRYSTAL: TOLDEE (OPTGEOM)"),
    ("opt_maxcycle", "Optimization steps", _OPT_SEC, "value", r"Enter MAXCYCLE \(max optimization steps\)", _D12,
     ("OPT",), [N], "basic", "MACE", "the most optimization steps · CRYSTAL: MAXCYCLE (OPTGEOM)"),
    ("maxtradius_set", "Maximum step size", _OPT_SEC, "yesno", r"Set maximum step size \(MAXTRADIUS\)", _D12, ("OPT",),
     [N], "adv", "CRYSTAL default", "limits each optimization step · CRYSTAL: MAXTRADIUS"),
    ("maxtradius", "Maximum step", _OPT_SEC, "value", r"Enter MAXTRADIUS \(max displacement, default", _D12, ("OPT",),
     [N], "adv", "MACE", "the largest displacement of a step, bohr · CRYSTAL: MAXTRADIUS"),
    # Structure (convert): the symmetry details, past the symmetry gate (round 70 Q2: Advanced)
    ("atom_writing", "Atom writing", _STRUCT_SEC, "menu", r"Atom writing options", ("cif2d12",), None, [N, SYM], "adv",
     "MACE", "the asymmetric unit, or every atom of the cell"),
    ("validate_symmetry", "Validate symmetry operations", _STRUCT_SEC, "yesno", r"Validate symmetry operations\?",
     ("cif2d12",), None, [N, SYM], "adv", "MACE", "checks the space group's operations against the atoms"),
    ("trigonal_axes", "Trigonal axes", _STRUCT_SEC, "menu", r"Trigonal axes preference", ("cif2d12",), None, [N, SYM],
     "adv", "MACE", "hexagonal or rhombohedral axes for a rhombohedral space group"),
    ("nonstandard_setting", "Non-standard setting", _STRUCT_SEC, "menu", r"Non-standard setting", ("cif2d12",), None,
     [N, SYM], "adv", "MACE", "a CIF in another setting of its space group: written in the standard one, or refused"),
    ("cif_setting", "Setting the CIF's coordinates are in", _STRUCT_SEC, "value",
     r"Setting the CIF's coordinates are in \[", ("cif2d12",), None, [N, SYM], "adv", "MACE",
     "Read as…: a CIF without symmetry operators read in this setting (standard, cab, b2, origin1, …), not the one it names"),
    ("origin_choice", "Origin choice", _STRUCT_SEC, "menu", r"Select origin choice", ("cif2d12",), None, [N, SYM], "adv",
     "MACE", "the space group's origin setting · CRYSTAL: the space-group input's IFSO"),
    # a molecule or chain: the point or rod group its deck is written in (asked after the dimensionality, for
    # MOLECULE and POLYMER only)
    ("low_dim_symmetry", "Symmetry of the molecule or chain", _STRUCT_SEC, "menu",
     r"Symmetry of the (?:molecule|chain) \(default", ("cif2d12",), None, [N], "adv", "MACE",
     "the point or rod group MACE finds (unique atoms, on CRYSTAL's axes), none, or a named group"),
    ("point_group", "Point group", _STRUCT_SEC, "value", r"Point group number \(1-47\) \[", ("cif2d12",), None, [N],
     "adv", "CRYSTAL", "the molecule's point group, 1 to 47 · CRYSTAL: the MOLECULE record's IGR"),
    ("rod_group", "Rod group", _STRUCT_SEC, "value", r"Rod group number \(1-99\) \[", ("cif2d12",), None, [N],
     "adv", "CRYSTAL", "the chain's rod group, 1 to 99 · CRYSTAL: the POLYMER record's IGR"),
    # a chain in a rod group above 1 (asked after its frequency questions): its FREQ deck's group (freq_rod_group)
    ("freq_rod_group", "Symmetry of the frequency deck", _FREQ_SEC, "menu",
     r"Symmetry of the frequency deck \(default", _D12, _FREQ, [N], "adv", "MACE",
     "a chain in a rod group: rod group 1 with every atom (CRYSTAL23 gave wrong modes in rod groups with a screw "
     "axis), or the chain's rod group · CRYSTAL: the POLYMER record's IGR"),
    # Frequencies: the default template's own questions (Basic), then the template sub-questions (Advanced)
    ("freq_calc_type", "Frequency type", _FREQ_SEC, "menu", r"Frequency calculation type:.*Select type \(1-2\)",
     _D12, _FREQ, [N], "basic", "MACE", "harmonic frequencies, or anharmonic X-H stretches · CRYSTAL: FREQCALC, ANHARM"),
    ("ir_method", "IR intensity method", _FREQ_SEC, "menu", r"CPHF/CPKS.*Select method \(1-3\)", _D12, _FREQ, [N],
     "basic", "MACE", "Berry phase, Wannier functions or CPHF/CPKS · CRYSTAL: INTENS, INTPOL, INTLOC, INTCPHF"),
    ("freq_advanced", "Advanced frequency settings", _FREQ_SEC, "yesno", r"Configure advanced frequency settings\?", _D12,
     _FREQ, [N], "basic", "MACE", "Eckart conditions, anharmonicity, print level, mode following"),
    ("freq_modes", "Frequency modes", _FREQ_SEC, "menu", r"Frequency calculation modes:.*Select mode \(1-2\)", _D12, _FREQ,
     [N], "adv", "MACE", "Γ only, or the modes along a path · CRYSTAL: FREQCALC"),
    ("ir_spectrum", "IR spectrum", _FREQ_SEC, "yesno", r"Generate IR spectrum plot\?", _D12, _FREQ, [N], "adv", "MACE",
     "the broadened IR spectrum · CRYSTAL: IRSPEC"),
    ("raman_spectrum", "Raman spectrum", _FREQ_SEC, "yesno", r"Generate Raman spectrum plot\?", _D12, _FREQ, [N], "adv",
     "MACE", "the broadened Raman spectrum · CRYSTAL: RAMSPEC"),
    ("spectral_range", "Custom spectral range", _FREQ_SEC, "yesno", r"Customize spectral range\?", _D12, _FREQ, [N],
     "adv", "MACE", "the spectrum's frequency range · CRYSTAL: RANGE (IRSPEC, RAMSPEC)"),
    ("freq_min", "Minimum frequency", _FREQ_SEC, "value", r"Minimum frequency \(cm⁻¹\) \[", _D12, _FREQ, [N], "adv",
     "MACE", "cm⁻¹ · CRYSTAL: RANGE"),
    ("freq_max", "Maximum frequency", _FREQ_SEC, "value", r"Maximum frequency \(cm⁻¹\) \[", _D12, _FREQ, [N], "adv",
     "MACE", "cm⁻¹ · CRYSTAL: RANGE"),
    ("spectrum_step", "Spectrum step", _FREQ_SEC, "value", r"Spectrum step size \(cm⁻¹\) \[", _D12, _FREQ, [N], "adv",
     "CRYSTAL default", "cm⁻¹ · CRYSTAL: LENSTEP"),
    ("broadening", "Peak shape", _FREQ_SEC, "menu", r"Select broadening \(1-2\)", _D12, _FREQ, [N], "adv",
     "CRYSTAL default", "Lorentzian or Gaussian · CRYSTAL: GAUSS"),
    ("fwhm", "Peak width (FWHM)", _FREQ_SEC, "value", r"(Lorentzian|Gaussian) FWHM \(cm⁻¹\) \[", _D12, _FREQ, [N], "adv",
     "CRYSTAL default", "cm⁻¹ · CRYSTAL: DAMPFAC"),
    ("ramanexp", "Experimental Raman conditions", _FREQ_SEC, "yesno", r"Use RAMANEXP for experimental conditions\?",
     _D12, _FREQ, [N], "adv", "CRYSTAL default", "the laser wavelength and temperature · CRYSTAL: RAMANEXP"),
    ("laser_wavelength", "Laser wavelength", _FREQ_SEC, "value", r"Laser wavelength \(nm\) \[", _D12, _FREQ, [N], "adv",
     "MACE", "nm · CRYSTAL: RAMANEXP"),
    ("raman_temperature", "Raman temperature", _FREQ_SEC, "value", r"(^|\n)Temperature \(K\) \[", _D12, _FREQ, [N], "adv",
     "MACE", "K · CRYSTAL: RAMANEXP"),
    ("temperature_range", "Custom temperature range", _FREQ_SEC, "yesno", r"Customize temperature range\?", _D12, _FREQ,
     [N], "adv", "MACE", "the thermodynamics' temperatures · CRYSTAL: TEMPERAT"),
    ("temperature_points", "Temperature points", _FREQ_SEC, "value", r"Number of temperature points \[", _D12, _FREQ,
     [N], "adv", "MACE", "CRYSTAL: TEMPERAT"),
    ("temperature_min", "Minimum temperature", _FREQ_SEC, "value", r"Minimum temperature \(K\) \[", _D12, _FREQ, [N],
     "adv", "MACE", "K · CRYSTAL: TEMPERAT"),
    ("temperature_max", "Maximum temperature", _FREQ_SEC, "value", r"Maximum temperature \(K\) \[", _D12, _FREQ, [N],
     "adv", "MACE", "K · CRYSTAL: TEMPERAT"),
    ("supercell_custom", "Custom supercell", _FREQ_SEC, "yesno", r"Customize supercell size\?", _D12, _FREQ, [N], "adv",
     "MACE", "the phonon supercell's expansion · CRYSTAL: SCELPHONO"),
    ("supercell_n1", "Supercell N₁", _FREQ_SEC, "value", r"Supercell N₁ \[", _D12, _FREQ, [N], "adv", "MACE",
     "the expansion along a · CRYSTAL: SCELPHONO"),
    ("supercell_n2", "Supercell N₂", _FREQ_SEC, "value", r"Supercell N₂ \[", _D12, _FREQ, [N], "adv", "MACE",
     "the expansion along b · CRYSTAL: SCELPHONO"),
    ("supercell_n3", "Supercell N₃", _FREQ_SEC, "value", r"Supercell N₃ \[", _D12, _FREQ, [N], "adv", "MACE",
     "the expansion along c · CRYSTAL: SCELPHONO"),
    ("supercell_method", "Supercell method", _FREQ_SEC, "menu", r"Select supercell method \(1-3\)", _D12, _FREQ, [N],
     "adv", "MACE", "a diagonal or a full expansion matrix · CRYSTAL: SCELPHONO"),
    ("expansion_x", "Expansion along x", _FREQ_SEC, "value", r"Expansion in x \[", _D12, _FREQ, [N], "adv", "MACE",
     "CRYSTAL: SCELPHONO"),
    ("expansion_y", "Expansion along y", _FREQ_SEC, "value", r"Expansion in y \[", _D12, _FREQ, [N], "adv", "MACE",
     "CRYSTAL: SCELPHONO"),
    ("expansion_z", "Expansion along z", _FREQ_SEC, "value", r"Expansion in z \[", _D12, _FREQ, [N], "adv", "MACE",
     "CRYSTAL: SCELPHONO"),
    ("interphess", "Fourier interpolation", _FREQ_SEC, "yesno", r"Use Fourier interpolation \(INTERPHESS\)\?", _D12, _FREQ,
     [N], "adv", "MACE", "interpolates the Hessian to a finer mesh · CRYSTAL: INTERPHESS"),
    ("interphess_l1", "Interpolation L₁", _FREQ_SEC, "value", r"L1 expansion factor \[", _D12, _FREQ, [N], "adv", "MACE",
     "CRYSTAL: INTERPHESS"),
    ("interphess_l2", "Interpolation L₂", _FREQ_SEC, "value", r"L2 expansion factor \[", _D12, _FREQ, [N], "adv", "MACE",
     "CRYSTAL: INTERPHESS"),
    ("interphess_l3", "Interpolation L₃", _FREQ_SEC, "value", r"L3 expansion factor \[", _D12, _FREQ, [N], "adv", "MACE",
     "CRYSTAL: INTERPHESS"),
    ("interphess_print", "Interpolation print level", _FREQ_SEC, "value", r"(^|\n)Print level \(0-2\) \[", _D12, _FREQ,
     [N], "adv", "MACE", "0-2 · CRYSTAL: INTERPHESS"),
    ("polar", "Polar material", _FREQ_SEC, "yesno", r"Is this a polar material", _D12, _FREQ, [N], "adv", "MACE",
     "the Wang correction of the LO-TO splitting · CRYSTAL: WANG"),
    ("phonon_bands", "Phonon band structure", _FREQ_SEC, "yesno", r"Calculate phonon band structure\?", _D12, _FREQ, [N],
     "adv", "MACE", "CRYSTAL: PHONBAND"),
    ("phonon_points", "Path points", _FREQ_SEC, "menu", r"High-symmetry points only.*Select type \(1-2\)", _D12, _FREQ,
     [N], "adv", "MACE", "the high-symmetry points only, or the full path"),
    ("phonon_path_method", "Path method", _FREQ_SEC, "menu", r"Select path method \(1-4\)", _D12, _FREQ, [N], "adv",
     "MACE", "how the phonon band path is defined"),
    ("phonon_band_path", "Band path", _FREQ_SEC, "menu", r"Band path definition:.*Select method \(1-4\)", _D12, _FREQ, [N],
     "adv", "MACE", "how the phonon band path is defined"),
    ("phonon_path_format", "Path format", _FREQ_SEC, "menu", r"Automatic path format:.*Select format \(1-4\)", _D12, _FREQ,
     [N], "adv", "MACE", "the automatic path's labels or coordinates"),
    ("phonon_crystal_system", "Crystal system", _FREQ_SEC, "menu", r"Select system \(0-6\) \[", _D12, _FREQ, [N], "adv",
     "MACE", "the path template's crystal system"),
    # 2 to 4 templates (d12_calc_freq.BAND_TEMPLATES); X: the count as the tests' prompt scan writes it. Never the
    # frequency template menu, "(0-8)" after a frequency run
    ("phonon_path_template", "Path template", _FREQ_SEC, "menu", r"Select template \(0-[2-4X]\) \[", _D12, _FREQ, [N],
     "adv", "MACE", "the crystal system's path"),
    ("phonon_mixed_segments", "Mixed path segments", _FREQ_SEC, "yesno", r"Use mixed label/coordinate segments\?", _D12,
     _FREQ, [N], "adv", "MACE", "labels and coordinates in one path"),
    ("phonon_k_density", "Custom path density", _FREQ_SEC, "yesno", r"Customize k-point density\?", _D12, _FREQ, [N],
     "adv", "MACE", "the path's shrink factor and points per segment"),
    ("phonon_shrink", "Path shrink factor", _FREQ_SEC, "value", r"Shrink factor for k-points \[", _D12, _FREQ, [N], "adv",
     "MACE", "CRYSTAL: PHONBAND"),
    ("phonon_segment_points", "Points per segment", _FREQ_SEC, "value", r"Points per band segment \[", _D12, _FREQ, [N],
     "adv", "MACE", "CRYSTAL: PHONBAND"),
    ("phonon_dos", "Phonon density of states", _FREQ_SEC, "yesno", r"Calculate phonon density of states\?", _D12, _FREQ,
     [N], "adv", "MACE", "CRYSTAL: PDOS"),
    ("phonon_dos_type", "Phonon DOS type", _FREQ_SEC, "menu", r"Select DOS calculation type:.*Select type \(1-2\)", _D12,
     _FREQ, [N], "adv", "MACE", "CRYSTAL: PDOS"),
    ("phonon_dos_max", "Phonon DOS maximum", _FREQ_SEC, "value", r"Maximum frequency for DOS", _D12, _FREQ, [N], "adv",
     "MACE", "cm⁻¹ · CRYSTAL: PDOS"),
    ("phonon_dos_bins", "Phonon DOS bins", _FREQ_SEC, "value", r"Number of DOS bins", _D12, _FREQ, [N], "adv", "MACE",
     "CRYSTAL: PDOS"),
    ("phonon_dos_projected", "Atom-projected phonon DOS", _FREQ_SEC, "yesno", r"Calculate atom-projected DOS\?", _D12,
     _FREQ, [N], "adv", "MACE", "CRYSTAL: PDOS"),
    ("ins", "Neutron scattering spectrum", _FREQ_SEC, "yesno", r"Inelastic Neutron Scattering\) spectrum\?", _D12, _FREQ,
     [N], "adv", "MACE", "the inelastic neutron scattering spectrum · CRYSTAL: INS"),
    ("ins_max", "INS maximum frequency", _FREQ_SEC, "value", r"Maximum frequency for INS", _D12, _FREQ, [N], "adv", "MACE",
     "cm⁻¹ · CRYSTAL: INS"),
    ("ins_bins", "INS bins", _FREQ_SEC, "value", r"Number of INS bins", _D12, _FREQ, [N], "adv", "MACE", "CRYSTAL: INS"),
    ("spectrum_bins", "Spectrum bins", _FREQ_SEC, "value", r"Number of spectrum bins", _D12, _FREQ, [N], "adv", "MACE",
     "CRYSTAL: INS"),
    ("ins_weighting", "Neutron weighting", _FREQ_SEC, "menu", r"Select neutron weighting \(0-2\)", _D12, _FREQ, [N], "adv",
     "MACE", "CRYSTAL: INS"),
    ("ins_type", "Coherent and incoherent", _FREQ_SEC, "menu", r"Both coherent and incoherent.*Select type \(0-2\)", _D12,
     _FREQ, [N], "adv", "MACE", "CRYSTAL: INS"),
    ("raman", "Raman intensities", _FREQ_SEC, "yesno", r"Calculate Raman intensities\?", _D12, _FREQ, [N], "adv", "MACE",
     "needs CPHF/CPKS · CRYSTAL: INTRAMAN"),
    ("relocal", "Relocalize at each geometry", _FREQ_SEC, "yesno", r"Relocalize at each displaced geometry \(RELOCAL\)\?",
     _D12, _FREQ, [N], "adv", "MACE", "Wannier functions at each displaced geometry · CRYSTAL: RELOCAL"),
    ("cphf_maxcycle", "CPHF iterations", _FREQ_SEC, "value", r"Maximum CPHF iterations \[", _D12, _FREQ, [N], "adv",
     "CRYSTAL default", "CRYSTAL: MAXCYCLE (CPHF)"),
    ("cphf_tolerance", "CPHF tolerance", _FREQ_SEC, "value", r"CPHF convergence tolerance \(10\^-x\) \[", _D12, _FREQ, [N],
     "adv", "CRYSTAL default", "N for 10⁻ᴺ · CRYSTAL: TOLALPHA"),
    ("thermo", "Thermodynamic properties", _FREQ_SEC, "yesno", r"Calculate thermodynamic properties\?", _D12, _FREQ, [N],
     "adv", "MACE", "CRYSTAL: TEMPERAT"),
    ("atom_projected_modes", "Atom-projected modes", _FREQ_SEC, "yesno", r"Calculate atom-projected vibrational modes\?",
     _D12, _FREQ, [N], "adv", "MACE", ""),
    ("zero_point_energy", "Zero-point energy", _FREQ_SEC, "yesno", r"Calculate zero-point energy\?", _D12, _FREQ, [N], "adv",
     "MACE", ""),
    ("mode_tracking", "Mode tracking", _FREQ_SEC, "yesno", r"Enable mode tracking", _D12, _FREQ, [N], "adv", "MACE", ""),
    ("freq_restart", "Restart", _FREQ_SEC, "yesno", r"Configure restart capability\?", _D12, _FREQ, [N], "adv", "MACE",
     "CRYSTAL: RESTART (FREQCALC)"),
    ("checkpoint_interval", "Checkpoint interval", _FREQ_SEC, "value", r"Checkpoint interval \(calculations\) \[", _D12,
     _FREQ, [N], "adv", "MACE", "displaced geometries between checkpoints"),
    ("parallel_displacements", "Parallel displacements", _FREQ_SEC, "yesno",
     r"Enable parallel displacement calculations\?", _D12, _FREQ, [N], "adv", "MACE", ""),
    ("eckart", "Eckart conditions", _FREQ_SEC, "yesno", r"Apply Eckart conditions", _D12, _FREQ, [N], "adv", "MACE",
     "removes the rotations and translations; No writes NOECKART · CRYSTAL: NOECKART"),
    ("anharmonic", "Anharmonic corrections", _FREQ_SEC, "yesno", r"Calculate anharmonic corrections\?", _D12, _FREQ, [N],
     "adv", "MACE", "CRYSTAL: ANHARM"),
    ("anharm_symmetry", "Move equivalent H atoms", _FREQ_SEC, "yesno",
     r"Maintain symmetry \(move all equivalent H atoms\)\?", _D12, _FREQ, [N], "adv", "MACE", "CRYSTAL: ANHARM"),
    ("anharm_grid", "Extended 26-point grid", _FREQ_SEC, "yesno", r"Use extended 26-point grid", _D12, _FREQ, [N], "adv",
     "MACE", "CRYSTAL: ANHARM"),
    ("isotopes", "Isotope effects", _FREQ_SEC, "yesno", r"Calculate isotope effects", _D12, _FREQ, [N], "adv", "MACE",
     "CRYSTAL: ISOTOPES"),
    ("freq_print", "Print level", _FREQ_SEC, "menu", r"Print level for frequency calculation:.*Select print level", _D12,
     _FREQ, [N], "adv", "MACE", "CRYSTAL: PRINT (FREQCALC)"),
    ("mode_following", "Mode following", _FREQ_SEC, "yesno", r"Enable mode following", _D12, _FREQ, [N], "adv", "MACE",
     "for nearly degenerate modes"),
    ("freq_symmetry", "Frequency symmetry", _FREQ_SEC, "menu", r"Symmetry handling:.*Select symmetry option \(1-3\)", _D12,
     _FREQ, [N], "adv", "MACE", "the symmetry the displacements keep"),
    # TRANSPORT's ranges (opt2d3; the k-point mesh stays Basic)
    ("transport_t_min", "Minimum temperature", "TRANSPORT", "value", r"Minimum temperature \(K\)", _D3, _TRANSPORT, [],
     "adv", "MACE", "CRYSTAL: TEMPERAT"),
    ("transport_t_max", "Maximum temperature", "TRANSPORT", "value", r"Maximum temperature \(K\)", _D3, _TRANSPORT, [],
     "adv", "MACE", "CRYSTAL: TEMPERAT"),
    ("transport_t_step", "Temperature step", "TRANSPORT", "value", r"Temperature step \(K\)", _D3, _TRANSPORT, [], "adv",
     "MACE", "CRYSTAL: TEMPERAT"),
    ("transport_mu_options", "Chemical potential range", "TRANSPORT", "menu", r"Chemical potential options:", _D3,
     _TRANSPORT, [], "adv", "MACE", "around the Fermi energy, or absolute energies · CRYSTAL: MURANGE"),
    ("transport_mu_lo", "Minimum μ", "TRANSPORT", "value", r"Minimum μ \(eV( below Fermi)?\)", _D3, _TRANSPORT, [], "adv",
     "MACE", "CRYSTAL: MURANGE"),
    ("transport_mu_hi", "Maximum μ", "TRANSPORT", "value", r"Maximum μ \(eV( above Fermi)?\)", _D3, _TRANSPORT, [], "adv",
     "MACE", "CRYSTAL: MURANGE"),
    ("transport_mu_step", "μ step", "TRANSPORT", "value", r"μ step \(eV\)", _D3, _TRANSPORT, [], "adv", "MACE",
     "CRYSTAL: MURANGE"),
    ("transport_e_min", "Minimum energy", "TRANSPORT", "value", r"Minimum energy \(eV\)", _D3, _TRANSPORT, [], "adv", "MACE",
     "the transport distribution's range · CRYSTAL: TDFRANGE"),
    ("transport_e_max", "Maximum energy", "TRANSPORT", "value", r"Maximum energy \(eV\)", _D3, _TRANSPORT, [], "adv", "MACE",
     "CRYSTAL: TDFRANGE"),
    ("transport_e_step", "Energy step", "TRANSPORT", "value", r"Energy step \(eV\)", _D3, _TRANSPORT, [], "adv", "MACE",
     "CRYSTAL: TDFRANGE"),
    ("transport_tau", "Relaxation time", "TRANSPORT", "value", r"Relaxation time \(fs\)", _D3, _TRANSPORT, [], "adv", "MACE",
     "τ · CRYSTAL: RELAXTIM"),
    ("transport_smearing", "Smearing", "TRANSPORT", "yesno", r"Use smearing for metallic systems\?", _D3, _TRANSPORT, [],
     "adv", "MACE", "CRYSTAL: SMEAR"),
    ("transport_smear_width", "Smearing width", "TRANSPORT", "value", r"Smearing width \(eV\)", _D3, _TRANSPORT, [], "adv",
     "MACE", "CRYSTAL: SMEAR"),
    ("transport_smear_type", "Smearing type", "TRANSPORT", "menu", r"Smearing type:.*Select type \(0-2\)", _D3,
     _TRANSPORT, [], "adv", "MACE", "CRYSTAL: SMEARTYP"),
    # CHARGE / POTENTIAL (opt2d3): the type and the grid Basic, the rest Advanced
    ("charge_type", "Charge density type", _CP_SEC, "menu", r"Charge density type:.*Select type \(1-2\)", _D3, _CHARGE_POT,
     [], "basic", "MACE", "a 3D grid or a 2D map · CRYSTAL: ECH3, ECHG"),
    ("potential_type", "Potential type", _CP_SEC, "menu", r"Potential calculation type:.*Select type \(1-3\)", _D3,
     _CHARGE_POT, [], "basic", "MACE", "a 3D grid, at points or a 2D map · CRYSTAL: POT3, POTC, POTM"),
    ("grid_points", "Grid points", _CP_SEC, "value", r"Number of grid points per direction", _D3, _CHARGE_POT, [], "basic",
     "MACE", "per direction · CRYSTAL: ECH3, POT3"),
    ("nonperiodic_range", "Non-periodic directions", _CP_SEC, "menu", r"define non-periodic directions:.*Select option \(1-2\)",
     _D3, _CHARGE_POT, [], "adv", "MACE", "by a scale factor or a range · CRYSTAL: SCALE, RANGE"),
    ("nonperiodic_scale", "Scale factor", _CP_SEC, "value", r"Scale factor for non-periodic directions", _D3, _CHARGE_POT,
     [], "adv", "MACE", "CRYSTAL: SCALE"),
    ("bipolar_tolerance", "Bipolar expansion tolerance", _CP_SEC, "value", r"Bipolar expansion tolerance", _D3,
     _CHARGE_POT, [], "adv", "MACE", "CRYSTAL: ITOL (POT3, POTC, POTM)"),
    ("potential_mode", "Calculation mode", _CP_SEC, "menu", r"Calculation mode:.*Select mode \(0, 2 or 3\)", _D3,
     _CHARGE_POT, [], "adv", "MACE", "CRYSTAL: ICA (POTC)"),
    ("derivative_order", "Derivative order", _CP_SEC, "menu", r"Derivative order:.*Select order \(0-1\)", _D3, _CHARGE_POT,
     [], "adv", "MACE", "0: the density (or the potential), 1: also its gradient · CRYSTAL: ECHG, POTM IDER"),
    ("charge_density", "Density", _CP_SEC, "menu", r"Select density \(1-2\)", _D3, ("CHARGE",), [], "adv",
     "MACE", "the SCF density, or its difference from the superposition of atomic densities (a second deck, "
             "<name>_charge_pato.d3) · CRYSTAL: PATO"),
    # COOP (opt2d3): the quantity and the interactions Basic, the range, the points and NPOL Advanced
    ("coop_quantity", "Quantity", "COOP", "menu", r"Select quantity \(1-3\)", _D3, _COOP, [], "basic", "MACE",
     "overlap populations (bond order), Hamiltonian populations (bond strength), or both in one run · CRYSTAL: "
     "COOP, COHP"),
    ("coop_interactions", "Interactions", "COOP", "menu", r"Select interactions \(1-3\)",
     _D3, _COOP, [], "basic", "MACE", "the pairs of atoms (or orbitals) whose populations are computed; the bonded "
                                      "pairs come from the parent's structure"),
    ("coop_list", "Interaction list", "COOP", "value", r"Interactions, separated by commas", _D3, _COOP, [], "basic",
     "MACE", "after Your own list: atoms (1-2), elements (C-H) or orbitals (1 s / 2 p), separated by commas; atoms are "
             "numbered in the output's basis-set order"),
    ("coop_range", "Energy range", "COOP", "menu", r"Select energy range \(1-2\)", _D3, _COOP, [], "adv",
     "MACE", "bands by index, or a window around the Fermi energy whose bounds lie in band gaps · CRYSTAL: INZB, IFNB or "
             "BMI, BMA"),
    ("coop_first_band", "First band", "COOP", "value", r"First band \[", _D3, _COOP, [], "adv", "MACE",
     "the lowest band of the range · CRYSTAL: INZB"),
    ("coop_last_band", "Last band", "COOP", "value", r"Last band \[", _D3, _COOP, [], "adv", "MACE",
     "the highest band of the range · CRYSTAL: IFNB"),
    ("coop_window_lo", "Window below the Fermi energy", "COOP", "value", r"Lower energy limit \(eV below Fermi\)", _D3, _COOP, [],
     "adv", "MACE", "eV · CRYSTAL: BMI (written in hartree)"),
    ("coop_window_hi", "Window above the Fermi energy", "COOP", "value", r"Upper energy limit \(eV above Fermi\)", _D3, _COOP, [],
     "adv", "MACE", "eV · CRYSTAL: BMA (written in hartree)"),
    ("coop_points", "Energy points", "COOP", "value", r"Number of energy points \(auto", _D3, _COOP, [], "adv", "MACE",
     "auto: one point per 0.02 eV, as DOSS · CRYSTAL: NPT"),
    ("coop_npol", "Polynomial order", "COOP", "value", r"Number of Legendre polynomials \(NPOL", _D3, _COOP, [], "adv",
     "MACE", "1 to 25 · CRYSTAL: NPOL"),
    # XFAC (opt2d3): the reflections and the wavelength Basic, the cell, B, the density and XRDSPEC Advanced
    ("xfac_reflections", "Reflections", "XFAC", "menu", r"Select reflections \(1-2\)", _D3, _XFAC, [], "basic", "MACE",
     "generated: every reflection of the pattern's 2θ range at the wavelength; or your own list · CRYSTAL: ISS"),
    ("xfac_list", "Reflection list", "XFAC", "value", r"Reflections h k l, separated by commas", _D3, _XFAC, [],
     "basic", "MACE", "after Your own list: h k l triples separated by commas (1 1 1, 2 2 0)"),
    ("xfac_wavelength", "Wavelength", "XFAC", "value", r"Wavelength \(CuKa", _D3, _XFAC, [], "basic", "MACE",
     "a source (CuKa, MoKa, CoKa, CrKa, FeKa, AgKa) or Å: the generated set and the pattern"),
    ("xfac_cell", "Miller indices", "XFAC", "menu", r"Miller indices refer to:.*Select cell \(1-2\)", _D3, _XFAC, [],
     "adv", "MACE", "the conventional cell (as the PXRD tab indexes) or the primitive cell · CRYSTAL: PC"),
    ("xfac_b", "Isotropic B", "XFAC", "value", r"Isotropic Debye-Waller B", _D3, _XFAC, [], "adv", "MACE",
     "Å²; 0: static factors · CRYSTAL: XRDSPEC's B"),
    ("xfac_density", "Density", "XFAC", "menu", r"Density:.*Select density \(1-2\)", _D3, _XFAC, [], "adv", "MACE",
     "the SCF density, or the superposition of atomic densities · CRYSTAL: PATO"),
    # SPOLBP (opt2d3): the reference structure Basic (a file of the served folder), the NEWK mesh Advanced
    ("spolbp_reference", "Reference structure", "SPOLBP", "value", r"Reference structure's output \(λ = 0\)", _D3,
     _SPOLBP, [], "basic", "MACE", "the λ = 0 structure's SCF output, a file of the served folder with its .f9 beside "
                                   "it: the same cell and settings (CRYSTAL23 manual p. 361)"),
    ("spolbp_mesh", "NEWK mesh", "SPOLBP", "menu", r"Select mesh \(1-2\)",
     _D3, _SPOLBP, [], "adv", "MACE", "the parents' SCF mesh (IS at least 4), or IS and ISP of your own · CRYSTAL: NEWK"),
    ("spolbp_newk", "IS ISP", "SPOLBP", "value", r"NEWK IS ISP \(IS at least 4\)", _D3, _SPOLBP, [], "adv", "MACE",
     "after Your own: IS ISP, the same for both POLARI runs (8 16)"),
    ("xfac_xrdspec", "CRYSTAL's XRD table", "XFAC", "yesno", r"Also write CRYSTAL's own XRD table", _D3, _XFAC, [],
     "adv", "MACE", "its intensities are 0 for a spin-polarized parent; MACE draws the pattern from the factors · "
                    "CRYSTAL: XRDSPEC"),
]
CLI_ADVANCED = tuple(r[0] for r in CLI_ROWS if r[8] == "adv")
# a row's unit beside its box, as the other rows have it (TRANSPORT's ranges; the CLI's questions name the same units)
CLI_UNITS = {"transport_t_min": "K", "transport_t_max": "K", "transport_t_step": "K", "transport_mu_lo": "eV",
             "transport_mu_hi": "eV", "transport_mu_step": "eV", "transport_e_min": "eV", "transport_e_max": "eV",
             "transport_e_step": "eV", "transport_tau": "fs", "transport_smear_width": "eV"}
FIELDS += [AskedField(i, label, sec, kind, match, [], gates, modes, calcs, unit=CLI_UNITS.get(i, ""), hint=hint)
           for i, label, sec, kind, match, modes, calcs, gates, _tier, _src, hint in CLI_ROWS]
FIELD = {f.id: f for f in FIELDS}
# where each row's default comes from, for its default line (contract R4, "Default 800 · MACE (CRYSTAL: 50)"; AUD-CRY-TIERS
# §1 from DEFAULTS_DEVIATIONS.md §4): "MACE" = the CLI's own default, with CRYSTAL23's where it differs; "CRYSTAL default"
# = the CLI writes nothing and CRYSTAL23 decides. Display only: the CLI's questions and defaults are untouched
DEFAULT_SOURCE: Dict[str, str] = {
    "method": "MACE (CRYSTAL: HF)", "dispersion": "MACE (CRYSTAL: none)", "spin": "MACE (CRYSTAL: restricted)",
    "dft_grid": "CRYSTAL default", "tolerance": "MACE (CRYSTAL: Loose)", "maxcycle": "MACE (CRYSTAL: 50)",
    "fmixing": "MACE (CRYSTAL: 0)", "smearing": "CRYSTAL default", "ppan": "MACE (CRYSTAL: No)",
    "scf_method": "CRYSTAL default", "levshift": "CRYSTAL default", "spinlock": "CRYSTAL default",
    "opt_type": "CRYSTAL default", "opt_convergence": "MACE (CRYSTAL: MAXCYCLE 100)", "numderiv": "CRYSTAL default",
    "ir": "CRYSTAL default", "k_mesh": "MACE", "target_pressure": "CRYSTAL default", "scf_direct": "CRYSTAL default",
    "guessp_restart": "CRYSTAL default", "dispersion_form": "CRYSTAL default", "gcp": "CRYSTAL default", "fixed_atoms": "CRYSTAL default",
}
DEFAULT_SOURCE.update({r[0]: r[9] for r in CLI_ROWS})
# How each field is set (spike S6): "cli" = by answering the CLI's question (a CLI run);
# "patch" = written into the JSON (no question sets it); "readonly" = the CLI ignores it.
DERIVED_BY_CLI: Dict[str, str] = {f.id: "cli" for f in FIELDS}
PATCH_FIELDS = {
    # opt2d12: one k-point mesh for the follow-up (the CLI's documented hand-written key)
    "k_points_for_all_files": {"modes": ("opt2d12",), "label": "k-point mesh", "section": "k-points and SCF",
                               "hint": "IS ISP (8 16), IS1 IS2 IS3 per axis, or auto (from the cell) · CRYSTAL: SHRINK"},
    # opt2d3 BAND: the edited k-path (Crystal_d3/d3_band_path.py), drawn by the k-path editor, not a form row
    "band_path": {"modes": ("opt2d3",), "label": "k-path", "section": "BAND", "kind": "kpath",
                  "hint": "written as band_path, the edited path opt2d3 computes (its own prompt writes the same key)"},
}
# A new MOLECULE or POLYMER deck's atoms across a cell boundary (the CLI's options keys "rejoin" and "rejoin_margin",
# its --rejoin and --rejoin-margin; no question sets them): rows of the Structure section, shown for those decks only
REJOIN_CHOICES = ("touching", "nearest", "off")
REJOIN_DECKS = ("MOLECULE", "POLYMER")
#: the Setup body's key of the CIF's folder whose folder file the rejoin rows read (RF456-R2-4): set by the server when
#: it stages a low-dimensional CIF; a tuple, so no page's JSON can send it
REJOIN_START = ("rejoin_start",)
PATCH_FIELDS["rejoin"] = {"modes": ("cif2d12",), "label": "Atoms across a cell boundary", "section": _STRUCT_SEC,
                          "choices": REJOIN_CHOICES, "default": "touching",
                          "hint": "touching = joined only when bonded or in contact across it, nearest = always "
                                  "joined, off = as the file places them · written as \"rejoin\" (--rejoin)"}
PATCH_FIELDS["rejoin_margin"] = {"modes": ("cif2d12",), "label": "Contact margin", "section": _STRUCT_SEC,
                                 "default": "2.5", "unit": "Å",
                                 "hint": "touching: in contact up to the two covalent radii plus this many Å · "
                                         "written as \"rejoin_margin\" (--rejoin-margin)"}
# Spin-orbit coupling (1.1.6): keys of the CLI's own settings file, as a user writes them
# (docs/cli.md, "Spin-orbit coupling (SOC) decks"; no CLI question sets them). The Setup
# panel shows them in its own section (kind "soc"), not as form rows.
SOC_KEYS = ("soc", "soc_ecp", "soc_basis", "soc_guess", "smear")
SOC_MODES = ("cif2d12", "opt2d12")
SOC_CALCS = ("SP",)
for _k, _label in zip(SOC_KEYS, ("Spin-orbit coupling", "Spin-orbit ECP", "Official SOC basis",
                                 "Starting guess", "SMEAR")):
    PATCH_FIELDS[_k] = {"modes": SOC_MODES, "label": _label, "section": "Spin-orbit coupling", "kind": "soc",
                        "hint": f'written as "{_k}" in the settings file, the key the CLI reads'}
DERIVED_BY_CLI.update({k: "patch" for k in PATCH_FIELDS})


def functional_category(name: str) -> Optional[str]:
    try:
        from mace.codes.crystal.d12 import d12_constants as C
    except ImportError:
        return None
    for cat in C.FUNCTIONAL_CATEGORIES.values():
        if name.upper() in (f.upper() for f in cat.get("functionals", [])):
            return cat["name"]
    return None


def calc_groups() -> Dict[str, Any]:
    """The calculation types of Setup and the Calculation menu, grouped and numbered as the CLI's
    menus, each with what the file in front needs (the workflow's prerequisites:
    mace.workflow.common.constants SETUP_CALC_GROUPS and setup_requirement)."""
    from mace.workflow.common import constants as WC
    groups = [{"key": key, "label": label, "cli": cli,
               "types": [{"calc": t, "n": n, "label": words, "needs": WC.setup_requirement(t)} for t, n, words in types]}
              for key, label, cli, types in WC.SETUP_CALC_GROUPS]
    run = " or ".join(WC.FINISHED_RUN_TYPES)
    return {"groups": groups, "needs": {"run": f"a finished {run} output (.out)",
                                        "structure": "a structure (CIF), a deck (.d12) or a CRYSTAL output (.out)"}}


def schema() -> Dict[str, Any]:
    """What the form offers beyond the questions: the functionals by
    category and the internal basis sets with the elements each covers,
    read from the CLI's modules (never GUI literals)."""
    from mace.codes.crystal.d12 import d12_constants as C
    cats = [{"key": k, "name": v["name"], "functionals": list(v.get("functionals", [])),
             "basis_requirements": dict(v.get("basis_requirements", {}))}
            for k, v in C.FUNCTIONAL_CATEGORIES.items()]
    cover = {k: list(v) for k, v in getattr(C, "VERIFIED_INTERNAL_BASIS_ELEMENTS", {}).items()}
    return {"modes": list(MODES), "calc_types": {k: list(v) for k, v in CALC_TYPES.items()},
            "calc_groups": calc_groups(), "default_calc": DEFAULT_CALC, "functional_categories": cats,
            "internal_basis_sets": list(C.INTERNAL_BASIS_SETS), "basis_coverage": cover,
            "fields": [{"id": f.id, "label": f.label, "section": f.section, "kind": f.kind, "modes": list(f.modes),
                        "calcs": list(f.calcs) if f.calcs else None, "unit": f.unit, "hint": f.hint,
                        "how": DERIVED_BY_CLI[f.id]} for f in FIELDS],
            "patch_fields": {k: {**v, "modes": list(v["modes"])} for k, v in PATCH_FIELDS.items()},
            "derived_by_cli": DERIVED_BY_CLI, "soc": soc_schema(), "cli_hash": clirun.cli_hash(),
            "charge_flags": charge_schema(), "charge_modes": list(CHARGE_MODES),
            "static_kpath": {"switch": STATIC_KPATH_SWITCH, "modes": list(STATIC_KPATH_MODES), "label": "Static k-path",
                             "hint": "Off: the path comes from SeeK-path (needs the seekpath package). On: MACE's "
                                     f"built-in path for this lattice. Command line: {STATIC_KPATH_SWITCH}"}}


def known_questions(mode: str) -> List[str]:
    """The questions Enter may answer on this mode's routes: the gates, every field's
    question (left at its default unless answered), the CLI's save-the-answers question
    and KNOWN_QUESTIONS. answer_driver stops at any question not on this list."""
    out = [g["match"] for g in GATES[mode].values()] + [r["match"] for r in DEFAULT_RULES[mode]]
    for f in FIELDS:
        # a question with no default (the absolute μ) is never answered with Enter: unanswered, it stops
        if mode in f.modes and not getattr(f, "no_default", False):
            out.append(f.match)
    magnetic = magnetic_order_question(mode)
    # each pattern once, where it first comes (answer_driver takes the first that matches)
    return list(dict.fromkeys(out + KNOWN_QUESTIONS[mode] + ([magnetic] if magnetic else [])))


# an "Other questions" row of a question asked more than once (CHARGE+POTENTIAL's charge and
# potential blocks): "q:<text>#<n>", the n-th time it is asked
_NTH_RE = re.compile(r"^q:(.+)#(\d+)$", re.S)

# "Other questions" keys a 1.1.6 workflow builder draft (builder_draft.json) or batch record (batch.json) can
# hold for a question whose text has changed since: (mode, calc type, old key) -> today's key. opt2d3's potential
# type gained POTM, so its question reads "Select type (1-3) [1]:" and CHARGE+POTENTIAL no longer asks one text
# twice: 1.1.6's "#2" (the potential block's) is the new question, its "#1" (the charge block's) the charge type.
RETIRED_QUESTION_KEYS = {
    ("opt2d3", "POTENTIAL", "q:Select type (1-2) [1]:"): "q:Select type (1-3) [1]:",
    ("opt2d3", "CHARGE+POTENTIAL", "q:Select type (1-2) [1]:#1"): "q:Select type (1-2) [1]:",
    ("opt2d3", "CHARGE+POTENTIAL", "q:Select type (1-2) [1]:#2"): "q:Select type (1-3) [1]:",
}


def retired_question_answers(mode: str, calc: str, answers: Dict[str, Any]) -> Dict[str, Any]:
    """``answers`` with each retired "Other questions" key under today's key (RETIRED_QUESTION_KEYS), in its
    place; an answer already under today's key wins."""
    if not any((mode, calc, k) in RETIRED_QUESTION_KEYS for k in answers):
        return answers
    out: Dict[str, Any] = OrderedDict()
    for k, v in answers.items():
        new = RETIRED_QUESTION_KEYS.get((mode, calc, k))
        if new is None:
            out[k] = v
        elif new not in answers:
            out[new] = v
    return out


def _q_answer(value: Any) -> Dict[str, Any]:
    """An "Other questions" row's answer: a menu row sends its option's name ("POTC"), which the CLI
    reads as a number ("Select type (1-2)"), so a name is typed as its menu line's number where the
    question shows one (or_choose); a number or a value question's answer is typed as it is."""
    text = str(value)
    if text.strip() and not re.fullmatch(r"\s*[-+]?[\d.eE+-]*\s*", text):
        return {"answer": text, "or_choose": True}
    return {"answer": text}


def answer_rules(mode: str, answers: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The answer script for these answers: the gates the fields need, then each field's answers."""
    gates, rules = [], []
    # the n-th ask of a repeated question: one rule per ask up to the last one answered, each used
    # once; an ask not answered here keeps its default (Enter)
    nth: Dict[str, Dict[int, Any]] = OrderedDict()
    for fid, value in answers.items():
        m = _NTH_RE.match(fid)
        if m:
            nth.setdefault(m.group(1), {})[int(m.group(2))] = value
    for q, by_n in nth.items():
        if mode in ("cif2d12", "opt2d12") and N not in gates:
            gates.append(N)
        for n in range(1, max(by_n) + 1):
            v = by_n.get(n, "")
            v = v if isinstance(v, dict) else _q_answer(v)
            rules.append({"match": re.escape(q), **{k: v[k] for k in ("answer", "choose", "or_choose") if k in v},
                          "once": True})
    # the Method type's answer before the functional's (a rule found first wins): a changed type is the one asked
    for fid, value in sorted(answers.items(), key=lambda kv: kv[0] != "method"):
        if _NTH_RE.match(fid):
            continue
        if fid.startswith("q:"):                         # a question no field names ("Other questions")
            q = str(fid[2:])
            gates_needed = [N] if mode in ("cif2d12", "opt2d12") else []
            for g in gates_needed:
                if g not in gates:
                    gates.append(g)
            v = value if isinstance(value, dict) else _q_answer(value)
            rules.append({"match": re.escape(q), **{k: v[k] for k in ("answer", "choose", "or_choose") if k in v}})
            continue
        f = FIELD.get(fid)
        if f is None or mode not in f.modes:
            raise SetupError(f"{fid!r} is not a {mode} setting")
        for g in f.gates_for(mode, value):
            if g not in gates:
                gates.append(g)
        if fid == "dimensionality":
            value = DIMENSIONALITY_SHOWN.get(str(value).upper(), value)
        rules += f.rules(mode, value)
    # the gates first (a rule found first wins), then the answers, then the defaults' own answers
    return [GATES[mode][g] for g in gates if g in GATES[mode]] + rules + DEFAULT_RULES[mode]


# ---------------------------------------------------------------- the CLI's JSON, kept as text
def dumps_like_cli(obj: Any) -> str:
    """json.dump(obj, f, indent=2) as every CLI saves its answers: no trailing newline."""
    return json.dumps(obj, indent=2)


def loads_ordered(text: str) -> Any:
    return json.loads(text, object_pairs_hook=OrderedDict)


def _cast_like(old: Any, value: Any) -> Any:
    """``value`` with the type the CLI's own value has (30.0 stays a float: 40 -> 40.0)."""
    if isinstance(old, bool):
        return value in (True, "true", "True", "y", "yes", 1, "1")
    if isinstance(old, float):
        return float(value)
    if isinstance(old, int):
        f = float(value)
        return int(f) if f.is_integer() else f
    if isinstance(old, list) and isinstance(value, str):
        return [int(x) if x.lstrip("-").isdigit() else x for x in value.split()]
    return value


def apply_patch(json_text: str, patch: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Write ``patch`` ({key: value}, a dotted key for a nested one) into the
    CLI's JSON text, each value cast to the type the key already has, keys
    in the CLI's order; an empty patch gives the same bytes back."""
    if not patch:
        return json_text, []
    obj = loads_ordered(json_text)
    target = obj["configuration"] if isinstance(obj, dict) and isinstance(obj.get("configuration"), dict) \
        and obj.get("type") == "d3_configuration" else obj
    changed = []
    for key, value in patch.items():
        parts = key.split(".")
        d = target
        for p in parts[:-1]:
            d = d.setdefault(p, OrderedDict())
        last = parts[-1]
        new = _cast_like(d[last], value) if last in d and d[last] is not None else value
        if value is None:
            if last in d:
                del d[last]
                changed.append(key)
            continue
        if d.get(last, object()) != new or type(d.get(last)) is not type(new):
            d[last] = new
            changed.append(key)
    return dumps_like_cli(obj), changed


def json_value(obj: Any, key: str) -> Any:
    d = obj.get("configuration", obj) if isinstance(obj, dict) and obj.get("type") == "d3_configuration" else obj
    for p in key.split("."):
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def validate(mode: str, json_text: str) -> List[str]:
    """Problems that stop the CLI from reading this JSON (empty = fine)."""
    try:
        data = json.loads(json_text)
    except json.JSONDecodeError as exc:
        return [f"not valid JSON: {exc}"]
    if not isinstance(data, dict):
        return ["the settings file must be a JSON object"]
    if mode == "opt2d3":
        try:
            from mace.codes.crystal.d3 import d3_config
        except ImportError:
            return []
        conf = data.get("configuration", data)
        ok, errors = d3_config.validate_d3_config(conf) if isinstance(conf, dict) else (False, ["no configuration"])
        return [] if ok else list(errors)
    from . import decks
    return decks.validate(mode, data)


# ---------------------------------------------------------------- the transcript -> the form
_OPTION = re.compile(r"^\s*(\d+)\s*[:.)]\s*(\S.*?)\s*$", re.M)
_DEFAULT = re.compile(r"\(default:\s*([^)]*)\)|\[(?:[01]-\d+,\s*)?default=([^\]]*)\]|\[([^\]]*)\]\s*:?\s*$", re.I)


def question_options(text: str) -> List[Dict[str, str]]:
    """The menu lines of a question: the last block of numbered lines."""
    blocks, cur, last_end = [], [], -1
    for m in _OPTION.finditer(text):
        if cur and text.count("\n", last_end, m.start()) > 4:
            blocks.append(cur)
            cur = []
        cur.append(m)
        last_end = m.end()
    if cur:
        blocks.append(cur)
    if not blocks:
        return []
    # the block printed last is the one the answer picks from (a menu can be described first, then listed)
    best = blocks[-1]
    out, seen = [], set()
    for m in best:
        num, body = m.group(1), m.group(2)
        if num in seen:
            continue
        seen.add(num)
        head = re.split(r"\s+[-–]\s+", body, maxsplit=1)[0].strip()
        out.append({"num": num, "head": head, "text": body})
    return out


def question_default(text: str, prompt: str) -> Optional[str]:
    """The default the question shows: "(default: 7)", "[1-4, default=1]", "[800]", "[Y/n]";
    on the prompt line, else on the last line that shows one ("Select ... (default: 1):" then a
    menu, then "Enter your choice:")."""
    lines = [x.strip() for x in (text.strip().splitlines() + [prompt or ""]) if x.strip()]
    m = None
    for line in reversed(lines):
        for m2 in _DEFAULT.finditer(line):
            m = m2
        if m:
            tail = line
            break
    if not m:
        return None
    v = next((g for g in m.groups() if g is not None), "").strip()
    if v.upper() == "Y/N":
        return "y" if "[Y/n]" in tail else "n"
    return v


_NO_MENU_LINE = re.compile(r"^no menu line '<n>: (.*)' for the question matching (['\"])(.*)\2$", re.S)


def driver_error(error: str) -> str:
    """The answer driver's stop in words a user can act on: a menu without the answer names the setting by its label
    ("its SCF tolerances menu has no Loose"), never the question's regular expression."""
    m = _NO_MENU_LINE.match(str(error or ""))
    if not m:
        return str(error)
    f = next((x for x in FIELDS if x.match == m.group(3)), None)
    return f"its {f.label} menu has no {m.group(1)}" if f else f"its menu has no {m.group(1)}"


def unoffered_answers(calc: str, answers: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The SCF tolerances level that this calculation type's menu does not offer (``d12_constants.scf_levels``, the
    CLI's own table: FREQ offers no Loose), kept from another calculation type: ``[{"id", "label", "value"}]``. Only a
    preset's name counts (a follow-up's "keep the parent's" options are its own); any other answer a menu lacks is
    still the driver's stop (a changed CLI menu is reported, never guessed)."""
    value = answers.get("tolerance")
    if value is None or isinstance(value, dict) or str(value).strip() == "":
        return []
    try:
        from mace.codes.crystal.d12 import d12_constants as C
    except ImportError:
        return []
    names = {p["name"].lower(): lv for lv, p in C.SCF_TOLERANCE_PRESETS.items()}
    level = names.get(str(value).strip().lower())
    if level is None or level in C.scf_levels(calc):
        return []
    return [{"id": "tolerance", "label": FIELD["tolerance"].label, "value": str(value)}]


class Question:
    def __init__(self, raw: Dict[str, Any]):
        self.text = raw.get("question") or ""
        self.prompt = (raw.get("prompt") or "").strip()
        self.answer = raw.get("answer")
        self.options = question_options(self.text)
        self.default = question_default(self.text, self.prompt)
        lines = [x for x in self.text.strip().splitlines() if x.strip()]
        self.last = lines[-1].strip() if lines else self.prompt


def _matches(field: Field, q: Question) -> bool:
    return bool(field.re.search(q.text))


def _basis_dir_option(options: List[Dict[str, str]], want: str) -> Optional[Dict[str, str]]:
    """The menu line of an external basis directory the JSON names: the same
    path, or the same bundled family (a bare family name, or another
    checkout's path to it), so a path from another machine still reads as
    "TZVP-REV2" and not as its whole directory. The CLI's menu names each
    bundled family by its library name (basis_library.FAMILY_LABELS); a menu
    that listed the directories ("<name> - <path>") is read by the path."""
    try:
        from mace.codes.crystal.d12 import basis_library as BL
    except ImportError:
        BL = None
    norm = want.rstrip("/")
    fam = BL.bundled_family_for(want) if BL else None
    for o in options:
        detail = o["text"].split(" - ", 1)[-1].strip()
        if detail.rstrip("/") == norm:
            return o
        if fam and BL.bundled_family_for(detail) == fam:
            return o
    label = BL.FAMILY_LABELS.get(fam) if fam else None
    return next((o for o in options if label and o["head"] == label), None)


def _short_value(val: Any) -> str:
    """A value as a form row shows it: a directory path cut to its last folders (the row's tooltip has all of it)."""
    text = str(val)
    if "/" in text and len(text) > 40:
        try:
            from mace.codes.crystal.d12 import basis_library as BL
            return BL.display_name(text)
        except ImportError:
            return text
    return text


def _value_label(field: Field, q: Optional[Question], obj: Any, answer: bool = True) -> Tuple[Any, Optional[str]]:
    """The field's value now (from the JSON when it holds it) and the menu head it shows as. ``answer``: a CLI_ROWS
    row shows the run's answer (False for its default line)."""
    val = None
    for k in field.keys:
        val = json_value(obj, k) if obj is not None else None
        if val is not None:
            break
    if field.id in ("doss_window", "doss_band_index") and obj is not None and (
            json_value(obj, "all_bands") or json_value(obj, "all_bands_confirmed")):
        return False, "No"                          # the window's opt-out (opt2d3's No, --doss-window all)
    if val is None and answer and getattr(field, "from_answer", False) and q is not None and str(q.answer or "").strip():
        val = str(q.answer).strip()                 # a CLI_ROWS row: the run's answer to its question
        if field.kind == "yesno":
            val = val.lower().startswith("y")
    if field.kind == "yesno":
        if isinstance(val, (list, tuple)):          # a record's values (LEVSHIFT's ISHIFT ILOCK): there is one
            val = bool(val)
        if isinstance(val, bool):
            return val, "Yes" if val else "No"
        if q is not None and q.default in ("y", "n"):
            return q.default == "y", "Yes" if q.default == "y" else "No"
        return val, None
    if field.kind == "value":
        if isinstance(val, (list, tuple)) and getattr(field, "index", None) is not None:
            val = val[field.index] if len(val) > field.index else None     # one value of a range (mu_range)
        if isinstance(val, (list, tuple)):          # a record's values, as the CLI asks for them ("5 1")
            val = " ".join(str(x) for x in val)
        if val is None and q is not None:
            val = q.default
        return val, None if val is None else str(val)
    # a menu: the option the JSON's value names, else the question's default
    if q is not None and q.options:
        want = str(val).strip() if val is not None else None
        hit = None
        if want:
            from .answer_driver import pick
            num = pick("\n".join(f"{o['num']}: {o['text']}" for o in q.options), want)
            hit = next((o for o in q.options if o["num"] == num), None)
        if hit is None and want and ("/" in want or "full.basis" in want or want == "stuttgart"):
            hit = _basis_dir_option(q.options, want)
            if hit is None:                         # a directory of the user's own: its path, not the default's name
                return val, _short_value(val)
        if hit is None and q.default:
            hit = next((o for o in q.options if o["num"] == q.default), None)
        return val, hit["head"] if hit else (_short_value(val) if val is not None else None)
    return val, None if val is None else str(val)


# Questions whose answer follows from another row's: the type of the basis set (and keeping a follow-up's)
# from the basis set. Their answers are still accepted; the form shows one row for each pair. The method
# type has its own row (round 53 Q-M1): the Functional row lists that type's functionals.
DERIVED_ROWS = ("basis_type", "basis_keep")
# CLI questions inside the functional's pick: no row of their own (they are "Other questions" otherwise)
_FUNCTIONAL_STEPS = re.compile(r"Select functional category|Select Hartree-Fock category|Select Hartree-Fock method|"
                               r"Select method type", re.I)


def _basis_row(mode: str, qs: List[Question], survey_qs: List[Question], obj: Any, defaults_obj: Any,
               answers: Dict[str, Any], schema_info: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The one Basis set row: internal sets (the CLI's menu for these elements, else its whole table),
    the bundled external sets, and for a follow-up the parent's basis, kept unless another is picked."""
    try:
        from mace.codes.crystal.d12 import basis_library as BL
    except ImportError:
        return None
    asked = any(re.search(FIELD[k].match, x.text, re.I) for k in ("basis_set", "basis_type", "basis_keep")
                for x in qs + survey_qs)
    if not asked:
        return None
    internal = next((x.options for x in qs + survey_qs
                     if re.search(r"Select internal basis set", x.text, re.I) and x.options), None)
    if internal:
        # the driver keeps a question's last 1500 characters, which can cut the first lines of the whole
        # 13-set menu: when every line read sits at its place in the CLI's table (the menu lists the table
        # in its order, less the sets without these elements), the lines cut are the table's first ones
        table = (schema_info or {}).get("internal_basis_sets") or []
        read = {o["num"]: o for o in internal}
        if read and all(int(n) <= len(table) and table[int(n) - 1] == o["head"] for n, o in read.items()):
            internal = [read.get(str(i), {"num": str(i), "head": table[i - 1], "text": table[i - 1]})
                        for i in range(1, max(int(n) for n in read) + 1)]
        # in the CLI's numbers' order, as it prints them (audit issue 43)
        opts = [{"head": o["head"], "text": o["text"], "num": o["num"], "group": "Internal sets (built into CRYSTAL)"}
                for o in sorted(internal, key=lambda o: int(o["num"]))]
    else:
        table = (schema_info or {}).get("internal_basis_sets") or []
        opts = [{"head": n, "text": n, "group": "Internal sets (built into CRYSTAL)"} for n in table]
    # the CLI's external menu numbers: 1 double-zeta, 2 triple-zeta, 3 your own directory, 4 the 2022 update
    ext = "External sets (MACE's bundled libraries)"
    for num, fam in (("1", "full.basis.doublezeta"), ("2", "full.basis.triplezeta"), ("4", "full.basis.triplezeta.rev2022")):
        opts.append({"head": BL.FAMILY_LABELS[fam], "text": f"{BL.FAMILY_LABELS[fam]} - MACE's bundled {fam} library",
                     "num": num, "group": ext})
    # 3, your own basis folder (Q5 (a)): a folder of the served folder, picked in the GUI; the CLI checks its files
    opts.insert(len(opts) - 1, {"head": CUSTOM_BASIS, "text": f"{CUSTOM_BASIS} - {CUSTOM_BASIS_HINT}", "num": "3",
                                "group": ext, "custom": True})

    def label(o: Any) -> Optional[str]:
        if o is None:
            return None
        name = json_value(o, "basis_set")
        if not name:
            return None
        kind = json_value(o, "basis_set_type")
        if kind == "EXTERNAL" or "/" in str(name) or str(name).startswith("full.basis") or str(name) == "stuttgart":
            return BL.display_name(str(name))
        return str(name)

    if mode == "opt2d12":
        parent = label(defaults_obj) or label(obj)
        if parent and parent.startswith("EXTERNAL (from"):      # the CLI's word for "the deck's own records"
            parent = None
        opts.insert(0, {"head": KEEP_BASIS, "group": "",
                        "text": KEEP_BASIS + (f" ({parent})" if parent else "")})
        default = KEEP_BASIS
        if "basis_set" in answers:
            value = str(answers["basis_set"])
        elif answers.get("basis_keep") in (False, "n", "no", "No", "false"):
            value = label(obj) or KEEP_BASIS                     # the API's old answer: not kept, the CLI's default set
        else:
            value = KEEP_BASIS
    else:
        value = str(answers["basis_set"]) if "basis_set" in answers else label(obj)
        default = label(defaults_obj)
    f = FIELD["basis_set"]
    full = json_value(obj, "basis_set") if obj is not None else None
    hint = f.hint
    if value is not None and "/" in str(value) and value not in [o["head"] for o in opts]:
        # a folder of your own (answered here, or the parent's or the settings file's): option 3 names it
        custom = next(o for o in opts if o.get("custom"))
        custom.update(head=value, text=f"Your own basis folder: {value}")
        hint = CUSTOM_BASIS_HINT
    row = {"id": "basis_set", "label": f.label, "section": f.section, "kind": "menu", "unit": "",
           "hint": hint, "how": DERIVED_BY_CLI["basis_set"], "question": "Select basis set", "default": default,
           "value": value, "raw": full, "answered": "basis_set" in answers, "options": opts}
    if full and ("/" in str(full)):
        row["detail"] = str(full)               # the whole path, for the tooltip
    row["changed"] = "basis_set" in answers and str(answers["basis_set"]) != str(default)
    return row


# Menus whose levels are presets of d12_constants: SCF tolerances (TOLINTEG, TOLDEE) and the optimization's
# convergence (TOLDEG, TOLDEX, TOLDEE, MAXCYCLE); each option shows its values
PRESET_FIELDS = ("tolerance", "opt_convergence")


def preset_values(fid: str, head: str, calc_type: Optional[str] = "SP") -> Optional[str]:
    """'TOLINTEG: 8 8 8 9 24, TOLDEE: 9' for the SCF level named ``head`` at a ``calc_type`` step (Loose's
    TOLDEE is 6 for a single point, 7 inside an optimization), the optimization's for opt_convergence,
    from d12_constants' presets; None for Custom or an unknown name."""
    try:
        from mace.codes.crystal.d12 import d12_constants as C
    except ImportError:
        return None
    if fid == "tolerance":
        table, describe = C.SCF_TOLERANCE_PRESETS, lambda level: C.describe_scf_preset(level, calc_type)
    else:
        table, describe = C.OPT_CONVERGENCE_PRESETS, C.describe_opt_preset
    want = re.sub(r"\s+", " ", str(head)).strip().lower()
    return next((describe(level) for level, p in table.items() if p["name"].lower() == want), None)


def option_values(fid: str, option: Dict[str, str], calc_type: Optional[str] = "SP") -> Optional[str]:
    """The records a level of a preset menu sets: a preset's from d12_constants, the parent's own
    (the options opt2d12 adds when the parent's values are none of the presets) from its menu line."""
    vals = preset_values(fid, option["head"], calc_type)
    if vals is None and option["head"] in parent_options():
        parts = re.split(r"\s+[-–]\s+", option["text"], maxsplit=1)
        vals = parts[1].strip() if len(parts) > 1 else None
    return vals


def parent_options() -> Tuple[str, ...]:
    """The heads of opt2d12's options built from the parent's values: keeping them
    (d12_constants.KEEP_PARENT_OPTION) and FREQ's Very tight with the parent's tighter values
    (FREQ_TIGHTER_OPTION)."""
    try:
        from mace.codes.crystal.d12 import d12_constants as C
    except ImportError:
        return ()
    return (C.KEEP_PARENT_OPTION, C.FREQ_TIGHTER_OPTION)


def tolerances_described(tolerances: Any) -> Optional[str]:
    """'TOLINTEG: 8 8 8 8 16, TOLDEE: 9', as opt2d12's menu prints them, or None."""
    if not isinstance(tolerances, dict):
        return None
    try:
        from mace.codes.crystal.d12 import d12_constants as C
    except ImportError:
        return None
    return C.describe_scf_values(tolerances) or None


def preset_named(tolerances: Any, calc_type: Optional[str] = "SP") -> Optional[str]:
    """The name of the SCF level whose TOLINTEG and TOLDEE these are at a ``calc_type`` step, or None."""
    if not isinstance(tolerances, dict):
        return None
    try:
        from mace.codes.crystal.d12 import d12_constants as C
    except ImportError:
        return None
    ti = " ".join(str(tolerances.get("TOLINTEG", "")).split())
    for level, p in C.SCF_TOLERANCE_PRESETS.items():
        want = C.scf_tolerances(level, calc_type)
        if ti == " ".join(want["TOLINTEG"].split()) and str(tolerances.get("TOLDEE")) == str(want["TOLDEE"]):
            return p["name"]
    return None


def build_form(mode: str, calc: str, survey: List[Dict[str, Any]], current: Optional[List[Dict[str, Any]]],
               obj: Any, defaults_obj: Any, answers: Dict[str, Any], patches: Dict[str, Any],
               schema_info: Optional[Dict[str, Any]] = None,
               settings: Optional[Dict[str, str]] = None, rejoin_start: Optional[Path] = None) -> List[Dict[str, Any]]:
    """The Setup form: one row per field whose question the CLI asks for this
    mode and calculation (the survey run, or this run when it went further),
    with the CLI's own options and default, the value the JSON holds, and
    whether it differs from the defaults."""
    qs = [Question(x) for x in (current if current else survey)]
    survey_qs = [Question(x) for x in survey]
    rows: List[Dict[str, Any]] = []
    used = set()
    cats = (schema_info or {}).get("functional_categories") or []
    hf_names = hf_methods()
    forced_basis = {fn: b for c in cats for fn, b in (c.get("basis_requirements") or {}).items()}

    def fn_of(o: Any, default_json: bool = False) -> Optional[str]:
        """The functional a settings JSON (or the answers) names, Hartree-Fock variants included."""
        if default_json or "functional" not in answers:
            if o is None:
                return None
            v = json_value(o, "dft_functional") or json_value(o, "functional") or json_value(o, "hf_method")
            if (json_value(o, "method_type") or json_value(o, "method")) == "HF":
                v = json_value(o, "functional") or json_value(o, "hf_method") or v
            # the D3 suffix is the dispersion row's: the row names the functional itself
            return re.sub(r"-D3$", "", str(v), flags=re.I) if v else None
        return str(answers["functional"])
    now_fn = fn_of(obj)
    is_hf = (now_fn or "") in hf_names or (not now_fn and obj is not None and
                                          (json_value(obj, "method_type") or json_value(obj, "method")) == "HF")
    basis_forced = forced_basis.get(re.sub(r"-D3$", "", now_fn or "", flags=re.I)) if now_fn else None
    method_q = next((x for x in qs if re.search(METHOD_Q, x.text, re.I)), None) or \
        next((x for x in survey_qs if re.search(METHOD_Q, x.text, re.I)), None)
    for f in FIELDS:
        if mode not in f.modes or (f.calcs and calc not in f.calcs):
            continue
        if f.id in DERIVED_ROWS:       # worked out from the functional or the basis set: no row of its own
            for x in qs + survey_qs:
                if _matches(f, x):
                    used.add(id(x))
            continue
        q = next((x for x in qs if _matches(f, x)), None)
        if q is None:
            q = next((x for x in survey_qs if _matches(f, x)), None)
        if q is None and f.id == "functional":
            q = method_q               # a Hartree-Fock run never asks for a functional: its method question stands in
        if q is None:
            continue
        used.add(id(q))
        # a Hartree-Fock method, and a 3c one (which sets its own basis, D3 and grid), has no D3 question and no grid to choose;
        # HSEsol-3c's grid (XLGRID unless one is chosen) is a row when this run of the CLI asked it
        if f.id in ("dispersion", "dft_grid") and (is_hf or basis_forced) and not (
                f.id == "dft_grid" and not is_hf and (now_fn or "").upper() == "HSESOL3C" and any(x is q for x in qs)):
            continue
        # the CLI asks the k-point mesh for a periodic system and the target pressure for the types that move the
        # cell (CRY-KW1): a question only the survey asked (every gate open, its own answers) is not this setup's
        # a molecule has no cell (no mesh), and CRYSTAL23 takes EXTPRESS in 3D only ("ERROR **** EXTPRESS **** ONLY
        # POSSIBLE IN 3 DIMENSIONS" on a slab, dev-amd20 2026-11-10): the row is shown grayed with that reason (the
        # grayed-option convention), although mace convert asks it; it posts nothing
        dim = str(json_value(obj, "dimensionality") or "").upper() if obj is not None else ""
        if f.id == "k_mesh" and dim == "MOLECULE":
            continue
        grayed = EXTPRESS_3D_ONLY if f.id == "target_pressure" and dim not in ("", "CRYSTAL") else None
        if f.id in ("k_mesh", "target_pressure") and obj is not None and not (current and any(x is q for x in qs)):
            opt_type = json_value(obj, "optimization_type") or json_value(obj, "optimization_settings.type")
            if f.id == "target_pressure" and opt_type and str(opt_type).upper() not in _extpress_types():
                continue
            # a CVOLOPT kept on its own type (constant volume): the CLI asks no pressure and writes no EXTPRESS under
            # it (d12_calc_basic.ask_target_pressure, write_optimization_section), read from the CLI's own record
            cvolopt = json_value(obj, "optimization_settings.cvolopt_type")
            if f.id == "target_pressure" and cvolopt and opt_type and str(cvolopt).upper() == str(opt_type).upper():
                continue
        # fixed atoms (CRY-KW1): asked for ATOMONLY and FULLOPTG only, and not for the (dimensionality, type)
        # pairs no run verified (d12_constants.fixed_atoms_refusal)
        if f.id == "fixed_atoms" and obj is not None and not (current and any(x is q for x in qs)):
            opt_type = json_value(obj, "optimization_type") or json_value(obj, "optimization_settings.type")
            try:
                from mace.codes.crystal.d12.d12_constants import fixed_atoms_refusal
            except ImportError:
                fixed_atoms_refusal = None
            if fixed_atoms_refusal is not None and opt_type and fixed_atoms_refusal(opt_type, dim or None):
                continue
        # the D3 form (CRY-KW1): asked only when D3 is on for a functional the manual parametrizes
        if f.id == "dispersion_form" and obj is not None and not (current and any(x is q for x in qs)):
            try:
                from mace.codes.crystal.d12.d12_constants import dispersion_forms_for
            except ImportError:
                dispersion_forms_for = None
            d3 = {k: json_value(obj, k) for k in ("functional", "dft_functional", "dispersion", "method_type", "method")}
            if d3["dispersion"] is None:        # the settings file's key (the Dispersion correction row reads both)
                d3["dispersion"] = json_value(obj, "use_dispersion")
            if dispersion_forms_for is not None and not dispersion_forms_for(d3):
                continue
        # the gCP correction (CRY-KW1): asked for a DFT deck (d12_constants.gcp_asked)
        if f.id == "gcp" and obj is not None and not (current and any(x is q for x in qs)):
            try:
                from mace.codes.crystal.d12.d12_constants import gcp_asked
            except ImportError:
                gcp_asked = None
            if gcp_asked is not None and not gcp_asked({k: json_value(obj, k) for k in ("method_type", "method")}):
                continue
        if f.id == "basis_set":        # the merged basis row, below
            continue
        # a UHF parent's follow-up: Yes and No write the same deck (UHF is unrestricted either way; measured on SP, OPT
        # and FREQ, U-028), so the Spin polarized row is not drawn; an RHF parent keeps it (No and Yes differ)
        if f.id == "spin" and mode == "opt2d12" and (now_fn or "").upper() == "UHF":
            continue
        # POTENTIAL with POTC asks no grid (d3_interactive: points, not a grid): its row is the survey's, not this run's
        if f.id == "grid_points" and calc == "POTENTIAL" and current and not any(x is q for x in qs) \
                and str(answers.get("potential_type", "")).strip().upper() in ("POTC", "2"):
            continue
        if f.id == "functional":
            def lab(o: Any, jd: bool):
                v = fn_of(o, jd)
                return v, v
            val, label = lab(obj, False)
            dval, dlabel = lab(defaults_obj, True)
            if label is None:
                val, label = _value_label(f, q, obj)
            if dlabel is None:
                dval, dlabel = _value_label(f, q, defaults_obj)
        else:
            val, label = _value_label(f, q, obj)
            dval, dlabel = _value_label(f, q, defaults_obj, answer=False)
        row = {"id": f.id, "label": f.label, "section": f.section, "kind": f.kind, "unit": f.unit, "hint": f.hint,
               "how": DERIVED_BY_CLI[f.id], "question": q.last[-160:], "default": dlabel, "value": label,
               "raw": val, "answered": f.id in answers, "source": DEFAULT_SOURCE.get(f.id, "MACE")}
        if grayed:
            row["disabled"] = grayed
        if f.id == "opt_convergence" and f.id not in answers:
            # a follow-up whose parent's values are a level: opt2d12 offers it as "1 (current)" and Enter keeps the
            # parent's values, so the row shows that level as the default (U-026)
            cur = re.match(r"(\d+) \(current\)$", str(q.default or ""))
            level = next((o["head"] for o in q.options if cur and o["num"] == cur.group(1)), None)
            if level:
                row["default"] = dlabel = level
                if row["value"] is None:
                    row["value"] = label = level
        if f.id == "maxtradius" and dlabel is None:
            # "Enter MAXTRADIUS (max displacement, default 0.25):": the parent's step, else MACE's 0.25
            m = re.search(r"default ([-+\d.eE]+)\)", q.last)
            if m:
                row["default"] = dlabel = m.group(1)
                if row["value"] is None and f.id not in answers:
                    row["value"] = label = dlabel
        if f.id == "fixed_atoms":
            if isinstance(val, (list, tuple)):
                row["value"] = label = " ".join(str(v) for v in val) or None
            row["unset"] = FIXED_ATOMS_UNSET            # an empty row: "Not set: every atom moves", as QE's
            if str(dlabel or "").strip().lower() in ("n", "no", "none", ""):
                row["default"] = dlabel = ""             # the y/N question's No: no atom numbers (FixedAtomsField)
            if str(row["value"] or "").strip().lower() in ("n", "no", "none"):
                row["value"] = None
        if f.id == "k_mesh":
            # a numbered list first in its section (round 49): 1 the mesh from the structure (run_setup names it),
            # 2 Custom… (the text field); the answer stays auto or the typed mesh
            row["choices"] = [{"num": "1", "head": "auto", "label": K_MESH_AUTO},
                              {"num": "2", "head": "custom", "label": K_MESH_CUSTOM, "custom": True}]
            row["shown"] = f"1 - {K_MESH_AUTO}"
        if f.id == "dispersion_form":
            # the JSON holds QE's name (D3ZERO), the CLI's menu QE's label (D3(zero)): the label is shown
            from mace.codes.crystal.d12.d12_constants import DISPERSION_FORMS
            if val is not None and str(val) in DISPERSION_FORMS:
                row["value"] = label = DISPERSION_FORMS[str(val)][0]
        if f.id == "gcp":
            from mace.codes.crystal.d12.d12_constants import GCP_OPTIONS
            if val is not None and str(val) in GCP_OPTIONS:
                row["value"] = label = GCP_OPTIONS[str(val)]
        if f.id == "dft_grid":
            # the CLI's own warning for an HSEsol-3c grid coarser than XLGRID, beside the grid
            try:
                from mace.codes.crystal.d12 import d12_constants as C
                warning = C.grid_warning(now_fn, json_value(obj, "dft_grid") if obj is not None else None)
            except (ImportError, AttributeError):
                warning = None
            if warning:
                row["note"] = warning
        if f.id == "functional":
            # the method type's functionals, numbered as the CLI lists them (the place in the category's list):
            # DFT's categories in the CLI's order, Hartree-Fock's two groups (the 3c composites second)
            by_key = {c["key"]: c for c in cats}
            hf = by_key.get("HF")
            if is_hf and hf:
                plain = [fn for fn in hf["functionals"] if not fn.upper().endswith("3C")]
                comp = [fn for fn in hf["functionals"] if fn.upper().endswith("3C")]
                row["options"] = [{"head": fn, "text": fn, "group": g, "num": str(i), "family": "hf"}
                                  for g, fns in ((hf["name"], plain), (COMPOSITE_GROUP_LABEL, comp))
                                  for i, fn in enumerate(fns, 1)]
            else:
                row["options"] = [{"head": fn, "text": fn, "group": GROUP_DISPLAY.get(k, by_key[k]["name"]), "num": str(i)}
                                  for k in DFT_ORDER if k in by_key for i, fn in enumerate(by_key[k]["functionals"], 1)]
            row["hint"] = "the functionals of the method type above"
            if is_hf:
                row["label"] = HF_FUNCTIONAL_LABEL        # RHF, UHF, HF-3c: methods, not functionals (FIELDS keeps it)
            if is_hf and dlabel not in hf_names:
                # a Hartree-Fock run's default is the CLI's own Hartree-Fock method (UHF with spin on, RHF with it off:
                # the run's choice when no functional is answered, else its "Select Hartree-Fock method (default: n)"),
                # never the DFT default the defaults' file names
                row["default"] = dlabel = label if "functional" not in answers and label in hf_names \
                    else _hf_default(qs + survey_qs, obj)
            if forced_basis.get(re.sub(r"-D3$", "", str(label or ""), flags=re.I)):
                row["note"] = f"{label} sets its own basis set ({forced_basis[re.sub(r'-D3$', '', str(label), flags=re.I)]})"
        elif f.kind == "menu":
            row["options"] = [{"head": o["head"], "text": o["text"], "num": o["num"]} for o in q.options]
            if f.id in ("method", "dispersion_form", "gcp"):
                # "3. Post-HF (not available: later)": listed, not offered; the reason is its tooltip
                # (also a D3 form CRYSTAL23 refuses with the functional, d12_constants.DISPERSION_FORM_REFUSED)
                for o in row["options"]:
                    m = re.match(r"(.*\S)\s+\(not available: (.*)\)$", o["text"])
                    if m:
                        o.update(head=m.group(1), text=m.group(2), disabled=True)
                    if f.id == "method" and o["head"] in METHOD_SHORT:
                        o["short"] = METHOD_SHORT[o["head"]]          # the default line's name ("Default DFT · …")
            if f.id in ("dispersion_form", "gcp") and obj is not None:
                # grayed for this run's settings, by the CLI menu's own rules: a basis set or functional changed in
                # the form does not ask the advanced questions again, so the question's text can be the survey's
                from mace.codes.crystal.d12 import d12_constants as C
                now = {k: json_value(obj, k) for k in ("functional", "dft_functional", "dispersion", "method_type",
                                                       "method", "basis_set", "basis_set_type")}
                if now["dispersion"] is None:
                    now["dispersion"] = json_value(obj, "use_dispersion")
                if f.id == "gcp":
                    why = C.gcp_refusal(now)
                    refused = {C.GCP_OPTIONS["GCPAUTO"]: why} if why else {}
                else:
                    refused = {C.DISPERSION_FORMS[k][0]: w for k, w in C.dispersion_form_refusals(now).items()}
                for o in row["options"]:
                    if o["head"] in refused:
                        o.update(text=refused[o["head"]], disabled=True)
                    elif o.pop("disabled", None):
                        o["text"] = o["head"]
            elif f.id == "dimensionality":
                # "2. 2D (slab): SLAB": the answer stays the keyword (the server reads SLAB, POLYMER, MOLECULE)
                for o in row["options"]:
                    o["head"] = o["text"].rsplit(": ", 1)[-1]
                row["value"], row["default"] = (None if x is None else str(x).rsplit(": ", 1)[-1]
                                                for x in (row["value"], row["default"]))
                dlabel = row["default"]
            elif f.id == "dft_grid":
                # "2 - DEFAULT" writes no grid keyword: CRYSTAL picks its own (manual p. 96; audit P12); the
                # answer stays DEFAULT
                for o in row["options"]:
                    if o["head"] == "DEFAULT":
                        o["shown"] = DFT_GRID_DEFAULT_SHOWN
            elif f.id == "numderiv":
                for o in row["options"]:
                    if o["num"] in NUMDERIV_SHOWN:
                        o["shown"] = NUMDERIV_SHOWN[o["num"]]
            elif f.id == "opt_type":
                # ruling 9 (FIX-W20 T2): each type names what it optimizes, "1 - FULLOPTG (cell and atoms)", from the
                # CLI's own table (d12_constants.OPT_TARGET); the answer stays the keyword
                try:
                    from mace.codes.crystal.d12.d12_constants import OPT_TARGET
                except ImportError:
                    OPT_TARGET = {}
                for o in row["options"]:
                    target = OPT_TARGET.get(str(o["head"]).split(" ")[0].upper())
                    if target:
                        o["values"] = target
            if f.id == "opt_convergence":
                # the parent's own values (none of the levels): the CLI's keep option, first, named by its values
                keep = [o for o in row["options"] if o["head"] in parent_options()]
                for o in keep:
                    vals = dict(re.findall(r"(TOLDEG|TOLDEX)=([^,\s]+)", o["text"]))
                    if vals:
                        o["shown"] = "As the parent (" + ", ".join(f"{k} {v}" for k, v in vals.items()) + ")"
                row["options"] = keep + [o for o in row["options"] if o not in keep]
            if f.id in PRESET_FIELDS:
                # each level with the records it sets (d12_constants, the CLI's own table), at the step's
                # calculation type (the JSON's, else SP)
                step_type = (json_value(obj, "calculation_type") if obj is not None else None) or "SP"
                for o in row["options"]:
                    vals = option_values(f.id, o, step_type)
                    if vals:
                        o["values"] = vals
                if f.id == "tolerance":
                    # the level the JSON's TOLINTEG and TOLDEE are (the menu's question default is the parent's):
                    # a preset, an option made from the parent's values (keep them; FREQ's tighter of the
                    # parent's and Very tight), else the values as they are
                    tol = json_value(obj, "tolerances") if obj is not None else None
                    named = preset_named(tol, step_type)
                    desc = tolerances_described(tol)
                    made = [o for o in row["options"] if o["head"] in parent_options()]
                    hit = next((o for o in made if desc and o.get("values") == desc), None)
                    if named and any(o["head"] == named for o in row["options"]):
                        row["value"] = label = named
                    elif hit:
                        row["value"] = label = hit["head"]
                    elif desc and any(label == o["head"] for o in made):
                        row["value"] = label = _short_value(val)
                cur = next((o.get("values") for o in row["options"] if o["head"] == label), None)
                if cur:
                    row["hint"] = f"{label}: {cur}"
            if f.id == "scf_method":
                # "DIIS (default - fastest convergence)", "Broyden (alternative ...)": the method's name
                for o in row["options"]:
                    o["head"] = re.sub(r"\s*\(.*$", "", o["head"]).strip() or o["head"]
                heads = {o["num"]: o["head"] for o in row["options"]}
                row["value"] = heads.get(next((o["num"] for o in q.options if o["head"] == label), None), label)
                row["default"] = heads.get(next((o["num"] for o in q.options if o["head"] == dlabel), None), dlabel)
                dlabel = row["default"]
        elif f.kind == "yesno":
            row["options"] = [{"head": "Yes", "text": "Yes"}, {"head": "No", "text": "No"}]
            if f.id == "scf_direct" and obj is not None and json_value(obj, "soc") is True:
                # a SOC deck's SCF is two-component, which takes SCFDIR only: the row is the numbered list with No
                # grayed with the reason (the grayed-option convention), as the CLI answers a No
                # (d12_interactive.SOC_SCFDIR_ONLY); the answer is still the question's y or n
                from mace.codes.crystal.d12.d12_interactive import SOC_SCFDIR_ONLY
                row.update(kind="menu", options=[{"head": "Yes", "text": "Yes", "num": "1"},
                                                 {"head": "No", "text": SOC_SCFDIR_ONLY, "num": "2", "disabled": True}])
        row["changed"] = f.id in answers and (str(answers[f.id]) != str(dlabel) if f.kind != "yesno"
                                              else (answers[f.id] in (True, "y", "yes", "Yes")) != (dlabel == "Yes"))
        rows.append(row)
    # the basis set, one row: the type (internal or external) and, for a follow-up, keeping the parent's
    # basis follow from the set picked
    if mode in FIELD["basis_set"].modes and not basis_forced:
        brow = _basis_row(mode, qs, survey_qs, obj, defaults_obj, answers, schema_info)
        if brow is not None:
            at = max((i for i, r in enumerate(rows) if r["id"] in ("functional", "dispersion")), default=-1) + 1
            brow.setdefault("source", "MACE")
            rows.insert(at, brow)
    for key, spec in PATCH_FIELDS.items():
        if mode not in spec["modes"] or spec.get("kind") in ("kpath", "soc"):
            continue
        if key in ("rejoin", "rejoin_margin") and (obj is None or json_value(obj, "dimensionality") not in REJOIN_DECKS):
            continue
        cur = json_value(obj, key) if obj is not None else None
        row = {"id": key, "label": spec["label"], "section": spec["section"], "kind": "value", "how": "patch",
               "hint": spec["hint"], "value": None if cur is None else (" ".join(map(str, cur)) if isinstance(cur, list) else str(cur)),
               "default": None, "changed": key in patches, "answered": key in patches, "unit": spec.get("unit", "")}
        if "default" in spec:            # a key with a default of its own (the rejoin setting): its default line,
            dflt, src = (settings or {}).get(key) or spec["default"], "MACE"     # as mace convert in the CIF's folder
            if key in ("rejoin", "rejoin_margin"):                              # resolves it, named as QE Setup names
                dflt, src = _rejoin_default(key, settings, rejoin_start, dflt, src)   # it (RF456-R2-4)
            row.update(default=dflt, source=src, value=row["value"] or dflt)
        if spec.get("choices"):          # a list of names: the numbered menu of the CLI's convention
            row.update(kind="menu", options=[{"head": c, "text": c, "num": str(n)}
                                             for n, c in enumerate(spec["choices"], 1)])
        if key in ("rejoin", "rejoin_margin"):
            # right after the Dimensionality row, where QE's and LAMMPS's Setup put them (the head of Structure)
            after = ("rejoin", "dimensionality") if key == "rejoin_margin" else ("dimensionality",)
            at = next((i + 1 for name in after for i, r in enumerate(rows) if r["id"] == name), len(rows))
            rows.insert(at, row)
            continue
        rows.append(row)
    # the questions no field names: "Other questions" (answerable by their own prompt). A run no field
    # covers (opt2d3 TRANSPORT, CHARGE, POTENTIAL, CHARGE+POTENTIAL) lists them before any answer.
    # (TRANSPORT's one field is its k mesh: its other questions are still listed before any answer)
    here = [f for f in FIELDS if mode in f.modes and (not f.calcs or calc in f.calcs)]
    # TRANSPORT, CHARGE and POTENTIAL list their other questions before any answer too (their rows cover a part)
    named = bool(here) and calc not in ("TRANSPORT", "CHARGE", "POTENTIAL", "CHARGE+POTENTIAL")
    if current or not named:
        # a question asked more than once in a run (CHARGE+POTENTIAL's two blocks) is a row per ask,
        # "q:<text>#<n>", named after the block that asks it
        repeated = {t for run in (survey_qs, qs) for t in {x.last[-120:] for x in run}
                    if sum(1 for x in run if x.last[-120:] == t) > 1}
        seen: Dict[str, int] = {}
        block = None
        magnetic = magnetic_order_question(mode)
        for q in qs:
            h = _BLOCK_RE.findall(q.text)
            if h:
                block = h[-1].strip().lower()
            if id(q) in used or not q.last or any(_matches(f, q) for f in here) or _is_gate(mode, q) \
                    or _EDITOR_QUESTION.search(q.last) or _FUNCTIONAL_STEPS.search(q.last) \
                    or (magnetic and re.search(magnetic, q.last)):
                continue
            text = q.last[-120:]
            fid, label = "q:" + text, text.rstrip(": ")
            title = next((t for t in OTHER_TITLES if t[0].search(q.last)), None) or next(
                (t for t in OTHER_TEXT_TITLES if t[0].search(q.text)), None)
            # a titled yes/no question is one whatever its text lists above it (the layer-group question follows the
            # deck's numbered atoms)
            yesno = re.search(r"\[[yY]/[nN]\]", q.last)
            kind = "yesno" if title and yesno else "menu" if q.options else "yesno" if yesno else "value"
            default, value = q.default, answers.get(fid, q.answer if q.answer else q.default)
            # a menu is named by its heading ("Frequency calculation type", "Charge density type", not
            # "Select type (1-2) [1]:") and shows its options' names, a yes/no Yes or No, as the named
            # fields do
            label = title[1] if title else _menu_heading(q) or label
            # CHARGE+POTENTIAL asks CHARGE's and POTENTIAL's questions once per block: each is drawn as the row those
            # calculations have (its label, hint and tier) in its block's section; the key stays the question's
            twin = next((f for f in FIELDS if mode in f.modes and f.calcs and set(f.calcs) & set(_CHARGE_POT)
                         and _matches(f, q)), None) if calc == "CHARGE+POTENTIAL" and block else None
            if kind == "menu":
                heads = {o["num"]: o["head"] for o in q.options}
                default = heads.get(str(default), default)
                value = value if fid in answers else heads.get(str(value), value)
            elif kind == "yesno":
                yn = {"y": "Yes", "n": "No"}
                default = yn.get(str(default).lower(), default)
                value = value if fid in answers else yn.get(str(value).lower(), value)
            if text in repeated:
                seen[text] = seen.get(text, 0) + 1
                fid += f"#{seen[text]}"
                value = answers.get(fid, value)
                if twin is None and not block:
                    label += "" if title else f" (asked {seen[text]})"
                elif twin is None and block.split()[-1] not in label.lower():
                    label += f" ({block})"
            # the default is the question's own (Enter): "Default Yes · CLI default"
            row = {"id": fid, "label": label, "section": (title[2] if title and title[2] else "Other questions"),
                   "kind": kind, "how": "cli", "question": q.last[-160:], "default": default, "answered": fid in answers,
                   "value": value, "changed": fid in answers, "unit": "", "source": "CLI default"}
            if title and title[3]:
                row["hint"] = title[3]
            if twin is not None:
                row.update(label=twin.label, section=CHARGE_SEC if block.startswith("charge") else POTENTIAL_SEC,
                           unit=twin.unit, hint=twin.hint,
                           source=DEFAULT_SOURCE.get(twin.id, "MACE"), advanced=twin.id in CLI_ADVANCED)
            if kind == "menu":
                row["options"] = [{"head": o["head"], "text": o["text"], "num": o["num"]} for o in q.options]
            elif kind == "yesno":
                row["options"] = [{"head": "Yes", "text": "Yes"}, {"head": "No", "text": "No"}]
            rows.append(row)
    # the path format is the automatic path's: a template, labels or vectors typed by hand have none
    if mode == "opt2d3" and calc == "BAND" and "band_path" in answers \
            and not str(answers["band_path"]).lower().startswith("automatic"):
        rows = [r for r in rows if r["id"] != "band_format"]
    return rows


def _hf_default(qs: List[Question], obj: Any) -> str:
    """The Hartree-Fock method a Hartree-Fock run's Enter takes: the default of the CLI's "Select Hartree-Fock method"
    question, else its rule (d12_interactive: UHF with spin on, RHF with it off)."""
    q = next((x for x in qs if re.search(r"Select Hartree-Fock method", x.text, re.I) and x.options), None)
    if q is not None and q.default:
        hit = next((o for o in q.options if o["num"] == q.default), None)
        if hit:
            return hit["head"]
    spin = json_value(obj, "spin_polarized") if obj is not None else None
    return "RHF" if spin is False else "UHF"


def _menu_heading(q: Question) -> Optional[str]:
    """A menu question's heading: the line before its first option ("Charge density type:")."""
    if not q.options:
        return None
    lines = [x.strip() for x in q.text.splitlines() if x.strip()]
    first = next((i for i, x in enumerate(lines) if x.startswith(f"{q.options[0]['num']}:")), None)
    if not first or lines[first - 1].startswith("==="):
        return None
    head = lines[first - 1].rstrip(":").strip()
    return head[:1].upper() + head[1:] if head else None


# opt2d3's block headers ("=== CHARGE DENSITY CONFIGURATION ==="): what a repeated question belongs to
_BLOCK_RE = re.compile(r"===\s*([A-Za-z][A-Za-z ]*?)\s+CONFIGURATION\s*===")
# opt2d3's "Edit the band k-path?" prompt: Setup has the k-path editor for it (answered No, its default)
_EDITOR_QUESTION = re.compile(r"Edit the band k-path", re.I)


def _is_gate(mode: str, q: Question) -> bool:
    return any(re.search(g["match"], q.text, re.I | re.S) for g in GATES[mode].values()) or \
        bool(re.search(r"Save these options|save.*configuration", q.last, re.I))


# ---------------------------------------------------------------- one Setup run
def _deck_stamp(p: Path):
    st = p.stat()
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def _decks_in(folder: Path, before) -> List[Path]:
    """The decks in folder that this run wrote: new names, or names whose file changed since
    before (a {name: stamp} snapshot; a plain set of names compares by name only). A rerun in
    the same staged tree rewrites a deck under the name an earlier run used."""
    if not folder.is_dir():
        return []
    out = []
    for p in folder.iterdir():
        if not (p.is_file() and p.suffix.lower() in (".d12", ".d3")):
            continue
        if p.name in before and (not isinstance(before, dict) or before[p.name] == _deck_stamp(p)):
            continue
        out.append(p)
    # a magnetic study (MAG-SPEC §5.2): <folder>/<stem>/<id>/<deck>, one folder per ordering, after the study file
    for study_file in sorted(folder.glob("*/magnetic_orderings.json")):
        out += sorted(p for p in study_file.parent.glob("*/*") if p.is_file() and p.suffix.lower() in (".d12", ".d3"))
    return sorted(out) if not any(p.parent != folder for p in out) else out


def _shrink_of(deck: str) -> Optional[str]:
    from mace.codes.crystal import shrink
    rec = shrink.shrink_record(deck)
    if rec is None:
        return None
    if rec[0][:1] == ["0"] and len(rec) > 1 and rec[1]:
        return " ".join(rec[0]) + " / " + " ".join(rec[1])
    return " ".join(rec[0])


def survey_rules(mode: str) -> List[Dict[str, Any]]:
    """Every gate opened, every question answered with Enter: the list of questions and their menus."""
    return list(GATES[mode].values())


def ask(st: Staged, work: Path, rules: List[Dict[str, Any]], tag: str, ctx=None, extra_args=()) -> Dict[str, Any]:
    """Run the interactive command with these answers: its saved JSON, deck and questions."""
    d = work / f"ask_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    rules_p, tr_p, json_p, out = d / "rules.json", d / "transcript.json", d / "answers.json", d / "out"
    out.mkdir(exist_ok=True)
    fresh_study(out, st, extra_args)
    rules_p.write_text(json.dumps({"rules": rules, "known": known_questions(st.mode), "max_prompts": 400}))
    args = ask_args(st, json_p, out) + list(extra_args)
    res = clirun.run(clirun.driver_argv(rules_p, tr_p, "--no-banner", *args), st.tree, ctx, timeout=180,
                     env={**clirun.cli_env(), **st.env} if st.env else None)
    try:
        tr = json.loads(tr_p.read_text())
    except (OSError, json.JSONDecodeError):
        tr = {"questions": [], "error": "no transcript"}
    decks = _decks_in(out, set())
    log = res.log.replace(str(st.tree) + os.sep, "").replace(str(d) + os.sep, "")
    return {"code": res.returncode, "json_text": json_p.read_text() if json_p.is_file() else None,
            "deck": decks[0].read_text(errors="replace") if decks else None,
            "deck_name": _deck_name(out, decks[0]) if decks else None,
            "questions": tr.get("questions", []), "error": tr.get("error"), "log": log, "elapsed": res.elapsed}


def run_printed(st: Staged, json_text: str, ctx=None, extra_args=(), magnetic=()) -> Dict[str, Any]:
    """The printed command, unchanged, in the mirror: the preview deck (P == G). ``magnetic``: the Magnetic order
    flags, placed as the printed command places them (``with_magnetic``)."""
    jp = st.tree / st.json_rel
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json_text)
    out = st.tree / st.out_rel
    fresh_study(out, st, list(extra_args) + list(magnetic))
    before = {p.name: _deck_stamp(p) for p in out.iterdir() if p.is_file()} if out.is_dir() else {}
    args = with_magnetic(batch_args(st) + list(extra_args), magnetic)
    # the printed command is the user's own: only the static k-path switch (a workflow step's stand-in output) reaches it
    env = {**clirun.cli_env(), **{k: "1" for k in ("MACE_STATIC_KPATH", "MACE_STAND_IN_KPATH") if st.env.get(k)}} \
        if st.env.get("MACE_STATIC_KPATH") else None
    res = clirun.run(clirun.mace_argv("--no-banner", *args), st.tree, ctx, timeout=180, env=env)
    decks = _decks_in(out, before)
    log = res.log.replace(str(st.tree) + os.sep, "")
    return {"code": res.returncode, "decks": [{"name": _deck_name(out, p), "text": p.read_text(errors="replace")}
                                              for p in decks],
            "log": log, "elapsed": res.elapsed, "args": args}


P1_NOTE_MAX_ATOMS = 2000


def _moments_break(cif: Path, number: int) -> bool:
    """True when the magnetic CIF's moments differ on sites the group spglib suggests makes equivalent: the group
    spglib finds with each atom told apart by its moment is lower than ``number`` (an antiferromagnet's P1 cell is not
    the higher group's, so no symmetrized copy is offered; U-030). False for a CIF without moments."""
    if Path(cif).suffix.lower() != ".mcif":
        return False
    try:
        from mace.utils import mcif
        m = mcif.read_mcif(Path(cif))
        if not m.moments or not any(abs(v) > 1e-6 for v in m.moments):
            return False
        from . import structures
        kinds: Dict[Any, int] = {}
        numbers = [kinds.setdefault((sym, round(v, 3)), len(kinds) + 1) for sym, v in zip(m.symbols, m.moments)]
        y = structures.symmetry(mcif.lattice(m.cellpar), [list(f) for f in m.fractions], numbers, symprec=1e-3)
    except (ImportError, OSError, ValueError, KeyError, IndexError, TypeError):    # McifError is a ValueError
        return False
    return bool(y.get("available")) and int(y["number"]) < number


def p1_note(cif: Path) -> Optional[str]:
    """Plan T13: a CIF that declares P1 (one operation) while spglib finds a
    higher group at 1e-3 Å, e.g. a structure built in the GUI and saved with
    every atom: cif2d12 keeps P1, which CRYSTAL runs more slowly. Nothing is
    changed; the note offers the symmetrized copy. None when it does not apply
    (or the structure is over 2000 atoms, where spglib is not worth a preview)."""
    try:
        from ase.io.cif import parse_cif
        from mace.utils.cif_symbols import normalize_block
        blocks = [b for b in map(normalize_block, parse_cif(str(cif))) if b.has_structure()]
        if not blocks or len(blocks[-1].get_spacegroup(True).get_symop()) != 1:
            return None
        from . import structures
        p = structures.read_structure(cif)
        if len(p["numbers"]) > P1_NOTE_MAX_ATOMS:
            return None
        y = structures.symmetry(p["cell"], p["frac"], p["numbers"], p["pbc"], symprec=1e-3)
    except Exception:
        return None
    if not y.get("available") or int(y["number"]) <= 1 or _moments_break(cif, int(y["number"])):
        return None
    return (f"This CIF is P1; spglib finds {y['international']} ({y['number']}) at 1e-3 Å. "
            f"cif2d12 keeps P1 (a slower CRYSTAL run).")


#: the start of the CLI's warning about piped answers (CRYSTALOptToD12: an answer file for an older MACE)
PIPED_ANSWERS_NOTE = "Answers were read from a pipe"

_WARN_HEAD = re.compile(r"^(?:\[WARN\]|[^\w\s(\[]|\s)*(?:WARNING|Warning)?\s*:?\s*")


def _plain_warning(line: str) -> str:
    """A CLI warning line as a Problems message: the row's icon already says
    "warning", so the "[WARN]", the emoji and the "WARNING:" go."""
    return _WARN_HEAD.sub("", line).strip()


#: the converter's lines about the setting of a CIF's space group (NewCifToD12 SETTING_NOTICE, SETTING_LARGER)
#: and about the point group of a molecule or the rod group of a chain (NewCifToD12 POINT_LINE_STARTS, ROD_LINE_STARTS)
_SETTING_LINES = ("Setting: this CIF is ", "Read as ", "The cell is ", "Point group ", "Point group: ", "Rod group ", "Rod group: ",
                  "Coordinates and tensor components in the output refer to these axes.",
                  "Frequencies: NUMDERIV 2 (central differences) for a molecule in its point group",
                  "Frequencies: written in rod group ",
                  # what an options file's Hartree-Fock name was read as (d12_config.config_to_cif_options)
                  *(f"Note: {m} is a Hartree-Fock method" for m in ("RHF", "UHF", "HF3C", "HFSOL3C")),
                  "Note: the options file names HF without RHF or UHF")


#: the converter's keys its symmetry lines name in backticks, as Setup's rows name them (a line shown in Setup names
#: the row, the command line's keeps the key); a key without a row loses only its backticks
_ROW_WORDS = {"low_dim_symmetry": "Symmetry of the molecule or chain", "freq_rod_group": "Symmetry of the frequency deck",
              "point_group": "Point group", "rod_group": "Rod group"}
_KEY_SPAN = re.compile(r"(set )?`([a-z_]+)(?:: ([A-Z0-9]+))?`")


def in_row_words(msg: str) -> str:
    """``msg`` with each `key` or `key: VALUE` of the converter's lines in Setup's words: "set `low_dim_symmetry:
    AUTO`" is "set Symmetry of the molecule or chain to AUTO"."""
    def word(m):
        label = _ROW_WORDS.get(m.group(2))
        if label is None:
            return (m.group(1) or "") + m.group(2) + (": " + m.group(3) if m.group(3) else "")
        if m.group(3) is None:
            return (m.group(1) or "") + label
        return (m.group(1) or "") + label + (" to " if m.group(1) else ": ") + m.group(3)
    return _KEY_SPAN.sub(word, msg)


def problems_from(log: str, source: str = "Setup", limit: int = 400, row_words: bool = False) -> List[Dict[str, Any]]:
    """The CLI's warnings and the converter's setting lines of ``log``; ``row_words``: in Setup's words
    (``in_row_words``), for Setup's own Problems (MCP's notes keep the command line's keys)."""
    from mace.utils.cif_symbols import HYDROGEN_LEFT, MISSING_ATOMS
    words = in_row_words if row_words else (lambda m: m)
    out = []
    for line in log.splitlines():
        s = line.strip()
        if s.startswith("[i] ") and s[4:].startswith(_SETTING_LINES):
            s = s[4:]                               # opt2d12 prints the converter's lines as information
        missing = s.startswith("MACE: ") and MISSING_ATOMS in s          # the CIF holds fewer atoms than it states
        if missing or s.startswith("[WARN]") or s.startswith("WARNING") or s.startswith("Warning:"):
            msg = s[6:] if missing else _plain_warning(s)
            if msg:
                out.append({"severity": "warning", "source": source, "message": words(msg)[:limit]})
        elif (s.startswith(_SETTING_LINES) and not s.startswith("Rod group (Appendix A.3)")) or (
                s.startswith("MACE: ") and (": read as " in s + " " or HYDROGEN_LEFT in s)):
            # what the converter did with the setting of the CIF's space group, how a CIF was read, missing hydrogen
            msg = s[6:] if s.startswith("MACE: ") else s
            if msg.startswith("Read as "):         # Read as…: the value in the GUI's words (the row's, not the key)
                msg = msg.replace("(cif_setting ", "(", 1)
            out.append({"severity": "info", "source": source, "message": words(msg)})
    seen, uniq = set(), []
    for p in out:
        if p["message"] not in seen:
            seen.add(p["message"])
            uniq.append(p)
    return uniq[:20]


_DOSS_OFFER = re.compile(r"(This DOS needs \d+ points for a [\d.]+ eV step over all bands \(~\d+ eV, including core "
                         r"levels\))(?:\.\s*(No window around E_F (?:is offered|can be written): [^\n]*))?")


def doss_window_note(form: List[Dict[str, Any]], log: str, problems: List[Dict[str, Any]]) -> None:
    """opt2d3's warning that an all-bands DOS needs many points, on the Resolution row (its note) and in
    Problems pointing at it; the Window around the Fermi energy row below it (a 1D material's Bands by index) is the
    one-click choice."""
    m = _DOSS_OFFER.search(log or "")
    if not m:
        return
    banded = re.search(r"Use bands (\d+) to (\d+) by index", log or "")
    # the CLI's words name the window "around E_F"; Setup names it by its row's label
    offer = m.group(2).replace("around E_F", "around the Fermi energy") if m.group(2) else None
    note = m.group(1) + (f". {offer}" if offer else
                         f": the deck covers bands {banded.group(1)} to {banded.group(2)} by index, a 1D material's "
                         f"default (Bands by index; No keeps every band)" if banded else
                         ": the deck covers a window around the Fermi energy (Window around the Fermi energy; No keeps "
                         "every band)")
    for row in form:
        if row.get("id") == "doss_resolution":
            row["note"] = note
    if not any(p.get("field") == "doss_resolution" for p in problems):
        problems[:] = [p for p in problems if not str(p.get("message", "")).startswith("This DOS needs")]
        problems.append({"severity": "warning", "source": "Setup", "field": "doss_resolution", "message": note})


def parent_refusals(path: Optional[Path]) -> Dict[str, str]:
    """{calc type: why} for the follow-ups this parent cannot have, which
    Setup grays out: ORBITALS from a two-component (SOC) run, on which
    CRYSTAL23 crashes (mace.orbitals.kchoice.SOC_REFUSAL)."""
    if path is None or is_deck(path):
        return {}
    from mace.utils.calc_detection import is_two_component_run
    if not is_two_component_run(path):
        return {}
    from mace.orbitals.kchoice import SOC_REFUSAL
    return {"ORBITALS": SOC_REFUSAL}


def parent_info(mode: str, input_rel: str, problems: List[Dict[str, Any]],
                path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Where a follow-up's values come from: {kind: "out" | "d12", name, warning, refused}.
    ``warning``: what the CLI said about the parent itself, e.g. an unfinished
    optimization (opt2d12 prints "<name>: unfinished optimization ..., so the
    deck has its starting geometry"; the deck is the CLI's either way).
    ``refused``: parent_refusals of ``path`` (the staged parent), when given."""
    if mode == "cif2d12":
        return None
    name = Path(input_rel).name
    warning = next((p["message"][len(name) + 2:] for p in problems
                    if p.get("severity") == "warning" and p["message"].startswith(name + ": ")), None)
    return {"kind": "d12" if is_deck(name) else "out", "name": name, "warning": warning,
            "refused": parent_refusals(path)}


def refusal(log: str) -> str:
    """The CLI's own words when it wrote no deck: its error lines, else the log's end."""
    lines = [x.strip() for x in log.splitlines() if x.strip()]
    errs, follows = [], False
    for x in lines:
        if re.match(r"^(\[ERR\]|\[ERROR\]|ERROR|Error|\[X\])", x) or "Aborting" in x or "requires" in x.lower():
            errs.append(x)
            follows = True
        elif follows and x.startswith("- "):
            errs.append(x)          # a refusal's listed changes ("a SOC deck needs N changes:")
        else:
            follows = False
    # opt2d3's closing "No D3 file was generated." and the converter's "No D12 file was written for the N CIF
    # file(s) in <folder>." say less than the reason before them
    told = [x for x in errs if not re.search(r"No D3 file was generated\.?$|No D12 file was written for the \d+ CIF file", x)]
    errs = told or errs
    return "\n".join(errs[-6:]) if errs else "\n".join(lines[-12:])


#: a flag a CLI refusal names -> the Setup control that sets it
_REFUSAL_CONTROLS = {"--layer-group": "Layer group", "--rod-group": "Rod group", "--point-group": "Point group",
                     "--dimensionality": "Dimensionality"}


def refusal_line(text: str) -> str:
    """The last line of the CLI's refusal (``refusal``) as Setup shows it: one plain sentence, without the terminal's
    tag, an exception's class name, the converter's "Aborting D12 file creation:" or a flag. The CLI's advice after
    the first sentence names its flags; where they are Setup controls, the sentence names those instead (a symmetry
    group the converter cannot pick also points at Dimensionality, the control that asked for it)."""
    line = (text or "").strip().splitlines()[-1].strip() if (text or "").strip() else ""
    line = re.sub(r"^\[(?:ERROR|ERR|WARN|WARNING|X)\]\s*|^(?:Error|ERROR):\s*", "", line)
    line = re.sub(r"^[A-Za-z_][\w.]*(?:Error|Exception):\s*", "", line)
    line = re.sub(r"^Aborting [^:]*:\s*", "", line)
    flags = re.findall(r"--[a-z][a-z0-9-]*", line)
    first = re.split(r"(?<=[.!?])\s+(?=[A-Z])", line, maxsplit=1)[0]
    if "--" in first:                     # the flag's own clause goes; the sentence before it stays
        first = re.split(r"[;:,]?\s+(?:give|use|set|with|or|and)?\s*--[a-z]", first, maxsplit=1)[0]
    first = first.rstrip(" .;:,")
    controls = list(dict.fromkeys(_REFUSAL_CONTROLS[f] for f in flags if f in _REFUSAL_CONTROLS))
    if controls and "Dimensionality" not in controls and {"--layer-group", "--rod-group", "--point-group"} & set(flags):
        controls.append("Dimensionality")
    if controls:
        first += ": set " + (" or ".join(controls))
    return (first[:1].upper() + first[1:] + ".") if first else ""


# ---------------------------------------------------------------- charged systems: the CLI's switches
# convert (cif2d12) and opt2d12 take the same charged-system switches (their
# "charged systems" argument group); opt2d3 takes none. Setup passes them as
# switches only, on the command it runs and on the one it prints, and leaves
# every check of what they mean to the CLI (its refusal is shown as it is).
# (key, switch, kind, choices, label, hint); the order is the order on the command line.
CHARGE_FLAGS = (
    ("ion_charges", "--ion-charges", "choice", ("auto",), "Find ions",
     "Find known ions (Li+, FSI-, ...) by connectivity and give them their formal charges"),
    ("net_charge", "--net-charge", "number", None, "Net charge",
     "Net charge of the system"),
    ("site_states", "--site-states", "json", None, "Site states",
     "Per-atom shell charges as JSON (the example in the box); needs a net charge"),
    ("chemod", "--chemod", "choice", ("auto", "yes", "no"), "Modified shell charges",
     "The ions' shell charges in the starting guess · CRYSTAL: CHEMOD"),
    ("fragment_bond_scale", "--fragment-bond-scale", "number", None, "Fragment bond scale",
     "With Find ions: bonded when closer than scale × the sum of the covalent radii"),
    ("spinlock", "--spinlock", "int", None, "Locked spin (nα-nβ)",
     "nα-nβ for an odd electron count · CRYSTAL: SPINLOCK"),
    ("spinlock_cycles", "--spinlock-cycles", "int", None, "Spin-lock cycles",
     "SCF cycles the locked spin holds · CRYSTAL: SPINLOCK"),
    ("atomspin", "--atomspin", "site_map", None, "Starting spins",
     "Per-site starting spin (1 alpha, -1 beta, 0) by CIF site label (a follow-up: the deck's atom number) or "
     "element · CRYSTAL: ATOMSPIN"),
)
# what the CLI does with a switch not given (contract R4 "Not set: <what the code does>"; ion_charges.py and its
# argparse defaults); Find ions is a switch of its own (off)
CHARGE_NOT_SET = {
    "net_charge": "the ions' sum, else 0",
    "chemod": "auto",
    "fragment_bond_scale": "1.15",
    "spinlock": "inherited",
    "spinlock_cycles": "50",
    "atomspin": "from the structure's moments (.mcif) or a follow-up's parent, else none",
}
CHARGE_MODES = ("cif2d12", "opt2d12")
# the modes a switch is limited to (--atomspin: convert's sites, and a follow-up's atoms replacing its parent's spins)
CHARGE_ROW_MODES = {"atomspin": ("cif2d12", "opt2d12")}
# atom numbers and site labels belong to one structure: a batch of many takes every other switch
BATCH_CHARGE_FLAGS = tuple(f[0] for f in CHARGE_FLAGS if f[0] not in ("site_states", "atomspin"))
ATOMSPIN_SPINS = (1, 0, -1)
ATOMSPIN_FOLLOW_UP = "{switch} is not a switch of this command"
SITE_STATES_MAX = 20000


def charge_flags(raw: Any, allowed: Optional[Tuple[str, ...]] = None) -> Dict[str, Any]:
    """The charged-system switches of a request, by key ({} for none). Only
    their shape is checked here (a number is a number, a choice is one of the
    CLI's, site states are the JSON itself, never a file name); what they mean
    is the CLI's to check."""
    if raw in (None, ""):
        return {}
    keys = allowed or tuple(f[0] for f in CHARGE_FLAGS)
    if not isinstance(raw, dict) or set(raw) - set(f[0] for f in CHARGE_FLAGS):
        raise SetupError("flags are the CLI's charged-system switches: "
                         + ", ".join(f[1] for f in CHARGE_FLAGS if f[0] in keys))
    out: Dict[str, Any] = {}
    for key, switch, kind, choices, _, _ in CHARGE_FLAGS:
        v = raw.get(key)
        if key not in keys and v not in (None, "", False):
            raise SetupError(f"{switch} names atoms of one structure: set it in Calculation Setup on that file")
        if v is None or v == "" or v is False:
            continue
        if kind == "choice":
            if v not in choices:
                raise SetupError(f"{switch} is one of {', '.join(choices)}")
        elif kind in ("number", "int"):
            if isinstance(v, bool):
                raise SetupError(f"{switch} is a number")
            try:
                num = float(v)
            except (TypeError, ValueError):
                raise SetupError(f"{switch} is a {'whole ' if kind == 'int' else ''}number")
            if num != num or num in (float("inf"), float("-inf")):
                raise SetupError(f"{switch} is a number")
            if kind == "int" and not num.is_integer():
                raise SetupError(f"{switch} is a whole number")
            v = int(num) if num.is_integer() else num
        elif kind == "site_map":                # starting spins: {site label or element: 1, 0 or -1}, or "none"
            if isinstance(v, str) and v.strip().lower() == "none":
                v = "none"
            elif not isinstance(v, dict) or not v or any(not isinstance(k, str) or not k.strip() or
                                                        isinstance(x, bool) or x not in ATOMSPIN_SPINS
                                                        for k, x in v.items()):
                raise SetupError(f"{switch} is a map of site labels or elements to 1, 0 or -1, or none")
            else:
                v = {k.strip(): int(x) for k, x in v.items()}
        else:                                   # site states: the JSON text itself
            if not isinstance(v, str) or len(v) > SITE_STATES_MAX:
                raise SetupError(f"{switch} is JSON text of at most {SITE_STATES_MAX} characters")
            v = v.strip()
            if not v.startswith("["):
                raise SetupError(f'{switch} is the JSON list itself ([{{"atom": 1, "shell_charges": [...]}}]); '
                                 "Setup does not read it from a file")
        out[key] = v
    return out


def flag_args(flags: Dict[str, Any], mode: str) -> List[str]:
    """The switches as the command line takes them (none for opt2d3)."""
    if mode not in CHARGE_MODES or not flags:
        return []
    out: List[str] = []
    for key, switch, kind, _, _, _ in CHARGE_FLAGS:
        if key not in flags:
            continue
        if mode not in CHARGE_ROW_MODES.get(key, CHARGE_MODES):
            raise SetupError(ATOMSPIN_FOLLOW_UP.format(switch=switch))
        if kind == "site_map" and isinstance(flags[key], dict):
            for site, spin in flags[key].items():           # one pair per switch, as the CLI takes them
                out += [switch, "%s=%d" % (site, spin)]
        else:
            out += [switch, str(flags[key])]
    return out


# --static-kpath: opt2d3's BAND (and opt2d12's phonon dispersion) writes the static HPKOT table path of the
# space group where the seekpath package is missing (it stops there without the switch); with the package
# installed SeeK-path's path is computed either way
STATIC_KPATH_SWITCH = "--static-kpath"
STATIC_KPATH_MODES = ("opt2d3",)


def site_labels_of(cif: Path) -> List[Dict[str, Any]]:
    """The Starting spins row's sites: ``{label, element}`` per distinct CIF site label of ``cif`` (the reader
    ``mace convert`` uses: ``codes.cli._read_cif``, ``mcif.site_labels``; a magnetic CIF's spin per label as
    ``spin`` (1, -1 or 0) when one is known), ``[]`` when the file names none or cannot be read here."""
    try:
        from mace.codes import cli, schema
        atoms = cli._read_cif(Path(cif))
    except Exception:  # boundary: no ASE, or a CIF the CLI refuses (its refusal comes from the run itself)
        return []
    labels = [str(x) for x in atoms.arrays["labels"]] if atoms.has("labels") else []
    moments = list(atoms.get_initial_magnetic_moments()) if atoms.has("initial_magmoms") else [0.0] * len(labels)
    out: Dict[str, Dict[str, Any]] = {}
    for lab, sym, m in zip(labels, atoms.get_chemical_symbols(), moments):
        row = out.setdefault(lab, {"label": lab, "element": sym})
        if atoms.has("initial_magmoms"):
            row["spin"] = 0 if abs(float(m)) < 0.01 else (1 if m > 0 else -1)
    return list(out.values())


def charge_schema() -> List[Dict[str, Any]]:
    return [{"id": k, "switch": s, "kind": kind, "choices": list(c) if c else None, "label": label, "hint": hint,
             "not_set": f"Not set: {CHARGE_NOT_SET[k]}" if k in CHARGE_NOT_SET else None,
             "batch": k in BATCH_CHARGE_FLAGS,
             # a switch of some modes only names them (the others are every charged mode's: CHARGE_MODES)
             **({"modes": list(CHARGE_ROW_MODES[k])} if k in CHARGE_ROW_MODES else {})}
            for k, s, kind, c, label, hint in CHARGE_FLAGS]


# ---------------------------------------------------------------- spin-orbit coupling (SOC)
def _soc():
    from mace.codes.crystal.d12 import soc_ecp
    return soc_ecp


_ELEMENTS_CACHE: "OrderedDict[Tuple[str, int, int], Tuple[int, ...]]" = OrderedDict()


def _atomic_numbers(p: Path):
    """The elements of a structure file (CRYSTAL's ECP numbering 2xx read as xx), cached by file stamp;
    a string (why) when the file cannot be read, so a caller never takes "unread" for "no elements"."""
    try:
        s = p.stat()
    except OSError as e:
        return f"cannot read {p.name}: {e.strerror or e}"
    key = (str(p), s.st_mtime_ns, s.st_size)
    hit = _ELEMENTS_CACHE.get(key)
    if hit is None:
        from . import structures
        try:
            hit = tuple(sorted({int(z) % 100 or int(z) for z in structures.read_structure(p)["numbers"]}))
        except ModuleNotFoundError as e:
            hit = (f"cannot read the elements of {p.name}: install {e.name or 'ase'} (pip install "
                   f"{e.name or 'ase'}); MACE needs it to read this file")
        except Exception as e:      # noqa: BLE001 - reported to the caller, never read as "no elements"
            hit = f"cannot read the elements of {p.name}: {e}"
        _ELEMENTS_CACHE[key] = hit
        while len(_ELEMENTS_CACHE) > 4096:
            _ELEMENTS_CACHE.popitem(last=False)
    return hit


def stutsc_refusals(paths: Iterable[Path], name=None) -> Dict[str, Any]:
    """Which of ``paths`` hold an element whose STUTSC the CLI refuses (soc_ecp.py's table and words):
    ``{"files": n, "refused": [{"z", "symbol", "why", "files": [names]}], "all": every file has one,
    "unread": [{"file", "why"}]}``. A file whose elements cannot be read (no ase for a CIF) is listed in
    ``unread``, never taken as refusing nothing: STUTSC cannot be checked for it.
    Batch Setup and the workflow builder gray STUTSC out with it, as Setup does for its structure."""
    E = _soc()
    from mace.utils.element_palettes import SYMBOLS
    paths = list(paths)
    name = name or (lambda p: p.name)
    by_z: Dict[int, List[str]] = {}
    hit_files = set()
    unread: List[Dict[str, str]] = []
    for p in paths:
        zs = _atomic_numbers(p)
        if isinstance(zs, str):
            unread.append({"file": name(p), "why": zs})
            continue
        for z in zs:
            if z in E.STUTSC_NOT_THE_PUBLISHED_ECP:
                by_z.setdefault(z, []).append(name(p))
                hit_files.add(str(p))
    refused = [{"z": z, "symbol": SYMBOLS[z - 1] if 0 < z <= len(SYMBOLS) else f"Z={z}",
                "why": E.STUTSC_NOT_THE_PUBLISHED_ECP[z], "files": names} for z, names in sorted(by_z.items())]
    return {"files": len(paths), "refused": refused, "all": bool(paths) and len(hit_files) == len(paths),
            "unread": unread}


def soc_schema() -> Dict[str, Any]:
    """The SOC section's tables, all the CLI's own (Crystal_d12/soc_ecp.py,
    CRYSTALOptToD3): the keys, the ECP routes, the elements whose STUTSC is
    refused and why, the SMEAR width the HPCC Au runs converged with, and the
    words the CLI refuses a SOC deck with for the calculations it is not for."""
    E = _soc()
    not_for = {"OPT": E.unsupported_message("OPTGEOM"), "FREQ": E.unsupported_message("FREQCALC")}
    try:
        from mace.codes.crystal import d3_scope as D3
        two = [c for c in CALC_TYPES["opt2d3"] if c in D3.TWO_COMPONENT_D3_TYPES]
    except Exception:
        two = ["BAND", "DOSS", "CHARGE"]
    prop = ("A properties deck has no SOC setting of its own: it reads the wavefunction of its parent run. "
            f"From a two-component (SOC) run opt2d3 writes {', '.join(two)} and refuses the others "
            "(CRYSTAL23 manual sec. 6.4, p. 183).")
    for c in CALC_TYPES["opt2d3"]:
        not_for[c] = prop
    return {"keys": list(SOC_KEYS), "calcs": list(SOC_CALCS), "modes": list(SOC_MODES),
            "ecp_forms": list(E.ECP_FORMS), "soc_basis_families": list(E.SOC_BASIS_FAMILIES),
            "guesses": list(E.SOC_GUESSES),
            "stutsc_refused": {str(z): why for z, why in E.STUTSC_NOT_THE_PUBLISHED_ECP.items()},
            "metal_smear": E.SOC_METAL_SMEAR_EXAMPLE, "fmixing": E.SOC_FMIXING,
            "restart_fmixing": E.SOC_RESTART_FMIXING, "not_for": not_for,
            "properties_from_2c": two}


def check_soc_value(key: str, value: Any) -> None:
    """A SOC patch value, checked by the CLI's own checks (None removes the key)."""
    if value is None:
        return
    E = _soc()
    try:
        if key == "soc":
            if not isinstance(value, bool):
                raise SetupError("soc is true or false")
        elif key == "soc_ecp":
            E._checked_ecp_form(value)
        elif key == "soc_basis":
            E._checked_soc_basis(value)
        elif key == "soc_guess":
            E._checked_guess(value)
        elif key == "smear":
            if isinstance(value, bool):
                raise E.SocError(f"smear must be a width in hartree above 0, not {value!r}")
            E.checked_smear(value)
    except E.SocError as exc:
        raise SetupError(str(exc))


_NOT_WRITING = re.compile(r"Not writing \S+?\.d12: (.+)$")


def soc_refusal(log: str) -> Optional[str]:
    """The reason the CLI gave for not writing a deck ("Not writing <deck>: <reason>"), as it said it."""
    lines = log.splitlines()
    for k, line in enumerate(lines):
        m = _NOT_WRITING.search(line.strip())
        if m:
            said = [m.group(1).strip()]
            # a refusal that lists several changes goes on in "  - ..." lines
            for more in lines[k + 1:]:
                if not more.strip().startswith("- "):
                    break
                said.append(more.strip())
            return "\n".join(said)
    return None


def _soc_warning(message: str) -> bool:
    return bool(re.search(r"\bSOC\b|SMEAR|GUESSP|two-component", message))


def soc_guesses(mode: str, source_path: Optional[Path]) -> List[Dict[str, Any]]:
    """The starting guesses this parent allows: from scratch always; GUESSPNOSO
    (a spin-polarized 1c parent without symmetry) and GUESSPSO (a 2c parent),
    each checked by opt2d12's own soc_restart_plan, read-only, with its words
    when the parent does not allow it."""
    E = _soc()
    out: List[Dict[str, Any]] = [{"value": None, "ok": True, "reason": None}]
    if mode != "opt2d12" or source_path is None:
        return out + [{"value": g, "ok": False, "reason": E.NO_PARENT_FOR_GUESS} for g in E.SOC_GUESSES]
    import contextlib
    import io
    from mace.codes.crystal.d12 import CRYSTALOptToD12 as O
    from mace.utils.calc_detection import is_two_component_deck, is_two_component_output
    deck_parent = is_deck(source_path.name)
    d12 = source_path if deck_parent else source_path.with_suffix(".d12")
    two_c = False
    try:
        two_c = (is_two_component_deck(d12.read_text(errors="replace")) if d12.is_file() else False) or (
            not deck_parent and is_two_component_output(source_path.read_text(errors="replace")))
    except OSError:
        pass
    # where the deck would go: a name nobody has (soc_restart_plan only stats it)
    child = Path(tempfile.gettempdir()) / f"mace-soc-check-{os.getpid()}" / "child.d12"
    for g in E.SOC_GUESSES:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            problem = O.soc_restart_plan({"soc": True, "soc_guess": g, "two_component": two_c},
                                         None if deck_parent else str(source_path),
                                         str(d12) if d12.is_file() else None, str(child))[0]
        out.append({"value": g, "ok": problem is None, "reason": problem})
    return out


def soc_state(mode: str, calc: str, obj: Any, defaults_obj: Any, log: str, guesses: List[Dict[str, Any]],
              metal: Optional[str]) -> Dict[str, Any]:
    """The SOC section of one Setup run: whether it applies (a single point),
    the keys the settings file has and the parent's (or the defaults') file
    had, the starting guesses the parent allows, and from the printed
    command's run its "SOC deck:" lines and its refusal, in its words."""
    values = {k: obj[k] for k in SOC_KEYS if isinstance(obj, dict) and k in obj}
    base = {k: defaults_obj[k] for k in SOC_KEYS if isinstance(defaults_obj, dict) and k in defaults_obj}
    on = values.get("soc") is True
    return {"applies": mode in SOC_MODES and calc in SOC_CALCS, "values": values, "base": base,
            "guesses": guesses, "metal": metal,
            "changes": [ln.strip() for ln in log.splitlines() if ln.strip().startswith("SOC deck:")] if on else [],
            "refusal": soc_refusal(log) if on else None}


# ---------------------------------------------------------------- the whole run
class Request:
    """What one Setup run is asked for (from POST /api/setup/run)."""

    def __init__(self, body: Dict[str, Any]):
        src = body.get("source") or {}
        if not isinstance(src, dict):
            raise SetupError("source is {path} or {session, rev}")
        self.source = src
        self.calc_type = body.get("calc_type")
        self.mode = body.get("mode")
        answers = body.get("answers") or {}
        patches = body.get("patches") or {}
        if not isinstance(answers, dict) or not isinstance(patches, dict):
            raise SetupError("answers and patches are objects {field: value}")
        # the Magnetic order rows (MAG-SPEC §4.1) come with the answers and go to the CLI as --magnetic-* flags
        from mace.magnetic import form as magnetic_form
        try:
            self.magnetic = magnetic_form.clean(magnetic_form.values_of(answers))
        except ValueError as exc:
            raise SetupError(str(exc)) from None
        self.answers = OrderedDict((str(k), answers[k]) for k in answers if not str(k).startswith("magnetic."))
        for k, v in self.answers.items():
            if not isinstance(v, (str, int, float, bool)) or (isinstance(v, str) and len(v) > 200):
                raise SetupError(f"the answer for {k} must be a short text, number or yes/no")
        self.patches = OrderedDict((str(k), patches[k]) for k in patches)
        for k in self.patches:
            if k not in PATCH_FIELDS:
                raise SetupError(f"{k} is not a setting written into the JSON by hand")
            if k in SOC_KEYS:
                check_soc_value(k, self.patches[k])
        hj = body.get("json_text")
        if hj is not None and (not isinstance(hj, str) or len(hj) > 1_000_000):
            raise SetupError("json_text must be the settings file's text")
        self.json_text = hj
        self.preview = body.get("preview", True) is not False
        # --static-kpath (opt2d3, opt2d12): the static table path of the space group instead of SeeK-path's
        self.static_kpath = body.get("static_kpath") is True
        # a workflow step's form on a stand-in output (no real structure to run SeeK-path on): the same path,
        # by the environment (the printed command is the user's own, without it)
        self.stand_in_kpath = body.get("stand_in_kpath") is True
        # the CLI's own charged-system switches (--net-charge, --chemod, ...; charge_flags above)
        self.flags = charge_flags(body.get("flags"))
        self.form = body.get("form", True) is not False
        # who asks: "setup" (Calculation Setup's pane), which offers the basis set's 3, your own folder (its picker);
        # Batch Setup and the workflow builder do not send it
        self.host = body.get("host") if body.get("host") in ("setup",) else None
        # the GUI's Functional / Basis set settings (session > folder > user), the CLI's
        # defaults for a deck without a parent: {"functional": "", "basis_set": ""}
        sd = body.get("defaults") or {}
        if not isinstance(sd, dict) or set(sd) - {"functional", "basis_set", "rejoin", "rejoin_margin"} or any(
                not isinstance(v, (str, int, float)) or isinstance(v, bool) or len(str(v)) > 60 for v in sd.values()):
            raise SetupError("defaults is {functional, basis_set, rejoin, rejoin_margin}: short names")
        self.defaults = {k: str(sd[k]).strip() for k in ("functional", "basis_set", "rejoin", "rejoin_margin")
                         if k in sd}
        # where the page's defaults above come from, for the form document's default lines ("· this folder"), and a
        # dimensionality the page did not answer itself ("detected"): {"functional": "folder", ...}
        ds = body.get("default_sources") or {}
        if not isinstance(ds, dict) or set(ds) - set(DEFAULT_SOURCE_KEYS) or any(
                v not in tuple(SOURCE_WORDS) + (DETECTED,) for v in ds.values()):
            raise SetupError("default_sources is {%s}: folder, user, session or detected" % ", ".join(DEFAULT_SOURCE_KEYS))
        self.default_sources = dict(ds)
        self._body = body               # the server adds REJOIN_START when it stages a low-dimensional CIF

    @property
    def rejoin_start(self) -> Optional[Path]:
        """The CIF's folder whose folder file the rejoin rows read (``REJOIN_START``), else None."""
        return self._body.get(REJOIN_START)


def source_key(mode: str, path: Path) -> Tuple:
    """What the staged input depends on: the file and the siblings the CLI reads, by stat."""
    def stamp(p: Path):
        st = os.stat(p)
        return (p.name, int(st.st_mtime_ns), int(st.st_size))
    parts = [stamp(path)]
    if mode == "opt2d12":
        d12 = path.with_suffix(".d12")
        if d12.is_file():
            parts.append(stamp(d12))
        f9 = path.with_suffix(".f9")
        if f9.is_file() and not is_deck(path):
            parts.append(stamp(f9))
    elif mode == "opt2d3":
        parts += [stamp(p) for p in _d12_globs(path)]
        parts += [("sibling", n) for n in _anatase_siblings(path)]
        f9 = find_wavefunction(path)
        parts.append(("f9", f9["name"], f9["bytes"]) if f9 else ("f9", None))
    return (str(path.resolve()),) + tuple(parts)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _rejoin_default(key: str, settings: Optional[Dict[str, str]], start: Optional[Path], dflt: str,
                    src: str) -> Tuple[str, str]:
    """(default, source) of a rejoin row as ``cli.rejoin_origins`` gives it for the page's Settings value, MACE_REJOIN*,
    the folder file of ``start`` (the CIF's folder) and MACE's, with QE Setup's origin words (``code_setup``); a value
    the reader refuses leaves (dflt, src): the run's own check names it."""
    from mace.codes import cli
    from .code_setup import REJOIN_ORIGIN
    sent = tuple((settings or {}).get(k) or None for k in ("rejoin", "rejoin_margin"))
    try:
        got = dict((k, (v, o)) for k, v, o in cli.rejoin_origins(sent, ("your settings",) * 2, start=start))
    except ValueError:
        return dflt, src
    value, origin = got[key]
    where = REJOIN_ORIGIN.get(origin) or ("from the folder (%s)" % origin if origin.startswith("setup.")
                                          else "from " + origin)
    return ("%g" % value if key == "rejoin_margin" else str(value)), where


def _settings_patch(mode: str, json_text: str, defaults: Dict[str, str],
                    start: Optional[Path] = None) -> Dict[str, Any]:
    """Settings' rejoin setting (the page's defaults) as the settings file's keys of a new MOLECULE or POLYMER deck,
    so the printed command writes the same deck outside this page; a row's own value (a patch) wins over it. Where
    Settings set neither key, the rule of the CIF folder's file (``start``: mace-folder.toml's [setup] rejoin*) is
    written the same way, also in a file without a dimensionality (the detected start's, S-39): the printed command
    runs in the GUI's folder, which does not read the CIF folder's file (R267's rejoin gap)."""
    if mode != "cif2d12":
        return {}
    keys = ("rejoin", "rejoin_margin")
    given = {k: defaults[k] for k in keys if defaults.get(k)}
    folder: Dict[str, Any] = {}
    if not given and start is not None:
        from mace.utils import folder_settings
        folder = {k: str(v) for k, (v, _) in folder_settings.rejoin_values(None, start).items() if k in keys}
    if not given and not folder:
        return {}
    try:
        dim = json_value(loads_ordered(json_text), "dimensionality")
    except (ValueError, TypeError):
        return {}
    if dim in REJOIN_DECKS:
        return given or folder
    return folder if dim is None else {}


def setup_env(defaults: Dict[str, str], start: Optional[Path] = None) -> Dict[str, str]:
    """The CLI's environment for these GUI defaults: MACE_SETUP_FUNCTIONAL and
    MACE_SETUP_BASIS_SET (blank = the CLI's own default), and no folder file of
    its own (the GUI's value already is the folder's, the user's or this
    session's). Empty when the page sent none (a page from before 1.1.6). The
    rejoin rule: Settings' value, else (``start``, the CIF's folder) its folder
    file's, unless the server's environment sets MACE_REJOIN* itself."""
    if not defaults:
        return {}
    from mace.core.whole import ENV_MARGIN, ENV_REJOIN
    from mace.utils import folder_settings
    env = {folder_settings.ENV: "none"}
    for key, var in folder_settings.SETUP_ENV.items():
        env[var] = defaults.get(key.split(".", 1)[1], "")
    # Settings' rejoin setting (blank: the CLI's own, MACE_REJOIN* as the server has them, else touching)
    folder: Dict[str, Any] = {}
    if start is not None and not any(defaults.get(k) for k in ("rejoin", "rejoin_margin")):
        folder = folder_settings.rejoin_values(None, start)
    for key, var in (("rejoin", ENV_REJOIN), ("rejoin_margin", ENV_MARGIN)):
        if defaults.get(key):
            env[var] = defaults[key]
        elif key in folder and not os.environ.get(var):
            env[var] = str(folder[key][0])
    return env


def run_setup(req: Request, mode: str, calc: str, work: Path, source_path: Optional[Path], rel: Optional[str],
              src_key: Any, cache_get: Callable[[Any], Any], cache_put: Callable[[Any, Any, int], None], ctx=None,
              cif_bytes: Optional[bytes] = None, cif_name: Optional[str] = None,
              schema_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Stage, ask the CLI (its defaults, its questions, these answers), write
    the patches, then run the printed command on the result. Each CLI run's
    answer is cached by (input, mode, calc type, answers, CLI sources)."""
    t0 = time.monotonic()
    mode0 = mode                                # the form document's mode (a low-dimensional deck reuses the name below)

    def progress(f, msg):
        if ctx is not None:
            ctx.progress(f, msg)

    progress(0.05, "Staging the input")
    req.answers = retired_question_answers(mode, calc, req.answers)
    st = stage(mode, calc, work, source_path, rel, cif_bytes, cif_name)
    # the CIF folder whose mace-folder.toml sets the rejoin rule (the server's REJOIN_START, else a CIF's own folder)
    start = req.rejoin_start
    if start is None and mode == "cif2d12" and source_path is not None and Path(source_path).suffix.lower() == ".cif":
        start = Path(source_path).parent
    st.env = setup_env(req.defaults, start)
    if req.stand_in_kpath:
        st.env = {**st.env, "MACE_STATIC_KPATH": "1", "MACE_STAND_IN_KPATH": "1"}
    base_key = (src_key, mode, calc, clirun.cli_hash(), sorted(st.env.items()))
    cmd_name = {"cif2d12": "mace convert", "opt2d12": "mace opt2d12", "opt2d3": "mace opt2d3"}[mode]

    def cached_ask(tag, rules, frac, msg, extra=()):
        key = ("setup-ask", base_key, json.dumps(rules, sort_keys=True), list(extra))
        hit = cache_get(key)
        if hit is None:
            progress(frac, msg)
            hit = ask(st, work, rules, tag, ctx, extra)
            cache_put(key, hit, len(json.dumps(hit)))
        if hit.get("error") and not absolute_mu_unanswered(mode, calc, hit):
            # a question no rule or known question names (a reworded prompt), a menu line not found:
            # stopped unanswered, never left at a default nobody chose
            raise SetupError(f"{cmd_name} did not ask what Setup expected: {driver_error(hit['error'])}. "
                             f"Set it through the CLI: {cmd_name} …")
        return hit

    if mode == "cif2d12" and calc != DEFAULT_CALC[mode] and "calc_type" not in req.answers:
        # convert asks for the calculation type: SP and FREQ are answers, like any other
        req.answers = OrderedDict([("calc_type", calc)] + list(req.answers.items()))
    if req.json_text is not None and not req.form:
        defaults = survey = {"json_text": None, "questions": [], "log": ""}        # a hand-written file: the deck only
    else:
        defaults = cached_ask("defaults", list(DEFAULT_RULES[mode]), 0.15, f"Asking {cmd_name} for its defaults")
        survey = defaults if mode == "opt2d3" else cached_ask("survey", survey_rules(mode), 0.25,
                                                              f"Reading {cmd_name}'s questions")
    # an SCF level this calculation's menu does not offer (SP's Loose kept for a FREQ, whose menu has no Loose): reset,
    # as a change of calculation type resets a setting that no longer applies, and named in the result so the pane
    # drops it and says so (never asked of the CLI, which would stop at the menu)
    dropped = unoffered_answers(calc, req.answers)
    if dropped:
        req.answers = OrderedDict((k, v) for k, v in req.answers.items() if k not in {d["id"] for d in dropped})
    problems: List[Dict[str, Any]] = []
    current = None
    asked = None
    charge = flag_args(req.flags, mode)          # the charged-system switches, on every command
    # Magnetic order: its flags (--magnetic-order not-set when the row is unset: the question is never met)
    mag, mag_blocked = magnetic_args(req, mode, st.tree / st.input_rel)
    if req.static_kpath and mode in STATIC_KPATH_MODES:
        charge = charge + [STATIC_KPATH_SWITCH]
    if req.json_text is not None:
        final = req.json_text
        source_of_json = "hand"
    elif req.answers or req.flags or charge or (mag and mag[1] != MAGNETIC_NOT_SET):
        asked = cached_ask("answers", answer_rules(mode, custom_basis_answers(spolbp_reference_answers(req.answers, source_path, rel),
                                                                           source_path, rel)), 0.35,
                           f"Answering {cmd_name}'s questions", charge + mag)
        final = asked.get("json_text")
        current = asked.get("questions")
        source_of_json = "answers"
    else:
        final = defaults.get("json_text")
        source_of_json = "defaults"
    base_run = asked if asked is not None else defaults
    if final is None and absolute_mu_unanswered(mode, calc, base_run):
        # TRANSPORT with no trustworthy E_F: the CLI asks for absolute μ, which has no default. The form
        # shows what it asked (with the two rows) and the run waits for both energies
        out = _refused(mode, calc, st, ABSOLUTE_MU_REFUSAL, base_run, defaults, survey, schema_info, req, charge)
        form = build_form(mode, calc, survey.get("questions") or [], current, None, None, req.answers,
                          req.patches, schema_info) if req.form else []
        ids = [r["id"] for r in form]
        lo, hi = ABSOLUTE_MU_FIELDS
        if lo in ids and hi not in ids:
            # stopped at the minimum: the CLI asks the maximum right after it (d3_interactive), so both rows show
            f = FIELD[hi]
            form.insert(ids.index(lo) + 1, {**form[ids.index(lo)], "id": f.id, "label": f.label, "hint": f.hint,
                                            "question": f.label + ":", "default": None, "value": None, "raw": None,
                                            "answered": hi in req.answers, "changed": hi in req.answers})
        out.update(save_blocked=ABSOLUTE_MU_REFUSAL, refused=ABSOLUTE_MU_REFUSAL, form=form,
                   problems=[{"severity": "error", "source": "Setup", "field": lo, "message": ABSOLUTE_MU_REFUSAL}])
        _form_document(out, req, mode, calc, None, st)
        out["elapsed"] = round(time.monotonic() - t0, 3)
        out["dropped_answers"] = dropped
        return out
    if final is None and mode == "opt2d3" and calc == "SPOLBP":
        # SPOLBP without a reference that fits (none given, another cell, ...): the form keeps the questions asked,
        # so the Reference structure row is there to fill, and the CLI's reason is the row's problem
        why = refusal(base_run.get("log") or "").replace("give it with --reference FILE", __import__("mace.codes.crystal.properties.spolbp", fromlist=["GUI_HOW"]).GUI_HOW)
        out = _refused(mode, calc, st, why, base_run, defaults, survey, schema_info, req, charge)
        form = build_form(mode, calc, survey.get("questions") or [], current, None, None, req.answers,
                          req.patches, schema_info) if req.form else []
        out.update(form=form, problems=[{"severity": "error", "source": "Setup", "field": "spolbp_reference",
                                         "message": out["save_blocked"]}],
                   reference_candidates=reference_candidates(source_path, rel))
        if not str(req.answers.get("spolbp_reference") or "").strip():
            out["needs_input"] = "reference"        # the footer's state line: the reference is still to be chosen
            # nothing is wrong yet: the row says what to do (the CLI's reason stays for a reference that does not fit)
            out["problems"] = [{"severity": "info", "source": "Setup", "field": "spolbp_reference",
                                "message": SPOLBP_CHOOSE}]
            out["save_blocked"] = SPOLBP_CHOOSE      # the pane's line over the form: what to do, not the CLI's error
        _form_document(out, req, mode, calc, None, st)
        out["elapsed"] = round(time.monotonic() - t0, 3)
        out["dropped_answers"] = dropped
        return out
    if final is None:
        why = refusal(base_run.get("log") or "")
        out = _refused(mode, calc, st, why, base_run, defaults, survey, schema_info, req, charge + mag)
        if mode == "cif2d12":
            magnetic_result(out, req, None, st, mag, None, out["problems"])
        _form_document(out, req, mode, calc, None, st)
        out["elapsed"] = round(time.monotonic() - t0, 3)
        out["dropped_answers"] = dropped
        return out
    final, changed = apply_patch(final, {**_settings_patch(mode, final, req.defaults, start), **req.patches})
    bad = validate(mode, final)
    if bad:
        raise SetupError("; ".join(bad))
    try:
        obj = json.loads(final)
    except json.JSONDecodeError:
        obj = None
    try:
        defaults_obj = json.loads(defaults["json_text"]) if defaults.get("json_text") else None
    except json.JSONDecodeError:
        defaults_obj = None
    form = build_form(mode, calc, survey.get("questions") or [], current, obj, defaults_obj, req.answers, req.patches,
                      schema_info, settings=req.defaults, rejoin_start=req.rejoin_start) if req.form else []
    if mode == "cif2d12":
        _mark_detected(form, defaults.get("log") or "")
    km = next((r for r in form if r["id"] == "k_mesh"), None) if req.host == "setup" else None
    if mode == "cif2d12" and km is not None:
        # the pane's k-point mesh: first in its section (round 49, as QE's pane), 1 - From the structure (<mesh>) with the
        # SHRINK the CLI writes for auto with these answers (this run's deck, or one more run without the typed mesh)
        k_mesh_first(form)
        typed = str(req.answers.get("k_mesh", "auto")).strip().lower() not in ("", "auto")
        deck = base_run.get("deck")
        if typed:
            rest = OrderedDict((k, v) for k, v in req.answers.items() if k != "k_mesh")
            deck = defaults.get("deck") if not rest and not charge else cached_ask(
                "kauto", answer_rules(mode, custom_basis_answers(spolbp_reference_answers(rest, source_path, rel),
                                                                          source_path, rel)), 0.4,
                f"Asking {cmd_name} for its mesh from the structure", charge + mag).get("deck")
        _k_mesh_choices(form, _shrink_of(deck) if deck else None)
    kp = next((r for r in form if r["id"] == "k_points_for_all_files"), None) if req.host == "setup" else None
    if mode == "opt2d12" and kp is not None:
        # a follow-up's k-point mesh first in its section, as a structure's (U-016 g)
        form.remove(kp)
        form.insert(next((i for i, r in enumerate(form) if r["section"] == kp["section"]), len(form)), kp)
    parent_source = _follow_sources(form, st) if mode == "opt2d12" else None
    args = with_magnetic(batch_args(st) + charge, mag)
    result: Dict[str, Any] = {
        "mode": mode, "calc_type": calc, "json_text": final, "json_sha256": _sha(final),
        "defaults_sha256": _sha(defaults["json_text"]) if defaults.get("json_text") else None,
        "defaults_json": defaults.get("json_text"),
        "json_source": source_of_json, "patched": changed, "form": form,
        "command": command_line(args), "argv": args, "json_rel": st.json_rel, "input_rel": st.input_rel,
        "f9": st.f9, "notes": st.notes, "problems": problems, "deck": None, "deck_name": None, "decks": [],
        "transcript": [{"q": Question(q).last[-160:], "a": q.get("answer")} for q in (current or [])][-60:],
    }
    if parent_source:
        result["parent_source"] = parent_source
    brow = next((r for r in form if r["id"] == "basis_set"), None)
    if brow is not None and req.host == "setup":
        # the folders option 3 offers (the served folder's, listed here: the file list holds no folders)
        key = ("setup-basis-folders", str(served_root(source_path, rel)), int(time.time() // 30))
        folders = cache_get(key)
        if folders is None:
            folders = basis_folders(served_root(source_path, rel))
            cache_put(key, folders, 64 * len(folders) + 64)
        result["basis_folders"] = folders
    elif brow is not None:
        no_folder_picker(form)
    # Setup always pipes its answers: the CLI's note about piped answers is not the user's (its lines that name each
    # setting that differs from the parent stay)
    problems += [x for x in problems_from(base_run.get("log") or "", row_words=True)
                 if not x["message"].startswith(PIPED_ANSWERS_NOTE)]
    if mode == "opt2d3" and calc == "SPOLBP":
        result["reference_candidates"] = reference_candidates(source_path, rel)
    if mode == "opt2d3" and calc == "DOSS":
        doss_window_note(result.get("form") or [], base_run.get("log") or "", problems)
    result["parent"] = parent_info(mode, st.input_rel, problems, st.tree / st.input_rel)
    if mode == "cif2d12":
        result["site_labels"] = site_labels_of(st.tree / st.input_rel)
    elif mode == "opt2d12":                         # a follow-up's atoms by number, with its parent's spins (F456-128)
        from mace.codes.crystal.d12.CRYSTALOptToD12 import followup_atomspin_sites
        result["site_labels"] = followup_atomspin_sites(st.tree / st.input_rel)
    if mode == "opt2d3" and st.f9:
        problems.append({"severity": "info", "source": "Setup", "field": None,
                         "message": f"The preview did not copy {st.f9['name']} ({_mb(st.f9['bytes'])}); Write Input copies "
                                    "it."})
    for n in st.notes:
        problems.append({"severity": "info", "source": "Setup", "message": n})
    if mode == "cif2d12":
        note = cache_get(("setup-p1", base_key))
        if note is None:
            note = p1_note(st.tree / st.input_rel) or ""
            cache_put(("setup-p1", base_key), note, 256)
        try:
            chosen = json.loads(final) if final else {}
            kind = str(chosen.get("dimensionality") or "").upper()
        except (ValueError, AttributeError):
            chosen, kind = {}, ""
        if kind in ("MOLECULE", "POLYMER"):
            from mace.utils.lowdim_groups import LOW_DIM_SYMMETRY_DEFAULT
            mode = str(chosen.get("low_dim_symmetry") or LOW_DIM_SYMMETRY_DEFAULT.get(kind, "NONE")).upper()
            if mode == "AUTO":
                # the deck is in the point or rod group the converter finds: its own lines say so
                note = ""
        if note:
            # the CLI's bare "Space group mismatch!" says the same thing, with less
            problems[:] = [p for p in problems if not p["message"].lower().startswith("space group mismatch")]
            problems.append({"severity": "info", "source": "Setup", "message": note, "action_id": "save_symmetrized"})
    if req.preview:
        key = ("setup-preview", base_key, _sha(final), charge + mag)
        p = cache_get(key)
        if p is None:
            progress(0.6, f"Running {command_line(args)}")
            p = run_printed(st, final, ctx, charge, magnetic=mag)
            cache_put(key, p, len(json.dumps(p)))
        progress(0.9, "Reading the deck")
        if p["code"] != 0 or not p["decks"]:
            why = refusal(p["log"])
            result.update(deck=None, deck_name=None, log=p["log"][-6000:], refused=why, refused_line=refusal_line(why))
            problems.insert(0, {"severity": "error", "source": "Setup", "message": f"The CLI wrote no deck: {refusal_line(why)}"})
        else:
            main = p["decks"][0]
            result.update(deck=main["text"], deck_name=main["name"], decks=p["decks"], log=p["log"][-6000:])
            if mode == "cif2d12":
                result["shrink"] = _shrink_of(main["text"])
            # the control route: the interactive run's own deck against the printed command's
            ctrl = base_run.get("deck")
            if source_of_json != "hand" and not req.patches and ctrl is not None:
                same = ctrl == main["text"]
                result["control_same"] = same
                if not same:
                    problems.append({"severity": "warning", "source": "Setup",
                                     "message": f"{cmd_name} writes a different deck when it asks than from its saved "
                                                "settings (a CLI finding: the saved-settings deck is shown)"})
    if mode in SOC_MODES:
        _soc_section(result, mode, calc, obj, defaults_obj, p if req.preview else None, source_path, st,
                     base_key, cache_get, cache_put, problems)
    if mode == "opt2d3" and calc == "BAND" and req.preview:
        kp_info = _kpath_info(st, final, req, result, base_key, cache_get, cache_put, ctx, source_path, charge)
        if kp_info is not None:
            result["kpath"] = kp_info
            for e in kp_info["errors"]:
                problems.insert(0, {"severity": "error", "source": "Setup", "field": "band_path", "message": f"k-path: {e}"})
            for w in kp_info["warnings"]:
                problems.append({"severity": "warning", "source": "Setup", "field": "band_path", "message": f"k-path: {w}"})
    if mode0 == "cif2d12":
        magnetic_result(result, req, obj, st, mag, mag_blocked, problems)
    elif mode0 == "opt2d12":
        magnetic_follow_result(result, req, source_path, mag)
    _form_document(result, req, mode0, calc, obj, st)
    result["elapsed"] = round(time.monotonic() - t0, 3)
    result["dropped_answers"] = dropped
    return result


def k_mesh_first(form: List[Dict[str, Any]]) -> None:
    """The k-point mesh row first in its section (round 49, as QE's pane); its choices: ``_k_mesh_choices``."""
    km = next((r for r in form if r["id"] == "k_mesh"), None)
    if km is not None:
        form.remove(km)
        form.insert(next((i for i, r in enumerate(form) if r["section"] == km["section"]), len(form)), km)


def no_folder_picker(form: List[Dict[str, Any]]) -> None:
    """A host without a folder picker (Batch Setup, the workflow builder, the follow-up of another code's run): the
    Basis set list keeps a folder already set only."""
    brow = next((r for r in form if r["id"] == "basis_set"), None)
    if brow is not None:
        brow["options"] = [o for o in brow["options"] if not (o.get("custom") and o["head"] == CUSTOM_BASIS)]


#: the defaults screen's line for the kind mace convert detected from the CIF's vacuum (DIM1,
#: d12_interactive.dimensionality_line): "Dimensionality: 2D (slab) (detected): SLAB"
_DETECTED_KIND = re.compile(r"^Dimensionality: .+ \(detected\): ([A-Z]+)\s*$", re.M)


def _mark_detected(form: List[Dict[str, Any]], log: str) -> None:
    """The Dimensionality row's ``detected``: the kind the run with no answer says it detected (its defaults screen),
    which the form document marks and names as the source of the row's default (S-39, round 224 item 1)."""
    m = _DETECTED_KIND.search(log)
    row = next((r for r in form if r["id"] == "dimensionality"), None)
    if m and row is not None and any(o.get("head") == m.group(1) for o in row.get("options") or []):
        row["detected"] = m.group(1)


def _soc_section(result, mode, calc, obj, defaults_obj, p, source_path, st, base_key, cache_get, cache_put,
                 problems) -> None:
    """result["soc"] (soc_state), and the CLI's SOC warnings and refusal as
    Problems on the SOC section (field "soc"): the preview run's own lines."""
    key = ("setup-soc", base_key)
    hit = cache_get(key)
    if hit is None:
        metal = None
        if mode == "opt2d12" and source_path is not None and not is_deck(source_path.name):
            from mace.codes.crystal.d12 import CRYSTALOptToD12 as O
            metal = O.soc_parent_metal(str(source_path))
        hit = {"guesses": soc_guesses(mode, source_path), "metal": metal}
        cache_put(key, hit, len(json.dumps(hit)))
    log = (p or {}).get("log") or ""
    soc = soc_state(mode, calc, obj, defaults_obj, log, hit["guesses"], hit["metal"])
    result["soc"] = soc
    if soc["values"].get("soc") is not True:
        return
    if soc["refusal"]:
        problems[:] = [x for x in problems if not (x["severity"] == "error" and x["message"].startswith("The CLI wrote no deck"))]
        problems.insert(0, {"severity": "error", "source": "Setup", "field": "soc",
                            "message": f"The CLI wrote no deck: {soc['refusal']}"})
    seen = {x["message"] for x in problems}
    # the CLI's SOC warnings whole: the measured numbers are at their end
    for w in problems_from(log, limit=4000):
        if _soc_warning(w["message"]) and w["message"] not in seen:
            problems.append({**w, "field": "soc"})
            seen.add(w["message"])


def _band_path_module():
    try:
        from mace.codes.crystal.d3 import d3_band_path
    except ImportError:
        from mace.codes.crystal.d3 import d3_band_path
    return d3_band_path


def _kpath_info(st, final: str, req: "Request", result: Dict[str, Any], base_key, cache_get, cache_put, ctx,
                source_path=None, charge=()):
    """The k-path editor's data: the segments the unedited settings compute (from that deck), the
    edit (band_path) and what is wrong with it. The unedited deck is the preview without band_path
    (cached like any preview: usually the one shown before the first edit)."""
    kp = _band_path_module()
    edit = req.patches.get("band_path")
    deck = result.get("deck")
    if edit is not None:
        plain_json, _ = apply_patch(final, {"band_path": None})
        # the main preview's key (charge included): usually the preview shown before the first edit
        key = ("setup-preview", base_key, _sha(plain_json), charge)
        p = cache_get(key)
        if p is None:
            p = run_printed(st, plain_json, ctx, charge)
            cache_put(key, p, len(json.dumps(p)))
        deck = p["decks"][0]["text"] if p.get("code") == 0 and p.get("decks") else None
    parsed = kp.parse_band_deck(deck) if deck else None
    if not parsed or not parsed["segments"]:
        return None
    # a slab or a polymer: added points keep their non-periodic k components 0 (manual p. 309, note 3)
    dim = _kpath_dimensionality(source_path)
    errors, warnings = (kp.validate(edit, parsed["segments"], need_k=not parsed["labels_mode"], dimensionality=dim)
                        if edit is not None else ([], []))
    return {"computed": parsed["segments"], "edited": edit, "errors": errors, "warnings": warnings,
            "labels_mode": parsed["labels_mode"], "dimensionality": dim}


def _kpath_dimensionality(source_path) -> int:
    """3, 2 (slab), 1 (polymer) or 0 of the parent .out, read by the one CRYSTAL reader (3 when unknown)."""
    if source_path is None:
        return 3
    from mace.codes.crystal.dimensionality import of_output
    dim = of_output(source_path)[0]
    return 3 if dim is None else dim


def _mb(n: int) -> str:
    return f"{n / 2**20:.0f} MB" if n >= 2**20 else f"{n / 1024:.0f} KB" if n >= 1024 else f"{n} B"


def _k_mesh_choices(form: List[Dict[str, Any]], auto: Optional[str]) -> None:
    """The k-point mesh row's 1 - From the structure (<mesh>), with the mesh the CLI computes for auto."""
    if auto and " / " in auto:
        auto = auto.split(" / ", 1)[1]                 # "0 32 / 16 16 1": the mesh per axis, as the builder shows it
    for r in form:
        if r["id"] == "k_mesh":
            if auto:
                r["choices"][0]["label"] = f"{K_MESH_AUTO} ({auto})"
                r["auto_mesh"] = auto


# the follow-up rows whose default is not the parent's: GUESSP's restart (opt2d12 asks it; CRYSTAL starts from the atoms)
NOT_FROM_PARENT = ("guessp_restart",)


def _follow_sources(form: List[Dict[str, Any]], st: "Staged") -> str:
    """Each opt2d12 row's default line names its real source: "parent deck" for the settings read from the parent's
    .d12 (a deck, or the one beside the .out), "parent output" for those the CLI reads from the .out alone; the
    Method and k-points and SCF rows (and an OPT parent's Optimization rows) are the parent's, the others keep their
    DEFAULT_SOURCE ("· MACE", "· CRYSTAL default"). Display only."""
    tree = st.tree / st.input_rel
    d12 = tree if is_deck(st.input_rel) else tree.with_suffix(".d12")
    try:
        text = d12.read_text(errors="replace") if d12.is_file() else ""
    except OSError:
        text = ""
    src = "parent deck" if text else "parent output"
    parent_opt = "OPTGEOM" in {ln.strip().upper() for ln in text.splitlines()}
    for r in form:
        if r["id"] in NOT_FROM_PARENT or r["id"].startswith("q:"):
            continue
        if r["section"] in ("Method", "k-points and SCF") or (r["section"] == "Optimization" and parent_opt):
            r["source"] = src
            if r["id"] == "k_points_for_all_files":
                r["unset"] = "the parent's mesh"
    return src


def _refused(mode, calc, st, why, base_run, defaults, survey, schema_info, req, charge=()) -> Dict[str, Any]:
    """The CLI wrote no settings: its refusal is the answer (no f9, no seekpath, ...)."""
    msg = why.splitlines()[-1] if why else "the CLI stopped"
    if mode == "opt2d3" and st.f9 is None and re.search(r"wavefunction|fort\.9", base_run.get("log") or "", re.I):
        name = Path(st.input_rel).name
        stem = Path(st.input_rel).stem
        msg = (f"opt2d3 writes no {calc} deck without {d3_base(stem)}_sp.f9 (or fort.9) beside {name} "
               f"(the wavefunction of the SCF run)")
    args = batch_args(st) + list(charge)
    return {"mode": mode, "calc_type": calc, "json_text": None, "json_sha256": None, "form": [], "refused": why,
            "deck": None, "deck_name": None, "decks": [], "log": (base_run.get("log") or "")[-6000:],
            "command": command_line(args), "argv": args, "json_rel": st.json_rel, "input_rel": st.input_rel,
            "f9": st.f9, "notes": st.notes, "save_blocked": msg, "parent": parent_info(mode, st.input_rel, [], st.tree / st.input_rel),
            "problems": [{"severity": "error", "source": "Setup", "message": msg}]}


# ---------------------------------------------------------------- the form as a mace.optionform/1 document
# Round 224 item 3 (UXR2-SF1, CODES section 11 J4 and J6, section 12 A6): the rows build_form makes, adapted to the
# shape schema_form.js draws for every code. A view only: no question, answer, default or deck changes, and
# schema() is the same; run_setup's result carries the document as "optionform" and, for each field, where the
# page posts its value as "post" (answers, patches or flags).
OPTIONFORM = "mace.optionform/1"
# (id, label, advanced) in the form's order; a row's section is its legacy name's id ("k-points and SCF": kscf)
FORM_SECTIONS = (
    ("calculation", "Calculation", False), ("structure", "Structure", False), ("method", "Method", False),
    # reserved for the magnetic order's fields (MAG): declared here, nothing is built in it yet
    ("magnetic", "Magnetic order", False),
    ("kscf", "k-points and SCF", False), ("freq", "Frequencies", False), ("opt", "Optimization", False),
    ("band", "BAND", False), ("doss", "DOSS", False), ("transport", "TRANSPORT", False), ("orbitals", "ORBITALS", False),
    ("charge_potential", "CHARGE/POTENTIAL", False), ("charge_density", CHARGE_SEC, False), ("potential", POTENTIAL_SEC, False),
    ("coop", "COOP", False), ("xfac", "XFAC", False),
    ("spolbp", "SPOLBP", False), ("charged", "Charged system", False), ("soc", "Spin-orbit coupling", False),
    ("other", "Other questions", True))
SECTION_ID = {label: sid for sid, label, _ in FORM_SECTIONS}
# where each kind of row's value is posted (the request body's field)
POST_OF = {"cli": "answers", "patch": "patches"}
# a hint that says what to do before the row can be filled stays in sight as the field's note (C3-552)
NOTE_HINTS = (CUSTOM_BASIS_HINT, SPOLBP_REFERENCE_HINT)
NOTE_ROWS = ("spolbp_reference",) + ABSOLUTE_MU_FIELDS
# a row whose value is a file of the served folder (the result's reference_candidates lists them)
FILE_ROWS = ("spolbp_reference",)
# a choice offered later reads so in the GUI (the CLI keeps "(not available: later)")
LATER_SHOWN = "not available yet"
# the charged-system switches as fields: "charge.<key>" (the Locked spin row is a question of its own, "spinlock")
CHARGE_FIELD = "charge."
CHARGED_ROW = ("charged", "Charged system", "the charged-system switches of mace convert and mace opt2d12")
# the Charged system section's note (U-014 a)
CHARGED_NOTE = "Net charge, ion charges and starting spins."
CHARGE_ADVANCED = ("site_states", "chemod", "fragment_bond_scale", "spinlock_cycles")
# the Spin-orbit coupling section's note where the switch does not apply (CA-42; the CLI's own refusal is unchanged)
SOC_NOT_FOR_OPT = "Spin-orbit coupling is not offered for an optimization: CRYSTAL23 refuses such a deck."
SOC_NOT_FOR_PROPERTIES = "Spin-orbit coupling follows the parent run."
SOC_ROWS = (("soc", "Spin-orbit coupling", "a two-component SCF with the spin-orbit terms · CRYSTAL: TWOCOMPON",
             "CRYSTAL default"),
            ("soc_ecp", "Spin-orbit ECP", "where the spin-orbit terms come from", "MACE"),
            ("soc_basis", "Official SOC basis", "the official SOC basis set in place of the ECP's terms", "MACE"),
            ("soc_guess", "Starting guess", "the CLI checks the parent · CRYSTAL: GUESSP", "MACE"),
            ("smear", "Smearing for metals", "empty: none (the CLI never adds it); {smear} Ha converged fcc Au · "
             "CRYSTAL: SMEAR", "CRYSTAL default"))
SOC_ADVANCED = ("soc_guess", "smear")
SOC_CHOICES = {"soc_ecp": (("inpsoc", "INPSOC", "the CLI's default: the ECP's SOC terms written into the deck"),
                           ("stutsc", "STUTSC", "CRYSTAL's internal Stuttgart SOC ECPs")),
               "soc_guess": (("guesspso", "GUESSPSO", "from the parent's two-component run"),
                             ("guesspnoso", "GUESSPNOSO", "from the parent's spin-polarized run without symmetry"))}
SOC_NOT_SET = {"soc": "off", "soc_ecp": "INPSOC", "soc_basis": "none", "soc_guess": "from scratch", "smear": "none"}


def _section_id(label: str) -> str:
    return SECTION_ID.get(label) or re.sub(r"[^a-z0-9]+", "_", str(label).lower()).strip("_") or "other"


def _choice_label(fid: str, o: Dict[str, Any]) -> str:
    """A menu option's words as the pane lists them (panel.js optionText), without its number and without
    "(not available)": the Dimensionality's wording, the GUI's name of an option, what an optimization type moves."""
    head = o.get("text") if fid == "dimensionality" and o.get("text") else o.get("shown") or o["head"]
    vals = None if fid in PRESET_FIELDS else o.get("values")
    return f"{head} ({vals})" if vals else str(head)


def _short_label(fid: str, o: Dict[str, Any]) -> str:
    """A menu option as a default line names it (panel.js shortText): its words without the number."""
    return str(o["text"] if fid == "dimensionality" and o.get("text") else o.get("short") or o.get("shown") or o["head"])


def _row_option(row: Dict[str, Any], head: Any) -> Optional[Dict[str, Any]]:
    return next((o for o in row.get("options") or [] if head is not None and o["head"] == head), None)


def default_line(row: Dict[str, Any], follow: bool, parent: str = "out") -> Tuple[Any, str]:
    """(the default's words, the default line) of an unchanged legacy row: the rule of model.js badge (contract R4),
    "Default <default> <unit> · <source>", "Not set: <what the code does>", "Not set · <source>", a follow-up's
    "· parent deck" / "· parent output"; the default named without its menu number (one wording for the codes)."""
    src = row.get("source") or ""
    dopt = _row_option(row, row.get("default")) if row.get("kind") == "menu" else None
    shown = _short_label(row["id"], dopt) if dopt else row.get("shown", row.get("default"))
    if isinstance(shown, str):
        shown = re.sub(r"^\d+ - ", "", shown)          # the k-point mesh's "1 - From the structure"
    if not src:
        old = f"parent .{parent}" if parent in ("out", "d12") else "parent"
        return shown, f"from {old}" if follow else "default"
    if shown is None or shown == "":
        return shown, f"Not set: {row['unset']}" if row.get("unset") else f"Not set · {src}"
    return shown, f"Default {shown}{' ' + row['unit'] if row.get('unit') else ''} · {src}"


def _row_value(row: Dict[str, Any], obj: Any) -> Any:
    """The value a row holds now, as the page posts it: a menu's option name, True or False for a yes/no, the text
    of a value; a settings-file key the file does not hold is None, and so is a value question nobody answered whose
    settings file holds no value for it (its bracket default, "[as the file says]", is the line's, not an answer)."""
    if row.get("how") == "patch" and obj is not None and json_value(obj, row["id"]) is None:
        return None
    f = FIELD.get(row["id"])
    if row.get("kind") == "value" and row.get("how") == "cli" and not row.get("answered") and not (
            obj is not None and f is not None and any(json_value(obj, k) is not None for k in f.keys)):
        return None
    v = row.get("value")
    if row.get("kind") == "yesno":
        return None if v is None else v in (True, "Yes", "y", "yes")
    return None if v is None else str(v)


def _row_field(row: Dict[str, Any], obj: Any, follow: bool, parent: str, sources: Dict[str, str]) -> Dict[str, Any]:
    fid, kind = row["id"], row.get("kind")
    value = _row_value(row, obj)
    shown, line = default_line(row, follow, parent)
    initial = line if shown is None or shown == "" else str(shown)
    opts = row.get("options") or []
    vopt = _row_option(row, value) if kind == "menu" else None
    display = (_short_label(fid, vopt) if vopt else ("Yes" if value else "No") if isinstance(value, bool)
               else None if value is None else _short_value(value))
    changed = bool(row.get("changed"))
    unit = f" {row['unit']}" if row.get("unit") else ""
    det = row.get("detected") if fid == "dimensionality" else None
    if fid == "dimensionality" and sources.get(fid) == DETECTED:
        # a dimensionality detected from the structure (the page sent no answer for it): not the user's, and said so
        # also where the CLI's own default is that kind (the converter-first run on a slab, chain or molecule)
        line, initial = f"{display or value} · detected from the structure", display
    elif det and not changed and value in (None, det):
        # the kind mace convert detects, unanswered (a 3D crystal's too): its default line names the structure
        dopt = _row_option(row, det)
        initial = _short_label(fid, dopt) if dopt else det
        line = f"{initial} · detected from the structure"
    elif changed:
        line = f"Default {display if display is not None else 'not set'}{unit} · yours"
    elif sources.get(fid) in SOURCE_WORDS and not follow:
        line = f"Default {shown} · {SOURCE_WORDS[sources[fid]]}"
    field: Dict[str, Any] = {"key": fid, "type": "file" if fid in FILE_ROWS else
                             {"menu": "choice", "yesno": "bool"}.get(kind, "str"),
                             "label": row["label"], "section": _section_id(row.get("section") or ""),
                             "default": {"value": value, "display": display, "line": line, "initial": initial}}
    if row.get("unit"):
        field["units"] = row["unit"]
    hint, notes = row.get("hint") or "", []
    if hint and (hint in NOTE_HINTS or fid in NOTE_ROWS):
        notes.append(hint)
        hint = ""
    if hint:
        field["help"] = hint
    if row.get("note"):
        notes.append(row["note"])
    if notes:
        field["note"] = " ".join(notes)
    if row.get("disabled"):
        field["grayed"] = row["disabled"]              # the row CRYSTAL does not run here, with its reason
    if fid in CLI_ADVANCED or row.get("advanced"):
        field["advanced"] = True
    if kind == "menu":
        choices = []
        for o in opts:
            c = {"value": o["head"], "label": _choice_label(fid, o), "offered": not o.get("disabled")}
            if det and o["head"] == det:
                # marked as mace convert's defaults screen and the other codes' lists mark it (DIM1)
                from mace.codes.crystal.d12.d12_interactive import dimensionality_shown
                c["label"] = dimensionality_shown(det, det)
            if o.get("num") not in (None, ""):
                c["num"] = o["num"]
            if o.get("disabled"):
                c["reason"] = LATER_SHOWN if (o.get("text") or "") == "later" else o.get("text") or LATER_SHOWN
            if o.get("short"):
                c["short"] = o["short"]
            if fid in PRESET_FIELDS and o.get("values"):
                c["title"] = o["values"]
            choices.append(c)
        field["choices"] = choices
        groups: Dict[str, List[Any]] = OrderedDict()
        for o in opts:
            if o.get("group"):
                groups.setdefault(o["group"], []).append(o["head"])
        if groups:
            order = list(groups)
            if fid == "basis_set":                     # as the CLI's "Select basis set type": 1 EXTERNAL, 2 INTERNAL
                order.sort(key=lambda g: 0 if g.startswith("External") else 1)
            field["groups"] = [{"label": g, "values": groups[g]} for g in order]
    return field


# the Settings sources of a default (the page sends default_sources) and their words in a default line; "detected": a
# dimensionality the server answered from the structure, not the page
SOURCE_WORDS = {"folder": "this folder", "user": "your settings", "session": "this session"}
DETECTED = "detected"
DEFAULT_SOURCE_KEYS = ("functional", "basis_set", "rejoin", "rejoin_margin", "dimensionality")


def _charge_fields(flags: Dict[str, Any], rows: List[Dict[str, Any]] = (), mode: str = "") -> List[Dict[str, Any]]:
    """The Charged system section (A.6): its switch, then one field per charged-system switch of the CLI, shown while
    the switch is on; Starting spins (atomspin) is not a field here (the magnetic-order rows). Site states, CHEMOD,
    Fragment bond scale and Spin-lock cycles are Advanced (round 69 Q1), and so is a follow-up's Locked spin; one
    Locked spin control (T5): the form's own SPINLOCK row when the CLI asks it, this switch only when given."""
    set_any = any(k != "atomspin" for k in flags)
    out = [{"key": CHARGED_ROW[0], "type": "bool", "label": CHARGED_ROW[1], "section": "charged", "help": CHARGED_ROW[2],
            "default": {"value": set_any, "display": "Yes" if set_any else "No"}}]
    when = {"op": "true", "ref": "field:" + CHARGED_ROW[0]}
    scf_lock = any(r.get("id") == "spinlock" for r in rows)
    for e in charge_schema():
        if e["id"] == "atomspin" or (e["id"] == "spinlock" and scf_lock and "spinlock" not in flags):
            continue
        v = flags.get(e["id"])
        kind = {"choice": "choice", "number": "float", "int": "int"}.get(e["kind"], "str")
        not_set = e.get("not_set") or "Not set"
        shown = None if v is None else str(v)
        f = {"key": CHARGE_FIELD + e["id"], "type": kind, "label": e["label"], "section": "charged",
             "help": f"{e['hint']} · Command line: {e['switch']}", "visible_when": when,
             "default": {"value": v, "display": shown, "line": not_set if v is None else f"Default {shown} · yours",
                         "initial": not_set}}
        if e.get("choices"):
            f["choices"] = [{"value": c, "label": c, "offered": True} for c in e["choices"]]
        if e["id"] in CHARGE_ADVANCED or (e["id"] == "spinlock" and mode != "cif2d12"):
            f["advanced"] = True
        out.append(f)
    return out


def _soc_fields(mode: str, calc: str, soc: Optional[Dict[str, Any]], patches: Dict[str, Any], follow: bool,
                parent_source: str, elements: Any) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """The Spin-orbit coupling section (A.7): its fields where SOC applies (a single point), each a key of the CLI's
    settings file posted as a patch; elsewhere no field and the section's note (the GUI's own short words), but for
    the switch itself while the parent's settings (or yours) have it on, so it can be turned off. The switch's line
    names its source as every row's does: off is CRYSTAL's default ("Default No · CRYSTAL default")."""
    if mode not in SOC_MODES:
        return [], SOC_NOT_FOR_PROPERTIES if mode in MODES else None
    soc = soc or {}
    values, base = soc.get("values") or {}, soc.get("base") or {}
    applies = calc in SOC_CALCS
    if not applies and base.get("soc") is not True and patches.get("soc") is not True:
        return [], SOC_NOT_FOR_OPT
    E = _soc()
    refused = {z: why for z, why in E.STUTSC_NOT_THE_PUBLISHED_ECP.items()
               if not isinstance(elements, str) and z in (elements or ())}
    when = {"op": "true", "ref": "field:soc"}
    out = []
    for key, label, hint, src in SOC_ROWS if applies else SOC_ROWS[:1]:
        v, b = values.get(key), base.get(key)
        if key == "soc" and b is None:                 # no soc key: off, CRYSTAL's one-component SCF (the line's
            b = False                                  # default; the value stays unset: nothing is posted for it)
        source = (parent_source or "") if follow else src
        shown = None if b is None else ("Yes" if b is True else "No" if b is False else str(b))
        initial = shown if shown is not None else f"Not set: {SOC_NOT_SET[key]}"
        line = f"Default {shown} · {source}" if shown is not None else initial
        display = None if v is None else ("Yes" if v is True else "No" if v is False else str(v))
        if key in patches:
            line = f"Default {display if display is not None else 'not set'} · yours"
        f = {"key": key, "type": "bool" if key == "soc" else "float" if key == "smear" else "choice", "label": label,
             "section": "soc", "help": hint.format(smear=E.SOC_METAL_SMEAR_EXAMPLE),
             "default": {"value": v, "display": display, "line": line, "initial": initial}}
        if key != "soc":
            f["visible_when"] = when
        if key in SOC_ADVANCED:
            f["advanced"] = True
        if key == "smear":
            f["units"] = "Ha"
        if key == "soc_basis":
            f["choices"] = [{"value": fam, "label": fam, "offered": True} for fam in E.SOC_BASIS_FAMILIES]
        elif key == "soc_ecp":
            why = "; ".join(f"Z={z}: {w}" for z, w in sorted(refused.items()))
            f["choices"] = [{"value": val, "label": lab, "offered": not (val == "stutsc" and refused), "title": sub,
                             **({"reason": why} if val == "stutsc" and refused else {})}
                            for val, lab, sub in SOC_CHOICES[key]]
        elif key == "soc_guess":
            ok = {g.get("value"): g for g in soc.get("guesses") or []}
            f["choices"] = [{"value": val, "label": lab, "title": sub, "offered": bool(ok.get(val, {}).get("ok")),
                             **({"reason": ok[val]["reason"]} if val in ok and not ok[val].get("ok") else {})}
                            for val, lab, sub in SOC_CHOICES[key]]
        out.append(f)
    return out, None if applies else SOC_NOT_FOR_OPT


def to_optionform(rows: List[Dict[str, Any]], mode: str, calc: str, flags: Optional[Dict[str, Any]] = None,
                  soc: Optional[Dict[str, Any]] = None, obj: Any = None, patches: Optional[Dict[str, Any]] = None,
                  default_sources: Optional[Dict[str, str]] = None, parent: str = "out", parent_source: str = "",
                  elements: Any = (), magnetic: Optional[List[Dict[str, Any]]] = None
                  ) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """(the mace.optionform/1 document, post) of one Setup run's rows (build_form's): one field per row, keyed by the
    row's id (the posted key, "Other questions" included), in its section (FORM_SECTIONS) in the rows' order, then
    the Charged system and Spin-orbit coupling sections; ``post`` maps each key to the request field the value goes
    in (answers, patches, flags). The rows are not changed."""
    from mace import codes
    follow = mode == "opt2d12"
    sources = dict(default_sources or {})
    fields = [_row_field(r, obj, follow, parent, sources) for r in rows if not r.get("magnetic")]
    post = {r["id"]: POST_OF.get(r.get("how"), "answers") for r in rows}
    if magnetic is not None:
        # Magnetic order (CODES §12): its eight fields directly after Spin polarized, in the Method section
        at = next((i + 1 for i, f in enumerate(fields) if f["key"] == "spin"), None)
        if at is None:
            at = max((i + 1 for i, f in enumerate(fields) if f["section"] == "method"), default=len(fields))
        fields[at:at] = magnetic
    notes: Dict[str, str] = {}
    if mode in CHARGE_MODES:
        charged = _charge_fields(flags or {}, rows, mode)
        fields += charged
        post.update({f["key"]: "flags" for f in charged if f["key"].startswith(CHARGE_FIELD)})
        notes["charged"] = CHARGED_NOTE
    soc_f, soc_note = _soc_fields(mode, calc, soc, patches or {}, follow, parent_source, elements)
    fields += soc_f
    post.update({f["key"]: "patches" for f in soc_f})
    if soc_note:
        notes["soc"] = soc_note
    rank = {sid: i for i, (sid, _, _) in enumerate(FORM_SECTIONS)}
    fields.sort(key=lambda f: rank.get(f["section"], len(rank)))
    used = {f["section"] for f in fields} | set(notes)
    sections = [{"id": sid, "label": label, **({"advanced": True} if adv else {}),
                 **({"note": notes[sid]} if sid in notes else {})}
                for sid, label, adv in FORM_SECTIONS if sid in used]
    known = {s["id"] for s in sections}
    for r in rows:                                     # a section no table names: its own, after the others
        sid = _section_id(r.get("section") or "")
        if sid not in known:
            known.add(sid)
            sections.append({"id": sid, "label": r.get("section") or sid})
    code = codes.code_or_default(None)
    doc = {"schema": OPTIONFORM, "host": "setup", "subject": {"code": code, "calc_type": calc, "kind": None},
           "selection": {"axis:code": code, "axis:calc_type": calc}, "sections": sections, "fields": fields,
           "refusals": [], "substitutions": [], "values": {f["key"]: f["default"]["value"] for f in fields}}
    return doc, post


def _form_document(result: Dict[str, Any], req: "Request", mode: str, calc: str, obj: Any, st: "Staged") -> None:
    """result["optionform"] and result["post"] (contract A6) beside result["form"]."""
    elements: Any = ()
    if mode in SOC_MODES and calc in SOC_CALCS:
        elements = _atomic_numbers(st.tree / st.input_rel)        # STUTSC grayed for an element the CLI refuses
    result["optionform"], result["post"] = to_optionform(
        result.get("form") or [], mode, calc, req.flags, result.get("soc"), obj, req.patches, req.default_sources,
        "d12" if is_deck(st.input_rel) else "out", result.get("parent_source") or "", elements,
        result.pop("magnetic_fields", None))
    from mace.magnetic import form as magnetic_form    # Spin polarized follows Magnetic order (MAG-SPEC §4.1)
    magnetic_form.spin_follows(result["optionform"]["fields"], getattr(req, "magnetic", None) or {}, "spin",
                               getattr(req, "spin_by_hand", False))


# ---------------------------------------------------------------- Magnetic order (MAG-SPEC §4.1, §4.3, §4.6)
#: the order's value on a driven command when the row is unset (CODES §12: the question is never met)
MAGNETIC_NOT_SET = "not-set"
#: Antiferromagnetic or Ferrimagnetic with several orderings and none ticked: Write Input waits (§4.3)
MAGNETIC_TICK = "Tick at least one ordering."
# the flags of the last runs by their settings file's sha256 (setup/save writes the command the preview ran)
_MAGNETIC_SAVED: "OrderedDict[str, List[str]]" = OrderedDict()
_MAGNETIC_SAVED_MAX = 256


def with_magnetic(args: Sequence[str], magnetic: Sequence[str]) -> List[str]:
    """``args`` with the Magnetic order flags right after ``--batch`` (after the last argument without one), so the
    command's own paths and the charged-system switches keep their places at its end."""
    args = list(args)
    if not magnetic:
        return args
    at = args.index("--batch") + 1 if "--batch" in args else len(args)
    return args[:at] + list(magnetic) + args[at:]


def magnetic_args(req: "Request", mode: str, cif: Path) -> Tuple[List[str], Optional[str]]:
    """(the --magnetic-* flags of this run, why Write Input waits or None) for ``mace convert``: ``--magnetic-order
    not-set`` while the row is unset; Antiferromagnetic or Ferrimagnetic with nothing ticked writes nothing of the
    order (the flags of an unset row) until one ordering is ticked, unless exactly one fits (the CLI picks it).
    Nonmagnetic is the order alone: a Spin polarized answer beside it is not passed (the writer derives the spin; one
    turned off by hand is noted as ``req.spin_by_hand``). A follow-up (opt2d12, MAG-SPEC §4.7): Nonmagnetic answers
    its Spin polarized question No, Custom is its --atomspin; no flag for opt2d3."""
    from mace.magnetic import form as magnetic_form
    values = dict(getattr(req, "magnetic", None) or {})
    if values.get(magnetic_form.ORDER) == "nonmagnetic" and mode in ("cif2d12", "opt2d12"):
        req.spin_by_hand = str(req.answers.get("spin", "")).strip().lower() in ("n", "no", "false")
        req.answers.pop("spin", None)
        if mode == "opt2d12":
            req.answers["spin"] = "n"
    if mode == "opt2d12":
        return magnetic_form.atomspin_flags(values), None
    if mode != "cif2d12":
        return [], None
    if not magnetic_form.needs_pick(values):
        return magnetic_form.flags(values), None
    found = _magnetic_plan(req, cif)
    if found is None or isinstance(found, str):
        return magnetic_form.flags({}), found or MAGNETIC_TICK
    if found.blocked:
        return magnetic_form.flags({}), found.blocked["text"]
    if len(found.orderings) == 1:
        return magnetic_form.flags(values), None
    return magnetic_form.flags({}), MAGNETIC_TICK


def _magnetic_plan(req: "Request", cif: Path):
    """The study of the staged CIF for the request (MAG-SPEC §6.3), or the sentence that refuses it."""
    from mace.magnetic import cli as magnetic_cli, study
    try:
        structure = magnetic_cli.searched_structure(cif, req.answers.get("dimensionality"))
        request = study.Request.from_mapping(dict(req.magnetic))
        return study.plan(structure, request, code=_default_code(), source=cif)
    except ValueError as exc:
        return str(exc)
    except (ImportError, OSError):
        return None


def _default_code() -> str:
    from mace import codes
    return codes.code_or_default(None)


def fresh_study(out: Path, st: "Staged", extra_args: Sequence[str]) -> None:
    """A run with an order set writes its study into the staged output folder afresh: the earlier run's study
    (MACE's own staged copy, never the user's folder) would make every ordering "already written"."""
    args = list(extra_args)
    if "--magnetic-order" not in args or args[args.index("--magnetic-order") + 1] == MAGNETIC_NOT_SET:
        return
    old = out / Path(st.input_rel).stem
    if old.is_dir() and not old.is_symlink() and (old / "magnetic_orderings.json").is_file():
        shutil.rmtree(old, ignore_errors=True)


def _deck_name(out: Path, deck: Path) -> str:
    """A deck's name as Setup shows it: its file name, or ``<id>/<file name>`` inside a magnetic study."""
    try:
        rel = deck.relative_to(out)
    except ValueError:
        return deck.name
    parts = rel.parts
    return "/".join(parts[1:]) if len(parts) == 3 else deck.name


def magnetic_result(result: Dict[str, Any], req: "Request", obj: Any, st: "Staged", mag: List[str],
                    blocked: Optional[str], problems: List[Dict[str, Any]]) -> None:
    """The Magnetic order rows of Calculation Setup's own pane (its form: ``result["magnetic_fields"]`` for
    ``to_optionform`` and the rows the page writes its answers through), the flags its settings file is saved with,
    Write Input's wait (T-14's limit, a ticked ordering), and T-17 in the Problems list."""
    if result.get("json_sha256"):
        _MAGNETIC_SAVED[result["json_sha256"]] = list(mag)
        _MAGNETIC_SAVED.move_to_end(result["json_sha256"])
        while len(_MAGNETIC_SAVED) > _MAGNETIC_SAVED_MAX:
            _MAGNETIC_SAVED.popitem(last=False)
    if blocked and not result.get("save_blocked"):
        result["save_blocked"] = blocked
    if req.host != "setup" or not req.form:
        return
    from mace.magnetic import form as magnetic_form, sites, texts
    from mace.magnetic import cli as magnetic_cli
    cif = st.tree / st.input_rel
    try:
        structure = magnetic_cli.read_structure(cif)
        asks = sites.asks(structure, magnetic_cli._oxidation(cif))
    except Exception:  # boundary: a structure the reader refuses has no rows to offer (the CLI says why)
        structure, asks = None, []
    values = dict(getattr(req, "magnetic", None) or {})
    lock = magnetic_lock(req, cif, result.get("calc_type"), values)
    result["magnetic_fields"] = magnetic_form.fields(_default_code(), structure, values, lock=lock)
    custom_rows(result["magnetic_fields"], values, structure)
    ref = {k: req.source[k] for k in ("path", "session") if req.source.get(k) not in (None, "")}
    for f in result["magnetic_fields"]:
        if f["type"] == "orderings" and ref:
            f["request"] = ref                     # the document the list is made for (the host posts it)
    for f in result["magnetic_fields"]:
        result["form"].append(_magnetic_row(f, values))
    spin = json_value(obj, "is_spin_polarized") if obj is not None else None
    if spin is None and obj is not None:
        spin = json_value(obj, "spin_polarized")
    if asks and not values.get(magnetic_form.ORDER) and spin is not False:
        problems.append({"severity": "info", "source": "Setup", "field": magnetic_form.ORDER,
                         "message": texts.for_code(_default_code())["T17"].format(El=" and ".join(asks))})


def file_moments(structure) -> Optional[Dict[str, Any]]:
    """The starting pattern a structure carries (a magnetic CIF's moments; MAG-SPEC §4.8, round 235 part 4) as
    Custom's rows: ``{"values": {key: signed μB}, "sites": [{"label", "element", "moment"}]}``, one row per element
    whose atoms carry one signed moment, else per site label whose atoms do, else per atom (its number, from 1);
    None when it carries none. With no row given the command line writes the same pattern from the file
    (``mace.magnetic.orderings._user_signed``), so the rows show what is written."""
    from mace.core.structure import MOMENT_KNOWN_MUB
    from mace.magnetic import sites
    mags = [float(m) for m in (getattr(structure, "magmoms", None) or ())]
    if not any(abs(m) >= MOMENT_KNOWN_MUB for m in mags):
        return None
    labels = list(getattr(structure, "labels", None) or ()) or [None] * len(mags)
    signed = [round(m, 4) + 0.0 if abs(m) >= MOMENT_KNOWN_MUB else 0.0 for m in mags]
    by_element: "OrderedDict[str, List[int]]" = OrderedDict()
    for i, z in enumerate(structure.numbers):
        by_element.setdefault(sites.symbol(int(z)), []).append(i)
    values: Dict[str, float] = {}
    rows: List[Dict[str, Any]] = []

    def put(key: str, element: str, value: float) -> None:
        values[key] = value
        rows.append({"label": key, "element": element, "moment": value})

    for element, atoms in by_element.items():
        seen = {signed[i] for i in atoms}
        if seen == {0.0}:
            continue
        if len(seen) == 1:
            put(element, element, signed[atoms[0]])
            continue
        by_label: "OrderedDict[Any, List[int]]" = OrderedDict()
        for i in atoms:
            by_label.setdefault(labels[i], []).append(i)
        for label, members in by_label.items():
            if label and len({signed[i] for i in members}) == 1:
                put(str(label), element, signed[members[0]])
            else:
                for i in members:
                    put(str(i + 1), element, signed[i])
    return {"values": values, "sites": rows}


def custom_rows(fields: List[Dict[str, Any]], values: Dict[str, Any], structure) -> None:
    """Custom's Starting moments while Custom is chosen (MAG-SPEC §4.4, §4.8): T-2's words and button for the warning
    before a flip splits equivalent atoms (setup/magnetic.js), and the file's own pattern (``file_moments``) as the
    rows, with their values when no row is given. Both codes' forms take it (``code_setup.custom_rows``)."""
    from mace.magnetic import form as magnetic_form, texts
    f = next((x for x in fields if x.get("key") == "magnetic.moments"), None)
    if f is None or values.get(magnetic_form.ORDER) != "custom":
        return
    f["texts"] = {"T2": texts.T2, "T2_button": texts.BUTTONS["T2"]}
    own = file_moments(structure) if structure is not None else None
    if own is None:
        if structure is not None:
            # a structure without moments: one row per element, as the rows' rule says (the pane passes no elements)
            from mace.magnetic import sites
            names = list(OrderedDict.fromkeys(sites.symbol(int(z)) for z in structure.numbers))
            f["sites"] = [{"label": el, "element": el, "moment": None} for el in names]
        return
    f["sites"] = own["sites"]
    if not values.get("magnetic.moments"):
        f.setdefault("default", {})["value"] = dict(own["values"])


def _magnetic_row(f: Dict[str, Any], values: Dict[str, Any]) -> Dict[str, Any]:
    """The pane's row of one Magnetic order field (the page writes its value through it): its default as the other
    rows give theirs (``source``, ``default``, ``shown``, ``unset``), so the row's line is the field's default line
    and an unchanged value is never posted."""
    from mace.magnetic import form as magnetic_form
    kind = {"choice": "menu", "bool": "yesno"}.get(f["type"], "value")
    row = {"id": f["key"], "label": f["label"], "section": "Method", "how": "cli", "kind": kind,
           "value": values.get(f["key"]), "default": None, "magnetic": True, "source": magnetic_form.ORIGIN}
    d = f.get("default") or {}
    line = d.get("line") or ""
    if kind == "yesno":
        row["default"] = row["shown"] = "No"
    elif line.startswith("Not set: "):
        row["unset"] = line[len("Not set: "):]
    elif line.startswith("Default "):
        row["default"] = row["shown"] = d.get("initial")
        if f.get("units") and " %s · " % f["units"] in line:
            row["unit"] = f["units"]
    return row


def magnetic_follow_result(result: Dict[str, Any], req: "Request", source_path: Optional[Path],
                           mag: List[str]) -> None:
    """A follow-up's Magnetic order rows in Calculation Setup's pane (MAG-SPEC §4.7; ``form.follow_up``): the order
    with its default line T-29 (the parent's ordering when its deck is in a study, ``study.find``), Ferromagnetic,
    Antiferromagnetic and Ferrimagnetic grayed with T-18, T-30 for Nonmagnetic on a spin-polarized parent, and
    Custom's rows on the parent's atoms (``site_labels``); the --atomspin of Custom kept for setup/save."""
    if result.get("json_sha256"):
        _MAGNETIC_SAVED[result["json_sha256"]] = list(mag)
        _MAGNETIC_SAVED.move_to_end(result["json_sha256"])
        while len(_MAGNETIC_SAVED) > _MAGNETIC_SAVED_MAX:
            _MAGNETIC_SAVED.popitem(last=False)
    if req.host != "setup" or not req.form or source_path is None:
        return
    from mace.magnetic import form as magnetic_form, study
    deck = Path(source_path) if is_deck(source_path.name) else Path(source_path).with_suffix(".d12")
    found = study.find(deck) if deck.is_file() else None
    try:
        text = deck.read_text(errors="replace") if deck.is_file() else ""
    except OSError:
        text = ""
    spin = not text or any(ln.strip().upper() in ("SPIN", "UHF", "ROHF") for ln in text.splitlines())
    values = dict(getattr(req, "magnetic", None) or {})
    sites = [{"label": str(x.get("label")), "element": x.get("element"), "moment": x.get("spin")}
             for x in result.get("site_labels") or []]
    result["magnetic_fields"] = magnetic_form.follow_up(magnetic_form.fields(_default_code(), None, values),
                                                        magnetic_form.parent_line(found, spin), values, spin, sites)
    for f in result["magnetic_fields"]:
        result["form"].append(_magnetic_row(f, values))


def magnetic_lock(req: "Request", cif: Path, calc: Optional[str], values: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Hold the starting net spin's default for this run (the row's line), or None when the declaration has no such
    row or no order is set: off for an optimization (it holds a lock only when you type the cycles); otherwise the
    default cycles (``specs.LOCK_CYCLES``) when ``mace.magnetic.study.lock_basis`` finds every magnetic site's
    moment explicit (yours or the file's), else off with that reason."""
    from mace.magnetic import form as magnetic_form, specs, study
    if magnetic_form.LOCK not in {f.key for f in specs.FIELDS} or not hasattr(study, "lock_basis"):
        return None
    if not values.get(magnetic_form.ORDER) or values.get(magnetic_form.ORDER) == "nonmagnetic":
        return None
    if str(calc or "").upper().startswith("OPT"):
        return {"cycles": None, "why": magnetic_form.LOCK_OFF_OPT}
    found = _magnetic_plan(req, cif)
    if found is None or isinstance(found, str):
        return None
    if study.lock_basis(found)["explicit"]:
        return {"cycles": specs.LOCK_CYCLES, "why": None}
    return {"cycles": None, "why": magnetic_form.LOCK_OFF_MOMENTS}


def magnetic_save_args(json_text: str, mode: str) -> List[str]:
    """The --magnetic-* flags setup/save writes on the command for this settings file: the ones its Setup run
    ran; for a file no run made here, ``--magnetic-order not-set`` when it holds no order (else none: the file's
    own keys)."""
    if mode == "opt2d12":                               # a follow-up's Custom: the --atomspin its run ran
        return list(_MAGNETIC_SAVED.get(_sha(json_text)) or [])
    if mode != "cif2d12":
        return []
    hit = _MAGNETIC_SAVED.get(_sha(json_text))
    if hit is not None:
        return list(hit)
    try:
        holds = any(str(k).startswith("magnetic") for k in json.loads(json_text))
    except (ValueError, TypeError, AttributeError):
        holds = False
    return [] if holds else ["--magnetic-order", MAGNETIC_NOT_SET]


# ---------------------------------------------------------------- the modules' forms (A.5)
# The settings of ELASTIC, EOS, QHA and CPHF (mace opt2d12 --elastic-settings, the body of elastic/generate) as fields:
# key, label, kind, units, help, what CRYSTAL does when it is not set (CRYSTAL23 manual ch. 9, 10, 12-13). Kinds: int,
# float, text (a triple or a list, as the box takes it), relax and restart (lists). The pane's own table until the pane
# draws these forms: js/setup/modules.js FIELDS, FLAGS.
MODULE_FIELDS = (
    ("numderiv", "Points per strain (NUMDERIV)", "int", "", "", "3 (including the central one)"),
    ("stepsize", "Strain step (STEPSIZE)", "float", "", "", None),
    ("relax", "Nuclear relaxation", "relax", "", "", None),
    ("hessstep", "Hessian step (HESSSTEP)", "float", "Å", "with NUCHESS", None),
    ("pressure", "Pressure (PRESSURE)", "float", "GPa", "pre-optimizes at this pressure", None),
    ("presseos", "Structure is at P (PRESSEOS)", "float", "GPa", "from an EOS run", None),
    ("tolalpha", "CPHF/KS tolerance (TOLALPHA)", "int", "", "", "4 (PHOTOELA)"),
    ("fmixing", "CPHF/KS mixing (FMIXING)", "int", "%", "", "60"),
    ("dynamic", "Wavelength (DYNAMIC)", "int", "nm", "", "static (ω → ∞)"),
    ("range", "Volume range (RANGE)", "text", "", "", "0.92 1.08 6"),
    ("prange", "Printed pressures (PRANGE)", "text", "", "Pmin Pmax N (GPa)", None),
    ("vrange", "Printed volumes (VRANGE)", "text", "", "Vmin Vmax N (Å³)", None),
    ("seismdir", "Extra wave directions (SEISMDIR)", "text", "", "1 1 0; 1 1 1", None),
    ("toldeg", "Opt. TOLDEG", "float", "", "", "0.0003"),
    ("toldex", "Opt. TOLDEX", "float", "", "", "0.00062"),
    ("toldee", "Opt. TOLDEE", "int", "", "", "8"),
    ("maxcycle", "Opt. MAXCYCLE", "int", "", "", None),
    ("qstep", "Volume step (STEP)", "float", "%", "", "3"),
    ("points", "Volumes (POINTS)", "int", "", "4, 7 or 13", None),
    ("temperat", "Temperatures (TEMPERAT)", "text", "", "N Tmin Tmax (N ≥ 50): 50 10 300", None),
    ("scelphono", "Phonon supercell (SCELPHONO)", "text", "", "2 2 2", "Γ only"),
    ("neglefre", "Leave out frequencies (NEGLEFRE)", "text", "", "cm⁻¹, space separated", None),
    ("cphf_dynamic", "Wavelengths (DYNAMIC)", "text", "", "1 589 or NSTEPS FIRST LAST; nm; pure LDA/GGA only", None),
    ("damping", "Damping (DAMPING)", "float", "Ha", "0.001-0.003", None),
    ("histdiis", "DIIS history (HISTDIIS)", "int", "", "", "all cycles"),
    ("seledir", "Iterations per direction (SELEDIR)", "text", "", "NX NY NZ", None),
    ("toludik", "Degeneracy threshold (TOLUDIK)", "int", "", "", "6"),
    ("broyden", "BROYDEN accelerator", "text", "", "W0 IMIX ISTART", None),
    ("restart", "Restart", "restart", "", "", "a new run"),
)
MODULE_FLAGS = (("preoptgeom", "Pre-optimize first (PREOPTGEOM)"), ("hessnum2", "Two-point Hessians (HESSNUM2)"),
                ("modepart", "Split the nuclear term by modes (MODEPART)"),
                ("awesome", "AWESoMe wave-velocity files (AWESOME)"), ("anderson", "ANDERSON accelerator"),
                ("third", "First hyperpolarizability β (THIRD)"), ("fourth", "Second hyperpolarizability γ (FOURTH)"),
                ("nodiis", "No DIIS (NODIIS)"), ("diisallk", "DIIS at every k point (DIISALLK)"),
                ("print", "Extended printing (PRINT, recommended)"))
# Basic: the module's own questions, the ones mace opt2d12 asks for it; the rest Advanced. TOLALPHA is Basic in
# PIEZOCP (its only other setting is HESSNUM2): one field in the ELASTIC form, which holds PIEZOCP and PHOTOELA, so Basic
MODULE_BASIC = ("numderiv", "stepsize", "relax", "pressure", "dynamic", "range", "prange", "qstep", "points", "temperat",
                "scelphono", "cphf_dynamic", "third", "fourth", "hessnum2", "preoptgeom", "print", "tolalpha")
MODULE_RELAX = (("opt", "Optimize atoms in each strained cell"),
                ("nuchess", "Internal-strain Hessian (NUCHESS, recommended)"), ("clampion", "Clamped ions (CLAMPION)"))
MODULE_RESTART = (("RESTART", "RESTART (continue an incomplete run)"),
                  ("RESTART2", "RESTART2 (re-analyze a complete run)"))
# CPHF's own words for the keys it shares with the strain modules: (label or None, not set)
MODULE_CPHF = {"maxcycle": ("SC-CP iterations (MAXCYCLE)", "100"), "tolalpha": (None, "3 (CPHF)"),
               "fmixing": (None, "no mixing")}
MODULE_TYPES = ("ELASTIC", "EOS", "QHA", "CPHF")
MODULE_NOTE = ("The deck keeps the parent's functional, basis, spin and SCF settings; SCF TOLDEE is kept at 8 or "
               "tighter (the modules' own threshold). Two-component (SOC) parents are refused: these modules optimize "
               "strained cells. Read the finished run with Analysis › Results.")
# U-012: CPHF's note
CPHF_NOTE = ("Two-component (SOC) parents are refused. Read the finished run with Analysis › "
             "Results (it shows the dielectric tensor and the polarizability).")
OUTPUT_DIR_ROW = ("output_dir", "Output folder", "text", "", "", "beside the parent")


def _module_field(row: Tuple, basic: bool, section: str) -> Dict[str, Any]:
    key, label, kind, units, help_, not_set = row
    f: Dict[str, Any] = {"key": key, "label": label, "section": section,
                         "type": {"text": "str", "relax": "choice", "restart": "choice", "flag": "bool"}.get(kind, kind),
                         "default": {"value": None}}
    if kind == "relax":
        f["choices"] = [{"value": v, "label": lab, "offered": True} for v, lab in MODULE_RELAX]
        f["default"] = {"value": MODULE_RELAX[0][0], "display": MODULE_RELAX[0][1],
                        "line": f"Default {MODULE_RELAX[0][1]} · CRYSTAL default", "initial": MODULE_RELAX[0][1]}
    elif kind == "restart":
        f["choices"] = [{"value": v, "label": lab, "offered": True} for v, lab in MODULE_RESTART]
    elif kind == "flag":
        f["default"] = {"value": key == "print", "display": "Yes" if key == "print" else "No"}
    if not_set and f["default"]["value"] is None:
        f["default"].update(line=f"Not set: {not_set}", initial=f"Not set: {not_set}")
    if units:
        f["units"] = units
    if help_:
        f["help"] = help_
    if not basic:
        f["advanced"] = True
    return f


def _module_doc(calc: str, label: str, note: str, fields: List[Dict[str, Any]]) -> Dict[str, Any]:
    from mace import codes
    code = codes.code_or_default(None)
    return {"schema": OPTIONFORM, "host": "setup", "subject": {"code": code, "calc_type": calc, "kind": None},
            "selection": {"axis:code": code, "axis:calc_type": calc},
            "sections": [{"id": "module", "label": label, "note": note}], "fields": fields, "refusals": [],
            "substitutions": [], "values": {f["key"]: f["default"]["value"] for f in fields}}


def module_form(calc: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    """The mace.optionform/1 form of a module of mace opt2d12 (ELASTIC, EOS, QHA, CPHF), from ``meta`` (the
    elastic/modes answer): the ELASTIC form's Module, then each setting its modes read (a setting of some modes only is
    shown for those: visible_when on the Module), then the Output folder. Its keys are the keys of elastic/generate's
    settings (and its output_dir), but Nuclear relaxation, whose choice the page sends as nuchess or clampion; the six
    DEFORM boxes stay the pane's own (no field type draws them)."""
    own = calc != "ELASTIC"
    modes = [m for m in meta["modes"] if (m["mode"] == calc if own else m["mode"] not in MODULE_TYPES)]
    names = [m["mode"] for m in modes]
    fields: List[Dict[str, Any]] = []
    if not own:
        first = modes[0]
        fields.append({"key": "mode", "type": "choice", "label": "Module", "section": "module",
                       "choices": [{"value": m["mode"], "label": m["title"], "num": str(i), "offered": True}
                                   for i, m in enumerate(modes, 1)],
                       "default": {"value": first["mode"], "display": first["title"],
                                   "line": f"Default {first['title']} · MACE", "initial": first["title"]}})

    def where(key: str) -> List[str]:
        want = {"nuchess", "clampion"} if key == "relax" else {key}
        return [m["mode"] for m in modes if want & set(m["keys"])]
    rows = list(MODULE_FIELDS) + [(k, lab, "flag", "", "", None) for k, lab in MODULE_FLAGS]
    for row in rows:
        key, label, kind, units, help_, not_set = row
        have = where(key)
        if not have:
            continue
        if key == "stepsize":
            steps = [(m["mode"], m["step"]) for m in modes if m["mode"] in have and m.get("step") is not None]
            not_set = ", ".join(f"{s} for {n}" for n, s in steps) if len(steps) > 1 else str(steps[0][1]) if steps else None
        if calc == "CPHF" and key in MODULE_CPHF:
            label, not_set = MODULE_CPHF[key][0] or label, MODULE_CPHF[key][1]
        f = _module_field((key, label, kind, units, help_, not_set), key in MODULE_BASIC, "module")
        if len(have) < len(names):
            f["visible_when"] = {"op": "in", "ref": "field:mode", "value": have}
        fields.append(f)
    fields.append(_module_field(OUTPUT_DIR_ROW, True, "module"))
    return _module_doc(calc, f"{calc} settings", CPHF_NOTE if calc == "CPHF" else MODULE_NOTE, fields)


def module_forms(meta: Dict[str, Any]) -> Dict[str, Any]:
    """{ELASTIC, EOS, QHA, CPHF: their forms}: what the answer of elastic/modes gains."""
    return {c: module_form(c, meta) for c in MODULE_TYPES}


# Phonopy's displaced decks (phonopy/generate's body): key, label, kind, units, help, default line
PHONOPY_FIELDS = (
    ("dim", "Supercell", "text", "", "diagonal N N N; type all three for another size",
     "Default Automatic (each lattice vector ≥ 10 Å) · MACE"),
    ("amplitude", "Displacement", "float", "Å", "", "Not set: 0.01 (phonopy's default)"),
    ("pm", "± displacements", "choice", "", "", "Default auto · phonopy"),
    ("d12", "Parent deck", "text", "", "", "Not set: the parent's name, .d12"),
    ("output_dir", "Output folder", "text", "", "the set's own folder goes in it", "Not set: beside the parent"),
    ("cry_sym", "Symmetry in each displaced cell (CRY_SYM)", "flag", "", "", None),
    ("keep_shrink", "Keep the parent's SHRINK", "flag", "", "", None),
    ("force", "Write into a non-empty folder", "flag", "", "", None),
)
PHONOPY_NOTE = ("A finished 3D OPT or SP output is the parent. Run the displaced decks (Submit; do not track them), "
                "then collect their forces and plot the phonons with Analysis › Phonons with Phonopy.")


def phonopy_form() -> Dict[str, Any]:
    """The mace.optionform/1 form of Phonopy's displaced decks: its keys are the keys of phonopy/generate's body."""
    fields = []
    for key, label, kind, units, help_, line in PHONOPY_FIELDS:
        f = _module_field((key, label, kind, units, help_, None), True, "module")
        if key == "pm":
            f["choices"] = [{"value": v, "label": v, "offered": True} for v in ("auto", "yes", "no")]
            f["default"] = {"value": "auto", "display": "auto"}
        if line:
            words = line[len("Default "):].split(" · ")[0] if line.startswith("Default ") else line
            f["default"].update(line=line, initial=words)
        fields.append(f)
    return _module_doc("PHONOPY", "Phonopy settings", PHONOPY_NOTE, fields)
