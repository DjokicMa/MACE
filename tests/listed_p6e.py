"""Adapters for the P6-E listed-change pins (tests/data/listed_changes/P6-E-*.json).

A pin case calls ``call(text, *args, **kwargs)``. The deck adapters write the deck with the real writers
(cif2d12's ``create_d12_file``; ``mace opt2d12`` in a subprocess) in a temporary folder under
``$TMPDIR`` and return what the change decides: the grid keywords of the DFT block, the menu lines, or
the values a menu choice stores.
"""
import builtins
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA = REPO_ROOT / "tests" / "data"
SI = REPO_ROOT / "tests" / "fixtures" / "phonopy_crystal" / "Si"
GRIDS = ("OLDGRID", "LGRID", "XLGRID", "XXLGRID", "XXXLGRID", "HUGEGRID")
OPT_LINE = re.compile(r"\d[.:] (FULLOPTG|CELLONLY|ATOMONLY|ITATOCEL|CVOLOPT|INTREDUN)( - | \().*$")


def _grid_lines(deck):
    lines = [x.strip() for x in deck.splitlines()]
    if "DFT" not in lines:
        return []
    out = []
    for line in lines[lines.index("DFT") + 1:]:
        if line in ("END", "ENDDFT"):
            break
        if line in GRIDS:
            out.append(line)
    return out


def _opt_lines(text):
    """The optimization-type menu lines of ``text`` (an info line's marker left out)."""
    return [m.group(0).strip() for m in map(OPT_LINE.search, text.splitlines()) if m]


@contextlib.contextmanager
def _answers(replies=()):
    """input() (and menu_nav's reader) answer ``replies`` in order, then blank; stdout is captured."""
    from mace.codes.crystal.d12 import menu_nav
    replies = iter(replies)
    real, real_nav = builtins.input, menu_nav._REAL_INPUT

    def fake(prompt=""):
        print(prompt)
        return next(replies, "")

    builtins.input = menu_nav._REAL_INPUT = fake
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            yield buf
    finally:
        builtins.input, menu_nav._REAL_INPUT = real, real_nav


def new_deck_grid(text, grid=None):
    """The grid lines of a cif2d12 SP deck of diamond for functional ``text`` ("M06-D3": with D3), with
    ``grid`` as the user's choice, or the grid the cif2d12 menu gives on a blank answer."""
    from mace.codes.crystal.d12 import NewCifToD12
    from mace.codes.crystal.d12 import d12_constants as C
    functional, d3 = (text[:-3], True) if text.endswith("-D3") else (text, False)
    if grid is None:
        with _answers():
            grid = C.configure_dft_grid(functional)
    cif = NewCifToD12.parse_cif(str(DATA / "1_dia_opt_BULK_OPTGEOM_symm.cif"))
    opts = dict(dimensionality="CRYSTAL", calculation_type="SP", basis_set_type="INTERNAL",
                basis_set="POB-TZVP-REV2", method="DFT", dft_functional=functional, use_dispersion=d3,
                is_spin_polarized=True, tolerances=dict(C.DEFAULT_TOLERANCES), scf_method="DIIS",
                symmetry_handling="CIF", write_only_unique=True, dft_grid=grid)
    with tempfile.TemporaryDirectory(prefix="p6e-") as d:
        deck = Path(d) / "case.d12"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            assert NewCifToD12.create_d12_file(dict(cif), str(deck), opts, interactive=False)
        return _grid_lines(deck.read_text())


def planner_first_step(text, what="dft_grid"):
    """The planner's advanced first step answered ``text`` (one answer per line): its dft_grid, or
    (``what="summary"``) the optimization line of its summary."""
    from mace.workflow.planner import WorkflowPlanner
    with tempfile.TemporaryDirectory(prefix="p6e-") as d:
        with _answers(text.splitlines()) as out:
            cfg = WorkflowPlanner(work_dir=d).get_advanced_customization("OPT")
    if what == "summary":
        return next(("Optimization:" + l.split("Optimization:", 1)[1].rstrip()
                     for l in out.getvalue().splitlines() if "  Optimization:" in l), None)
    return cfg.get("dft_grid")


def opt2d12_grid(text, functional="SCAN", grid=None, config=None, calc_type="SP"):
    """The grid lines of the deck ``mace opt2d12`` writes from the Si parent with ``functional`` and
    ``grid`` in its DFT block: --non-interactive, or with ``config`` as --config-file."""
    with tempfile.TemporaryDirectory(prefix="p6e-") as d:
        folder = Path(d)
        shutil.copy(SI / "parent.out", folder / "parent.out")
        block = "DFT\n" + functional + "\n" + (grid + "\n" if grid else "") + "END\n"
        (folder / "parent.d12").write_text((SI / "parent.d12").read_text().replace("DFT\nPBE0\nEND\n", block))
        cmd = [sys.executable, str(REPO_ROOT / "mace_cli"), "opt2d12", "--out-file", "parent.out",
               "--output-dir", "out"]
        if config is not None:
            (folder / "c.json").write_text(json.dumps(config))
            cmd += ["--config-file", "c.json", "--yes"]
        else:
            cmd += ["--non-interactive", "--calc-type", calc_type]
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
        r = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, timeout=300, env=env)
        decks = sorted((folder / "out").glob("*.d12"))
        if r.returncode != 0 or len(decks) != 1:
            return {"rc": r.returncode, "decks": len(decks)}
        return _grid_lines(decks[0].read_text())


def opt2d12_type_menu(text):
    """The optimization-type lines of opt2d12's / cif2d12's OPT menu (d12_calc_basic)."""
    from mace.codes.crystal.d12 import d12_calc_basic
    with _answers() as out:
        d12_calc_basic.configure_optimization()
    return _opt_lines(out.getvalue())


def planner_opt_type_menus(text):
    """The optimization-type lines of the planner's basic OPT step and of its advanced first step."""
    from mace.workflow.planner import WorkflowPlanner
    with tempfile.TemporaryDirectory(prefix="p6e-") as d:
        p = WorkflowPlanner(work_dir=d)
        with _answers() as out:
            p._get_basic_opt_config()
        basic = _opt_lines(out.getvalue())
        with _answers() as out:
            p.get_advanced_customization("OPT")
        first = _opt_lines(out.getvalue())
    return {"basic": basic, "first_step": first}


def opt_target(text):
    """``d12_constants.opt_target`` of the type ``text`` ("" for a bare OPTGEOM)."""
    from mace.codes.crystal.d12 import d12_constants
    return d12_constants.opt_target(text or None)


# ---------------------------------------------------------------- the Loose level

def scf_level(text, calc_type="SP"):
    """``scf_tolerances(level, calc_type)`` for the level ``text``, or the error's name."""
    from mace.codes.crystal.d12 import d12_constants
    try:
        return d12_constants.scf_tolerances(text, calc_type)
    except (KeyError, TypeError) as exc:
        return {"error": type(exc).__name__}


def opt_level(text):
    """``opt_convergence(level)`` for the level ``text``, or the error's name."""
    from mace.codes.crystal.d12 import d12_constants
    try:
        return d12_constants.opt_convergence(text)
    except KeyError as exc:
        return {"error": type(exc).__name__}


def preset_for(text, calc_type="SP"):
    """The SCF menu's default for a follow-up of type ``calc_type`` whose parent ran the TOLINTEG/TOLDEE
    of ``text`` (a JSON object): a level, or "keep" (the parent's own values)."""
    from mace.codes.crystal.d12 import d12_constants
    return d12_constants.scf_preset_for(json.loads(text), calc_type)


def opt2d12_scf_menu(text, calc_type="SP"):
    """opt2d12's / cif2d12's SCF level menu (d12_constants.configure_tolerances) answered ``text``: the
    tolerances it returns and its level lines."""
    from mace.codes.crystal.d12 import d12_constants
    with _answers([text, ""]) as out:
        got = d12_constants.configure_tolerances(calculation_type=calc_type)
    lines = [l.strip() for l in out.getvalue().splitlines() if re.match(r"\s*\d: \w", l)]
    return {"tolerances": got, "levels": lines}


def planner_level(text, kind="sp"):
    """The planner's basic SP (SCF level) or OPT (convergence) step answered ``text`` (one answer per
    line): the tolerance_modifications or optimization_settings it stores (None for none)."""
    from mace.workflow.planner import WorkflowPlanner
    with tempfile.TemporaryDirectory(prefix="p6e-") as d:
        p = WorkflowPlanner(work_dir=d)
        p._get_method_modifications = lambda: {"inherit_functional": True}
        p._get_basis_modifications = lambda: {"inherit_basis": True}
        with _answers(text.split("|")):
            if kind == "sp":
                return p._get_basic_sp_config().get("tolerance_modifications")
            return p._get_basic_opt_config().get("optimization_settings")


def setup_default(text):
    """The default Setup reads from the prompt ``text``."""
    from mace.gui import setup
    return setup.question_default("", text)


def tier_choices(text):
    """The choices of the generic tier option ``text`` ("scf.tier" or "opt.tier")."""
    from mace.calculations import opt, sp
    specs = sp.SCF_FIELDS if text == "scf.tier" else opt.option_specs()
    return list(next(s for s in specs if s.key == text).choices)


def deviation_row(text, calc_kind="SP", tier="Loose"):
    """The deviation row ``deviation_for(text, calc_kind, tier)`` as (calc_kind, tier, kind, value,
    factor)."""
    from mace.calculations.deviations import deviation_for
    row = deviation_for(text, calc_kind, tier)
    if row is None:
        return None
    value = list(row.value) if isinstance(row.value, tuple) else row.value
    return [row.calc_kind, row.tier, row.kind, value, row.factor]
