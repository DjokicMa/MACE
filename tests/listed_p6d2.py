"""Adapters for tests/data/listed_changes/D58-G1-grid.json (P6-D2, W13): the HSEsol-3c grid is written as
the user chose it, with a warning when it is coarser than XLGRID; the default stays XLGRID.

`writer_dft` returns write_dft_section's DFT block; `warning` the shared warning (d12_constants.grid_warning);
`tui_grid` the grid cif2d12's grid menu (configure_dft_grid) gives for a reply, and whether it warned;
`opt2d12_grid` the grid lines of the deck `mace opt2d12` writes from a suite parent (--non-interactive, or a
--config-file) and whether it warned; `planner_grid` the same for the workflow engine's SP step with the
plan's grid; `interactive_grid` opt2d12's interactive grid question for a functional change and
`opt2d12_interactive` the whole interactive run switched to HSEsol-3c (FIX-W13b). Each deck route works in
a fresh temporary directory and removes it.
"""
import builtins
import contextlib
import io
import json
import lzma
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SUITE = REPO / "examples" / "suite"
MACE_CLI = REPO / "mace_cli"
#: suite OPT runs: hBN is an HSEsol-3c parent (SPIN / HSESOL3C / XLGRID), diamond a B3LYP-D3 one (XLGRID)
OPT = {
    "hBN": SUITE / "3-slab-2d" / "hBN" / "OPT" / "hBN_opt",
    "diamond": SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt",
}
GRIDS = ("OLDGRID", "LGRID", "XLGRID", "XXLGRID", "XXXLGRID", "HUGEGRID")
#: the start of grid_warning's text, which the CLI prints
WARNING_START = "HSEsol-3c's default grid is XLGRID"


def _crystal_d12():
    path = str(REPO / "Crystal_d12")
    if path not in sys.path:
        sys.path.insert(0, path)


def _env():
    env = dict(os.environ)
    for k in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH"):
        env.pop(k, None)
    return env


def grid_lines(lines):
    """The grid keywords of a deck's DFT block."""
    lines = [x.strip() for x in lines]
    if "DFT" not in lines:
        return []
    out = []
    for line in lines[lines.index("DFT") + 1:]:
        if line in ("END", "ENDDFT"):
            break
        if line in GRIDS:
            out.append(line)
    return out


def writer_dft(text, grid=None):
    """text: the functional. write_dft_section's DFT block (spin polarized, no D3) with ``grid`` as dft_grid."""
    _crystal_d12()
    from mace.codes.crystal.d12.d12_writer import write_dft_section
    buf = io.StringIO()
    write_dft_section(buf, text, False, grid, True)
    return buf.getvalue().splitlines()


def warning(text, grid=None):
    """text: the functional. d12_constants.grid_warning for ``grid``."""
    _crystal_d12()
    from mace.codes.crystal.d12.d12_constants import grid_warning
    return grid_warning(text, grid)


def tui_grid(text, functional="HSESOL3C"):
    """text: the reply to cif2d12's grid menu ("" is Enter). configure_dft_grid's grid for ``functional``,
    whether it asked, and whether it printed the warning."""
    _crystal_d12()
    from mace.codes.crystal.d12 import d12_constants
    from mace.codes.crystal.d12 import menu_nav
    asked = []
    real, real_nav = builtins.input, menu_nav._REAL_INPUT

    def fake(prompt=""):
        asked.append(prompt)
        print(prompt)
        return text

    builtins.input = menu_nav._REAL_INPUT = fake
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            grid = d12_constants.configure_dft_grid(functional)
    finally:
        builtins.input, menu_nav._REAL_INPUT = real, real_nav
    return {"grid": grid, "asked": bool(asked), "warned": f"Warning: {WARNING_START}" in buf.getvalue()}


def suite_parent(material, where: Path) -> str:
    """The suite OPT run of ``material`` (its .d12 and the decompressed .out) in ``where``; its stem."""
    src = OPT[material]
    where.mkdir(parents=True, exist_ok=True)
    (where / f"{src.name}.d12").write_bytes(src.with_suffix(".d12").read_bytes())
    (where / f"{src.name}.out").write_bytes(lzma.decompress(src.with_suffix(".out.xz").read_bytes()))
    return src.name


def opt2d12_deck(text, material="hBN", config=None):
    """text: unused (a label). `mace opt2d12` on the suite OPT run of ``material``: SP --non-interactive, or
    with ``config`` as --config-file. (the deck's text or None, the log)."""
    with tempfile.TemporaryDirectory(prefix="p6d2-opt2d12-") as tmp:
        root = Path(tmp)
        name = suite_parent(material, root)
        args = ["--out-file", f"{name}.out", "--d12-file", f"{name}.d12", "--output-dir", "o"]
        if config is None:
            args += ["--calc-type", "SP", "--non-interactive"]
        else:
            (root / "c.json").write_text(json.dumps(config))
            args += ["--config-file", "c.json"]
        run = subprocess.run([sys.executable, str(MACE_CLI), "opt2d12", *args], cwd=root,
                             stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300, env=_env())
        decks = sorted((root / "o").glob("*.d12")) if (root / "o").is_dir() else []
        log = run.stdout + run.stderr
        if run.returncode != 0 or len(decks) != 1:
            return None, log
        return decks[0].read_text(), log


def opt2d12_grid(text, material="hBN", config=None):
    """text: unused (a label). The grid lines of opt2d12's deck (opt2d12_deck) and whether it warned."""
    deck, log = opt2d12_deck(text, material, config)
    if deck is None:
        return {"failed": log[-300:]}
    return {"grid": grid_lines(deck.splitlines()), "warned": WARNING_START in log}


def planner_grid(text, material="hBN", step=None):
    """text: the plan's grid (grid_modifications new_grid; "" for none). The grid lines of the SP deck the
    workflow engine writes (opt2d12 run for real) from the suite parent with that plan step, ``step``'s
    keys added, and whether the run warned."""
    tests = str(REPO / "tests")
    if tests not in sys.path:
        sys.path.insert(0, tests)
    import test_numbered_calc_keeps_parent_method as base
    plan = {"calculation_type": "SP", "inherit_base_settings": True}
    if text:
        plan["grid_modifications"] = {"new_grid": text}
    plan.update(step or {})
    with tempfile.TemporaryDirectory(prefix="p6d2-plan-") as tmp:
        root = Path(tmp)
        name = suite_parent(material, root / "src")
        (root / "wf").mkdir()
        eng =base._engine(root / "wf", (root / "src" / f"{name}.d12").read_text(),
                           (root / "src" / f"{name}.out").read_text(), {"SP_2": plan})
        seen = base._capture(eng, run_script=True)
        try:
            eng.generate_numbered_calculation("c1", "SP")
        except base._Stop:
            pass
        if not seen.get("ok") or len(seen.get("decks", {})) != 1:
            return {"failed": str(seen.get("log", ""))[-300:]}
        (deck,) = seen["decks"].values()
        return {"grid": grid_lines(deck.splitlines()), "warned": WARNING_START in seen["log"]}


def interactive_grid(text, current_grid="XLGRID", parent_functional="B3LYP-D3", functional="HSESOL3C"):
    """text: the reply to opt2d12's grid question ("" is Enter). The grid opt2d12's interactive route
    (d12_interactive.configure_dft_grid_with_defaults) gives for ``functional`` on a parent that ran
    ``parent_functional`` with ``current_grid``, whether it asked, and whether it printed the warning."""
    _crystal_d12()
    from mace.codes.crystal.d12 import d12_interactive
    from mace.codes.crystal.d12 import menu_nav
    asked = []
    real, real_nav = builtins.input, menu_nav._REAL_INPUT

    def fake(prompt=""):
        asked.append(prompt)
        print(prompt)
        return text

    builtins.input = menu_nav._REAL_INPUT = fake
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            grid = d12_interactive.configure_dft_grid_with_defaults(
                functional, current_grid=current_grid, parent_functional=parent_functional)
    finally:
        builtins.input, menu_nav._REAL_INPUT = real, real_nav
    return {"grid": grid, "asked": bool(asked), "warned": f"Warning: {WARNING_START}" in buf.getvalue()}


def opt2d12_interactive(text, material="diamond", parent_grid=None):
    """text: the reply to the grid question ("" is Enter). `mace opt2d12` run interactively on the suite
    OPT run of ``material`` (its deck's grid line replaced by ``parent_grid`` when given), switched to
    HSEsol-3c at the method question, Enter for everything else: the grid lines of its deck, whether the
    grid was asked and whether the warning was printed. A question is told by what was printed since the
    last answer (a menu's own prompt is only "Enter your choice: ")."""
    answers = {"Use these exact settings": "n", "Select method type": "HSESOL3C", "Select integration grid": text}
    with tempfile.TemporaryDirectory(prefix="p6d2-inter-") as tmp:
        root = Path(tmp) / "run"
        name = suite_parent(material, root)
        if parent_grid:
            deck = root / f"{name}.d12"
            lines = deck.read_text().splitlines()
            (grid,) = grid_lines(lines)
            lines[lines.index(grid)] = parent_grid
            deck.write_text("\n".join(lines) + "\n")
        runner = root / "_answer.py"
        runner.write_text(f"""
import builtins, json, runpy, sys
answers = json.loads({json.dumps(json.dumps(answers))})
printed = []
class Tee:
    def __init__(self, real):
        self.real = real
    def write(self, s):
        printed.append(s)
        return self.real.write(s)
    def flush(self):
        self.real.flush()
    def __getattr__(self, name):
        return getattr(self.real, name)
sys.stdout = Tee(sys.stdout)
def fake_input(prompt=""):
    question = "".join(printed)[-3000:] + str(prompt)
    printed.clear()
    print(prompt)
    printed.clear()
    for sub, reply in answers.items():
        if sub in question:
            return reply
    return ""
builtins.input = fake_input
sys.path.insert(0, {str(MACE_CLI.parent)!r})
sys.argv = [{str(MACE_CLI)!r}, "opt2d12", "--out-file", "{name}.out", "--d12-file", "{name}.d12"]
runpy.run_path({str(MACE_CLI)!r}, run_name="__main__")
""", encoding="utf-8")
        run = subprocess.run([sys.executable, str(runner)], cwd=root, input="", capture_output=True,
                             text=True, timeout=300, env=_env())
        log = run.stdout + run.stderr
        decks = [p for p in root.glob("*.d12") if p.name != f"{name}.d12"]
        if run.returncode != 0 or len(decks) != 1:
            return {"failed": log[-300:]}
        lines = decks[0].read_text().splitlines()
        if "HSESOL3C" not in [x.strip() for x in lines]:
            return {"failed": "the deck is not HSEsol-3c: " + log[-300:]}
        return {"grid": grid_lines(lines), "asked": "Select integration grid" in log,
                "warned": f"Warning: {WARNING_START}" in log}


def opt2d12_shared(text, material="hBN", parent_grid=None, switch=True, parent_functional=None):
    """text: the reply to shared mode's "Change DFT grid?" ("n", or "y,<menu choice>"). `mace opt2d12` on
    two copies of the suite OPT run of ``material`` (each deck's grid line replaced by ``parent_grid``, and
    its functional line by ``parent_functional``, when given) as one batch in shared mode ("Use shared settings for all files?" Enter): "Change method/
    functional?" y and HSEsol-3c when ``switch``, else n; Enter for everything else. The grid lines of the two
    decks (one list when they agree), the current grid "Change DFT grid?" named, and whether the warning was
    printed. A question is told by what was printed since the last answer."""
    grid_reply, _, choice = text.partition(",")
    answers = {"Change method/functional": "y" if switch else "n", "Select method type": "HSESOL3C",
               "Change DFT grid": grid_reply, "Select integration grid": choice}
    with tempfile.TemporaryDirectory(prefix="p6d2-shared-") as tmp:
        root = Path(tmp) / "run"
        name = suite_parent(material, root)
        stems = [name, f"{name}_copy"]
        for ext in (".d12", ".out"):
            (root / f"{stems[1]}{ext}").write_bytes((root / f"{name}{ext}").read_bytes())
        for stem in stems:
            deck = root / f"{stem}.d12"
            lines = deck.read_text().splitlines()
            (grid,) = grid_lines(lines)
            if parent_functional:
                lines[lines.index(grid) - 1] = parent_functional
            if parent_grid:
                lines[lines.index(grid)] = parent_grid
            deck.write_text("\n".join(lines) + "\n")
        runner = root / "_answer.py"
        runner.write_text(f"""
import builtins, json, runpy, sys
answers = json.loads({json.dumps(json.dumps(answers))})
printed = []
class Tee:
    def __init__(self, real):
        self.real = real
    def write(self, s):
        printed.append(s)
        return self.real.write(s)
    def flush(self):
        self.real.flush()
    def __getattr__(self, name):
        return getattr(self.real, name)
sys.stdout = Tee(sys.stdout)
def fake_input(prompt=""):
    question = "".join(printed)[-3000:] + str(prompt)
    printed.clear()
    print(prompt)
    printed.clear()
    for sub, reply in answers.items():
        if sub in question:
            return reply
    return ""
builtins.input = fake_input
sys.path.insert(0, {str(MACE_CLI.parent)!r})
sys.argv = [{str(MACE_CLI)!r}, "opt2d12", "--out-file", "{stems[0]}.out", "{stems[1]}.out", "--output-dir", "o"]
runpy.run_path({str(MACE_CLI)!r}, run_name="__main__")
""", encoding="utf-8")
        run = subprocess.run([sys.executable, str(runner)], cwd=root, input="", capture_output=True,
                             text=True, timeout=300, env=_env())
        log = run.stdout + run.stderr
        decks = sorted((root / "o").glob("*.d12")) if (root / "o").is_dir() else []
        if run.returncode != 0 or len(decks) != 2 or "SHARED SETTINGS MODE" not in log:
            return {"failed": log[-300:]}
        grids = [grid_lines(d.read_text().splitlines()) for d in decks]
        if any("HSESOL3C" not in [x.strip() for x in d.read_text().splitlines()] for d in decks):
            return {"failed": "a deck is not HSEsol-3c: " + log[-300:]}
        current = log.split("Change DFT grid? (Current: ", 1)[1].split(")", 1)[0] \
            if "Change DFT grid? (Current: " in log else None
        return {"grid": grids[0] if grids[0] == grids[1] else grids, "current": current,
                "warned": f"Warning: {WARNING_START}" in log}
