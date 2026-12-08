"""Adapters for the CRY-MENU listed-change pin (tests/data/listed_changes/CRY-MENU-menus-once.json).

Each pin case calls ``adapter(text, *args, **kwargs)`` (tests/test_listed_changes.py):

    printed_menu    text = one of CRYSTAL's command-line menus ("optimization type", "basis set type",
                    "external basis set", "internal basis set", "integration grid"), asked in-process
                    with Enter at every question (the basis set type answered "1" for the external
                    menu); returns the lines printed from the menu's first line through its read
                    prompt ("Enter your choice: "), blank lines left out
"""
import builtins
import contextlib
import io

# the menu's first line, the questions answered before it (Enter otherwise), and how it is asked
_MENUS = {
    "optimization type": ("Optimization types:", []),
    "basis set type": ("Basis set type:", []),
    "external basis set": ("External basis set:", ["1"]),
    "internal basis set": ("--- STANDARD BASIS SETS ---", ["2"]),
    "integration grid": ("=== DFT INTEGRATION GRID ===", []),
}


def _ask(name):
    from mace.codes.crystal.d12 import d12_calc_basic, d12_constants
    if name == "optimization type":
        return lambda: d12_calc_basic.configure_optimization(None)
    if name == "integration grid":
        return lambda: d12_constants.configure_dft_grid("PBE0")
    return lambda: d12_constants.select_basis_set([6])           # carbon: every internal set has it


def printed_menu(text):
    from mace.codes.crystal.d12 import menu_nav
    first, typed = _MENUS[text]
    answers = iter(typed)

    def read(prompt=""):
        print(prompt, end="")
        return next(answers, "")

    saved = builtins.input, menu_nav._REAL_INPUT
    builtins.input = menu_nav._REAL_INPUT = read
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            _ask(text)()
    finally:
        builtins.input, menu_nav._REAL_INPUT = saved
    printed = out.getvalue()
    start = printed.index(first)
    end = printed.index("Enter your choice: ", start) + len("Enter your choice: ")
    return [ln for ln in printed[start:end].splitlines() if ln.strip()]
