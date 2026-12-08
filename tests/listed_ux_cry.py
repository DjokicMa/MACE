"""Calls of the UX-CRY listed-change pins (tests/data/listed_changes/UX-CRY-*.json): CRYSTAL23 Setup's method
section and dimensionality wording. ``text`` is the answers, one per line."""
import contextlib
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CIF = REPO / "tests" / "data" / "1_dia_opt_BULK_OPTGEOM_symm.cif"
BEFORE = ["n"] + [""] * 6          # defaults n, then Enter up to the method question


def _configure(text, parent=None):
    import builtins
    from mace.codes.crystal.d12 import d12_interactive as I
    from mace.codes.crystal.d12 import menu_nav
    answers = iter(text.split("\n"))

    def fake(prompt=""):
        print(prompt)
        return next(answers)

    saved = builtins.input, menu_nav._REAL_INPUT
    builtins.input = menu_nav._REAL_INPUT = fake
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            opts = I.configure_method(dict(parent or {}), from_parent=parent is not None)
    finally:
        builtins.input, menu_nav._REAL_INPUT = saved
    return opts, buf.getvalue().splitlines()


def method_lines(text, header, count, parent=None):
    """The ``count`` lines from ``header`` that configure_method prints for these answers."""
    _, lines = _configure(text, parent)
    k = lines.index(header)
    return lines[k:k + count]


def numbered_lines(text, header, span, parent=None):
    """The numbered lines (``1. ...``) in the ``span`` lines after ``header``."""
    _, lines = _configure(text, parent)
    k = lines.index(header)
    return [x for x in lines[k + 1:k + 1 + span] if x[:1].isdigit()]


def chosen(text, parent=None):
    """[method type, functional] these answers choose, and the echo line of a typed name (or None)."""
    opts, lines = _configure(text, parent)
    echo = next((x for x in lines if x.startswith(("Functional: ", "Hartree-Fock method: "))), None)
    return [opts["method_type"], opts["functional"], echo]


def _convert(answers, cif=CIF):
    import pytest
    pytest.importorskip("ase", reason="CIF parsing needs ase (absent in CI)")
    with tempfile.TemporaryDirectory(prefix="uxcry-") as tmp:
        d = Path(tmp)
        (d / "cif").mkdir()
        shutil.copy(cif, d / "cif" / cif.name)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        site = d / "site.toml"
        site.write_text("")
        env.update(HOME=str(d), MACE_SITE_CONFIG=str(site))
        p = subprocess.run([sys.executable, str(REPO / "mace_cli"), "convert", "--no-banner", "--cif_dir", "cif",
                            "--output_dir", "out"], cwd=str(d), env=env, input="\n".join(answers + [""] * 80) + "\n",
                           capture_output=True, text=True, timeout=300)
        decks = sorted((d / "out").glob("*.d12"))
        return p.stdout.splitlines(), (decks[0].read_bytes() if len(decks) == 1 else None)


def deck_sha(text, cif=None):
    """sha256 of the deck ``mace convert`` writes with these answers after the defaults' n and Enter up to the
    method question (``cif``: a repo-relative CIF, whose answers then start at the defaults question)."""
    answers = text.split("\n")
    _, deck = _convert(answers if cif else BEFORE + answers, REPO / cif if cif else CIF)
    return hashlib.sha256(deck).hexdigest() if deck is not None else None


def convert_lines(text, header, count):
    """The ``count`` lines from ``header`` (or the one line equal to it when count is 0) of ``mace convert``."""
    lines, _ = _convert(text.split("\n"))
    k = lines.index(header) if count else next(i for i, x in enumerate(lines) if x.startswith(header))
    return lines[k:k + max(count, 1)]
