"""Calls of the WF-METHOD listed-change pins (tests/data/listed_changes/WF-METHOD-*.json) and the drivers
tests/test_wf_method_menus.py shares.

The workflow planner's method menus are mace convert's (d12_interactive.configure_method, rounds 53, 58,
59; round 67's route parity), its template menu is printed once (round 70, 10a), and plain Hartree-Fock
defaults to UHF with spin on and RHF with it off in every route (round 74, H1). ``text`` is the answers,
one per line; every question past the last line takes Enter.
"""
import builtins
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
METHOD_KEYS = ("method", "dft_functional", "hf_method", "use_dispersion")


@contextlib.contextmanager
def answers(replies, keyed=None):
    """input() and menu_nav's reader answer ``replies`` in order, then Enter; ``keyed`` ({regex: answer})
    answers a prompt that matches it first. Yields the captured output, each prompt echoed with its
    answer as a terminal shows them."""
    from mace.codes.crystal.d12 import menu_nav
    replies = iter(replies)
    real, real_nav = builtins.input, menu_nav._REAL_INPUT
    buf = io.StringIO()

    def fake(prompt=""):
        answer = next((a for pat, a in (keyed or {}).items() if re.search(pat, prompt.strip())), None)
        if answer is None:
            answer = next(replies, "")
        buf.write(f"{prompt}{answer}\n")
        return answer

    builtins.input = menu_nav._REAL_INPUT = fake
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            yield buf
    finally:
        builtins.input, menu_nav._REAL_INPUT = real, real_nav


def _plain(text):
    """The output as the lines a reader sees: ui's markers and colors stripped."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return [re.sub(r"^\[[a-z!]\] ?", "", ln) for ln in text.splitlines()]


def planner(tmp):
    from mace.workflow.planner import WorkflowPlanner
    return WorkflowPlanner(work_dir=tmp)


def planner_first_step(text, calc_type="OPT"):
    """The planner's advanced first step (get_advanced_customization) answered ``text``:
    (cif_config, the printed lines)."""
    with tempfile.TemporaryDirectory(prefix="wfm-") as d, answers(text.splitlines()) as out:
        cfg = planner(d).get_advanced_customization(calc_type)
    return cfg, _plain(out.getvalue())


def convert_method(text):
    """mace convert's method menus (configure_method for a deck from a CIF, as get_calculation_options_new
    calls it) answered ``text``: (options, the printed lines)."""
    from mace.codes.crystal.d12 import d12_interactive as I
    with answers(text.splitlines()) as out:
        opts = I.configure_method({}, from_parent=False)
    return opts, _plain(out.getvalue())


def custom_step(text):
    """A later step's "7: Custom functional" (_get_method_modifications) answered ``text``:
    (its modifications, the printed lines)."""
    with tempfile.TemporaryDirectory(prefix="wfm-") as d, answers(text.splitlines()) as out:
        mods = planner(d)._get_method_modifications()
    return mods, _plain(out.getvalue())


def block(lines, first, last):
    """The lines from the one starting with ``first`` to the next one starting with ``last``."""
    k = next(i for i, ln in enumerate(lines) if ln.startswith(first))
    n = next(i for i in range(k, len(lines)) if lines[i].startswith(last))
    return lines[k:n + 1]


# ---------------------------------------------------------------- pin calls
def planner_method(text):
    """WF-METHOD-planner-method-menus: the method keys of the planner's first step for these answers."""
    cfg, _ = planner_first_step(text)
    return {k: cfg[k] for k in METHOD_KEYS if k in cfg}


def planner_numbered(text, header):
    """The numbered lines of the planner's first-step block under ``header`` for these answers."""
    _, lines = planner_first_step(text)
    k = next(i for i, ln in enumerate(lines) if ln.strip().startswith(header))
    out = []
    for ln in lines[k + 1:]:
        if re.match(r"\s*\d+[:.] ", ln):
            out.append(ln.strip())
        elif out and not ln.startswith(" "):
            break
    return out


def custom_functional(text):
    """WF-METHOD-planner-method-menus: a later step's functional modifications for these answers."""
    return custom_step(text)[0]


def convert_hf(text):
    """WF-METHOD-hf-uhf-default: mace convert (in process, MgO.cif) with ``text`` = {prompt regex: answer}
    as JSON, every other question Enter: the saved Hartree-Fock method and the deck's UHF line."""
    keyed = dict(json.loads(text or "{}"))
    with tempfile.TemporaryDirectory(prefix="wfm-") as d:
        site = Path(d) / "site.toml"
        site.write_text("")
        saved = {k: os.environ.get(k) for k in ("MACE_FOLDER_SETTINGS", "MACE_SITE_CONFIG")}
        os.environ.update(MACE_FOLDER_SETTINGS="none", MACE_SITE_CONFIG=str(site))
        try:
            options, deck, _ = convert_options(keyed)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return {"hf_method": options.get("hf_method"),
            "uhf_line": "UHF" in [ln.strip() for ln in (deck or "").splitlines()]}


def template_menu(text):
    """WF-METHOD-template-menu-once: how many times plan_workflow_sequence prints the template list
    (counted by its first template's line, as described or as its key) and the template chosen."""
    with tempfile.TemporaryDirectory(prefix="wfm-") as d, answers(text.splitlines()) as out:
        p = planner(d)
        first = next(iter(p.workflow_templates))
        p.plan_workflow_sequence()
    lines = [ln.strip() for ln in _plain(out.getvalue())]
    names = (first, first.replace("_", " ").title(), ", ".join(p.workflow_templates[first]))
    return {"listed": sum(1 for ln in lines if any(ln == f"1: {n}" or ln.startswith(f"1: {n} ") for n in names)),
            "selected": next((ln.split(": ", 1)[1] for ln in lines if ln.startswith("Selected template: ")), None)}


def hf_default(text, spin=None):
    """WF-METHOD-hf-uhf-default: the Hartree-Fock method mace convert's menus give for these answers
    (``spin``: the spin state already known, as opt2d12's parent gives it; None: asked later), and the
    default line they print."""
    from mace.codes.crystal.d12 import d12_interactive as I
    opts = {} if spin is None else {"spin_polarized": spin, "is_spin_polarized": spin}
    with answers(text.splitlines()) as out:
        got = I.configure_method(opts, from_parent=spin is not None)
    lines = _plain(out.getvalue())
    return {"hf_method": got.get("hf_method"),
            "default_line": next((ln for ln in lines if ln.startswith("Default: ")), None)}


def convert_options(keyed, cif=None):
    """mace convert's interactive answers, by prompt (``keyed`` {regex: answer}, every other question Enter),
    run in process through NewCifToD12.main: the options it saves and the deck's method lines."""
    import pytest
    pytest.importorskip("ase", reason="CIF parsing needs ase (absent in CI)")
    from mace.codes.crystal.d12 import NewCifToD12
    cif = Path(cif or REPO / "examples" / "gui" / "structures" / "MgO.cif")
    with tempfile.TemporaryDirectory(prefix="wfm-") as d:
        d = Path(d)
        (d / "cif").mkdir()
        (d / "cif" / cif.name).write_bytes(cif.read_bytes())
        argv = ["NewCifToD12.py", "--cif_dir", str(d / "cif"), "--output_dir", str(d / "out"),
                "--options_file", str(d / "opts.json")]
        saved_argv, saved_cwd = sys.argv, os.getcwd()
        sys.argv = argv
        os.chdir(d)
        try:
            with answers([], keyed=keyed) as out:
                try:
                    NewCifToD12.main()
                except SystemExit as e:
                    if e.code not in (0, None):
                        raise AssertionError(out.getvalue()[-3000:])
        finally:
            sys.argv = saved_argv
            os.chdir(saved_cwd)
        decks = sorted((d / "out").glob("*.d12"))
        options = json.loads((d / "opts.json").read_text())
        return options, (decks[0].read_text() if len(decks) == 1 else None), _plain(out.getvalue())


def write_deck(cfg):
    """The deck NewCifToD12.py --batch writes from a planner cif_config for MgO.cif (listed_ver_fix)."""
    import listed_ver_fix as L
    with tempfile.TemporaryDirectory(prefix="wfm-") as tmp:
        return L.write_deck(cfg, tmp)


def method_lines(deck):
    """The deck's method lines: from BASISSET (or the geometry's END) to the SCF block."""
    lines = [ln.strip() for ln in deck.splitlines()]
    k = next(i for i, ln in enumerate(lines) if ln in ("BASISSET", "99 0"))
    n = next(i for i in range(k, len(lines)) if lines[i] in ("TOLINTEG", "SHRINK", "MAXCYCLE", "FMIXING"))
    return lines[k:n]
