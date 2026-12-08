"""FREQ vibrational-mode plotting handler for mace plotting.

Drives the relocated ``engines.vibmode_viewer`` engine through a constructed argv
the same way the cube/legacy handlers do. The engine drops into an interactive
``input()`` loop or ``fig.show()`` unless told otherwise, so this handler ALWAYS
passes one of ``--list`` / ``--mode N`` / ``--all`` plus a save flag
(``--save`` for HTML, ``--gif`` for animation), keeping it fully headless.

Discovery uses the C1 content gate: the FREQ entry's ``sniff`` is
``detect.is_freq_output`` (phonon banner + a real NORMAL MODES block), so the
hundreds of ordinary ``.out`` runs are not mistaken for FREQ.

Per H5: ``--list`` short-circuits (prints the mode table, no render); the default
when no specific mode is requested is a SINGLE representative mode (the lowest
real mode), not every mode — ``--all-modes`` is the explicit opt-in.

Each file renders into its own ``output_dir/<stem>/`` subdirectory so multi-file
batches don't collide on the engine's fixed output names
(``all_modes_viewer.html`` / ``mode_<n>_<freq>cm-1.html``).

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group
"""
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import detect, outcome
from ..prompts import (
    get_float_input,
    get_string_input,
    select_option,
    yes_no_prompt,
)
from ..registry import PlotKind, PlotterEntry, register

_RENDER_EXTS = {".html", ".gif"}


def _engine():
    try:
        import plotly.graph_objects  # noqa: F401  (the engine imports without it; the drawing needs it)
        from ..engines import vibmode_viewer as vib
    except ImportError as e:
        # see cube.py: clear message instead of a raw traceback on
        # plotly-less pythons (HPC login nodes)
        raise SystemExit(
            f"FREQ mode rendering needs the optional 'plotly' package ({e}).\n"
            "Install it with: pip install plotly") from e
    return vib


# =============================================================================
# Mode selection
# =============================================================================

def _representative_mode(out_file: str) -> Optional[int]:
    """Lowest real (non-acoustic, non-imaginary) mode number, for the default
    single-mode render. Falls back to the first parsed mode; None if none."""
    vib = _engine()
    try:
        parser = vib.Crystal23FreqParser(out_file)
    except (OSError, Exception):  # noqa: BLE001 - parser is third-party-ish
        return None
    modes = getattr(parser, "modes", None) or []
    for mode in modes:
        if mode.get("freq", 0.0) > 1.0 and not mode.get("imaginary"):
            return int(mode["mode"])
    return int(modes[0]["mode"]) if modes else None


# =============================================================================
# Configuration
# =============================================================================

def configure_freq_plot(interactive: bool = True) -> Dict[str, Any]:
    """Configure FREQ vibrational-mode visualization parameters."""
    config: Dict[str, Any] = {
        "list_modes": False,
        "mode": None,           # specific mode number; None -> representative
        "all_modes": False,
        "amplitude": 1.0,
        "frames": 30,
        "gif": False,
        "gif_fps": 20,
        "static": False,
        "normalize": False,
        "supercell": [1, 1, 1],     # 1.1.6: cells drawn along a, b, c (periodic, modes at Gamma)
        "formats": ["html"],
    }

    if not interactive:
        return config

    print("\n" + "-" * 50)
    print("  VIBRATIONAL MODE CONFIGURATION")
    print("-" * 50)
    print("  Each mode is an atomic-displacement pattern at a given frequency.")
    print("  Tip: choose 'List the mode table' first to see mode numbers, irreps,")
    print("  imaginary (soft) modes and IR/Raman activity before picking one.")

    choice = select_option(
        "What would you like to do?",
        [
            "Render one mode (animated 3D)",
            "List the mode table only (no render)",
            "Render every mode into a single HTML",
        ],
        default=1,
    )
    if choice == 2:
        config["list_modes"] = True
        return config

    if choice == 3:
        config["all_modes"] = True
    else:
        if yes_no_prompt("Use the lowest real mode automatically (representative)?", "yes"):
            config["mode"] = None
        else:
            config["mode"] = int(get_float_input("  Mode number (from the --list-modes table)", 1))

        out_choice = select_option(
            "  Output style:",
            [
                "Interactive animated HTML (recommended)",
                "Animated GIF (shareable, static file)",
                "Static HTML with displacement arrows (no animation)",
            ],
            default=1,
        )
        if out_choice == 2:
            config["gif"] = True
        elif out_choice == 3:
            config["static"] = True

    if yes_no_prompt("Configure advanced options?", "no"):
        # 1.1.6: CRYSTAL prints each mode at its zero-point classical amplitude sqrt(hbar/(omega mu)),
        # so 1 is the true size (0.01 to 0.2 A); more exaggerates it
        config["amplitude"] = get_float_input("  Displacement amplitude (1 = the physical zero-point amplitude; more exaggerates it)", 1.0)
        config["normalize"] = yes_no_prompt("  Normalize displacements for visibility (largest atom moves 1 A x amplitude)?", "no")
        if config["gif"]:
            config["gif_fps"] = int(get_float_input("  GIF frames per second", 20))
        config["frames"] = int(get_float_input("  Animation frame count", 30))
        # 1.1.6, asked last so piped answers for the questions above keep their order
        cells = get_string_input("  Cells drawn along a b c for a periodic structure", "1 1 1").split()
        if len(cells) == 3 and all(c.isdigit() and int(c) >= 1 for c in cells):
            config["supercell"] = [int(c) for c in cells]

    return config


def _freq_config_from_args(args) -> Dict[str, Any]:
    cfg = configure_freq_plot(interactive=False)
    cfg["list_modes"] = bool(getattr(args, "list_modes", False))
    cfg["all_modes"] = bool(getattr(args, "all_modes", False))
    if getattr(args, "mode", None) is not None:
        cfg["mode"] = int(args.mode)
    cfg["amplitude"] = getattr(args, "amplitude", cfg["amplitude"])
    cfg["gif"] = bool(getattr(args, "gif", False))
    # a still format asked of the vibration view: it writes its HTML viewer (or --gif), and says so once
    if getattr(args, "format", None) in ("png", "svg", "pdf"):
        cfg["format_asked"] = args.format
    cfg["gif_fps"] = getattr(args, "gif_fps", cfg["gif_fps"])
    cfg["static"] = bool(getattr(args, "static", False))
    cfg["normalize"] = bool(getattr(args, "normalize", False))
    sc = getattr(args, "freq_supercell", None)
    if sc:
        cfg["supercell"] = [max(1, int(x)) for x in sc]
    frames = getattr(args, "frames", None)
    if frames:
        cfg["frames"] = int(frames)
    return cfg


# =============================================================================
# Rendering
# =============================================================================

def _run_engine(argv: List[str], quiet: bool = True) -> bool:
    """False when the engine failed (the run then exits non-zero, outcome). ``quiet``: the engine's own
    progress lines are kept off the screen (each figure gets one line; the mode table is printed)."""
    import contextlib
    vib = _engine()
    argv_backup = sys.argv
    why = None
    with (outcome.quiet() if quiet else contextlib.nullcontext()) as kept:
        try:
            sys.argv = ["vibmode_viewer.py", *argv]
            vib.main()
        except (Exception, SystemExit) as e:  # engine sys.exit()s on --list/--all/error
            # SystemExit(0) is the normal --list/--all exit; only note real errors.
            if not (isinstance(e, SystemExit) and (e.code in (0, None))):
                why = outcome.cause(kept, str(e)) if isinstance(e, SystemExit) and kept is not None else str(e)
        finally:
            sys.argv = argv_backup
    if why is not None:
        outcome.failed(Path(argv[0]).name, why)
        return False
    return True


def _banner(page: Path, note: str) -> None:
    """``note`` as the first thing on the saved page (a saved file travels without MACE: the note goes with it)."""
    import html
    import re
    text = page.read_text(encoding="utf-8")
    bar = ('<div role="note" style="margin:0;padding:8px 16px;border-bottom:1px solid #b45309;'
           'box-shadow:inset 4px 0 0 #b45309;background:#fffbeb;color:#1f2937;font:14px/1.4 sans-serif">'
           f'Note: {html.escape(note)}</div>')
    m = re.search(r"<body[^>]*>", text, re.IGNORECASE)
    text = text[:m.end()] + bar + text[m.end():] if m else bar + text
    page.write_text(text, encoding="utf-8")


def _collect_new(out_dir: Path, before: set) -> List[str]:
    after = {p for p in out_dir.rglob("*") if p.suffix.lower() in _RENDER_EXTS}
    return sorted(str(p) for p in (after - before))


def plot_freq(files: List[str], config: Dict[str, Any], output_dir: str = ".") -> List[str]:
    """Render FREQ vibrational modes. ``list_modes`` short-circuits to the table."""
    from mace.gui import results
    from mace.workflow.status import plot_note
    output_files: List[str] = []
    if config.get("format_asked") and not config.get("list_modes"):
        print(f"  Note: --freq writes html (or --gif); --format {config['format_asked']} is for the other kinds.")
    # each output's pages go in a folder of its name: two outputs of one name drawn into the folder -o names get
    # their folder added (NiO_freq_A/, NiO_freq_B/; bandos_cli.figure_names, S-64)
    from .. import bandos_cli as BC
    named = BC.named_folder(config, output_dir)
    renamed = {} if config.get("list_modes") else BC.figure_names(
        "freq", [f for f in files if Path(f).is_file()], config, named, "", key=lambda p: Path(p).stem, tail="/",
        where=output_dir)

    for out_file in files:
        name = Path(out_file).name
        note = plot_note(out_file, results.ARRAY_DB)       # a nonstationary FREQ: said here and on each page
        if note:
            print(f"    Note: {name}: {note}")

        if not Path(out_file).is_file():
            # an output that is gone: the mode table materials.db stored (--db; the GUI's mace.gui.freq.stored)
            from mace.gui import freq as gui_freq, results
            got = gui_freq.stored(out_file, results.ARRAY_DB)
            if got is None:
                outcome.failed(name, "no such file, and no database stores its normal modes")
            elif not config.get("list_modes"):
                outcome.failed(name, "not here: the database stores its mode table (--list-modes), not the "
                                     "structure the modes move")
            else:
                from types import SimpleNamespace
                from ..engines.vibmode_viewer import Crystal23FreqParser
                print(f"\n  Modes in {name} (from the database):")
                Crystal23FreqParser.list_modes(SimpleNamespace(modes=got["modes"]))
            continue

        if config.get("list_modes"):
            print(f"\n  Modes in {name}:")
            _run_engine([out_file, "--list"], quiet=False)
            continue

        file_out = Path(output_dir) / (renamed.get(str(Path(out_file).resolve())) or Path(out_file).stem)
        file_out.mkdir(parents=True, exist_ok=True)
        before = {p for p in file_out.rglob("*") if p.suffix.lower() in _RENDER_EXTS}

        argv = [out_file, "--output-dir", str(file_out),
                "--amplitude", str(config.get("amplitude", 1.0)),
                "--frames", str(config.get("frames", 30))]
        if config.get("normalize"):
            argv.append("--normalize")
        if config.get("static"):
            argv.append("--static")
        if list(config.get("supercell") or [1, 1, 1]) != [1, 1, 1]:
            argv += ["--supercell", *[str(int(n)) for n in config["supercell"]]]

        if config.get("all_modes"):
            what = "every mode"
            argv.append("--all")
        else:
            mode = config.get("mode") or _representative_mode(out_file)
            if mode is None:
                outcome.failed(name, "no vibrational modes found")
                continue
            what = f"mode {mode}"
            argv += ["--mode", str(mode)]
            if config.get("gif"):
                argv += ["--gif", "--gif-fps", str(config.get("gif_fps", 20))]
            else:
                argv.append("--save")

        _run_engine(argv)
        new = _collect_new(file_out, before)
        for p in new:
            if note and p.lower().endswith(".html"):
                _banner(Path(p), note)
            print(f"    {name}: {what} → {Path(p).name}")
        if new:
            BC.keep_record([str(file_out)], Path(out_file).resolve(), named)
        output_files += new

    return output_files


# =============================================================================
# Registration
# =============================================================================

def register_freq_plotter() -> None:
    register(PlotterEntry(
        kind=PlotKind.FREQ,
        flag="freq",
        label="vibrational mode",
        handler=plot_freq,
        configure=configure_freq_plot,
        config_from_args=_freq_config_from_args,
        patterns=["*.out", "*.OUT"],
        sniff=detect.is_freq_output,
        accepts_energy_range=False,
        progress_tmpl="\n  Rendering vibrational modes for {n} file(s)...",
        not_found_msg="  No FREQ (.out with normal modes) files found.",
        menu_tmpl="Render vibrational modes ({n} files)",
        discovery_label="FREQ Vibrational Mode",
    ))


register_freq_plotter()
