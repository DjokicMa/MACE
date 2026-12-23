"""Cube (ECH3/POT3 volumetric) plotting handler for mace plotting.

Drives the relocated ``engines.crystal_cubeviz_plotly`` engine the same way the
legacy band/DOS handlers drive theirs: build an argv, point it at an explicit
``--save`` path so the engine *writes* HTML/PNG instead of ``fig.show()``, call
``main()`` inside a SystemExit-safe guard, and collect the files that appeared.

The engine resolves the cube sub-type (density / potential / spin / difference)
itself from the comment + filename, so this handler does not re-derive it — it
just forwards quantity sub-flags as the engine's own arithmetic/quantity options
(single source of truth, integration-plan C2). The ~66 engine flags are reachable
through ``engine_args`` (escape hatch), screened so output-controlling flags can
never override the ``--save`` writer discipline (integration-plan L4).

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group
"""
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ..prompts import (
    configure_plotly_formats,
    get_float_input,
    get_string_input,
    select_option,
    yes_no_prompt,
)
from .. import outcome
from ..registry import PlotKind, PlotterEntry, register

# Engine flags that write output or open a browser: never honored from the
# user's --engine-args escape hatch, so MACE's explicit --save path always wins.
_OUTPUT_CONTROLLING = frozenset({
    "--save", "--save-png", "--save-svg", "--save-pdf", "--save-gif",
    "--output-cube", "--visualize-result",
    "-i", "--interactive", "--iso-browse", "--slice-browse",
})

# mace --format -> engine save flag + file extension.
_FORMAT_FLAG = {
    "html": ("--save", "html"),
    "png": ("--save-png", "png"),
    "svg": ("--save-svg", "svg"),
    "pdf": ("--save-pdf", "pdf"),
}


def _engine_main():
    """Import the cube engine lazily (plotly/numpy only needed at render time)."""
    try:
        import plotly.graph_objects  # noqa: F401  (the engine imports without it; the drawing needs it)
        from ..engines import crystal_cubeviz_plotly as ccp
    except ImportError as e:
        # A bare ModuleNotFoundError traceback on plotly-less pythons (HPC
        # login nodes) reads like a MACE crash — name the missing optional
        # dependency and the fix instead.
        raise SystemExit(
            f"Cube rendering needs the optional 'plotly' package ({e}).\n"
            "Install it with: pip install plotly") from e
    return ccp.main


def _screen_engine_args(tokens: List[str]) -> Tuple[List[str], List[str]]:
    """Split escape-hatch tokens into (kept, rejected). A rejected output-control
    flag drops itself; following non-flag operands are left in place (argparse in
    the engine ignores stray values it doesn't expect only if attached — so we
    drop just the flag token and let the user see the warning)."""
    kept, rejected = [], []
    for tok in tokens:
        # the engine's argparse also takes --save=FILE and a shortened --iso-b
        name = tok.split("=", 1)[0]
        short = len(name) > 2 and name.startswith("--") and name not in ("--iso", "--slice")
        if name in _OUTPUT_CONTROLLING or (short and any(f.startswith(name) for f in _OUTPUT_CONTROLLING)):
            rejected.append(tok)
        else:
            kept.append(tok)
    return kept, rejected


# =============================================================================
# Configuration
# =============================================================================

def configure_cube_plot(interactive: bool = True) -> Dict[str, Any]:
    """Configure cube visualization parameters."""
    config: Dict[str, Any] = {
        "view": "iso",          # iso | slice | slice-all
        "iso": None,            # None -> engine auto-recommends isovalues
        "colorscale": None,
        "alpha": 0.5,         # see-through surfaces: the atoms and bonds inside stay visible
        "show_atoms": True,
        "bonds": False,
        "publication": False,
        "scale": None,          # None | 'log' | 'linear'
        "clip": 99.0,
        "color_range": None,
        "slice_axis": "z",
        "slice_pos": None,
        "operation": None,      # None | 'diff'
        "formats": ["html"],
        "engine_args": [],
    }

    if not interactive:
        return config

    print("\n" + "-" * 50)
    print("  CUBE VISUALIZATION CONFIGURATION")
    print("-" * 50)
    print("  Cube sub-type (density / potential / spin / difference) is detected")
    print("  automatically from each file; choose how to render it below.")

    view_choice = select_option(
        "How would you like to view the volume?",
        [
            "3D isosurface   - shells at constant value (best for densities/orbitals)",
            "Single 2D slice - one plane through the volume (best for ESP maps)",
            "Slice grid      - many parallel slices at once (explore the volume)",
        ],
        default=1,
    )
    config["view"] = ["iso", "slice", "slice-all"][view_choice - 1]

    if config["view"] == "iso":
        if yes_no_prompt("Auto-select isovalues (recommended)?", "yes"):
            config["iso"] = None
        else:
            while True:
                raw = get_string_input("  Isovalues, comma-separated (e.g. 0.001,0.01)", "0.001,0.01")
                try:
                    config["iso"] = [float(x) for x in raw.split(",") if x.strip()]
                    break
                except ValueError:
                    print(f"  '{raw}' is not a comma-separated list of numbers; try again.")
    else:
        axis_choice = select_option(
            "  Slice/stack axis:",
            ["z (recommended for slabs)", "y", "x"],
            default=1,
        )
        config["slice_axis"] = ["z", "y", "x"][axis_choice - 1]
        if config["view"] == "slice":
            if yes_no_prompt("  Use the best/middle slice automatically?", "yes"):
                config["slice_pos"] = None          # engine picks the best slice
            else:
                config["slice_pos"] = int(get_float_input("  Slice index (0-based)", 0))

    config["show_atoms"] = yes_no_prompt("Overlay atoms?", "yes")
    if config["show_atoms"]:
        config["bonds"] = yes_no_prompt("  Draw bonds between atoms?", "no")

    config["formats"] = configure_plotly_formats(interactive=True)

    if yes_no_prompt("Configure advanced appearance?", "no"):
        cs = get_string_input("  Plotly colorscale (blank = auto, e.g. Viridis/RdBu)", "")
        config["colorscale"] = cs or None
        scale_choice = select_option(
            "  Color scaling:",
            ["auto (engine decides)", "log (wide dynamic range)", "linear"],
            default=1,
        )
        config["scale"] = [None, "log", "linear"][scale_choice - 1]
        config["clip"] = get_float_input("  Color clip percentile (slices: the (100 - p)th to the pth percentile)", 99.0)
        config["publication"] = yes_no_prompt("  Publication styling (clean axes, no title)?", "no")

    return config


def _cube_config_from_args(args) -> Dict[str, Any]:
    cfg = configure_cube_plot(interactive=False)

    # View: --slice / --slice-all override the default iso view.
    if getattr(args, "slice", None):
        cfg["view"] = "slice"
        cfg["slice_axis"] = str(args.slice[0]).lower()
        cfg["slice_pos"] = int(args.slice[1])
    elif getattr(args, "slice_all", None):
        cfg["view"] = "slice-all"
        cfg["slice_axis"] = str(args.slice_all).lower()
    elif getattr(args, "view", None):
        cfg["view"] = args.view

    iso = getattr(args, "iso", None)
    if iso:
        try:
            cfg["iso"] = [float(x) for x in str(iso).split(",") if x.strip()]
        except ValueError:
            # argparse-style usage error, not a traceback
            print(f"Error: --iso expects comma-separated numbers (e.g. 0.001,0.01), got '{iso}'")
            raise SystemExit(2)

    if getattr(args, "diff", None):
        cfg["operation"] = "diff"

    cfg["colorscale"] = getattr(args, "colorscale", None) or None
    # NB: --alpha is owned by the band group (different default/semantics); cube
    # opacity stays at its engine default and is reachable via --engine-args.
    cfg["show_atoms"] = not getattr(args, "no_atoms", False)
    cfg["bonds"] = bool(getattr(args, "bonds", False))
    cfg["publication"] = bool(getattr(args, "publication", False))
    # --style (presets.py): the sign colors of spin/difference isosurfaces, a density map's colormap;
    # Publication also lays the figure out for a paper (--publication)
    cfg["style"] = getattr(args, "style", None) or "default"
    if cfg["style"] == "publication":
        cfg["publication"] = True
    if getattr(args, "log", False):
        cfg["scale"] = "log"
    elif getattr(args, "linear", False):
        cfg["scale"] = "linear"
    # Potential colors: chemistry (red = negative, the default) or physics (red = positive)
    cfg["potential_colors"] = getattr(args, "potential_colors", None) or "chemistry"
    cfg["clip"] = getattr(args, "clip", cfg["clip"])
    cfg["color_range"] = getattr(args, "color_range", None)
    cfg["title"] = getattr(args, "title", None)
    cfg["slices"] = getattr(args, "slices", None)

    fmt = getattr(args, "format", None)
    if fmt:
        cfg["formats"] = [fmt]

    ea = getattr(args, "engine_args", None)
    if ea:
        import shlex
        cfg["engine_args"] = shlex.split(ea) if isinstance(ea, str) else list(ea)

    return cfg


# =============================================================================
# Rendering
# =============================================================================

def _common_argv(config: Dict[str, Any]) -> List[str]:
    """Engine flags shared across views (not the per-file filename/save)."""
    argv: List[str] = []
    if config["view"] == "iso":
        if config.get("iso"):
            # one token: a negative first value would read as a flag
            argv += ["--iso=" + ",".join(str(v) for v in config["iso"])]
    elif config["view"] == "slice":
        pos = config.get("slice_pos")
        # A non-numeric position makes the engine pick its own best/middle slice
        # (CubeFile.get_best_visualization_slice) instead of a hard index-0 edge.
        argv += ["--slice", config.get("slice_axis", "z"),
                 str(pos) if pos is not None else "auto"]
    elif config["view"] == "slice-all":
        argv += ["--slice-all", config.get("slice_axis", "z")]
        if config.get("slices"):
            argv += ["--slices", str(int(config["slices"]))]

    if config.get("colorscale"):
        argv += ["--cmap", config["colorscale"]]
    argv += ["--alpha", str(config.get("alpha", 0.5))]
    if not config.get("show_atoms", True):
        argv += ["--no-atoms"]
    if config.get("bonds"):
        argv += ["--bonds"]
    if config.get("publication"):
        argv += ["--publication"]
    if config.get("style", "default") != "default":
        argv += ["--style", config["style"]]
    if config.get("potential_colors", "chemistry") != "chemistry":
        argv += ["--potential-colors", config["potential_colors"]]
    if config.get("scale") == "log":
        argv += ["--log-scale"]
    elif config.get("scale") == "linear":
        argv += ["--linear-scale"]
    argv += ["--clip", str(config.get("clip", 99.0))]
    if config.get("color_range"):
        argv += ["--color-range", str(config["color_range"])]
    # no title by default (U-144): the engine's own ("Density - file.CUBE") is replaced by --title's or none
    argv += [f"--title={config.get('title') or ''}"]

    engine_args = config.get("engine_args") or []
    if engine_args:
        kept, rejected = _screen_engine_args(list(engine_args))
        if rejected:
            print(f"    Ignoring output-controlling engine-args (MACE owns output): {' '.join(rejected)}")
        argv += kept
    return argv


def _save_flags(base: str, output_dir: str, view: str, formats: List[str]) -> List[Tuple[str, str]]:
    """(engine_flag, path) pairs for each requested format."""
    pairs = []
    for fmt in formats:
        flag, ext = _FORMAT_FLAG.get(fmt, ("--save", "html"))
        path = str(Path(output_dir) / f"{base}.{view}.{ext}")
        pairs.append((flag, path))
    return pairs


def _run_engine(argv: List[str]) -> str:
    """Run the engine with its own progress lines kept off the screen; returns them (the cube's data type,
    the isovalues it chose, and the cause when it fails)."""
    main = _engine_main()
    argv_backup = sys.argv
    with outcome.quiet() as kept:
        try:
            sys.argv = ["crystal_cubeviz_plotly.py", *argv]
            main()
        except (Exception, SystemExit) as e:  # engines sys.exit() on bad input
            # Same contract as the freq handler: SystemExit(0/None) is a normal
            # engine exit (e.g. the all-zeros warning path), not an error; a bare
            # integer exit code means the engine printed its message (kept).
            if not (isinstance(e, SystemExit) and e.code in (0, None)):
                print(f"Engine aborted (exit {e.code})" if isinstance(e, SystemExit) else f"Error: {e}")
        finally:
            sys.argv = argv_backup
    return kept.getvalue()


def _what(said: str, config: Dict[str, Any], kind: str = "") -> str:
    """What a figure shows, for its one line: "density, isovalue 0.5", "potential, z slice"."""
    import re
    types = re.findall(r"^Data type: (.+)$", said, re.M)
    kind = kind or (types[-1].strip() if types else "")
    view = config.get("view", "iso")
    axis = config.get("slice_axis", "z")
    if view == "slice":
        how = f"{axis} slice" + (f" {config['slice_pos']}" if config.get("slice_pos") is not None else "")
    elif view == "slice-all":
        how = f"slices along {axis}"
    else:
        isos = config.get("iso")
        if not isos:
            m = re.findall(r"^Using isovalue\(s\): ([^(]+)", said, re.M)
            isos = [float(v) for v in m[-1].split(",") if v.strip()] if m else []
        vals = sorted({abs(float(v)) for v in isos})
        signed = any(float(v) < 0 for v in isos) and any(float(v) > 0 for v in isos)
        nums = ", ".join(("±" if signed else "") + f"{v:.4g}" for v in vals)
        how = (f"isovalue {nums}" if len(vals) == 1 else f"isovalues {nums}") if vals else "isosurface"
    return f"{kind}, {how}" if kind else how


def _wrote(path: str, source: str, output_files: List[str], said: str = "", what: str = "") -> None:
    """One line for the figure, or the failure (the run then exits non-zero, outcome)."""
    if Path(path).exists():
        output_files.append(path)
        print(f"    {source}: {what} → {Path(path).name}" if what else f"    {source} → {Path(path).name}")
    else:
        import io
        outcome.failed(source, outcome.cause(io.StringIO(said), f"{Path(path).name} was not written"))


ISO_NEEDS = "an isosurface picture needs scikit-image (pip install scikit-image); --view slice works without it"


def iso_refused(config: Dict[str, Any], names: List[str]) -> bool:
    """The isosurface view without scikit-image (it would draw an empty box): refused in one line for
    ``names`` (the run ends with 2 when nothing else was drawn, 1 beside drawn figures). False otherwise."""
    if (config.get("view") or "iso") != "iso":
        return False
    _engine_main()
    from ..engines import crystal_cubeviz_plotly as ccp
    if ccp.HAS_SKIMAGE:
        return False
    outcome.refused(ISO_NEEDS, names)
    return True


def plot_cube(files: List[str], config: Dict[str, Any], output_dir: str = ".") -> List[str]:
    """Render cube files. ``operation='diff'`` subtracts exactly two cubes into a
    single figure; otherwise each file is rendered independently. A cube file that
    is gone is drawn from the grid materials.db stored for it (--db)."""
    import tempfile
    if iso_refused(config, [Path(f).name for f in files]):
        return []
    with tempfile.TemporaryDirectory(prefix="mace-stored-cube-") as tmp:
        return _plot_cube([_stored_or_file(f, tmp) for f in files], config, output_dir, given=files)


def _stored_or_file(cube_file: str, tmp: str) -> str:
    """``cube_file``, or when it is gone, the grid materials.db stored for it written as a cube file under ``tmp``
    (mace.database.arrays.write_stored_cube: the values bit for bit, at the file's own path below ``tmp``, so the
    engine reads the same name)."""
    if Path(cube_file).exists():
        return cube_file
    from mace.database import arrays
    from mace.gui import results
    got = arrays.write_stored_cube(cube_file, tmp, results.ARRAY_DB)
    if got is None:
        return cube_file
    print(f"    {Path(cube_file).name}: not here, drawn from the database")
    return str(got)


def _plot_cube(files: List[str], config: Dict[str, Any], output_dir: str = ".", given=None) -> List[str]:
    """``given``: the files as named (``files`` holds a stored cube's temporary copy in place of a file that is
    gone): two of one name drawn into the folder -o names are named apart (bandos_cli.figure_names, S-64)."""
    if not config.get("dry_run"):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_files: List[str] = []
    common = _common_argv(config)
    view = config.get("view", "iso")
    formats = config.get("formats") or ["html"]

    if config.get("operation") == "diff":
        if len(files) != 2:
            outcome.failed("--diff", f"takes exactly 2 cubes, got {len(files)}")
            return []
        if config.get("dry_run"):          # --dry-run: the one figure of the difference (its first format), not drawn
            for _flag, path in _save_flags(f"{Path(files[0]).stem}_minus_{Path(files[1]).stem}", output_dir, "diff",
                                           formats[:1]):
                print(f"Would write: {path}")
            return []
        _plot_difference(files[0], files[1], common, output_dir, formats, output_files, config)
        return output_files

    # a density map in the style's sequential colormap (signed maps keep the engine's RdBu, B6)
    seq = {"vesta": "Rainbow", "grayscale": "Greys", "colorblind": "Cividis"}.get(config.get("style", "default"))  # british-ok: a colormap name
    from .. import bandos_cli as BC
    given = list(given or files)
    named = BC.named_folder(config, output_dir)
    renamed = BC.figure_names("cube", given, config, named, _FORMAT_FLAG.get(formats[0], ("--save", "html"))[1],
                              key=lambda p: Path(p).stem, tail=f".{view}", where=output_dir)
    for cube_file, as_given in zip(files, given):
        base = renamed.get(str(Path(as_given).resolve())) or Path(cube_file).stem
        extra = ["--cmap", seq] if seq and not config.get("colorscale") and "_dens" in Path(cube_file).name.lower() else []
        before = len(output_files)
        for flag, path in _save_flags(base, output_dir, view, formats):
            said = _run_engine([cube_file, *common, *extra, flag, path])
            _wrote(path, Path(cube_file).name, output_files, said, _what(said, config))
        BC.keep_record(output_files[before:], Path(as_given).resolve(), named, drawn_from=cube_file)
    # only the cubes asked for: a difference density (SCF - PATO, opt2d3's Density 2) is --diff's
    return output_files


def _plot_difference(a: str, b: str, common: List[str], output_dir: str, formats: List[str],
                     output_files: List[str], config: Dict[str, Any] = None) -> None:
    """One figure of the difference ``a - b`` (grids aligned), named ``<a>_minus_<b>``. The engine draws a
    difference from the cube it writes of it (--output-cube): that cube goes to a temporary folder."""
    import tempfile
    base = f"{Path(a).stem}_minus_{Path(b).stem}"
    with tempfile.TemporaryDirectory(prefix="mace-cube-difference-") as tmp:
        result = str(Path(tmp) / f"{base}.CUBE")
        for flag, path in _save_flags(base, output_dir, "diff", formats):
            said = _run_engine(["--subtract", a, b, "--align-grids", "--output-cube", result, "--visualize-result",
                                *common, flag, path])
            _wrote(path, f"{Path(a).name} − {Path(b).name}", output_files, said,
                   _what(said, config or {}, "difference"))


# =============================================================================
# Registration
# =============================================================================

def register_cube_plotter() -> None:
    register(PlotterEntry(
        kind=PlotKind.CUBE,
        flag="cube",
        label="cube volumetric",
        handler=plot_cube,
        configure=configure_cube_plot,
        config_from_args=_cube_config_from_args,
        patterns=["*.cube", "*.CUBE"],
        accepts_energy_range=False,
        progress_tmpl="\n  Plotting {n} cube file(s)...",
        not_found_msg="  No cube (.CUBE) files found.",
        menu_tmpl="Plot cube volumetrics ({n} files)",
        discovery_label="Cube Volumetric",
    ))


register_cube_plotter()
