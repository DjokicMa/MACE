"""Legacy plotters (band / DOS / structure) for mace plotting.

These ``configure_*`` / ``plot_*`` functions are moved verbatim from
``main.py`` (Phase 0 registry refactor). The ONLY change versus the originals
is the ``Plotting/`` directory depth — this module lives one package level
deeper than the old ``main.py``, so the relative path is recomputed. The
underlying engines (``ipBANDS_V2`` / ``ipDOS_V2`` / ``plottingCIFs``) are
untouched and still imported lazily inside each ``plot_*`` call.

At import time this module registers the three legacy plotters into the
registry, so ``import mace.plotting.handlers`` is all that's needed to make
band/DOS/structure discoverable and dispatchable.

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group
"""
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

from ..prompts import (
    configure_output_formats,
    get_float_input,
    get_string_input,
    select_option,
    yes_no_prompt,
)
from .. import outcome
from ..registry import PlotKind, PlotterEntry, register

# Repo-root/Plotting (this file: mace/plotting/handlers/legacy.py -> parents[3] = repo root).
_PLOTTING_DIR = Path(__file__).resolve().parents[3] / "Plotting"


# =============================================================================
# Band Structure Plotting
# =============================================================================

def _interactive_window(config: Dict[str, Any]):
    """The energy range the interactive questions offer: a project folder's
    mace-folder.toml [plots] energy_window when there is one (said once),
    else the built-in -6 to +6 eV (the CLI and GUI default); ``config`` takes it as its default."""
    from mace.utils import folder_settings
    fs = folder_settings.load()
    folder_settings.warn_once(fs)
    win = folder_settings.plot_defaults(fs)
    if win:
        config['e_lower'], config['e_upper'] = win['e_lower'], win['e_upper']
        folder_settings.note(f"energy range {win['e_lower']:g} to {win['e_upper']:+g} eV from {fs.path}")
    return config['e_lower'], config['e_upper']


def configure_band_plot(interactive: bool = True) -> Dict[str, Any]:
    """Configure band structure plotting parameters."""
    config = {
        'e_lower': -6.0,
        'e_upper': 6.0,
        # opaque lines; spin colors None: the plot style's pair (presets.py SPIN_COLORS by default)
        'alpha': 1.0,
        'segments': None,
        'auto_width': True,
        'gap_width': 0.05,
        'no_gaps': True,
        'spin_up_color': None,
        'spin_down_color': None,
        'formats': ['png', 'svg'],
        **_style_defaults(),
    }

    if not interactive:
        return config

    print("\n" + "-" * 40)
    print("  BAND STRUCTURE CONFIGURATION")
    print("-" * 40)

    lo, hi = _interactive_window(config)
    if yes_no_prompt(f"Use default energy range ({lo:g} to {hi:+g} eV)?", "yes"):
        pass
    else:
        config['e_lower'] = get_float_input("  Lower energy limit (eV)", lo)
        config['e_upper'] = get_float_input("  Upper energy limit (eV)", hi)

    config['formats'] = configure_output_formats(interactive=True)

    if yes_no_prompt("Configure advanced options?", "no"):
        config['alpha'] = get_float_input("  Opacity (1 = opaque; below 1 overlapping bands stack)", 1.0)
        config['auto_width'] = yes_no_prompt("  Auto-adjust figure width?", "yes")
        config['no_gaps'] = yes_no_prompt("  Hide gaps at path discontinuities?", "yes")

        if yes_no_prompt("  Customize spin colors?", "no"):
            from ..presets import spin_colors
            pair = spin_colors(config.get('style'))
            config['spin_up_color'] = get_string_input("    Spin-up color (hex)", pair['up'])
            config['spin_down_color'] = get_string_input("    Spin-down color (hex)", pair['down'])

    return config


def _style_defaults() -> Dict[str, Any]:
    """The plot style, DOS colors and spin styling (presets.STYLE_OPTIONS: --style, --spin-colors,
    --spin-down-style, --dos-colors, --dos-spin, --no-dos-total), the energy unit and the renderer:
    the built-in defaults (the flags override them; a folder's [plots] sets them as defaults)."""
    return {'style': 'default', 'dos_colors': None, 'dos_total': True, 'spin_dos': 'auto', 'spin_style': 'dash',
            'spin_colors': None, 'band_color': None, 'band_style': None, 'dos_smooth': None, 'units': None, 'backend': None}


def _style_argv(config: Dict[str, Any], dos: bool) -> List[str]:
    """--style/--spin-style/--band-color (and for a DOS --dos-colors/--no-total/--spin-dos) for the
    plotter, only when they are not the defaults."""
    out = []
    if config.get('band_color'):
        out += ['--band-color', config['band_color']]
    if config.get('band_style') and config['band_style'] != 'auto':
        out += ['--band-style', config['band_style']]
    if config.get('style', 'default') != 'default':
        out += ['--style', config['style']]
    if config.get('spin_style', 'dash') != 'dash':
        out += ['--spin-style', config['spin_style']]
    if dos:
        if config.get('dos_colors'):
            out += ['--dos-colors', config['dos_colors']]
        if config.get('dos_total') is False:
            out.append('--no-total')
        if config.get('spin_dos', 'auto') != 'auto':
            out += ['--spin-dos', config['spin_dos']]
        from ..presets import smooth_sigma
        if smooth_sigma(config.get('dos_smooth')):
            out += ['--dos-smooth', repr(float(config['dos_smooth']))]
    return out


def _out_dir(data_file: Path, output_dir) -> Path:
    """Where a band/DOS figure goes: -o when given (B8), else beside the data (the plotter's folder)."""
    if output_dir in (None, ""):
        return data_file.parent
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


def _draw_dir(out_dir: Path, new_name) -> Path:
    """Where a plotter that names its own figure draws this one: ``out_dir``, or, for a figure named apart
    (S-64), a folder MACE stages for itself inside it, since the plotter's own name is the other input's."""
    if not new_name:
        return out_dir
    import tempfile
    return Path(tempfile.mkdtemp(prefix=".mace-plot-", dir=str(out_dir)))


def _take(draw_dir: Path, out_dir: Path, base_name: str, new_name, tail: str, formats, source, output_dir,
          output_files: List[str]) -> bool:
    """The figures of one input, under their name in ``out_dir`` (``new_name`` when named apart) and in the
    record of the folder -o names; whether any was written."""
    from ..bandos_cli import keep_record
    new = []
    for fmt in formats:
        drawn = draw_dir / f"{base_name}{tail}.{fmt}"
        if drawn.exists():
            out_file = out_dir / f"{new_name or base_name}{tail}.{fmt}"
            if drawn != out_file:
                os.replace(drawn, out_file)
            new.append(str(out_file))
            print(f"    Generated: {out_file.name}")
    keep_record(new, source, output_dir)
    output_files += new
    return bool(new)


def _backend(config: Dict[str, Any]) -> str:
    from ..bandos_cli import choose_backend
    return choose_backend(config.get('backend'))


def _staged_f25(kind: str, files: List[str], config: Dict[str, Any], output_dir, run) -> List[str]:
    """The matplotlib plotters read BAND.DAT/DOSS.DAT files: each fort.25 (``*.f25``) among ``files`` is
    converted (mace/plotting/f25.py) into a scratch folder beside copies of the run's small files and
    drawn from there, the figure written beside the f25 (or into -o) as for the DAT. Returns the figures
    of the f25 files; the other files go on to ``run`` as before. The names are settled over every f25
    before the first is converted (S-64), and the record names the f25 (config STAGED: the name, the
    source, the folder -o names)."""
    import tempfile
    from .. import f25
    from ..bandos_cli import figure_names
    renamed = figure_names(kind, files, config, output_dir, _formats(config)[0])
    made: List[str] = []
    for f in files:
        src = Path(f).resolve()
        print(f"\n  Plotting: {src.name}")
        try:
            info = f25.describe(src, config.get('f25_domain') or 'auto')
            run_no = int(config['f25_run']) - 1 if config.get('f25_run') else -1
            if info.get('kind') not in ('BAND', 'DOSS') or (kind != 'any' and f25.plot_kind(src, kind) is None):
                raise ValueError(f"{src.name} holds {info.get('kind') or 'no BAND or DOSS'} data, not "
                                 f"{'band structure' if kind == 'band' else 'DOS'} data")
            if info.get('n_runs', 1) > 1:
                print(f"    {info['n_runs']} runs in this fort.25 (CRYSTAL appends): drawing the last")
            if info.get('domain') == 'phonon':      # (this is the matplotlib path: the plotly one reads the f25 itself)
                raise ValueError("phonon bands and DOS (frequencies) are drawn by the plotly backend: "
                                 "pip install plotly kaleido, or --backend plotly")
            with tempfile.TemporaryDirectory(prefix="mace-f25-") as tmp:
                dat, _ = f25.materialize(src, tmp, 'BAND' if kind == 'band' else 'DOSS',
                                         config.get('f25_domain') or 'auto', run=run_no)
                staged = {**config, STAGED: (renamed.get(str(src)), str(src), output_dir)}
                made += run([str(dat)], staged, str(_out_dir(src, output_dir)))
        except Exception as e:
            outcome.failed(src.name, str(e))
    return made


STAGED = "_staged_f25"


def _formats(config: Dict[str, Any]) -> List[str]:
    from ..bandos_cli import formats_of
    return formats_of(config, 'matplotlib')


def _names_of(kind: str, files: List[str], config: Dict[str, Any], output_dir):
    """(renamed, source of a drawn file, the folder -o names) for the matplotlib band and DOS plotters: the
    names figure_names settles (S-64), or for a fort.25's DAT (_staged_f25) the f25's own."""
    staged = config.get(STAGED)
    if staged:
        new, src, named = staged
        dat = str(Path(files[0]).resolve())
        return ({dat: new} if new else {}), (lambda p: Path(src)), named
    from ..bandos_cli import figure_names
    return figure_names(kind, files, config, output_dir, _formats(config)[0]), (lambda p: p), output_dir


def _split_f25(files: List[str]):
    from .. import f25
    return [f for f in files if not f25.is_f25_name(f)], [f for f in files if f25.is_f25_name(f)]


def plot_bands(files: List[str], config: Dict[str, Any], output_dir: str = None) -> List[str]:
    """Plot band structures for the given files: into ``output_dir`` (mace plotting -o) when
    given, else beside each data file. Drawn by plotly as mace gui draws them (bandos_cli),
    or by ipBANDS_V2 (matplotlib: --backend matplotlib, or no plotly/kaleido here)."""
    if _backend(config) == 'plotly':
        from ..bandos_cli import plot
        return plot('band', files, config, output_dir)
    plain, staged = _split_f25(files)
    if staged:
        made = _staged_f25('band', staged, config, output_dir, plot_bands)
        return made + (plot_bands(plain, config, output_dir) if plain else [])
    from ..bandos_cli import formats_of, spin_pair
    config = {**config, 'formats': formats_of(config, 'matplotlib')}
    pair = spin_pair(config)
    plotting_dir = _PLOTTING_DIR
    if str(plotting_dir) not in sys.path:
        sys.path.insert(0, str(plotting_dir))

    try:
        import ipBANDS_V2 as band_plotter
    except ImportError as e:
        print("  Error: Could not import band plotting module.")
        print(f"  Expected location: {plotting_dir / 'ipBANDS_V2.py'}")
        print(f"  Import error: {e}")
        import traceback
        traceback.print_exc()
        outcome.failed("band plotter", str(e))
        return []

    output_files = []
    original_dir = os.getcwd()
    renamed, source_of, named = _names_of('band', files, config, output_dir)

    for band_file in files:
        band_path = Path(band_file).resolve()
        work_dir = band_path.parent
        out_dir = _out_dir(band_path, output_dir)
        draw_dir = out_dir

        print(f"\n  Plotting: {band_path.name}")
        if not band_path.is_file():          # the matplotlib plotter would name a folder or a glob instead
            outcome.failed(band_path.name, "no such file")
            continue
        if _no_potc(band_path, config):
            continue

        argv_backup = sys.argv
        try:
            os.chdir(work_dir)
            draw_dir = _draw_dir(out_dir, renamed.get(str(band_path)))

            sys.argv = [
                'ipBANDS_V2.py',
                str(config['e_lower']),
                str(config['e_upper']),
            ]

            # Always forward alpha: gating on a default once silently dropped the
            # configured transparency
            sys.argv.extend(['--alpha', str(config['alpha'])])
            # this file only (the plotter otherwise draws every BAND.DAT of the folder), into out_dir
            sys.argv.extend(['--file', band_path.name, '--output-dir', str(draw_dir)])
            if config['auto_width'] and not config.get('width'):     # --width: that width
                sys.argv.append('--auto-width')
            if config['no_gaps']:
                sys.argv.append('--no-gaps')
            if config['gap_width'] != 0.05:
                sys.argv.extend(['--gap-width', str(config['gap_width'])])
            # the spin pair of the style and --spin-colors (custom colors over it), as the GUI's
            sys.argv.extend(['--spin-up-color', pair['up'], '--spin-down-color', pair['down']])
            sys.argv.extend(_style_argv(config, dos=False))
            sys.argv.extend(_size_argv(config, band=True))
            if config.get('formats'):
                sys.argv.extend(['--formats', ','.join(config['formats'])])
            if config.get('band_path'):
                sys.argv.extend(['--band-path', str(Path(config['band_path']).resolve())])
            sys.argv.extend(_reference_argv(config))

            band_plotter.main()

            from ..bandos_cli import band_stem
            base_name = band_stem(band_path)      # the name ipBANDS_V2 writes (fe_band.BAND.DAT -> fe)
            formats = config.get('formats', ['svg'])
            wrote = _take(draw_dir, out_dir, base_name, renamed.get(str(band_path)), ".BANDS", formats,
                          source_of(band_path), named, output_files)
            if not wrote:
                outcome.failed(band_path.name, "no band figure was written")

        except (Exception, SystemExit) as e:
            # The legacy plotters call sys.exit() on bad input; SystemExit is not
            # an Exception, so without catching it one bad file aborted the whole
            # batch and the mace process.
            outcome.failed(band_path.name, str(e))
        finally:
            sys.argv = argv_backup
            os.chdir(original_dir)
            if draw_dir != out_dir:
                import shutil
                shutil.rmtree(draw_dir, ignore_errors=True)

    return output_files


def _no_potc(data_file: Path, config: Dict[str, Any]) -> bool:
    """--energy-reference vacuum without the run's POTC files beside the data:
    says so (the file is skipped, as a plotter error skips it)."""
    if config.get('energy_reference') != 'vacuum':
        return False
    import re
    material = re.sub(r'([._]band\.band\.dat|_doss\.DOSS\.DAT)$', '', data_file.name, flags=re.IGNORECASE)
    need = [data_file.parent / f"{material}_POTC.POTC.DAT", data_file.parent / f"{material}_POTC.out"]
    if all(p.is_file() for p in need):
        return False
    outcome.failed(data_file.name, f"--energy-reference vacuum needs the run's POTC files beside the data "
                                   f"({need[0].name} and {need[1].name})")
    return True


def _reference_argv(config: Dict[str, Any]) -> List[str]:
    """--fermi-shift / --energy-reference for the plotter, only when they are
    not the defaults (0 eV, auto): without them its command line is as before."""
    out = []
    if config.get('fermi_shift'):
        out += ['--fermi-shift', repr(float(config['fermi_shift']))]
    if config.get('energy_reference', 'auto') != 'auto':
        out += ['--energy-reference', str(config['energy_reference'])]
    return out


def _style_config(args) -> Dict[str, Any]:
    out = _style_defaults()
    for k in out:
        v = getattr(args, k, None)
        if v is not None:
            out[k] = v
    # the plotly figure's labels and reference line (--no-fermi-line, --no-k-labels, --no-spin-labels)
    for flag, key in (('no_fermi_line', 'fermi_line'), ('no_k_labels', 'k_labels'), ('no_spin_labels', 'spin_labels')):
        if getattr(args, flag, False):
            out[key] = False
    for k in ('spin_up_color', 'spin_down_color'):
        if getattr(args, k, None):
            out[k] = getattr(args, k)
    fmt = getattr(args, 'format', None)
    if fmt in ('png', 'svg', 'pdf', 'html'):
        out['formats'] = [fmt]
    return out


def _size_config(args) -> Dict[str, Any]:
    """--width/--height (inches) and --dpi of a band/DOS/band + DOS figure (None: the backend's own)."""
    out = {}
    for k in ('width', 'height', 'dpi'):
        v = getattr(args, k, None)
        if v is not None:
            if v <= 0:
                raise SystemExit(f"mace plotting: --{k} must be positive")
            out[k] = v
    return out


def _size_argv(config: Dict[str, Any], band: bool) -> List[str]:
    """The matplotlib plotters' --fixed-width/--fixed-height/--dpi."""
    out = []
    if config.get('width'):
        out += ['--fixed-width', str(config['width'])]
    if config.get('height'):
        out += ['--fixed-height', str(config['height'])]
    if config.get('dpi'):
        out += ['--dpi', str(int(config['dpi']))]
    return out


def _reference_config(args) -> Dict[str, Any]:
    return {'fermi_shift': float(getattr(args, 'fermi_shift', 0.0) or 0.0),
            'energy_reference': getattr(args, 'energy_reference', None) or 'auto',
            'f25_domain': getattr(args, 'f25_domain', None) or 'auto',
            'f25_run': getattr(args, 'f25_run', None)}


def _band_config_from_args(args) -> Dict[str, Any]:
    return {
        'e_lower': args.e_lower,
        'e_upper': args.e_upper,
        'alpha': args.alpha,
        'no_gaps': args.no_gaps,
        'auto_width': True,
        'gap_width': 0.05,
        'spin_up_color': getattr(args, 'spin_up_color', None),
        'spin_down_color': getattr(args, 'spin_down_color', None),
        'segments': None,
        'title': getattr(args, 'title', None),         # --title: the plotly figure's (U-144)
        **_style_config(args),
        # absolute: the plotter runs in the data file's directory
        'band_path': str(Path(args.band_path).resolve()) if getattr(args, 'band_path', None) else None,
        **_reference_config(args),
        **_size_config(args),
    }


# =============================================================================
# DOS Plotting
# =============================================================================

def configure_dos_plot(interactive: bool = True) -> Dict[str, Any]:
    """Configure DOS plotting parameters."""
    config = {
        'e_lower': -6.0,
        'e_upper': 6.0,
        'projection_type': 'auto',
        'x_scale': 'auto',
        'element_mode': 'all',
        'composition': True,
        'vb_range': 0.5,
        'cb_range': 0.5,
        'formats': ['png', 'svg'],
        **_style_defaults(),
    }

    if not interactive:
        return config

    print("\n" + "-" * 40)
    print("  DOS CONFIGURATION")
    print("-" * 40)

    lo, hi = _interactive_window(config)
    if yes_no_prompt(f"Use default energy range ({lo:g} to {hi:+g} eV)?", "yes"):
        pass
    else:
        config['e_lower'] = get_float_input("  Lower energy limit (eV)", lo)
        config['e_upper'] = get_float_input("  Upper energy limit (eV)", hi)

    mode = select_option(
        "DOS colors (which projections, as mace gui's DOS colors):",
        [
            "auto - one element by orbital, two or three element x orbital, more by element",
            "total - the total only",
            "element - each element",
            "orbital - each orbital (s, p, d, f)",
            "element-orbital - each element's orbitals",
        ],
        default=1
    )
    config['dos_colors'] = ['auto', 'total', 'element', 'orbital', 'element-orbital'][mode - 1]

    config['formats'] = configure_output_formats(interactive=True)

    if yes_no_prompt("Configure advanced options?", "no"):
        config['composition'] = yes_no_prompt("  Show VB/CB composition labels?", "yes")

        if config['composition']:
            config['vb_range'] = get_float_input("  VB analysis range (eV below VBM)", 0.5)
            config['cb_range'] = get_float_input("  CB analysis range (eV above CBM)", 0.5)

        scale_choice = select_option(
            "  X-axis scaling mode:",
            [
                "auto - Full range automatic",
                "upper_half - Scale based on conduction band",
                "lower_half - Scale based on valence band",
                "fermi:2 - Focus around Fermi level",
            ],
            default=1
        )
        config['x_scale'] = ['auto', 'upper_half', 'lower_half', 'fermi:2'][scale_choice - 1]

    return config


def _reach_note(dos_file) -> None:
    """Print why a band-index DOS (a 1D material's default) stops too low above E_F (mace.utils.doss_reach)."""
    try:
        from mace.utils import doss_reach
        note = doss_reach.cached_note(Path(dos_file))
    except Exception:
        note = None
    if note:
        print(f"    Note: {Path(dos_file).name}: {note}")


# ipDOS_V2's progress lines that mace plotting does not print (one line per figure)
_DOS_PROGRESS = ("Processing ", "Total DOS in scaling region", "X-axis limits")


def plot_dos(files: List[str], config: Dict[str, Any], output_dir: str = None) -> List[str]:
    """Plot DOS for the given files: into ``output_dir`` (mace plotting -o) when given, else
    beside each data file."""
    # 'tm_orb' (transition-metal orbital, others total) is an ipDOS *element_mode*,
    # not a proj_type. Both the interactive menu and the CLI expose it as a
    # projection choice, so map it back here; otherwise ipDOS_V2 rejects
    # proj_type='tm_orb' with sys.exit(1). Copy the config so we don't mutate the
    # caller's dict.
    if _backend(config) == 'plotly':
        from ..bandos_cli import plot
        for f in files:
            _reach_note(f)
        return plot('dos', files, config, output_dir)
    if config.get('log_dos'):
        # the matplotlib DOS figure has no log axis: refused, never silently dropped
        why = "the matplotlib DOS figure cannot draw --log-dos; use --backend plotly (needs plotly and kaleido)"
        outcome.refused(why, [Path(f).name for f in files])
        return []
    plain, staged = _split_f25(files)
    if staged:
        made = _staged_f25('dos', staged, config, output_dir, plot_dos)
        return made + (plot_dos(plain, config, output_dir) if plain else [])
    from ..bandos_cli import formats_of, spin_pair
    if config.get('projection_type') in (None, 'auto'):
        # no --projection: the projections and colors of the GUI (--dos-colors, auto by default)
        config = {**config, 'projection_type': 'both', 'dos_colors': config.get('dos_colors') or 'auto'}
    config = {**config, 'formats': formats_of(config, 'matplotlib')}
    if config.get('projection_type') == 'tm_orb':
        config = {**config, 'projection_type': 'total', 'element_mode': 'tm_orb'}
    pair = spin_pair(config)

    plotting_dir = _PLOTTING_DIR
    if str(plotting_dir) not in sys.path:
        sys.path.insert(0, str(plotting_dir))

    try:
        import ipDOS_V2 as dos_plotter
    except ImportError:
        print("  Error: Could not import DOS plotting module.")
        print(f"  Expected location: {plotting_dir / 'ipDOS_V2.py'}")
        outcome.failed("DOS plotter", "could not import ipDOS_V2")
        return []

    output_files = []
    original_dir = os.getcwd()

    renamed, source_of, named = _names_of('dos', files, config, output_dir)
    for dos_file in files:
        dos_path = Path(dos_file).resolve()
        work_dir = dos_path.parent
        out_dir = _out_dir(dos_path, output_dir)
        draw_dir = out_dir

        print(f"\n  Plotting: {dos_path.name}")
        if not dos_path.is_file():          # the matplotlib plotter would name a folder or a glob instead
            outcome.failed(dos_path.name, "no such file")
            continue
        if _no_potc(dos_path, config):
            continue
        _reach_note(dos_path)

        argv_backup = sys.argv
        try:
            os.chdir(work_dir)

            sys.argv = [
                'ipDOS_V2.py',
                str(config['e_lower']),
                str(config['e_upper']),
                config['projection_type'],
                config['x_scale'],
                config['element_mode'],
            ]

            if not config['composition']:
                sys.argv.append('--no-composition')
            if config['vb_range'] != 0.5:
                sys.argv.extend(['--vb-range', str(config['vb_range'])])
            if config['cb_range'] != 0.5:
                sys.argv.extend(['--cb-range', str(config['cb_range'])])
            if config.get('formats'):
                sys.argv.extend(['--formats', ','.join(config['formats'])])
            sys.argv.extend(_reference_argv(config))
            sys.argv.extend(_style_argv(config, dos=True))
            sys.argv.extend(_size_argv(config, band=False))
            # the spin pair of the style and --spin-colors (custom colors over it): the total's two lines
            sys.argv.extend(['--spin-up-color', pair['up'], '--spin-down-color', pair['down']])
            # this file only (the plotter otherwise draws every DOSS.DAT of the folder), into out_dir
            draw_dir = _draw_dir(out_dir, renamed.get(str(dos_path)))
            sys.argv.extend(['--file', dos_path.name, '--output-dir', str(draw_dir)])

            # the plotter's progress lines ("Processing ...", its scaling and axis limits) stay off the screen,
            # its other lines (the spin layout, the file saved) are printed; its error line names the cause
            with outcome.quiet() as kept:
                try:
                    dos_plotter.main()
                except (Exception, SystemExit) as e:   # boundary: the plotter's failure, re-raised with its own cause
                    raise RuntimeError(outcome.cause(kept, str(e))) from e
            for line in kept.getvalue().splitlines():
                if line.strip() and not line.strip().startswith(_DOS_PROGRESS):
                    print(line)

            base_name = dos_path.name.replace('_doss.DOSS.DAT', '').replace('.DOSS.DAT', '')
            formats = config.get('formats', ['svg'])
            wrote = _take(draw_dir, out_dir, base_name, renamed.get(str(dos_path)), ".DOSS", formats,
                          source_of(dos_path), named, output_files)
            if not wrote:
                outcome.failed(dos_path.name, "no DOS figure was written")

        except (Exception, SystemExit) as e:
            outcome.failed(dos_path.name, str(e))
        finally:
            sys.argv = argv_backup
            os.chdir(original_dir)
            if draw_dir != out_dir:
                import shutil
                shutil.rmtree(draw_dir, ignore_errors=True)

    return output_files


def _dos_config_from_args(args) -> Dict[str, Any]:
    return {
        'e_lower': args.e_lower,
        'e_upper': args.e_upper,
        # no --projection: the GUI's projections (--dos-colors); matplotlib only
        'projection_type': args.projection or 'auto',
        'projection_given': args.projection is not None,
        'x_scale': 'auto',
        'element_mode': 'all',
        'composition': not args.no_composition,
        'vb_range': 0.5,
        'cb_range': 0.5,
        'log_dos': bool(getattr(args, 'log_dos', False)),
        'title': getattr(args, 'title', None),         # --title: the plotly figure's (U-144)
        **_reference_config(args),
        **_style_config(args),
        **_size_config(args),
    }


# =============================================================================
# Band structure + DOS (one figure, a shared energy axis: mace gui's band + DOS view)
# =============================================================================

def configure_band_dos_plot(interactive: bool = True) -> Dict[str, Any]:
    """Configure the band + DOS figure (the band options and the DOS colors)."""
    config = {**configure_band_plot(False), 'dos_colors': None}
    if not interactive:
        return config
    print("\n" + "-" * 40)
    print("  BAND STRUCTURE + DOS CONFIGURATION")
    print("-" * 40)
    lo, hi = _interactive_window(config)
    if not yes_no_prompt(f"Use default energy range ({lo:g} to {hi:+g} eV)?", "yes"):
        config['e_lower'] = get_float_input("  Lower energy limit (eV)", lo)
        config['e_upper'] = get_float_input("  Upper energy limit (eV)", hi)
    config['formats'] = configure_output_formats(interactive=True)
    return config


def plot_band_dos(files: List[str], config: Dict[str, Any], output_dir: str = None) -> List[str]:
    """One band + DOS figure per run ({material}.BAND_DOS.fmt): each file (a BAND or a DOSS
    file) with its partner of the same run. plotly draws mace gui's figure; with matplotlib
    (--backend matplotlib, or no plotly/kaleido) the gallery's band + DOS pane. A phonon
    dispersion and its phonon DOS ({material}.PHONON_BAND_DOS.fmt, --phonon-band-dos) are
    plotly's only, as the phonon band and DOS plots."""
    from .. import bandos_cli
    if _backend(config) == 'plotly':
        return bandos_cli.plot('bandos', files, config, output_dir)
    if config.get('phonon'):
        why = ("phonon bands and DOS (frequencies) are drawn by the plotly backend: "
               "pip install plotly kaleido, or --backend plotly")
        outcome.refused(why, [Path(f).name for f in files])
        return []
    from .. import gallery
    made, seen = [], set()
    # the matplotlib band + DOS figure is the gallery's pane: it always draws the
    # DOS total, the spin layout of the run and eV. A value it cannot draw is
    # refused (exit 1, no figure), never silently dropped.
    cannot = []
    if config.get('dos_total') is False:
        cannot.append('--no-dos-total (or [plots] dos_total = false)')
    if config.get('spin_dos') not in (None, 'auto'):
        cannot.append(f"--dos-spin {config['spin_dos']} (or [plots] dos_spin)")
    if config.get('units') not in (None, 'eV'):
        cannot.append(f"--units {config['units']} (or [units] energy)")
    if config.get('log_dos'):
        cannot.append('--log-dos')
    if cannot:
        why = ("the matplotlib band + DOS figure cannot draw " + ", ".join(cannot)
               + "; use --backend plotly (needs plotly and kaleido), or leave them out"
               + " (--dos-total, --dos-spin auto and --units eV override a mace-folder.toml)")
        outcome.refused(why, [Path(f).name for f in files])
        return made
    fmts = [f for f in bandos_cli.formats_of(config, 'matplotlib')]
    renamed = bandos_cli.figure_names('bandos', files, config, output_dir, fmts[0]) if fmts else {}
    for f in files:
        band_file, dos_file = bandos_cli.pair_of(Path(f).resolve(), config.get('partner'))
        print(f"\n  Plotting: {Path(f).name}")
        dos_shift = 0.0
        if band_file is not None and dos_file is not None:          # every pair, found or --partner (as mace gui)
            check = bandos_cli.check_pair(band_file, dos_file)
            if check is None:
                other = "--partner" if config.get('partner') else (dos_file if band_file == Path(f).resolve() else band_file).name
                outcome.failed(Path(f).name, f"not the same system as {other}")
                continue
            dos_shift = check["dos_shift"]
        if band_file is None or dos_file is None:
            outcome.failed(Path(f).name, f"no {'DOS' if band_file else 'band structure'} of the same run beside it "
                                         f"(a band + DOS figure needs both)")
            continue
        if band_file in seen:
            continue
        seen.add(band_file)
        try:
            # --dos-smooth / [plots] dos_smooth: the gallery's DOS half smoothed as the DOS figure
            import inspect
            smooth = {'dos_smooth': config.get('dos_smooth') or 0.0} \
                if 'dos_smooth' in inspect.signature(gallery.pane).parameters else {}
            smooth = {**smooth, 'partner': dos_file, 'dos_shift': dos_shift}     # the pair checked above
            pane = gallery.pane(band_file, 'bandos', (config['e_lower'], config['e_upper']), config.get('fermi_shift', 0.0),
                                config.get('energy_reference') or 'auto', config.get('dos_colors') or 'auto', **smooth)
            if pane.get('error'):
                # an unreadable file or a missing POTC: the pane would draw the message as the figure
                raise ValueError(pane['error'])
            out_dir = _out_dir(band_file, output_dir)
            name = renamed.get(str(Path(f).resolve())) or bandos_cli.material_of(band_file)
            new = []
            for fmt in fmts:
                target = out_dir / f"{name}.BAND_DOS.{fmt}"
                gallery.render_figure([pane], target, cols=1, dpi=config.get('dpi') or 300, style=config.get('style') or 'default',
                                      size=(config.get('width'), config.get('height')), legend=True,
                                      spin_look={'spin_colors': config.get('spin_colors'),
                                                 'spin_up_color': config.get('spin_up_color'),
                                                 'spin_down_color': config.get('spin_down_color'),
                                                 'spin_down_style': config.get('spin_style'),
                                                 'band_color': config.get('band_color'),
                                                 'band_style': config.get('band_style')})
                new.append(str(target))
                print(f"    Generated: {target.name}")
            bandos_cli.keep_record(new, Path(f).resolve(), output_dir)
            made += new
        except Exception as e:
            outcome.failed(Path(f).name, str(e))
    return made


def _band_dos_config_from_args(args) -> Dict[str, Any]:
    return {**_band_config_from_args(args), 'dos_colors': getattr(args, 'dos_colors', None),
            'log_dos': bool(getattr(args, 'log_dos', False)),
            # --phonon-band-dos: a phonon dispersion with its phonon DOS ({material}.PHONON_BAND_DOS.fmt)
            'phonon': bool(getattr(args, 'phonon_band_dos', False)),
            # --partner: the other half from another folder (absolute: the plotter may run elsewhere)
            'partner': str(Path(args.partner).resolve()) if getattr(args, 'partner', None) else None}


# =============================================================================
# Structure Visualization
# =============================================================================

def configure_structure_plot(interactive: bool = True) -> Dict[str, Any]:
    """Configure structure visualization parameters."""
    config = {
        'supercell': (2, 2, 2),
        'canvas_size': 800,
        'bond_cutoff': 1.9,
        'color_by_coord': True,
        'parallel_jobs': max(1, (os.cpu_count() or 2) - 1),
    }

    if not interactive:
        return config

    print("\n" + "-" * 40)
    print("  STRUCTURE VISUALIZATION CONFIGURATION")
    print("-" * 40)

    if yes_no_prompt("Use default supercell (2x2x2)?", "yes"):
        pass
    else:
        nx = int(get_float_input("  Supercell X dimension", 2))
        ny = int(get_float_input("  Supercell Y dimension", 2))
        nz = int(get_float_input("  Supercell Z dimension", 2))
        config['supercell'] = (nx, ny, nz)

    if yes_no_prompt("Configure advanced options?", "no"):
        config['canvas_size'] = int(get_float_input("  Canvas size (pixels)", 800))
        config['bond_cutoff'] = get_float_input("  Bond cutoff (Å)", 1.9)
        config['color_by_coord'] = yes_no_prompt("  Color atoms by coordination number?", "yes")

    return config


def plot_structures(files: List[str], config: Dict[str, Any], output_dir: str = ".") -> List[str]:
    """Generate structure visualizations for the given CIF files."""
    plotting_dir = _PLOTTING_DIR
    if str(plotting_dir) not in sys.path:
        sys.path.insert(0, str(plotting_dir))

    try:
        import plottingCIFs as struct_plotter
    except ImportError:
        print("  Error: Could not import structure plotting module.")
        print(f"  Expected location: {plotting_dir / 'plottingCIFs.py'}")
        outcome.failed("structure plotter", "could not import plottingCIFs")
        return []

    output_files = []
    output_path = Path(output_dir)

    svg_dir = output_path / "structure_svgs"
    svg_dir.mkdir(parents=True, exist_ok=True)  # -o may name a nested, not-yet-created dir

    print(f"\n  Processing {len(files)} CIF file(s)...")
    print(f"  Output directory: {svg_dir}")

    try:
        for cif_file in files:
            cif_path = Path(cif_file)
            print(f"\n  Processing: {cif_path.name}")

            try:
                result = struct_plotter.process_cif(
                    str(cif_path),
                    str(svg_dir),
                    config['supercell'],
                    config['canvas_size'],
                    config['color_by_coord'],
                    config['bond_cutoff'],
                    formats=config.get('formats') or ('svg', 'png'),
                    title=config.get('title'),
                    dpi=config.get('dpi') or 300,
                )

                if result:
                    for view_file in result:
                        output_files.append(view_file)
                        print(f"    Generated: {Path(view_file).name}")

                else:
                    outcome.failed(cif_path.name, "no figure written")

            except Exception as e:
                outcome.failed(cif_path.name, str(e))

    except Exception as e:
        outcome.failed("structures", str(e))

    return output_files


def _structure_config_from_args(args) -> Dict[str, Any]:
    fmt = getattr(args, 'format', None)
    return {
        'supercell': tuple(args.supercell),
        'canvas_size': 800,
        'bond_cutoff': args.bond_cutoff,
        'color_by_coord': args.color_by_coord,
        'parallel_jobs': max(1, (os.cpu_count() or 2) - 1),
        # --format: that format only; by default each view as SVG and PNG (U-145)
        'formats': [fmt] if fmt in ('svg', 'png', 'pdf') else ['svg', 'png'],
        'title': getattr(args, 'title', None),
        'dpi': getattr(args, 'dpi', None),
    }


# =============================================================================
# Registration
# =============================================================================

def register_legacy_plotters() -> None:
    """Register band / DOS / structure into the registry (idempotent)."""
    from .. import f25
    from ..bandos_cli import has_partner
    register(PlotterEntry(
        kind=PlotKind.BAND,
        flag='band',
        label='band structure',
        handler=plot_bands,
        configure=configure_band_plot,
        config_from_args=_band_config_from_args,
        patterns=['*.band.band.dat', '*.BAND.DAT', '*_band.dat'],
        f25='band',
        accepts_energy_range=True,
        progress_tmpl="\n  Plotting {n} band structure(s)...",
        not_found_msg="  No band structure files found.",
        menu_tmpl="Plot band structures ({n} files)",
        discovery_label="Band Structure",
    ))
    register(PlotterEntry(
        kind=PlotKind.DOS,
        flag='dos',
        label='DOS',
        handler=plot_dos,
        configure=configure_dos_plot,
        config_from_args=_dos_config_from_args,
        patterns=['*_doss.DOSS.DAT', '*.DOSS.DAT', '*_doss.dat'],
        f25='dos',
        accepts_energy_range=True,
        progress_tmpl="\n  Plotting {n} DOS file(s)...",
        not_found_msg="  No DOS files found.",
        menu_tmpl="Plot DOS ({n} files)",
        discovery_label="DOS",
    ))
    register(PlotterEntry(
        kind=PlotKind.BANDDOS,
        flag='band_dos',
        label='band structure + DOS',
        handler=plot_band_dos,
        configure=configure_band_dos_plot,
        config_from_args=_band_dos_config_from_args,
        # a band file with the DOS of the same run beside it (the pair is one figure)
        patterns=['*.band.band.dat', '*.BAND.DAT', '*_band.dat'],
        sniff=has_partner,
        f25='bandos',
        accepts_energy_range=True,
        progress_tmpl="\n  Plotting {n} band structure + DOS figure(s)...",
        not_found_msg="  No band structure with its DOS beside it found.",
        menu_tmpl="Plot band structure + DOS, one figure ({n} runs)",
        discovery_label="Band Structure + DOS",
    ))
    register(PlotterEntry(
        kind=PlotKind.STRUCTURE,
        flag='structure',
        label='structure',
        handler=plot_structures,
        configure=configure_structure_plot,
        config_from_args=_structure_config_from_args,
        patterns=['*.cif'],
        accepts_energy_range=False,
        progress_tmpl="\n  Visualizing {n} structure(s)...",
        not_found_msg="  No CIF files found.",
        menu_tmpl="Visualize structures ({n} files)",
        discovery_label="CIF Structure",
    ))


register_legacy_plotters()
