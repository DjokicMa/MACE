"""Pure IR/Raman spectra read/render/average functions (Phase 4).

Lifted from ``plotIRRAM.py`` — the verified superset of the five standalone
spectra scripts (``irspec_plot``/``ramspec_plot``/``irspec_average``/
``ramspec_average`` are subsets). Their ``read_*`` bodies are byte-identical, so
they collapse to a single :func:`read_spectrum`. The matplotlib plot bodies are
preserved verbatim in spirit; only the I/O plumbing changed, applying the §2.4
robustness fixes:

* column gate relaxed from ``!= N`` to "has at least the columns this view
  needs" — extra columns are tolerated, too-few are skipped (not crashed);
* no ``os.getcwd()`` — callers pass ``out_prefix`` / file paths;
* no ``input()`` — rendering is fully headless (matplotlib ``Agg``);
* output format parametrized (png / svg / pdf via ``savefig``).

These are pure functions: no registry, no prompts. The handler module
(``handlers/spectra.py``) wires them to discovery, config and the registry.

IRSPEC.DAT columns:  wavenumber, frequency, absorbance.
RAMSPEC.DAT columns: wavenumber, total, parallel, perpendicular, then the six
single-crystal directions xx,xy,xz,yy,yz,zz.

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group
"""
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from mace.utils import plot_labels as L

SINGLE_CRYSTAL_LABELS = ['xx', 'xy', 'xz', 'yy', 'yz', 'zz']
SINGLE_CRYSTAL_COLORS = ['steelblue', 'darkorange', 'seagreen',
                         'mediumpurple', 'crimson', 'black']   # zz: black, not goldenrod (beside xy's darkorange)

# Minimum column count each Raman view needs.
RAMAN_MIN_COLS = {'total': 2, 'par_perp': 4, 'all': 10}


# --------------------------------------------------------------------------- #
# Reading / grouping (shared, identical across all 5 source scripts)
# --------------------------------------------------------------------------- #

#: a curve of an IRSPEC.DAT or RAMSPEC.DAT whose every intensity is zero (diamond's IR absorbance: no IR-active mode):
#: the sentence its plot carries, in the GUI and under the CLI's figure, as the FREQ viewer's Modes tab says it
ZERO_NOTE = "Every {what} intensity in this spectrum is zero"


def zero_columns(data: np.ndarray) -> List[int]:
    """The columns of a spectrum (from the second on) whose every value is zero."""
    if data.size == 0 or data.ndim != 2 or len(data) == 0:
        return []
    return [j for j in range(1, data.shape[1]) if not np.any(np.nan_to_num(data[:, j]))]


def zero_note(data: np.ndarray, kind: str, columns: List[int]) -> Optional[str]:
    """ZERO_NOTE when every one of ``columns`` (the curves drawn) is zero, else None."""
    zero = set(zero_columns(data))
    if not columns or not all(j in zero for j in columns):
        return None
    return ZERO_NOTE.format(what="IR" if kind == "ir" else "Raman")


def read_spectrum(file_path: str) -> np.ndarray:
    """Read an IRSPEC/RAMSPEC .DAT file into a 2D float array.

    Skips blank and ``#`` comment lines and any row that does not parse as
    floats. Returns an empty array for an empty/unparseable file — and for a
    missing/unreadable one (with a printed error): spectra was the only
    handler kind that let OSError escape as a raw traceback.
    """
    data = []
    try:
        with open(file_path, 'r', errors='replace') as fh:
            for line in fh:
                clean = line.strip()
                if clean == '' or clean.startswith('#'):
                    continue
                try:
                    data.append([float(x) for x in clean.split()])
                except ValueError:
                    continue
    except OSError as e:
        print(f"    Error reading {os.path.basename(str(file_path))}: {e}")
        return np.array([])
    return np.array(data)


def get_material_name(file_name: str) -> Optional[str]:
    """Material name = everything before ``-confN_`` (None if not conf-style)."""
    m = re.match(r'^(.+?)-conf\d+_', os.path.basename(file_name))
    return m.group(1) if m else None


def group_files_by_material(files: List[str]) -> Dict[str, List[str]]:
    """Group conf-style files by material; non-conf files are dropped."""
    groups: Dict[str, List[str]] = {}
    for f in files:
        mat = get_material_name(f)
        if mat is None:
            continue
        groups.setdefault(mat, []).append(f)
    return groups


def average_spectrum(file_paths: List[str], min_cols: int
                     ) -> Optional[Tuple[np.ndarray, int]]:
    """Average several spectra (same material) into one data array.

    Files are read in sorted order; the first valid file fixes the reference
    shape, and any later file whose shape differs (ragged grid / wrong column
    count, or fewer than ``min_cols`` columns) is skipped rather than crashing
    the average. Returns ``(avg_data, n_used)`` with the same column layout as
    the inputs, or ``None`` if nothing valid was found.
    """
    stack: List[np.ndarray] = []
    ref_shape: Optional[tuple] = None
    for fp in sorted(file_paths):
        d = read_spectrum(fp)
        if d.size == 0 or d.ndim != 2 or d.shape[1] < min_cols:
            continue
        if ref_shape is None:
            ref_shape = d.shape
        if d.shape != ref_shape:
            continue
        stack.append(d)
    if not stack:
        return None
    return np.mean(np.stack(stack), axis=0), len(stack)


# --------------------------------------------------------------------------- #
# Rendering (matplotlib, headless Agg)
# --------------------------------------------------------------------------- #

def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


# the plot style (mace plotting --style, presets.py) the render functions draw in: Default keeps
# the spectra's own colors; another style takes its palette, fonts, grid and (Print grayscale)
# line styles and markers
_STYLE = {"id": "default"}


def use_style(style: Optional[str]) -> None:
    from .. import presets
    _STYLE["id"] = presets.resolve_id(style or "default", "spectra")


def _styled(fn):
    import functools

    @functools.wraps(fn)
    def run(*a, **kw):
        if _STYLE["id"] == "default":
            return fn(*a, **kw)
        import matplotlib
        from .. import presets
        with matplotlib.rc_context(presets.mpl_rc(_STYLE["id"], "spectra")):
            return fn(*a, **kw)
    return run


def _line(ax, x, y, k, color, label):
    """Series k: its own color in Default, else the style's color, line style and marker."""
    from .. import presets
    if _STYLE["id"] == "default":
        return ax.plot(x, y, color=color, linewidth=1.5, label=label)
    st = presets.series_style(_STYLE["id"], "spectra", k)
    lw = 1.5 * presets.get(_STYLE["id"], "spectra")["line"]
    mark = presets.MPL_MARKER.get(st["marker"]) if st["marker"] else None
    return ax.plot(x, y, color=st["color"], linewidth=lw, linestyle=presets.mpl_dash(st["dash"]), label=label,
                   marker=mark, markevery=max(1, len(x) // 12) if mark else None, markersize=4)


def _save(plt, fig, out_prefix: str, suffix: str, formats, note: Optional[str] = None) -> List[str]:
    """Each format saved; ``note`` (a nonstationary FREQ's, mace.workflow.status.plot_note) under the axes, in the
    file. Without one the figure is saved as it always was."""
    extra = {}
    if note:
        import textwrap
        fig.text(0.01, -0.01, "\n".join(textwrap.wrap("Note: " + note, 110)), ha="left", va="top", fontsize=8)
        extra = {"bbox_inches": "tight"}
    paths = []
    for fmt in formats:
        path = f"{out_prefix}{suffix}.{fmt}"
        fig.savefig(path, dpi=300, **extra)
        paths.append(path)
    plt.close(fig)
    return paths


def _decorate(ax, title, ylabel='Intensity', invert=False):
    """Axis labels, title (none for a None ``title``) and grid. ``invert``: high wavenumbers on the left, as IR is
    customarily drawn; Raman spectra read left to right, low to high (as the GUI draws both)."""
    ax.set_xlabel(L.mathtext(L.with_unit('Wavenumber', 'cm-1')))     # plot_labels, as the GUI's spectra
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if invert:
        ax.invert_xaxis()
    from .. import presets
    # grid(False, alpha=...) warns and turns the grid on (matplotlib): no line properties without a grid
    if presets.get(_STYLE["id"], "spectra")["grid"] != "none":
        ax.grid(True, alpha=0.3)
    else:
        ax.grid(False)


def _legends_outside(fig, axes):
    """Lay the figure out, then put each axes' legend right of it, outside the data
    (one shared rule: mace/plotting/legend_layout.py)."""
    from ..legend_layout import legend_outside
    fig.tight_layout()
    for ax in axes:
        legend_outside(fig, ax)


@_styled
def render_ir(data: np.ndarray, out_prefix: str, formats=('png',),
              ir_column: int = 2, title_suffix: str = '', note: Optional[str] = None) -> List[str]:
    """Plot IR absorbance vs wavenumber. ``ir_column`` selects the intensity
    column (default 2 = absorbance). Returns the saved file paths."""
    if data.size == 0 or data.ndim != 2 or data.shape[1] <= ir_column:
        return []
    plt = _plt()
    wavenumber = data[:, 0]
    absorbance = data[:, ir_column]
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    _line(ax, wavenumber, absorbance, 0, 'steelblue', 'Absorbance')
    _decorate(ax, 'IR Absorbance Spectrum' + title_suffix, ylabel='Absorbance', invert=True)
    x_min = np.floor(wavenumber.min() / 1000) * 1000
    x_max = np.ceil(wavenumber.max() / 1000) * 1000
    ax.set_xticks(np.arange(x_min, x_max + 1000, 1000))
    _legends_outside(fig, [ax])
    return _save(plt, fig, out_prefix, '_absorbance', formats, note)


RAMAN_Y = 'Intensity (arb. units)'


def peak_range(wn: np.ndarray, cols: np.ndarray, margin: float = 0.10, floor: float = 0.01) -> Tuple[float, float]:
    """The wavenumbers where any of ``cols`` is above ``floor`` of its largest value, widened by ``margin`` of
    their span on each side (at least 50 cm⁻¹ of span) and kept inside the data (U-144)."""
    cols = np.atleast_2d(np.asarray(cols, float))
    top = np.nanmax(np.abs(cols)) if cols.size else 0.0
    if not np.isfinite(top) or top <= 0:
        return float(np.nanmin(wn)), float(np.nanmax(wn))
    on = np.any(np.abs(cols) > floor * top, axis=0)
    lo, hi = float(wn[on].min()), float(wn[on].max())
    pad = margin * max(hi - lo, 50.0)
    return max(float(np.nanmin(wn)), lo - pad), min(float(np.nanmax(wn)), hi + pad)


@_styled
def render_raman(data: np.ndarray, out_prefix: str, mode: str = 'all',
                 formats=('png',), title_suffix: str = '', note: Optional[str] = None,
                 title: Optional[str] = None) -> List[str]:
    """Plot a Raman spectrum.

    ``mode`` is one of:
      * ``total``    — total polycrystalline intensity (needs >=2 cols)
      * ``par_perp`` — total + parallel + perpendicular (needs >=4 cols)
      * ``all``      — par/perp panel + the six single-crystal directions
                       (needs >=10 cols)
    Returns ``[]`` (not a crash) if the data lacks the columns the mode needs.
    """
    need = RAMAN_MIN_COLS.get(mode, 10)
    if data.size == 0 or data.ndim != 2 or data.shape[1] < need:
        return []
    plt = _plt()
    wn = data[:, 0]
    # no title by default (U-144; the legends name the curves); --title TEXT over the figure
    # (title_suffix, an average's "material (avg n)", is said in the note under the plot)
    if title_suffix:
        note = "; ".join(x for x in (note, title_suffix.strip(" -")) if x)
    cols = {'total': [1], 'par_perp': [1, 2, 3]}.get(mode, list(range(1, 10)))
    xr = peak_range(wn, data[:, cols].T)

    def _done(fig, axes, suffix):
        for ax in axes:
            ax.set_xlim(*xr)
        if title:
            fig.suptitle(title)
        _legends_outside(fig, axes)
        return _save(plt, fig, out_prefix, suffix, formats, note)

    if mode == 'total':
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        _line(ax, wn, data[:, 1], 0, 'steelblue', 'Total')
        _decorate(ax, None, ylabel=RAMAN_Y)
        return _done(fig, [ax], '_total')

    if mode == 'par_perp':
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        _line(ax, wn, data[:, 1], 0, 'steelblue', 'Total')
        _line(ax, wn, data[:, 2], 1, 'darkorange', 'Parallel')
        _line(ax, wn, data[:, 3], 2, 'seagreen', 'Perpendicular')
        _decorate(ax, None, ylabel=RAMAN_Y)
        return _done(fig, [ax], '_par_perp')

    # mode == 'all'
    fig, axes = plt.subplots(2, 1, figsize=(8, 10))
    _line(axes[0], wn, data[:, 1], 0, 'steelblue', 'Total')
    _line(axes[0], wn, data[:, 2], 1, 'darkorange', 'Parallel')
    _line(axes[0], wn, data[:, 3], 2, 'seagreen', 'Perpendicular')
    _decorate(axes[0], None, ylabel=RAMAN_Y)
    for i in range(6):
        _line(axes[1], wn, data[:, 4 + i], i, SINGLE_CRYSTAL_COLORS[i], SINGLE_CRYSTAL_LABELS[i])
    _decorate(axes[1], None, ylabel=RAMAN_Y)
    return _done(fig, list(axes), '_all')
