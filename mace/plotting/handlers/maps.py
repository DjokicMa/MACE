"""2D maps (a fort.25's MAPN blocks: ECHG charge and spin density, POTM potential) for mace plotting.

The data is the GUI's (``mace.gui.maps.map_payload``: the one reader, its names and units, and the
arrays materials.db stored for a run whose file is gone), drawn by the GUI's map rules
(``js/docs/plot.js`` mapFigure): contours in the plane of A, B, C (Å along AB, Å toward C), a
logarithmic scale for a map of positive values, the color range from the 1st to the 99th percentile
(symmetric about zero for a signed map, ``crystal_cubeviz_plotly.robust_range``, the GUI's
``maprange.js`` rule), the Maps & volumes colormaps of the plot style (signed: blue positive, red
negative; the potential in the chemistry colors), 20 contour levels, filled with lines, the corners
labeled.

Output: matplotlib ``<stem>.MAP.<fmt>`` in ``-o`` (default: here; ``<stem>.MAP<k>.<fmt>``, k from 1,
for a file of several maps); default png.

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

from .. import outcome
from ..registry import PlotKind, PlotterEntry, register

CONTOURS = 20                       # the GUI's default contour count (plot.js: map.contours)


def is_map_file(path: str) -> bool:
    from .. import f25
    p = Path(path)
    return f25.is_f25_name(p.name) and p.is_file() and set(f25.file_kinds(p)) == {"MAPN"}


def configure_maps(interactive: bool = True) -> Dict[str, Any]:
    return {"log": True, "contours": CONTOURS, "formats": ["png"], "style": "default"}


def _config_from_args(args) -> Dict[str, Any]:
    config = configure_maps(False)
    fmt = getattr(args, "format", None)
    if fmt in ("png", "svg", "pdf"):
        config["formats"] = [fmt]
    if getattr(args, "style", None):
        config["style"] = args.style
    if getattr(args, "map_linear", False):
        config["log"] = False
    config["potential_colors"] = getattr(args, "potential_colors", None) or "chemistry"
    config["title"] = getattr(args, "title", None)
    if getattr(args, "map_contours", None):
        config["contours"] = max(2, min(60, int(args.map_contours)))
    config["backend"] = getattr(args, "backend", None)
    return config


def _scale(sid: str, signed: bool, potential: bool) -> Dict[str, Any]:
    """The map's matplotlib colormap and contour style from the plot style's Maps & volumes family (the GUI's
    plotpresets.mapScale): signed maps diverging (+ blue, − red: RdBu as is), the others sequential."""
    from .. import presets
    m = presets.get(sid, "maps")["maps"]
    if signed:
        name = m["diverging"]
        cmap = {"vesta": "PiYG", "gray": "gray"}.get(name, name)
        return {"cmap": cmap, "contours": m["contours"]}
    name = m["sequential"]
    cmap = {"vesta": "YlGnBu", "Viridis": "viridis", "Cividis": "cividis"}.get(name, name)  # british-ok: Greys stays
    return {"cmap": cmap, "contours": m["contours"]}


def render(m: Dict[str, Any], out_prefix: str, config: Dict[str, Any]) -> List[str]:
    """Draw one map of ``map_payload``'s list; the files written."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from mace.utils import plot_labels as L
    from mace.plotting.engines.crystal_cubeviz_plotly import robust_range
    from .. import presets
    sid = presets.resolve_id(config.get("style") or "default", "maps")
    log = bool(config.get("log", True)) and m["min"] > 0
    z = np.asarray(m["values"], dtype=float)                  # (ncol, nrow): y rows, x columns, as plotly takes it
    if log:
        z = np.log10(z)
    signed = m["min"] < 0 < m["max"]
    lo, hi = robust_range(z, signed=signed and not log)
    nc = max(2, int(config.get("contours") or CONTOURS))
    levels = np.linspace(lo, hi, nc + 1)
    sc = _scale(sid, signed, m.get("potential"))
    x, y = np.asarray(m["x"]), np.asarray(m["y"])
    dist = lambda p, r: math.dist(p, r)  # noqa: E731
    ab, bc = dist(m["A"], m["B"]), dist(m["B"], m["C"])
    sin = math.sqrt(max(0.0, 1 - m["cosxy"] ** 2))
    with matplotlib.rc_context(presets.mpl_rc(sid, "maps")):
        fig, ax = plt.subplots(figsize=(config.get("width") or 6.0, config.get("height") or 5.2))
        zc = np.clip(z, lo, hi)
        # matplotlib's RdBu is plotly's RdBu reversed, the GUI's signed map: + blue, − red; a potential in the
        # physics colors (--potential-colors physics, the GUI's Potential colors setting): + red
        cmap = plt.get_cmap(sc["cmap"])
        if signed and m.get("potential") and config.get("potential_colors") == "physics":
            cmap = cmap.reversed()
        style = sc["contours"]
        filled = None
        if style != "lines":
            filled = ax.contourf(x, y, zc, levels=levels, cmap=cmap, extend="neither")
        if style != "filled":
            ax.contour(x, y, zc, levels=levels, colors="k" if style == "both" else None, linestyles="solid",
                       cmap=None if style == "both" else cmap, linewidths=0.4 if style == "both" else 1.0,
                       alpha=0.55 if style == "both" else 1.0)
        mappable = filled if filled is not None else plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi))
        bar = fig.colorbar(mappable, ax=ax, shrink=0.9)
        title = m["label"]
        if log:     # the values themselves at 1 and 3 of each decade, not their logarithms (U-127, as the GUI)
            ticks = [(math.log10(f * 10.0 ** k), f * 10.0 ** k) for k in range(math.floor(lo) - 1, math.ceil(hi) + 1)
                     for f in (1, 3) if lo <= math.log10(f * 10.0 ** k) <= hi]
            if len(ticks) >= 2:
                bar.set_ticks([t for t, _ in ticks])
                bar.set_ticklabels([f"{v:.10g}" for _, v in ticks])
            else:
                title = f"{L.SYMBOLS['log10']} {title}"
        bar.set_label(L.mathtext(L.with_unit(title, m.get("unit")) if m.get("unit") else title))
        for text, cx, cy in (("A", 0.0, 0.0), ("B", ab, 0.0), ("C", ab + bc * m["cosxy"], bc * sin)):
            ax.annotate(text, (cx, cy), textcoords="offset points", xytext=(4, 4), fontsize=12,
                        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "alpha": 0.85, "lw": 0})
        ax.set_aspect("equal")
        ax.set_xlabel(L.mathtext("along AB (Å)"))
        ax.set_ylabel(L.mathtext("toward C (Å)"))
        if config.get("title"):                 # no title by default (U-144)
            ax.set_title(config["title"])
        fig.tight_layout()
        paths = []
        for fmt in config.get("formats") or ["png"]:
            p = f"{out_prefix}.{fmt}"
            fig.savefig(p, dpi=config.get("dpi") or 300, bbox_inches="tight")
            paths.append(p)
        plt.close(fig)
    return paths


def _stem(path) -> str:
    """The name a file's maps take: diamond_potential.f25 -> diamond_potential (diamond_potential.MAP.png)."""
    path = Path(path)
    return path.name[: -len(".f25")] if path.name.lower().endswith(".f25") else path.stem


def plot_maps(files: List[str], config: Dict[str, Any], output_dir: str = None) -> List[str]:
    """Each file's maps, one figure each; two files of one name drawn into the folder -o names are named apart
    (bandos_cli.figure_names, S-64: every file is read first, a file of several maps names its first .MAP1)."""
    from mace.gui import maps, results
    from .. import bandos_cli as BC
    if str(config.get("backend") or "").lower() == "plotly":
        print("  Note: 2D maps are drawn with matplotlib (--backend plotly has no map figure)")
    read = []
    for name in files:
        path = Path(name)
        try:
            read.append((path, maps.map_payload(path, db=results.ARRAY_DB)))
        except (ValueError, OSError) as exc:
            outcome.failed(path.name, str(exc))
    named = BC.named_folder(config, output_dir)
    tail = ".MAP1" if any(len(data["maps"]) > 1 for _, data in read) else ".MAP"
    renamed = BC.figure_names("map", [str(p) for p, _ in read], config, named, (config.get("formats") or ["png"])[0],
                              key=_stem, tail=tail, where=output_dir)
    made: List[str] = []
    for path, data in read:
        stem = renamed.get(str(path.resolve())) or _stem(path)
        out_dir = Path(output_dir) if output_dir else path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        where = " (from materials.db)" if data.get("source") == "database" else ""
        print(f"\n  Plotting: {path.name}{where} ({', '.join(m['label'] for m in data['maps'])})")
        many = len(data["maps"]) > 1
        new: List[str] = []
        for k, m in enumerate(data["maps"]):
            for p in render(m, str(out_dir / f"{stem}.MAP{k + 1 if many else ''}"), config):
                new.append(p)
                print(f"    Generated: {Path(p).name}")
        BC.keep_record(new, path.resolve(), named)
        made += new
    return made


register(PlotterEntry(
    kind=PlotKind.MAP,
    flag="map",
    label="2D maps (ECHG, POTM)",
    handler=plot_maps,
    configure=configure_maps,
    config_from_args=_config_from_args,
    patterns=None,
    sniff=is_map_file,
    accepts_energy_range=False,
    progress_tmpl="\n  Plotting {n} 2D map file(s)...",
    not_found_msg="  No 2D map fort.25 (.f25) files found.",
    menu_tmpl="Plot 2D maps ({n} files)",
    discovery_label="2D maps (ECHG, POTM)",
))
