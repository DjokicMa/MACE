"""COOP/COHP (bonding populations) for mace plotting.

A COOP/COHP run's fort.25 (``<job>.f25``) holds per quantity one curve per interaction and the total
DOS, per spin (``mace.plotting.f25.read_coop``, the one reader). Each quantity is drawn as the DOS
figure lays its axes out (energy up, the quantity across, E − E_F as the energy title), but signed:
a zero line, bonding to the right, antibonding to the left, both spins with their own sign (spin down
in the spin pair's second color and dashed), one color per interaction named in the legend, COHP
drawn reversed (−COHP) so bonding is positive on both (``f25.coop_curves``, which the GUI draws too).
The total DOS is not drawn.

Output: ``<stem>.COOP.<fmt>`` and ``<stem>.COHP.<fmt>`` (default png and svg) beside the file, or in ``-o``,
drawn with plotly (the GUI's figure, ``render_plotly``) or matplotlib as the band and DOS figures choose
(``bandos_cli.choose_backend``).

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from .. import outcome
from ..registry import PlotKind, PlotterEntry, register

QUANTITIES = ("COOP", "COHP")
E_RANGE = (-6.0, 6.0)               # eV around E_F: the band and DOS figures' default window (--e-lower, --e-upper)


def is_coop_file(path: str) -> bool:
    from .. import f25
    return f25.is_f25_name(Path(path).name) and f25.plot_kind(path) == "coop"


def configure_coop(interactive: bool = True) -> Dict[str, Any]:
    return {"e_lower": E_RANGE[0], "e_upper": E_RANGE[1], "quantity": "auto", "formats": ["png", "svg"],
            "style": "default"}


def _config_from_args(args) -> Dict[str, Any]:
    config = configure_coop(False)
    for key in ("e_lower", "e_upper"):
        if getattr(args, key, None) is not None:
            config[key] = getattr(args, key)
    fmt = getattr(args, "format", None)
    if fmt in ("png", "svg", "pdf", "html"):          # html: the plotly backend's (bandos_cli.formats_of)
        config["formats"] = [fmt]
    if getattr(args, "style", None):
        config["style"] = args.style
    config["quantity"] = getattr(args, "coop_quantity", None) or "auto"
    config["backend"] = getattr(args, "backend", None)
    return config


def render(data: Dict[str, Any], kind: str, out_prefix: str, config: Dict[str, Any]) -> List[str]:
    """Draw ``kind`` (COOP or COHP) of ``read_coop``'s ``data``; the files written."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mace.utils import plot_labels as L
    from .. import f25, presets
    from ..bandos_cli import spin_pair
    from ..plotly_bands import coop_one_set
    sid = presets.resolve_id(config.get("style") or "default", "band")
    lo, hi = float(config.get("e_lower", E_RANGE[0])), float(config.get("e_upper", E_RANGE[1]))
    curves = f25.coop_curves(data, kind)
    # alpha = beta (a non-magnetic run): one set of curves, said once in the legend (the plotly figure's rule)
    one = coop_one_set({"coop": kind, "spin_polarized": any(c["down"] is not None for c in curves), "projections": curves})
    identical = bool(one.get("spin_identical"))
    curves = one["projections"]
    energy = data["energy_ev"]
    shown = [i for i, e in enumerate(energy) if lo <= e <= hi]
    pair = spin_pair(config)
    palette = presets.projection_palette(sid, [pair["up"], pair["down"]]) or [pair["up"]]
    with matplotlib.rc_context(presets.mpl_rc(sid, "band")):
        fig, ax = plt.subplots(figsize=(config.get("width") or 4.6, config.get("height") or 6.0))
        lw = 1.5 * presets.get(sid, "band")["line"]
        spin = any(c["down"] is not None for c in curves)
        for k, c in enumerate(curves):
            color = palette[k % len(palette)]
            ax.plot([c["up"][i] for i in shown], [energy[i] for i in shown], color=color, lw=lw,
                    label=L.mathtext(c["label"] + (" (α)" if spin else "")))
            if c["down"] is not None:
                ax.plot([c["down"][i] for i in shown], [energy[i] for i in shown], color=color, lw=lw,
                        ls="--", label=L.mathtext(c["label"] + " (β)"))
        if identical:
            ax.plot([], [], color="0.25", lw=lw, label="α = β (non-magnetic)")
        ax.axvline(0.0, color="0.25", lw=0.9, zorder=1)
        ax.axhline(0.0, color="0.35", lw=1.0, ls=":", zorder=1,
                   label=L.mathtext(data.get("fermi_label") or "E<sub>F</sub>"))
        ax.set_ylim(lo, hi)
        m = max([abs(v) for c in curves for s in ("up", "down") if c[s] for v in (c[s][i] for i in shown)] or [1.0])
        ax.set_xlim(-1.08 * m, 1.08 * m)
        ax.set_xlabel(L.mathtext(f25.COOP_AXIS[kind]))
        ax.set_ylabel(L.mathtext(L.with_unit(L.energy_title("fermi"), "eV")))
        ax.set_title(L.mathtext(f25.COOP_NOTE[kind]), fontsize="small")
        if presets.get(sid, "band")["grid"] != "none":
            ax.grid(True, alpha=0.3)
        from ..legend_layout import legend_outside
        fig.tight_layout()
        legend_outside(fig, ax, title="Interactions")
        paths = []
        for fmt in config.get("formats") or ["png", "svg"]:
            p = f"{out_prefix}.{fmt}"
            fig.savefig(p, dpi=config.get("dpi") or 300, bbox_inches="tight")
            paths.append(p)
        plt.close(fig)
    return paths


def _stem(path) -> str:
    """The name a file's figures take: diamond_coop.f25 -> diamond_coop (diamond_coop.COOP.png)."""
    path = Path(path)
    return path.name[: -len(".f25")] if path.name.lower().endswith(".f25") else path.stem


def plot_coop(files: List[str], config: Dict[str, Any], output_dir: str = None) -> List[str]:
    """Each file's COOP and/or COHP figure; two files of one name drawn into the folder -o names are named
    apart (bandos_cli.figure_names, S-64)."""
    from mace.gui import results
    from .. import f25
    from .. import bandos_cli as BC
    drawn_by = BC.choose_backend(config.get("backend"))    # plotly or matplotlib, as the band and DOS figures choose
    want = str(config.get("quantity") or "auto").upper()
    fmt = (BC.formats_of(config, "plotly") if drawn_by == "plotly" else config.get("formats") or ["png", "svg"])[0]
    named = BC.named_folder(config, output_dir)
    renamed = BC.figure_names("coop", files, config, named, fmt, key=_stem, tail=".COHP" if want == "COHP" else ".COOP",
                              where=output_dir)
    made: List[str] = []
    for name in files:
        path = Path(name)
        try:
            data = f25.read_coop(path, db=results.ARRAY_DB)
        except f25.F25Error as exc:
            outcome.failed(path.name, str(exc))
            continue
        kinds = [k for k in QUANTITIES if k in data["quantities"] and want in ("AUTO", "BOTH", k)]
        stem = renamed.get(str(path.resolve())) or _stem(path)
        out_dir = Path(output_dir) if output_dir else path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n  Plotting: {path.name} ({', '.join(data['labels'])})")
        new: List[str] = []
        for kind in kinds:
            if drawn_by == "plotly":
                new += render_plotly(path, data, kind, out_dir, f"{stem}.{kind}", config)
                continue
            for p in render(data, kind, str(out_dir / f"{stem}.{kind}"), config):
                new.append(p)
                print(f"    Generated: {Path(p).name}")
        BC.keep_record(new, path.resolve(), named)
        made += new
    return made


def render_plotly(path: Path, data: Dict[str, Any], kind: str, out_dir: Path, stem: str,
                  config: Dict[str, Any]) -> List[str]:
    """The GUI's COOP/COHP figure (the DOS figure of ``results.coop_data``, bandfig.js) drawn by plotly_bands, as
    mace plotting draws a DOS file with plotly; the files written."""
    from mace.gui import results
    from .. import bandos_cli as BC, plotly_bands as PB
    pay = results.coop_data(path, kind, data)
    fig = PB.figure(None, pay, BC.look_of_config(config), BC._opts(config), size=BC._size("dos", config))
    return BC._write(fig, out_dir, stem, BC.formats_of(config, "plotly"), config.get("dpi"))


register(PlotterEntry(
    kind=PlotKind.COOP,
    flag="coop",
    label="COOP/COHP (bonding populations)",
    handler=plot_coop,
    configure=configure_coop,
    config_from_args=_config_from_args,
    patterns=None,
    sniff=is_coop_file,
    accepts_energy_range=False,
    progress_tmpl="\n  Plotting {n} COOP/COHP file(s)...",
    not_found_msg="  No COOP/COHP fort.25 (.f25) files found.",
    menu_tmpl="Plot COOP/COHP bonding populations ({n} files)",
    discovery_label="Bonding populations (COOP/COHP)",
))
