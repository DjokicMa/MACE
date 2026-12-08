"""The Thermo view of an MD run (contracts/LAMMPS.md, the PL-I row and LC4): one view model for the GUI's
Properties tab (its Thermo view, ``properties/thermo``) and ``mace plotting --thermo``.

``view_model`` reads what materials.db holds for one run: the ``thermo`` derived property's stored averages
(mace/properties/defs/thermo.py) and the ``md_thermo_series`` blob (the per-row thermo series of the whole simulated
cell, mace/codes/lammps/extract.py). Every number it returns is a stored number; the one lookup is the time of the
first equilibrated row (``md_equilibration_discarded_count``). Pressure is drawn for a 3D cell only; a 0D or 1D
run gets LC4's "not meaningful" note in its place, a 2D run a pointer to its stored in-plane stress.

``render_html`` (plotly) and ``render_image`` (matplotlib) draw the model as the GUI draws it: one plot per curve on
one time axis, the equilibration cut, the note and the averages.

Standard library at import; plotly, matplotlib, the registries and the GUI's run lookup are imported inside the
functions.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

#: the stored series (mace/utils/property_keys.py, ``md_thermo_series``)
BLOB = "md_thermo_series"
#: the derived property whose outputs are the averages (mace/properties/defs/thermo.py)
DERIVED = "thermo"
#: the curves, in the order drawn: (series key, axis label with real sub/superscripts, heading, whole-cell value)
CURVES = (("temperature_k", "T", "Temperature", False),
          ("potential_energy_ev", "E<sub>pot</sub>", "Potential energy", True),
          ("energy_ev", "E<sub>tot</sub>", "Total energy", True),
          ("pressure_gpa", "P", "Pressure", False))
PRESSURE = "pressure_gpa"
#: what a whole-cell curve says beside the per-atom or per-input-cell average (LK16)
SIMULATED = "simulated cell"
TIME_LABEL, TIME_UNIT = "t", "ps"
#: LC4 (contracts/LAMMPS.md: "not meaningful for a {d}D structure" shown where a value would be)
NOT_MEANINGFUL = "not meaningful for a {d}D structure"
STRESS_2D = "ff_stress_2d_gpa_a"
NOTE_2D_STRESS = "the in-plane stress per area is in the Properties view"
NOTE_2D_NONE = "no pressure is stored for a 2D MD run"
NOTE_UNKNOWN = "no pressure series is stored for this run"
CUT_LABEL = "equilibrated from here"
NO_SERIES = "No thermo series is stored for this run."
#: why nothing is drawn, in the GUI's Thermo view and `mace plotting --thermo` alike (REVIEW-P1-A finding 19)
NOT_IN_DB = "{name} is not in a materials.db: the thermo view reads the stored values"
NOT_A_RUN = "{name} is not a file of a run MACE reads (an MD run's output, input or _traj.extxyz)"
#: materials.dimensionality names that say the periodicity (CRYSTAL is also the column's default: not used)
_MATERIAL_DIMS = {"MOLECULE": 0, "POLYMER": 1, "SLAB": 2}


def _units():
    from mace.core.units import series_unit
    return series_unit


def stored_values(db, calc_id: str) -> Tuple[Dict[str, Any], Dict[str, Optional[str]], Dict[str, Any]]:
    """({key: value}, {key: stored unit}, facts) of calculation ``calc_id`` in materials.db ``db``: every
    property and blob row decoded as the Properties tab decodes it (``registry.decode``), and the facts the view
    labels with (the material's dimensionality, the run's ``files`` rows). Empty when the run has no rows."""
    from mace.properties import registry
    from mace.utils import db_build
    conn = db_build.open_ro(db)
    if conn is None:
        raise FileNotFoundError(f"{Path(db).name} is not a MACE materials database")
    values: Dict[str, Any] = {}
    units: Dict[str, Optional[str]] = {}
    facts: Dict[str, Any] = {"material_dimensionality": None, "files": []}
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        for t in ("properties", "property_blobs"):
            if t not in tables:
                continue
            num = "property_value" if t == "properties" else "NULL"
            for name, v, text, unit in conn.execute(
                    f"SELECT property_name, {num}, property_value_text, property_unit FROM {t} WHERE calc_id = ?",
                    (calc_id,)):
                values[name] = registry.decode(v, text, name)
                units[name] = unit
        row = conn.execute("SELECT m.dimensionality FROM calculations c JOIN materials m ON m.material_id = "
                           "c.material_id WHERE c.calc_id = ?", (calc_id,)).fetchone()
        facts["material_dimensionality"] = row[0] if row else None
        if "files" in tables:
            facts["files"] = [{"type": r[0], "name": r[1], "path": r[2]} for r in conn.execute(
                "SELECT file_type, file_name, file_path FROM files WHERE calc_id = ?", (calc_id,))]
    finally:
        conn.close()
    return values, units, facts


def _inside(root: Optional[Path], p: Path) -> bool:
    if root is None:
        return True
    try:
        r = p.resolve()
    except (OSError, RuntimeError):
        return False
    return r == root or root in r.parents


def _sidecar_periodicity(facts: Mapping[str, Any], root: Optional[Path]) -> Optional[int]:
    """The run record's periodicity (its input sidecar ``<stem>.mace.json``, a ``files`` row): None without it."""
    for f in facts.get("files") or ():
        if f.get("type") == "input" and str(f.get("name") or "").endswith(".mace.json"):
            p = Path(str(f.get("path") or ""))
            if not p.is_file() or not _inside(root, p):
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8")).get("periodicity")
            except (OSError, ValueError, AttributeError):
                continue
            if isinstance(d, int) and not isinstance(d, bool) and 0 <= d <= 3:
                return d
    return None


def dimensionality(series: Mapping[str, Any], values: Mapping[str, Any], facts: Mapping[str, Any],
                   root: Optional[Path] = None) -> Optional[int]:
    """The run's periodicity as the stored rows say it: 3 when the series holds pressure (the reader keeps it for
    3D cells only), 2 when the in-plane stress is stored, else the material's MOLECULE/POLYMER/SLAB, else the run
    record's (the sidecar the ``files`` rows name: the run's own record comes before the material's column, which a
    material saved as a SLAB or POLYMER would otherwise give a 0D run), else the material's MOLECULE/POLYMER/SLAB;
    None when none of them says."""
    if PRESSURE in series:
        return 3
    if values.get(STRESS_2D) is not None:
        return 2
    d = _sidecar_periodicity(facts, root)
    if d is not None:
        return d
    return _MATERIAL_DIMS.get(str(facts.get("material_dimensionality") or "").upper())


def _pressure_note(d: Optional[int], values: Mapping[str, Any], series: Mapping[str, Any]) -> Optional[str]:
    if d == 3:
        return None if PRESSURE in series else NOTE_UNKNOWN
    if d in (0, 1):
        return NOT_MEANINGFUL.format(d=d)
    if d == 2:
        return NOTE_2D_STRESS if values.get(STRESS_2D) is not None else NOTE_2D_NONE
    return NOTE_UNKNOWN


def _scalars(values: Mapping[str, Any], units: Mapping[str, Optional[str]]) -> List[Dict[str, Any]]:
    """The ``thermo`` averages the run has, in the definition's order, each with its label, unit and the text the
    Properties tab shows for it (display.format_value at units.display_decimals, as properties_routes._row)."""
    from mace.properties import display, registry
    from mace.properties import units as U
    prop = registry.get(DERIVED)
    out = []
    for o in (prop.outputs if prop is not None else ()):
        if values.get(o.name) is None:
            continue
        d = display.describe(o.name)
        unit = units.get(o.name) or d["unit"]
        v = values[o.name]
        out.append({"key": o.name, "label": d["label"], "label_plain": d["label_plain"], "unit": unit,
                    "unit_text": display.unit_text(unit), "value": v,
                    "display": display.format_value(v, d["precision"], U.display_decimals(o.name, unit)),
                    "description": d["description"]})
    return out


def _series(values: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    s = values.get(BLOB)
    if isinstance(s, str):
        try:
            s = json.loads(s)
        except ValueError:
            return None
    if not isinstance(s, dict) or not isinstance(s.get("time_ps"), list) or not isinstance(s.get("series"), dict):
        return None
    return s


def _cells(values: Mapping[str, Any]) -> Optional[str]:
    """The simulated cell as copies of the input cell ("5 × 5 × 5"), from the stored ``ff_supercell``."""
    sc = values.get("ff_supercell")
    parts = str(sc).split() if sc else []
    return " × ".join(parts) if len(parts) == 3 and parts != ["1", "1", "1"] else None


def view_model(db, calc_id: Optional[str], *, rows: Optional[Mapping[str, Any]] = None,
               root: Optional[Path] = None) -> Dict[str, Any]:
    """The Thermo view of calculation ``calc_id`` in materials.db ``db`` (``rows``: the run's values given instead,
    ``{key: value}``, nothing read from a database; ``root``: no file outside it is read).

    Returns ``{calc_id, stored, time_ps, time_label, time_unit, curves: [{key, label, title, unit, y}], scalars:
    [{key, label, label_plain, unit, unit_text, value, display, description}], cut_time_ps, cut_label,
    dimensionality, note, series_note, trajectory, message}``: ``note`` stands where the pressure plot would be,
    ``message`` says why nothing is drawn (no stored series), ``trajectory`` is the name of the run's
    ``<stem>_traj.extxyz`` (its ``files`` row)."""
    if rows is None:
        values, units, facts = stored_values(db, calc_id)
    else:
        values, units, facts = dict(rows), {}, {"material_dimensionality": None, "files": []}
    root = Path(root).resolve() if root is not None else None
    unit_of = _units()
    s = _series(values)
    series = (s or {}).get("series") or {}
    time_ps = list((s or {}).get("time_ps") or [])
    d = dimensionality(series, values, facts, root)
    cells = _cells(values)
    curves = []
    for key, label, title, whole in CURVES:
        y = series.get(key)
        if not isinstance(y, list) or len(y) != len(time_ps) or not time_ps:
            continue
        if key == PRESSURE and d != 3:
            continue
        curves.append({"key": key, "label": f"{label}, {SIMULATED}" if whole else label,
                       "title": f"{title} ({SIMULATED})" if whole else title, "unit": unit_of(key), "y": list(y)})
    cut = None
    n = values.get("md_equilibration_discarded_count")
    if values.get("md_equilibration_found") and isinstance(n, int) and 0 <= n < len(time_ps):
        cut = time_ps[n]
    traj = next((f["name"] for f in facts.get("files") or ()
                 if f.get("type") == "property" and str(f.get("name") or "").endswith("_traj.extxyz")), None)
    series_note = None
    if curves and any(c["key"] in ("potential_energy_ev", "energy_ev") for c in curves):
        series_note = ("The energy curves are the whole simulated cell"
                       + (f" ({cells} input cells)" if cells else "")
                       + "; the averages below are per atom or per input cell, as labeled.")
    return {"calc_id": calc_id, "stored": rows is None, "time_ps": time_ps, "time_label": TIME_LABEL,
            "time_unit": TIME_UNIT, "curves": curves, "scalars": _scalars(values, units),
            "cut_time_ps": cut, "cut_label": CUT_LABEL if cut is not None else None, "dimensionality": d,
            "note": _pressure_note(d, values, series), "series_note": series_note, "trajectory": traj,
            "message": None if curves else NO_SERIES}


# ------------------------------------------------------------------ the run and its database (the tab's own lookup)
class _State:
    """What the Properties tab's lookup reads of the GUI's server state: the folder it searches up to."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    def resolve(self, rel):
        return (self.root / rel).resolve()


def find_stored(path, db_hint: Optional[str] = None, root: Optional[Path] = None):
    """(run, db, calc_id) of the file ``path`` (an output, an input or a file the run wrote, as the Properties tab
    reads it: properties_routes.run_of), with the database that holds it (``db_hint`` first, then the tab's
    candidate_dbs from the run's folder up to ``root``, or up to the top of the file system when the run is not in
    ``root``); (run, None, None) when no database holds it; (None, None, None) when ``path`` belongs to no run."""
    from mace.gui import db as gui_db
    from mace.gui import properties_routes as PR
    p = Path(path).resolve()
    run = PR.run_of(p, None)
    if run is None:
        return None, None, None
    run = Path(run).resolve()
    root = Path(root).resolve() if root is not None else Path(run.anchor)
    if root not in run.parents:
        root = Path(run.anchor)
    dbs: List[Path] = []
    if db_hint:
        h = Path(db_hint).resolve()
        if h.is_file() and gui_db.is_materials_db(h):
            dbs.append(h)
    for c in PR.candidate_dbs(_State(root), run, None):
        if c not in dbs:
            dbs.append(c)
    for db in dbs:
        calc = gui_db.read(db, lambda conn: PR._calc_of(conn, run, db))
        if calc:
            return run, db, calc["calc_id"]
    return run, None, None


# ------------------------------------------------------------------ the figures (mace plotting --thermo)
def _axis_title(c: Mapping[str, Any]) -> str:
    return f"{c['label']} ({c['unit']})"


def render_html(model: Mapping[str, Any], path, title: str) -> str:
    """The model as one html file (plotly): a plot per curve on one time axis, the cut, the note and the
    averages. Returns the path written."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    curves = model["curves"]
    rows = max(1, len(curves))
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=[c["title"] for c in curves] or [""])
    for i, c in enumerate(curves, 1):
        fig.add_trace(go.Scatter(x=model["time_ps"], y=c["y"], mode="lines", name=c["label"], showlegend=False,
                                 line={"color": "#1f77b4", "width": 1.5}),     # one color, as the GUI and the image
                      row=i, col=1)
        fig.update_yaxes(title_text=_axis_title(c), row=i, col=1)
        if model.get("cut_time_ps") is not None:
            fig.add_vline(x=model["cut_time_ps"], line_dash="dash", line_width=1, row=i, col=1)
    fig.update_xaxes(title_text=f"{model['time_label']} ({model['time_unit']})", row=rows, col=1)
    fig.update_layout(title=title, height=260 * rows + 120, template="plotly_white")
    import html as H
    lines = []
    if model.get("cut_time_ps") is not None:
        lines.append(f"<p>Dashed line: {H.escape(model['cut_label'])} ({model['cut_time_ps']:g} ps).</p>")
    if model.get("note"):
        lines.append(f"<p>Pressure: {H.escape(model['note'])}.</p>")
    if model.get("series_note"):
        lines.append(f"<p>{H.escape(model['series_note'])}</p>")
    if model.get("message"):
        lines.append(f"<p>{H.escape(model['message'])}</p>")
    rows_html = "".join(f"<tr><td>{_label_html(s['label'])}</td><td>{H.escape(s['display'])}</td>"
                        f"<td>{H.escape(s['unit_text'] or '')}</td></tr>" for s in model["scalars"])
    # the GUI's stored-values table header (js/results/thermo.js): the rows are averages and counts alike
    table = (f"<table><thead><tr><th>Property</th><th>Value</th><th>Unit</th></tr></thead><tbody>{rows_html}</tbody>"
             f"</table>" if rows_html else "")
    body = fig.to_html(full_html=False, include_plotlyjs=True)   # self-contained, as the band + DOS html (offline nodes)
    doc = (f"<!doctype html><html><head><meta charset=\"utf-8\"><title>{H.escape(title)}</title></head><body>"
           f"{body}{''.join(lines)}{table}</body></html>")
    Path(path).write_text(doc, encoding="utf-8")
    return str(path)


def _label_html(label: str) -> str:
    """A registry label's <sub>/<sup> kept, everything else escaped (as the Properties tab's labelHtml)."""
    import html as H
    import re
    return re.sub(r"&lt;(/?)(sub|sup)&gt;", r"<\1\2>", H.escape(label or ""))


def footer_lines(model: Mapping[str, Any], width: int = 110, source: Optional[str] = None) -> List[str]:
    """The text under the image's plots, about ``width`` characters a line: the file the figure was drawn for
    (``source``: "File: <run file>, <database>"), the pressure note, the series note, the message and the averages,
    each label's sub/superscripts as mathtext (``plot_labels.mathtext``; the law: real
    sub/superscripts in plot text). An average is never split between lines, so no mathtext ``$`` pair is either."""
    import textwrap
    from mace.utils import plot_labels as L
    lines = [w for t in ((f"Pressure: {model['note']}." if model.get("note") else None), model.get("series_note"),
                         model.get("message")) if t for w in textwrap.wrap(t, width, break_on_hyphens=False)]
    if source:
        lines.insert(0, f"File: {source}")
    items = [(f"{L.mathtext(s['label'])} {s['display']}{(' ' + s['unit_text']) if s['unit_text'] else ''}",
              len(f"{L.plain(s['label'])} {s['display']} {s['unit_text'] or ''}")) for s in model["scalars"]]
    line, size = "Averages:", len("Averages:")
    for text, n in items:
        sep = " " if line == "Averages:" else " · "
        if size + len(sep) + n > width and line != "Averages:":
            lines.append(line)
            line, size = text, n
        else:
            line, size = line + sep + text, size + len(sep) + n
    if items:
        lines.append(line)
    return lines


def render_image(model: Mapping[str, Any], path, fmt: str, title: str, dpi: Optional[int] = None,
                 source: Optional[str] = None) -> str:
    """The model as one png, svg or pdf figure (matplotlib): the plots of ``render_html`` stacked, the note under
    them (``source``: the file the footer names). Returns the path written."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mace.utils import plot_labels as L
    curves = model["curves"]
    n = max(1, len(curves))
    fig, axes = plt.subplots(n, 1, figsize=(7.0, 2.2 * n + 0.9), sharex=True, squeeze=False)
    for ax, c in zip(axes[:, 0], curves):
        ax.plot(model["time_ps"], c["y"], linewidth=1.4)
        ax.set_ylabel(L.mathtext(_axis_title(c)))
        ax.set_title(L.mathtext(c["title"]), fontsize="medium")
        if model.get("cut_time_ps") is not None:
            ax.axvline(model["cut_time_ps"], linestyle="--", linewidth=1, color="0.4")
        ax.grid(True, alpha=0.3)
    axes[-1, 0].set_xlabel(f"{model['time_label']} ({model['time_unit']})")
    lines = footer_lines(model, source=source)
    if lines:
        fig.set_figheight(fig.get_figheight() + 0.17 * len(lines))
    fig.suptitle(title, fontsize="medium")
    fig.tight_layout(rect=(0, min(0.5, 0.17 * len(lines) / fig.get_figheight() + 0.01) if lines else 0, 1, 0.97))
    if lines:
        fig.text(0.01, 0.01, "\n".join(lines), fontsize="small", va="bottom")
    fig.savefig(str(path), format=fmt, dpi=dpi or 300)
    plt.close(fig)
    return str(path)
