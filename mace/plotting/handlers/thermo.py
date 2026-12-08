"""The thermo view of an MD run for mace plotting (``--thermo``): the GUI Properties tab's Thermo view drawn from
the same view model (mace/plotting/thermo.py) and the same stored values, so the numbers are the database's.

FILE is any file of the run (its output, its input, or the ``<stem>_traj.extxyz`` it wrote); the run is found as
the Properties tab finds it, and its database is ``--db`` or the tab's choice (a materials.db from the run's folder
up to ``-d``). ``--format``: html (default; plotly), png, svg, pdf (matplotlib) or json (the view model's numbers,
the file the GUI draws). The output goes beside the run as ``<stem>.THERMO.<format>``, or to ``-o`` (a folder, or
the file itself for one run).

No discovery pattern: the kind is drawn only when asked for (``--all`` and the file classifier leave it out).

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import outcome
from ..registry import PlotKind, PlotterEntry, register

FORMATS = ("html", "png", "svg", "pdf", "json")


def configure_thermo(interactive: bool = True) -> Dict[str, Any]:
    return {"db": None, "format": "html", "directory": ".", "output": None, "dpi": None}


def _config_from_args(args) -> Dict[str, Any]:
    cfg = configure_thermo(interactive=False)
    fmt = getattr(args, "format", None)
    cfg.update({"db": getattr(args, "db", None), "format": fmt if fmt in FORMATS else "html",
                "directory": getattr(args, "directory", None) or ".",
                "output": args.output if getattr(args, "output_given", False) else None,
                "dpi": getattr(args, "dpi", None)})
    return cfg


def _target(run: Path, fmt: str, output: Optional[str], many: bool) -> Path:
    if output:
        o = Path(output)
        if o.suffix.lower() == f".{fmt}" and not o.is_dir() and not many:
            return o
        o.mkdir(parents=True, exist_ok=True)
        return o / f"{run.stem}.THERMO.{fmt}"
    return run.with_name(f"{run.stem}.THERMO.{fmt}")


def figure_title(db, calc_id: str) -> str:
    """The figure's title, "<material>: <code's label> MD, <ensemble> <temperature> K" (U-135): the material and the
    code of the stored calculation row (the code's label from the code registry), the ensemble and the target
    temperature from the run record the row stores (settings_json "md", else the calc_subtype's ensemble). A part
    the row does not hold is left out."""
    import sqlite3
    from mace import codes
    from mace.core.run import code_of
    from mace.utils import db_build
    con = db_build.open_ro(db)              # read-only, the path quoted ("#" or "?" in a folder name)
    if con is None:
        return str(calc_id)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute("SELECT * FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone()
    finally:
        con.close()
    if row is None:
        return str(calc_id)
    try:
        label = codes.entry(code_of(row)).label
    except Exception:          # boundary: a code this MACE does not know, as stored
        label = code_of(row)
    try:
        md = (json.loads(row["settings_json"] or "{}") or {}).get("md") or {}
    except (ValueError, AttributeError):
        md = {}
    ensemble = md.get("ensemble") or str(row["calc_subtype"] or "").split("-")[0]
    t = md.get("temperature_k")
    run = " ".join(x for x in (str(ensemble).upper() if ensemble else "",
                               f"{float(t):g} K" if isinstance(t, (int, float)) else "") if x)
    return f"{row['material_id']}: {label} MD" + (f", {run}" if run else "")


def plot_thermo(files: List[str], config: Dict[str, Any], output_dir: Optional[str] = None) -> List[str]:
    from .. import thermo as T
    from mace.utils import plot_labels as L
    fmt = config.get("format") or "html"
    out: List[str] = []
    for f in files:
        name = Path(f).name
        if not Path(f).is_file():
            outcome.failed(name, "no such file")
            continue
        run, db, calc_id = T.find_stored(f, config.get("db"), root=config.get("directory"))
        if run is None:
            outcome.failed(name, sentence=T.NOT_A_RUN.format(name=name))     # the GUI's route says the same
            continue
        if calc_id is None:
            where = f"looked in {config['db']} and from {run.parent} up" if config.get("db") else \
                f"no materials.db from {run.parent} up holds it; --db PATH names one"
            outcome.failed(run.name, sentence=f"{T.NOT_IN_DB.format(name=run.name)} ({where})")
            continue
        model = T.view_model(db, calc_id)
        if model["message"]:
            outcome.failed(run.name, model["message"])
            continue
        dest = _target(run, fmt, config.get("output"), len(files) > 1)
        title = figure_title(db, calc_id)
        print(f"\n  {title} ({run.name}, from {db.name})")
        for c in model["curves"]:
            print(f"    {L.plain(c['label'])} ({c['unit']}): {len(c['y'])} rows")
        if model.get("cut_time_ps") is not None:
            print(f"    {T.CUT_LABEL}: {model['cut_time_ps']:g} ps")
        if model.get("note"):
            print(f"    Pressure: {model['note']}")
        try:
            if fmt == "json":
                dest.write_text(json.dumps(model, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                path = str(dest)
            elif fmt == "html":
                try:
                    import plotly  # noqa: F401
                except ImportError:
                    outcome.failed(run.name, "html needs plotly (pip install plotly); --format png, svg, pdf or json "
                                             "draw without it")
                    continue
                path = T.render_html(model, dest, title)
            else:
                path = T.render_image(model, dest, fmt, title, config.get("dpi"), source=f"{run.name}, {db.name}")
        except OSError as exc:
            outcome.failed(run.name, f"{dest.name} is not written: {exc}")
            continue
        print(f"    Generated: {Path(path).name}")
        out.append(path)
    return out


register(PlotterEntry(
    kind=PlotKind.THERMO,
    flag="thermo",
    label="MD thermo series",
    handler=plot_thermo,
    configure=configure_thermo,
    config_from_args=_config_from_args,
    patterns=None,
    sniff=None,
    accepts_energy_range=False,
    progress_tmpl="\n  Drawing the thermo view of {n} run file(s)...",
    not_found_msg="  --thermo needs a file of an MD run (its output, input or _traj.extxyz): mace plotting --thermo RUN/job.log",
    menu_tmpl="MD thermo series ({n} files)",
    discovery_label="MD thermo series",
))
