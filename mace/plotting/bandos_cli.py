"""mace plotting's band, DOS and band + DOS files drawn with plotly (plotly_bands.py: the GUI's
figure), and the choice between that and the matplotlib plotters (Plotting/ipBANDS_V2.py,
ipDOS_V2.py).

The backend: ``--backend``, else a folder's ``mace-folder.toml [plots] backend``, else a site's
``site.toml [plots] backend``, else ``MACE_PLOT_BACKEND``, else plotly when plotly and kaleido
import and a test export works (an HPCC's plain python3 has no plotly: matplotlib, said once).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import outcome
from . import presets as P

BACKENDS = ("plotly", "matplotlib")
FIGURE_FORMATS = ("png", "svg", "pdf", "html")
DEFAULT_FORMATS = ["png", "svg"]
_NOTED = set()


def _note(text: str) -> None:
    if text not in _NOTED:
        _NOTED.add(text)
        print(f"  Note: {text}")


def site_backend() -> Optional[str]:
    try:
        from mace.submission import site
        tables, _path, _text = site.load_tables()
        v = (tables.get("plots") or {}).get("backend")
        return v if v in BACKENDS else None
    except Exception:
        return None


def choose_backend(requested: Optional[str] = None) -> str:
    """plotly or matplotlib for this run (see the module's docstring); a fallback is said once."""
    want = requested or site_backend() or (os.environ.get("MACE_PLOT_BACKEND") or "").strip().lower() or None
    if want == "matplotlib":
        return _hand_over_fermi_label()
    from . import plotly_bands
    ok, why = plotly_bands.available()
    if ok:
        return "plotly"
    _note(f"plotly/kaleido cannot export here, so this figure is drawn with matplotlib (--backend matplotlib). {why}")
    return _hand_over_fermi_label()


def fermi_label_of(path, kind: str) -> Optional[str]:
    """"HOMO" for a molecule's band or DOS file (fermi_level.fermi_label of its run's output, the payload's
    fermi_label on the plotly path), else None (E_F)."""
    from mace.gui import results
    try:
        return results._fermi_label(Path(path), kind)
    except Exception:           # boundary: an unreadable run beside the file reads E_F (as the payload)
        return None


def _hand_over_fermi_label() -> str:
    """The matplotlib plotters name a molecule's zero HOMO as the plotly figure does: they read each file's
    fermi_label through fermi_label_of (their FERMI_LABEL_OF). Returns "matplotlib"."""
    import sys
    plotting = Path(__file__).resolve().parents[2] / "Plotting"
    if str(plotting) not in sys.path:
        sys.path.insert(0, str(plotting))
    import ipBANDS_V2
    import ipDOS_V2
    ipBANDS_V2.FERMI_LABEL_OF = ipDOS_V2.FERMI_LABEL_OF = fermi_label_of
    return "matplotlib"


def formats_of(config: Dict[str, Any], backend: str) -> List[str]:
    fmts = [f for f in (config.get("formats") or DEFAULT_FORMATS) if f in FIGURE_FORMATS]
    if backend != "plotly" and "html" in fmts:
        fmts = [f for f in fmts if f != "html"] or ["png"]
    return fmts or list(DEFAULT_FORMATS)


def look_of_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """The style (presets.STYLE_OPTIONS names) of a band/DOS config (legacy.py's keys)."""
    look = dict(P.STYLE_DEFAULTS)
    for name, key in (("style", "style"), ("spin_colors", "spin_colors"), ("spin_up_color", "spin_up_color"),
                      ("spin_down_color", "spin_down_color"), ("band_color", "band_color"), ("band_style", "band_style"), ("spin_down_style", "spin_style"),
                      ("dos_colors", "dos_colors"), ("dos_spin", "spin_dos"), ("dos_total", "dos_total"),
                      ("dos_smooth", "dos_smooth")):
        v = config.get(key)
        if v is not None:
            look[name] = v
    return look


def spin_pair(config: Dict[str, Any]) -> Dict[str, str]:
    """The spin pair the config draws (a light figure): the matplotlib plotters take it as colors."""
    look = look_of_config(config)
    return P.spin_colors(look["style"], "band", "light", look["spin_colors"], look["spin_up_color"], look["spin_down_color"])


def _opts(config: Dict[str, Any]) -> Dict[str, Any]:
    from . import plotly_bands as PB
    o = PB.opts_for(config.get("e_lower", -6.0), config.get("e_upper", 6.0), config.get("fermi_shift", 0.0),
                    config.get("units") or "eV")
    for key in ("fermi_line", "k_labels", "spin_labels"):          # --no-fermi-line, --no-k-labels, --no-spin-labels
        if config.get(key) is False:
            o[key] = False
    if config.get("log_dos"):            # --log-dos: the DOS axis only (the GUI's Log Y / Log DOS)
        o["ylog"] = True
    return o


def _out_dir(data_file: Path, output_dir) -> Path:
    if output_dir in (None, ""):
        return data_file.parent
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


def _size(kind: str, config: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    """--width/--height (inches) as the figure's layout px (96 to the inch); None: the GUI pane's size."""
    from . import plotly_bands as PB
    if not (config.get("width") or config.get("height")):
        return None
    w, h = PB.SIZES[kind]
    return (int(round(config["width"] * 96)) if config.get("width") else w,
            int(round(config["height"] * 96)) if config.get("height") else h)


def _write(fig: Dict[str, Any], out_dir: Path, stem: str, fmts: List[str], dpi: Optional[int] = None,
           title: Optional[str] = None) -> List[str]:
    """Each format of ``fig`` written; ``title`` (--title): the figure's title above the plot and its legend (no
    title by default, as the GUI's figure: U-144)."""
    from . import plotly_bands as PB
    if title:
        import html
        lay = fig.setdefault("layout", {})
        margin = dict(lay.get("margin") or {})
        margin["t"] = int(margin.get("t") or 40) + 34
        lay["margin"] = margin
        lay["title"] = {"text": html.escape(title), "x": 0.5, "xanchor": "center", "yref": "container", "y": 0.985,
                        "yanchor": "top", "font": {"size": 18}}
    made = []
    for fmt in fmts:
        target = out_dir / f"{stem}.{fmt}"
        if fmt == "html":
            import plotly.io as pio
            pio.write_html(fig, str(target), include_plotlyjs=True, full_html=True, validate=False,
                           config={"displaylogo": False})
        else:
            PB.write(fig, target, fmt, dpi)
        made.append(str(target))
        print(f"    Generated: {target.name}")
    return made


def _f25_kw(config: Dict[str, Any]) -> Dict[str, Any]:
    """band_data/dos_data's fort.25 options (--f25-domain, --f25-run: 1-based, the last by default)."""
    return {"domain": config.get("f25_domain") or "auto", "run": int(config["f25_run"]) - 1 if config.get("f25_run") else -1}


def _band(path: Path, config: Dict[str, Any], say: bool = True) -> Dict[str, Any]:
    from mace.gui import results
    from . import plotly_bands as PB
    # every band in the requested window (the Fermi shift moves it), no cap (the GUI's 400 is a browser cost)
    shift = float(config.get("fermi_shift") or 0.0)
    lo, hi = sorted((float(config.get("e_lower", -6)), float(config.get("e_upper", 6))))
    band = results.band_data(path, config.get("energy_reference") or "auto", window=(lo + shift, hi + shift),
                             **_f25_kw(config))
    if say and band.get("fermi_note"):
        print(f"  {Path(path).name}: {band['fermi_note']}")
    if config.get("band_path"):
        import sys
        plotting = Path(__file__).resolve().parents[2] / "Plotting"
        if str(plotting) not in sys.path:
            sys.path.insert(0, str(plotting))
        import ipBANDS_V2
        edit = ipBANDS_V2.load_band_path(config["band_path"])
        edited = PB.edited_band(band, edit)
        if edited is band:
            raise ValueError("--band-path does not fit these band data (its .d3 path labels)")
        band = edited
        print("  k-path as edited: " + " ".join(ipBANDS_V2._band_path_module().path_tokens(edit)))
    return band


def _dos(path: Path, config: Dict[str, Any]) -> Dict[str, Any]:
    from mace.gui import results
    return results.dos_data(path, config.get("energy_reference") or "auto", **_f25_kw(config))


def _window_of(config: Dict[str, Any]):
    """The energy window as given (eV from the reference, whatever --units is)."""
    return tuple(sorted((float(config.get("e_lower", -6)), float(config.get("e_upper", 6)))))


def _say_spin(band=None, dos=None, total: bool = True, window=None) -> None:
    if (band or dos or {}).get("domain") == "phonon":       # phonons have no spin
        if band is not None:
            print(f"  {len(band['up'])} phonon branches")
        if dos is not None:
            print(f"  phonon DOS; projections {', '.join(p['label'] for p in dos['projections'])}")
        return
    if band is not None:
        state = "spin-polarized" if band.get("spin_polarized") else \
            ("spin-polarized, α = β, identical (non-magnetic): one set drawn" if band.get("spin_max_diff") == 0
             else "spin-polarized, α = β (non-magnetic): one set drawn") if band.get("spin_identical") else "closed shell"
        # the bands drawn are those inside the energy window (band_data's window), of the file's n_bands
        n, m = len(band["up"]), band.get("n_bands")
        count = f"{n} of {m} bands" if m else f"{n} band{'' if n == 1 else 's'}"
        if window is not None:
            lo, hi = (f"{v:g}".replace("-", "−") for v in window)
            count += f" in the window {lo} to {hi} eV"
        print(f"  {count}, {state}")
    if dos is not None:
        names = ", ".join(p["label"] for p in dos["projections"])
        state = "spin-polarized" if dos.get("spin_polarized") else \
            ("spin-polarized, α = β (non-magnetic)" + (": total α + β drawn" if total else "")) \
            if dos.get("spin_summed") else "closed shell"
        print(f"  DOS: {state}; projections {names}")


from . import f25  # noqa: E402  (the fort.25 names)


def band_stem(path: Path) -> str:
    """The name ipBANDS_V2 gives a band figure: fe_band.BAND.DAT -> fe (fe.BANDS.png); a fort.25
    (fe_band.f25) the same."""
    if f25.is_f25_name(path.name):
        return re.sub(r"[._]band$", "", f25._stem(path), flags=re.IGNORECASE)
    name = re.sub(r"[._]band\.band\.dat$", "", path.name, flags=re.IGNORECASE)
    return name.replace(".BAND.DAT", "").replace("_band.dat", "")


def dos_stem(path: Path) -> str:
    if f25.is_f25_name(path.name):
        return re.sub(r"[._]doss$", "", f25._stem(path), flags=re.IGNORECASE)
    return path.name.replace("_doss.DOSS.DAT", "").replace(".DOSS.DAT", "").replace("_doss.dat", "")


def material_of(band_path: Path) -> str:
    from mace.gui import results
    stem = results._stem(band_path.name, results.BAND_SUFFIXES)
    return results._material(stem, "_band")


def phonon_material_of(band_path: Path) -> str:
    """The material of a phonon dispersion file: diamond_phonon_band.f25 -> diamond (diamond.PHONON_BAND_DOS.png)."""
    return re.sub(r"[._]phonon$", "", material_of(band_path), flags=re.IGNORECASE)


def figure_tail(kind: str, config: Dict[str, Any]) -> str:
    """What follows the name in a figure of ``kind``: .BANDS, .DOSS, .BAND_DOS (.PHONON_BAND_DOS)."""
    return {"band": ".BANDS", "dos": ".DOSS"}.get(kind, ".PHONON_BAND_DOS" if config.get("phonon") else ".BAND_DOS")


def figure_key(kind: str, path: Path, config: Dict[str, Any]) -> str:
    """The name a figure of ``kind`` drawn from ``path`` has today (fe_band.BAND.DAT -> fe)."""
    path = Path(path).resolve()
    if kind == "band":
        return band_stem(path)
    if kind == "dos":
        return dos_stem(path)
    band_file = pair_of(path, config.get("partner"))[0] or path
    return phonon_material_of(band_file) if config.get("phonon") else material_of(band_file)


class DryRun(Exception):
    """--dry-run: the figures were named; nothing is drawn."""


def named_folder(config: Dict[str, Any], output_dir):
    """The folder -o names, for a plotter that writes into ``output_dir`` with or without -o (mace plotting
    says which in config "output_given"); None when -o was not given."""
    return output_dir if config.get("output_given") and output_dir not in (None, "") else None


def figure_names(kind: str, files: List[str], config: Dict[str, Any], output_dir, fmt: str, key=None,
                 tail: Optional[str] = None, where=None) -> Dict[str, str]:
    """S-64: {resolved input: its figure's new name} for the inputs one command draws into the folder -o names
    whose figures would share a file name, settled before any is drawn (mace.core.names through
    CrystalOutToCif.folder_names, as mace opt2cif and opt2d3 name theirs): each gets its folder added
    (NiO_A.BANDS.svg, NiO_B.BANDS.svg), the table is printed first, and a figure the folder's record gives
    another input is not written over. Inputs keeping their name are left out; without -o (``output_dir``
    None) only a name given by --name (config "names", FILE=NAME) is used.

    Every figure kind of mace plotting names its figures here: ``key(path)`` is the name the figure of
    ``path`` has today (figure_key's for the band and DOS kinds), ``tail`` what follows it before the format
    (.BANDS, .COOP; "" for none), ``fmt`` the first format ("" when the figure is a folder). --dry-run
    (config "dry_run") prints the figure each input would write (in ``where`` without -o: a folder, or None
    for beside the input) and raises DryRun. A name that cannot be used ends the command (exit 2)."""
    if not files:
        return {}
    from mace.core import names
    from mace.codes.crystal.d12.CrystalOutToCif import folder_names
    key = key or (lambda p: figure_key(kind, p, config))
    tail = figure_tail(kind, config) if tail is None else tail
    file_of = (lambda run: f"{run}{tail}.{fmt}") if fmt else (lambda run: f"{run}{tail}")
    inputs = list(dict.fromkeys(str(Path(f)) for f in files))
    mine = {str(Path(f).resolve()) for f in inputs}
    values = [v for v in config.get("names") or [] if str(Path(str(v).partition("=")[0]).resolve()) in mine]
    if output_dir in (None, "") and not values and not config.get("dry_run"):
        return {}
    try:
        given = names.parse_names(values, inputs)
        if output_dir not in (None, ""):
            plan, notes = folder_names(str(Path(output_dir).expanduser().resolve()), str(output_dir), inputs, key,
                                       file_of, explicit=given)
        else:
            plan, notes = names.plan(inputs, key=key, explicit=given), []
    except ValueError as exc:
        print(f"mace plotting: {exc}", file=sys.stderr)
        raise SystemExit(2)
    if output_dir in (None, ""):        # beside each input: only the names given are used
        rows = [r for r in plan.rows if r.why == names.WHY_USER]
        renamed = {str(Path(r.path).resolve()): r.run_name for r in rows}
    else:
        if plan.acted:
            for line in names.table(plan):
                print(line)
        for line in notes:
            print(line)
        renamed = {str(Path(r.path).resolve()): r.run_name for r in plan.rows if r.run_name != r.name}
    if config.get("dry_run"):
        for f in inputs:
            folder = output_dir if output_dir not in (None, "") else (where if where is not None else Path(f).parent)
            run = renamed.get(str(Path(f).resolve())) or key(f)
            print(f"Would write: {os.path.join(str(folder), file_of(run))}")
        raise DryRun()
    return renamed


def keep_record(made: List[str], source, output_dir, drawn_from=None) -> None:
    """The record of the folder -o names (.mace_names.json: which input each figure was drawn from; never in a
    folder MACE stages for itself); a record that cannot be kept is one note. ``drawn_from``: the file the
    figure's bytes were read from when that is not ``source`` (a stored cube's temporary copy): its sha256 is
    recorded under ``source``."""
    if output_dir in (None, ""):
        return
    from mace.core import names
    for target in made:
        name = Path(target).name
        note = names.record.write(str(Path(target).parent), {name: str(source)},
                                  hashed={name: str(drawn_from)} if drawn_from else None)
        if note:
            print(note)
            return


def plot(kind: str, files: List[str], config: Dict[str, Any], output_dir=None) -> List[str]:
    """Draw each file with plotly: kind "band" ({stem}.BANDS.fmt), "dos" ({material}.DOSS.fmt) or
    "bandos" (a band file and its DOS, {material}.BAND_DOS.fmt; a phonon dispersion and its phonon DOS,
    {material}.PHONON_BAND_DOS.fmt). ``config["phonon"]`` (--phonon-band-dos): phonon pairs only."""
    from . import plotly_bands as PB
    fmts = formats_of(config, "plotly")
    look = look_of_config(config)
    o = _opts(config)
    if config.get("projection_given"):
        _note("--projection is for --backend matplotlib; the plotly figure draws --dos-colors' projections (as the GUI)")
    made: List[str] = []
    renamed = figure_names(kind, files, config, output_dir, fmts[0]) if fmts else {}
    for f in files:
        path = Path(f).resolve()
        print(f"\n  Plotting: {path.name}")
        try:
            if kind == "band":
                band = _band(path, config)
                _say_spin(band=band, window=_window_of(config))
                fig = PB.figure(band, None, look, o, size=_size("band", config))
                new = _write(fig, _out_dir(path, output_dir), f"{renamed.get(str(path), band_stem(path))}.BANDS", fmts,
                             config.get("dpi"), config.get("title"))
                keep_record(new, path, output_dir)
                made += new
            elif kind == "dos":
                dos = _dos(path, config)
                _say_spin(dos=dos, total=config.get("dos_total") is not False)
                fig = PB.figure(None, dos, look, o, size=_size("dos", config))
                new = _write(fig, _out_dir(path, output_dir), f"{renamed.get(str(path), dos_stem(path))}.DOSS", fmts,
                             config.get("dpi"), config.get("title"))
                keep_record(new, path, output_dir)
                made += new
            else:
                band_file, dos_file = pair_of(path, config.get("partner"))
                if band_file is None or dos_file is None:
                    outcome.failed(path.name, f"no {'DOS' if band_file else 'band structure'} of the same run "
                                              f"beside it (a band + DOS figure needs both)")
                    continue
                from mace.gui import results
                other_half = dos_file if band_file == path else band_file
                print(f"    with {results.pair_name(other_half, path.parent)}")      # as the GUI chip names it
                check = check_pair(band_file, dos_file)       # every pair, found or --partner (as mace gui)
                if check is None:
                    other = "--partner" if config.get("partner") else (dos_file if band_file == path else band_file).name
                    outcome.failed(path.name, f"not the same system as {other}")
                    continue
                band, dos = _band(band_file, config, say=False), _dos(dos_file, config)   # check_pair said its note
                phonon = band.get("domain") == "phonon"
                if phonon != (dos.get("domain") == "phonon"):
                    raise ValueError(f"{band_file.name} and {dos_file.name}: electronic bands and phonons are never one figure")
                if config.get("phonon") and not phonon:
                    raise ValueError(f"{band_file.name} is an electronic band structure: --phonon-band-dos draws a phonon "
                                     f"dispersion with its phonon DOS (--band-dos draws bands with their DOS)")
                if band.get("reference") != dos.get("reference"):
                    # one energy zero for every pair, found or --partner (as mace gui): the vacuum scale only
                    # when both halves have their POTC files
                    print(f"    Note: only one half has its POTC files: both are drawn on {band.get('fermi_label') or 'E_F'}")
                    fx = {**config, "energy_reference": "fermi"}
                    band, dos = _band(band_file, fx, say=False), _dos(dos_file, fx)
                if check["dos_shift"] and band.get("reference") == "fermi" and dos.get("reference") == "fermi":
                    dos = {**dos, "energy": [e + check["dos_shift"] for e in dos["energy"]]}
                _say_spin(band, dos, total=config.get("dos_total") is not False, window=_window_of(config))
                fig = PB.figure(band, dos, look, o, size=_size("bandos", config))
                stem = f"{phonon_material_of(band_file)}.PHONON_BAND_DOS" if phonon else f"{material_of(band_file)}.BAND_DOS"
                if str(path) in renamed:
                    stem = renamed[str(path)] + (".PHONON_BAND_DOS" if phonon else ".BAND_DOS")
                new = _write(fig, _out_dir(path, output_dir), stem, fmts, config.get("dpi"), config.get("title"))
                keep_record(new, path, output_dir)
                made += new
        except Exception as e:      # one bad file does not stop the others (the run exits non-zero, outcome)
            outcome.failed(path.name, str(e))
    return made


def check_pair(band_file: Path, dos_file: Path) -> Optional[Dict[str, Any]]:
    """--partner: mace gui's check of a band file and a DOS file from two folders (results.pair_check),
    printed; None when they are not one system."""
    from mace.gui import results
    r = results.pair_check(band_file, dos_file)
    if r["error"]:
        print(f"    Error: {r['error']}")
        return None
    for w in r["warnings"]:
        print(f"    Warning: {w}")
    for n in r["notes"]:
        print(f"    Note: {n}")
    note = results._fermi_note(Path(band_file))     # the band's own note, as --band alone says it (both backends)
    if note:
        print(f"  {Path(band_file).name}: {note}")
    return r


def pair_of(path: Path, partner=None) -> Tuple[Optional[Path], Optional[Path]]:
    """(band file, DOS file) of the run of ``path`` (either of them); ``partner`` (--partner): the other
    half from another folder, else the file of the same run beside it."""
    from mace.gui import results
    from . import f25
    name = path.name
    if partner:
        partner = Path(partner).resolve()
        is_dos = name.endswith(results.DOS_SUFFIXES) or (f25.is_f25_name(name) and f25.plot_kind(path) == "dos")
        return (partner, path) if is_dos else (path, partner)
    if name.endswith(results.BAND_SUFFIXES):
        return path, results.partner(path, "band")
    if name.endswith(results.DOS_SUFFIXES):
        return results.partner(path, "dos"), path
    if f25.is_f25_name(name):                # a fort.25 and the other half, an f25 or a DAT
        kind = f25.plot_kind(path)
        if kind == "band":
            return path, results.partner(path, "band")        # (a phonon run's file: itself, it holds both)
        if kind == "dos":
            return results.partner(path, "dos"), path
    return None, None


def has_partner(path: str) -> bool:
    try:
        b, d = pair_of(Path(path))
        return b is not None and d is not None
    except Exception:
        return False
