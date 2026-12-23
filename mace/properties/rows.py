"""The rows a stored calculation shows, one builder for every surface (the Properties tab, the CLI, export): stored
property rows -> display rows with ``label``, ``label_plain``, ``unit``, ``unit_text``, ``group``, ``precision``,
the value decoded and formatted (``display``), on top of ``mace.properties.display`` (``describe``,
``format_value``, ``unit_text``, ``rows_sorted``). A molecule's Fermi energy is labeled "HOMO"; the twins of one
quantity in several units are merged by ``mace.properties.units.annotate`` (``also`` / ``merged_into``).

* ``row``: one stored row (the Properties tab's and the Database explorer's);
* ``rows``: a list of stored rows;
* ``read``: the stored rows of one calculation (or of its material) from a database connection, as the
  Properties tab reads them: ``(rows, provenance, basis)``;
* ``text_lines``: the rows as ``mace database --action properties`` prints them;
* ``calculations`` / ``tree_lines``: a material's calculations with their parents (recorded or inferred);
* ``compare`` / ``compare_lines``: calculations side by side, energies only within one method;
* ``key_results`` / ``key_lines``: a material's headline values, each from its newest finished calculation of the
  material's primary method (the Material page, the Materials view's Band gap column,
  ``mace database --action calculations --summary``);
* ``symmetry_text``, ``dimensionality_label``, ``hill``: the material's header words.

Standard library at module level; the registry, units and the molecule-box marks are imported inside the functions.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

INLINE_JSON = 4096          # a JSON value up to this many characters comes with the rows
DASH = "—"


def row(name: str, value, text, unit, category, script, extracted_at, calc: Dict[str, Any], blob: bool,
        provenance: Optional[Dict[str, Any]], dimensionality=None, molecule: Optional[bool] = None) -> Dict[str, Any]:
    """One display row; ``dimensionality`` (the material's: "MOLECULE" or 0) labels a molecule's Fermi energy
    "HOMO"; ``molecule`` (the run's structure is a molecule in a periodic box, mace/properties/molecule_box)
    marks its carrier values not meaningful (``note``). A cell row of a code that stores the cell it ran
    (``calc["code"]``, ``display.cell_as_run``) is labeled "(cell as run)", never "(primitive)"."""
    from mace.properties import display, registry
    d = display.describe(name, dimensionality=dimensionality)
    if display.cell_as_run(calc.get("code")):       # LAMMPS, QE: the cell as run under primitive_* (its record)
        d = {**d, "label": display.as_run(d["label"]), "label_plain": display.as_run(d["label_plain"])}
    out: Dict[str, Any] = {
        "name": name, "label": d["label"], "label_plain": d["label_plain"], "unit": unit or d["unit"],
        "unit_text": display.unit_text(unit or d["unit"]), "group": d["group"], "category": category or d["category"],
        "precision": d["precision"], "description": d["description"], "derived": d["derived"],
        "version": d["version"], "interactive": d["interactive"], "script": script, "extracted_at": extracted_at,
        "calc_id": calc.get("calc_id"), "calc_type": calc.get("calc_type"), "material_id": calc.get("material_id"),
        "file": Path(str(calc.get("output_file") or "")).name or None, "blob": blob, "json": False}
    k_type = d.get("type")
    if k_type == "json" or blob:
        out["json"] = True
        size = len(text or "")
        out["size"] = size
        if size <= INLINE_JSON:
            out["value"] = registry.decode(value, text, name)
            out["display"] = display.format_value(out["value"])
        else:
            out["value"] = None
            out["display"] = f"JSON, {size / 1024:.0f} KB"
    else:
        from mace.properties import units
        v = registry.decode(value, text, name)
        out["value"] = v
        # a category value in words ("Non-magnetic"; display.ENUMS), the value itself unchanged
        out["display"] = display.enum_text(name, v) or display.format_value(
            v, d["precision"], units.display_decimals(name, unit or d["unit"]))
        if isinstance(v, str):
            out["display"] = display.text_words(out["display"])
    if d["derived"] and provenance:
        entry = (provenance.get("derived") or {}).get(d["derived"]) or {}
        out["inputs"] = entry.get("inputs")
    if molecule:
        from mace.properties import molecule_box
        mark = molecule_box.note(name, molecule)
        if mark:
            out["note"] = mark
    per = transport_note(name, dimensionality, calc.get("code"))
    if per:
        out["note"] = per
    if name in STRESS_KEYS:
        out["note"] = STRESS_NOTE
    return out


#: the stored stress tensors and the sign they are stored with: each code's own, the pressure's (Quantum
#: ESPRESSO's "total   stress ... P=" block, LAMMPS's pressure tensor and press)
STRESS_KEYS = ("ff_stress_gpa", "qe_final_stress_gpa")
STRESS_NOTE = "positive = compressive, as the code prints it"


#: the stored keys of a TRANSPORT run that the code divides by a nominal length in each non-periodic direction of a
#: slab or chain: the power factor and the thermal conductivities (σ has no stored scalar key; the Seebeck
#: coefficient and ZT are ratios; the lattice κ is the one the user gave)
TRANSPORT_NOMINAL = ("transport_power_factor_max_avg", "transport_power_factor_max_xx",
                     "transport_power_factor_max_yy", "transport_power_factor_max_zz", "transport_kappa0_at_zt_max",
                     "transport_kappa_electronic_at_zt_max", "transport_zt_total_kappa_electronic_at_max")
#: what such a value is per, by the material's dimensionality (round 228 item 16 (a))
_NOMINAL_PER = {2: "per the nominal thickness {code} assumes for a slab",
                1: "per the nominal cross-section {code} assumes for a chain"}


def transport_note(name: str, dimensionality, code=None) -> Optional[str]:
    """The note of a slab's or a chain's power factor or thermal conductivity (``TRANSPORT_NOMINAL``): what the
    code divided it by; None for any other key or a bulk material."""
    if name not in TRANSPORT_NOMINAL:
        return None
    dim = dimensionality if isinstance(dimensionality, int) and not isinstance(dimensionality, bool) else \
        _DIM_NUMBER.get(str(dimensionality or "").upper())
    if dim not in _NOMINAL_PER:
        return None
    from mace import codes
    try:
        label = codes.entry(code or codes.code_or_default(None)).label
    except (codes.UnknownCode, codes.CodeUnavailable):
        label = codes.entry(codes.code_or_default(None)).label
    return _NOMINAL_PER[dim].format(code=label)


def rows(stored: Sequence[Dict[str, Any]], *, dimensionality=None) -> List[Dict[str, Any]]:
    """Display rows of stored rows. Each stored row: ``property_name``, ``value``, ``text``, ``unit``, ``category``,
    ``script``, ``extracted_at``, ``blob`` and, when known, ``calc`` (its calculation's dict), ``provenance``,
    ``molecule`` and its own ``dimensionality`` (else the argument's). In the one order of every surface
    (``display.rows_sorted``), each row with its place (``order``)."""
    from mace.properties import display
    out = []
    for r in stored:
        calc = r.get("calc") or {"calc_id": r.get("calc_id"), "material_id": r.get("material_id"), "calc_type": None,
                                 "output_file": None}
        out.append(row(r["property_name"], r.get("value"), r.get("text"), r.get("unit"), r.get("category"),
                       r.get("script"), r.get("extracted_at"), calc, bool(r.get("blob")), r.get("provenance"),
                       dimensionality=r.get("dimensionality", dimensionality), molecule=r.get("molecule")))
    out = display.rows_sorted(out)
    for i, r in enumerate(out):
        r["order"] = i
    return out


#: the keys mace/properties/units.counts reads (atoms and formula units of a run; the two energies that find the
#: primitive cell of a supercell phonon run's thermodynamics, units.thermo_cell_factor)
BASIS_KEYS = {"atoms_in_unit_cell", "atomic_positions", "initial_atomic_positions", "processed_atomic_charges",
              "formula_units", "electronic_energy_au", "total_energy_corrected_au"}
_CALC_COLS = ("calc_id", "material_id", "calc_type", "status", "output_file", "completed_at")


def calc_dict(conn, calc_id: str) -> Optional[Dict[str, Any]]:
    """The calculation as the Properties tab names it (its six columns), or None; with a run that did not complete
    its error class and reason as the queue recorded them (``error_type``, ``error_message``), and the run's own
    record: an academic model's license pair (``license_of``) and the node and CPU model (``run_node``)."""
    r = conn.execute(f"SELECT {', '.join(_CALC_COLS)} FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone()
    if not r:
        return None
    out = dict(zip(_CALC_COLS, r))
    have = {c[1] for c in conn.execute("PRAGMA table_info(calculations)")}
    extra = [c for c in ("error_type", "error_message", "settings_json") if c in have]
    if extra:
        got = dict(zip(extra, conn.execute(f"SELECT {', '.join(extra)} FROM calculations WHERE calc_id = ?",
                                           (calc_id,)).fetchone()))
        if out["status"] not in (None, "completed"):
            out.update({k: got[k] for k in ("error_type", "error_message") if got.get(k)})
        own = _settings(got.get("settings_json"))
        out.update(license_of(own))
        out.update(run_node(own))
    return out


# --- a run's own record: an academic model's license pair, the node and CPU model --------------------------------

#: an academic-only model's pair on its row (``settings_json``, written by ``mace.builder.screen.on_finish``): the
#: tag every reader prints after the model's name, and the acknowledgment (model and date)
LICENSE_KEYS = ("license_tag", "acknowledged")
#: where a run ran, as its completion stores it (``settings_json.host``: the node list; ``settings_json.cpu_model``:
#: the node's CPU; ``mpi_processes`` and ``pools``: what a QE run's output says ran in parallel, F456-186), in the
#: words the Calculation page's Provenance tab and ``mace database`` print
NODE_WORDS = (("host", "Node"), ("cpu_model", "CPU model"), ("mpi_processes", "MPI processes"),
              ("pools", "k-point pools"))


def _settings(text) -> Dict[str, Any]:
    if isinstance(text, dict):
        return text
    try:
        got = json.loads(text) if text else {}
    except (TypeError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def license_of(settings) -> Dict[str, Any]:
    """``{"license_tag", "acknowledged"}`` of a row's settings (``settings_json`` text or dict), the keys it has."""
    s = _settings(settings)
    out = {}
    if isinstance(s.get("license_tag"), str) and s["license_tag"].strip():
        out["license_tag"] = s["license_tag"].strip()
        if s.get("acknowledged") is not None:
            out["acknowledged"] = s["acknowledged"]
    return out


def tagged(method: Optional[str], lic: Dict[str, Any]) -> Optional[str]:
    """A model's name with its row's license tag: "MACE-OFF23 (academic license)"; the name alone without one."""
    tag = lic.get("license_tag")
    return f"{method} {tag}" if method and tag else method


def run_node(settings) -> Dict[str, str]:
    """``{"host", "cpu_model"}`` of a row's settings (``settings_json`` text or dict), the keys it stores."""
    s = _settings(settings)
    return {k: str(s[k]).strip() for k, _w in NODE_WORDS if s.get(k) not in (None, "") and str(s[k]).strip()}


def node_text(node) -> str:
    """"Node: node-001 · CPU model: AMD EPYC 7H12 64-Core Processor" ("" without either)."""
    return " · ".join(f"{word}: {node[k]}" for k, word in NODE_WORDS if node.get(k))


def read(conn, calc: Dict[str, Any], material_scope: bool = False) -> Tuple[List[Dict[str, Any]], Optional[Dict],
                                                                             Dict[Any, Dict[str, Any]]]:
    """The display rows of calculation ``calc`` (``calc_dict``), or with ``material_scope`` of every calculation of
    its material; the calculation's extraction provenance; and per calculation what per-atom and per-formula-unit
    values divide by (``units.annotate``'s ``props_by_calc``)."""
    from mace.utils import property_keys
    from mace.properties import registry
    registry.load()
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    where, args = ("material_id = ?", (calc["material_id"],)) if material_scope else ("calc_id = ?", (calc["calc_id"],))
    raw = []
    for r in conn.execute(f"SELECT material_id, calc_id, property_name, property_value, property_value_text, "
                          f"property_unit, property_category, extractor_script, extracted_at FROM properties "
                          f"WHERE {where}", args):
        raw.append(dict(zip(("material_id", "calc_id", "property_name", "value", "text", "unit", "category", "script",
                             "extracted_at"), r), blob=False))
    if "property_blobs" in tables:
        for r in conn.execute(f"SELECT material_id, calc_id, property_name, property_value_text, property_unit, "
                              f"property_category, extractor_script, extracted_at FROM property_blobs WHERE {where}",
                              args):
            raw.append(dict(zip(("material_id", "calc_id", "property_name", "text", "unit", "category", "script",
                                 "extracted_at"), r), value=None, blob=True))
    raw = property_keys.normalize_rows(raw)
    calcs = {calc["calc_id"]: dict(calc)}
    if material_scope:
        for c in conn.execute(f"SELECT {', '.join(_CALC_COLS)} FROM calculations WHERE material_id = ?",
                              (calc["material_id"],)):
            calcs[c[0]] = dict(zip(_CALC_COLS, c))
    if any(r[1] == "code" for r in conn.execute("PRAGMA table_info(calculations)")):
        # each run's code: a code that stores the cell it ran labels its cell rows so (row)
        marks = ",".join("?" * len(calcs))
        for cid, code in conn.execute(f"SELECT calc_id, code FROM calculations WHERE calc_id IN ({marks})",
                                      list(calcs)):
            calcs[cid]["code"] = code
    provs: Dict[Any, Dict] = {}
    for r in raw:
        if r["property_name"] == "extraction_provenance" and r.get("text"):
            try:
                provs[r["calc_id"]] = json.loads(r["text"])
            except ValueError:
                pass
    dims: Dict[Any, Any] = {}      # materials.dimensionality: a molecule's Fermi energy is its HOMO
    if "materials" in tables:
        for mid in {r["material_id"] for r in raw}:
            got = conn.execute("SELECT dimensionality FROM materials WHERE material_id = ?", (mid,)).fetchone()
            dims[mid] = got[0] if got else None
    from mace.properties import molecule_box
    boxed = molecule_box.marks_for(conn, [(r["calc_id"], r["material_id"], r["property_name"]) for r in raw])
    for r in raw:
        r["calc"] = calcs.get(r["calc_id"]) or {"calc_id": r["calc_id"], "material_id": r["material_id"],
                                                 "calc_type": None, "output_file": None}
        r["provenance"] = provs.get(r["calc_id"])
        r["dimensionality"] = dims.get(r["material_id"])
        r["molecule"] = boxed.get(r["calc_id"])
    out = rows(raw)
    basis: Dict[Any, Dict[str, Any]] = {}
    if "materials" in tables:
        f = conn.execute("SELECT formula FROM materials WHERE material_id = ?", (calc["material_id"],)).fetchone()
        for cid in calcs:
            basis.setdefault(cid, {})["_cell_formula"] = f[0] if f else None
    for r in raw:
        if r["property_name"] in BASIS_KEYS:
            basis.setdefault(r["calc_id"], {})[r["property_name"]] = registry.decode(r.get("value"), r.get("text"),
                                                                                     r["property_name"])
    return out, provs.get(calc["calc_id"]), basis


def cell(name: str, value, text, unit, dimensionality=None) -> Tuple[str, str, str]:
    """``(label, value, unit)`` of one stored value as the terminal shows it: the registry's plain label, the value
    formatted as the Properties tab formats it (booleans yes/no), no unit for a category, a flag or a pure number."""
    r = row(name, value, text, unit, None, None, None, {}, False, None, dimensionality=dimensionality)
    return r["label_plain"], r["display"], r["unit_text"]


def label_plain(name: str, dimensionality=None) -> str:
    from mace.properties import display
    return display.describe(name, dimensionality=dimensionality)["label_plain"]


def leader(label: str, width: int = 44) -> str:
    """``label`` and a dot leader to ``width`` (at least two dots)."""
    return label + " " + "." * max(2, width - len(label) - 1)


def text_lines(shown: Sequence[Dict[str, Any]]) -> List[str]:
    """The rows by group as the terminal prints them; merged twins (``merged_into``) left out."""
    from mace.properties import display
    out: List[str] = []
    group = None
    for r in display.rows_sorted([r for r in shown if not r.get("merged_into")]):
        if r["group"] != group:
            group = r["group"]
            out += ["", group]
        value = r["display"] if r["display"] != "" else DASH
        tail = (" " + r["unit_text"]) if r["unit_text"] and not r["json"] else ""
        note = f"  ({r['note']})" if r.get("note") else ""
        out.append(f"  {leader(r['label_plain'])} {value}{tail}{note}")
    return out


# --- a material's calculations ------------------------------------------------------------------------------------

def _flags(text) -> Dict[str, Any]:
    try:
        f = json.loads(text or "{}")
    except ValueError:
        return {}
    return f if isinstance(f, dict) else {}


def _method_name(method_json) -> Optional[str]:
    try:
        m = json.loads(method_json) if method_json else None
    except ValueError:
        return None
    if not isinstance(m, dict) or not m.get("name"):
        return None
    disp = m.get("dispersion")
    return m["name"] + (f"-{disp}" if disp and m.get("composite") is None else "")


def _method_class(method_json) -> Optional[str]:
    try:
        m = json.loads(method_json) if method_json else None
    except ValueError:
        return None
    return m.get("method_class") if isinstance(m, dict) else None


def _method_rung(method_json) -> Optional[str]:
    try:
        m = json.loads(method_json) if method_json else None
    except ValueError:
        return None
    return m.get("rung") if isinstance(m, dict) else None


def method_parts(method_json) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """A stored method record's name (``_method_name``), class and rung: what ``primary_method`` reads, from one
    reader for ``calculations`` (the Database view) and ``mace.properties.select`` (the export, the filters and the
    analysis routes), so that every route takes the same primary method."""
    return _method_name(method_json), _method_class(method_json), _method_rung(method_json)


def type_label(calc_type, calc_subtype) -> str:
    """"BAND", or a phonon run's "Phonon bands (FREQ)" / "Phonon DOS (FREQ)"."""
    names = {"PHONON_BAND": "Phonon bands", "PHONON_DOS": "Phonon DOS"}
    if calc_subtype in names:
        return f"{names[calc_subtype]} ({calc_type})"
    return str(calc_type or "")


def calc_type_label(calc_type, calc_subtype=None) -> str:
    """A calculation type's long name for a title or heading of the Database pages: the kind's title
    (``mace.core.calc_types``) in sentence case, without its own bracket, with the keyword in brackets
    ("Geometry optimization (OPT)", "Elastic constants (ELASTIC)"); a phonon run as ``type_label`` names it; the
    keyword alone for a type with no kind. Tiles, narrow cells, the CLI and decks keep the keyword."""
    if calc_subtype in ("PHONON_BAND", "PHONON_DOS"):
        return type_label(calc_type, calc_subtype)
    from mace.core import calc_types
    try:
        title = calc_types.get_kind(str(calc_type)).title
    except KeyError:
        title = ""
    words = title.split(" (")[0].replace(" & ", " and ").split()
    if not words:
        return str(calc_type or "")
    words = [w if w.isupper() else (w[:1] + w[1:].lower() if i == 0 else w.lower()) for i, w in enumerate(words)]
    return " ".join(words) + f" ({calc_type})"


def _academic(lic: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """An academic model's run (``license_of`` has its tag): ``{"date"}``, the day of its stored acknowledgment
    ("<model id> <UTC>": None when it names none); None for any other run."""
    if not lic.get("license_tag"):
        return None
    import re
    got = re.search(r"\d{4}-\d{2}-\d{2}", str(lic.get("acknowledged") or ""))
    return {"date": got.group(0) if got else None}


def calculations(conn, material_id: str) -> List[Dict[str, Any]]:
    """A material's calculations, oldest first by their end: id, type and its label, status, code and its version,
    method (an academic model's with its license tag, ``license_of``), ``method_name`` (the name alone) and
    ``academic`` (``_academic``), the node and CPU model (``run_node``), dates,
    the parent (``prerequisite_calc_id``, else ``geometry_source_calc_id``) and its edge, "recorded" or
    "inferred" (None without a parent)."""
    have = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
    cols = [c for c in ("calc_id", "calc_type", "calc_subtype", "status", "code", "code_version", "method_json",
                        "method_fingerprint", "started_at", "completed_at", "created_at", "prerequisite_calc_id",
                        "geometry_source_calc_id", "flags_json", "settings_json", "output_file") if c in have]
    out = []
    for r in conn.execute(f"SELECT {', '.join(cols)} FROM calculations WHERE material_id = ?", (material_id,)):
        c = {k: None for k in ("code", "code_version", "method_json", "method_fingerprint", "geometry_source_calc_id",
                               "flags_json", "settings_json")}
        c.update(zip(cols, r))
        parent = c["prerequisite_calc_id"] or c["geometry_source_calc_id"]
        flags = _flags(c.pop("flags_json"))
        own = _settings(c.pop("settings_json"))
        lic = license_of(own)
        name, cls, rung = method_parts(c["method_json"])
        out.append({"calc_id": c["calc_id"], "calc_type": c["calc_type"], "calc_subtype": c["calc_subtype"],
                    "type_label": type_label(c["calc_type"], c["calc_subtype"]), "status": c["status"],
                    "code": c["code"], "code_version": c["code_version"],
                    "method": tagged(name, lic), **lic,
                    "method_name": name, "academic": _academic(lic),
                    "method_class": cls, "method_rung": rung,
                    **run_node(own),
                    "method_fingerprint": c["method_fingerprint"], "started_at": c["started_at"],
                    "completed_at": c["completed_at"], "dates": flags.get("dates"),
                    "file": Path(str(c["output_file"] or "")).name or None, "parent": parent,
                    "edge": None if not parent else ("inferred" if flags.get("lineage") == "inferred" else "recorded")})
    out.sort(key=lambda c: (c["completed_at"] or c.get("started_at") or "", c["calc_id"]))
    return out


def _when(c) -> str:
    t = c.get("completed_at")
    return (t[:16].replace("T", " ") + (" (file time)" if c.get("dates") else "")) if t else DASH


def _line(c) -> str:
    bits = [c["type_label"], c["calc_id"], c["status"] or "", _when(c)]
    if c.get("method"):
        bits.append(c["method"])
    bits.append(node_text(c))
    return "  ".join(b for b in bits if b)


def list_lines(calcs: Sequence[Dict[str, Any]]) -> List[str]:
    """One entry per calculation: its line (type, id, status, date, method), then, when it has them, a second line
    indented under it with its parent after an arrow ("(inferred)" for an inferred edge) and its node text, so a
    row stays within a terminal's width."""
    out = []
    for c in calcs:
        bits = [c["type_label"], c["calc_id"], c["status"] or "", _when(c), c.get("method") or ""]
        more = [f"<- {c['parent']}" + (" (inferred)" if c["edge"] == "inferred" else "") if c["parent"] else "",
                node_text(c)]
        more = " · ".join(b for b in more if b)
        out.append("  ".join(b for b in bits if b) + (f"\n    {more}" if more else ""))
    return out


def tree_lines(calcs: Sequence[Dict[str, Any]]) -> List[str]:
    """The calculations as an indented tree: each under its parent (a parent of another material's, or one not
    in the list, starts its own root), an inferred edge marked "(inferred)"."""
    ids = {c["calc_id"] for c in calcs}
    kids: Dict[Optional[str], List[Dict[str, Any]]] = {}
    for c in calcs:
        kids.setdefault(c["parent"] if c["parent"] in ids else None, []).append(c)
    out: List[str] = []

    def walk(c, prefix: str, last: bool, top: bool):
        mark = "" if top else ("└─ " if last else "├─ ")
        edge = "  (inferred)" if c["edge"] == "inferred" and not top else ""
        out.append(f"{prefix}{mark}{_line(c)}{edge}")
        below = kids.get(c["calc_id"], [])
        for i, k in enumerate(below):
            walk(k, prefix + ("" if top else ("   " if last else "│  ")), i == len(below) - 1, False)
    for c in kids.get(None, []):
        walk(c, "", True, True)
    return out


# --- compare ------------------------------------------------------------------------------------------------------

#: the stored energies a comparison shows only between runs of one method (their fingerprints equal)
ENERGY_DIMENSION = "energy"


def _is_energy(r) -> bool:
    """An absolute energy (a total, a correction term, a Fermi level), not an energy difference such as a gap."""
    from mace.properties import units
    return (units.info(r["name"], r.get("unit")).get("dim") == ENERGY_DIMENSION and "energy" in r["name"]
            and not r.get("json"))


#: a cell row's words when the compared runs store different cells (CRYSTAL's primitive cell beside the cell a LAMMPS
#: or QE run ran, ``display.cell_as_run``): "a (cell)", "Atoms in the cell"; each column's run says which cell it is
MIXED_CELL_WORDS = (("(primitive", "(cell"), ("the primitive cell", "the cell"))


def _mixed_cell(label: str) -> str:
    from mace.properties import display
    for old, new in display.AS_RUN_WORDS:           # an as-run label back to the primitive words, then the shared ones
        label = label.replace(new, old)
    for old, new in MIXED_CELL_WORDS:
        label = label.replace(old, new)
    return label


def run_method(conn, calc_id: str):
    """The method of a default code's run (``same_method.RunMethod``) as the comparison reads it: the deck beside its
    output when it may be opened, else the output, else the row; a properties run's is its parent's. None when the
    row records none."""
    from mace.properties import reference, same_method
    have = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
    cols = [c for c in ("output_file", "prerequisite_calc_id", "flags_json") if c in have]
    row = dict(zip(cols, conn.execute(f"SELECT {', '.join(cols)} FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone()))
    parent = row.get("prerequisite_calc_id")
    if parent and _flags(row.get("flags_json")).get("method_source") == "parent":
        if conn.execute("SELECT 1 FROM calculations WHERE calc_id = ?", (parent,)).fetchone():
            return run_method(conn, parent) if parent != calc_id else None
    stored = same_method.stored(conn, [calc_id]).get(calc_id, (None, ""))
    props = reference.light_values(conn, [calc_id]).get(calc_id) or {}
    if props.get("dft_functional") is None:
        return same_method.of_record(*stored)
    out = row.get("output_file")
    part = reference.Part(calc_id, props, calc_id=calc_id, output_file=Path(out) if out else None, via="database",
                          code=reference.calc_code(conn, calc_id), stored=stored)
    return None if part.method.expression else part.method


def _spin_orbit(conn, calc_id: str, code: str) -> Optional[bool]:
    """Whether another code's run has spin-orbit coupling, by its files (``same_method.spin_orbit``)."""
    from mace.properties import reference, same_method
    out = (conn.execute("SELECT output_file FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone() or (None,))[0]
    return same_method.spin_orbit(Path(out) if out and reference.may_read(Path(out)) else None, code)


def _method_differences(calcs: Sequence[Dict[str, Any]], methods: Sequence[Any], coupled: Sequence[Optional[bool]]) -> Tuple[List[str], List[str]]:
    """(what differs, what is not known) between the methods of every two of ``calcs``: ``same_method.compare`` for
    two runs with a method read here, else their stored fingerprints and ``coupled``, whether each has spin-orbit
    coupling (None: not known)."""
    from mace.properties import same_method
    differs: List[str] = []
    lost: List[str] = []
    for i, (a, ma) in enumerate(zip(calcs, methods)):
        for j, (b, mb) in list(enumerate(zip(calcs, methods)))[i + 1:]:
            # two rows with a record only (no functional among their values): their fingerprints decide
            if ma is not None and mb is not None and ("d3" in ma.has or "d3" in mb.has):
                got = same_method.compare(ma, mb, a["calc_id"], b["calc_id"])
                differs += got.differs
                lost += got.open_form
            elif a["method_fingerprint"] != b["method_fingerprint"]:
                differs.append(f"{a['method']}, {b['method']}")
            elif None not in (coupled[i], coupled[j]):
                differs += same_method.spin_orbit_differs(coupled[i], coupled[j], a["calc_id"], b["calc_id"])
    return list(dict.fromkeys(differs)), list(dict.fromkeys(lost))


def compare(conn, calc_ids: Sequence[str]) -> Dict[str, Any]:
    """Calculations side by side: ``{"calcs": [...], "energies_comparable", "reason", "rows": [{name, label_plain,
    label, unit_text, values: [display or None per calculation], energy}]}`` (``label`` in plot markup). An energy is shown only when every
    two calculations have one method (``same_method.compare``); otherwise ``reason`` says why.
    A cell row's label is the runs' own when they store one kind of cell, else "a (cell)" (``MIXED_CELL_WORDS``).
    Each column's rows are annotated with its own run's basis (``units.annotate``): a key stored in two units is one
    row under the kept key, a column storing the other unit shows it converted; a row whose units have no conversion
    has ``mixed_units``, no unit of its own and each value with its unit; the input cell's rows join the
    final cell's when every column's two values are equal. Each calculation also has ``head`` ("diamond · SP ·
    CRYSTAL / B3LYP-D3BJ": the code by its prose name), ``code_name``, ``type_label`` and ``cell_kind`` ("primitive
    cell" or "cell as run"); runs of different methods leave their energy rows out (``energy_rows`` counts them) and
    ``energy_note`` says why. KeyError for an unknown calculation."""
    from mace import codes
    from mace.properties import display, units
    code = ", code" if any(r[1] == "code" for r in conn.execute("PRAGMA table_info(calculations)")) else ""
    calcs, shown, as_run, run_methods, coupled = [], [], set(), [], []
    for cid in calc_ids:
        c = calc_dict(conn, cid)
        if c is None:
            raise KeyError(cid)
        fp = conn.execute(f"SELECT method_fingerprint, method_json{code}, calc_subtype FROM calculations "
                          f"WHERE calc_id = ?", (cid,)).fetchone()
        run_code = (fp[2] if code else None) or codes.code_or_default(None)
        run_methods.append(run_method(conn, cid) if run_code == codes.code_or_default(None) else None)
        coupled.append(None if run_code == codes.code_or_default(None) else _spin_orbit(conn, cid, run_code))
        name = run_methods[-1].name if run_methods[-1] else _method_name(fp[1])
        c["method_fingerprint"], c["method"] = fp[0], tagged(name, c)    # an academic model's tag
        c["method_name"], c["academic"] = name, _academic(c)
        as_run.add(display.cell_as_run(run_code))
        # the column's head: material, type, the code's prose name and the method; and which cell its rows are of
        c["code_name"], c["type_label"] = _code_name(run_code), type_label(c["calc_type"], fp[-1])
        c["head"] = (f"{c['material_id']} · {c['type_label']} · {c['code_name']}"
                     f" / {c['method'] or 'method not recorded'}")
        c["cell_kind"] = "cell as run" if display.cell_as_run(run_code) else "primitive cell"
        calcs.append(c)
        got, _p, basis = read(conn, c)
        units.annotate(got, basis)              # the twins of one quantity in several units: one row (merged_into)
        shown.append({r["name"]: r for r in got})
    run = [c["head"].split(" / ")[0] for c in calcs]          # each run named as its column's head names it
    no_method = [r for r, c in zip(run, calcs) if c["method"] is None]
    differs, lost = _method_differences(calcs, run_methods, coupled)
    same = not (no_method or differs or lost)
    if same:
        reason = None
    elif no_method:
        reason = "energies are compared only between runs of one method, and " + ", ".join(no_method) + " records no method"
    elif not differs:
        reason = "energies are compared only between runs of one method: " + "; ".join(lost)
    elif len({c["method"] for c in calcs}) == 1:                 # one name for all: say what differs
        reason = "energies are compared only between runs of one method: " + "; ".join(differs)
    else:
        reason = "energies are compared only between runs of one method: " + ", ".join(
            f"{r} is {c['method'] or 'another method'}" for r, c in zip(run, calcs))
    used = list(dict.fromkeys(c["method"] or "method not recorded" for c in calcs))
    if same:
        energy_note = None
    elif lost and not differs and not no_method:
        energy_note = "Energies are not shown: " + "; ".join(lost) + "."
    else:
        energy_note = ("Energies are not shown: the runs use different methods ("
                       + (", ".join(used) if len(used) > 1 or not differs else "; ".join(differs)) + ").")
    # a key merged into its twin in any column is shown under the twin (the kept key) in every column
    kept = {n: s[n]["merged_into"] for s in shown for n in s if s[n].get("merged_into")}
    names: List[str] = []
    for s in shown:
        names += [n for n in s if n not in names and n not in kept and not s[n].get("json")]
    first_of = {n: next(s[n] for s in shown if n in s) for n in names}
    names = [r["name"] for r in display.rows_sorted([first_of[n] for n in names])]
    out_rows, energy_rows = [], 0
    for n in names:
        first = first_of[n]
        energy = any(_is_energy(s[n]) for s in shown if n in s)     # an old row can lack its unit
        if energy and not same:
            energy_rows += 1
            continue
        values, mixed = _compare_values(shown, n, first, kept)
        label, plain = (first["label"], first["label_plain"]) if len(as_run) == 1 else \
            (_mixed_cell(first["label"]), _mixed_cell(first["label_plain"]))
        out_rows.append({"name": n, "label": label, "label_plain": plain, "unit_text": "" if mixed else first["unit_text"],
                         "group": first["group"], "energy": energy, "values": values,
                         **({"mixed_units": True} if mixed else {})})
    # the input cell beside the final one: one block when every column's two values are equal (the cell's own rows,
    # group Lattice: an input density or neighbor distance stays beside its final row and keeps no cell block)
    final = {r["name"]: r["values"] for r in out_rows}
    twins = [r for r in out_rows if r["name"].startswith("initial_") and r["name"][len("initial_"):] in final
             and r["group"] == "Lattice"]
    if twins and all(r["values"] == final[r["name"][len("initial_"):]] for r in twins):
        out_rows = [r for r in out_rows if r not in twins]
    return {"calcs": calcs, "energies_comparable": same, "reason": reason, "energy_note": energy_note,
            "energy_rows": energy_rows, "rows": out_rows}


#: a magnetization below this (μB) is numerical noise of a non-magnetic run, shown as 0
MAGNETIZATION_NOISE = 1e-6


def _compare_values(shown: Sequence[Dict[str, Dict[str, Any]]], name: str, first: Dict[str, Any],
                    kept: Dict[str, str]) -> Tuple[List[Optional[str]], bool]:
    """Each column's text of the row ``name``, and whether the row has no common unit. A column's value is its own
    row's, else a twin's (``kept``: a key -> the key its quantity is shown under), None when the run stores neither. A
    number stored in another unit than ``first``'s is converted to it (``units.between``) and formatted as the row is;
    where one of them cannot be, every number stands with its own unit."""
    from mace.properties import display, units
    cells = [s.get(name) or next((s[k] for k, into in kept.items() if into == name and k in s), None) for s in shown]
    to, out, mixed = (first["name"], first.get("unit")), [], False
    for r in cells:
        v = r.get("value") if r else None
        if r is None or not isinstance(v, (int, float)) or isinstance(v, bool):
            out.append(r["display"] if r else None)
        elif r.get("dim") == "magnetic_moment" and isinstance(v, float) and abs(v) < MAGNETIZATION_NOISE:
            out.append("0")
        elif r["name"] == name and r["unit_text"] == first["unit_text"]:
            out.append(r["display"])
        else:
            v = units.between(v, (r["name"], r.get("unit")), to)
            mixed = mixed or v is None
            out.append(None if v is None else
                       display.format_value(v, first["precision"], units.display_decimals(name, first.get("unit"))))
    if mixed:
        out = [r and f"{r['display']} {r['unit_text']}".strip() for r in cells]
    return out, mixed


def _code_name(code) -> str:
    """A code's prose name: its registry entry's product name ("Quantum ESPRESSO", "LAMMPS"), its family for a
    product named by family and release ("CRYSTAL"); the name as stored for a code this install lacks."""
    from mace import codes
    try:
        e = codes.entry(code)
    except (codes.UnknownCode, codes.CodeUnavailable):
        return str(code or "")
    name = e.display_name          # a product named by its family and release ("CRYSTAL23"): the family
    return e.label if name.startswith(e.label) and name[len(e.label):].isdigit() else name


#: the longest label and unit of a row of compare_lines (its dot leader fills to 44 columns)
LABEL_WIDTH = 41


def _cell(v, width: int) -> str:
    """One value of compare_lines, ``width`` wide: a number is never cut (a longer one pushes the next column
    right); a text longer than the column is cut with "…"."""
    v = v if v not in (None, "") else DASH
    if len(v) >= width:
        try:
            float((v.split(" ")[0] if v.count(" ") == 1 else v).replace("−", "-"))      # "-0.25 Ha": a number too
        except ValueError:
            v = v[:width - 2] + "…"
    return v.ljust(width - 1) + " "


def compare_lines(doc: Dict[str, Any], width: int = 16) -> List[str]:
    """``compare``'s table as the terminal prints it: a legend naming each column ([1], [2], ...) by its whole id,
    code, type and method (an academic model's with its tag, as the GUI's column head), then the rows in columns
    ``width`` wide (``_cell``; "—" where a value is not shown; a row with no value in any column left out), then why
    energies are not shown (``energy_note``)."""
    out = [f"  [{k}] {c['calc_id']}  {c.get('code_name') or ''}  {c.get('type_label') or c['calc_type'] or ''}  "
           f"{c.get('method') or 'method not recorded'}".replace("    ", "  ") for k, c in enumerate(doc["calcs"], 1)]
    heads = "".join(f"[{k}]".ljust(width) for k in range(1, len(doc["calcs"]) + 1))
    out += ["", ("  " + " " * 44 + " " + heads).rstrip()]
    for r in doc["rows"]:
        if all(v in (None, "") for v in r["values"]):
            continue
        cells = "".join(_cell(v, width) for v in r["values"])
        unit = f" {r['unit_text']}" if r["unit_text"] else ""
        name = r["label_plain"]
        if len(name + unit) > LABEL_WIDTH:          # the label cut, its unit kept
            name = name[:LABEL_WIDTH - len(unit) - 1] + "…"
        out.append(f"  {leader(name + unit)} {cells.rstrip()}")
    if doc.get("energy_note"):
        out += ["", doc["energy_note"]]
    elif doc["reason"]:
        out += ["", f"{DASH} {doc['reason']}"]
    return out


# --- the run columns of a calculation ----------------------------------------------------------------------------

_RUN_COLS = ("code", "code_version", "method_json", "settings_json", "flags_json")


def run_columns(conn, calc_id: str) -> Optional[Dict[str, Any]]:
    """A calculation's code, code version, method, settings and flags columns (those an older database has, PRAGMA
    table_info): the run strip's record, as ``_calc_of`` reads it by path; None for an unknown calculation."""
    have = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
    cols = [c for c in _RUN_COLS if c in have]
    if not cols:
        return {} if conn.execute("SELECT 1 FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone() else None
    r = conn.execute(f"SELECT {', '.join(cols)} FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone()
    return dict(zip(cols, r)) if r else None


# --- the material's header words ----------------------------------------------------------------------------------

#: the dimensionality words of the UX contract (R7) by the database's word, which the tooltip names
DIMENSIONALITY_LABELS = {"CRYSTAL": "3D (bulk)", "SLAB": "2D (slab)", "POLYMER": "1D (polymer)",
                         "MOLECULE": "0D (molecule)"}
_GROUP_PREFIX = {"space": "SG", "layer": "LG", "rod": "RG", "point": "PG"}
_GROUP_WORD = {"space": "space group", "layer": "layer group", "rod": "rod group", "point": "point group"}


def dimensionality_label(word) -> str:
    """"3D (bulk)" for the database's "CRYSTAL", and so on; another word as it is."""
    return DIMENSIONALITY_LABELS.get(str(word or "").upper(), str(word or "") or DASH)


def _group_symbol(kind: str, number: int) -> Optional[str]:
    """The Hermann-Mauguin symbol of a space group, and of a layer or rod group with its lattice letter in lower
    case (the convention for subperiodic groups: p-6m2), from CRYSTAL's tables (CRYSTAL23 manual, appendix A)."""
    from mace.codes.crystal.d12 import d12_constants as C
    if kind == "space":
        return C.SPACEGROUP_SYMBOLS.get(number)
    table = {"layer": C.LAYER_GROUP_ROWS, "rod": C.ROD_GROUP_ROWS}.get(kind) or ()
    sym = next((r[1] for r in table if r[0] == number), None)
    return (sym[0].lower() + sym[1:]) if sym else None


def symmetry_text(sym: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    """``(text, tooltip)`` of ``materials.metadata_json.symmetry``: "SG 227 (Fd-3m)" for a 3D material, "LG 78
    (p-6m2)" for a 2D one, the rod or point group of a 1D or 0D one; "—" with the reason when no run stores it."""
    sym = sym if isinstance(sym, dict) else {}
    kind, number = sym.get("kind") or "space", sym.get("number")
    if number is None:
        return DASH, str(sym.get("reason") or f"no run of this material stores its {_GROUP_WORD.get(kind, 'group')}")
    try:
        symbol = _group_symbol(kind, int(number))
    except (TypeError, ValueError):
        symbol = None
    symbol = symbol or (str(sym["symbol"]).replace(" ", "") if sym.get("symbol") else None)
    text = f"{_GROUP_PREFIX.get(kind, 'SG')} {number}" + (f" ({symbol})" if symbol else "")
    return text, f"{_GROUP_WORD.get(kind, 'group')} {number}" + (f", from {sym['source']}" if sym.get("source") else "")


def hill(formula) -> Optional[str]:
    """A formula in Hill order (C, then H, then the other elements alphabetically; alphabetically without C):
    ``H4C3O3`` -> ``C3H4O3``; None for no formula (empty, "Unknown"); a text that is not a plain formula as it is."""
    import re
    text = str(formula or "").strip()
    if not text or text == "Unknown":
        return None
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", text)
    if "".join(a + b for a, b in parts) != text:
        return text
    counts: Dict[str, int] = {}
    for el, n in parts:
        counts[el] = counts.get(el, 0) + (int(n) if n else 1)
    first = (["C"] + (["H"] if "H" in counts else [])) if "C" in counts else []
    order = first + sorted(e for e in counts if e not in first)
    return "".join(e + (str(counts[e]) if counts[e] > 1 else "") for e in order)


# --- Key results --------------------------------------------------------------------------------------------------

#: the Material page's Key results (one rule for the page, the Materials view's columns and
#: ``mace database --action calculations --summary``): (family, the stored keys tried in order, the calculation
#: types that give it in order of preference, the dimensionalities it applies to). An energy is shown in eV.
KEY_RESULTS = (
    ("energy", ("total_energy_corrected_ev", "total_energy_ev"), ("OPT", "SP"), (3, 2, 1, 0)),
    # a path gap first; without a band run the single point's gap, else the optimization's (round 247 item 1)
    ("gap", ("band_fundamental_gap_ev", "band_gap"), ("BAND", "DOSS", "SP", "OPT"), (3, 2, 1)),
    ("direct_gap", ("band_direct_gap_ev", "direct_band_gap"), ("BAND",), (3, 2, 1)),
    ("fermi", ("fermi_energy_au",), ("SP", "OPT"), (3, 2, 1, 0)),
    ("homo_lumo_gap", ("orbitals_gap_ev", "band_gap"), ("ORBITALS", "SP", "OPT"), (0,)),
    ("a", ("primitive_a",), ("OPT", "SP"), (3, 2, 1)),
    ("b", ("primitive_b",), ("OPT", "SP"), (3, 2)),
    ("c", ("primitive_c",), ("OPT", "SP"), (3,)),
    ("volume", ("primitive_cell_volume",), ("OPT", "SP"), (3,)),
    ("area", ("primitive_cell_area",), ("OPT", "SP"), (2,)),
    ("length", ("primitive_cell_length",), ("OPT", "SP"), (1,)),
    ("density", ("density",), ("OPT", "SP"), (3,)),
    ("bulk_modulus", ("bulk_modulus_hill_gpa",), ("ELASTIC",), (3,)),
    ("eos_bulk_modulus", ("eos_bulk_modulus_gpa",), ("EOS",), (3,)),
    ("shear_modulus", ("shear_modulus_hill_gpa",), ("ELASTIC",), (3,)),
    ("youngs_modulus", ("youngs_modulus_gpa",), ("ELASTIC",), (3,)),
    ("zpe", ("zero_point_energy_ev",), ("FREQ",), (3, 2, 1, 0)),
    ("gibbs", ("gibbs_free_energy_ev",), ("FREQ",), (3, 2, 1, 0)),
    ("eps_inf", ("dielectric_constant_electronic",), ("CPHF", "FREQ"), (3, 2, 1, 0)),
    ("m_e", ("effective_mass_electron_mc",), ("BAND",), (3, 2, 1)),
    ("m_h", ("effective_mass_hole_mc",), ("BAND",), (3, 2, 1)),
    # a slab's or chain's power factor is per a nominal length (transport_note): a bulk crystal's only
    ("pf_max", ("transport_power_factor_max_avg",), ("TRANSPORT",), (3,)),
    ("zte_max", ("transport_zt_electronic_max_avg",), ("TRANSPORT",), (3, 2, 1)),
    ("qha_alpha", ("qha_thermal_expansion_298k_per_k",), ("QHA",), (3, 2, 1)),
    ("qha_bulk", ("qha_bulk_modulus_298k_gpa",), ("QHA",), (3, 2, 1)),
)
_DIM_NUMBER = {"CRYSTAL": 3, "SLAB": 2, "POLYMER": 1, "MOLECULE": 0}
#: keys stored in Hartree whose Key result is shown in eV (as the "_ev" twin: its label and unit)
_IN_EV = {"fermi_energy_au": "fermi_energy_ev"}
#: a FREQ run's temperature, named beside its thermodynamic values
_AT_T = {"gibbs": "thermodynamic_temperature_k"}
#: a Key result's own label where the stored key's names the way it was found (the gap along the band path)
_FAMILY_LABELS = {"gap": "Band gap", "direct_gap": "Direct gap"}
#: a Key result's own label where its family takes a key another family labels too (a molecule's ``band_gap``);
#: kept apart from ``_FAMILY_LABELS``, which also says whether a family is one quantity (``view_columns``)
_KEY_LABELS = {"homo_lumo_gap": "HOMO–LUMO gap"}
#: the note of a gap no band path gives: the k mesh it is from (a properties run's own: ``band_gap_mesh_note``)
_SCF_MESH, _SCF_TYPES, _MESH_NOTE = "SCF mesh", ("SP", "OPT"), "band_gap_mesh_note"
#: the Key results ``key_results`` takes from ``mace.properties.select`` (the FREQ families: a material can have a
#: plain and a dispersion FREQ run); the others keep the walker below until the Database views' rule takes them all
SELECTED_FAMILIES = ("zpe", "gibbs")


def view_columns() -> Dict[str, Tuple[str, bool]]:
    """Each stored key of a Key result -> (its family, whether the key's column holds the family's cell whichever of
    the family's keys the cell is of): the export columns, filter names and analysis readers that take the Database
    view's cell (ruling 14a; ``mace.properties.select.view_cell``). A family with its own label (``_FAMILY_LABELS``:
    a gap found along the band path or at the SCF's k points) is one quantity under two keys; in any other family
    (``energy``: the corrected and the uncorrected total energy are two quantities) a key's column holds the cell
    only when it is that key's. A key in two families (``band_gap``: a crystal's gap, a molecule's HOMO–LUMO gap)
    keeps its first."""
    out: Dict[str, Tuple[str, bool]] = {}
    for f, ks, _t, _d in KEY_RESULTS:
        for k in ks:
            out.setdefault(k, (f, f in _FAMILY_LABELS))
    return out


def _completed(c) -> bool:
    return str(c.get("status") or "").lower() == "completed"


#: a method class's level for the primary method: ``mace.core.methods.PRIMARY_LEVELS``, beside the method tiers
from mace.core.methods import PRIMARY_LEVELS as METHOD_LEVELS  # noqa: E402
_CODE_CLASSES: Dict[str, Tuple[str, ...]] = {}


def _code_classes(code) -> Tuple[str, ...]:
    """The method classes a code's capability record supports (``method_classes``); () for a code this install
    cannot load."""
    from mace import codes
    name = code or codes.code_or_default(None)
    if name not in _CODE_CLASSES:
        try:
            caps = codes.get(name).capabilities
            _CODE_CLASSES[name] = tuple(k for k, v in caps.method_classes.items() if v and v[0] == "supported")
        except (codes.UnknownCode, codes.CodeUnavailable):
            _CODE_CLASSES[name] = ()
    return _CODE_CLASSES[name]


def method_level(c: Dict[str, Any]) -> int:
    """A calculation's method level (``METHOD_LEVELS``): its recorded method class when its code's capability
    record supports that class, else the highest class the record supports; never read from a code's name."""
    classes = _code_classes(c.get("code"))
    cls = c.get("method_class")
    if cls and (cls in classes or not classes):
        return METHOD_LEVELS.get(cls, 0)
    return max((METHOD_LEVELS.get(k, 0) for k in classes), default=0)


def primary_method(calcs: Sequence[Dict[str, Any]]) -> Optional[str]:
    """The material's primary method (``calcs`` oldest first, as ``calculations`` gives them): among its finished
    calculations that record a method, those of the highest method level (``method_level``: an electronic-structure
    method above a force field); of these, the method whose record has the higher rung (``method_rung``: hybrid
    above meta-GGA, GGA and LDA, a record without one lowest), then more finished runs, then the newest OPT, then
    the newest run (DBV-SPEC §4.2 step 2; a setting to choose it arrives with DBV-1a). A machine-learned pre-screen
    (``mace.core.screen_rows``) or a displaced supercell (``mace.core.displaced_rows``) never gives the primary
    method."""
    from mace.core import displaced_rows
    from mace.core.methods import RUNGS
    done = [c for c in displaced_rows.own_runs(calcs) if _completed(c) and c.get("method")]
    if not done:
        return None
    top = max(method_level(c) for c in done)
    rank: Dict[str, List[int]] = {}                   # method -> [rung, finished runs, newest OPT, newest run]
    for i, c in enumerate(done):
        if method_level(c) == top:
            r = rank.setdefault(c["method"], [-1, 0, -1, -1])
            r[0] = max(r[0], RUNGS.index(c["method_rung"]) if c.get("method_rung") in RUNGS else -1)
            r[1] += 1
            r[2] = i if c["calc_type"] == "OPT" else r[2]
            r[3] = i
    return max(rank, key=rank.__getitem__)


#: the Key results of a FREQ run's thermochemistry, marked when the run is nonstationary (F456-196)
_FREQ_NOTED = ("zpe", "gibbs")


def _freq_note(conn, calc_id: str) -> Optional[str]:
    """The sentence every plot of a nonstationary FREQ run carries (``mace.workflow.status.plot_note``, the one reader
    of the flag: the hand-off record beside the output, else the run's row), for its thermochemistry; None for any
    other run."""
    got = conn.execute("SELECT output_file FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone()
    if not got or not got[0]:
        return None
    db = next((r[2] for r in conn.execute("PRAGMA database_list") if r[1] == "main"), None) or None
    out = Path(got[0])
    if not out.is_absolute():
        if not db:
            return None
        out = Path(db).parent / out
    from mace.workflow.status import plot_note
    return plot_note(out, db or "none")


def key_results(conn, material_id: str, families: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """The material's headline values: for each Key result the newest finished calculation of the material's primary
    method (``primary_method``) that stores it, then the same for each other method (rows with ``primary`` False,
    never mixed into the primary method's values). Each row: ``family``, ``key`` (the stored name), ``value`` (in
    the unit ``unit_text`` names), ``label``, ``label_plain``, ``display``, ``unit_text``, ``note``, the source
    ``calc_id``, ``calc_type``, ``type_label``, ``method``, ``completed_at``, ``primary``. A value no calculation
    stores is left out; a machine-learned pre-screen's values and a displaced supercell's are not Key results (their
    rows are listed, never counted). The FREQ families
    (``SELECTED_FAMILIES``) come from ``mace.properties.select``: the dispersion run before the plain run."""
    from mace.constants import HARTREE_TO_EV
    from mace.core import displaced_rows
    calcs = displaced_rows.own_runs(calculations(conn, material_id))          # oldest first
    done = [c for c in calcs if _completed(c)]
    got = conn.execute("SELECT dimensionality FROM materials WHERE material_id = ?", (material_id,)).fetchone()
    dim_word = got[0] if got else None
    dim = _DIM_NUMBER.get(str(dim_word or "").upper(), 3)
    primary = primary_method(calcs)
    methods = [primary] + [m for m in dict.fromkeys(c.get("method") for c in reversed(done)) if m != primary]
    keys = sorted({k for _f, ks, _t, _d in KEY_RESULTS for k in ks} | set(_AT_T.values()) | {_MESH_NOTE})
    # the families a FREQ type can give from several runs: picked by the one rule (mace.properties.select: the
    # dispersion run first), never by which run ended last
    wanted = [f for f in SELECTED_FAMILIES if families is None or f in families]
    picked: Dict[Tuple[Any, str], Dict[str, Any]] = {}
    if wanted:
        from mace.properties import select
        for method in methods:
            for f, cell in select.material_values(conn, wanted, [material_id], method=method).get(
                    material_id, {}).items():
                picked[(method, f)] = cell
    stored: Dict[Tuple[str, str], Tuple[Any, Any, Any]] = {}
    for cid, name, value, text, unit in conn.execute(
            f"SELECT calc_id, property_name, property_value, property_value_text, property_unit FROM properties "
            f"WHERE material_id = ? AND property_name IN ({','.join('?' * len(keys))})", (material_id, *keys)):
        stored[(cid, name)] = (value, text, unit)
    out = []
    for method in methods:
        for family, names, types, dims in KEY_RESULTS:
            if dim not in dims or (families is not None and family not in families):
                continue
            found = None
            if family in SELECTED_FAMILIES:
                cell = picked.get((method, family))
                c = next((x for x in done if cell and x["calc_id"] == cell["calc_id"]), None)
                found = (c, cell["key"]) if c is not None and (c["calc_id"], cell["key"]) in stored else None
                types = ()
            for t in types:
                for c in reversed(done):
                    if c["calc_type"] != t or c.get("method") != method:
                        continue
                    name = next((n for n in names if (c["calc_id"], n) in stored), None)
                    if name is not None:
                        found = (c, name)
                        break
                if found:
                    break
            if not found:
                continue
            c, name = found
            value, text, unit = stored[(c["calc_id"], name)]
            src = {"calc_id": c["calc_id"], "material_id": material_id, "calc_type": c["calc_type"],
                   "output_file": c.get("file"), "code": c.get("code")}
            if name in _IN_EV and isinstance(value, (int, float)):
                value *= HARTREE_TO_EV
                shown = row(_IN_EV[name], value, None, "eV", None, None, None, src, False, None,
                            dimensionality=dim_word)
            else:
                shown = row(name, value, text, unit, None, None, None, src, False, None, dimensionality=dim_word)
            note = None
            if family in _AT_T and (c["calc_id"], _AT_T[family]) in stored:
                t_k = stored[(c["calc_id"], _AT_T[family])][0]
                note = f"at {t_k:g} K" if isinstance(t_k, (int, float)) else None
            if family in SELECTED_FAMILIES and picked[(method, family)].get("note"):
                note = "; ".join(x for x in (note, picked[(method, family)]["note"]) if x)
            if family in _FREQ_NOTED:
                note = "; ".join(x for x in (note, _freq_note(conn, c["calc_id"])) if x)
            if family == "gap" and name == "band_gap":        # the k mesh of a gap no band path gives
                mesh = stored.get((c["calc_id"], _MESH_NOTE))
                note = (mesh[1] or mesh[0]) if mesh else (_SCF_MESH if c["calc_type"] in _SCF_TYPES else None)
            own = _FAMILY_LABELS.get(family) or _KEY_LABELS.get(family)
            out.append({"family": family, "key": name, "value": value, "label": own or shown["label"],
                        "label_plain": own or shown["label_plain"], "display": shown["display"],
                        "unit_text": shown["unit_text"], "note": note, "calc_id": c["calc_id"],
                        "calc_type": c["calc_type"], "type_label": c["type_label"], "method": method,
                        "method_name": c.get("method_name"), "academic": c.get("academic"),
                        "completed_at": c["completed_at"], "primary": method == primary})
    return {"material_id": material_id, "method": primary, "rows": out}


def key_lines(doc: Dict[str, Any]) -> List[str]:
    """``key_results`` as ``mace database --action calculations --summary`` prints it: one line per value with its
    source calculation; the other methods' values under their own heading."""
    out: List[str] = []
    heading = None
    for r in doc["rows"]:
        title = (f"Key results ({r['method'] or 'method not recorded'})" if r["primary"]
                 else f"Other method: {r['method'] or 'not recorded'}")
        if title != heading:
            heading = title
            out += ["", title]
        unit = f" {r['unit_text']}" if r["unit_text"] else ""
        note = f" ({r['note']})" if r.get("note") else ""
        out.append(f"  {leader(r['label_plain'])} {r['display']}{unit}{note}   {r['type_label']}  {r['calc_id']}")
    return out


# --- Magnetic orderings -------------------------------------------------------------------------------------------

#: orderings within this many meV per formula unit of the lowest are near-degenerate: "within 5 meV of the lowest"
#: on the card, a warning when ``--select lowest`` takes the single lowest (MAG-SPEC §11.4); energy differences
#: between cells of different size carry about that much k-mesh noise
NEAR_MEV = 5.0
#: the calculation types whose energies the orderings card compares (SP with SP, OPT with OPT)
ORDERING_TYPES = ("SP", "OPT")
#: two runs of a group whose k-point densities differ by more than this fraction turn the first line into a warning
KMESH_SPREAD = 0.10
#: the lines under every orderings table (MAG-SPEC §7.4)
ORDERING_LINES = ("Energies are compared per formula unit between cells of different size and symmetry; differences "
                  "of a few meV can come from the k-point meshes.",
                  "The lowest listed ordering is the lowest of those run, not necessarily the ground state.")
#: the stored rows that make a run one of the orderings card's: a run of a magnetic study, or one with a state
_ORDERING_KEYS = ("magnetic_ordering_id", "magnetic_state_reached")
_PERIODIC = {"SLAB": 2, "POLYMER": 1, "MOLECULE": 0}


def _numerical(props: Dict[str, Any], own: Dict[str, Any], method_json) -> List[Tuple[str, Any]]:
    """The numerical settings two runs must share for their energies to be compared, as ``[(label, value)]``; None:
    not stored for this run. Which settings a run has follows its basis, as its method record and run record give
    it: a plane-wave run (a pseudopotential family in its run record) the stored cutoffs (``qe_ecutwfc_ry``,
    ``qe_ecutrho_ry``); a run in a Gaussian basis (the method's ``basis``) the stored TOLINTEG (``scf_tolinteg``) and
    its DFT grid (not stored); either its smearing as its run record's options set it (on, kind, width; the small
    smearing a spin-polarized moment floats with belongs to the spin setting, which the comparison leaves out,
    MAG-SPEC §7.4)."""
    try:
        m = json.loads(method_json) if method_json else {}
    except ValueError:
        m = {}
    opts = own.get("options") if isinstance(own.get("options"), dict) else None
    smear = None
    if opts is not None:
        val = lambda k: (opts.get(k) or {}).get("value")          # noqa: E731
        smear = (True, val("qe.smearing") or "gaussian", val("scf.smearing_width")) if val("scf.smearing") \
            else (False,)
    out: List[Tuple[str, Any]] = []
    if isinstance(own.get("pseudo"), dict):
        out += [("ecutwfc", props.get("qe_ecutwfc_ry")), ("ecutrho", props.get("qe_ecutrho_ry"))]
    if isinstance(m, dict) and m.get("basis"):
        out += [("TOLINTEG", props.get("scf_tolinteg")), ("DFT grid", None)]
    if out:
        out.append(("smearing", smear))
    return out


def _setting_text(label: str, value) -> str:
    """One numerical setting as a table's heading names it: "ecutwfc 60 Ry", "TOLINTEG 8 8 8 9 24"."""
    from mace.properties import display
    if label in ("ecutwfc", "ecutrho") and isinstance(value, (int, float)):
        return f"{label} {display.format_value(float(value), 4)} Ry"
    if isinstance(value, tuple):
        if not value[0]:
            return f"{label} off"
        width = f" {display.format_value(float(value[2]), 4)} eV" if isinstance(value[2], (int, float)) else ""
        return f"{label} {value[1]}{width}"
    return f"{label} {value}"


def _db_dir(conn) -> Optional[Path]:
    for _seq, name, f in conn.execute("PRAGMA database_list"):
        if name == "main" and f:
            return Path(f).parent
    return None


def _on_disk(path, base: Optional[Path]) -> Optional[Path]:
    if not path:
        return None
    p = Path(str(path))
    if not p.is_absolute() and base is not None:
        p = base / p
    from mace.utils.recorded_files import may_open
    return p if may_open(p) and p.is_file() else None


def _study_entry(c: Dict[str, Any], base: Optional[Path]) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """(study, ordering) of a run's input as ``mace.magnetic.study.find`` reads them (its description and its
    symmetry for the card); None when the input is not on disk or no study lists it."""
    from mace.magnetic import study
    inp = _on_disk(c.get("input_file"), base)
    if inp is None:
        out = _on_disk(c.get("output_file"), base)
        if out is not None:
            from mace.properties.defs.magnetic_order import input_beside
            inp = input_beside(out)
    return study.find(inp) if inp is not None else None


def _kdensity(props: Dict[str, Any], axes: int) -> Optional[float]:
    """A run's k-point density as a length (Å): the k points of its stored mesh (``qe_kpoint_grid``, else the
    Monkhorst-Pack shrinks ``scf_shrink_k1``-``k3``) times the size of its cell along the periodic axes (the volume, the area, the length),
    to the power one over the number of those axes; the mesh's divisions times the cell's lengths for a cubic cell,
    and comparable between cells of different shape. None without the mesh or the cell."""
    import math
    if props.get("qe_kpoint_grid") is not None:
        try:
            grid = [int(x) for x in str(props.get("qe_kpoint_grid") or "").split()[:3]]
        except ValueError:
            return None
    else:
        grid = [props.get(f"scf_shrink_k{i}") for i in (1, 2, 3)]
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0      # noqa: E731
    if len(grid) < axes or axes < 1 or not all(num(n) for n in grid[:axes]):
        return None
    a, b, gamma = props.get("primitive_a"), props.get("primitive_b"), props.get("primitive_gamma")
    size = {3: props.get("primitive_cell_volume"), 1: a,
            2: a * b * math.sin(math.radians(gamma)) if all(num(x) for x in (a, b, gamma)) else None}.get(axes)
    if not num(size):
        return None
    n = 1.0
    for x in grid[:axes]:
        n *= float(x)
    return (n * float(size)) ** (1.0 / axes)


def _symmetry_cell(props: Dict[str, Any], found) -> str:
    """"R-3m (166) · without moments: Fm-3m (225)" from the run's stored groups; without a stored space group (a
    slab) the ordering's own symmetry from its study, "6 of 12 operations" (of the ferromagnetic entry's, which
    keeps every operation of the structure), else the stored layer group."""
    def sg(n):
        n = int(n)
        sym = _group_symbol("space", n)
        return f"{sym} ({n})" if sym else f"SG {n}"
    num, without = props.get("space_group_number"), props.get("magnetic_space_group_without_moments")
    if isinstance(num, (int, float)):
        text = sg(num)
        if isinstance(without, (int, float)) and int(without) != int(num):
            text += f" · without moments: {sg(without)}"
        return text
    if found is not None:
        st, o = found
        ops = (o.get("symmetry") or {}).get("operations")
        entries = [e for e in st.get("orderings", []) if (e.get("symmetry") or {}).get("operations")]
        fm = next((e for e in entries if e.get("class") == "ferromagnetic"), None)
        total = (fm or max(entries, key=lambda e: e["symmetry"]["operations"], default={})).get("symmetry", {}).get(
            "operations")
        if ops:
            return f"{ops} of {total} operations" if total else f"{ops} operations"
    lg = props.get("layer_group_number")
    if isinstance(lg, (int, float)):
        return symmetry_text({"kind": "layer", "number": int(lg)})[0]
    return DASH


def _changed_text(details: Dict[str, Any], state) -> str:
    """"Changed: 1 of 2 sites flipped, ended ferromagnetic" (sites that lost their moment said so)."""
    intended = details.get("intended") or []
    reached = details.get("reached") or []
    n = sum(1 for s in intended if s)
    changed = [int(i) for i in details.get("changed_sites") or []]
    lost = [i for i in changed if 0 < i <= len(reached) and not reached[i - 1]]
    flipped = [i for i in changed if i not in lost]
    parts = []
    if flipped:
        parts.append(f"{len(flipped)} of {n} sites flipped")
    if lost:
        parts.append(f"{len(lost)} of {n} sites lost their moment" if not flipped else
                     f"{len(lost)} lost {'its' if len(lost) == 1 else 'their'} moment")
    return "Changed: " + (" and ".join(parts) if parts else "the order set was not kept") + f", ended {state}"


def orderings(conn, material_id: str) -> Dict[str, Any]:
    """The material's "Magnetic orderings" (MAG-SPEC §7.4; the Material page's card, ``mace database --action
    orderings`` and MCP's material answer): ``{"material_id", "near_mev", "groups", "ended"}``, and
    ``workflow_choice`` (``_workflow_choices``) for a material whose orderings a workflow chose among.

    The runs are the material's finished SP and OPT runs of a magnetic study (the stored ordering id: an ordering's
    first run, the nonmagnetic one and every follow-up that carries its pointer) or with a stored state reached.
    Energies are compared only within a **group**: one code, one method fingerprint (and pseudopotential family),
    equal numerical settings (``_numerical``) and one calculation type; a group with fewer than two runs is not
    shown, and within one the newest run per ordering (its id, else the reached signs) is kept. Each group:
    ``caption`` (code · method · family · type, with what tells it apart from another group of the same caption),
    ``rows`` by ΔE (meV per formula unit against the lowest; the stored E − E(FM) beside it), ``lines`` (the two
    lines of ``ORDERING_LINES``, the first a warning when the k-point densities differ by more than
    ``KMESH_SPREAD``; "Not checked: …" for a setting no run stores), ``compare`` (its first 6 runs). A run that did
    not keep its order is labeled by what it counts as (``mace.magnetic.states.counts_as``). ``ended``: the study
    runs that did not finish. Every stored value is shown through ``row`` (``mace.properties.display``)."""
    from mace.core.displaced_rows import is_displaced
    from mace.magnetic import states
    from mace.properties import display, registry, units
    marked = {r[0] for r in conn.execute(
        f"SELECT DISTINCT calc_id FROM properties WHERE material_id = ? AND property_name IN "
        f"({','.join('?' * len(_ORDERING_KEYS))})", (material_id, *_ORDERING_KEYS))}
    if not marked:                                              # most materials: one query and an empty answer
        return {"material_id": material_id, "near_mev": NEAR_MEV, "groups": [], "ended": []}
    calcs = calculations(conn, material_id)                      # oldest first
    got = conn.execute("SELECT dimensionality FROM materials WHERE material_id = ?", (material_id,)).fetchone()
    axes = _PERIODIC.get(str((got[0] if got else None) or "").upper(), 3)
    extra = {r[0]: {"settings": _settings(r[1]), "input_file": r[2], "output_file": r[3], "method_json": r[4]}
             for r in conn.execute("SELECT calc_id, settings_json, input_file, output_file, method_json FROM "
                                   "calculations WHERE material_id = ?", (material_id,))}
    base = _db_dir(conn)
    ended = []
    for c in calcs:
        mag = extra[c["calc_id"]]["settings"].get("magnetic")
        if not _completed(c) and (c["calc_id"] in marked or isinstance(mag, dict)):
            ended.append({"calc_id": c["calc_id"], "ordering": (mag or {}).get("id") if isinstance(mag, dict)
                          else None, "status": c["status"], "calc_type": c["calc_type"]})
    groups: Dict[Tuple, Dict[str, Any]] = {}
    for c in calcs:
        if not _completed(c) or c["calc_id"] not in marked or c["calc_type"] not in ORDERING_TYPES or is_displaced(c):
            continue
        props = registry.stored_values(conn, c["calc_id"])
        own = extra[c["calc_id"]]["settings"]
        pseudo = own.get("pseudo") if isinstance(own.get("pseudo"), dict) else {}
        nums = _numerical(props, own, extra[c["calc_id"]]["method_json"])
        key = (c.get("code"), c.get("method_fingerprint"), pseudo.get("family"), c["calc_type"],
               tuple(v for _l, v in nums))
        g = groups.setdefault(key, {"code": c.get("code"), "method": c.get("method"), "pseudo": pseudo.get("label")
                                    or pseudo.get("family"), "calc_type": c["calc_type"], "nums": nums, "by": {}})
        oid = props.get("magnetic_ordering_id")
        if oid is None:
            sites = props.get("magnetic_site_moments") or []
            oid_key = ("hand", tuple(states._sign(float(s.get("moment") or 0.0), states.MAGNETIC_SPIN_THRESHOLD)
                                     for s in sites if isinstance(s, dict)))
        else:
            oid_key = ("id", str(oid))
        g["by"][oid_key] = (c, props, {**c, **extra[c["calc_id"]]})       # the newest per ordering
    shown = [g for g in groups.values() if len(g["by"]) >= 2]
    out_groups = []
    for g in shown:
        runs = []
        for (kind, oid), (c, props, cx) in g["by"].items():
            energy = next((props[k] for k in ("total_energy_corrected_ev", "total_energy_ev")
                           if isinstance(props.get(k), (int, float))), None)
            z = units.counts(props).get("formula_units")
            runs.append({"c": c, "props": props, "cx": cx, "ordering": oid if kind == "id" else None,
                         "per_fu": energy / z if energy is not None and z else None, "z": z})
        ranked = [r for r in runs if r["per_fu"] is not None]
        if len(ranked) < 2:
            continue
        low = min(r["per_fu"] for r in ranked)
        for r in ranked:
            r["de"] = (r["per_fu"] - low) * 1000.0
        ranked.sort(key=lambda r: ordering_rank(r["de"], r["ordering"], r["c"]["calc_id"]))
        # what each run counts as among the group's runs (one rule: mace.magnetic.states.counts_as)
        cand = []
        for r in ranked:
            p, d = r["props"], r["props"].get("magnetic_order_details") or {}
            d = d if isinstance(d, dict) else {}
            r["details"] = d
            cand.append({"id": r["ordering"], "order": p.get("magnetic_order_intended"), "status": "completed",
                         "kept": p.get("magnetic_order_kept"), "state": p.get("magnetic_state_reached"),
                         "intended": d.get("intended"), "reached": d.get("reached"), "multiple": d.get("multiple"),
                         "fingerprint": d.get("fingerprint"), "calc_id": r["c"]["calc_id"]})
        rows_out = []
        dens = []
        for i, (r, run) in enumerate(zip(ranked, cand)):
            c, p, d = r["c"], r["props"], r["details"]
            src = {"calc_id": c["calc_id"], "material_id": material_id, "calc_type": c["calc_type"], "code": c.get("code")}

            def shown_value(name):
                if p.get(name) is None:
                    return None
                stored = conn.execute("SELECT property_value, property_value_text, property_unit FROM properties "
                                      "WHERE calc_id = ? AND property_name = ?", (c["calc_id"], name)).fetchone()
                return row(name, *stored, None, None, None, src, False, None)["display"] if stored else None
            found = _study_entry(r["cx"], base)
            counted = states.counts_as(run, cand) if run["id"] is not None else None
            kept = p.get("magnetic_order_kept")
            same_as = counted["as"] if counted and counted["kind"] == "duplicate" else None
            if kept is True:
                kept_text = "Yes"
            elif kept is False:
                kept_text = _changed_text(d, p.get("magnetic_state_reached"))
                if same_as:
                    kept_text += f"; same state as {same_as}"
            else:
                kept_text = DASH
            weak = None
            if d.get("weak_sites") and isinstance(d.get("weakest"), (int, float)):
                weak = f"weak ({display.format_value(float(d['weakest']), 3)} μB)"
            total = p.get("magnetic_total_moment_mub")
            net = None
            if isinstance(total, (int, float)) and r["z"]:
                v = float(total) / r["z"]
                v = round(v, 3)                 # the moment's precision (3, MAG-SPEC §7.3): -0.0001 is 0
                net = "0" if v == 0 else display.format_value(v, display.describe("magnetic_total_moment_mub")[
                    "precision"])
            k = _kdensity(p, axes)
            dens.append(k)
            near = i > 0 and r["de"] <= NEAR_MEV + 1e-9
            oid = r["ordering"]
            rows_out.append({
                "calc_id": c["calc_id"], "ordering": oid,
                "label": "Nonmagnetic" if oid == "NM" else (oid or "typed by hand"),
                "title": (found[1].get("description") if found else None) or None,
                "set": p.get("magnetic_order_intended") or DASH,
                "de_mev": r["de"], "de": "0 (lowest)" if i == 0 else display.format_value(r["de"], 4),
                "lowest": i == 0, "near": near, "near_text": f"within {NEAR_MEV:g} meV of the lowest" if near else None,
                "e_vs_fm_mev": p.get("magnetic_energy_vs_fm_mev"), "e_vs_fm": shown_value("magnetic_energy_vs_fm_mev")
                or DASH,
                "state": shown_value("magnetic_state_reached") or DASH, "kept": kept, "kept_text": kept_text,
                "changed": kept is False, "same_as": same_as, "counts_as": counted, "weak": weak,
                "net": net or DASH, "max_site": shown_value("magnetic_max_site_moment_mub") or DASH,
                "symmetry": _symmetry_cell(p, found),
                "cell": f"{d['multiple']}×" if isinstance(d.get("multiple"), int) else DASH,
                "type_label": c["type_label"], "calc_type": c["calc_type"], "completed_at": c["completed_at"],
                "energy_per_fu_ev": r["per_fu"], "formula_units": r["z"], "kpoint_density": k,
                "intended": d.get("intended"), "reached": d.get("reached"),
                "elements": [str(x.get("element")) for x in p.get("magnetic_site_moments") or [] if isinstance(x, dict)]
                or None})
        lines = list(ORDERING_LINES)
        known = [(x, rr["label"]) for x, rr in zip(dens, rows_out) if x]
        warning = False
        if len(known) >= 2:
            lo, hi = min(known), max(known)
            spread = hi[0] / lo[0] - 1.0
            if spread > KMESH_SPREAD:
                warning = True
                lines[0] = (f"Warning: {ORDERING_LINES[0]} {lo[1]} and {hi[1]} differ in k-point density by "
                            f"{spread * 100:.0f} %.")
        unchecked = [label for label, v in g["nums"] if v is None]
        if len(known) < len(rows_out):
            unchecked.append("k-point density")
        if unchecked:
            lines.append("Not checked: " + ", ".join(unchecked) + " (not stored for these runs).")
        code_name = _code_name(g["code"])
        caption = " · ".join(x for x in (code_name, g["method"] or "method not recorded", g["pseudo"],
                                          g["calc_type"]) if x)
        out_groups.append({"caption": caption, "code": g["code"], "code_name": code_name, "method": g["method"],
                           "pseudo": g["pseudo"], "calc_type": g["calc_type"],
                           "settings": {label: (None if v is None else _setting_text(label, v)) for label, v in g["nums"]},
                           "not_checked": unchecked, "rows": rows_out, "lowest": rows_out[0]["calc_id"],
                           "lines": lines, "warning": warning, "compare": [x["calc_id"] for x in rows_out][:6]})
    # a caption two groups share is told apart by the settings that differ between them
    for grp in out_groups:
        twins = [o for o in out_groups if o is not grp and o["caption"] == grp["caption"]]
        if twins:
            differ = [lab for lab, txt in grp["settings"].items() if txt and any(o["settings"].get(lab) != txt for o in twins)]
            grp["heading"] = grp["caption"] + "".join(f" · {grp['settings'][lab]}" for lab in differ)
    for grp in out_groups:
        grp["caption"] = grp.pop("heading", grp["caption"])
    out_groups.sort(key=lambda o: (ORDERING_TYPES.index(o["calc_type"]), o["code_name"], o["caption"]))
    out = {"material_id": material_id, "near_mev": NEAR_MEV, "groups": out_groups, "ended": ended}
    chose = _workflow_choices(material_id, calcs, extra, base)
    if chose:
        out["workflow_choice"] = chose
    return out


#: what a workflow's automatic choice among the orderings (MAG-SPEC §12.4) says when every ordering ended nonmagnetic
ALL_ENDED_NONMAGNETIC = "every ordering ended nonmagnetic"


def _workflow_label(base: Optional[Path], workflow_id: str) -> Optional[str]:
    """The label of the workflow ``workflow_id`` from its plan, found beside the database ``base`` holds (the
    folder's own, the workflow's context, its archive or its exported results); None when it is not found."""
    from mace.workflow import status
    for folder in (base, base.parent, base.parent.parent) if base is not None else ():
        plan = status.load_plan(folder, workflow_id)
        if plan is not None:
            return plan.get("label")
    return None


def _workflow_choices(material_id: str, calcs, extra, base: Optional[Path]) -> List[Dict[str, Any]]:
    """Each workflow that chose among the material's orderings (MAG-SPEC §12.4 "Where it is seen"), from the display
    copy on its screening rows (``settings_json.magnetic_choice``): ``{"workflow", "label", "chosen", "decided",
    "warning", "line"}``; ``line`` "Workflow <label> continued with AFM-2." and ``warning`` the decision's warning
    sentence, read from the decision file beside the study when it is on disk."""
    from mace.magnetic import choice
    seen: Dict[str, Dict[str, Any]] = {}
    for c in calcs:
        own = extra[c["calc_id"]]["settings"]
        copy, wid = own.get("magnetic_choice"), own.get("workflow_id")
        if not isinstance(copy, dict) or not wid or wid in seen:
            continue
        inp = _on_disk(extra[c["calc_id"]]["input_file"], base)
        decision = choice.load(choice.folder_of({"input_file": str(inp), "material_id": material_id})) if inp else None
        decision = decision if (decision or {}).get("workflow_id") in (None, wid) else None
        chosen = [str(x) for x in copy.get("chosen") or []]
        label = _workflow_label(base, wid)
        warning = (decision or {}).get("warning")
        if chosen == ["NM"]:
            said = "continued without spin" + (f": {ALL_ENDED_NONMAGNETIC}" if warning == ALL_ENDED_NONMAGNETIC else "")
            warning = None if warning == ALL_ENDED_NONMAGNETIC else warning
        elif chosen:
            names = ["Nonmagnetic" if x == "NM" else x for x in chosen]
            said = "continued with " + (names[0] if len(names) == 1 else ", ".join(names[:-1]) + f" and {names[-1]}")
        else:
            reason = (decision or {}).get("reason")
            said = "did not continue with any ordering" + (f": {reason}" if reason else "")
        seen[wid] = {"workflow": wid, "label": label, "chosen": chosen, "decided": copy.get("decided"),
                     "warning": f"Warning: {warning}." if warning else None,
                     "line": f"Workflow {label or wid} {said}."}
    return list(seen.values())


#: the columns of ``orderings_lines``: (heading, the row's key), in the order they give way to a narrow terminal
#: from the right (a column that does not fit is said on the line under the row)
ORDERING_COLUMNS = (("Ordering", "label"), ("Set", "set"), ("dE (meV/f.u.)", "de"), ("E-E(FM)", "e_vs_fm"),
                    ("Reached", "state"), ("Kept", "kept_short"), ("Net (muB/f.u.)", "net"),
                    ("Largest (muB)", "max_site"), ("Symmetry", "symmetry"), ("Cell", "cell"),
                    ("From", "calc_id"))


def ordering_cells(r: Dict[str, Any]) -> Dict[str, str]:
    """The text of each column of an orderings row, as the card and the command line both show it (the Kept cell of
    a changed run reads "Changed": its sentence goes under the row)."""
    return {**{k: str(r.get(k) if r.get(k) is not None else DASH) for _h, k in ORDERING_COLUMNS},
            "kept_short": "Changed" if r.get("changed") else str(r.get("kept_text") or DASH) +
            (f", {r['weak']}" if r.get("weak") else "")}


def orderings_lines(doc: Dict[str, Any], width: int = 120) -> List[str]:
    """``orderings`` as ``mace database --action orderings`` prints it within ``width`` columns: per group a heading
    ("Magnetic orderings of NiO (Quantum ESPRESSO, PBE, ..., SP):"), the columns that fit (``ORDERING_COLUMNS``,
    two spaces apart), then under each row what did not fit, its near-degenerate mark and its changed sentence;
    the group's lines last ("Note: ...", a warning as it is). No group: no line."""
    import textwrap
    out: List[str] = []
    for g in doc.get("groups") or []:
        if out:
            out.append("")
        out.append(f"Magnetic orderings of {doc['material_id']} ({g['caption'].replace(' · ', ', ')}):")
        cells = [ordering_cells(r) for r in g["rows"]]
        widths = [max([len(h)] + [len(c[k]) for c in cells]) for h, k in ORDERING_COLUMNS]
        shown, used = [], 2
        for i, w in enumerate(widths):
            if i < 2 or used + w + (2 if shown else 0) <= width:
                shown.append(i)
                used += w + (2 if len(shown) > 1 else 0)
            else:
                break
        out.append("  " + "  ".join(ORDERING_COLUMNS[i][0].ljust(widths[i]) for i in shown).rstrip())
        for r, c in zip(g["rows"], cells):
            out.append("  " + "  ".join(c[ORDERING_COLUMNS[i][1]].ljust(widths[i]) for i in shown).rstrip())
            more = [f"{h}: {c[k]}" for j, (h, k) in enumerate(ORDERING_COLUMNS) if j not in shown]
            under = ([r["near_text"]] if r.get("near") else []) + ([r["kept_text"]] if r.get("changed") else []) + \
                ([", ".join(more)] if more else [])
            for u in under:
                out += textwrap.wrap(u, width, initial_indent="      ", subsequent_indent="      ")
        for line in g["lines"]:
            text = line if line.startswith("Warning:") else "Note: " + line[0].lower() + line[1:]
            out += textwrap.wrap(text, width, subsequent_indent="  ")
    for w in (doc.get("workflow_choice") or []) if out else []:
        # a workflow that chose among these orderings: its line, then the decision's warning
        out.append("")
        for text in (w["line"], w.get("warning")):
            out += textwrap.wrap(text, width, subsequent_indent="  ") if text else []
    return out


#: the rules of ``select_orderings`` (``--select``): the lowest, the N lowest, every ordering within X meV per formula
#: unit of the lowest, every ordering
SELECT_RULES = ("lowest", "lowest:N", "within:X", "all")


def parse_select(rule: str) -> Tuple[str, Optional[float]]:
    """``("lowest" | "lowest" | "within" | "all", N or X)`` of a ``--select`` rule; ValueError with the sentence."""
    text = str(rule or "").strip()
    head, _, arg = text.partition(":")
    try:
        if head == "lowest" and not arg:
            return "lowest", 1
        if head == "lowest" and int(arg) >= 1:
            return "lowest", int(arg)
        if head == "within" and float(arg) >= 0:
            return "within", float(arg)
        if head == "all" and not arg:
            return "all", None
    except ValueError:
        pass
    raise ValueError(f"--select {text}: give lowest, lowest:N, within:X (meV per formula unit) or all")


def parse_code(code, also: Sequence[Any] = ()) -> Optional[str]:
    """The code a ``--code`` names, as ``mace.codes`` names it (lower case), or a code ``also`` lists (the codes of a
    material's tables); None when none is given; ValueError with the sentence for a name MACE does not know."""
    text = str(code or "").strip()
    if not text:
        return None
    name = text.lower()
    if name in {str(x or "").lower() for x in also}:
        return name
    from mace import codes
    try:
        codes.entry(name)
    except codes.UnknownCode:
        raise ValueError(f"--code {text}: not a code MACE knows ({', '.join(codes.names(include_dev=False))})") \
            from None
    return name


def _one_of(words: Sequence[str]) -> str:
    """"a or b", "a, b or c"."""
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + f" or {words[-1]}"


def _tables_text(groups: Sequence[Dict[str, Any]]) -> str:
    """"2 runs at CRYSTAL · PBESOL03C · SP and 2 at Quantum ESPRESSO · PBE · ... · SP"."""
    parts = [f"{len(g['rows'])} runs at {g['caption']}" if i == 0 else f"{len(g['rows'])} at {g['caption']}"
             for i, g in enumerate(groups)]
    return ", ".join(parts[:-1]) + f" and {parts[-1]}"


def code_choices(doc: Dict[str, Any], *, include_changed: bool = False) -> List[Dict[str, Any]]:
    """For a material whose tables are of more than one code, per code in the tables' order: ``{"code", "name",
    "choices"}``, ``choices`` being ``select_orderings(doc, "all", code=code)`` (what the card's "Continue With…"
    offers once that code is chosen); ``[]`` for a material of one code."""
    names: Dict[str, str] = {}
    for g in doc.get("groups") or []:
        names.setdefault(str(g.get("code") or ""), g.get("code_name") or _code_name(g.get("code")))
    if len(names) < 2:
        return []
    return [{"code": c, "name": n, "choices": select_orderings(doc, "all", include_changed=include_changed, code=c)}
            for c, n in names.items()]


def select_orderings(doc: Dict[str, Any], rule: str, *, include_changed: bool = False,
                     code: Optional[str] = None) -> Dict[str, Any]:
    """The orderings ``rule`` selects from a material's ``orderings`` answer (MAG-SPEC §11.4; the command line's
    ``--select``, the card's "Continue With…", MCP's ``selected`` and the engine's choice):
    ``{"material_id", "rule", "group", "selected": [{"calc_id", "ordering", "label", "de_mev", "kind", "signs"}],
    "lines", "warnings", "tables"}`` (``tables``: how many tables the material has).

    Only one group is ranked: a material whose runs form none or several is not selected from, and its line says
    why. Energies of different codes are never ranked against each other: ``code`` (``--code``, a name
    ``parse_code`` takes) keeps that code's tables, and when it leaves one, it is ranked and a line names it; without
    ``code`` a material whose tables are of several codes is not selected from and its line names the tables and the
    ``--code`` choices; a ``code`` none of its tables has is refused by name (``refused`` true). What a run counts
    as is ``mace.magnetic.states.counts_as``'s answer (on each row): a run that kept its order stands for itself; a
    duplicate of another listed ordering leaves that ordering standing with its own energy (the duplicate's is noted); a run that ended ferromagnetic or nonmagnetic with no such run is selectable
    under that label, its own ordering's file written; a run that ended in a pattern nobody set is not selected
    unless ``include_changed`` (then ``kind`` "changed" and its reached ``signs``). The single lowest is what
    ``lowest`` takes; a near-degenerate neighbor (``NEAR_MEV``) gives a ``Warning:`` line. Failed and running
    runs are named and left out. ``ordering`` is the id whose magnetic CIF stands for the selection."""
    kind, arg = parse_select(rule)
    mid = doc.get("material_id")
    out: Dict[str, Any] = {"material_id": mid, "rule": str(rule).strip(), "group": None, "selected": [],
                           "lines": [], "warnings": [], "tables": len(doc.get("groups") or [])}
    for e in doc.get("ended") or []:
        out["lines"].append(f"{mid}: {e.get('ordering') or e['calc_id']} {e.get('status') or 'did not finish'}: "
                            f"left out")
    groups = doc.get("groups") or []
    code = parse_code(code, [g.get("code") for g in groups])
    if not groups:
        out["lines"].append(f"{mid}: no two runs with magnetic results to compare: not selected")
        return out
    narrowed = False
    if code is not None:
        mine = [g for g in groups if str(g.get("code") or "").lower() == code]
        if not mine:
            out["refused"] = True
            out["lines"].append(f"{mid}: no table of {_code_name(code)} (--code {code}); its table"
                                f"{'s are' if len(groups) > 1 else ' is'} "
                                f"{' and '.join(g['caption'] for g in groups)}: not selected")
            return out
        narrowed = len(mine) < len(groups)
        groups = mine
    if len(groups) > 1:
        line = f"{mid}: {_tables_text(groups)}: not compared"
        names = list(dict.fromkeys(str(g.get("code") or "") for g in groups))
        if len(names) > 1:
            line += ("; runs of different codes are never ranked together: give "
                     f"{_one_of([f'--code {n}' for n in names])} to select from one code's table")
        out["lines"].append(line)
        return out
    g = groups[0]
    out["group"] = g["caption"]
    if code is not None:
        out["lines"].append(f"{mid}: ranked within {g['caption']} (--code {code})" +
                            ("; the runs of other codes are not ranked against it" if narrowed else ""))
    cands, notes = [], []
    for r in g["rows"]:
        c = r.get("counts_as") or {}
        what = c.get("kind")
        if r.get("ordering") is None:
            notes.append(f"{mid}: {r['label']} ({r['calc_id']}) belongs to no study: not selected")
        elif what == "itself":
            cands.append({"row": r, "ordering": r["ordering"], "label": r["ordering"], "kind": "itself"})
        elif what == "duplicate":
            # an ordering ranks at its own run's energy: the duplicate is named, never selected, never lends its
            # energy (MAG-SPEC §11.4: "that ordering stands with its own energy")
            own = next((x for x in g["rows"] if x.get("ordering") == c["as"]), None)
            if own is not None and r["de_mev"] < own["de_mev"]:
                notes.append(f"{mid}: {r['ordering']} reached the state of {c['as']} from another start at "
                             f"{_de_words(r['de_mev'])}, below {c['as']}'s own run at {_de_words(own['de_mev'])}: "
                             f"look at both; {c['as']} stands with its own run")
            else:
                notes.append(f"{mid}: {c['label']} ({_de_words(r['de_mev'])}): counted as {c['as']}, whose own run "
                             f"stands")
        elif what == "end_state" and c.get("as") in ("FM", "NM"):
            # "a run that ended ferromagnetic counts as the FM state and one that ended nonmagnetic as the NM state,
            # whatever its cell (... a duplicate of the study's FM or NM run when there is one, else selectable under
            # the label of what it reached, "AFM-1, ended nonmagnetic", its magnetic CIF being the ordering's own)"
            cands.append({"row": r, "ordering": r["ordering"], "label": c["label"], "kind": "end_state"})
        elif what == "end_state":
            notes.append(f"{mid}: {c['label']}, and {c['as']}'s own run did not keep it: not selected")
        elif what == "changed" and include_changed:
            cands.append({"row": r, "ordering": r["ordering"], "label": c["label"], "kind": "changed",
                          "signs": r.get("reached"), "elements": r.get("elements")})
        elif what == "changed":
            notes.append(f"{mid}: {c['label']}; not selected (--include-changed selects it)")
        else:
            notes.append(f"{mid}: {c.get('label') or r['label']}: not selected")
    if not cands:
        out["lines"] += notes + [f"{mid}: no ordering to select"]
        return out
    low = cands[0]["row"]["de_mev"]
    if g["rows"][0] is not cands[0]["row"]:
        first = g["rows"][0]
        why = (first.get("counts_as") or {}).get("label") or first["label"]
        notes.insert(0, f"{mid}: the lowest energy is {why}; not selected. Next: {cands[0]['label']}.")
    if kind == "lowest":
        picked = cands[:int(arg)]
    elif kind == "within":
        picked = [c for c in cands if c["row"]["de_mev"] - low <= float(arg) + 1e-9]
    else:
        picked = list(cands)
    near = [c for c in cands if c not in picked and c["row"]["de_mev"] - low <= NEAR_MEV + 1e-9]
    if near:
        names = [c["label"] for c in near]
        verb = "is" if len(names) == 1 else "are"
        out["warnings"].append(f"Warning: {mid}: {' and '.join(names)} {verb} within {NEAR_MEV:g} meV per formula unit "
                               f"of the lowest ({cands[0]['label']}); --select within:{NEAR_MEV:g} keeps "
                               f"{'both' if len(names) == 1 else 'them'}")
    out["lines"] += notes
    out["selected"] = [{"calc_id": c["row"]["calc_id"], "ordering": c["ordering"], "label": c["label"],
                        "de_mev": c["row"]["de_mev"], "kind": c["kind"], "signs": c.get("signs"),
                        "elements": c.get("elements")} for c in picked]
    return out


def ordering_rank(de_mev, ordering, calc_id) -> Tuple[float, str, str]:
    """The rank of a run among the orderings it is compared with: its energy above the lowest in meV per formula
    unit, rounded to 1e-6 (a tie to the stored precision), then its ordering id (a tie goes to the first by ordering
    id; a run of no study after every listed one), then its calc id. The card, ``select_orderings`` and the
    workflow's automatic choice among the orderings (``mace.magnetic.choice.decide``) rank by it."""
    return round(float(de_mev), 6), str(ordering or "~"), str(calc_id or "")


def _de_words(v) -> str:
    return "the lowest energy" if not v else f"+{display_mev(v)} meV per formula unit"


def display_mev(v) -> str:
    """A view energy difference in meV, four significant digits (uxr2 rule 6: not a stored value)."""
    from mace.properties import display
    return display.format_value(float(v), 4)
