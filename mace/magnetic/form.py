"""The Magnetic order fields of CRYSTAL's form document (MAG-SPEC §4.1 to §4.3; CODES §12 "Magnetic order").

``fields(code, structure, values)`` gives them as ``mace.optionform/1`` fields, built from ``specs.FIELDS`` (the one
declaration: the same keys, labels, choices, tiers and help as the command line's flags and Quantum ESPRESSO's
catalog), in the Method section, in the declaration's order. The host puts them directly after "Spin polarized".
The texts are ``mace.magnetic.texts``'s: the default line T-16 (the code's own, or the file's own moments), the
hint T-27 under the row, and the chosen value's sentence of ``CHOICES``. ``magnetic.pick`` (type ``orderings``)
carries ``"source": "magnetic"``: the host asks its own endpoint for the list (CODES §11).

``request_of(values)`` turns the form's values (``magnetic.order`` ...) into the command line's flags; "Not set" is
``--magnetic-order not-set`` alone (CODES §12: a driven route never meets the question).

``spin_follows`` makes Spin polarized follow Magnetic order (§4.1); ``follow_up`` gives a follow-up its rows (§4.7:
Not set, Nonmagnetic and Custom, the default line ``parent_line``), whose Custom a CRYSTAL follow-up writes as its
starting spins (``atomspin_flags``).

Standard library only at import.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

__all__ = ["SECTION", "SOURCE", "ORDER", "PICK", "NOT_SET", "fields", "flags", "clean", "values_of", "needs_pick",
           "PER_SITE", "SPLIT", "MERGE", "SPLIT_UNDO", "spin_follows", "follow_up", "parent_line", "atomspin_flags"]

SECTION = "method"
#: the server function the host maps to its own endpoint (Calculation Setup: POST /api/setup/magnetic)
SOURCE = "magnetic"
ORDER = "magnetic.order"
PICK = "magnetic.pick"
#: what an unset row means on the command line (MAG-SPEC §4.1, §6.1)
NOT_SET = "not-set"
#: where a default comes from, as CRYSTAL's other rows name it ("Default No · MACE")
ORIGIN = "MACE"
#: Hold the starting net spin (CRYSTAL's SPINLOCK), when the declaration holds it: its row's default line and note
LOCK = "magnetic.lock_cycles"
LOCK_OFF_OPT = "An optimization holds no spin lock unless you type a number of cycles."
LOCK_OFF_MOMENTS = ("No spin lock without explicit moments: give each magnetic element's moment under Starting "
                    "moments.")
#: Custom's rows (MAG-SPEC §4.4): the switch to one row per set of equivalent atoms, a linked row's action, the action
#: on a group of rows set separately, and the form's history entry of a split
PER_SITE = "Per site…"
SPLIT = "Set atoms separately…"
MERGE = "Make equivalent again"
SPLIT_UNDO = "Magnetic sites: {El} set separately"
#: the orders a follow-up cannot take (its parent's cell and symmetry stay: T-18)
LISTED = ("ferromagnetic", "antiferromagnetic", "ferrimagnetic")
#: a follow-up's Magnetic order rows: the order and Custom's rows
FOLLOW_KEYS = (ORDER, "magnetic.moments")
_NO = (False, "n", "N", "no", "No", "NO")


def _when(shown) -> Optional[Dict[str, Any]]:
    """A field's "Shown when" (``specs.Field.shown``) as the form's ``visible_when`` (CODES §8 ``When``)."""
    if shown is None:
        return None
    name, op, value = shown
    out = {"op": op, "ref": "field:magnetic." + name}
    out["value"] = list(value) if isinstance(value, (list, tuple)) else value
    return out


def _own_moments(structure) -> List[str]:
    """"Ni1 +1.9 μB, Ni2 −1.9 μB": the moments a structure carries (a magnetic CIF's), else []."""
    from mace.core.structure import MOMENT_KNOWN_MUB
    mags = list(getattr(structure, "magmoms", None) or ())
    if not any(abs(float(m)) >= MOMENT_KNOWN_MUB for m in mags):
        return []
    labels = list(getattr(structure, "labels", None) or ())
    from mace.magnetic import sites
    out = []
    for k, (z, m) in enumerate(zip(structure.numbers, mags)):
        if abs(float(m)) < MOMENT_KNOWN_MUB:
            continue
        name = labels[k] if k < len(labels) and labels[k] else "%s%d" % (sites.symbol(z), k + 1)
        out.append("%s %s%.1f μB" % (name, "+" if m > 0 else "−", abs(float(m))))
    return out


def _default_line(code: str, structure) -> str:
    from mace.magnetic import texts
    own = _own_moments(structure) if structure is not None else []
    if own:
        return texts.T16["file"].format(list=", ".join(own[:6]) + (", …" if len(own) > 6 else ""))
    return str(texts.for_code(code)["T16"])


def _choices(f) -> List[Dict[str, Any]]:
    return [{"value": v, "label": lab, "offered": True} for v, lab in zip(f.choices, f.choice_labels)]


def fields(code: str, structure=None, values: Optional[Mapping[str, Any]] = None,
           lock: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
    """The fields of ``specs.FIELDS`` for ``code``'s form document (a field whose ``codes`` leave ``code`` out is
    not ``code``'s): key, type, label, section ``method``, tier, units, help, choices, ``visible_when`` and the
    default (nothing stored: ``value`` None; the bool rows' "No"). ``values``: the form's values now (the order's row
    then names the chosen value's sentence). ``lock``: Hold the starting net spin's default for this run,
    ``{"cycles": n or None, "why": the reason it is off or None}`` (``mace.gui.setup.magnetic_lock``)."""
    from mace.magnetic import specs, texts
    values = dict(values or {})
    order = values.get(ORDER)
    sentences = {v: s for v, _, s in texts.CHOICES}
    out = []
    for f in specs.FIELDS:
        if getattr(f, "codes", None) is not None and code not in f.codes:
            continue
        d: Dict[str, Any] = {"key": f.key, "type": f.type, "label": f.label, "section": SECTION}
        if f.key == ORDER:
            line = _default_line(code, structure)
            d["default"] = {"value": None, "display": None, "line": line, "initial": line}
            d["choices"] = _choices(f)
            d["help"] = texts.HINT["gui"]
            d["sentences"] = {v: s for v, s in sentences.items() if s}
            if order in d["sentences"]:
                d["note"] = d["sentences"][order]
        elif f.type == "bool":
            d["default"] = {"value": False, "display": "No", "line": "Default No · %s" % ORIGIN, "initial": "No"}
            if _help(f):
                d["help"] = _help(f)
        elif f.key == "magnetic.cell":
            first = texts.CELL_LABELS["this"][0]
            d["default"] = {"value": None, "display": None, "line": "Not set: %s" % first.lower(),
                            "initial": "Not set: %s" % first.lower()}
            d["choices"] = _choices(f)
        elif f.type == "orderings":
            d["source"] = SOURCE                # the list draws its own header, T-32
            d["default"] = {"value": None, "display": None, "line": "Not set · %s" % ORIGIN, "initial": "Not set"}
        elif f.key == LOCK and lock is not None:
            n = lock.get("cycles")
            if n:
                d["default"] = {"value": None, "display": str(n), "initial": str(n),
                                "line": "Default %d %s · %s" % (n, f.units, ORIGIN)}
            else:
                d["default"] = {"value": None, "display": "off", "line": "Default off · %s" % ORIGIN, "initial": "off"}
            if lock.get("why"):
                d["note"] = lock["why"]
        elif f.key == "magnetic.symprec":
            d["default"] = {"value": None, "display": None, "line": "Default 1e-05 Å · %s" % ORIGIN, "initial": "1e-05"}
        else:
            d["default"] = {"value": None, "display": None, "line": "Not set · %s" % ORIGIN, "initial": "Not set"}
        mine = _yours(f, d, values.get(f.key)) if f.key not in (ORDER, PICK) else ""
        if mine:                            # a value you set: the line names it and you (U-032 b), not MACE's default
            d["default"]["line"] = mine
        if f.units:
            d["units"] = f.units
        if f.advanced:
            d["advanced"] = True
        when = _when(f.shown)
        if when is not None:
            d["visible_when"] = when
        if _help(f) and "help" not in d and f.key != PICK:
            d["help"] = _help(f)
        out.append(d)
    return cell_under_custom(basic_under_custom(out, values), values)


def _yours(f, d: Mapping[str, Any], value: Any) -> str:
    """The line of a row you set: "Default <your value> · yours" (the pane shows a changed row as "<value> · yours
    (default: <the default>)", as every other row of the form); "" while the value is unset or the default."""
    dflt = d.get("default") or {}
    if value is None or value == "" or value == dflt.get("value"):
        return ""
    if f.type == "bool":
        shown = "Yes" if value in (True, "y", "Y", "yes", "Yes") else "No"
        if shown == dflt.get("display"):
            return ""
    elif d.get("choices"):
        shown = next((c["label"] for c in d["choices"] if c["value"] == value), str(value))
    elif isinstance(value, Mapping):
        shown = ", ".join("%s %s" % (k, v) for k, v in value.items())
    elif isinstance(value, (list, tuple)):
        shown = ", ".join(str(x) for x in value)
    else:
        shown = "%s%s" % (value, " %s" % f.units if f.units else "")
    return "Default %s · yours" % shown


# the help lines a form shows in words, where the flag's help names the flag's values or its syntax (round 135 words
# rule 1: a setting by its label, never its CLI spelling); the CLI's --help keeps the flag's help
GUI_HELP = {
    "magnetic.cell": "Where to search: this cell, the cells up to 2× or 4× the primitive cell, or a supercell you give",
    "magnetic.supercell": "The supercell searched: how many times the cell repeats along a, b and c, or the nine whole "
                          "numbers of its matrix",
    "magnetic.moments": "The starting moment in μB of an element, of a CIF site or of one atom",
}


def _help(f) -> str:
    """The row's help line: the form's own words (GUI_HELP), else the flag's help with a capital, or "" when it only
    says the label again."""
    if f.key in GUI_HELP:
        return GUI_HELP[f.key]
    h = (f.help or "").strip()
    if not h or h.rstrip(".").lower() == str(f.label).strip().rstrip(".").lower():
        return ""
    return h[:1].upper() + h[1:]


_YES_NO = {"y": True, "yes": True, "n": False, "no": False}


def _text(value: Any) -> str:
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else repr(value)
    return str(value)


def clean(values: Mapping[str, Any]) -> Dict[str, Any]:
    """The form's magnetic values, checked for their shape only (what they mean is the command line's to check):
    the order one of the stored values, the cell a choice, the pick a list of ids or "all" or "first:N", the moments
    a mapping of names to numbers, the supercell three or nine integers. Raises ``ValueError`` with the reason."""
    from mace.magnetic import specs
    out: Dict[str, Any] = {}
    for key, v in values.items():
        if v is None or v == "" or v == [] or v == {}:
            continue
        f = next((x for x in specs.FIELDS if x.key == key), None)
        if f is None:
            raise ValueError("%s is not a Magnetic order setting" % key)
        if f.type == "choice":
            if v not in f.choices:
                raise ValueError("%s is one of %s" % (f.label, ", ".join(f.choices)))
        elif f.type == "bool":
            if isinstance(v, str) and v.strip().lower() in _YES_NO:      # the pane posts a yes/no as y or n
                v = _YES_NO[v.strip().lower()]
            if not isinstance(v, bool):
                raise ValueError("%s is yes or no" % f.label)
        elif f.type == "float":
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError("%s is a number" % f.label)
        elif f.type == "int":
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError("%s is a whole number" % f.label)
        elif f.type == "orderings":
            if isinstance(v, str):
                if not (v == "all" or v.startswith("first:")):
                    v = [t.strip() for t in v.split(",") if t.strip()]
            if isinstance(v, (list, tuple)):
                if len(v) > 200 or any(not isinstance(t, (str, int)) or isinstance(t, bool) or len(str(t)) > 20
                                       for t in v):
                    raise ValueError("%s is a list of ordering ids" % f.label)
                v = [str(t) for t in v]
                if not v:
                    continue
        elif f.type == "site_map":
            if not isinstance(v, Mapping) or len(v) > 400 or any(
                    not isinstance(x, (int, float)) or isinstance(x, bool) for x in v.values()):
                raise ValueError("%s is a map of elements, site labels or atom numbers to μB" % f.label)
            v = {str(k): x for k, x in v.items()}
        elif f.type == "matrix3i":
            flat = [x for row in v for x in (row if isinstance(row, (list, tuple)) else [row])] \
                if isinstance(v, (list, tuple)) else []
            if len(flat) not in (3, 9) or any(not isinstance(x, int) or isinstance(x, bool) for x in flat):
                raise ValueError("%s is three integers, or nine for a matrix" % f.label)
            v = flat
        out[key] = v
    return out


def flags(values: Mapping[str, Any], *, count: Optional[int] = None) -> List[str]:
    """The command line's flags of the form's magnetic values (``clean``'s): ``--magnetic-order not-set`` when the
    order is unset (and no other magnetic flag), else the order and each value given, in the declaration's order.
    ``count``: for Antiferromagnetic or Ferrimagnetic with no pick, the number of orderings that fit; with one the
    command line picks it by itself, so no pick is written."""
    from mace.magnetic import specs
    order = values.get(ORDER)
    if not order:
        return ["--magnetic-order", NOT_SET]
    out: List[str] = []
    for f in specs.FIELDS:
        v = values.get(f.key)
        if v is None or (f.key != ORDER and not _shown(f, values)):
            continue
        if f.type == "bool":
            if v:
                out.append(f.cli_flag)
            continue
        if f.type == "orderings":
            out += [f.cli_flag, v if isinstance(v, str) else ",".join(str(t) for t in v)]
        elif f.type == "site_map":
            for k, x in v.items():
                out += [f.cli_flag, "%s=%s" % (k, _text(x))]
        elif f.type == "matrix3i":
            out += [f.cli_flag, ",".join(str(x) for x in v)]
        else:
            out += [f.cli_flag, _text(v)]
    return out


def _shown(f, values: Mapping[str, Any]) -> bool:
    """Whether a field is shown with these values (its "Shown when"): a hidden row's value is not posted."""
    if f.shown is None:
        return True
    name, op, value = f.shown
    v = values.get("magnetic." + name)
    if op == "in":
        return v in tuple(value)
    if op == "eq":
        return v == value
    return True


def values_of(answers: Mapping[str, Any]) -> Dict[str, Any]:
    """The magnetic keys of a request's answers (the form posts them with the other rows' answers)."""
    return {k: v for k, v in answers.items() if str(k).startswith("magnetic.")}


def needs_pick(values: Mapping[str, Any]) -> bool:
    """Antiferromagnetic or Ferrimagnetic with nothing ticked: the list decides what is written."""
    return values.get(ORDER) in ("antiferromagnetic", "ferrimagnetic") and not values.get(PICK)


def basic_under_custom(fields: List[Dict[str, Any]], values: Optional[Mapping[str, Any]],
                       layout: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Starting moments is a Basic row under Custom (Custom is set in its rows) and Advanced under any other order
    (MAG-SPEC §4.1's table): a form's ``fields`` with that row's ``advanced`` taken off while ``values`` choose
    Custom, and the same row out of a layout form's own Advanced list (``layout["advanced"]``: another code's form,
    which draws its rows by its layout)."""
    if (values or {}).get(ORDER) == "custom":
        for f in fields:
            if f.get("key") == "magnetic.moments":
                f.pop("advanced", None)
        if isinstance(layout, dict) and isinstance(layout.get("advanced"), dict):
            layout["advanced"].pop("magnetic.moments", None)
    return fields


#: the "Search in" choices that search cells: Custom sets its moments on this cell or a supercell (MAG-SPEC §4.1)
SEARCHED = ("2x", "4x")


def cell_under_custom(fields: List[Dict[str, Any]], values: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Search in under Custom offers This cell and A supercell only (MAG-SPEC §4.1's table): the searched cells are
    grayed with their reason while ``values`` choose Custom, and choosing Custom drops a searched cell in the same
    change (the order's ``clears``, which the form applies as it applies a switch's ``sets``)."""
    from mace.magnetic import texts
    order = next((f for f in fields if f.get("key") == ORDER), None)
    cell = next((f for f in fields if f.get("key") == "magnetic.cell"), None)
    if order is None or cell is None:
        return fields
    order["clears"] = {"value": "custom", "key": "magnetic.cell", "values": list(SEARCHED)}
    if (values or {}).get(ORDER) == "custom":
        for c in cell.get("choices") or []:
            if c.get("value") in SEARCHED:
                c.update(offered=False, reason=texts.CUSTOM_CELL)
    return fields


def spin_follows(fields: List[Dict[str, Any]], values: Mapping[str, Any], key: str,
                 by_hand: Optional[bool] = None) -> None:
    """Spin polarized follows Magnetic order (MAG-SPEC §4.1) in a form's ``fields`` (its row ``key``): turned off by
    hand it sets the order to Nonmagnetic, on again back to Not set (``sets``: the form changes both rows in one
    change); with Nonmagnetic chosen in the order's row, it reads No and is read-only with T-19 (``locked``; the form
    posts no value for it). Turned off by hand (its own No among ``values``, or ``by_hand``) the row stays editable."""
    from mace.magnetic import texts
    order = next((f for f in fields if f.get("key") == ORDER), None)
    spin = next((f for f in fields if f.get("key") == key), None)
    if order is None or spin is None or order.get("grayed"):
        return
    spin["sets"] = {"key": ORDER, "off": "nonmagnetic"}
    if (values or {}).get(ORDER) != "nonmagnetic":
        return
    if by_hand is None:
        by_hand = key in values and values[key] in _NO
    if not by_hand:
        spin["locked"] = texts.T19
        spin["default"] = dict(spin.get("default") or {}, value=False, display="No")


def parent_line(found, spin_polarized: bool = True) -> str:
    """A follow-up's default line (T-29): the parent's ordering when its study lists it (``study.find``'s pair), else
    the parent's starting spins, or no spin for a parent without spin."""
    from mace.magnetic import texts
    if found is not None:
        o = found[1]
        return texts.T29["parent"].format(id=o.get("id"), **{"class": o.get("class")})
    return texts.T29["spins"] if spin_polarized else texts.T29["no_spin"]


def follow_up(fields: List[Dict[str, Any]], line: str, values: Optional[Mapping[str, Any]] = None,
              parent_spin: bool = True, sites: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """A follow-up's Magnetic order rows (MAG-SPEC §4.7) from a form's fields (CRYSTAL's ``fields`` or a code's form):
    the order (Ferromagnetic, Antiferromagnetic and Ferrimagnetic grayed with T-18: a follow-up keeps its parent's
    cell; the default line ``line``; T-30 for Nonmagnetic on a spin-polarized parent) and Custom's rows (shown under
    Custom, Basic; ``sites``: the parent's atoms); the other magnetic fields are not a follow-up's. Other fields pass
    unchanged."""
    from mace.magnetic import texts
    values = dict(values or {})
    out = []
    for f in fields:
        key = str(f.get("key") or "")
        if key.startswith("magnetic.") and key not in FOLLOW_KEYS:
            continue
        if key == ORDER:
            f = dict(f)
            f["choices"] = [dict(c, offered=False, reason=texts.T18) if c.get("value") in LISTED else dict(c)
                            for c in f.get("choices") or []]
            d = dict(f.get("default") or {}, initial=line)
            if str(d.get("line") or "").startswith("Not set") or not values.get(ORDER):
                d["line"] = line                      # the unset row's line; a value you set keeps its own
            f["default"] = d
            if values.get(ORDER) == "nonmagnetic" and parent_spin:
                f["note"] = texts.T30
        elif key == "magnetic.moments":
            f = dict(f, visible_when={"op": "eq", "ref": "field:" + ORDER, "value": "custom"})
            f.pop("advanced", None)
            if sites is not None:
                f["sites"] = sites
        out.append(f)
    return out


def atomspin_flags(values: Mapping[str, Any]) -> List[str]:
    """A CRYSTAL follow-up's Custom as its starting spins (``mace opt2d12 --atomspin N=spin``: the sign of each
    row's moment, by the parent's atom number or element); [] for any other order."""
    moments = values.get("magnetic.moments") if values.get(ORDER) == "custom" else None
    out: List[str] = []
    for k, x in (moments or {}).items():
        out += ["--atomspin", "%s=%d" % (k, (x > 0) - (x < 0))]
    return out
