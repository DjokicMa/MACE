"""Whether two CRYSTAL runs used the same method: the one rule behind Compare's note, the Database's compare and
the reference energies.

* :func:`read`: a run's method (:class:`RunMethod`): the functional under one name, however the deck writes it, the
  dispersion correction with its form and its own parameters, gCP, SRB and the basis set. The deck beside the output
  says it, else the output, else the stored row. A row an earlier MACE stored under the short name ("HSE06" for a
  deck with a DFTD3 block) does not say the form: it is then unknown, never taken as equal.
* :func:`compare`: what differs between two of them, and what is not known.

The forms, measured with CRYSTAL23 (CO2 molecule, HSE06, POB-TZVP-REV2; tests/data/same_method): HSE06-D3 and
DFTD3 VERSION 4 give one energy; VERSION 3 is 0.51 mHa above it, and ABC adds 3.5e-9 Ha. Standard library only.
"""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

CUSTOM_BASIS = "custom (in the deck)"
UNKNOWN = "unknown"          # a dispersion correction whose form is not recorded
NONE = ""                    # no dispersion correction
AUTOMATIC = ""               # the functional's own D3 parameters
NOT_RECORDED = "not recorded"  # flags_json.d3_parameters of a run that sets its own and whose deck is gone

#: one functional, one name (upper case): CRYSTAL's shorthand keywords and the EXCHANGE/CORRELAT pairs, as
#: run_info.functional names them. Each group gives one energy in CRYSTAL23 (tests/data/same_method)
_ONE_NAME = {"PBEXC": "PBE", "PBE/PBE": "PBE", "PBESOLXC": "PBESOL", "PBESOL/PBESOL": "PBESOL",
             "PBE/PBE HYBRID 25": "PBE0", "PBE HYBRID 25": "PBE0", "PBEXC HYBRID 25": "PBE0",
             "PBESOL/PBESOL HYBRID 25": "PBESOL0", "PBESOLXC HYBRID 25": "PBESOL0",
             "LDA/VWN": "SVWN", "BECKE/LYP": "BLYP"}
_PARAMETERS = ("FUNC", "S6", "S8", "A1", "A2", "RS6", "RS8", "RADIUS", "CNRADIUS", "ABCRADIUS")     # manual p. 152
_PERFORM = re.compile(r"DFTD3_INPUT \*\*\*\* PERFORM (LATEST )?DISPERSION CORRECTION DFT-(D2|D3)(\(BJ\))?")
_MANUAL = re.compile(r"DFTD3_INPUT \*\*\*\* USE MANUALLY DEFINED (\w+)")
_MODULE = re.compile(r"^ +DFT-D V[23].*?NORMAL TERMINATION OF DFTD3 MODULE", re.S | re.M)
_ROW = re.compile(r"^ (s6|s8|a1|a2|rs6|rs18|alpha6|alpha8|Cutoff|CN-Cutoff|ABC-Cutoff) *: +(-?\d+\.\d+)", re.M)
_EXPRESSION = re.compile(r"ENERGY EXPRESSION=(.+)")


@dataclasses.dataclass(frozen=True)
class RunMethod:
    """``functional``: its one name in upper case, None when not known; ``expression``: it is CRYSTAL's ENERGY
    EXPRESSION, not a keyword; ``dispersion``: a form (D2, D3BJ, D3ZERO, with -3B for ABC), NONE or UNKNOWN;
    ``parameters``: the D3 parameters the deck sets itself ("S8 1.5"), AUTOMATIC, or None when not known."""
    written: Optional[str] = None          # the functional as the run writes it
    functional: Optional[str] = None
    expression: bool = False
    dispersion: Optional[str] = NONE       # None: another code's run that records no method
    parameters: Optional[str] = AUTOMATIC
    basis: Optional[str] = None
    has: Mapping[str, Optional[bool]] = dataclasses.field(default_factory=dict)   # d3, gcp, srb: an energy is printed
    two_component: Optional[bool] = None   # spin-orbit coupling (TWOCOMPON, lspinorb); None: its files are not there
    text: Any = dataclasses.field(default=None, compare=False, repr=False)        # gives the output's text

    def table(self) -> Dict[str, float]:
        """The parameters the D3 module prints (s6, s8, a1, a2, rs6, rs18, alpha6, alpha8); {} without its table."""
        got = _MODULE.search(self.text() if callable(self.text) else self.text or "")
        return {k: float(v) for k, v in _ROW.findall(got.group(0))} if got else {}

    def printed_expression(self) -> Optional[str]:
        """CRYSTAL's energy expression as ``run_info.functional`` gives it, in one_name's spelling."""
        if self.expression:
            return self.functional
        got = _EXPRESSION.search(self.text() if callable(self.text) else self.text or "")
        return one_name(got.group(1).strip()[:80])[0] if got else None

    def descriptor(self):
        """The method registry's record, with the dispersion form and gCP; None for a functional it does not know."""
        from mace import methods
        d = methods.descriptor(self.functional) if self.functional else None
        if d is None:
            return None
        if d.composite is None and self.dispersion not in (NONE, UNKNOWN):
            d = dataclasses.replace(d, dispersion=self.dispersion)
        if d.basis is None and self.basis:
            d = dataclasses.replace(d, basis=self.basis)
        if self.has.get("gcp") and "gCP" not in d.corrections:
            d = dataclasses.replace(d, corrections=tuple(d.corrections) + ("gCP",))
        return d

    @property
    def name(self) -> str:
        """The method as the Database names it ("HSE06-D3BJ"); "HSE06-D3 (version not recorded)"."""
        d = self.descriptor()
        base = d.name if d is not None else (self.written or "functional not recorded")
        if d is not None and d.composite is not None:
            return base
        form = "D3 (version not recorded)" if self.dispersion == UNKNOWN else self.dispersion
        return base + (f"-{form}" if form else "") + (f" ({self.parameters})" if form and self.parameters else "")


def one_name(functional: Optional[str]) -> Tuple[Optional[str], str, bool]:
    """(the functional's one name in upper case, the dispersion form its keyword sets, whether it is CRYSTAL's
    energy expression): "PBEXC" -> PBE; "HSE06-D3" -> HSE06, D3BJ; "wB97X-D3" is a functional of its own."""
    s = " ".join(str(functional or "").upper().split())
    if not s:
        return None, NONE, False
    if re.search(r"[*+]", s):
        return s, NONE, True
    from mace import methods
    d = methods.descriptor(s)
    if d is not None and (d.composite is not None or s == d.name.upper()):
        return _ONE_NAME.get(s, s), d.dispersion or NONE, False
    base, form = (s[:-3], "D3BJ") if s.endswith("-D3") else (s, NONE)
    return _ONE_NAME.get(base, base), form, False


def _number(word: str) -> str:
    try:
        return f"{float(word.upper().replace('D', 'E')):g}"
    except ValueError:
        return word.upper()


def _pair_parameters(functional: Optional[str]) -> str:
    """"FUNC PBE" for PBE with HYBRID 25, else "": it has PBE0's SCF energy, but CRYSTAL23 gives it PBE's D3
    parameters (CO2, VERSION 4: 0.17 mHa from PBE0's; tests/data/same_method/energies.tsv)."""
    name, _form, _expr = one_name(functional)
    base, hybrid, _n = " ".join(str(functional or "").upper().split()).partition(" HYBRID ")
    return f"FUNC {one_name(base)[0]}" if hybrid and name and " HYBRID " not in name else AUTOMATIC


def of_deck(deck_text: str, functional: Optional[str]) -> Tuple[str, Optional[str]]:
    """(dispersion form, own parameters) a deck asks for: its DFTD3 block or GRIMME records, which win over the
    functional's -D3 (CRYSTAL23 runs HSE06-D3 with DFTD3 VERSION 3 as D3(zero))."""
    from mace.codes.crystal.d12 import d12_constants
    name, form, _expr = one_name(functional)
    recs = [ln.strip().upper() for ln in deck_text.splitlines()[1:]]
    if "GRIMME" in recs:
        i = recs.index("GRIMME")
        rows = int(recs[i + 2]) if len(recs) > i + 2 and recs[i + 2].isdigit() else 0
        return "D2", "GRIMME " + ", ".join(" ".join(_number(w) for w in r.split())
                                           for r in [recs[i + 1]] + recs[i + 3:i + 3 + rows]) if rows else None
    if "DFTD3" not in recs:
        return form, AUTOMATIC
    i = recs.index("DFTD3")
    end = next((k for k in range(i + 1, len(recs)) if recs[k] == "END"), len(recs))
    block = recs[i:end]
    own = []
    for key in _PARAMETERS:
        if key in block and block.index(key) + 1 < len(block):
            value = _number(block[block.index(key) + 1])
            if key != "FUNC" or one_name(value)[0] != name:       # FUNC with the functional's own name changes nothing
                own.append(f"{key} {value}")
        elif key == "FUNC" and _pair_parameters(functional):
            own.append(_pair_parameters(functional))
    return d12_constants.dispersion_form_of(block) or UNKNOWN, ", ".join(own)


def of_output(text: str) -> Optional[Tuple[str, Optional[str]]]:
    """(dispersion form, own parameters) an output prints, or None when it prints no form (a 3c method, no D3).
    The three-body term shows only in the D3 module's table (its E6(ABC) row), which an optimization does not
    print: a DFTD3 block's run without the table is UNKNOWN."""
    if "GRIMME DISPERSION ENERGY (AU)" in text:
        return "D2", None
    found = list(_PERFORM.finditer(text))
    if not found:
        return None
    last = found[-1]
    own = list(dict.fromkeys(_MANUAL.findall(text)))
    parameters = None if own or "TAKE FUNC FOR PARAMETER SETUP" in text else AUTOMATIC
    if last.group(1):                             # the functional's own -D3 keyword, no block
        return "D3BJ", AUTOMATIC
    if last.group(2) == "D2":
        return "D2", parameters
    table = _MODULE.search(text)
    if table is None:
        return UNKNOWN, None
    return ("D3BJ" if last.group(3) else "D3ZERO") + ("-3B" if "E6(ABC)" in table.group(0) else ""), parameters


def _record(method_json: Any) -> Dict[str, Any]:
    try:
        m = json.loads(method_json) if isinstance(method_json, str) else method_json
    except ValueError:
        return {}
    return m if isinstance(m, dict) else {}


def stored(conn, calc_ids: Sequence[str]) -> Dict[str, Tuple[Any, Any]]:
    """{calc_id: (``method_json``, the deck's own D3 parameters)} of the rows; empty for an older database."""
    have = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
    if not {"method_json", "flags_json"} <= have:
        return {}
    out: Dict[str, Tuple[Any, Any]] = {}
    ids = list(calc_ids)
    for i in range(0, len(ids), 400):
        chunk = ids[i:i + 400]
        for cid, method, flags in conn.execute("SELECT calc_id, method_json, flags_json FROM calculations WHERE calc_id "
                                               f"IN ({','.join('?' * len(chunk))})", chunk):
            own = _record(flags).get("d3_parameters") or AUTOMATIC
            out[cid] = (method, None if own == NOT_RECORDED else own)
    return out


def of_record(method_json: Any, parameters: Optional[str] = AUTOMATIC) -> Optional[RunMethod]:
    """The method of a row that stores a record and no functional (a set, a run without its rows); None without one."""
    m = _record(method_json)
    if not m.get("name"):
        return None
    return RunMethod(m["name"], str(m["name"]).upper(), False, m.get("dispersion") or NONE, parameters,
                     m.get("basis"), {"gcp": "gCP" in (m.get("corrections") or ())})


def of_stored(method_json: Any, functional: Optional[str], d3_energy: bool) -> str:
    """The dispersion form of a stored row. A row with a D3 energy and no form is one an earlier MACE stored under
    the functional's short name: UNKNOWN."""
    form = _record(method_json).get("dispersion") or one_name(functional)[1]
    return form or (UNKNOWN if d3_energy else NONE)


def spin_orbit(output_file, code: Optional[str] = None) -> Optional[bool]:
    """Whether a run has spin-orbit coupling, by its files; None when they are not there or its code does not say.
    ``code``: another code's name, else a CRYSTAL run."""
    if output_file is None:
        return None
    if code:
        from mace import codes
        tells = getattr(codes.get(code), "spin_orbit_run", None)
        return tells(Path(output_file)) if tells is not None else None
    from mace.codes.crystal import detect
    deck = Path(output_file).with_suffix(".d12")
    run = deck if deck.is_file() else Path(output_file)      # the deck when it is there: an output is long
    return detect.is_two_component_run(run) if run.is_file() else None


def read(output_file, *, functional: Optional[str], basis: Optional[str], energies: Mapping[str, Optional[bool]],
         method_json: Any = None, parameters: Optional[str] = AUTOMATIC, text=None, decks: bool = True,
         code: Optional[str] = None) -> RunMethod:
    """A run's method. ``output_file``: its output when it, and the deck beside it, may be opened (else None);
    ``energies``: whether a D3, gCP and SRB energy is printed (d3, gcp, srb; None: not known); ``method_json`` and
    ``parameters``: the stored row's; ``text``: gives the output's text, called only when the deck does not
    tell; ``decks``: False for a run of another code, whose dispersion form is its record's or not said (None)."""
    name, form, expression = one_name(functional)
    if not decks:
        m = _record(method_json)
        return RunMethod(functional, name, expression, (m.get("dispersion") or NONE) if m else None, AUTOMATIC,
                         basis.strip() if basis else None, dict(energies), spin_orbit(output_file, code))
    d3 = bool(energies.get("d3"))
    got = None
    if output_file is not None:
        deck = Path(output_file).with_suffix(".d12")
        try:
            got = of_deck(deck.read_text(errors="replace"), functional) if deck.is_file() else None
        except OSError:
            got = None
        if (got is None and (d3 or expression)) or (got is not None and got[0] in (NONE, UNKNOWN) and d3):
            printed = of_output(text() if callable(text) else text or "")
            got = printed or got
            if got is not None and got[0] == NONE:
                got = None                                      # a deck without D3 beside an output with it
    if got is None:
        form = of_stored(method_json, functional, d3)
        got = form, (_pair_parameters(functional) if form and parameters == AUTOMATIC else parameters)
    return RunMethod(functional, name, expression, got[0], got[1], basis.strip() if basis else None, dict(energies),
                     spin_orbit(output_file), text if output_file is not None else None)


@dataclasses.dataclass
class Comparison:
    """``differs``: one sentence per part of the method that differs; ``unknown``: per part that is not known or
    cannot be compared; ``by_name``: the two methods' names tell the difference; ``open_form``: a D3 version, its
    parameters or a functional is not known, so the two may be different methods."""
    differs: List[str] = dataclasses.field(default_factory=list)
    unknown: List[str] = dataclasses.field(default_factory=list)
    by_name: bool = False
    open_form: List[str] = dataclasses.field(default_factory=list)

    @property
    def same(self) -> Optional[bool]:
        """False: different methods; None: not known; True: one method (a basis set in the deck is not compared)."""
        return False if self.differs else None if self.open_form else True


def compare(a: RunMethod, b: RunMethod, la: str, lb: str) -> Comparison:
    """What differs between the methods of two runs, named ``la`` and ``lb`` in the sentences."""
    out = Comparison()
    if a.functional and b.functional:
        ea, eb = (a.printed_expression(), b.printed_expression()) if a.expression != b.expression else (None, None)
        if ea and eb and ea != eb:
            out.differs.append(f"the functional differs: {la} {a.written}, {lb} {b.written}")
        elif a.expression != b.expression:
            out.unknown.append(f"the functional is not compared: {la} {a.written}, {lb} {b.written} "
                               "(one named by its deck keyword, the other by CRYSTAL's energy expression)")
        elif a.functional != b.functional:
            out.differs.append(f"the functional differs: {la} {a.written}, {lb} {b.written}")
            out.by_name = True
    else:
        out.unknown.append(f"the functional of {lb if a.functional else la} is not known (no deck beside the output)")
        out.open_form.append(out.unknown[-1])
    out.differs += spin_orbit_differs(a.two_component, b.two_component, la, lb)
    _dispersion(out, a, b, la, lb)
    if a.basis and b.basis:
        if CUSTOM_BASIS in (a.basis, b.basis):
            out.unknown.append(f"{la} and {lb} write their basis sets in the deck: not compared" if a.basis == b.basis
                               else f"the basis set is not compared: {la} {a.basis}, {lb} {b.basis}")
        elif a.basis.upper() != b.basis.upper():
            out.differs.append(f"the basis set differs: {la} {a.basis}, {lb} {b.basis}")
    else:
        out.unknown.append(f"the basis set of {lb if a.basis else la} is not known (no deck beside the output)")
    for key, what in (("gcp", "the gCP correction"), ("srb", "the SRB correction")):
        _one_has(out, a, b, la, lb, key, what)
    return out


def spin_orbit_differs(a: Optional[bool], b: Optional[bool], la: str, lb: str) -> List[str]:
    """The sentence when one of two runs has spin-orbit coupling and the other has none, else []."""
    if None in (a, b) or a == b:
        return []
    return [f"{la if a else lb} is a two-component (spin-orbit) run and {lb if a else la} is not"]


def _one_has(out: Comparison, a: RunMethod, b: RunMethod, la: str, lb: str, key: str, what: str) -> bool:
    ha, hb = a.has.get(key), b.has.get(key)
    if ha is None or hb is None or ha == hb:
        return False
    out.differs.append(f"{what} is in {la if ha else lb} and not in {lb if ha else la}")
    return True


def _dispersion(out: Comparison, a: RunMethod, b: RunMethod, la: str, lb: str) -> None:
    if a.dispersion and b.dispersion and UNKNOWN not in (a.dispersion, b.dispersion) \
            and (a.dispersion, a.parameters) != (b.dispersion, b.parameters) \
            and {a.has.get("d3"), b.has.get("d3")} == {True, False}:
        # GRIMME's own D2 and the D3 module's
        out.differs.append("the dispersion correction differs: " + ", ".join(
            f"{label} {m.dispersion}{f' ({m.parameters})' if m.parameters else ''}" for m, label in ((a, la), (b, lb))))
        out.by_name = True
        return
    if _one_has(out, a, b, la, lb, "d3", "D3 dispersion"):
        out.by_name = True
        return
    if a.dispersion is None or b.dispersion is None:
        return
    lost = [label for m, label in ((a, la), (b, lb)) if m.dispersion == UNKNOWN]
    if lost:
        out.unknown.append(f"D3 version not recorded for {' and '.join(lost)}: extract again")
        out.open_form.append(out.unknown[-1])
    elif a.dispersion != b.dispersion:
        out.differs.append(f"the dispersion correction differs: {la} {a.dispersion or 'none'}, {lb} {b.dispersion or 'none'}")
        out.by_name = True
    elif a.dispersion and (None in (a.parameters, b.parameters) or a.parameters != b.parameters
                           or a.expression or b.expression):      # an expression does not name the D3 parameters
        ta, tb = a.table(), b.table()             # a deck may write out the automatic values: the printed ones decide
        if ta and tb and ta != tb:
            keys = [k for k in dict.fromkeys([*ta, *tb]) if ta.get(k) != tb.get(k)]
            out.differs.append(f"the D3 parameters differ: {la} {_said(ta, keys)}, {lb} {_said(tb, keys)}")
            out.by_name = True
        elif not (ta and tb):
            words = [f"{label} {'not known' if m.parameters is None else m.parameters or 'automatic'}"
                     for m, label in ((a, la), (b, lb))]
            out.unknown.append(f"the D3 parameters are not compared: {', '.join(words)}")
            out.open_form.append(out.unknown[-1])


def _said(table: Mapping[str, float], keys: Sequence[str]) -> str:
    return " ".join(f"{k} {table[k]:g}" for k in keys if k in table)
