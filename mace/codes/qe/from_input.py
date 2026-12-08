"""A pw.x input as the source of a new calculation (MAG-SPEC §4.9 (b)): the settings a hand-written or hand-edited
input gives back, and the input's structure with its starting spins.

- ``values(inp) -> (values, unread)``: ``{key: {"value", "origin": "input"}}`` for every keyword the input sets that
  MACE reads back into one option, and ``unread``, the sentences of what the input sets and MACE does not read
  (none of it is written silently: the caller prints them). The rules, one per keyword:

  * every ``_G_ROWS`` keyword of ``mace.codes.qe.schema`` that one ``qe.*`` option writes as it is (``mixing_beta``,
    ``nbnd``, ``press``, ...): that option, the value as read (an alias as the writer spells it); ``nr1``-``nr3`` and
    ``nqx1``-``nqx3``: the three counts together, only when all three are set;
  * ``calculation``: ``'scf'`` SP; ``'relax'`` OPT with Relax the cell off; ``'vc-relax'`` OPT with it on;
  * ``nstep``, ``etot_conv_thr`` (Ry to eV), ``forc_conv_thr`` (Ry/bohr to eV/Å) and ``trust_radius_max``
    (bohr to Å): the optimization's limits, as the writer converts them the other way;
  * ``conv_thr`` (Ry to eV) and ``electron_maxstep``: the SCF tolerance and its cycle limit;
  * ``ecutwfc`` as the cutoff itself (never as the pseudopotential family's hint), ``ecutrho`` as the density
    cutoff;
  * ``occupations = 'smearing'``: smearing on, ``smearing`` (default ``'gaussian'``) and ``degauss`` (Ry to eV) as
    the width; ``'fixed'``: smearing off; any other occupation is not read;
  * ``nspin``: 2 is spin-polarized, 1 is not; ``starting_magnetization(i)`` of species ``i`` (with ``nspin = 2``),
    under the species' label (its element when the label is the bare symbol); ``tot_magnetization``: the spin lock;
  * ``nosym = .true.``: symmetry off; ``disk_io``, ``dftd3_threebody``, ``press_conv_thr``, ``cell_dofree``: as read;
  * ``K_POINTS automatic`` (and ``gamma``): the k mesh of ``kmesh_of``; a shifted mesh keeps its grid and the shift is
    listed as not read;
  * the functional and the dispersion: ``intent_from_input`` (``input_dft`` through MACE's names, else the record
    beside the input; ``vdw_corr`` and ``dftd3_version``); no functional is guessed from anything else.

  ``unread`` lists what the input sets that has no such rule: the functional without ``input_dft``, listed
  k-points, a net charge, non-collinear and spin-orbit settings, Hubbard terms, constraints, electric fields,
  explicit occupations, an ``ibrav`` other than 0, the pseudopotential family, fixed atoms, any other keyword, and
  always that the values read count as given (the input does not say which were defaults).
- ``structure(inp, sidecar=None) -> (Structure, note)``: the input's structure with the starting pattern as its
  moments: the signs of each species' ``starting_magnetization`` (``mace.magnetic.states.intended_from_pwi``; a run
  a magnetic study lists keeps a ferromagnetic pattern), the sizes the fraction times the pseudopotential's valence
  charge when the record names the files with their charges, else MACE's table sizes; ``note`` says which (None
  when the input sets no pattern).
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

ORIGIN = "input"
#: an input MACE wrote: the options of its record that a new calculation of its structure keeps as given, whatever
#: their origin (the cutoffs and the k mesh its text fixes; every other derived value is derived again)
RECORD_KEPT = ("qe.ecutwfc", "qe.ecutrho", "kmesh.grid")
#: every value read counts as given: the input does not say which were defaults (always the last entry of ``unread``)
DEFAULTS = "which values were defaults: every value read counts as given"
NO_FUNCTIONAL = "the functional (the input has no input_dft)"
LISTED_K = "the listed k-points (K_POINTS {kind})"
K_SHIFT = "the k-point shift {shift}"
CHARGE = "the net charge (tot_charge = {value})"
NONCOLLINEAR = "the non-collinear and spin-orbit settings"
HUBBARD = "the Hubbard terms"
CONSTRAINTS = "the constraints"
FIELDS = "the electric fields"
OCCUPATIONS = "the explicit occupations"
IBRAV = "the lattice setting ibrav = {value} (the cell is written as its vectors)"
FAMILY = "the pseudopotential family (the files are named: {files})"
FIXED = "the fixed atoms"
OTHER = "{keys}"
#: the starting moments' sizes (the note of ``structure``)
SIZES_VALENCE = ("the starting moments are the input's starting magnetizations times each pseudopotential's "
                 "valence charge")
SIZES_TABLE = ("the starting moments take the input's signs and MACE's table sizes: the pseudopotentials' valence "
               "charges are not known here")

# keys the writer always sets for itself (QE.md Q0 plumbing; the cell and the species are the structure)
_PLUMBING = frozenset({"prefix", "outdir", "wfcdir", "pseudo_dir", "tprnfor", "tstress", "restart_mode", "verbosity",
                       "ibrav", "celldm", "a", "b", "c", "cosab", "cosac", "cosbc", "nat", "ntyp"})
_NONCOLLINEAR = ("noncolin", "lspinorb", "angle1", "angle2", "lforcet", "starting_spin_angle", "report", "lambda")
_HUBBARD = ("lda_plus_u", "lda_plus_u_kind", "hubbard_u", "hubbard_j0", "hubbard_alpha", "hubbard_beta",
            "hubbard_j", "hubbard_occ", "starting_ns_eigenvalue", "u_projection_type", "mixing_fixed_ns")
_CONSTRAINTS = ("constrained_magnetization", "fixed_magnetization", "lambda")
_FIELDS = ("tefield", "dipfield", "lelfield", "lberry", "gate", "edir", "emaxpos", "eopreg", "eamp", "efield",
           "efield_cart", "efield_phase", "gdir", "nppstr", "nberrycyc", "zgate", "relaxz", "block", "block_1",
           "block_2", "block_height", "nextffield", "lorbm")
_TRIPLES = {("nr1", "nr2", "nr3"): "qe.nr", ("nr1s", "nr2s", "nr3s"): "qe.nrs", ("nqx1", "nqx2", "nqx3"): "qe.nqx"}
_CALCULATION = {"scf": ("SP", None), "relax": ("OPT", False), "vc-relax": ("OPT", True)}


def _base(key: str) -> str:
    """``starting_magnetization(2)`` -> ``starting_magnetization``; ``Hubbard_U(1)`` -> ``hubbard_u``."""
    return key.split("(", 1)[0].lower()


def _plain_rows() -> Dict[str, str]:
    """pw.x keyword -> the one ``qe.*`` option that writes it as it is (``_G_ROWS`` rows of one spec, the writer's
    generic rule)."""
    from mace.codes.qe import schema, write
    out = {}
    triples = {n for names in _TRIPLES for n in names}
    for row in schema._G_ROWS:
        if row.where.startswith("CARD:") or len(row.spec) != 1 or row.key in triples:
            continue
        key = row.spec[0]
        if key.startswith("qe.") and key not in write._OWN_RULE:
            out[row.key.lower()] = key
    return out


def _choices(kind: str) -> Dict[str, Tuple[Any, ...]]:
    """The listed values of each choice option of Quantum ESPRESSO's catalog for ``kind``."""
    from mace.codes import schema
    from mace.core.selection import PartialSelection
    try:
        specs = schema.specs_for(PartialSelection(code="qe", calc_type=kind, method=None, dimensionality=None,
                                                  extra={"method_class": "dft"}))
    except Exception:  # boundary: an unloadable catalog checks nothing here; the write checks every value again
        return {}
    return {s.key: tuple(s.choices) for s in specs if s.type == "choice" and s.choices}


def values(inp: Path) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """``(values, unread)`` of the pw.x input ``inp`` (the module docstring has the rule of each keyword)."""
    from mace.codes.qe import read, schema
    from mace.codes.qe.read import intent_from_input, kmesh_of    # module functions, not facet calls (CODES B1)
    from mace.core.units import BOHR_TO_ANGSTROM, RY_TO_EV
    inp = Path(inp)
    p = read.parse_input(inp)
    every: Dict[str, Any] = {}
    for name in p.namelists:
        for k, v in p.namelists[name].items():
            every[k.lower()] = v
    out: Dict[str, Any] = {}
    unread: List[str] = []
    used = set()

    def take(key, value, *keys):
        out[key] = value
        used.update(keys)

    calc = str(every.get("calculation", "scf")).lower()
    kind, vc = _CALCULATION.get(calc, (None, None))
    if kind is not None:
        take("calc_type", kind, "calculation")
        if vc is not None:
            out["opt.cell_relax"] = vc
    kind = kind or "SP"
    plain = _plain_rows()
    for key, value in every.items():
        if key in plain:
            take(plain[key], schema.canonical(plain[key], value), key)
    for names, spec in _TRIPLES.items():
        got = [every.get(n) for n in names]
        if all(isinstance(g, int) and not isinstance(g, bool) for g in got):
            take(spec, list(got), *names)
    number = (int, float)

    def num(key):
        v = every.get(key)
        return float(v) if isinstance(v, number) and not isinstance(v, bool) else None
    if num("nstep") is not None:
        take("opt.max_steps", int(num("nstep")), "nstep")
    if num("etot_conv_thr") is not None:
        take("opt.energy_tol", num("etot_conv_thr") * RY_TO_EV, "etot_conv_thr")
    if num("forc_conv_thr") is not None:
        take("opt.grad_rms_tol", num("forc_conv_thr") * RY_TO_EV / BOHR_TO_ANGSTROM, "forc_conv_thr")
    if num("trust_radius_max") is not None:
        take("opt.trust_radius_max", num("trust_radius_max") * BOHR_TO_ANGSTROM, "trust_radius_max")
    if num("conv_thr") is not None:
        take("scf.energy_tol", num("conv_thr") * RY_TO_EV, "conv_thr")
    if num("electron_maxstep") is not None:
        take("scf.max_cycles", int(num("electron_maxstep")), "electron_maxstep")
    if num("ecutwfc") is not None:
        take("qe.ecutwfc", num("ecutwfc"), "ecutwfc")
    if num("ecutrho") is not None:
        take("qe.ecutrho", num("ecutrho"), "ecutrho")
    if num("press_conv_thr") is not None:
        take("qe.press_conv_thr", num("press_conv_thr"), "press_conv_thr")
    for key, spec in (("disk_io", "qe.disk_io"), ("cell_dofree", "qe.cell_dofree")):
        if isinstance(every.get(key), str):
            take(spec, schema.canonical(spec, every[key]), key)
    if isinstance(every.get("dftd3_threebody"), bool):
        take("qe.dftd3_threebody", every["dftd3_threebody"], "dftd3_threebody")
    if every.get("nosym") is True:
        take("qe.symmetry", "off", "nosym")
    elif every.get("nosym") is False:
        used.add("nosym")
    occ = str(every.get("occupations", "")).lower()
    if occ == "smearing":
        take("scf.smearing", True, "occupations")
        take("qe.smearing", schema.canonical("qe.smearing", str(every.get("smearing", "gaussian"))), "smearing")
        if num("degauss") is not None:
            take("scf.smearing_width", num("degauss") * RY_TO_EV, "degauss")
    elif occ == "fixed":
        take("scf.smearing", False, "occupations")
    nspin = every.get("nspin", 1)
    if nspin in (1, 2):
        take("spin.polarized", nspin == 2, "nspin")
    if num("tot_magnetization") is not None and num("tot_magnetization") > -10000:
        take("spin.lock", int(num("tot_magnetization")), "tot_magnetization")
    species = list(p.species)
    mags: Dict[str, float] = {}
    for i, label in enumerate(species, 1):
        v = p.namelists.get("system", {}).get("starting_magnetization(%d)" % i)
        if isinstance(v, number) and not isinstance(v, bool):
            mags[read.element_of(label) if label == read.element_of(label) else label] = float(v)
    used.update(k for k in every if _base(k) == "starting_magnetization")
    if mags and nspin == 2:
        out["qe.starting_magnetization"] = mags
    intent = intent_from_input(inp)
    used.update(("input_dft", "vdw_corr", "dftd3_version", "london"))
    if intent.method is not None:
        out["method.functional"] = intent.method.name
        out["method.dispersion"] = intent.method.dispersion or "none"
    else:
        unread.append(NO_FUNCTIONAL)
        out["method.dispersion"] = read.dispersion_of(p) or "none"
    k = p.kpoints
    if k is not None and k.kind in ("automatic", "gamma"):
        mesh = kmesh_of(inp)
        if mesh is not None:
            out["kmesh.grid"] = list(mesh.grid)
            if any(mesh.shift):
                unread.append(K_SHIFT.format(shift=" ".join(str(s) for s in mesh.shift)))
    elif k is not None:
        unread.append(LISTED_K.format(kind=k.kind))
    if num("tot_charge") not in (None, 0.0):
        unread.append(CHARGE.format(value=every["tot_charge"]))
    used.add("tot_charge")
    groups = ((_NONCOLLINEAR, NONCOLLINEAR), (_HUBBARD, HUBBARD), (_CONSTRAINTS, CONSTRAINTS), (_FIELDS, FIELDS))
    for keys, text in groups:
        hit = [k for k in every if _base(k) in keys and every[k] not in (False, None, "none", "'none'")]
        used.update(k for k in every if _base(k) in keys)
        if hit and text not in unread:
            unread.append(text)
    cards = set(p.cards)
    if "HUBBARD" in cards and HUBBARD not in unread:
        unread.append(HUBBARD)
    if "CONSTRAINTS" in cards and CONSTRAINTS not in unread:
        unread.append(CONSTRAINTS)
    if occ in ("from_input",) or "OCCUPATIONS" in cards:
        unread.append(OCCUPATIONS)
    if occ and occ not in ("smearing", "fixed", "from_input"):
        unread.append("occupations = '%s'" % occ)
    used.update(("occupations", "smearing", "degauss", "one_atom_occupations"))
    ibrav = every.get("ibrav", 0)
    if ibrav not in (0, None):
        unread.append(IBRAV.format(value=ibrav))
    files = sorted({f for _m, f in p.species.values()})
    if files:
        unread.append(FAMILY.format(files=", ".join(files)))
    if any(tuple(f) != (1, 1, 1) for f in (p.if_pos or ())):
        unread.append(FIXED)
    choices = _choices(kind)
    for key in list(out):
        if key in choices and out[key] not in choices[key] and not isinstance(out[key], bool):
            word = [w for w, spec in plain.items() if spec == key]
            unread.append("%s = %s (not a value MACE writes)" % (word[0] if word else key, out.pop(key)))
    other = sorted(k for k in every if k not in used and k not in _PLUMBING and k not in plain
                   and _base(k) not in _PLUMBING)
    if other:
        unread.append(OTHER.format(keys=", ".join(other)))
    unread.append(DEFAULTS)
    return {k: {"value": v, "origin": ORIGIN} for k, v in out.items()}, unread


def structure(inp: Path, sidecar: Optional[Mapping[str, Any]] = None) -> Tuple[Any, Optional[str]]:
    """(the input's ``Structure`` with its starting pattern as moments, the note on the sizes or None); raises
    ``read.QEInputError`` with the reader's refusal."""
    from mace.codes.qe import read
    from mace.magnetic import sites, states
    inp = Path(inp)
    s = read.input_structure(inp)
    from mace.magnetic import study
    text = read.read_text(inp)
    signs = states.intended_from_pwi(text, set_by_study=study.find(inp) is not None)
    if signs is None or len(signs) != len(s.numbers):
        return s, None
    p = read.parse_input(inp)
    frac: Dict[str, float] = {}
    for i, label in enumerate(p.species, 1):
        v = p.namelists.get("system", {}).get("starting_magnetization(%d)" % i)
        frac[label] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0
    files = (((sidecar or {}).get("run") or {}).get("pseudo") or {}).get("files") or {}
    valence = {el: f.get("z_valence") for el, f in files.items() if isinstance(f, Mapping)}
    labels = list(s.labels or ())
    elements = [sites.symbol(z) for z in s.numbers]
    known = all(isinstance(valence.get(el), (int, float)) for el, g in zip(elements, signs) if g)
    moments = []
    for el, label, g in zip(elements, labels, signs):
        if not g:
            moments.append(0.0)
        elif known:
            moments.append(round(abs(frac.get(label, 0.0)) * float(valence[el]), 6) * g)
        else:
            moments.append(float(sites.DEFAULT_MOMENT_MUB.get(el, sites.TURNED_ON_MUB)) * g)
    return dataclasses.replace(s, magmoms=tuple(float(m) for m in moments)), SIZES_VALENCE if known else SIZES_TABLE
