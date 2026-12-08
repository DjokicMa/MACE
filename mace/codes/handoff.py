"""The handoff check between runs (CODES contract §13; CORE §12; MIXED §2; SPEC §5.6; decisions 43-45, 53, 56).

``check_handoff`` answers whether a finished run can seed a child calculation, in another code or the
same one, and with what: the order of CODES §13 (parent state, ``offer()``, the child code's
``accepts_handoff``, restart-dependent kinds, the FREQ geometry ask, the MD supercell asks 5b and 5c,
the intent) and step 6b, which offers the final intent of a cross-code edge through the child code's
``offer()``. The first refusal wins and is returned as it is (the same strings on every surface, R-3).
``check_edge`` is its plan-time twin: no parent run, so step 1 is skipped and steps 2-6b are the same
function (``_edge``, MIXED §2.8). ``parent_structure`` reads the structure a parent gives (a chosen MD
frame for a trajectory, CORE §3); ``ladder_data`` and ``FUNCTIONAL_EQUIV`` are the per-pair data of the
closest-match ladder (CORE §8): CRYSTAL <-> QE from ``mace.methods``' names, every other pair the empty
table (the ladder then matches equal names and the candidates' own rungs, and never refuses, decision 53).

A parent's files are found by content (CODES B2): the files ``<work_dir>/<job_name>.*``, in sorted
order, the first one the code's ``claims_output`` accepts being the output and the first one its
``claims_input`` accepts the input. The texts below are this module's constants (CODES R-1); a later
owner of ``core/refusal.py`` may move them into its templates (the precedent of CODES §15).

The answers a check cannot give alone (MIXED §2.3) come from ``child.settings["handoff"]`` (the step's
``handoff`` object): ``md_supercell`` (use | stop), ``dispersion_drop`` (drop | refuse), ``lammps_supercell``
(rule | parent) and ``freq_geometry``, whose keyword wins. A method part the user set for the step
(``settings["method_set"]``, ``settings["dispersion_set"]``) wins over the ladder (MIXED §2.2a).

Imports: the standard library, ``mace.core``, ``mace.codes`` and ``mace.codes.base`` at module level
(CODES L6); ``mace.codes.versions``, ``mace.methods``, Setup, the phonopy parent rules, ``crystal.detect``, the
CRYSTAL reader, ``d12_calc_elastic`` and LAMMPS's writer inside the functions that need them.
"""
import dataclasses
import functools
import glob
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from mace import codes
from mace.codes.base import has_facet, offer
from mace.core import handoff as core_handoff
from mace.core.calc_types import base_kind, get_kind
from mace.core.calculation import CalculationSpec, intent_of
from mace.core.handoff import DISPERSION_DROP, KMESH_NOT_CARRIED, Ask, HandoffVerdict
from mace.core.intent import Intent
from mace.core.methods import MethodDescriptor
from mace.core.refusal import KMESH_OWN_RULE, Refusal, RefusedError
from mace.core.run import RunHandle
from mace.core.selection import OfferContext
from mace.core.structure import Structure
from mace.core.trajectory import FrameChoice, FrameRule, select_frames

__all__ = ["FUNCTIONAL_EQUIV", "ladder_data", "parent_structure", "check_handoff", "check_edge"]

# --- texts (CODES R-1) ----------------------------------------------------------------------------
NO_PARENT_STRUCTURE = "MACE cannot read a structure from the {parent} run {job}: check that it finished"
FRAME_IGNORED = "the parent is not a trajectory, so the frame rule {rule} is ignored"
FRAME_NOT_AVAILABLE = "the frame rule {rule} does not fit the {parent} run {job}: {why}"
NO_PARENT_OUTPUT = "the {parent} run {job} has no output MACE can read"
PARENT_NOT_COMPLETED = "the {parent} run {job} did not complete (its status is {status})"
# run_refusals' "why" for a geometry handed to another code (its default is phonopy's)
FOREIGN_CHILD_WHY = "another code would start from it"
RESTART_NEEDS_SAME_CODE = ("{kind} in {child} reads the wavefunction of a {child} SCF run, and this parent ran in "
                           "{parent}: run an SP in {child} first")
FREQ_QUESTION = ("FREQ needs an energy minimum in {child}, and this geometry comes from {source}: reoptimize it in "
                 "{child} first, or run FREQ on it as it is")
FREQ_DIRECT = "FREQ runs on this geometry as it is, so the run is recorded as nonstationary"
FREQ_REOPTIMIZE = "an OPT in {child} runs before FREQ"
# step 5b (ruling 11; MIXED §7): an MD frame (or an unfolded final structure) that is an M-copy supercell
MD_SUPERCELL_QUESTION = "the MD frame is a supercell of {m} copies ({n} atoms): run {child} on it, or stop"
MD_SUPERCELL_QUESTION_PLAN = "the MD frames of {parent} are supercells: run {child} on such a frame, or stop"
MD_SUPERCELL_STOP = "the MD frame is a supercell of {m} copies and this step was set to stop: no {child} run is made"
MD_SUPERCELL_USE = "the {child} step runs on the MD supercell of {m} copies ({n} atoms)"
# step 5c (LK37, B6 "a"): the applied default of the lammps_supercell ask
LAMMPS_SUPERCELL_RULE = ("the {child} step uses the supercell rule for its own structure (set "
                         "handoff.lammps_supercell to parent to keep yours)")
# step 6 (MIXED §2.2a, §2.6)
METHOD_SET_FOR_STEP = "{child} runs {name}, set for this step, instead of the match for the parent's {source}"
MAGMOMS_NOT_READ = ("the {parent} run's Mulliken spins do not list one row per atom ({rows} rows, {atoms} atoms), "
                    "so no magnetic moments are carried")
NO_DISPERSION = "no dispersion correction"      # METHOD_SET_FOR_STEP's {name} for a dispersion the user set to none

FREQ_CHOICES = ("reoptimize", "direct")
MD_SUPERCELL_CHOICES = ("use", "stop")
LAMMPS_SUPERCELL_CHOICES = ("rule", "parent")
# the step answers a check reads (MIXED §2.3, §2.5a): key -> choices; the first of md_supercell's is not its default
HANDOFF_ANSWERS: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    "freq_geometry": FREQ_CHOICES, "md_supercell": MD_SUPERCELL_CHOICES, "dispersion_drop": DISPERSION_DROP,
    "lammps_supercell": LAMMPS_SUPERCELL_CHOICES})
# the answers in words, beside their choices: a run's hand-off record prints one line per answer, "<label>: <words>"
# (``mace workflow --status``, the Workflows view, the Properties tab's run strip); an unknown key or value prints as
# it is stored
ANSWER_LABELS = {"frame": "Frame", "freq_geometry": "FREQ geometry", "md_supercell": "MD supercell",
                 "dispersion_drop": "Dispersion"}
ANSWER_WORDS = {("freq_geometry", "reoptimize"): "reoptimized first",
                ("freq_geometry", "direct"): "as read (no reoptimization)",
                ("md_supercell", "use"): "used", ("md_supercell", "stop"): "refused",
                ("dispersion_drop", "drop"): "dropped", ("dispersion_drop", "refuse"): "refused"}
_MODULE_KINDS = ("ELASTIC", "EOS", "QHA", "CPHF")      # CRYSTALOptToD12.follow_up_check's interactive kinds
_MAGMOM_SOURCE = {"crystal": "mulliken"}               # where a code's final moments come from (CORE §12 H1)
_KMESH_CHILDREN = frozenset({"qe"})                    # children that take the parent's KMesh (MIXED §2.4 item 4)
_NOT_CARRIED_FROM = {"qe": ("pseudopotentials",)}      # listed on every foreign DFT edge from that code (MIXED §2.1)
_SUPERCELL_MD_CODES = frozenset({"lammps"})            # whose MD frames can be supercells at plan time (MIXED §2.8)
from mace.core.structure import MOMENT_KNOWN_MUB as _MOMENT_MIN  # noqa: E402  (μB; a smaller moment is none)


# --- the ladder data (CORE §8; CODES §13; MIXED §2.2) ---------------------------------------------

FUNCTIONAL_EQUIV: Mapping[str, Mapping[str, str]] = MappingProxyType({})   # parent functional -> {child code: name}


@dataclasses.dataclass(frozen=True)
class _TableLadder:
    """``LadderData`` from ``FUNCTIONAL_EQUIV`` alone: no base, family, rung, default or closeness."""
    parent_code: str
    child_code: str

    def equivalent(self, a: str, b: str) -> bool:
        return FUNCTIONAL_EQUIV.get(a, {}).get(self.child_code) == b

    def base(self, name: str) -> Optional[str]:
        return None

    def family(self, name: str) -> Optional[str]:
        return None

    def closeness(self, name: str) -> Sequence[str]:
        return ()

    def rung(self, name: str) -> Optional[str]:
        return None

    def default_for(self, rung: str) -> Optional[str]:
        return None


# The pairs with ladder data: both codes run DFT, and every name either offers is a mace.methods name.
_DFT_PAIRS = frozenset({("crystal", "qe"), ("qe", "crystal")})

# The child code's MACE default functional per rung (CORE §8.1 default_for): QE's as contracts/QE.md:329 gives it
# (hybrid HSE06, GGA PBE, meta-GGA SCAN "when libxc", LDA none; a default the build does not offer is no candidate,
# so the ladder passes over it); CRYSTAL's hybrid is decision 43's HSE06 and its other rungs mirror QE's (no
# contract names them; they only break ties after C2's closeness).
_RUNG_DEFAULTS: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "qe": MappingProxyType({"hybrid": "HSE06", "GGA": "PBE", "meta-GGA": "SCAN"}),
    "crystal": MappingProxyType({"hybrid": "HSE06", "GGA": "PBE", "meta-GGA": "SCAN"}),
})

# Families (ME3 step 3): rows of same-family names on one rung, as FUNCTIONAL_CATEGORIES' descriptions in
# mace/codes/crystal/d12/d12_constants.py relate them (line of each description). A name in no row has no family.
_FAMILY_ROWS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("PBE", ("PBE", "PBESOL")),                     # :800 "Perdew-Burke-Ernzerhof", :801 "PBE revised for solids"
    ("PBE", ("PBE0", "PBESOL0", "PBE0-13")),        # :841 "PBE hybrid", :842 "PBEsol hybrid", :843 "PBE0 with 1/3 HF"
    ("HSE", ("HSE06", "HSEsol")),                   # :844 "Heyd-Scuseria-Ernzerhof screened hybrid", :845 "HSE for
                                                    #  solids"; CORE §8.1's example "HSEsol" -> HSEsol, HSE06
    ("B3LYP", ("B3LYP", "B3PW")),                   # :838 "Becke 3-parameter hybrid", :839 "Becke 3-parameter with
                                                    #  PW91 correlation"
    ("SCAN", ("SCAN", "r2SCAN")),                   # :874 SCAN, :875 "Regularized SCAN"
    ("SCAN", ("SCAN0", "r2SCAN0", "r2SCANh", "r2SCAN50")),   # :876 "SCAN hybrid", :877-879 "r2SCAN hybrid"
)
# C2's per-rung cross-family groups (CORE §8.2 ME3 step 4: "global hybrid -> global hybrid, screened -> screened,
# meta-GGA hybrid -> meta-GGA hybrid"): global = the hybrids whose description gives one fixed "% HF" (:838-853;
# the category is "Global and range-separated hybrid functionals", :810); screened = HSE06 (:844 "screened
# hybrid") and HSEsol (:845); meta-GGA hybrid = mace.methods.dft.MGGA_HYBRID (dft.py:31).
_GLOBAL_HYBRIDS = ("B3LYP", "B3PW", "PBE0", "PBESOL0", "PBE0-13", "mPW1PW91", "mPW1K", "B1WC", "WC1LYP", "SOGGA11X")
_SCREENED_HYBRIDS = ("HSE06", "HSEsol")
# The HF exchange fraction (%) of each hybrid in a row or group, as its description prints it (d12_constants.py
# :838-853, :876-894; the same numbers as dft.py's MGGA_HYBRID comments): closeness orders by the nearest fraction.
_HF_PERCENT: Mapping[str, float] = MappingProxyType({
    "B3LYP": 20, "B3PW": 20, "PBE0": 25, "PBESOL0": 25, "PBE0-13": 33.33, "mPW1PW91": 25, "mPW1K": 42.8,
    "B1WC": 16, "WC1LYP": 16, "SOGGA11X": 40.15, "SCAN0": 25, "r2SCANh": 10, "r2SCAN0": 25, "r2SCAN50": 50,
    "M05": 28, "M052X": 56, "M06": 27, "M062X": 54, "M06HF": 100, "revM06": 40.41, "MN15": 44, "B1B95": 28,
    "mPW1B95": 31, "mPW1B1K": 44, "PW6B95": 28, "PWB6K": 46})


@functools.lru_cache(maxsize=None)
def _groups() -> Tuple[Tuple[str, ...], ...]:
    from mace.methods.dft import MGGA_HYBRID
    return (_GLOBAL_HYBRIDS, _SCREENED_HYBRIDS, tuple(MGGA_HYBRID))


def _by_fraction(name: str, names: Sequence[str]) -> List[str]:
    """``names`` by the nearest HF fraction to ``name``'s (a fraction either lacks: last), then as listed."""
    me = _HF_PERCENT.get(name)

    def gap(n):
        other = _HF_PERCENT.get(n)
        return abs(me - other) if me is not None and other is not None else float("inf")
    return sorted(names, key=lambda n: (gap(n), names.index(n)))


@functools.lru_cache(maxsize=None)
def _closeness(name: str) -> Tuple[str, ...]:
    """The name, its family row's other names, then its rung's C2 group (each closest first)."""
    out = [name]
    for _, row in _FAMILY_ROWS:
        if name in row:
            out += _by_fraction(name, [n for n in row if n != name])
    for group in _groups():
        if name in group:
            out += _by_fraction(name, [n for n in group if n not in out])
    return tuple(out)


@dataclasses.dataclass(frozen=True)
class _DftLadder(_TableLadder):
    """``LadderData`` for CRYSTAL <-> QE: ``mace.methods``' names, bases and rungs, the family rows and C2 groups
    above, and the child code's rung defaults (MIXED §2.2; ``FUNCTIONAL_EQUIV`` stays empty, X-n1)."""

    def equivalent(self, a: str, b: str) -> bool:
        return a == b or super().equivalent(a, b)

    def base(self, name: str) -> Optional[str]:
        from mace.methods.dft import base_functional
        return base_functional(name)

    def family(self, name: str) -> Optional[str]:
        n = self.base(name) or name
        return next((fam for fam, row in _FAMILY_ROWS if n in row), None)

    def closeness(self, name: str) -> Sequence[str]:
        return _closeness(name)

    def rung(self, name: str) -> Optional[str]:
        from mace.methods import descriptor
        d = descriptor(name)
        return None if d is None else d.rung

    def default_for(self, rung: str) -> Optional[str]:
        return _RUNG_DEFAULTS.get(self.child_code, {}).get(rung)


def ladder_data(parent_code: str, child_code: str) -> _TableLadder:
    """The ladder data of one code pair (a ``mace.core.methods.LadderData``): CRYSTAL <-> QE's own data, else the
    table of ``FUNCTIONAL_EQUIV`` alone (a same-code pair, any LAMMPS pair)."""
    if (parent_code, child_code) in _DFT_PAIRS:
        return _DftLadder(parent_code, child_code)
    return _TableLadder(parent_code, child_code)


# --- the parent's files and structure -------------------------------------------------------------

def _run_files(backend: Any, parent: RunHandle) -> Tuple[Optional[Path], Optional[Path]]:
    """(output, input) of ``parent``, recognized by content; either may be None."""
    if not parent.work_dir or not parent.job_name:
        return None, None
    try:
        candidates = sorted(p for p in Path(parent.work_dir).glob(glob.escape(parent.job_name) + ".*") if p.is_file())
    except OSError:
        return None, None
    out = inp = None
    for p in candidates:
        if out is None:
            try:
                with open(p, "rb") as fh:
                    head = fh.read(codes.HEAD_BYTES)
            except OSError:
                head = None
            if head is not None and backend.claims_output(p, head):
                out = p
        if inp is None:
            try:
                with open(p, "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read(codes.INPUT_TEXT_CAP)
            except OSError:
                text = None
            if text is not None and backend.claims_input(p, text):
                inp = p
        if out is not None and inp is not None:
            break
    return out, inp


def _parent_structure(backend: Any, parent: RunHandle, frame: Optional[FrameRule], out: Optional[Path],
                      inp: Optional[Path]) -> Tuple[Structure, Optional[FrameChoice], Tuple[str, ...]]:
    if has_facet(backend, "dynamics"):
        ref = backend.trajectory_of(parent)
        if ref is not None:
            rule = frame or FrameRule("representative")
            thermo = backend.thermo_series(parent)
            try:        # a rule that does not fit the trajectory is a refusal, never an exception (CODES §13)
                choice = select_frames(ref, thermo, rule)
                i = choice.indices[0]
                s = backend.frame(parent, i)
            except (IndexError, ValueError, TypeError) as exc:
                raise RefusedError([Refusal(FRAME_NOT_AVAILABLE.format(rule=rule.text(), parent=backend.label,
                                                                       job=parent.job_name, why=exc),
                                            axis="source", value=parent.code, code=parent.code,
                                            category="handoff")]) from None
            s = s.with_provenance(*choice.as_provenance(i), ("trajectory_sha256", ref.sha256))
            return s, choice, choice.notes
    notes = () if frame is None else (FRAME_IGNORED.format(rule=frame.text()),)
    s = backend.final_structure(out) if out is not None else None
    if s is None and inp is not None:
        s = backend.input_structure(inp)
    if s is None:
        raise RefusedError([Refusal(NO_PARENT_STRUCTURE.format(parent=backend.label, job=parent.job_name),
                                    axis="source", value=parent.code, code=parent.code, category="handoff")])
    return s, None, notes


def parent_structure(parent: RunHandle, *, frame: Optional[FrameRule] = None
                     ) -> Tuple[Structure, Optional[FrameChoice], Tuple[str, ...]]:
    """(structure, frame choice, notes) a parent run gives (CODES §13 H4; CORE §3, §12 H3).

    A parent whose code has the ``dynamics`` facet and a trajectory: the frame ``frame`` picks (by default
    ``FrameRule("representative")``), with its provenance and the trajectory's sha256; a ``sample`` rule
    keeps every index in the choice and returns the first frame. Otherwise the output's final structure,
    else the input's (a deck as its own parent), with a note when a frame rule was given; ``RefusedError``
    when neither gives one, or when the frame rule does not fit the trajectory (``FRAME_NOT_AVAILABLE``).
    ``UnknownCode``/``CodeUnavailable`` for a parent code that cannot be loaded.
    """
    b = codes.get(parent.code)
    out, inp = _run_files(b, parent)
    return _parent_structure(b, parent, frame, out, inp)


def _crystal_moments(out: Path, structure: Structure, label: str) -> Tuple[Structure, Tuple[str, ...]]:
    """The final Mulliken spins (μB, signed) of a CRYSTAL output as ``structure``'s moments, row i -> atom i
    (MIXED §2.6: the last ALPHA-BETA block lists every atom of the printed cell). No block, or no spin of at
    least ``_MOMENT_MIN``: none; a row count other than the atom count: none, with ``MAGMOMS_NOT_READ``."""
    from mace.phonopy_bridge.parent import final_mulliken_spins
    try:
        rows = final_mulliken_spins(Path(out).read_text(errors="replace"))
    except OSError:
        return structure, ()
    if not rows:
        return structure, ()
    if len(rows) != len(structure.numbers):
        return structure, (MAGMOMS_NOT_READ.format(parent=label, rows=len(rows), atoms=len(structure.numbers)),)
    spins = tuple(float(spin) for _, _, spin in rows)
    if not any(abs(m) >= _MOMENT_MIN for m in spins):
        return structure, ()
    return dataclasses.replace(structure, magmoms=spins), ()


# where a foreign child's moments come from when the parent's final_structure reads none (MIXED §2.6; MX-C10)
_PARENT_MAGMOMS: Dict[str, Callable[..., Tuple[Structure, Tuple[str, ...]]]] = {"crystal": _crystal_moments}


# --- step 1: the parent's state -------------------------------------------------------------------

def _crystal_parent_state(backend: Any, parent: RunHandle, child: CalculationSpec, out: Optional[Path],
                          inp: Optional[Path]) -> List[Refusal]:
    """Today's CRYSTAL rules (CODES §13 note of 2026-10-29): a deck cannot seed a properties kind; a
    same-code ELASTIC, EOS, QHA or CPHF child needs ``d12_calc_elastic.parent_refusals``'s finished OPT
    or SP; a foreign child needs ``run_refusals``' finished OPT or SP; other same-code kinds pass."""
    if out is None:
        if inp is not None and get_kind(child.calc_type).stage == "properties":
            from mace.gui.setup import deck_properties_refusal
            return [Refusal(deck_properties_refusal(str(inp), child.calc_type), axis="source", value=parent.code,
                            code="crystal", category="handoff")]
        return []
    if child.code == parent.code:
        if base_kind(child.calc_type) not in _MODULE_KINDS:
            return []
        from mace.codes.crystal.d12 import d12_calc_elastic
        pairs = d12_calc_elastic.parent_refusals(str(out))
    else:
        from mace.phonopy_bridge.parent import run_refusals
        from mace.codes.crystal.detect import is_frequency_output, is_optimization_output
        text = Path(out).read_text(errors="replace")
        pairs = run_refusals(text, is_optimization_output(text), is_frequency_output(text), why=FOREIGN_CHILD_WHY,
                             freq_hint="")
    return [Refusal(message, axis="source", value=code, code="crystal", category="handoff") for code, message in pairs]


def _parent_state(backend: Any, parent: RunHandle, child: CalculationSpec, out: Optional[Path],
                  inp: Optional[Path]) -> List[Refusal]:
    """Any other code: the parent's output must exist and ``classify`` must call it completed."""
    def refuse(text):
        return [Refusal(text, axis="source", value=parent.code, code=parent.code, category="handoff")]
    if out is None:
        return refuse(NO_PARENT_OUTPUT.format(parent=backend.label, job=parent.job_name))
    status = backend.classify(out)[0]
    if status != "completed":
        return refuse(PARENT_NOT_COMPLETED.format(parent=backend.label, job=parent.job_name, status=status))
    return []


_PARENT_STATE: Dict[str, Callable[..., List[Refusal]]] = {"crystal": _crystal_parent_state}


# --- steps 5b and 5c: the supercell asks ----------------------------------------------------------

def _supercell_copies(structure: Optional[Structure]) -> int:
    """M = n1·n2·n3 from the ``("supercell_copies", "n1 n2 n3")`` provenance pair (absent or unreadable: 1)."""
    value = None if structure is None else dict(structure.provenance).get("supercell_copies")
    try:
        n = [int(x) for x in str(value).split()] if value else []
    except ValueError:
        return 1
    m = 1
    for x in n:
        m *= x
    return m if len(n) == 3 and m > 0 else 1


def _lammps_supercell_ask(parent_options: Optional[Mapping[str, Any]], structure: Optional[Structure],
                          answered: Optional[str], *, child_label: str,
                          supercell: bool) -> Tuple[Optional[Ask], Tuple[str, ...]]:
    """LK37's ask (``lammps.write.supercell_ask``) for a child that is itself a supercell (Q-B6 (a)); a folded child
    keeps the user's supercell with no ask. Unanswered, the default ``rule`` applies with its note."""
    if answered is None and not supercell:
        return None, ()
    from mace.codes.lammps import write
    ask = write.supercell_ask(parent_options, structure, answered=answered)
    if ask is None or answered is not None:
        return ask, ()
    return dataclasses.replace(ask, answered=ask.default), (LAMMPS_SUPERCELL_RULE.format(child=child_label),)


# a same-code edge's own asks, by code (MIXED §2.3 step 5c; X-M5)
_SAME_CODE_ASKS: Dict[str, Callable[..., Tuple[Optional[Ask], Tuple[str, ...]]]] = {"lammps": _lammps_supercell_ask}


def _lammps_supercell_atoms(backend: Any, calc: CalculationSpec, structure: Structure) -> int:
    from mace.codes.lammps import write
    return write.supercell_atoms(backend, calc, structure)


# the written MD supercell's atom count at plan time, by code (the codes of _SUPERCELL_MD_CODES)
_SUPERCELL_ATOMS: Dict[str, Callable[[Any, CalculationSpec, Structure], int]] = {"lammps": _lammps_supercell_atoms}


def md_supercell_atoms(code: str, calc: CalculationSpec, structure: Optional[Structure],
                       options: Optional[Mapping[str, Any]] = None) -> Optional[int]:
    """The atom count of the supercell an MD step of ``code`` (``calc``, with its ``options`` as the user set them)
    writes for ``structure``, an input structure of the plan, so the plan's md_supercell question can say it before
    the step runs. None for a code whose MD frames are not supercells, no structure, or a structure the code's writer
    refuses (that refusal comes when the step is written)."""
    count = _SUPERCELL_ATOMS.get(code)
    if count is None or structure is None:
        return None
    planned = {k: {"value": v, "origin": "user"} for k, v in (options or {}).items()}
    calc = dataclasses.replace(calc, settings=dict(calc.settings, options=planned))
    try:
        return count(codes.get(code), calc, structure)
    except (RefusedError, ValueError, KeyError):
        return None


def _sidecar_options(parent: RunHandle) -> Optional[Mapping[str, Any]]:
    """The parent's recorded ``run.options`` in its sidecar ``<work_dir>/<job_name>.mace.json`` (LAMMPS.md L1)."""
    if not parent.work_dir or not parent.job_name:
        return None
    try:
        doc = json.loads((Path(parent.work_dir) / (parent.job_name + ".mace.json")).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    run = doc.get("run") if isinstance(doc, dict) else None
    options = run.get("options") if isinstance(run, dict) else None
    return options if isinstance(options, Mapping) else None


# --- the check ------------------------------------------------------------------------------------

def _refused(refusals: Sequence[Refusal], inserts: Tuple[str, ...] = ()) -> HandoffVerdict:
    return HandoffVerdict("refused", refusals=tuple(refusals), inserts=inserts)


def _candidates(caps: Any, method: Optional[MethodDescriptor], *, code: Optional[str] = None,
                kind: Optional[str] = None, structure: Optional[Structure] = None,
                ctx: Optional[OfferContext] = None) -> List[MethodDescriptor]:
    """The child code's offered methods of ``method``'s class, as descriptors. With ``code``, only the names its
    ``offer()`` passes for ``kind`` on ``structure`` in ``ctx``: a name the site's build lacks (a libxc functional
    without libxc) is no candidate, so the ladder moves on instead of refusing at 6b (MIXED §2.2, X-M2)."""
    if method is None:
        return []
    cls = method.method_class
    entry = caps.method_classes.get(cls)
    if entry is None or entry[0] == "unsupported" or cls not in caps.models:
        return []
    from mace.methods import descriptor
    out = []
    for name in caps.models[cls].names:
        f = caps.functionals.get(name)
        if f is not None and not f[0]:
            continue
        d = descriptor(name)
        if d is None:
            continue
        if code is not None and isinstance(offer(code, kind, structure, Intent(method=d), ctx=ctx), Refusal):
            continue
        out.append(d)
    return out


def _answers(given: Any, freq_geometry: Optional[str], where: str) -> Dict[str, Optional[str]]:
    """The step's answers (``HANDOFF_ANSWERS``) from its ``handoff`` object; the ``freq_geometry`` keyword wins.
    Other keys of the object are not answers and are ignored. ``ValueError`` for a value outside its choices."""
    if given is None:
        given = {}
    if not isinstance(given, Mapping):
        raise ValueError("%s: the step's handoff answers must be a mapping, not %s" % (where, type(given).__name__))
    out: Dict[str, Optional[str]] = {}
    for key, choices in HANDOFF_ANSWERS.items():
        value = freq_geometry if key == "freq_geometry" and freq_geometry is not None else given.get(key)
        if value is not None and value not in choices:
            raise ValueError("%s: handoff.%s must be None, %s, not %r"
                             % (where, key, " or ".join(repr(c) for c in choices), value))
        out[key] = value
    return out


def _user_method(mapped: MethodDescriptor, child: CalculationSpec, parent_method: Optional[MethodDescriptor],
                 label: str) -> Tuple[MethodDescriptor, Tuple[str, ...], Tuple[str, ...]]:
    """§2.2a: the method parts the user set for the step win over the ladder's. (method, kept parts, notes)."""
    method_set = child.settings.get("method_set") is True
    dispersion_set = child.settings.get("dispersion_set") is True
    own = child.method
    if own is None or not (method_set or dispersion_set):
        return mapped, (), ()
    method, parts, notes = mapped, [], []
    if method_set:
        method = own if own.composite is not None else dataclasses.replace(own, dispersion=mapped.dispersion)
        parts.append("functional")
        if own.composite is not None:           # a 3c composite's own dispersion is part of the method
            parts.append("dispersion")
        if own.name != mapped.name and parent_method is not None:
            notes.append(METHOD_SET_FOR_STEP.format(child=label, name=own.name, source=parent_method.name))
    if dispersion_set and own.composite is None:
        method = dataclasses.replace(method, dispersion=own.dispersion)
        if "dispersion" not in parts:
            parts.append("dispersion")
        source = parent_method.dispersion if parent_method is not None else None
        if own.dispersion != mapped.dispersion and source is not None:
            notes.append(METHOD_SET_FOR_STEP.format(child=label, name=own.dispersion or NO_DISPERSION, source=source))
    return method, tuple(parts), tuple(notes)


def _edge(parent_code: str, parent_kind: Optional[str], structure: Optional[Structure], parent_intent: Intent,
          child: CalculationSpec, *, ctx: OfferContext, frame_choice: Optional[FrameChoice],
          answers: Mapping[str, Optional[str]], parent: Optional[RunHandle] = None, notes: Sequence[str] = (),
          parent_options: Optional[Mapping[str, Any]] = None, plan: bool = False) -> HandoffVerdict:
    """Steps 2-6b of CODES §13 with 5b and 5c (MIXED §2.3), shared by ``check_handoff`` and ``check_edge``."""
    b = codes.get(parent_code)
    foreign = parent_code != child.code

    # 2. offer() of the child's own intent
    own = intent_of(child)
    o = offer(child.code, child.calc_type, structure, own, ctx=ctx)
    if isinstance(o, Refusal):
        return _refused([o])

    # 3. what the child code needs from the parent (no parent run at plan time)
    cb = codes.get(child.code)
    refusals = cb.accepts_handoff(child, parent, parent_code)
    if refusals:
        return _refused(refusals)

    # 4. restart-dependent kinds need a same-code SCF parent
    if foreign and get_kind(child.calc_type).stage == "properties":
        fix = "SP@" + child.code
        return _refused([Refusal(RESTART_NEEDS_SAME_CODE.format(kind=child.calc_type, child=cb.label, parent=b.label),
                                 axis="source", value=parent_code, code=child.code, category="handoff", fix=fix)],
                        inserts=(fix,))

    # 5. FREQ on a foreign or MD geometry
    out_notes: List[str] = list(notes)
    asks: List[Ask] = []
    inserts: Tuple[str, ...] = ()
    md_parent = base_kind(parent_kind) == "MD" if plan and parent_kind else frame_choice is not None
    freq = answers.get("freq_geometry")
    if base_kind(child.calc_type) == "FREQ" and (foreign or md_parent):
        source = "an MD frame" if md_parent else "a %s run" % b.label
        asks.append(Ask("freq_geometry", FREQ_QUESTION.format(child=cb.label, source=source), FREQ_CHOICES,
                        "reoptimize", answered=freq))
        if freq == "direct":
            out_notes.append(FREQ_DIRECT)
        elif freq == "reoptimize":
            inserts = ("OPT@" + child.code,)
            out_notes.append(FREQ_REOPTIMIZE.format(child=cb.label))

    # 5b. an MD supercell into a non-MD step (ruling 11): asked, never applied silently
    if base_kind(child.calc_type) != "MD":
        answered = answers.get("md_supercell")
        if plan:
            if parent_code in _SUPERCELL_MD_CODES and md_parent:
                asks.append(Ask("md_supercell", MD_SUPERCELL_QUESTION_PLAN.format(parent=b.label, child=cb.label),
                                MD_SUPERCELL_CHOICES, "stop", answered=answered))
        else:
            m = _supercell_copies(structure)
            if m > 1:
                n = len(structure.numbers)
                asks.append(Ask("md_supercell", MD_SUPERCELL_QUESTION.format(m=m, n=n, child=cb.label),
                                MD_SUPERCELL_CHOICES, "stop", answered=answered))
                if answered == "stop":
                    return _refused([Refusal(MD_SUPERCELL_STOP.format(m=m, child=cb.label), axis="source",
                                             value=parent_code, code=child.code, category="handoff")])
                if answered == "use":
                    out_notes.append(MD_SUPERCELL_USE.format(child=cb.label, m=m, n=n))

    # 5c. a same-code edge's own asks (LAMMPS: the user's parent supercell, LK37)
    hook = None if foreign else _SAME_CODE_ASKS.get(child.code)
    if hook is not None:
        supercell = md_parent if plan else (structure is not None
                                            and "supercell_copies" in dict(structure.provenance))
        ask, extra = hook(parent_options, structure, answers.get("lammps_supercell"), child_label=cb.label,
                          supercell=supercell)
        if ask is not None:
            asks.append(ask)
        out_notes.extend(extra)

    # 6. the intent
    status, intent, kmesh = "ok", own, None
    subs: Tuple[Any, ...] = ()
    not_carried: Tuple[str, ...] = ()
    if foreign:
        p_intent = parent_intent
        if plan and structure is None and p_intent.kmesh is not None:     # the run maps it onto its structure
            p_intent = dataclasses.replace(p_intent, kmesh=None)
        caps = cb.capabilities
        takes_mesh = child.code in _KMESH_CHILDREN and structure is not None
        m = core_handoff.map_intent(
            p_intent, parent_code=parent_code, child_code=child.code, data=ladder_data(parent_code, child.code),
            child_candidates=_candidates(caps, p_intent.method, code=child.code, kind=child.calc_type,
                                         structure=structure, ctx=ctx),
            supported_dispersion=caps.dispersion, supported_corrections=caps.corrections,
            child_cell=structure.lattice if takes_mesh else None, child_pbc=structure.pbc if takes_mesh else None,
            child_label=cb.label, dispersion_limits=caps.dispersion_limits,
            dispersion_drop=answers.get("dispersion_drop") or "drop", supported_spin_modes=caps.spin_modes or None)
        not_carried = m.not_carried
        mapped_notes = list(m.notes)
        if m.intent.method is None:
            status = "geometry_only"
            if p_intent.kmesh is not None and "k mesh" not in not_carried:    # the mesh is dropped too
                not_carried += ("k mesh",)
        else:
            if child.code not in _KMESH_CHILDREN and p_intent.kmesh is not None:     # the child's own mesh rule
                not_carried = tuple(x for x in not_carried if x != "k mesh")
                mapped_notes = [n for n in mapped_notes if n != KMESH_NOT_CARRIED] + [KMESH_OWN_RULE.format(
                    child=cb.label)]
            not_carried += tuple(x for x in _NOT_CARRIED_FROM.get(parent_code, ()) if x not in not_carried)
        if (structure is not None and not caps.spin_modes and "magnetic moments" not in not_carried
                and any(abs(x) >= _MOMENT_MIN for x in structure.magmoms)):
            not_carried += ("magnetic moments",)
        if m.intent.method is not None:
            method, kept, set_notes = _user_method(m.intent.method, child, p_intent.method, cb.label)
            final = dataclasses.replace(m.intent, method=method)
            # 6b. the final intent is offered through the child's offer()
            o = offer(child.code, child.calc_type, structure, final, ctx=ctx)
            if isinstance(o, Refusal):
                return _refused([o])
            intent, kmesh = final, final.kmesh
            subs = tuple(s for s in m.substitutions if s.part not in kept)
            out_notes.extend(mapped_notes)
            out_notes.extend(set_notes)
    if any(a.answered is None for a in asks):
        status = "ask"
    return HandoffVerdict(status, structure=structure, intent=intent, kmesh=kmesh, notes=tuple(out_notes),
                          substitutions=subs, not_carried=not_carried, asks=tuple(asks), inserts=inserts,
                          frame=frame_choice)


def check_handoff(parent: RunHandle, child: CalculationSpec, *, ctx: Optional[OfferContext] = None,
                  frame: Optional[FrameRule] = None, freq_geometry: Optional[str] = None) -> HandoffVerdict:
    """Whether ``parent`` can seed ``child``, and with what (CODES §13, the one signature of CORE §12).

    Order, the first refusal winning: 1 the parent's state (``_PARENT_STATE``), then the parent's
    structure (``parent_structure``; a foreign child of a CRYSTAL run gets its Mulliken spins as moments,
    ``_PARENT_MAGMOMS``) handed on by ``structure_for_child``; 2 ``offer()`` of the child's own intent
    (``ctx`` with ``source="run"`` and the parent's code); 3 the child code's ``accepts_handoff``; 4 a
    properties kind needs a same-code SCF parent (``fix``/``inserts`` an SP in the child's code); 5 FREQ on
    a foreign or MD geometry asks ``freq_geometry``; 5b a supercell structure into a non-MD child asks
    ``md_supercell`` (``stop``: refused); 5c a LAMMPS child of a LAMMPS parent with a user-set supercell
    asks ``lammps_supercell`` (unanswered: ``rule``, with a note); 6 the intent: a same-code edge keeps the
    child's (H1, no ``map_intent``, no k mesh); a foreign edge maps the parent's input intent with
    ``map_intent`` (no method: ``geometry_only`` with the child's intent; a part the user set for the step
    wins), and 6b offers that intent through the child's ``offer()`` (a refusal there is the verdict's).
    An unanswered ask makes the status ``ask``. ``ValueError`` for an argument of the wrong type, an
    unknown ``freq_geometry`` or an unknown answer in ``child.settings["handoff"]``.
    """
    if not isinstance(parent, RunHandle) or not isinstance(child, CalculationSpec):
        raise ValueError("check_handoff takes a RunHandle and a CalculationSpec")
    if ctx is not None and not isinstance(ctx, OfferContext):
        raise ValueError("check_handoff: ctx must be None or an OfferContext")
    if frame is not None and not isinstance(frame, FrameRule):
        raise ValueError("check_handoff: frame must be None or a FrameRule")
    if freq_geometry is not None and freq_geometry not in FREQ_CHOICES:
        raise ValueError("check_handoff: freq_geometry must be None, %s, not %r"
                         % (" or ".join(repr(c) for c in FREQ_CHOICES), freq_geometry))
    answers = _answers(child.settings.get("handoff"), freq_geometry, "check_handoff")
    from mace.codes import versions
    c = dataclasses.replace(versions.offer_context(ctx, parents={parent.code: parent}), source="run",
                            parent_code=parent.code)
    try:
        b = codes.get(parent.code)
    except codes.CodeUnavailable as exc:
        return _refused([Refusal(exc.reason, axis="source", value=parent.code, code=parent.code, category="handoff")])
    except codes.UnknownCode as exc:
        return _refused([Refusal(str(exc), axis="source", value=parent.code, code=parent.code, category="handoff")])
    out, inp = _run_files(b, parent)

    # 1. the parent's state, then its structure
    refusals = _PARENT_STATE.get(parent.code, _parent_state)(b, parent, child, out, inp)
    if refusals:
        return _refused(refusals)
    try:
        s, choice, frame_notes = _parent_structure(b, parent, frame, out, inp)
    except RefusedError as exc:
        return _refused(exc.refusals)
    foreign = parent.code != child.code
    notes = list(frame_notes)
    moments = _PARENT_MAGMOMS.get(parent.code)
    if foreign and choice is None and out is not None and moments is not None:     # never on a same-code edge
        s, read_notes = moments(out, s, b.label)
        notes.extend(read_notes)
    structure = core_handoff.structure_for_child(
        s, child_code=child.code, parent_ref=parent.calc_id or parent.job_name or None, parent_code=parent.code,
        magmom_source=_MAGMOM_SOURCE.get(parent.code, "site_moments") if s.magmoms else "none",
        same_md_code=choice is not None and not foreign)

    p_intent = Intent()
    if foreign and inp is not None and has_facet(b, "electronic"):
        try:
            got = b.intent_from_input(inp)
        except Exception:
            got = None
        if isinstance(got, Intent):
            p_intent = got
    parent_options = None if foreign or child.code not in _SAME_CODE_ASKS else _sidecar_options(parent)
    return _edge(parent.code, None, structure, p_intent, child, ctx=c, frame_choice=choice, answers=answers,
                 parent=parent, notes=notes, parent_options=parent_options)


def check_edge(parent_code: str, parent_kind: str, child: CalculationSpec, *, structure: Optional[Structure] = None,
               parent_intent: Optional[Intent] = None, ctx: Optional[OfferContext] = None,
               answers: Optional[Mapping[str, str]] = None,
               parent_options: Optional[Mapping[str, Any]] = None) -> HandoffVerdict:
    """The plan-time twin of ``check_handoff`` (MIXED §2.8): steps 2-6b for an edge from a planned step of
    ``parent_code``/``parent_kind`` into ``child``, with no parent run (step 1 skipped).

    ``structure`` is the input structure when known (else ``None``: ``offer()`` gets no periodicity, the k mesh
    is not carried); ``parent_intent`` is what the plan says for the first step and the previous edge's verdict
    intent for every later one (the caller propagates it, X-m5); ``answers`` the step's ``handoff`` answers
    (else ``child.settings["handoff"]``); ``parent_options`` the parent step's planned options (step 5c reads
    their ``lammps.supercell`` origin). Step 5b asks ``md_supercell`` on every edge from an MD step of a code
    whose frames can be supercells (``_SUPERCELL_MD_CODES``) into a non-MD step (M is unknown until run time);
    step 5c treats an MD parent's child as a supercell. A build-gated ladder candidate is judged by ``ctx``'s
    declared site build (no record: the reference build, so the run repeats the choice). ``ValueError`` for an
    argument of the wrong type or an unknown answer.
    """
    if not isinstance(parent_code, str) or not parent_code or not isinstance(parent_kind, str) or not parent_kind:
        raise ValueError("check_edge: parent_code and parent_kind must be non-empty str")
    if not isinstance(child, CalculationSpec):
        raise ValueError("check_edge: child must be a CalculationSpec")
    for name, value, cls in (("structure", structure, Structure), ("parent_intent", parent_intent, Intent),
                             ("ctx", ctx, OfferContext)):
        if value is not None and not isinstance(value, cls):
            raise ValueError("check_edge: %s must be None or a %s" % (name, cls.__name__))
    if parent_options is not None and not isinstance(parent_options, Mapping):
        raise ValueError("check_edge: parent_options must be None or a mapping")
    given = _answers(answers if answers is not None else child.settings.get("handoff"), None, "check_edge")
    from mace.codes import versions
    c = dataclasses.replace(versions.offer_context(ctx), source="run", parent_code=parent_code)
    try:
        codes.get(parent_code)
    except codes.CodeUnavailable as exc:
        return _refused([Refusal(exc.reason, axis="source", value=parent_code, code=parent_code, category="handoff")])
    except codes.UnknownCode as exc:
        return _refused([Refusal(str(exc), axis="source", value=parent_code, code=parent_code, category="handoff")])
    return _edge(parent_code, parent_kind, structure, parent_intent if parent_intent is not None else Intent(), child,
                 ctx=c, frame_choice=None, answers=given, parent_options=parent_options, plan=True)
