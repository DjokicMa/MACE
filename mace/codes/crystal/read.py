"""The read side of the CRYSTAL code: ``CrystalRead``, a mixin of ``CrystalBackend`` (CODES §4, §12).

Each method delegates to the one existing code path that already reads the thing (P2: no new
parser, no reader changes) and maps its answer onto the ``mace/core`` types. Where several readers
exist for one thing (final structures, SHRINK records, Fermi levels), the method names the one it
uses; P4 picks the single readers (``READER_DIFFERENCES.md``).

Imports: the standard library and ``mace.core`` at module level only (CODES L6, A3). Every
delegation target is imported inside its method. The deck generators' modules (``d12_parsers``)
come from their package, ``mace.codes.crystal.d12``; no folder is put on ``sys.path``. Side effects
of the targets: importing ``mace.gui.structures`` (``input_structure``, ``kmesh_of``) or
``mace.gui.setup`` no longer puts ``Crystal_d12/`` or ``Crystal_d3/`` on ``sys.path``;
``fermi()`` reads through
``mace.codes.crystal.properties.fermi_level.output_fermi`` (the one Fermi reader), whose module
loads numpy and nothing of the GUI. ``input_structure`` and the cell of
``kmesh_of`` need ase (an optional dependency, never imported at module import).
``dimensionality_of`` reads through ``mace.codes.crystal.dimensionality`` (the one CRYSTAL-text reader).

Recognition (``claims_output``, ``claims_input``, ``calc_kind_of_input``, ``calc_kind_of_output``)
is total (B2): any path, any bytes, never raises, and content decides, never the suffix alone.
"""
import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from mace.core.dimensionality import periodicity_from
from mace.core.intent import Intent
from mace.core.kmesh import KMesh
from mace.core.run import FermiLevel, Outcome, RunFacts
from mace.core.structure import Structure, StructureError

_REPO = Path(__file__).resolve().parents[3]
# Line 2 of a .d12 (after the free-text title): the geometry kind (manual chapter 2).
GEOMETRY_KINDS = ("CRYSTAL", "SLAB", "POLYMER", "HELIX", "MOLECULE", "EXTERNAL", "DLVINPUT")
# The periodic axes each line-2 kind gives (EXTERNAL / DLVINPUT: from the staged geometry).
_PBC = {"CRYSTAL": (True, True, True), "SLAB": (True, True, False), "POLYMER": (True, False, False),
        "HELIX": (True, False, False), "MOLECULE": (False, False, False)}








def bucket_outcome(bucket: str) -> Tuple[str, Optional[str]]:
    """``(Outcome value, error class)`` of a ``completion_checker`` bucket (CORE §10.1): a completed
    bucket is ``("completed", None)``; ``ongoing`` running and ``unknown`` unknown, with no class;
    ``stopped`` and ``time`` (killed by the user or the walltime mid-run) are stopped; every other
    bucket is a failure whose class is the bucket's name."""
    from mace.completion_checker import COMPLETED_BUCKETS
    if bucket in COMPLETED_BUCKETS:
        return Outcome.COMPLETED.value, None
    if bucket == "ongoing":
        return Outcome.RUNNING.value, None
    if bucket == "unknown":
        return Outcome.UNKNOWN.value, None
    if bucket in ("stopped", "time"):
        return Outcome.STOPPED.value, bucket
    return Outcome.FAILED.value, bucket


def _whole(v: Any) -> Optional[int]:
    return v if type(v) is int and v >= 0 else None


def _energy_and_cycles(res: Dict[str, Any], text: str = "") -> Tuple[Optional[float], Optional[int]]:
    """The energy and SCF cycles of ``facts()``. eV; a non-finite energy is None.

    Energy: the reported final energy (``mace.properties.headline``: the total with the D3/gCP/SRB
    terms the run has, ruling A1) of the property extractor's own energy reading of ``text``
    (``_extract_energy_properties`` on ``mechanics_reference_text``, as ``extract_all_properties``
    reads it), when it has one. Else, from ``out_convergence.parse``: the last optimization point
    with an energy, else the last cycle of the last SCF block that has cycles (killed or failed runs
    without a TOTAL ENERGY line).

    Cycles, from the parse: the last optimization point's, else CRYSTAL's own cycle number of that
    last cycle (the ``CYCLES n`` it prints, not the count of ``CYC`` lines, which includes ``CYC 0``),
    else nothing. An SCF whose ``== SCF ENDED`` line prints ``CYCLES ***`` (more than 999 cycles) has
    an unknown count: None, as the extractor stores it."""
    from mace.constants import HARTREE_TO_EV
    energy = cycles = None
    points = [p for p in res.get("points") or [] if p.get("energy_au") is not None]
    if points:
        energy, cycles = points[-1]["energy_au"], points[-1].get("scf_cycles")
    else:
        blocks = [b for b in (res.get("scf") or {}).get("detail") or [] if b.get("cycles")]
        if blocks:
            last = blocks[-1]["cycles"][-1]
            energy, cycles = last.get("etot"), last.get("cyc")
            end = blocks[-1].get("end_line")
            if text and type(end) is int and end > 0:
                ended = text.split("\n", end)
                if len(ended) >= end and "SCF ENDED" in ended[end - 1] \
                        and ended[end - 1].rstrip().endswith("CYCLES ***"):
                    cycles = None
    if text:
        from mace.codes.crystal.detect import mechanics_reference_text
        from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor
        from mace.properties import headline
        x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
        try:
            final = headline.final_energy(x._extract_energy_properties(mechanics_reference_text(text)))[0]
        except ValueError:          # a number CRYSTAL printed as asterisks or cut off: no reading
            final = None
        if final is not None:
            energy = final
    ev = None if energy is None else float(energy) * HARTREE_TO_EV
    if ev is not None and not math.isfinite(ev):
        ev = None
    return ev, _whole(cycles)


def _structure(payload: Dict[str, Any], path: Path) -> Structure:
    """``Structure.from_cell`` of a ``mace.gui.structures`` payload (numbers, Cartesian Å, cell, pbc)."""
    return Structure.from_cell(payload["numbers"], payload["cart"], payload["cell"],
                               pbc=tuple(bool(x) for x in payload["pbc"]),
                               provenance=(("code", "crystal"), ("file", str(path)), ("frame", "input")))


def _layer_primitive(lattice, deck: Path):
    """A SLAB deck's ``lattice`` (its a and b, then None) as the primitive cell CRYSTAL runs: in a centered layer
    group (an operation that is a translation by (1/2, 1/2)) the vectors (a + b)/2 and (b - a)/2, as CRYSTAL
    prints them, turned in the plane so the first lies on x (the frame of a cell read from its lengths and angle,
    as the run's output is read); in any other group the deck's own cell. The group is the deck's own record."""
    from mace.codes.crystal.d12.d12_parsers import CrystalInputParser
    from mace.utils import lowdim_groups
    parsed = CrystalInputParser(str(deck)).parse()
    number = int(parsed.get("layer_group") or parsed.get("spacegroup") or 1)
    if number == 1:
        return lattice
    mats, shifts = lowdim_groups.layer_group_operations(number)
    centered = any(abs(m - [[1, 0, 0], [0, 1, 0], [0, 0, 1]]).max() < 1e-9 and abs(t[0] - 0.5) < 1e-9
                   and abs(t[1] - 0.5) < 1e-9 for m, t in zip(mats, shifts))
    if not centered:
        return lattice
    a, b = lattice[0], lattice[1]
    p, q = [(x + y) / 2.0 for x, y in zip(a, b)], [(y - x) / 2.0 for x, y in zip(a, b)]
    turn = math.atan2(p[0] * q[1] - p[1] * q[0], p[0] * q[0] + p[1] * q[1])
    lq = math.hypot(q[0], q[1])
    return ((math.hypot(p[0], p[1]), 0.0, 0.0), (lq * math.cos(turn), lq * math.sin(turn), 0.0)) + tuple(lattice[2:])


def _deck_kind(text: str) -> str:
    lines = text.splitlines()
    return lines[1].strip().upper() if len(lines) > 1 else ""


class CrystalRead:
    """Outputs and input decks of CRYSTAL, read by the existing readers (no state)."""

    # -- recognition (B2: total) -------------------------------------------------------------------

    def claims_output(self, path: Path, head: bytes) -> bool:
        """CRYSTAL's banner (``*  CRYSTAL23  *``, also 14/17) in the first 64 KB of ``head``
        (``mace.utils.db_build.is_crystal_output``'s test on the bytes given); False for anything else."""
        try:
            from mace.utils.db_build import EDGE, _BANNER
            return bool(_BANNER.search(head[:EDGE]))
        except Exception:
            return False

    def claims_input(self, path: Path, text: str) -> bool:
        """A .d12-shaped deck (line 2 is a geometry kind) or a .d3-shaped one (records that drive a
        properties type, or NEWK), by content; the suffix is never enough. False for anything else.
        Built from ``mace.utils.calc_detection``'s record reader (no existing content test)."""
        try:
            if _deck_kind(text) in GEOMETRY_KINDS:
                return True
            from mace.utils import calc_detection as cd
            records = cd.deck_records(text, is_d3=True)
            return cd.d3_calc_type(records) is not None or "NEWK" in records
        except Exception:
            return False

    def calc_kind_of_input(self, path: Path, text: str) -> Optional[str]:
        """``mace.submission.site.deck_calc_type`` on ``text`` (no file read): a .d3's properties type,
        else the type its file name names; a .d12's type from its records. None for a file that is not
        a CRYSTAL deck (``claims_input``) or on any error."""
        try:
            if not self.claims_input(path, text):
                return None
            from mace.submission import site
            from mace.utils import calc_detection as cd
            if Path(path).suffix.lower() == ".d3":
                return (cd.d3_calc_type(cd.deck_records(text, is_d3=True))
                        or site.base_calc_type(cd.calc_type_from_filename(path)))
            return cd.d12_calc_type(cd.deck_records(text))
        except Exception:
            return None

    def calc_kind_of_output(self, path: Path, text: str) -> Optional[str]:
        """``completion_checker.determine_completed_subtype`` as ``mace analyze`` calls it
        (``property_extractor._output_calc_type``), with the lines taken from ``text``; it still reads
        the same-stem .d3 beside ``path``. A kind name, or None: for a file without CRYSTAL's banner,
        a properties run of no known type (``PROPERTIES``), or any error."""
        try:
            from mace.utils.db_build import EDGE
            if not self.claims_output(path, text[:EDGE].encode("utf-8", "replace")):
                return None
            from mace.completion_checker import determine_completed_subtype
            from mace.core.calc_types import KINDS
            lines = text.splitlines(keepends=True)
            has_opt_end = any("OPT END" in line for line in lines)
            kind = determine_completed_subtype(Path(path), lines, has_opt_end=has_opt_end)
            return kind if kind in KINDS else None
        except Exception:
            return None

    # -- outputs ------------------------------------------------------------------------------------

    def classify(self, out: Path) -> Tuple[str, Optional[str]]:
        """``(status, error_class)`` of ``completion_checker.categorize_output_file`` (its errors through
        ``crystal_errors.classify``), mapped by ``bucket_outcome``."""
        from mace.completion_checker import categorize_output_file
        bucket, _ = categorize_output_file(out)
        return bucket_outcome(bucket)

    def facts(self, out: Path) -> RunFacts:
        """``out_convergence.parse`` (as ``raw``) with ``classify`` and ``calc_kind_of_output``; energy and
        SCF cycles by ``_energy_and_cycles``. ``final_structure`` stays None (ask ``final_structure()``)."""
        from mace.utils import out_convergence
        out = Path(out)
        res = out_convergence.parse(out)
        status, error_class = self.classify(out)
        try:
            text = out.read_text(errors="ignore")
        except OSError:
            text = ""
        energy, cycles = _energy_and_cycles(res, text)
        return RunFacts(outcome=Outcome(status), calc_kind=self.calc_kind_of_output(out, text),
                        error_class=error_class, energy_ev=energy, scf_cycles=cycles, final_structure=None,
                        raw=res)

    def final_structure(self, out: Path) -> Optional[Structure]:
        """The last geometry the output prints, by ``mace.utils.ion_fragments.final_structure`` (every atom
        of the cell; Cartesian Å). Atomic numbers come from the element symbols, never from CRYSTAL's
        printed numbers (above 100 for pseudopotential labels). None when the reader finds none, or when
        its atoms do not make a valid ``Structure``. Magnetic moments are not read.

        The net charge is ``mace.codes.crystal.charge``'s (the one charge reader, which
        ``mace.calculators.chargespin`` reads through too): a deck beside the
        output (``<stem>.d12``) with no CHARGED, CHEMOD or DOPING is neutral; a charged deck takes the
        output's ``N. OF ELECTRONS PER CELL`` against the atomic numbers when no effective core potential
        hides core electrons. A doped run (DOPING) takes the electron count of its last Mulliken analysis (the SCF
        header counts the electrons before the doping); without a Mulliken analysis it reads neutral, with a note.
        A file that cannot be read gives no charge (0)."""
        from mace.utils import ion_fragments
        out = Path(out)
        got = ion_fragments.final_structure(out.read_text(errors="replace"))
        if got is None:
            return None
        charge = 0
        from mace.codes.crystal import charge as crystal_charge
        d12 = out.with_suffix(".d12")
        try:
            deck = crystal_charge.deck(d12) if d12.is_file() else None
            if deck is not None and deck.get("charge") is None and out.suffix.lower() in (".out", ".o", ".log"):
                read = crystal_charge.output(out)
                charge = int(read["charge"]) if read.get("charge") is not None else 0
        except OSError:
            charge = 0
        try:
            numbers = [ion_fragments.ATOMIC_NUMBER[s] for s in got["symbols"]]
            return Structure.from_cell(numbers, got["xyz"], got["cell"],
                                       pbc=tuple(i in got["periodic_dirs"] for i in range(3)), charge=charge,
                                       provenance=(("code", "crystal"), ("file", str(out)), ("frame", "final")))
        except (StructureError, KeyError):
            return None

    def dimensionality_of(self, out: Path, carried: Optional[int] = None) -> Optional[int]:
        """The run's dimensionality (3, 2, 1, 0) or None: a carried value wins and the file is never
        opened (decision 23, ``periodicity_from``); otherwise ``mace.codes.crystal.dimensionality.of_output``
        (CRYSTAL's DIMENSIONALITY line, else a properties run's primitive cell, else the banner). An
        invalid carried value raises ``ValueError``. No capability record is built (no ``get()``)."""
        from mace.codes.crystal import dimensionality as _dim
        return periodicity_from(carried, read=lambda: _dim.of_output(Path(out))[0])[0]

    def extract(self, out: Path, material_id: str, calc_id: str) -> Dict[str, Any]:
        """``CrystalPropertyExtractor(enable_tracking=False).extract_all_properties``: the dict as it
        returns it; no database is opened or created."""
        from mace.utils.property_extractor import CrystalPropertyExtractor
        return CrystalPropertyExtractor(enable_tracking=False).extract_all_properties(Path(out), material_id, calc_id)

    def extractor_script(self) -> str:
        from mace.properties.registry import EXTRACTOR_SCRIPT
        return EXTRACTOR_SCRIPT

    def find_sibling(self, out: Path, kind: str) -> Optional[Path]:
        """``mace.properties.registry.find_sibling`` for a sibling of ``kind`` (BAND, DOSS, d12, d3)."""
        from mace.properties.registry import Sibling, find_sibling
        return find_sibling(Path(out), Sibling(kind=kind))

    # -- input decks --------------------------------------------------------------------------------

    def _deck_payload(self, inp: Path) -> Optional[Dict[str, Any]]:
        """``mace.gui.structures.read_d12``'s payload, or None for a deck it cannot read (or no ase)."""
        try:
            from mace.gui.structures import read_d12
            return read_d12(Path(inp))
        except (ValueError, ImportError):
            return None

    def input_structure(self, inp: Path) -> Optional[Structure]:
        """The deck's structure as the GUI draws it (``mace.gui.structures.read_d12``: the asymmetric unit
        expanded with ase, the conventional cell; EXTERNAL decks from their staged geometry). Needs ase.
        None for a deck the reader cannot read."""
        payload = self._deck_payload(inp)
        if payload is None:
            return None
        try:
            return _structure(payload, Path(inp))
        except ValueError:
            return None

    def _primitive_cell(self, inp: Path, kind: str):
        """The primitive cell SHRINK divides, with no block-1 record that edits the geometry (SUPERCEL, ...): a
        3D deck's cell in a group of lattice letter P; a polymer's cell (a chain has no centered lattice); a
        slab's cell, or for a slab in a centered layer group the cell CRYSTAL makes of it, (a + b)/2 and
        (b - a)/2 (``_layer_primitive``). None for every other deck (K1 allows it): ``read_d12`` gives the
        conventional cell, which would carry the wrong k density."""
        if kind not in ("CRYSTAL", "SLAB", "POLYMER"):
            return None
        try:
            payload = self._deck_payload(inp)
            if payload is None:
                return None
            source = payload.get("source") or {}
            sg = source.get("deck_spacegroup")
            if source.get("geometry_edits") or sg is None:
                return None
            if kind == "CRYSTAL":
                from ase.spacegroup import Spacegroup
                if Spacegroup(int(sg)).symbol[0].upper() != "P":
                    return None
            elif int(sg) != 1:
                return None
            lattice = _structure(payload, Path(inp)).lattice
            return _layer_primitive(lattice, Path(inp)) if kind == "SLAB" else lattice
        except Exception:
            return None

    def kmesh_of(self, inp: Path) -> Optional[KMesh]:
        """The deck's SHRINK record (``mace.codes.crystal.shrink``, the one SHRINK parser) as a ``KMesh``:
        ``IS ISP`` gives IS on each periodic axis, ``0 ISP`` and ``IS1 IS2 IS3`` the three factors;
        ``gilat`` is ISP; 1 on non-periodic axes; periodicity from line 2. ``cell`` only when the deck's
        cell is primitive (``_primitive_cell``). Display and handoff only (CORE K5). None without SHRINK
        or when the record cannot be read."""
        inp = Path(inp)
        text = inp.read_text(errors="replace")
        from mace.codes.crystal import shrink
        rec = shrink.shrink_record(text)
        if not rec or not rec[0]:
            return None
        kind = _deck_kind(text)
        pbc = _PBC.get(kind)
        if kind in ("EXTERNAL", "DLVINPUT"):
            s = self.input_structure(inp)
            pbc = None if s is None else s.pbc
        if pbc is None:
            return None
        try:
            got = shrink.mesh_factors(rec)
            if got is None:
                return None
            factors, gilat = got
            return KMesh(grid=tuple(factors[i] if pbc[i] else 1 for i in range(3)), shift=(0, 0, 0),
                         cell=self._primitive_cell(inp, kind), pbc=pbc, spacing=None, gilat=gilat,
                         rule="crystal:shrink")
        except ValueError:
            return None

    def intent_from_input(self, inp: Path) -> Intent:
        """What the deck asks for, from opt2d12's parent reader (``d12_parsers.CrystalInputParser``:
        functional, dispersion, spin) and ``calc_detection.is_two_component_deck``. ``method`` is
        ``mace.methods.descriptor`` of the functional (with ``-D3`` for a dispersion-corrected one that
        is not a 3c composite and does not end in ``-D3`` already), None when the tables do not know it or the parser fails; charge and
        unpaired electrons stay None (decks set them through occupations, CHEMOD, CHARGED).
        A .d3 raises ``ValueError``."""
        inp = Path(inp)
        if inp.suffix.lower() == ".d3":
            raise ValueError("%s: a .d3 deck has no method of its own (its SCF run's .d12 has it)" % inp.name)
        from mace.utils.calc_detection import is_two_component_deck
        two_c = is_two_component_deck(inp.read_text(errors="replace"))
        kmesh = self.kmesh_of(inp)
        try:
            from mace.codes.crystal.d12.d12_parsers import CrystalInputParser
            parsed = CrystalInputParser(str(inp)).parse()
        except Exception:
            return Intent(spin_mode="2c" if two_c else "collinear", kmesh=kmesh)
        method = None
        functional = parsed.get("functional")
        if isinstance(functional, str) and functional.strip():
            from mace.methods import descriptor
            base = descriptor(functional)
            # the parser's name may already carry the suffix ("B3LYP-D3")
            if (parsed.get("dispersion") and not functional.strip().upper().endswith("-D3")
                    and (base is None or base.composite is None)):
                method = descriptor(functional + "-D3")
            else:
                method = base
            # the deck's dispersion form (CRY-KW1): a DFTD3 block's VERSION and ABC, or GRIMME
            # (d12_constants.dispersion_form_of), so a D3(zero), D2 or three-body deck is never stored as D3BJ
            form = parsed.get("dispersion_form")
            if method is not None and method.composite is None and method.dispersion and form:
                import dataclasses
                method = dataclasses.replace(method, dispersion=form)
            # a GCPAUTO line or GCP block after the DFT block (CRY-KW1): the gCP correction carried
            if method is not None and method.composite is None and parsed.get("custom_gcp") and "gCP" not in method.corrections:
                import dataclasses
                method = dataclasses.replace(method, corrections=tuple(method.corrections) + ("gCP",))
        spin = "2c" if two_c else ("collinear" if parsed.get("spin_polarized") else "closed")
        return Intent(method=method, spin_mode=spin, kmesh=kmesh)

    def fermi(self, run: Path) -> FermiLevel:
        """The one Fermi reader (``mace.codes.crystal.properties.fermi_level.output_fermi``, the stored
        value and the GUI's): the most precise value the output prints for its final geometry; CRYSTAL's -1.0 Ha placeholder
        is replaced by ``run_fermi``'s value derived from the run's band data. eV."""
        from mace.constants import HARTREE_TO_EV
        from mace.codes.crystal.properties import fermi_level
        run = Path(run)
        fl = fermi_level.output_fermi(run)
        if fl.file_au is None:
            return FermiLevel(None, "unknown", note="the output prints no Fermi level")
        if not fl.derived and fl.value_au is not None:
            return FermiLevel(fl.value_au * HARTREE_TO_EV, "output")
        if fl.value_au is None:
            return FermiLevel(None, "unknown", derived=bool(fl.derived), note=fl.note)
        return FermiLevel(fl.value_au * HARTREE_TO_EV, "derived_from_bands", derived=bool(fl.derived), note=fl.note)
