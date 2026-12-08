"""``CrystalBackend``: the CRYSTAL code, composed from its mixins (CODES §4, §12).

``CrystalRead`` (``read.py``) reads outputs and decks by delegation; ``CrystalSite`` (``site.py``)
and ``CrystalSchema`` (``schema.py``) give the job fragments, site tables and the legacy Setup
schema. The registry target is ``mace.codes.crystal.backend:CrystalBackend`` (a class, built with
no arguments). Facets: the core and ``electronic`` (B6).

The capability record says what CRYSTAL is (electronic, batch, Gaussian basis, legacy schema),
gives its Setup groups and takes its accepts tables from ``capabilities.tables()``, which reads
today's tables and refusal functions, so ``offer("crystal", ...)`` answers every CRYSTAL kind as
Setup, the TUI and the plan validator do; no production code asks it yet. ``CrystalModel`` is the
basis-set policy (CODES §5 M6). The members later work packages own are stubs that name their owner
and are never reached by anything shipped so far; ``write_input`` and ``stage_restart`` also take a
``CalculationSpec`` (PX-B: another code's structure through the CIF route, the B4 refusal), which no
shipped caller passes yet.

Imports: the standard library, ``mace.core``, ``mace.codes.base`` and the sibling mixins at module
level (CODES L6), with the sibling ``capabilities``; everything else inside the methods.
"""
from typing import Any, Callable, Dict, List, Optional, Tuple

from mace.codes.base import CodeCapabilities
from mace.codes.crystal import capabilities
from mace.codes.crystal.read import CrystalRead
from mace.codes.crystal.schema import CrystalSchema
from mace.codes.crystal.site import CrystalSite
from mace.core.run import dotted_version_key


def _later(member: str, owner: str):
    raise NotImplementedError("%s: CrystalBackend gets it in %s" % (member, owner))


def _versions():
    """CRYSTAL's version table (decision 50; B12 "a": no floor): ``mace/codes/crystal/versions.json``, generated
    from the CRYSTAL17 feature checks and the manual rows by ``tests/tools/gen_version_tables.py`` and read by
    ``versions.load_table``; the built-in rows (``_builtin_versions``) when the file cannot be read."""
    from mace.codes.versions import load_table
    return load_table("crystal", fallback=_builtin_versions)


def _builtin_versions():
    """The rows CRYSTAL's table had before it was generated (pending: they give no verdict). The reference is the
    build the reference outputs print ("CRYSTAL23", "public : 1.0.1 - October 2022", ``detect_version`` -> "23
    v1.0.1"). The rows are what the CRYSTAL23 manual sets in bold italics as new with respect to CRYSTAL17 (PDF pp.
    11-12): two-component spin-orbit coupling and the revised composite methods for solids (HFsol-3c, PBEsol0-3c,
    HSEsol-3c; both CRYSTAL17 builds stop on ``BASISSET SOLDEF2MSVP``); manual rows, so ``untested``."""
    from mace.codes.base import FeatureSupport, VersionTable
    sol = FeatureSupport(min_version="23", status="untested",
                         note="CRYSTAL 23 added the sol-3c composite methods and their basis sets")
    features = {"spin_mode:2c": FeatureSupport(min_version="23", status="untested",
                                               note="CRYSTAL 23 added two-component spin-orbit coupling")}
    features.update(("method:%s" % name, sol) for name in ("HFSOL3C", "PBESOL03C", "HSESOL3C"))
    return VersionTable(reference="23 v1.0.1", floor=None, features=features, pending=True)


def build_of(module: Optional[str]) -> Optional[str]:
    """The CRYSTAL build a module name names: "MPP" for an ``-MPP-`` part (``CRYSTAL/17-MPP-intel-2023a-1.0.2``,
    PV_CRYSTAL17.md), else None."""
    return "MPP" if isinstance(module, str) and "-MPP-" in module else None


class CrystalModel:
    """The model input of CRYSTAL: Gaussian basis sets (CODES §5 M6). No production caller in 1.1.7.

    It reads what the deck writer reads and changes nothing. The basis a calculation implies is
    ``settings["basis_set"]`` (with ``settings["basis_set_type"]``, default ``INTERNAL``), else the
    fixed basis of a 3c composite or HF3C/HFSOL3C from ``FUNCTIONAL_CATEGORIES``'s
    ``basis_requirements``, the table ``select_basis_set`` reads (it is never called: it prints and
    can prompt), else none ("cannot verify"). ``refusals`` checks that basis with
    ``check_basis_set_compatibility`` and names every missing element in one ``Refusal`` (M5);
    ``describe`` gives the basis and, for an EXTERNAL basis and ``settings["elements"]``, the sha256
    of each file ``read_basis_file`` reads. ``choices`` lists ``INTERNAL_BASIS_SETS`` (never
    ``mace.methods.descriptors()``), all offered; ``licenses`` is ``[]``: CRYSTAL's internal sets
    ship with CRYSTAL (records for the bundled external library wait for a license audit). Every
    source is imported inside the methods.
    """
    kind = "gaussian-basis"

    def __init__(self):
        self._choices: Optional[List[Any]] = None

    @staticmethod
    def _constants():
        from mace.codes.crystal.d12 import d12_constants
        return d12_constants

    def _basis(self, calc) -> Tuple[Optional[str], Optional[str]]:
        """(basis set, basis set type) the calculation implies, or (None, None)."""
        settings = getattr(calc, "settings", None) or {}
        if settings.get("basis_set"):
            return settings["basis_set"], settings.get("basis_set_type", "INTERNAL")
        name = getattr(getattr(calc, "method", None), "name", None)
        if name:
            for info in self._constants().FUNCTIONAL_CATEGORIES.values():
                required = (info.get("basis_requirements") or {}).get(name)
                if required:
                    return required, "INTERNAL"
        return None, None

    def describe(self, calc) -> Dict[str, Any]:
        basis, basis_type = self._basis(calc)
        out: Dict[str, Any] = {"basis_set": basis, "basis_set_type": basis_type}
        elements = (getattr(calc, "settings", None) or {}).get("elements")
        if basis_type == "EXTERNAL" and elements:
            import hashlib
            C = self._constants()
            from mace.codes.crystal.d12.basis_file_check import BasisFileError
            try:
                out["files"] = [{"element": int(z), "sha256": hashlib.sha256(
                    C.read_basis_file(basis, int(z), "EXTERNAL").encode("utf-8")).hexdigest()} for z in elements]
            except BasisFileError:
                pass                            # the deck writer reports it (B5, P6)
        return out

    def refusals(self, structure, calc) -> List[Any]:
        basis, basis_type = self._basis(calc)
        if basis is None or structure is None:
            return []
        C = self._constants()
        from mace.codes.crystal.d12.basis_file_check import BasisFileError
        from mace.codes.base import bounded_listing
        from mace.core.refusal import Refusal
        try:
            ok, missing = C.check_basis_set_compatibility(basis, sorted(set(structure.numbers)), basis_type)
        except BasisFileError:
            return []                           # the deck writer reports it (B5, P6)
        if ok:
            return []
        symbols = [C.ELEMENT_SYMBOLS.get(z, "Z=%d" % z) for z in missing]
        return [Refusal(bounded_listing(capabilities.MISSING_BASIS, symbols, basis=basis), axis="method",
                        value=calc.method.name, code="crystal", category="model")]

    def licenses(self) -> List[Any]:
        """One LicenseRecord per bundled external basis family (the deck's internal BASISSET libraries are the
        user's CRYSTAL's and ship nothing). Built from the libraries' own #% metadata (basis_library): each
        record's DOI or source names its family, and the citations are the records' references. No source states
        terms for the basis-set data (the CRYSTAL basis-set library, the Basis Set Exchange and the Cologne
        pseudopotential pages, checked 2026-11-11), which counts as commercial-safe with the citation shown
        (Marcus, 2026-11-11: "Q2 yes"); the articles under Creative Commons licenses are quoted in the statement
        ("Q1 a": the bundled files keep shipping with source and citations shown)."""
        from mace.codes.base import LicenseRecord
        from mace.codes.crystal.d12 import basis_library as B
        site, cologne = "https://www.crystal.unito.it/Basis_Sets/", "https://www.tc.uni-koeln.de/PP/clickpse.en.html"
        # the articles' licenses as Crossref records them for the version of record (api.crossref.org, 2026-11-11)
        article = {"10.1002/jcc.26521": "http://creativecommons.org/licenses/by/4.0/",
                   "10.1002/jcc.26839": "http://creativecommons.org/licenses/by-nc-nd/4.0/",
                   "10.1002/jcc.27097": "http://creativecommons.org/licenses/by-nc/4.0/"}
        by_doi = {"10.1002/jcc.26013": "pob-rev2-2019", "10.1002/jcc.25195": "pob-2018",
                  "10.1002/jcc.26521": "pob-rev2-6th-2021", "10.1002/jcc.26839": "pob-rev2-5th-2022",
                  "10.1002/jcc.27097": "pob-rev2-ln-2023"}
        order = ("pob-rev2-2019", "pob-2018", "pob-rev2-6th-2021", "pob-rev2-5th-2022", "pob-rev2-soc",
                 "pob-rev2-ln-2023", "erd-2017", "stuttgart-legacy")
        cites: Dict[str, set] = {k: set() for k in order}
        dois: Dict[str, set] = {k: set() for k in order}
        for family in tuple(B.FAMILIES) + tuple(B.DATA_ONLY_FAMILIES):
            lib = B.load_family(family)
            for key in lib.keys():
                meta: Dict[str, List[str]] = {}
                for f, v in lib.provenance(key):
                    meta.setdefault(f, []).append(v)
                doi = (meta.get("doi") or [None])[0]
                if family == "stuttgart":
                    part = "stuttgart-legacy"
                elif family == B.SOC_FAMILY:
                    part = "pob-rev2-soc"
                elif doi in by_doi:
                    part = by_doi[doi]
                elif "ERD" in " ".join(meta.get("source", [])):
                    part = "erd-2017"
                else:
                    continue                    # a record with no source of its own (none in the bundled files)
                for ref in meta.get("reference", []):
                    cites[part].add(f"{ref}, doi:{doi}" if doi else ref)
                if doi:
                    dois[part].add(doi)
        out = []
        for part in order:
            statement = "no terms stated; citation shown"
            for d in sorted(dois[part]):
                if d in article:
                    statement += (f"; the article (doi:{d}) is published under {article[d]}; no source states "
                                  "that it covers the basis-set data")
            out.append(LicenseRecord(component=f"crystal-basis:{part}", license="no terms stated", url=site,
                                     commercial=True, statement=statement, source="bundled",
                                     citation=tuple(sorted(cites[part]))))
        out.append(LicenseRecord(
            component="crystal-ecp:stuttgart-cologne", license="no terms stated", url=cologne, commercial=True,
            statement="no terms stated; citation shown (the ECPs inline in the records above and the spin-orbit "
                      "ECP files, sopseud)", source="bundled",
            citation=("Energy-consistent pseudopotentials of the Stuttgart/Cologne group, University of Cologne "
                      "(each ECP's own reference on its page)",)))
        return out

    def choices(self, selection, ctx) -> List[Any]:
        if self._choices is None:
            from mace.core.refusal import Choice
            self._choices = [Choice(value=name, label=name, offered=True)
                             for name in self._constants().INTERNAL_BASIS_SETS]
        return self._choices


#: CRYSTAL's own texts of the Magnetic order control (MAG-SPEC §4.6 T-16, T-17; §6.2 the question in CRYSTAL's
#: grammar, which the planner uses too): ``mace.magnetic.texts.for_code`` names the keys
MAGNETIC_TEXTS = {
    "T16": "Not set: spin-polarized, no starting pattern; the run starts without moments on the atoms",
    "T17": ("{El} can carry a magnetic moment and no magnetic order is set: the run starts with no spin on any atom "
            "and normally ends nonmagnetic. Set Magnetic order."),
    "NOT_SET": ("Spin-polarized with no starting pattern (MACE's default). The run starts without moments on the "
                "atoms."),
    "CHOICE_LIST": ("  1: Not set (spin-polarized, no starting pattern)", "  2: Nonmagnetic (no spin)",
                    "  3: Ferromagnetic", "  4: Antiferromagnetic", "  5: Ferrimagnetic", "  6: Custom"),
    "PROMPTS": {"order": "Select Magnetic order (1-6) [1]: ", "cell": "Select where to search (1-4) [1]: ",
                "supercell": "Supercell multipliers (three integers, or nine for a matrix): ",
                "pick": "Orderings to write (numbers, or all): ",
                "pick_folder": "Orderings to write for each structure (all, or first N): ",
                "with_fm": "Also write the ferromagnetic state? [y/N] ",
                "with_nm": "Also write the nonmagnetic calculation? [y/N] ",
                "moment": "Starting moment of {El} in μB (negative = down) [{m}]: ",
                "moment_split": "Starting moment of {El} in μB (negative = down; s = set its {n} atoms separately) "
                                "[{m}]: ",
                "moment_atom": "Starting moment of {label} in μB [{m}]: ", "prefix": ""},
    "BACK": None,                      # "b" is an ordinary wrong answer here
}


class CrystalBackend(CrystalRead, CrystalSite, CrystalSchema):
    """CRYSTAL: the read side, the site/job side and the legacy schema, composed."""
    name = "crystal"
    label = "CRYSTAL"

    def __init__(self):
        self._capabilities: Optional[CodeCapabilities] = None
        self.model = CrystalModel()

    @property
    def capabilities(self) -> CodeCapabilities:
        """CRYSTAL's record, built once: what it is, its Setup groups and the accepts tables of
        ``capabilities.tables()`` (CODES §3)."""
        if self._capabilities is None:
            from mace.workflow.common.constants import SETUP_CALC_GROUPS
            self._capabilities = CodeCapabilities(
                domain=frozenset({"electronic"}), facets=frozenset({"electronic"}), drive="batch",
                model_kind=self.model.kind, schema="legacy", setup_groups=SETUP_CALC_GROUPS,
                versions=_versions(), **capabilities.tables())
        return self._capabilities

    # -- versions (PV-A, W20, reads the banner's version) -------------------------------------------

    def detect_version(self, text: str) -> Optional[str]:
        """The version in an output's banner, else in a CRYSTAL module name (one rule, the banner first):
        the banner through ``run_info.crystal_version`` (the ``crystal_version`` property's reader), "CRYSTAL17"
        with "public : 1.0.2 - March 1st, 2018" -> "17 v1.0.2", a banner without a release line -> "17"; a
        module name ``CRYSTAL/17-intel-2023a-1.0.2`` -> "17 v1.0.2", ``CRYSTAL/23-intel-2023a`` -> "23"; else
        None."""
        import re
        from mace.properties.defs.run_info import crystal_version
        if not isinstance(text, str):
            return None
        banner = crystal_version(text) or ""
        major = re.search(r"CRYSTAL(\d{2})", banner)
        if major:
            release = re.search(r"public\s*:\s*(\d+(?:\.\d+)+)", banner)
            return major.group(1) + (" v" + release.group(1) if release else "")
        module = re.search(r"(?<![\w/.-])CRYSTAL/(\d{2})(?=[-_/\s]|$)\S*", text)
        if module is None:
            return None
        release = re.search(r"-(\d+\.\d+\.\d+)$", module.group(0))
        return module.group(1) + (" v" + release.group(1) if release else "")

    def version_key(self, version: str) -> Tuple[int, ...]:
        return dotted_version_key(version)

    # -- the Magnetic order control (``mace.magnetic``, MAG-SPEC §3.6; CODES L5) ------------------------

    #: T-13: a slab, chain or molecule with starting spins is written without symmetry (``mace.magnetic.study``)
    magnetic_without_symmetry_below_3d = True
    #: the control's CRYSTAL texts (``mace.magnetic.texts.for_code``)
    magnetic_texts = MAGNETIC_TEXTS

    def magnetic_types(self, numbers, signs, moments) -> List[int]:
        """spglib types of a magnetic cell as CRYSTAL's input types its atoms: ``handoff_in._types`` on (Z,
        sign); the moments' sizes do not count."""
        from mace.codes.crystal.handoff_in import _types
        return _types([int(z) for z in numbers], [int(s) for s in signs])[0]

    # -- owned by later work packages ---------------------------------------------------------------

    def output_for(self, inp):
        """``<input stem>.out`` beside the deck (``.d12`` or ``.d3``): the file the job script writes."""
        from pathlib import Path
        return Path(inp).with_suffix(".out")

    def restart_artifacts(self, run):
        _later("restart_artifacts", "P6-B")

    # -- the workflow engine's writers (P6-B, CODES §4 B6a) ---------------------------------------

    def write_input(self, calc, work_dir=None, *, structure=None, parent=None, job_name=None, writers=None):
        """The engine's deck: with ``writers`` and an ``EngineStep``, the engine generator's own value
        (calc id or None). With a ``CalculationSpec`` and a ``structure`` (another code's, PX-B): the deck
        ``mace convert`` writes from that structure's CIF (``handoff_in.write_deck``; the CIF, options file
        and log kept in ``<work_dir>/<job_name>.handoff/``), returned as ``[<work_dir>/<job_name>.d12]``.
        Never reads ``capabilities``. Anything else is a ``ValueError``."""
        from mace.codes.crystal.calculations.engine_writers import EngineStep
        if writers is not None and isinstance(calc, EngineStep):
            return writers.write(calc)
        from mace.core.calculation import CalculationSpec
        if isinstance(calc, CalculationSpec):
            if structure is None:
                raise ValueError("write_input with a CalculationSpec needs a structure")
            if work_dir is None or not job_name:
                raise ValueError("write_input with a CalculationSpec needs a work_dir and a job_name")
            from mace.codes.crystal import handoff_in
            return [handoff_in.write_deck(calc, structure, work_dir, job_name)]
        raise ValueError("write_input takes an EngineStep with writers, or a CalculationSpec")

    def stage_restart(self, calc, parent, work_dir, job_name, *, writers=None, kind="guessp", args=()):
        """The engine's restart helper ``kind`` called with ``args``, for an ``EngineStep``: its own
        value (a bool). With a ``CalculationSpec``: ``None`` for a CRYSTAL parent (its restarts stay the
        engine's ``EngineStep`` path), the handoff refusal for a parent of another code (CODES B4, as QE
        answers). Never reads ``capabilities``. Anything else is a ``ValueError``."""
        from mace.codes.crystal.calculations.engine_writers import EngineStep
        if writers is not None and isinstance(calc, EngineStep):
            return writers.restart(kind, *args)
        from mace.core.calculation import CalculationSpec
        if not isinstance(calc, CalculationSpec):
            raise ValueError("stage_restart takes an EngineStep with writers, or a CalculationSpec")
        from mace import codes
        from mace.codes.handoff import RESTART_NEEDS_SAME_CODE
        from mace.core.refusal import Refusal, RefusedError
        from mace.core.run import code_of
        parent_code = code_of(parent) if isinstance(parent, dict) else getattr(parent, "code", self.name)
        if parent_code in (None, self.name):
            return None
        try:
            parent_label = codes.entry(parent_code).label
        except codes.UnknownCode:
            parent_label = parent_code
        raise RefusedError([Refusal(RESTART_NEEDS_SAME_CODE.format(kind=calc.calc_type or "SP",
                                                                   child=codes.entry(self.name).label,
                                                                   parent=parent_label),
                                    axis="source", value=parent_code, code=self.name, category="handoff")])

    def runtime(self, site):
        """How CRYSTAL runs at ``site`` (a loaded ``mace.submission.site.Site``, or None for this
        machine's site settings): ``runtime.runtime(site)``, probed afresh on every call."""
        from mace.codes.crystal import runtime
        return runtime.runtime(site)

    def recovery_handlers(self) -> Dict[str, Callable[..., Any]]:
        """{handler name (as in ``recovery_config.yaml``): the recovery engine's method of that name}:
        ``recovery.handlers.recovery_handlers()``, built afresh on every call."""
        from mace.codes.crystal.recovery import handlers
        return handlers.recovery_handlers()

    def accepts_handoff(self, calc, parent, parent_code):
        """``[]`` for every parent: CRYSTAL needs no artifact of another code for the kinds that start
        from a geometry; ``check_handoff`` refuses properties kinds after a foreign parent (step 4) and a
        deck as a properties parent (step 1) (CODES §13)."""
        return []
