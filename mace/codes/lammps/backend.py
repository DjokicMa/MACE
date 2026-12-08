"""``LammpsBackend``: LAMMPS as a MACE code, the core of LAMMPS.md L0-L3 and L14 (PL-A).

The core owns recognition (LK6), the capability record (``capabilities.record``), the option specs (``schema``),
the manual defaults (``defaults``) and the force-field side (``uff_types``: the typing precheck and the model
policy). It has the ``dynamics`` and ``forcefield`` facets and no electronic one. ``write_input`` is the
writer's (``write.py``, PL-B: B3 first, then the data file, the input script and the run record); reading and
classifying are ``read.py`` and ``classify.py``'s; restarts and recovery are ``recovery.py``'s (LK31).

``lammps`` is registered (``mace/codes/__init__.py``) with the writer (PL-B, W17; LAMMPS.md PLX-1).

Import budget (LAMMPS.md L14 imports fix, PLX-10): the standard library, ``mace.core``, ``mace.codes`` and
``mace.codes.base`` and this package's ``capabilities``, ``defaults``, ``schema`` and ``uff_types`` at module level;
``mace.codes.schema`` inside methods; never numpy, ASE, ``mace.calculators`` (typing imports them when it runs),
``CRYSTALOptToD3`` or ``mace.gui.setup``.
"""
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from mace import codes as _registry
from mace.codes.base import CodeCapabilities
from mace.codes.lammps import capabilities, defaults, schema, uff_types
from mace.core.calc_types import base_kind
from mace.core.refusal import Refusal
from mace.core.selection import PartialSelection

# LK6: recognition by content, never by suffix alone
_READ_DATA = re.compile(r"(?m)^[ \t]*read_data[ \t]+\S")
_RUN_OR_MIN = re.compile(r"(?m)^[ \t]*(run|minimize)[ \t]+\S")
_MINIMIZE = re.compile(r"(?m)^[ \t]*minimize[ \t]+\S")
_RUN = re.compile(r"(?m)^[ \t]*run[ \t]+(\S+)")
_BANNER = re.compile(rb"(?m)^LAMMPS \(\d{1,2} [A-Z][a-z]{2} \d{4}")
_BANNER_TEXT = re.compile(r"(?m)^LAMMPS \(\d{1,2} [A-Z][a-z]{2} \d{4}")
_VERSION = re.compile(r"(\d{1,2})\s*([A-Z][a-z]{2})[a-z]*\s*(\d{4})(?:\D+(\d+))?")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_HEAD = 65536


def _later(member: str, owner: str):
    raise NotImplementedError("%s: %s, MACE 1.1.7" % (member, owner))


def _kind_of_commands(text: str) -> Optional[str]:
    """LK6: a ``minimize`` command -> OPT; else a ``run N`` with N > 0 -> MD; else ``run 0`` -> SP."""
    if _MINIMIZE.search(text):
        return "OPT"
    steps = []
    for m in _RUN.finditer(text):
        try:
            steps.append(int(m.group(1)))
        except ValueError:
            continue
    if any(n > 0 for n in steps):
        return "MD"
    return "SP" if 0 in steps else None


class LammpsBackend:
    """LAMMPS (SP: ``run 0``; OPT: ``minimize``; MD: NVT ``run N``). Core plus the ``dynamics`` and ``forcefield``
    facets."""
    name = "lammps"
    label = "LAMMPS"

    def __init__(self):
        self.model = uff_types.LammpsModel()
        self._capabilities: Optional[CodeCapabilities] = None

    @property
    def capabilities(self) -> CodeCapabilities:
        if self._capabilities is None:
            self._capabilities = capabilities.record(self.model.kind)
        return self._capabilities

    # -- recognition (B2: total, by content; LK6) ---------------------------------------------------------------

    def claims_input(self, path: Path, text: str) -> bool:
        return isinstance(text, str) and bool(_READ_DATA.search(text)) and bool(_RUN_OR_MIN.search(text))

    def claims_output(self, path: Path, head: bytes) -> bool:
        return (isinstance(head, (bytes, bytearray)) and isinstance(path, (str, Path)) and Path(path).suffix == ".log"
                and bool(_BANNER.search(bytes(head[:_HEAD]))))

    def calc_kind_of_input(self, path: Path, text: str) -> Optional[str]:
        if not self.claims_input(path, text):
            return None
        return _kind_of_commands(text)

    def calc_kind_of_output(self, path: Path, text: str) -> Optional[str]:
        """The sibling ``.lmp``'s kind; else the commands LAMMPS echoes into the log, by the same rule."""
        if not isinstance(text, str) or not _BANNER_TEXT.search(text[:_HEAD]):
            return None
        inp = None
        try:
            sibling = Path(path).with_suffix(".lmp")
            if sibling.is_file():
                with open(sibling, encoding="utf-8", errors="replace") as fh:
                    inp = fh.read(_registry.INPUT_TEXT_CAP)
        except (OSError, ValueError, TypeError):      # an unreadable or unnamed path: no sibling (B2)
            inp = None
        if inp is not None:
            kind = self.calc_kind_of_input(sibling, inp)
            if kind is not None:
                return kind
        return _kind_of_commands(text)

    def output_for(self, inp: Path) -> Path:
        return Path(inp).with_suffix(".log")

    def version_key(self, version: str) -> Tuple[int, ...]:
        """LAMMPS versions are dates: ``2Aug2023`` -> (2023, 8, 2); a stable update adds its number
        (``stable_2Aug2023_update2`` -> (2023, 8, 2, 2)). Raises ``ValueError`` for anything else."""
        m = _VERSION.search(version) if isinstance(version, str) else None
        if m is None or m.group(2) not in _MONTHS:
            raise ValueError("not a LAMMPS version: %r" % (version,))
        key = (int(m.group(3)), _MONTHS.index(m.group(2)) + 1, int(m.group(1)))
        return key + ((int(m.group(4)),) if m.group(4) else ())

    # -- reading (PL-C, PL-G) --------------------------------------------------------------------------------------

    def classify(self, out: Path):
        from mace.codes.lammps import classify
        return classify.classify(out)

    def facts(self, out: Path):
        from mace.codes.lammps import read
        return read.facts(out)

    def detect_version(self, text: str) -> Optional[str]:
        from mace.codes.lammps import read
        return read.detect_version(text)

    def final_structure(self, out: Path):
        from mace.codes.lammps import read
        return read.final_structure(out)

    def input_structure(self, inp: Path):
        from mace.codes.lammps import read
        return read.input_structure(inp)

    def ensure_sidecar(self, inp: Path, *, periodicity: Optional[int] = None):
        from mace.codes.lammps import runtime
        return runtime.ensure_sidecar(inp, periodicity=periodicity)
    ensure_sidecar.in_memory = True     # nothing is written (LK6): only a folder build's recording asks for it

    def extract(self, out: Path, material_id: str, calc_id: str) -> Dict[str, Any]:
        from mace.codes.lammps import extract
        return extract.extract(out, material_id, calc_id)

    def extractor_script(self) -> str:
        from mace.codes.lammps import extract
        return extract.extractor_script()

    def find_sibling(self, out: Path, kind: str) -> Optional[Path]:
        from mace.codes.lammps import extract
        return extract.find_sibling(out, kind)

    # -- the dynamics facet (PL-C) --------------------------------------------------------------------------------

    def md_intent_from_input(self, inp: Path):
        from mace.codes.lammps.read import md_intent_from_input        # a module function, not a facet call (CODES B1)
        return md_intent_from_input(inp)

    def trajectory_of(self, run):
        from mace.codes.lammps.read import trajectory_of        # a module function, not a facet call (CODES B1)
        return trajectory_of(run)

    def frame(self, run, i: int):
        from mace.codes.lammps.read import frame        # a module function, not a facet call (CODES B1)
        return frame(run, i)

    def thermo_series(self, run):
        from mace.codes.lammps.read import thermo_series        # a module function, not a facet call (CODES B1)
        return thermo_series(run)

    # -- the forcefield facet (LK8, LK9) ---------------------------------------------------------------------------

    def assign_types(self, structure, forcefield: str) -> List[Refusal]:
        """Every atom the force field cannot type, one RT1 each (LK8 step 2); ``[]`` when all are typed."""
        return uff_types.refusals(structure, forcefield)

    def parameter_files(self, calc) -> List[Any]:
        return uff_types.table_files(calc.method.name)

    # -- writing (B3 here; the writer is PL-B's) -------------------------------------------------------------------

    def write_input(self, calc, work_dir, *, structure=None, parent=None, job_name=None) -> List[Path]:
        """``<job>.lmp``, ``<job>.data``, ``<job>.mace.json`` (``write.write_input``, PL-B): B3 before anything else,
        ``offer()`` (a model-coverage refusal becomes every RT1, LAMMPS.md PLX-12), the option checks and the
        writer's own refusals, then the files."""
        from mace.codes.lammps import write
        return write.write_input(self, calc, work_dir, structure=structure, parent=parent, job_name=job_name)

    def accepts_handoff(self, calc, parent, parent_code) -> List[Refusal]:
        """``[]``: SP, OPT and MD need only the parent's geometry (LK37)."""
        return []

    # -- run time (PL-E, QL-J) -------------------------------------------------------------------------------------

    def restart_artifacts(self, run):
        """``structure`` (``<job>_final.data``, else ``<job>_final.lammpstrj``), ``trajectory`` (``<job>.lammpstrj``)
        and ``log`` (``<job>.log``), each when present; nothing crosses codes (CODES B4)."""
        from mace.core.run import Artifact
        from mace.core.trajectory import sha256_file
        work, job = Path(run.work_dir), run.job_name
        final = next((p for p in (work / (job + "_final.data"), work / (job + "_final.lammpstrj")) if p.is_file()),
                     None)
        found = [("structure", final), ("trajectory", work / (job + ".lammpstrj")), ("log", work / (job + ".log"))]
        return [Artifact(kind, self.name, str(p), sha256_file(p)) for kind, p in found if p is not None and p.is_file()]

    def job_template(self, stage: str):
        from mace.codes.lammps import runtime
        return runtime.job_template(stage)

    def runtime(self, site):
        from mace.codes.lammps import runtime
        return runtime.runtime(site)

    def scratch_subdir(self, stage: str) -> str:
        from mace.codes.lammps import runtime
        return runtime.scratch_subdir(stage)

    def default_resources(self, stage: str, kind: str, node_type: Optional[str] = None):
        from mace.codes.lammps import runtime
        return runtime.default_resources(stage, kind, node_type)

    def site_tables(self) -> Dict[str, Set[str]]:
        from mace.codes.lammps import runtime
        return runtime.site_tables()

    def recovery_handlers(self) -> Dict[str, Callable[..., Any]]:
        """``{class: CodeHandler}`` of LK31 (``recovery.handlers``); every other class is never retried."""
        from mace.codes.lammps import recovery
        return recovery.handlers()

    # -- schema (CODES §8-§9; decision 58) -------------------------------------------------------------------------

    def setup_schema(self, mode: str) -> Dict[str, Any]:
        """The generated form of an SP selection (LAMMPS has no legacy Setup schema)."""
        from mace.codes import schema as _schema
        sel = PartialSelection(code=self.name, calc_type="SP")
        return _schema.to_form_json(_schema.specs_for(sel), sel)

    def option_specs(self, selection: PartialSelection) -> Tuple[Any, ...]:
        """LAMMPS's own specs for the selection's base kind (``schema.specs_for_kind``)."""
        return schema.specs_for_kind(base_kind(selection.calc_type))

    def override_keys(self, kind: str) -> Tuple[str, ...]:
        """The generic recorded specs visible for a force-field method, then every recorded LAMMPS spec of the
        kind (a ``lammps.`` spec gated on another field, as the pressure target on box relaxation, is still a
        plan key)."""
        from mace.codes import schema as _schema
        sel = PartialSelection(code=self.name, calc_type=kind, extra={"method_class": "forcefield"})
        specs = _schema.specs_for(sel)
        visible = _schema.validate_with_origins(specs, {}, sel)[0]
        own = {s.key for s in self.option_specs(sel)}
        return tuple(s.key for s in specs if s.record and (s.key in visible or s.key in own))

    def manual_default(self, setting: str, calc_kind: str):
        return defaults.manual_default(setting, calc_kind)

    def name_parts(self, calc, resolved, structure):
        """The slots of the run name (LAMMPS.md L2; ``mace.codes.lammps.naming``, QL-H1b)."""
        from mace.codes.lammps import naming
        return naming.name_parts(self, calc, resolved, structure)

    def prompt_layout(self, selection):
        """How the generated prompts are arranged (``mace.codes.lammps.prompts``, QL-H1b; CODES §10.2)."""
        from mace.codes.lammps import prompts
        return prompts.layout(selection)

    def child_parent_values(self, parent_options, structure, answer):
        """A finished LAMMPS parent's options as a child's ``parent_values`` and LK37's ask (B6 "a"): the derived
        values only when the user set them on the parent (``write.parent_values``); ``(values, ask)``, the ask
        (``write.supercell_ask``) not None when the parent's supercell was user-set, the child's structure is
        itself a supercell (it carries ``supercell_copies``: an MD frame or an unfolded final) and ``answer``
        (``rule`` or ``parent``) is not given yet. A folded child (an OPT or SP final in the input cell) keeps the
        user's supercell without asking (REV-W19 finding 10; Marcus's Q-B6 (a), rounds 52-53)."""
        from mace.codes.lammps import write
        copies = dict(getattr(structure, "provenance", ()) or ()).get("supercell_copies")
        if answer is None and structure is not None and copies is None:
            answer = "parent"
        ask = write.supercell_ask(parent_options, structure, answered=answer)
        if ask is not None and answer is None:
            return write.parent_values(parent_options), ask
        return write.parent_values(parent_options, supercell_from=answer), None

    def store_run(self, db, out: Path, *, material_id: str, calc_id: str, run_record=None) -> Dict[str, Any]:
        """The queue callback's store path (L13 LK34): ``extract.store``; a refused store raises ``RefusedError``."""
        from mace.codes.lammps import extract
        from mace.core.refusal import RefusedError
        try:
            return extract.store(db, out, material_id=material_id, calc_id=calc_id, run_record=run_record)
        except extract.StoreRefused as exc:
            raise RefusedError([Refusal(exc.reason, code=extract.CODE, category="input")]) from None
