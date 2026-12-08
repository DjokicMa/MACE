"""``FakeMDCode``: the development fake of a classical dynamics code (CODES §3, §4, §6 G4-G6).

A batch force-field code with the dynamics and forcefield facets that runs nothing real: its input is a
JSON deck holding the calculation, its options, the structure and the parent; ``run_fake`` (dev and
tests only) writes the output a real run would leave: a JSON document and, for ``MD``, a stdlib
extended-XYZ trajectory with a thermo series that has an equilibration transient (CORE §3). It covers
what a classical code declares: a capability record that ``offer()`` and ``options()`` read, total
recognition by content (B2), a writer that checks ``offer()``, the MD settings (``md_gaps``, CORE M3)
and the atom typing before it touches disk (B3), the trajectory reads behind ``has_facet`` (B1), and
the manual defaults of the generic MD and OPT settings, so it takes every decision-58 check (CODES §4
notes; §8-§10). It has no electronic facet. Registered as a dev entry it is never submitted or stored:
``job_template`` gives the G6 refusal (``mace.codes.submission_refusal``).

The private base ``_FakeClassical`` holds what this code shares with ``FakeMCCode`` (``fake_mc.py``).

Imports: the standard library, ``mace.core``, ``mace.codes`` and ``mace.codes.base`` at module level
(CODES §1, L6); ``mace.codes.schema`` inside methods.
"""
import dataclasses
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mace import codes as _registry
from mace.codes.base import CodeCapabilities, FacetError, ModelSupport, Resources, Runtime, offer
from mace.core.calculation import CalculationSpec, intent_of
from mace.core.dynamics import MDIntent, md_gaps
from mace.core.options import NO_MANUAL_DEFAULT, ManualDefault, OptionSpec
from mace.core.refusal import Refusal, RefusedError
from mace.core.run import Outcome, RunFacts, dotted_version_key
from mace.core.selection import PartialSelection
from mace.core.structure import Structure
from mace.core.trajectory import FrameSummary, TrajectoryRef, frame as _core_frame, sha256_file

INPUT_MARK = "mace_fake_code"
OUTPUT_MARK = "mace_fake_output"
_SUPPORTED = ("supported", "")
_MAX_Z = 54                                    # the fake force field types H to Xe
_LATTICE = re.compile(r'Lattice="([^"]*)"')
_PBC = re.compile(r'pbc="([^"]*)"')


def _manual(label: str) -> Dict[str, ManualDefault]:
    """The settings a fake classical code resolves (decision 58), with ``label`` in each source."""
    return {
        "min.force_tol": ManualDefault(0.0, "eV/Å", "ftol", label + " minimize"),
        "min.force_norm": ManualDefault("two", None, "min_modify norm", label + " min_modify"),
        "min.max_steps": ManualDefault(NO_MANUAL_DEFAULT, None, "maxiter", label + " minimize"),
        "min.energy_tol": ManualDefault(1e-4, None, "etol", label + " minimize"),
        "min.algorithm": ManualDefault("cg", None, "min_style", label + " min_style"),
        "md.temperature": ManualDefault(NO_MANUAL_DEFAULT, "K", "temp", label + " velocity"),
        "md.timestep": ManualDefault(0.001, "ps", "timestep", label + " timestep"),
        "md.steps": ManualDefault(NO_MANUAL_DEFAULT, None, "run", label + " run"),
        "md.thermostat": ManualDefault(NO_MANUAL_DEFAULT, None, "fix", label + " fix"),
        "md.friction": ManualDefault(NO_MANUAL_DEFAULT, None, "damp", label + " fix langevin"),
        "md.seed": ManualDefault(NO_MANUAL_DEFAULT, None, "seed", label + " velocity"),
        "md.velocity_init": ManualDefault("uniform", None, "dist", label + " velocity"),
        "md.frame_stride": ManualDefault(NO_MANUAL_DEFAULT, None, "dump", label + " dump"),
        "md.analysis.mser_batch": ManualDefault(NO_MANUAL_DEFAULT, None, "", "MACE analysis"),
        "md.analysis.mser_min_batches": ManualDefault(NO_MANUAL_DEFAULT, None, "", "MACE analysis"),
    }


def _document(path: Path, mark: str, name: str, text: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The JSON object at ``path`` (or in ``text``) when it carries ``mark: name``; ``None`` for anything
    else (never raises)."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8") if text is None else text)
    except Exception:                      # boundary: total recognition (CODES §4 B2)
        return None
    return doc if isinstance(doc, dict) and doc.get(mark) == name else None


def _structure(value: Any) -> Optional[Structure]:
    try:
        return None if value is None else Structure.from_dict(value)
    except (KeyError, TypeError, ValueError):
        return None


def _output_path(inp: Path) -> Path:
    inp = Path(inp)
    return inp.with_name(inp.stem + ".out.json")


def _write_json(path: Path, doc: Dict[str, Any]) -> None:
    path.write_text(json.dumps(doc, sort_keys=True, allow_nan=False), encoding="utf-8")


# --- the trajectory file: a stdlib extended XYZ ----------------------------------------------------

def _write_trajectory(path: Path, frames: List[Structure], times: List[float]) -> None:
    """One frame per block: the atom count, ``Lattice="<9 floats>" Properties=Z:I:1:pos:R:3 pbc="T T F"
    Time=<ps>``, then ``<Z> <x> <y> <z>`` per atom. Floats are written with ``repr`` (exact round trip);
    a non-periodic lattice vector is written as ``0 0 0``."""
    lines = []
    for s, t in zip(frames, times):
        lattice = " ".join("0 0 0" if v is None else " ".join(repr(float(x)) for x in v) for v in s.lattice)
        pbc = " ".join("T" if p else "F" for p in s.pbc)
        lines.append(str(len(s.numbers)))
        lines.append('Lattice="%s" Properties=Z:I:1:pos:R:3 pbc="%s" Time=%r' % (lattice, pbc, float(t)))
        lines.extend("%d %r %r %r" % ((z,) + tuple(float(x) for x in p)) for z, p in zip(s.numbers, s.positions))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_frame(ref: TrajectoryRef, i: int) -> Structure:
    """Frame ``i`` of the trajectory file: numbers, positions and lattice (``None`` for each axis whose
    ``pbc`` flag is ``F``)."""
    lines = Path(ref.path).read_text(encoding="utf-8").splitlines()
    at, k = 0, 0
    while at < len(lines):
        n = int(lines[at])
        if k == i:
            header = lines[at + 1]
            flags = [f == "T" for f in _PBC.search(header).group(1).split()]
            values = [float(x) for x in _LATTICE.search(header).group(1).split()]
            lattice = tuple(tuple(values[3 * a:3 * a + 3]) if flags[a] else None for a in range(3))
            numbers, positions = [], []
            for row in lines[at + 2:at + 2 + n]:
                z, x, y, w = row.split()
                numbers.append(int(z))
                positions.append((float(x), float(y), float(w)))
            return Structure(numbers=tuple(numbers), positions=tuple(positions), lattice=lattice)
        at += n + 2
        k += 1
    raise IndexError("frame %d is not in %s (%d frames)" % (i, Path(ref.path).name, k))


# --- the fake runs (dev and tests only) --------------------------------------------------------------

def _md_output(deck: Dict[str, Any], structure: Structure, inp: Path) -> Dict[str, Any]:
    md = MDIntent.from_dict(deck["calc"]["md"])
    n_atoms = len(structure.numbers)
    n = md.steps // md.stride + 1
    frames, times, potential, temperature = [], [], [], []
    for k in range(n):
        positions = list(structure.positions)
        x, y, z = positions[0]
        positions[0] = (x + 0.001 * k, y, z)
        frames.append(dataclasses.replace(structure, positions=tuple(positions)))
        times.append(k * md.stride * md.timestep_fs / 1000)
        potential.append(-n_atoms + 0.5 * math.exp(-k / 10))
        temperature.append(md.temperature_k * (1 - 0.5 * math.exp(-k / 10)))
    traj = inp.stem + "_traj.extxyz"
    _write_trajectory(inp.with_name(traj), frames, times)
    thermo = FrameSummary(time_ps=tuple(times), series={"potential_energy_ev": tuple(potential),
                                                         "temperature_k": tuple(temperature)})
    return {"trajectory": traj, "stride_fs": md.stride * md.timestep_fs, "thermo": thermo.to_dict(),
            "energy_ev": potential[-1], "final_structure": frames[-1].to_dict()}


def run_fake(inp: Path) -> Path:
    """Run a ``fake_md`` deck: write ``output_for(inp)`` (and, for ``MD``, the trajectory next to it)."""
    inp = Path(inp)
    deck = json.loads(inp.read_text(encoding="utf-8"))
    out = {OUTPUT_MARK: FakeMDCode.name, "calc": deck["calc"]}
    structure = _structure(deck.get("structure"))
    if structure is None:
        out.update(status="failed", error="no structure")
    elif deck["calc"]["calc_type"] == "MD":
        out.update(status="completed", **_md_output(deck, structure, inp))
    else:
        out.update(status="completed", energy_ev=-1.0 * len(structure.numbers), final_structure=structure.to_dict())
    path = _output_path(inp)
    _write_json(path, out)
    return path


class FakeForceField:
    """The model input of a fake classical code: UFF, which is built into MACE (nothing to choose or license)."""
    kind = "forcefield"

    def describe(self, calc) -> Dict[str, Any]:
        return {}

    def refusals(self, structure, calc) -> List[Any]:
        return []

    def licenses(self) -> List[Any]:
        return []

    def choices(self, selection, ctx) -> List[Any]:
        return []


class _FakeClassical:
    """What the fake classical codes share: recognition, writing, reading, the forcefield facet, the job
    side and the settings side. A subclass sets ``name``, ``label``, ``_KINDS`` and ``_record()``."""
    name = ""
    label = ""
    _KINDS: Tuple[str, ...] = ()

    def __init__(self):
        self._capabilities: Optional[CodeCapabilities] = None
        self.model = FakeForceField()
        self._manual = _manual(self.label)

    @property
    def capabilities(self) -> CodeCapabilities:
        """Built once (CODES §3)."""
        if self._capabilities is None:
            self._capabilities = self._record()
        return self._capabilities

    def _record(self) -> CodeCapabilities:
        raise NotImplementedError

    def _doc(self, path: Path, mark: str, text: Optional[str] = None) -> Optional[Dict[str, Any]]:
        return _document(path, mark, self.name, text)

    def _calc_kind(self, doc: Optional[Dict[str, Any]]) -> Optional[str]:
        calc = doc.get("calc") if doc is not None else None
        kind = calc.get("calc_type") if isinstance(calc, dict) else None
        return kind if kind in self._KINDS else None

    # -- recognition by content, total (B2) ------------------------------------------------------------

    def claims_output(self, path: Path, head: bytes) -> bool:
        needle = ('"%s": "%s"' % (OUTPUT_MARK, self.name)).encode()     # how json.dumps writes the mark
        return isinstance(head, (bytes, bytearray)) and needle in head

    def claims_input(self, path: Path, text: str) -> bool:
        return self._doc(path, INPUT_MARK, text) is not None

    def calc_kind_of_input(self, path: Path, text: str) -> Optional[str]:
        return self._calc_kind(self._doc(path, INPUT_MARK, text))

    def calc_kind_of_output(self, path: Path, text: str) -> Optional[str]:
        return self._calc_kind(self._doc(path, OUTPUT_MARK, text))

    # -- writing (B3) ----------------------------------------------------------------------------------

    def _setting_refusals(self, calc: CalculationSpec) -> List[Refusal]:
        """The refusals of the calculation's MD settings (the code's own step, CORE M3)."""
        return []

    def write_input(self, calc: CalculationSpec, work_dir: Path, *, structure: Optional[Structure], parent: Any,
                    job_name: str) -> List[Path]:
        """``<job_name>.json``: the calculation, its options, the structure and the parent; refused by
        ``offer()``, the MD settings and the atom typing before anything is written."""
        refusals: List[Refusal] = []
        verdict = offer(self.name, calc.calc_type, structure, intent_of(calc))
        if isinstance(verdict, Refusal):
            refusals.append(verdict)
        refusals.extend(self._setting_refusals(calc))
        if structure is not None:
            refusals.extend(self.assign_types(structure, calc.method.name))
        if refusals:
            raise RefusedError(refusals)
        spec = calc.to_dict()
        deck = {INPUT_MARK: self.name, "calc": spec, "options": spec["settings"].get("options", {}),
                "structure": None if structure is None else structure.to_dict(),
                "parent": None if parent is None else parent.to_dict()}
        path = Path(work_dir) / (job_name + ".json")
        _write_json(path, deck)
        return [path]

    def output_for(self, inp: Path) -> Path:
        return _output_path(inp)

    def restart_artifacts(self, run) -> List[Any]:
        return []

    # -- reading ---------------------------------------------------------------------------------------

    def classify(self, out: Path) -> Tuple[str, Optional[str]]:
        doc = self._doc(out, OUTPUT_MARK)
        if doc is None:
            return ("unknown", None)
        try:
            status = Outcome(doc.get("status")).value
        except ValueError:
            status = "unknown"
        error = doc.get("error")
        return (status, error if isinstance(error, str) else None)

    def facts(self, out: Path) -> RunFacts:
        doc = self._doc(out, OUTPUT_MARK)
        status, error = self.classify(out)
        if doc is None:
            return RunFacts(outcome=Outcome.UNKNOWN)
        energy = doc.get("energy_ev")
        return RunFacts(outcome=Outcome(status), calc_kind=self._calc_kind(doc), error_class=error,
                        energy_ev=None if energy is None else float(energy),
                        final_structure=_structure(doc.get("final_structure")))

    def final_structure(self, out: Path) -> Optional[Structure]:
        doc = self._doc(out, OUTPUT_MARK)
        return None if doc is None else _structure(doc.get("final_structure"))

    def input_structure(self, inp: Path) -> Optional[Structure]:
        doc = self._doc(inp, INPUT_MARK)
        return None if doc is None else _structure(doc.get("structure"))

    def extract(self, out: Path, material_id: str, calc_id: str) -> Dict[str, Any]:
        doc = self._doc(out, OUTPUT_MARK) or {}
        return {k: doc[k] for k in ("energy_ev",) if doc.get(k) is not None}

    def extractor_script(self) -> str:
        return ""

    def find_sibling(self, out: Path, kind: str) -> Optional[Path]:
        return None

    def detect_version(self, text: str) -> Optional[str]:
        return None

    def version_key(self, version: str) -> Tuple[int, ...]:
        return dotted_version_key(version)

    # -- the forcefield facet --------------------------------------------------------------------------

    def assign_types(self, structure: Structure, forcefield: str) -> List[Refusal]:
        """One ``Refusal`` per atom the fake force field has no type for (Z above 54), in atom order."""
        return [Refusal("%s has no %s type for atom %d (Z = %d)" % (self.label, forcefield, i + 1, z),
                        axis="structure", value=str(z), code=self.name, category="structure")
                for i, z in enumerate(structure.numbers) if not 1 <= z <= _MAX_Z]

    def parameter_files(self, calc: CalculationSpec) -> List[Any]:
        return []

    # -- the job side ----------------------------------------------------------------------------------

    def job_template(self, stage: str) -> Path:
        refusal = _registry.submission_refusal(self.name)
        if refusal is not None:
            raise RefusedError([refusal])
        raise NotImplementedError("job_template: %s has no job fragment yet; the fake-SLURM template comes "
                                  "with the end-to-end tests" % self.label)

    def runtime(self, site) -> Runtime:
        return Runtime(self.name, (), {}, {})

    def scratch_subdir(self, stage: str) -> str:
        return self.name

    def default_resources(self, stage: str, kind: str, node_type: Optional[str] = None) -> Resources:
        return Resources(ntasks=1)

    def site_tables(self) -> Dict[str, Any]:
        return {}

    def recovery_handlers(self) -> Dict[str, Any]:
        return {}

    # -- the settings side (decision 58) ---------------------------------------------------------------

    def option_specs(self, selection) -> Tuple[OptionSpec, ...]:
        return ()

    def manual_default(self, setting: str, calc_kind: str) -> ManualDefault:
        """Kind-aware: ``md.*`` only for MD, ``min.*`` only for OPT (a code resolves what the kind writes)."""
        if not isinstance(setting, str) or setting not in self._manual or \
                setting.startswith("md.") and calc_kind != "MD" or setting.startswith("min.") and calc_kind != "OPT":
            raise KeyError(setting)
        return self._manual[setting]

    def override_keys(self, kind: str) -> Tuple[str, ...]:
        """Every recorded spec visible under an offered method class (CODES §4 decision-58 note)."""
        from mace.codes import schema
        keys: List[str] = []
        for cls, (status, _) in self.capabilities.method_classes.items():
            if status not in ("supported", "experimental"):
                continue
            sel = PartialSelection(code=self.name, calc_type=kind, extra={"method_class": cls})
            for s in schema.specs_for(sel):
                if s.record and s.key not in keys:
                    keys.append(s.key)
        return tuple(keys)

    def setup_schema(self, mode: str) -> Dict[str, Any]:
        from mace.codes import schema
        sel = PartialSelection(code=self.name)
        return schema.to_form_json(self.option_specs(sel), sel)

    def accepts_handoff(self, calc, parent, parent_code: str) -> List[Refusal]:
        return []


class FakeMDCode(_FakeClassical):
    """FAKEMD: a classical dynamics code that runs nothing (dev entry ``fake_md``)."""
    name = "fake_md"
    label = "FAKEMD"
    _KINDS = ("SP", "OPT", "MD")

    def _record(self) -> CodeCapabilities:
        return CodeCapabilities(
            domain=frozenset({"classical"}), facets=frozenset({"dynamics", "forcefield"}), drive="batch",
            model_kind=self.model.kind, schema="optionspec",
            periodicities={d: _SUPPORTED for d in (0, 1, 2, 3)},
            calc_kinds={k: _SUPPORTED for k in self._KINDS},
            method_classes={"forcefield": _SUPPORTED}, models={"forcefield": ModelSupport(("UFF",), "native")},
            ensembles={"nvt": _SUPPORTED}, thermostats={"langevin": _SUPPORTED, "nose-hoover": _SUPPORTED},
            barostats={}, cell_dofs=frozenset(), charged_cells=(True, ""),
            property_kinds=frozenset({"energy", "trajectory", "thermo_series"}),
            input_suffixes={k: ".json" for k in self._KINDS})

    def _setting_refusals(self, calc: CalculationSpec) -> List[Refusal]:
        if calc.calc_type != "MD" or calc.md is None:
            return []
        caps = self.capabilities
        return list(md_gaps(calc.md, code=self.name, label=self.label, thermostats=caps.thermostats,
                            barostats=caps.barostats, cell_dofs=caps.cell_dofs))

    def extract(self, out: Path, material_id: str, calc_id: str) -> Dict[str, Any]:
        doc = self._doc(out, OUTPUT_MARK) or {}
        got = super().extract(out, material_id, calc_id)
        if doc.get("thermo") is not None:
            got["md_thermo_series"] = doc["thermo"]
        return got

    # -- the dynamics facet ----------------------------------------------------------------------------

    def md_intent_from_input(self, inp: Path) -> MDIntent:
        doc = self._doc(inp, INPUT_MARK)
        md = (doc.get("calc") or {}).get("md") if doc is not None else None
        if md is None:
            raise ValueError("%s is not a %s input with MD settings" % (Path(inp).name, self.label))
        return MDIntent.from_dict(md)

    def _output(self, run) -> Optional[Dict[str, Any]]:
        return self._doc(Path(run.work_dir) / (run.job_name + ".out.json"), OUTPUT_MARK)

    def trajectory_of(self, run) -> Optional[TrajectoryRef]:
        doc = self._output(run)
        if doc is None or not doc.get("trajectory") or doc.get("thermo") is None:
            return None
        path = Path(run.work_dir) / doc["trajectory"]
        if not path.is_file():
            return None
        times = doc["thermo"]["time_ps"]
        with open(path, encoding="utf-8") as fh:            # the frames' pbc: the first frame's header
            fh.readline()
            pbc = tuple(f == "T" for f in _PBC.search(fh.readline()).group(1).split())
        return TrajectoryRef(path=str(path), fmt="extxyz", sha256=sha256_file(path), n_frames=len(times),
                             time_ps=(float(times[0]), float(times[-1])), stride_fs=float(doc["stride_fs"]),
                             pbc=pbc, variable_cell=False, code=self.name)

    def frame(self, run, i: int) -> Structure:
        ref = self.trajectory_of(run)
        if ref is None:
            raise ValueError("%s run %s has no trajectory" % (self.label, run.job_name))
        return _core_frame(ref, i, _read_frame)

    def thermo_series(self, run) -> FrameSummary:
        doc = self._output(run)
        if doc is None or doc.get("thermo") is None:
            raise ValueError("%s run %s has no thermo series" % (self.label, run.job_name))
        return FrameSummary.from_dict(doc["thermo"])

    # -- never electronic (B1) -------------------------------------------------------------------------

    def kmesh_of(self, inp: Path):
        raise FacetError("FAKEMD has no electronic facet: kmesh_of is never called on it (CODES §4 B1)")

    def fermi(self, run: Path):
        raise FacetError("FAKEMD has no electronic facet: fermi is never called on it (CODES §4 B1)")
