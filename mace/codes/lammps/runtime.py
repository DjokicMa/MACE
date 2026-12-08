"""How LAMMPS runs at a site: the run-time facets of ``LammpsBackend`` (contracts/LAMMPS.md L12 LK32, LK33,
LC6, LC7, PLX-4; CODES contract §14).

- ``job_template(stage)``: the one generator, ``mace/submission/submitlammps.sh`` (stage ``"scf"``, the stage
  ``mace run`` and ``mace submit`` ask every code but CRYSTAL for; every LAMMPS kind), on the shared
  ``mace/submission/prelude.sh``;
- ``scratch_subdir(stage)``: ``"lammps"`` (``$SCRATCH/lammps/<job>/run-<id>``, LC7);
- ``default_resources(stage, kind, node_type)``: SP and OPT 8 tasks, MD 16, 1 node, 1 CPU per task, 2G per
  CPU; SP and OPT four hours, MD one day; no GPU (LK33), the same for every node type (X16);
- ``site_tables()``: the site keys LAMMPS gives meaning to (LK33), consulted by ``mace.submission.site`` only
  when a site file names one of them;
- ``site_values(site)``: those keys of a loaded site, validated, with the built-in defaults;
- ``runtime(site)``: the ``Runtime`` record (the CPU variant's modules, ``lmp``, ``OMP_NUM_THREADS``, the GPU
  device of ``[lammps] gpu_device``; ``purge_before_callback``);
- ``generation_env(...)``, ``site_generation_env(...)``: the generation-time inputs of ``submitlammps.sh``
  (the GPUs of the job, the GPU device, the GPU modules, the KOKKOS threads of the CPU variant), validated and
  passed to ``generator_run.run_script_generator(..., env=...)`` (PLX-4);
- ``local_generation_env(...)`` (``mace run``) and ``submit_generation_env(...)`` (``mace submit``): those
  inputs for one input, after its run record is checked (``foreign_inputs``, RF1);
- ``material_record(inp)``: the ``materials`` row of an input, from its run record.

A run record whose ``.lmp`` or ``.data`` changed after MACE wrote it (``qe.foreign.input_state`` over
``run.inputs``; LIV-SPEC work order D6) is read as ``_edited`` rebuilds it: the force field stays the record's,
the run settings MACE reads back from the script follow the text, and the record is flagged ``hand_edited``.

Stdlib only at module level (CODES L6): ``mace.submission.site``, ``mace.codes`` and ``mace.codes.base`` are
imported inside the functions.
"""
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Set

CODE = "lammps"
STAGES = ("scf",)
# LK33 [modules] lammps: the CPU build (PL.md:22); [modules] lammps_gpu: the KOKKOS-CUDA build [PL-HP1]
MODULES = ("LAMMPS/2Aug2023_update2-foss-2023a-kokkos",)
GPU_MODULES = ("LAMMPS/2Aug2023_update2-foss-2023a-kokkos-CUDA-12.1.1",)
BINARY = "lmp"                                    # LK33 [lammps] lmp
SCRATCH_SUBDIR = "lammps"
# the last line of a LAMMPS run that reached its normal end (L11 COMPLETED, contracts/LAMMPS.md:366); the
# --scratch cleanup of mace run reads it as CRYSTAL's EEEEEEEEEE TERMINATION
NORMAL_END = "Total wall time:"
TEMPLATE = Path(__file__).resolve().parents[2] / "submission" / "submitlammps.sh"
# LK33 [resources.lammps] built-ins (contracts/LAMMPS.md:438): SP/OPT ntasks 8, nodes 1, cpus_per_task 1,
# mem_per_cpu 2G, walltime 04:00:00; MD ntasks 16, 2G, 1-00:00:00; gpus 0. Another kind takes SP's
BUILTIN = {"SP": {"ntasks": 8, "nodes": 1, "cpus_per_task": 1, "mem_form": "mem_per_cpu", "mem": "2G"},
           "OPT": {"ntasks": 8, "nodes": 1, "cpus_per_task": 1, "mem_form": "mem_per_cpu", "mem": "2G"},
           "MD": {"ntasks": 16, "nodes": 1, "cpus_per_task": 1, "mem_form": "mem_per_cpu", "mem": "2G"}}
WALLTIME = {"SP": "04:00:00", "OPT": "04:00:00", "MD": "1-00:00:00"}
SITE_KEYS = {"lammps": ("lmp", "bin_dir", "threads", "kokkos_cpu", "gpu_device", "gpu_type"),
             "modules": ("lammps", "lammps_gpu"), "resources": ("lammps",)}
# a module name the generator writes into `module load` lines (site.MODULE_RE's charset, no spaces)
MODULE_TEXT_RE = re.compile(r"^[A-Za-z0-9._+/-]{1,200}$")
# [lammps] gpu_type: the GPU type a SLURM job asks for (SLURM's --gpus=[type:]number, e.g. a100); unset by
# default: --gpus=<n>, any type (decision 58: a site setting, never a hard-coded type)
GPU_TYPE_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
MAX_GPUS = 64                                     # site.py's [resources.<code>] gpus limit
#: the GPUs a ``mace run`` job may ask for: its script exposes only the one device of ``[lammps] gpu_device``
#: (``local_generation_env``; ``mace.submission.local_run.check_gpus`` refuses more before the plan, FIX-W20)
RUN_MAX_GPUS = 1
RUN_GPUS_REFUSAL = "mace run uses the one GPU of [lammps] gpu_device; set gpus = 1 or submit the job"


def _site_mod():
    from mace.submission import site
    return site


def _stage(stage: str) -> str:
    if stage not in STAGES:
        raise KeyError("unknown LAMMPS job stage %r (stages: %s)" % (stage, ", ".join(STAGES)))
    return stage


def job_template(stage: str) -> Path:
    """The generator of ``stage`` (``"scf"``): ``mace/submission/submitlammps.sh``."""
    _stage(stage)
    return TEMPLATE


def scratch_subdir(stage: str) -> str:
    """The scratch subfolder of a LAMMPS job: ``$SCRATCH/lammps/<job>``."""
    _stage(stage)
    return SCRATCH_SUBDIR


def _kind(kind: Optional[str]) -> str:
    from mace.core.calc_types import base_kind
    k = base_kind(kind) if kind else None
    return k if k in WALLTIME else "SP"


def default_resources(stage: str, kind: Optional[str] = None, node_type: Optional[str] = None):
    """LAMMPS's built-in job size and walltime for ``kind`` (SP, OPT, MD; LK33); no GPU; the same on every
    node type (X16)."""
    from mace.codes.base import Resources
    _stage(stage)
    k = _kind(kind)
    return Resources(**BUILTIN[k], walltime=WALLTIME[k], gpus=0, node_type=node_type)


def site_tables() -> Dict[str, Set[str]]:
    """The ``site.toml`` keys LAMMPS gives meaning to (LK33), as fresh sets: the ``[lammps]`` table,
    ``[modules] lammps`` and ``lammps_gpu``, and ``[resources.lammps]`` (with its ``[resources.lammps.<KIND>]``
    tables)."""
    return {section: set(keys) for section, keys in SITE_KEYS.items()}


def _whole(value: Any, source: str, what: str, lo: int, hi: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < lo or (hi is not None and value > hi):
        raise _site_mod()._bad(source, what, value)
    return value


def site_values(site: Any) -> Dict[str, Any]:
    """LAMMPS's site keys of the loaded ``site`` (``site.code_values``), validated, over the built-in defaults
    (LK33): ``modules``, ``gpu_modules``, ``lmp``, ``bin_dir``, ``threads``, ``kokkos_cpu``, ``gpu_device``,
    ``gpu_type`` (None: unset). Raises ``site.SiteConfigError`` (a ``ValueError``) naming the key."""
    S = _site_mod()
    values = getattr(site, "code_values", None) or {}
    raw, mods = dict(values.get(CODE, {})), dict(values.get("modules", {}))
    src = str(getattr(site, "path", None) or "site.toml")
    out: Dict[str, Any] = {"modules": MODULES, "gpu_modules": GPU_MODULES, "lmp": BINARY, "bin_dir": None,
                           "threads": 1, "kokkos_cpu": False, "gpu_device": 0}
    if "lmp" in raw:
        out["lmp"] = S._valid_exe(raw["lmp"], f"{src}: [lammps] lmp")
    if "bin_dir" in raw and raw["bin_dir"] != "":
        out["bin_dir"] = S._valid_bin_dir(raw["bin_dir"], f"{src}: [lammps] bin_dir")
    if "threads" in raw:
        out["threads"] = _whole(raw["threads"], f"{src}: [lammps] threads", "number (1 to 256)", 1, 256)
    if "kokkos_cpu" in raw:
        if not isinstance(raw["kokkos_cpu"], bool):
            raise S._bad(f"{src}: [lammps] kokkos_cpu", "true or false", raw["kokkos_cpu"])
        out["kokkos_cpu"] = raw["kokkos_cpu"]
    if "gpu_device" in raw:
        out["gpu_device"] = _whole(raw["gpu_device"], f"{src}: [lammps] gpu_device", "GPU index (a number from 0)",
                                   0, 1023)
    out["gpu_type"] = None
    if "gpu_type" in raw and raw["gpu_type"] != "":
        if not isinstance(raw["gpu_type"], str) or not GPU_TYPE_RE.fullmatch(raw["gpu_type"]):
            raise S._bad(f"{src}: [lammps] gpu_type", "GPU type (letters, digits and . _ - only, e.g. a100)",
                         raw["gpu_type"])
        out["gpu_type"] = raw["gpu_type"]
    for key, name in (("modules", "lammps"), ("gpu_modules", "lammps_gpu")):
        if name in mods:
            out[key] = tuple(S._check_modules(mods[name], f"{src}: [modules] {name}", crystal=False))
        elif out["bin_dir"]:
            out[key] = ()         # [lammps] bin_dir without [modules] lammps(_gpu): lmp from that folder, no module
    return out


def runtime(site: Any = None):
    """How LAMMPS runs at ``site`` (a loaded ``mace.submission.site.Site``, or None for this machine's site
    settings): the CPU variant's module list, ``lmp`` (under ``[lammps] bin_dir`` when set),
    ``OMP_NUM_THREADS`` and the GPU device of ``[lammps] gpu_device`` (K5, decision 48: default 0)."""
    from mace.codes.base import Runtime
    if site is None:
        site = _site_mod().safe_load()
    v = site_values(site)
    lmp = os.path.join(v["bin_dir"], v["lmp"]) if v["bin_dir"] else v["lmp"]
    return Runtime(code=CODE, modules=tuple(v["modules"]), binaries={"lmp": lmp},
                   env={"OMP_NUM_THREADS": str(v["threads"])}, gpu_device=v["gpu_device"],
                   purge_before_callback=True)


def generation_env(resources: Any, *, gpu_device: int = 0, gpu_modules: Sequence[str] = GPU_MODULES,
                   kokkos_threads: int = 0, gpu_type: Optional[str] = None) -> Dict[str, str]:
    """The generation-time inputs of ``submitlammps.sh`` (LK32, PLX-4), validated: ``MACE_LAMMPS_GPUS`` from
    the job's ``gpus`` (``resources``: a ``Resources`` or a mapping; none: 0, the CPU variant),
    ``MACE_LAMMPS_GPU_DEVICE``, ``MACE_LAMMPS_GPU_MODULES`` (the GPU variant's ``module load`` list),
    ``MACE_LAMMPS_KOKKOS_THREADS`` (the CPU variant's KOKKOS threads per rank; 0: no KOKKOS flags) and
    ``MACE_LAMMPS_GPU_TYPE`` (``[lammps] gpu_type``: the header asks for ``--gpus=<type>:<n>``; empty:
    ``--gpus=<n>``). Raises ``ValueError`` on a value that cannot be used."""
    gpus = resources.get("gpus", 0) if isinstance(resources, Mapping) else getattr(resources, "gpus", 0)
    gpus = 0 if gpus is None else gpus
    if isinstance(gpus, bool) or not isinstance(gpus, int) or not 0 <= gpus <= MAX_GPUS:
        raise ValueError(f"gpus {gpus!r} is not a whole number from 0 to {MAX_GPUS}")
    if isinstance(gpu_device, bool) or not isinstance(gpu_device, int) or gpu_device < 0:
        raise ValueError(f"the GPU device {gpu_device!r} is not a whole number from 0")
    if isinstance(kokkos_threads, bool) or not isinstance(kokkos_threads, int) or kokkos_threads < 0:
        raise ValueError(f"the KOKKOS threads {kokkos_threads!r} are not a whole number from 0")
    mods = [str(m) for m in gpu_modules]
    for m in mods:
        if not MODULE_TEXT_RE.fullmatch(m):
            raise ValueError(f"the module {m!r} cannot be written into the job script "
                             "(letters, digits and . _ + / - only)")
    if gpu_type is not None and not (isinstance(gpu_type, str) and GPU_TYPE_RE.fullmatch(gpu_type)):
        raise ValueError(f"the GPU type {gpu_type!r} cannot be written into the job script "
                         "(letters, digits and . _ - only)")
    return {"MACE_LAMMPS_GPUS": str(gpus), "MACE_LAMMPS_GPU_DEVICE": str(gpu_device),
            "MACE_LAMMPS_GPU_MODULES": " ".join(mods), "MACE_LAMMPS_KOKKOS_THREADS": str(kokkos_threads),
            "MACE_LAMMPS_GPU_TYPE": gpu_type or ""}


def site_generation_env(site: Any, resources: Any) -> Dict[str, str]:
    """``generation_env`` for a job of ``resources`` at the loaded ``site``: the device of
    ``[lammps] gpu_device``, ``[modules] lammps_gpu``, ``[lammps] threads`` KOKKOS threads when
    ``[lammps] kokkos_cpu`` is true, and the GPU type of ``[lammps] gpu_type``."""
    v = site_values(site)
    return generation_env(resources, gpu_device=v["gpu_device"], gpu_modules=v["gpu_modules"],
                          kokkos_threads=v["threads"] if v["kokkos_cpu"] else 0, gpu_type=v["gpu_type"])


def _input_kind(inp: Path) -> str:
    from mace import codes
    from mace.codes.input_kind import kind_or_refusal
    kind, why = kind_or_refusal(codes.get(CODE), Path(inp), Path(inp).read_text(errors="replace"))
    if why:
        raise ValueError(why)
    return kind


def local_generation_env(inp: Path, *, site: Any, ntasks: int, timeout_s: int) -> Dict[str, str]:
    """The generation env of a ``mace run`` of ``inp`` (its run record checked first, ``foreign_inputs``): the
    job's GPUs from the site's resolved LAMMPS resources for the input's kind (``site.code_job_size``), the GPU
    device, the GPU modules and the KOKKOS threads (``site_generation_env``). ``ntasks`` and ``timeout_s`` (the
    ``--cores`` ranks and the ``--timeout``) need nothing here: the ranks reach ``mpirun`` as
    ``$SLURM_NTASKS``, and LAMMPS has no stop file. A job of two or more GPUs is refused (``ValueError``):
    under ``mace run`` the script exposes only the one device of ``[lammps] gpu_device``."""
    from mace import codes
    foreign_inputs(Path(inp), write=False)
    size = _site_mod().code_job_size(site, codes.get(CODE), "scf", _input_kind(inp))
    gpus = size.get("gpus") or 0
    if isinstance(gpus, int) and not isinstance(gpus, bool) and gpus > RUN_MAX_GPUS:
        raise ValueError(RUN_GPUS_REFUSAL)
    return site_generation_env(site, size)


def submit_generation_env(inp: Path, *, site: Any, resources: Any) -> Dict[str, str]:
    """The generation env of a ``mace submit`` of ``inp`` on the job size ``resources`` (a ``Resources`` or a
    mapping such as ``site.code_job_size``'s), its run record checked first (``foreign_inputs``, RF1):
    ``site_generation_env``. Raises ``ValueError``."""
    foreign_inputs(Path(inp), write=False)
    return site_generation_env(site, resources)


class ForeignInputError(ValueError):
    """A LAMMPS input MACE did not write (no run record): RF1 (contracts/LAMMPS.md LK6, LK38)."""


EDIT_LINE = ("{name}: hand-edited (changed after MACE wrote it); stored as {method} · hand-edited, with the run "
             "settings its text gives")


def _sidecar(inp: Path, *, write: bool = False) -> Dict[str, Any]:
    """The run record of ``inp``; rebuilt by ``_edited`` (and, with ``write``, written) when its ``.lmp`` or
    ``.data`` changed after MACE wrote them. A file ``run.inputs`` lists that is gone raises ``OSError``."""
    from mace.codes.lammps import capabilities
    from mace.codes.qe import foreign
    inp = Path(inp)
    side = inp.with_suffix(".mace.json")
    if not side.is_file():
        raise ForeignInputError(capabilities.rf1(inp.stem))
    try:
        data = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{side.name} cannot be read: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{side.name} is not a MACE run record")
    changed = foreign.edited_files(inp, data)
    if changed:
        data = _edited(inp, data, changed)
        if write:
            from mace.core.identity import canonical_json
            side.write_text(canonical_json(data) + "\n", encoding="utf-8")
    return data


#: the options MACE reads back from a script (codes/lammps/read.py) and how: (key, reader of the .lmp text)
def _read_back(lmp: str) -> Dict[str, Any]:
    from mace.codes.lammps import read
    out: Dict[str, Any] = {"min.force_tol": read.ftol_of(lmp), "md.steps": read.run_steps(lmp)}
    if read._TIMESTEP.search(lmp or ""):
        out["md.timestep"] = read.timestep_ps(lmp) * read.PS_TO_FS
    stride = read.dump_stride(lmp)
    out["md.frame_stride"] = out["lammps.min_dump_every"] = stride
    tol = read.box_relax_tol_bar(lmp)
    out["lammps.box_relax_pressure_tol"] = None if tol is None else read.bar_to_gpa(tol)
    return {k: v for k, v in out.items() if v is not None}


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) <= 1e-9 * max(abs(a), abs(b))             # 500 bar read back as 0.05 GPa
    return a == b


def _edited(inp: Path, data: Dict[str, Any], changed: Sequence[str]) -> Dict[str, Any]:
    """The run record of an input edited after MACE wrote it (work order D6): the method stays the record's (MACE
    does not read a force field back from ``pair_coeff``); the option values MACE reads back from the script (force
    tolerance, MD steps, timestep, dump stride, box-relaxation tolerance) and the MD intent follow the text, each
    changed one marked ``origin`` "user"; ``run.input_edit``, the new ``run.inputs`` and the flag ``hand_edited``."""
    import copy
    from mace.codes.lammps import read
    from mace.codes.qe import foreign
    from mace.core.identity import canonical_json
    data = copy.deepcopy(data)
    run = data.setdefault("run", {})
    lmp = read.read_text(inp) or ""
    options = run.get("options") if isinstance(run.get("options"), dict) else {}
    for key, value in _read_back(lmp).items():
        entry = options.get(key)
        if isinstance(entry, dict) and not _same(entry.get("value"), value):
            options[key] = {**entry, "value": value, "origin": "user", "note": "read from the hand-edited input"}
    if isinstance(run.get("md"), dict) and read.kind_of(lmp, None) == "MD":
        from mace.codes.lammps.read import md_intent_from_input        # a module function, not a facet call (CODES B1)
        try:
            run["md"] = md_intent_from_input(inp).to_dict()
        except (KeyError, ValueError):
            pass                                    # a thermostat MACE does not read back: the record's stays
    try:
        flags = json.loads(run.get("flags_json") or "{}")
    except (TypeError, ValueError):
        flags = {}
    run["flags_json"] = canonical_json({**(flags if isinstance(flags, dict) else {}), foreign.HAND_EDITED: True})
    run["input_edit"] = {"state": foreign.HAND_EDITED, "files": list(changed)}
    run["inputs"] = [{**e, "file": foreign.input_file(inp, e).name, "sha256": foreign.file_sha256(
        foreign.input_file(inp, e))} for e in run["inputs"] if foreign.input_file(inp, e) is not None]
    return data


def edit_line(inp: Path, data: Mapping[str, Any]) -> Optional[str]:
    """The one line ``mace run``, ``mace submit`` and ingest print for a hand-edited input, else None."""
    from mace.codes.qe import foreign
    if not foreign.hand_edited(data):
        return None
    try:
        method = json.loads((data.get("run") or {}).get("method_json") or "{}").get("name")
    except (AttributeError, TypeError, ValueError):
        method = None
    return EDIT_LINE.format(name=Path(inp).name, method=method or "its force field")


def foreign_inputs(inp: Path, *, write: bool = True) -> Optional[str]:
    """Before ``mace run`` (or ``mace submit``) runs anything: ``inp`` must have its run record
    ``<name>.mace.json``; a LAMMPS input without one is refused with RF1 (LK6: no run record is ever written
    for a LAMMPS input). A record whose input changed after MACE wrote it is rebuilt (``_edited``) and, with
    ``write``, written. Returns the line to print for a hand-edited input (``edit_line``), else None. Raises
    ``ForeignInputError`` (a ``ValueError``)."""
    return edit_line(Path(inp), _sidecar(Path(inp), write=write))


def _data_type_counts(data_file: Path) -> Dict[int, int]:
    """The atoms of each type in the ``Atoms`` section of a LAMMPS data file (``atom_style full``:
    ``id mol type q x y z [ix iy iz]``)."""
    counts: Dict[int, int] = {}
    section = None
    with open(data_file, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            text = line.split("#", 1)[0].strip()
            if not text:
                continue
            if re.fullmatch(r"[A-Z][A-Za-z ]*", text):
                section = text
                continue
            if section == "Atoms":
                fields = text.split()
                if len(fields) < 7:
                    raise ValueError(f"{data_file.name}: an Atoms line has {len(fields)} fields, not 7 or 10")
                t = int(fields[2])
                counts[t] = counts.get(t, 0) + 1
    return counts


def material_record(inp: Path, record: Optional[Mapping[str, Any]] = None):
    """``(material_id, formula, metadata)`` of the LAMMPS input ``inp`` for a ``materials`` row
    (``mace run --track``, PQ-H2's ``register_run``): the material id is the run record's (CORE R2); the
    formula is the input cell's: the data file's atoms per type, by the run record's ``lammps.type_map``,
    divided by its ``multiplicity`` (LK5), reduced in Hill order (C, H, then alphabetical), with
    ``metadata.cell_formula`` keeping the cell's counts (``formula_extractor.code_material``). ``record``: the one
    ``ensure_sidecar`` built from the input (a hand-written run recorded by a folder build), else the sidecar's.
    Raises ``ValueError`` (``ForeignInputError`` without a run record)."""
    inp = Path(inp)
    sidecar = dict(record) if record is not None else _sidecar(inp)
    material_id = sidecar.get("material_id")
    if not isinstance(material_id, str) or not material_id:
        raise ValueError(f"{inp.with_suffix('.mace.json').name} names no material id")
    lmp = sidecar.get("lammps") if isinstance(sidecar.get("lammps"), dict) else {}
    elements = {row.get("type"): row.get("element") for row in lmp.get("type_map") or [] if isinstance(row, dict)}
    mult = lmp.get("multiplicity", 1)
    if isinstance(mult, bool) or not isinstance(mult, int) or mult < 1:
        raise ValueError(f"{inp.with_suffix('.mace.json').name}: multiplicity {mult!r} is not a whole number from 1")
    data = inp.with_name(lmp["data_file"]) if isinstance(lmp.get("data_file"), str) else inp.with_suffix(".data")
    counts: Dict[str, int] = {}
    for t, n in _data_type_counts(data).items():
        el = elements.get(t)
        if not isinstance(el, str):
            raise ValueError(f"{data.name}: atom type {t} is not in the run record's type map")
        counts[el] = counts.get(el, 0) + n
    if any(n % mult for n in counts.values()):
        raise ValueError(f"{data.name}: the atoms are not {mult} copies of the input cell")
    counts = {el: n // mult for el, n in counts.items()}
    from mace.codes.crystal.formula_extractor import code_material
    info = code_material(counts, sidecar.get("periodicity"))
    formula = info["formula"]
    metadata = {"code": CODE, "periodicity": sidecar.get("periodicity"), "cell_formula": info["cell_formula"],
                "material_id_note": sidecar.get("material_id_note")}
    return material_id, formula, {k: v for k, v in metadata.items() if v is not None}


_READ_DATA = re.compile(r"^\s*read_data\s+(\S+)", re.M)
_BOUNDARY = re.compile(r"^\s*boundary\s+(\S+)\s+(\S+)\s+(\S+)", re.M)
_MACE_HEADER = re.compile(r"^#\s*MACE \S+ LAMMPS input:\s*(\S+)\s*\(([^)]*)\)", re.M)


def ensure_sidecar(inp: Path, periodicity: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """The run record of a hand-written LAMMPS input with no ``<name>.mace.json``, built in memory from what the
    input and its data file say, for a folder build to record its run (U-300); nothing is written (LK6: ``mace
    run`` and ``mace submit`` keep refusing the input, ``foreign_inputs``). The material is the MACE header line's
    name, else the input's (``create_material_id_from_file``); the periodicity is ``boundary``'s (LAMMPS's default
    ``p p p`` when the input gives none; ``periodicity`` when the caller declares one); each atom type's element is
    its Masses comment (``1 12.011 # C_3``); the multiplicity is the header's supercell, else 1. None when the
    input has its record. Raises ``ValueError`` with a sentence naming what cannot be read."""
    from mace.utils.formula import ELEMENTS
    inp = Path(inp)
    if inp.with_suffix(".mace.json").is_file():
        return None
    log = inp.with_suffix(".log")
    if log.is_file() and NORMAL_END in log.read_text(encoding="utf-8", errors="replace"):
        # its results are read through the record (the frame back to the input cell): a run that ended is not
        # recorded as failed
        raise ValueError(f"{log.name}: not recorded: the run ended, and its results cannot be read without "
                         f"its run record {inp.with_suffix('.mace.json').name}")
    text = inp.read_text(encoding="utf-8", errors="replace")
    m = _READ_DATA.search(text)
    if m is None:
        raise ValueError(f"{inp.name} names no data file (read_data)")
    data = inp.with_name(Path(m.group(1)).name)
    if not data.is_file():
        raise ValueError(f"{inp.with_suffix('.log').name}: not recorded: its data file {data.name} "
                         "is not in this folder")
    if periodicity is None:
        b = _BOUNDARY.search(text)
        pbc = [t == "p" for t in b.groups()] if b else [True, True, True]
        periodicity = sum(pbc)
        if pbc != [True] * periodicity + [False] * (3 - periodicity):
            raise ValueError(f"{inp.name}: boundary {' '.join(b.groups())} is periodic along a later direction "
                             "only; MACE reads a slab as periodic in x and y, a chain in x")
    elements: Dict[int, str] = {}
    section = None
    with open(data, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            body, _, comment = line.partition("#")
            body = body.strip()
            if not body:
                continue
            if re.fullmatch(r"[A-Z][A-Za-z ]*", body):
                section = body
                continue
            if section == "Masses":
                t = int(body.split()[0])
                sym = re.match(r"\s*([A-Z][a-z]?)", comment)
                if sym is None or sym.group(1) not in ELEMENTS:
                    sym = re.match(r"\s*([A-Z])", comment)
                if sym is None or sym.group(1) not in ELEMENTS:
                    raise ValueError(f"{data.name}: atom type {t} has no element in its Masses comment "
                                     f"(write it as \"{t} <mass> # <element>\")")
                elements[t] = sym.group(1)
    if not elements:
        raise ValueError(f"{data.name} has no Masses section naming its elements")
    header = _MACE_HEADER.search(text)
    sc = re.search(r"supercell (\d+) (\d+) (\d+)", header.group(2)) if header else None
    mult = int(sc.group(1)) * int(sc.group(2)) * int(sc.group(3)) if sc else 1
    from mace.database.materials import create_material_id_from_file
    material_id = create_material_id_from_file(header.group(1) if header else inp.stem)
    return {"schema": 1, "material_id": material_id, "periodicity": periodicity,
            "lammps": {"type_map": [{"type": t, "element": el} for t, el in sorted(elements.items())],
                       "multiplicity": mult, "data_file": data.name},
            "run": {"code": CODE, "record_note": "no run record: read from the input and its data file"}}
