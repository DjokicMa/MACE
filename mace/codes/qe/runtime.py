"""How Quantum ESPRESSO's pw.x runs at a site: the run-time facets of ``QEBackend`` (contracts/QE.md Q14, Q15;
CODES contract §14).

- ``job_template(stage)``: the one generator, ``mace/submission/submitqe.sh`` (stage ``"scf"``; QE has no
  properties stage), on the shared ``mace/submission/prelude.sh``;
- ``scratch_subdir(stage)``: ``"qe"`` (``$SCRATCH/qe/<job>``);
- ``default_resources(stage, kind, node_type)``: 32 tasks, 1 node, 1 CPU per task, 4G per CPU; SP one day,
  OPT three days (QE.md Q15, QE_MULTICODE_SPEC §1.6), the same for every node type (X16);
- ``site_tables()``: the site keys QE gives meaning to (Q15), consulted by ``mace.submission.site`` only when a
  site file names one of them;
- ``site_values(site)``: those keys of a loaded site, validated, with the built-in defaults;
- ``runtime(site)``: the ``Runtime`` record (modules, ``pw.x``, ``OMP_NUM_THREADS``; CPU-only, so no GPU
  device; ``purge_before_callback``: the QE toolchain is purged before the callback's Python modules);
- ``choose_pools(...)``, ``stop_after(...)``, ``generation_env(...)``: the generation-time inputs of
  ``submitqe.sh`` (Q14), validated and passed to ``generator_run.run_script_generator(..., env=...)``;
- ``local_generation_env(...)``: those inputs for ``mace run`` (the sidecars of a hand-written input first,
  ``foreign.ensure_sidecar``).

Stdlib only at module level (CODES L6): ``mace.submission.site``, ``mace.codes.base`` and the QE reader and
writer are imported inside the functions.
"""
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Set

CODE = "qe"
STAGES = ("scf",)
# Q15 [modules] qe: the D50 reference module (no older fallback)
MODULES = ("QuantumESPRESSO/7.4.1-foss-2023b",)
BINARY = "pw.x"                                   # Q15 [qe] pw
SCRATCH_SUBDIR = "qe"
# the last line of a pw.x run that reached its normal end (F03_diamond_pbe_scf.pwo, last line); the
# --scratch cleanup of mace run reads it as CRYSTAL's EEEEEEEEEE TERMINATION
NORMAL_END = "JOB DONE."
TEMPLATE = Path(__file__).resolve().parents[2] / "submission" / "submitqe.sh"
# Q15 [resources.qe] built-ins: ntasks 32, nodes 1, cpus_per_task 1, mem_per_cpu 4G (QE_MULTICODE_SPEC §1.6)
BUILTIN = {"ntasks": 32, "nodes": 1, "cpus_per_task": 1, "mem_form": "mem_per_cpu", "mem": "4G"}
# Q15: SP 1-00:00:00, OPT 3-00:00:00 (QE_MULTICODE_SPEC §1.6); another kind takes SP's
WALLTIME = {"SP": "1-00:00:00", "OPT": "3-00:00:00"}
PSEUDO_ROOT = "~/.local/share/mace/pseudo"        # Q15 [qe] pseudo_root default (without XDG_DATA_HOME)
SITE_KEYS = {"qe": ("pw", "bin_dir", "pseudo_root", "pseudo_dir", "default_pseudo_family", "threads", "pools"),
             "modules": ("qe",), "resources": ("qe",)}
FAMILY_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
# a relative folder or file name the job script writes as a literal (submitqe.sh checks the same charset)
RUN_PATH_RE = re.compile(r"^[A-Za-z0-9._+@/-]{1,300}$")


def _site_mod():
    from mace.submission import site
    return site


def _stage(stage: str) -> str:
    if stage not in STAGES:
        raise KeyError("unknown QE job stage %r (stages: %s)" % (stage, ", ".join(STAGES)))
    return stage


def job_template(stage: str) -> Path:
    """The generator of ``stage`` (``"scf"``): ``mace/submission/submitqe.sh``."""
    _stage(stage)
    return TEMPLATE


def scratch_subdir(stage: str) -> str:
    """The scratch subfolder of a QE job: ``$SCRATCH/qe/<job>``."""
    _stage(stage)
    return SCRATCH_SUBDIR


def _kind(kind: Optional[str]) -> str:
    from mace.core.calc_types import base_kind
    k = base_kind(kind) if kind else None
    return k if k in WALLTIME else "SP"


def default_resources(stage: str, kind: Optional[str] = None, node_type: Optional[str] = None):
    """QE's built-in job size and walltime for ``kind`` (SP, OPT); the same on every node type (X16)."""
    from mace.codes.base import Resources
    _stage(stage)
    return Resources(**BUILTIN, walltime=WALLTIME[_kind(kind)], node_type=node_type)


def site_tables() -> Dict[str, Set[str]]:
    """The ``site.toml`` keys QE gives meaning to (Q15), as fresh sets: the ``[qe]`` table, ``[modules] qe``
    and ``[resources.qe]`` (with its ``[resources.qe.<TYPE>]`` tables)."""
    return {section: set(keys) for section, keys in SITE_KEYS.items()}


def _folder(value: Any, source: str) -> str:
    site = _site_mod()
    v = os.path.expanduser(value) if isinstance(value, str) else value
    if not isinstance(v, str) or not site.BIN_DIR_RE.fullmatch(v) or ".." in v.split("/"):
        raise site._bad(source, "absolute folder (letters, digits, . _ + @ / - only)", value)
    return v


def default_pseudo_root() -> str:
    """[qe] pseudo_root's default: ``$XDG_DATA_HOME/mace/pseudo`` when XDG_DATA_HOME is an absolute folder (a relative
    one is ignored, as the XDG base directory rule says), else ``~/.local/share/mace/pseudo`` (``~`` expanded): the
    order of MACE's other data folders (F456-165)."""
    xdg = (os.environ.get("XDG_DATA_HOME") or "").strip()
    if xdg and os.path.isabs(xdg):
        return os.path.join(xdg, "mace", "pseudo")
    return os.path.expanduser(PSEUDO_ROOT)


def site_values(site: Any) -> Dict[str, Any]:
    """QE's site keys of the loaded ``site`` (``site.code_values``), validated, over the built-in defaults:
    ``modules``, ``pw``, ``bin_dir``, ``pseudo_root``, ``pseudo_dir``, ``default_pseudo_family``, ``threads``,
    ``pools``. Raises ``site.SiteConfigError`` (a ``ValueError``) naming the key."""
    S = _site_mod()
    values = getattr(site, "code_values", None) or {}
    raw, mods = dict(values.get(CODE, {})), dict(values.get("modules", {}))
    src = str(getattr(site, "path", None) or "site.toml")
    out: Dict[str, Any] = {"modules": MODULES, "pw": BINARY, "bin_dir": None,
                           "pseudo_root": default_pseudo_root(), "pseudo_dir": None,
                           "default_pseudo_family": None, "threads": 1, "pools": "auto"}
    if "pw" in raw:
        out["pw"] = S._valid_exe(raw["pw"], f"{src}: [qe] pw")
    if "bin_dir" in raw and raw["bin_dir"] != "":
        out["bin_dir"] = S._valid_bin_dir(raw["bin_dir"], f"{src}: [qe] bin_dir")
    for key in ("pseudo_root", "pseudo_dir"):
        if key in raw and raw[key] != "":
            out[key] = _folder(raw[key], f"{src}: [qe] {key}")
    if "default_pseudo_family" in raw:
        v = raw["default_pseudo_family"]
        if not isinstance(v, str) or not FAMILY_RE.fullmatch(v):
            raise S._bad(f"{src}: [qe] default_pseudo_family", 'family id or "user"', v)
        out["default_pseudo_family"] = v
    if "threads" in raw:
        v = raw["threads"]
        if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 256:
            raise S._bad(f"{src}: [qe] threads", "number (1 to 256)", v)
        out["threads"] = v
    if "pools" in raw:
        v = raw["pools"]
        if v != "auto" and (isinstance(v, bool) or not isinstance(v, int) or v < 1):
            raise S._bad(f"{src}: [qe] pools", '"auto" or a number from 1', v)
        out["pools"] = v
    if CODE in mods:
        out["modules"] = tuple(S._check_modules(mods[CODE], f"{src}: [modules] qe", crystal=False))
    elif out["bin_dir"]:
        out["modules"] = ()            # [qe] bin_dir without [modules] qe: pw.x from that folder, no module
    return out


def runtime(site: Any = None):
    """How pw.x runs at ``site`` (a loaded ``mace.submission.site.Site``, or None for this machine's site
    settings): the module list, ``pw`` (under ``[qe] bin_dir`` when set) and ``OMP_NUM_THREADS``."""
    from mace.codes.base import Runtime
    if site is None:
        site = _site_mod().safe_load()
    v = site_values(site)
    pw = os.path.join(v["bin_dir"], v["pw"]) if v["bin_dir"] else v["pw"]
    return Runtime(code=CODE, modules=tuple(v["modules"]), binaries={"pw": pw},
                   env={"OMP_NUM_THREADS": str(v["threads"])}, gpu_device=None, purge_before_callback=True)


def choose_pools(n_irr: int, nspin: int, ntasks: int, *, hybrid_with_stress: bool) -> int:
    """``-nk`` for ``[qe] pools = "auto"`` (QE.md Q14 "Pools", X5): the largest divisor ``nk`` of ``ntasks``
    with ``ntasks / nk >= 4`` and ``nk <= n_irr x (2 if nspin == 2 else 1)``; 1 for a hybrid functional with
    stress (pw.x 7.4.1 stops in setup otherwise, ``setup.f90:728-729``). The one rule is the writer's
    ``write.choose_pools``."""
    from mace.codes.qe import write
    return write.choose_pools(n_irr, nspin, ntasks, hybrid=hybrid_with_stress, stress=hybrid_with_stress)


def stop_after(timeout_s: int) -> int:
    """Seconds after which a ``mace run`` of ``timeout_s`` asks pw.x to stop: ``max(T - max(T/10, 600), 60)``
    (QE.md Q14 block 7; ``T/10`` in whole seconds, as the job script's walltime rule)."""
    t = int(timeout_s)
    return max(t - max(t // 10, 600), 60)


def _sidecar_run(sidecar: Mapping[str, Any]) -> Dict[str, Any]:
    run = sidecar.get("run") if isinstance(sidecar, Mapping) else None
    return dict(run) if isinstance(run, Mapping) else {}


def _nspin(run: Mapping[str, Any]) -> int:
    opt = (run.get("options") or {}).get("spin.polarized")
    if isinstance(opt, Mapping) and isinstance(opt.get("value"), bool):
        return 2 if opt["value"] else 1
    qe = run.get("qe") or {}
    return 2 if qe.get("nspin") in (2, "2") else 1


def _hybrid(run: Mapping[str, Any]) -> bool:
    from mace.codes.qe import schema
    mj = run.get("method_json")
    try:
        method = json.loads(mj) if isinstance(mj, str) else (mj or {})
    except ValueError:
        method = {}
    if not isinstance(method, Mapping):
        return False
    return method.get("rung") == "hybrid" or method.get("name") in schema.HYBRIDS


def _run_path(value: Optional[str], default: str, what: str, *, absolute: bool = True) -> str:
    v = default if value in (None, "") else str(value)
    bad = not RUN_PATH_RE.fullmatch(v) or ".." in v.split("/") or (not absolute and v.startswith("/"))
    if bad:
        raise ValueError(f"{what} {v!r} cannot be written into the job script (letters, digits, . _ + @ / - only"
                         + ("" if absolute else ", relative") + ")")
    return v


def generation_env(sidecar: Mapping[str, Any], resources: Any, *, stop_after: Optional[int] = None,
                   pseudo_src: Optional[str] = None, pseudo_run: Optional[str] = None,
                   outdir: Optional[str] = None, prefix: Optional[str] = None,
                   pools: Any = "auto") -> Dict[str, str]:
    """The generation-time inputs of ``submitqe.sh`` (QE.md Q14), validated: ``MACE_QE_NK`` from the sidecar's
    ``run.kmesh.n_irr``, its spin and its method and the job's ``ntasks`` (``resources``: a ``Resources`` or a
    mapping), or the site's ``[qe] pools`` number; ``MACE_QE_PSEUDO_SRC`` (absolute); the run layout of the
    input (``MACE_QE_PSEUDO_RUN``, ``MACE_QE_OUTDIR``, ``MACE_QE_PREFIX``); and, under ``mace run`` only,
    ``MACE_QE_STOP_AFTER`` (whole seconds from 1). Raises ``ValueError`` on a value that cannot be used."""
    ntasks = resources.get("ntasks") if isinstance(resources, Mapping) else getattr(resources, "ntasks", None)
    if isinstance(ntasks, bool) or not isinstance(ntasks, int) or ntasks < 1:
        raise ValueError(f"ntasks {ntasks!r} is not a whole number from 1")
    run = _sidecar_run(sidecar)
    hybrid = _hybrid(run)
    if pools == "auto":
        n_irr = (run.get("kmesh") or {}).get("n_irr")
        if isinstance(n_irr, bool) or not isinstance(n_irr, int) or n_irr < 1:
            nk = 1                     # no irreducible k-point count recorded: one pool
        else:
            nk = choose_pools(n_irr, _nspin(run), ntasks, hybrid_with_stress=hybrid)
    else:
        nk = pools
        if isinstance(nk, bool) or not isinstance(nk, int) or not 1 <= nk <= ntasks:
            raise ValueError(f"[qe] pools = {pools!r} is not a whole number from 1 to the {ntasks} tasks")
        if nk > 1 and hybrid:
            raise ValueError(f"[qe] pools = {nk}: pw.x computes no stress for a hybrid functional with pools "
                             "(setup.f90:728-729); set pools = \"auto\"")
    env = {"MACE_QE_NK": str(nk),
           "MACE_QE_PSEUDO_RUN": _run_path(pseudo_run, "pseudo", "the pseudopotential folder", absolute=False),
           "MACE_QE_OUTDIR": _run_path(outdir, "out", "outdir"),
           "MACE_QE_PREFIX": _run_path(prefix, "pwscf", "prefix", absolute=False)}
    if "/" in env["MACE_QE_PREFIX"]:
        raise ValueError(f"prefix {prefix!r} is not a file name")
    if pseudo_src not in (None, ""):
        src = str(pseudo_src)
        if not src.startswith("/") or not _site_mod().BIN_DIR_RE.fullmatch(src) or ".." in src.split("/"):
            raise ValueError(f"the pseudopotential folder {src} cannot be written into the job script "
                             "(an absolute folder of letters, digits and . _ + @ / - only)")
        env["MACE_QE_PSEUDO_SRC"] = src
    if stop_after is not None:
        if isinstance(stop_after, bool) or not isinstance(stop_after, int) or stop_after < 1:
            raise ValueError(f"stop after {stop_after!r} s is not a whole number of seconds from 1")
        env["MACE_QE_STOP_AFTER"] = str(stop_after)
    return env


def local_generation_env(inp: Path, *, site: Any, ntasks: int, timeout_s: int) -> Dict[str, str]:
    """The generation env of a ``mace run`` of ``inp`` on ``ntasks`` ranks with ``--timeout timeout_s``: the
    sidecars first (a hand-written input gets both, ``foreign.ensure_sidecar``), then ``generation_env`` with
    the input's own run layout, the pseudopotential folder (the unpacked folder of the run's bundled or installed
    family, ``pseudo.source_folder``; else ``[qe] pseudo_dir``, else the input's) and
    ``MACE_QE_STOP_AFTER = stop_after(timeout_s)``."""
    from mace.codes.qe import foreign
    inp = Path(inp)
    sidecar, _ = foreign.ensure_sidecar(inp)
    values = site_values(site)
    layout = foreign.run_layout(inp)
    src = layout.pop("pseudo_src")
    record = ((sidecar.get("run") or {}).get("pseudo") or {}) if foreign.mace_written(sidecar) else {}
    if record.get("source") == "manifest":           # a bundled or installed family (PQ-D): its folder here
        from mace.codes.qe import pseudo
        src = pseudo.source_folder(record) or src
    elif foreign.mace_written(sidecar) and values["pseudo_dir"]:
        src = values["pseudo_dir"]
    return generation_env(sidecar, {"ntasks": int(ntasks)}, stop_after=stop_after(timeout_s),
                          pseudo_src=str(src), pools=values["pools"], **layout)


def submit_generation_env(inp: Path, *, site: Any, resources: Any) -> Dict[str, str]:
    """The generation env of a ``mace submit`` of ``inp`` (the SLURM-side twin of ``local_generation_env``):
    the sidecars first (``foreign.ensure_sidecar``), then ``generation_env`` for the job size ``resources``
    (``site.code_job_size``) with the input's own run layout and the same pseudopotential folder rule, and no
    ``MACE_QE_STOP_AFTER`` (under SLURM the job script derives the watchdog from its walltime, Q14 block 7)."""
    from mace.codes.qe import foreign
    inp = Path(inp)
    sidecar, _ = foreign.ensure_sidecar(inp)
    values = site_values(site)
    layout = foreign.run_layout(inp)
    src = layout.pop("pseudo_src")
    record = ((sidecar.get("run") or {}).get("pseudo") or {}) if foreign.mace_written(sidecar) else {}
    if record.get("source") == "manifest":           # a bundled or installed family (PQ-D): its folder here
        from mace.codes.qe import pseudo
        src = pseudo.source_folder(record) or src
    elif foreign.mace_written(sidecar) and values["pseudo_dir"]:
        src = values["pseudo_dir"]
    return generation_env(sidecar, resources, stop_after=None, pseudo_src=str(src), pools=values["pools"],
                          **layout)


def foreign_inputs(inp: Path, *, write: bool = True) -> Optional[str]:
    """Before ``mace run`` runs anything: the sidecars of ``inp`` (``foreign.ensure_sidecar``; written for a
    hand-written input unless ``write`` is False). Returns the line to print for a hand-edited input
    (``foreign.edit_line``), else None. Raises ``foreign.ForeignInputError`` (a ``ValueError``)."""
    from mace.codes.qe import foreign
    return foreign.edit_line(Path(inp), foreign.ensure_sidecar(Path(inp), write=write)[0])


def material_record(inp: Path):
    """``(material_id, formula, metadata)`` of the QE input ``inp`` for a ``materials`` row (``mace run --track``):
    the material id is the sidecar's (CORE R2: from the run record, never re-derived from the file name by the
    CRYSTAL deck reader); a hand-written input's sidecar is made the same way ``ensure_sidecar`` makes it. The
    formula counts the elements of ``ATOMIC_POSITIONS``, reduced in Hill order (C, H, then alphabetical), and
    ``metadata.cell_formula`` keeps the cell's counts (``formula_extractor.code_material``, every route's)."""
    from mace.codes.qe import foreign
    from mace.codes.qe.read import element_of, parse_input
    sidecar, _ = foreign.ensure_sidecar(Path(inp), write=False)
    material_id = sidecar.get("material_id")
    if not isinstance(material_id, str) or not material_id:
        raise ValueError(f"{Path(inp).with_suffix('.mace.json').name} names no material id")
    counts: Dict[str, int] = {}
    for label in parse_input(Path(inp)).labels:
        el = element_of(label) or label
        counts[el] = counts.get(el, 0) + 1
    from mace.codes.crystal.formula_extractor import code_material
    info = code_material(counts, sidecar.get("periodicity"))
    formula = info["formula"]
    metadata = {"code": CODE, "periodicity": sidecar.get("periodicity"), "cell_formula": info["cell_formula"],
                "material_id_note": sidecar.get("material_id_note")}
    return material_id, formula, {k: v for k, v in metadata.items() if v is not None}
