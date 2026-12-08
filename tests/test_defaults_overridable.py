"""Decision 58: every default a code resolves stays user-adjustable on every surface (CLI, TUI, GUI,
plan) and is recorded with its origin in the written run.

`uncovered(code)` lists each (kind, method class, setting) a code resolves (its `manual_default`
does not raise `KeyError`) without a visible control: a generic or code spec whose `DefaultRule`
names the setting, a selection axis (`AXIS_ROUTES`) or a derived spec (`DERIVED_ROUTES`). The fakes of
`tests/test_option_schema_generators.py` show the ratchet works; every registered code except them
must give `uncovered(code) == []`. A legacy-schema code (CRYSTAL) is exempt from the manual-default
mapping only; its adjustability is pinned by golden items 9 and 10 and `test_crystal_schema_adapter.py`'s
`override_keys` test; a per-setting CRYSTAL map is backlog.
"""
import dataclasses
import importlib.util
import itertools
import json
from typing import Any, Dict, List, Optional

import pytest

from mace import codes
from mace.calculations import deviations
from mace.codes import labels, schema
from mace.core.calculation import CalculationSpec
from mace.core.dynamics import MDIntent
from mace.core.methods import MethodDescriptor
from mace.core.options import ORIGINS, DefaultRule, OptionSpec, When, field
from mace.core.selection import PartialSelection
from test_option_schema_generators import FAKE_NAMES, _cli_argv, fake_codes, load  # noqa: F401 (fake_codes: a fixture)

import qe_cells

# Settings a code adjusts through the selection axes, not an OptionSpec (OQ-B5).
AXIS_ROUTES = {"method.functional": "the method axis (Intent.method)",
               "method.dispersion": "Intent.method.dispersion"}
# (code, setting) -> the derived code spec (default None, the writer computes the value; QE.md O3).
DERIVED_ROUTES = {("_fakedft", "basis.pw_cutoff"): "fake.cutoff"}
# code -> (kind, structure factory, record reader(work_dir, written paths) -> the written "options" map).
WRITE_FIXTURES: Dict[str, Any] = {
    "qe": ("SP", qe_cells.diamond_primitive,
           lambda work, paths: json.loads((work / "job.mace.json").read_text())["run"]["options"]),
}
# code -> why its inputs cannot be written in this process: ``_four_surfaces`` prints it and leaves the code out
# (its ``uncovered`` and ``WRITE_FIXTURES`` checks still run). ``qe`` writes through the bundled PseudoDojo
# families only (WRITE_VALUES' qe.pseudo_family is a bundled family; FIX-W17, INT-W17 item 2), so every file
# calling ``_four_surfaces`` (test_dev_fake_codes.py too) writes it; only a missing ASE (masses) or spglib keeps it
# out, as in CI's main job.
UNWRITABLE: Dict[str, str] = {}
if any(importlib.util.find_spec(m) is None for m in ("ase", "spglib")):
    UNWRITABLE["qe"] = "the QE writer needs ASE (masses) and spglib (contracts/QE.md Q3 items 2, 6)"


class PerKind(dict):
    """A ``WRITE_VALUES`` entry that differs by calc kind: ``PerKind(SP=..., OPT=...)``."""


class With:
    """A ``WRITE_VALUES`` entry whose every non-default value needs companion values (CRT-E E6): ``with_`` joins
    the gate (both writes, all four surfaces), never to hide a refusal of the spec's own value."""

    def __init__(self, value, with_):
        self.value, self.with_ = value, dict(with_)


# code -> spec key -> the value the four surfaces and the writer use instead of other_value(), each with its reason
# (a value INPUT_PW allows, every check_fn accepts and the written input shows; PQ-B §1.4 (c)).
WRITE_VALUES: Dict[str, Dict[str, Any]] = {"qe": {
    # other_value's first other choice: a bundled family (PQ-D), so no user folder is needed (the default derives
    # pseudodojo-nc-sr-pbe-0.4 for HSE06; "user" needs a [qe] pseudo_dir, which no file of the suite sets)
    "qe.pseudo_family": "pseudodojo-nc-sr-pbe-0.5",
    # qe.xdm is a second vdW correction: with the default D3BJ it is XDM_NEEDS_NONE (pw.x takes one; REV-W17
    # finding 20), so it runs with dispersion none (both writes)
    "qe.xdm": With(True, {"method.dispersion": "none"}),
    # {"Xe": -0.25} names no diamond species, which the writer's pass refuses (codes/schema.py _structure_problem)
    "qe.starting_magnetization": {"C": 0.5},
    # without a structure the default is None, so other_value gives "all", which the writer also resolves on
    # diamond (identical .pwi); "shape" is written (QE.md D30); with PBE, as opt.cell_relax below (PQ-B2)
    "qe.cell_dofree": With("shape", {"method.functional": "PBE"}),
    # "none" (the first choice) with vc-relax and the default bfgs ion dynamics is PQ-A's ION_BFGS_CELL refusal
    "qe.cell_dynamics": With("bfgs", {"method.functional": "PBE"}),
    # other_value gives 0.5 Ry, which is R17 (ecutrho <= ecutwfc); 240 Ry differs from the 4 x ecutwfc default
    # (328 Ry SP, 360 Ry OPT: the bundled C file's hints, normal 41 Ha and high 45 Ha, x 2 Ry/Ha)
    "qe.ecutrho": 240.0,
    # 0.01 Å on qe_cells.diamond_symprec_probe (WRITE_STRUCTURES): spglib finds Fd-3m and idealizes the positions
    "qe.symprec": 0.01,
    # other_value gives 0.5 Ry, outside ecutwfc < ecutfock <= ecutrho (QC9; 82 < f <= 328 Ry SP, 90 < f <= 360 Ry
    # OPT with the bundled C hints): 120 Ry SP, 200 Ry OPT (the default HSE06 OPT relaxes the atoms only: no R23)
    "qe.ecutfock": PerKind(SP=120.0, OPT=200.0),
    # other_value gives Loose, whose OPT conv_thr row is "none" like Standard's (1e-6 Ry: identical .pwi);
    # Tight is 1e-9 Ry SP, 1e-8 Ry OPT (QE.md D1)
    "scf.tier": "Tight",
    # the width applies only with scf.smearing on (QE.md Q7 row 1); off, the D57 float smearing is written (row 3).
    # 0.544228 eV = 2 × the D11 row = 0.04 Ry
    "scf.smearing_width": With(0.544228, {"scf.smearing": True}),
    # other_value gives "use", the default behavior (nothing written); "off" writes nosym (QE.md D41)
    "qe.symmetry": "off",
    # other_value gives "primitive", the default form (identical .pwi); "conventional" writes the 8-atom cell
    "qe.cell": "conventional",
    # other_value gives 2 3 4, which breaks the primitive fcc cell's symmetry (its three vectors are equivalent:
    # R44, O4, FIX-W15); 6 6 6 differs from the 12 12 12 default
    "kmesh.grid": (6, 6, 6),
    # other_value gives 3, but diamond's primitive cell holds 8 electrons (2 C atoms x z_valence 4, PseudoDojo's
    # C file; tests/test_codes_qe_charged.py's hand count), and an odd lock on an even count is LOCK_PARITY
    # (REV-W18 finding 9: pw.x stops on it); 2 has the count's parity and writes tot_magnetization = 2
    "spin.lock": 2,
    # (PQ-B2) QE's default functional is HSE06 now: its default OPT relaxes the atoms only (R21's default, QE.md
    # E27), so a user False gives the same input and the cell specs write no &CELL; with PBE (the companion, both
    # writes) the default is vc-relax and each of them is written
    "opt.cell_relax": With(None, {"method.functional": "PBE"}),
    **{k: With(None, {"method.functional": "PBE"})
       for k in ("qe.cell_only", "qe.press_conv_thr", "qe.press", "qe.cell_factor", "qe.wmass")},
    # use_all_frac on is refused with a hybrid (USE_ALL_FRAC_HYBRID; INPUT_PW use_all_frac "may lead to wrong
    # results for hybrid functionals"), so with the default HSE06 it needs the PBE companion
    "qe.use_all_frac": With(None, {"method.functional": "PBE"}),
    # {"Xe": -0.25} names no diamond species (codes/schema.py _structure_problem); a C value is written as
    # london_c6(1) / london_rvdw(1), an expert override MACE writes as given (QE_PARITY §3.4)
    "qe.london_c6": {"C": 1.5},
    "qe.london_rvdw": {"C": 3.0},
}}
# code -> spec key -> structure factory for that spec's two writes (PQ-B §1.4 (d)).
WRITE_STRUCTURES: Dict[str, Dict[str, Any]] = {"qe": {
    # on diamond every value but 3 is R35/R2 and 3 is the detection; on the hBN layer the user 3 writes the
    # cell periodic (no assume_isolated) and qe.vacuum, reached through qe.periodicity 2, changes the box
    "qe.periodicity": qe_cells.hbn_monolayer,
    "qe.vacuum": qe_cells.hbn_monolayer,
    # spglib on qe_cells.diamond_symprec_probe (atom 2 moved 0.003 Å along x): 1e-5 Å -> 74 (Imma), 0.01 Å ->
    # 227 (Fd-3m), measured with spglib 2.6.0 and 2.8.0 when this table was written (PQ-B hand-off)
    "qe.symprec": qe_cells.diamond_symprec_probe,
}}
# code -> spec key -> why its user value is checked over every written path, not the input alone.
# (qe: none since FIX-W17; the bundled v0.5 family names its C file C.upf, v0.4.1 C_std.upf, so the .pwi differs)
RECORD_ONLY: Dict[str, Dict[str, str]] = {"qe": {}}
# code -> specs whose unset value the writer leaves out of the record, as a key-table spec's (each with its reason)
UNSET_UNRECORDED: Dict[str, Dict[str, str]] = {"qe": {
    # PQ-CHG: unset = pw.x's 0.0, written nowhere, so a neutral run's record stays byte-identical
    "qe.tot_charge": "the net charge is recorded only when given"}}
# CRYSTAL-only settings (OQ-B7): no generic field; a non-CRYSTAL code that resolves one fails.
CRYSTAL_ONLY = ("scf.integral_tol", "scf.diis_history", "scf.direct", "scf.bipolar_buffer", "basis.set",
                "dft.grid", "output.mulliken", "kmesh.gilat_ratio", "potential.penetration_tol")
# Table-only in 1.1.7: kinds no 1.1.7 non-CRYSTAL code runs; a code that resolves one needs a route first.
TABLE_ONLY_PREFIXES = ("doss.", "band.", "transport.", "charge.", "phonopy.")
TABLE_ONLY = ("eos.volume_range", "potential.grid_points", "orbitals.kmesh", "kmesh.property_mesh")
# In-test codes: the ratchet demo is excluded from the "every code passes" loops.
RATCHET_DEMO = ("_fakeleaky",)


# --- LAMMPS (PL-B, W17; LAMMPS.md PLX-1): the writer's fixture, values and record-only keys -----------------------
def _lammps_ec_box():
    """EC (the example suite's 0D molecule) centered in a 16 Å cubic cell with pbc on every axis: a 3D structure
    whose L6 supercell is 1 1 1 (r_max 1.5308 Å, k = 3: 2 x 3 x 1.5308 x 1.1 = 10.10 Å < 16 Å; LAMMPS.md LK12)."""
    from helpers import REPO_ROOT
    from mace.core.structure import Structure
    from mace.utils.cif_symbols import read_cif
    atoms = read_cif(REPO_ROOT / "examples" / "suite" / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif")
    pos = atoms.positions
    pos = pos - (pos.min(axis=0) + pos.max(axis=0)) / 2 + 8.0
    return Structure.from_cell([int(z) for z in atoms.numbers], [[float(x) for x in p] for p in pos],
                               [[16.0, 0.0, 0.0], [0.0, 16.0, 0.0], [0.0, 0.0, 16.0]], pbc=(True, True, True))


WRITE_FIXTURES["lammps"] = ("SP", _lammps_ec_box,
                            lambda work, paths: json.loads((work / "job.mace.json").read_text())["run"]["options"])
WRITE_VALUES["lammps"] = {
    # other_value gives "fire" for every str spec: LAMMPS has no fire minimizer (RN2), thermostat (RN3) or velocity
    # distribution (RN1); sd, nose-hoover and uniform are the other values LAMMPS writes (LAMMPS.md G4, G7, G15)
    "min.algorithm": "sd",
    "md.thermostat": "nose-hoover",
    "md.velocity_init": "uniform",
    # other_value gives 1.5 (the minimum 1.0 + 0.5): 2 x 3 x 1.5308 x 1.5 = 13.8 Å < 16 Å keeps 1 1 1 (the same
    # .lmp); 2.0 gives 18.4 Å > 16 Å, so 2 2 2
    "lammps.supercell_stretch": 2.0,
}
RECORD_ONLY["lammps"] = {
    "md.analysis.mser_batch": "MACE's analysis of the trajectory, not a LAMMPS input (LAMMPS.md G9): the record only",
    "md.analysis.mser_min_batches": "MACE's analysis of the trajectory, not a LAMMPS input (LAMMPS.md G10)",
    "lammps.box_margin": "the 3D fixture has no non-periodic face: the margin is recorded with the note 'not used "
                         "for 3D structures' and changes no written box (LAMMPS.md LK11)",
}
if importlib.util.find_spec("ase") is None:
    UNWRITABLE["lammps"] = "the LAMMPS writer needs ASE (UFF typing and masses; contracts/LAMMPS.md LK8, LK19)"


def _offered(table) -> List[str]:
    return [k for k, (status, _) in table.items() if status in ("supported", "experimental")]


def _ctx_mapping(sel: PartialSelection) -> Dict[str, Any]:
    m = sel.as_mapping()
    m.update({"ctx:has_parent": False, "ctx:parent_code": None, "ctx:source": None})
    return m


def reachable(spec: OptionSpec, specs, sel: PartialSelection) -> Optional[Dict[str, Any]]:
    """The assignment of the ``field:`` refs that makes ``spec`` visible (bool and choice fields over
    their values, other fields at their resolved default), or ``None`` when no assignment does."""
    if spec.visible_when is None:
        return {}
    by_key = {s.key: s for s in specs}
    refs = sorted({r[6:] for r in schema._refs(spec.visible_when) if r.startswith("field:")})
    resolved, _ = schema.validate_with_origins(specs, {}, sel)
    options = []
    for key in refs:
        s = by_key[key]
        if s.type == "bool":
            options.append((True, False))
        elif s.type == "choice":
            options.append(tuple(s.choices))
        else:
            options.append((resolved[key].value if key in resolved else None,))
    for combo in itertools.product(*options):
        mapping = _ctx_mapping(sel)
        mapping.update({"field:" + k: v for k, v in zip(refs, combo)})
        if spec.visible_when(mapping):
            return dict(zip(refs, combo))
    return None


def cases(code: str):
    backend = codes.get(code)
    caps = backend.capabilities
    for kind in _offered(caps.calc_kinds):
        for cls in _offered(caps.method_classes):
            yield kind, cls, PartialSelection(code=code, calc_type=kind, extra={"method_class": cls})


def _resolves(backend, setting: str, kind: str) -> bool:
    try:
        backend.manual_default(setting, kind)
    except KeyError:
        return False
    return True


def uncovered(code: str) -> List[str]:
    backend = codes.get(code)
    out = []
    for kind, cls, sel in cases(code):
        specs = schema.specs_for(sel)
        visible = {s.key for s in specs if reachable(s, specs, sel) is not None}
        for setting in deviations.SETTINGS:
            if not _resolves(backend, setting, kind) or setting in AXIS_ROUTES:
                continue
            if any(isinstance(s.default, DefaultRule) and s.default.setting == setting and s.key in visible
                   for s in specs):
                continue
            if DERIVED_ROUTES.get((code, setting)) in visible:
                continue
            out.append(f"{code} {kind} {cls} {setting}")
    return out


# Decision 58 for an in-process hidden entry (xtb, mlip, ase): it declares no OptionSpec and resolves no generic
# setting in 1.1.7. Its user-facing defaults are `mace calc`'s existing flags (adjustable there and in the GUI
# Calculators panel) and are recorded in provenance; decision 58 holds through them (CODES section 4 note).
# An in-process code that declares any spec is not exempt and goes through every check below.
def _in_process_exempt(backend) -> bool:
    caps = backend.capabilities
    if caps.drive != "in_process":
        return False
    kinds = list(caps.calc_kinds) or ["SP"]
    return all(backend.option_specs(PartialSelection(code=backend.name, calc_type=k)) == () for k in kinds)


def optionspec_codes() -> List[str]:
    out = []
    for name in codes.names(include_hidden=True):
        if name in RATCHET_DEMO:
            continue
        try:
            backend = codes.get(name)
        except codes.CodeUnavailable:
            continue
        if backend.capabilities.schema == "optionspec" and not _in_process_exempt(backend):
            out.append(name)
    return out


# --- the ratchet --------------------------------------------------------------------------------

def test_fakes_pass_and_the_ratchet_reports(fake_codes):
    assert uncovered("_fakedft") == [] and uncovered("_fakeff") == []
    assert uncovered("_fakeleaky") == ["_fakeleaky SP dft scf.diis_history", "_fakeleaky OPT dft scf.diis_history"]


def test_a_hidden_only_control_is_reported(fake_codes, monkeypatch):
    from test_option_schema_generators import _FakeDFT
    hidden = OptionSpec(key="fake.float_smearing", type="float", units="eV", scope="code",
                        default=DefaultRule("spin.float_smearing"), visible_when=When("eq", "axis:method", "none"))
    monkeypatch.setattr(_FakeDFT, "SPECS", _FakeDFT.SPECS + (hidden,))
    monkeypatch.setitem(_FakeDFT.MANUAL, "spin.float_smearing", _FakeDFT.MANUAL["scf.energy_tol"])
    got = uncovered("_fakedft")
    assert got == ["_fakedft SP dft spin.float_smearing", "_fakedft OPT dft spin.float_smearing"]


def test_gated_spec_counts_through_a_reachable_assignment(fake_codes, monkeypatch):
    from test_option_schema_generators import _FakeDFT
    monkeypatch.setitem(_FakeDFT.MANUAL, "scf.smearing", _FakeDFT.MANUAL["spin.polarized"])
    monkeypatch.setitem(_FakeDFT.MANUAL, "spin.float_smearing", _FakeDFT.MANUAL["scf.energy_tol"])
    gated = OptionSpec(key="fake.float_smearing", type="float", units="eV", scope="code",
                       default=DefaultRule("spin.float_smearing"), visible_when=field("scf.smearing").true())
    monkeypatch.setattr(_FakeDFT, "SPECS", _FakeDFT.SPECS + (gated,))
    sel = PartialSelection(code="_fakedft", calc_type="SP", extra={"method_class": "dft"})
    specs = schema.specs_for(sel)
    assert reachable(gated, specs, sel) == {"scf.smearing": True}
    assert uncovered("_fakedft") == []


def test_every_registered_code(fake_codes):
    checked, exempt, in_process, skipped = [], [], [], []
    for name in codes.names(include_hidden=True):
        if name in FAKE_NAMES:
            continue
        try:
            backend = codes.get(name)
        except codes.CodeUnavailable as exc:
            module = codes.entry(name).target.partition(":")[0]
            if _module_exists(module):
                pytest.fail(f"{name}: {exc.reason}")
            skipped.append(f"{name} (its module {module} does not exist on this branch: {exc.reason})")
            continue
        if backend.capabilities.schema == "legacy":
            for kind in _offered(backend.capabilities.calc_kinds) or ["SP"]:
                assert backend.option_specs(PartialSelection(code=name, calc_type=kind)) == ()
                for setting in deviations.SETTINGS:
                    with pytest.raises(KeyError):
                        backend.manual_default(setting, kind)
            exempt.append(name)
            continue
        if _in_process_exempt(backend):
            for kind in _offered(backend.capabilities.calc_kinds) or ["SP"]:
                assert backend.option_specs(PartialSelection(code=name, calc_type=kind)) == ()
                assert backend.override_keys(kind) == ()
                for setting in deviations.SETTINGS:
                    with pytest.raises(KeyError):
                        backend.manual_default(setting, kind)
            in_process.append(name)
            continue
        assert uncovered(name) == [], name
        assert name in WRITE_FIXTURES, f"add a WRITE_FIXTURES entry for {name}"
        checked.append(name)
    print(f"decision 58: checked {checked}; exempt (legacy): {exempt}; in-process, no specs: {in_process}")
    if skipped and not checked and not exempt and not in_process:
        pytest.skip("; ".join(skipped))


def test_in_process_exemption_needs_no_specs():
    from types import SimpleNamespace as NS

    class Stand:
        def __init__(self, drive, specs):
            self.name = "_stand"
            self.capabilities = NS(drive=drive, calc_kinds={"SP": ("supported", "")})
            self._specs = specs

        def option_specs(self, selection):
            return self._specs

    spec = OptionSpec(key="stand.value", type="int", scope="code")
    assert _in_process_exempt(Stand("in_process", ()))
    assert not _in_process_exempt(Stand("in_process", (spec,)))
    assert not _in_process_exempt(Stand("batch", ()))
    real = [n for n in codes.names(include_hidden=True) if n not in FAKE_NAMES
            and _in_process_exempt(codes.get(n))]
    assert real == ["xtb", "mlip", "ase"]


def _module_exists(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def test_non_vacuity(fake_codes):
    for name in optionspec_codes():
        backend = codes.get(name)
        caps = backend.capabilities
        assert _offered(caps.calc_kinds), f"{name} lists no calc kind"
        assert _offered(caps.method_classes), f"{name} lists no method class"
        n = sum(1 for kind, cls, _ in cases(name) for s in deviations.SETTINGS if _resolves(backend, s, kind))
        print(f"{name}: {n} (kind, class, setting) cases")
        assert n > 0, f"{name} resolves no setting"


def test_no_dead_controls(fake_codes):
    """The converse: no visible generic spec names a setting the code does not resolve."""
    for name in optionspec_codes():
        backend = codes.get(name)
        for kind, cls, sel in cases(name):
            specs = schema.specs_for(sel)
            for s in specs:
                if s.scope == "generic" and isinstance(s.default, DefaultRule) and \
                        reachable(s, specs, sel) is not None:
                    assert _resolves(backend, s.default.setting, kind), (name, kind, cls, s.key)


def test_crystal_only_and_table_only_settings(fake_codes):
    generic = {s.default.setting for m in ("sp", "opt", "freq", "elastic", "eos", "qha", "md", "mc")
               for s in load(m).option_specs() if isinstance(s.default, DefaultRule)}
    table_only = [s for s in deviations.SETTINGS if s.startswith(TABLE_ONLY_PREFIXES) or s in TABLE_ONLY]
    assert not (set(CRYSTAL_ONLY) | set(table_only)) & generic
    for name in optionspec_codes():
        backend = codes.get(name)
        for kind in _offered(backend.capabilities.calc_kinds):
            for setting in CRYSTAL_ONLY:
                assert not _resolves(backend, setting, kind), f"{name} resolves the CRYSTAL-only {setting}"


def test_ck2_gate():
    sp, opt = load("sp"), load("opt")
    hidden = list(sp.SCF_FIELDS) + [s for s in opt.option_specs() if s.key.startswith("opt.")]
    assert {"scf.tier", "kmesh.grid", "kmesh.spacing", "opt.tier"} <= {s.key for s in hidden}
    for cls in ("forcefield", "mlip"):
        env = {"axis:method_class": cls}
        assert not any(s.visible_when(env) for s in hidden)
        assert all(s.visible_when(env) for s in opt.option_specs() if s.key.startswith("min."))


# --- qe (PQ-B §1.4 (f); since FIX-W17 through the bundled families only) ------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def qe_code():
    """Registers ``qe`` for this file, unless it is registered already (PQ-H1a's permanent entry, W16). No writer
    seam is patched (FIX-W17, REV-W17's carried item: the W15 ``_user_pseudo_folder``/``_cutoff_hints`` patches
    modeled a user folder PQ-D made the exception): the writes take the bundled PseudoDojo families and their
    hints, as test_dev_fake_codes.py's do. The tripwire fails when a ``[qe] pseudo_dir`` reaches this process."""
    if "qe" not in UNWRITABLE:
        from mace.codes.qe import write as qe_write
        assert qe_write._user_pseudo_folder(_calc("qe", "SP", "dft", {})) is None, \
            "a [qe] pseudo_dir reached the test process: the bundled-family writes would not be tested"
    added = False
    try:
        codes.entry("qe")
    except codes.UnknownCode:
        codes.register(codes.CodeEntry("qe", "mace.codes.qe.backend:QEBackend", "QE"))
        added = True
    try:
        yield
    finally:
        if added:
            codes._unregister("qe")


# --- the four surfaces and the written record ------------------------------------------------------

def other_value(spec: OptionSpec, default: Any) -> Any:
    """A value different from ``default`` and within the spec's constraints."""
    c = spec.constraints
    t = spec.type
    if t == "bool":
        return not default if default is not None else True
    if t == "choice":
        return next(ch for ch in spec.choices if ch != default)
    if t in ("int", "seed"):
        v = (default + 1) if isinstance(default, int) else int(c.min or 0) + 3
        return v if c.max is None or v <= c.max else int(c.max) - 1
    if t == "float":
        v = default * 2.0 if isinstance(default, float) and default else max(float(c.min or 0.0), 0.0) + 0.5
        if c.max is not None and v > c.max:          # within the bounds (qe.symprec: max 0.1 Å)
            v = default / 2.0 if isinstance(default, float) and default else (max(float(c.min or 0.0), 0.0) + c.max) / 2
        return v
    if t == "triple_i":
        return tuple(x + 1 for x in default) if default else (2, 3, 4)
    if t == "str":
        return "fire" if default != "fire" else "cg"
    if t in ("element_map", "site_map"):
        return {"Xe": -0.25} if not default else {k: v + 0.1 for k, v in default.items()}
    if t == "atoms":            # the first atom (canonical 0-based; the CLI, TUI and GUI show it 1-based)
        return (0,) if tuple(default or ()) != (0,) else (1,)
    if t == "dynamic_choice":
        return next(ch.value for ch in schema._offered_choices(spec, {}, None) if ch.offered and ch.value != default)
    raise AssertionError(f"no test value for type {t} ({spec.key})")


def _tui_answer(spec, value, code=None):
    if spec.type in ("int", "float") and spec.key in labels.display_units(code):
        # the TUI takes the code's display unit (QE: Ry, Ry/bohr): the typed number nearest the converted value
        # that converts back to exactly ``value``
        import math
        shown = cand = float(labels.to_display(spec, value, code))
        for _ in range(8):
            if labels.from_display(spec, cand, code) == value:
                return repr(cand)
            cand = math.nextafter(cand, math.inf if labels.from_display(spec, cand, code) < value else -math.inf)
        return repr(shown)
    if spec.type == "choice" and len(spec.choice_groups or ()) >= 2:
        return str(value)           # a grouped list (UX-1): numbered inside each group; its value is taken at either question
    if spec.type == "choice":
        return str(labels.choice_numbers(spec)[spec.choices.index(value)])   # tier lists from 0 (UX-1)
    if spec.type == "bool":
        return "y" if value else "n"
    return schema._shown_default(spec, value)


def _calc(code, kind, cls, settings):
    # the method axis as the surfaces resolved it: a code with a method.dispersion mirror (qe) carries its value
    # (Intent.method.dispersion, AXIS_ROUTES), so a dispersion-gated spec is written as the surfaces showed it
    disp = settings.get("method.dispersion")
    disp = None if disp in (None, "none") else disp
    # and its method.functional mirror's value (qe: HSE06 by default, PQ-B2), so a functional-gated spec is written
    # with the functional the surfaces showed; a code without the mirror writes PBE
    from mace.methods.dft import descriptor
    name = settings.get("method.functional") or "PBE"
    rung = descriptor(name).rung if descriptor(name) is not None else "GGA"
    method = MethodDescriptor("dft", name, rung=rung, dispersion=disp) if cls == "dft" else MethodDescriptor(cls, "UFF")
    return CalculationSpec(method=method, calc_type=kind, code=code, md=MDIntent() if kind == "MD" else None,
                           settings=settings)


def _written_options(code, backend, kind, cls, sel, specs, values, derived, tmp_path, tag, key=None):
    resolved, refusals = schema.validate_with_origins(specs, values, sel, draw_seed=True)
    assert not refusals, refusals
    prov = schema.provenance_settings(resolved, specs, derived=derived)
    settings = {**{k: r.value for k, r in resolved.items() if r.value is not None}, "options": prov["options"]}
    work = tmp_path / tag
    work.mkdir()
    factory = WRITE_STRUCTURES.get(code, {}).get(key) or (WRITE_FIXTURES[code][1] if code in WRITE_FIXTURES else None)
    structure = factory() if factory is not None else None
    paths = backend.write_input(_calc(code, kind, cls, settings), work, structure=structure, parent=None,
                                job_name="job")
    if code in WRITE_FIXTURES:
        return WRITE_FIXTURES[code][2](work, paths), paths
    return json.loads(paths[0].read_text())["options"], paths


@pytest.fixture
def fixed_seed(monkeypatch):
    import secrets
    monkeypatch.setattr(secrets, "randbelow", lambda n: 777)


def _write_value(name, kind, key):
    """The ``WRITE_VALUES`` entry for (code, kind, spec): (value or None, companion values)."""
    entry = WRITE_VALUES.get(name, {}).get(key)
    if isinstance(entry, PerKind):
        entry = entry.get(kind)
    if isinstance(entry, With):
        return entry.value, entry.with_
    return entry, {}


def _four_surfaces(tmp_path, names=None, per_code=None) -> Dict[str, int]:
    """Every visible or reachable spec of every optionspec code through CLI, TUI, GUI and plan, and a
    recorded spec through the writer too. A ``field:``-gated spec runs with its ``reachable()``
    assignment added to the values and to the TUI script; a ``record=False`` spec runs the four
    surfaces only (no provenance, no plan override key: ``override_keys`` lists recorded specs).
    ``WRITE_VALUES``, ``WRITE_STRUCTURES`` and ``RECORD_ONLY`` say how a code's writer takes a value (PQ-B §1.4)."""
    import argparse
    import re
    counts = {"done": 0, "gated": 0, "unrecorded": 0}
    for name in (names if names is not None else optionspec_codes()):
        if name in UNWRITABLE:
            print(f"decision 58: {name} left out of the four surfaces: {UNWRITABLE[name]}")
            continue
        before = dict(counts)
        backend = codes.get(name)
        if name not in FAKE_NAMES and name not in WRITE_FIXTURES:
            pytest.fail(f"add a WRITE_FIXTURES entry for {name}")
        for kind, cls, sel in cases(name):
            specs = schema.specs_for(sel)
            by_key = {s.key: s for s in specs}
            resolved, _ = schema.validate_with_origins(specs, {}, sel)
            overrides = backend.override_keys(kind)
            derived = {spec_key: 45.0 for (c, _), spec_key in DERIVED_ROUTES.items() if c == name}
            for spec in specs:
                if schema.asked_elsewhere(spec):        # the magnetic set: its own flow (MAG-d), never a TUI field
                    continue
                reach = {} if spec.key in resolved else reachable(spec, specs, sel)
                if reach is None:
                    continue
                fixed, companions = _write_value(name, kind, spec.key)
                assign = {**reach, **companions}
                gate = {k: schema.coerce(by_key[k], v, source="plan") for k, v in assign.items()}
                shown, _ = schema.validate_with_origins(specs, gate, sel)
                assert spec.key in shown, (name, kind, cls, spec.key, assign)
                raw = fixed if fixed is not None else other_value(spec, shown[spec.key].value)
                value = schema.coerce(spec, schema._thaw(raw), source="plan")
                assert value != shown[spec.key].value
                where = (name, kind, cls, spec.key, assign)
                want = {**gate, spec.key: value}
                # CLI
                parser = argparse.ArgumentParser()
                schema.add_arguments(parser, specs)
                argv = [t for k, v in gate.items() for t in _cli_argv(by_key[k], v)] + _cli_argv(spec, value)
                assert schema.values_from_namespace(parser.parse_args(argv), specs) == want, where
                # TUI (the Expert gate answered y for an advanced spec or gate field)
                answers = [(re.compile(schema._regex(by_key[k], backend.label), re.I | re.S), _tui_answer(by_key[k], v, name))
                           for k, v in want.items()]
                expert = any(by_key[k].advanced for k in want)
                # a key-table spec is reached through ask()'s key loop: its key name, once (PQ-B2 §1.8)
                table = [schema._table_name(by_key[k]) for k in want if by_key[k].section in schema.KEY_TABLE_SECTIONS]
                loop = re.compile(schema._key_regex(backend.label), re.I | re.S)

                def read(prompt, answers=answers, expert=expert, table=table, loop=loop):
                    if loop.search(prompt):
                        return table.pop(0) if table else ""
                    for own, answer in answers:
                        if own.search(prompt):
                            return answer
                    if prompt == schema._gate_prompt(backend.label):
                        return "y" if expert else ""
                    return ""
                assert schema.ask(specs, sel, label=backend.label, read=read, write=lambda *a, **k: None) == want, \
                    where
                # GUI: the field and its origin, then the value posted back as the GUI would
                form = schema.to_form_json(specs, sel, values=gate)
                field_ = next(f for f in form["fields"] if f["key"] == spec.key)
                assert field_["default"]["origin"] in ORIGINS
                posted = schema.coerce(spec, json.loads(json.dumps(schema._surface(spec, value, "gui"))),
                                       source="gui")
                got, refusals = schema.validate_with_origins(specs, {**gate, spec.key: posted}, sel)
                assert not refusals and got[spec.key].origin == "user" and got[spec.key].value == value, where
                # plan: accepted with origin user, and (recorded specs) a plan override key of the kind
                plan = {k: schema._thaw(v) for k, v in want.items()}
                vals, refusals = schema.validate(specs, plan, sel)
                assert not refusals and vals[spec.key] == value, where
                counts["gated"] += bool(reach) and spec.key not in resolved
                if not spec.record:
                    counts["unrecorded"] += 1
                    counts["done"] += 1
                    continue
                assert spec.key in overrides, where
                # write: the code's own record holds the value with origin user
                n = counts["done"]
                base = {k: schema._thaw(v) for k, v in gate.items()}
                default_opts, default_paths = _written_options(name, backend, kind, cls, sel, specs, base, derived,
                                                               tmp_path, f"d{n}", key=spec.key)
                user_opts, user_paths = _written_options(name, backend, kind, cls, sel, specs, plan, derived,
                                                         tmp_path, f"u{n}", key=spec.key)
                if spec.key in RECORD_ONLY.get(name, {}):
                    assert [p.read_bytes() for p in user_paths] != [p.read_bytes() for p in default_paths], where
                else:
                    assert user_paths[0].read_bytes() != default_paths[0].read_bytes(), where
                assert user_opts[spec.key]["value"] == schema._thaw(value) and user_opts[spec.key]["origin"] == "user"
                if spec.section in schema.KEY_TABLE_SECTIONS or spec.key in UNSET_UNRECORDED.get(name, {}):
                    # unset: not recorded (PQ-B2 §1.6; UNSET_UNRECORDED)
                    assert spec.key not in default_opts, where
                else:
                    assert default_opts[spec.key]["origin"] in ("deviation", "manual", "policy", "none"), where
                counts["done"] += 1
        if per_code is not None:
            per_code[name] = {k: counts[k] - before[k] for k in counts}
    return counts


def test_four_surfaces_and_provenance(fake_codes, tmp_path, fixed_seed):
    per_code: Dict[str, Dict[str, int]] = {}
    counts = _four_surfaces(tmp_path, per_code=per_code)
    print(f"decision 58: {counts['done']} (code, kind, class, spec) cases through CLI, TUI, GUI, plan and the "
          f"writer ({counts['gated']} gated, {counts['unrecorded']} unrecorded); per code {per_code}")
    assert counts["done"]


def test_four_surfaces_gated_and_unrecorded_specs(fake_codes, tmp_path, fixed_seed, monkeypatch):
    """A ``field:``-gated spec runs with its reachable assignment, and a ``record=False`` spec runs the
    four surfaces without provenance; neither is skipped."""
    from test_option_schema_generators import _FakeDFT
    monkeypatch.setitem(_FakeDFT.MANUAL, "scf.smearing", _FakeDFT.MANUAL["spin.polarized"])
    monkeypatch.setitem(_FakeDFT.MANUAL, "spin.float_smearing", _FakeDFT.MANUAL["scf.energy_tol"])
    gated = OptionSpec(key="fake.float_smearing", type="float", units="eV", scope="code", label="float smearing",
                       default=DefaultRule("spin.float_smearing"), visible_when=field("scf.smearing").true())
    unrecorded = OptionSpec(key="fake.run_label", type="str", scope="code", label="run label", record=False)
    monkeypatch.setattr(_FakeDFT, "SPECS", _FakeDFT.SPECS + (gated, unrecorded))
    sel = PartialSelection(code="_fakedft", calc_type="SP", extra={"method_class": "dft"})
    resolved, _ = schema.validate_with_origins(schema.specs_for(sel), {}, sel)
    assert "fake.float_smearing" not in resolved            # hidden at the default assignment
    counts = _four_surfaces(tmp_path, names=[n for n in optionspec_codes() if n in FAKE_NAMES])
    assert counts["gated"] == 2 and counts["unrecorded"] == 2, counts    # SP and OPT each


def test_derived_specs(fake_codes):
    """Every default=None spec of a code's own list (QE.md O3): None/none without a value, the writer's
    computed value recorded with origin policy, a user value with origin user, a plan override key."""
    seen = 0
    for name in optionspec_codes():
        backend = codes.get(name)
        for kind, cls, sel in cases(name):
            specs = schema.specs_for(sel)
            for spec in backend.option_specs(sel):
                if spec.default is not None or not spec.record:
                    continue
                key = spec.key
                resolved, _ = schema.validate_with_origins(specs, {}, sel)
                if key not in resolved:
                    continue
                assert (resolved[key].value, resolved[key].origin) == (None, "none")
                computed = other_value(spec, None)
                prov = schema.provenance_settings(resolved, specs, derived={key: computed})["options"][key]
                assert (prov["value"], prov["origin"]) == (schema._thaw(computed), "policy")
                user = other_value(spec, computed)
                resolved, _ = schema.validate_with_origins(specs, {key: user}, sel)
                prov = schema.provenance_settings(resolved, specs, derived={key: computed})["options"][key]
                assert (prov["value"], prov["origin"]) == (schema._thaw(user), "user")
                assert key in backend.override_keys(kind)
                seen += 1
    assert seen
