"""PL-A: the LAMMPS backend core (LAMMPS.md L0, L3, L14; CODES §3-§9; PL-A brief §2).

``lammps`` was not registered in W16; PL-B registers it in W17 with its writer (LAMMPS.md PLX-1), so the fixture
below returns the registered backend and the registry-iterating suites check it too.

Parts: 1 the record and its strings; 2 the refusals (ensembles, method classes and names, charge, untyped
atoms, electronic settings); 3 the option specs, the manual defaults and the override keys; 4 the X19 deviation
rows; 5 the typing precheck against ``uff_typing.build`` on the example-suite structures; 6 the import budget,
``mace --help`` (item 14) and the unregistered state; 7 the three contract suites called with ``name="lammps"``.
"""
import dataclasses
import hashlib
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

import test_code_conformance as tcc
import test_options_offer as too
import test_startup_imports as tsi
import test_surface_parity as tsp
from fake_code import dev_fakes  # noqa: F401 (a fixture of the suites called in part 7)
from helpers import REPO_ROOT, minimal_env
from mace import codes
from mace.calculations import deviations
from mace.codes import base, schema
from mace.codes.lammps import capabilities as caps
from mace.codes.lammps import defaults, uff_types
from mace.codes.lammps import schema as lschema
from mace.core.calculation import CalculationSpec
from mace.core.dynamics import MDIntent
from mace.core.intent import Intent
from mace.core.options import NO_MANUAL_DEFAULT, ManualDefault
from mace.core.refusal import NEEDS_BUILD, Refusal, RefusedError
from mace.core.selection import OfferContext, PartialSelection
from mace.core.structure import Structure
from mace.methods import descriptor
from test_code_conformance import foreign  # noqa: F401 (a fixture of test_conformance)
from test_options_offer import fakes, harness  # noqa: F401 (fixtures of test_o1_o2_...)

ENTRY = codes.entry("lammps")  # the registry's own entry, every field (REV-W20b 10)
CTX = OfferContext(include_hidden=True)
FF = {"method_class": "forcefield"}
SUITE = REPO_ROOT / "examples" / "suite"
# the example suite's six structures and their periodic axes (the folder's dimensionality; MACE's example suite)
SUITE_FILES = (("1-porous/SOD/structure/SOD.cif", 3), ("2-dense-3d/diamond/OPT/diamond_opt.cif", 3),
               ("3-slab-2d/4LG_AA/OPT/4LG_AA_opt.cif", 2), ("3-slab-2d/hBN/structure/hBN.cif", 2),
               ("4-polymer-1d/polyacetylene/structure/polyacetylene.cif", 1), ("5-molecule-0d/EC/OPT/EC_opt.cif", 0))
RF, LR = 104, 103       # rutherfordium and lawrencium: no UFF or UFF4MOF type (uff_params.py; LAMMPS.md PLX-31)


def _register():
    """The registered backend (PL-B's permanent entry, W17)."""
    assert codes.entry("lammps") == ENTRY
    return codes.get("lammps")


@pytest.fixture
def lammps():
    yield _register()


def _first(**axes):
    refusals = base.evaluate(PartialSelection(code="lammps", **axes), CTX)[0]
    return refusals[0][1].reason if refusals else None


def _suite(rel, dim):
    """One example-suite CIF as a ``Structure`` with the folder's periodic axes (ASE reads the CIF)."""
    ase_io = pytest.importorskip("ase.io", reason="reading the example-suite CIFs needs ASE")
    atoms = ase_io.read(str(SUITE / rel))
    return Structure.from_ase(atoms, pbc=tuple(i < dim for i in range(3)))


# --- 1. the record and its strings ------------------------------------------------------------------------------

def test_record_is_lk36(lammps):
    rec = lammps.capabilities
    base.validate_capabilities(rec, lammps)
    for sid, text in caps.strings().items():
        assert not base.lint_reason(text), (sid, text, base.lint_reason(text))
    assert rec.domain == frozenset({"classical"}) and rec.facets == frozenset({"dynamics", "forcefield"})
    assert (rec.drive, rec.model_kind, rec.schema) == ("batch", "forcefield", "optionspec")
    assert rec.periodicities == {d: ("supported", "") for d in (3, 2, 1, 0)}
    assert rec.calc_kinds == {k: ("supported", "") for k in ("SP", "OPT", "MD")}
    assert rec.calc_kind_limits == {} and rec.calc_kind_sources == {}
    assert rec.method_classes == {"forcefield": ("supported", ""), "mlip": ("unsupported", caps.RL1),
                                  "semiempirical": ("unsupported", caps.RL1_XTB)}
    ff = rec.models["forcefield"]
    assert (ff.names, ff.mechanism) == (("UFF4MOF", "UFF"), "native")
    assert ff.refused == {"EQeq": caps.RL2, "GFN-FF": caps.RL3}
    assert set(rec.models) == {"forcefield"}
    assert not (rec.functionals or rec.dispersion or rec.corrections or rec.dispersion_limits
                or rec.spin_modes or rec.spin_mode_limits)
    assert rec.ensembles == {"nvt": ("supported", ""), "nve": ("unsupported", caps.RL5),
                             "npt": ("unsupported", caps.RL6), "nph": ("unsupported", caps.RL7)}
    assert rec.thermostats == {"langevin": ("supported", ""), "nose-hoover": ("supported", "")}
    assert rec.barostats == {} and rec.cell_dofs == frozenset()
    assert rec.charged_cells == (False, caps.RL4)
    from mace.properties.registry import PROPERTY_KINDS
    assert rec.property_kinds == frozenset({"energy", "forces", "structure", "trajectory", "thermo_series"})
    assert rec.property_kinds <= PROPERTY_KINDS
    assert rec.restart_kinds == frozenset({"geometry"})
    assert rec.input_suffixes == {"SP": ".lmp", "OPT": ".lmp", "MD": ".lmp"} and rec.setup_groups == ()
    assert rec.legacy_reasons == frozenset()
    # LC10 with PV-A: the reference is HPCC's build as detection prints it (2Aug2023_update2), no floor, the
    # generated table (live); UFF and UFF4MOF need MOLECULE and EXTRA-MOLECULE
    t = rec.versions
    assert (t.reference, t.floor, t.pending) == ("2Aug2023_update2", None, False)
    for name in ("UFF", "UFF4MOF"):
        assert t.features["method:%s" % name].requires == frozenset({"pkg:MOLECULE", "pkg:EXTRA-MOLECULE"})
    assert t.features["keyword:thermo_colname"].min_version == "4May2022"


def test_strings_are_lk38():
    # the LK38 texts, verbatim (LAMMPS.md LK38 with the CON-FIX-1 RL1 note; xtb in 1.2.1 by rounds 330-332; the
    # ensembles in the 1.2.0 full release by Marcus, round 342 (1))
    assert caps.RL1 == "MLIP support in LAMMPS arrives in the MACE 1.2.0 full release"
    assert caps.RL1_XTB == "xtb in LAMMPS arrives in MACE 1.2.1"
    assert caps.RL2 == "MACE runs UFF in LAMMPS without charges: EQeq charges run only through mace calc"
    assert caps.RL3 == "GFN-FF runs through xtb (mace calc), not through LAMMPS"
    assert caps.RL4 == "MACE runs LAMMPS on neutral cells only: UFF carries no charges here"
    assert (caps.RL5, caps.RL6, caps.RL7) == tuple("%s in LAMMPS arrives in the MACE 1.2.0 full release" % e
                                                   for e in ("NVE", "NPT", "NPH"))
    assert caps.rt1("UFF4MOF", 7, "Rf") == "UFF4MOF has no parameters for atom 7 (Rf): LAMMPS cannot type it"
    assert caps.rn1("boltzmann") == ("LAMMPS has no boltzmann velocity distribution "
                                     "(it has: maxwell-boltzmann, uniform)")
    assert caps.rn2("fire") == "LAMMPS has no fire minimizer (it has: cg, sd)"
    assert caps.RS5 == "a box-relaxation pressure target in LAMMPS applies to 3D structures only"
    assert caps.RS6 == "the LAMMPS seed must be at most 899000000 so every rank's Langevin seed stays valid"
    assert caps.needs_build("UFF4MOF", "pkg:EXTRA-MOLECULE") == \
        "UFF4MOF needs a LAMMPS build with pkg:EXTRA-MOLECULE"
    assert caps.rf1("SOD") == ("this LAMMPS input was not written by MACE (no SOD.mace.json): write it with "
                               "mace convert --code lammps")
    assert caps.rf2("S O D") == "the material name S O D cannot be written into a LAMMPS run name: rename the CIF"
    for text in caps.strings().values():
        assert not text.endswith(".") and "\n" not in text and len(text) <= base.REASON_MAX


def test_needs_build_waits_for_the_version_table(lammps, monkeypatch):
    """PLX-14: with LK33's built-in (pending) rows the build check is skipped; the generated table reaches it."""
    ctx = OfferContext(include_hidden=True, versions={"lammps": "2Aug2023"},
                       site_features={"lammps": frozenset({"pkg:MOLECULE"})})
    sel = PartialSelection(code="lammps", calc_type="SP", method="UFF4MOF", dimensionality=3)
    live = lammps.capabilities
    assert live.versions.pending is False
    monkeypatch.setattr(lammps, "_capabilities", dataclasses.replace(live, versions=caps.builtin_versions()))
    assert base.evaluate(sel, ctx)[0] == []
    monkeypatch.setattr(lammps, "_capabilities", live)
    refusals = base.evaluate(sel, ctx)[0]
    assert refusals[0][0].id == "build.method"
    assert refusals[0][1].reason == NEEDS_BUILD.format(what="UFF4MOF", code="LAMMPS", feature="pkg:EXTRA-MOLECULE")


# --- 2. the refusals ----------------------------------------------------------------------------------------------

def test_axis_refusals(lammps):
    for ens, text in (("nve", caps.RL5), ("npt", caps.RL6), ("nph", caps.RL7)):
        assert _first(calc_type="MD", method="UFF4MOF", dimensionality=3, ensemble=ens) == text
    assert _first(calc_type="MD", method="UFF4MOF", dimensionality=3, ensemble="nvt") is None
    # muvt is absent from LK36's table: the NOT_RUN form (core/refusal.py NOT_RUN)
    assert _first(calc_type="MD", method="UFF", dimensionality=3, ensemble="muvt") == \
        "LAMMPS does not run the μVT (grand canonical) ensemble (it runs: NVT (canonical))"
    mlip = [d.name for d in __import__("mace.methods", fromlist=["descriptors"]).descriptors("mlip")][0]
    assert _first(calc_type="SP", method=mlip, dimensionality=3) == caps.RL1
    assert _first(calc_type="SP", method="GFN2-xTB", dimensionality=3) == caps.RL1_XTB
    assert _first(calc_type="SP", method="EQeq", dimensionality=3) == caps.RL2
    assert _first(calc_type="SP", method="GFN-FF", dimensionality=3) == caps.RL3
    assert _first(calc_type="SP", method="PBE", dimensionality=3) == \
        "LAMMPS does not run dft methods (it runs: forcefield)"
    assert _first(calc_type="FREQ", method="UFF", dimensionality=3) == \
        "LAMMPS does not run FREQ (it runs: SP, OPT, MD)"
    for d in range(4):
        for kind in ("SP", "OPT"):
            assert _first(calc_type=kind, method="UFF4MOF", dimensionality=d) is None
    charged = dataclasses.replace(tcc._cell(3), charge=1)
    got = base.offer("lammps", "SP", charged, Intent(method=descriptor("UFF4MOF")), ctx=CTX)
    assert isinstance(got, Refusal) and got.reason == caps.RL4
    assert isinstance(base.offer("lammps", "MD", tcc._cell(3), Intent(method=descriptor("UFF"), md=MDIntent()),
                                 ctx=CTX), base.Offer)


def _two_rf(structure, i, j):
    numbers = list(structure.numbers)
    numbers[i] = numbers[j] = RF
    return dataclasses.replace(structure, numbers=tuple(numbers))


def _rt1_check(lammps, structure, i, j):
    calc = CalculationSpec(method=descriptor("UFF4MOF"), calc_type="SP", code="lammps")
    bad = _two_rf(structure, i, j)
    every = lammps.model.refusals(bad, calc)
    assert [r.reason for r in every] == [caps.rt1("UFF4MOF", n + 1, "Rf") for n in (i, j)]
    assert all((r.axis, r.code, r.category) == ("method", "lammps", "model") for r in every)
    assert [r.value for r in every] == [i + 1, j + 1]
    assert [r.reason for r in lammps.assign_types(bad, "UFF4MOF")] == [r.reason for r in every]
    shown = base.offer("lammps", "SP", bad, Intent(method=descriptor("UFF4MOF")), ctx=CTX)
    assert isinstance(shown, Refusal) and shown.reason == every[0].reason        # offer() names the first
    assert lammps.model.refusals(structure, calc) == [] and lammps.assign_types(structure, "UFF") == []


def test_every_untyped_atom_is_named_without_ase(lammps):
    _rt1_check(lammps, tcc._cell(3), 0, 1)


@pytest.mark.parametrize("rel,dim", SUITE_FILES[:1] + SUITE_FILES[5:], ids=("SOD", "EC"))
def test_every_untyped_atom_is_named_on_a_suite_structure(lammps, rel, dim):
    s = _suite(rel, dim)
    _rt1_check(lammps, s, 2, len(s.numbers) - 1)


def test_electronic_setting_is_unknown(lammps):
    sel = PartialSelection(code="lammps", calc_type="SP", extra=FF)
    specs = schema.specs_for(sel)
    for key, value in (("kmesh.grid", (2, 2, 2)), ("scf.energy_tol", 1e-6), ("spin.polarized", True)):
        _, refusals = schema.validate(specs, {key: value}, sel)
        assert len(refusals) == 1
        assert refusals[0].reason.startswith("unknown setting '%s' for LAMMPS (known: " % key), refusals[0].reason
        assert not base.lint_reason(refusals[0].reason)


def test_check_fns(lammps):
    three = tcc._cell(3)
    two = tcc._cell(2)
    zero = tcc._cell(0)
    sp, opt = PartialSelection(code="lammps", calc_type="SP", extra=FF), \
        PartialSelection(code="lammps", calc_type="OPT", extra=FF)
    sp_specs, opt_specs = schema.specs_for(sp), schema.specs_for(opt)

    def reasons(specs, values, sel, structure=None):
        ctx = OfferContext(structure=structure) if structure is not None else None
        return [r.reason for r in schema.validate(specs, values, sel, ctx=ctx)[1]]

    assert reasons(sp_specs, {}, sp, three) == []
    assert reasons(sp_specs, {"lammps.vdw_switch_width": 12.5}, sp) == [caps.rs3(12.5, 12.5)]
    assert reasons(sp_specs, {"lammps.vdw_cutoff": 1.0}, sp) == [caps.rs3(1.5, 1.0)]
    assert reasons(sp_specs, {"lammps.supercell": (2, 2, 2)}, sp, two) == [caps.rs2(2)]
    assert reasons(sp_specs, {"lammps.supercell": (2, 2, 2)}, sp, three) == []
    assert reasons(sp_specs, {"lammps.box_margin": 0.0}, sp) == [caps.RS7]
    assert reasons(sp_specs, {"lammps.box_margin": 3.0}, sp) == []
    assert reasons(opt_specs, {"lammps.box_relax": True, "lammps.box_relax_pressure": 1.0}, opt, two) == [caps.RS5]
    assert reasons(opt_specs, {"lammps.box_relax": True, "lammps.box_relax_pressure": 1.0}, opt, three) == []
    assert reasons(opt_specs, {"lammps.box_relax": True}, opt, zero) == [caps.RS4]


# --- 3. specs, manual defaults, override keys ---------------------------------------------------------------------

GENERIC_MD = ("md.temperature", "md.timestep", "md.steps", "md.thermostat", "md.friction", "md.seed",
              "md.velocity_init", "md.frame_stride", "md.analysis.mser_batch", "md.analysis.mser_min_batches")
GENERIC_OPT = ("opt.cell_relax", "min.force_tol", "min.force_norm", "min.max_steps", "min.energy_tol",
               "min.algorithm")
# PL-B (W17) adds G3 lammps.supercell_stretch after C3 and G2 lammps.box_relax_pressure_tol after C6
OWN_ALL = ("lammps.vdw_cutoff", "lammps.vdw_switch_width", "lammps.supercell", "lammps.supercell_stretch",
           "lammps.box_margin")
OWN_OPT = ("lammps.box_relax", "lammps.box_relax_pressure", "lammps.box_relax_pressure_tol", "lammps.maxeval",
           "lammps.min_dump_every")
L0 = {"SP": OWN_ALL + ("magnetic.order",), "OPT": GENERIC_OPT + OWN_ALL + OWN_OPT + ("magnetic.order",),
      "MD": GENERIC_MD + OWN_ALL + ("magnetic.order",)}       # MAG-d: LAMMPS's grayed Magnetic order, last
FLAGS = {"lammps.vdw_cutoff": "--lammps-vdw-cutoff", "lammps.vdw_switch_width": "--lammps-vdw-switch-width",
         "lammps.supercell": "--lammps-supercell", "lammps.box_margin": "--lammps-box-margin",
         "lammps.box_relax": "--lammps-box-relax", "lammps.box_relax_pressure": "--lammps-box-relax-pressure",
         "lammps.maxeval": "--lammps-maxeval", "lammps.min_dump_every": "--lammps-min-dump-every",
         "lammps.supercell_stretch": "--lammps-supercell-stretch",
         "lammps.box_relax_pressure_tol": "--lammps-box-relax-pressure-tol"}


def test_specs_are_l0(lammps):
    for kind, keys in L0.items():
        sel = PartialSelection(code="lammps", calc_type=kind, extra=FF)
        specs = schema.specs_for(sel)
        assert tuple(s.key for s in specs) == keys, kind
        schema.validate_specs(specs, host="setup", label="LAMMPS")          # S1, S3, S4, S6 and the prompt check
        assert all(schema._flag(s).startswith("--") for s in specs)
        for s in specs:
            if s.key in FLAGS:
                assert (s.scope, s.cli_flag) == ("code", FLAGS[s.key]), s.key
        visible = schema.validate_with_origins(specs, {}, sel)[0]
        assert not [k for k in visible if k.startswith(("scf.", "kmesh.", "spin.", "opt."))], (kind, list(visible))
        for d in range(4):
            dsel = sel.with_("dimensionality", d)
            shown = set(schema.validate_with_origins(specs, {}, dsel)[0])
            assert ("lammps.supercell" in shown) == (d != 0) and ("lammps.box_margin" in shown) == (d != 3)
            if kind == "OPT":
                assert ("lammps.box_relax" in shown) == (d in (2, 3))
    assert schema.specs_for(PartialSelection(code="lammps", calc_type="FREQ")) == ()


def test_resolved_defaults(lammps):
    """The values each L0 row resolves to without a user value (V2: every number cites its row or manual)."""
    sel = PartialSelection(code="lammps", calc_type="MD", extra=FF)
    got = {k: (r.value, r.origin) for k, r in schema.validate_with_origins(schema.specs_for(sel), {}, sel)[0].items()}
    assert got["md.temperature"] == (298.15, "deviation")      # (md.temperature, MD, *) mace_choice 298.15 (B1)
    assert got["md.timestep"] == (1.0, "manual")               # doc timestep: units metal 0.001 ps = 1.0 fs
    assert got["md.steps"] == (1000, "deviation")              # (md.steps, MD, *) mace_choice 1000 (D57)
    assert got["md.thermostat"] == ("langevin", "deviation")   # (md.thermostat, MD, *) langevin (D35)
    assert got["md.friction"] == (0.01, "deviation")           # (md.friction, MD, *) 0.01 1/fs
    assert got["md.velocity_init"] == ("maxwell-boltzmann", "deviation")   # row; the manual's is uniform
    assert got["md.frame_stride"] == (10, "deviation")         # (md.frame_stride, MD, *) 10
    assert got["lammps.vdw_cutoff"] == (12.5, "deviation")     # X19 row; uff.py:380 cutoff 12.5
    assert got["lammps.vdw_switch_width"] == (1.5, "deviation")    # X19 row; uff.py:47 SWITCH_WIDTH 1.5
    assert got["lammps.supercell"] == (None, "none") and got["lammps.box_margin"] == (None, "none")
    osel = PartialSelection(code="lammps", calc_type="OPT", extra=FF)
    got = {k: (r.value, r.origin) for k, r in schema.validate_with_origins(schema.specs_for(osel), {}, osel)[0].items()}
    assert got["min.force_tol"] == (0.02, "deviation")         # (min.force_tol, OPT, *) 0.02 eV/Å
    assert got["min.max_steps"] == (500, "deviation")          # (min.max_steps, OPT, *) 500
    assert got["min.energy_tol"] == (0.0, "deviation")         # (min.energy_tol, OPT, *) 0.0
    assert got["min.algorithm"] == ("cg", "manual")            # doc min_style Default: min_style cg
    assert got["lammps.box_relax"] == (False, "manual")        # QL-DEV §6: no box relaxation unless the fix is given
    assert got["lammps.maxeval"] == (None, "none") and got["lammps.min_dump_every"] == (None, "none")
    assert "lammps.box_relax_pressure" not in got              # hidden until box relaxation is on
    # the derived rules (LAMMPS.md C4, C7, C8): 12.5 + 2 = 14.5 Å; 10 x 500 = 5000; max(1, ceil(500 / 50)) = 10
    assert lschema.derived_box_margin(12.5) == 14.5
    assert lschema.derived_maxeval(500) == 5000
    assert lschema.derived_min_dump_every(500) == 10 and lschema.derived_min_dump_every(1) == 1
    assert lschema.relax_label(False, 3) == "atoms only"
    assert lschema.relax_label(True, 3) == "cell and atoms"
    assert lschema.relax_label(True, 2) == "in-plane cell and atoms"
    spec = next(s for s in schema.specs_for(osel) if s.key == "lammps.box_relax")
    assert "atoms only" in spec.help and "cell and atoms" in spec.help and "cell only" not in spec.label


# LK2 (LAMMPS.md L0), each value from the LAMMPS documentation at stable_2Aug2023_update2:
LK2 = {
    ("md.temperature", "MD"): NO_MANUAL_DEFAULT,      # doc velocity, fix_langevin: T required
    ("md.timestep", "MD"): 0.001,                     # doc timestep Default table: metal 0.001 ps
    ("md.steps", "MD"): NO_MANUAL_DEFAULT,            # doc run: N required
    ("md.thermostat", "MD"): NO_MANUAL_DEFAULT,       # QL-DEV §6: no thermostat unless a fix is given
    ("md.friction", "MD"): NO_MANUAL_DEFAULT,         # doc fix_langevin damp, fix_nh Tdamp: required
    ("md.seed", "MD"): NO_MANUAL_DEFAULT,             # doc velocity, fix_langevin: seed required
    ("md.velocity_init", "MD"): "uniform",            # doc velocity Default: dist = uniform
    ("md.frame_stride", "MD"): NO_MANUAL_DEFAULT,     # doc dump: N required
    ("md.analysis.mser_batch", "MD"): NO_MANUAL_DEFAULT,         # MACE analysis (CORE §3.2)
    ("md.analysis.mser_min_batches", "MD"): NO_MANUAL_DEFAULT,   # MACE analysis (CORE §3.2)
    ("min.force_tol", "OPT"): NO_MANUAL_DEFAULT,      # doc minimize: ftol required
    ("min.force_norm", "OPT"): "two",                 # doc min_modify Default: norm = two
    ("min.max_steps", "OPT"): NO_MANUAL_DEFAULT,      # doc minimize: maxiter required
    ("min.energy_tol", "OPT"): NO_MANUAL_DEFAULT,     # doc minimize: etol required
    ("min.algorithm", "OPT"): "cg",                   # doc min_style Default: min_style cg
    ("opt.cell_relax", "OPT"): False,                 # QL-DEV §6: no box relaxation unless the fix is given
}


def test_manual_defaults_are_lk2(lammps):
    for (setting, kind), value in LK2.items():
        got = lammps.manual_default(setting, kind)
        assert isinstance(got, ManualDefault) and got.citation, setting
        assert bool(got.native_key) != setting.startswith("md.analysis."), setting     # LK2: MACE analysis, no key
        assert got.value is value if value is NO_MANUAL_DEFAULT else got.value == value, setting
    assert lammps.manual_default("md.timestep", "MD").units == "ps"
    for kind in ("SP", "OPT", "MD"):        # pair_charmm Default: none (inner and outer cutoffs required)
        for setting in ("ff.vdw_cutoff", "ff.vdw_switch_width"):
            assert lammps.manual_default(setting, kind).value is NO_MANUAL_DEFAULT
    refused = [("scf.energy_tol", "SP"), ("kmesh.density", "SP"), ("spin.polarized", "OPT"), ("opt.tier", "OPT"),
               ("opt.grad_rms_tol", "OPT"), ("scf.tier", "OPT"), ("md.temperature", "OPT"), ("min.force_tol", "MD"),
               ("opt.cell_relax", "SP"), ("md.steps", "SP"), ("ff.vdw_cutoff", "FREQ"), ("no.such", "MD")]
    for setting, kind in refused:
        with pytest.raises(KeyError):
            lammps.manual_default(setting, kind)
    assert set(defaults.settings("MD")) == {s for s, k in LK2 if k == "MD"} | {"ff.vdw_cutoff", "ff.vdw_switch_width"}


def test_override_keys_cover_every_visible_recorded_spec(lammps):
    for kind in ("SP", "OPT", "MD"):
        keys = set(lammps.override_keys(kind))
        sel = PartialSelection(code="lammps", calc_type=kind, extra=FF)
        specs = schema.specs_for(sel)
        visible = schema.validate_with_origins(specs, {}, sel)[0]
        recorded = {s.key for s in specs if s.record}
        assert {k for k in visible if k in recorded} <= keys, kind
        assert keys <= recorded and "opt.cell_relax" not in keys, kind
    assert "lammps.box_relax_pressure" in lammps.override_keys("OPT")


# --- 4. the X19 rows ---------------------------------------------------------------------------------------------

def test_x19_rows():
    # V2: 12.5 Å is UFFCalculator's cutoff (mace/calculators/uff.py:380 "cutoff: float = 12.5"); 1.5 Å its
    # SWITCH_WIDTH (uff.py:47); LAMMPS's pair_charmm has no default (doc pair_charmm "Default: none")
    for setting, value, src in (("ff.vdw_cutoff", 12.5, "uff.py:380"), ("ff.vdw_switch_width", 1.5, "uff.py:47")):
        assert deviations.SETTINGS[setting].unit == "Å" and deviations.SETTINGS[setting].tiered is False
        for kind in ("SP", "OPT", "MD"):
            for tier in (None, "Loose", "Standard", "Tight", "VeryTight"):
                row = deviations.deviation_for(setting, kind, tier)
                assert (row.calc_kind, row.tier, row.kind, row.value) == ("*", "*", "mace_choice", value), (kind, tier)
                assert src in row.source
    # PL-A's two rows, then PL-B's lammps.box_relax_pressure_tol (W17)
    assert [s for s in deviations.SETTINGS][-3:-1] == ["ff.vdw_cutoff", "ff.vdw_switch_width"]
    assert [r.setting for r in deviations.DEVIATIONS[-3:-1]] == ["ff.vdw_cutoff", "ff.vdw_switch_width"]


# --- 5. the typing precheck equals uff_typing.build ---------------------------------------------------------------

def _build_raises(structure, mode):
    from mace.calculators import uff_typing
    try:
        uff_typing.build(uff_types.atoms_for_typing(structure), mode)
    except ValueError:
        return True
    return False


@pytest.mark.parametrize("rel,dim", SUITE_FILES, ids=[Path(r).stem for r, _ in SUITE_FILES])
def test_precheck_equals_build(rel, dim):
    s = _suite(rel, dim)
    n = len(s.numbers)
    for mode in ("uff4mof", "uff"):
        cases = [s, _two_rf(s, 0, n - 1)]
        lr = list(s.numbers)
        lr[n // 2] = LR
        cases.append(dataclasses.replace(s, numbers=tuple(lr)))
        for case in cases:
            untyped = uff_types.untyped_atoms(case, mode)
            assert bool(untyped) == _build_raises(case, mode), (rel, mode, untyped)
        assert uff_types.untyped_atoms(cases[1], mode) == [(0, "Rf"), (n - 1, "Rf")]
        assert uff_types.untyped_atoms(cases[2], mode) == [(n // 2, "Lr")]
        topo = uff_types.topology(s, "UFF4MOF" if mode == "uff4mof" else "UFF")
        assert len(topo.types) == n


def test_model_policy(lammps):
    model = lammps.model
    assert model.kind == "forcefield"
    lic = {r.component: r for r in model.licenses()}
    assert set(lic) == {"uff4mof-builtin", "uff-builtin"}
    for r in lic.values():
        assert (r.license, r.commercial, r.ack_required, r.source) == ("built into MACE", True, False, "builtin")
    # the DOIs of mace/calculators/uff.py:49-58 (Rappé 1992; Addicoat 2014; Coupry 2016)
    assert lic["uff-builtin"].citation == ("10.1021/ja00051a040",)
    assert lic["uff4mof-builtin"].citation == ("10.1021/ja00051a040", "10.1021/ct400952t", "10.1021/acs.jctc.6b00664")
    ch = model.choices(PartialSelection(code="lammps"), CTX)
    assert [(c.value, c.offered) for c in ch] == [("UFF4MOF", True), ("UFF", True)]
    assert [c.label for c in ch] == ["UFF4MOF (UFF plus MOF metal, lanthanide and extra O/S types)", "UFF (Rappé 1992)"]
    sha = hashlib.sha256((REPO_ROOT / "mace" / "calculators" / "uff_params.py").read_bytes()).hexdigest()
    calc = CalculationSpec(method=descriptor("UFF"), calc_type="SP", code="lammps")
    files = lammps.parameter_files(calc)
    assert [(f.name, f.sha256, f.license.component) for f in files] == \
        [("mace/calculators/uff_params.py", sha, "uff-builtin")]
    d = model.describe(calc)
    assert (d["forcefield"], d["mode"], d["table_sha256"]) == ("UFF", "uff", sha)
    assert d["citations"] == list(lic["uff-builtin"].citation)


def test_recognition(lammps, tmp_path):
    inp = "units metal\natom_style full\nread_data SOD.data\nminimize 0.0 0.02 500 5000\nrun 0\n"
    assert lammps.claims_input(tmp_path / "a.lmp", inp)
    assert lammps.calc_kind_of_input(tmp_path / "a.lmp", inp) == "OPT"
    md = "read_data x.data\nrun 1000\nrun 0\n"
    assert lammps.calc_kind_of_input(tmp_path / "b.lmp", md) == "MD"
    assert lammps.calc_kind_of_input(tmp_path / "c.lmp", "read_data x.data\n  run 0\n") == "SP"
    assert lammps.calc_kind_of_input(tmp_path / "d.lmp", "units metal\nrun 10\n") is None     # no read_data
    assert not lammps.claims_input(tmp_path / "e.lmp", "# read_data x.data\nrun 10\n")
    log = b"LAMMPS (2 Aug 2023 - Update 2)\nOMP_NUM_THREADS environment is not set.\n"
    assert lammps.claims_output(tmp_path / "a.log", log) and not lammps.claims_output(tmp_path / "a.log", b"PWSCF")
    (tmp_path / "f.lmp").write_text(inp)
    assert lammps.calc_kind_of_output(tmp_path / "f.log", log.decode()) == "OPT"           # the sibling's kind
    assert lammps.calc_kind_of_output(tmp_path / "g.log", log.decode() + "read_data y.data\nrun 50\n") == "MD"
    assert lammps.calc_kind_of_output(Path(""), "") is None
    assert lammps.output_for(tmp_path / "f.lmp") == tmp_path / "f.log"
    assert lammps.version_key("2Aug2023") == (2023, 8, 2) < lammps.version_key("29Aug2024")
    assert lammps.version_key("stable_2Aug2023_update2") == (2023, 8, 2, 2)
    assert lammps.accepts_handoff(None, None, "crystal") == []


def test_recovery_table_has_the_walltime_row(lammps, tmp_path):
    # write_input is PL-B's writer since W17 (tests/test_codes_lammps_write.py); the reading members are PL-C's
    # since W19 (tests/test_codes_lammps_read.py test_backend_members_are_real); extraction is PL-G's since W20
    # (tests/test_codes_lammps_extract.py test_backend_extraction_members) and recovery is QL-J's since W20.
    # QL-J's table (LAMMPS.md LK31 :399: a minimization killed by the time limit restarts once)
    assert set(lammps.recovery_handlers()) >= {"WALLTIME_HARD"}
    assert list(tmp_path.iterdir()) == []


# --- 6. imports, item 14, the registry ----------------------------------------------------------------------------

def test_get_loads_no_heavy_module():
    """PLX-10: a fresh child calling get() on the registered lammps loads no numpy, ase, mace.calculators,
    CRYSTALOptToD3 or mace.gui.setup (L14 import fix)."""
    code = ("import sys\nfrom mace import codes\n"
            "b = codes.get('lammps')\nb.capabilities\n"
            "print(' '.join(sorted(sys.modules)))\n")
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=minimal_env(), capture_output=True,
                          text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = set(proc.stdout.split())
    heavy = sorted(m for m in loaded if m in ("numpy", "ase", "CRYSTALOptToD3", "mace.gui.setup")
                   or m.startswith(("numpy.", "ase.", "mace.calculators")))
    assert heavy == [], heavy
    assert "mace.codes.lammps.backend" in loaded


def test_help_imports_no_lammps_module(tmp_path):
    proc, entries, _ = tsi.run_importtime([REPO_ROOT / "mace_cli", "--help"], tmp_path / "cwd", tsi.make_env(tmp_path))
    assert proc.returncode == 0, proc.stderr[-2000:]
    names = [n for n, _ in entries]
    assert names and not [n for n in names if n.startswith("mace.codes.lammps")]


def test_lammps_is_registered():
    """PL-B (W17): registered visible, not hidden, not a development entry (README W17 §6.2 Q-b1)."""
    assert codes.entry("lammps") == ENTRY and not ENTRY.hidden
    assert "lammps" in codes.names() and "lammps" in codes.names(include_hidden=True)


# --- 7. the contract suites for lammps (CRT-W16 F16) --------------------------------------------------------------

# per suite: (function, its parameter naming the code); the kits' files are not edited
SUITES = {
    "test_code_conformance": [(tcc.test_conformance, "name"), (tcc.test_facets_and_capabilities, "name"),
                              (tcc.test_option_specs_valid, "name"), (tcc.test_options_offer_agree, "name"),
                              (tcc.test_refusal_strings_stable, "name"),
                              (tcc.test_write_input_refused_writes_nothing, "name")],
    "test_surface_parity": [(tsp.test_surface_parity_fields, "name"), (tsp.test_surface_parity_axes, "name")],
    "test_options_offer": [(too.test_o1_o2_every_complete_selection_of_a_real_code, "code")],
}
def test_contract_suites(request, capsys):
    """Every kit function runs to its end for lammps (none skips: ``write_input`` refuses a refused kind through
    ``offer()`` before PL-B's writer stub, so the B3 check runs too)."""
    calls = {suite: 0 for suite in SUITES}
    _register()
    for suite, functions in SUITES.items():
        for fn, code_param in functions:
            kwargs = {}
            for name in inspect.signature(fn).parameters:
                kwargs[name] = "lammps" if name == code_param else request.getfixturevalue(name)
            fn(**kwargs)
            calls[suite] += 1
    with capsys.disabled():
        print("\ncontract suites for lammps: %s" % calls)
    for suite, functions in SUITES.items():
        assert calls[suite] == len(functions) > 0, (suite, calls)


def test_write_input_refuses_before_the_stub(lammps, tmp_path):
    """B3 for a refused selection: ``write_input`` checks ``offer()`` before PL-B's writer would run."""
    calc = CalculationSpec(method=descriptor("UFF4MOF"), calc_type="SP", code="lammps")
    bad = _two_rf(tcc._cell(3), 0, 1)
    with pytest.raises(RefusedError) as exc:
        lammps.write_input(calc, tmp_path, structure=bad, parent=None, job_name="job")
    assert [r.reason for r in exc.value.refusals] == [caps.rt1("UFF4MOF", n, "Rf") for n in (1, 2)]
    assert list(tmp_path.iterdir()) == []
