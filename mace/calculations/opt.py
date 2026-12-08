"""Geometry-optimization options (SPEC §4): the SCF fields, the ``opt.*`` fields of a DFT
optimizer and the ``min.*`` fields of a force-field or MLIP minimization."""

import dataclasses
from typing import Tuple

from mace.calculations.deviations import generic_spec
from mace.calculations.sp import FF_MLIP, SCF_FIELDS, SCF_GATE
from mace.core.options import DefaultRule
from mace.core.options import OptionSpec

CALC_KIND = "OPT"

_SPECS: Tuple[OptionSpec, ...] = SCF_FIELDS + (
    OptionSpec(key="opt.tier", type="choice", choices=("Loose", "Standard", "Tight", "VeryTight"),
               default=DefaultRule(setting="opt.tier"), scope="generic", visible_when=SCF_GATE,
               cli_flag="--opt-tier", label="optimization convergence tier", record=True,
               help=("optimization convergence tier (Loose, Standard, Tight, VeryTight); it moves every tiered "
                     "optimization default")),
    generic_spec("opt.grad_rms_tol", "float", units="eV/Å", visible_when=SCF_GATE),
    generic_spec("opt.disp_rms_tol", "float", units="Å", visible_when=SCF_GATE),
    generic_spec("opt.energy_tol", "float", units="eV", visible_when=SCF_GATE),
    generic_spec("opt.max_steps", "int", visible_when=SCF_GATE),
    generic_spec("opt.cell_relax", "bool", visible_when=SCF_GATE),
    generic_spec("opt.trust_radius_max", "float", units="Å", visible_when=SCF_GATE),
    generic_spec("min.force_tol", "float", units="eV/Å", visible_when=FF_MLIP),
    # LAMMPS's default first (doc min_modify: norm = two), the values unchanged (UX-3 §1)
    dataclasses.replace(generic_spec("min.force_norm", "choice", choices=("two", "max", "inf"), visible_when=FF_MLIP),
                        choice_labels=("Whole-system 2-norm", "Largest atom force", "Largest component")),
    generic_spec("min.max_steps", "int", visible_when=FF_MLIP),
    generic_spec("min.energy_tol", "float", visible_when=FF_MLIP),
    # LAMMPS's minimizers (lammps/capabilities.py MINIMIZERS; a test pins them; UX-3 decision 1)
    dataclasses.replace(generic_spec("min.algorithm", "choice", choices=("cg", "sd"), visible_when=FF_MLIP),
                        choice_labels=("Conjugate gradient (cg)", "Steepest descent (sd)")),
)


def option_specs() -> Tuple[OptionSpec, ...]:
    return _SPECS
