"""Single-point options (SPEC §4) and the SCF, spin and k-mesh fields the other modules share.

``SCF_FIELDS`` is declared once, here; ``opt``, ``freq``, ``elastic``, ``eos`` and ``qha`` import it.
The fields are hidden for force-field and MLIP method classes: nothing in their written input
changes with an SCF tolerance, the spin setting or a k mesh. Settings whose values are tuples or
mappings (``scf.integral_tol``, ``scf.bipolar_buffer``) and the ``policy`` settings
(``kmesh.density``, ``kmesh.property_mesh``) stay in the table only: they have no override type yet.
"""

from typing import Tuple

from mace.calculations.deviations import generic_spec
from mace.core.options import Constraints, DefaultRule
from mace.core.options import OptionSpec, axis, not_

CALC_KIND = "SP"

# Method classes whose input has no SCF block (CORE CK2; the min.* rows apply to the same classes).
FF_MLIP = axis("method_class").in_("forcefield", "mlip")
SCF_GATE = not_(FF_MLIP)

SCF_FIELDS: Tuple[OptionSpec, ...] = (
    OptionSpec(key="scf.tier", type="choice", choices=("Loose", "Standard", "Tight", "VeryTight"),
               default=DefaultRule(setting="scf.tier"), scope="generic", visible_when=SCF_GATE,
               cli_flag="--scf-tier", label="SCF tolerance tier", record=True,
               help=("SCF tolerance tier (Loose, Standard, Tight, VeryTight); it moves every tiered SCF default. "
                     "A frequency run's SCF tolerances do not follow the tier.")),
    generic_spec("scf.energy_tol", "float", units="eV", visible_when=SCF_GATE),
    generic_spec("scf.max_cycles", "int", visible_when=SCF_GATE),
    generic_spec("scf.mixing_fraction", "float", visible_when=SCF_GATE),
    generic_spec("scf.mixing_method", "str", visible_when=SCF_GATE),
    generic_spec("scf.level_shift", "float", units="eV", visible_when=SCF_GATE),
    generic_spec("scf.smearing", "bool", visible_when=SCF_GATE),
    generic_spec("scf.smearing_width", "float", units="eV", visible_when=SCF_GATE),
    generic_spec("scf.initial_guess", "str", visible_when=SCF_GATE),
    generic_spec("spin.polarized", "bool", visible_when=SCF_GATE),
    generic_spec("spin.lock", "int", visible_when=SCF_GATE),
    generic_spec("spin.initial_moment", "float", visible_when=SCF_GATE),
    OptionSpec(key="kmesh.grid", type="triple_i", default=DefaultRule(setting="kmesh.density"),
               constraints=Constraints(min=1), scope="generic", visible_when=SCF_GATE,
               label="k-point mesh", cli_flag="--k-grid", record=True,
               help="SCF k-point mesh (three counts along the reciprocal axes)"),
    OptionSpec(key="kmesh.spacing", type="float", default=None, constraints=Constraints(min=0),
               check_fn="mace.codes.schema:check_kmesh_spacing", scope="generic", visible_when=SCF_GATE,
               units="1/Å", label="k spacing", cli_flag="--k-spacing", record=True,
               help="largest k-point spacing (2π included); the mesh is computed from it and the cell"),
)

# the tight-SCF follow-ups' cycle floor; ``freq``, ``elastic``, ``eos`` and ``qha`` place it after ``scf.max_cycles``
FOLLOW_UP_SCF_FIELDS: Tuple[OptionSpec, ...] = (generic_spec("scf.max_cycles_floor", "int", visible_when=SCF_GATE),)


def follow_up_scf_fields() -> Tuple[OptionSpec, ...]:
    """``SCF_FIELDS`` with the follow-ups' cycle floor right after ``scf.max_cycles``."""
    i = [s.key for s in SCF_FIELDS].index("scf.max_cycles")
    return SCF_FIELDS[:i + 1] + FOLLOW_UP_SCF_FIELDS + SCF_FIELDS[i + 1:]


_SPECS = SCF_FIELDS


def option_specs() -> Tuple[OptionSpec, ...]:
    return _SPECS
