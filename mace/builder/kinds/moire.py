"""The twisted bilayer kind (BUILDER §15.7): ``surface.moire``, a 2D layer stacked on a copy of itself or on a second
2D layer of its lattice type, the top one rotated by a commensurate angle MACE lists, built in ``mace.builder.moire``.

Inline (``pool=False``, ``ase`` only, BK14) with an inline estimate (BK15). Guarded (BK3): standard library,
``mace.core`` and ``mace.builder.base`` only; the target strings resolve when they are called (BK18). Sections,
``advanced``, units and labels follow the Builder UX contract (BUILDER_UX_AUDIT.md §4.0): the layers first, then the
two limits of the angle list and the angle. Both limits come before ``moire.angle`` because its list depends on them
(a dynamic choice is checked against the fields before it).
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec

_MOIRE = "mace.builder.moire:"
_CATEGORY = "Build: Surfaces"
#: graphite's layer distance, kept as a stated design value with no independent source cited here (the contract's
#: note); adjustable within 2-10 Å (decision 58)
INTERLAYER_A = 3.35
#: the largest lattice-constant mismatch of two layers, a stated design value (PB-N1b decision 3; graphene on h-BN
#: differs by 1.37 %); adjustable within 0-0.05 (decision 58)
MAX_STRAIN = 0.02

KINDS = (
    BuilderKind(
        id="surface.moire", title="Twisted bilayer (moiré)", group="surfaces", fn=_MOIRE + "moire",
        estimate=_MOIRE + "estimate", accepts=(2,), produces=(2,), components=("ase",), pool=False, seeded=False,
        replay="exact",
        placement=Placement(_CATEGORY, order=30, when="structure", menu_title="Twisted Bilayer (Moiré)…"),
        params=(
            OptionSpec(key="moire.top", type="file", default=None, scope="builder", section="layers",
                       label="Top layer",
                       help="A 2D structure file for the upper layer, of the same lattice type; empty stacks a copy "
                            "of this structure (a homobilayer)"),
            OptionSpec(key="moire.interlayer", type="float", default=INTERLAYER_A, units="Å", scope="builder",
                       constraints=Constraints(min=2.0, max=10.0), section="layers", label="Interlayer distance",
                       help="From the bottom layer's top atoms to the top layer's lowest atoms; 3.35 Å is "
                            "graphite's layer distance, a stated design value"),
            OptionSpec(key="moire.max_atoms", type="int", default=2000, units="atoms", scope="builder",
                       constraints=Constraints(min=2, max=20000), section="twist", label="Atom limit",
                       help="The largest bilayer the angle list offers"),
            OptionSpec(key="moire.max_strain", type="float", default=MAX_STRAIN, scope="builder",
                       constraints=Constraints(min=0.0, max=0.05), section="twist", advanced=True,
                       label="Strain limit (fraction)",
                       help="The largest |a_top − a_bottom| / a_bottom of two layers, as a fraction (0.02 = 2 %); "
                            "the top layer is scaled to the bottom's lattice constant. A stated design value"),
            OptionSpec(key="moire.angle", type="dynamic_choice", default=None, required=True, units="°",
                       scope="builder", choices_fn=_MOIRE + "angle_choices", check_fn=_MOIRE + "check_layers",
                       depends_on=("moire.top", "moire.max_strain", "moire.max_atoms"), section="twist",
                       label="Twist angle",
                       help="The top layer's rotation: a commensurate angle up to the atom limit, the smallest "
                            "bilayer first (its listed value, such as 21.787)"),
        ),
    ),
)
