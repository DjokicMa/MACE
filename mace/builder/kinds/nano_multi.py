"""The multi-element nanostructure kinds: a particle carved from any crystal, a tube rolled from any 2D sheet, a
composition set on a particle, wire or tube (random alloy, core-shell, Janus, ordered layers, by shell, picked atoms)
and the enumeration of the ordered arrangements of two or three elements over its shells, built in
``mace.builder.nano_multi``.

They follow PB-N2's five kinds in Build: Nanostructures (orders 60-90): build the shape (single element, or carved or
rolled from a compound), then set who sits where. ``nano.compose`` takes a particle, wire or tube only: a 3D alloy or
ordering is the substitution enumeration's (Build: Enumerate), a 2D one the slab of such a crystal. Guarded (BK3):
standard library, ``mace.core`` and ``mace.builder.base`` only; the target strings resolve when they are called
(BK18). Sections, ``advanced``, units and labels follow the Builder UX contract (BUILDER_UX_AUDIT.md §4.1): what,
then how big, then the details (Advanced).
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec, all_, field

_NM = "mace.builder.nano_multi:"
_CATEGORY = "Build: Nanostructures"
_COMPONENTS = ("ase", "spglib")
_TOLERANCE = Constraints(min=0.001, max=1.0)       # Å: a shell's or plane's distance tolerance (a design range)
#: the help of the rolling vector: which basis (n, m) are on, so the armchair and zigzag cases read the same in any
#: cell (the sheet's cell itself may hold the 120° pair)
ROLL_HELP = ("The rolling vector n a + m b; on a hexagonal sheet the standard chiral indices ((n, n) armchair, (n, 0) "
             "zigzag), on any other sheet its own a and b")


def _mode(*values):
    return field("compose.mode").in_(*values) if len(values) > 1 else field("compose.mode").eq(values[0])


def _tolerance(prefix: str, what: str) -> OptionSpec:
    return OptionSpec(key=f"{prefix}.tolerance", type="float", default=0.05, units="Å", scope="builder",
                      constraints=_TOLERANCE, section="shells" if prefix == "orderings" else "composition",
                      advanced=True, label="Shell tolerance",
                      help=f"Two atoms are in one {what} when their distances agree within this")


KINDS = (
    BuilderKind(
        id="nano.carve", title="Nanoparticle from a crystal", group="nano", fn=_NM + "carve",
        estimate=_NM + "carve_estimate", accepts=(3,), produces=(0,), components=_COMPONENTS, pool=False,
        seeded=False, replay="exact",
        placement=Placement(_CATEGORY, order=60, when="structure", menu_title="Nanoparticle from Crystal…"),
        params=(
            OptionSpec(key="carve.shape", type="choice", default="sphere", choices=("sphere", "facets"),
                       choice_labels=("Sphere", "Faceted"), scope="builder", section="shape", label="Shape",
                       help="A sphere around the center, or the polyhedron the facet planes enclose"),
            OptionSpec(key="carve.radius", type="float", default=8.0, units="Å", scope="builder",
                       constraints=Constraints(min=2.0, max=100.0), visible_when=field("carve.shape").eq("sphere"),
                       section="shape", label="Radius", help="Atoms within this distance of the center are kept"),
            OptionSpec(key="carve.facets", type="text", default=None, required=True, scope="builder",
                       visible_when=field("carve.shape").eq("facets"), check_fn=_NM + "check_facets",
                       section="shape", label="Facets",
                       help="Each facet as h k l: its distance from the center in Å, separated by semicolons "
                            "(1 0 0: 8; 1 1 1: 7)"),
            OptionSpec(key="carve.symmetric", type="bool", default=True, scope="builder",
                       visible_when=field("carve.shape").eq("facets"), section="shape", label="Whole forms",
                       help="Each facet stands for its whole form {hkl} under the crystal's point group"),
            OptionSpec(key="carve.center", type="choice", default="atom", choices=("atom", "cell", "position"),
                       choice_labels=("Atom", "Cell center", "Position"), scope="builder", section="center",
                       label="Center",
                       help="The particle's center: an atom, the cell's center or a position you give"),
            OptionSpec(key="carve.site", type="atoms", default=None, scope="builder",
                       constraints=Constraints(max_items=1), visible_when=field("carve.center").eq("atom"),
                       section="center", label="Center atom", help="The atom at the particle's center"),
            OptionSpec(key="carve.position", type="vec3f", default=None, required=True, scope="builder",
                       visible_when=field("carve.center").eq("position"), section="center", label="Position",
                       help="The center in fractional coordinates of the crystal's cell"),
            OptionSpec(key="carve.stoichiometric", type="bool", default=False, scope="builder",
                       section="treatment", label="Keep the crystal's composition",
                       help="Removes the fewest outermost atoms that make the ratio differ from the crystal's"),
            OptionSpec(key="carve.min_neighbors", type="int", default=0, scope="builder",
                       constraints=Constraints(min=0, max=6), section="treatment", advanced=True,
                       label="Fewest neighbors",
                       help="Surface atoms with fewer bonded neighbors are removed, again until none is left; "
                            "0 keeps all"),
        ),
    ),
    BuilderKind(
        id="nano.roll", title="Nanotube from a 2D sheet", group="nano", fn=_NM + "roll",
        estimate=_NM + "roll_estimate", accepts=(2,), produces=(1,), components=_COMPONENTS, pool=False,
        seeded=False, replay="exact",
        placement=Placement(_CATEGORY, order=70, when="structure", menu_title="Nanotube from Sheet…"),
        params=(
            OptionSpec(key="roll.n", type="int", default=10, scope="builder",
                       constraints=Constraints(min=-100, max=100), section="structure", label="n", help=ROLL_HELP),
            OptionSpec(key="roll.m", type="int", default=0, scope="builder",
                       constraints=Constraints(min=-100, max=100), check_fn=_NM + "check_roll", section="structure",
                       label="m", help=ROLL_HELP),
            OptionSpec(key="roll.inside", type="choice", default="bottom", choices=("bottom", "top"),
                       choice_labels=("Bottom face inside", "Top face inside"), scope="builder",
                       section="structure", label="Inside",
                       help="Which face of the sheet (-z or +z) faces the tube's axis"),
            OptionSpec(key="roll.length", type="int", default=1, units="tube periods", scope="builder",
                       constraints=Constraints(min=1, max=100), section="size", label="Length",
                       help="Repeats of the tube's period along its axis"),
            OptionSpec(key="roll.max_period", type="int", default=50, units="cells", scope="builder",
                       constraints=Constraints(min=1, max=500), section="size", advanced=True,
                       label="Longest period searched",
                       help="The tube's period is the shortest lattice vector perpendicular to (n, m) within this "
                            "many sheet cells"),
        ),
    ),
    BuilderKind(
        id="nano.compose", title="Set composition", group="nano", fn=_NM + "compose",
        estimate=_NM + "compose_estimate", accepts=(0, 1), produces=(0, 1), components=_COMPONENTS, pool=False,
        seeded=True, replay="exact", panel="builder_compose",
        placement=Placement(_CATEGORY, order=80, when="structure",
                            menu_title="Set Composition (Alloy, Core-Shell, Janus)…"),
        params=(
            OptionSpec(key="compose.mode", type="choice", default="random",
                       choices=("random", "core_shell", "janus", "layers", "shells", "atoms"),
                       choice_labels=("Random alloy", "Core-shell", "Janus", "Ordered layers", "By shell",
                                      "Picked atoms"), scope="builder", section="composition", label="Mode",
                       help="How the elements are placed on the structure's atoms"),
            OptionSpec(key="compose.replace", type="elements", default=None, scope="builder",
                       check_fn=_NM + "check_replace", section="composition", label="Replaced elements",
                       help="Which of the structure's elements take part; the others keep their element"),
            OptionSpec(key="compose.ratio", type="str", default=None, required=True, scope="builder",
                       visible_when=_mode("random", "janus"), check_fn=_NM + "check_ratio",
                       section="composition", label="Fractions",
                       help="Each element and its fraction, summing to 1 (Au=0.5, Pd=0.5); the counts are the "
                            "nearest whole numbers"),
            OptionSpec(key="compose.core", type="elements", default=None, required=True, scope="builder",
                       constraints=Constraints(max_items=1), visible_when=_mode("core_shell"),
                       section="composition", label="Core", help="The element of the core"),
            OptionSpec(key="compose.shell", type="elements", default=None, required=True, scope="builder",
                       constraints=Constraints(max_items=1), visible_when=_mode("core_shell"),
                       section="composition", label="Shell", help="The element of the shell"),
            OptionSpec(key="compose.shell_by", type="choice", default="layers", choices=("layers", "thickness"),
                       choice_labels=("Layers", "Thickness"), scope="builder", visible_when=_mode("core_shell"),
                       section="composition", label="Shell by",
                       help="The shell as whole atomic layers from the surface, or as a depth in Å"),
            OptionSpec(key="compose.shell_layers", type="int", default=1, units="layers", scope="builder",
                       constraints=Constraints(min=1, max=50),
                       visible_when=all_(_mode("core_shell"), field("compose.shell_by").eq("layers")),
                       section="composition", label="Shell layers",
                       help="Outer atomic layers (peeled from the surface) given to the shell element"),
            OptionSpec(key="compose.shell_thickness", type="float", default=3.0, units="Å", scope="builder",
                       constraints=Constraints(min=0.5, max=100.0),
                       visible_when=all_(_mode("core_shell"), field("compose.shell_by").eq("thickness")),
                       section="composition", label="Shell thickness",
                       help="Atoms within this depth of the surface (a wire's or tube's outer radius) are the shell"),
            OptionSpec(key="compose.direction", type="vec3f", default=(0.0, 0.0, 1.0), scope="builder",
                       visible_when=_mode("janus", "layers"), section="composition", label="Direction",
                       help="Janus: the normal of the dividing plane through the center; Ordered layers: the "
                            "stacking direction (Cartesian)"),
            OptionSpec(key="compose.sequence", type="str", default=None, required=True, scope="builder",
                       visible_when=_mode("layers"), check_fn=_NM + "check_sequence", section="composition",
                       label="Plane sequence",
                       help="The elements of successive atomic planes along the direction, repeated (Cu Au)"),
            OptionSpec(key="compose.assign", type="text", default=None, required=True, scope="builder",
                       visible_when=_mode("shells"), section="composition", label="Shells",
                       help="Each shell as <shell number>: <element>, separated by semicolons (2: Pd; 4: Pt); the "
                            "shells not named keep their element"),
            OptionSpec(key="compose.atoms", type="atoms", default=None, required=True, scope="builder",
                       constraints=Constraints(min_items=1), visible_when=_mode("atoms"), section="composition",
                       label="Atoms", help="The atoms to change (the selection)"),
            OptionSpec(key="compose.element", type="elements", default=None, required=True, scope="builder",
                       constraints=Constraints(max_items=1), visible_when=_mode("atoms"), section="composition",
                       label="New element", help="The element the picked atoms become"),
            _tolerance("compose", "shell or plane"),
        ),
    ),
    BuilderKind(
        id="nano.orderings", title="Enumerate ordered arrangements", group="nano", fn=_NM + "orderings",
        estimate=_NM + "orderings_estimate", variant_fn=_NM + "ordering", accepts=(0, 1), produces=(0, 1),
        components=_COMPONENTS, pool=True, enumerates=True, seeded=False, replay="exact",
        placement=Placement(_CATEGORY, order=90, when="structure", menu_title="Enumerate Ordered Arrangements…"),
        params=(
            OptionSpec(key="orderings.elements", type="elements", default=None, required=True, scope="builder",
                       constraints=Constraints(min_items=2, max_items=3), section="elements", label="Elements",
                       help="Two or three elements; each shell takes one of them"),
            OptionSpec(key="orderings.replace", type="elements", default=None, scope="builder",
                       check_fn=_NM + "check_replace", section="elements", label="Replaced elements",
                       help="Which of the structure's elements take part; the others keep their element"),
            OptionSpec(key="orderings.fraction_min", type="float", default=0.0, scope="builder",
                       constraints=Constraints(min=0.0, max=1.0), section="elements", label="Lowest fraction",
                       help="Keep the arrangements whose first element's fraction is at least this"),
            OptionSpec(key="orderings.fraction_max", type="float", default=1.0, scope="builder",
                       constraints=Constraints(min=0.0, max=1.0), check_fn=_NM + "check_window",
                       section="elements", label="Highest fraction",
                       help="Keep the arrangements whose first element's fraction is at most this"),
            _tolerance("orderings", "shell"),
        ),
    ),
)
