"""The nanostructure kinds (BUILDER §15.7): nanotube, nanoribbon, nanowire from bulk, Wulff nanoparticle and
cluster (icosahedron, octahedron, decahedron), built by ASE in ``mace.builder.nano``.

Every kind is inline (``pool=False``, ``ase`` only, BK14) with an inline estimate (BK15); ``nano.tube`` is the
GUI smoke kind (PB-A5a). Guarded (BK3): standard library, ``mace.core`` and ``mace.builder.base`` only; the
target strings resolve when they are called (BK18). Sections, ``advanced``, units and labels are the Builder UX
contract's (BUILDER_UX_AUDIT.md §4.1, UX-BLD1 §1.2): what, then how big, then the details (Advanced).
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec, field

_NANO = "mace.builder.nano:"
_CATEGORY = "Build: Nanostructures"
_LATTICE = Constraints(min=1.0, max=10.0)       # Å, PB-N2 §1.7 (c): a design range, no independent source
_CLUSTER_SIDE = Constraints(min=1, max=50)      # PB-N2 §1.7 (c); the size refusal bounds the result
_ENERGY = Constraints(min=0.01)                 # J/m²: strictly positive (PB-N2 decision 2; e = 0 breaks ASE)
#: ASE's ``graphene_nanoribbon(n, ...)`` (3.25.0) says only "the width of the nanoribbon"; its zigzag ribbon has n
#: zigzag chains, its armchair ribbon 2n dimer lines, so the help names ASE's parameter (UX-BLD1 §1.2, step 0)
RIBBON_WIDTH_HELP = "Unit cells across the ribbon; the readout gives the width in Å"
#: the Wulff facet energies' one sentence: the GUI's hint (the kind's one_of) and the refusal (nano.R_NANO_3)
WULFF_ENERGY = "Enter at least one surface energy"


def _energy(miller: str) -> OptionSpec:
    return OptionSpec(key=f"wulff.e{miller}", type="float", default=None, units="J/m²", scope="builder",
                      constraints=_ENERGY, check_fn=_NANO + "check_wulff_energies", section="surface_energies",
                      label=f"Facet {{{miller}}}",
                      help=f"Relative energy of the {{{miller}}} facets; empty leaves the family out (give at least "
                           "one)")


KINDS = (
    BuilderKind(
        id="nano.tube", title="Nanotube", group="nano", fn=_NANO + "tube", estimate=_NANO + "tube_estimate",
        accepts=(), produces=(1,), components=("ase",), pool=False, seeded=False, replay="exact",
        placement=Placement(_CATEGORY, order=10, when="always", menu_title="Nanotube…"),
        params=(
            OptionSpec(key="tube.element", type="elements", default=("C",), scope="builder", section="structure",
                       constraints=Constraints(max_items=1), label="Element", help="The element of the tube"),
            OptionSpec(key="tube.kind", type="choice", default="armchair", choices=("armchair", "zigzag", "chiral"),
                       choice_labels=("Armchair (n, n)", "Zigzag (n, 0)", "Chiral (n, m)"), scope="builder",
                       section="structure", label="Type", help="Armchair uses m = n, zigzag m = 0, chiral the m given"),
            OptionSpec(key="tube.n", type="int", default=6, scope="builder", constraints=Constraints(min=1, max=50),
                       section="structure", label="n", help="n of the chiral vector (n, m)"),
            OptionSpec(key="tube.m", type="int", default=0, scope="builder", constraints=Constraints(min=0, max=50),
                       visible_when=field("tube.kind").eq("chiral"), check_fn=_NANO + "check_tube_cell",
                       section="structure", label="m", help="m of the chiral vector (n, m)"),
            OptionSpec(key="tube.length", type="int", default=1, units="unit cells", scope="builder",
                       constraints=Constraints(min=1, max=100), section="size", label="Length",
                       help="Unit cells along the tube axis"),
            OptionSpec(key="tube.bond", type="float", default=1.42, units="Å", scope="builder",
                       constraints=Constraints(min=0.5, max=4.0), section="structure", advanced=True,
                       label="Bond length", help="Distance between neighboring atoms"),
        ),
    ),
    BuilderKind(
        id="nano.ribbon", title="Nanoribbon", group="nano", fn=_NANO + "ribbon", estimate=_NANO + "ribbon_estimate",
        accepts=(), produces=(1,), components=("ase",), pool=False, seeded=False, replay="exact",
        placement=Placement(_CATEGORY, order=20, when="always", menu_title="Nanoribbon…"),
        params=(
            OptionSpec(key="ribbon.edge", type="choice", default="zigzag", choices=("zigzag", "armchair"),
                       choice_labels=("Zigzag", "Armchair"), scope="builder", section="structure", label="Edge",
                       help="The shape of the ribbon's edges"),
            OptionSpec(key="ribbon.width", type="int", default=3, units=None, scope="builder",
                       constraints=Constraints(min=1, max=50), section="size", label="Width",
                       help=RIBBON_WIDTH_HELP),
            OptionSpec(key="ribbon.length", type="int", default=1, units="unit cells", scope="builder",
                       constraints=Constraints(min=1, max=100), section="size", label="Length",
                       help="Unit cells along the ribbon axis"),
            OptionSpec(key="ribbon.saturated", type="bool", default=False, scope="builder", section="structure",
                       label="Hydrogen-terminated edges", help="Put a hydrogen atom on each edge carbon"),
        ),
    ),
    BuilderKind(
        id="nano.wire", title="Nanowire from bulk", group="nano", fn=_NANO + "wire", estimate=_NANO + "wire_estimate",
        accepts=(3,), produces=(1,), components=("ase",), pool=False, seeded=False, replay="exact",
        placement=Placement(_CATEGORY, order=30, when="structure", menu_title="Nanowire from Bulk…"),
        params=(
            OptionSpec(key="wire.direction", type="triple_i", default=(0, 0, 1), scope="builder", section="shape",
                       check_fn=_NANO + "check_wire_direction", label="Axis [u v w]",
                       help="The wire axis along u a + v b + w c of the source cell: three whole numbers "
                            "within ±12, not all zero"),
            OptionSpec(key="wire.radius", type="float", default=8.0, units="Å", scope="builder", section="shape",
                       constraints=Constraints(min=2.0, max=50.0), label="Radius",
                       help="Atoms within this distance of the axis are kept"),
            OptionSpec(key="wire.length", type="int", default=1, units="axis periods", scope="builder",
                       constraints=Constraints(min=1, max=50), section="size", label="Length",
                       help="Repeats of the axis period"),
        ),
    ),
    BuilderKind(
        id="nano.wulff", title="Wulff nanoparticle", group="nano", fn=_NANO + "wulff", estimate=_NANO + "wulff_estimate",
        accepts=(), produces=(0,), components=("ase",), pool=False, seeded=False, replay="exact",
        placement=Placement(_CATEGORY, order=40, when="always", menu_title="Wulff Nanoparticle…"),
        params=(
            OptionSpec(key="wulff.element", type="elements", default=None, required=True, scope="builder",
                       section="structure", constraints=Constraints(max_items=1), label="Element",
                       help="The element of the particle"),
            # the long names are the segments' titles (labels.BUILDER_CHOICE_TITLES)
            OptionSpec(key="wulff.structure", type="choice", default="fcc", choices=("fcc", "bcc", "sc"),
                       choice_labels=("fcc", "bcc", "sc"), scope="builder", section="structure", label="Lattice",
                       help="The crystal lattice the particle is cut from"),
            _energy("100"), _energy("110"), _energy("111"),
            OptionSpec(key="wulff.size", type="int", default=100, units="atoms", scope="builder",
                       constraints=Constraints(min=10, max=20000), section="size", label="Target size",
                       help="Atoms aimed at; the particle has the closest complete shape"),
            OptionSpec(key="wulff.lattice", type="float", default=None, units="Å", scope="builder",
                       constraints=_LATTICE, section="structure", advanced=True, label="Lattice constant",
                       help="Empty uses ASE's reference value for the element"),
        ),
        one_of=((("wulff.e100", "wulff.e110", "wulff.e111"), WULFF_ENERGY),),
    ),
    BuilderKind(
        id="nano.cluster", title="Cluster (icosahedron, octahedron, decahedron)", group="nano",
        fn=_NANO + "cluster", estimate=_NANO + "cluster_estimate",
        accepts=(), produces=(0,), components=("ase",), pool=False, seeded=False, replay="exact",
        placement=Placement(_CATEGORY, order=50, when="always", menu_title="Cluster…"),
        params=(
            OptionSpec(key="cluster.element", type="elements", default=None, required=True, scope="builder",
                       section="structure", constraints=Constraints(max_items=1), label="Element",
                       help="The element of the cluster"),
            OptionSpec(key="cluster.shape", type="choice", default="icosahedron",
                       choices=("icosahedron", "octahedron", "decahedron"),
                       choice_labels=("Icosahedron", "Octahedron", "Decahedron"), scope="builder",
                       section="structure", label="Shape",
                       help="ASE's icosahedral, (truncated) octahedral or Marks decahedral cluster"),
            OptionSpec(key="cluster.shells", type="int", default=3, scope="builder",
                       constraints=Constraints(min=1, max=20), visible_when=field("cluster.shape").eq("icosahedron"),
                       section="size", label="Shells", help="Closed shells around the central atom"),
            OptionSpec(key="cluster.length", type="int", default=5, units="atoms", scope="builder",
                       constraints=_CLUSTER_SIDE, visible_when=field("cluster.shape").eq("octahedron"),
                       section="size", label="Edge length", help="Atoms on an edge of the complete octahedron"),
            OptionSpec(key="cluster.cutoff", type="int", default=0, units="layers", scope="builder",
                       constraints=Constraints(min=0, max=24), visible_when=field("cluster.shape").eq("octahedron"),
                       check_fn=_NANO + "check_cluster_cutoff", section="size", label="Corner cut",
                       help="Layers cut at each corner: 0 to (edge length - 1) / 2"),
            OptionSpec(key="cluster.p", type="int", default=3, units="atoms", scope="builder",
                       constraints=_CLUSTER_SIDE, visible_when=field("cluster.shape").eq("decahedron"),
                       section="size", label="Facet width p",
                       help="Atoms on the (100) facets across the five-fold axis"),
            OptionSpec(key="cluster.q", type="int", default=2, units="atoms", scope="builder",
                       constraints=_CLUSTER_SIDE, visible_when=field("cluster.shape").eq("decahedron"),
                       section="size", label="Height q", help="Atoms on the (100) facets along the five-fold axis"),
            OptionSpec(key="cluster.r", type="int", default=0, units="layers", scope="builder",
                       constraints=Constraints(min=0, max=50), visible_when=field("cluster.shape").eq("decahedron"),
                       section="size", advanced=True, label="Re-entrance r",
                       help="Depth of the Marks re-entrance at the corners"),
            OptionSpec(key="cluster.lattice", type="float", default=None, units="Å", scope="builder",
                       constraints=_LATTICE, section="structure", advanced=True, label="Lattice constant",
                       help="Empty uses ASE's reference value for an fcc element"),
        ),
    ),
)
