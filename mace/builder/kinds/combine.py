"""The combine kinds (round 61): ``cell.strain`` (Strain/Deform Cell…: a uniaxial, biaxial or hydrostatic strain in
percent, or a strain matrix, the atoms following the cell), ``merge.insert`` (Merge Structures: a molecule into a pore
of a 3D framework, at the pore's center, a position or beside a selected atom, with an overlap check) and
``merge.stack`` (Stack Structures: a second 2D layer on the open one at a distance and an in-plane offset, refused
beyond a lattice-mismatch limit), built in ``mace.builder.combine``.

One kind per input periodicity, so each is grayed on the wrong document with its reason (BK13). ``cell.strain`` and
``merge.stack`` are inline (``ase`` only, BK14) with an inline estimate (BK15); ``merge.insert`` runs the porosity
analysis, so it is a pool kind with no estimate, seeded for its random orientation. The second structure of a merge
is a file (the ``file`` control), never a database material. Guarded (BK3): standard library, ``mace.core`` and
``mace.builder`` only; the target strings resolve when they are called (BK18). Sections, ``advanced``, units and
labels follow the Builder UX contract (BUILDER_UX_AUDIT.md §4.0): what is done first, then how, then the limits.
"""
from mace.builder.base import BuilderKind, Placement
from mace.builder.kinds.moire import INTERLAYER_A, MAX_STRAIN
from mace.builder.kinds.packing import PROBE_LABELS, PROBES
from mace.core.options import Constraints, OptionSpec, field

_COMB = "mace.builder.combine:"
#: the strain in percent of the three percent modes (decision 58: adjustable; a stated design default)
STRAIN_PERCENT = 1.0
#: Å: the distance from the selected atom to the molecule's center in the "Selected atom" mode (a stated design
#: default, adjustable within 1-10 Å)
INSERT_DISTANCE_A = 3.0
#: the bond rule's factor (``mace.analysis.topology.bonds``: bonded when d < 1.15 × (R_i + R_j)), used as the
#: overlap limit of a guest atom and a host atom
OVERLAP = 1.15

AXES = ("a", "b", "c", "x", "y", "z")
AXIS_LABELS = ("Lattice a", "Lattice b", "Lattice c", "Cartesian x", "Cartesian y", "Cartesian z")
PLANES = ("ab", "bc", "ca", "xy", "yz", "zx")
PLANE_LABELS = ("Lattice ab", "Lattice bc", "Lattice ca", "Cartesian xy", "Cartesian yz", "Cartesian zx")

_MODE = field("strain.mode")
_AT = field("insert.at")

KINDS = (
    BuilderKind(
        id="cell.strain", title="Strain or deform cell", group="cell", fn=_COMB + "strain",
        estimate=_COMB + "strain_estimate", accepts=(1, 2, 3), produces=(1, 2, 3), components=("ase",), pool=False,
        seeded=False, replay="exact", panel="builder_strain",
        placement=Placement("Build", order=40, when="structure", menu_title="Strain/Deform Cell…"),
        params=(
            OptionSpec(key="strain.mode", type="choice", default="uniaxial",
                       choices=("uniaxial", "biaxial", "hydrostatic", "matrix"),
                       choice_labels=("Uniaxial", "Biaxial", "Hydrostatic", "Matrix"), scope="builder",
                       section="strain", label="Mode",
                       help="Along one axis, equally along two, along every periodic axis, or a strain matrix"),
            OptionSpec(key="strain.percent", type="float", default=STRAIN_PERCENT, units="%", scope="builder",
                       constraints=Constraints(min=-50.0, max=100.0), visible_when=_MODE.in_("uniaxial", "biaxial",
                                                                                           "hydrostatic"),
                       section="strain", label="Strain",
                       help="Positive stretches, negative compresses; hydrostatic strains every periodic axis (the "
                            "two in-plane ones of a sheet, the one of a chain)"),
            OptionSpec(key="strain.axis", type="choice", default="a", choices=AXES, choice_labels=AXIS_LABELS,
                       scope="builder", visible_when=_MODE.eq("uniaxial"), section="strain", label="Axis",
                       help="A lattice vector (its length changes, the other vectors stay) or a Cartesian axis"),
            OptionSpec(key="strain.plane", type="choice", default="ab", choices=PLANES, choice_labels=PLANE_LABELS,
                       scope="builder", visible_when=_MODE.eq("biaxial"), section="strain", label="Plane",
                       help="The same strain along both lattice vectors or both Cartesian axes"),
            OptionSpec(key="strain.matrix", type="text", default=None, required=True, units="%", scope="builder",
                       visible_when=_MODE.eq("matrix"), section="strain", label="Strain matrix",
                       help="The strain tensor in percent in Cartesian axes: three lines of three numbers, the "
                            "lines separated by ; (line i, number j is the ij entry); the new cell is the cell "
                            "times (I + the matrix)"),
            OptionSpec(key="strain.atoms", type="choice", default="follow", choices=("follow", "fixed"),
                       choice_labels=("Follow the cell", "Keep positions"), scope="builder", section="atoms",
                       advanced=True, label="Atoms",
                       help="Keep the atoms' fractional coordinates (they follow the cell) or their Cartesian "
                            "positions"),
        ),
    ),
    BuilderKind(
        id="merge.insert", title="Merge: molecule into a pore", group="packing", fn=_COMB + "insert", estimate=None,
        accepts=(3,), produces=(3,), components=("ase",), pool=True, seeded=True, replay="exact",
        placement=Placement("Build: Packing", order=40, when="structure",
                            menu_title="Merge Structures: Molecule into a Pore…"),
        params=(
            OptionSpec(key="insert.molecule", type="file", default=None, required=True, scope="builder",
                       section="molecule", label="Molecule",
                       help="A 0D structure file (XYZ, extended XYZ, Molfile, a CIF of a molecule…); a database "
                            "material is exported to a file first"),
            OptionSpec(key="insert.at", type="choice", default="pore", choices=("pore", "position", "atom"),
                       choice_labels=("Pore center", "Position", "Selected atom"), scope="builder", section="site",
                       label="At",
                       help="The center of a pore the porosity analysis finds, a fractional position, or beside "
                            "an atom of the structure"),
            OptionSpec(key="insert.pore", type="int", default=None, scope="builder", constraints=Constraints(min=1),
                       visible_when=_AT.eq("pore"), section="site", label="Pore",
                       help="The pore by size, 1 the largest: the preview lists the accessible pores with their "
                            "included sphere and center"),
            OptionSpec(key="insert.position", type="vec3f", default=None, required=True, scope="builder",
                       visible_when=_AT.eq("position"), section="site", label="Position (fractional)",
                       help="Where the molecule's center goes, in fractions of the cell vectors"),
            OptionSpec(key="insert.site", type="atoms", default=None, required=True, scope="builder",
                       constraints=Constraints(max_items=1), visible_when=_AT.eq("atom"), section="site",
                       label="Atom",
                       help="The molecule's center goes the distance below away from this atom, toward the nearest "
                            "pore center"),
            OptionSpec(key="insert.distance", type="float", default=INSERT_DISTANCE_A, units="Å", scope="builder",
                       constraints=Constraints(min=1.0, max=10.0), visible_when=_AT.eq("atom"), section="site",
                       label="Distance", help="From the selected atom to the molecule's center; a stated design value"),
            OptionSpec(key="insert.orient", type="choice", default="best", choices=("as_is", "best", "random"),
                       choice_labels=("As in the file", "Best fit", "Random"), scope="builder", section="placement",
                       label="Orientation",
                       help="The file's orientation; the one of a fixed set of 60 with the most room around the "
                            "molecule; or one drawn with the seed"),
            OptionSpec(key="insert.probe", type="choice", default="N2", choices=PROBES, choice_labels=PROBE_LABELS,
                       scope="builder", section="placement", advanced=True, label="Probe",
                       help="The pores are those this probe's center can reach from the open channels (kinetic "
                            "diameter)"),
            OptionSpec(key="insert.overlap", type="float", default=OVERLAP, scope="builder",
                       constraints=Constraints(min=0.5, max=2.0), section="placement", advanced=True,
                       label="Overlap factor",
                       help="A molecule atom closer to an atom of the structure than this times the sum of their "
                            "bond radii is an overlap (1.15 is the bond rule)"),
        ),
    ),
    BuilderKind(
        id="merge.stack", title="Stack two layers", group="surfaces", fn=_COMB + "stack",
        estimate=_COMB + "stack_estimate", accepts=(2,), produces=(2,), components=("ase",), pool=False,
        seeded=False, replay="exact",
        placement=Placement("Build: Surfaces", order=40, when="structure",
                            menu_title="Stack Structures: Two Layers…"),
        params=(
            OptionSpec(key="stack.top", type="file", default=None, scope="builder", section="top_layer",
                       label="Top layer",
                       help="A 2D structure file for the upper layer, in a cell of the same lattice; empty stacks a "
                            "copy of this structure (a homobilayer)"),
            OptionSpec(key="stack.flip", type="bool", default=False, scope="builder", section="top_layer",
                       advanced=True, label="Turn the top layer over",
                       help="Turn the top layer upside down (a half turn about its a axis) before it is stacked"),
            OptionSpec(key="stack.distance", type="float", default=INTERLAYER_A, units="Å", scope="builder",
                       constraints=Constraints(min=2.0, max=10.0), section="stacking", label="Interlayer distance",
                       help="From the bottom layer's top atoms to the top layer's lowest atoms; 3.35 Å is "
                            "graphite's layer distance, a stated design value"),
            OptionSpec(key="stack.shift_a", type="float", default=0.0, scope="builder",
                       constraints=Constraints(min=-1.0, max=1.0), section="stacking", label="Offset a (fraction)",
                       help="The top layer's shift along a, in fractions of the cell: 0, 0 puts it on top (AA); the "
                            "AB stacking of hexagonal layers is 1/3, 1/3 when a and b are 60° apart, 2/3, 1/3 when "
                            "they are 120° apart"),
            OptionSpec(key="stack.shift_b", type="float", default=0.0, scope="builder",
                       constraints=Constraints(min=-1.0, max=1.0), section="stacking", label="Offset b (fraction)",
                       help="The top layer's shift along b, in fractions of the cell"),
            OptionSpec(key="stack.max_strain", type="float", default=MAX_STRAIN, scope="builder",
                       constraints=Constraints(min=0.0, max=0.05), section="lattice_match",
                       label="Strain limit (fraction)",
                       help="The largest mismatch of the two cells' vectors accepted, as a fraction (0.02 = 2 %); "
                            "a larger one is refused. A stated design value"),
            OptionSpec(key="stack.strained", type="choice", default="top", choices=("top", "both", "bottom"),
                       choice_labels=("Top", "Both", "Bottom"), scope="builder", section="lattice_match",
                       label="Strained layer",
                       help="Which layer is strained to the common cell (both: each to the mean cell)"),
        ),
    ),
)
