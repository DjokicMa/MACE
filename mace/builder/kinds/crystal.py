"""The crystal kinds (P5-B PB-C1): ``crystal.build`` (a crystal from a space group, its lattice and the asymmetric
unit, optionally described in a subgroup), ``crystal.positions`` (a report: the group's special positions and, on
request, its subgroups) and ``crystal.reduce`` (a 3D structure described in a subgroup of its space group, in this
cell or in the subgroup's own, or in P1), built in ``mace.builder.crystal``.

Inline (``pool=False``; ``ase`` and ``spglib`` only, BK14) with inline estimates (BK15). Guarded (BK3): standard
library, ``mace.core``, ``mace.builder.base`` and the frameworks' ``OVERLAP_LIMIT`` only; the target strings
resolve when they are called (BK18). The group list is a grouped fixed list (``choice_groups`` by crystal system,
International Tables A), its labels "<number> · <symbol>" are written here as literals so this module imports
nothing heavy; ``tests/test_bld_crystal.py`` pins them equal to ASE's symbols.
"""
from mace.builder.base import BuilderKind, Placement
from mace.builder.kinds.frameworks import OVERLAP_LIMIT
from mace.core.options import Constraints, OptionSpec

_CRY = "mace.builder.crystal:"
_CATEGORY = "Build"
_SYMPREC = Constraints(min=1e-6, max=0.5)      # Å: kinds/cell.py's range (mace/gui/editor.py check_symprec)
_LENGTH = Constraints(min=0.5, max=500.0)
_ANGLE = Constraints(min=5.0, max=175.0)

#: International Tables A's short Hermann-Mauguin symbols of groups 1-230 (setting 1; real subscripts), as
#: ``mace.builder.crystal.hm_symbol`` writes ASE's
SYMBOLS = (
    "P1", "P-1", "P2", "P2₁", "C2", "Pm", "Pc", "Cm", "Cc", "P2/m", "P2₁/m", "C2/m", "P2/c", "P2₁/c", "C2/c", "P222",
    "P222₁", "P2₁2₁2", "P2₁2₁2₁", "C222₁", "C222", "F222", "I222", "I2₁2₁2₁", "Pmm2", "Pmc2₁", "Pcc2", "Pma2",
    "Pca2₁", "Pnc2", "Pmn2₁", "Pba2", "Pna2₁", "Pnn2", "Cmm2", "Cmc2₁", "Ccc2", "Amm2", "Aem2", "Ama2", "Aea2",
    "Fmm2", "Fdd2", "Imm2", "Iba2", "Ima2", "Pmmm", "Pnnn", "Pccm", "Pban", "Pmma", "Pnna", "Pmna", "Pcca", "Pbam",
    "Pccn", "Pbcm", "Pnnm", "Pmmn", "Pbcn", "Pbca", "Pnma", "Cmcm", "Cmce", "Cmmm", "Cccm", "Cmme", "Ccce", "Fmmm",
    "Fddd", "Immm", "Ibam", "Ibca", "Imma", "P4", "P4₁", "P4₂", "P4₃", "I4", "I4₁", "P-4", "I-4", "P4/m", "P4₂/m",
    "P4/n", "P4₂/n", "I4/m", "I4₁/a", "P422", "P42₁2", "P4₁22", "P4₁2₁2", "P4₂22", "P4₂2₁2", "P4₃22", "P4₃2₁2",
    "I422", "I4₁22", "P4mm", "P4bm", "P4₂cm", "P4₂nm", "P4cc", "P4nc", "P4₂mc", "P4₂bc", "I4mm", "I4cm", "I4₁md",
    "I4₁cd", "P-42m", "P-42c", "P-42₁m", "P-42₁c", "P-4m2", "P-4c2", "P-4b2", "P-4n2", "I-4m2", "I-4c2", "I-42m",
    "I-42d", "P4/mmm", "P4/mcc", "P4/nbm", "P4/nnc", "P4/mbm", "P4/mnc", "P4/nmm", "P4/ncc", "P4₂/mmc", "P4₂/mcm",
    "P4₂/nbc", "P4₂/nnm", "P4₂/mbc", "P4₂/mnm", "P4₂/nmc", "P4₂/ncm", "I4/mmm", "I4/mcm", "I4₁/amd", "I4₁/acd",
    "P3", "P3₁", "P3₂", "R3", "P-3", "R-3", "P312", "P321", "P3₁12", "P3₁21", "P3₂12", "P3₂21", "R32", "P3m1",
    "P31m", "P3c1", "P31c", "R3m", "R3c", "P-31m", "P-31c", "P-3m1", "P-3c1", "R-3m", "R-3c", "P6", "P6₁", "P6₅",
    "P6₂", "P6₄", "P6₃", "P-6", "P6/m", "P6₃/m", "P622", "P6₁22", "P6₅22", "P6₂22", "P6₄22", "P6₃22", "P6mm",
    "P6cc", "P6₃cm", "P6₃mc", "P-6m2", "P-6c2", "P-62m", "P-62c", "P6/mmm", "P6/mcc", "P6₃/mcm", "P6₃/mmc", "P23",
    "F23", "I23", "P2₁3", "I2₁3", "Pm-3", "Pn-3", "Fm-3", "Fd-3", "Im-3", "Pa-3", "Ia-3", "P432", "P4₂32", "F432",
    "F4₁32", "I432", "P4₃32", "P4₁32", "I4₁32", "P-43m", "F-43m", "I-43m", "P-43n", "F-43c", "I-43d", "Pm-3m",
    "Pn-3n", "Pm-3n", "Pn-3m", "Fm-3m", "Fm-3c", "Fd-3m", "Fd-3c", "Im-3m", "Ia-3d")
#: International Tables A's crystal systems: (label, first group, last group)
SYSTEMS = (("Triclinic", 1, 2), ("Monoclinic", 3, 15), ("Orthorhombic", 16, 74), ("Tetragonal", 75, 142),
           ("Trigonal", 143, 167), ("Hexagonal", 168, 194), ("Cubic", 195, 230))
GROUPS = tuple(range(1, 231))
GROUP_LABELS = tuple(f"{n} · {SYMBOLS[n - 1]}" for n in GROUPS)
GROUP_GROUPS = tuple((name, tuple(range(lo, hi + 1))) for name, lo, hi in SYSTEMS)

_SETTING_HELP = ("ASE's second setting of a group that has one: origin choice 2, rhombohedral axes, or the other "
                 "unique axis or cell of a monoclinic group")


def _group(key: str, help_: str, *, required: bool, check: str = "check_setting") -> OptionSpec:
    return OptionSpec(key=key, type="choice", default=None, required=required, choices=GROUPS,
                      choice_labels=GROUP_LABELS, choice_groups=GROUP_GROUPS, scope="builder", section="symmetry",
                      label="Space group", check_fn=_CRY + check, help=help_)


def _setting(key: str, label: str = "Setting", section: str = "symmetry") -> OptionSpec:
    return OptionSpec(key=key, type="choice", default=1, choices=(1, 2), choice_labels=("Setting 1", "Setting 2"),
                      scope="builder", section=section, advanced=True, label=label, help=_SETTING_HELP)


def _length(key: str, label: str, help_: str) -> OptionSpec:
    return OptionSpec(key=key, type="float", default=None, units="Å", constraints=_LENGTH, scope="builder",
                      section="lattice", label=label, help=help_)


def _angle(key: str, label: str, help_: str) -> OptionSpec:
    return OptionSpec(key=key, type="float", default=None, units="°", constraints=_ANGLE, scope="builder",
                      section="lattice", label=label, help=help_)


_FIXED = "; left empty where the crystal system fixes it"

KINDS = (
    BuilderKind(
        id="crystal.build", title="Crystal from a space group", group="cell", fn=_CRY + "build",
        estimate=_CRY + "build_estimate", accepts=(), produces=(3,), components=("ase", "spglib"), pool=False,
        replay="exact", panel="builder_crystal",
        placement=Placement(_CATEGORY, order=10, when="always", menu_title="Build Crystal…"),
        params=(
            # its check covers the settings and crystal.as_group (R-cry-5, R-cry-6), named by their fields
            _group("crystal.group", "The crystal's space group (International Tables number); 1 is P1, a plain box",
                   required=True, check="check_group"),
            _setting("crystal.setting"),
            OptionSpec(key="crystal.a", type="float", default=None, required=True, units="Å", constraints=_LENGTH,
                       scope="builder", section="lattice", label="Length a", check_fn=_CRY + "check_lattice",
                       help="The cell's first edge"),
            _length("crystal.b", "Length b", "The cell's second edge" + _FIXED),
            _length("crystal.c", "Length c", "The cell's third edge" + _FIXED),
            _angle("crystal.alpha", "Angle α", "The angle between b and c" + _FIXED),
            _angle("crystal.beta", "Angle β", "The angle between a and c" + _FIXED),
            _angle("crystal.gamma", "Angle γ", "The angle between a and b" + _FIXED),
            OptionSpec(key="crystal.sites", type="text", default=None, required=True,
                       constraints=Constraints(max_length=20000), scope="builder", section="atoms", label="Sites",
                       check_fn=_CRY + "check_sites",
                       help="The asymmetric unit: one site per line (or separated by ;), an element and three "
                            "fractional coordinates of the chosen setting, El x y z; the space group makes the rest"),
            OptionSpec(key="crystal.symprec", type="float", default=0.001, units="Å", constraints=_SYMPREC,
                       scope="builder", section="atoms", advanced=True, label="Merge distance",
                       help="Two sites closer than this are one"),
            # R456-D-4: the built crystal's atoms, F456-58's rule (``fragments.overlap``) and default
            OptionSpec(key="crystal.overlap", type="float", default=OVERLAP_LIMIT, scope="builder",
                       constraints=Constraints(min=0.0, max=1.0, step=0.05), section="atoms", advanced=True,
                       label="Overlap limit",
                       help="A crystal with two atoms closer than this times the sum of their bond radii is refused "
                            "(0 turns the check off)"),
            OptionSpec(key="crystal.as_group", type="int", default=None, constraints=Constraints(min=1, max=230),
                       scope="builder", section="lower_symmetry", label="Describe in subgroup",
                       help="Describe the built crystal in this subgroup of the space group (the first row of that "
                            "number in the group's subgroup list): the same atoms and the subgroup's sites for a "
                            "subgroup in the same cell; a subgroup that needs another cell, origin or axes moves the "
                            "crystal into its standard cell; 1 is P1"),
            OptionSpec(key="crystal.as_pick", type="int", default=1, constraints=Constraints(min=1, max=384),
                       scope="builder", section="lower_symmetry", advanced=True, label="Subgroup row",
                       help="Which row of that number in the subgroup list: 2 is the row whose key ends in .2 (a "
                            "space group can be a subgroup in more than one way)"),
            OptionSpec(key="crystal.as_variant", type="int", default=1, constraints=Constraints(min=1, max=384),
                       scope="builder", section="lower_symmetry", advanced=True, label="Subgroup orientation",
                       help="Which of the row's equivalent orientations (the tetragonal axis along a, b or c of a "
                            "cubic crystal): 1 to the number the row has"),
            _setting("crystal.as_setting", "Subgroup setting", "lower_symmetry"),
        ),
    ),
    BuilderKind(
        id="crystal.positions", title="Special positions of a space group", group="cell", fn=_CRY + "positions",
        estimate=_CRY + "positions_estimate", accepts=(), produces=(), components=("ase", "spglib"), pool=False, replay="exact",
        placement=Placement(_CATEGORY, order=20, when="always", menu_title="Special Positions of a Space Group…"),
        params=(
            _group("crystal.group", "The space group (International Tables number)", required=True),
            _setting("crystal.setting"),
            OptionSpec(key="crystal.subgroups", type="bool", default=False, scope="builder", section="symmetry",
                       label="List subgroups",
                       help="Also list the group's subgroups with their index: those in its own cell and those that "
                            "need another cell, origin or axes (each row says which)"),
        ),
    ),
    BuilderKind(
        id="crystal.reduce", title="Reduce symmetry", group="cell", fn=_CRY + "reduce",
        estimate=_CRY + "reduce_estimate", accepts=(3,), produces=(3,), components=("ase", "spglib"), pool=False,
        replay="exact", panel="builder_reduce",
        placement=Placement(_CATEGORY, order=30, when="structure", menu_title="Reduce Symmetry…"),
        params=(
            OptionSpec(key="reduce.cell", type="choice", default="keep", choices=("keep", "primitive", "conventional"),
                       choice_labels=("This cell", "Primitive", "Conventional"), scope="builder", section="symmetry",
                       label="Cell",
                       help="The cell of the result: this one, or spglib's primitive or conventional standard cell"),
            OptionSpec(key="reduce.repeat", type="matrix3i", default=None, scope="builder", section="symmetry",
                       label="Repeat",
                       help="Repeat the chosen cell before the subgroups are listed, to reach subgroups with a larger "
                            "cell: new cell vectors as the rows of M times the cell, integers within ±30, a positive "
                            "determinant (2 0 0, 0 2 0, 0 0 2 doubles each edge)"),
            OptionSpec(key="reduce.symprec", type="float", default=0.001, units="Å", constraints=_SYMPREC,
                       scope="builder", section="symmetry", advanced=True, label="Tolerance",
                       help="The symmetry tolerance at which the structure's operations are found"),
            OptionSpec(key="reduce.subgroups", type="choice", default="all", choices=("all", "cell"),
                       choice_labels=("All", "In this cell"), scope="builder", section="symmetry", label="Show",
                       help="The subgroups to choose from: every subgroup that contains the chosen cell's "
                            "translations (a row marked new cell, new origin or new axes moves the structure into "
                            "the subgroup's standard cell), or only those that keep this cell. Above 384 symmetry "
                            "operations in the cell only the latter are listed"),
            OptionSpec(key="reduce.group", type="dynamic_choice", default="1", scope="builder", section="symmetry",
                       choices_fn=_CRY + "reduce_choices",
                       depends_on=("reduce.cell", "reduce.repeat", "reduce.symprec", "reduce.subgroups"),
                       check_fn=_CRY + "check_reduce", label="Reduce to",
                       help="A subgroup of the structure's space group in the chosen cell, the group itself first, "
                            "P1 last, named by its row's key: the group number, or 166.2 for a second row of that "
                            "number. The matrix a row that changes the cell reports is spglib's choice, so rebuild "
                            "compares on the same spglib"),
            _setting("reduce.setting"),
            OptionSpec(key="reduce.variant", type="int", default=1, constraints=Constraints(min=1, max=384),
                       scope="builder", section="symmetry", advanced=True, label="Orientation",
                       help="Which of the chosen subgroup's equivalent orientations in this structure (the tetragonal "
                            "axis along a, b or c of a cubic crystal): 1 to the number the row has; the others move "
                            "the structure as a row that changes the cell does"),
        ),
    ),
)
