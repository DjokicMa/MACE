"""The cell kinds (BUILDER §15.1): supercell, slab from bulk, point defect, transform cell, symmetrize.

Today's GUI builders (``mace.builder.cell``, moved there from ``mace/gui/builders.py``) under the
registry: each keeps its function object and its existing surfaces (alias, Build menu actions, MCP tool,
``mace supercell``; BK12) and runs through the arrays adapter (BK20, BK103), so a refusal from the
function itself keeps today's text. Guarded (BK3): standard library, ``mace.core`` and
``mace.builder.base`` only; the target strings resolve when they are called (BK18).
"""
from mace.builder.base import BuilderKind
from mace.core.options import Constraints, OptionSpec, field, not_

_CELL = "mace.builder.cell:"
_SYMPREC = Constraints(min=1e-6, max=0.5)      # Å: mace/gui/editor.py check_symprec's range
_IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))

KINDS = (
    BuilderKind(
        id="cell.supercell", title="Supercell", group="cell", fn=_CELL + "supercell",
        estimate=_CELL + "supercell_estimate", accepts=(1, 2, 3), produces=(1, 2, 3), components=("ase",),
        calling="arrays", pool=False, replay="exact", alias="supercell", action_ids=("build.supercell",),
        mcp_tool="structure_supercell", cli_command="supercell",
        params=(
            OptionSpec(key="supercell.matrix", type="matrix3i", default=None, required=True, scope="builder",
                       label="Supercell matrix",
                       help="New cell vectors as the rows of M times the cell: integers within ±30, a positive "
                            "determinant, 1 along a non-periodic direction"),
        ),
    ),
    BuilderKind(
        id="cell.slab", title="Slab from bulk", group="cell", fn=_CELL + "_slab_arrays",    # slab(), declared 2D
        estimate=_CELL + "slab_estimate", accepts=(3,), produces=(2,), components=("ase",),
        calling="arrays", pool=False, replay="exact", alias="slab", action_ids=("build.slab",),
        mcp_tool="structure_slab",
        params=(
            OptionSpec(key="slab.hkl", type="triple_i", default=(0, 0, 1), scope="builder",
                       label="Miller indices (h k l)",
                       help="The surface plane: three whole numbers within ±12, not all zero"),
            OptionSpec(key="slab.layers", type="int", default=5, scope="builder",
                       constraints=Constraints(min=1, max=200), label="Layers",
                       help="Atomic planes in the slab"),
            OptionSpec(key="slab.termination", type="dynamic_choice", default="0", scope="builder",
                       choices_fn=_CELL + "termination_choices", depends_on=("slab.hkl",), label="Termination",
                       help="The top plane: one choice per kind of atomic plane along (h k l)"),
            OptionSpec(key="slab.symmetric", type="bool", default=False, scope="builder", label="Symmetric slab",
                       help="Add planes until the bottom plane matches the top one"),
        ),
    ),
    BuilderKind(
        id="cell.defect", title="Point defect", group="cell", fn=_CELL + "make_defect",
        estimate=_CELL + "defect_estimate", accepts=(3,), produces=(3,), components=("ase",),
        calling="arrays", pool=False, replay="exact", alias="defect",
        action_ids=("build.defect.vacancy", "build.defect.substitution", "build.defect.interstitial",
                    "build.defect.antisite"),
        params=(
            OptionSpec(key="defect.kind", type="choice", default="vacancy",
                       choices=("vacancy", "substitution", "interstitial", "antisite"),
                       choice_labels=("Vacancy", "Substitution", "Interstitial", "Antisite"), scope="builder",
                       label="Defect type", help="Remove an atom, change its element, add one, or swap one"),
            OptionSpec(key="defect.site", type="atoms", default=None, scope="builder",
                       constraints=Constraints(max_items=1),
                       visible_when=not_(field("defect.kind").eq("interstitial")),
                       check_fn=_CELL + "check_defect_site", label="Site",
                       help="The atom the defect removes or changes"),
            OptionSpec(key="defect.element", type="elements", default=None, scope="builder",
                       constraints=Constraints(max_items=1),
                       visible_when=field("defect.kind").in_("substitution", "antisite", "interstitial"),
                       check_fn=_CELL + "check_defect_element", label="Element",
                       help="The element put on the site, or added"),
            OptionSpec(key="defect.position", type="vec3f", default=None, scope="builder",
                       visible_when=field("defect.kind").eq("interstitial"),
                       check_fn=_CELL + "check_defect_position", label="Position",
                       help="Where the interstitial goes: fractional x y z in the source cell"),
            OptionSpec(key="defect.matrix", type="matrix3i", default=_IDENTITY, scope="builder",
                       label="Defect supercell matrix",
                       help="The supercell the defect sits in, as for a supercell (the identity for none)"),
        ),
    ),
    BuilderKind(
        id="cell.standardize", title="Transform cell", group="cell", fn=_CELL + "standardize",
        estimate=_CELL + "standardize_estimate", accepts=(3, 2), produces=(3, 2), components=("spglib",),
        calling="arrays", pool=False, replay="exact", alias="standardize", action_ids=("build.transform",),
        mcp_tool="structure_standardize",
        params=(
            OptionSpec(key="standardize.kind", type="choice", default="primitive",
                       choices=("primitive", "conventional", "niggli", "setting"),
                       choice_labels=("Primitive", "Conventional", "Niggli-reduced", "Setting or origin"),
                       scope="builder", label="Cell",
                       help="spglib's primitive or conventional standard cell, the Niggli-reduced cell (3D only), "
                            "or another setting, origin or axes of the same space group, which keeps every atom "
                            "where it is (a slab: its layer group's standard setting and origin)"),
            OptionSpec(key="standardize.symprec", type="float", default=0.001, units="Å", scope="builder",
                       constraints=_SYMPREC, visible_when=not_(field("standardize.kind").eq("niggli")),
                       label="Tolerance", help="Symmetry tolerance"),
            OptionSpec(key="standardize.setting", type="dynamic_choice", default="standard", scope="builder",
                       choices_fn=_CELL + "setting_choices", depends_on=("standardize.kind", "standardize.symprec"),
                       visible_when=field("standardize.kind").eq("setting"), label="Setting",
                       help="standard, origin1, origin2, hexagonal, rhombohedral, or spglib's choice code of a "
                            "setting (cab, b2, -a3; a code that starts with - is given as "
                            "--standardize-setting=-cba)"),
        ),
    ),
    # mcp_tool: cell.standardize's tool (kind="symmetrize", BK100), shared as BK24 allows (SHARED_MCP_TOOLS)
    BuilderKind(
        id="cell.symmetrize", title="Symmetrize", group="cell", fn=_CELL + "symmetrize",
        estimate=_CELL + "symmetrize_estimate", accepts=(3,), produces=(3,), components=("spglib",),
        calling="arrays", pool=False, replay="exact", alias="symmetrize", action_ids=("build.symmetrize",),
        mcp_tool="structure_standardize",
        params=(
            OptionSpec(key="symmetrize.symprec", type="float", default=0.001, units="Å", scope="builder",
                       constraints=_SYMPREC, label="Tolerance",
                       help="Symmetry tolerance of the refined (conventional, idealized) cell"),
        ),
    ),
)
