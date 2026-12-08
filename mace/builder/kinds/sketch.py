"""The molecule sketcher (BUILDER §15.2, PB-S2): ``molecule.sketch``, a drawn or pasted molfile (or one line of
SMILES) to a 3D molecule, and the setup of Ketcher, the drawing tool (``SETUP``, BK25).

The kind declares RDKit and ASE only, not ``ketcher`` (K1b-C6): without the drawing tool its panel takes a typed
or pasted molfile or SMILES (RB8), so the kind is never grayed for the 35 MB download. Like every molecule kind
it is a pool kind (BK14) with no estimate (BK15). Guarded (BK3): standard library, ``mace.core`` and
``mace.builder`` declarations only; the target strings resolve when they are called (BK18).
"""
from mace.builder.base import BuilderKind, Placement
from mace.builder.kinds.molecule import _embedding
from mace.core.options import Constraints, OptionSpec

#: BK107 / X1b-19: RDKit embedding replay tolerance, Å (a design constant, round 17)
EMBED_TOL = 0.1
#: the longest sketch text, characters (mace.builder.ketcher.MAX_TEXT, the frame's message cap)
MAX_TEXT = 200_000

KINDS = (
    BuilderKind(
        id="molecule.sketch", title="Sketch a molecule", fn="mace.builder.ketcher:from_sketch", group="molecule",
        accepts=(), produces=(0,), components=("rdkit", "ase"), pool=True, calling="structure", estimate=None,
        seeded=True, replay="tolerance", replay_tol=EMBED_TOL, panel="builder_sketch",
        placement=Placement("Build: Molecule", order=60, when="always", menu_title="Sketch Molecule…"),
        params=(
            OptionSpec(key="sketch.molfile", type="text", default=None, required=True, scope="builder",
                       section="input", constraints=Constraints(max_length=MAX_TEXT, syntax="molfile"),
                       label="Molfile or SMILES",
                       help="The molecule as a molfile (V2000 or V3000; the drawing tool fills it) or one line of "
                            "SMILES; R-group atoms and [*:n] become H placeholders labeled *n"),
        ) + _embedding("sketch"),
    ),
)

SETUP = {"ketcher": "mace.builder.ketcher:setup"}
