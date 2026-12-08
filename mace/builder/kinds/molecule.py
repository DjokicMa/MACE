"""The molecule kinds (BUILDER §15.2): a molecule from SMILES or from a molfile or SDF record, re-embed,
perceive bonds and 2D depiction.

RDKit (BSD-3-Clause, an optional dependency the user installs) runs inside ``deps.require`` in
``mace.builder.molecule`` (BK82); without it every kind here is grayed with the missing-package reason.
RDKit is not inline-safe, so each kind is a pool kind (BK14) with no estimate (BK15). ``molecule.sketch``
is PB-S2's (``kinds/sketch.py``). Guarded (BK3): standard library, ``mace.core`` and
``mace.builder.base`` only; the target strings resolve when they are called (BK18).
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec, field

#: BK107 / X1b-19: RDKit embedding and placement replay tolerance, Å (a design constant, round 17)
EMBED_TOL = 0.1

_MOL = "mace.builder.molecule:"
_CATEGORY = "Build: Molecule"
_COMMON = dict(group="molecule", components=("rdkit", "ase"), pool=True, calling="structure", estimate=None)


def _embedding(prefix):
    """The specs every building kind shares (``<p>.hydrogens``, ``<p>.forcefield``, ``<p>.clean``)."""
    return (
        OptionSpec(key=prefix + ".hydrogens", type="bool", default=True, scope="builder", section="embedding",
                   label="Add hydrogens", help="Add explicit hydrogens before the 3D embedding"),
        OptionSpec(key=prefix + ".forcefield", type="choice", default="mmff", choices=("mmff", "uff", "none"),
                   choice_labels=("MMFF94", "UFF", "None"), scope="builder", section="embedding", label="Force field",
                   help="RDKit's force-field clean-up after the embedding; MMFF refuses a molecule it has no "
                        "parameters for"),
        OptionSpec(key=prefix + ".clean", type="bool", default=False, scope="builder", section="embedding",
                   label="MACE Clean",
                   help="Run MACE's Clean (the spring pre-relaxation) after the force field"),
    )


KINDS = (
    BuilderKind(
        id="molecule.from_smiles", title="Molecule from SMILES", fn=_MOL + "from_smiles", accepts=(),
        produces=(0,), seeded=True, replay="tolerance", replay_tol=EMBED_TOL,
        placement=Placement(_CATEGORY, order=10, when="always", menu_title="Molecule from SMILES…"), **_COMMON,
        params=(
            OptionSpec(key="smiles.text", type="text", default=None, required=True, scope="builder", section="input",
                       constraints=Constraints(max_length=2000, syntax="smiles"), label="SMILES",
                       help="The molecule as SMILES; attachment points [*:n] become H placeholders labeled *n"),
        ) + _embedding("smiles"),
    ),
    BuilderKind(
        id="molecule.from_file", title="Molecule from a molfile or SDF", fn=_MOL + "from_file", accepts=(),
        produces=(0,), seeded=True, replay="tolerance", replay_tol=EMBED_TOL,
        placement=Placement(_CATEGORY, order=20, when="always", menu_title="Molecule from Molfile or SDF…"),
        **_COMMON,
        params=(
            OptionSpec(key="file.input", type="file", default=None, required=True, scope="builder", section="input",
                       constraints=Constraints(suffixes=(".mol", ".sdf")), label="File",
                       help="A .mol or .sdf file"),
            OptionSpec(key="file.record", type="int", default=1, scope="builder", constraints=Constraints(min=1),
                       section="input", label="Record", help="The record to read from an SDF file, counted from 1"),
            OptionSpec(key="file.coordinates", type="choice", default="auto", choices=("auto", "keep", "embed"),
                       choice_labels=("Auto", "Keep the file's", "Embed new"), scope="builder", section="input",
                       label="Coordinates",
                       help="Keep the file's coordinates, embed new ones, or keep 3D ones and embed a flat file"),
        ) + _embedding("file"),
    ),
    BuilderKind(
        id="molecule.embed", title="Re-embed molecule", fn=_MOL + "embed", accepts=(0,), produces=(0,),
        seeded=True, replay="tolerance", replay_tol=EMBED_TOL,
        placement=Placement(_CATEGORY, order=30, when="structure", menu_title="Re-embed Molecule…"), **_COMMON,
        params=_embedding("embed") + (
            OptionSpec(key="embed.keep_stereo", type="bool", default=True, scope="builder", section="embedding",
                       label="Keep stereo",
                       help="Keep the stereochemistry of the source geometry in the new embedding"),
        ),
    ),
    BuilderKind(
        id="molecule.perceive", title="Perceive bonds", fn=_MOL + "perceive", accepts=(0,), produces=(0,),
        replay="exact", placement=Placement(_CATEGORY, order=40, when="structure", menu_title="Perceive Bonds…"),
        **_COMMON,
        params=(
            OptionSpec(key="perceive.orders", type="bool", default=True, scope="builder", section="bonds",
                       label="Bond orders", help="Assign bond orders; otherwise every bond is single"),
            OptionSpec(key="perceive.charge", type="int", default=None, units="e", scope="builder", section="bonds",
                       advanced=True, label="Total charge",
                       help="The molecule's total charge for the bond orders; empty uses the structure's charge"),
        ),
    ),
    BuilderKind(
        id="molecule.depict", title="2D depiction and SMILES", fn=_MOL + "depict", accepts=(0,), produces=(),
        replay="exact", placement=Placement(_CATEGORY, order=50, when="structure",
                                            menu_title="2D Depiction and SMILES…"), **_COMMON,
        params=(
            OptionSpec(key="depict.format", type="choice", default="svg", choices=("svg", "smiles", "molfile"),
                       choice_labels=("SVG drawing", "SMILES", "Molfile"), scope="builder", section="output",
                       label="Format", help="A 2D drawing, canonical SMILES or a 2D molfile"),
            OptionSpec(key="depict.size", type="int", default=300, units="px", scope="builder",
                       constraints=Constraints(min=100, max=2000), visible_when=field("depict.format").eq("svg"),
                       section="output", advanced=True, label="Size", help="The drawing's width and height"),
        ),
    ),
)
