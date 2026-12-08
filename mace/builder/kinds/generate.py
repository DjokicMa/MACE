"""The generate kinds (BUILDER §15.6): random symmetric crystals, layers, rods and clusters and random molecular
crystals with PyXtal, and generated crystals with MatterGen.

PyXtal (MIT) and pymatgen are imported in the process that runs the kind (the GUI's pool worker or ``mace build``,
never the GUI process: BUILDER_LICENSES "What the verdicts change" 4); MatterGen (MIT code and weights) runs in its
own environment, made once by ``mace build setup mattergen`` (``SETUP``), on the GPU of ``deps.gpu_device()``. All
three enumerate (a run of ``<p>.count`` structures is a job) and are seeded: candidate j draws its own seed from
``random.Random(seed)`` (BK59). PyXtal's candidates are replayed within ``PYXTAL_TOL``; MatterGen's are ``stored``
(a GPU sample is not reproducible bit for bit). The functions live in ``mace.builder.generate``. Guarded (BK3):
standard library, ``mace.core``, ``mace.builder.base`` and the frameworks' ``OVERLAP_LIMIT`` only; the targets
resolve when called (BK18).
"""
from mace.builder.base import BuilderKind, Placement
from mace.builder.kinds.frameworks import OVERLAP_LIMIT
from mace.core.options import Constraints, OptionSpec, field

#: BK107: PyXtal replay tolerance, Å (a design constant, as PORMAKE_TOL)
PYXTAL_TOL = 0.1

_GEN = "mace.builder.generate:"
_CATEGORY = "Build: Generate"
#: PyXtal: S. Fredericks et al., Comput. Phys. Commun. 261, 107810 (2021) (its README's citation)
_PYXTAL_DOI = "10.1016/j.cpc.2020.107810"
#: MatterGen: C. Zeni et al., Nature (2025) (its README's citation and the Hugging Face card)
_MATTERGEN_DOI = "10.1038/s41586-025-08628-5"
_COMMON = dict(group="generate", accepts=(), enumerates=True, seeded=True, pool=True, calling="structure",
               panel=None)


def _overlap(prefix):
    # R456-D-5: every PyXtal candidate passes F456-58's rule (``fragments.overlap``) or is drawn again
    return OptionSpec(key=prefix + ".overlap", type="float", default=OVERLAP_LIMIT, scope="builder",
                      constraints=Constraints(min=0.0, max=1.0, step=0.05), label="Overlap limit", advanced=True,
                      help="A candidate with two atoms closer than this times the sum of their bond radii is drawn "
                           "again (0 turns the check off)")


def _count(prefix, what):
    return OptionSpec(key=prefix + ".count", type="int", default=10, scope="builder",
                      constraints=Constraints(min=1), check_fn=_GEN + "check_count", label="Structures",
                      help=f"How many {what} to make (at most Maximum candidates)")


KINDS = (
    BuilderKind(
        id="generate.pyxtal", title="Random symmetric crystals (PyXtal)", fn=_GEN + "pyxtal",
        estimate=_GEN + "estimate", produces=(3, 2, 1, 0), components=("pyxtal", "pymatgen"),
        replay="tolerance", replay_tol=PYXTAL_TOL, citations=(_PYXTAL_DOI,),
        placement=Placement(_CATEGORY, order=10, when="always", menu_title="Random Symmetric Crystals (PyXtal)…"),
        **_COMMON,
        params=(
            OptionSpec(key="pyxtal.dim", type="choice", default=3, choices=(3, 2, 1, 0),
                       choice_labels=("3D crystal", "2D layer", "1D rod", "0D cluster"), scope="builder",
                       label="Periodicity",
                       help="A crystal (space group), a layer (layer group), a rod (rod group) or a cluster "
                            "(point group)"),
            OptionSpec(key="pyxtal.group", type="int", default=None, required=True, scope="builder",
                       constraints=Constraints(min=1), check_fn=_GEN + "check_group", label="Group",
                       help="The group's number: 1-230 (3D), 1-80 (2D layer groups), 1-75 (1D rod groups), 1-56 "
                            "(0D point groups as PyXtal numbers them)"),
            OptionSpec(key="pyxtal.species", type="element_map", default=None, required=True, scope="builder",
                       constraints=Constraints(min=1), check_fn=_GEN + "check_species", label="Composition",
                       help="The atoms of each element in the cell (Na=4, Cl=4)"),
            OptionSpec(key="pyxtal.volume_factor", type="float", default=1.1, scope="builder",
                       constraints=Constraints(min=0.5, max=3.0), label="Volume factor", advanced=True,
                       help="The cell volume is this factor times the atoms' estimated volume (PyXtal's factor)"),
            OptionSpec(key="pyxtal.thickness", type="float", default=None, units="Å", scope="builder",
                       constraints=Constraints(min=3.0), visible_when=field("pyxtal.dim").eq(2),
                       label="Layer thickness", advanced=True,
                       help="The layer's extent along its non-periodic axis (PyXtal takes at least 3 Å)"),
            _overlap("pyxtal"),
            _count("pyxtal", "structures"),
        ),
    ),
    BuilderKind(
        id="generate.pyxtal_molecular", title="Random molecular crystals (PyXtal)", fn=_GEN + "pyxtal_molecular",
        estimate=_GEN + "molecular_estimate", produces=(3,), components=("pyxtal", "pymatgen", "rdkit"),
        replay="tolerance", replay_tol=PYXTAL_TOL, citations=(_PYXTAL_DOI,),
        placement=Placement(_CATEGORY, order=20, when="always", menu_title="Random Molecular Crystals (PyXtal)…"),
        **_COMMON,
        params=(
            OptionSpec(key="molxtal.smiles", type="text", default=None, required=True, scope="builder",
                       constraints=Constraints(max_length=2000, syntax="smiles"), label="SMILES",
                       help="The molecule, or its components separated by dots (each placed Z times)"),
            OptionSpec(key="molxtal.z", type="int", default=None, required=True, scope="builder",
                       constraints=Constraints(min=1), label="Molecules per cell (Z)",
                       help="How many of each molecule the cell holds"),
            OptionSpec(key="molxtal.group", type="int", default=None, required=True, scope="builder",
                       constraints=Constraints(min=1, max=230), label="Space group",
                       help="The space group's number, 1-230"),
            _overlap("molxtal"),
            _count("molxtal", "crystals"),
        ),
    ),
    BuilderKind(
        id="generate.mattergen", title="Generated crystals (MatterGen)", fn=_GEN + "mattergen",
        estimate=_GEN + "mattergen_estimate", variant_fn=_GEN + "variant", produces=(3,), components=("mattergen",),
        gpu=True,
        replay="stored", citations=(_MATTERGEN_DOI,),
        placement=Placement(_CATEGORY, order=30, when="always", menu_title="Generated Crystals (MatterGen)…"),
        **_COMMON,
        params=(
            OptionSpec(key="mattergen.condition", type="choice", default="none", choices=("none", "chemical_system"),
                       choice_labels=("None", "Chemical system"), scope="builder", label="Condition",
                       help="Any crystal (the base model) or crystals of the chosen elements (the chemical-system "
                            "model)"),
            OptionSpec(key="mattergen.elements", type="elements", default=None, required=True, scope="builder",
                       constraints=Constraints(min_items=1),
                       visible_when=field("mattergen.condition").eq("chemical_system"), label="Elements",
                       help="The chemical system, Li O for Li-O"),
            OptionSpec(key="mattergen.guidance", type="float", default=2.0, scope="builder",
                       constraints=Constraints(min=0.0, max=10.0),
                       visible_when=field("mattergen.condition").eq("chemical_system"), label="Guidance factor",
                       advanced=True,
                       help="Higher keeps closer to the condition, at the cost of variety (0 ignores it)"),
            _count("mattergen", "structures"),
        ),
    ),
)

#: BK25: ``mace build setup mattergen`` and the GUI's Set up make the MatterGen environment
SETUP = {"mattergen": "mace.builder.envs:setup_mattergen"}
