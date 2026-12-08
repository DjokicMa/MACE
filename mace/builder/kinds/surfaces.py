"""The surface kinds (BUILDER §15.7, PB-N1a): ``surface.interface``, a second 2D layer lattice-matched to the open one
(pymatgen's ZSL match) and strained onto it, and ``surface.adsorbate``, a molecule placed on an ontop, bridge or hollow
site that pymatgen's ``AdsorbateSiteFinder`` finds; both built in ``mace.builder.surfaces``.

pymatgen (MIT) and RDKit (BSD-3-Clause) are optional packages the user installs; neither is inline-safe, so both kinds
are pool kinds (BK14) and import them only inside ``deps.require`` when they run (BK82). Guarded (BK3): standard
library, ``mace.core`` and ``mace.builder`` only; the target strings resolve when they are called (BK18). Sections,
``advanced``, units and labels follow the Builder UX contract (BUILDER_UX_AUDIT.md §4.0) as the twisted bilayer's
do: the layers first, then the matching limits and the match; the molecule, then where it goes.
"""
from mace.builder.base import BuilderKind, Placement
from mace.builder.kinds.molecule import EMBED_TOL
from mace.core.options import Constraints, OptionSpec

_SURF = "mace.builder.surfaces:"
_CATEGORY = "Build: Surfaces"
#: the four limits of pymatgen's ZSLGenerator, its own defaults (``ZSLGenerator.__init__``: max_area=400,
#: max_length_tol=0.03, max_angle_tol=0.01, max_area_ratio_tol=0.09, read on pymatgen 2025.4.24 and 2026.10.24);
#: adjustable (decision 58)
MAX_AREA = 400.0
MAX_STRAIN = 0.03
MAX_ANGLE_STRAIN = 0.01
MAX_AREA_RATIO = 0.09
#: Å: the film's lowest atoms above the substrate's highest, a stated design value (the contract's 3.0; 1-10 Å)
GAP_A = 3.0
#: Å: the bonded atom above the surface, pymatgen's own ``find_adsorption_sites(distance=2.0)`` default
HEIGHT_A = 2.0
_IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))

KINDS = (
    BuilderKind(
        id="surface.interface", title="Interface (lattice matched)", group="surfaces", fn=_SURF + "interface",
        estimate=None, accepts=(2,), produces=(2,), components=("pymatgen",), pool=True, seeded=False,
        replay="exact",
        placement=Placement(_CATEGORY, order=10, when="structure", menu_title="Interface (Lattice Matched)…"),
        params=(
            OptionSpec(key="interface.film", type="file", default=None, required=True, scope="builder",
                       section="layers", check_fn=_SURF + "check_film", label="Film layer",
                       help="A 2D structure file for the layer put on top; it is strained onto this structure, "
                            "which keeps its lattice"),
            OptionSpec(key="interface.gap", type="float", default=GAP_A, units="Å", scope="builder",
                       constraints=Constraints(min=1.0, max=10.0), section="layers", label="Gap",
                       help="From the substrate's highest atoms to the film's lowest atoms"),
            OptionSpec(key="interface.max_area", type="float", default=MAX_AREA, units="Å²", scope="builder",
                       constraints=Constraints(min=1.0, max=10000.0), section="matching", label="Area limit",
                       help="The largest supercell area the match search tries (pymatgen's max_area)"),
            OptionSpec(key="interface.max_strain", type="float", default=MAX_STRAIN, scope="builder",
                       constraints=Constraints(min=0.0, max=0.2), section="matching",
                       label="Strain limit (fraction)",
                       help="The largest change of a supercell vector's length, as a fraction (0.03 = 3 %; "
                            "pymatgen's max_length_tol)"),
            OptionSpec(key="interface.max_angle_strain", type="float", default=MAX_ANGLE_STRAIN, scope="builder",
                       constraints=Constraints(min=0.0, max=0.2), section="matching", advanced=True,
                       label="Angle strain limit (fraction)",
                       help="The largest relative change of the angle between the two supercell vectors, as a "
                            "fraction (0.01 = 1 %; pymatgen's max_angle_tol)"),
            OptionSpec(key="interface.max_area_ratio", type="float", default=MAX_AREA_RATIO, scope="builder",
                       constraints=Constraints(min=0.01, max=0.5), section="matching", advanced=True,
                       label="Area ratio limit",
                       help="How far the two layers' cell area ratio may be from a ratio of whole cell counts "
                            "(pymatgen's max_area_ratio_tol)"),
            OptionSpec(key="interface.match", type="int", default=1, scope="builder",
                       constraints=Constraints(min=1), section="matching", label="Match",
                       help="Which match to build, counted from 1: the smallest supercell first, then the "
                            "smallest strain"),
        ),
    ),
    BuilderKind(
        id="surface.adsorbate", title="Adsorbate on a surface", group="surfaces", fn=_SURF + "adsorbate",
        estimate=_SURF + "adsorbate_estimate", accepts=(2,), produces=(2,), components=("pymatgen",),
        pool=True, seeded=True, replay="tolerance", replay_tol=EMBED_TOL,
        placement=Placement(_CATEGORY, order=20, when="structure", menu_title="Adsorbate on a Surface…"),
        params=(
            OptionSpec(key="adsorbate.molecule", type="text", default=None, required=True, scope="builder",
                       constraints=Constraints(max_length=2000, syntax="smiles"), section="molecule",
                       label="Adsorbate (SMILES)",
                       help="One atom ([H], O) or a molecule as SMILES; its first heavy atom (else its first "
                            "atom) binds to the site"),
            OptionSpec(key="adsorbate.hydrogens", type="bool", default=False, scope="builder", section="molecule",
                       advanced=True, label="Add hydrogens",
                       help="Add the SMILES' implicit hydrogens; off places the atoms as written (O is one "
                            "oxygen atom, O[H] a hydroxyl, [H]O[H] water)"),
            OptionSpec(key="adsorbate.forcefield", type="choice", default="uff", choices=("mmff", "uff", "none"),
                       choice_labels=("MMFF94", "UFF", "None"), scope="builder", section="molecule",
                       advanced=True, label="Force field",
                       help="RDKit's force-field clean-up after the embedding; MMFF refuses a molecule it has no "
                            "parameters for, UFF skips it"),
            OptionSpec(key="adsorbate.site", type="choice", default="ontop", choices=("ontop", "bridge", "hollow"),
                       choice_labels=("On top", "Bridge", "Hollow"), scope="builder", section="placement",
                       label="Site",
                       help="On top of a surface atom, between two, or between three, as pymatgen's site "
                            "finder lists them"),
            OptionSpec(key="adsorbate.index", type="int", default=1, scope="builder", constraints=Constraints(min=1),
                       section="placement", label="Site number",
                       help="Which site of that type, counted from 1 in the site finder's order"),
            OptionSpec(key="adsorbate.height", type="float", default=HEIGHT_A, units="Å", scope="builder",
                       constraints=Constraints(min=0.5, max=6.0), section="placement", label="Height",
                       help="The bonded atom above the surface atoms of the site"),
            OptionSpec(key="adsorbate.supercell", type="matrix3i", default=_IDENTITY, scope="builder",
                       section="placement", check_fn=_SURF + "check_supercell", label="Surface supercell matrix",
                       help="The layer's supercell the one molecule sits on, in-plane only (the identity for "
                            "none)"),
        ),
    ),
)
