"""The site enumerations (BUILDER §15.5): every symmetry-distinct substitution or vacancy arrangement on chosen sites
of a crystal (``enumerate.substitute`` with bsym, ``enumerate.enumlib`` with the user's enumlib programs) and a
special quasirandom structure for a chosen composition (``enumerate.sqs`` with icet), each written as a resumable
job folder.

BK105: one kind per external tool, so bsym and enumlib are two kinds with the same parameters. The functions live in
``mace.builder.enumerate_sites``; pymatgen, bsym and icet are imported there inside the functions, so the kinds run
in the pool worker or the ``mace build`` process only (critique 6). Guarded (BK3): standard library, ``mace.core``
and ``mace.builder`` only; the targets resolve when they are called (BK18).
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec

_ES = "mace.builder.enumerate_sites:"
_CATEGORY = "Build: Enumerate"
_IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def _subst_params():
    """The parameters ``enumerate.substitute`` and ``enumerate.enumlib`` share (BUILDER §15.5)."""
    return (
        OptionSpec(key="subst.site", type="dynamic_choice", default=None, required=True, scope="builder",
                   choices_fn=_ES + "site_choices", section="sites", label="Sites to substitute",
                   help="An element, as C (all of its sites), or one symmetry orbit of it, as C@5 (the orbit of "
                        "atom 5)"),
        OptionSpec(key="subst.with", type="elements", default=None, scope="builder", check_fn=_ES + "check_with",
                   section="substitution", label="Replace with",
                   help="The elements that take the chosen sites; each takes the fraction below"),
        OptionSpec(key="subst.vacancy", type="bool", default=False, scope="builder", section="substitution",
                   label="Vacancies",
                   help="Also remove atoms from the chosen sites: the vacancies take the fraction, as each element "
                        "does"),
        OptionSpec(key="subst.fraction", type="float", default=None, required=True, scope="builder",
                   constraints=Constraints(min=0.0, max=1.0), check_fn=_ES + "check_fraction",
                   section="substitution", label="Fraction replaced",
                   help="The share of the chosen sites in the supercell that each element (and the vacancies) "
                        "takes; it must be a whole number of atoms"),
        OptionSpec(key="subst.supercell", type="matrix3i", default=_IDENTITY, scope="builder", section="cell",
                   label="Supercell",
                   help="The cell the sites are counted and arranged in, as new vectors in the old ones "
                        "(the identity keeps the cell)"),
    )


KINDS = (
    BuilderKind(
        id="enumerate.substitute", title="Enumerate substitutions (bsym)", group="enumerate",
        fn=_ES + "substitute", estimate=_ES + "estimate", accepts=(3,), produces=(3,),
        components=("pymatgen", "bsym"), pool=True, seeded=False, enumerates=True, replay="exact",
        calling="structure", panel=None,
        placement=Placement(_CATEGORY, order=20, when="structure", menu_title="Enumerate Substitutions (bsym)…"),
        params=_subst_params(),
    ),
    BuilderKind(
        id="enumerate.enumlib", title="Enumerate orderings (enumlib)", group="enumerate",
        fn=_ES + "enumlib", estimate=_ES + "estimate", accepts=(3,), produces=(3,),
        components=("pymatgen", "enumlib"), pool=True, seeded=False, enumerates=True, replay="exact",
        calling="structure", panel=None,
        placement=Placement(_CATEGORY, order=30, when="structure", menu_title="Enumerate Orderings (enumlib)…"),
        params=_subst_params(),
    ),
    BuilderKind(
        id="enumerate.sqs", title="Special quasirandom structures", group="enumerate",
        fn=_ES + "sqs", estimate=_ES + "sqs_estimate", accepts=(3,), produces=(3,),
        components=("icet", "ase"), pool=True, seeded=True, enumerates=True, replay="stored",
        calling="structure", panel=None,
        placement=Placement(_CATEGORY, order=40, when="structure", menu_title="Special Quasirandom Structures…"),
        params=(
            OptionSpec(key="sqs.composition", type="element_map", default=None, required=True, scope="builder",
                       check_fn=_ES + "check_composition", section="composition", adds_elements=True,
                       constraints=Constraints(min=0.0, max=1.0),
                       label="Fractions",
                       help="Each element's fraction on the mixed sites, adding up to 1, as Cu=0.5, Au=0.5; the mixed "
                            "sites are the structure's sites of these elements"),
            OptionSpec(key="sqs.supercell", type="matrix3i", default=None, required=True, scope="builder",
                       section="cell", label="Supercell",
                       help="The cell of the quasirandom structure, as new vectors in the old ones; each fraction "
                            "must be a whole number of its sites"),
            OptionSpec(key="sqs.cutoffs", type="str", default="6.0", scope="builder", check_fn=_ES + "check_cutoffs",
                       units="Å", section="annealing", advanced=True,
                       label="Cluster cutoffs",
                       help="The pair, triplet, … cluster cutoffs, comma-separated; the correlations inside them "
                            "are matched to the random alloy's"),
            OptionSpec(key="sqs.steps", type="int", default=10000, scope="builder",
                       constraints=Constraints(min=100), units=None, section="annealing", advanced=True,
                       label="Monte Carlo steps",
                       help="The annealing's trial swaps. One seed gives the same structure again on the same "
                            "machine; another processor may give a different structure of the same quality"),
        ),
    ),
)
