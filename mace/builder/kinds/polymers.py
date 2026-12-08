"""The polymer kinds (BUILDER §15.8): a periodic chain (1D, the repeat closed across the cell along x), a capped
oligomer (0D) and a copolymer (0D, or 1D with one sequence period per cell), each from monomer SMILES with two
attachment points, ``[*:1]`` (head) and ``[*:2]`` (tail), with tacticity.

RDKit (BSD-3-Clause, an optional dependency the user installs) runs inside ``deps.require`` in
``mace.builder.polymers`` (BK82); without it every kind here is grayed with the missing-package reason. RDKit is
not inline-safe, so each kind is a pool kind (BK14) with no estimate (BK15). Guarded (BK3): standard library,
``mace.core``, ``mace.builder.base`` and the frameworks' ``OVERLAP_LIMIT`` (one constant for every overlap
limit) only; the target strings resolve when they are called (BK18). Sections, units and labels are the
Builder UX contract's (BUILDER_UX_AUDIT.md §4.0): the monomer, then the chain.
"""
from mace.builder.base import BuilderKind, Placement
from mace.builder.kinds.frameworks import OVERLAP_LIMIT
from mace.core.options import Constraints, OptionSpec, field

#: BK107: the replay tolerance of the RDKit embedding, Å (the molecule kinds' design constant)
EMBED_TOL = 0.1
#: R456-D-1: two atoms three or more bonds apart closer than this times the sum of their van der Waals radii (the
#: CCDC/Bondi table, ``mace.analysis._radii_data.CCDC``) are a clash. Chosen from FIX-P456j step 0's table (RDKit
#: 2026.09.1, seed 7, bond graph pairs three or more bonds apart, images included): the all-trans isotactic
#: chains of reviewer D's R456-D-1 at 0.433-0.456 (polypropylene H…H 0.97 Å = 0.443, PMMA 0.99 Å = 0.456), the
#: sound controls at 0.755 and above (isotactic PVC Cl…Cl 2.64 Å = 0.755, polystyrene C…C 2.64 Å = 0.776;
#: PE, nylon-6, PET, polyacetylene, PTFE 0.82-0.99); 0.6 is the middle of that gap. Adjustable 0-1, 0 turns the
#: check off (decision 58)
CONTACT_LIMIT = 0.6

_POLY = "mace.builder.polymers:"
_CATEGORY = "Build: Polymers"
_COMMON = dict(group="polymers", accepts=(), components=("rdkit", "ase"), pool=True, calling="structure",
               estimate=None, seeded=True, replay="tolerance", replay_tol=EMBED_TOL)
_SMILES = Constraints(max_length=2000, syntax="smiles")
_ATTACH = "with the attachment points [*:1] (head) and [*:2] (tail)"


def _monomer(key: str, label: str, what: str) -> OptionSpec:
    return OptionSpec(key=key, type="text", default=None, required=True, scope="builder", section="monomer",
                      constraints=_SMILES, label=label, help=f"{what} as SMILES {_ATTACH}, for example [*:1]CC[*:2]")


def _tacticity() -> OptionSpec:
    return OptionSpec(key="polymer.tacticity", type="choice", default="isotactic",
                      choices=("isotactic", "syndiotactic", "atactic"),
                      choice_labels=("Isotactic", "Syndiotactic", "Atactic"), scope="builder", section="chain",
                      label="Tacticity",
                      help="The stereocenters of the backbone along the chain: all alike, alternating, or drawn at "
                           "random with the seed; a monomer without one takes only isotactic")


def _overlap() -> OptionSpec:
    return OptionSpec(key="polymer.overlap", type="float", default=OVERLAP_LIMIT, scope="builder",
                      constraints=Constraints(min=0.0, max=1.0, step=0.05), section="chain", label="Overlap limit",
                      help="A chain with two atoms closer than this times the sum of their bond radii is refused "
                           "(0 turns the check off)")


def _contact() -> OptionSpec:
    return OptionSpec(key="polymer.contact", type="float", default=CONTACT_LIMIT, scope="builder",
                      constraints=Constraints(min=0.0, max=1.0, step=0.05), section="chain", label="Contact limit",
                      help="A chain with two atoms three or more bonds apart closer than this times the sum of their "
                           "van der Waals radii is refused (0 turns the check off)")


def _length() -> OptionSpec:
    return OptionSpec(key="polymer.length", type="int", default=10, units="monomers", scope="builder",
                      constraints=Constraints(min=2, max=500), section="chain", label="Length",
                      help="Monomers in the chain")


def _cap(**more) -> OptionSpec:
    return OptionSpec(key="polymer.cap", type="choice", default="H", choices=("H", "CH3"),
                      choice_labels=("H", "CH₃"), scope="builder", section="chain", label="End caps",
                      help="The group that closes each end of the chain: a hydrogen atom or a methyl group", **more)


KINDS = (
    BuilderKind(
        id="polymer.chain", title="Periodic polymer chain", fn=_POLY + "chain", produces=(1,),
        placement=Placement(_CATEGORY, order=10, when="always", menu_title="Periodic Polymer Chain…"), **_COMMON,
        params=(
            _monomer("polymer.monomer", "Monomer", "The repeat unit"),
            OptionSpec(key="polymer.repeats", type="int", default=1, units="monomers per cell", scope="builder",
                       constraints=Constraints(min=1, max=50), section="chain", label="Repeats",
                       help="Monomers in one cell along the chain; the cell is doubled when the chain cannot "
                            "close otherwise"),
            _tacticity(),
            _overlap(), _contact(),
        ),
    ),
    BuilderKind(
        id="polymer.oligomer", title="Oligomer", fn=_POLY + "oligomer", produces=(0,),
        placement=Placement(_CATEGORY, order=20, when="always", menu_title="Oligomer…"), **_COMMON,
        params=(
            _monomer("polymer.monomer", "Monomer", "The repeat unit"),
            _length(),
            _tacticity(),
            _cap(),
            _overlap(), _contact(),
        ),
    ),
    BuilderKind(
        id="polymer.copolymer", title="Copolymer", fn=_POLY + "copolymer", produces=(0, 1),
        placement=Placement(_CATEGORY, order=30, when="always", menu_title="Copolymer…"), **_COMMON,
        params=(
            _monomer("polymer.monomer_a", "Monomer A", "The first repeat unit"),
            _monomer("polymer.monomer_b", "Monomer B", "The second repeat unit"),
            _length(),
            OptionSpec(key="polymer.sequence", type="choice", default="alternating",
                       choices=("alternating", "random", "block"),
                       choice_labels=("Alternating", "Random", "Block"), scope="builder", section="chain",
                       label="Sequence",
                       help="ABAB…, a random order drawn with the seed, or all of A followed by all of B"),
            OptionSpec(key="polymer.fraction_a", type="float", default=0.5, scope="builder",
                       constraints=Constraints(min=0.0, max=1.0),
                       visible_when=field("polymer.sequence").in_("random", "block"), section="chain",
                       label="Fraction of A", help="The share of the monomers that are A, from 0 to 1"),
            _tacticity(),
            OptionSpec(key="polymer.periodic", type="bool", default=False, scope="builder", section="chain",
                       label="Periodic", help="Close the chain across a 1D cell that holds one period of the "
                                              "sequence, instead of capping its ends"),
            _cap(visible_when=field("polymer.periodic").eq(False)),
            _overlap(), _contact(),
        ),
    ),
)
