"""The biomolecule kinds that build from a sequence (BUILDER §15.9, PB-G2): a peptide with PeptideBuilder, a DNA or RNA
helix from MACE's fiber models (``mace/builder/data/fiber/``), and a DNA or RNA helix from the 3DNA ``fiber`` program.

Each result is a molecule with chain, residue and atom names (BK110), so the other bio kinds (repair, protonate, trim)
run on it. PeptideBuilder (MIT) with Biopython (the Biopython License Agreement) are optional packages the user
installs; 3DNA v2.4.9 or later (BSD-3-Clause) is a program the user installs (ruling C4), cited with every result,
and a detected v2.4.8 build (CC-BY-NC-4.0) runs only after the dated academic acknowledgment (``SETUP``: mace build
setup 3dna-nc; F456-146, Marcus's answer 13 "a"), its results tagged. The helix from
MACE's fiber models needs no package and runs inline with an exact count estimate. Guarded (BK3): standard library,
``mace.core`` and ``mace.builder.base`` only; the target strings resolve when they are called (BK18). Sections, labels
and units follow the Builder UX contract (BUILDER_UX_AUDIT.md §4.0).
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec, field

_NUC = "mace.builder.nucleic:"
SETUP = {"3dna-nc": _NUC + "setup_3dna_nc"}
_CATEGORY = "Build: Biomolecules"
_COMMON = dict(group="bio", accepts=(), produces=(0,), calling="structure", panel=None, seeded=False, replay="exact")

#: the references of the fiber models in ``data/fiber/`` (its README; the ``fiber-models`` license row holds the same
#: three) and the file they were transcribed from
FIBER_CITATIONS = (
    "Arnott S, Hukins DWL, Dover SD, Fuller W, Hodgson AR. J Mol Biol 81, 107-122 (1973)",
    "Fuller W, Wilkins MHF, Wilson HR, Hamilton LD, Arnott S. J Mol Biol 12, 60 (1965)",
    "Arnott S, Campbell Smith PJ, Chandrasekaran R. Handbook of Biochemistry and Molecular Biology, 3rd ed., Nucleic "
    "Acids vol. II, 411-422 (CRC Press, 1976)",
    "The fiber-model tables of AmberClassic src/nabc/fd_helix.c (Copyright (c) 2018 David A. Case, BSD-2-Clause)",
)
#: the papers 3DNA asks to be cited (at least one; x3dna.org, "3DNA C source code is available", read 2026-11-16)
DNA3_CITATIONS = (
    "Lu XJ, Olson WK. Nucleic Acids Res 31(17), 5108-5121 (2003)",
    "Lu XJ, Olson WK. Nat Protoc 3(7), 1213-1227 (2008)",
)


def _sequence(prefix, alphabet_help, max_length, check):
    return OptionSpec(key=prefix + ".sequence", type="str", default=None, required=True, scope="builder",
                      constraints=Constraints(max_length=max_length), check_fn=check, section="sequence",
                      label="Sequence", help=alphabet_help)


KINDS = (
    BuilderKind(
        id="bio.peptide", title="Peptide from sequence", fn=_NUC + "peptide", components=("peptidebuilder", "biopython"),
        pool=True, estimate=None,
        placement=Placement(_CATEGORY, order=40, when="always", menu_title="Peptide from a Sequence…"),
        **_COMMON,
        params=(
            _sequence("peptide", "One-letter codes of the 20 standard amino acids, N- to C-terminus (ACDEF...)", 500,
                      _NUC + "check_peptide"),
            OptionSpec(key="peptide.conformation", type="choice", default="extended",
                       choices=("extended", "alpha_helix", "beta_sheet", "custom"),
                       choice_labels=("Extended", "Alpha helix", "Beta sheet", "Custom"), scope="builder",
                       section="conformation", label="Conformation",
                       help="The backbone torsions of every residue: a named conformation or your own"),
            OptionSpec(key="peptide.phi", type="float", default=-120.0, units="°", scope="builder",
                       constraints=Constraints(min=-180.0, max=180.0), visible_when=field("peptide.conformation").eq(
                           "custom"), section="conformation", label="Phi (φ)",
                       help="The backbone torsion C(i-1)-N-CA-C of every residue"),
            OptionSpec(key="peptide.psi", type="float", default=140.0, units="°", scope="builder",
                       constraints=Constraints(min=-180.0, max=180.0), visible_when=field("peptide.conformation").eq(
                           "custom"), section="conformation", label="Psi (ψ)",
                       help="The backbone torsion N-CA-C-N(i+1) of every residue"),
        ),
    ),
    BuilderKind(
        id="bio.nucleic", title="DNA or RNA helix", fn=_NUC + "helix", components=(), pool=False,
        estimate=_NUC + "helix_estimate", citations=FIBER_CITATIONS,
        placement=Placement(_CATEGORY, order=50, when="always", menu_title="DNA or RNA Helix…"),
        **_COMMON,
        params=(
            _sequence("nucleic", "Bases from the 5' end: A, C, G and T for DNA; A, C, G and U for RNA", 200,
                      _NUC + "check_nucleic"),
            OptionSpec(key="nucleic.form", type="choice", default="B-DNA", choices=("B-DNA", "A-DNA", "A-RNA"),
                       choice_labels=("B-DNA", "A-DNA", "A-RNA"), scope="builder", section="helix", label="Form",
                       check_fn=_NUC + "check_nucleic",
                       help="The fiber model the helix is built from (rise, twist and the nucleotide's geometry)"),
            OptionSpec(key="nucleic.double", type="bool", default=True, scope="builder", section="helix",
                       label="Both strands", help="Add the complementary strand, base-paired, as chain B"),
        ),
    ),
    BuilderKind(
        id="bio.nucleic_3dna", title="DNA or RNA helix (3DNA fiber)", fn=_NUC + "fiber_3dna", components=("3dna",),
        pool=True, estimate=None, citations=DNA3_CITATIONS,
        placement=Placement(_CATEGORY, order=60, when="always", menu_title="DNA or RNA Helix (3DNA fiber)…"),
        **_COMMON,
        params=(
            _sequence("fiber", "Bases from the 5' end: A, C, G and T for DNA; A, C, G and U for RNA", 200,
                      _NUC + "check_fiber"),
            OptionSpec(key="fiber.model", type="int", default=4, scope="builder", section="helix", label="Model",
                       constraints=Constraints(min=1, max=56), check_fn=_NUC + "check_fiber",
                       help="The structure's number in 3DNA's fiber list (fiber -h): 1 A-DNA, 4 B-DNA (calf thymus); "
                            "a sequence with U builds 3DNA's RNA duplex (fiber -rna)"),
            OptionSpec(key="fiber.single", type="bool", default=False, scope="builder", section="helix",
                       label="Single strand", help="Only the strand of the sequence, without its partner"),
        ),
    ),
)
