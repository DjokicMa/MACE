"""The biomolecule kinds (BUILDER §15.9, PB-G1): repair a protein with PDBFixer, protonate it with PDB2PQR and PROPKA,
and trim it to a cluster model around a residue or atoms.

A structure carries residue identity as ``labels`` (PDB atom names) and ``groups`` (``"<chain>:<resName>:<resSeq>
<iCode>"``, BK110): the fetch kinds write them, and a PDB or mmCIF file given as the source is read by
``mace.builder.bio.read_residues`` on every surface. PDBFixer (MIT, with OpenMM's MIT API and CPU platform), PDB2PQR
(BSD-3-Clause) and PROPKA (LGPL-2.1, imported unmodified) are optional packages the user installs; their kinds are
pool kinds (BK14) with no estimate (BK15) and are grayed without them. ``bio.trim`` needs ASE only and runs inline
with a count estimate.

The kinds take a molecule (0D). They also accept 3D in the declaration, because ASE's PDB reader makes a file with a
``CRYST1`` record 3D in the GUI and the Build menu grays a kind by the open document's periodicity; the kinds read
such a file as 0D (``read_residues``) and refuse any other 3D structure with the WRONG_INPUT text. Guarded (BK3):
standard library, ``mace.core`` and ``mace.builder.base`` only; the target strings resolve when they are called
(BK18). Sections, labels and units follow the Builder UX contract (BUILDER_UX_AUDIT.md §4.0).
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec, field

#: BK107 / X1b-19: PDBFixer and PDB2PQR hydrogen placement replay tolerance, Å (a design constant, round 17)
HPLACE_TOL = 0.1
#: the protonation force fields: PDB2PQR 3.8.0's ``--ff`` choices, its default (PARSE) first, then in its own order
#: (``pdb2pqr --help``: "--ff {AMBER,CHARMM,PARSE,TYL06,PEOEPB,SWANSON} The forcefield to use. (default: PARSE)")
FORCEFIELDS = ("PARSE", "AMBER", "CHARMM", "TYL06", "PEOEPB", "SWANSON")

#: shown and recorded with every protonation (BK17): PDB2PQR's own list (``pdb2pqr.main.CITATIONS`` of 3.8.0, "Please
#: cite:" left out) and the two papers PROPKA 3.5.1's description asks to cite ("which you should cite in publications")
PROTONATE_CITATIONS = (
    "Jurrus E, et al.  Improvements to the APBS biomolecular solvation software suite.  Protein Sci 27 112-128 (2018).",
    "Dolinsky TJ, et al.  PDB2PQR: expanding and upgrading automated preparation of biomolecular structures for "
    "molecular simulations. Nucleic Acids Res 35 W522-W525 (2007).",
    "Sondergaard, Chresten R., Mats HM Olsson, Michal Rostkowski, and Jan H. Jensen. \"Improved Treatment of Ligands "
    "and Coupling Effects in Empirical Calculation and Rationalization of pKa Values.\" Journal of Chemical Theory and "
    "Computation 7, no. 7 (2011): 2284-2295.",
    "Olsson, Mats HM, Chresten R. Sondergaard, Michal Rostkowski, and Jan H. Jensen. \"PROPKA3: consistent treatment "
    "of internal and surface residues in empirical pKa predictions.\" Journal of Chemical Theory and Computation 7, "
    "no. 2 (2011): 525-537.",
)

_BIO = "mace.builder.bio:"
_CATEGORY = "Build: Biomolecules"
_COMMON = dict(group="bio", accepts=(0, 3), produces=(0,), calling="structure", panel=None, seeded=False)


def _ph(prefix, what, check=None):
    return OptionSpec(key=prefix + ".ph", type="float", default=7.0, scope="builder", section=what,
                      constraints=Constraints(min=0.0, max=14.0), check_fn=check, label="pH",
                      help="The pH the protonation states are chosen for")


KINDS = (
    BuilderKind(
        id="bio.repair", title="Repair protein (PDBFixer)", fn=_BIO + "repair", components=("pdbfixer", "openmm"),
        pool=True, replay="tolerance", replay_tol=HPLACE_TOL, estimate=None,
        placement=Placement(_CATEGORY, order=10, when="structure", menu_title="Repair Protein (PDBFixer)…"),
        **_COMMON,
        params=(
            OptionSpec(key="repair.missing_atoms", type="bool", default=True, scope="builder", section="repair",
                       check_fn=_BIO + "check_repair", label="Add missing atoms",
                       help="Add the heavy atoms missing from residues and chain ends"),
            OptionSpec(key="repair.missing_residues", type="bool", default=False, scope="builder", section="repair",
                       label="Rebuild missing residues",
                       help="Rebuild residues missing from the chains; a rebuilt loop is a model, and a structure "
                            "without sequence records has none to rebuild"),
            OptionSpec(key="repair.nonstandard", type="bool", default=True, scope="builder", section="repair",
                       label="Replace nonstandard residues",
                       help="Replace modified residues by their standard parents (MSE by MET, ...)"),
            OptionSpec(key="repair.heterogens", type="choice", default="keep", choices=("keep", "keep_water", "remove"),
                       choice_labels=("Keep", "Keep water only", "Remove"), scope="builder", section="repair",
                       label="Heterogens", help="Keep or remove the residues that are not protein or nucleic acid"),
            OptionSpec(key="repair.hydrogens", type="bool", default=True, scope="builder", section="hydrogens",
                       label="Add hydrogens", help="Add the hydrogens missing at the pH below"),
            _ph("repair", "hydrogens"),
        ),
    ),
    BuilderKind(
        id="bio.protonate", title="Protonate (PDB2PQR and PROPKA)", fn=_BIO + "protonate",
        components=("pdb2pqr", "propka"), pool=True, replay="tolerance", replay_tol=HPLACE_TOL, estimate=None,
        citations=PROTONATE_CITATIONS,
        placement=Placement(_CATEGORY, order=20, when="structure", menu_title="Protonate (PDB2PQR and PROPKA)…"),
        **_COMMON,
        params=(
            _ph("protonate", "protonation", _BIO + "check_protonate"),
            OptionSpec(key="protonate.forcefield", type="choice", default=FORCEFIELDS[0], choices=FORCEFIELDS,
                       scope="builder", section="protonation", label="Force field",
                       help="The force field whose charges and radii PDB2PQR assigns (PARSE is PDB2PQR's default)"),
        ),
    ),
    BuilderKind(
        id="bio.trim", title="Trim to a cluster model", fn=_BIO + "trim", components=("ase",), pool=False,
        replay="exact", estimate=_BIO + "trim_estimate",
        placement=Placement(_CATEGORY, order=30, when="structure", menu_title="Trim to a Cluster Model…"),
        **_COMMON,
        params=(
            OptionSpec(key="trim.center", type="choice", default="residue", choices=("residue", "atoms"),
                       choice_labels=("Residue", "Atoms"), scope="builder", section="center",
                       check_fn=_BIO + "check_trim", label="Center",
                       help="Trim around a residue or around atoms"),
            OptionSpec(key="trim.residue", type="dynamic_choice", default=None, required=True, scope="builder",
                       choices_fn=_BIO + "residue_choices",
                       visible_when=field("trim.center").eq("residue"), section="center", label="Residue",
                       help="The residue the model is centered on (chain:name:number)"),
            OptionSpec(key="trim.atoms", type="atoms", default=None, required=True, scope="builder",
                       constraints=Constraints(min_items=1), visible_when=field("trim.center").eq("atoms"),
                       section="center", label="Atoms", help="The atoms the model is centered on (the selection)"),
            OptionSpec(key="trim.radius", type="float", default=6.0, units="Å", scope="builder", section="size",
                       constraints=Constraints(min=1.0, max=30.0), label="Radius",
                       help="Keep what lies within this distance of the center's atoms"),
            OptionSpec(key="trim.whole_residues", type="bool", default=True, scope="builder", section="size",
                       label="Whole residues", help="Keep every atom of a residue that has an atom within the radius"),
            OptionSpec(key="trim.cap", type="choice", default="H", choices=("H", "none"),
                       choice_labels=("Hydrogen", "None"), scope="builder", section="treatment", label="Cap",
                       help="Put a hydrogen on each kept atom that loses a bond, or only cut"),
        ),
    ),
)
