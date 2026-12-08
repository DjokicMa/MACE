"""The packing kinds (BUILDER §15.7): a box of molecules, guests in the pores of a 3D framework, and a solvated
slab, placed by Packmol in ``mace.builder.packing``.

Packmol (MIT, a program on PATH: ``pip install packmol``) and RDKit (BSD-3-Clause) are optional; without either
every kind here is grayed with the missing-component reason. RDKit and Packmol are not inline-safe, so each kind is
a pool kind (BK14) with no estimate (BK15), seeded (Packmol's ``seed`` and the guest's ETKDG seed) and replayed
within ``PACK_TOL``. Guarded (BK3): standard library, ``mace.core`` and ``mace.builder.base`` only; the target
strings resolve when they are called (BK18). Sections follow the Builder UX contract (BUILDER_UX_AUDIT.md §4.0
B2): what, how many, the geometry, then Packmol's tolerance and the seed under Advanced.
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec, field

#: BK107 / X1b-19: Packmol's replay tolerance, Å (a design constant, round 17)
PACK_TOL = 0.5

_PACK = "mace.builder.packing:"
_CATEGORY = "Build: Packing"
_COMMON = dict(group="packing", components=("packmol", "rdkit"), pool=True, seeded=True, replay="tolerance",
               replay_tol=PACK_TOL, calling="structure", estimate=None)
_SMILES = Constraints(max_length=2000, syntax="smiles")
_COUNT = Constraints(min=1, max=100000)
_DENSITY = Constraints(min=0.01, max=25.0)
#: ``mace.analysis.porosity.PROBES`` (kinetic diameters, Breck 1974), in its order; this guarded module does not
#: import porosity (numpy), so the names are listed here and the area test compares them with PROBES
PROBES = ("He", "H2", "H2O", "CO2", "Ar", "N2", "CH4")
PROBE_LABELS = ("He (2.60 Å)", "H₂ (2.89 Å)", "H₂O (2.65 Å)", "CO₂ (3.30 Å)", "Ar (3.40 Å)", "N₂ (3.64 Å)",
                "CH₄ (3.80 Å)")


def _guest(prefix, section, label, help_text, default=None):
    return OptionSpec(key=prefix + ".guest", type="text", default=default, required=default is None,
                      scope="builder", section=section, constraints=_SMILES, label=label, help=help_text)


def _tolerance(prefix, section):
    return OptionSpec(key=prefix + ".tolerance", type="float", default=2.0, units="Å", scope="builder",
                      constraints=Constraints(min=1.0, max=4.0), section=section, advanced=True, label="Tolerance",
                      help="Packmol's smallest distance between atoms of different molecules")


KINDS = (
    BuilderKind(
        id="pack.box", title="Box of molecules", fn=_PACK + "box", accepts=(), produces=(3,),
        placement=Placement(_CATEGORY, order=10, when="always", menu_title="Box of Molecules…"), **_COMMON,
        params=(
            _guest("box", "molecule", "SMILES",
                   "The molecule to pack; RDKit embeds one conformer and Packmol places copies of it"),
            OptionSpec(key="box.amount_by", type="choice", default="count", choices=("count", "density"),
                       choice_labels=("Count", "Density"), scope="builder", section="amount", label="Amount by",
                       help="A number of molecules, or the number a density gives for the box"),
            OptionSpec(key="box.count", type="int", default=10, units="molecules", scope="builder",
                       constraints=_COUNT, visible_when=field("box.amount_by").eq("count"), section="amount",
                       label="Count", help="How many copies to place"),
            OptionSpec(key="box.density", type="float", default=1.0, units="g/cm³", scope="builder",
                       constraints=_DENSITY, visible_when=field("box.amount_by").eq("density"), section="amount",
                       label="Density", help="The count is this density times the box volume over the molar mass"),
            OptionSpec(key="box.size", type="vec3f", default=(20.0, 20.0, 20.0), units="Å", scope="builder",
                       constraints=Constraints(min=5.0, max=200.0), section="box", label="Box size",
                       help="Edge lengths a b c of the orthorhombic, periodic box"),
            _tolerance("box", "box"),
        ),
    ),
    BuilderKind(
        id="pack.pore", title="Guests in pores", fn=_PACK + "pore", accepts=(3,), produces=(3,),
        placement=Placement(_CATEGORY, order=20, when="structure", menu_title="Guests in Pores…"), **_COMMON,
        params=(
            _guest("pore", "guest", "SMILES",
                   "The guest molecule; RDKit embeds one conformer and Packmol places copies of it"),
            OptionSpec(key="pore.amount_by", type="choice", default="count", choices=("count", "per_cell"),
                       choice_labels=("Count", "Per cell"), scope="builder", section="amount", label="Amount by",
                       help="Guests in the structure, or per unit cell of it (the open structure is one cell)"),
            OptionSpec(key="pore.count", type="int", default=10, units="molecules", scope="builder",
                       constraints=_COUNT, section="amount", label="Count", help="How many guests to place"),
            OptionSpec(key="pore.probe", type="choice", default="N2", choices=PROBES, choice_labels=PROBE_LABELS,
                       scope="builder", section="pores", label="Probe",
                       help="Guests go where this probe's center can reach from the open channels (kinetic "
                            "diameter); closed pockets stay empty"),
            _tolerance("pore", "pores"),
        ),
    ),
    BuilderKind(
        id="pack.solvate_slab", title="Solvated slab", fn=_PACK + "solvate_slab", accepts=(2,), produces=(2,),
        placement=Placement(_CATEGORY, order=30, when="structure", menu_title="Solvated Slab…"), **_COMMON,
        params=(
            _guest("solvate", "solvent", "SMILES", "The solvent molecule (water is O)", default="O"),
            OptionSpec(key="solvate.density", type="float", default=1.0, units="g/cm³", scope="builder",
                       constraints=_DENSITY, section="solvent", label="Density",
                       help="The solvent count is this density times the layer volume over the molar mass"),
            OptionSpec(key="solvate.thickness", type="float", default=10.0, units="Å", scope="builder",
                       constraints=Constraints(min=2.0, max=100.0), section="layer", label="Thickness",
                       help="Height of the solvent layer, starting at the tolerance above the top atoms"),
            _tolerance("solvate", "layer"),
        ),
    ),
)
