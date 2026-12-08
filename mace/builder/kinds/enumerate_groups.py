"""The functional-group enumeration (BUILDER §15.5): every symmetry-distinct placement of a set of functional groups
on chosen sites of a molecule, chain, slab or crystal, written as a resumable job folder.

``enumerate.groups`` places library groups with ``fragment.attach``'s core (RDKit embeds them, so it is a pool kind,
BK14), finds the base's symmetry with spglib (a molecule's from its coordinates) and estimates the candidate count
with Burnside's lemma before it runs. The functions live in ``mace.builder.enumerate_groups``; a module named
``enumerate`` would, once imported, bind that name in its package's namespace and hide the builtin there. Guarded
(BK3): standard library, ``mace.core`` and ``mace.builder`` only; the targets resolve when they are called (BK18).
"""
from mace.builder.base import BuilderKind, Placement
from mace.builder.kinds.fragments import EMBED_TOL
from mace.core.options import Constraints, OptionSpec

_EN = "mace.builder.enumerate_groups:"
_CATEGORY = "Build: Enumerate"

KINDS = (
    BuilderKind(
        id="enumerate.groups", title="Enumerate functional groups", group="enumerate", fn=_EN + "groups",
        estimate=_EN + "estimate", accepts=(0, 1, 2, 3), produces=(0, 1, 2, 3), components=("rdkit", "ase", "spglib"),
        pool=True, seeded=True, enumerates=True, replay="tolerance", replay_tol=EMBED_TOL, calling="structure",
        panel=None, placement=Placement(_CATEGORY, order=10, when="structure",
                                        menu_title="Enumerate Functional Groups…"),
        params=(
            OptionSpec(key="groups.sites", type="atoms", default=None, required=True, scope="builder",
                       constraints=Constraints(min_items=1), section="sites", label="Atoms",
                       help="The hydrogens (or other atoms) where a group may go (the selection): atom numbers "
                            "from 1, comma-separated"),
            OptionSpec(key="groups.symprec", type="float", default=None, units="Å", scope="builder",
                       constraints=Constraints(min=1e-6, max=0.5), section="sites", advanced=True,
                       label="Symmetry tolerance",
                       help="Two sites are the same when a symmetry operation of the structure maps one onto the "
                            "other within this distance; not set: 0.1 Å for a molecule, 0.001 Å for a periodic "
                            "structure"),
            OptionSpec(key="groups.set", type="str", default=None, required=True, scope="builder",
                       check_fn=_EN + "check_set", section="groups", label="Library groups",
                       help="Groups of MACE's fragment library to place, comma-separated (NH2, OH, F)"),
            OptionSpec(key="groups.max_per_cell", type="int", default=1, scope="builder",
                       constraints=Constraints(min=1, max=12), check_fn=_EN + "check_count", section="groups",
                       label="Most groups",
                       help="Each candidate holds 1 up to this many groups (per cell, or per molecule), each on "
                            "its own site"),
            OptionSpec(key="groups.clean", type="bool", default=True, scope="builder", section="treatment",
                       label="MACE Clean",
                       help="Run MACE's Clean (the spring pre-relaxation, symmetry not kept) once the groups are "
                            "placed"),
        ),
    ),
)
