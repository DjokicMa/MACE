"""The framework kinds (BUILDER §15.5): a framework from an RCSR topology and PORMAKE building blocks, an enumeration
of topologies and blocks, and one node or edge type's block swapped in a built framework.

PORMAKE (MIT) runs in its own environment, made once by ``mace build setup pormake`` (``SETUP``); until then the
kinds are grayed with ``deps.MISSING_ENV``'s reason. All three are pool kinds (BK14: ``pormake`` is not inline-safe)
that make 3D structures only (PORMAKE builds 3-periodic nets), deterministic for fixed inputs (PORMAKE draws no
random numbers), replayed within ``PORMAKE_TOL``. The functions live in ``mace.builder.frameworks``. Guarded
(BK3): standard library, ``mace.core`` and ``mace.builder.base`` only; the targets resolve when called (BK18).
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec

#: BK107 / X1b-19: PORMAKE replay tolerance, Å (a design constant, round 17)
PORMAKE_TOL = 0.1
#: the RMSD bound's default, Å: PORMAKE's README, "In general, RMSD < 0.3 is good threshold for the MOF
#: constructions" (PORMAKE 0.2.3; its Locator has no threshold of its own); adjustable 0.01-2 (decision 58)
RMSD_MAX = 0.3
#: F456-58 (round 140 Q5 = a: "refuse a framework whose atoms overlap; adjustable limit"): atoms closer than this
#: times the sum of their bond radii overlap; R-frag-5's tolerance (``fragments.OVERLAP_RULE``, BUILDER §15.4),
#: which this module may not import (BK3); adjustable 0-1, 0 turns the check off (decision 58)
OVERLAP_LIMIT = 0.5

_FW = "mace.builder.frameworks:"
_CATEGORY = "Build: Frameworks"
#: frameworks.CITATIONS (this module may not import it, BK3): PORMAKE, ToBaCCo, CoRE MOF 2019, RCSR
_CITATIONS = ("10.1021/acsami.1c02471", "10.1021/acs.cgd.7b00848", "10.1021/acs.jced.9b00835", "10.1021/ar800124u")
_COMMON = dict(group="frameworks", produces=(3,), components=("pormake",), pool=True, seeded=False,
               replay="tolerance", replay_tol=PORMAKE_TOL, calling="structure", panel=None, citations=_CITATIONS)


def _blocks():
    return OptionSpec(key="framework.blocks", type="refs", default=None, scope="builder", section="building_blocks",
                      label="Your blocks", advanced=True,
                      help="XYZ files with X atoms at the connection points, named user:1, user:2, ... in the lists")


def _rmsd():
    return OptionSpec(key="framework.rmsd_max", type="float", default=RMSD_MAX, units="Å", scope="builder",
                      constraints=Constraints(min=0.01, max=2.0), section="fit", label="Largest RMSD",
                      advanced=True, help="A block fits a node when its connection points match the node's shape "
                                          "within this RMSD")


def _overlap():
    return OptionSpec(key="framework.overlap", type="float", default=OVERLAP_LIMIT, scope="builder",
                      constraints=Constraints(min=0.0, max=1.0, step=0.05), section="fit", label="Overlap limit",
                      advanced=True, help="A framework with two atoms closer than this times the sum of their bond "
                                          "radii is refused (0 turns the check off)")


KINDS = (
    BuilderKind(
        id="framework.build", title="Framework from a topology", fn=_FW + "build",
        accepts=(), placement=Placement(_CATEGORY, order=10, when="always", menu_title="Framework from a Topology…"),
        **_COMMON,
        params=(
            OptionSpec(key="framework.topology", type="dynamic_choice", default=None, required=True,
                       scope="builder", choices_fn=_FW + "topology_choices", section="topology", label="Topology",
                       help="An RCSR net from PORMAKE's library (tbo, pcu, dia, ...)"),
            OptionSpec(key="framework.nodes", type="str", default=None, required=True, scope="builder",
                       check_fn=_FW + "check_nodes", section="building_blocks", label="Node blocks",
                       help="One PORMAKE block per node type, comma-separated (N10, N409)"),
            OptionSpec(key="framework.edges", type="str", default=None, scope="builder",
                       check_fn=_FW + "check_edges", section="building_blocks", label="Edge blocks",
                       help="One block per edge type, comma-separated, none for a bare edge; empty for bare edges"),
            _blocks(), _rmsd(), _overlap(),
        ),
    ),
    BuilderKind(
        id="framework.enumerate", title="Enumerate frameworks", fn=_FW + "enumerate",
        estimate=_FW + "estimate", variant_fn=_FW + "variant", enumerates=True,
        accepts=(), placement=Placement(_CATEGORY, order=20, when="always", menu_title="Enumerate Frameworks…"),
        **_COMMON,
        params=(
            OptionSpec(key="framework.topologies", type="str", default=None, required=True, scope="builder",
                       check_fn=_FW + "check_enumerate", section="topology", label="Topologies",
                       help="RCSR nets from PORMAKE's library, comma-separated"),
            OptionSpec(key="framework.node_set", type="str", default=None, required=True, scope="builder",
                       check_fn=_FW + "check_enumerate", section="building_blocks", label="Node blocks",
                       help="PORMAKE blocks to combine on the nodes, comma-separated; each node type takes the "
                            "blocks whose connection points match it"),
            OptionSpec(key="framework.edge_set", type="str", default=None, scope="builder",
                       check_fn=_FW + "check_edges", section="building_blocks", label="Edge blocks",
                       help="Edge blocks to combine, comma-separated, none for bare edges; empty for bare edges only"),
            _blocks(), _rmsd(), _overlap(),
        ),
    ),
    BuilderKind(
        id="framework.swap_slot", title="Swap a node or linker", fn=_FW + "swap_slot",
        accepts=(3,), placement=Placement(_CATEGORY, order=30, when="structure",
                            menu_title="Swap a Node or Linker…"), **_COMMON,
        params=(
            OptionSpec(key="swap.slot", type="dynamic_choice", default=None, required=True, scope="builder",
                       choices_fn=_FW + "slot_choices", section="building_blocks", label="Node or edge type",
                       help="The node or edge type whose block changes (from the framework's build record)"),
            OptionSpec(key="swap.block", type="str", default=None, required=True, scope="builder",
                       check_fn=_FW + "check_block", section="building_blocks", label="New block",
                       help="A PORMAKE block name, user:<n> for one of your blocks, or none for a bare edge"),
            _blocks(), _rmsd(), _overlap(),
        ),
    ),
)

#: BK25: ``mace build setup pormake`` and the GUI's Set up make the PORMAKE environment
SETUP = {"pormake": "mace.builder.envs:setup_pormake"}
