"""The topology kinds (BUILDER §15.5, PB-S3): the underlying net of a 3D crystal identified against RCSR with
MACE's own simplification (``topology.identify``), or by CrystalNets.jl in the user's own Julia
(``topology.crystalnets``, a separate process; ``deps`` probes only for ``julia``, the package is checked when the
kind runs).

Both are report kinds on a 3D source, pool kinds (``rcsr`` and ``crystalnets`` are not inline-safe, BK14,
X1b-20), deterministic (replay ``exact``: the report is computed again and compared), opened in the
``builder_topology`` panel (BK109), which draws the net over the structure. ``topology.identify`` does not declare
RDKit: RDKit only draws its building units, and without it each unit says it is not drawn (R456-D-3; ``mace analyze
topology`` answers the same question without RDKit). The functions live in ``mace.builder.topoview``. Guarded (BK3): standard library, ``mace.core`` and
``mace.builder.base`` only; the targets resolve when called (BK18).
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec
from mace.builder.kinds.frameworks import PORMAKE_TOL, _blocks, _overlap, _rmsd

_TV = "mace.builder.topoview:"
_CATEGORY = "Build: Frameworks"
_COMMON = dict(group="frameworks", accepts=(3,), produces=(), pool=True, seeded=False, replay="exact",
               estimate=None, calling="structure", panel="builder_topology")


def _params(mode_help: str, tolerance_help: str):
    return (
        OptionSpec(key="topology.mode", type="choice", default="auto", choices=("auto", "atoms", "sbu"),
                   choice_labels=("Automatic", "Building units", "Atoms"),
                   scope="builder", section="net", label="Simplification",
                   help=mode_help),
        OptionSpec(key="topology.tolerance", type="float", default=1.15, scope="builder",
                   constraints=Constraints(min=1.0, max=1.5, step=0.05), section="net", label="Bond tolerance",
                   help=tolerance_help),
    )


# EPINET (PB-EPI): two kinds of their own, opt-in after the dated acknowledgment (``mace build setup epinet``),
# never a choice of a default kind (BK17, BK77); grayed with NEEDS_ACK, then MISSING_ASSET until the nets are
# fetched. ``topology.epinet`` is ``topology.identify``'s report named against EPINET (no building-unit drawings, so
# no RDKit); ``framework.build_epinet`` is ``framework.build`` on an EPINET net (declared here beside the setup hook;
# ``kinds/frameworks.py`` holds the RCSR-topology kinds). The functions live in ``mace.builder.frameworks``.
_FW = "mace.builder.frameworks:"
_EPINET_CITATIONS = ("10.1107/S0108767308040592", "10.1016/j.solidstatesciences.2006.04.001")
_PORMAKE_CITATIONS = ("10.1021/acsami.1c02471", "10.1021/ar800124u", "10.5281/zenodo.3370144")


def _epinet_params():
    return (
        OptionSpec(key="epinet.net", type="str", default=None, required=True, scope="builder",
                   check_fn=_FW + "check_epinet_net", section="topology", label="EPINET net",
                   help="An EPINET net, sqc and its number (sqc1 to sqc14645), as EPINET's pages name it"),
        OptionSpec(key="framework.nodes", type="str", default=None, required=True, scope="builder",
                   check_fn=_FW + "check_epinet_nodes", section="building_blocks", label="Node blocks",
                   help="One PORMAKE block per node type of the net, in its file's order, comma-separated"),
        OptionSpec(key="framework.edges", type="str", default=None, scope="builder",
                   check_fn=_FW + "check_edges", section="building_blocks", label="Edge blocks",
                   help="One block per edge type, comma-separated, none for a bare edge; empty for bare edges"),
        _blocks(), _rmsd(), _overlap(),
        OptionSpec(key="epinet.embedding", type="choice", default="relaxed", choices=("relaxed", "maximal"),
                   choice_labels=("Relaxed", "Maximal"), scope="builder", section="topology", label="Embedding",
                   advanced=True,
                   help="Which of the two embeddings in EPINET's file of the net PORMAKE places the blocks on"),
    )


KINDS = (
    BuilderKind(
        id="topology.identify", title="Identify topology (RCSR)", fn=_TV + "identify",
        components=("rcsr",),
        placement=Placement(_CATEGORY, order=50, when="structure", menu_title="Identify Topology (RCSR)…"),
        citations=("10.1021/ar800124u",), **_COMMON,
        params=_params("Automatic: building units (MOFs) when the structure has metals and carbon, else atoms "
                       "(zeolites, inorganic solids)",
                       "Two atoms are bonded within this multiple of their bond radii"),
    ),
    BuilderKind(
        id="topology.crystalnets", title="Identify topology (CrystalNets.jl)", fn=_TV + "crystalnets",
        components=("crystalnets",),
        placement=Placement(_CATEGORY, order=60, when="structure", menu_title="Identify Topology (CrystalNets.jl)…"),
        citations=("10.21468/SciPostChem.1.2.005",), **_COMMON,
        params=_params("Automatic: CrystalNets.jl finds the building units where it can, else uses the atoms",
                       "Scales CrystalNets.jl's bond cutoff (its own 0.75 at the default 1.15)"),
    ),
    BuilderKind(
        id="topology.epinet", title="Identify topology against EPINET (non-commercial)",
        fn=_FW + "identify_epinet", components=("epinet",),
        placement=Placement(_CATEGORY, order=70, when="structure",
                            menu_title="Identify Topology (EPINET, non-commercial)…"),
        citations=_EPINET_CITATIONS, **_COMMON,
        params=_params("Automatic: building units (MOFs) when the structure has metals and carbon, else atoms "
                       "(zeolites, inorganic solids)",
                       "Two atoms are bonded within this multiple of their bond radii"),
    ),
    BuilderKind(
        id="framework.build_epinet", title="Framework from an EPINET net (non-commercial)",
        fn=_FW + "build_epinet", group="frameworks", accepts=(), produces=(3,), components=("pormake", "epinet"),
        pool=True, seeded=False, replay="tolerance", replay_tol=PORMAKE_TOL, calling="structure", panel=None,
        citations=_PORMAKE_CITATIONS + _EPINET_CITATIONS,
        placement=Placement(_CATEGORY, order=40, when="always",
                            menu_title="Framework from an EPINET Net (non-commercial)…"),
        params=_epinet_params(),
    ),
)

#: BK25 (X1b-04): ``mace build setup epinet`` and the GUI's Set up acknowledge the license and fetch the nets
SETUP = {"epinet": "mace.builder.frameworks:setup_epinet"}
