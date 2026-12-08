"""The screening kinds (BUILDER §15.10, §9 BK67-BK73): remove duplicates from an enumeration job (spglib, or
pymatgen's StructureMatcher as its own kind), pre-screen the survivors with one machine-learned potential per
run, and rank them within that one method.

All four are report kinds (``accepts=()``, ``produces=()``) that read a job folder (``job.json``) or a previous
screen's index and write a screen run folder ``<job out>/screen-<hash>/`` beside the job's candidates. The
functions live in ``mace.builder.screen``. Guarded (BK3): standard library, ``mace.core`` and
``mace.builder.base`` only; the target strings resolve when they are called (BK18).
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec

_S = "mace.builder.screen:"
_CATEGORY = "Build: Screen"
_COMMON = dict(group="screen", accepts=(), produces=(), pool=True)
_INPUT = "An enumeration job (its job.json) or the index.jsonl of a previous screen"


def _job(prefix):
    return OptionSpec(key=prefix + ".job", type="file", default=None, required=True, scope="builder",
                      section="input", label="Job or screen", help=_INPUT)


KINDS = (
    BuilderKind(
        id="screen.dedupe", title="Remove duplicates (spglib)", fn=_S + "dedupe", components=("spglib", "ase"),
        placement=Placement(_CATEGORY, order=10, when="always", menu_title="Remove Duplicates (spglib)…"),
        **_COMMON,
        params=(
            _job("dedupe"),
            OptionSpec(key="dedupe.symprec", type="float", default=0.001, units="Å", scope="builder",
                       constraints=Constraints(min=1e-6, max=0.5), section="tolerances", label="Symmetry tolerance",
                       help="spglib's distance tolerance for the space group and Wyckoff positions"),
            OptionSpec(key="dedupe.volume_tol", type="float", default=0.01, scope="builder",
                       constraints=Constraints(min=0.0, max=0.5), section="tolerances", label="Volume tolerance",
                       help="Largest relative difference of the volume per atom (area or length per atom for a "
                            "slab or a chain) between duplicates, as a fraction"),
        ),
    ),
    BuilderKind(
        id="screen.dedupe_matcher", title="Remove duplicates (pymatgen StructureMatcher)", fn=_S + "dedupe_matcher",
        components=("pymatgen", "ase"),
        placement=Placement(_CATEGORY, order=20, when="always",
                            menu_title="Remove Duplicates (pymatgen StructureMatcher)…"),
        **_COMMON,
        params=(
            _job("matcher"),
            # StructureMatcher's own defaults (pymatgen 2026.10.24, pymatgen-core 2026.10.31, __init__)
            OptionSpec(key="matcher.ltol", type="float", default=0.2, scope="builder",
                       constraints=Constraints(min=0.0, max=1.0), section="tolerances", label="Length tolerance",
                       help="StructureMatcher's fractional length tolerance"),
            OptionSpec(key="matcher.stol", type="float", default=0.3, scope="builder",
                       constraints=Constraints(min=0.0, max=1.0), section="tolerances", label="Site tolerance",
                       help="StructureMatcher's site tolerance, a fraction of the average free length per atom"),
            OptionSpec(key="matcher.angle_tol", type="float", default=5.0, units="°", scope="builder",
                       constraints=Constraints(min=0.0, max=30.0), section="tolerances", label="Angle tolerance",
                       help="StructureMatcher's angle tolerance"),
        ),
    ),
    BuilderKind(
        id="screen.mlip", title="MLIP pre-screen", fn=_S + "mlip", components=("ase",), gpu=True, replay="stored",
        on_finish=_S + "on_finish",
        placement=Placement(_CATEGORY, order=30, when="always", menu_title="MLIP Pre-screen…"),
        **_COMMON,
        params=(
            _job("screen"),
            OptionSpec(key="screen.model", type="dynamic_choice", default=None, scope="builder",
                       choices_fn="mace.builder.licenses:model_choices", section="method", label="Model",
                       help="The machine-learned potential of this run (one model per run); empty takes the "
                            "pre-optimization default"),
            OptionSpec(key="screen.step", type="choice", default="OPT", choices=("OPT", "SP"),
                       choice_labels=("Relax (OPT)", "Single point (SP)"), scope="builder", section="method",
                       label="Step", help="Relax each candidate's positions, or compute its energy as it is"),
            OptionSpec(key="screen.relax_cell", type="bool", default=False, scope="builder", section="method",
                       label="Relax the cell", help="Relax the cell as well as the positions"),
            OptionSpec(key="screen.fmax", type="float", default=None, units="eV/Å", scope="builder",
                       constraints=Constraints(min=1e-4, max=1.0), section="convergence", advanced=True,
                       label="Force threshold", help="Largest remaining force; empty takes the model tier's default"),
            OptionSpec(key="screen.steps", type="int", default=None, scope="builder",
                       constraints=Constraints(min=1, max=10000), section="convergence", advanced=True,
                       label="Steps", help="Most relaxation steps per candidate; empty takes the model tier's default"),
            # read by on_finish from the run's record, so the CLI flag, the form row and the MCP property are this one
            OptionSpec(key="screen.save", type="bool", default=True, scope="builder", section="output",
                       label="Save survivors",
                       help="Save each screened candidate into materials.db as a run (the Database explorer's "
                            "Calculations view lists it); No keeps them in the run's index.jsonl only"),
        ),
    ),
    BuilderKind(
        id="screen.rank", title="Rank screened candidates", fn=_S + "rank",
        placement=Placement(_CATEGORY, order=40, when="always", menu_title="Rank Screened Candidates…"),
        **_COMMON,
        params=(
            OptionSpec(key="rank.screen", type="file", default=None, required=True, scope="builder",
                       section="input", label="Screen", help="The index.jsonl of an MLIP pre-screen"),
            OptionSpec(key="rank.by", type="choice", default="mlip_energy_per_atom",
                       choices=("mlip_energy_per_atom", "mlip_volume_change", "mlip_max_force"),
                       choice_labels=("Energy per atom", "Volume change", "Largest force"), scope="builder",
                       section="ranking", label="Rank by",
                       help="Lowest first (the volume change by its size)"),
            OptionSpec(key="rank.top_k", type="int", default=10, scope="builder",
                       constraints=Constraints(min=1, max=10000),
                       section="ranking", label="Keep", help="How many of the best candidates survive"),
        ),
    ),
)
