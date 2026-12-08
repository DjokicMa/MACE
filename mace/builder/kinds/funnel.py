"""The funnel's hand-off kind (BUILDER §15.10, §9 BK72): send the best-ranked candidates of a screen to a workflow.

``funnel.to_workflow`` is a report kind (``accepts=()``, ``produces=()``) that reads a ranked screen index (the
``index.jsonl`` of Rank Screened Candidates) and writes ``<screen run>/workflow-<hash>/``: the top-K candidates as
CIFs in ``inputs/``, a ``workflow_spec.json`` that ``mace workflow --spec`` runs with its own defaults, and a
``README.txt``. The function lives in ``mace.builder.funnel``. Guarded (BK3): standard library, ``mace.core`` and
``mace.builder.base`` only; the target string resolves when it is called (BK18).

The templates are ``mace workflow``'s (``mace.workflow.common.constants.WORKFLOW_TEMPLATES``, the planner's menu
order first), listed here as literals because this module imports nothing from the workflow; a test keeps them
equal. The default is the template ``mace workflow`` and New Workflow start on (``full_electronic``).
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec

#: (template, its sequence): PLANNER_TEMPLATE_MENU's order, then the other WORKFLOW_TEMPLATES
_TEMPLATES = (
    ("basic_opt", "OPT"), ("opt_sp", "OPT → SP"), ("full_electronic", "OPT → SP → BAND → DOSS"),
    ("double_opt", "OPT → OPT2 → SP"), ("complete", "OPT → SP → BAND → DOSS → FREQ"),
    ("transport_analysis", "OPT → SP → TRANSPORT"), ("charge_analysis", "OPT → SP → CHARGE+POTENTIAL"),
    ("combined_analysis", "OPT → SP → BAND → DOSS → TRANSPORT"), ("opt_sp_freq", "OPT → SP → FREQ"))

KINDS = (
    BuilderKind(
        id="funnel.to_workflow", title="Send top candidates to a workflow", fn="mace.builder.funnel:to_workflow",
        group="screen", accepts=(), produces=(), components=("ase", "spglib"), pool=True,
        placement=Placement("Build: Screen", order=50, when="always",
                            menu_title="Send Top Candidates to a Workflow…"),
        params=(
            OptionSpec(key="funnel.screen", type="file", default=None, required=True, scope="builder",
                       section="input", label="Ranked screen",
                       help="The index.jsonl of Rank Screened Candidates"),
            OptionSpec(key="funnel.top_k", type="int", default=10, scope="builder",
                       constraints=Constraints(min=1, max=10000), section="candidates", label="Candidates",
                       help="How many of the best-ranked candidates go to the workflow"),
            OptionSpec(key="funnel.geometry", type="choice", default="built", choices=("built", "relaxed"),
                       choice_labels=("As built", "MLIP-relaxed"), scope="builder", section="candidates",
                       label="Geometry",
                       help="Each candidate as it was built (the structure saved to the database), or its "
                            "MLIP-relaxed geometry from the pre-screen"),
            OptionSpec(key="funnel.template", type="choice", default="full_electronic",
                       choices=tuple(t for t, _ in _TEMPLATES),
                       choice_labels=tuple(f"{seq} ({t})" for t, seq in _TEMPLATES), scope="builder",
                       section="workflow", label="Template",
                       help="The chain of calculations the workflow runs for each candidate (mace workflow's "
                            "templates); the workflow's own settings apply to every step"),
        ),
    ),
)
