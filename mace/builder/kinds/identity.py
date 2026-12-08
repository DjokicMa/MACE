"""The hidden test kind ``test.identity`` (BUILDER §15.1; critique 22), declared once.

It is today's GUI test hook (``MACE_GUI_TEST_HOOKS``), shown only with ``include_hidden=True``
(BK28). ``fn`` names the function in ``mace.builder.cell``, where PB-A2 moved it (O3).
"""
from mace.builder.base import BuilderKind
from mace.core.options import Constraints, OptionSpec

KINDS = (
    BuilderKind(
        id="test.identity", title="Identity", group="cell",
        fn="mace.builder.cell:identity",
        accepts=(0, 1, 2, 3), produces=(0, 1, 2, 3),
        calling="arrays", alias="identity", hidden=True,
        params=(
            OptionSpec(key="identity.delay_s", type="float", default=0.0, units="s", scope="builder",
                       constraints=Constraints(min=0.0, max=30.0), label="Delay",
                       help="Seconds to wait, with progress (a test hook)"),
            OptionSpec(key="identity.fake_n", type="int", default=None, scope="builder",
                       constraints=Constraints(min=1), label="Fake atom count",
                       help="The atom count the estimate reports (a test hook)"),
        ),
    ),
)
