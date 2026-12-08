"""Fake Builder kinds for tests/gui/test_bld_dialog_e2e.py (PB-A5a §2 (0)): PB-A4's fakes
(``bld_fake_kinds.KINDS`` and ``SETUP``, re-exported unchanged) plus visible kinds in a "Build: Test"
category, one per path of the generic dialog that no W19 kind takes: a kind on the open structure, a
selection kind with an ``atoms`` parameter, a seeded kind, a report kind (text or SVG) and a kind that
needs a tool environment that is never set up in a test (``pormake``, so it is grayed on every machine).

Loaded by a real ``mace gui`` child process when ``MACE_GUI_TEST_HOOKS=1`` and
``MACE_GUI_TEST_BUILDER_KINDS=bld_dialog_fake_kinds`` are set and ``tests/gui`` is on ``PYTHONPATH``
(``mace.gui.builder_routes.registry``). Module level: the standard library, ``mace.core`` and
``mace.builder.base`` only, as a kinds module. Results are known by construction.
"""
from mace.builder.base import Built, BuilderKind, Estimate, Placement
from mace.core.options import OptionSpec
from mace.core.refusal import Choice

import bld_fake_kinds as A4

_HERE = "bld_dialog_fake_kinds:"
CATEGORY = "Build: Test"
SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12"><rect width="12" height="12"/></svg>'
REPORT_TEXT = "fake report: {n} atoms"


def same(source, values, *, ctx, seed=None):
    """The source unchanged (the kind on the open structure, the selection kind)."""
    return Built(structure=source, summary=f"{source.n_sites} atoms")


def size_of_source(source, values):
    return Estimate(n_atoms=source.n_sites)


def report(source, values, *, ctx, seed=None):
    """A report kind: the source's atom count as text, or a 12 px SVG square."""
    fmt = values.get("dlgreport.format", "text")
    text = SVG if fmt == "svg" else REPORT_TEXT.format(n=source.n_sites)
    return Built(structure=None, report={"format": fmt, "text": text}, summary=f"{fmt} report")


def format_choices(values, ctx):
    return [Choice("text", "Text", True), Choice("svg", "SVG drawing", True)]


_ATOMS = OptionSpec(key="dlgselect.atoms", type="atoms", default=None, scope="builder", label="Atoms",
                    help="The atoms the build acts on (0-based)")
_FORMAT = OptionSpec(key="dlgreport.format", type="dynamic_choice", default="text", scope="builder",
                     choices_fn=_HERE + "format_choices", label="Format", help="Text or an SVG drawing")

KINDS = A4.KINDS + (
    BuilderKind(id="test.dlgsource", title="Fake source build", group="cell", fn=_HERE + "same",
                estimate=_HERE + "size_of_source", accepts=(0, 1, 2, 3), produces=(0, 1, 2, 3),
                placement=Placement(category=CATEGORY, order=10, when="structure")),
    BuilderKind(id="test.dlgselect", title="Fake selection build", group="fragments", fn=_HERE + "same",
                estimate=_HERE + "size_of_source", accepts=(0, 1, 2, 3), produces=(0, 1, 2, 3), params=(_ATOMS,),
                placement=Placement(category=CATEGORY, order=20, when="selection")),
    BuilderKind(id="test.dlgseed", title="Fake seeded molecule", group="molecule", fn="bld_fake_kinds:seeded",
                estimate="bld_fake_kinds:size_three", produces=(0,), seeded=True, replay="stored",
                placement=Placement(category=CATEGORY, order=30, when="always")),
    BuilderKind(id="test.dlgreport", title="Fake depiction", group="molecule", fn=_HERE + "report",
                estimate="bld_fake_kinds:size_zero", accepts=(0, 1, 2, 3), produces=(), params=(_FORMAT,),
                placement=Placement(category=CATEGORY, order=40, when="structure")),
    BuilderKind(id="test.dlgenv", title="Fake framework tool", group="frameworks", fn="bld_fake_kinds:molecule",
                estimate="bld_fake_kinds:size_two", produces=(0,), components=("pormake",), pool=True,
                placement=Placement(category=CATEGORY, order=50, when="always")),
)

SETUP = A4.SETUP
