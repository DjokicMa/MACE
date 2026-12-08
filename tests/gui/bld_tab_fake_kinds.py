"""Fake Builder kinds for the Build tab's tests (PB-A5b §2 (A) 9, (D)): PB-A5a's dialog fakes
(``bld_dialog_fake_kinds.KINDS`` and ``SETUP``, re-exported unchanged) plus a kind with one required ``file``
field and a kind placed on a selected Database material (``placement.when == "material"``), since the only
real ``file`` kind needs RDKit and no real ``material`` kind exists yet.

Loaded by a real ``mace gui`` child process when ``MACE_GUI_TEST_HOOKS=1`` and
``MACE_GUI_TEST_BUILDER_KINDS=bld_tab_fake_kinds`` are set and ``tests/gui`` is on ``PYTHONPATH``
(``mace.gui.builder_routes.registry`` names one module). Module level: ``mace.core`` and
``mace.builder.base`` only, as a kinds module. Results are known by construction (two H atoms).
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import OptionSpec

import bld_dialog_fake_kinds as A5a

CATEGORY = A5a.CATEGORY

_FILE = OptionSpec(key="dlgfile.input", type="file", default=None, required=True, scope="builder",
                   label="Input file", help="A file in the served folder")

KINDS = A5a.KINDS + (
    BuilderKind(id="test.dlgfile", title="Fake build from a file", group="molecule", fn="bld_fake_kinds:molecule",
                estimate="bld_fake_kinds:size_two", produces=(0,), params=(_FILE,),
                placement=Placement(category=CATEGORY, order=60, when="always")),
    BuilderKind(id="test.dlgmaterial", title="Fake build from a material", group="molecule",
                fn="bld_fake_kinds:molecule", estimate="bld_fake_kinds:size_two", produces=(0,),
                placement=Placement(category=CATEGORY, order=70, when="material")),
)

SETUP = A5a.SETUP
