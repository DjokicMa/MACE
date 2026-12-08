"""Fake Builder kinds for tests/gui/test_bld_preview_e2e.py (UX-BLD2 §2): the dialog fakes
(``bld_dialog_fake_kinds.KINDS`` and ``SETUP``, re-exported unchanged) plus two slow kinds in the "Build: Test"
category, one pool kind and one inline kind, each sleeping ``<kind>.ms`` milliseconds before it returns the
fake H2 molecule with its bond stretched by ``<kind>.stretch`` Å (so two values give two drawings). The pool
kind sleeps 4,000 ms by default, long enough for three edits at the 400 ms pool delay during one run; the
inline kind 1,500 ms. They measure
the preview pane's update rule: the adaptive delay after a slow preview and one running pool preview per dialog.

Loaded by a real ``mace gui`` child process when ``MACE_GUI_TEST_HOOKS=1`` and
``MACE_GUI_TEST_BUILDER_KINDS=bld_preview_fake_kinds`` are set and ``tests/gui`` is on ``PYTHONPATH``.
Module level: the standard library, ``mace.core`` and ``mace.builder.base`` only, as a kinds module.
"""
import threading

from mace.builder.base import Built, BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec
from mace.core.structure import Structure

import bld_dialog_fake_kinds as A5a
import bld_fake_kinds as A4

_HERE = "bld_preview_fake_kinds:"
CATEGORY = A5a.CATEGORY


def slow(source, values, *, ctx, seed=None):
    """Two H atoms after ``<kind>.ms`` ms (a pool worker or the request thread is held that long)."""
    get = lambda end: next((float(v or 0.0) for k, v in values.items() if k.endswith(end)), 0.0)  # noqa: E731
    threading.Event().wait(get(".ms") / 1000.0)
    d = A4.H2_BOND_A + get(".stretch")
    s = Structure.from_cell([1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, d]], None, pbc=(False, False, False))
    return Built(structure=s, summary="H2")


def _params(prefix, ms):
    return (OptionSpec(key=prefix + ".ms", type="int", default=ms, units="ms", scope="builder",
                       constraints=Constraints(min=0, max=20000), label="Delay", help="Milliseconds the build sleeps"),
            OptionSpec(key=prefix + ".stretch", type="float", default=0.0, units="Å", scope="builder",
                       constraints=Constraints(min=0.0, max=5.0), label="Stretch", help="Added to the H-H distance"))


KINDS = A5a.KINDS + (
    # a pool kind: "cod" is outside INLINE_SAFE (BK14), and a data probe is always available (deps._probe)
    BuilderKind(id="test.slowpool", title="Fake slow pool build", group="molecule", fn=_HERE + "slow",
                estimate="bld_fake_kinds:size_two", produces=(0,), components=("cod",), pool=True, params=_params("slowpool", 4000),
                placement=Placement(category=CATEGORY, order=80, when="always")),
    BuilderKind(id="test.slowinline", title="Fake slow inline build", group="molecule", fn=_HERE + "slow",
                estimate="bld_fake_kinds:size_two", produces=(0,), params=_params("slowinline", 1500),
                placement=Placement(category=CATEGORY, order=90, when="always")),
)

SETUP = A5a.SETUP
