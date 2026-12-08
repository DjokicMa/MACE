"""Fake Builder kinds and setup hooks for tests/gui/test_bld_api.py (BUILDER §12.1, PB-A4 §1.7).

A real ``mace gui`` child process and its spawned pool workers import this module when both
``MACE_GUI_TEST_HOOKS=1`` and ``MACE_GUI_TEST_BUILDER_KINDS=bld_fake_kinds`` are set and ``tests/gui``
is on ``PYTHONPATH`` (``mace.gui.builder_routes.registry``). Each kind exercises one route path that no
real kind has yet: a pool kind, a seeded kind, a kind of unknown size, a report kind, a kind with
``on_finish``, an enumerating kind and a kind whose dynamic choice includes an academic-tagged entry.
Results are known by construction (two H atoms 0.74 Å apart, three atoms placed by the seed, ...).
Module level: the standard library, ``mace.core`` and ``mace.builder.base`` only, as a kinds module.
"""
import json
import os
import random
import threading
from pathlib import Path

from mace.builder.base import Built, BuilderKind, Estimate, Placement
from mace.core.options import Constraints, OptionSpec
from mace.core.refusal import Choice, Refusal, RefusedError
from mace.core.structure import Structure

_HERE = "bld_fake_kinds:"
H2_BOND_A = 0.74                 # the fake molecule: H2 at its textbook bond length
FINISH_TITLE = "Fake finish"
ACADEMIC_LABEL = "Tagged model (academic license)"   # mace.preopt.registry.tag's suffix for an academic model
REFUSE_TEXT = "The fake refused build refuses every input"


def _h2():
    return Structure.from_cell([1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, H2_BOND_A]], None, pbc=(False, False, False))


def molecule(source, values, *, ctx, seed=None):
    """Two H atoms (every fake molecule kind)."""
    return Built(structure=_h2(), summary="H2")


def refuse(source, values, *, ctx, seed=None):
    """A pool kind that refuses in the worker, as an RDKit kind refuses a SMILES it cannot read (S1)."""
    raise RefusedError([Refusal(REFUSE_TEXT, axis="", category="input")])


def seeded(source, values, *, ctx, seed=None):
    """Three atoms in a 10 Å cube, placed by ``random.Random(seed)``: equal seeds, equal structures."""
    rnd = random.Random(seed)
    pos = [[rnd.uniform(0.0, 10.0) for _ in range(3)] for _ in range(3)]
    return Built(structure=Structure.from_cell([6, 6, 6], pos, None, pbc=(False, False, False)),
                 summary=f"seed {seed}")


def report(source, values, *, ctx, seed=None):
    """A report kind: the source's atom count and periodicity, no structure."""
    return Built(structure=None, report={"n_atoms": source.n_sites, "periodicity": source.periodicity},
                 summary=f"{source.n_sites} atoms")


def size_two(source, values):
    return Estimate(n_atoms=2)


def size_three(source, values):
    return Estimate(n_atoms=3)


def size_zero(source, values):
    return Estimate(n_atoms=0)


def model_choices(values, ctx):
    """Every model, the academic-tagged one included: the route, not this function, hides it unless the
    form asks for academic entries (BK70, X1b-02: the flag filters what is listed, never what validates)."""
    return [Choice("plain", "Plain model", True), Choice("tagged", ACADEMIC_LABEL, True)]


def on_finish(result, record, *, db, lock):
    """BK58: called by the server (never a pool worker) while it holds ``db``'s writer lock: writes one
    JSON file beside the database and waits ``fakefinish.hold_s`` seconds still holding it."""
    from mace.gui import dbwriters
    params = json.loads(record.recipe)["params"]
    owner = dbwriters.owner(db) if db else None
    out = {"owner": owner, "pid": os.getpid(), "locked": bool(lock), "db": db}
    if db:
        Path(str(db) + ".fake_finish.json").write_text(json.dumps(out))
    hold = float(params.get("fakefinish.hold_s") or 0.0)
    if hold:
        threading.Event().wait(hold)         # keeps the lock for the busy case of the test
    return out


def setup_default(*, yes, accept_academic, tty, ask, out):
    """A setup hook of a default-licensed tool: it only says what it would fetch."""
    out("fake setup: nothing to fetch\n")
    return 0


def setup_academic(*, yes, accept_academic, tty, ask, out):
    """A setup hook of an academic component (EPINET's row): the acknowledgment is recorded only through
    license_ack after an explicit accept; the GUI calls hooks with ``ask=None`` and its record says "gui"."""
    from mace.builder import licenses
    from mace.utils import license_ack
    c = licenses.COMPONENTS["epinet"]
    how = license_ack.consent(label="EPINET", license=c.license, url=c.url, accept=accept_academic, yes=yes,
                              ask=ask, tty=tty, out=out, texts=licenses.texts_for("epinet"))
    if how is None:
        return 2
    licenses.acknowledge("epinet", "gui" if ask is None else how)
    out("acknowledged\n")
    return 0


_HOLD = OptionSpec(key="fakefinish.hold_s", type="float", default=0.0, units="s", scope="builder",
                   constraints=Constraints(min=0.0, max=30.0), label="Hold", help="Seconds to keep the lock")
_MODEL = OptionSpec(key="fakeacad.model", type="dynamic_choice", default="plain", scope="builder",
                    choices_fn=_HERE + "model_choices", label="Model", help="A model, academic ones included")

KINDS = (
    # a pool kind: "cod" is outside INLINE_SAFE (BK14), and a data probe is always available (deps._probe)
    BuilderKind(id="test.fakepool", title="Fake pool build", group="molecule", fn=_HERE + "molecule",
                estimate=_HERE + "size_two", produces=(0,), components=("cod",), pool=True,
                placement=Placement(category="Build", order=990, when="always")),
    BuilderKind(id="test.fakerefuse", title="Fake refused build", group="molecule", fn=_HERE + "refuse",
                estimate=_HERE + "size_two", produces=(0,), components=("cod",), pool=True, hidden=True),
    BuilderKind(id="test.fakeseed", title="Fake seeded build", group="molecule", fn=_HERE + "seeded",
                estimate=_HERE + "size_three", produces=(0,), seeded=True, replay="stored", hidden=True),
    BuilderKind(id="test.fakenoest", title="Fake unknown size", group="molecule", fn=_HERE + "molecule",
                produces=(0,), hidden=True),
    BuilderKind(id="test.fakereport", title="Fake report", group="molecule", fn=_HERE + "report",
                estimate=_HERE + "size_zero", accepts=(0, 1, 2, 3), produces=(), hidden=True),
    BuilderKind(id="test.fakefinish", title=FINISH_TITLE, group="molecule", fn=_HERE + "molecule",
                estimate=_HERE + "size_two", produces=(0,), on_finish=_HERE + "on_finish", params=(_HOLD,),
                hidden=True),
    BuilderKind(id="test.fakeenum", title="Fake enumeration", group="molecule", fn=_HERE + "molecule",
                estimate=_HERE + "size_two", produces=(0,), enumerates=True, hidden=True),
    BuilderKind(id="test.fakeacad", title="Fake academic choice", group="molecule", fn=_HERE + "molecule",
                estimate=_HERE + "size_two", produces=(0,), params=(_MODEL,), hidden=True),
)

SETUP = {"ketcher": _HERE + "setup_default", "epinet": _HERE + "setup_academic"}
