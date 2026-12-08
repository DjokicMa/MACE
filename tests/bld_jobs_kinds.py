"""Fake enumerating Builder kinds for the enumeration job tests (BUILDER §8; ``tests/test_bld_jobs.py``).

Loadable in a child process with ``tests/`` on ``PYTHONPATH`` and through ``mace build``'s test seam
(``MACE_BUILDER_TEST_HOOKS=1``, ``MACE_BUILDER_TEST_KINDS=bld_jobs_kinds``): ``KINDS`` is module level. Every
structure is made with ``Structure.from_cell`` (no ASE), so its atom count and formula are known by construction:
candidate ``i`` of a chain kind is an H chain of ``2 + (i // 2) % 5`` atoms (formula ``H``) when ``i`` is even and
an Li-H chain of ``2 * (1 + (i // 2) % 3)`` atoms (formula ``LiH``) when ``i`` is odd, one kind per periodicity
(3D, 2D, 1D, 0D), each candidate moved by ``0.001 * i`` Å along y so that no two are equal.
"""
import dataclasses
import random

from mace.builder.base import BuilderKind, Estimate, Placement
from mace.core.options import Constraints, OptionSpec
from mace.core.structure import Structure

H, LI, NA, CL, K, BR, F, RB, I = 1, 3, 11, 17, 19, 35, 9, 37, 53
SPACING = 1.0                         # Å between chain atoms
WIDTH = 8.0                           # Å, the cell's other axes
PERIODS = (3, 2, 1, 0)


def chain_atoms(i):
    """``(numbers, formula)`` of chain candidate ``i`` (see the module docstring)."""
    if i % 2 == 0:
        n = 2 + (i // 2) % 5
        return [H] * n, "H"
    n = 1 + (i // 2) % 3
    return [LI, H] * n, "LiH"


def chain_structure(i, periodicity, shift=0.0):
    numbers, _ = chain_atoms(i)
    y = 0.001 * i + shift
    positions = [(SPACING * j, y, 0.0) for j in range(len(numbers))]
    length = SPACING * len(numbers)
    rows = [(length, 0.0, 0.0), (0.0, WIDTH, 0.0), (0.0, 0.0, WIDTH)]
    pbc = (periodicity >= 1, periodicity >= 2, periodicity >= 3)
    return Structure.from_cell(numbers, positions, [r if p else None for r, p in zip(rows, pbc)], pbc=pbc)


def _count(values, key):
    return int(values.get(key, 6))


def _variant(i):
    v = {"i": i, "atoms": len(chain_atoms(i)[0])}
    if i % 3 == 0:                    # every third candidate names itself (BK41's readable part)
        v["label"] = f"row{i}"
    return v


def _chain(periodicity):
    def fn(source, values, *, ctx=None, seed=None):
        for i in range(_count(values, "chain.count")):
            yield chain_structure(i, periodicity), _variant(i)
    fn.__name__ = f"chain{periodicity}d"
    return fn


chain3d, chain2d, chain1d, chain0d = (_chain(p) for p in PERIODS)


def chain0d_changed(source, values, *, ctx=None, seed=None):
    """``chain0d`` whose stream differs from candidate 2 on (a changed generator, BK61)."""
    for i in range(_count(values, "chain.count")):
        yield chain_structure(i, 0, shift=0.5 if i >= 2 else 0.0), _variant(i)


def chain_estimate(source, values):
    """The exact count; time and size left to the probe."""
    return Estimate(n_atoms=None, count=_count(values, "chain.count"))


def chain_estimate_bytes(source, values):
    """The exact count and the size, the time left to the probe (no file is written to estimate it)."""
    return Estimate(n_atoms=None, count=_count(values, "chain.count"), bytes_per_candidate=1000)


def bytes_only(source, values):
    """No count; the size set, the time left to the probe."""
    return Estimate(n_atoms=None, bytes_per_candidate=1000)


def sized_no_count(source, values):
    """No count; size and time set (no probe)."""
    return Estimate(n_atoms=2, bytes_per_candidate=500, seconds=0.5)


def boom(source, values, *, ctx=None, seed=None):
    """Two candidates, then the tool fails (a two-line message)."""
    for i in range(2):
        yield chain_structure(2 * i, 0), {"i": i}
    raise RuntimeError("the fake tool stopped\nsecond line")


def clash(source, values, *, ctx=None, seed=None):
    """BK44 inside one job: candidate 1's readable part holds candidate 0's whole token, so its first token
    would be confused with candidate 0's by MACE's name matching."""
    from mace.builder import naming
    first = {"k": 0, "label": "row"}
    yield chain_structure(0, 0), first
    yield chain_structure(2, 0), {"k": 1, "label": naming.variant_token(first, base=None, readable="row") + "x"}


def bad_pairs(source, values, *, ctx=None, seed=None):
    yield chain_structure(0, 0)


def not_a_generator(source, values, *, ctx=None, seed=None):
    return chain_structure(0, 0)


def wrong_period(source, values, *, ctx=None, seed=None):
    yield chain_structure(0, 3), {"i": 0}


_SYMBOLS = {"Na": NA, "Cl": CL, "K": K, "Br": BR, "Li": LI, "F": F, "Rb": RB, "I": I}


def setorder(source, values, *, ctx=None, seed=None):
    """BK59's rule: a set of strings iterated through ``sorted`` (string hashing is per process), with a seeded
    ``random.Random`` for the bond lengths."""
    rng = random.Random(seed)
    names = set(_SYMBOLS)
    for n, sym in enumerate(sorted(names)):
        if n >= int(values.get("setorder.count", 8)):
            break
        d = 1.5 + rng.random()
        yield Structure.from_cell([_SYMBOLS[sym], H], [(0.0, 0.0, 0.0), (d, 0.0, 0.0)], None,
                                  pbc=(False, False, False)), {"element": sym, "label": f"{sym}-hyd"}


def setorder_estimate(source, values):
    return Estimate(n_atoms=2, count=min(int(values.get("setorder.count", 8)), len(_SYMBOLS)))


def large(source, values, *, ctx=None, seed=None):
    for i in range(5):
        yield chain_structure(2 * i, 0), {"i": i}


def large_estimate(source, values):
    """Five candidates said to be 300 MB each: 1.5 GB on disk, over the 1 GB threshold."""
    return Estimate(n_atoms=2, count=5, bytes_per_candidate=3 * 10 ** 8, seconds=0.001)


def shift(source, values, *, ctx=None, seed=None):
    """Copies of the source moved by 0.05 Å along x (a source-based enumeration, for class apply)."""
    for i in range(int(values.get("shift.count", 3))):
        moved = tuple((x + 0.05 * i, y, z) for x, y, z in source.positions)
        yield dataclasses.replace(source, positions=moved, origin=None), {"shift": i}


def shift_estimate(source, values):
    return Estimate(n_atoms=source.n_sites if source is not None else None, count=int(values.get("shift.count", 3)),
                    bytes_per_candidate=2000, seconds=0.001)


_HERE = "bld_jobs_kinds:"
_N = OptionSpec(key="chain.count", type="int", default=6, scope="builder", label="Candidates",
                constraints=Constraints(min=0, max=100000), help="How many chains to enumerate")


def chain_kind(periodicity, *, fn=None, estimate=_HERE + "chain_estimate", **kw):
    return BuilderKind(id=f"fakejob.chain{periodicity}d", title=f"Fake {periodicity}D chains", group="enumerate",
                       fn=fn or f"{_HERE}chain{periodicity}d", estimate=estimate, produces=(periodicity,),
                       enumerates=True, params=(_N,),
                       placement=Placement("Build", order=900 + periodicity, when="always"), **kw)


KINDS = tuple(chain_kind(p) for p in PERIODS) + (
    BuilderKind(id="fakejob.setorder", title="Fake seeded set order", group="enumerate", fn=_HERE + "setorder",
                estimate=_HERE + "setorder_estimate", produces=(0,), enumerates=True, seeded=True,
                placement=Placement("Build", order=910, when="always"),
                params=(OptionSpec(key="setorder.count", type="int", default=8, scope="builder", label="Candidates",
                                   constraints=Constraints(min=1, max=8)),)),
    BuilderKind(id="fakejob.large", title="Fake large enumeration", group="enumerate", fn=_HERE + "large",
                estimate=_HERE + "large_estimate", produces=(0,), enumerates=True,
                placement=Placement("Build", order=911, when="always")),
    BuilderKind(id="fakejob.shift", title="Fake shifted copies", group="enumerate", fn=_HERE + "shift",
                estimate=_HERE + "shift_estimate", accepts=(0, 1, 2, 3), produces=(0, 1, 2, 3), enumerates=True,
                placement=Placement("Build", order=912),
                params=(OptionSpec(key="shift.count", type="int", default=3, scope="builder", label="Copies",
                                   constraints=Constraints(min=1, max=100)),)),
)
