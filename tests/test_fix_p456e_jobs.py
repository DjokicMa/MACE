"""FIX-P456e (e2): an enumeration's time estimate and its ``capped`` flag (``mace.builder.jobs``).

- F456-83: the probe charged a kind's up-front work (bsym's symmetry, which comes with the first candidate) to
  every candidate. PB-E2b's cap run (ledger 2026-11-19, run h8): 21,666 classes capped at 10,000 took 188 s, and the
  estimate said "about 19 days". The fake kind below has that shape on a fake clock: 150 s before its first
  candidate, then 0.0038 s each (150 + 10,000 x 0.0038 = 188 s); the estimate must be within a factor 3 of 188 s.
- F456-55: a kind that stops its own walk at the cap (``enumerate.groups`` counts its skipped candidates against
  it and says ``jobs.CAPPED`` through ``ctx.progress``, ``mace/builder/enumerate_groups.py``) ended its stream below
  the cap, and job.json read ``capped: false``.

Sources (V2): the 188 s, 21,666 and 10,000 are the ledger's (PB-E2b final, h8); the cap message is
``jobs.CAPPED``; the counts are the fake kinds' own by construction.
"""
import json

import pytest

from mace.builder.base import Built, BuilderKind, Estimate, Placement
from mace.core.structure import Structure

_HERE = "test_fix_p456e_jobs:"
UPFRONT_S, PER_S, COUNT, RUN_S = 150.0, 0.0038, 10000, 188.0


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


CLOCK = Clock()


def _atom(i):
    return Structure.from_cell([1], [[0.0, 0.0, 0.01 * i]], None, pbc=(False, False, False))


def slow_start(source, values, *, ctx, seed=None):
    for i in range(COUNT + 50):
        CLOCK.t += (UPFRONT_S if i == 0 else 0.0) + PER_S
        yield _atom(i), {"label": f"c{i}"}


def slow_start_estimate(source, values):
    return Estimate(n_atoms=1, count=COUNT, bytes_per_candidate=100)


WALK_KEPT = 3


def walk(source, values, *, ctx, seed=None):
    """``enumerate.groups``' stop: candidates skipped count against the cap; at the cap the walk says CAPPED."""
    from mace.builder import jobs
    cap = int(values.get("jobs.max_candidates") or 5)
    for i in range(WALK_KEPT):
        yield _atom(i), {"label": f"w{i}"}
    if cap <= 5:                                  # this walk's skipped candidates reach a cap of 5, not one of 10
        ctx.progress(1.0, jobs.CAPPED.format(n=cap), force=True)


def walk_estimate(source, values):
    return Estimate(n_atoms=1, count=None, count_is_bound=True, seconds=0.0, bytes_per_candidate=100)


KINDS = (BuilderKind(id="test.slowstart", title="Slow start", group="molecule", fn=_HERE + "slow_start",
                     estimate=_HERE + "slow_start_estimate", produces=(0,), enumerates=True, hidden=True,
                     placement=Placement("Build", order=970, when="always")),
         BuilderKind(id="test.walk", title="Capped walk", group="molecule", fn=_HERE + "walk",
                     estimate=_HERE + "walk_estimate", produces=(0,), enumerates=True, hidden=True,
                     placement=Placement("Build", order=971, when="always")))


def _reg():
    from mace.builder import Registry
    return Registry(KINDS)


def test_the_estimate_charges_the_up_front_work_once():
    from mace.builder import jobs
    reg = _reg()
    CLOCK.t = 0.0
    est = jobs.estimate(reg.get("test.slowstart"), None, {}, registry=reg, clock=CLOCK)
    total = jobs.total_seconds(est)
    assert est.count == COUNT
    assert RUN_S / 3 <= total <= RUN_S * 3, (total, est.seconds)


def test_a_kind_with_no_up_front_work_is_estimated_as_before():
    from mace.builder import jobs
    reg = _reg()
    CLOCK.t = 0.0
    global UPFRONT_S
    saved, UPFRONT_S = UPFRONT_S, 0.0
    try:
        est = jobs.estimate(reg.get("test.slowstart"), None, {}, registry=reg, clock=CLOCK)
    finally:
        UPFRONT_S = saved
    assert est.seconds == pytest.approx(PER_S)


def test_a_walk_stopped_by_the_kind_at_the_cap_is_written_capped(tmp_path):
    pytest.importorskip("ase")                    # the candidates are written with ase
    from mace.builder import jobs
    reg = _reg()
    res = jobs.run(reg.get("test.walk"), out=tmp_path / "w", values={"jobs.max_candidates": 5}, registry=reg)
    job = json.loads((tmp_path / "w" / jobs.JOB_FILE).read_text(encoding="utf-8"))
    assert (job["status"], job["count"], job["capped"]) == ("done", WALK_KEPT, True), job
    assert res["capped"] is True and res["reason"] == jobs.CAPPED.format(n=5), res


def test_a_walk_that_ends_below_the_cap_is_not_capped(tmp_path):
    pytest.importorskip("ase")
    from mace.builder import jobs
    reg = _reg()
    jobs.run(reg.get("test.walk"), out=tmp_path / "w", values={"jobs.max_candidates": 10}, registry=reg)
    job = json.loads((tmp_path / "w" / jobs.JOB_FILE).read_text(encoding="utf-8"))
    assert (job["count"], job["capped"]) == (WALK_KEPT, False), job


def test_a_stream_with_more_than_the_cap_is_capped_by_the_job_as_before(tmp_path):
    pytest.importorskip("ase")
    from mace.builder import jobs
    reg = _reg()
    jobs.run(reg.get("test.slowstart"), out=tmp_path / "s", values={"jobs.max_candidates": 5}, registry=reg)
    job = json.loads((tmp_path / "s" / jobs.JOB_FILE).read_text(encoding="utf-8"))
    assert (job["count"], job["capped"]) == (5, True), job
