"""One count for a finished MLIP pre-screen (U-063 b): the task's last progress line, the run's summary and the Screen
panel (builder_screen.js, from the run's counts) say "N candidates screened" (", M failed" when any), never the last
loop step's "3 of 4 candidates screened".

Sources of the expected values: the counts of the run's own index.jsonl (its lines' status), with
tests/test_bld_screen.py's stub models and fake enumeration jobs (periodicity 0 holds a helium candidate the stub
cannot compute: one failure)."""
import pytest

import test_bld_screen as S
from test_bld_screen import stub  # noqa: F401  (the stub models, a fixture)


class _Ctx:
    canceled = False

    def __init__(self):
        self.lines = []

    def check(self):
        pass

    def progress(self, fraction, message="", force=False):
        self.lines.append((fraction, message))


@pytest.mark.parametrize("p", (3, 0))
def test_task_summary_and_counts_agree(tmp_path, stub, p):  # noqa: F811
    job = S._job(tmp_path, p)
    reg = S._reg()
    ctx = _Ctx()
    built = reg.run(reg.get("screen.mlip"), values={"screen.job": S._file(job / "job.json")}, ctx=ctx)
    lines = S._index(built.report)
    n = sum(1 for x in lines if x["status"] == "screened")
    failed = sum(1 for x in lines if x["status"] == "failed")
    want = f"{n} candidate{'' if n == 1 else 's'} screened" + (f", {failed} failed" if failed else "")
    assert ctx.lines[-1] == (1.0, want), ctx.lines[-3:]
    assert built.summary.startswith(want + "; "), built.summary
    assert (failed > 0) == (p == 0)
