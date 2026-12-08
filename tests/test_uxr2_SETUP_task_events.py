"""A task's events (mace/gui/tasks.py): a progress event that comes within PROGRESS_EVERY_S of the last one sent is
held back and sent when that window ends, as the record is then, so the last line of a burst reaches the page when
the task is then silent (an install's dialog showed no line at all while pip worked). The limit stays: at most one
progress event per window per task. A task that ends is sent at once, once, and never followed by a held-back event.
No timer thread outlives a task's end or the manager's stop.

The clock and the trailing send's timer are injected (no sleeps); the thread cases use the real timer and join it."""
import queue
import threading

import pytest

from mace.gui import tasks as T

W = T.PROGRESS_EVERY_S


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class Later:
    """The trailing send's timer, fired by hand: each call's due time, its callback and whether it was canceled."""

    def __init__(self, clock):
        self.clock, self.calls = clock, []

    def __call__(self, delay, fn):
        call = {"due": self.clock.t + delay, "fn": fn, "canceled": False}
        call["cancel"] = lambda: call.update(canceled=True)
        handle = type("Handle", (), {"cancel": staticmethod(call["cancel"])})()
        self.calls.append(call)
        return handle

    def run_due(self, *, canceled_too=False):
        for c in list(self.calls):
            if c["due"] <= self.clock.t + 1e-9 and not c.get("ran") and (canceled_too or not c["canceled"]):
                c["ran"] = True
                c["fn"]()


def manager():
    m = T.TaskManager(lambda mgr: None)
    clock = Clock()
    later = Later(clock)
    m._clock, m._later = clock, later
    return m, clock, later, m.subscribe()


def running(m):
    t = T.Task("install-python", "Install bsym", "", {})
    with m.lock:
        m.tasks[t.id] = t
    m._set_state(t, "running")
    return t


def drain(q, at, out):
    while True:
        try:
            ev, rec = q.get_nowait()
        except queue.Empty:
            return out
        q.task_done()
        out.append((at, ev, rec["state"], rec["log"]))


def test_the_last_line_of_a_burst_reaches_the_page_within_one_window():
    m, clock, later, q = manager()
    t = running(m)
    got = drain(q, clock.t, [])
    lines = ["== What is installed now (pip list)", "== Installing bsym", "$ pip install bsym", "  Collecting bsym<3",
             "  Installing collected packages: depdist, bsym"]
    for k, line in enumerate(lines):                 # all inside the window that the running event opened
        clock.t += 0.01
        m.progress(t, 0.05, line)
        later.run_due()
        drain(q, clock.t, got)
    assert [g[3] for g in got] == [""], got        # held back: nothing of the burst is sent yet
    clock.t = 1000.0 + W                           # the window ends; the task says nothing more
    later.run_due()
    drain(q, clock.t, got)
    assert got[-1][2:] == ("running", lines[-1]), got
    assert got[-1][0] - 1000.0 <= W + 1e-9
    assert len(got) == 2


def test_at_most_one_progress_event_per_window_and_the_last_state_at_the_end():
    m, clock, later, q = manager()
    t = running(m)
    got = drain(q, clock.t, [])
    n = 0
    while clock.t < 1002.0:                         # a line every 50 ms for 2 s
        clock.t = round(clock.t + 0.05, 6)
        later.run_due()
        n += 1
        m.progress(t, 0.5, f"line {n}")
        drain(q, clock.t, got)
    clock.t += W
    later.run_due()
    drain(q, clock.t, got)
    times = [g[0] for g in got]
    assert all(b - a >= W - 1e-9 for a, b in zip(times, times[1:])), times
    assert len(got) <= 2.0 / W + 2, len(got)
    assert got[-1][3] == f"line {n}", got[-3:]


@pytest.mark.parametrize("end", ["done", "failed", "canceled"])
def test_a_task_that_ends_is_sent_at_once_and_once(end):
    m, clock, later, q = manager()
    t = running(m)
    got = drain(q, clock.t, [])
    clock.t += 0.05
    m.progress(t, 0.5, "a line held back")
    assert len(later.calls) == 1
    clock.t += 0.01
    m._set_state(t, end, message=end)               # inside the window: not delayed by it
    drain(q, clock.t, got)
    assert [g[2] for g in got] == ["running", end], got
    assert got[-1][0] == clock.t
    assert later.calls[0]["canceled"]
    clock.t += W
    later.run_due(canceled_too=True)                # even a timer that fires after its cancel sends nothing
    m.progress(t, 1.0, "after the end")             # progress after the end is not sent either
    later.run_due(canceled_too=True)
    drain(q, clock.t, got)
    assert [g[2] for g in got].count(end) == 1 and len(got) == 2, got


def _trail_threads():
    return [th for th in threading.enumerate() if th.name == "mace-task-trail"]


def test_no_timer_thread_outlives_the_task():
    m = T.TaskManager(lambda mgr: None)
    q = m.subscribe()
    before = len(_trail_threads())
    t = running(m)
    m.progress(t, 0.5, "one")
    m.progress(t, 0.5, "two")                       # within the window of the first: a timer thread waits
    assert t.trailing is not None
    th = t.trailing[1]
    m._set_state(t, "done")
    th.join(timeout=5)
    assert not th.is_alive() and len(_trail_threads()) == before
    states = []
    while not q.empty():
        states.append(q.get_nowait()[1]["state"])
    assert states.count("done") == 1


def test_the_stop_cancels_a_held_back_send_and_does_not_wait():
    m = T.TaskManager(lambda mgr: None)
    before = len(_trail_threads())
    t = running(m)
    m.progress(t, 0.5, "one")
    m.progress(t, 0.5, "two")
    th = t.trailing[1]
    done = threading.Event()
    stopper = threading.Thread(target=lambda: (m.stop(), done.set()), daemon=True)
    stopper.start()
    assert done.wait(5), "the stop waited on a held-back send"
    assert t.trailing is None                      # canceled by the stop, not left to run out
    th.join(timeout=5)
    assert t.trailing is None and not th.is_alive() and len(_trail_threads()) == before
    m.progress(t, 0.5, "three")                     # while stopping: no new timer
    m.progress(t, 0.5, "four")
    assert t.trailing is None and len(_trail_threads()) == before


def test_a_quiet_task_is_never_sent_and_holds_no_timer():
    m, clock, later, q = manager()
    t = running(m)
    t.quiet = True
    drain(q, clock.t, [])
    clock.t += 0.01
    m.progress(t, 0.5, "quiet")
    assert later.calls == [] and q.empty()


def test_a_timer_canceled_by_a_send_sends_nothing_when_it_fires_late():
    m, clock, later, q = manager()
    t = running(m)
    got = drain(q, clock.t, [])
    clock.t += 0.05
    m.progress(t, 0.5, "held")                     # timer 1
    m._publish(t, force=True)                       # a send now: timer 1 canceled
    clock.t += 0.05
    m.progress(t, 0.5, "held again")               # timer 2, due one window after that send
    later.calls[0]["fn"]()                          # timer 1's callback runs anyway (it lost the race to its cancel)
    drain(q, clock.t, got)
    assert len(got) == 2 and t.trailing is not None, got
    clock.t = later.calls[1]["due"]
    later.run_due()
    drain(q, clock.t, got)
    assert got[-1][3] == "held again" and len(got) == 3, got


def test_a_held_back_send_that_fires_while_the_task_ends_sends_nothing():
    m, clock, later, q = manager()
    t = running(m)
    got = drain(q, clock.t, [])
    clock.t += 0.05
    m.progress(t, 0.5, "held")
    t.state = "done"                                # _set_state has set the state, its own send comes next
    clock.t = later.calls[0]["due"]
    later.run_due()
    drain(q, clock.t, got)
    assert [g[2] for g in got] == ["running"], got
    m._set_state(t, "done")
    drain(q, clock.t, got)
    assert [g[2] for g in got] == ["running", "done"], got
