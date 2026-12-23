"""The deck checks of a plan over many decks describe the job queue once, not once per deck, and answer the same.

``Jobs.deck_reason`` (why an input is not written) and ``Jobs.out_state`` described every queued job for each deck
asked about: 200 decks took 13.6 s with 100 jobs in the queue. The rows and their files are kept for ``ACTIVE_TTL_S``
and dropped at once by a newer queue answer or a submit. The answers are compared with a loop over the described rows
for made-up queues in real folders."""
import os
import random

import pytest

import submit_util as SU

from mace.gui import jobs


def row(jid, name, workdir, state="RUNNING"):
    """A row of jobs.OwnJobs (jobs.FIELDS)."""
    return {"id": jid, "name": name, "state": state, "elapsed": "1:02", "limit": "2:00:00", "nodes": "1", "cpus": "4",
            "reason": "n007" if state == "RUNNING" else "Priority", "workdir": str(workdir)}


def with_queue(root, rows, monkeypatch, at=100.0):
    j = jobs.Jobs(root, lambda *a: None)
    j.own.rows, j.own.at = rows, at
    monkeypatch.setattr(j.own, "available", lambda: True)
    monkeypatch.setattr(j.own, "get", lambda max_age=60, fresh=False: (list(j.own.rows), j.own.at))
    return j


@pytest.fixture
def state(tmp_path, monkeypatch):
    """The jobs state of a folder with 40 queued jobs, and how many times they were described."""
    d = tmp_path / "root" / "w"
    d.mkdir(parents=True)
    for i in range(40):
        (d / f"m{i}.d12").write_text(SU.SP_D12)
    (d / "dia.pwi").write_text("&control\n/\n")
    j = with_queue(d.parent, [row(str(900 + i), f"m{i}", d, "PENDING") for i in range(40)], monkeypatch)
    monkeypatch.setattr(jobs, "ACTIVE_TTL_S", 3600.0, raising=False)          # no expiry on a slow runner
    count = []
    real = jobs.describe
    monkeypatch.setattr(jobs, "describe", lambda *a, **k: (count.append(1), real(*a, **k))[1])
    return j, d, count


def test_the_queue_is_described_once_for_many_decks(state):
    j, d, count = state
    for i in range(40):
        assert j.deck_reason(d / f"m{i}.d12") == (
            f"m{i} is queued (job {900 + i}); it reads this deck when it starts. Save As a new name, or cancel the job "
            "first.")
        assert j.deck_reason(d / f"free{i}.d12") is None
        assert j.out_state(d / f"m{i}.out") == "PENDING"
    assert len(count) == 1


def test_a_newer_queue_answer_a_submit_and_time_end_the_kept_rows(state, monkeypatch):
    j, d, count = state
    deck = d / "dia.pwi"
    assert j.deck_reason(deck) is None
    j.own.rows, j.own.at = [row("950", "dia", d)], 101.0                      # a forced read after a submit
    assert j.deck_reason(deck) == "dia is running with this deck (job 950). Save As a new name, or cancel the job first."
    assert len(count) == 2
    jobs.forget_manifests()                                                   # a submit wrote new arrays
    assert j.deck_reason(deck) and len(count) == 3
    assert j.deck_reason(deck) and len(count) == 3
    monkeypatch.setattr(jobs, "ACTIVE_TTL_S", 0.0)
    assert j.deck_reason(deck) and len(count) == 4


# ---------------------------------------------------------------- the same answers as asking the queue for each file
def by_loop(j, path):
    """(deck_reason, out_state) of ``path`` by a loop over the described rows, nothing kept."""
    real = os.path.realpath(str(path))
    rows = [r for r in jobs.describe(j.root, j.own.rows, "folder", [],
                                     jobs.manifests_in(j.root, [x["workdir"] for x in j.own.rows]))
            if r["state"] in jobs.ACTIVE]
    why = None
    for r in rows:
        if r["workdir_rel"] is None:
            continue
        inputs = jobs._inputs_of(j.root / r["workdir_rel"], r["name"])
        if real in [os.path.realpath(str(p)) for p in inputs]:
            why = jobs._kept_reason(path.stem, r, len(inputs) < 2)
            break
    out = next((r["state"] for r in rows if r["out_rel"] and os.path.realpath(str(j.root / r["out_rel"])) == real), None)
    return why, out


def made_up(tmp, k):
    """(served folder, queue rows, files to ask about) number ``k``: links to a folder, to an input and to the served
    folder, one job name in one folder twice and in two folders, several inputs of a name, a folder that is gone, a
    folder outside, finished jobs."""
    rnd = random.Random(k)
    real = tmp / f"q{k}" / "real"
    folders = [real / "a", real / "b", real / "a" / "c", tmp / f"q{k}" / "outside"]
    for f in folders:
        f.mkdir(parents=True)
    names = [f"m{i}" for i in range(5)]
    for f in folders:
        for n in names:
            for s in (".d12", ".d3", ".pwi", ".lmp"):
                if rnd.random() < 0.35:
                    (f / f"{n}{s}").write_text("an input\n")
    (real / "link").symlink_to(real / "a", target_is_directory=True)
    (real / "away").symlink_to(folders[3], target_is_directory=True)
    (real / "b" / "linked.d12").symlink_to(real / "a" / "m0.d12")
    (real / "b" / "far.pwi").symlink_to(folders[3] / "m1.pwi")
    root = real
    if rnd.random() < 0.5:
        root = tmp / f"q{k}" / "served"
        root.symlink_to(real, target_is_directory=True)
    places = [root / "a", real / "a", root / "b", root / "a" / "c", root / "link", root / "away", folders[3],
              root / "gone", root]
    rows = [row(str(700 + i), rnd.choice([*names, "linked", "far", "nothing"]), rnd.choice(places),
                rnd.choice(["RUNNING", "PENDING", "COMPLETING", "COMPLETED"])) for i in range(rnd.randint(1, 9))]
    asked = [p / f"{n}{s}" for p in places for n in [*names, "linked", "far"] for s in (".d12", ".d3", ".pwi", ".lmp", ".out")]
    return root, rows, rnd.sample(asked, 160)


def test_the_answers_are_those_of_a_loop_over_the_queue(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "ACTIVE_TTL_S", 3600.0, raising=False)
    hits = [0, 0]
    for k in range(12):
        root, rows, asked = made_up(tmp_path, k)
        j = with_queue(root, rows, monkeypatch)
        for p in asked:
            want = by_loop(j, p)
            assert (j.deck_reason(p), j.out_state(p)) == want, (k, str(p), rows)
            hits = [h + bool(w) for h, w in zip(hits, want)]
    assert hits[0] > 10 and hits[1] > 2, hits                   # the queues do hold some of the files asked about
