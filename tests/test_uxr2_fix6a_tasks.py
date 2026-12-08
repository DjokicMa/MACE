"""UXR2-FIX6a row 5 (U6-EH-10): a quick query of the GUI (Setup's questions, a Builder preview, Find in a text file)
that fails is listed in the Tasks tab with its error, whatever failed; one that ends well under 2 s stays out of it,
as before. Before, a quick query was listed only when it failed with a hint, so a traceback was never listed.

The tasks run through the GUI's own ``TaskManager`` (an inline job, the dispatcher's real path); the record is the one
the Tasks tab reads (``TaskManager.list``).
"""
import pytest

from mace.gui.tasks import TaskFailed, TaskManager


def _quick(outcome):
    manager = TaskManager(lambda _m: None)

    def job(_ctx):
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    t = manager.submit("deck.questions", "Setup questions", "deck", {}, inline=job,
                       supersede=("deck", "MgO.cif", "page-1"))
    assert t.done.wait(30)
    (record,) = [r for r in manager.list() if r["id"] == t.id]
    return record


@pytest.mark.parametrize("error", [RuntimeError("the deck writer stopped"), TaskFailed("the deck writer stopped")],
                         ids=["traceback", "no-hint"])
def test_a_quick_query_that_fails_without_a_hint_is_listed_with_its_error(error):
    record = _quick(error)
    assert record["state"] == "failed" and record["elapsed"] < 2.0
    assert record["listed"] is True
    assert record["error"] == "the deck writer stopped"


def test_a_quick_query_that_fails_with_a_hint_is_listed_as_before():
    record = _quick(TaskFailed("the deck writer stopped", hint="open the structure again"))
    assert record["state"] == "failed" and record["listed"] is True


def test_a_quick_query_that_ends_well_stays_out_of_the_list():
    record = _quick({"questions": []})
    assert record["state"] == "done" and record["listed"] is False
