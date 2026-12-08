"""Stop an interactive run whose piped answers are out of step.

The same rule as Crystal_d12/menu_nav.py (which must stay importable without
the mace package): with no terminal, a question that rejects several answers
in a row stops the run instead of asking forever.

Both stops print one line on stderr that names the running command
(``set_command``) and the files the run wrote before it (``note_written``).
"""
import sys
from typing import List

# A question with no terminal stops after this many invalid answers in a row:
# answers piped from a file that no longer matches the questions (one was
# added or merged) would otherwise be re-asked until a blank took the default
# and the run carried on out of step - or, with no blank, spin on the menu.
MAX_INVALID_PIPED_ANSWERS = 3

# The command the stop lines name; mace_cli sets it ("mace convert").
COMMAND = "mace"

# The files this run wrote before a stop (the flows call note_written).
WROTE: List[str] = []

# The exit status of both stops.
STATUS = 2


class PipedAnswersStop(SystemExit):
    """The stop of a piped run: its exit status, and the line already printed
    (``str()``), for a caller that reads it."""

    def __init__(self, line, status):
        super().__init__(status)
        self.line = line

    def __str__(self):
        return self.line


def set_command(name: str) -> None:
    """Name the running command in the stop lines ("mace convert")."""
    global COMMAND
    COMMAND = name


def note_written(path: str) -> None:
    """Record a file this run wrote, for the stop line to name."""
    WROTE.append(path)


def _stop(sentence):
    if WROTE:
        more = f" and {len(WROTE) - 1} more" if len(WROTE) > 1 else ""
        ending = f"; written before that: {WROTE[0]}{more}."
    else:
        ending = "; nothing was written."
    line = f"{COMMAND}: {sentence}{ending}"
    print(line, file=sys.stderr)
    raise PipedAnswersStop(line, STATUS) from None


def stdin_is_terminal():
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except Exception:
        return False


def stop_if_out_of_step(invalid, prompt, expected):
    """Stop a run whose piped answers no longer match its questions.

    ``invalid`` is how many answers in a row this question rejected and
    ``expected`` says what it takes ("yes or no", "one of 1, 2, 3"). At a
    terminal the question just asks again.
    """
    if invalid >= 1 and not stdin_is_terminal():
        _run_menu = sys.modules.get(_MENU_NAV)
        if _run_menu is not None:       # a run started (set_command): the refused answer is kept there
            _run_menu.note_refused(prompt)
    if invalid >= MAX_INVALID_PIPED_ANSWERS and not stdin_is_terminal():
        _stop(f'{invalid} answers in a row to "{str(prompt).strip()}" were not '
              f"{expected}: the piped answers are out of step with the questions")


_MENU_NAV = "mace.codes.crystal.d12.menu_nav"


def stop_if_answers_refused():
    """Before a run writes a file: with no terminal, a run in which a question refused an answer stops there with
    exit status 2 (mace.codes.crystal.d12.menu_nav's check, which keeps the refused answers of every question)."""
    run_menu = sys.modules.get(_MENU_NAV)
    if run_menu is not None:
        run_menu.stop_if_answers_refused()


def read_answer(prompt=""):
    """input(), but the end of the input stops the run with one line.

    Answers piped from a file that runs out before the questions do raised
    an EOFError traceback.
    """
    try:
        return input(prompt)
    except EOFError:
        try:
            if sys.stdout.isatty():
                print()  # end the question's line on the terminal
        except (AttributeError, OSError, ValueError):  # no stdout, or closed
            pass
        _stop(f'the input ended at "{str(prompt).strip()}" before every '
              f"question was answered")


def stop_if_step_stopped(returncode, command):
    """A question flow run as its own process on these piped answers (the planner's Expert levels run
    ``command``, "mace opt2d12") that stopped on them with STATUS: with no terminal the run stops too, so no
    defaults take the place of the answers it refused."""
    if returncode == STATUS and not stdin_is_terminal():
        _stop(f"{command} stopped on the piped answers, so the plan stops here")
