"""
menu_nav.py -- opt-in "press b to go back" navigation for interactive CRYSTAL menus.

Design (validated by the multi-agent review + a passing standalone prototype):

  * MenuBack(BaseException): raised when the user requests "back" at an interceptable
    prompt. It subclasses BaseException (NOT Exception) so an `except Exception:` (and the
    handful of post-input conversion guards in the menus) can never silently swallow the
    signal -- it always reaches run_with_back.

  * NavSession: records exactly ONE entry per real input() call (the raw returned string)
    and replays them on demand. Per-input()-call granularity is what makes the re-prompt /
    validation while-loops inside the shared helpers replay deterministically.

  * run_with_back(flow_fn): runs flow_fn inside a context that temporarily monkeypatches
    builtins.input with a record/replayer. On MenuBack it pops the last recorded answer and
    re-runs flow_fn, replaying the now-shorter prefix so the user lands LIVE one step back.
    builtins.input and sys.stdout are always restored in a finally.

  * INERT BY DEFAULT. Two layers of safety guarantee zero regression outside wrapped flows:
      - the controller only does anything while a flow is wrapped (a contextvar gates it);
        any input() elsewhere in the app calls the genuine builtins.input unchanged.
      - run_with_back is a pass-through no-op when stdin is not a TTY (non-interactive /
        config-file / batch runs), so automated paths behave exactly as before.

  * SENTINEL SCOPING (the critical hardening). 'b'/'back' is intercepted ONLY through
    nav_read(prompt, valid_set=...) and ONLY when the prompt carries a known valid_set that
    excludes 'b'/'back'. Raw input() (free-text: k-path labels like the 'B' high-symmetry
    point, filenames, coordinates) goes through the record/replay patch with NO interception,
    so a legitimate 'b'/'B' answer is never stolen. The shared menu helpers, which already
    know their valid set, call nav_read; free-text prompts keep using plain input().

This module is dependency-free so it can be imported from Crystal_d12, Crystal_d3 and mace.
"""

import builtins
import contextvars
import io
import os
import sys


# ---------------------------------------------------------------------------
# Signal
# ---------------------------------------------------------------------------
class MenuBack(BaseException):
    """Raised from an interceptable prompt when the user types a back token.

    Subclasses BaseException on purpose: `except Exception:` will NOT catch it, so the
    back request always propagates out to run_with_back regardless of any broad guards
    around post-input parsing in the menu code.
    """
    pass


# ---------------------------------------------------------------------------
# State (contextvar-gated => inert unless a flow is wrapped)
# ---------------------------------------------------------------------------
_active_session = contextvars.ContextVar("menu_nav_active_session", default=None)

# The genuine builtins.input, captured once. Reads always go through this (referenced as a
# module global so tests can substitute a scripted feeder).
_REAL_INPUT = builtins.input

_BACK_TOKENS = frozenset({"b", "back"})

# Test/escape hatch: force the controller on even when stdin is not a TTY. Production code
# never sets this; the self-tests do, so they can exercise back navigation without a tty.
_FORCE_ENABLE = False


def _enabled():
    """The feature is live only at an interactive terminal (or when forced for tests)."""
    if _FORCE_ENABLE:
        return True
    try:
        return sys.stdin.isatty()
    except Exception:
        return False


class NavSession:
    """Records raw input() return strings and replays them on demand.

    Granularity: exactly one entry per input() invocation (not per logical question).
    """

    def __init__(self):
        self.records = []          # list[str] raw strings returned by real input()
        self.replay_index = 0      # how many records replayed so far this pass
        self.replaying = False     # True while feeding recorded answers back
        self.silencer = None       # the active _ReplaySilencer (set by run_with_back)
        self.pending_default = ""   # value popped on the last "back", shown as a hint once
        self._has_pending_default = False

    # -- replay control -----------------------------------------------------
    def begin_replay(self):
        self.replay_index = 0
        self.replaying = True

    def can_go_back(self):
        return len(self.records) > 0

    def pop_last(self):
        return self.records.pop()

    # -- the patched input() body ------------------------------------------
    def handle_input(self, prompt, intercept):
        """Replacement body for input() while a flow is wrapped.

        Replay phase: return the next recorded string (no terminal read).
        Live phase:   read the real input; if intercept is on and the user typed a back
                      token (and back is available), raise MenuBack WITHOUT recording, so a
                      single pop in run_with_back unwinds exactly one prior answer.
        """
        # ---- Replay: hand back the next recorded answer ----
        if self.replaying and self.replay_index < len(self.records):
            value = self.records[self.replay_index]
            self.replay_index += 1
            if self.silencer is not None:
                self.silencer.drop()  # the just-answered question's output is not re-shown
            return value

        # ---- Transition to live reads ----
        if self.replaying:
            self.replaying = False
            if self.silencer is not None:
                self.silencer.go_live()  # flush the landed question's preamble

        shown = prompt
        if self._has_pending_default:
            hint = f"(previously: {self.pending_default})"
            # Put the value hint BEFORE the [b=back] affordance, and avoid a double
            # space when the base prompt already ends in whitespace.
            if prompt.rstrip().endswith("[b=back]"):
                base = prompt.rstrip()[: -len("[b=back]")].rstrip()
                shown = f"{base} {hint} [b=back]"
            else:
                shown = f"{prompt.rstrip()} {hint}"
            self._has_pending_default = False
            self.pending_default = ""

        value = _counted(_REAL_INPUT, prompt, shown)

        if intercept and value.strip().lower() in _BACK_TOKENS and self.can_go_back():
            raise MenuBack()

        self.records.append(value)
        return value


class _ReplaySilencer(io.TextIOBase):
    """stdout proxy that buffers writes during replay and reveals only the LANDED question.

    During replay every print() is buffered. On each replayed answer the buffer is dropped
    (that question is already answered, no need to re-show it). When the flow reaches the
    first live read, the buffer -- which now holds only the current question's preamble --
    is flushed, and all subsequent writes pass straight through. This keeps "go back" from
    re-scrolling the whole menu while still showing the header of the question you land on.
    """

    def __init__(self, real, session):
        self._real = real
        self._session = session
        self._buf = []

    def write(self, s):
        if self._session.replaying:
            self._buf.append(s)
            return len(s)
        return self._real.write(s)

    def drop(self):
        self._buf.clear()

    def go_live(self):
        if self._buf:
            self._real.write("".join(self._buf))
            self._buf.clear()

    def flush(self):
        try:
            self._real.flush()
        except Exception:
            pass

    def isatty(self):
        try:
            return self._real.isatty()
        except Exception:
            return False


def _patched_input(prompt=""):
    """Installed onto builtins.input for the duration of a wrapped flow.

    Records/replays every input() call but performs NO back interception (intercept=False),
    so raw free-text input() inside a wrapped flow can never have a 'b'/'back' answer stolen.
    Outside a wrapped flow the contextvar is None and the genuine input() is called => no-op.
    """
    session = _active_session.get()
    if session is None:
        return _REAL_INPUT(prompt)
    return session.handle_input(prompt, intercept=False)


# A question with no terminal stops after this many invalid answers in a row:
# answers piped from a file that no longer matches the questions (one was
# added or merged) would otherwise be re-asked until a blank took the default
# and the run carried on out of step - or, with no blank, spin on the menu.
MAX_INVALID_PIPED_ANSWERS = 3


def stdin_is_terminal():
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except Exception:
        return False


# What a stop of piped answers says: the command (each script's main sets it), the files the run wrote before
# it (note_written), and the exit status. The same three names as mace.utils.piped_answers, kept here so this
# module needs no mace package.
COMMAND = "mace"
WROTE = []
STATUS = 2
# the question asked last (input() and nav_read record it), which the end of the input names
_LAST_PROMPT = [""]
# A run's answers (input() and nav_read count them, from set_command on): how many were read, the last one read
# (its place in the input, its text, its question) and, with no terminal, every answer a question refused. One
# refused answer is enough to put the answers after it on other questions, so a run with one writes nothing
# (stop_if_answers_refused, before each file a run writes).
_ANSWERS = [0]
_LAST_READ = [None]
REFUSED = []
_RUN = [False]          # set_command started a run (a question asked outside one keeps no refusal)


def _counted(reader, prompt, shown=None):
    """``reader(prompt)`` (``shown``, when it shows the prompt otherwise), counted as one answer of the run."""
    _LAST_PROMPT[0] = str(prompt)
    value = reader(prompt if shown is None else shown)
    _ANSWERS[0] += 1
    _LAST_READ[0] = (_ANSWERS[0], str(value), str(prompt))
    return value


def set_command(name):
    """The command a stop names ("mace convert"); from then on every input() records its question and is
    counted, and the run starts with no answer read or refused."""
    global COMMAND
    COMMAND = str(name)
    _ANSWERS[0] = 0
    _LAST_READ[0] = None
    del REFUSED[:]
    _RUN[0] = True
    current = builtins.input
    if getattr(current, "_records_prompt", False):
        return

    def recorded(prompt=""):
        return _counted(current, prompt)
    recorded._records_prompt = True
    builtins.input = recorded


def note_written(path):
    """A file the run wrote: a stop's line names the first one and how many more."""
    WROTE.append(str(path))


class PipedAnswersStop(SystemExit):
    """The stop of a run whose piped answers ran out or are out of step: exit status STATUS, the line as its
    text (already printed on stderr)."""

    def __init__(self, line):
        super().__init__(STATUS)
        self.line = line

    def __str__(self):
        return self.line


def _end_question_line():
    try:
        if sys.stdout.isatty():          # the question asked last ends its line: the stop starts below it
            sys.stdout.write("\n")
    except (AttributeError, ValueError):
        pass
    sys.stdout.flush()


def _stop(sentence, line_ended=False):
    if WROTE:
        more = f" and {len(WROTE) - 1} more" if len(WROTE) > 1 else ""
        end = f"; written before that: {os.path.basename(WROTE[0])}{more}."
    else:
        end = "; nothing was written."
    line = f"{COMMAND}: {sentence}{end}"
    if not line_ended:
        _end_question_line()
    print(line, file=sys.stderr)
    del REFUSED[:]                       # the run ends here
    _RUN[0] = False
    raise PipedAnswersStop(line)


def _note_refused(prompt):
    """The answer read last was refused (piped input): kept with its place and its question, once per answer. The
    question is the prompt as input() got it, after the menu's own heading when the prompt does not name it
    ("Select optimization type: Enter your choice:")."""
    if not _RUN[0]:
        return
    read = _LAST_READ[0]
    if read is None:
        read = (None, None, str(prompt))
    heading, asked = _one_line(prompt, 200), _one_line(read[2], 200)
    if heading and heading not in asked:
        read = (read[0], read[1], f"{heading}: {asked}")
    if not REFUSED or REFUSED[-1][0] is None or REFUSED[-1][0] != read[0]:
        REFUSED.append(read)


def note_refused(prompt=""):
    """A question that refuses an answer without counting the refusals in a row (it asks again, or takes its
    default): with no terminal the answer is kept as refused all the same (stop_if_answers_refused), named by the
    prompt it was read at."""
    if not stdin_is_terminal():
        _note_refused(prompt)


def answers_set_aside():
    """The run keeps the settings it read from its parent in place of the piped answers (opt2d12 --non-interactive
    when they run out): no answer sets anything in the file it writes, so the ones refused before do not stop it."""
    del REFUSED[:]


def stop_if_out_of_step(invalid, prompt, expected):
    """Stop a run whose piped answers no longer match its questions.

    ``invalid`` is how many answers in a row this question rejected and
    ``expected`` says what it takes ("yes or no", "one of 1, 2, 3"). At a
    terminal the question just asks again. With no terminal every refused
    answer is kept, so the run writes nothing (stop_if_answers_refused).
    """
    if stdin_is_terminal():
        return
    _note_refused(prompt)
    if invalid >= MAX_INVALID_PIPED_ANSWERS:
        _stop(f'{invalid} answers in a row to "{str(prompt).strip()}" were not {expected}: '
              f'the piped answers are out of step with the questions')


def _one_line(text, width):
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[:width - 3] + "..."


def stop_if_answers_refused():
    """Before a run writes a file (a deck, a saved-answers file): with no terminal, a run in which a question
    refused an answer stops here with exit status 2, one line per refused answer (its place in the input, the
    answer and the question) and one line saying what was written. An answer refused once and the next line
    taken in its place puts every later answer on another question than it was written for, so nothing the
    answers set can be trusted. At a terminal a refused answer is asked again and nothing changes."""
    if not REFUSED or stdin_is_terminal():
        return
    refused = list(REFUSED)
    _end_question_line()
    for place, answer, question in refused:
        where = f"answer {place}" if place else "an answer"
        said = f' "{_one_line(answer, 40)}"' if answer is not None else ""
        print(f'{COMMAND}: {where}{said} was refused at "{_one_line(question, 120)}"', file=sys.stderr)
    many = len(refused) > 1
    _stop(f"{len(refused)} piped answer{'s were' if many else ' was'} refused, so the answers after "
          f"{'them' if many else 'it'} are out of step with the questions", line_ended=True)


def input_ended(prompt=None):
    """Stop a run whose input ended before its questions did, naming the question it ended at (``prompt``,
    else the one asked last)."""
    question = str(_LAST_PROMPT[0] if prompt is None else prompt).strip()
    _stop(f'the input ended at "{question}" before every question was answered' if question else
          "the input ended before every question was answered")


def nav_read(prompt="", valid_set=None):
    """Read one answer, with scoped back interception.

    Use this (instead of input()) for prompts that have a KNOWN set of valid answers.
    'b'/'back' is treated as a back request only when:
        a flow is wrapped, AND valid_set is provided, AND valid_set excludes 'b'/'back'.
    For free-text prompts pass valid_set=None (or just use input()): 'b' is never stolen.

    When no flow is wrapped this is exactly input(prompt) => zero behavior change.
    """
    session = _active_session.get()
    if session is None:
        return _counted(_REAL_INPUT, prompt)

    intercept = False
    if valid_set is not None:
        lowered = {str(v).strip().lower() for v in valid_set}
        if not (_BACK_TOKENS & lowered):
            intercept = True

    shown = prompt
    if intercept and back_available_live():
        shown = f"{prompt.rstrip()} [b=back]"  # rstrip avoids a double space
    return session.handle_input(shown, intercept=intercept)


def run_with_back(flow_fn):
    """Run flow_fn with "press b to go back" navigation enabled.

    Returns flow_fn()'s result once it completes. If stdin is not a TTY the controller is a
    pure pass-through (flow_fn() is called once, unpatched). builtins.input and sys.stdout
    are restored on every exit path.

    NOT re-entrant by design: sessions do not nest. If a wrapped flow calls
    run_with_back again, the inner call is inert — flow_fn runs directly and its
    prompts join the OUTER session's back-stack (single coherent history) instead
    of stacking a second input patch + replay buffer, whose back-past-the-inner-
    boundary behavior would replay outer answers while buffering inner output
    (looks like a hang). No nested call sites exist today; this guard keeps a
    future one safe.
    """
    if not _enabled():
        return flow_fn()

    if _active_session.get() is not None:
        # Nested call inside an active session: participate, don't re-wrap.
        return flow_fn()

    session = NavSession()
    previous_input = builtins.input
    builtins.input = _patched_input
    token = _active_session.set(session)
    real_stdout = sys.stdout
    try:
        while True:
            session.begin_replay()
            silencer = _ReplaySilencer(real_stdout, session)
            session.silencer = silencer
            sys.stdout = silencer
            try:
                result = flow_fn()
            except MenuBack:
                sys.stdout = real_stdout
                if session.can_go_back():
                    session.pending_default = session.pop_last()
                    session._has_pending_default = True
                continue
            else:
                return result
            finally:
                if sys.stdout is silencer:
                    sys.stdout = real_stdout
                session.silencer = None
    finally:
        _active_session.reset(token)
        builtins.input = previous_input
        sys.stdout = real_stdout


def nav_choice(prompt="", choices=None, default=None):
    """Back-aware reader for a discrete string choice (e.g. menu keys '1'/'2'/'3').

    Loops until the answer is in `choices` (or empty -> default). 'b'/'back' is a back
    request only when back is available and 'b' is not itself a valid choice. Crash-safe:
    an invalid entry re-prompts instead of raising. With no wrapped flow this behaves like
    a normal validated input() loop.
    """
    valid = {str(c) for c in (choices or [])}
    invalid = 0
    while True:
        raw = nav_read(prompt, valid_set=valid if valid else None)
        raw = raw.strip()
        if not raw and default is not None:
            return str(default)
        if not valid or raw in valid:
            return raw
        invalid += 1
        stop_if_out_of_step(invalid, prompt, f"one of {', '.join(sorted(valid))}")
        print(f"Invalid choice. Please choose from: {', '.join(sorted(valid))}")


def nav_int(prompt="", default=None, choices=None):
    """Back-aware reader for an integer answer.

    Numeric prompts never have 'b' as a legitimate value, so 'b'/'back' is always treated
    as a back request when back is available (otherwise it just re-prompts -- it never
    crashes int(), unlike a bare int(input())). Returns an int. `choices` optionally
    restricts the allowed integers. With no wrapped flow this is a robust int(input()) loop.
    """
    allowed = None if choices is None else {int(c) for c in choices}
    invalid = 0
    while True:
        # valid_set excludes 'b' so the back token is intercepted when back is available.
        raw = nav_read(prompt, valid_set={"__int__"})
        raw = raw.strip()
        if not raw and default is not None:
            return int(default)
        try:
            val = int(raw)
        except (ValueError, TypeError):
            extra = f" from {sorted(allowed)}" if allowed else ""
            invalid += 1
            stop_if_out_of_step(invalid, prompt, f"a whole number{extra}")
            print(f"Please enter a whole number{extra}.")
            continue
        if allowed is not None and val not in allowed:
            invalid += 1
            stop_if_out_of_step(invalid, prompt, f"one of {sorted(allowed)}")
            print(f"Please choose from: {sorted(allowed)}")
            continue
        return val


def nav_float(prompt="", default=None):
    """Back-aware reader for a float answer. 'b'/'back' goes back (never crashes float()),
    invalid input re-prompts, empty returns default. Like nav_int but for floats."""
    invalid = 0
    while True:
        raw = nav_read(prompt, valid_set={"__float__"}).strip()
        if not raw and default is not None:
            return float(default)
        try:
            return float(raw)
        except (ValueError, TypeError):
            invalid += 1
            stop_if_out_of_step(invalid, prompt, "a number")
            print("Please enter a number.")
            continue


def back_available_live():
    """True iff we are at a LIVE prompt with at least one earlier answer to go back to.

    This is the correct predicate for deciding whether to show a 'b to go back' affordance:
    it is False during replay and False at the very first question of a flow.
    """
    session = _active_session.get()
    if session is None:
        return False
    if session.replaying and session.replay_index < len(session.records):
        return False
    return session.can_go_back()
