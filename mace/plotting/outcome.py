"""The figures a `mace plotting` run could not draw.

Each plotter goes on to the next file when one fails (one bad file does not stop the batch). A failure
is said here, once, in one line on stderr where it happens ("mace plotting: nosuch.DAT: no such file",
the file named as typed), and recorded, so `mace plotting` can exit non-zero when a requested figure
was not written (1.1.6 review F4-3: it exited 0 after a file error): 2 when nothing could be drawn,
1 when some figures were drawn (``drawn``) and a named file was missing or failed.
"""
import contextlib
import io
import re
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

_failed: List[Tuple[str, str]] = []
_written: List[str] = []
_said: set = set()
_typed: dict = {}

_NO_FILE = re.compile(r"\[Errno 2\] No such file or directory: '(?P<path>[^']*)'$")


@contextlib.contextmanager
def quiet():
    """An engine's own progress lines kept off the screen (one line per figure is said by its plotter);
    yields the buffer, whose last lines name the cause when the engine fails (``cause``)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        yield buf


def cause(buf, fallback: str = "") -> str:
    """The line of an engine's kept output that says why it failed, else ``fallback``."""
    lines = [ln.strip() for ln in buf.getvalue().splitlines() if ln.strip()]
    said = [ln for ln in lines if "error" in ln.lower() or "could not" in ln.lower() or "failed" in ln.lower()]
    return said[0] if said else (lines[-1] if lines else fallback)


def reset() -> None:
    _failed.clear()
    _written.clear()
    _said.clear()
    _typed.clear()


def given(paths: Iterable[str]) -> None:
    """The files as the user typed them: a failure names its file so."""
    for p in paths:
        _typed.setdefault(Path(str(p)).name, str(p))


def _say(line: str) -> None:
    if line in _said:
        return
    _said.add(line)
    try:
        from mace.utils import ui
        line = ui.wrap(line, stream=sys.stderr)
    except Exception:           # boundary: a line said unwrapped rather than lost
        pass
    print(line, file=sys.stderr)


def _why(name: str, why: str) -> str:
    """A missing file in words ("no such file"), never the errno and the resolved path; the file named once."""
    why = why.strip()
    m = _NO_FILE.search(why)
    if m:
        other = Path(m.group("path")).name
        return "no such file" if other == Path(name).name else f"{other}: no such file"
    # a reason that names the file itself ("g.DOSS.DAT: no NPROJ ..."): the line names it once
    own = f"{Path(name).name}: "
    return why[len(own):] if why.startswith(own) else why


def failed(name: str, why: str = "", sentence: str = "") -> None:
    """Record that the figure of ``name`` (a file name) was not drawn, and say why in one line; ``sentence``:
    a text shared with another surface that names the file itself (said as it is)."""
    name = _typed.get(str(name), str(name))
    why = _why(name, str(why))
    _failed.append((name, why or sentence))
    _say(f"mace plotting: {sentence}" if sentence else f"mace plotting: {name}: {why or 'not drawn'}")


def refused(sentence: str, names: Iterable[str]) -> None:
    """One refusal, said once ("mace plotting: <sentence>"), for every file it leaves undrawn."""
    for n in names:
        _failed.append((_typed.get(str(n), str(n)), sentence))
    _say(f"mace plotting: {sentence}")


def failures() -> List[Tuple[str, str]]:
    return list(_failed)


def wrote(*paths: str) -> None:
    """Count the figure files a plotter wrote (main records what each plotter returns)."""
    for p in paths:
        if p and str(p) not in _written:
            _written.append(str(p))


def drawn() -> int:
    """How many figure files this run wrote."""
    return len(_written)
