"""One look for every MACE help page.

``MaceHelpFormatter`` gives argparse pages the hand-written pages' form:
"Usage:", "Options:", "Positional arguments:", defaults as "(default: X)",
lines of at most 79 columns whatever the terminal is (a ``COLUMNS`` above 200
is honored, so that a caller can ask for one line per flag), and an epilog
that starts with "Examples:" kept as written. ``parser`` builds a parser of
that form for one command; ``wrap_page`` re-wraps a hand-written page.

A placeholder is short ASCII and names what is typed (``DIR``, ``FILE``,
``N``; a generated flag's is ``labels.metavar``). A choice flag keeps
argparse's ``{a,b}`` unless that set pushes its line past 79 columns; then
its metavar is the flag's last word in capitals (``--opt-type TYPE``) and
``choices_help`` ends its help with a line "Choices: a, b, c." made from the
parser's own choices.
"""
import argparse
import os
import re
import textwrap

PAGE_WIDTH = 79

_HEADINGS = {"options": "Options", "optional arguments": "Options",
             "positional arguments": "Positional arguments"}


def _page_width():
    try:
        columns = int(os.environ.get("COLUMNS", ""))
    except ValueError:
        return PAGE_WIDTH
    # argparse leaves two columns free of the terminal's width
    return columns - 2 if columns > 200 else PAGE_WIDTH


def _wrap_line(line, width, hang):
    """``line`` in lines of at most ``width`` columns, never breaking a word;
    continuation lines start at column ``hang``."""
    if len(line) <= width or not line.strip():
        return [line]
    return textwrap.wrap(line, width=width, subsequent_indent=" " * hang,
                         break_long_words=False, break_on_hyphens=False)


class MaceHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """argparse's page in MACE's form (module docstring)."""

    def __init__(self, prog, indent_increment=2, max_help_position=28, width=None):
        super().__init__(prog, indent_increment=indent_increment,
                         max_help_position=max_help_position,
                         width=_page_width() if width is None else width)

    def add_usage(self, usage, actions, groups, prefix=None):
        super().add_usage(usage, actions, groups, "Usage: " if prefix is None else prefix)

    def _format_usage(self, usage, actions, groups, prefix):
        text = super()._format_usage(usage, actions, groups, prefix)
        if usage is not None or max(map(len, text.splitlines())) <= self._width:
            return text
        # a part too wide for the room after the prog: argparse's own layout for a
        # long prog (the prog alone, the parts on the lines under "Usage:")
        prog = self._prog
        self._prog = prog.ljust(int(0.75 * (self._width - self._current_indent)))
        try:
            moved = super()._format_usage(usage, actions, groups, prefix)
        finally:
            self._prog = prog
        first, sep, rest = moved.partition("\n")
        moved = first.rstrip() + sep + rest
        return moved if max(map(len, moved.splitlines())) <= self._width else text

    def start_section(self, heading):
        super().start_section(_HEADINGS.get(heading, heading))

    def _fill_text(self, text, width, indent):
        if text.lstrip().startswith("Examples:"):
            return super()._fill_text(text, width, indent)
        out = []
        for line in text.splitlines():
            lead = len(line) - len(line.lstrip(" "))
            out.extend(_wrap_line(indent + line, width, len(indent) + lead))
        return "\n".join(out)

    def _split_lines(self, text, width):
        # a final "Choices:" paragraph (choices_help) wraps on lines of its own
        head, sep, tail = text.rpartition("\nChoices: ")
        if not sep:
            return self._wrap_help(text, width)
        return ((self._wrap_help(head, width) if head.strip() else [])
                + _wrap_line("Choices: " + " ".join(tail.split()), width, 0))

    def _wrap_help(self, text, width):
        # argparse's wrap of a help text, never breaking a word at its hyphen
        return textwrap.wrap(re.sub(r"\s+", " ", text, flags=re.ASCII).strip(), width, break_on_hyphens=False)

    def _get_help_string(self, action):
        help_text, sep, tail = (action.help or "").partition("\nChoices: ")
        if ("default" not in help_text.lower()
                and action.default is not None and action.default is not False
                and action.default is not argparse.SUPPRESS
                and (action.option_strings
                     or action.nargs in (argparse.OPTIONAL, argparse.ZERO_OR_MORE))):
            help_text += " (default: %(default)s)"
        return help_text + sep + tail


def choices_help(help: str, choices) -> str:
    """``help`` with a last line "Choices: a, b, c." from ``choices`` (the
    parser's own), for a choice flag whose metavar is a word."""
    listed = ", ".join(str(c) for c in choices).replace("%", "%%")
    return f"{help}\nChoices: {listed}."


def parser(command: str, description: str = "", epilog: str = "", **kw) -> argparse.ArgumentParser:
    """An ``argparse.ArgumentParser`` for ``mace <command>`` in MACE's form.

    ``command`` may hold a subcommand ("build run"). ``allow_abbrev`` and any
    other argparse keyword pass on only when the caller gives them: argparse
    still accepts a unique prefix of a flag (``--calc`` for ``--calc-type``).
    """
    kw.setdefault("formatter_class", MaceHelpFormatter)
    return argparse.ArgumentParser(prog=f"mace {command}", description=description or None,
                                   epilog=epilog or None, **kw)


# An option line of a hand-written page: two spaces, the flag column, two or
# more spaces, the help text.
_OPTION = re.compile(r"^(  +-\S.*?\s{2,})(\S.*)$")


def wrap_page(text: str, width: int = 79) -> str:
    """A hand-written help page with its long lines wrapped at ``width``.

    Description lines are wrapped (continuation lines keep the line's own
    indent); an option line keeps its flag column and wraps its help under the
    help column; a line under an "Examples:" heading, and a "Usage:" line, is
    never touched. Lines that fit are returned as they are.
    """
    lines = text.split("\n")
    # the page's help column: where most option lines start their help (a flag
    # column too wide for it runs into the help with one space)
    cols = [len(m.group(1)) for m in map(_OPTION.match, lines) if m]
    page_col = max(set(cols), key=cols.count) if cols else None
    out = []
    examples = False
    for line in lines:
        if line and not line[0].isspace():
            # a heading: "Examples:", "Example:", "QUICK EXAMPLES:" start examples
            examples = line.rstrip().endswith(":") and "example" in line.lower()
        if examples or len(line) <= width or line.startswith("Usage:"):
            out.append(line)
            continue
        m = _OPTION.match(line)
        if m or (line.lstrip().startswith("-") and page_col and line[page_col - 1:page_col] == " "):
            col = len(m.group(1)) if m else page_col
            out.extend(_wrap_line(line, width, col))
            continue
        lead = len(line) - len(line.lstrip(" "))
        out.extend(_wrap_line(line, width, lead))
    return "\n".join(out)
